"""
Created on Jul 3, 2012

@author: Jamesan
"""

import functools
import logging
import os
import shutil
import zipfile
import zlib

import nornir_buildmanager.volumemanager
import nornir_pools
from nornir_buildmanager.exceptions import NornirUserException
from nornir_buildmanager.progress import report_iterate, report_iterate_complete
from nornir_buildmanager.volumemanager import link_prefetch
from nornir_buildmanager.volumemanager.codehistogramnode import CodeHistogramNode
from nornir_imageregistration import noise_crush
from nornir_imageregistration.noise_crush import CrushParams
from nornir_buildmanager.operations import crushlevels
from nornir_imageregistration.files import *
from nornir_shared.files import RecurseSubdirectoriesGenerator
import nornir_shared.prettyoutput as prettyoutput
import xml.dom.minidom
import xml.etree.ElementTree as ETree
from collections.abc import Callable
from typing import Any

ECLIPSE = 'ECLIPSE' in os.environ

# Linked containers the export reads. Loading them one lookup at a time made CreateVikingXML
# latency bound on the NAS: 9m38s at 1.2% CPU for RC3 Grid32 (srv, 2026-11-04).
_VIKINGXML_LINK_LEVELS = (('Block',), ('Section',), ('Channel',), ('Filter',), ('TilePyramid', 'Tileset'))

# (number of images, first tile file name) of a .mosaic file
MosaicSummary = tuple[int, str | None]


def _normalize_stos_group_names(stos_group_name: str | list[str] | None) -> list[str]:
    """Coerce a single group name or CLI append list into a list of names."""
    if stos_group_name is None:
        return []
    if isinstance(stos_group_name, str):
        return [stos_group_name]
    return [name for name in stos_group_name if name]


def _stos_group_zip_relpath(block_node, stos_group) -> str:
    """Return volume-relative zip path ``{Block.Path}/{StosGroup.Name}.zip``."""
    return os.path.join(block_node.Path, f'{stos_group.Name}.zip')


def _stos_group_zip_fullpath(block_node, stos_group) -> str:
    """Return on-disk zip path under the block directory."""
    return os.path.join(block_node.FullPath, f'{stos_group.Name}.zip')


def _pending_stos_members(pending: list[tuple]) -> list[tuple[str, str]]:
    """Build ``(source_fullpath, arcname)`` for pending transforms (their files exist: see ``_drop_missing_stos``).

    Arcnames are the ``.stos`` basename only (archive root, no subfolders) so Viking
    can open members by the same name as ``stos/@path``.
    """
    return [(transform.FullPath, os.path.basename(transform.Path)) for _block_node, _stos_group, transform in pending]


def _drop_missing_stos(pending: list[tuple], stos_group_name: str) -> list[tuple]:
    """Return the pending transforms whose .stos file exists; log one error for each that is missing.

    A missing file was left out of the group zip but still listed in the VikingXML, so the two disagreed (Docs RC,
    2026-12-06). It is now left out of both. The export goes on: the rest of the volume is still usable.
    The files are checked on a bounded thread pool, because each check is a NAS round trip.
    """
    if not pending:
        return pending
    paths = [transform.FullPath for _block_node, _stos_group, transform in pending]
    with nornir_pools.InstrumentedThreadPoolExecutor('vikingxml-stos-exists',
                                                     max_workers=min(link_prefetch.DEFAULT_MAX_WORKERS, len(paths)),
                                                     thread_name_prefix='vikingxml-stos-exists') as pool:
        exists = list(pool.map(os.path.isfile, paths))

    kept: list[tuple] = []
    for record, path, found in zip(pending, paths, exists):
        if found:
            kept.append(record)
            continue
        transform = record[2]
        prettyoutput.LogErr(f"StosGroup {stos_group_name}: .stos for {int(transform.SourceSectionNumber)} -> "
                            f"{int(transform.TargetSectionNumber)} is missing at {path}; left out of the VikingXML "
                            "and the group zip")
    return kept


def _normalize_zip_member_name(name: str) -> str:
    """Normalize zip member paths for set comparison across platforms."""
    return name.replace('\\', '/')


def _file_crc32(path: str, chunk_size: int = 1 << 20) -> int:
    """CRC32 of a file's bytes, as a zip member records it."""
    crc = 0
    with open(path, 'rb') as handle:
        while chunk := handle.read(chunk_size):
            crc = zlib.crc32(chunk, crc)
    return crc


# Each zip member's comment records the source's st_mtime_ns when it was zipped: the stat manifest. Member comments
# live in the zip's central directory, so they travel with the zip (written to a temporary file, then swapped in) and
# cannot fall out of step with it as a sidecar could, and they have no total size limit (the archive comment is capped
# at 64 KiB, which a 2600-member group would pass). Member data and local headers are unchanged.
_STAT_MANIFEST_PREFIX = b'mtime_ns='


def _manifest_mtime_ns(info: zipfile.ZipInfo) -> int | None:
    """Return the source mtime_ns recorded in a member's comment, or None when the member has none."""
    if not info.comment.startswith(_STAT_MANIFEST_PREFIX):
        return None
    try:
        return int(info.comment[len(_STAT_MANIFEST_PREFIX):])
    except ValueError:
        return None


def _manifest_comment(mtime_ns: int) -> bytes:
    """Member comment that records the source's mtime_ns."""
    return _STAT_MANIFEST_PREFIX + str(mtime_ns).encode('ascii')


def _refresh_stat_manifest(zip_fullpath: str, mtime_ns_by_name: dict[str, int]) -> None:
    """Record the sources' current mtime_ns in the zip's member comments, leaving member bytes as they are.

    The zip is copied to a temporary file, its central directory rewritten there, and the copy swapped in, so a
    reader never sees a half-written zip.
    """
    tmp_path = zip_fullpath + '.tmp'
    try:
        shutil.copyfile(zip_fullpath, tmp_path)
        with zipfile.ZipFile(tmp_path, 'a') as archive:
            for info in archive.infolist():
                info.comment = _manifest_comment(mtime_ns_by_name[_normalize_zip_member_name(info.filename)])
            archive.comment = archive.comment  # marks the archive modified, so close() writes the central directory
        os.replace(tmp_path, zip_fullpath)
    except Exception:
        if os.path.isfile(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _stos_group_zip_is_fresh(zip_fullpath: str, members: list[tuple[str, str]]) -> bool:
    """True when the zip holds exactly *members* with their current bytes.

    Comparing times alone missed a restore: .stos files brought back from a backup are older than the zip, so the
    zip kept serving the registration they replaced (Docs RC, 2026-12-06). So the member names must match, then each
    source is stat'ed: its size must equal the member's, and its st_mtime_ns must equal the one the zip recorded for
    it (see ``_STAT_MANIFEST_PREFIX``). A restore changes the mtime, so it is caught. Only a member whose mtime differs,
    or that has no record (a zip written by older code), has its source read to compare CRC32s. When those all match,
    the record is updated in place of a rewrite (``_refresh_stat_manifest``), so the next check reads no source.
    So an unchanged group costs one stat per member and no reads. Each pass runs on a bounded thread pool, because
    the groups live on the NAS, where every stat and open is a round trip.
    """
    if not members or not os.path.isfile(zip_fullpath):
        return False

    expected = {_normalize_zip_member_name(arcname): source for source, arcname in members}
    try:
        with zipfile.ZipFile(zip_fullpath, 'r') as archive:
            infos = archive.infolist()
    except zipfile.BadZipFile:
        return False

    actual = {_normalize_zip_member_name(info.filename): info for info in infos}
    if len(actual) != len(infos) or actual.keys() != expected.keys():
        return False

    names = list(actual)
    sources = [expected[name] for name in names]
    try:
        with nornir_pools.InstrumentedThreadPoolExecutor('vikingxml-zip-fresh',
                                                         max_workers=min(link_prefetch.DEFAULT_MAX_WORKERS, len(names)),
                                                         thread_name_prefix='vikingxml-zip-fresh') as pool:
            mtime_ns_by_name: dict[str, int] = {}
            to_crc: list[str] = []
            for name, stats in zip(names, pool.map(os.stat, sources)):
                if stats.st_size != actual[name].file_size:
                    return False
                mtime_ns_by_name[name] = stats.st_mtime_ns
                if _manifest_mtime_ns(actual[name]) != stats.st_mtime_ns:
                    to_crc.append(name)
            if not to_crc:
                return True
            crcs = pool.map(_file_crc32, [expected[name] for name in to_crc])
            if not all(crc == actual[name].CRC for name, crc in zip(to_crc, crcs)):
                return False
        _refresh_stat_manifest(zip_fullpath, mtime_ns_by_name)
        return True
    except OSError:
        return False


def _write_zip_member(archive: zipfile.ZipFile, source: str, arcname: str) -> None:
    """Add *source* as *arcname*, as ``ZipFile.write`` does, recording its mtime_ns in the member's comment."""
    mtime_ns = os.stat(source).st_mtime_ns
    info = zipfile.ZipInfo.from_file(source, arcname)
    info.compress_type = archive.compression
    info.compress_level = archive.compresslevel
    info.comment = _manifest_comment(mtime_ns)
    with open(source, 'rb') as src, archive.open(info, 'w') as dest:
        shutil.copyfileobj(src, dest, 1024 * 8)


def _write_stos_group_zip(block_node, stos_group, pending: list[tuple]) -> str | None:
    """Write or reuse ``{Block}/{StosGroup.Name}.zip`` for StosMap-filtered pending transforms.

    Returns the volume-relative zip path on success, or None when nothing was packaged.
    Skips the rewrite when the existing zip already holds the sources' bytes (see ``_stos_group_zip_is_fresh``).
    """
    members = _pending_stos_members(pending)
    if not members:
        return None

    zip_fullpath = _stos_group_zip_fullpath(block_node, stos_group)
    zip_relpath = _stos_group_zip_relpath(block_node, stos_group)
    os.makedirs(block_node.FullPath, exist_ok=True)

    if _stos_group_zip_is_fresh(zip_fullpath, members):
        prettyoutput.Log(f"VikingXML zip up to date: {zip_relpath}")
        return zip_relpath

    prettyoutput.Log(f"Writing VikingXML zip (stale or membership changed): {zip_relpath}")
    tmp_path = zip_fullpath + '.tmp'
    try:
        with zipfile.ZipFile(tmp_path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            for source, arcname in members:
                _write_zip_member(archive, source, arcname)
        os.replace(tmp_path, zip_fullpath)
    except Exception:
        if os.path.isfile(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise

    return zip_relpath


def CreateXMLIndex(path, server=None):
    VolumeXMLDirs = RecurseSubdirectoriesGenerator(Path=path, RequiredFiles='Volume.xml')

    for directory in VolumeXMLDirs:

        InputVolumeNode = nornir_buildmanager.volumemanager.VolumeManager.Load(directory.path, Create=False)
        if not InputVolumeNode is None:
            CreateVikingXML(VolumeNode=InputVolumeNode)


def CreateVikingXML(StosMapName=None, StosGroupName: str | list[str] | None = None, OutputFile=None, Host=None,
                    **kwargs):
    """When passed a volume node, creates a VikingXML file"""
    InputVolumeNode = kwargs.get('VolumeNode')
    if InputVolumeNode is None:
        raise ValueError("VolumeNode is required")
    path = InputVolumeNode.Path

    if OutputFile is None:
        OutputFile = "Volume.VikingXML"

    if not OutputFile.lower().endswith('.vikingxml'):
        OutputFile += ".VikingXML"

    # Create our XML File
    OutputXMLFilename = os.path.join(path, OutputFile)

    # Create the root output node (Version 2: nested Sections / StosGroup)
    OutputVolumeNode = ETree.Element('Volume', {'Version': '2',
                                                'Name': InputVolumeNode.Name,
                                                'num_stos': '0',
                                                'num_sections': '0',
                                                'InputChecksum': InputVolumeNode.Checksum})

    link_prefetch.preload_descendants(InputVolumeNode, _VIKINGXML_LINK_LEVELS)

    (units_of_measure, units_per_pixel) = DetermineVolumeScale(InputVolumeNode, StosMapName, StosGroupName)
    if units_of_measure is not None:
        AddScaleData(OutputVolumeNode, units_of_measure, units_per_pixel)

    ParseSections(InputVolumeNode, OutputVolumeNode)

    KeepExistingNames(OutputXMLFilename, OutputVolumeNode)
    previous_path = ExistingVolumePath(OutputXMLFilename)

    RemoveDuplicateScaleEntries(OutputVolumeNode, units_of_measure, units_per_pixel)

    missing_stos = ParseStos(InputVolumeNode, OutputVolumeNode, StosMapName, StosGroupName)
    cmp_overlays = PlanCmpOverlays(InputVolumeNode, OutputVolumeNode, StosMapName, StosGroupName)

    KeepExistingDefaultStosGroup(OutputXMLFilename, OutputVolumeNode)
    WarnDroppedStosGroups(OutputXMLFilename, OutputVolumeNode)

    ETree.indent(OutputVolumeNode, space='  ')
    OutputXML = ETree.tostring(OutputVolumeNode, encoding='unicode')

    # Build the file beside the output and swap it in once: the About.xml merge and the volume path each rewrite
    # it, and a Viking opening the volume between those writes read a partial file (Docs RC, 2026-12-06).
    # Same folder, so the About.xml merge computes the same relative path and os.replace stays on one volume.
    tmp_xml_filename = OutputXMLFilename + '.tmp'
    try:
        with open(tmp_xml_filename, 'w', encoding='utf-8') as hFile:
            hFile.write(OutputXML)

        # Walk down to the path from the root directory, merging about.xml's as we go
        Url = RecursiveMergeAboutXML(path, tmp_xml_filename)

        # -Host is the volume's URL and overrides the About.xml host. Applied to the written file: setting it on
        # OutputVolumeNode here, after the write, never reached the .VikingXML (docs tutorial, 2026-12-06).
        if Host is not None and len(Host) > 0:
            SetVolumePath(tmp_xml_filename, Host)
            Url = Host
        elif not Url and previous_path:
            # Neither -Host nor an About.xml host: keep the path the previous export had, so a rebuild (e.g. a TEMAlign
            # re-run without -Host) does not drop the URL set by an earlier CreateVikingXML -Host (docs tutorial, 2026-12-06).
            SetVolumePath(tmp_xml_filename, previous_path)
            Url = previous_path

        # About.xml ChannelInfo written when images had filter-only names names the <channel>.<filter> image (q001262).
        MapFilterOnlyChannelNames(tmp_xml_filename)
        # After the About.xml merge, so a ChannelInfo About.xml gives a section wins over the generated one (q001252).
        ApplyCmpOverlays(tmp_xml_filename, cmp_overlays)

        os.replace(tmp_xml_filename, OutputXMLFilename)
    except BaseException:
        if os.path.isfile(tmp_xml_filename):
            try:
                os.remove(tmp_xml_filename)
            except OSError:
                pass
        raise

    if Url:
        prettyoutput.Log(f"Volume URL for Viking: {url_join(Url, OutputFile)}")
    else:
        prettyoutput.Log(f"{OutputXMLFilename} has no volume path: pass -Host <volume URL> or put an About.xml with a host "
                         "in the volume folder or a parent")

    if missing_stos:
        # The file is written so Viking still opens, but those sections are not registered into the volume.
        shown = "\n  ".join(missing_stos[:20])
        more = f"\n  ... and {len(missing_stos) - 20} more" if len(missing_stos) > 20 else ""
        message = (f"CreateVikingXML wrote {OutputXMLFilename} without {len(missing_stos)} slice-to-volume "
                   f"transform(s) named by StosMap '{StosMapName}'; Viking shows those sections unregistered:"
                   f"\n  {shown}{more}")
        prettyoutput.LogErr(message)
        raise NornirUserException(message)
    return


def ExistingVolumePath(volume_xml_path: str) -> str | None:
    """The root Volume element's ``path`` in an existing .VikingXML, or None (no file, unreadable, or no path)."""
    if not os.path.exists(volume_xml_path):
        return None
    try:
        return ETree.parse(volume_xml_path).getroot().attrib.get('path') or None
    except (ETree.ParseError, OSError):
        return None  # KeepExistingNames already reported it


def KeepExistingDefaultStosGroup(existing_xml_path: str, OutputVolumeNode: ETree.Element) -> None:
    """Keep an earlier export's ``DefaultStosGroup`` when that StosGroup is still in the new file.

    nornir never writes the attribute; users add it by hand so Viking opens with that group instead of the first
    one listed, and a rewrite dropped it (Docs RC, 2026-12-06). Viking reads the name case-insensitively, so the
    attribute keeps the spelling it had. A group the new file no longer has is dropped with a warning.
    """
    if not os.path.exists(existing_xml_path):
        return
    try:
        existing_root = ETree.parse(existing_xml_path).getroot()
    except (ETree.ParseError, OSError):
        return  # KeepExistingNames already reported it

    for attr_name, group_name in existing_root.attrib.items():
        if attr_name.lower() != 'defaultstosgroup':
            continue
        groups = OutputVolumeNode.findall('StosGroup')
        default_group = next((group for group in groups if group.attrib.get('Name') == group_name), None)
        if default_group is not None:
            OutputVolumeNode.attrib[attr_name] = group_name
            # Viking before 1.2.157 ignores DefaultStosGroup and opens the first StosGroup listed, so list the
            # default first; the others keep their order (Docs RC, 2026-12-06).
            if default_group is not groups[0]:
                OutputVolumeNode.remove(default_group)
                OutputVolumeNode.insert(list(OutputVolumeNode).index(groups[0]), default_group)
        else:
            exported = ', '.join(group.attrib.get('Name', '') for group in groups) or 'none'
            logging.getLogger(__name__).warning(
                f"{existing_xml_path} had {attr_name}=\"{group_name}\", but this export has no StosGroup "
                f"\"{group_name}\" (exported StosGroups: {exported}); dropped {attr_name}, so Viking opens with "
                "the first StosGroup listed")
        return


def WarnDroppedStosGroups(existing_xml_path: str, OutputVolumeNode: ETree.Element) -> None:
    """Log one warning naming the StosGroups an earlier export had that this one leaves out.

    The command line's -StosGroup list defines the export, so leaving a group out drops it; that was silent
    (Docs RC, 2026-12-06).
    """
    if not os.path.exists(existing_xml_path):
        return
    try:
        existing_root = ETree.parse(existing_xml_path).getroot()
    except (ETree.ParseError, OSError):
        return  # KeepExistingNames already reported it

    exported = {group.attrib.get('Name') for group in OutputVolumeNode.findall('StosGroup')}
    dropped = [name for name in (group.attrib.get('Name') for group in existing_root.findall('StosGroup'))
               if name and name not in exported]
    if dropped:
        logging.getLogger(__name__).warning(
            f"{existing_xml_path} had StosGroup(s) {', '.join(dropped)}, which this export leaves out (only the "
            f"-StosGroup names given are exported: {', '.join(sorted(n for n in exported if n)) or 'none'})")


def SetVolumePath(volume_xml_path: str, url: str) -> None:
    """Set the root Volume element's ``path`` (the URL Viking loads the volume from) in a written .VikingXML."""
    volume_dom = xml.dom.minidom.parse(volume_xml_path)
    volume_dom.documentElement.setAttribute('path', url)
    with open(volume_xml_path, 'w', encoding='utf-8') as xml_file:
        volume_dom.writexml(xml_file)


def KeepExistingNames(existing_xml_path: str, OutputVolumeNode: ETree.Element) -> None:
    """Keep the volume and section names of an earlier export, so names set by hand survive a rebuild.

    Investigators rename sections in the .VikingXML so Viking shows their names; re-exporting after a new section
    was imported overwrote them from VolumeData.xml (James, 2026-12-02). Once a name is in the file it is left
    alone; every other attribute and child is rebuilt from the volume metadata.
    """
    if not os.path.exists(existing_xml_path):
        return
    try:
        existing_root = ETree.parse(existing_xml_path).getroot()
    except (ETree.ParseError, OSError) as e:
        prettyoutput.LogErr(f"Could not read the existing {existing_xml_path} to keep its names; using metadata names: {e}")
        return

    volume_name = existing_root.attrib.get('Name')
    if volume_name:
        OutputVolumeNode.attrib['Name'] = volume_name

    names: dict[str, str] = {}
    for section in existing_root.iter('Section'):
        number, name = section.attrib.get('Number'), section.attrib.get('Name')
        if number is not None and name:
            names[number] = name
    for section in OutputVolumeNode.iter('Section'):
        name = names.get(section.attrib.get('Number'))
        if name is not None:
            section.attrib['Name'] = name


def RecursiveMergeAboutXML(path, xmlFileName, sourceXML="About.xml"):
    if (path is None or len(path) == 0):
        return

    [Parent, tail] = os.path.split(path)

    if (tail is None or len(tail) == 0):
        return

    Url = RecursiveMergeAboutXML(Parent, xmlFileName, sourceXML)

    NewUrl = MergeAboutXML(xmlFileName, os.path.join(path, "About.xml"))
    if NewUrl is not None:
        if len(NewUrl) > 0:
            Url = NewUrl

    return Url


def DetermineVolumeScale(InputVolumeNode, StosMapName: str | None = None,
                         StosGroupName: str | list[str] | None = None) -> tuple[str | None, float | None]:
    """Return (units of measure, units per pixel) of the volume: the Scale of the StosMap's root section.

    SliceToVolume maps every section into its StosMap's center (root) section's pixels, so the volume's pixel
    units are the root's (James, review q001083). The root's channel is the control channel the exported
    StosGroups registered it with. Sections whose Scale on that channel differs from the root's by more than
    ``_SCALE_OUTLIER_FRACTION`` are named in a warning and left as they are. With no map, no root Scale, or a
    root channel that cannot be told, the volume falls back to the smallest Scale of any channel, with a warning.
    """
    if InputVolumeNode.find('Block/Section/Channel/Scale') is None:
        return (None, None)  # no section records a Scale: nothing to choose, nothing to warn about
    root_scale = _root_section_scale(InputVolumeNode, StosMapName, _normalize_stos_group_names(StosGroupName))
    if root_scale is not None:
        return root_scale
    return _min_volume_scale(InputVolumeNode)


# A section whose Scale differs from the root's by more than this fraction is named in a warning.
_SCALE_OUTLIER_FRACTION = 0.01


def _root_section_scale(InputVolumeNode, StosMapName: str | None,
                        stos_group_names: list[str]) -> tuple[str, float] | None:
    """(units, units per pixel) of the StosMap's root section on its registration channel; None (after a warning)
    when it cannot be found."""
    logger = logging.getLogger(__name__)
    fallback = "using the smallest Scale of any section and channel"
    if StosMapName is None:
        logger.warning(f"CreateVikingXML: no StosMap given, so the volume Scale has no root section; {fallback}")
        return None

    for block_node in InputVolumeNode.findall('Block'):
        stos_map = block_node.GetChildByAttrib('StosMap', 'Name', StosMapName)
        if stos_map is None:
            continue
        center = stos_map.CenterSection
        if center is None:
            logger.warning(f"CreateVikingXML: StosMap '{StosMapName}' has no CenterSection; {fallback}")
            return None
        root_section = block_node.GetSection(center)
        if root_section is None:
            logger.warning(f"CreateVikingXML: StosMap '{StosMapName}' center section {center} is not in block "
                           f"{block_node.Name}; {fallback}")
            return None

        channel_names = _root_control_channel_names(block_node, center, stos_group_names)
        scaled = {channel.Name: channel.find('Scale') for channel in root_section.Channels}
        scaled = {name: node for name, node in scaled.items() if node is not None and node.X is not None}
        if channel_names:
            candidates = [name for name in channel_names if name in scaled]
        else:
            candidates = list(scaled)
        values = {(scaled[name].X.UnitsOfMeasure, scaled[name].X.UnitsPerPixel) for name in candidates}
        if len(values) != 1:
            if not candidates:
                reason = "has no Scale" + (f" on channel {', '.join(sorted(channel_names))}" if channel_names else "")
            else:
                reason = (f"has different Scales on channels {', '.join(sorted(candidates))} and the StosGroups "
                          "do not say which one was registered")
            logger.warning(f"CreateVikingXML: root section {center} of StosMap '{StosMapName}' {reason}; {fallback}")
            return None

        channel_name = candidates[0]
        units, units_per_pixel = values.pop()
        _warn_scale_outliers(block_node, channel_name, center, units, units_per_pixel)
        return units, units_per_pixel

    logger.warning(f"CreateVikingXML: StosMap '{StosMapName}' is not in the volume; {fallback}")
    return None


def _root_control_channel_names(block_node, center: int, stos_group_names: list[str]) -> set[str]:
    """Control channel names recorded on the exported StosGroups' transforms that register to *center*."""
    names: set[str] = set()
    for group_name in stos_group_names:
        group = block_node.GetChildByAttrib('StosGroup', 'Name', group_name)
        if group is None:
            continue
        for transform in group.findall('SectionMappings/Transform'):
            if transform.ControlSectionNumber == center:
                name = transform.attrib.get('ControlChannelName')
                if name:
                    names.add(name)
    return names


def _warn_scale_outliers(block_node, channel_name: str, root_number: int, units: str,
                         units_per_pixel: float) -> None:
    """Log one warning naming the sections whose *channel_name* Scale differs from the root's by more than
    ``_SCALE_OUTLIER_FRACTION``."""
    outliers: list[str] = []
    for section in block_node.Sections:
        if section.Number == root_number:
            continue
        channel = section.GetChannel(channel_name)
        scale_node = channel.find('Scale') if channel is not None else None
        axis = scale_node.X if scale_node is not None else None
        if axis is None:
            continue
        if axis.UnitsOfMeasure != units or \
                abs(axis.UnitsPerPixel - units_per_pixel) > _SCALE_OUTLIER_FRACTION * units_per_pixel:
            outliers.append(f"{section.Number}: {axis.UnitsPerPixel:g} {axis.UnitsOfMeasure}")
    if outliers:
        logging.getLogger(__name__).warning(
            f"CreateVikingXML: volume Scale is root section {root_number}'s {units_per_pixel:g} {units}/pixel "
            f"({channel_name}); {len(outliers)} section(s) record a {channel_name} Scale more than "
            f"{_SCALE_OUTLIER_FRACTION:.0%} different, left as they are: {', '.join(outliers)}")


def _min_volume_scale(InputVolumeNode) -> tuple[str | None, float | None]:
    """The smallest UnitsPerPixel over every Block/Section/Channel/Scale (the rule before review q001083)."""
    ScaleNodes = list(InputVolumeNode.findall('Block/Section/Channel/Scale'))
    if ScaleNodes is None or len(ScaleNodes) == 0:
        return (None, None)

    # This code assumes all units are the same
    units_of_measure = [s.X.UnitsOfMeasure for s in ScaleNodes]

    units_all_equal = all(x == units_of_measure[0] for x in units_of_measure)
    if not units_all_equal:
        raise AssertionError("Not all units are equal in the volume.  This can be supported, but is not added yet.")

    UnitsPerPixel = [s.X.UnitsPerPixel for s in ScaleNodes]

    min_UnitsPerPixel = min(UnitsPerPixel)

    return (units_of_measure[0], min_UnitsPerPixel)


def AddScaleData(OutputNode, units_of_measure, units_per_pixel):
    """Adds a scale node to the OutputNode"""

    OutputScaleNode = ETree.SubElement(OutputNode, 'Scale', {'UnitsOfMeasure': str(units_of_measure),
                                                             'UnitsPerPixel': str(units_per_pixel)})

    return OutputScaleNode


def AddChannelScale(InputChannelNode, OutputNode):
    """
    Add scale element to node based on the channel's scale information
    """

    ScaleNode = InputChannelNode.GetScale()
    if ScaleNode is None:
        return

    AddScaleData(OutputNode, ScaleNode.X.UnitsOfMeasure, ScaleNode.X.UnitsPerPixel)


def RemoveDuplicateScaleEntries(OutputNode, volume_units_of_measure, volume_units_per_pixel):
    """Remove scale elements that match the volume's default scale"""

    for subelem in OutputNode:
        scale_node = subelem.find('Scale')
        if scale_node is None:
            RemoveDuplicateScaleEntries(subelem, volume_units_of_measure, volume_units_per_pixel)
        else:
            # Determine if the scales match
            elem_units_of_measure = scale_node.attrib['UnitsOfMeasure']
            elem_units_per_pixel = float(scale_node.attrib['UnitsPerPixel'])

            if elem_units_of_measure == volume_units_of_measure and volume_units_per_pixel == elem_units_per_pixel:
                subelem.remove(scale_node)

            continue


def ParseStos(InputVolumeNode, OutputVolumeNode, StosMapName,
              StosGroupName: str | list[str] | None) -> list[str]:
    """Parse all stos transforms from the volume and add them under ``StosGroup`` elements.

    Returns the StosMap mappings that have no transform in their StosGroup (empty when all are present).
    """
    missing: list[str] = []
    if StosMapName is None:
        prettyoutput.Log("No StosMapName specified, not adding stos")
        return missing

    stos_group_names = _normalize_stos_group_names(StosGroupName)
    if not stos_group_names:
        prettyoutput.Log("No StosGroupName specified, not adding stos")
        return missing

    _require_stos_map_and_groups(InputVolumeNode, StosMapName, stos_group_names)

    num_stos = 0
    prettyoutput.Log("Adding Slice-to-slice transforms\n")
    for stos_group_name in stos_group_names:
        num_stos += _parse_stos_for_group(InputVolumeNode, OutputVolumeNode, StosMapName, stos_group_name, missing)

    OutputVolumeNode.attrib["num_stos"] = '%g' % num_stos
    return missing


def _require_stos_map_and_groups(InputVolumeNode, stos_map_name: str, stos_group_names: list[str]) -> None:
    """Raise NornirUserException, listing the existing ones, when the StosMap or a StosGroup is not in the volume.

    A wrong -StosMap wrote a VikingXML with no StosGroups and a wrong -StosGroup only logged "not found"; both
    exited 0 (Docs RC, 2026-12-06). Called before any zip or VikingXML is written.
    """
    map_names = [node.attrib.get('Name', '') for node in InputVolumeNode.findall('Block/StosMap')]
    if stos_map_name not in map_names:
        raise NornirUserException(f"CreateVikingXML: StosMap '{stos_map_name}' is not in the volume; existing "
                                  f"StosMaps: {', '.join(sorted(set(map_names))) or 'none'}")

    group_names = {node.attrib.get('Name', '') for node in InputVolumeNode.findall('Block/StosGroup')}
    unknown = [name for name in stos_group_names if name not in group_names]
    if unknown:
        raise NornirUserException(f"CreateVikingXML: StosGroup {', '.join(repr(name) for name in unknown)} "
                                  f"{'is' if len(unknown) == 1 else 'are'} not in the volume; existing StosGroups: "
                                  f"{', '.join(sorted(group_names)) or 'none'}")


def _parse_stos_for_group(InputVolumeNode, OutputVolumeNode, StosMapName: str, StosGroupName: str,
                          missing: list[str] | None = None) -> int:
    """Add a ``StosGroup`` with nested ``stos`` children; returns the number of stos entries added.

    StosMap mappings with no transform in the group are logged as errors and appended to ``missing``.
    """
    num_stos = 0
    UpdateTemplate = "%(mapped)d -> %(control)d"

    # Pre-collect all pending transform records so we can report accurate totals.
    pending: list[tuple] = []
    group_meta: tuple | None = None  # (BlockNode, StosGroup) for zip / Name
    for BlockNode in InputVolumeNode.findall('Block'):
        StosMapNode = BlockNode.GetChildByAttrib("StosMap", 'Name', StosMapName)
        if StosMapNode is None:
            continue

        StosGroup = BlockNode.GetChildByAttrib("StosGroup", "Name", StosGroupName)
        if StosGroup is None:
            prettyoutput.Log("StosGroup %s not found.  No slice-to-slice transforms are being included" % StosGroupName)
            continue

        if group_meta is None:
            group_meta = (BlockNode, StosGroup)

        # A FinalStosMap row of a section with none of this group's registration channels (a CMP-only section kept
        # by SelectBestRegistrationChain, 7322184) has no transform in a TEM group such as Grid32 by design: report
        # it, but it is not a missing transform (Docs RC on 1.7.42: TEMAlign stopped at the Grid32 export).
        unregistrable = _cmp_only_sections(BlockNode, _registration_channel_names(InputVolumeNode, [StosGroupName]))

        for Mapping in StosMapNode.findall('Mapping'):
            for MappedSection in Mapping.Mapped:
                SectionMappingNode = StosGroup.GetChildByAttrib('SectionMappings', 'MappedSectionNumber', MappedSection)
                if SectionMappingNode is None and int(MappedSection) in unregistrable:
                    prettyoutput.Log(f"{StosGroupName} does not register section {int(MappedSection)} "
                                     f"({', '.join(unregistrable[int(MappedSection)])}: no {StosGroupName} channel); "
                                     f"its {StosMapName} row is left out of this group")
                    continue
                if SectionMappingNode is None:
                    pair = UpdateTemplate % {'mapped': int(MappedSection), 'control': int(Mapping.Control)}
                    prettyoutput.LogErr(f"No Section Mapping found in {StosGroupName} for {pair}")
                    if missing is not None:
                        missing.append(f"{StosGroupName}: {pair}")
                    continue

                transform = SectionMappingNode.GetChildByAttrib('Transform', 'ControlSectionNumber', Mapping.Control)
                if transform is None:
                    pair = UpdateTemplate % {'mapped': int(MappedSection), 'control': int(Mapping.Control)}
                    prettyoutput.LogErr(f"No Section Mapping Transform found in {StosGroupName} for {pair}")
                    if missing is not None:
                        missing.append(f"{StosGroupName}: {pair}")
                    continue

                pending.append((BlockNode, StosGroup, transform))

    pending = _drop_missing_stos(pending, StosGroupName)
    if not pending:
        return 0

    assert group_meta is not None
    block_for_zip, stos_group_for_name = group_meta
    group_attribs = {'Name': stos_group_for_name.Name}
    zip_relpath = _write_stos_group_zip(block_for_zip, stos_group_for_name, pending)
    if zip_relpath is not None:
        group_attribs['zip'] = zip_relpath
    # Record which StosMap picked the group's pairs, so readers need not infer it (Docs RC round 42, 2026-12-07).
    group_attribs['StosMap'] = StosMapName
    output_group = ETree.SubElement(OutputVolumeNode, 'StosGroup', group_attribs)

    total_stos = len(pending)
    track_id = f"vikingxml:stos:{StosGroupName}"
    label = f"Stos {StosGroupName}"
    if total_stos:
        report_iterate(track_id, 0, total_stos, label, depth=1)

    try:
        for BlockNode, StosGroup, transform in pending:
            # Basename only: matches zip members at archive root (no subfolders).
            stos_path = os.path.basename(transform.Path)
            pair_label = UpdateTemplate % {
                'mapped': int(transform.SourceSectionNumber),
                'control': int(transform.TargetSectionNumber),
            }
            ETree.SubElement(output_group, 'stos', {
                'controlSection': str(transform.TargetSectionNumber),
                'mappedSection': str(transform.SourceSectionNumber),
                'path': stos_path,
                'pixelspacing': '%g' % StosGroup.Downsample,
                'type': transform.Type,
            })

            prettyoutput.Log(pair_label)
            num_stos += 1
            if total_stos:
                report_iterate(
                    track_id,
                    num_stos,
                    total_stos,
                    label,
                    depth=1,
                    element=pair_label,
                    path=stos_path,
                    section=int(transform.SourceSectionNumber),
                )
    finally:
        if total_stos:
            report_iterate_complete(track_id, total_stos)

    return num_stos


# A CMP-only section (no channel in the registration channel, e.g. RC1's 0, RPC1's 565) is shown on the TEM section
# it was registered to: that section gets a ChannelInfo with its own image, then the CMP section's channels, which
# Viking draws through the CMP section's own slice-to-volume transform (q001252, "registration-control").
# Shape and colors follow RC1's and RPC1's About.xml.
_SELECTED_CHANNEL_ATTRIBS = {'Channel': 'Selected', 'Color': '0xFFFFFF', 'Section': 'Selected'}
_CMP_STAIN_COLORS = {'gaba': '0xFF0000', 'glycine': '0x00FF00', 'glutamate': '0x0000FF', 'agb': '0x0000FF',
                     'taurine': '0xFF8000'}
_CMP_DEFAULT_COLORS = ('0xFF0000', '0x00FF00', '0x0000FF', '0xFFFF00', '0x00FFFF', '0xFF00FF')

# TEM section number -> [(CMP-only section number, [(channel name, exported image name)])]
CmpOverlays = dict[int, list[tuple[int, list[tuple[str, str]]]]]


def _registration_channel_names(InputVolumeNode, stos_group_names: list[str]) -> set[str]:
    """Casefolded control channel names of the exported StosGroups' transforms; ``{'tem'}`` when they record none."""
    names: set[str] = set()
    for block_node in InputVolumeNode.findall('Block'):
        for group_name in stos_group_names:
            group = block_node.GetChildByAttrib('StosGroup', 'Name', group_name)
            if group is None:
                continue
            for transform in group.findall('SectionMappings/Transform'):
                name = transform.attrib.get('ControlChannelName')
                if name:
                    names.add(name.casefold())
    return names or {'tem'}


def _cmp_only_sections(block_node, registration_channels: set[str]) -> dict[int, list[str]]:
    """Sections of the block none of whose channels is a registration channel: number -> channel names."""
    sections: dict[int, list[str]] = {}
    for section in block_node.Sections:
        names = [channel.Name for channel in section.Channels if channel.Name]
        if names and not {name.casefold() for name in names} & registration_channels:
            sections[int(section.Number)] = names
    return sections


def _registration_controls(block_node, mapped_sections: set[int], cmp_sections: set[int]) -> dict[int, list[int]]:
    """For each section in *mapped_sections*, the non-CMP sections a pairwise transform registers it to, best first.

    Reads every StosGroup of the block. Composed slice-to-volume transforms (they carry
    ``ControlToVolumeTransformChecksum``) are skipped: their control is the volume's root section, not the image the
    section was registered to. Controls named by more StosGroups come first, then the nearest section.
    """
    votes: dict[int, dict[int, int]] = {number: {} for number in mapped_sections}
    for group in block_node.StosGroups:
        for mapping in group.SectionMappings:
            mapped = mapping.MappedSectionNumber
            if mapped is None or int(mapped) not in votes:
                continue
            controls = {int(transform.ControlSectionNumber) for transform in mapping.Transforms
                        if 'ControlToVolumeTransformChecksum' not in transform.attrib}
            counts = votes[int(mapped)]
            for control in controls - cmp_sections:
                counts[control] = counts.get(control, 0) + 1
    return {mapped: sorted(counts, key=lambda control: (-counts[control], abs(control - mapped), control))
            for mapped, counts in votes.items()}


def _cmp_channel_images(output_section: ETree.Element, channel_names: list[str]) -> list[tuple[str, str]]:
    """(channel, exported image name) for each channel: its Tileset, else its Pyramid with the most levels."""
    images: list[tuple[str, str]] = []
    for channel in channel_names:
        prefix = channel + '.'
        tilesets = [node.attrib['name'] for node in output_section.findall('Tileset')
                    if node.attrib.get('name', '').startswith(prefix)]
        if tilesets:
            images.append((channel, tilesets[0]))
            continue
        pyramids = [node for node in output_section.findall('Pyramid') if node.attrib.get('Name', '').startswith(prefix)]
        if pyramids:
            best = max(pyramids, key=lambda node: len(node.findall('Level')))
            images.append((channel, best.attrib['Name']))
    return images


def PlanCmpOverlays(InputVolumeNode, OutputVolumeNode: ETree.Element, StosMapName: str | None,
                    StosGroupName: str | list[str] | None) -> CmpOverlays:
    """Log one line per CMP-only section and return the ChannelInfo entries to add to the TEM sections showing them.

    A CMP-only section is shown on the TEM section it was registered to when it has a slice-to-volume transform in
    the export; one without is listed with a warning and not shown (q001252).
    """
    logger = logging.getLogger(__name__)
    registration_channels = _registration_channel_names(InputVolumeNode, _normalize_stos_group_names(StosGroupName))
    registered = {int(stos.attrib['mappedSection']) for stos in OutputVolumeNode.iter('stos')}
    output_sections = {int(node.attrib['Number']): node for node in OutputVolumeNode.iter('Section')}
    in_map = f" in StosMap '{StosMapName}'" if StosMapName else " (no StosMap exported)"

    overlays: CmpOverlays = {}
    for block_node in InputVolumeNode.findall('Block'):
        cmp_sections = _cmp_only_sections(block_node, registration_channels)
        if not cmp_sections:
            continue
        mapped = {number for number in cmp_sections if number in registered}
        controls = _registration_controls(block_node, mapped, set(cmp_sections)) if mapped else {}
        for number, channels in sorted(cmp_sections.items()):
            label = f"CreateVikingXML: CMP section {number} ({', '.join(channels)})"
            if number not in registered:
                # Expected after TEMAlign on a volume with CMP sections; say the next step so it doesn't read as a
                # fault (Docs RC, 1.7.43).
                logger.warning(f"{label}: not registered yet (no slice-to-volume transform{in_map}); not shown on a "
                               "TEM section. Expected after TEMAlign: run CMPIntoTEMAlign -start-at CopyStosGroup to "
                               "register it")
                continue
            candidates = [control for control in controls.get(number, []) if control in output_sections]
            if not candidates:
                logger.warning(f"{label}: registered, but no StosGroup registers it to a TEM section; not shown on a "
                               "TEM section")
                continue
            images = _cmp_channel_images(output_sections[number], channels)
            if not images:
                logger.warning(f"{label}: no exported Tileset or Pyramid; not shown on a TEM section")
                continue
            control = candidates[0]
            others = f" (also registered to {', '.join(str(c) for c in candidates[1:])})" if len(candidates) > 1 else ""
            logger.info(f"{label}: shown on TEM section {control}{others}")
            overlays.setdefault(control, []).append((number, images))
    return overlays


def _cmp_channel_info(cmp_list: list[tuple[int, list[tuple[str, str]]]]) -> ETree.Element:
    """ChannelInfo for a TEM section: the selected image in white, then each CMP image from its fixed section.

    Known stains keep RC1's colors; the others take the first unused of red, green, blue, yellow, cyan, magenta.
    """
    entries = [(number, channel, image) for number, images in cmp_list for channel, image in images]
    colors: list[str | None] = [_CMP_STAIN_COLORS.get(channel.casefold()) for _, channel, _ in entries]
    used = {color for color in colors if color is not None}
    spare = [color for color in _CMP_DEFAULT_COLORS if color not in used]
    for index, color in enumerate(colors):
        if color is None:
            colors[index] = spare.pop(0) if spare else '0xFFFFFF'

    info = ETree.Element('ChannelInfo')
    ETree.SubElement(info, 'Channel', _SELECTED_CHANNEL_ATTRIBS)
    for (number, _channel, image), color in zip(entries, colors):
        ETree.SubElement(info, 'Channel', {'Channel': image, 'Color': str(color), 'Section': f'{number:04d}'})
    return info


def ApplyCmpOverlays(volume_xml_path: str, overlays: CmpOverlays) -> None:
    """Add each planned ChannelInfo to its TEM section in the written .VikingXML.

    A section that already has a ChannelInfo (from About.xml) keeps it: About.xml wins.
    """
    if not overlays:
        return
    logger = logging.getLogger(__name__)
    tree = ETree.parse(volume_xml_path)
    sections = {node.attrib.get('Number'): node for node in tree.getroot().iter('Section')}
    changed = False
    for control, cmp_list in sorted(overlays.items()):
        section = sections.get(str(control))
        if section is None:
            continue
        shown = ', '.join(str(number) for number, _ in cmp_list)
        if section.find('ChannelInfo') is not None:
            logger.info(f"CreateVikingXML: TEM section {control} keeps its About.xml ChannelInfo; CMP section {shown} "
                        "not added to it")
            continue
        section.insert(0, _cmp_channel_info(cmp_list))
        changed = True

    if changed:
        ETree.indent(tree, space='  ')
        tree.write(volume_xml_path, encoding='utf-8', xml_declaration=True)


def _attribute_key(element: ETree.Element, name: str) -> str | None:
    """The key of *element*'s attribute named *name*, compared case-insensitively as Viking does, or None."""
    folded = name.casefold()
    return next((key for key in element.attrib if key.casefold() == folded), None)


def _section_image_names(section: ETree.Element) -> set[str]:
    """The names Viking knows a section's images by: each Tileset's ``name`` and each Pyramid's ``Name``."""
    names = {node.attrib.get('name', '') for node in section.findall('Tileset')}
    names |= {node.attrib.get('Name', '') for node in section.findall('Pyramid')}
    names.discard('')
    return names


def _filter_images(section: ETree.Element, filter_name: str) -> dict[str, str]:
    """Channel -> exported image name of each channel of *section* with a filter named *filter_name*.

    The channel's Tileset ``<channel>.<filter>`` when it has one, else its Pyramid ``<channel>.<filter>.Pyramid``.
    """
    images: dict[str, str] = {}
    for node in section.findall('Tileset'):
        name = node.attrib.get('name', '')
        channel, dot, rest = name.partition('.')
        if dot and rest == filter_name:
            images.setdefault(channel, name)
    for node in section.findall('Pyramid'):
        name = node.attrib.get('Name', '')
        if not name.endswith('.Pyramid'):
            continue
        channel, dot, rest = name[:-len('.Pyramid')].partition('.')
        if dot and rest == filter_name:
            images.setdefault(channel, name)
    return images


def MapFilterOnlyChannelNames(volume_xml_path: str) -> None:
    """Rename ChannelInfo channels that name only a filter to that section's ``<channel>.<filter>`` image (q001262).

    Exports before ``<channel>.<filter>`` names called a section's images by filter alone, and About.xml files
    written then (RPC1's) still say e.g. ``Channel="InvertedLeveledShadingCorrected"``, which matches no image now.
    A name that is an image of the section the entry shows is kept. A filter that only one channel of that section
    has is mapped to it; a filter several channels have is left alone with a warning, since picking one could show
    the wrong stain. ``Above``/``Below`` entries and sections not in the export are not checked.
    """
    logger = logging.getLogger(__name__)
    tree = ETree.parse(volume_xml_path)
    sections: dict[int, ETree.Element] = {}
    for node in tree.getroot().iter('Section'):
        try:
            sections[int(node.attrib.get('Number', ''))] = node
        except ValueError:
            continue

    changed = False
    for number, section in sorted(sections.items()):
        for entry in section.findall('ChannelInfo/Channel'):
            channel_key = _attribute_key(entry, 'Channel')
            if channel_key is None:
                continue
            name = entry.attrib[channel_key]
            if not name or name.casefold() == 'selected':
                continue
            section_key = _attribute_key(entry, 'Section')
            shown = entry.attrib[section_key] if section_key else 'Selected'
            if shown.casefold() == 'selected':
                shown_number = number
            else:
                try:
                    shown_number = int(shown)
                except ValueError:
                    continue  # Above / Below: depends on the reference section Viking shows
            shown_section = sections.get(shown_number)
            if shown_section is None or name in _section_image_names(shown_section):
                continue

            label = f"CreateVikingXML: section {number} ChannelInfo channel '{name}' (section {shown_number})"
            images = _filter_images(shown_section, name)
            if len(images) == 1:
                image = next(iter(images.values()))
                entry.set(channel_key, image)
                changed = True
                logger.info(f"{label}: names only a filter; mapped to image '{image}'")
            elif images:
                logger.warning(f"{label}: names only a filter that channels {', '.join(sorted(images))} all have; "
                               f"left unmapped, Viking finds no image. Name one of "
                               f"{', '.join(images[c] for c in sorted(images))} in About.xml")
            else:
                logger.warning(f"{label}: matches no image or filter of section {shown_number}; Viking finds no image")

    if changed:
        ETree.indent(tree, space='  ')
        tree.write(volume_xml_path, encoding='utf-8', xml_declaration=True)


def ParseSections(InputVolumeNode, OutputVolumeNode):
    """Parse all sections from the volume and add them under a ``Sections`` wrapper."""
    sections_parent = ETree.SubElement(OutputVolumeNode, 'Sections')

    section_jobs: list[tuple[str, object]] = []
    prettyoutput.Log("Adding Sections\n")
    for BlockNode in InputVolumeNode.findall('Block'):
        for SectionNode in BlockNode.Sections:
            OutputSectionNode = sections_parent.find("Section[@Number='%d']" % SectionNode.Number)
            assert (OutputSectionNode is None)
            prettyoutput.Log('Queue %g' % SectionNode.Number)
            section_jobs.append((BlockNode.Path, SectionNode))

    mosaic_summaries = _load_mosaic_summaries(SectionNode for _, SectionNode in section_jobs)

    total_sections = len(section_jobs)
    completed_sections = 0
    sections_label = "Sections"
    sections_track_id = "vikingxml:sections"
    if total_sections:
        report_iterate(sections_track_id, 0, total_sections, sections_label, depth=0)

    try:
        for BlockPath, SectionNode in section_jobs:
            section_id = str(SectionNode.Number)
            prettyoutput.Log('%s' % section_id)
            report_iterate(
                sections_track_id,
                completed_sections,
                total_sections,
                sections_label,
                depth=0,
                section=section_id,
                element=section_id,
            )

            OutputSectionNode = ParseSection(BlockPath, SectionNode, mosaic_summaries)
            sections_parent.append(OutputSectionNode)

            completed_sections += 1
            report_iterate(
                sections_track_id,
                completed_sections,
                total_sections,
                sections_label,
                depth=0,
                section=section_id,
                element=section_id,
            )
    finally:
        if total_sections:
            report_iterate_complete(sections_track_id, total_sections)

    AllSectionNodes = list(sections_parent.findall('Section'))
    OutputVolumeNode.attrib['num_sections'] = str(len(AllSectionNodes))


def _mosaic_summary(path: str) -> MosaicSummary | None:
    """Image count and first tile name of a .mosaic file, or None when it cannot be loaded."""
    mFile = mosaicfile.MosaicFile.Load(path)
    if mFile is None:
        return None

    return mFile.NumberOfImages, next(iter(mFile.ImageToTransformString), None)


def _load_mosaic_summaries(sections, max_workers: int = link_prefetch.DEFAULT_MAX_WORKERS) -> dict[str, MosaicSummary | None]:
    """Summaries of every section transform's .mosaic file, read on a bounded thread pool."""
    paths = sorted({transform.FullPath for section in sections for channel in section.Channels
                    for transform in channel.findall('Transform')})
    if not paths:
        return {}

    with nornir_pools.InstrumentedThreadPoolExecutor('vikingxml-mosaics', max_workers=min(max_workers, len(paths)),
                                                     thread_name_prefix='vikingxml-mosaics') as pool:
        return dict(zip(paths, pool.map(_mosaic_summary, paths)))


def ParseSection(BlockPath, SectionNode, mosaic_summaries: dict[str, MosaicSummary | None] | None = None):
    # Create a section node, or create on if it doesn't exist
    OutputSectionNode = ETree.Element('Section', {'Number': str(SectionNode.Number),
                                                  'Path': os.path.join(BlockPath, SectionNode.Path),
                                                  'Name': SectionNode.Name})

    ParseChannels(SectionNode, OutputSectionNode, mosaic_summaries)

    NotesNodes = SectionNode.findall('Notes')
    for NoteNode in NotesNodes:
        # Copy over Notes elements verbatim
        OutputSectionNode.append(NoteNode.Copy())

    return OutputSectionNode


def ParseChannels(SectionNode, OutputSectionNode, mosaic_summaries: dict[str, MosaicSummary | None] | None = None):
    """Parse channels for a section; publishes nested ``vikingxml:channels`` progress."""
    channels = list(SectionNode.Channels)
    total_channels = len(channels)
    channels_track_id = "vikingxml:channels"
    section_number = SectionNode.Number

    if total_channels:
        report_iterate(
            channels_track_id,
            0,
            total_channels,
            "Channels",
            depth=1,
            section=section_number,
        )

    completed_channels = 0
    try:
        for ChannelNode in channels:
            channel_name = getattr(ChannelNode, "Name", None) or "channel"
            report_iterate(
                channels_track_id,
                completed_channels,
                total_channels,
                f"Channel {channel_name}",
                depth=1,
                section=section_number,
                element=channel_name,
            )

            ScaleNode = ChannelNode.find('Scale')

            transforms = list(ChannelNode.findall('Transform'))
            use_for_volume = _use_for_volume_transforms(SectionNode, ChannelNode, transforms)
            for TransformNode in transforms:
                OutputTransformNode = ParseTransform(TransformNode, OutputSectionNode, mosaic_summaries,
                                                     UseForVolume=use_for_volume(TransformNode))
                if not OutputTransformNode is None:
                    OutputTransformNode.attrib['Path'] = os.path.join(ChannelNode.Path, OutputTransformNode.attrib['Path'])

            for FilterNode in ChannelNode.Filters:
                for tilepyramid in FilterNode.findall('TilePyramid'):
                    OutputPyramidNode = ParsePyramidNode(FilterNode, tilepyramid, OutputSectionNode)
                    OutputPyramidNode.attrib['Path'] = os.path.join(ChannelNode.Path, FilterNode.Path,
                                                                    OutputPyramidNode.attrib['Path'])
                    if ScaleNode is not None:
                        AddScaleData(OutputPyramidNode, ScaleNode.X.UnitsOfMeasure, ScaleNode.X.UnitsPerPixel)
                for tileset in FilterNode.findall('Tileset'):
                    OutputTilesetNode = ParseTilesetNode(FilterNode, tileset, OutputSectionNode)
                    OutputTilesetNode.attrib['path'] = os.path.join(ChannelNode.Path, FilterNode.Path,
                                                                    OutputTilesetNode.attrib['path'])
                    if ScaleNode is not None:
                        AddScaleData(OutputTilesetNode, ScaleNode.X.UnitsOfMeasure, ScaleNode.X.UnitsPerPixel)
                    prettyoutput.Log("Tileset found for section " + str(SectionNode.Number))

            for NoteNode in ChannelNode.findall('Notes'):
                # Copy over Notes elements verbatim
                OutputNotesNode = ETree.SubElement(OutputSectionNode, 'Notes')
                OutputNotesNode.text = NoteNode.text

            completed_channels += 1
            report_iterate(
                channels_track_id,
                completed_channels,
                total_channels,
                f"Channel {channel_name}",
                depth=1,
                section=section_number,
                element=channel_name,
            )
    finally:
        if total_channels:
            report_iterate_complete(channels_track_id, total_channels)


def _legacy_use_for_volume(TransformNode) -> bool:
    """The rule before q001168: every transform whose name contains "grid" (any case) is marked for the volume."""
    return 'grid' in TransformNode.Name.lower()


def _use_for_volume_transforms(SectionNode, ChannelNode, transforms: list) -> Callable[[Any], bool]:
    """Choose the channel's transforms that get ``UseForVolume="true"`` in the VikingXML (James, q001168 "assembled").

    Viking reads ``UseForVolume`` per section: the last transform marked true becomes the section's default
    (``DefaultPyramidTransform``); with none marked it uses the first transform listed. It keeps the first transform of
    each name. So exactly the transform the channel's assembled tiles were built from is marked: a transform whose
    Name and Checksum equal a Tileset's ``InputTransform`` and ``InputTransformChecksum``. That leaves out trial
    transforms (``GridX...``) and picks the right one of two ``Grid`` nodes.

    When the tilesets cannot decide, the pre-q001168 rule (name contains "grid") is kept, logged, because "none
    marked" would make Viking fall back to the first transform listed, usually ``Stage``:

    - no Tileset (pyramid-only channel) or no Tileset recording its input transform (tilesets imported or built
      before AssembleTiles recorded it, e.g. RC1): INFO;
    - a Tileset whose recorded transform matches no transform node (stale tiles): WARNING.

    Only the Tileset metadata ParseChannels already loads is read; no transform file is checksummed here.
    """
    logger = logging.getLogger(__name__)
    where = f"section {SectionNode.Number} channel {ChannelNode.Name}"
    records = {(tileset.InputTransform, tileset.InputTransformChecksum)
               for FilterNode in ChannelNode.Filters for tileset in FilterNode.findall('Tileset')
               if tileset.InputTransform is not None and tileset.InputTransformChecksum is not None}
    if not records:
        if transforms:
            logger.info(f"CreateVikingXML: {where} has no Tileset recording its input transform; "
                        "UseForVolume marks the transforms named *grid*")
        return _legacy_use_for_volume

    def is_assembled(TransformNode) -> bool:
        return (TransformNode.Name, TransformNode.attrib.get('Checksum')) in records

    assembled = [transform for transform in transforms if is_assembled(transform)]
    if not assembled:
        logger.warning(f"CreateVikingXML: {where}: the Tileset was built from "
                       f"{', '.join(sorted(f'{name} ({checksum})' for name, checksum in records))}, which matches no "
                       "transform; rebuild it with AssembleTiles. UseForVolume marks the transforms named *grid*")
        return _legacy_use_for_volume
    if len({transform.Name for transform in assembled}) > 1:
        logger.warning(f"CreateVikingXML: {where}: its Tilesets were built from different transforms "
                       f"({', '.join(transform.Name for transform in assembled)}); Viking uses the last one listed")
    return is_assembled


def ParseTransform(TransformNode, OutputSectionNode, mosaic_summaries: dict[str, MosaicSummary | None] | None = None,
                   UseForVolume: bool | None = None):
    """Add a section's ``<Transform>`` to the VikingXML; ``UseForVolume`` None applies the pre-q001168 name rule."""
    if mosaic_summaries is not None and TransformNode.FullPath in mosaic_summaries:
        summary = mosaic_summaries[TransformNode.FullPath]
    else:
        summary = _mosaic_summary(TransformNode.FullPath)

    if (summary is None):
        prettyoutput.LogErr("Unable to load transform: " + TransformNode.FullPath)
        return

    (number_of_images, TileFileName) = summary
    if (number_of_images < 1):
        prettyoutput.LogErr("Not including empty .mosaic file")
        return

    # Figure out what the tile prefix and postfix are for this mosaic file by extrapolating from the first tile filename

    # Figure out prefix and postfix parts of filenames
    parts = TileFileName.split('.')

    Postfix = parts[len(parts) - 1]

    # Two conventions are commonly used Section#.Tile#.png or Tile#.png
    if (len(parts) == 3):
        Prefix = parts[0]
    else:
        Prefix = ''

    if UseForVolume is None:
        UseForVolume = _legacy_use_for_volume(TransformNode)

    # Viking needs the transform names to be consistent, and if transforms are built with different spacings, for TEM and CMP, Viking can't display
    # So we simplify the transform name
    TransformName = TransformNode.Name

    return ETree.SubElement(OutputSectionNode, 'Transform', {'FilePostfix': Postfix,
                                                             'FilePrefix': Prefix,
                                                             'Path': TransformNode.Path,
                                                             'Name': TransformName,
                                                             'UseForVolume': 'true' if UseForVolume else 'false'})


def ParsePyramidNode(FilterNode, InputPyramidNode, OutputSectionNode):
    OutputPyramidNode = ETree.SubElement(OutputSectionNode, 'Pyramid', {
        'Path': InputPyramidNode.Path,
        'Name': FilterNode.Parent.Name + "." + FilterNode.Name + ".Pyramid",
        'LevelFormat': InputPyramidNode.LevelFormat})

    for LevelNode in InputPyramidNode.Levels:
        output_level = ETree.SubElement(OutputPyramidNode, 'Level', {'Path': LevelNode.Path,
                                                                     'Downsample': '%g' % LevelNode.Downsample})
        _CopyCrushLevel(LevelNode, output_level)

    if AddCrushDisplayData(OutputPyramidNode, FilterNode, FilterNode.attrib):
        _CopyCrushLevelRule(InputPyramidNode, OutputPyramidNode)
    return OutputPyramidNode


def ParseTilesetNode(FilterNode, InputTilesetNode, OutputSectionNode):
    OutputTilesetNode = ETree.SubElement(OutputSectionNode, 'Tileset', {
        'path': InputTilesetNode.Path,
        'name': FilterNode.Parent.Name + "." + FilterNode.Name,
        'TileXDim': str(InputTilesetNode.TileXDim),
        'TileYDim': str(InputTilesetNode.TileYDim),
        'FilePrefix': InputTilesetNode.FilePrefix,
        'FilePostfix': InputTilesetNode.FilePostfix,
        'CoordFormat': InputTilesetNode.CoordFormat})

    for LevelNode in InputTilesetNode.Levels:
        output_level = ETree.SubElement(OutputTilesetNode, 'Level', {'path': LevelNode.Path,
                                                                     'Downsample': '%g' % LevelNode.Downsample,
                                                                     'GridDimX': str(LevelNode.GridDimX),
                                                                     'GridDimY': str(LevelNode.GridDimY)})
        _CopyCrushLevel(LevelNode, output_level)

    # The tileset's own Crush* attributes say its tiles hold codes (AssembleTiles records them); a crushed filter's
    # tileset without them was assembled before codes were kept (stretched per tile) and is exported as before.
    if (CrushParams.from_attributes(FilterNode.attrib) is not None
            and CrushParams.from_attributes(InputTilesetNode.attrib) is None):
        prettyoutput.LogErr(f"Tileset {InputTilesetNode.FullPath} of crushed filter {FilterNode.Name} holds no codes; "
                            "rebuild it with AssembleTiles to display it as crushed")
    elif AddCrushDisplayData(OutputTilesetNode, FilterNode, InputTilesetNode.attrib):
        _CopyCrushLevelRule(InputTilesetNode, OutputTilesetNode)
    return OutputTilesetNode


def _CopyCrushLevel(InputLevelNode, OutputLevelNode: ETree.Element) -> None:
    """Copy a coarse level's own quantization (``CrushStep``, ``CrushOffset``; see ``crushlevels``) to VikingXML."""
    for name in (crushlevels.LEVEL_STEP_ATTRIB, crushlevels.LEVEL_OFFSET_ATTRIB):
        value = InputLevelNode.attrib.get(name)
        if value is not None:
            OutputLevelNode.attrib[name] = value


def _CopyCrushLevelRule(InputNode, OutputNode: ETree.Element) -> None:
    """Copy ``CrushLevelRule`` from a crushed pyramid or tileset: its levels coarser than 1 carry their own step."""
    if crushlevels.has_rule(InputNode):
        OutputNode.attrib[noise_crush.LEVEL_RULE_ATTRIB] = str(noise_crush.LEVEL_RULE)


#: Crush attributes copied to a crushed <Pyramid>/<Tileset> so Viking can expand the codes in its shader.
_VIKING_CRUSH_ATTRIBUTES = ('CrushVersion', 'CrushStep', 'CrushOffset', 'CrushBits')
_VIKING_CRUSH_DISPLAY_ATTRIBUTES = ('CrushDisplayMin', 'CrushDisplayMax')


def AddCrushDisplayData(OutputNode: ETree.Element, FilterNode, crush_attrib) -> bool:
    """Add crush and display metadata to a VikingXML <Pyramid>/<Tileset> whose tiles hold crushed codes.

    ``crush_attrib`` holds the node's crush parameters (the filter's for a pyramid, the tileset's own for a tileset).
    Adds ``CrushVersion``, ``CrushStep``, ``CrushOffset``, ``CrushBits``, the filter's ``CrushDisplayMin/Max`` and a
    ``<CodeHistogram Bins="N">`` child with the filter's code histogram. Returns False, adding nothing, for
    uncrushed (legacy) data.
    """
    params = CrushParams.from_attributes(crush_attrib)
    if params is None:
        return False

    params_attrib = params.to_attributes()
    for name in _VIKING_CRUSH_ATTRIBUTES:
        OutputNode.attrib[name] = params_attrib[name]
    display = FilterNode.CrushDisplayRange
    if display is not None:
        for (name, value) in zip(_VIKING_CRUSH_DISPLAY_ATTRIBUTES, display):
            OutputNode.attrib[name] = f'{value:g}'

    counts = FilterNode.CodeHistogram
    if counts is not None and len(counts) == params.max_code + 1:
        output_histogram = ETree.SubElement(OutputNode, CodeHistogramNode.TAG, {'Bins': str(len(counts))})
        output_histogram.text = CodeHistogramNode.FormatCounts(counts)
    return True


# Merge the created VolumeXML with the general definitions in about.XML
def MergeAboutXML(volumeXML, aboutXML):
    import xml.dom.minidom

    prettyoutput.Log('MergeAboutXML ' + str(volumeXML) + ' ' + str(aboutXML))
    if not os.path.exists(volumeXML):
        return
    if not os.path.exists(aboutXML):
        return

    aboutDom = xml.dom.minidom.parse(aboutXML)
    volumeDom = xml.dom.minidom.parse(volumeXML)

    # Figure out which elements are contained in the about dom which need to be injected into the volumeXML
    # If element names match, attributes are added which are missing from the volumeXML.
    # If element names do not match, they are injected into the volumeXML at the appropriate level

    aboutNode = aboutDom.documentElement
    volumeNode = volumeDom.documentElement

    Url = None
    # Volume path is a special case so we append the path to the host name
    if (volumeNode is not None and aboutNode is not None
            and volumeNode.nodeName == "Volume" and aboutNode.nodeName == "Volume"):
        baseVolumeDir = os.path.dirname(volumeXML)
        baseAboutDir = os.path.dirname(aboutXML)
        relPath = baseVolumeDir.replace(baseAboutDir, '')
        prettyoutput.Log("Relative path: " + relPath)
        Url = UpdateVolumePath(volumeNode, aboutNode, relPath)

    # A root that does not match skips the whole About.xml except its host; that was silent (Docs RC, 2026-12-06).
    mismatched = _MismatchedAttributes(volumeNode, aboutNode)
    if aboutNode.nodeName != volumeNode.nodeName:
        logging.getLogger(__name__).warning(
            f"{aboutXML}: root element <{aboutNode.nodeName}> is not <{volumeNode.nodeName}>; skipped its contents")
    elif mismatched:
        shown = ', '.join(f'{name}="{aboutNode.getAttribute(name)}" (export has "{volumeNode.getAttribute(name)}")'
                          for name in mismatched)
        logging.getLogger(__name__).warning(
            f"{aboutXML}: {shown} does not match the export; skipped its other attributes and child elements "
            "(only the host was applied)")
    MergeElements(volumeNode, aboutNode)

    prettyoutput.Log("")

    with open(volumeXML, "w", encoding="utf-8") as xmlFile:
        volumeDom.writexml(xmlFile, addindent="  ", newl="\n")

    return Url


def MergeElements(volumeNode, aboutNode):
    if (ElementsEqual(volumeNode, aboutNode)):
        CopyNewAttributes(volumeNode, aboutNode)
        MergeChildren(volumeNode, aboutNode)


# Both arguments should be matching elements
def MergeChildren(volumeParent, aboutParent):
    aboutElement = aboutParent.firstChild
    while (aboutElement is not None):
        if (aboutElement.nodeName is None):
            break

        # Direct children only: getElementsByTagName searched every descendant, so an About.xml <Scale> under
        # <Volume> was merged into the Scale of each nested Pyramid and Tileset (Docs RC, 2026-12-06).
        volumeElements = [child for child in volumeParent.childNodes
                          if child.nodeType == child.ELEMENT_NODE and child.nodeName == aboutElement.nodeName]
        # The export lists its <Section> elements in a <Sections> container, while About.xml writes them directly
        # under <Volume>: match those inside the container (RC1's per-section ChannelInfo, lost in 1.7.39).
        containers = [child for child in volumeParent.childNodes
                      if child.nodeType == child.ELEMENT_NODE and child.nodeName == aboutElement.nodeName + 's']
        if len(volumeElements) == 0 and containers:
            volumeElements = [item for container in containers for item in container.childNodes
                              if item.nodeType == item.ELEMENT_NODE and item.nodeName == aboutElement.nodeName]
            matched = [element for element in volumeElements if ElementsEqual(element, aboutElement)]
            if not matched:
                logging.getLogger(__name__).warning(
                    f"About.xml <{aboutElement.nodeName}> {_DescribeAttributes(aboutElement)} matches no "
                    f"<{aboutElement.nodeName}> of the export; skipped")
            for volElement in matched:
                MergeElements(volElement, aboutElement)
        # The volume doesn't have any elements like this.  Add them
        elif len(volumeElements) == 0:
            newNode = aboutElement.cloneNode(True)
            prettyoutput.Log('NewNode' + newNode.toxml())
            volumeParent.insertBefore(newNode, volumeParent.firstChild)
        else:
            for volElement in volumeElements:
                MergeElements(volElement, aboutElement)

        aboutElement = aboutElement.nextSibling


def _DescribeAttributes(element) -> str:
    """An element's attributes as ``name="value"`` text for a log line."""
    if not element.hasAttributes():
        return ''
    return ' '.join(f'{name}="{value}"' for name, value in element.attributes.items())


def _AttributesByName(element) -> dict[str, str]:
    """An element's attributes keyed by casefolded name: About.xml writes ``number=``, the export ``Number=``."""
    if not element.hasAttributes():
        return {}
    return {name.casefold(): value for name, value in element.attributes.items()}


def _SameSectionNumber(volume_number: str, about_number: str) -> bool:
    """Section numbers compare as integers ("0" and "0000" are one section), else as text."""
    try:
        return int(volume_number) == int(about_number)
    except ValueError:
        return volume_number.strip() == about_number.strip()


def _MismatchedAttributes(volumeElement, aboutElement) -> list[str]:
    """Names of the attributes both elements have (names compared case-insensitively), with different values."""
    if not aboutElement.hasAttributes():
        return []
    volume_attribs = _AttributesByName(volumeElement)
    return [name for name, value in aboutElement.attributes.items()
            if name.casefold() in volume_attribs and volume_attribs[name.casefold()] != value]


def ElementsEqual(volumeElement, aboutElement):
    """Return true if the elements have the same tag, and the attributes found in both have the same value.

    Attribute names compare case-insensitively. Two Sections that both have a number match on it alone: About.xml's
    name and path are not the export's (RC1 writes name="0", path="0030"; the export Name="0000", Path="TEM\\0030").
    Matching names case-sensitively found no attribute in common, so every About.xml Section matched every exported
    Section and RC1's section 0 ChannelInfo reached all of them.
    """
    if aboutElement.nodeName != volumeElement.nodeName:
        return False

    volume_attribs = _AttributesByName(volumeElement)
    about_attribs = _AttributesByName(aboutElement)
    if aboutElement.nodeName == 'Section' and 'number' in volume_attribs and 'number' in about_attribs:
        return _SameSectionNumber(volume_attribs['number'], about_attribs['number'])

    return all(volume_attribs[name] == value for name, value in about_attribs.items() if name in volume_attribs)


def CopyNewAttributes(volumeElement, aboutElement):
    """Copy the attributes the volumeElement lacks (names compared case-insensitively) from the aboutElement.

    Case-insensitive so About.xml's name="0" is not added beside the export's Name="0000".
    """
    if not aboutElement.hasAttributes():
        return

    volume_names = set(_AttributesByName(volumeElement))
    for name, value in aboutElement.attributes.items():
        if name.casefold() not in volume_names:
            volumeElement.setAttribute(name, value)
            volume_names.add(name.casefold())


def UpdateVolumePath(volumeElement, aboutElement, relPath):
    """
    Special case for updating the root element Volume path

    A ``host`` is joined with the volume's path below the About.xml. Without a host, an About.xml ``path`` is the
    volume URL as given: it was copied into the file but not returned, so "has no volume path" was logged and a
    previous export's path overwrote it (Docs RC, 2026-12-06). Returns the URL set, or None.
    """
    if not aboutElement.hasAttributes():
        return

    if (len(relPath) > 0):
        relPath = relPath.lstrip('\\')
        relPath = relPath.lstrip('/')

    attributeMap = aboutElement.attributes
    for i in range(0, attributeMap.length):
        attribute = attributeMap.item(i)

        if (attribute.name == "host"):
            PathURL = url_join(attribute.value, relPath)
            volumeElement.setAttribute("path", PathURL)
            return PathURL

    for name, value in attributeMap.items():
        if name.lower() == 'path' and value:
            volumeElement.setAttribute(name, value)
            return value


def url_join(*args):
    """Join any arbitrary strings into a forward-slash delimited list.
    Do not strip leading / from first element, nor trailing / from last element."""
    if len(args) == 0:
        return ""

    if len(args) == 1:
        return str(args[0])

    else:
        args = [str(arg).replace("\\", "/") for arg in args]

        work = [args[0]]
        for arg in args[1:]:
            if arg.startswith("/"):
                work.append(arg[1:])
            else:
                work.append(arg)

        joined = functools.reduce(os.path.join, work)

    return joined.replace("\\", "/")


if __name__ == '__main__':
    CreateXMLIndex('D:/Data/RC2_Mini_Pipeline')

    pass
