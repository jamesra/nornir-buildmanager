"""
Created on Apr 9, 2019

@author: u0490822
"""
from __future__ import annotations

import collections
import enum
import errno
import json
import math
import os
import struct
import sys
import tempfile
from collections.abc import Callable, Sequence

from PIL import Image
import PIL.Image
from typing import Literal

import numpy
import numpy as np
from numpy.typing import DTypeLike, NDArray

import nornir_pools
import nornir_buildmanager.importers.serialem_utils as serialem_utils
import nornir_buildmanager.importers.shared as shared
from nornir_buildmanager.importers import source_staging
from nornir_buildmanager.volumemanager import *
import nornir_imageregistration
from nornir_imageregistration import noise_crush, tile_shading
from nornir_imageregistration.core import _core as _image_core
from nornir_imageregistration.noise_crush import CrushParams
from nornir_shared.files import OutdatedFile, RemoveOutdatedFile
import nornir_shared.files as files
from nornir_shared.histogram import *
from nornir_shared.images import *
from . import GetFileNameForTileNumber
from nornir_buildmanager import NornirUserException
from nornir_buildmanager.operations import tilegains


def Import(VolumeElement: VolumeNode, ImportPath: str, extension: str | None = None, *args, **kwargs):
    """Import the specified directory into the volume"""

    if extension is None:
        extension = 'mrc'

    MinCutoff = float(kwargs.get('Min'))  # type: ignore[arg-type]
    MaxCutoff = float(kwargs.get('Max'))  # type: ignore[arg-type]
    ContrastCutoffs = (MinCutoff, MaxCutoff)

    if not os.path.exists(ImportPath):
        raise ValueError(f"Import directory not found: {ImportPath}")

    CameraBpp = kwargs['CameraBpp'] if 'CameraBpp' in kwargs else None
    NoCrush = bool(kwargs.get('NoCrush', False))
    CameraBpp = shared.CameraBppForImport(CameraBpp, NoCrush)
    CrushK = kwargs.get('CrushK', None)
    CropTo = shared.CropToForImport(kwargs.get('CropTo', None))

    FlipList = nornir_buildmanager.importers.GetFlipList(ImportPath)
    histogramFilename = os.path.join(ImportPath, nornir_buildmanager.importers.DefaultHistogramFilename)
    ContrastMap = nornir_buildmanager.importers.LoadOrCreateHistogramCutoffs(
        histogramFilename, tolerated_errnos=(errno.EROFS, errno.EACCES))

    matches = files.RecurseSubdirectoriesGenerator(ImportPath, RequiredFiles="*." + extension, ExcludeNames=[],
                                                   ExcludedDownsampleLevels=[])
    # Two MRCs that parse to one section number would both write into that section and leave it
    # mixing acquisitions (RC1: "0347.mrc" and "0347 2.mrc"), so keep one per section. A list of
    # paths, not of images.
    found_paths = [os.path.join(path, f) for (path, foundfiles) in matches for f in (foundfiles or [])]
    selected_paths = shared.SelectOneFilePerSection(found_paths)
    # Renamed before the prefetcher starts reading, so every MRC in a renamed folder is read from its new path.
    selected_paths = serialem_utils.GetPathsWithoutSpaces(selected_paths)
    written_filters: set[str] = set()
    # Copy the next MRCs to local disk while the current one exports (source_staging); pixel reads use the copy.
    with source_staging.SourcePrefetcher(selected_paths, validate=MRCFile.HealthProblem,
                                         already_done=lambda p: _SectionTilesExported(VolumeElement.FullPath, p)) as staging:
        for file_fullpath in selected_paths:
            prettyoutput.CurseString("MRCImport", f"Importing {file_fullpath}")
            problem = MRCFile.HealthProblem(file_fullpath)
            if problem is not None:
                # Skip it rather than fail mid-export and leave a partial section.
                prettyoutput.LogErr(f"UNHEALTHY {file_fullpath}: {problem}; section skipped")
                staging.release(file_fullpath)
                continue
            try:
                yield from MRCImport.ToMosaic(VolumeElement,
                                              mrc_fullpath=file_fullpath,
                                              ContrastCutoffs=ContrastCutoffs,
                                              FlipList=FlipList,
                                              CameraBpp=CameraBpp,
                                              ContrastMap=ContrastMap,
                                              NoCrush=NoCrush,
                                              CrushK=CrushK,
                                              CropTo=CropTo,
                                              read_path=lambda p=file_fullpath: staging.acquire(p),
                                              written_filters=written_filters,
                                              )
            finally:
                staging.release(file_fullpath)

    nornir_pools.ReleaseStagePools()
    for line in BuildScriptSummary(written_filters):
        prettyoutput.Log(line)


def BuildScriptSummary(filter_names: set[str]) -> list[str]:
    """Lines naming the TEM build script that reads each tile filter the import wrote.

    TEMBuild (TEMBuildQuantized) reads Quantized and TEMBuildLegacy reads Raw8. -NoCrush imports write Raw8 since
    q001076 (they wrote Raw16, which no TEM script reads: Docs RC round 37); any other name gets the "no script" line.
    """
    lines: list[str] = []
    for name in sorted(filter_names):
        if name == shared.CRUSHED_FILTER_NAME:
            lines.append(f"Tiles in {name}: build with TEMBuild.")
        elif name == 'Raw8':
            lines.append(f"Tiles in {name}: build with TEMBuildLegacy.")
        else:
            lines.append(f"Tiles in {name}: no TEM build script reads this filter (TEMBuild reads "
                         f"{shared.CRUSHED_FILTER_NAME}, TEMBuildLegacy reads Raw8). To build with TEMBuild, remove "
                         f"the {name} filter and import again without -NoCrush.")
    return lines


def _SectionTilesExported(volume_path: str, mrc_fullpath: str) -> bool:
    """True when some filter of the MRC's section already holds a level-1 tile for every tile in the MRC.

    Reads only the MRC header and checks file names on disk (``<volume>/TEM/<section>/TEM/<filter>/TilePyramid/001``),
    so the import's staging can skip a finished section without copying it. Any doubt (unparsable name or header,
    no filter yet) answers False and the import proceeds as usual.
    """
    try:
        section_number = shared.GetSectionInfo(mrc_fullpath).number
        mrc_obj = MRCFile.Load(mrc_fullpath)
        num_tiles = int(mrc_obj.num_tiles)  # type: ignore[arg-type]
        mrc_obj.mrc.close()
    except Exception:  # noqa: BLE001 - not knowing means not done
        return False

    section_dir = ('%' + nornir_buildmanager.templates.Current.SectionFormat) % section_number
    channel_dir = os.path.join(volume_path, 'TEM', section_dir, 'TEM')
    try:
        filter_names = os.listdir(channel_dir)
    except OSError:
        return False
    for filter_name in filter_names:
        level_dir = os.path.join(channel_dir, filter_name, TilePyramidNode.DefaultPath,
                                 nornir_buildmanager.templates.Current.LevelFormat % 1)
        if _all_tiles_present(level_dir, num_tiles, '.png'):
            return True
    return False


# Written into a level directory after every tile of the section exported without error. Its presence lets a
# restarted import skip the section without opening each tile (IsValidImage on ~900 PNGs over CIFS took ~16 s
# per finished section on RC1, 2026-11-02). Tile writes are not atomic, so existence alone cannot vouch for a
# tile: a run killed mid-section leaves no marker and re-validates every tile. Dot-named, so level scans skip it.
EXPORT_COMPLETE_MARKER = '.mrc_export_complete.json'


def _all_tiles_present(level_dir: str, num_tiles: int, ext: str) -> bool:
    """True when every tile of the section is in *level_dir* with a non-zero size (one directory listing)."""
    try:
        with os.scandir(level_dir) as entries:
            sizes = {entry.name: entry.stat().st_size for entry in entries if entry.is_file()}
    except OSError:
        return False
    return all(sizes.get(GetFileNameForTileNumber(tile_number=i, ext=ext), 0) > 0 for i in range(num_tiles))


def _read_export_marker(level_dir: str) -> dict | None:
    """The completion marker of *level_dir* as written by ``_mark_export_complete``, or None when absent or unreadable."""
    try:
        with open(os.path.join(level_dir, EXPORT_COMPLETE_MARKER), encoding='utf-8') as f:
            marker = json.load(f)
    except (OSError, ValueError):
        return None
    return marker if isinstance(marker, dict) else None


def _marker_crop_border(marker: dict | None) -> int:
    """The crop border a marker records (0 when not recorded)."""
    try:
        return int((marker or {}).get('crop_border', 0))
    except (ValueError, TypeError):
        return 0


def _marker_complete(marker: dict | None, num_tiles: int) -> bool:
    """True when the marker records an export of *num_tiles* tiles."""
    try:
        return marker is not None and int(marker.get('num_tiles', -1)) == num_tiles
    except (ValueError, TypeError):
        return False


def _exported_crop_border(level_dir: str) -> int:
    """The border cropped from the tiles in *level_dir* according to its completion marker (0 when not recorded)."""
    return _marker_crop_border(_read_export_marker(level_dir))


def crop_tile(img, border: int):
    """Remove *border* pixels from every edge of a tile (an array, or a PIL image)."""
    if border <= 0:
        return img
    if isinstance(img, Image.Image):
        return img.crop((border, border, img.size[0] - border, img.size[1] - border))
    return img[border:-border, border:-border]


def _export_marked_complete(level_dir: str, num_tiles: int) -> bool:
    """True when *level_dir* holds a completion marker for *num_tiles* tiles."""
    return _marker_complete(_read_export_marker(level_dir), num_tiles)


def _level1_dir(filter_node: XElementWrapper) -> str:
    """The level-1 tile folder of a filter, from its path alone (no I/O)."""
    return os.path.join(filter_node.FullPath, TilePyramidNode.DefaultPath,
                        nornir_buildmanager.templates.Current.LevelFormat % 1)


def _clean_if_crop_border_changed(channel: ChannelNode, filter_name: str, crop_border: int, section_number: int,
                                  logger: logging.Logger) -> tuple[bool, dict | None]:
    """Clean the section's *filter_name* tiles and Stage transform when they were exported with another crop border.

    q001075 (James, 2026-12-07: "reexport"): the import then writes them again with *crop_border*. Cleaning through
    the nodes invalidates everything built on them the normal way. Decided from the export marker that a finished
    section's re-import reads anyway; a channel without the filter reads nothing. A locked filter keeps its tiles.

    :return: (True if cleaned, the marker read: reused for the section's "already exported" check; None if none)
    """
    filter_node = channel.GetFilter(filter_name)
    if filter_node is None:
        return False, None
    marker = _read_export_marker(_level1_dir(filter_node))
    if marker is None:
        return False, None
    exported_border = _marker_crop_border(marker)
    if exported_border == crop_border:
        return False, marker
    if filter_node.Locked:
        logger.warning("Locked filter keeps tiles exported with a crop border of %d, not %d: %s", exported_border,
                       crop_border, filter_node.FullPath)
        return False, marker
    reason = (f"Section {section_number}: re-exporting the tiles and Stage.mosaic because the crop border changed "
              f"from {exported_border} to {crop_border}")
    prettyoutput.Log(reason)
    filter_node.Clean(reason)
    stage = channel.GetChildByAttrib('Transform', 'Name', 'Stage')
    if stage is not None:
        stage.Clean(reason)
    return True, None


# Attribute on the Stage transform node recording that its mosaic was written with stage Y not inverted (a FlipList.txt
# section). Absent means inverted, as every MRC import before q001074 wrote it, so unlisted sections gain no attribute.
STAGE_INVERT_Y_ATTRIB = 'InvertY'


def _stage_invert_y(stage: XElementWrapper) -> bool:
    """Whether the Stage transform's mosaic inverts stage Y, from its node (no I/O)."""
    return bool(int(stage.attrib.get(STAGE_INVERT_Y_ATTRIB, 1)))


def _set_stage_invert_y(stage: XElementWrapper, invert_y: bool) -> None:
    """Record on the Stage transform node the Y inversion its mosaic was written with."""
    if invert_y:
        stage.attrib.pop(STAGE_INVERT_Y_ATTRIB, None)
    else:
        stage.attrib[STAGE_INVERT_Y_ATTRIB] = '0'


def _clean_stage_if_invert_y_changed(channel: ChannelNode, invert_y: bool, section_number: int
                                     ) -> tuple[bool, tuple[bytes, dict[str, str]] | None]:
    """Clean the Stage transform when its mosaic was written with another Y inversion than FlipList.txt now asks for.

    Docs RC round 43: listing a section after its import re-solved the gains for the mirrored layout (their cache key
    includes *invert_y*) but kept Stage.mosaic until the .mrc was touched, so gains and placement disagreed. Decided
    from the node's attribute alone; the mosaic is read only when it will be rewritten. Cleaning through the node
    invalidates what was built on Stage the normal way, as a crop change does; a locked Stage is kept (Clean warns).

    :return: (True if Stage was cleaned, the cleaned mosaic for ``shared.KeepPreviousStageMosaic``, so a listed
        section imported between q001074 and this check, whose node lacks the attribute, keeps its bytes)
    """
    stage = channel.GetChildByAttrib('Transform', 'Name', 'Stage')
    if stage is None or _stage_invert_y(stage) == invert_y:
        return False, None
    reason = (f"Section {section_number}: rewriting Stage.mosaic because FlipList.txt now "
              f"{'does not list' if invert_y else 'lists'} the section (stage Y {'' if invert_y else 'not '}inverted)")
    prettyoutput.Log(reason)
    previous = shared.ReadStageMosaic(stage.FullPath)
    if stage.Clean(reason) is False:
        return False, None
    return True, previous


def _mark_export_complete(level_dir: str, num_tiles: int, mrc_fullpath: str, crop_border: int = 0) -> None:
    """Record that every tile in *level_dir* was exported (or validated) from *mrc_fullpath*, cropped by
    *crop_border*."""
    try:
        with open(os.path.join(level_dir, EXPORT_COMPLETE_MARKER), 'w', encoding='utf-8') as f:
            json.dump({'num_tiles': num_tiles, 'source': os.path.basename(mrc_fullpath),
                       'crop_border': crop_border}, f)
    except OSError as e:
        prettyoutput.Log(f"Could not write export marker in {level_dir}: {e}")


# SerialEM writes tiles with the image origin in the lower-left corner, so the
# raw rows arrive bottom-up relative to the orientation the rest of the pipeline
# expects. This is a fixed convention conversion applied to every section, and
# it was calibrated against the original RC1 dataset.
DEFAULT_FLIP_UD: bool = True


def flip_ud_for_section(section_number: int, flip_list: list[int] | None) -> bool:
    """Return the vertical pixel-flip flag for a section: the same for every section, listed in FlipList.txt or not.

    FlipList.txt is a coordinate concern (``invert_y_for_section``): pmg.py mirrors tile Y positions and leaves pixels
    alone. Inverting this pixel flip per section would mirror tile contents without reordering them, tearing every
    horizontal seam.
    """
    del section_number, flip_list
    return DEFAULT_FLIP_UD


def invert_y_for_section(section_number: int, flip_list: list[int] | None) -> bool:
    """Whether the section's Stage mosaic inverts stage Y: True unless FlipList.txt lists the section.

    q001074 (James, 2026-12-07: "invert-y"): a listed section keeps the pixel flip and its mosaic is written with Y
    un-inverted, as IDoc writes a listed section's mosaic with ``Flip=not Flip``. Checked on a synthetic stack only;
    no flipped MRC dataset exists.
    """
    return not (flip_list and section_number in flip_list)


def _wait_for_tile_tasks(tasks: Sequence, operation: str) -> None:
    """Wait for the tile tasks this caller submitted, in submission order.

    Waiting on our own tasks rather than calling ``pool.shutdown()`` is the point. These
    callers use pools they did not create, and ``shutdown()`` both sets ``shutdown_event``
    and drops the pool from the registry, so it is not a private teardown. Measured against
    ``GetGlobalThreadPool()``, which has 26 submission sites across the three packages:

      * a holder that cached the reference gets ``AssertionError`` from ``add_task`` --
        bare, with no message, and compiled out entirely under ``-O``
      * a caller that re-fetches gets a *different*, working pool, so the breakage is
        invisible unless you happened to cache

    ``tile.py`` already commented out its own ``pool.shutdown()`` calls in favour of
    dropping the reference; this brings the MRC importer in line.

    A failing tile is logged with its number and re-raised, matching
    ``CalculateHistogram``. This is a deliberate behaviour change: ``shutdown()`` reached
    ``wait_completion()``, which is ``tasks.join()`` and does not re-raise, so a tile that
    failed to export was skipped silently and left a pyramid short of the tile count
    recorded against it.
    """
    for task in tasks:
        try:
            task.wait()
        except Exception as e:
            prettyoutput.LogErr(f"Failed to {operation} tile #{task.name}\n{e}")
            raise


def _histogram_over_range(img: NDArray, data_range: tuple[float, float], num_bins: int) -> Histogram:
    """Continuous histogram of *img* over *data_range*; values outside it are counted in the end bins, NaN dropped.

    For float stacks, whose pixels have no bit depth (``HistogramOfArray`` bins 0..2^bpp in whole counts).
    """
    (lo, hi) = data_range
    values = np.clip(np.asarray(img), lo, hi)
    (counts, _) = np.histogram(values, bins=num_bins, range=(lo, hi))
    return Histogram.FromArray(counts.tolist(), lo, (hi - lo) / num_bins, integerValues=False)


def stage_to_mosaic_offset(stage_pixels: NDArray[np.floating], invert_y: bool = True) -> NDArray[np.floating]:
    """Tile offset (Y, X) in the mosaic from the tile's stage position (X, Y) in pixels.

    SerialEM's stage axes are not the camera's: the mosaic is the stage position transposed with Y negated, the same
    placement the IDOC importer gets from MosaicFile.Write (translation (-Y, X)). Passing (X, Y) through as (Y, X)
    placed left-right neighbours top-bottom (RC1_Crush, 2026-11-10), so the gain solve compared strips that do not overlap.
    The nm-per-pixel scale per axis is already applied to the stage position.

    *invert_y* False keeps stage Y as is: a section listed in FlipList.txt (``invert_y_for_section``), as IDoc's
    ``MosaicFile.Write(Flip=False)`` for a listed section.
    """
    y = -stage_pixels[1] if invert_y else stage_pixels[1]
    return np.array((y, stage_pixels[0]), dtype=np.float64)


def _save_tile(im: Image.Image, output_fullpath: str) -> None:
    """Save an exported tile; a 32-bit ``I`` image goes to PNG as 16-bit grayscale.

    Pillow before 13 wrote mode ``I`` to PNG as 16-bit (``I;16B``, values clipped to 0..65535);
    Pillow 13 refuses mode ``I`` for PNG. Converting to ``I;16`` first writes the same file.
    Other formats and modes are saved unchanged.
    """
    if im.mode == 'I' and os.path.splitext(output_fullpath)[1].lower() == '.png':
        pixels = np.clip(np.asarray(im), 0, np.iinfo(np.uint16).max).astype(np.uint16)
        with Image.fromarray(pixels) as im16:
            im16.save(output_fullpath, compress_level=1)
        return

    im.save(output_fullpath, compress_level=1)


class MRCImport:
    """
    Imports an .MRC file into a volume
    """

    _temp_dir: str  # Temporary directory to store numpy arrays of each tile image in the MRC file.  Used with a context manager to clean up the temporary files

    @classmethod
    def ToMosaic(cls, VolumeObj: VolumeNode, mrc_fullpath: str,
                 ContrastCutoffs: tuple[float, float],
                 Extension: str | None = None, OutputImageExt: str | None = None,
                 TileOverlap=None, TargetBpp: int | None = None, FlipList: list[int] | None = None,
                 ContrastMap: dict[int, nornir_buildmanager.importers.ContrastValue] | None = None,
                 CameraBpp: int | None = None,
                 debug: bool | None = None,
                 NoCrush: bool = False,
                 CrushK: float | None = None,
                 CropTo: int = 0,
                 read_path: Callable[[], str] | None = None,
                 written_filters: set[str] | None = None):
        """Import one .mrc file as a section.

        Tiles deeper than 8 bits are crushed by default (``nornir_imageregistration.noise_crush``)
        into a ``Quantized`` filter of section-wide noise-step codes. ``NoCrush`` writes 8-bit contrast-stretched tiles
        to ``Raw8`` with the IDoc -NoCrush stretch (TEMBuildLegacy builds them), and the two kinds can share a volume.
        A ``Raw16`` filter from an import before q001076 (2026-12-07) is left as it is; a re-import adds ``Raw8``.

        :param CropTo: Crop each frame symmetrically to this many pixels square, for MRC frames with an artefact border.
            The border is worked out from this MRC's frame, so a volume that mixes frame sizes needs one setting.  A
            frame already this size (or smaller) is not cropped.  The Stage transforms place the cropped tile, so its
            offset moves by the border.  Applies to tiles this call writes: tiles already exported keep the crop they
            were written with.
        :param read_path: Returns the path to export tiles from, typically a staged local copy of
            ``mrc_fullpath`` (source_staging); called only when tiles are missing. Names, notes, logs,
            caches, freshness checks and the noise sample always use ``mrc_fullpath``.
        :param written_filters: When given, the name of the filter this section's tiles go to is added to it.
        """

        if OutputImageExt is None:
            OutputImageExt = '.png'

        if TargetBpp is None:
            TargetBpp = 8

        if ContrastMap is None:
            ContrastMap = {}

        OutputPath = VolumeObj.FullPath

        os.makedirs(OutputPath, exist_ok=True)
        logger = logging.getLogger(__name__ + '.' + str(cls.__name__) + "ToMosaic")
        prettyoutput.CurseString('Stage', "SerialEM to Mosaic " + str(mrc_fullpath))

        source_dir = os.path.dirname(mrc_fullpath)

        BlockObj = BlockNode.Create('TEM')
        [saveBlock, BlockObj] = VolumeObj.UpdateOrAddChild(BlockObj)
        if saveBlock:
            (yield VolumeObj)

        mrcfile: MRCFile = MRCFile.Load(mrc_fullpath)
        # Float pixels have no bit depth: without -CameraBpp the histogram spans the data, not 0..2^32 (nearly black).
        histogram_from_data = CameraBpp is None and mrcfile.is_float
        if CameraBpp is None:
            CameraBpp = mrcfile.bytes_per_pixel * 8
        CropBorder = shared.CropBorderForFrame(mrcfile.img_shape, CropTo)

        ExistingSectionInfo = shared.GetSectionInfo(mrc_fullpath)
        SectionNumber = ExistingSectionInfo.number
        SectionPath = ('%' + nornir_buildmanager.templates.Current.SectionFormat) % ExistingSectionInfo.number
        SectionName = ('%' + nornir_buildmanager.templates.Current.SectionFormat) % ExistingSectionInfo.number

        sectionObj = SectionNode.Create(SectionNumber,
                                        SectionName,
                                        SectionPath)
        [saveSection, sectionObj] = BlockObj.UpdateOrAddChildByAttrib(sectionObj, 'Number')
        sectionObj.Name = SectionName

        if saveSection:
            (yield BlockObj)

        [saveChannel, channelObj] = sectionObj.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
        if saveChannel:
            (yield sectionObj)

        try:
            shared.TryAddNotes(channelObj, source_dir, logger)
        except NornirUserException:
            pass

        try:
            serialem_utils.TryAddLogs(channelObj, source_dir, logger)
        except NornirUserException:
            pass

        [added_scale, ScaleObj] = channelObj.SetScale(mrcfile.scale)
        if added_scale:
            (yield channelObj)

        bpp = None if histogram_from_data else CameraBpp
        # Legacy tiles are stretched to TargetBpp (8) as IDoc -NoCrush does, whatever the stack's depth (q001076).
        FilterName = f'Raw{TargetBpp}'

        # Cache files follow NORNIR_IMPORT_CACHE_PATH, as for IDoc imports, so a read-only source works.
        # A Histogram-N.xml already beside the MRC, from an import made before cache sidecars, is
        # reused when it is newer than the MRC: computing one reads the whole file (~32 GB on RC1).
        histogram_filename = f'Histogram-{SectionNumber}.xml'
        histogram_cache_path = os.path.join(serialem_utils.get_import_cache_path(source_dir), histogram_filename)

        resolved_contrast: list[shared.MinMaxGamma] = []

        def section_contrast() -> shared.MinMaxGamma:
            """Contrast of the legacy tiles; the first call reads every pixel of the MRC unless a histogram is cached.

            Crushed imports never call it: they take the code span from the tiles they write, as IDOC imports do.
            """
            if not resolved_contrast:
                settings = shared.GetSectionContrastSettings(
                    section_number=SectionNumber,
                    contrast_map=ContrastMap,
                    contrast_cutoffs=ContrastCutoffs,
                    calculate_histogram=lambda: cls.CalculateHistogram(  # type: ignore[arg-type]
                        mrc_obj=mrcfile, bpp=bpp),
                    histogram_cache_path=histogram_cache_path,
                    cache_inputs=[mrc_fullpath],
                    histogram_stride=1,
                    legacy_histogram_cache_path=os.path.join(source_dir, histogram_filename))
                if histogram_from_data:  # whole counts would round a 0..3.5 stack to 0..4
                    resolved_contrast.append(shared.MinMaxGamma(min=float(settings.min), max=float(settings.max),
                                                                gamma=settings.gamma))
                else:
                    resolved_contrast.append(shared.MinMaxGamma(min=np.around(settings.min),
                                                                max=np.around(settings.max),
                                                                gamma=settings.gamma))
            return resolved_contrast[0]

        flip_ud = flip_ud_for_section(SectionNumber, FlipList)
        invert_y = invert_y_for_section(SectionNumber, FlipList)
        if not invert_y:
            prettyoutput.Log(f"Section {SectionNumber} is in FlipList.txt: Stage Y is not inverted")
        staged: list[str] = []

        def pixel_source() -> str:
            """The path to read pixels from: the staged local copy when there is one (waits for the copy once)."""
            if not staged:
                staged.append(mrc_fullpath if read_path is None else read_path())
            return staged[0]

        # Before the gains: a gains change cleans the crushed filter alone, which would leave Stage at the old crop.
        crop_changed, export_marker = _clean_if_crop_border_changed(
            channelObj, shared.CRUSHED_FILTER_NAME if not NoCrush and mrcfile.bytes_per_pixel > 1 else FilterName,
            CropBorder, SectionNumber, logger)
        if crop_changed:
            (yield channelObj)

        gain_first = False
        gains_changed = False
        import_gains: shared.ImportTileGains | None = None
        requested_crush = None
        if not NoCrush and mrcfile.bytes_per_pixel > 1:
            crush_k = nornir_imageregistration.noise_crush.DEFAULT_CRUSH_K if CrushK is None else float(CrushK)
            gain_first = shared.GainFirstAllowed(channelObj)
            reused = None
            if gain_first:
                # Always known, so tiles made with other gains are crushed again. A fresh cache needs no staged copy.
                import_gains = shared.CachedImportTileGains(histogram_cache_path, [mrc_fullpath],
                                                            cls.GainsVariant(CropBorder, flip_ud, invert_y))
                if import_gains is None:
                    import_gains = cls.SolveGains(pixel_source(), mrc_fullpath, histogram_cache_path, SectionNumber,
                                                  CropBorder, flip_ud, invert_y)
                gains_changed = shared.CleanCrushedFilterIfGainsChanged(channelObj, import_gains.checksum, logger)
                reused = shared.ExistingGainFirstParams(channelObj, CrushK)
            if reused is not None:
                requested_crush = reused  # a restart with the same gains keeps its parameters
            elif gain_first:
                requested_crush = shared.SectionCrushParams(
                    shared.GetSectionNoise(histogram_cache_path, [mrc_fullpath], mrcfile.num_tiles,  # type: ignore[arg-type]
                                           lambda i: crop_tile(mrcfile.get_tile_as_numpy_memmap(i), CropBorder),
                                           tile_gains_applied=import_gains.applied_gains,
                                           gains_checksum=import_gains.checksum),
                    None, k=crush_k)
            else:
                requested_crush = shared.SectionCrushParams(
                    shared.GetSectionNoise(histogram_cache_path, [mrc_fullpath], mrcfile.num_tiles,  # type: ignore[arg-type]
                                           lambda i: crop_tile(mrcfile.get_tile_as_numpy_memmap(i), CropBorder)),
                    Histogram.Load(histogram_cache_path) if os.path.exists(histogram_cache_path) else None,
                    k=crush_k)
            FilterName = shared.CRUSHED_FILTER_NAME

        (crush_params, crush_removed) = shared.ResolveCrushMode(channelObj, FilterName, requested_crush, logger)
        crush_removed = crush_removed or gains_changed

        if crush_params is not None:
            # Crushed tiles do not depend on the contrast settings, so no section histogram is read for them.
            contrast_mismatch = crush_removed
            prettyoutput.Log(f"Crushing section {SectionNumber}: sigma {crush_params.sigma:.1f} counts, "
                             f"step {crush_params.step}, offset {crush_params.offset}, {crush_params.bits}-bit codes")
        else:
            contrast_settings = section_contrast()
            filter_contrast = contrast_settings
            contrast_mismatch = crush_removed or channelObj.RemoveFilterOnContrastMismatch(
                FilterName, contrast_settings.min, contrast_settings.max, contrast_settings.gamma)
        image_conversion_required = contrast_mismatch

        if crush_params is None:
            pool = nornir_pools.GetGlobalThreadPool()
            # _PlotHistogram(histogramFullPath, SectionNumber, ActualMosaicMin, ActualMosaicMax)
            histogram_creation_task = pool.add_task(histogram_cache_path,
                                                    shared.PlotHistogram,
                                                    histogram_cache_path,
                                                    SectionNumber,
                                                    section_contrast().min,
                                                    section_contrast().max, force_recreate=contrast_mismatch)

        [added_filter, filterObj] = channelObj.UpdateOrAddChildByAttrib(FilterNode.Create(Name=FilterName), 'Name')
        if written_filters is not None:
            written_filters.add(FilterName)
        if added_filter:
            # The channel holds the Filter_Link; saving only the filter left a re-import into a channel whose filter
            # had been deleted with the Quantized files written and no link, so later pipelines skipped the section.
            (yield channelObj)
        if crush_params is not None:
            # No contrast is recorded or applied for crushed codes (James, 2026-11-05), and the contrast-overrides
            # file is not read for them (James, 2026-11-18).
            shared.ClearCrushedFilterContrast(filterObj)
            filterObj.BitsPerPixel = crush_params.bits
            shared.SetFilterCrushAttributes(filterObj, crush_params, gain_first=gain_first,
                                            gains_checksum=None if import_gains is None else import_gains.checksum)
            # Within-tile shading measured with the gains (gain-first imports; from the gains cache, no tile read):
            # logged and recorded before any tile is written, so each tile written below carries it in its
            # nornir_shade chunk.
            shared.RecordImportShading(filterObj, import_gains, logger)
            (yield filterObj)
        else:
            filterObj.SetContrastValues(filter_contrast.min, filter_contrast.max, filter_contrast.gamma)
            filterObj.BitsPerPixel = TargetBpp
        if added_filter:
            image_conversion_required = True

        StageTransformName = 'Stage'
        StageTransformFilename = StageTransformName + '.mosaic'
        StageTransformFullPath = os.path.join(channelObj.FullPath, StageTransformFilename)

        # An .mrc newer than Stage.mosaic (changed, touched, or copied without times) rewrites Stage below. The old
        # file is read first, only then, so a rewrite that places the same tiles keeps its bytes and recorded
        # checksum (as IDoc imports do); a new placement resets the checksum (Docs RC round 39, 2026-12-07).
        # A FlipList.txt change rewrites Stage the same way, from the Y inversion recorded on its node.
        previous_stage = None
        if OutdatedFile(mrc_fullpath, StageTransformFullPath):
            previous_stage = shared.ReadStageMosaic(StageTransformFullPath)
            RemoveOutdatedFile(mrc_fullpath, StageTransformFullPath)
        else:
            (flip_cleaned, previous_stage) = _clean_stage_if_invert_y_changed(channelObj, invert_y, SectionNumber)
            if flip_cleaned:
                (yield channelObj)

        (added_transform, transformObj) = channelObj.UpdateOrAddChildByAttrib(
            TransformNode.Create(Name=StageTransformName,
                                 Path=StageTransformFilename,
                                 Type='Stage'),
            'Path')
        if added_transform:
            (yield channelObj)

        (added_tilepyramid, PyramidNodeObj) = filterObj.UpdateOrAddChildByAttrib(TilePyramidNode.Create(Type='stage',
                                                                                                        NumberOfTiles=mrcfile.num_tiles),  # type: ignore[arg-type]
                                                                                 'Path')
        if added_tilepyramid:
            (yield filterObj)

        (added_level, LevelObj) = PyramidNodeObj.GetOrCreateLevel(1, GenerateData=False)
        if added_level:
            (yield PyramidNodeObj)

        assert LevelObj is not None
        os.makedirs(LevelObj.FullPath, exist_ok=True)

        if not os.path.exists(transformObj.FullPath):
            mosaicObj = cls.CreateMosaic(mrcfile, img_ext=OutputImageExt, crop_border=CropBorder, invert_y=invert_y)
            mosaicObj.SaveToMosaicFile(transformObj.FullPath)
            if not shared.KeepPreviousStageMosaic(transformObj.FullPath, previous_stage, transformObj):
                transformObj.ResetChecksum()
            _set_stage_invert_y(transformObj, invert_y)
            (yield channelObj)

        num_tiles = int(mrcfile.num_tiles)  # type: ignore[arg-type]
        tiles_present = _all_tiles_present(LevelObj.FullPath, num_tiles, OutputImageExt)
        if tiles_present and export_marker is None:
            export_marker = _read_export_marker(LevelObj.FullPath)  # the filter was not there before this import
        if tiles_present and _marker_complete(export_marker, num_tiles):
            if _marker_crop_border(export_marker) != CropBorder:  # only a locked filter keeps another crop
                prettyoutput.LogErr(f"Section {SectionNumber}: the locked filter keeps tiles exported with a crop "
                                    f"border of {_marker_crop_border(export_marker)}, not {CropBorder}")
            prettyoutput.Log(f"Section {SectionNumber}: all {num_tiles} tiles already exported")
            # Display metadata for viewers: computed from the existing tiles only when the filter has none yet.
            if crush_params is not None and shared.UpdateFilterCodeHistogram(
                    filterObj, crush_params, ContrastCutoffs, LevelObj.FullPath, None, num_tiles,
                    image_ext=OutputImageExt):
                (yield filterObj)
            # Within-tile shading of legacy gain-first imports: logged only (crushed filters recorded it above).
            if crush_params is None and shared.RecordImportShading(filterObj, import_gains, logger):
                (yield filterObj)
            return

        # Wait for the staged local copy only when tiles are missing: a restarted import walks
        # finished sections too, and must not copy a 33 GB MRC to skip one.
        pixel_path = mrc_fullpath
        if (read_path is not None and not tiles_present) or staged:
            pixel_path = pixel_source()

        # A legacy (uncrushed) filter created by this import is gain-first too; one that already exists keeps its kind.
        legacy_gain_first = crush_params is None and (added_filter or shared.IsLegacyGainFirstFilter(filterObj))
        if (gain_first and crush_params is not None or legacy_gain_first) and import_gains is None:
            import_gains = cls.SolveGains(pixel_path, mrc_fullpath, histogram_cache_path, SectionNumber, CropBorder, flip_ud,
                                          invert_y)
        if legacy_gain_first and import_gains is not None:
            shared.SetLegacyGainFirstAttributes(filterObj, import_gains.checksum)
            (yield filterObj)
        crush_stats = cls.ExportImages(pixel_path, LevelObj.FullPath, img_ext=OutputImageExt,
                                       min_max_gamma=None if crush_params is not None else section_contrast(),
                                       flip_ud=flip_ud,
                                       crush_params=crush_params,
                                       crop_border=CropBorder,
                                       import_gains=import_gains,
                                       shade_text=tile_shading.shade_chunk_text_from_attributes(filterObj.attrib))
        _mark_export_complete(LevelObj.FullPath, num_tiles, mrc_fullpath, CropBorder)

        # Record the release that wrote these tiles. A run that wrote none (every tile already there, e.g. a volume
        # exported before the completion marker existed) leaves the filter as it was.
        tiles_written = crush_stats.tiles > 0 if crush_stats is not None else not tiles_present
        if tiles_written and shared.StampImportVersion(filterObj):
            (yield filterObj)

        if crush_params is not None and crush_stats is not None and crush_stats.tiles > 0:
            span = shared.CrushCodeSpan(crush_stats.code_histogram, ContrastCutoffs)
            if span is not None:
                filterObj.CrushCodeSpan = span
                (yield filterObj)

        # CodeHistogram and CrushDisplayMin/Max: from the export when it wrote every tile, else from the level-1 tiles.
        if crush_params is not None and shared.UpdateFilterCodeHistogram(
                filterObj, crush_params, ContrastCutoffs, LevelObj.FullPath,
                crush_stats if crush_stats is not None and crush_stats.tiles > 0 else None, num_tiles,
                image_ext=OutputImageExt):
            (yield filterObj)

        # Within-tile shading of legacy gain-first imports: logged only (crushed filters recorded it above).
        if crush_params is None and shared.RecordImportShading(filterObj, import_gains, logger):
            (yield filterObj)

    @staticmethod
    def SolveGains(mrc_path: str, source_path: str, histogram_cache_path: str, section_number: int, crop_border: int,
                   flip_ud: bool, invert_y: bool = True) -> shared.ImportTileGains:
        """Brightness gain of each tile from the overlaps of the Stage placements, before any tile is quantized.

        Tiles are read as the export will write them (cropped, flipped) and placed as Stage will place them
        (*invert_y*), and reduced by ``shared.IMPORT_GAIN_DOWNSAMPLE`` for the strip statistics.
        """
        mrc_obj = MRCFile.Load(mrc_path)
        stride = shared.IMPORT_GAIN_DOWNSAMPLE
        mosaic = MRCImport.CreateMosaic(mrc_obj, '.png', crop_border=crop_border, invert_y=invert_y)
        shape = mrc_obj.img_shape - 2 * crop_border
        placements = tilegains.mosaic_placements(mosaic, float(shape[0]), float(shape[1]))

        def read_tile(iTile: int) -> NDArray:
            img = crop_tile(mrc_obj.get_tile_as_numpy_memmap(iTile), crop_border)
            if flip_ud:
                img = np.flipud(img)
            return np.array(img[::stride, ::stride])

        return shared.SolveImportTileGains(histogram_cache_path, [source_path], placements, read_tile,
                                           MRCImport.GainsVariant(crop_border, flip_ud, invert_y),
                                           section_number=section_number)

    @staticmethod
    def GainsVariant(crop_border: int, flip_ud: bool, invert_y: bool = True) -> str:
        """What besides the source decides the gains' tile geometry; part of the gains cache key.

        A FlipList section (*invert_y* False) places its tiles differently, so its key differs; the key of every other
        section is unchanged, so their cached gains stay valid.
        """
        variant = f"crop{crop_border}-flip{int(flip_ud)}"
        return variant if invert_y else f"{variant}-yup"

    def __init__(self):
        """
        Constructor
        """
        pass

    def __enter__(self):
        self._temp_dir = tempfile.mkdtemp()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        nornir_shared.files.rmtree(self._temp_dir)

    @staticmethod
    def cache_tiles(mrcfile: MRCFile, output_dir: str, img_ext: str, min_max_gamma: shared.MinMaxGamma | None):
        pool = nornir_pools.GetThreadPool("Import", num_threads=os.cpu_count() * 2)  # type: ignore[operator]
        tasks = [pool.add_task(str(iTile),
                               MRCImport.ExportImage,
                               mrcfile,
                               output_dir,
                               img_ext,
                               iTile,
                               min_max_gamma)
                 for iTile in range(0, mrcfile.num_tiles)]  # type: ignore[arg-type]

        _wait_for_tile_tasks(tasks, 'cache')

    @staticmethod
    def CalculateHistogram(mrc_obj: str | MRCFile, bpp: float | None):
        """Construct a composite histogram from all images in the MRC file.

        *bpp* None (a float stack imported without -CameraBpp) bins the range of the sampled tiles
        (``SampledDataRange``) instead of 0..2^bpp; values outside it go to the end bins.
        """
        if isinstance(mrc_obj, str):
            mrc_obj = MRCFile.Load(mrc_obj)

        composite_histogram = None

        pool = nornir_pools.GetGlobalThreadPool()
        # pool = nornir_pools.GetGlobalSerialPool()

        data_range = MRCImport.SampledDataRange(mrc_obj) if bpp is None else None

        num_bins = shared.LOW_BPP_HISTOGRAM_BINS
        if bpp is None or bpp >= shared.HIGH_BPP_HISTOGRAM_MIN_BPP:
            num_bins = shared.HIGH_BPP_HISTOGRAM_BINS

        def consume(task):
            """Fold one finished tile into the composite and release its buffer."""
            nonlocal composite_histogram
            try:
                image_histogram = task.wait_return()
            except Exception as e:
                prettyoutput.LogErr(f"Failed to build histogram for tile #{task.iTile}\n{e}")
                raise

            if composite_histogram is None:
                composite_histogram = image_histogram
            else:
                composite_histogram.AddHistogram(image_histogram)

        def histogram_of_tile(iTile: int):
            """Open the tile inside the worker so no queued task holds a buffer.

            Passing the memmap as a task argument keeps it reachable for as long as
            the pool keeps the task, which outlives the call. Opening it here ties
            the buffer's lifetime to the worker, exactly as ExportImage does.
            """
            img = mrc_obj.get_tile_as_numpy_memmap(iTile)  # type: ignore[union-attr]
            if data_range is not None:
                return _histogram_over_range(img, data_range, num_bins)
            return nornir_imageregistration.image_stats.HistogramOfArray(
                img, bpp=bpp, num_bins=num_bins)

        # Bounded sliding window, drained in submission order so the composite is
        # deterministic. Queueing every tile first meant one live tile buffer per
        # tile in the file, so peak memory scaled with tile count rather than cores.
        # Sized to the pool rather than the machine: queueing deeper than the pool
        # can run buys nothing.
        max_in_flight = max(1, getattr(pool, 'max_workers', None) or (os.cpu_count() or 1))
        pending = collections.deque()

        for iTile, tile_header in enumerate(mrc_obj.tile_meta):
            t = pool.add_task(str(iTile), histogram_of_tile, iTile)
            t.iTile = iTile  # type: ignore[attr-defined]
            pending.append(t)

            if len(pending) >= max_in_flight:
                consume(pending.popleft())

        while pending:
            consume(pending.popleft())

        return composite_histogram

    @staticmethod
    def SampledDataRange(mrc_obj: MRCFile) -> tuple[float, float]:
        """(min, max) of the tiles the section noise estimate samples (``shared.NOISE_SAMPLE_TILES``, spread evenly).

        Reads at most that many tiles, not the stack. NaN pixels are ignored; a flat or empty sample gives a range of 1.
        """
        lo = math.inf
        hi = -math.inf
        for iTile in noise_crush.sample_indices(int(mrc_obj.num_tiles), shared.NOISE_SAMPLE_TILES):  # type: ignore[arg-type]
            tile = np.asarray(mrc_obj.get_tile_as_numpy_memmap(iTile))
            finite = tile[np.isfinite(tile)]
            if finite.size:
                lo = min(lo, float(finite.min()))
                hi = max(hi, float(finite.max()))
            del tile, finite
        if not math.isfinite(lo):
            return 0.0, 1.0
        return lo, hi if hi > lo else lo + 1.0

    @classmethod
    def ExportImages(cls, mrc_obj: str | MRCFile, output_dir: str, img_ext: str,
                     min_max_gamma: shared.MinMaxGamma | None,
                     flip_ud: bool = DEFAULT_FLIP_UD,
                     crush_params: CrushParams | None = None,
                     crop_border: int = 0,
                     import_gains: shared.ImportTileGains | None = None,
                     shade_text: str | None = None) -> shared.CrushSectionStats | None:
        """Export every tile not already written.

        Crushed tiles carry ``shade_text`` (the filter's recorded shade field) in a ``nornir_shade`` chunk when given.

        :return: for crushed exports, the code histogram of the tiles written by this call (no separate histogram
                 pass); None for legacy exports.
        """
        if isinstance(mrc_obj, str):
            mrc_obj = MRCFile.Load(mrc_obj)

        pool = nornir_pools.GetGlobalThreadPool()
        #pool = nornir_pools.GetThreadPool("Import", num_threads=os.cpu_count() * 2)
        #pool = nornir_pools.GetGlobalSerialPool()

        if crush_params is not None:
            crush_tasks = [pool.add_task(str(iTile), cls.ExportCrushedImage, mrc_obj, output_dir, img_ext, iTile,
                                         crush_params, flip_ud, crop_border,
                                         *cls._tile_gain_args(import_gains, iTile), shade_text=shade_text)
                           for iTile in range(mrc_obj.num_tiles)]  # type: ignore[arg-type]
            histogram = np.zeros(crush_params.max_code + 1, dtype=np.int64)
            tiles = 0
            for task in crush_tasks:
                try:
                    tile_histogram = task.wait_return()
                except Exception as e:
                    prettyoutput.LogErr(f"Failed to export tile #{task.name}\n{e}")
                    raise
                if tile_histogram is not None:
                    histogram += tile_histogram
                    tiles += 1
            return shared.CrushSectionStats(histogram, 0, 0, tiles)

        tasks = [pool.add_task(str(iTile),
                               cls.ExportImage,
                               mrc_obj,
                               output_dir,
                               img_ext,
                               iTile,
                               min_max_gamma,
                               flip_ud,
                               crush_params,
                               crop_border,
                               None if import_gains is None else import_gains.applied(iTile))
                 for iTile in range(0, mrc_obj.num_tiles)]  # type: ignore[arg-type]

        _wait_for_tile_tasks(tasks, 'export')
        return None

    @staticmethod
    def _tile_gain_args(import_gains: shared.ImportTileGains | None, iTile: int) -> tuple[float, ...]:
        """(applied, solved) gain arguments of a tile's export; empty when the section is not gain-first."""
        if import_gains is None:
            return ()
        return import_gains.applied(iTile), import_gains.solved_gain(iTile)

    @staticmethod
    def ExportCrushedImage(mrc_obj: str | MRCFile, output_dir: str, img_ext: str, iTile: int,
                           crush_params: CrushParams, flip_ud: bool = DEFAULT_FLIP_UD,
                           crop_border: int = 0, gain: float = 1.0, solved_gain: float | None = None,
                           shade_text: str | None = None) -> NDArray | None:
        """Write one crushed tile; its code histogram, or None when the tile already existed.

        A gain-first export divides the tile by ``gain`` before quantizing and records ``solved_gain`` in its chunk.
        ``shade_text`` is written as its ``nornir_shade`` chunk when given.
        """
        if isinstance(mrc_obj, str):
            mrc_obj = MRCFile.Load(mrc_obj)

        output_fullpath = os.path.join(output_dir, GetFileNameForTileNumber(tile_number=iTile, ext=img_ext))
        if nornir_shared.images.IsValidImage(output_fullpath):
            return None

        img = crop_tile(mrc_obj.get_tile_as_numpy_memmap(iTile), crop_border)
        if flip_ud:
            img = np.flipud(img)

        codes = noise_crush.crush(img, crush_params, gain)
        del img
        noise_crush.save_crushed_png(
            output_fullpath, codes, crush_params,
            None if solved_gain is None else noise_crush.crush_chunk_text(crush_params, solved_gain, gain == solved_gain),
            shade_text)
        return np.bincount(codes.ravel(), minlength=crush_params.max_code + 1)

    @staticmethod
    def ExportImage(mrc_obj: str | MRCFile, output_dir: str, img_ext: str, iTile: int,
                    min_max_gamma: shared.MinMaxGamma | None = None,
                    flip_ud: bool = DEFAULT_FLIP_UD,
                    crush_params: CrushParams | None = None,
                    crop_border: int = 0, gain: float | None = None) -> bool:
        """Write one tile; crushed codes when *crush_params* is given, else the legacy contrast stretch.

        The legacy stretch is IDoc -NoCrush's, through the same per-tile conversion (``ConvertImagesInDict``'s
        ``_ConvertSingleImageToFile``): *min_max_gamma* from the section histogram or ContrastOverrides.txt, written
        as 8-bit for Raw8 (q001076, 2026-12-07; MRC wrote 16-bit Raw16 with its own stretch before). A gain-first
        export (*gain* given) divides the tile by ``gain`` first and quantizes every tile with the same fixed scale,
        as IDoc's ``SourceGains``; values pushed past the range are clipped.
        """
        if isinstance(mrc_obj, str):
            mrc_obj = MRCFile.Load(mrc_obj)

        filename = GetFileNameForTileNumber(tile_number=iTile, ext=img_ext)  # Pillow does not support 16-bit PNG
        output_fullpath = os.path.join(output_dir, filename)
        if nornir_shared.images.IsValidImage(output_fullpath):
            return False

        if crush_params is not None:
            return MRCImport.ExportCrushedImage(mrc_obj, output_dir, img_ext, iTile, crush_params, flip_ud,
                                                crop_border) is not None
        elif min_max_gamma is None:
            im = crop_tile(mrc_obj.get_tile_as_image(iTile), crop_border)
            if flip_ud:
                # Orientation must not depend on whether contrast values were
                # supplied; the contrast branch below flips the same way.
                im = im.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            _save_tile(im, output_fullpath)
        else:
            # The flip (the RC1 row convention) is applied by the conversion, as IDoc's Flip is.
            img = crop_tile(mrc_obj.get_tile_as_numpy_memmap(iTile), crop_border)
            _image_core._ConvertSingleImageToFile(img, output_fullpath, Flip=flip_ud, OutputBpp=8,
                                                  MinMax=(min_max_gamma.min, min_max_gamma.max),
                                                  Gamma=min_max_gamma.gamma,
                                                  Gain=1.0 if gain is None else gain, FixedScale=gain is not None)
            del img

        return True

    @classmethod
    def GetSectionContrastSettings(cls, mrcfile: MRCFile, SectionNumber: int,
                                   ContrastMap: dict[int, nornir_buildmanager.importers.ContrastValue],
                                   CameraBpp: int) -> shared.MinMaxGamma:
        """Clear and recreate the filters tile pyramid node if the filters contrast node does not match"""
        Gamma = 1.0

        minval = mrcfile.min_pixel_value
        maxval = mrcfile.max_pixel_value

        if CameraBpp is not None:
            camera_max_val = (1 << CameraBpp) - 1
            maxval = min(maxval, camera_max_val)  # type: ignore[arg-type]

        if SectionNumber in ContrastMap:
            minval = ContrastMap[SectionNumber].Min
            maxval = ContrastMap[SectionNumber].Max
            Gamma = ContrastMap[SectionNumber].Gamma

        return shared.MinMaxGamma(minval, maxval, Gamma)  # type: ignore[arg-type]

    @staticmethod
    def CreateMosaic(mrcfile, img_ext: str, crop_border: int = 0, invert_y: bool = True) -> nornir_imageregistration.Mosaic:
        """Stage mosaic of the MRC's tiles; with *crop_border* the transforms place the tiles as cropped.

        *invert_y* False (a FlipList.txt section) keeps stage Y as is (``stage_to_mosaic_offset``).
        """
        mosaic = nornir_imageregistration.Mosaic()

        for (i, t) in enumerate(mrcfile.tile_meta):
            image_shape = mrcfile.img_shape - 2 * crop_border
            pixel_position = stage_to_mosaic_offset(t.pixel_coords, invert_y) + crop_border  # the cropped tile's origin is the border inside the frame
            tile_transform = nornir_imageregistration.transforms.factory.CreateRigidTransform(
                target_image_shape=image_shape,
                source_image_shape=image_shape,
                warped_offset=pixel_position,
                rangle=0)
            # tile_transform = nornir_imageregistration.transforms.factory.CreateRigidMeshTransform(
            #     target_image_shape=image_shape,
            #     source_image_shape=image_shape,
            #     rangle=0,
            #     warped_offset=pixel_position)
            tile_filename = GetFileNameForTileNumber(i, img_ext)
            mosaic.ImageToTransform[tile_filename] = tile_transform

        mosaic.TranslateToZeroOrigin()
        return mosaic


# MRC header and SerialEM extended-header encodings, fixed by the format (IMOD mrc_format.txt).
#: Machine stamp (header byte 212) of a big-endian file: 0x11 0x11.
MRC_MACHINE_STAMP_BIG_ENDIAN: int = 17
#: Machine stamp (header byte 212) of a little-endian file: 0x44 0x41.
MRC_MACHINE_STAMP_LITTLE_ENDIAN: int = 68
#: The ``imodStamp`` word that marks an IMOD-written header ('IMOD' as an int32).
MRC_IMOD_STAMP: int = 1146047817
#: Extended header: tilt angle is stored x100 (degrees).
MRC_TILT_ANGLE_SCALE: float = 100.0
#: Extended header: stage X/Y are stored x25 (microns).
MRC_STAGE_COORD_SCALE: float = 25.0
#: Extended header: magnification is stored /100.
MRC_MAGNIFICATION_SCALE: float = 100.0
#: Extended header: intensity is stored x25000.
MRC_INTENSITY_SCALE: float = 25000.0


class MRCFile:
    """
    Reads a SerialEM mrc file
    http://bio3d.colorado.edu/imod/doc/mrc_format.txt
    """
    HeaderLength = 1024

    grid_dim: NDArray[np.integer] | None
    grid_cell_dim: NDArray[np.floating] | None
    pixel_spacing: NDArray[np.floating] | None
    min_pixel_value: float | None
    max_pixel_value: float | None
    mean_pixel_value: float | None
    extended_header_size: int | None
    tile_header_size: int | None
    tile_header_flags: int | None
    img_origin: NDArray[np.floating] | None
    imod_flags: int | None
    mapx: int | None
    mapy: int | None
    mapz: int | None
    tile_meta: list[MRCTileHeader]

    _temp_dir: str  # Temporary directory to store numpy arrays of each tile image in the MRC file.  Used with a context manager to clean up the temporary files

    @property
    def scale(self) -> Scale:
        return Scale(X=self.pixel_spacing[0],  # type: ignore[index]
                     Y=self.pixel_spacing[1],  # type: ignore[index]
                     Z=self.pixel_spacing[2])  # type: ignore[index]

    @staticmethod
    def IsBigEndian(Header: bytes) -> bool:
        """Returns true if the mrc header indicates the file is big endian"""
        (EndianStamp,) = struct.unpack('I', Header[0xD4:0xD8])
        if EndianStamp == MRC_MACHINE_STAMP_BIG_ENDIAN:
            return True
        elif EndianStamp == MRC_MACHINE_STAMP_LITTLE_ENDIAN:
            return False
        else:
            Warning('ENDIAN Value in MRC header incorrect, defaulting to Little Endian')
            return False

    @staticmethod
    def HealthProblem(filename: str) -> str | None:
        """Why ``filename`` is not a complete MRC, or None when its header parses and its size covers every tile.

        Cheap (one 1 KB header read): checked before staging and exporting a section, so a truncated file is
        reported up front instead of after a full copy and a partial export.
        """
        try:
            mrc_obj = MRCFile.Load(filename)
        except Exception as e:  # noqa: BLE001 - any header failure is the reason reported
            return f"header does not parse ({e})"
        try:
            expected = (MRCFile.HeaderLength + int(mrc_obj.extended_header_size or 0) +
                        int(mrc_obj.num_tiles) * int(mrc_obj.img_XDim) * int(mrc_obj.img_YDim) *  # type: ignore[arg-type]
                        mrc_obj.bytes_per_pixel)
            actual = os.path.getsize(filename)
        finally:
            mrc_obj.mrc.close()
        if actual < expected:
            return f"truncated: {actual:,} bytes, header implies {expected:,}"
        return None

    @staticmethod
    def Load(filename: str) -> MRCFile:
        """Read the header of an MRC file from disk and return an object for access"""

        mrc = open(filename, 'rb')

        # The mrc file header is always 1024, mostly empty space
        Header = mrc.read(MRCFile.HeaderLength)
        IsBigEndian = MRCFile.IsBigEndian(Header)
        obj = MRCFile(mrc, IsBigEndian)

        (obj.img_XDim, obj.img_YDim, obj.num_tiles, obj.img_pixel_mode) = struct.unpack(obj.EndianChar + 'IIII',
                                                                                        Header[0x00:0x10])

        (grid_XDim, grid_YDim, grid_ZDim) = struct.unpack(obj.EndianChar + 'III', Header[0x1C:0x28])
        obj.grid_dim = numpy.asarray((grid_XDim, grid_YDim, grid_ZDim), dtype=numpy.int64)

        (grid_cell_XDim, grid_cell_YDim, grid_cell_ZDim,) = struct.unpack(obj.EndianChar + 'fff', Header[0x28: 0x34])
        obj.grid_cell_dim = numpy.asarray((grid_cell_XDim, grid_cell_YDim, grid_cell_ZDim), dtype=numpy.float32)

        obj.pixel_spacing = obj.grid_cell_dim / obj.grid_dim.astype(numpy.float64)
        obj.pixel_spacing /= 10.0  # convert pixel spacing in nanometers

        (obj.mapx, obj.mapy, obj.mapz,) = struct.unpack(obj.EndianChar + 'III', Header[0x40: 0x4C])
        assert (obj.mapx == 1)  # If these asserts fail the image is stored in an untested orientation
        assert (obj.mapy == 2)
        assert (obj.mapz == 3)

        (obj.min_pixel_value, obj.max_pixel_value, obj.mean_pixel_value,) = struct.unpack(obj.EndianChar + 'fff',
                                                                                          Header[0x4C:0x58])

        (obj.extended_header_size,) = struct.unpack(obj.EndianChar + 'I', Header[0x5C: 0x60])

        (obj.tile_header_size, obj.tile_header_flags,) = struct.unpack(obj.EndianChar + 'HH', Header[0x80:0x84])

        (imod_stamp,) = struct.unpack(obj.EndianChar + 'I', Header[0x98: 0x9C])
        if imod_stamp == MRC_IMOD_STAMP:
            (obj.imod_flags,) = struct.unpack(obj.EndianChar + 'I', Header[0x9C: 0xA0])

        (img_origin_x, img_origin_y, img_origin_z,) = struct.unpack(obj.EndianChar + 'fff', Header[0xC4: 0xD0])
        obj.img_origin = numpy.asarray((img_origin_x, img_origin_y, img_origin_z), numpy.float64)

        for i in range(obj.num_tiles):  # type: ignore[arg-type]
            tile_meta = obj.ReadTileMeta(mrc, i)
            obj.tile_meta.append(tile_meta)

        return obj

    @property
    def EndianChar(self) -> Literal[">", "<"]:
        return '>' if self.IsBigEndian else '<'

    @property
    def bytes_per_pixel(self) -> int:
        """Bytes per pixel of the stack's mode (IMOD mrc_format.txt); always the itemsize of ``pixel_dtype``."""
        if self.img_pixel_mode == 0:
            return 1
        elif self.img_pixel_mode == 1:
            return 2
        elif self.img_pixel_mode == 2:
            return 4  # float32 (was 2: wrong expected size and frame offsets for float stacks, Docs RC round 38)
        elif self.img_pixel_mode == 3:
            return 4
        elif self.img_pixel_mode == 4:
            return 8  # complex of two float32 (was 4)
        elif self.img_pixel_mode == 6:
            return 2
        elif self.img_pixel_mode == 16:
            return 3
        else:
            raise ValueError("Unknown pixel format")

    @property
    def pixel_dtype(self) -> DTypeLike:
        """
        :return: The numpy dtype pixels are encoded in
        """
        if self.img_pixel_mode == 0:
            dtype = numpy.uint8
        elif self.img_pixel_mode == 1:
            dtype = numpy.int16
        elif self.img_pixel_mode == 2:
            dtype = numpy.float32
        elif self.img_pixel_mode == 3:
            dtype = numpy.dtype([('real', numpy.uint16), ('i', numpy.uint16)])
        elif self.img_pixel_mode == 4:
            dtype = numpy.complex64  # two float32 (complex128 read 16 bytes per pixel)
        elif self.img_pixel_mode == 6:
            dtype = numpy.uint16
        elif self.img_pixel_mode == 16:
            dtype = numpy.dtype([('R', numpy.uint8), ('G', numpy.uint8), ('B', numpy.uint8)])
        else:
            raise ValueError("Unknown pixel format")

        sys_is_be = sys.byteorder == 'big'
        if sys_is_be != self.IsBigEndian:
            # OK, change the byte order of the numpy type
            dtype = numpy.dtype(dtype).newbyteorder(self.EndianChar)

        return dtype

    @property
    def is_float(self) -> bool:
        """True for real floating-point pixels (mode 2): they have no bit depth to set a histogram range from."""
        return bool(numpy.issubdtype(numpy.dtype(self.pixel_dtype), numpy.floating))

    @property
    def pil_pixel_mode(self) -> str:
        """
        :return: The numpy dtype pixels are encoded in
        """
        if self.img_pixel_mode == 0:
            mode = 'L'
        elif self.img_pixel_mode == 1:
            mode = 'I;16'
        elif self.img_pixel_mode == 2:
            mode = 'F'
        elif self.img_pixel_mode == 3:
            raise ValueError("Complex valued pixels are not supported")
        elif self.img_pixel_mode == 4:
            raise ValueError("Complex valued pixels are not supported")
        elif self.img_pixel_mode == 6:
            mode = 'I;16'
        elif self.img_pixel_mode == 16:
            mode = 'RGB'
        else:
            raise ValueError("Unknown pixel format")

        sys_is_be = sys.byteorder == 'big'
        if sys_is_be != self.IsBigEndian:
            # OK, change the byte order of the numpy type
            # dtype = dtype.newbyteorder(self.EndianChar)
            Warning("Endian mismatch between operating system and mrc file encoding.  Check images for correctness.")

        return mode

    def __enter__(self):
        self._temp_dir = tempfile.mkdtemp()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        nornir_shared.files.rmtree(self._temp_dir)

    @property
    def image_length_in_bytes(self) -> int:
        """
        Return the number of bytes in a tile
        """
        return self.img_shape.prod() * self.bytes_per_pixel

    def _get_image_offset(self, iTile: int) -> int:
        """
        Return the offset to the first pixel of a tile
        """
        first_image_offset = MRCFile.HeaderLength + self.extended_header_size  # type: ignore[operator]
        image_byte_size = self.img_shape.prod() * self.bytes_per_pixel

        image_offset = first_image_offset + (image_byte_size * iTile)
        return image_offset

    def get_tile_as_bytes(self, iTile: int) -> bytes:
        """
        Return bytes
        """
        image_offset = self._get_image_offset(iTile)

        self.mrc.seek(image_offset)
        image_byte_length = self.image_length_in_bytes
        image_bytes = self.mrc.read(image_byte_length)
        while len(image_bytes) < image_byte_length:
            image_bytes = image_bytes + self.mrc.read(image_byte_length - len(image_bytes))

        return image_bytes

    def _repair_out_of_bounds_pixels(self, iTile: int, camera_bpp: int):
        """
        Used to repair old mrc files where the maximum pixel values were sometimes incorrect
        :param int camera_bpp: The maximum number of bits that could be encoded by the camera capturing the image
        """
        image_bytes = self.get_tile_as_bytes(iTile)
        img = numpy.frombuffer(image_bytes, dtype=self.pixel_dtype, count=self.img_shape.prod())
        max_val = (1 << camera_bpp) - 1
        outliers = img > max_val
        (iPixels,) = numpy.where(outliers)
        corrected = img[outliers] - max_val
        # imgb = numpy.copy(img)
        # imgb[outliers] = imgb[outliers] - max_val

        self.set_pixels(iTile, iPixels, new_values=corrected.tobytes(), old_values=img[outliers].tobytes())

    def set_pixels(self, iTile: int, iPixels: NDArray[np.integer], new_values: bytes, old_values: bytes | None = None):
        """
        :param int iTile: Index of tile to update
        :param list iPixels: Indicies of pixels to update
        :param bytes new_values: Values to set on the new pixels, must match length of iPixels * self.bytes_per_pixel
        :param bytes old_values: The current values at the pixels to be corrected.  Function will raise an exception if the expected value doesn't match.  Useful in debugging and development to ensure the correct pixels are being updated
        """

        tile_offset = self._get_image_offset(iTile)
        for (i, iPixel) in enumerate(iPixels):
            error_offset = tile_offset + (self.bytes_per_pixel * iPixel)
            iValueOffset = i * self.bytes_per_pixel

            if old_values is not None:
                self.mrc.seek(error_offset)
                current_val = self.mrc.read(self.bytes_per_pixel)

                expected_value = old_values[iValueOffset:iValueOffset + self.bytes_per_pixel]
                if current_val != expected_value:
                    raise Exception("Current value does not match the expected value, likely a bug")

            new_bytes = new_values[iValueOffset:iValueOffset + self.bytes_per_pixel]

            self.mrc.seek(error_offset)
            # self.mrc.write(new_bytes)

        return

    def get_tile_as_numpy(self, iTile: int) -> NDArray:
        """
        Return a numpy array
        """
        image_bytes = self.get_tile_as_bytes(iTile)
        img = numpy.frombuffer(image_bytes, dtype=self.pixel_dtype, count=self.img_shape.prod()).reshape(self.img_shape)
        return img

    def get_tile_as_numpy_memmap(self, iTile: int) -> NDArray:
        """
        Return a numpy memmap array
        """
        image_offset = self._get_image_offset(iTile)
        return np.memmap(filename=self.mrc, mode='c', dtype=self.pixel_dtype, shape=self.img_shape.prod(),
                         offset=image_offset).reshape(self.img_shape)

    def get_tile_as_image(self, iTile: int) -> PIL.Image.Image:
        """
        Return a pillow image
        """
        image_bytes = self.get_tile_as_bytes(iTile)
        im = PIL.Image.frombytes(data=image_bytes, mode=self.pil_pixel_mode,  # type: ignore[attr-defined]
                                 size=(self.img_shape[1], self.img_shape[0]))
        im = im.convert(mode='I')
        return im

    def ReadTileMeta(self, mrc, iTile: int) -> MRCTileHeader:
        mrc.seek(MRCFile.HeaderLength + (iTile * self.tile_header_size))  # type: ignore[operator]
        TileHeader = mrc.read(self.tile_header_size)
        while len(TileHeader) < self.tile_header_size:  # type: ignore[operator]
            TileHeader = TileHeader + mrc.read(self.tile_header_size - len(TileHeader))  # type: ignore[operator]

        return MRCTileHeader.Load(iTile, TileHeader,
                                  tile_flags=self.tile_header_flags,  # type: ignore[arg-type]
                                  nm_per_pixel=self.pixel_spacing[0:2],  # type: ignore[arg-type]
                                  big_endian=self.IsBigEndian)  # type: ignore[arg-type]

    @property
    def img_shape(self) -> NDArray[np.int64]:
        """Frame shape as numpy (rows, cols) = (YDim, XDim): the MRC stores X fastest (mapc=1).

        Every caller uses it that way (reshape, memmap, Pillow size, CreateRigidTransform, mosaic_placements). It was
        (XDim, YDim), which misread non-square frames (Docs RC round 38); square frames are unchanged.
        """
        return numpy.asarray((self.img_YDim, self.img_XDim), dtype=numpy.int64)

    def __init__(self, mrc, isBigEndian: bool = False):
        self.mrc = mrc
        self.IsBigEndian = isBigEndian  # type: ignore[assignment]

        self.img_XDim = None
        self.img_YDim = None
        self.num_tiles = None
        self.img_pixel_mode = None
        self.grid_dim = None
        self.grid_cell_dim = None
        self.pixel_spacing = None  # Pixel spacing in nanometers

        self.min_pixel_value = None
        self.max_pixel_value = None
        self.mean_pixel_value = None

        self.extended_header_size = None  # Length of extended header, needed to find offset to first mrc image
        self.imod_flags = None

        self.img_origin = None

        self.tile_header_size = None
        self.tile_header_flags = None

        self.mapx = None
        self.mapy = None
        self.mapz = None

        self.tile_meta = []


class MRCTileHeaderFlags(enum.IntFlag):
    TiltAngle = 1
    PieceCoord = 2
    StageCoord = 4
    Magnification = 8
    Intensity = 16
    Exposure = 32


class MRCTileHeader:
    ID: int
    nm_per_pixel: float | NDArray[np.floating]
    tilt_angle: float | None
    piece_coords: NDArray[np.integer] | None
    stage_coords: NDArray[np.floating] | None
    mag: float | None
    intensity: float | None
    exposure: float | None

    _pixel_coords: NDArray[np.floating] | None = None  # Calculated value

    @staticmethod
    def calculate_pixel_coords(stage_coords: NDArray[np.floating], nm_per_pixel: float | NDArray[np.floating]) -> \
            NDArray[np.floating]:

        # stage_coords is in um, so convert to nm and then pixels
        nm_coord = stage_coords.astype(numpy.float64) * 1000.0  # Convert to nm
        pixel_coord = nm_coord / nm_per_pixel  # convert to pixels
        return pixel_coord

    @property
    def pixel_coords(self) -> NDArray[np.floating] | None:
        return self._pixel_coords

    @staticmethod
    def Load(tile_id: int, header, tile_flags: int, nm_per_pixel: float, big_endian: bool = False) -> MRCTileHeader:
        """
        :param tile_flags:
        :param nm_per_pixel:
        :param big_endian:
        :param tile_id: Arbitrary name for the tile we will load
        :param header: MRC File header
        """
        obj = MRCTileHeader(tile_id, nm_per_pixel)
        offset = 0

        Endian = '<'
        if big_endian:
            Endian = '>'

        # mrc_format.txt: "The short integers are signed, except for piece
        # coordinates." Parsing stage position as unsigned turns a negative
        # stage coordinate into ~+2621 px, scattering tiles that straddle the
        # stage origin. Sections whose coordinates share one sign survive it
        # because TranslateToZeroOrigin absorbs a uniform offset.
        if tile_flags & MRCTileHeaderFlags.TiltAngle:
            (obj.tilt_angle,) = struct.unpack(Endian + 'h', header[offset:offset + 2])
            obj.tilt_angle = float(obj.tilt_angle) / MRC_TILT_ANGLE_SCALE  # type: ignore[arg-type]
            offset += 2

        if tile_flags & MRCTileHeaderFlags.PieceCoord:
            # The documented exception: piece coordinates are unsigned.
            (px, py, pz,) = struct.unpack(Endian + 'HHH', header[offset:offset + 6])
            obj.piece_coords = numpy.asarray((px, py, pz))
            offset += 6

        if tile_flags & MRCTileHeaderFlags.StageCoord:
            (sx, sy,) = struct.unpack(Endian + 'hh', header[offset:offset + 4])
            obj.stage_coords = numpy.asarray((sx, sy), dtype=numpy.float32) / MRC_STAGE_COORD_SCALE
            obj._pixel_coords = MRCTileHeader.calculate_pixel_coords(obj.stage_coords, nm_per_pixel)
            offset += 4

        if tile_flags & MRCTileHeaderFlags.Magnification:
            (obj.mag,) = struct.unpack(Endian + 'h', header[offset:offset + 2])
            obj.mag = float(obj.mag) * MRC_MAGNIFICATION_SCALE  # type: ignore[arg-type]
            offset += 2

        if tile_flags & MRCTileHeaderFlags.Intensity:
            (obj.intensity,) = struct.unpack(Endian + 'h', header[offset:offset + 2])
            obj.intensity = float(obj.intensity) / MRC_INTENSITY_SCALE  # type: ignore[arg-type]
            offset += 2

        if tile_flags & MRCTileHeaderFlags.Exposure:
            (obj.exposure,) = struct.unpack(Endian + 'f', header[offset:offset + 4])
            offset += 4

        return obj

    def __init__(self, ID: int, nm_per_pixel: float | NDArray[np.floating]):
        self.ID = ID
        self.nm_per_pixel = nm_per_pixel
        self.tilt_angle = None
        self.piece_coords = None
        self.stage_coords = None  # In Microns
        self.mag = None
        self.intensity = None
        self.exposure = None

        self._pixel_coords = None  # Calculated value

    def __str__(self, *args, **kwargs) -> str:
        output = str(self.ID)

        if self.stage_coords is not None:
            output += " Stage: {0},{1}".format(self.stage_coords[0], self.stage_coords[1])

        return output


if __name__ == '__main__':
    # obj = MRCFile.Load('C:/Data/RC1/0022_150X.mrc')
    __result = MRCFile.Load('C:/Data/RC1/0060.mrc')
