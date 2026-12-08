"""Tests for VikingXML export, including Version 2 nested Sections / StosGroup."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import time
import zipfile
import xml.etree.ElementTree as ETree

import pytest

from nornir_buildmanager.exceptions import NornirUserException
from nornir_buildmanager.operations import vikingxml
from nornir_buildmanager.volumemanager.blocknode import BlockNode
from nornir_buildmanager.volumemanager.channelnode import ChannelNode
from nornir_buildmanager.volumemanager.filternode import FilterNode
from nornir_buildmanager.volumemanager.mappingnode import MappingNode
from nornir_buildmanager.volumemanager.sectionmappingsnode import SectionMappingsNode
from nornir_buildmanager.volumemanager.sectionnode import SectionNode
from nornir_buildmanager.volumemanager.stosgroupnode import StosGroupNode
from nornir_buildmanager.volumemanager.stosmapnode import StosMapNode
from nornir_buildmanager.volumemanager.tilepyramidnode import TilePyramidNode
from nornir_buildmanager.volumemanager.tilesetnode import TilesetNode
from nornir_buildmanager.volumemanager.transformnode import TransformNode
from nornir_buildmanager.volumemanager.volumenode import VolumeNode


def _build_volume_with_stos_groups(
        group_names: list[str],
        volume_path: str = "/tmp/test-volume",
) -> VolumeNode:
    """Build a minimal volume with one shared StosMap and one transform per group."""
    volume = VolumeNode.Create(Name="TestVolume", Path=volume_path)
    block = BlockNode.Create(Name="TEM", Path="TEM")
    volume.append(block)

    stos_map = StosMapNode.Create(Name="TestMap")
    stos_map.append(MappingNode.Create(5, [4]))
    block.append(stos_map)

    for group_name in group_names:
        group = StosGroupNode.Create(Name=group_name, Downsample=32)
        section_mapping = SectionMappingsNode.Create(MappedSectionNumber=4)
        transform = TransformNode.Create(Name="stos", Type="Grid", Path=f"{group_name}-4-5.stos")
        transform.ControlSectionNumber = 5
        transform.MappedSectionNumber = 4
        section_mapping.append(transform)
        group.append(section_mapping)
        block.append(group)

    return volume


def _write_pending_stos_files(volume: VolumeNode, group_name: str) -> list[str]:
    """Create on-disk .stos files for StosMap-selected transforms; return their full paths."""
    block = volume.find('Block')
    assert block is not None
    group = block.GetChildByAttrib('StosGroup', 'Name', group_name)
    assert group is not None
    written: list[str] = []
    for section_mapping in group.findall('SectionMappings'):
        for transform in section_mapping.findall('Transform'):
            os.makedirs(os.path.dirname(transform.FullPath), exist_ok=True)
            with open(transform.FullPath, 'w', encoding='utf-8') as handle:
                handle.write(f'stos:{transform.Path}\n')
            written.append(transform.FullPath)
    return written


def _parse_stos(stos_group_name: str | list[str] | None,
                group_names: list[str] | None = None) -> ETree.Element:
    """ParseStos on a volume whose groups' .stos files exist (in a temporary folder)."""
    if group_names is None:
        group_names = ['GroupA', 'GroupB']
    output_volume = ETree.Element('Volume', {'Version': '2', 'num_stos': '0'})
    temp_dir = tempfile.mkdtemp(prefix="nornir-vikingxml-")
    try:
        volume = _build_volume_with_stos_groups(group_names, volume_path=temp_dir)
        for name in group_names:
            _write_pending_stos_files(volume, name)
        vikingxml.ParseStos(volume, output_volume, 'TestMap', stos_group_name)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
    return output_volume


def _stos_group_names(output_volume: ETree.Element) -> list[str]:
    return [node.attrib['Name'] for node in output_volume.findall('StosGroup')]


def _nested_stos(output_volume: ETree.Element) -> list[ETree.Element]:
    return list(output_volume.findall('StosGroup/stos'))


def test_normalize_stos_group_names() -> None:
    assert vikingxml._normalize_stos_group_names(None) == []
    assert vikingxml._normalize_stos_group_names('Grid') == ['Grid']
    assert vikingxml._normalize_stos_group_names(['Grid', 'SliceToVolume1']) == ['Grid', 'SliceToVolume1']
    assert vikingxml._normalize_stos_group_names(['Grid', '', 'SliceToVolume1']) == ['Grid', 'SliceToVolume1']


def test_parse_stos_single_group_string() -> None:
    output = _parse_stos('GroupA')
    assert _stos_group_names(output) == ['GroupA']
    assert len(_nested_stos(output)) == 1
    assert 'GroupName' not in _nested_stos(output)[0].attrib


def test_parse_stos_multiple_groups() -> None:
    output = _parse_stos(['GroupA', 'GroupB'])
    assert _stos_group_names(output) == ['GroupA', 'GroupB']
    assert len(output.findall('StosGroup')) == 2
    assert len(_nested_stos(output)) == 2


def test_parse_stos_sets_num_stos_for_multiple_groups() -> None:
    output = _parse_stos(['GroupA', 'GroupB'])
    assert output.attrib['num_stos'] == '2'
    assert len(_nested_stos(output)) == 2


@pytest.mark.parametrize('stos_map, stos_groups, expected', [
    ('WrongMap', ['GroupA'], r"StosMap 'WrongMap' is not in the volume; existing StosMaps: TestMap"),
    ('TestMap', ['GroupA', 'MissingGroup'],
     r"StosGroup 'MissingGroup' is not in the volume; existing StosGroups: GroupA, GroupB"),
], ids=['map', 'group'])
def test_a_wrong_stos_map_or_group_fails_before_anything_is_written(tmp_path, stos_map: str, stos_groups: list[str],
                                                                    expected: str) -> None:
    """A wrong -StosMap wrote a VikingXML with no StosGroups and a wrong -StosGroup only logged; both exited 0."""
    volume = _build_volume_with_stos_groups(['GroupA', 'GroupB'], volume_path=str(tmp_path))
    for name in ('GroupA', 'GroupB'):
        _write_pending_stos_files(volume, name)
    with pytest.raises(NornirUserException, match=expected):
        vikingxml.CreateVikingXML(StosMapName=stos_map, StosGroupName=stos_groups, VolumeNode=volume,
                                  OutputFile="Test")
    assert not os.path.exists(os.path.join(str(tmp_path), 'Test.VikingXML'))
    assert not os.path.exists(os.path.join(str(tmp_path), 'TEM', 'GroupA.zip'))


@pytest.mark.parametrize('stos_group_name', [None, []])
def test_parse_stos_without_groups(stos_group_name: str | list[str] | None) -> None:
    output = _parse_stos(stos_group_name, group_names=['GroupA'])
    assert output.attrib['num_stos'] == '0'
    assert output.findall('StosGroup') == []
    assert _nested_stos(output) == []


def test_parse_stos_creates_zip_with_map_filtered_members() -> None:
    temp_dir = tempfile.mkdtemp(prefix="nornir-vikingxml-")
    try:
        volume = _build_volume_with_stos_groups(['GroupA'], volume_path=temp_dir)
        block = volume.find('Block')
        assert block is not None
        group = block.GetChildByAttrib('StosGroup', 'Name', 'GroupA')
        assert group is not None

        written = _write_pending_stos_files(volume, 'GroupA')
        assert len(written) == 1

        off_map = os.path.join(group.FullPath, 'off-map.stos')
        with open(off_map, 'w', encoding='utf-8') as handle:
            handle.write('off-map\n')

        output = ETree.Element('Volume', {'num_stos': '0'})
        vikingxml.ParseStos(volume, output, 'TestMap', 'GroupA')
        group_elem = output.find('StosGroup')
        assert group_elem is not None
        assert group_elem.attrib['Name'] == 'GroupA'
        assert group_elem.attrib['zip'] == os.path.join(block.Path, 'GroupA.zip')

        zip_path = os.path.join(block.FullPath, 'GroupA.zip')
        assert os.path.isfile(zip_path)

        expected_members = {node.attrib['path'] for node in group_elem.findall('stos')}
        assert expected_members == {'GroupA-4-5.stos'}
        assert all('/' not in name and '\\' not in name for name in expected_members)
        with zipfile.ZipFile(zip_path, 'r') as archive:
            actual = {name.replace('\\', '/') for name in archive.namelist()}
        assert actual == expected_members
        assert all('/' not in name for name in actual)
        assert not any(name.endswith('off-map.stos') for name in actual)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_parse_stos_omits_a_group_whose_sources_are_all_missing() -> None:
    output = ETree.Element('Volume', {'num_stos': '0'})
    missing = vikingxml.ParseStos(_build_volume_with_stos_groups(['GroupA'], volume_path='/nonexistent-volume'),
                                  output, 'TestMap', 'GroupA')
    assert output.find('StosGroup') is None
    assert output.attrib['num_stos'] == '0'
    assert missing == [], 'a missing file is logged, not raised: the rest of the volume is usable'


def test_a_missing_stos_is_left_out_of_both_the_vikingxml_and_the_zip(tmp_path,
                                                                     caplog: pytest.LogCaptureFixture) -> None:
    """The zip skipped a missing .stos while the VikingXML still listed it (Docs RC, 2026-12-06)."""
    volume = _build_volume_with_stos_groups(['GroupA'], volume_path=str(tmp_path))
    block = volume.find('Block')
    assert block is not None
    block.GetChildByAttrib('StosMap', 'Name', 'TestMap').append(MappingNode.Create(6, [7]))
    group = block.GetChildByAttrib('StosGroup', 'Name', 'GroupA')
    mapping = SectionMappingsNode.Create(MappedSectionNumber=7)
    absent = TransformNode.Create(Name="stos", Type="Grid", Path="GroupA-7-6.stos")
    absent.ControlSectionNumber = 6
    absent.MappedSectionNumber = 7
    mapping.append(absent)
    group.append(mapping)
    written = _write_pending_stos_files(volume, 'GroupA')
    os.remove(absent.FullPath)
    (present,) = [path for path in written if path != absent.FullPath]

    output = ETree.Element('Volume', {'num_stos': '0'})
    with caplog.at_level(logging.INFO):
        missing = vikingxml.ParseStos(volume, output, 'TestMap', 'GroupA')

    assert missing == []
    listed = {node.attrib['path'] for node in output.findall('StosGroup/stos')}
    assert listed == {os.path.basename(present)}
    assert output.attrib['num_stos'] == '1'
    assert set(_zip_members(os.path.join(block.FullPath, 'GroupA.zip'))) == listed

    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1
    assert '7 -> 6' in errors[0] and 'GroupA' in errors[0] and absent.FullPath in errors[0]


def test_parse_stos_skips_zip_rewrite_when_fresh() -> None:
    temp_dir = tempfile.mkdtemp(prefix="nornir-vikingxml-")
    try:
        volume = _build_volume_with_stos_groups(['GroupA'], volume_path=temp_dir)
        block = volume.find('Block')
        assert block is not None
        _write_pending_stos_files(volume, 'GroupA')

        output = ETree.Element('Volume', {'num_stos': '0'})
        vikingxml.ParseStos(volume, output, 'TestMap', 'GroupA')
        zip_path = os.path.join(block.FullPath, 'GroupA.zip')
        assert os.path.isfile(zip_path)
        first_mtime = os.path.getmtime(zip_path)

        time.sleep(0.05)
        output2 = ETree.Element('Volume', {'num_stos': '0'})
        vikingxml.ParseStos(volume, output2, 'TestMap', 'GroupA')
        group = output2.find('StosGroup')
        assert group is not None
        assert group.attrib['zip'] == os.path.join(block.Path, 'GroupA.zip')
        assert os.path.getmtime(zip_path) == first_mtime
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_a_touched_stos_with_the_same_bytes_keeps_the_members_and_is_read_once(tmp_path,
                                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """A source whose mtime moved but whose bytes did not is CRC-checked once; its new mtime is then recorded."""
    volume = _build_volume_with_stos_groups(['GroupA'], volume_path=str(tmp_path))
    block = volume.find('Block')
    assert block is not None
    (stos_path,) = _write_pending_stos_files(volume, 'GroupA')
    vikingxml.ParseStos(volume, ETree.Element('Volume', {'num_stos': '0'}), 'TestMap', 'GroupA')
    zip_path = os.path.join(block.FullPath, 'GroupA.zip')
    members_before = _zip_raw_members(zip_path)

    touched = os.path.getmtime(stos_path) + 1.0
    os.utime(stos_path, (touched, touched))
    opens = _count_stos_opens(monkeypatch)
    vikingxml.ParseStos(volume, ETree.Element('Volume', {'num_stos': '0'}), 'TestMap', 'GroupA')
    assert opens == [stos_path], 'only the touched member is read, once'
    assert _zip_raw_members(zip_path) == members_before, 'member headers and data are unchanged'

    opens.clear()
    vikingxml.ParseStos(volume, ETree.Element('Volume', {'num_stos': '0'}), 'TestMap', 'GroupA')
    assert opens == [], 'the new mtime was recorded'


def _count_stos_opens(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record every open() of a .stos file from here on; return the (live) list of opened paths."""
    opened: list[str] = []
    real_open = open

    def counting_open(file, *args, **kwargs):
        if isinstance(file, (str, os.PathLike)) and os.fspath(file).endswith('.stos'):
            opened.append(os.fspath(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr('builtins.open', counting_open)
    return opened


def _zip_raw_members(zip_path: str) -> bytes:
    """The zip's bytes before its central directory: every member's local header and data."""
    with zipfile.ZipFile(zip_path) as archive:
        start_dir = archive.start_dir
    with open(zip_path, 'rb') as handle:
        return handle.read(start_dir)


def test_an_unchanged_export_reads_no_stos(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A re-run with nothing changed only stats the sources (James, q001013 'stat-manifest')."""
    volume = _build_volume_with_stos_groups(['GroupA', 'GroupB'], volume_path=str(tmp_path))
    for name in ('GroupA', 'GroupB'):
        _write_pending_stos_files(volume, name)
    vikingxml.ParseStos(volume, ETree.Element('Volume', {'num_stos': '0'}), 'TestMap', ['GroupA', 'GroupB'])

    opens = _count_stos_opens(monkeypatch)
    vikingxml.ParseStos(volume, ETree.Element('Volume', {'num_stos': '0'}), 'TestMap', ['GroupA', 'GroupB'])
    assert opens == []


def test_the_zip_members_are_the_bytes_zipfile_write_makes(tmp_path) -> None:
    """The stat manifest only adds member comments to the central directory; headers and data are as before."""
    sources = []
    for name in ('a.stos', 'b.stos'):
        path = tmp_path / name
        path.write_text(f'stos:{name}\n' * 50, encoding='utf-8')
        sources.append((str(path), name))
    plain = str(tmp_path / 'plain.zip')
    with zipfile.ZipFile(plain, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path, name in sources:
            archive.write(path, arcname=name)
    with_manifest = str(tmp_path / 'manifest.zip')
    with zipfile.ZipFile(with_manifest, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path, name in sources:
            vikingxml._write_zip_member(archive, path, name)

    assert _zip_raw_members(with_manifest) == _zip_raw_members(plain)
    with zipfile.ZipFile(with_manifest) as archive:
        for (path, _name), info in zip(sources, archive.infolist()):
            assert info.comment == b'mtime_ns=%d' % os.stat(path).st_mtime_ns


def test_a_zip_without_a_manifest_is_crc_checked_once_then_gets_one(tmp_path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    """A zip written by older code (no member comments) falls back to the CRC check once."""
    sources = []
    for name in ('a.stos', 'b.stos'):
        path = tmp_path / name
        path.write_text(f'stos:{name}\n', encoding='utf-8')
        sources.append((str(path), name))
    zip_path = str(tmp_path / 'G.zip')
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path, name in sources:
            archive.write(path, arcname=name)
    members_before = _zip_raw_members(zip_path)

    opens = _count_stos_opens(monkeypatch)
    assert vikingxml._stos_group_zip_is_fresh(zip_path, sources)
    assert sorted(opens) == sorted(path for path, _name in sources)
    assert _zip_raw_members(zip_path) == members_before
    with zipfile.ZipFile(zip_path) as archive:
        assert all(info.comment.startswith(b'mtime_ns=') for info in archive.infolist())

    opens.clear()
    assert vikingxml._stos_group_zip_is_fresh(zip_path, sources)
    assert opens == []


def test_parse_stos_rewrites_zip_when_stale() -> None:
    temp_dir = tempfile.mkdtemp(prefix="nornir-vikingxml-")
    try:
        volume = _build_volume_with_stos_groups(['GroupA'], volume_path=temp_dir)
        block = volume.find('Block')
        assert block is not None
        written = _write_pending_stos_files(volume, 'GroupA')

        output = ETree.Element('Volume', {'num_stos': '0'})
        vikingxml.ParseStos(volume, output, 'TestMap', 'GroupA')
        zip_path = os.path.join(block.FullPath, 'GroupA.zip')
        first_mtime = os.path.getmtime(zip_path)

        time.sleep(0.05)
        newer = first_mtime + 5.0
        os.utime(written[0], (newer, newer))

        output2 = ETree.Element('Volume', {'num_stos': '0'})
        vikingxml.ParseStos(volume, output2, 'TestMap', 'GroupA')
        group = output2.find('StosGroup')
        assert group is not None
        assert group.attrib['zip'] == os.path.join(block.Path, 'GroupA.zip')
        assert os.path.getmtime(zip_path) > first_mtime
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def _zip_members(zip_path: str) -> dict[str, bytes]:
    with zipfile.ZipFile(zip_path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


@pytest.mark.parametrize('same_size', [True, False])
def test_parse_stos_rewrites_zip_when_a_restored_older_stos_differs(same_size: bool) -> None:
    """A .stos restored from a backup is older than the zip; the zip must still be rebuilt with its bytes."""
    temp_dir = tempfile.mkdtemp(prefix="nornir-vikingxml-")
    try:
        volume = _build_volume_with_stos_groups(['GroupA'], volume_path=temp_dir)
        block = volume.find('Block')
        assert block is not None
        (stos_path,) = _write_pending_stos_files(volume, 'GroupA')
        vikingxml.ParseStos(volume, ETree.Element('Volume', {'num_stos': '0'}), 'TestMap', 'GroupA')
        zip_path = os.path.join(block.FullPath, 'GroupA.zip')

        with open(stos_path, 'rb') as handle:
            original = handle.read()
        restored = original.replace(b'stos:', b'STOS:') if same_size else original + b'restored\n'
        assert restored != original and (len(restored) == len(original)) == same_size
        with open(stos_path, 'wb') as handle:
            handle.write(restored)
        older = os.path.getmtime(zip_path) - 3600
        os.utime(stos_path, (older, older))

        vikingxml.ParseStos(volume, ETree.Element('Volume', {'num_stos': '0'}), 'TestMap', 'GroupA')
        assert _zip_members(zip_path) == {os.path.basename(stos_path): restored}
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_stos_group_zip_is_fresh_checks_membership_and_bytes() -> None:
    temp_dir = tempfile.mkdtemp(prefix="nornir-vikingxml-")
    try:
        sources = []
        for name in ('a.stos', 'b.stos'):
            path = os.path.join(temp_dir, name)
            with open(path, 'w', encoding='utf-8') as handle:
                handle.write(f'stos:{name}\n')
            sources.append((path, name))
        zip_path = os.path.join(temp_dir, 'G.zip')
        with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            for path, name in sources:
                archive.write(path, arcname=name)
        later = os.path.getmtime(sources[-1][0]) + 60
        os.utime(zip_path, (later, later))

        assert vikingxml._stos_group_zip_is_fresh(zip_path, sources)
        assert not vikingxml._stos_group_zip_is_fresh(zip_path, sources[:1]), 'a removed file'
        extra = os.path.join(temp_dir, 'c.stos')
        with open(extra, 'w', encoding='utf-8') as handle:
            handle.write('stos:c.stos\n')
        os.utime(extra, (later - 120, later - 120))
        assert not vikingxml._stos_group_zip_is_fresh(zip_path, [*sources, (extra, 'c.stos')]), 'an added file'
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_create_vikingxml_version_2_sections_wrapper() -> None:
    temp_dir = tempfile.mkdtemp(prefix="nornir-vikingxml-")
    try:
        volume = VolumeNode.Create(Name="TestVolume", Path=temp_dir)
        block = BlockNode.Create(Name="TEM", Path="TEM")
        volume.append(block)
        section = SectionNode.Create(1, "0001", "0001")
        block.append(section)
        os.makedirs(section.FullPath, exist_ok=True)

        vikingxml.CreateVikingXML(VolumeNode=volume, OutputFile="Test")
        xml_path = os.path.join(temp_dir, "Test.VikingXML")
        assert os.path.isfile(xml_path)

        root = ETree.parse(xml_path).getroot()
        assert root.attrib.get('Version') == '2'
        assert root.find('Sections') is not None
        assert root.find('Section') is None
        assert len(root.findall('Sections/Section')) == 1
        assert root.attrib.get('num_sections') == '1'

        with open(xml_path, encoding='utf-8') as handle:
            text = handle.read()
        assert '\n' in text
        assert '  <Sections>' in text or '\t<Sections>' in text
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def _create_with_host(temp_dir: str, host: str | None, about_host: str | None) -> ETree.Element:
    """CreateVikingXML on a one-section volume in ``temp_dir/vol``; About.xml there when ``about_host`` is given."""
    volume_dir = os.path.join(temp_dir, 'vol')
    volume = VolumeNode.Create(Name="TestVolume", Path=volume_dir)
    block = BlockNode.Create(Name="TEM", Path="TEM")
    volume.append(block)
    section = SectionNode.Create(1, "0001", "0001")
    block.append(section)
    os.makedirs(section.FullPath, exist_ok=True)
    if about_host is not None:
        with open(os.path.join(volume_dir, 'About.xml'), 'w', encoding='utf-8') as handle:
            handle.write(f'<?xml version="1.0"?>\n<Volume host="{about_host}"/>\n')
    vikingxml.CreateVikingXML(VolumeNode=volume, OutputFile="Test", Host=host)
    return ETree.parse(os.path.join(volume_dir, "Test.VikingXML")).getroot()


@pytest.mark.parametrize('about_host', [None, 'http://about.example/volumes'], ids=['no-about', 'about'])
def test_create_vikingxml_host_sets_volume_path(about_host: str | None) -> None:
    """-Host is the volume URL Viking loads from, with or without an About.xml (docs tutorial, 2026-12-06)."""
    temp_dir = tempfile.mkdtemp(prefix="nornir-vikingxml-")
    try:
        root = _create_with_host(temp_dir, 'http://tiles.example/RC2_4Square', about_host)
        assert root.attrib.get('path') == 'http://tiles.example/RC2_4Square'
        assert len(root.findall('Sections/Section')) == 1
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_create_vikingxml_path_from_about_xml_without_host() -> None:
    temp_dir = tempfile.mkdtemp(prefix="nornir-vikingxml-")
    try:
        root = _create_with_host(temp_dir, None, 'http://about.example/volumes')
        # The About.xml host joined with the volume's path below it (none here).
        assert root.attrib.get('path') == 'http://about.example/volumes/'
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_a_rebuild_without_host_keeps_the_previous_path() -> None:
    """A TEMAlign re-run (no -Host, no About.xml) keeps the path an earlier CreateVikingXML -Host wrote (docs
    tutorial, 2026-12-06); a later -Host still replaces it."""
    temp_dir = tempfile.mkdtemp(prefix="nornir-vikingxml-")
    try:
        _create_with_host(temp_dir, 'http://tiles.example/RC2_4Square', None)
        assert _create_with_host(temp_dir, None, None).attrib.get('path') == 'http://tiles.example/RC2_4Square'
        assert _create_with_host(temp_dir, 'http://new.example/v', None).attrib.get('path') == 'http://new.example/v'
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_without_host_or_about_xml_there_is_no_path() -> None:
    temp_dir = tempfile.mkdtemp(prefix="nornir-vikingxml-")
    try:
        assert 'path' not in _create_with_host(temp_dir, None, None).attrib
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def _read_bytes(path: str) -> bytes | None:
    if not os.path.isfile(path):
        return None
    with open(path, 'rb') as handle:
        return handle.read()


def test_the_vikingxml_is_replaced_once_never_rewritten_in_place(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """While the About.xml merge and the volume path are applied, the .VikingXML still holds the previous export,
    so a Viking opening the volume then never reads a partial file (Docs RC, 2026-12-06)."""
    final_path = os.path.join(str(tmp_path), 'vol', 'Test.VikingXML')
    _create_with_host(str(tmp_path), 'http://first.example/v', 'http://about.example/volumes')
    previous = _read_bytes(final_path)
    assert previous is not None

    seen: list[bytes | None] = []
    for name in ('RecursiveMergeAboutXML', 'MergeAboutXML', 'SetVolumePath'):
        real = getattr(vikingxml, name)

        def snapshot(*args, _real=real, **kwargs):
            seen.append(_read_bytes(final_path))
            result = _real(*args, **kwargs)
            seen.append(_read_bytes(final_path))
            return result

        monkeypatch.setattr(vikingxml, name, snapshot)

    root = _create_with_host(str(tmp_path), 'http://second.example/v', 'http://about.example/volumes')
    assert root.attrib.get('path') == 'http://second.example/v'
    assert len(seen) >= 6
    assert all(snapshot == previous for snapshot in seen), 'the .VikingXML changed before the final swap'
    assert not os.path.exists(final_path + '.tmp')


def test_the_swapped_in_vikingxml_has_the_bytes_the_in_place_writes_made(tmp_path,
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """Writing through a temp file changes nothing in the file: the bytes equal the old in-place sequence (write,
    About.xml merge, SetVolumePath) applied to the same pre-merge text in the same folder."""
    pre_merge: list[str] = []
    real_merge = vikingxml.RecursiveMergeAboutXML

    def capture(path, xml_file_name, *args, **kwargs):
        with open(xml_file_name, encoding='utf-8') as handle:
            pre_merge.append(handle.read())
        return real_merge(path, xml_file_name, *args, **kwargs)

    monkeypatch.setattr(vikingxml, 'RecursiveMergeAboutXML', capture)
    host = 'http://tiles.example/RC2_4Square'
    _create_with_host(str(tmp_path), host, 'http://about.example/volumes')
    monkeypatch.undo()

    volume_dir = os.path.join(str(tmp_path), 'vol')
    in_place = os.path.join(volume_dir, 'InPlace.VikingXML')
    with open(in_place, 'w', encoding='utf-8') as handle:
        handle.write(pre_merge[0])
    vikingxml.RecursiveMergeAboutXML(volume_dir, in_place)
    vikingxml.SetVolumePath(in_place, host)

    assert _read_bytes(os.path.join(volume_dir, 'Test.VikingXML')) == _read_bytes(in_place)


def test_parse_stos_returns_mappings_without_transform(tmp_path) -> None:
    """A StosMap pair with no transform in the group is reported, not silently dropped (RC1 2026-12-01)."""
    volume = _build_volume_with_stos_groups(['GroupA'], volume_path=str(tmp_path))
    _write_pending_stos_files(volume, 'GroupA')
    block = volume.find('Block')
    assert block is not None
    block.GetChildByAttrib('StosMap', 'Name', 'TestMap').append(MappingNode.Create(5, [6]))
    output = ETree.Element('Volume', {'Version': '2', 'num_stos': '0'})
    missing = vikingxml.ParseStos(volume, output, 'TestMap', 'GroupA')
    assert missing == ['GroupA: 6 -> 5']
    assert output.attrib['num_stos'] == '1'


def test_create_vikingxml_writes_then_fails_on_missing_stos() -> None:
    temp_dir = tempfile.mkdtemp(prefix="nornir-vikingxml-")
    try:
        volume = _build_volume_with_stos_groups(['GroupA'], volume_path=temp_dir)
        block = volume.find('Block')
        assert block is not None
        block.GetChildByAttrib('StosMap', 'Name', 'TestMap').append(MappingNode.Create(5, [6]))
        _write_pending_stos_files(volume, 'GroupA')
        with pytest.raises(NornirUserException, match="6 -> 5"):
            vikingxml.CreateVikingXML(StosMapName='TestMap', StosGroupName='GroupA', VolumeNode=volume,
                                      OutputFile="Test")
        assert os.path.isfile(os.path.join(temp_dir, "Test.VikingXML"))
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_a_cmp_only_section_row_is_not_a_missing_stos() -> None:
    """A FinalStosMap row of a section with no TEM channel has no transform in a TEM group by design (Docs RC on
    1.7.42: TEMAlign's Grid32 export failed on 697 -> 696); a TEM section's missing row still fails."""
    temp_dir = tempfile.mkdtemp(prefix="nornir-vikingxml-")
    try:
        volume = _build_volume_with_stos_groups(['GroupA'], volume_path=temp_dir)
        block = volume.find('Block')
        assert block is not None
        for number, channel_name in ((4, 'TEM'), (5, 'TEM'), (6, 'G')):
            section = SectionNode.Create(number)
            block.append(section)
            section.append(ChannelNode.Create(channel_name))
        block.GetChildByAttrib('StosMap', 'Name', 'TestMap').append(MappingNode.Create(5, [6]))
        output = ETree.Element('Volume', {'Version': '2', 'num_stos': '0'})
        _write_pending_stos_files(volume, 'GroupA')
        assert vikingxml.ParseStos(volume, output, 'TestMap', 'GroupA') == []

        section_7 = SectionNode.Create(7)
        block.append(section_7)
        section_7.append(ChannelNode.Create('TEM'))
        block.GetChildByAttrib('StosMap', 'Name', 'TestMap').append(MappingNode.Create(5, [7]))
        output = ETree.Element('Volume', {'Version': '2', 'num_stos': '0'})
        assert vikingxml.ParseStos(volume, output, 'TestMap', 'GroupA') == ['GroupA: 7 -> 5']
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def _export_groups(temp_dir: str, group_names: list[str]) -> ETree.Element:
    """CreateVikingXML for *group_names* of a three-group volume in *temp_dir*; return the written root."""
    volume = _build_volume_with_stos_groups(['GroupA', 'GroupB', 'GroupC'], volume_path=temp_dir)
    for name in group_names:
        _write_pending_stos_files(volume, name)
    vikingxml.CreateVikingXML(StosMapName='TestMap', StosGroupName=group_names, VolumeNode=volume,
                              OutputFile="Test")
    return ETree.parse(os.path.join(temp_dir, "Test.VikingXML")).getroot()


def _set_default_stos_group(temp_dir: str, attr_name: str, value: str) -> None:
    """Add a DefaultStosGroup attribute to the exported file, as a user does by hand."""
    xml_path = os.path.join(temp_dir, "Test.VikingXML")
    tree = ETree.parse(xml_path)
    tree.getroot().attrib[attr_name] = value
    tree.write(xml_path, encoding='unicode')


def test_a_rebuild_keeps_a_hand_added_default_stos_group() -> None:
    """A rewrite keeps the DefaultStosGroup a user added, under the name they used, while the group is exported."""
    temp_dir = tempfile.mkdtemp(prefix="nornir-vikingxml-")
    try:
        _export_groups(temp_dir, ['GroupA', 'GroupB'])
        _set_default_stos_group(temp_dir, 'DefaultStosGroup', 'GroupB')
        root = _export_groups(temp_dir, ['GroupA', 'GroupB'])
        assert root.attrib.get('DefaultStosGroup') == 'GroupB'
        assert [g.attrib['Name'] for g in root.findall('StosGroup')] == ['GroupB', 'GroupA']
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_a_rebuild_that_leaves_out_a_stos_group_warns_once(caplog: pytest.LogCaptureFixture) -> None:
    """Leaving a group off the command line drops it from the file (intended), with one warning naming it."""
    temp_dir = tempfile.mkdtemp(prefix="nornir-vikingxml-")
    try:
        _export_groups(temp_dir, ['GroupA', 'GroupB', 'GroupC'])
        caplog.clear()
        with caplog.at_level(logging.INFO):
            root = _export_groups(temp_dir, ['GroupB'])
        assert [g.attrib['Name'] for g in root.findall('StosGroup')] == ['GroupB']
        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert 'GroupA, GroupC' in warnings[0]

        caplog.clear()
        with caplog.at_level(logging.INFO):
            _export_groups(temp_dir, ['GroupB'])
        assert not [r for r in caplog.records if r.levelno == logging.WARNING], 'nothing dropped, nothing to say'
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_a_kept_default_stos_group_is_listed_first() -> None:
    """Viking before 1.2.157 opens the first StosGroup listed, so the kept default moves first; the others keep
    their order, and the StosGroups still follow the Sections."""
    temp_dir = tempfile.mkdtemp(prefix="nornir-vikingxml-")
    try:
        _export_groups(temp_dir, ['GroupA', 'GroupB', 'GroupC'])
        _set_default_stos_group(temp_dir, 'DefaultStosGroup', 'GroupC')
        root = _export_groups(temp_dir, ['GroupA', 'GroupB', 'GroupC'])
        assert [g.attrib['Name'] for g in root.findall('StosGroup')] == ['GroupC', 'GroupA', 'GroupB']
        tags = [child.tag for child in root]
        assert tags.index('Sections') < tags.index('StosGroup')
        assert len(root.findall('StosGroup/stos')) == 3
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_a_rebuild_drops_a_default_stos_group_that_is_no_longer_exported(caplog: pytest.LogCaptureFixture) -> None:
    """A DefaultStosGroup naming a group the new file lacks is dropped with a warning, not kept dangling.

    Dropping it is intended, so it is a WARNING (not an ERROR) naming the dropped group and the exported ones.
    """
    temp_dir = tempfile.mkdtemp(prefix="nornir-vikingxml-")
    try:
        _export_groups(temp_dir, ['GroupA', 'GroupB'])
        _set_default_stos_group(temp_dir, 'defaultstosgroup', 'GroupB')
        caplog.clear()
        with caplog.at_level(logging.INFO):
            root = _export_groups(temp_dir, ['GroupA'])
        assert not any(name.lower() == 'defaultstosgroup' for name in root.attrib)
        assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
        warnings = [r.getMessage() for r in caplog.records
                    if r.levelno == logging.WARNING and 'defaultstosgroup' in r.getMessage().lower()]
        assert len(warnings) == 1
        assert '"GroupB"' in warnings[0] and 'GroupA' in warnings[0]
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def _write_text(path: str, text: str) -> str:
    with open(path, 'w', encoding='utf-8') as handle:
        handle.write(text)
    return path


def test_about_xml_merges_into_direct_children_only(tmp_path) -> None:
    """An About.xml <Scale> under <Volume> merges into the Volume's own Scale, not into nested ones of that name."""
    volume_xml = _write_text(os.path.join(str(tmp_path), 'V.VikingXML'),
                             '<Volume Name="V"><Sections><Section Number="1">'
                             '<Scale UnitsOfMeasure="nm" UnitsPerPixel="4"/></Section></Sections></Volume>')
    about_xml = _write_text(os.path.join(str(tmp_path), 'About.xml'),
                            '<Volume host="http://h/v"><Scale UnitsOfMeasure="nm" Source="about"/></Volume>')

    vikingxml.MergeAboutXML(volume_xml, about_xml)

    root = ETree.parse(volume_xml).getroot()
    nested = root.find('Sections/Section/Scale')
    assert nested is not None and 'Source' not in nested.attrib, 'merged into a nested element'
    top = root.find('Scale')
    assert top is not None and top.attrib.get('Source') == 'about', 'the Volume had no Scale of its own: it is added'


def test_about_xml_root_mismatch_is_logged(tmp_path, caplog: pytest.LogCaptureFixture) -> None:
    volume_xml = _write_text(os.path.join(str(tmp_path), 'V.VikingXML'), '<Volume Name="V" Version="2"/>')
    about_xml = _write_text(os.path.join(str(tmp_path), 'About.xml'),
                            '<Volume Name="Other" host="http://h/v" Owner="lab"><Note/></Volume>')

    with caplog.at_level(logging.INFO):
        url = vikingxml.MergeAboutXML(volume_xml, about_xml)

    root = ETree.parse(volume_xml).getroot()
    assert url == 'http://h/v/' and root.attrib.get('path') == 'http://h/v/', 'the host is still applied'
    assert 'Owner' not in root.attrib and root.find('Note') is None
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert 'Name="Other"' in warnings[0] and '"V"' in warnings[0] and 'skipped' in warnings[0]


def _export_with_about(temp_dir: str, about: str | None, host: str | None = None) -> ETree.Element:
    """CreateVikingXML on a one-section volume in ``temp_dir/vol``, with ``about`` as its About.xml (None: no file)."""
    about_path = os.path.join(temp_dir, 'vol', 'About.xml')
    if os.path.exists(about_path):
        os.remove(about_path)
    if about is not None:
        os.makedirs(os.path.dirname(about_path), exist_ok=True)
        _write_text(about_path, about)
    return _create_with_host(temp_dir, host, None)


def _logged_no_volume_path(caplog: pytest.LogCaptureFixture) -> bool:
    return any('has no volume path' in r.getMessage() for r in caplog.records)


def test_an_about_xml_path_is_the_volume_url_over_the_previous_export(tmp_path,
                                                                      caplog: pytest.LogCaptureFixture) -> None:
    """A path in About.xml counts as the volume URL: no "no volume path" message, and the previous export's path
    does not overwrite it (Docs RC, 2026-12-06)."""
    _export_with_about(str(tmp_path), None, host='http://old.example/v')
    caplog.clear()
    with caplog.at_level(logging.INFO):
        root = _export_with_about(str(tmp_path), '<Volume path="http://about.example/v"/>')
    assert root.attrib.get('path') == 'http://about.example/v'
    assert not _logged_no_volume_path(caplog)


def test_no_volume_path_is_logged_only_when_there_is_none(tmp_path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO):
        root = _export_with_about(str(tmp_path), None)
    assert 'path' not in root.attrib
    assert _logged_no_volume_path(caplog)

    caplog.clear()
    with caplog.at_level(logging.INFO):
        _export_with_about(str(tmp_path), '<Volume path="http://about.example/v"/>')
    assert not _logged_no_volume_path(caplog)


def test_stos_map_and_group_check_on_a_saved_and_loaded_volume(tmp_path) -> None:
    """The check finds the maps and groups of a volume saved and loaded through VolumeManager (linked Blocks)."""
    import importlib.util

    from nornir_buildmanager.volumemanager import VolumeManager

    path = os.path.join(os.path.dirname(__file__), 'test_stos_warp_metrics_keeps_stos.py')
    spec = importlib.util.spec_from_file_location('_warp_metrics_helpers_vx', path)
    assert spec is not None and spec.loader is not None
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)

    volume = VolumeManager.Load(helpers.make_volume(str(tmp_path)))
    vikingxml._require_stos_map_and_groups(volume, 'FinalStosMap', ['Grid32'])
    with pytest.raises(NornirUserException, match="existing StosMaps: FinalStosMap"):
        vikingxml._require_stos_map_and_groups(volume, 'SliceToVolume', ['Grid32'])


def test_about_xml_section_channel_info_merges_into_the_sections_container() -> None:
    """About.xml's <Volume><Section Number=N><ChannelInfo> reaches the export's <Volume><Sections><Section Number=N>.

    1.7.39 (a8be930) matched only direct <Volume> children, so it added About's first Section as a bare <Section>
    under <Volume> and dropped every other one: RC1 lost its CMP overlays (Build2 RC RC1, 2026-12-07).
    """
    from xml.dom import minidom

    volume = minidom.parseString(
        '<Volume name="RC1"><Scale><X UnitsOfMeasure="nm" UnitsPerPixel="2.18"/></Scale><Sections>'
        '<Section Number="1" Path="0001"/><Section Number="30" Path="0030"/><Section Number="31" Path="0031"/>'
        '</Sections></Volume>').documentElement
    about = minidom.parseString(
        '<Volume name="RC1"><Scale><X UnitsOfMeasure="nm" UnitsPerPixel="2.18"/></Scale>'
        '<Section Number="1"><ChannelInfo><Channel Section="0" Channel="GABA"/></ChannelInfo></Section>'
        '<Section Number="30"><ChannelInfo><Channel Channel="Taurine"/></ChannelInfo></Section>'
        '<Section Number="999"><ChannelInfo><Channel Channel="AGB"/></ChannelInfo></Section>'
        '</Volume>').documentElement

    vikingxml.MergeElements(volume, about)

    direct = [c.nodeName for c in volume.childNodes if c.nodeType == c.ELEMENT_NODE]
    assert 'Section' not in direct
    sections = {s.getAttribute('Number'): s for s in volume.getElementsByTagName('Section')}
    assert sorted(sections) == ['1', '30', '31']
    assert [c.getAttribute('Channel') for c in sections['1'].getElementsByTagName('Channel')] == ['GABA']
    assert [c.getAttribute('Channel') for c in sections['30'].getElementsByTagName('Channel')] == ['Taurine']
    assert sections['31'].getElementsByTagName('ChannelInfo') == []
    assert sections['1'].getAttribute('Path') == '0001'
    # a8be930's protection stays: the Volume Scale is merged once, not into nested Scales.
    assert len([c for c in volume.childNodes if c.nodeName == 'Scale']) == 1


def test_a_lowercase_about_xml_section_merges_only_into_the_section_with_its_number() -> None:
    """RC1's About.xml writes name/number/path in lower case with its own values (name="0", path="0030"); the
    export writes Number/Name/Path ("0", "0000", "TEM\\0030"). Matched case-sensitively they shared no attribute, so
    each About.xml Section matched every exported Section and section 0's stains reached all of them."""
    from xml.dom import minidom

    volume = minidom.parseString(
        '<Volume Name="RC1"><Sections>'
        '<Section Number="0" Path="TEM\\0000" Name="0000"/><Section Number="1" Path="TEM\\0001" Name="0001"/>'
        '<Section Number="30" Path="TEM\\0030" Name="0030"/><Section Number="31" Path="TEM\\0031" Name="0031"/>'
        '</Sections></Volume>').documentElement
    about = minidom.parseString(
        '<Volume Name="RC1">'
        '<Section name="0" number="0"><ChannelInfo>'
        '<Channel Section="0000" Channel="Glutamate" Color="0x0000FF"/>'
        '<Channel Section="0000" Channel="GABA" Color="0xFF0000"/></ChannelInfo></Section>'
        '<Section name="1" number ="1"><ChannelInfo>'
        '<Channel Section="Selected" Channel="Selected" Color="0xFFFFFF"/>'
        '<Channel Section="0000" Channel="GABA" Color="0xFF0000"/></ChannelInfo></Section>'
        '<Section number="0030" path="0030"><ChannelInfo>'
        '<Channel Section="Selected" Channel="TEM" Color="0xFFFFFF"/></ChannelInfo></Section>'
        '</Volume>').documentElement

    vikingxml.MergeElements(volume, about)

    sections = {s.getAttribute('Number'): s for s in volume.getElementsByTagName('Section')}
    channels = {number: [c.getAttribute('Channel') for c in section.getElementsByTagName('Channel')]
                for number, section in sections.items()}
    assert channels == {'0': ['Glutamate', 'GABA'], '1': ['Selected', 'GABA'], '30': ['TEM'], '31': []}
    for section in sections.values():
        assert len(section.getElementsByTagName('ChannelInfo')) <= 1
        assert not section.hasAttribute('name') and not section.hasAttribute('number')
        assert not section.hasAttribute('path')
    assert sections['0'].getAttribute('Name') == '0000' and sections['30'].getAttribute('Path') == 'TEM\\0030'


def _volume_with_section_scales(scales: dict[int, float], center: int = 5,
                                cmp_scale: float | None = None) -> VolumeNode:
    """A volume whose sections have the given TEM Scales, a StosMap centred on *center* and a StosGroup whose
    transforms register each other section to *center* on TEM. *cmp_scale* adds a CMP channel to the root."""
    volume = VolumeNode.Create(Name="TestVolume", Path="/tmp/test-volume")
    block = BlockNode.Create(Name="TEM", Path="TEM")
    volume.append(block)
    for number, nm in scales.items():
        section = SectionNode.Create(number)
        block.append(section)
        channel = ChannelNode.Create('TEM')
        section.append(channel)
        channel.SetScale(nm)
        if number == center and cmp_scale is not None:
            cmp = ChannelNode.Create('CMP')
            section.append(cmp)
            cmp.SetScale(cmp_scale)

    stos_map = StosMapNode.Create(Name="TestMap")
    stos_map.CenterSection = center
    mapped = [n for n in scales if n != center]
    stos_map.append(MappingNode.Create(center, mapped))
    block.append(stos_map)

    group = StosGroupNode.Create(Name="SliceToVolume1", Downsample=1)
    for number in mapped:
        section_mapping = SectionMappingsNode.Create(MappedSectionNumber=number)
        transform = TransformNode.Create(Name="stos", Type="Grid", Path=f"{number}-{center}.stos",
                                         attrib={'ControlChannelName': 'TEM', 'MappedChannelName': 'TEM'})
        transform.ControlSectionNumber = center
        transform.MappedSectionNumber = number
        section_mapping.append(transform)
        group.append(section_mapping)
    block.append(group)
    return volume


@pytest.mark.parametrize('wrong_nm', [2.6, 1.5], ids=['larger', 'smaller'])
def test_the_volume_scale_is_the_root_sections_scale(wrong_nm: float) -> None:
    """Review q001083: one section with a wrong pixel size no longer sets the volume Scale. The 1.5 nm case gave
    1.5 under the old smallest-Scale rule."""
    volume = _volume_with_section_scales({4: 2.18, 5: 2.18, 6: wrong_nm}, cmp_scale=1.0)
    assert vikingxml.DetermineVolumeScale(volume, 'TestMap', 'SliceToVolume1') == ('nm', 2.18)


def test_without_a_stos_map_the_volume_scale_is_the_smallest(caplog: pytest.LogCaptureFixture) -> None:
    volume = _volume_with_section_scales({4: 2.18, 5: 2.18, 6: 1.5})
    with caplog.at_level(logging.WARNING, logger=vikingxml.__name__):
        assert vikingxml.DetermineVolumeScale(volume) == ('nm', 1.5)
    assert any('no StosMap given' in r.getMessage() for r in caplog.records)


def test_a_root_without_a_scale_falls_back_to_the_smallest(caplog: pytest.LogCaptureFixture) -> None:
    volume = _volume_with_section_scales({4: 2.18, 5: 2.18, 6: 1.5})
    root_channel = volume.find('Block').GetSection(5).GetChannel('TEM')
    root_channel.remove(root_channel.find('Scale'))
    with caplog.at_level(logging.WARNING, logger=vikingxml.__name__):
        assert vikingxml.DetermineVolumeScale(volume, 'TestMap', 'SliceToVolume1') == ('nm', 1.5)
    assert any('root section 5' in r.getMessage() and 'has no Scale' in r.getMessage() for r in caplog.records)


def test_a_section_scale_unlike_the_roots_is_named(caplog: pytest.LogCaptureFixture) -> None:
    volume = _volume_with_section_scales({4: 2.19, 5: 2.18, 6: 2.6})
    with caplog.at_level(logging.WARNING, logger=vikingxml.__name__):
        vikingxml.DetermineVolumeScale(volume, 'TestMap', 'SliceToVolume1')
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert '6: 2.6 nm' in warnings[0]
    assert '4:' not in warnings[0]  # 2.19 is within 1% of 2.18


def test_agreeing_sections_log_no_scale_warning(caplog: pytest.LogCaptureFixture) -> None:
    volume = _volume_with_section_scales({4: 2.18, 5: 2.18, 6: 2.18})
    with caplog.at_level(logging.WARNING, logger=vikingxml.__name__):
        assert vikingxml.DetermineVolumeScale(volume, 'TestMap', 'SliceToVolume1') == ('nm', 2.18)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def _stos_transform(mapped: int, control: int, mapped_channel: str, **attrib: str) -> SectionMappingsNode:
    """A SectionMappings node holding one TEM-control transform mapped -> control."""
    section_mapping = SectionMappingsNode.Create(MappedSectionNumber=mapped)
    transform = TransformNode.Create(Name="stos", Type="Grid", Path=f"{mapped}-{control}.stos",
                                     attrib={'ControlChannelName': 'TEM', 'MappedChannelName': mapped_channel, **attrib})
    transform.ControlSectionNumber = control
    transform.MappedSectionNumber = mapped
    section_mapping.append(transform)
    return section_mapping


def _cmp_volume(volume_dir: str, cmp_pair: bool = True) -> VolumeNode:
    """RPC1's layout (q001252): TEM sections 564 and 566 (the root), CMP-only 565 (channel yy) registered to 564 in
    CMP16 (left out when *cmp_pair* is False) and composed to the root in SliceToVolume1, and CMP-only 0 (GABA,
    Glycine) that the StosMap does not register."""
    volume = VolumeNode.Create(Name="TestVolume", Path=volume_dir)
    block = BlockNode.Create(Name="TEM", Path="TEM")
    volume.append(block)
    for number, channels in ((0, ['GABA', 'Glycine']), (564, ['TEM']), (565, ['yy']), (566, ['TEM'])):
        section = SectionNode.Create(number, f'{number:04d}', f'{number:04d}')
        block.append(section)
        for name in channels:
            channel = ChannelNode.Create(name)
            section.append(channel)
            for filter_name in ('Raw8', 'Leveled'):
                filter_node = FilterNode.Create(filter_name)
                channel.append(filter_node)
                filter_node.append(TilePyramidNode.Create(NumberOfTiles=1))
                if name == 'yy' and filter_name == 'Leveled':
                    tileset = TilesetNode.Create()
                    tileset.attrib.update({'TileXDim': '512', 'TileYDim': '512', 'FilePrefix': '',
                                           'FilePostfix': '.png', 'CoordFormat': '03d'})
                    filter_node.append(tileset)

    stos_map = StosMapNode.Create(Name="SliceToVolume")
    stos_map.CenterSection = 566
    stos_map.append(MappingNode.Create(566, [564, 565]))
    block.append(stos_map)

    slice_to_volume = StosGroupNode.Create(Name="SliceToVolume1", Downsample=1)
    slice_to_volume.append(_stos_transform(564, 566, 'TEM'))
    slice_to_volume.append(_stos_transform(565, 566, 'yy', ControlToVolumeTransformChecksum='abc'))
    block.append(slice_to_volume)
    if cmp_pair:
        cmp_group = StosGroupNode.Create(Name="CMP16", Downsample=16)
        cmp_group.append(_stos_transform(565, 564, 'yy'))
        block.append(cmp_group)

    _write_pending_stos_files(volume, 'SliceToVolume1')
    return volume


def _export_cmp(volume_dir: str, about: str | None = None, cmp_pair: bool = True) -> ETree.Element:
    """CreateVikingXML of ``_cmp_volume`` with SliceToVolume / SliceToVolume1, and ``about`` as its About.xml."""
    volume = _cmp_volume(volume_dir, cmp_pair)
    if about is not None:
        _write_text(os.path.join(volume_dir, 'About.xml'), about)
    vikingxml.CreateVikingXML(VolumeNode=volume, OutputFile="Test", StosMapName='SliceToVolume',
                              StosGroupName='SliceToVolume1')
    return ETree.parse(os.path.join(volume_dir, "Test.VikingXML")).getroot()


def _channel_info(root: ETree.Element, number: int) -> list[dict[str, str]] | None:
    """The Channel attributes of section *number*'s ChannelInfo, or None when it has none."""
    section = root.find(f"Sections/Section[@Number='{number}']")
    assert section is not None
    info = section.find('ChannelInfo')
    return None if info is None else [dict(channel.attrib) for channel in info.findall('Channel')]


def test_a_registered_cmp_section_is_shown_on_the_tem_section_it_was_registered_to(
        tmp_path, caplog: pytest.LogCaptureFixture) -> None:
    """q001252 registration-control: 565 is shown on 564 (its CMP16 control), not on the root its composed
    slice-to-volume transform names; 0, which has no slice-to-volume transform, is listed with a warning."""
    with caplog.at_level(logging.INFO, logger=vikingxml.__name__):
        root = _export_cmp(str(tmp_path))

    assert _channel_info(root, 564) == [
        {'Channel': 'Selected', 'Color': '0xFFFFFF', 'Section': 'Selected'},
        {'Channel': 'yy.Leveled', 'Color': '0xFF0000', 'Section': '0565'},
    ]
    section_564 = root.find("Sections/Section[@Number='564']")
    assert section_564 is not None and section_564[0].tag == 'ChannelInfo'
    for number in (0, 565, 566):
        assert _channel_info(root, number) is None

    messages = {r.getMessage(): r.levelno for r in caplog.records if r.name == vikingxml.__name__}
    assert messages.get('CreateVikingXML: CMP section 565 (yy): shown on TEM section 564') == logging.INFO
    unregistered = [m for m, level in messages.items() if 'CMP section 0 (GABA, Glycine)' in m]
    assert len(unregistered) == 1 and 'not registered' in unregistered[0]
    assert messages[unregistered[0]] == logging.WARNING


def test_an_about_xml_channel_info_for_the_tem_section_wins(tmp_path, caplog: pytest.LogCaptureFixture) -> None:
    about = ('<Volume><Section Number="564"><ChannelInfo>'
             '<Channel Channel="Selected" Color="0xFFFFFF" Section="Selected"/>'
             '<Channel Channel="yy.Raw8.Pyramid" Color="0x00FF00" Section="0565"/>'
             '</ChannelInfo></Section></Volume>')
    with caplog.at_level(logging.INFO, logger=vikingxml.__name__):
        root = _export_cmp(str(tmp_path), about)

    assert _channel_info(root, 564) == [
        {'Channel': 'Selected', 'Color': '0xFFFFFF', 'Section': 'Selected'},
        {'Channel': 'yy.Raw8.Pyramid', 'Color': '0x00FF00', 'Section': '0565'},
    ]
    assert any('TEM section 564 keeps its About.xml ChannelInfo' in r.getMessage() for r in caplog.records)


def _about_channel_info(section: int, channel: str, shown: str) -> str:
    """An About.xml giving *section* RPC1's ChannelInfo shape: Selected, then *channel* from section *shown*."""
    return (f'<Volume><Section Number="{section}"><ChannelInfo>'
            '<Channel Channel="Selected" Color="0xFFFFFF" Section="Selected"/>'
            f'<Channel Channel="{channel}" Color="0xFF0000" Section="{shown}"/>'
            '</ChannelInfo></Section></Volume>')


@pytest.mark.parametrize(("filter_name", "image"), [("Leveled", "yy.Leveled"), ("Raw8", "yy.Raw8.Pyramid")])
def test_an_about_xml_channel_naming_only_a_filter_is_mapped_to_its_image(
        tmp_path, caplog: pytest.LogCaptureFixture, filter_name: str, image: str) -> None:
    """q001262: RPC1's About.xml says Channel="InvertedLeveledShadingCorrected" for section 565, whose image is
    yy.InvertedLeveledShadingCorrected; the only channel with that filter names it (its Tileset, else its Pyramid)."""
    with caplog.at_level(logging.INFO, logger=vikingxml.__name__):
        root = _export_cmp(str(tmp_path), _about_channel_info(564, filter_name, '0565'))

    assert _channel_info(root, 564) == [
        {'Channel': 'Selected', 'Color': '0xFFFFFF', 'Section': 'Selected'},
        {'Channel': image, 'Color': '0xFF0000', 'Section': '0565'},
    ]
    mapped = [r for r in caplog.records if 'names only a filter; mapped' in r.getMessage()]
    assert len(mapped) == 1 and mapped[0].levelno == logging.INFO
    assert f"section 564 ChannelInfo channel '{filter_name}' (section 565)" in mapped[0].getMessage()


def test_a_filter_several_channels_have_is_left_unmapped_with_a_warning(
        tmp_path, caplog: pytest.LogCaptureFixture) -> None:
    """Section 0 has GABA and Glycine, both Leveled: picking one could show the wrong stain, so the name stays."""
    with caplog.at_level(logging.INFO, logger=vikingxml.__name__):
        root = _export_cmp(str(tmp_path), _about_channel_info(566, 'Leveled', '0000'))

    channels = _channel_info(root, 566)
    assert channels is not None and channels[1]['Channel'] == 'Leveled'
    warnings = [r.getMessage() for r in caplog.records
                if r.levelno == logging.WARNING and "channel 'Leveled' (section 0)" in r.getMessage()]
    assert len(warnings) == 1
    assert 'GABA, Glycine' in warnings[0] and 'GABA.Leveled.Pyramid, Glycine.Leveled.Pyramid' in warnings[0]


def test_a_channel_naming_an_image_or_the_selected_section_is_kept(tmp_path) -> None:
    """A full image name, and an entry for the viewed section, are left as About.xml wrote them."""
    about = ('<Volume><Section Number="564"><ChannelInfo>'
             '<Channel Channel="Selected" Color="0xFFFFFF" Section="Selected"/>'
             '<Channel Channel="yy.Leveled.Pyramid" Color="0x00FF00" Section="0565"/>'
             '<Channel Channel="TEM.Raw8.Pyramid" Color="0x0000FF" Section="Selected"/>'
             '</ChannelInfo></Section></Volume>')
    root = _export_cmp(str(tmp_path), about)

    assert [c['Channel'] for c in _channel_info(root, 564) or []] == ['Selected', 'yy.Leveled.Pyramid',
                                                                      'TEM.Raw8.Pyramid']


def test_a_cmp_section_without_a_pairwise_tem_control_is_warned_about_not_shown(
        tmp_path, caplog: pytest.LogCaptureFixture) -> None:
    """Only the composed SliceToVolume1 transform registers 565: its control (the root) is not where 565 was
    registered, so nothing is injected and the export still succeeds."""
    with caplog.at_level(logging.WARNING, logger=vikingxml.__name__):
        root = _export_cmp(str(tmp_path), cmp_pair=False)

    for number in (0, 564, 565, 566):
        assert _channel_info(root, number) is None
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and 'CMP section' in r.getMessage()]
    assert len(warnings) == 2
    assert any('CMP section 565 (yy): registered, but no StosGroup' in w for w in warnings)


def test_cmp_channel_colors_follow_rc1() -> None:
    """Known stains keep RC1's About.xml colors; other channels take the first unused primary."""
    info = vikingxml._cmp_channel_info([(0, [('Glutamate', 'Glutamate.Leveled'), ('Glycine', 'Glycine.Leveled'),
                                             ('GABA', 'GABA.Leveled'), ('Q', 'Q.Leveled')])])
    assert [(c.attrib['Channel'], c.attrib['Color'], c.attrib['Section']) for c in info.findall('Channel')] == [
        ('Selected', '0xFFFFFF', 'Selected'),
        ('Glutamate.Leveled', '0x0000FF', '0000'),
        ('Glycine.Leveled', '0x00FF00', '0000'),
        ('GABA.Leveled', '0xFF0000', '0000'),
        ('Q.Leveled', '0xFFFF00', '0000'),
    ]


def _section_with_transforms(transforms: list[tuple[str, str]],
                             tileset_record: tuple[str, str] | None | bool = False) -> tuple[SectionNode, dict]:
    """Section 10 whose TEM channel lists *transforms* (Name, Checksum) in order, plus the mosaic summaries
    ParseChannels needs. *tileset_record* False: no Tileset; None: a Tileset without InputTransform attributes;
    (Name, Checksum): a Tileset built from that transform."""
    section = SectionNode.Create(10, '0010', '0010')
    channel = ChannelNode.Create('TEM')
    section.append(channel)
    summaries = {}
    for index, (name, checksum) in enumerate(transforms):
        transform = TransformNode.Create(Name=name, Type='Grid', Path=f'{name}_{index}.mosaic',
                                         attrib={'Checksum': checksum})
        channel.append(transform)
        summaries[transform.FullPath] = (1, '0010.001.png')
    filter_node = FilterNode.Create('Leveled')
    channel.append(filter_node)
    if tileset_record is not False:
        tileset = TilesetNode.Create()
        tileset.attrib.update({'TileXDim': '256', 'TileYDim': '256', 'FilePrefix': '0010_',
                               'FilePostfix': '.png', 'CoordFormat': '03d'})
        if tileset_record is not None:
            tileset.InputTransform, tileset.InputTransformChecksum = tileset_record
        filter_node.append(tileset)
    return section, summaries


def _use_for_volume(transforms: list[tuple[str, str]],
                    tileset_record: tuple[str, str] | None | bool = False) -> list[tuple[str, str, str]]:
    """(Name, Path, UseForVolume) of each exported <Transform>, in document order."""
    section, summaries = _section_with_transforms(transforms, tileset_record)
    output = ETree.Element('Section', {'Number': '10'})
    vikingxml.ParseChannels(section, output, summaries)
    return [(t.attrib['Name'], os.path.basename(t.attrib['Path']), t.attrib['UseForVolume'])
            for t in output.findall('Transform')]


def test_only_the_transform_the_tileset_was_built_from_is_used_for_the_volume() -> None:
    """q001168 "assembled": trial GridX transforms are listed but not marked; neither is Stage."""
    exported = _use_for_volume([('Stage', 's'), ('Grid', 'g'), ('GridX16', 'x'), ('GridXtrial', 't')],
                               tileset_record=('Grid', 'g'))
    assert exported == [('Stage', 'Stage_0.mosaic', 'false'), ('Grid', 'Grid_1.mosaic', 'true'),
                        ('GridX16', 'GridX16_2.mosaic', 'false'), ('GridXtrial', 'GridXtrial_3.mosaic', 'false')]


def test_the_checksum_picks_the_right_one_of_two_grid_transforms() -> None:
    """Viking keeps the first transform of a name and defaults to the last marked one: only the assembled Grid is
    marked, whichever position it has."""
    for record, expected in ((('Grid', 'old'), ['true', 'false']), (('Grid', 'new'), ['false', 'true'])):
        exported = _use_for_volume([('Grid', 'old'), ('Grid', 'new')], tileset_record=record)
        assert [flag for _name, _path, flag in exported] == expected


def test_a_transform_with_the_assembled_name_but_another_checksum_is_not_marked(
        caplog: pytest.LogCaptureFixture) -> None:
    """A stale tileset (its transform was rebuilt since) cannot decide: the pre-q001168 name rule applies, warned."""
    with caplog.at_level(logging.INFO, logger=vikingxml.__name__):
        exported = _use_for_volume([('Stage', 's'), ('Grid', 'new'), ('GridX16', 'x')],
                                   tileset_record=('Grid', 'old'))
    assert [flag for _name, _path, flag in exported] == ['false', 'true', 'true']
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and 'section 10 channel TEM' in warnings[0] and 'Grid (old)' in warnings[0]


@pytest.mark.parametrize('tileset_record', [False, None], ids=['no-tileset', 'tileset-without-record'])
def test_without_a_tileset_record_the_name_rule_is_kept(tileset_record, caplog: pytest.LogCaptureFixture) -> None:
    """Marking none would make Viking default to the first transform listed (Stage); RC1's imported tilesets record
    no input transform, so their export is unchanged."""
    with caplog.at_level(logging.INFO, logger=vikingxml.__name__):
        exported = _use_for_volume([('Stage', 's'), ('Grid', 'g')], tileset_record=tileset_record)
    assert [flag for _name, _path, flag in exported] == ['false', 'true']
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert any('has no Tileset recording its input transform' in r.getMessage() for r in caplog.records)


def test_use_for_volume_changes_nothing_else_in_the_transform_element() -> None:
    section, summaries = _section_with_transforms([('Grid', 'g'), ('GridX16', 'x')], ('Grid', 'g'))
    output = ETree.Element('Section', {'Number': '10'})
    vikingxml.ParseChannels(section, output, summaries)
    grid, trial = output.findall('Transform')
    assert grid.attrib == {'FilePostfix': 'png', 'FilePrefix': '0010', 'Path': os.path.join('TEM', 'Grid_0.mosaic'),
                           'Name': 'Grid', 'UseForVolume': 'true'}
    assert trial.attrib['UseForVolume'] == 'false'
