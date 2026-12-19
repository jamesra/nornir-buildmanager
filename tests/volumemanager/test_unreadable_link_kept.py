"""A child container whose VolumeData.xml cannot be read keeps its link; looking it up fails loudly.

Docs RC, prod-1.7.34 tutorial volume (2026-12-06): loading a block whose section had text after its closing tag,
or had no VolumeData.xml, removed the section's link from the block, and the next save of the block wrote it
without the section. Every pipeline that saved the block lost the section; Cleanup then also removed its stos
transforms. A folder that no longer exists at all is still dropped, as before (nothing on disk to lose).
"""
from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Iterator
from typing import cast

import pytest

from nornir_buildmanager import build
from nornir_buildmanager.exceptions import UnreadableLinkedMetadataError
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    SectionNode,
    VolumeManager,
    XContainerElementWrapper,
    link_prefetch,
)


def _read(path: str) -> bytes:
    with open(path, 'rb') as f:
        return f.read()


def _link_lines(block_xml: str) -> dict[str, bytes]:
    """The Section_Link line of each section in the block's VolumeData.xml, as bytes."""
    lines = {}
    for line in _read(block_xml).splitlines(keepends=True):
        if b'<Section_Link ' in line:
            path = line.split(b'Path="', 1)[1].split(b'"', 1)[0].decode()
            lines[path] = line
    return lines


@pytest.fixture
def volume_dir() -> Iterator[str]:
    """Sections 1-5: 2 has text after its closing tag, 3 has no VolumeData.xml, 4's folder is gone, 5's is empty."""
    base = tempfile.mkdtemp(prefix='nornir_unreadable_link_')
    path = os.path.join(base, 'vol')
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    for number in (1, 2, 3, 4, 5):
        _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(number), 'Number')
        section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    VolumeManager.Save(volume)

    block_dir = os.path.join(path, 'TEM')
    with open(os.path.join(block_dir, '0002', 'VolumeData.xml'), 'ab') as f:
        f.write(b'ion>\n')
    os.remove(os.path.join(block_dir, '0003', 'VolumeData.xml'))
    shutil.rmtree(os.path.join(block_dir, '0004'))
    shutil.rmtree(os.path.join(block_dir, '0005'))
    os.makedirs(os.path.join(block_dir, '0005'))

    yield path
    shutil.rmtree(base, ignore_errors=True)


def test_saving_the_block_keeps_unreadable_section_links(volume_dir: str) -> None:
    block_xml = os.path.join(volume_dir, 'TEM', 'VolumeData.xml')
    section2_xml = os.path.join(volume_dir, 'TEM', '0002', 'VolumeData.xml')
    before_links = _link_lines(block_xml)
    before_section2 = _read(section2_xml)

    # Loads every section of the block (its findall saves the block when loading removed a link) ...
    build.Execute([volume_dir, '-debug', 'ListMissingTilesets'])
    kept = {path: line for path, line in before_links.items() if path not in ('0004', '0005')}
    assert _link_lines(block_xml) == kept
    # ... and adds a StosGroup_Link to the block, so the block is saved.
    build.Execute([volume_dir, '-debug', 'CreateStosGroup', '-StosGroup', 'Trial', '-Downsample', '32'])

    assert b'StosGroup_Link' in _read(block_xml)
    after_links = _link_lines(block_xml)
    assert after_links['0001'] == before_links['0001']
    assert after_links['0002'] == before_links['0002']
    assert after_links['0003'] == before_links['0003']
    assert _read(section2_xml) == before_section2
    assert not os.path.exists(os.path.join(volume_dir, 'TEM', '0003', 'VolumeData.xml'))


def test_iterating_sections_skips_unreadable_ones(volume_dir: str) -> None:
    volume = VolumeManager.Load(volume_dir)
    block = volume.find('Block')
    assert sorted(s.Number for s in block.findall('Section')) == [1]
    # The stubs are still children of the block.
    assert sorted(c.attrib['Path'] for c in block if c.tag == 'Section_Link') == ['0002', '0003']


def test_wildcard_findall_leaves_out_unreadable_stubs(volume_dir: str) -> None:
    """A wildcard matches the kept *_Link stubs too; findall must not yield them, on the first or a later call."""
    volume = cast(XContainerElementWrapper, VolumeManager.Load(volume_dir))
    block = cast(BlockNode, volume.find('Block'))

    for _ in range(2):  # first call fails to load the stubs; the second finds them already marked unreadable
        found = list(block.findall('*'))
        assert not any(e.tag.endswith('_Link') for e in found), [e.tag for e in found]
        assert sorted(e.Number for e in found if e.tag == 'Section') == [1]  # type: ignore[attr-defined]

    assert list(block.findall("*[@Path='0002']")) == []
    # The stubs are still children of the block.
    assert sorted(c.attrib['Path'] for c in block if c.tag == 'Section_Link') == ['0002', '0003']


@pytest.mark.parametrize('number', [2, 3])
def test_looking_up_an_unreadable_section_fails_loudly(volume_dir: str, number: int) -> None:
    volume = VolumeManager.Load(volume_dir)
    block = cast(BlockNode, volume.find('Block'))

    with pytest.raises(UnreadableLinkedMetadataError, match=f'{number:04d}'):
        block.GetSection(number)

    # GetOrCreate must not build a new, empty section over the unreadable one.
    with pytest.raises(UnreadableLinkedMetadataError):
        block.GetOrCreateSection(number)


def test_trailing_text_error_names_repairxml(volume_dir: str) -> None:
    volume = VolumeManager.Load(volume_dir)
    block = cast(BlockNode, volume.find('Block'))
    with pytest.raises(UnreadableLinkedMetadataError, match='RepairXML'):
        block.GetSection(2)


@pytest.mark.parametrize('number', [4, 5])
def test_link_to_a_folder_that_is_gone_or_empty_is_still_dropped(volume_dir: str, number: int) -> None:
    # Nothing on disk to lose; an import also writes the parent's link before the new child's VolumeData.xml.
    volume = VolumeManager.Load(volume_dir)
    block = cast(BlockNode, volume.find('Block'))
    assert block.GetSection(number) is None


def test_preload_keeps_unreadable_links(volume_dir: str) -> None:
    volume = VolumeManager.Load(volume_dir)
    block = cast(BlockNode, volume.find('Block'))

    loaded = link_prefetch.preload_links([(block, 'Section_Link')])

    assert sorted(s.Number for s in loaded) == [1]
    assert sorted(c.attrib['Path'] for c in block if c.tag == 'Section_Link') == ['0002', '0003']
    with pytest.raises(UnreadableLinkedMetadataError):
        block.GetSection(3)
