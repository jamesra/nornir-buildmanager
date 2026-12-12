"""A tileset left with no VolumeData.xml by an interrupted AssembleTileset is built again, not a dead end.

Dominic 2616564 (2026-12-12): a run killed for an image install had cleaned the tileset and re-created its
folder, but not yet written its VolumeData.xml. The filter kept the Tileset_Link, every later AssembleTileset
stopped with UnreadableLinkedMetadataError, and there was no backup to restore.
"""
from __future__ import annotations

import inspect
import os
import shutil
import tempfile
from collections.abc import Iterator
from typing import cast

import pytest
from nornir_buildmanager.exceptions import UnreadableLinkedMetadataError
from nornir_buildmanager.operations import tile
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    SectionNode,
    TilesetNode,
    VolumeManager,
    XContainerElementWrapper,
)


@pytest.fixture
def filter_dir() -> Iterator[tuple[str, str]]:
    base = tempfile.mkdtemp(prefix='nornir_tileset_link_')
    path = os.path.join(base, 'vol')
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(4), 'Number')
    _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    _, filter_node = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Quantized'), 'Name')
    filter_node.UpdateOrAddChildByAttrib(TilesetNode.Create(), 'Path')
    VolumeManager.Save(volume)
    tileset_dir = os.path.join(path, 'TEM', '0004', 'TEM', 'Quantized', 'Tileset')
    os.remove(os.path.join(tileset_dir, 'VolumeData.xml'))
    os.makedirs(os.path.join(tileset_dir, '001'), exist_ok=True)
    yield path, tileset_dir
    shutil.rmtree(base, ignore_errors=True)


def _filter(path: str) -> FilterNode:
    volume = VolumeManager.Load(path)
    section = volume.find("Block[@Name='TEM']").find("Section[@Number='4']")  # type: ignore[union-attr]
    return section.find("Channel[@Name='TEM']").find("Filter[@Name='Quantized']")  # type: ignore[union-attr]


def test_the_missing_xml_link_is_released_and_the_tileset_added_again(filter_dir: tuple[str, str]) -> None:
    path, _ = filter_dir
    filter_node = _filter(path)
    with pytest.raises(UnreadableLinkedMetadataError):
        filter_node.UpdateOrAddChildByAttrib(TilesetNode.Create(), 'Path')
    assert filter_node.ReleaseMissingLink("Tileset_Link") == 'Tileset'
    added, _ = filter_node.UpdateOrAddChildByAttrib(TilesetNode.Create(), 'Path')
    assert added


def test_a_damaged_tileset_xml_is_not_released(filter_dir: tuple[str, str]) -> None:
    path, tileset_dir = filter_dir
    with open(os.path.join(tileset_dir, 'VolumeData.xml'), 'w', encoding='utf-8') as f:
        f.write('<Tileset')
    filter_node = _filter(path)
    with pytest.raises(UnreadableLinkedMetadataError):
        filter_node.UpdateOrAddChildByAttrib(TilesetNode.Create(), 'Path')
    assert filter_node.ReleaseMissingLink("Tileset_Link") is None


def test_assemble_tileset_takes_that_path() -> None:
    source = inspect.getsource(tile.AssembleTilesetNumpy)
    assert 'except UnreadableLinkedMetadataError' in source
    assert 'filter_node.ReleaseMissingLink("Tileset_Link")' in source
