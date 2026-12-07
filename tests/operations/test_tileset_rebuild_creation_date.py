"""A rebuilt optimized tileset records that it is current.

AssembleTilesetNumpy cleans a tileset older than its input transform and adds the same node back. The node kept its
old CreationDate, so the transform stayed newer and every later AssembleTiles rebuilt the section's Viking tiles
(Docs RC, prod-1.7.38, 2026-12-07: 4 runs in a row on a 4-tile section after its Grid mosaic was rebuilt).
"""
from __future__ import annotations

import logging
import os
import shutil
import tempfile
from collections.abc import Iterator
from unittest import mock

import pytest

from nornir_buildmanager.operations import tile
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    LevelNode,
    SectionNode,
    TilesetNode,
    TransformNode,
    VolumeManager,
)

_OLD = '2026-01-01 00:00:00+00:00'
_NEWER = '2026-06-01 00:00:00+00:00'
_TILE = (256, 256)


class _StopAfterStaleCheck(Exception):
    """Raised where level 001 would be assembled, so the test needs no images."""


@pytest.fixture
def section_nodes() -> Iterator[tuple[FilterNode, TransformNode]]:
    """A filter whose tileset was built before the section's transform was rebuilt."""
    base = tempfile.mkdtemp(prefix='nornir_tileset_date_')
    volume = VolumeManager.Load(os.path.join(base, 'vol'), Create=True)
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('Block'), 'Name')
    _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(1), 'Number')
    _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    _, filter_node = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Quantized'), 'Name')
    _, transform = channel.UpdateOrAddChildByAttrib(
        TransformNode.Create('Grid', 'Mosaic', Path='Grid.mosaic', attrib={'Checksum': 'grid'}), 'Name')
    transform.attrib['CreationDate'] = _NEWER
    _, tileset = filter_node.UpdateOrAddChildByAttrib(TilesetNode.Create(), 'Path')
    tileset.attrib['CreationDate'] = _OLD
    yield filter_node, transform
    shutil.rmtree(base, ignore_errors=True)


def _assemble(filter_node: FilterNode, transform: TransformNode) -> None:
    pyramid = mock.Mock()
    pyramid.FindParent.return_value = filter_node
    tile.AssembleTilesetNumpy({}, filter_node, pyramid, transform, _TILE, Logger=logging.getLogger(__name__))


def test_rebuilt_tileset_is_not_rebuilt_on_the_next_run(section_nodes):
    filter_node, transform = section_nodes

    with mock.patch.object(tile, 'ensure_directory'), \
            mock.patch.object(tile, '_cap_cupy_pool_for_assembly', side_effect=_StopAfterStaleCheck), \
            pytest.raises(_StopAfterStaleCheck):
        _assemble(filter_node, transform)

    tileset = filter_node.find('Tileset')
    assert tileset.CreationTime >= transform.CreationTime, 'the rebuilt tileset kept its old CreationDate'

    # Level 001 as the build leaves it; the next run must keep it.
    tileset.UpdateOrAddChildByAttrib(LevelNode.Create(Level=1), 'Downsample')
    with mock.patch.object(tile, 'ensure_directory'), \
            mock.patch.object(TilesetNode, 'GetTileAtLevel', return_value='tile.png'), \
            mock.patch.object(tile.nornir_imageregistration, 'GetImageSize', return_value=_TILE), \
            mock.patch.object(TilesetNode, 'Clean', side_effect=AssertionError('current tileset was cleaned')):
        _assemble(filter_node, transform)
