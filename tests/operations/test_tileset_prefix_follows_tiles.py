"""A tileset's FilePrefix follows the names its tiles were written with, and a pyramid level with no inputs fails.

RC1_Crush (2026-12-12): its filter was renamed Raw8 -> Quantized after the tilesets were built. AssembleTiles set every
tileset's FilePrefix to Quantized_ over tiles named Raw8_; the pyramid levels then found no input, wrote nothing, and
were stamped with the per-level quantization as if rebuilt (254 sections).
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
from PIL import Image

_TILE = (256, 256)


@pytest.fixture
def renamed_filter_tileset() -> Iterator[tuple[FilterNode, TransformNode, TilesetNode, str]]:
    """A current Quantized tileset whose FilePrefix says Quantized_ while its level-1 tiles are named Raw8_."""
    base = tempfile.mkdtemp(prefix='nornir_tileset_prefix_')
    volume = VolumeManager.Load(os.path.join(base, 'vol'), Create=True)
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('Block'), 'Name')
    _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(1), 'Number')
    _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    _, filter_node = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Quantized'), 'Name')
    _, transform = channel.UpdateOrAddChildByAttrib(
        TransformNode.Create('Grid', 'Mosaic', Path='Grid.mosaic', attrib={'Checksum': 'grid'}), 'Name')
    transform.attrib['CreationDate'] = '2026-01-01 00:00:00+00:00'
    _, tileset = filter_node.UpdateOrAddChildByAttrib(TilesetNode.Create(), 'Path')
    tileset.attrib.update({'CreationDate': '2026-06-01 00:00:00+00:00', 'TileXDim': '256', 'TileYDim': '256',
                           'FilePrefix': 'Quantized_', 'FilePostfix': '.png'})
    _, level = tileset.UpdateOrAddChildByAttrib(LevelNode.Create(Level=1), 'Downsample')
    level.GridDimX, level.GridDimY = 2, 1
    os.makedirs(level.FullPath, exist_ok=True)
    for name in ('Raw8_X000_Y000.png', 'Raw8_X001_Y000.png'):
        Image.new('L', _TILE).save(os.path.join(level.FullPath, name))
    yield filter_node, transform, tileset, level.FullPath
    shutil.rmtree(base, ignore_errors=True)


def _assemble(filter_node: FilterNode, transform: TransformNode) -> None:
    pyramid = mock.Mock()
    pyramid.FindParent.return_value = filter_node
    with mock.patch.object(TilesetNode, 'Clean', autospec=True) as clean:
        tile.AssembleTilesetNumpy({}, filter_node, pyramid, transform, _TILE, Logger=logging.getLogger(__name__))
    clean.assert_not_called()


def test_an_existing_tileset_takes_the_prefix_of_its_tiles(renamed_filter_tileset):
    filter_node, transform, tileset, _ = renamed_filter_tileset
    _assemble(filter_node, transform)
    assert tileset.FilePrefix == 'Raw8_'


def test_an_existing_tileset_keeps_a_prefix_that_matches_its_tiles(renamed_filter_tileset):
    filter_node, transform, tileset, _ = renamed_filter_tileset
    tileset.FilePrefix = 'Raw8_'
    _assemble(filter_node, transform)
    assert tileset.FilePrefix == 'Raw8_'


def test_tile_prefix_on_disk(renamed_filter_tileset):
    _, _, tileset, level_dir = renamed_filter_tileset
    level = tileset.GetChildByAttrib('Level', 'Downsample', 1)
    assert tileset.TilePrefixOnDisk(level) == 'Raw8_'
    for name in os.listdir(level_dir):
        os.remove(os.path.join(level_dir, name))
    assert tileset.TilePrefixOnDisk(level) is None


def test_a_pyramid_level_with_no_input_tiles_raises(tmp_path):
    source = tmp_path / '001'
    source.mkdir()
    (source / 'Raw8_X000_Y000.png').write_bytes(b'tile')
    with pytest.raises(ValueError, match='no tiles named Quantized_'):
        tile.BuildTilesetLevelWithPillow(str(source), str(tmp_path / '002'), DestGridDimensions=(1, 1), TileDim=_TILE,
                                         FilePrefix='Quantized_', FilePostfix='.png', temp_input_dir=None,
                                         temp_output_dir=str(tmp_path / 'temp002'))
