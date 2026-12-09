"""A tile-pyramid level that is short of tiles is rebuilt, and so is every level built from it.

Docs RC, prod-1.7.38: BuildTilePyramids deleted a truncated level-16 source tile (proven corrupt). The next TEMBuild
rebuilt that level-16 tile but not the level-32 tile made from it, so level 032 kept 3 of 4 tiles with exit 0.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import tempfile

import nornir_imageregistration
import numpy as np
import pytest
from nornir_buildmanager.operations import tile as tile_ops
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    LevelNode,
    SectionNode,
    TilePyramidNode,
    VolumeManager,
)

_TILES = 4
_NAMES = [f'{i:03d}.png' for i in range(_TILES)]


@pytest.fixture
def volume_dir():
    path = tempfile.mkdtemp(prefix='nornir-short-level-')
    yield path
    shutil.rmtree(path, ignore_errors=True)


def _pyramid(volume_dir: str) -> TilePyramidNode:
    """Levels 1, 2 and 4 of four 64 px tiles, built by BuildTilePyramids."""
    volume = VolumeManager.Load(volume_dir, Create=True)
    (_, block) = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    (_, section) = block.UpdateOrAddChildByAttrib(SectionNode.Create(695), 'Number')
    (_, channel) = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    (_, filter_node) = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Leveled'), 'Name')
    filter_node.append(TilePyramidNode.Create(NumberOfTiles=_TILES))
    pyramid = filter_node.TilePyramid
    pyramid.UpdateOrAddChildByAttrib(LevelNode.Create(1), 'Downsample')
    level_dir = os.path.join(pyramid.FullPath, '001')
    os.makedirs(level_dir, exist_ok=True)
    rng = np.random.default_rng(695)
    for name in _NAMES:
        nornir_imageregistration.SaveImage(os.path.join(level_dir, name),
                                           rng.random((64, 64)).astype(np.float32), bpp=8)
    VolumeManager.Save(volume)
    tile_ops.BuildTilePyramids(PyramidNode=pyramid, Levels=[1, 2, 4])
    return pyramid


def _tiles(pyramid: TilePyramidNode, level: int) -> list[str]:
    return sorted(os.listdir(os.path.join(pyramid.FullPath, f'{level:03d}')))


def _md5(path: str) -> str:
    with open(path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()


def test_truncated_source_is_rebuilt_in_every_level_below(volume_dir: str) -> None:
    """The Docs RC sequence: a truncated level-2 tile fails the build and is deleted; the next run fills both levels."""
    pyramid = _pyramid(volume_dir)
    shutil.rmtree(os.path.join(pyramid.FullPath, '004'))
    source = os.path.join(pyramid.FullPath, '002', '000.png')
    with open(source, 'rb') as f:
        data = f.read()
    with open(source, 'wb') as f:
        f.write(data[:len(data) // 2])

    with pytest.raises(RuntimeError, match='000.png'):
        tile_ops.BuildTilePyramids(PyramidNode=pyramid, Levels=[4])
    assert not os.path.exists(source)  # proven corrupt, deleted
    assert _tiles(pyramid, 4) == _NAMES[1:]

    # Assemble at level 2 completes level 2; the level-4 tile built from it must follow.
    tile_ops._ensure_tile_level_on_disk(pyramid, 2, logging.getLogger(__name__))
    assert _tiles(pyramid, 2) == _NAMES
    assert _tiles(pyramid, 4) == _NAMES


def test_level_whose_source_level_is_short_too_is_not_complete(volume_dir: str) -> None:
    """Levels 2 and 4 both lack the tile: neither is taken as complete, and level 2 is rebuilt from level 1."""
    pyramid = _pyramid(volume_dir)
    os.remove(os.path.join(pyramid.FullPath, '002', '000.png'))
    os.remove(os.path.join(pyramid.FullPath, '004', '000.png'))

    tile_ops._ensure_tile_level_on_disk(pyramid, 4, logging.getLogger(__name__))

    assert _tiles(pyramid, 2) == _NAMES
    assert _tiles(pyramid, 4) == _NAMES


def test_building_a_coarse_level_starts_above_a_short_source_level(volume_dir: str) -> None:
    pyramid = _pyramid(volume_dir)
    os.remove(os.path.join(pyramid.FullPath, '002', '000.png'))
    os.remove(os.path.join(pyramid.FullPath, '004', '000.png'))

    tile_ops.BuildTilePyramids(PyramidNode=pyramid, Levels=[4])

    assert _tiles(pyramid, 2) == _NAMES
    assert _tiles(pyramid, 4) == _NAMES


def test_a_short_finest_level_fails_naming_the_tile_to_reimport(volume_dir: str) -> None:
    """Level 1 itself lacks a tile: the build fails at once, naming it, without rewriting the levels below (q001017)."""
    pyramid = _pyramid(volume_dir)
    os.remove(os.path.join(pyramid.FullPath, '001', '000.png'))
    os.remove(os.path.join(pyramid.FullPath, '002', '000.png'))
    level2 = {name: _md5(os.path.join(pyramid.FullPath, '002', name)) for name in _NAMES[1:]}

    with pytest.raises(RuntimeError, match=r'3 of the pyramid.s 4 tiles: 000\.png.*re-import'):
        tile_ops.BuildTilePyramids(PyramidNode=pyramid, Levels=[4])
    with pytest.raises(RuntimeError, match='re-import'):
        tile_ops._ensure_tile_level_on_disk(pyramid, 2, logging.getLogger(__name__))

    assert {name: _md5(os.path.join(pyramid.FullPath, '002', name)) for name in _NAMES[1:]} == level2
    assert _tiles(pyramid, 2) == _NAMES[1:]
    assert _tiles(pyramid, 4) == _NAMES


def test_changed_tile_is_rebuilt_in_the_levels_below(volume_dir: str) -> None:
    """A level-2 tile rebuilt from a new level-1 tile replaces the level-4 tile made from the old one."""
    pyramid = _pyramid(volume_dir)
    level4_tile = os.path.join(pyramid.FullPath, '004', '000.png')
    old_level4 = _md5(level4_tile)
    nornir_imageregistration.SaveImage(os.path.join(pyramid.FullPath, '001', '000.png'),
                                       np.zeros((64, 64), dtype=np.float32), bpp=8)
    os.remove(os.path.join(pyramid.FullPath, '002', '000.png'))

    tile_ops.BuildTilePyramids(PyramidNode=pyramid, Levels=[2])

    assert _tiles(pyramid, 4) == _NAMES
    assert _md5(level4_tile) != old_level4
    image = nornir_imageregistration.LoadImage(level4_tile)
    assert float(np.max(image)) == 0.0
