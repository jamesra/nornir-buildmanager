"""BuildTilePyramids fails, naming the tile, when a source tile is not a readable image file.

Docs RC, prod-1.7.38: with a level-16 tile replaced by a folder, level 32 got 3 of 4 tiles and the stage exited 0
without a message. Only sources listed as files with a non-zero size were looked at.
"""

from __future__ import annotations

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
    path = tempfile.mkdtemp(prefix='nornir-bad-source-')
    yield path
    shutil.rmtree(path, ignore_errors=True)


def _pyramid(volume_dir: str) -> TilePyramidNode:
    """Level 1 of four 64 px tiles."""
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
    return pyramid


def _replace_with_folder(path: str) -> None:
    os.remove(path)
    os.mkdir(path)


def test_folder_in_place_of_a_source_tile_fails_naming_it(volume_dir: str) -> None:
    """The Docs RC case: levels 2 and 4 built, the level-2 tile becomes a folder, level 4 is deleted and rebuilt."""
    pyramid = _pyramid(volume_dir)
    tile_ops.BuildTilePyramids(PyramidNode=pyramid, Levels=[1, 2, 4])
    shutil.rmtree(os.path.join(pyramid.FullPath, '004'))
    folder = os.path.join(pyramid.FullPath, '002', '000.png')
    _replace_with_folder(folder)

    with pytest.raises(RuntimeError) as excinfo:
        tile_ops.BuildTilePyramids(PyramidNode=pyramid, Levels=[4])

    assert folder in str(excinfo.value)
    assert 'directory' in str(excinfo.value)
    assert os.path.isdir(folder)  # not deleted: it is not ours to remove


def test_folder_in_the_finest_level_fails_naming_it(volume_dir: str) -> None:
    pyramid = _pyramid(volume_dir)
    folder = os.path.join(pyramid.FullPath, '001', '002.png')
    _replace_with_folder(folder)

    with pytest.raises(RuntimeError) as excinfo:
        tile_ops.BuildTilePyramids(PyramidNode=pyramid, Levels=[1, 2])

    assert f"{folder}: the source is not a file (a directory)" in str(excinfo.value)
    assert os.path.isdir(folder)


def test_empty_source_tile_fails_naming_it(volume_dir: str) -> None:
    """The shrink's read is the only check (no stat first); an empty source is proven corrupt, so it is deleted."""
    pyramid = _pyramid(volume_dir)
    empty = os.path.join(pyramid.FullPath, '001', '001.png')
    open(empty, 'wb').close()

    with pytest.raises(RuntimeError) as excinfo:
        tile_ops.BuildTilePyramids(PyramidNode=pyramid, Levels=[1, 2])

    assert f"{empty}: the source is missing, empty or not a valid image; deleted" in str(excinfo.value)
    assert not os.path.exists(empty)


def test_folder_in_place_of_an_output_tile_fails_naming_it(volume_dir: str) -> None:
    pyramid = _pyramid(volume_dir)
    tile_ops.BuildTilePyramids(PyramidNode=pyramid, Levels=[1, 2])
    folder = os.path.join(pyramid.FullPath, '002', '003.png')
    _replace_with_folder(folder)

    with pytest.raises(RuntimeError) as excinfo:
        tile_ops.BuildTilePyramids(PyramidNode=pyramid, Levels=[1, 2])

    assert folder in str(excinfo.value)
    assert 'directory' in str(excinfo.value)
    assert os.path.isdir(folder)
