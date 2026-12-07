"""BuildTilePyramids fails the section when a tile of a level could not be shrunk.

It used to drop the tile from the level and return normally: the level had a hole that Viking served and that
Assemble later hit as a missing tile (Docs RC, prod-1.7.36, 2026-12).
"""

from __future__ import annotations

import errno
import os
import shutil
import tempfile
from unittest import mock

import nornir_imageregistration
import nornir_shared.images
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


@pytest.fixture
def volume_dir():
    path = tempfile.mkdtemp(prefix='nornir-failed-shrink-')
    yield path
    shutil.rmtree(path, ignore_errors=True)


def _pyramid(volume_dir: str, tile_size: int = 64) -> FilterNode:
    """A Leveled filter whose level 1 holds four square tiles."""
    volume = VolumeManager.Load(volume_dir, Create=True)
    (_, block) = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    (_, section) = block.UpdateOrAddChildByAttrib(SectionNode.Create(697), 'Number')
    (_, channel) = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    (_, filter_node) = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Leveled'), 'Name')
    filter_node.append(TilePyramidNode.Create(NumberOfTiles=_TILES))
    pyramid = filter_node.TilePyramid
    pyramid.UpdateOrAddChildByAttrib(LevelNode.Create(1), 'Downsample')
    level_dir = os.path.join(pyramid.FullPath, '001')
    os.makedirs(level_dir, exist_ok=True)
    rng = np.random.default_rng(697)
    for i in range(_TILES):
        nornir_imageregistration.SaveImage(os.path.join(level_dir, f'{i:03d}.png'),
                                           rng.random((tile_size, tile_size)).astype(np.float32), bpp=8)
    VolumeManager.Save(volume)
    return filter_node


def test_complete_pyramid_builds(volume_dir: str) -> None:
    filter_node = _pyramid(volume_dir)
    tile_ops.BuildTilePyramids(PyramidNode=filter_node.TilePyramid, Levels=[1, 2])
    level_dir = os.path.join(filter_node.TilePyramid.FullPath, '002')
    assert sorted(os.listdir(level_dir)) == [f'{i:03d}.png' for i in range(_TILES)]


def test_tile_too_small_for_the_level_is_skipped(volume_dir: str) -> None:
    """A 1-pixel tile has no pixels at level 2: skipped as before, not a failure (test_set_contrast's tiles)."""
    filter_node = _pyramid(volume_dir, tile_size=1)
    tile_ops.BuildTilePyramids(PyramidNode=filter_node.TilePyramid, Levels=[1, 2])


def test_failed_shrink_fails_naming_the_tile(volume_dir: str) -> None:
    filter_node = _pyramid(volume_dir)
    bad_source = os.path.join(filter_node.TilePyramid.FullPath, '001', '002.png')
    with open(bad_source, 'wb') as f:
        f.write(b'not an image')

    with pytest.raises(RuntimeError) as excinfo:
        tile_ops.BuildTilePyramids(PyramidNode=filter_node.TilePyramid, Levels=[1, 2])

    message = str(excinfo.value)
    assert bad_source in message
    assert os.path.join(filter_node.TilePyramid.FullPath, '002', '002.png') in message
    # The other tiles of the level were still written; the failed one was not.
    level_dir = os.path.join(filter_node.TilePyramid.FullPath, '002')
    assert sorted(os.listdir(level_dir)) == ['000.png', '001.png', '003.png']


def test_source_that_cannot_be_read_is_kept(volume_dir: str) -> None:
    """The check before deleting a source tile hits a read error: the tile is kept and the section fails.

    It used to be deleted whenever IsValidImage was False, which a transient ENOMEM or SMB timeout also gives.
    """
    filter_node = _pyramid(volume_dir)
    source = os.path.join(filter_node.TilePyramid.FullPath, '001', '002.png')
    with open(source, 'wb') as f:
        f.write(b'not an image')  # the shrink in the worker fails on it

    def enomem(*args, **kwargs):
        raise OSError(errno.ENOMEM, 'Cannot allocate memory')

    # Only this process's reads fail: the check before deleting runs here, the shrinks in pool workers.
    with mock.patch.object(nornir_shared.images.Image, 'open', enomem), pytest.raises(RuntimeError) as excinfo:
        tile_ops.BuildTilePyramids(PyramidNode=filter_node.TilePyramid, Levels=[1, 2])

    assert os.path.exists(source)
    assert f"{source}: kept, could not be read" in str(excinfo.value)
