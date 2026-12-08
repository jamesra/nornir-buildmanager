"""BuildTilePyramids retries a tile write that a network share refuses for a moment.

RC1 on a CIFS mount of storage2 (nornir 1.7.40, 2026-12-07): 54 tiles of level 004 failed with
``[Errno 11] Resource temporarily unavailable`` while being written, which failed the section and the chain; the
same section built cleanly when rerun. A write that keeps failing still fails the tile.
"""

from __future__ import annotations

import concurrent.futures
import errno
import os
import shutil
import tempfile
from collections import Counter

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
from PIL import Image

_TILES = 4


@pytest.fixture
def volume_dir():
    path = tempfile.mkdtemp(prefix='nornir-transient-write-')
    yield path
    shutil.rmtree(path, ignore_errors=True)


def _pyramid(volume_dir: str) -> FilterNode:
    """A Leveled filter whose level 1 holds four 64x64 tiles."""
    volume = VolumeManager.Load(volume_dir, Create=True)
    (_, block) = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    (_, section) = block.UpdateOrAddChildByAttrib(SectionNode.Create(1), 'Number')
    (_, channel) = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    (_, filter_node) = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Leveled'), 'Name')
    filter_node.append(TilePyramidNode.Create(NumberOfTiles=_TILES))
    pyramid = filter_node.TilePyramid
    pyramid.UpdateOrAddChildByAttrib(LevelNode.Create(1), 'Downsample')
    level_dir = os.path.join(pyramid.FullPath, '001')
    os.makedirs(level_dir, exist_ok=True)
    rng = np.random.default_rng(1)
    for i in range(_TILES):
        nornir_imageregistration.SaveImage(os.path.join(level_dir, f'{i:03d}.png'),
                                           rng.random((64, 64)).astype(np.float32), bpp=8)
    VolumeManager.Save(volume)
    return filter_node


def _refuse_level_writes(monkeypatch, level_dir: str, failures_per_tile: int, error_number: int) -> Counter:
    """Make the first *failures_per_tile* saves of each tile under *level_dir* raise OSError(*error_number*).

    The shrinks run on threads of this process instead of the worker processes, so the patch reaches them.
    """
    real_save = Image.Image.save
    refused: Counter = Counter()

    def save(self, fp, *args, **kwargs):
        if isinstance(fp, str) and os.path.dirname(fp) == level_dir and refused[fp] < failures_per_tile:
            refused[fp] += 1
            raise OSError(error_number, os.strerror(error_number))
        return real_save(self, fp, *args, **kwargs)

    monkeypatch.setattr(Image.Image, 'save', save)
    monkeypatch.setattr(tile_ops.nornir_pools, 'GetMultithreadingPool', lambda *args, **kwargs: _InProcessPool())
    return refused


class _InProcessTask:
    """A pool task as BuildTilePyramids sees one from a process pool: ``wait()`` re-raises the task's error."""

    def __init__(self, future: concurrent.futures.Future) -> None:
        self._future = future

    def wait(self) -> None:
        self._future.result()


class _InProcessPool:
    """Runs the shrink tasks on threads of this process, so the patched ``Image.save`` is the one called."""

    def __init__(self) -> None:
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=_TILES)

    def add_task(self, name: str, fn, *args) -> _InProcessTask:
        return _InProcessTask(self._executor.submit(fn, *args))


def test_eagain_twice_then_the_level_builds(volume_dir: str, monkeypatch) -> None:
    filter_node = _pyramid(volume_dir)
    level_dir = os.path.join(filter_node.TilePyramid.FullPath, '002')
    refused = _refuse_level_writes(monkeypatch, level_dir, failures_per_tile=2, error_number=errno.EAGAIN)

    tile_ops.BuildTilePyramids(PyramidNode=filter_node.TilePyramid, Levels=[1, 2])

    assert sorted(refused.values()) == [2] * _TILES
    assert sorted(os.listdir(level_dir)) == [f'{i:03d}.png' for i in range(_TILES)]
    for i in range(_TILES):
        with Image.open(os.path.join(level_dir, f'{i:03d}.png')) as img:
            assert img.size == (32, 32)


def test_permanent_write_error_fails_the_tile(volume_dir: str, monkeypatch) -> None:
    """EACCES is not transient: no retry, the section fails naming the tile, and no partial file is left."""
    filter_node = _pyramid(volume_dir)
    level_dir = os.path.join(filter_node.TilePyramid.FullPath, '002')
    refused = _refuse_level_writes(monkeypatch, level_dir, failures_per_tile=1000, error_number=errno.EACCES)

    with pytest.raises(RuntimeError) as excinfo:
        tile_ops.BuildTilePyramids(PyramidNode=filter_node.TilePyramid, Levels=[1, 2])

    assert sorted(refused.values()) == [1] * _TILES
    assert os.path.join(level_dir, '000.png') in str(excinfo.value)
    assert os.listdir(level_dir) == []
