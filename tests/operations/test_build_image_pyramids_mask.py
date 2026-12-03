"""BuildImagePyramids: a Mask ImageSet's derived levels follow a rewritten level 8.

RC3 1666, 2026-12: Assemble rewrote Mask 008 one row shorter, but Mask 016/032/064 kept their old files and
CreateBlobFilter failed with "Mask shape (7411, 6098) must match image shape (7410, 6098)". A binary mask one
row shorter often compresses to the same PNG size, so the parent filesize recorded on the derived levels
(InputImageChecksum) did not change. The tests run the BuildImagePyramids pipeline, which selects the ImageSet.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import time
from collections.abc import Iterator
from typing import cast

import nornir_imageregistration
import nornir_shared.checksum
import numpy as np
import pytest
from nornir_buildmanager import build
from nornir_buildmanager.operations.tile import BuildImagePyramid
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    ImageNode,
    ImageSetNode,
    SectionNode,
    VolumeManager,
    XContainerElementWrapper,
)

_LEVELS = (8, 16, 32, 64)
_WIDTH = 64
#: Level-8 mask heights 70 and 69 compress to the same PNG size but shrink to different heights.
_OLD_HEIGHT = 70
_NEW_HEIGHT = 69
_IMAGE_NAME = '0001_TEM_Mask.png'


def _mask(height: int, width: int) -> np.ndarray:
    """A tissue mask: true inside a 4 px border."""
    mask = np.zeros((height, width), dtype=bool)
    mask[4:height - 4, 4:width - 4] = True
    return mask


def _shape(path: str) -> tuple[int, int]:
    size = nornir_imageregistration.GetImageSize(path)
    return int(size[0]), int(size[1])


def _mask_filter(volume_dir: str) -> FilterNode:
    return VolumeManager.Load(volume_dir).find('Block/Section/Channel').GetFilter('Mask')


def _level_shapes(imageset: ImageSetNode) -> dict[int, tuple[int, int]]:
    shapes: dict[int, tuple[int, int]] = {}
    for level in _LEVELS:
        image = imageset.GetImage(level)
        assert image is not None, f'level {level} has no image'
        shapes[level] = _shape(image.FullPath)
    return shapes


def _run(volume_dir: str, levels: str | None = None) -> None:
    args = [volume_dir, '-debug', 'BuildImagePyramids', '-Filters', 'Mask', '-NoInterlace']
    if levels is not None:
        args += ['-Downsample', levels]
    build.Execute(args)


@pytest.fixture
def volume_dir() -> Iterator[str]:
    """A volume whose Mask filter holds level 8 and the levels 16-64 BuildImagePyramids derived from it."""
    base = tempfile.mkdtemp(prefix='nornir_mask_pyramid_')
    path = os.path.join(base, 'vol')
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(1), 'Number')
    _, chan = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    _, mask_filter = chan.UpdateOrAddChildByAttrib(FilterNode.Create('Mask'), 'Name')
    mask_filter.BitsPerPixel = 1
    image = mask_filter.Imageset.GetOrCreateImage(8, _IMAGE_NAME, GenerateData=False)
    os.makedirs(os.path.dirname(image.FullPath), exist_ok=True)
    nornir_imageregistration.SaveImage(image.FullPath, _mask(_OLD_HEIGHT, _WIDTH))
    VolumeManager.Save(volume)
    _run(path, ','.join(str(level) for level in _LEVELS))
    yield path
    shutil.rmtree(base, ignore_errors=True)


def _reassemble_level_8(volume_dir: str) -> str:
    """Model the later Assemble: the derived levels are a day old, level 8 is rewritten one row shorter now."""
    imageset = _mask_filter(volume_dir).Imageset
    day_ago = time.time() - 86400
    for level in _LEVELS:
        image = imageset.GetImage(level)
        assert image is not None
        os.utime(image.FullPath, (day_ago, day_ago))
    image_8 = imageset.GetImage(8)
    assert image_8 is not None
    old_size = nornir_shared.checksum.FilesizeChecksum(image_8.FullPath)
    nornir_imageregistration.SaveImage(image_8.FullPath, _mask(_NEW_HEIGHT, _WIDTH))
    # The case the filesize cannot see: the precondition that makes this test meaningful.
    assert nornir_shared.checksum.FilesizeChecksum(image_8.FullPath) == old_size
    return image_8.FullPath


def _fresh_pyramid_shapes(base: str, level_8_path: str) -> dict[int, tuple[int, int]]:
    """Shapes of a pyramid built from scratch from *level_8_path*."""
    imageset = ImageSetNode.Create()
    imageset.Path = os.path.join(base, 'fresh', 'Images')
    _, level = imageset.GetOrCreateLevel(8, GenerateData=False)
    assert level is not None
    os.makedirs(level.FullPath, exist_ok=True)
    image = ImageNode.Create(_IMAGE_NAME)
    level.UpdateOrAddChild(image)
    shutil.copyfile(level_8_path, image.FullPath)
    BuildImagePyramid(imageset, Levels=list(_LEVELS), Interlace=False)
    return _level_shapes(imageset)


@pytest.mark.parametrize('levels', [None, '8,16,32,64'], ids=['existing-levels', 'downsample-8-64'])
def test_rewritten_level_8_rebuilds_derived_mask_levels(volume_dir: str, levels: str | None) -> None:
    old_shapes = _level_shapes(_mask_filter(volume_dir).Imageset)
    level_8_path = _reassemble_level_8(volume_dir)
    expected = _fresh_pyramid_shapes(os.path.dirname(volume_dir), level_8_path)
    assert expected[16] != old_shapes[16], 'fixture must change the level-16 shape'

    _run(volume_dir, levels)

    imageset = _mask_filter(volume_dir).Imageset
    assert _level_shapes(imageset) == expected
    for level in _LEVELS[1:]:
        image = imageset.GetImage(level)
        assert image is not None
        assert image.attrib['Checksum'] == nornir_shared.checksum.FilesizeChecksum(image.FullPath)


def test_current_derived_mask_levels_are_not_rewritten(volume_dir: str) -> None:
    imageset = _mask_filter(volume_dir).Imageset
    mtimes: dict[int, int] = {}
    for level in _LEVELS[1:]:
        image = imageset.GetImage(level)
        assert image is not None
        mtimes[level] = os.stat(image.FullPath).st_mtime_ns

    _run(volume_dir)

    imageset = _mask_filter(volume_dir).Imageset
    for level, mtime in mtimes.items():
        image = imageset.GetImage(level)
        assert image is not None
        assert os.stat(image.FullPath).st_mtime_ns == mtime
