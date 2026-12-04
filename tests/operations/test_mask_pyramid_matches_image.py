"""A derived Mask level has the shape of the image level it masks.

RC3-v2 1482, 2026-12: after Assemble -Downsample 8,16,32,64 and BuildImagePyramids -Filters Mask, CreateBlobFilter
failed with "Mask shape (7201, 6574) must match image shape (7200, 6574)". Level 8 was 14401 rows. Shrink makes
016 from it with round(7200.5) = 7200 rows (Shrink and the crushed shrink both round half to even); a level assembled
directly at 016 has ceil(H / 16) = 7201 rows. Mask 016 was most likely such a leftover with no recorded shrink parent,
so BuildImagePyramid kept it, while the crush level rule rebuilt Quantized 016 from 008.

BuildImagePyramid now holds a mask ImageSet (one another filter names as its ``MaskName``) to that filter's image at
each level: a mask level of another shape is rebuilt from its parent, then cropped or padded to the image's shape.
The tests run the Assemble, BuildImagePyramids and CreateBlobFilter pipelines on a synthetic two-tile mosaic.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import time
from collections.abc import Iterator
from typing import cast

import nornir_imageregistration
import numpy as np
import pytest
from nornir_buildmanager import build
from nornir_buildmanager.operations import tile as tile_ops
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    ImageSetNode,
    LevelNode,
    SectionNode,
    TilePyramidNode,
    TransformNode,
    VolumeManager,
    XContainerElementWrapper,
)
from nornir_imageregistration.transforms.rigid import RigidNoRotation
from PIL import Image

_LEVELS = (8, 16, 32, 64)
#: Level-8 tile size; the mosaic places tiles in full-resolution coordinates (8x).
_TILE = 64


def _sha(path: str) -> str:
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def _shape(path: str) -> tuple[int, int]:
    size = nornir_imageregistration.GetImageSize(path)
    return int(size[0]), int(size[1])


def _make_volume(base: str, second_tile_offset: tuple[int, int]) -> str:
    """A section with a Raw8 tile pyramid (level 8, two tiles) and a Grid mosaic placing them.

    ``second_tile_offset`` is the (Y, X) full-resolution offset of the second tile; the level-8 canvas is
    ``_TILE + offset / 8`` on each axis, so an offset that is an odd multiple of 8 gives an odd level 8.
    """
    path = os.path.join(base, 'vol')
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(1), 'Number')
    _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    _, raw8 = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Raw8'), 'Name')
    raw8.BitsPerPixel = 8
    raw8.append(TilePyramidNode.Create(NumberOfTiles=2))
    pyramid = raw8.TilePyramid
    pyramid.UpdateOrAddChildByAttrib(LevelNode.Create(8), 'Downsample')
    level_dir = os.path.join(pyramid.FullPath, '008')
    os.makedirs(level_dir, exist_ok=True)
    rng = np.random.default_rng(3)
    for i in range(2):
        tile = rng.integers(40, 220, size=(_TILE, _TILE), dtype=np.uint8)
        nornir_imageregistration.SaveImage(os.path.join(level_dir, f'{i:03d}.png'), tile)

    image_to_transform = {f'{i:03d}.png': RigidNoRotation(target_offset=offset)
                          for (i, offset) in enumerate(((0, 0), second_tile_offset))}
    mosaic_path = os.path.join(channel.FullPath, 'Grid.mosaic')
    os.makedirs(channel.FullPath, exist_ok=True)
    nornir_imageregistration.Mosaic(image_to_transform).SaveToMosaicFile(mosaic_path)
    _, transform_node = channel.UpdateOrAddChildByAttrib(
        TransformNode.Create('Grid', 'Mosaic', Path='Grid.mosaic'), 'Name')
    transform_node.ResetChecksum()
    VolumeManager.Save(volume)
    return path


def _channel(volume_dir: str) -> ChannelNode:
    volume = VolumeManager.Load(volume_dir)
    assert volume is not None
    return cast(ChannelNode, volume.find('Block/Section/Channel'))


def _imageset(volume_dir: str, filter_name: str) -> ImageSetNode:
    filter_node = _channel(volume_dir).GetFilter(filter_name)
    assert filter_node is not None, filter_name
    return filter_node.Imageset


def _shapes(volume_dir: str, filter_name: str) -> dict[int, tuple[int, int]]:
    imageset = _imageset(volume_dir, filter_name)
    shapes: dict[int, tuple[int, int]] = {}
    for level in _LEVELS:
        image = imageset.GetImage(level)
        assert image is not None, f'{filter_name} level {level} has no image'
        shapes[level] = _shape(image.FullPath)
    return shapes


def _assemble(volume_dir: str) -> None:
    build.Execute([volume_dir, '-debug', 'Assemble', '-Filters', 'Raw8', '-Transform', 'Grid',
                   '-Downsample', ','.join(str(level) for level in _LEVELS), '-NoInterlace'])


def _build_mask_pyramid(volume_dir: str) -> None:
    build.Execute([volume_dir, '-debug', 'BuildImagePyramids', '-Filters', 'Mask',
                   '-Downsample', ','.join(str(level) for level in _LEVELS), '-NoInterlace'])


def _blob(volume_dir: str) -> None:
    build.Execute([volume_dir, '-debug', 'CreateBlobFilter', '-InputFilter', 'Raw8', '-Levels', '16,32,64',
                   '-Radius', '3', '-Median', '3'])


def _replace_level(volume_dir: str, filter_name: str, level: int, rows_delta: int) -> None:
    """Model a leftover level assembled directly at ``level`` (ceil): one row more, no recorded shrink parent."""
    volume = VolumeManager.Load(volume_dir)
    assert volume is not None
    filter_node = cast(ChannelNode, volume.find('Block/Section/Channel')).GetFilter(filter_name)
    assert filter_node is not None
    image = filter_node.Imageset.GetImage(level)
    assert image is not None
    with Image.open(image.FullPath) as im:
        grown = Image.new(im.mode, (im.width, im.height + rows_delta))
        grown.paste(im, (0, 0))
    grown.save(image.FullPath)
    for name in ('InputImageChecksum', 'Checksum'):
        image.attrib.pop(name, None)
    image.AttributesChanged = True
    VolumeManager.Save(volume)
    # Older than the level-8 parent would make the mtime rule rebuild it; keep it newer, as a later Assemble left it.
    now = time.time() + 60
    os.utime(image.FullPath, (now, now))


@pytest.fixture
def base_dir() -> Iterator[str]:
    base = tempfile.mkdtemp(prefix='nornir_mask_matches_image_')
    yield base
    shutil.rmtree(base, ignore_errors=True)


# (Y, X) offsets of the second tile: 37 * 8 rows gives a 101-row level 8; 45 * 8 columns a 109-column one.
_ODD = (37 * 8, 45 * 8)
_EVEN = (36 * 8, 44 * 8)


def test_odd_level_8_mask_levels_match_the_image(base_dir: str) -> None:
    volume_dir = _make_volume(base_dir, _ODD)
    _assemble(volume_dir)
    _build_mask_pyramid(volume_dir)

    image_shapes = _shapes(volume_dir, 'Raw8')
    assert image_shapes[8] == (101, 109)
    assert _shapes(volume_dir, 'Mask') == image_shapes
    _blob(volume_dir)
    blob = _imageset(volume_dir, 'Blob')
    for level in (16, 32, 64):
        image = blob.GetImage(level)
        assert image is not None
        assert _shape(image.FullPath) == image_shapes[level]


@pytest.mark.parametrize('filter_name', ['Mask', 'Raw8'])
def test_leftover_level_of_another_shape_is_matched(base_dir: str, filter_name: str) -> None:
    """RC3-v2 1482: a level 016 one row taller than its counterpart; the Mask levels follow the image."""
    volume_dir = _make_volume(base_dir, _ODD)
    _assemble(volume_dir)
    _replace_level(volume_dir, filter_name, 16, 1)
    image_shapes = _shapes(volume_dir, 'Raw8')
    assert _shapes(volume_dir, 'Mask')[16] != image_shapes[16], 'fixture must mismatch level 16'

    _build_mask_pyramid(volume_dir)

    assert _shapes(volume_dir, 'Mask') == image_shapes
    _blob(volume_dir)


def test_without_the_mask_rule_the_leftover_stays(base_dir: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The precondition: before this fix BuildImagePyramids kept the mismatched Mask 016 and Blob failed."""
    volume_dir = _make_volume(base_dir, _ODD)
    _assemble(volume_dir)
    _replace_level(volume_dir, 'Mask', 16, 1)
    monkeypatch.setattr(tile_ops, '_masked_image_sets', lambda image_set_node: [])

    _build_mask_pyramid(volume_dir)

    assert _shapes(volume_dir, 'Mask')[16] != _shapes(volume_dir, 'Raw8')[16]
    with pytest.raises(ValueError, match='Mask shape'):
        _blob(volume_dir)


def _pixels_sha(path: str) -> str:
    with Image.open(path) as im:
        return hashlib.sha256(im.mode.encode() + repr(im.size).encode() + im.tobytes()).hexdigest()


def _output_digests(volume_dir: str) -> dict[str, str]:
    """File SHA-256 of the Raw8 and Mask levels; pixel SHA-256 of Blob's.

    CreateBlobFilter interlaces its shrunk levels with ImageMagick, which stamps the write time into the PNG.
    """
    digests: dict[str, str] = {}
    channel_dir = _channel(volume_dir).FullPath
    for filter_name in ('Raw8', 'Mask', 'Blob'):
        imageset = _imageset(volume_dir, filter_name)
        for level in _LEVELS:
            image = imageset.GetImage(level)
            if image is not None:
                digest = _pixels_sha(image.FullPath) if filter_name == 'Blob' else _sha(image.FullPath)
                digests[os.path.relpath(image.FullPath, channel_dir)] = digest
    return digests


@pytest.mark.parametrize('offset', [_EVEN, _ODD], ids=['even', 'odd'])
def test_outputs_are_byte_identical_to_before(base_dir: str, offset: tuple[int, int],
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """Where the old pyramid already matched (fresh assemble), the mask rule changes no byte."""
    digests: list[dict[str, str]] = []
    for (name, rule) in (('new', True), ('old', False)):
        run_dir = os.path.join(base_dir, name)
        volume_dir = _make_volume(run_dir, offset)
        with monkeypatch.context() as patch:
            if not rule:
                patch.setattr(tile_ops, '_masked_image_sets', lambda image_set_node: [])
            _assemble(volume_dir)
            _build_mask_pyramid(volume_dir)
            _blob(volume_dir)
        digests.append(_output_digests(volume_dir))
    assert len(digests[0]) == 3 * len(_LEVELS) - 1  # Blob has no level 8
    assert digests[0] == digests[1]
