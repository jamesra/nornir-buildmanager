"""Assemble and AssembleTiles divide a flagged section's tiles by its shade field (tile shading correction, phase 2).

Plan ``.cursor/plans/tile_shading_correction.plan.md`` section 3: every reader that applies the per-tile gain also
divides by the section's normalized shade field when TileGains flagged it (range above about 2 crush quanta), and
exported tilesets have it baked in. Unflagged sections and filters without a field assemble exactly as before, and
are not rebuilt; a changed applied field rebuilds the assembled image and the tileset. The tests run the pipelines
on a synthetic 2 x 2 tile section whose tiles all carry the same vertical ramp.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Iterator
from typing import cast

import nornir_imageregistration
import numpy as np
import pytest
from nornir_buildmanager import build
from nornir_buildmanager.importers import shared
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    LevelNode,
    SectionNode,
    TilePyramidNode,
    TransformNode,
    VolumeManager,
    XContainerElementWrapper,
)
from nornir_imageregistration import noise_crush, tile_gains, tile_shading
from nornir_imageregistration.noise_crush import CrushParams
from nornir_imageregistration.transforms.rigid import RigidNoRotation
from PIL import Image

#: 10-bit codes of 4 counts: quantization (0.5 code in about 750) stays well below the flatness asked.
_PARAMS = CrushParams(k=2.5, step=4, sigma=1.6, offset=0, bits=10, source_dtype='uint16')
_TILE = 64
_OFFSETS = ((0, 0), (0, _TILE), (_TILE, 0), (_TILE, _TILE))  # abutting: every output pixel comes from one tile
_GAINS = (1.0, 1.2, 0.9, 1.05)
_BASE = 3000.0
#: About -4% at the top of each tile and +4% at the bottom, normalized to mean 1.
_RAW = (1.0, 0.004, 0.04, 0.006, -0.002, -0.01)
_FIELD = tile_shading.format_coefficients(
    c / float(tile_shading.evaluate(_RAW, 512, 512).mean()) for c in _RAW)


def _write_tiles(level_dir: str) -> None:
    """A flat section at ``_BASE`` counts seen through the ramp, each tile with its own stamped gain."""
    shade = tile_shading.evaluate(tile_shading.parse_coefficients(_FIELD), _TILE, _TILE)
    for i, gain in enumerate(_GAINS):
        counts = _BASE * shade * gain
        codes = np.clip(np.rint((counts - _PARAMS.offset) / _PARAMS.step - 0.5), 0, _PARAMS.max_code)
        path = os.path.join(level_dir, f'{i:03d}.png')
        noise_crush.save_crushed_png(path, codes.astype(_PARAMS.storage_dtype), _PARAMS)
        tile_gains.stamp_gain_png(path, gain)


def _make_volume(base: str, shading: dict[str, str]) -> str:
    """One crushed section with level-1 tiles, a Grid mosaic and the given TileShading* filter attributes."""
    path = os.path.join(base, 'vol')
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(1), 'Number')
    _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    os.makedirs(channel.FullPath, exist_ok=True)
    _, filter_node = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Quantized'), 'Name')
    shared.SetFilterCrushAttributes(filter_node, _PARAMS)
    filter_node.BitsPerPixel = 16
    filter_node.attrib['TileGainsChecksum'] = tile_gains.gains_checksum(dict(enumerate(_GAINS)))
    filter_node.attrib.update(shading)
    filter_node.append(TilePyramidNode.Create(NumberOfTiles=len(_OFFSETS)))
    pyramid = filter_node.TilePyramid
    pyramid.UpdateOrAddChildByAttrib(LevelNode.Create(1), 'Downsample')
    level_dir = os.path.join(pyramid.FullPath, '001')
    os.makedirs(level_dir, exist_ok=True)
    _write_tiles(level_dir)
    image_to_transform = {f'{i:03d}.png': RigidNoRotation(target_offset=offset) for i, offset in enumerate(_OFFSETS)}
    nornir_imageregistration.Mosaic(image_to_transform).SaveToMosaicFile(os.path.join(channel.FullPath, 'Grid.mosaic'))
    _, transform_node = channel.UpdateOrAddChildByAttrib(
        TransformNode.Create('Grid', 'Grid', Path='Grid.mosaic'), 'Name')
    transform_node.ResetChecksum()
    VolumeManager.Save(volume)
    return path


def _flagged(flagged: bool) -> dict[str, str]:
    return {'TileShading': _FIELD, 'TileShadingTiles': '64', 'TileShadingRangeQ': '30.00' if flagged else '1.00',
            'TileShadingFlagged': str(flagged), 'TileShadingSource': 'TileGains:Stage:abc',
            'TileShadingChecksum': tile_shading.coefficients_checksum(_FIELD, 64)}


def _load(volume_dir: str) -> XContainerElementWrapper:
    volume = VolumeManager.Load(volume_dir)
    assert volume is not None
    return cast(XContainerElementWrapper, volume)


def _find(volume: XContainerElementWrapper, xpath: str) -> XContainerElementWrapper:
    node = volume.find(xpath)
    assert node is not None, xpath
    return cast(XContainerElementWrapper, node)


def _set_filter_attributes(volume_dir: str, values: dict[str, str]) -> None:
    volume = _load(volume_dir)
    filter_node = cast(FilterNode, volume.find("Block/Section/Channel/Filter[@Name='Quantized']"))
    for key, value in values.items():
        setattr(filter_node, key, value)
    VolumeManager.Save(volume)


def _assemble(volume_dir: str) -> str:
    build.Execute([volume_dir, '-debug', 'Assemble', '-Channels', 'TEM', '-Filters', 'Quantized', '-Downsample', '1',
                   '-NoInterlace', '-Transform', 'Grid'])
    volume = _load(volume_dir)
    image = cast(FilterNode, volume.find("Block/Section/Channel/Filter[@Name='Quantized']")).GetImage(1)
    assert image is not None and os.path.isfile(image.FullPath)
    return image.FullPath


def _assemble_tiles(volume_dir: str) -> str:
    build.Execute([volume_dir, '-debug', 'AssembleTiles', '-Channels', 'TEM', '-Filters', 'Quantized', '-Transform',
                   'Grid', '-Shape', f'{_TILE},{_TILE}'])
    volume = _load(volume_dir)
    tileset = volume.find("Block/Section/Channel/Filter[@Name='Quantized']/Tileset")
    assert tileset is not None
    return os.path.join(tileset.FullPath, '001')


def _counts(path: str) -> np.ndarray:
    with Image.open(path) as im:
        codes = np.asarray(im).astype(np.float64)
    return (codes + 0.5) * _PARAMS.step + _PARAMS.offset


def _attribute(volume_dir: str, xpath: str, name: str) -> str | None:
    return _find(_load(volume_dir), xpath).attrib.get(name)


_IMAGE = "Block/Section/Channel/Filter[@Name='Quantized']/ImageSet/Level/Image"
_TILESET = "Block/Section/Channel/Filter[@Name='Quantized']/Tileset"


@pytest.fixture
def base_dir() -> Iterator[str]:
    base = tempfile.mkdtemp(prefix='nornir_assemble_shading_')
    yield base
    shutil.rmtree(base, ignore_errors=True)


def _tileset_tiles(level_dir: str) -> dict[str, np.ndarray]:
    return {name: _counts(os.path.join(level_dir, name)) for name in sorted(os.listdir(level_dir))
            if name.endswith('.png')}


def test_flagged_section_assembles_flat(base_dir: str) -> None:
    volume_dir = _make_volume(base_dir, _flagged(True))
    counts = _counts(_assemble(volume_dir))[1:-1, 1:-1]
    assert float(np.abs(counts / _BASE - 1.0).max()) < 0.002
    assert _attribute(volume_dir, _IMAGE, 'TileShadingChecksum') == _flagged(True)['TileShadingChecksum']

    tiles = _tileset_tiles(_assemble_tiles(volume_dir))
    assert len(tiles) == len(_OFFSETS)
    for name, tile_counts in tiles.items():
        assert float(np.abs(tile_counts[1:-1, 1:-1] / _BASE - 1.0).max()) < 0.002, name
    assert _attribute(volume_dir, _TILESET, 'TileShadingChecksum') == _flagged(True)['TileShadingChecksum']


def test_unflagged_section_is_corrected_too(base_dir: str) -> None:
    """James, 2026-12-14: every section's field is applied; the flag is a recorded judgement only."""
    volume_dir = _make_volume(base_dir, _flagged(False))
    counts = _counts(_assemble(volume_dir))[1:-1, 1:-1]
    assert float(np.abs(counts / _BASE - 1.0).max()) < 0.002
    assert _attribute(volume_dir, _IMAGE, 'TileShadingChecksum') == _flagged(False)['TileShadingChecksum']


def test_section_without_a_field_is_bit_identical(base_dir: str) -> None:
    """Gain applied, no field recorded: the output bytes equal those of a filter that never had a field."""
    reference_dir = _make_volume(os.path.join(base_dir, 'reference'), {})
    volume_dir = _make_volume(os.path.join(base_dir, 'test'), {})
    with open(_assemble(reference_dir), 'rb') as f:
        reference = f.read()
    with open(_assemble(volume_dir), 'rb') as f:
        assert f.read() == reference
    assert _attribute(volume_dir, _IMAGE, 'TileShadingChecksum') is None
    counts = _counts(_assemble(volume_dir))[1:-1, 1:-1]
    assert float(np.ptp(counts) / _BASE) > 0.05  # the ramp is still there: only the gains were applied

    reference_tiles = _assemble_tiles(reference_dir)
    tiles = _assemble_tiles(volume_dir)
    names = sorted(n for n in os.listdir(reference_tiles) if n.endswith('.png'))
    assert names == sorted(n for n in os.listdir(tiles) if n.endswith('.png'))
    for name in names:
        with open(os.path.join(reference_tiles, name), 'rb') as a, open(os.path.join(tiles, name), 'rb') as b:
            assert a.read() == b.read(), name
    assert _attribute(volume_dir, _TILESET, 'TileShadingChecksum') is None


def test_recording_a_field_rebuilds_its_outputs_once(base_dir: str) -> None:
    volume_dir = _make_volume(base_dir, {})
    image = _assemble(volume_dir)
    tiles_dir = _assemble_tiles(volume_dir)
    image_time = os.path.getmtime(image)
    first_tile = os.path.join(tiles_dir, min(n for n in os.listdir(tiles_dir) if n.endswith('.png')))
    tile_time = os.path.getmtime(first_tile)

    # A rerun with nothing changed rebuilds nothing.
    assert os.path.getmtime(_assemble(volume_dir)) == image_time
    assert _assemble_tiles(volume_dir) == tiles_dir
    assert os.path.getmtime(first_tile) == tile_time

    # A field is recorded: both are rebuilt with it, then kept.
    _set_filter_attributes(volume_dir, _flagged(True))
    counts = _counts(_assemble(volume_dir))[1:-1, 1:-1]
    assert float(np.abs(counts / _BASE - 1.0).max()) < 0.002
    tiles = _tileset_tiles(_assemble_tiles(volume_dir))
    assert all(float(np.abs(c[1:-1, 1:-1] / _BASE - 1.0).max()) < 0.002 for c in tiles.values())
    image_time = os.path.getmtime(image)
    tile_time = os.path.getmtime(first_tile)
    assert os.path.getmtime(_assemble(volume_dir)) == image_time
    _assemble_tiles(volume_dir)
    assert os.path.getmtime(first_tile) == tile_time


def test_new_gains_rebuild_the_assembled_image_once(base_dir: str) -> None:
    """The same bookkeeping for TileGainsChecksum: a kept image node records the new gains, so it is rebuilt once."""
    volume_dir = _make_volume(base_dir, {})
    image = _assemble(volume_dir)
    _set_filter_attributes(volume_dir, {'TileGainsChecksum': 'new gains'})
    _assemble(volume_dir)
    image_time = os.path.getmtime(image)
    assert _attribute(volume_dir, _IMAGE, 'TileGainsChecksum') == 'new gains'
    assert os.path.getmtime(_assemble(volume_dir)) == image_time


def test_tiles_carrying_the_shade_chunk_assemble_the_same_and_outputs_carry_none(base_dir: str) -> None:
    """The nornir_shade chunk is a copy for readers: nornir applies the filter's field, and the outputs, which have
    the correction baked in, carry no chunk (a reader must not apply it twice)."""
    reference_dir = _make_volume(os.path.join(base_dir, 'reference'), _flagged(True))
    volume_dir = _make_volume(os.path.join(base_dir, 'test'), _flagged(True))
    text = tile_shading.shade_chunk_text_from_attributes(_flagged(True))
    level_dir = os.path.join(_find(_load(volume_dir), "Block/Section/Channel/Filter[@Name='Quantized']/TilePyramid")
                             .FullPath, '001')
    for name in os.listdir(level_dir):
        assert tile_gains.stamp_tile_chunks(os.path.join(level_dir, name), None, text)
    with open(_assemble(reference_dir), 'rb') as f:
        reference = f.read()
    image = _assemble(volume_dir)
    with open(image, 'rb') as f:
        assert f.read() == reference
    reference_tiles = _assemble_tiles(reference_dir)
    tiles = _assemble_tiles(volume_dir)
    for name in sorted(n for n in os.listdir(tiles) if n.endswith('.png')):
        with open(os.path.join(reference_tiles, name), 'rb') as a, open(os.path.join(tiles, name), 'rb') as b:
            assert a.read() == b.read(), name
        with Image.open(os.path.join(tiles, name)) as im:
            assert tile_shading.SHADE_PNG_TEXT_KEY not in getattr(im, 'text', {})
