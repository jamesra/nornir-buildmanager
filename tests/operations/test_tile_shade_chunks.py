"""Existing volumes get the ``nornir_shade`` chunk through the TileGains pipeline (James, q001411, 2026-12-10).

Plan ``.cursor/plans/tile_shading_correction.plan.md``, phase 3. A gain-first filter with a recorded shade field and
tiles written before the chunk existed (RC3-v2, RC2-v2): ``nornir-build TileGains <volume> -Filters Quantized`` reads
only each tile's header chunks, splices the chunk into every tile at every level without touching the image data or
the file time, and records ``TileShadingChunkChecksum``; a second run reads no tile. BuildTilePyramids then carries
the chunk into each level it builds.
"""
from __future__ import annotations

import os
import shutil
import struct
import tempfile
from collections.abc import Iterator
from typing import cast
from unittest import mock

import nornir_imageregistration
import numpy as np
import pytest
from nornir_buildmanager import build
from nornir_buildmanager.importers import shared
from nornir_buildmanager.operations import tilegains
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

_PARAMS = CrushParams(k=2.5, step=100, sigma=40.0, offset=0, bits=8, source_dtype='uint16')
_TILE = 32
_GRID = 8
_FIELD = tile_shading.format_coefficients((1.0, 0.0, 0.04, 0.0, 0.0, 0.0))
_MEAN_CODE = '100.000'
_OLD_TIME_NS = 1_600_000_000_000_000_000
_FILTER = "Block/Section/Channel/Filter[@Name='Quantized']"


def _recorded_field() -> dict[str, str]:
    """A field as a gain-first import recorded it, with its flag judged under today's rule (no re-judge)."""
    quantum = float(noise_crush.section_step(_PARAMS.k, _PARAMS.sigma))
    flag = tile_shading.flagged(tile_shading.parse_coefficients(_FIELD), float(_MEAN_CODE),
                                tile_shading.code_half(quantum, float(_PARAMS.offset)))
    return {'TileShading': _FIELD, 'TileShadingTiles': str(_GRID * _GRID), 'TileShadingRangeQ': '8.00',
            'TileShadingMeanCode': _MEAN_CODE, 'TileShadingFlagged': str(flag), 'TileShadingSource': 'Import:abc',
            'TileShadingChecksum': tile_shading.coefficients_checksum(_FIELD, _GRID * _GRID)}


def _make_volume(path: str) -> None:
    """One gain-first crushed section, level-1 tiles without the chunk, a Stage mosaic and a recorded field."""
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(1), 'Number')
    _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    os.makedirs(channel.FullPath, exist_ok=True)
    _, filter_node = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Quantized'), 'Name')
    shared.SetFilterCrushAttributes(filter_node, _PARAMS, gain_first=True, gains_checksum='abc')
    filter_node.BitsPerPixel = 8
    filter_node.attrib.update(_recorded_field())
    rng = np.random.default_rng(5)
    codes = {t: rng.integers(80, 120, (_TILE, _TILE)).astype(np.uint8) for t in range(_GRID * _GRID)}
    histogram = np.zeros(_PARAMS.max_code + 1, dtype=np.int64)
    for tile_codes in codes.values():
        histogram += np.bincount(tile_codes.ravel(), minlength=_PARAMS.max_code + 1)
    shared.SetFilterCodeHistogram(filter_node, histogram, (0.001, 0.999))
    filter_node.append(TilePyramidNode.Create(NumberOfTiles=len(codes)))
    pyramid = filter_node.TilePyramid
    pyramid.UpdateOrAddChildByAttrib(LevelNode.Create(1), 'Downsample')
    level_dir = os.path.join(pyramid.FullPath, '001')
    os.makedirs(level_dir, exist_ok=True)
    for tile, tile_codes in codes.items():
        noise_crush.save_crushed_png(os.path.join(level_dir, f'{tile:03d}.png'), tile_codes, _PARAMS)
    pitch = _TILE - 4
    offsets = {t: ((t // _GRID) * pitch, (t % _GRID) * pitch) for t in codes}
    nornir_imageregistration.Mosaic({f'{t:03d}.png': RigidNoRotation(np.array(o, dtype=float))
                                     for t, o in offsets.items()}).SaveToMosaicFile(
        os.path.join(channel.FullPath, 'Stage.mosaic'))
    _, transform = channel.UpdateOrAddChildByAttrib(TransformNode.Create('Stage', 'Stage', Path='Stage.mosaic'),
                                                    'Name')
    transform.ResetChecksum()
    VolumeManager.Save(volume)


def _filter(volume_dir: str) -> XContainerElementWrapper:
    volume = VolumeManager.Load(volume_dir)
    assert volume is not None
    node = volume.find(_FILTER)
    assert node is not None
    return cast(XContainerElementWrapper, node)


def _tiles(volume_dir: str) -> list[str]:
    pyramid = cast(FilterNode, _filter(volume_dir)).TilePyramid
    assert pyramid is not None
    return sorted(os.path.join(level.FullPath, name) for level in pyramid.Levels
                  for name in os.listdir(level.FullPath) if name.endswith('.png'))


def _image_data(path: str) -> bytes:
    """Everything from the first IDAT chunk on."""
    with open(path, 'rb') as f:
        data = f.read()
    pos = 8
    while struct.unpack('>4s', data[pos + 4:pos + 8])[0] != b'IDAT':
        pos += 12 + struct.unpack('>I', data[pos:pos + 4])[0]
    return data[pos:]


def _shade_text(path: str) -> str | None:
    with Image.open(path) as im:
        return getattr(im, 'text', {}).get(tile_shading.SHADE_PNG_TEXT_KEY)


@pytest.fixture
def volume_dir() -> Iterator[str]:
    base = tempfile.mkdtemp(prefix='nornir_shade_chunks_')
    path = os.path.join(base, 'vol')
    _make_volume(path)
    yield path
    shutil.rmtree(base, ignore_errors=True)


def _tilegains(volume_dir: str) -> None:
    build.Execute([volume_dir, '-debug', 'TileGains', '-Filters', 'Quantized', '-InputTransform', 'Stage',
                   '-Downsample', '1'])


def test_tilegains_adds_the_chunk_to_every_level_without_changing_pixels_or_times(volume_dir: str) -> None:
    build.Execute([volume_dir, '-debug', 'BuildTilePyramids', '-Filters', 'Quantized', '-Downsample', '1,2'])
    tiles = _tiles(volume_dir)
    assert len(tiles) == 2 * _GRID * _GRID and all(_shade_text(p) is None for p in tiles)  # a volume from before
    for path in tiles:
        os.utime(path, ns=(_OLD_TIME_NS, _OLD_TIME_NS))
    image_data = {p: _image_data(p) for p in tiles}

    _tilegains(volume_dir)
    filter_node = _filter(volume_dir)
    expected = tile_shading.shade_chunk_text_from_attributes(filter_node.attrib)
    assert expected is not None
    for path in tiles:
        assert _shade_text(path) == expected, path
        assert _image_data(path) == image_data[path], path
        assert os.stat(path).st_mtime_ns == _OLD_TIME_NS, path
    assert filter_node.attrib[tilegains.SHADE_CHUNK_ATTRIB] == tile_shading.shade_chunk_checksum(expected)
    assert {k: v for k, v in filter_node.attrib.items() if k in tilegains.SHADING_ATTRIBS} == _recorded_field()
    assert 'TileGainsChecksum' not in filter_node.attrib  # no gain is stamped on a gain-first filter

    # A second run reads no tile: the filter records that every tile carries the chunk.
    calls: list[str] = []
    real = tile_gains.stamp_tile_chunks
    with mock.patch.object(tile_gains, 'stamp_tile_chunks',
                           side_effect=lambda path, *args: calls.append(path) or real(path, *args)):
        _tilegains(volume_dir)
    assert calls == []

    # Levels built later carry the chunk of the level they are built from.
    build.Execute([volume_dir, '-debug', 'BuildTilePyramids', '-Filters', 'Quantized', '-Downsample', '1,2,4'])
    level_4 = [p for p in _tiles(volume_dir) if os.path.basename(os.path.dirname(p)) == '004']
    assert len(level_4) == _GRID * _GRID
    assert all(_shade_text(p) == expected for p in level_4)


def test_a_changed_flag_restamps_the_tiles(volume_dir: str) -> None:
    _tilegains(volume_dir)
    tiles = _tiles(volume_dir)
    before = _shade_text(tiles[0])
    assert before is not None and tile_shading.ShadeChunk.from_text(before).flagged
    # The mean code a re-judge sees moves the flag (the rule judges a uniform tile at the mean code): far below the
    # range, the same ramp no longer reaches a whole code.
    volume = VolumeManager.Load(volume_dir)
    assert volume is not None
    node = cast(FilterNode, volume.find(_FILTER))
    node.TileShadingMeanCode = '1.000'
    VolumeManager.Save(volume)
    _tilegains(volume_dir)
    filter_node = _filter(volume_dir)
    assert filter_node.attrib['TileShadingFlagged'] == 'False'
    after = _shade_text(tiles[0])
    assert after is not None and not tile_shading.ShadeChunk.from_text(after).flagged
    assert after == tile_shading.shade_chunk_text_from_attributes(filter_node.attrib)
