"""The post-stage tile check (``tilecheck``; rule ``pixels-are-right``, James 2026-12-22) on small crushed tilesets.

A crushed tileset pyramid and tile pyramid built by the stages pass; each failure kind raises TileCheckError naming
the failing file.
"""
from __future__ import annotations

import logging
import os
import random
from typing import Any
from unittest import mock

import numpy as np
import pytest
from nornir_buildmanager.importers import shared
from nornir_buildmanager.operations import crushlevels, tilecheck
from nornir_buildmanager.operations import tile as tile_ops
from nornir_buildmanager.operations.tilecheck import TileCheckError
from nornir_buildmanager.templates import Current as Templates
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    LevelNode,
    SectionNode,
    TilePyramidNode,
    TilesetNode,
    VolumeManager,
)
from nornir_imageregistration import noise_crush
from nornir_imageregistration.noise_crush import CrushParams
from PIL import Image

_PARAMS = CrushParams(k=2.5, step=100, sigma=40.0, offset=0, bits=8, source_dtype='uint16')
_CUTOFFS = (0.001, 0.999)
_TILE = 16
_PREFIX = 'Quantized_'
_POSTFIX = '.png'
_GRID = (4, 4)  # (columns, rows) of level 1; level 2 is 2x2, so the fixed sample covers every level-2 tile
_PYRAMID_TILES = 4
_PYRAMID_SIZE = 64
_TILESET_XPATH = 'Block/Section/Channel/Filter/Tileset'
_PYRAMID_XPATH = 'Block/Section/Channel/Filter/TilePyramid'


def _section_codes(height: int, width: int, seed: int) -> np.ndarray:
    """Level-1 codes of a low-contrast section: tissue spanning 17 sigma plus noise."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    tissue = 5000.0 + 17.0 * _PARAMS.sigma * (x / width + 0.05 * np.sin(y / 5.0))
    counts = tissue + rng.normal(0.0, _PARAMS.sigma, size=tissue.shape)
    return noise_crush.crush(np.clip(counts, 0, 65535).astype(np.uint16), _PARAMS)


def _crushed_filter(volume_dir: str, histogram_codes: np.ndarray) -> tuple[Any, FilterNode]:
    volume = VolumeManager.Load(volume_dir, Create=True)
    assert volume is not None
    (_, block) = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    (_, section) = block.UpdateOrAddChildByAttrib(SectionNode.Create(695), 'Number')
    (_, channel) = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    (_, filter_node) = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Quantized'), 'Name')
    shared.SetFilterCrushAttributes(filter_node, _PARAMS)
    shared.SetFilterCodeHistogram(filter_node, np.bincount(histogram_codes.ravel(), minlength=256), _CUTOFFS)
    return volume, filter_node


def _built_tileset(root: str, caplog: pytest.LogCaptureFixture) -> Any:
    """A crushed 4x4 tileset whose coarser levels BuildTilesetPyramid built (and checked); the reloaded node."""
    volume_dir = os.path.join(root, 'volume')
    codes = _section_codes(_GRID[1] * _TILE, _GRID[0] * _TILE, seed=11)
    (volume, filter_node) = _crushed_filter(volume_dir, codes)
    (_, tile_set) = filter_node.UpdateOrAddChildByAttrib(TilesetNode.Create(), 'Path')
    tile_set.TileXDim = str(_TILE)
    tile_set.TileYDim = str(_TILE)
    tile_set.FilePrefix = _PREFIX
    tile_set.FilePostfix = _POSTFIX
    tile_set.CoordFormat = Templates.GridTileCoordFormat
    (_, level) = tile_set.UpdateOrAddChildByAttrib(LevelNode.Create(1), 'Downsample')
    level.GridDimX = _GRID[0]
    level.GridDimY = _GRID[1]
    os.makedirs(level.FullPath, exist_ok=True)
    for iy in range(_GRID[1]):
        for ix in range(_GRID[0]):
            noise_crush.save_crushed_png(os.path.join(level.FullPath, Templates.GridTileName(_PREFIX, ix, iy, _POSTFIX)),
                                         codes[iy * _TILE:(iy + 1) * _TILE, ix * _TILE:(ix + 1) * _TILE], _PARAMS)
    VolumeManager.Save(volume)

    volume = VolumeManager.Load(volume_dir)
    tile_set = volume.find(_TILESET_XPATH)
    with caplog.at_level(logging.INFO, logger=tile_ops.__name__), \
            mock.patch.object(tile_ops, 'get_temp_dir_for_tileset_level',
                              side_effect=lambda lvl: os.path.join(root, 'tmp', os.path.basename(lvl.FullPath))):
        for node in tile_ops._build_tileset_pyramid_levels(tile_set):
            VolumeManager.Save(node)
    return VolumeManager.Load(volume_dir).find(_TILESET_XPATH)


def _check_level_two(tile_set: Any) -> None:
    """Run the check on level 2 (built from level 1) as the stage does, with every level-2 tile sampled."""
    levels = {int(level.Downsample): level for level in tile_set.Levels}
    tilecheck.check_tileset_levels(tile_set, tile_set.FindParent('Filter'), [(levels[2], levels[1])], job_start=0.0,
                                   logger=logging.getLogger(__name__), rng=random.Random(1))


def _level_two_tile(tile_set: Any, x: int = 0, y: int = 0) -> str:
    level = next(level for level in tile_set.Levels if int(level.Downsample) == 2)
    return os.path.join(level.FullPath, Templates.GridTileName(_PREFIX, x, y, _POSTFIX))


def _codes(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im).copy()


def _level_two_params(tile_set: Any) -> CrushParams:
    params = crushlevels.held_params(tile_set.FindParent('Filter'), tile_set, 2)
    assert params is not None
    return params


class TestTilesetCheck:

    def test_a_built_pyramid_passes_and_logs(self, tmp_path, caplog) -> None:
        tile_set = _built_tileset(str(tmp_path), caplog)
        assert any('Tile check passed' in r.getMessage() and r.getMessage().endswith('levels 2, 4') for r in caplog.records)
        _check_level_two(tile_set)

    def test_a_missing_tile_is_named(self, tmp_path, caplog) -> None:
        tile_set = _built_tileset(str(tmp_path), caplog)
        path = _level_two_tile(tile_set)
        os.remove(path)
        with pytest.raises(TileCheckError, match='is missing') as e:
            _check_level_two(tile_set)
        assert path in str(e.value)

    def test_a_tile_written_before_the_stage_is_named(self, tmp_path, caplog) -> None:
        tile_set = _built_tileset(str(tmp_path), caplog)
        path = _level_two_tile(tile_set)
        os.utime(path, (1.0, 1.0))
        levels = {int(level.Downsample): level for level in tile_set.Levels}
        with pytest.raises(TileCheckError, match='not written by this stage') as e:
            tilecheck.check_tileset_levels(tile_set, tile_set.FindParent('Filter'), [(levels[2], levels[1])],
                                           job_start=os.stat(_level_two_tile(tile_set, 1, 1)).st_mtime,
                                           logger=logging.getLogger(__name__), rng=random.Random(1))
        assert path in str(e.value)

    def test_wrong_dimensions_are_named(self, tmp_path, caplog) -> None:
        tile_set = _built_tileset(str(tmp_path), caplog)
        path = _level_two_tile(tile_set)
        noise_crush.save_crushed_png(path, _codes(path)[:_TILE // 2, :], _level_two_params(tile_set))
        with pytest.raises(TileCheckError, match=f'{_TILE}x{_TILE // 2}') as e:
            _check_level_two(tile_set)
        assert path in str(e.value)

    def test_a_chunk_that_differs_from_the_level_is_named(self, tmp_path, caplog) -> None:
        tile_set = _built_tileset(str(tmp_path), caplog)
        path = _level_two_tile(tile_set)
        params = _level_two_params(tile_set)
        wrong = CrushParams(**{**params.__dict__, 'step': params.step * 2})
        noise_crush.save_crushed_png(path, _codes(path), wrong)
        with pytest.raises(TileCheckError, match='does not equal <Level Downsample=2> CrushStep=') as e:
            _check_level_two(tile_set)
        assert path in str(e.value)

    def test_a_tile_off_its_children_by_more_than_a_step_is_named(self, tmp_path, caplog) -> None:
        tile_set = _built_tileset(str(tmp_path), caplog)
        path = _level_two_tile(tile_set)
        params = _level_two_params(tile_set)
        codes = _codes(path).astype(np.int64)
        shift = 3  # Codes, i.e. 3 steps of the level: well past the one-step tolerance
        noise_crush.save_crushed_png(path, np.clip(codes + shift, 0, params.max_code).astype(np.uint8), params)
        with pytest.raises(TileCheckError, match='differs from the mean') as e:
            _check_level_two(tile_set)
        assert path in str(e.value)

    def test_a_constant_tile_over_content_is_named(self, tmp_path, caplog) -> None:
        tile_set = _built_tileset(str(tmp_path), caplog)
        path = _level_two_tile(tile_set)
        codes = _codes(path)
        constant = np.full_like(codes, round(float(codes.mean())))
        noise_crush.save_crushed_png(path, constant, _level_two_params(tile_set))
        with pytest.raises(TileCheckError, match='is constant') as e:
            _check_level_two(tile_set)
        assert path in str(e.value)

    def test_level_one_checks_only_the_tiles_assemble_wrote(self, tmp_path, caplog) -> None:
        tile_set = _built_tileset(str(tmp_path), caplog)
        level_one = next(level for level in tile_set.Levels if int(level.Downsample) == 1)
        written = {(x, y) for y in range(_GRID[1]) for x in range(_GRID[0])} - {(0, 0)}  # (0, 0): empty space
        os.remove(os.path.join(level_one.FullPath, Templates.GridTileName(_PREFIX, 0, 0, _POSTFIX)))
        check = (lambda: tilecheck.check_tileset_levels(tile_set, tile_set.FindParent('Filter'), [(level_one, None)],
                                                        0.0, logging.getLogger(__name__),
                                                        level_one_written=written, rng=random.Random(1)))
        check()
        missing = os.path.join(level_one.FullPath, Templates.GridTileName(_PREFIX, 3, 3, _POSTFIX))
        os.remove(missing)
        with pytest.raises(TileCheckError, match='is missing') as e:
            check()
        assert missing in str(e.value)


def _built_pyramid(root: str, caplog: pytest.LogCaptureFixture) -> Any:
    """A crushed tile pyramid whose levels 2 and 4 BuildTilePyramids built (and checked); the reloaded node."""
    volume_dir = os.path.join(root, 'volume')
    tiles = [_section_codes(_PYRAMID_SIZE, _PYRAMID_SIZE, seed=i) for i in range(_PYRAMID_TILES)]
    (volume, filter_node) = _crushed_filter(volume_dir, np.concatenate([t.ravel() for t in tiles]))
    filter_node.append(TilePyramidNode.Create(NumberOfTiles=_PYRAMID_TILES))
    pyramid = filter_node.TilePyramid
    pyramid.UpdateOrAddChildByAttrib(LevelNode.Create(1), 'Downsample')
    level_dir = os.path.join(pyramid.FullPath, '001')
    os.makedirs(level_dir, exist_ok=True)
    for (i, codes) in enumerate(tiles):
        noise_crush.save_crushed_png(os.path.join(level_dir, f'{i:03d}.png'), codes, _PARAMS)
    VolumeManager.Save(volume)
    with caplog.at_level(logging.INFO, logger=tile_ops.__name__):
        tile_ops.BuildTilePyramids(PyramidNode=pyramid, Levels=[1, 2, 4])
    VolumeManager.Save(volume)
    return VolumeManager.Load(volume_dir).find(_PYRAMID_XPATH)


def _pyramid_write(pyramid: Any) -> tilecheck.PyramidLevelWrite:
    return tilecheck.PyramidLevelWrite(os.path.join(pyramid.FullPath, '002'), 2.0, os.path.join(pyramid.FullPath, '001'),
                                       1.0, frozenset(f'{i:03d}.png' for i in range(_PYRAMID_TILES)))


class TestTilePyramidCheck:

    def test_a_built_pyramid_passes_and_logs(self, tmp_path, caplog) -> None:
        pyramid = _built_pyramid(str(tmp_path), caplog)
        assert any('Tile check passed' in r.getMessage() and r.getMessage().endswith('levels 2, 4') for r in caplog.records)
        tilecheck.check_tile_pyramid_levels(pyramid, pyramid.FindParent('Filter'), [_pyramid_write(pyramid)],
                                            _PYRAMID_TILES, 0.0, logging.getLogger(__name__))

    def test_a_level_one_count_mismatch_is_named(self, tmp_path, caplog) -> None:
        pyramid = _built_pyramid(str(tmp_path), caplog)
        with pytest.raises(TileCheckError, match=f'holds {_PYRAMID_TILES - 1} tiles; its NumberOfTiles is'):
            tilecheck.check_tile_pyramid_levels(pyramid, pyramid.FindParent('Filter'), [_pyramid_write(pyramid)],
                                                _PYRAMID_TILES - 1, 0.0, logging.getLogger(__name__))

    def test_a_coarse_tile_off_its_source_is_named(self, tmp_path, caplog) -> None:
        pyramid = _built_pyramid(str(tmp_path), caplog)
        path = os.path.join(pyramid.FullPath, '002', '001.png')
        params = crushlevels.held_params(pyramid.FindParent('Filter'), pyramid, 2)
        assert params is not None
        noise_crush.save_crushed_png(path, np.clip(_codes(path).astype(np.int64) + 3, 0, params.max_code)
                                     .astype(np.uint8), params)
        with pytest.raises(TileCheckError, match='differs from the mean') as e:
            tilecheck.check_tile_pyramid_levels(pyramid, pyramid.FindParent('Filter'), [_pyramid_write(pyramid)],
                                                _PYRAMID_TILES, 0.0, logging.getLogger(__name__))
        assert path in str(e.value)

    def test_an_uncrushed_filter_is_not_checked(self, caplog) -> None:
        filter_node = FilterNode.Create('Raw8')
        with caplog.at_level(logging.DEBUG):
            tilecheck.check_tile_pyramid_levels(mock.Mock(FullPath='p'), filter_node, [mock.Mock()], 0, 0.0,
                                                logging.getLogger(__name__))
        assert any('not crushed' in r.getMessage() for r in caplog.records)
