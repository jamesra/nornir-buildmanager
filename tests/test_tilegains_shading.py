"""TileGains measures the within-tile shading from the tiles it reads for the gains, and records it on the filter.

Plan: ``.cursor/plans/tile_shading_correction.plan.md``; method James q001335 (clipped mean, degree-2 surface,
flag above about 2 crush quanta).
"""
from __future__ import annotations

import json
import os
import tempfile
from types import SimpleNamespace
from typing import Any
from unittest import mock

import nornir_imageregistration
import numpy as np
import pytest
from nornir_buildmanager.importers import shared
from nornir_buildmanager.operations import tilegains
from nornir_imageregistration import noise_crush, tile_gains, tile_shading
from nornir_imageregistration.transforms.rigid import RigidNoRotation

PARAMS = noise_crush.CrushParams(k=2.5, step=100, sigma=40.0, offset=0, bits=8, source_dtype='uint16')
QUANTUM = float(PARAMS.step)  # the section's level-1 step (noise_crush.shading_quantum)
LEVEL = 10000.0
TILE = 128
PITCH = 100  # 28 px overlap
GRID = 8  # 64 tiles: above tile_shading.MIN_TILES
RAMP = (1.0, 0.0, 0.04, 0.0, 0.0, 0.0)  # 4% brighter at the bottom of every tile, 4% darker at the top
FLAT = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
LEVELS = (1, 2)


class _Level(SimpleNamespace):
    pass


class _Pyramid:
    def __init__(self, root: str):
        self.Levels = [_Level(Downsample=d, FullPath=os.path.join(root, f'{d:03d}')) for d in LEVELS]

    def GetLevel(self, downsample: int) -> _Level | None:
        return next((level for level in self.Levels if level.Downsample == downsample), None)


def _offsets(grid: int) -> dict[int, tuple[int, int]]:
    return {r * grid + c: (r * PITCH, c * PITCH) for r in range(grid) for c in range(grid)}


def _write_tiles(pyramid: _Pyramid, shade_terms, grid: int = GRID, seed: int = 11) -> None:
    """Crushed tiles cut from one texture, each shaded by ``shade_terms`` and given its own brightness."""
    rng = np.random.default_rng(seed)
    size = PITCH * (grid - 1) + TILE
    tissue = LEVEL * (1.0 + 0.1 * rng.standard_normal((size, size)))
    shade = tile_shading.evaluate(shade_terms, TILE, TILE)
    for tile, (y, x) in _offsets(grid).items():
        brightness = 1.1 if tile % 7 == 3 else 1.0
        counts = tissue[y:y + TILE, x:x + TILE] * shade * brightness + rng.normal(0, PARAMS.sigma, (TILE, TILE))
        codes = noise_crush.crush(np.clip(counts, 0, 65535).astype(np.uint16), PARAMS)
        for level in pyramid.Levels:
            d = level.Downsample
            noise_crush.save_crushed_png(os.path.join(level.FullPath, f'{tile:03d}.png'), codes[::d, ::d], PARAMS)


def _volume(root: str, shade_terms=RAMP, grid: int = GRID) -> tuple[SimpleNamespace, SimpleNamespace]:
    pyramid = _Pyramid(root)
    for level in pyramid.Levels:
        os.makedirs(level.FullPath)
    _write_tiles(pyramid, shade_terms, grid)
    mosaic = nornir_imageregistration.Mosaic({f'{tile:03d}.png': RigidNoRotation(np.array(offset, dtype=float))
                                              for tile, offset in _offsets(grid).items()})
    mosaic_path = os.path.join(root, 'Stage.mosaic')
    mosaic.SaveToMosaicFile(mosaic_path)
    transform = SimpleNamespace(Name='Stage', attrib={'Checksum': 'abc'}, FullPath=mosaic_path)
    filter_node = SimpleNamespace(Name='Raw8', attrib=PARAMS.to_attributes(), FullPath=root, HasTilePyramid=True,
                                  TilePyramid=pyramid)
    return transform, filter_node


def _record(filter_node: SimpleNamespace) -> None:
    """What the pipeline's save does with the attributes TileGains set on the node."""
    for key in list(vars(filter_node)):
        if key.startswith(('TileGains', 'TileShading')):
            filter_node.attrib[key] = vars(filter_node).pop(key)


@pytest.fixture
def volume():
    with tempfile.TemporaryDirectory() as root:
        yield _volume(root)


def test_the_shade_field_is_recorded_with_its_check(volume):
    transform, filter_node = volume
    assert tilegains.TileGains(transform, filter_node, Downsample=1) is filter_node
    _record(filter_node)
    attrib = filter_node.attrib
    assert attrib['TileShadingTiles'] == str(GRID * GRID)
    assert attrib['TileShadingFlagged'] == 'True'
    assert attrib['TileShadingSource'] == 'TileGains:Stage:abc'
    coefficients = tile_shading.parse_coefficients(attrib['TileShading'])
    # The fitted field is the tiles' ramp (64 small tiles of noisy tissue: within 0.3% of the mean).
    truth = tile_shading.evaluate(RAMP, 64, 64)
    assert np.abs(tile_shading.evaluate(coefficients, 64, 64) - truth).max() < 0.003
    true_range = float(truth.max() - truth.min()) * LEVEL / QUANTUM
    assert float(attrib['TileShadingRangeQ']) == pytest.approx(true_range, rel=0.05)
    assert attrib['TileShadingChecksum'] == tile_shading.coefficients_checksum(attrib['TileShading'], GRID * GRID)


def test_a_rerun_on_the_same_tiles_changes_nothing(volume):
    transform, filter_node = volume
    tilegains.TileGains(transform, filter_node, Downsample=1)
    _record(filter_node)
    before = dict(filter_node.attrib)
    assert tilegains.TileGains(transform, filter_node, Downsample=1) is None
    _record(filter_node)
    assert filter_node.attrib == before


def test_changed_tiles_rebuild_the_field(volume):
    transform, filter_node = volume
    tilegains.TileGains(transform, filter_node, Downsample=1)
    _record(filter_node)
    checksum = filter_node.attrib['TileShadingChecksum']
    _write_tiles(filter_node.TilePyramid, FLAT, seed=12)  # a new capture of the section: no shading
    assert tilegains.TileGains(transform, filter_node, Downsample=1) is filter_node
    _record(filter_node)
    assert filter_node.attrib['TileShadingChecksum'] != checksum
    assert filter_node.attrib['TileShadingFlagged'] == 'False'
    assert float(filter_node.attrib['TileShadingRangeQ']) < 2.0


def test_a_new_transform_keeps_the_field_of_the_same_tiles(volume):
    transform, filter_node = volume
    tilegains.TileGains(transform, filter_node, Downsample=1)
    _record(filter_node)
    before = {k: v for k, v in filter_node.attrib.items() if k.startswith('TileShading')}
    transform.attrib['Checksum'] = 'def'
    tilegains.TileGains(transform, filter_node, Downsample=1)
    _record(filter_node)
    assert {k: v for k, v in filter_node.attrib.items() if k.startswith('TileShading')} == before


def test_gains_are_the_same_as_without_the_shading(volume):
    """The shade field rides on the reads; the gains TileGains stamps are bit for bit those of the plain solve."""
    transform, filter_node = volume
    tilegains.TileGains(transform, filter_node, Downsample=1)
    level = filter_node.TilePyramid.GetLevel(1).FullPath
    names = {t: f'{t:03d}.png' for t in _offsets(GRID)}
    mosaic = nornir_imageregistration.Mosaic.LoadFromMosaicFile(transform.FullPath)
    placements = tilegains.mosaic_placements(mosaic, TILE, TILE)
    plain = tile_gains.compute_tile_gains(placements, tilegains._counts_reader(level, names, PARAMS, None), 1,
                                          low=0.5, high=float('inf'), max_workers=8)
    stamped = {t: tile_gains.read_gain_png(os.path.join(level, n)) for t, n in names.items()}
    assert stamped == {t: round(g, 6) for t, g in plain.gains.items()}


def test_too_few_tiles_record_nothing():
    with tempfile.TemporaryDirectory() as root:
        transform, filter_node = _volume(root, grid=5)
        tilegains.TileGains(transform, filter_node, Downsample=1)
        _record(filter_node)
        assert not any(key.startswith('TileShading') for key in filter_node.attrib)


def test_a_legacy_filter_records_no_field(volume):
    transform, filter_node = volume
    filter_node.attrib = {'MinIntensityCutoff': '0', 'MaxIntensityCutoff': '255'}
    assert tilegains.TileGains(transform, filter_node, Downsample=1) is None
    assert not any(key.startswith('TileShading') for key in vars(filter_node))


def test_the_quantum_is_the_level_1_step_with_or_without_the_level_rule():
    """The unit the 2 q threshold was set in (RC3 round 3): the level-1 step, not the level rule's level-4 step."""
    histogram = np.zeros(PARAMS.max_code + 1)
    histogram[60:140] = 1000
    node = SimpleNamespace(attrib=PARAMS.to_attributes(), CodeHistogram=histogram)
    assert tilegains.shading_quantum(node) == QUANTUM
    assert tilegains.shading_quantum(SimpleNamespace(attrib=PARAMS.to_attributes())) == QUANTUM
    assert tilegains.shading_quantum(SimpleNamespace(attrib={})) is None


def test_a_range_judged_in_another_quantum_is_re_judged_without_a_new_field(volume):
    """A field recorded before 2026-12-10 (range in level-rule level-4 steps, 4x) gets its range and flag rewritten."""
    transform, filter_node = volume
    tilegains.TileGains(transform, filter_node, Downsample=1)
    _record(filter_node)
    before = dict(filter_node.attrib)
    filter_node.attrib['TileShadingRangeQ'] = f"{4 * float(before['TileShadingRangeQ']):.2f}"
    assert tilegains.TileGains(transform, filter_node, Downsample=1) is filter_node
    _record(filter_node)
    assert filter_node.attrib == before


# Gain-first imports: the shade field is measured in the import's gain solve and cached with the gains.

def _raw_tiles(shade_terms, grid: int = GRID) -> dict[int, np.ndarray]:
    rng = np.random.default_rng(21)
    size = PITCH * (grid - 1) + TILE
    tissue = LEVEL * (1.0 + 0.1 * rng.standard_normal((size, size)))
    shade = tile_shading.evaluate(shade_terms, TILE, TILE)
    return {t: np.clip(tissue[y:y + TILE, x:x + TILE] * shade * (0.8 if t % 5 == 1 else 1.0), 0, 65535)
            .astype(np.uint16) for t, (y, x) in _offsets(grid).items()}


def _import_gains(tmp: str, tiles: dict[int, np.ndarray], reads: list[int]) -> shared.ImportTileGains:
    def read(number: int) -> np.ndarray:
        reads.append(number)
        return tiles[number]

    source = os.path.join(tmp, 'section.mrc')
    if not os.path.exists(source):
        open(source, 'wb').close()
    placements = {t: tile_gains.TilePlacement(float(y), float(x), TILE, TILE) for t, (y, x) in _offsets(GRID).items()}
    return shared.SolveImportTileGains(os.path.join(tmp, 'cache', 'Histogram.xml'), [source], placements, read, 'v',
                                       downsample=1)


def test_gain_first_import_measures_the_field_and_caches_it():
    with tempfile.TemporaryDirectory() as tmp:
        reads: list[int] = []
        solved = _import_gains(tmp, _raw_tiles(RAMP), reads)
        assert solved.shading is not None and solved.shading_tiles == GRID * GRID
        assert solved.shading.ratios['top'] < 0.97 and solved.shading.ratios['bottom'] > 1.03
        reads.clear()
        cached = _import_gains(tmp, _raw_tiles(RAMP), reads)
        assert reads == []  # a restart reads no tile
        assert cached.shading == solved.shading
        with open(os.path.join(tmp, 'cache', 'Histogram' + shared.GAINS_CACHE_SUFFIX), encoding='utf-8') as f:
            assert json.load(f)['shading']['tiles'] == GRID * GRID


def test_gain_first_import_records_the_field_on_the_filter():
    with tempfile.TemporaryDirectory() as tmp:
        solved = _import_gains(tmp, _raw_tiles(RAMP), [])
        filter_node = SimpleNamespace(attrib=PARAMS.to_attributes(), FullPath=tmp)
        logger = tilegains.logging.getLogger(__name__)
        assert shared.RecordImportShading(filter_node, solved, logger)
        _record(filter_node)
        assert filter_node.attrib['TileShadingSource'] == f'Import:{solved.checksum}'
        assert filter_node.attrib['TileShadingFlagged'] == 'True'
        assert not shared.RecordImportShading(filter_node, solved, logger)  # the same gains: nothing changes


def test_a_gains_cache_from_before_the_field_records_nothing():
    gains = shared.ImportTileGains({1: 1.0}, 'c', 0.0, 0)
    filter_node = SimpleNamespace(attrib=PARAMS.to_attributes(), FullPath='x')
    assert not shared.RecordImportShading(filter_node, gains, tilegains.logging.getLogger(__name__))
    assert not any(key.startswith('TileShading') for key in vars(filter_node))


# Gain-first filters imported before the field was measured (phase 2 backfill): TileGains measures it once from the
# finest pyramid level at downsample 4 or coarser.

def _gain_first_volume(root: str, levels=(1, 4), grid: int = GRID) -> tuple[SimpleNamespace, SimpleNamespace]:
    transform, filter_node = _volume(root, grid=grid)
    pyramid = filter_node.TilePyramid
    pyramid.Levels = [_Level(Downsample=d, FullPath=os.path.join(root, f'{d:03d}')) for d in levels]
    for level in pyramid.Levels:
        os.makedirs(level.FullPath, exist_ok=True)
    _write_tiles(pyramid, RAMP, grid)
    filter_node.attrib[noise_crush.GAIN_FIRST_ATTRIB] = '1'
    return transform, filter_node


def test_gain_first_filter_without_a_field_is_measured_once():
    with tempfile.TemporaryDirectory() as root:
        transform, filter_node = _gain_first_volume(root)
        assert tilegains.TileGains(transform, filter_node, Downsample=1, CrushedOnly=True,
                                   SkipIfCurrent=True) is filter_node
        _record(filter_node)
        attrib = filter_node.attrib
        assert attrib['TileShadingSource'] == 'Backfill:Stage:4'
        assert attrib['TileShadingFlagged'] == 'True'
        assert attrib['TileShadingTiles'] == str(GRID * GRID)
        truth = tile_shading.evaluate(RAMP, 32, 32)
        assert np.abs(tile_shading.evaluate(tile_shading.parse_coefficients(attrib['TileShading']), 32, 32)
                      - truth).max() < 0.005
        # No gain is stamped on a gain-first filter's tiles.
        assert 'TileGainsChecksum' not in attrib
        level_1 = filter_node.TilePyramid.GetLevel(1).FullPath
        assert tile_gains.read_gain_png(os.path.join(level_1, '000.png')) is None

        before = dict(attrib)
        with mock.patch.object(tilegains, '_counts_reader', side_effect=AssertionError('read a tile')):
            assert tilegains.TileGains(transform, filter_node, Downsample=1) is None
        assert filter_node.attrib == before


def test_gain_first_backfill_uses_the_finest_level_at_4_or_coarser():
    with tempfile.TemporaryDirectory() as root:
        transform, filter_node = _gain_first_volume(root, levels=(1, 2, 8, 16))
        assert tilegains.TileGains(transform, filter_node, Downsample=1) is filter_node
        _record(filter_node)
        assert filter_node.attrib['TileShadingSource'] == 'Backfill:Stage:8'


def test_gain_first_backfill_needs_a_coarse_level_and_enough_tiles():
    with tempfile.TemporaryDirectory() as root:
        transform, filter_node = _gain_first_volume(root, levels=(1, 2))
        assert tilegains.TileGains(transform, filter_node, Downsample=1) is None
        assert not any(key.startswith('TileShading') for key in list(vars(filter_node)) + list(filter_node.attrib))
    with tempfile.TemporaryDirectory() as root:
        transform, filter_node = _gain_first_volume(root, grid=5)
        with mock.patch.object(tilegains, '_counts_reader', side_effect=AssertionError('read a tile')):
            assert tilegains.TileGains(transform, filter_node, Downsample=1) is None


# One section, three paths (TileGains on a crushed filter, the gain-first import solve, the gain-first backfill from a
# level-4 pyramid built under the level rule): the same range in quanta.

def _flat_gain_raw_tiles(shade_terms, grid: int = GRID, seed: int = 31) -> dict[int, np.ndarray]:
    """Raw tiles (counts) cut from one texture, each shaded by ``shade_terms``, all at gain 1, with camera noise."""
    rng = np.random.default_rng(seed)
    size = PITCH * (grid - 1) + TILE
    tissue = LEVEL * (1.0 + 0.1 * rng.standard_normal((size, size)))
    shade = tile_shading.evaluate(shade_terms, TILE, TILE)
    return {t: np.clip(tissue[y:y + TILE, x:x + TILE] * shade + rng.normal(0, PARAMS.sigma, (TILE, TILE)), 0, 65535)
            .astype(np.uint16) for t, (y, x) in _offsets(grid).items()}


def _code_histogram(raw: dict[int, np.ndarray]) -> np.ndarray:
    """The level-1 code histogram of ``raw`` crushed with ``PARAMS`` (a filter's ``CodeHistogram``)."""
    histogram = np.zeros(PARAMS.max_code + 1, dtype=np.int64)
    for tile in raw.values():
        histogram += np.bincount(noise_crush.crush(tile, PARAMS).ravel(), minlength=PARAMS.max_code + 1)
    return histogram


def _pyramid_volume(root: str, raw: dict[int, np.ndarray], levels: tuple[int, ...],
                    histogram: np.ndarray) -> tuple[SimpleNamespace, SimpleNamespace]:
    """A crushed filter of ``raw``: level 1 in the section's codes, coarser levels under the level rule."""
    transform, filter_node = _volume(root)
    pyramid = filter_node.TilePyramid
    pyramid.Levels = [_Level(Downsample=d, FullPath=os.path.join(root, f'{d:03d}')) for d in levels]
    for level in pyramid.Levels:
        os.makedirs(level.FullPath, exist_ok=True)
        d = level.Downsample
        params = noise_crush.level_params(PARAMS, histogram, d)
        for tile, counts in raw.items():
            if d == 1:
                codes = noise_crush.crush(counts, PARAMS)
            else:
                means = counts.astype(np.float64).reshape(TILE // d, d, TILE // d, d).mean(axis=(1, 3))
                codes = noise_crush.quantize_counts(means.astype(np.float32), params)
            noise_crush.save_crushed_png(os.path.join(level.FullPath, f'{tile:03d}.png'), codes, params)
    filter_node.CodeHistogram = histogram
    return transform, filter_node


def test_tilegains_import_and_backfill_give_the_same_range_in_quanta():
    raw = _flat_gain_raw_tiles(RAMP)
    histogram = _code_histogram(raw)
    assert noise_crush.level_params(PARAMS, histogram, 4).step < QUANTUM / 3  # the level rule's step is far finer
    logger = tilegains.logging.getLogger(__name__)
    with tempfile.TemporaryDirectory() as root:
        transform, by_tilegains = _pyramid_volume(root, raw, (1,), histogram)
        assert tilegains.TileGains(transform, by_tilegains, Downsample=1) is by_tilegains
        _record(by_tilegains)
    with tempfile.TemporaryDirectory() as tmp:
        solved = _import_gains(tmp, raw, [])
        by_import: Any = SimpleNamespace(attrib=PARAMS.to_attributes(), FullPath=tmp, CodeHistogram=histogram)
        assert shared.RecordImportShading(by_import, solved, logger)
        _record(by_import)
    with tempfile.TemporaryDirectory() as root:
        transform, by_backfill = _pyramid_volume(root, raw, (1, 4), histogram)
        by_backfill.attrib[noise_crush.GAIN_FIRST_ATTRIB] = '1'
        assert tilegains.TileGains(transform, by_backfill, Downsample=1) is by_backfill
        _record(by_backfill)
        assert by_backfill.attrib['TileShadingSource'] == 'Backfill:Stage:4'

    truth = tile_shading.evaluate(RAMP, 64, 64)
    true_range = float(truth.max() - truth.min()) * LEVEL / QUANTUM  # 8 q
    ranges = {name: float(node.attrib['TileShadingRangeQ'])
              for name, node in (('tilegains', by_tilegains), ('import', by_import), ('backfill', by_backfill))}
    for name, range_q in ranges.items():
        assert range_q == pytest.approx(true_range, rel=0.05), (name, ranges)
    assert max(ranges.values()) - min(ranges.values()) < 0.05 * true_range, ranges
