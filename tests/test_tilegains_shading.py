"""TileGains measures the within-tile shading from the tiles it reads for the gains, and records it on the filter.

Plan: ``.cursor/plans/tile_shading_correction.plan.md``; method James q001335 (clipped mean, degree-2 surface); flag
rule James 2026-12-10 (the correction of a uniform tile at the mean code takes more than one code).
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
from nornir_buildmanager.operations import tile as tile_ops
from nornir_buildmanager.operations import tilegains
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    LevelNode,
    SectionNode,
    TilePyramidNode,
    VolumeManager,
)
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


class _Filter(SimpleNamespace):
    """A filter node whose TileGains* / TileShading* attribute assignments land in ``attrib``, as on an XML node."""

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith(('TileGains', 'TileShading')):
            self.attrib[name] = value
        else:
            super().__setattr__(name, value)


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
    filter_node = _Filter(Name='Raw8', attrib=PARAMS.to_attributes(), FullPath=root, HasTilePyramid=True,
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
    assert not any(key.startswith('TileShading') for key in filter_node.attrib)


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


def test_gain_first_backfill_needs_enough_tiles():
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


# The flag rule (James, 2026-12-10): records carry the mean code and are re-judged from it, without a read.

def test_the_record_carries_the_mean_code_and_the_flag_follows_it(volume):
    transform, filter_node = volume
    tilegains.TileGains(transform, filter_node, Downsample=1)
    _record(filter_node)
    attrib = filter_node.attrib
    mean_code = float(attrib['TileShadingMeanCode'])
    assert mean_code == pytest.approx(LEVEL / QUANTUM, rel=0.02)  # 100 codes of 100 counts
    coefficients = tile_shading.parse_coefficients(attrib['TileShading'])
    assert attrib['TileShadingFlagged'] == str(tile_shading.flagged(coefficients, mean_code))


def _shading(filter_node: SimpleNamespace) -> dict[str, str]:
    """The recorded field (without the marker that the tiles carry it in their chunks)."""
    return {k: v for k, v in filter_node.attrib.items()
            if k.startswith('TileShading') and k != tilegains.SHADE_CHUNK_ATTRIB}


def test_a_record_from_before_the_rule_is_re_measured_once_for_its_mean_code(volume):
    """An old record (no mean code, judged by the 2 q range) gets its mean code and today's flag; no new field."""
    transform, filter_node = volume
    tilegains.TileGains(transform, filter_node, Downsample=1)
    _record(filter_node)
    now = _shading(filter_node)
    del filter_node.attrib['TileShadingMeanCode']
    filter_node.attrib['TileShadingFlagged'] = 'False'
    assert tilegains.TileGains(transform, filter_node, Downsample=1, CrushedOnly=True,
                               SkipIfCurrent=True) is filter_node
    _record(filter_node)
    assert _shading(filter_node) == now
    # Judged under the rule from then on without a read, also when a flag was written by an older rule.
    filter_node.attrib['TileShadingFlagged'] = 'False'
    with mock.patch.object(tilegains, '_counts_reader', side_effect=AssertionError('read a tile')):
        assert tilegains.TileGains(transform, filter_node, Downsample=1, CrushedOnly=True,
                                   SkipIfCurrent=True) is filter_node
        _record(filter_node)
        assert _shading(filter_node) == now
        assert tilegains.TileGains(transform, filter_node, Downsample=1, CrushedOnly=True, SkipIfCurrent=True) is None


def test_the_applied_checksum_ignores_the_flag(volume):
    """James, 2026-12-14: every field is applied, so a re-judged flag rebuilds no reader."""
    transform, filter_node = volume
    tilegains.TileGains(transform, filter_node, Downsample=1)
    _record(filter_node)
    attrib = dict(filter_node.attrib)
    assert tile_shading.applied_checksum(attrib) == attrib['TileShadingChecksum']
    assert tile_shading.applied_checksum(dict(attrib, TileShadingFlagged='False')) == attrib['TileShadingChecksum']


def test_a_field_from_an_older_method_is_re_measured_once(volume):
    """A record whose checksum is not today's (FIELD_VERSION 1 let edge tiles shape it) is refitted, then kept."""
    transform, filter_node = volume
    tilegains.TileGains(transform, filter_node, Downsample=1)
    _record(filter_node)
    now = _shading(filter_node)
    filter_node.attrib['TileShadingChecksum'] = 'an older method'
    with mock.patch.object(tilegains, '_counts_reader', wraps=tilegains._counts_reader) as reader:
        assert tilegains.TileGains(transform, filter_node, Downsample=1, CrushedOnly=True,
                                   SkipIfCurrent=True) is filter_node
        assert reader.called
    _record(filter_node)
    assert _shading(filter_node) == now
    with mock.patch.object(tilegains, '_counts_reader', side_effect=AssertionError('read a tile')):
        assert tilegains.TileGains(transform, filter_node, Downsample=1, CrushedOnly=True, SkipIfCurrent=True) is None


def test_gain_first_record_without_a_mean_code_keeps_its_field():
    """A gain-first record from the import: the backfill reads level 4 once for the mean code, nothing else changes."""
    with tempfile.TemporaryDirectory() as root:
        transform, filter_node = _gain_first_volume(root)
        tilegains.TileGains(transform, filter_node, Downsample=1)
        _record(filter_node)
        imported = dict(_shading(filter_node), TileShadingSource='Import:abc', TileShadingFlagged='False')
        # The import measured the raw tiles: its coefficients differ from level 4's in the last digits.
        coefficients = list(tile_shading.parse_coefficients(imported['TileShading']))
        coefficients[2] += 0.001
        imported['TileShading'] = tile_shading.format_coefficients(coefficients)
        imported['TileShadingChecksum'] = tile_shading.coefficients_checksum(imported['TileShading'], GRID * GRID)
        mean_code = imported.pop('TileShadingMeanCode')
        filter_node.attrib.update(imported)
        assert tilegains.TileGains(transform, filter_node, Downsample=1) is filter_node
        _record(filter_node)
        assert _shading(filter_node) == dict(imported, TileShadingMeanCode=mean_code, TileShadingFlagged='True')
        with mock.patch.object(tilegains, '_counts_reader', side_effect=AssertionError('read a tile')):
            assert tilegains.TileGains(transform, filter_node, Downsample=1) is None


def test_gain_first_record_from_an_older_method_is_replaced_by_the_new_field():
    """RC2-v2 0011 (1.7.64): a gain-first record with a version-1 checksum and a wrong field gets today's field."""
    with tempfile.TemporaryDirectory() as root:
        transform, filter_node = _gain_first_volume(root)
        tilegains.TileGains(transform, filter_node, Downsample=1)
        _record(filter_node)
        now = _shading(filter_node)
        stale = dict(now, TileShadingSource='Import:abc', TileShadingChecksum='version 1')
        coefficients = list(tile_shading.parse_coefficients(stale['TileShading']))
        coefficients[1] += 0.06  # the edge-tile ramp version 1 recorded
        stale['TileShading'] = tile_shading.format_coefficients(coefficients)
        stale.pop('TileShadingMeanCode')
        filter_node.attrib.update(stale)
        assert tilegains.TileGains(transform, filter_node, Downsample=1) is filter_node
        _record(filter_node)
        attrib = filter_node.attrib
        assert tile_shading.max_difference(tile_shading.parse_coefficients(attrib['TileShading']),
                                           tile_shading.parse_coefficients(now['TileShading'])) < 0.01
        assert attrib['TileShadingChecksum'] == tile_shading.coefficients_checksum(
            attrib['TileShading'], int(attrib['TileShadingTiles']))
        assert 'TileShadingMeanCode' in attrib
        with mock.patch.object(tilegains, '_counts_reader', side_effect=AssertionError('read a tile')):
            assert tilegains.TileGains(transform, filter_node, Downsample=1) is None


# A requested pyramid level that is missing is generated from a finer one (James: "When a requested pyramid level is
# missing in nornir the standard practice is to generate it if a higher resolution level exists").

def _real_volume(root: str, gain_first: bool) -> tuple[SimpleNamespace, Any]:
    """A volume with one crushed filter whose pyramid has only level 1 (RC2-v2's gain-first filters)."""
    raw = _flat_gain_raw_tiles(RAMP)
    volume = VolumeManager.Load(root, Create=True)
    assert volume is not None
    (_, block) = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    (_, section) = block.UpdateOrAddChildByAttrib(SectionNode.Create(600), 'Number')
    (_, channel) = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    (_, filter_node) = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Quantized'), 'Name')
    shared.SetFilterCrushAttributes(filter_node, PARAMS)
    shared.SetFilterCodeHistogram(filter_node, _code_histogram(raw), (0.001, 0.999))
    if gain_first:
        filter_node.attrib[noise_crush.GAIN_FIRST_ATTRIB] = '1'
    filter_node.append(TilePyramidNode.Create(NumberOfTiles=len(raw)))
    pyramid = filter_node.TilePyramid
    assert pyramid is not None
    pyramid.UpdateOrAddChildByAttrib(LevelNode.Create(1), 'Downsample')
    level_dir = os.path.join(pyramid.FullPath, '001')
    os.makedirs(level_dir, exist_ok=True)
    for tile, counts in raw.items():
        noise_crush.save_crushed_png(os.path.join(level_dir, f'{tile:03d}.png'), noise_crush.crush(counts, PARAMS),
                                     PARAMS)
    VolumeManager.Save(volume)
    mosaic = nornir_imageregistration.Mosaic({f'{tile:03d}.png': RigidNoRotation(np.array(offset, dtype=float))
                                              for tile, offset in _offsets(GRID).items()})
    mosaic_path = os.path.join(root, 'Stage.mosaic')
    mosaic.SaveToMosaicFile(mosaic_path)
    return SimpleNamespace(Name='Stage', attrib={'Checksum': 'abc'}, FullPath=mosaic_path), filter_node


def _level_tiles(filter_node, downsample: int) -> int:
    folder = os.path.join(filter_node.TilePyramid.FullPath, f'{downsample:03d}')
    return len([n for n in os.listdir(folder) if n.endswith('.png')]) if os.path.isdir(folder) else 0


def test_gain_first_backfill_builds_level_4_from_level_1():
    with tempfile.TemporaryDirectory() as root:
        transform, filter_node = _real_volume(root, gain_first=True)
        assert filter_node.TilePyramid.GetLevel(4) is None
        assert tilegains.TileGains(transform, filter_node, Downsample=1, CrushedOnly=True,
                                   SkipIfCurrent=True) is filter_node
        assert filter_node.TilePyramid.GetLevel(4) is not None
        assert _level_tiles(filter_node, 4) == GRID * GRID
        assert filter_node.attrib['TileShadingSource'] == 'Backfill:Stage:4'
        assert filter_node.attrib['TileShadingFlagged'] == 'True'


def test_gain_first_backfill_registers_a_level_left_without_its_node():
    """An interrupted BuildTilePyramids: level-4 tiles on disk, no Level node. The level is registered, then read."""
    with tempfile.TemporaryDirectory() as root:
        transform, filter_node = _real_volume(root, gain_first=True)
        pyramid = filter_node.TilePyramid
        tile_ops.BuildTilePyramids(PyramidNode=pyramid, Levels=[1, 4])
        pyramid.remove(pyramid.GetLevel(4))
        assert pyramid.GetLevel(4) is None and _level_tiles(filter_node, 4) == GRID * GRID
        assert tilegains.TileGains(transform, filter_node, Downsample=1) is filter_node
        assert pyramid.GetLevel(4) is not None
        assert filter_node.attrib['TileShadingSource'] == 'Backfill:Stage:4'


def test_tilegains_builds_a_missing_requested_level():
    with tempfile.TemporaryDirectory() as root:
        transform, filter_node = _real_volume(root, gain_first=False)
        assert tilegains.TileGains(transform, filter_node, Downsample=4) is filter_node
        assert filter_node.TilePyramid.GetLevel(4) is not None
        assert _level_tiles(filter_node, 4) == GRID * GRID
        assert 'TileGainsChecksum' in filter_node.attrib
        assert filter_node.attrib['TileShadingTiles'] == str(GRID * GRID)


def test_tilegains_writes_the_field_into_every_tile_with_its_gain(volume):
    """One rewrite per tile carries the gain and the nornir_shade chunk (James, q001411); a rerun writes nothing."""
    transform, filter_node = volume
    assert tilegains.TileGains(transform, filter_node, Downsample=1) is filter_node
    text = tile_shading.shade_chunk_text_from_attributes(filter_node.attrib)
    assert text is not None and tile_shading.ShadeChunk.from_text(text).flagged
    for level in filter_node.TilePyramid.Levels:
        for name in sorted(os.listdir(level.FullPath)):
            path = os.path.join(level.FullPath, name)
            with tilegains.Image.open(path) as im:
                assert getattr(im, 'text', {})[tile_shading.SHADE_PNG_TEXT_KEY] == text, path
            assert tile_gains.read_gain_png(path) is not None
    assert filter_node.attrib[tilegains.SHADE_CHUNK_ATTRIB] == tile_shading.shade_chunk_checksum(text)
    with mock.patch.object(tile_gains, 'stamp_gain_png', side_effect=AssertionError('separate gain write')):
        assert tilegains.TileGains(transform, filter_node, Downsample=1) is None


def test_tile_read_retries_transient_share_errors(tmp_path):
    """storage2 answers EAGAIN under load (RC2 0088, 2026-12-11); the read retries instead of failing the batch."""
    from PIL import Image

    Image.fromarray(np.full((4, 4), 50, dtype=np.uint8)).save(tmp_path / '001.png')
    real_open = Image.open
    calls = {'n': 0}

    def flaky_open(path, *args, **kwargs):
        calls['n'] += 1
        if calls['n'] == 1:
            raise BlockingIOError(11, 'Resource temporarily unavailable', str(path))
        return real_open(path, *args, **kwargs)

    read = tilegains._counts_reader(str(tmp_path), {1: '001.png'}, None, (0.0, 255.0))
    with mock.patch.object(tilegains.Image, 'open', side_effect=flaky_open):
        counts = read(1)
    assert calls['n'] == 2
    assert counts.shape == (4, 4) and float(counts[0, 0]) == 50.0
