"""Tests for noise-crushed import plumbing: crush mode decisions, noise cache, tile dispatch, MRC export, args."""

from __future__ import annotations

import errno
import os
import tempfile
import time
import types
import unittest
from typing import Any, cast
from unittest import mock

import nornir_pools
import numpy as np
from nornir_buildmanager.build import BuildParserRoot
from nornir_buildmanager.importers import shared
from nornir_buildmanager.importers.mrc import MRCImport
from nornir_buildmanager.operations.pruneobj import PruneObj
from nornir_buildmanager.volumemanager import FilterNode
from nornir_imageregistration import noise_crush, tile_shading
from nornir_imageregistration.noise_crush import CrushParams
from nornir_shared.histogram import Histogram
from PIL import Image

PARAMS = CrushParams(k=2.5, step=100, sigma=40.0, offset=0, bits=8, source_dtype='uint16')


class _FakeFilter:
    def __init__(self, attrib: dict[str, str], locked: bool = False):
        self.attrib = attrib
        self.Locked = locked
        self.FullPath = '/vol/TEM/0001/TEM/Raw8'
        self.cleaned_reason: str | None = None

    def Clean(self, reason: str | None = None) -> None:
        self.cleaned_reason = reason


class _FakeChannel:
    def __init__(self, filter_node: _FakeFilter | None):
        self._filter = filter_node

    def GetFilter(self, name: str) -> _FakeFilter | None:
        return self._filter


def _channel(filter_node: _FakeFilter | None) -> Any:
    return cast(Any, _FakeChannel(filter_node))


class TestResolveCrushMode(unittest.TestCase):

    def setUp(self) -> None:
        self.logger = mock.Mock()

    def test_new_filter_uses_requested(self) -> None:
        self.assertEqual(shared.ResolveCrushMode(_channel(None), 'Raw8', PARAMS, self.logger), (PARAMS, False))
        self.assertEqual(shared.ResolveCrushMode(_channel(None), 'Raw8', None, self.logger), (None, False))

    def test_existing_uncrushed_filter_is_kept(self) -> None:
        legacy = _FakeFilter({'MinIntensityCutoff': '100'})
        self.assertEqual(shared.ResolveCrushMode(_channel(legacy), 'Raw8', PARAMS, self.logger), (None, False))
        self.assertIsNone(legacy.cleaned_reason)

    def test_matching_crushed_filter_is_reused(self) -> None:
        existing = _FakeFilter(PARAMS.to_attributes())
        requested = CrushParams(k=2.5, step=100, sigma=40.001, offset=0, bits=8, source_dtype='uint16')
        (params, removed) = shared.ResolveCrushMode(_channel(existing), 'Raw8', requested, self.logger)
        self.assertEqual((params, removed), (PARAMS, False))
        self.assertIsNone(existing.cleaned_reason)

    def test_changed_step_cleans_filter(self) -> None:
        existing = _FakeFilter(PARAMS.to_attributes())
        requested = CrushParams(k=3.0, step=120, sigma=40.0, offset=0, bits=8, source_dtype='uint16')
        self.assertEqual(shared.ResolveCrushMode(_channel(existing), 'Raw8', requested, self.logger),
                         (requested, True))
        self.assertIn('100 -> 120', existing.cleaned_reason or '')

    def test_no_crush_cleans_crushed_filter(self) -> None:
        existing = _FakeFilter(PARAMS.to_attributes())
        self.assertEqual(shared.ResolveCrushMode(_channel(existing), 'Raw8', None, self.logger), (None, True))
        self.assertIn('turned off', existing.cleaned_reason or '')

    def test_locked_crushed_filter_keeps_its_params(self) -> None:
        existing = _FakeFilter(PARAMS.to_attributes(), locked=True)
        self.assertEqual(shared.ResolveCrushMode(_channel(existing), 'Raw8', None, self.logger), (PARAMS, False))
        requested = CrushParams(k=3.0, step=120, sigma=40.0, offset=0, bits=8, source_dtype='uint16')
        self.assertEqual(shared.ResolveCrushMode(_channel(existing), 'Raw8', requested, self.logger),
                         (PARAMS, False))
        self.assertIsNone(existing.cleaned_reason)


class TestCrushHelpers(unittest.TestCase):

    def test_counts_to_codes(self) -> None:
        params = CrushParams(k=2.5, step=50, sigma=20.0, offset=-100, bits=8, source_dtype='int16')
        self.assertAlmostEqual(shared.CountsToCrushCodes(400, params), 10.0)

    def test_crushed_filter_name_is_quantized(self) -> None:
        self.assertEqual(shared.CRUSHED_FILTER_NAME, 'Quantized')

    def test_section_params_use_histogram_top_bin(self) -> None:
        noise = shared.SectionNoise(sigma=4.0, sample_min=0, sample_max=500, source_dtype='uint16')
        self.assertEqual(shared.SectionCrushParams(noise, None, k=2.5).bits, 8)
        histogram = Histogram.Init(0, 4000, 40)
        histogram.Bins[35] = 1
        self.assertGreater(shared.SectionCrushParams(noise, histogram, k=2.5).bits, 8)

    def test_set_filter_attributes_round_trip(self) -> None:
        node = FilterNode.Create('Raw8')
        node.AttributesChanged = False
        shared.SetFilterCrushAttributes(node, PARAMS)
        self.assertEqual(CrushParams.from_attributes(node.attrib), PARAMS)
        self.assertTrue(node.AttributesChanged)  # so the pipeline saves the filter

    def test_a_prune_map_scored_the_old_way_is_recomputed(self) -> None:
        old = _FakeFilter({'Overlap': '0.1', 'CrushScoreScale': '5.795'})
        self.assertIsNone(PruneObj.RemoveOnScoreUnitsMismatch(old, 'NoiseSteps'))
        self.assertIn('NoiseSteps', old.cleaned_reason or '')
        current = _FakeFilter({'Overlap': '0.1', 'ScoreUnits': 'NoiseSteps'})
        self.assertIs(PruneObj.RemoveOnScoreUnitsMismatch(current, 'NoiseSteps'), current)
        legacy = _FakeFilter({'Overlap': '0.1'})
        self.assertIs(PruneObj.RemoveOnScoreUnitsMismatch(legacy, None), legacy)
        self.assertIsNone(legacy.cleaned_reason)

    def test_prune_score_units(self) -> None:
        crushed = FilterNode.Create('Quantized', **PARAMS.to_attributes())
        crushed.SetContrastValues(5.0, 56.0, None)
        self.assertEqual(PruneObj.CrushedScoreUnits(crushed), 'Level1NoiseSteps')
        legacy = FilterNode.Create('Raw8')
        legacy.SetContrastValues(5.0, 56.0, None)
        self.assertIsNone(PruneObj.CrushedScoreUnits(legacy))


class TestGetSectionNoise(unittest.TestCase):

    def _tiles(self, tmp: str, count: int = 3) -> list[str]:
        rng = np.random.default_rng(0)
        paths = []
        for i in range(count):
            path = os.path.join(tmp, f'{i:03d}.tif')
            Image.fromarray(rng.normal(5000, 40, (256, 256)).astype(np.uint16)).save(path)
            paths.append(path)
        return paths

    def test_estimate_is_cached_and_invalidated_by_newer_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tiles = self._tiles(tmp)
            hist_path = os.path.join(tmp, 'cache', 'Histogram.xml')
            loads: list[int] = []

            def load(i: int):
                loads.append(i)
                return noise_crush.load_raw_tile(tiles[i])

            first = shared.GetSectionNoise(hist_path, tiles, len(tiles), load)
            self.assertAlmostEqual(first.sigma, 40.0, delta=3.0)
            self.assertEqual(first.source_dtype, 'uint16')
            self.assertEqual(len(loads), 3)

            self.assertEqual(shared.GetSectionNoise(hist_path, tiles, len(tiles), load), first)
            self.assertEqual(len(loads), 3)

            future = time.time() + 60
            os.utime(tiles[1], (future, future))
            shared.GetSectionNoise(hist_path, tiles, len(tiles), load)
            self.assertEqual(len(loads), 6)

    @staticmethod
    def _overexposed(tmp: str, name: str) -> str:
        """A tile clipped at the camera maximum: every 2x2 block is flat, so its noise estimate is 0."""
        path = os.path.join(tmp, name)
        values = np.minimum(np.random.default_rng(1).normal(60000, 40, (256, 256)), 59900)
        Image.fromarray(values.astype(np.uint16)).save(path)
        return path

    def test_overexposed_section_crushes_losslessly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tiles = [self._overexposed(tmp, f'{i:03d}.tif') for i in range(3)]
            hist_path = os.path.join(tmp, 'cache', 'Histogram.xml')
            noise = shared.GetSectionNoise(hist_path, tiles, len(tiles),
                                           lambda i: noise_crush.load_raw_tile(tiles[i]))
            self.assertEqual(noise.sigma, 0.0)
            params = shared.SectionCrushParams(noise, None, k=2.5)
            self.assertEqual(params.step, 1)
            tile = noise_crush.load_raw_tile(tiles[0])
            np.testing.assert_array_equal(noise_crush.uncrush(noise_crush.crush(tile, params), params, np.float64),
                                          tile + 0.5)
            self.assertEqual(shared.GetSectionNoise(hist_path, tiles, len(tiles), lambda i: 1 / 0), noise)

    def test_clipped_pixels_do_not_widen_a_gain_first_section(self) -> None:
        """A clipped pixel is quantized undivided, so a dim tile's clip must not raise the section maximum."""
        with tempfile.TemporaryDirectory() as tmp:
            tiles = self._tiles(tmp, 2)
            clipped = os.path.join(tmp, 'clipped.tif')
            image = noise_crush.load_raw_tile(tiles[0]).copy()
            image[:8, :8] = 65535
            Image.fromarray(image).save(clipped)
            tiles.append(clipped)
            noise = shared.GetSectionNoise(os.path.join(tmp, 'cache', 'Histogram.xml'), tiles, len(tiles),
                                           lambda i: noise_crush.load_raw_tile(tiles[i]),
                                           tile_gains_applied={2: 0.25}, gains_checksum='g')
            self.assertEqual(noise.sample_max, 65535.0)

    def test_overexposed_tiles_do_not_set_the_section_noise(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tiles = self._tiles(tmp, 1) + [self._overexposed(tmp, f'{i:03d}x.tif') for i in range(2)]
            noise = shared.GetSectionNoise(os.path.join(tmp, 'cache', 'Histogram.xml'), tiles, len(tiles),
                                           lambda i: noise_crush.load_raw_tile(tiles[i]))
            self.assertAlmostEqual(noise.sigma, 40.0, delta=3.0)

    def test_unwritable_cache_still_returns_estimate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tiles = self._tiles(tmp, 1)
            hist_path = os.path.join(tmp, 'ro', 'Histogram.xml')
            with mock.patch.object(shared.os, 'makedirs', side_effect=OSError(30, 'Read-only file system')):
                noise = shared.GetSectionNoise(hist_path, tiles, 1, lambda i: noise_crush.load_raw_tile(tiles[i]))
            self.assertGreater(noise.sigma, 0)
            self.assertFalse(os.path.exists(os.path.dirname(hist_path)))


class _FakeTask:
    def __init__(self, pool: _FakePool, fn, args, kwargs):
        self._pool = pool
        self._fn = fn
        self._args = args
        self._kwargs = kwargs

    def wait(self):
        self._pool.outstanding -= 1
        return self._fn(*self._args, **self._kwargs)

    wait_return = wait


class _FakePool:
    def __init__(self):
        self.outstanding = 0
        self.max_outstanding = 0

    def add_task(self, name, fn, *args, **kwargs):
        self.outstanding += 1
        self.max_outstanding = max(self.max_outstanding, self.outstanding)
        return _FakeTask(self, fn, args, kwargs)

    def wait_completion(self):
        pass

    def shutdown(self):
        pass


class TestCrushTiles(unittest.TestCase):

    def tearDown(self) -> None:
        nornir_pools.ClosePools()

    def _sources(self, tmp: str, count: int) -> dict[str, str]:
        rng = np.random.default_rng(1)
        mapping = {}
        for i in range(count):
            source = os.path.join(tmp, f'{i:03d}.tif')
            Image.fromarray(rng.integers(0, 20000, (32, 24), dtype=np.uint16)).save(source)
            mapping[source] = os.path.join(tmp, 'out', f'{i:03d}.png')
        return mapping

    def test_writes_flipped_codes_with_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mapping = self._sources(tmp, 3)
            shared.CrushTiles(mapping, PARAMS, flip=True)
            for (source, target) in mapping.items():
                expected = noise_crush.crush(np.flip(noise_crush.load_raw_tile(source), 0), PARAMS)
                np.testing.assert_array_equal(noise_crush.load_raw_tile(target), expected)
                self.assertEqual(noise_crush.read_crush_params(target), PARAMS)

    def test_each_tile_carries_the_shade_chunk_it_is_given(self) -> None:
        """A gain-first import writes the filter's recorded shade field into each tile as it writes it."""
        text = tile_shading.ShadeChunk(coefficients=(1.0, 0.0, 0.02, 0.0, 0.0, 0.0), flagged=True,
                                       checksum='abc').to_text()
        with tempfile.TemporaryDirectory() as tmp:
            mapping = self._sources(tmp, 2)
            shared.CrushTiles(mapping, PARAMS, flip=False, shade_text=text)
            for (source, target) in mapping.items():
                np.testing.assert_array_equal(noise_crush.load_raw_tile(target),
                                              noise_crush.crush(noise_crush.load_raw_tile(source), PARAMS))
                with Image.open(target) as im:
                    self.assertEqual(getattr(im, 'text', {})[tile_shading.SHADE_PNG_TEXT_KEY], text)

    def test_in_flight_tasks_are_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mapping = self._sources(tmp, 40)
            pool = _FakePool()
            with mock.patch.object(shared.nornir_pools, 'GetMultithreadingPool', return_value=pool), \
                    mock.patch.object(shared.os, 'cpu_count', return_value=4):
                shared.CrushTiles(mapping, PARAMS, flip=False)
            self.assertEqual(pool.outstanding, 0)
            self.assertLessEqual(pool.max_outstanding, 8)
            self.assertTrue(all(os.path.exists(t) for t in mapping.values()))


def _failing_save(failures: int, errno_value: int) -> tuple[mock.Mock, list[int]]:
    """A ``save_crushed_png`` stand-in that writes a partial file and raises *errno_value* *failures* times."""
    real_save = noise_crush.save_crushed_png
    calls: list[int] = []

    def save(path: str, *args: Any, **kwargs: Any) -> None:
        calls.append(1)
        if len(calls) <= failures:
            with open(path, 'wb') as f:
                f.write(b'partial')
            raise OSError(errno_value, os.strerror(errno_value), path)
        real_save(path, *args, **kwargs)

    return mock.Mock(side_effect=save), calls


class TestCrushTileWriteRetry(unittest.TestCase):
    """CrushTileToFileWithRetry: transient share errors on the tile write are retried, whole; others are not."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.source = os.path.join(self._tmp.name, '000.tif')
        rng = np.random.default_rng(3)
        Image.fromarray(rng.integers(0, 20000, (32, 24), dtype=np.uint16)).save(self.source)
        self.expected = os.path.join(self._tmp.name, 'expected.png')
        noise_crush.crush_tile_to_file(self.source, self.expected, PARAMS, True)
        self.target = os.path.join(self._tmp.name, 'out', '000.png')
        patcher = mock.patch.object(shared, 'CRUSH_WRITE_RETRY_DELAYS_S', (0.0, 0.0))
        patcher.start()
        self.addCleanup(patcher.stop)

    def _read(self, path: str) -> bytes:
        with open(path, 'rb') as f:
            return f.read()

    def test_one_efault_is_retried_and_the_tile_is_identical(self) -> None:
        save, calls = _failing_save(1, errno.EFAULT)
        with mock.patch.object(noise_crush, 'save_crushed_png', save), \
                self.assertLogs('nornir_buildmanager.importers.shared.CrushTiles', 'WARNING') as logs:
            stats = shared.CrushTileToFileWithRetry(self.source, self.target, PARAMS, True)
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(logs.records), 1)
        self.assertIn(self.target, logs.output[0])
        self.assertIn('EFAULT', logs.output[0])
        self.assertEqual(self._read(self.target), self._read(self.expected))
        self.assertEqual(int(stats.code_histogram.sum()), 32 * 24)

    def _assert_retried_once(self, errno_value: int, error_type: type[OSError], name: str) -> None:
        save, calls = _failing_save(1, errno_value)
        with mock.patch.object(noise_crush, 'save_crushed_png', save), \
                self.assertLogs('nornir_buildmanager.importers.shared.CrushTiles', 'WARNING') as logs:
            shared.CrushTileToFileWithRetry(self.source, self.target, PARAMS, True)
        self.assertEqual(len(calls), 2)
        self.assertIn(name, logs.output[0])
        self.assertEqual(self._read(self.target), self._read(self.expected))
        # The injected OSError(errno_value) is this class, as Pillow raised it on storage2.
        self.assertIsInstance(OSError(errno_value, os.strerror(errno_value)), error_type)

    def test_connection_aborted_is_retried(self) -> None:
        """RC2-v2 sections 1307 and 1394 (2026-12-08): the CIFS session dropped mid-write, errno 103."""
        self._assert_retried_once(errno.ECONNABORTED, ConnectionAbortedError, 'ECONNABORTED')

    def test_connection_reset_is_retried(self) -> None:
        self._assert_retried_once(errno.ECONNRESET, ConnectionResetError, 'ECONNRESET')

    def test_persistent_efault_raises_after_the_last_attempt(self) -> None:
        save, calls = _failing_save(10, errno.EFAULT)
        with mock.patch.object(noise_crush, 'save_crushed_png', save), \
                self.assertLogs('nornir_buildmanager.importers.shared.CrushTiles', 'WARNING') as logs, \
                self.assertRaises(OSError) as raised:
            shared.CrushTileToFileWithRetry(self.source, self.target, PARAMS, True)
        self.assertEqual(raised.exception.errno, errno.EFAULT)
        self.assertEqual(len(calls), len(shared.CRUSH_WRITE_RETRY_DELAYS_S) + 1)
        self.assertEqual(len(logs.records), len(shared.CRUSH_WRITE_RETRY_DELAYS_S))

    def test_non_transient_errno_raises_at_once(self) -> None:
        save, calls = _failing_save(10, errno.ENOSPC)
        with mock.patch.object(noise_crush, 'save_crushed_png', save), \
                self.assertNoLogs('nornir_buildmanager.importers.shared.CrushTiles', 'WARNING'), \
                self.assertRaises(OSError) as raised:
            shared.CrushTileToFileWithRetry(self.source, self.target, PARAMS, True)
        self.assertEqual(raised.exception.errno, errno.ENOSPC)
        self.assertEqual(len(calls), 1)


class TestMRCExportCrushed(unittest.TestCase):

    def test_export_image_writes_crushed_signed_tile(self) -> None:
        rng = np.random.default_rng(2)
        tile = rng.integers(-300, 12000, (40, 30)).astype(np.int16)
        params = noise_crush.make_crush_params(30.0, 12000, np.int16, section_min=-300)
        fake_mrc = cast(Any, types.SimpleNamespace(get_tile_as_numpy_memmap=lambda i: tile))
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(MRCImport.ExportImage(fake_mrc, tmp, '.png', 0, None, True, params))
            written = [f for f in os.listdir(tmp) if f.endswith('.png')]
            self.assertEqual(len(written), 1)
            path = os.path.join(tmp, written[0])
            np.testing.assert_array_equal(noise_crush.load_raw_tile(path), noise_crush.crush(np.flipud(tile), params))
            self.assertEqual(noise_crush.read_crush_params(path), params)


class TestImportArguments(unittest.TestCase):

    def test_crush_is_default_and_opt_out(self) -> None:
        parser = BuildParserRoot()
        for pipeline in ('ImportIDoc', 'ImportMRC'):
            default = parser.parse_args([pipeline, '/vol', '/raw'])
            self.assertFalse(default.NoCrush)
            self.assertEqual(default.CrushK, 2.5)
            opted_out = parser.parse_args([pipeline, '/vol', '/raw', '-NoCrush', '-CrushK', '3'])
            self.assertTrue(opted_out.NoCrush)
            self.assertEqual(opted_out.CrushK, 3.0)


if __name__ == '__main__':
    unittest.main()
