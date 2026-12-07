"""Import caches belong to one capture: another capture at the same path, even with older files, recomputes them.

Docs RC (1.7.37): with NORNIR_IMPORT_CACHE_PATH set, capture B imported from capture A's path reused A's noise and
gains (sigma 79.7, step 199 instead of 70.8, 177) and every stored tile differed from a clean import.
"""
from __future__ import annotations

import json
import os
import pickle
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
from nornir_imageregistration import noise_crush, tile_gains
from nornir_shared.histogram import Histogram
from PIL import Image

from nornir_buildmanager.importers import cache_key, serialem_utils, shared

_PAST = time.time() - 365 * 24 * 3600  # copied captures keep their capture-day times, older than any cache


def _write_capture(folder: str, seed: int, sigma: float, idoc_text: str, count: int = 2) -> list[str]:
    """Tiles named 000.tif... and 1.idoc in *folder*, all dated a year ago; returns tiles then the idoc."""
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(seed)
    paths = []
    for i in range(count):
        path = os.path.join(folder, f'{i:03d}.tif')
        Image.fromarray(rng.normal(5000, sigma, (128, 128)).astype(np.uint16)).save(path)
        paths.append(path)
    idoc = os.path.join(folder, '1.idoc')
    with open(idoc, 'w', encoding='utf-8') as f:
        f.write(idoc_text)
    paths.append(idoc)
    for path in paths:
        os.utime(path, (_PAST, _PAST))
    cache_key._digest_memo.clear()  # another capture is imported by another run: the memo lives in one process
    return paths


def _placements(count: int) -> dict[int, tile_gains.TilePlacement]:
    return {n: tile_gains.TilePlacement(0.0, float(n * 96), 128, 128) for n in range(count)}


class TestNoiseCacheKey(unittest.TestCase):

    def test_another_capture_at_the_same_path_is_estimated_again(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            capture = os.path.join(tmp, 'capture', '0691')
            hist = os.path.join(tmp, 'cache', '0691', 'Histogram.xml')
            loads: list[int] = []

            def estimate(inputs: list[str]) -> shared.SectionNoise:
                def load(i: int):
                    loads.append(i)
                    return noise_crush.load_raw_tile(inputs[i])
                return shared.GetSectionNoise(hist, inputs, len(inputs) - 1, load)

            inputs = _write_capture(capture, seed=1, sigma=40.0, idoc_text='PieceCoordinates = 0 0 0\n')
            first = estimate(inputs)
            self.assertEqual(estimate(inputs), first)  # the same capture hits
            self.assertEqual(len(loads), 2)

            inputs = _write_capture(capture, seed=2, sigma=80.0, idoc_text='PieceCoordinates = 9 9 9\n')
            second = estimate(inputs)
            self.assertEqual(len(loads), 4)
            self.assertAlmostEqual(second.sigma, 80.0, delta=6.0)

    def test_a_cache_from_before_the_key_is_not_used(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            inputs = _write_capture(os.path.join(tmp, 'capture'), seed=1, sigma=40.0, idoc_text='a\n')
            hist = os.path.join(tmp, 'cache', 'Histogram.xml')
            shared.GetSectionNoise(hist, inputs, 2, lambda i: noise_crush.load_raw_tile(inputs[i]))
            noise_path = os.path.join(tmp, 'cache', 'Histogram.noise.json')
            with open(noise_path, encoding='utf-8') as f:
                meta = json.load(f)
            del meta['key']
            meta['sigma'] = 999.0
            with open(noise_path, 'w', encoding='utf-8') as f:
                json.dump(meta, f)
            noise = shared.GetSectionNoise(hist, inputs, 2, lambda i: noise_crush.load_raw_tile(inputs[i]))
            self.assertAlmostEqual(noise.sigma, 40.0, delta=3.0)


class TestGainsCacheKey(unittest.TestCase):

    def test_a_changed_idoc_of_the_same_size_solves_again(self) -> None:
        """Tiles of identical size (uncompressed) and an idoc edited in place: only the idoc's contents differ."""
        with tempfile.TemporaryDirectory() as tmp:
            capture = os.path.join(tmp, 'capture')
            inputs = _write_capture(capture, seed=3, sigma=20.0, idoc_text='StagePosition = 1 2\n')
            hist = os.path.join(tmp, 'cache', 'Histogram.xml')
            reads: list[int] = []

            def solve() -> shared.ImportTileGains:
                def read(n: int):
                    reads.append(n)
                    return noise_crush.load_raw_tile(inputs[n])
                return shared.SolveImportTileGains(hist, inputs, _placements(2), read, 'v', downsample=1)

            solve()
            solve()
            self.assertEqual(len(reads), 2)
            _write_capture(capture, seed=3, sigma=20.0, idoc_text='StagePosition = 3 4\n')
            solve()
            self.assertEqual(len(reads), 4)


class TestHistogramCacheKey(unittest.TestCase):

    def test_an_mrc_with_another_header_is_histogrammed_again(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mrc = os.path.join(tmp, 'capture', '0001.mrc')
            os.makedirs(os.path.dirname(mrc))
            calls: list[int] = []

            def calc() -> Histogram:
                calls.append(1)
                histogram = Histogram.Init(0, 255, 256)
                histogram.Bins[10] = 5
                return histogram

            def write_mrc(stage: bytes) -> None:
                header = bytearray(1024)
                header[92:96] = (16).to_bytes(4, 'little')  # nsymbt: a 16-byte extended header
                with open(mrc, 'wb') as f:
                    f.write(bytes(header) + stage.ljust(16, b'\0') + bytes(64))
                os.utime(mrc, (_PAST, _PAST))
                cache_key._digest_memo.clear()  # another capture: another import run

            xml_path = os.path.join(tmp, 'cache', 'Histogram-1.xml')
            write_mrc(b'stage 1')
            shared.ensure_histogram_cache(xml_path, calc, [mrc])
            shared.ensure_histogram_cache(xml_path, calc, [mrc])
            self.assertEqual(len(calls), 1)
            write_mrc(b'stage 2')
            shared.ensure_histogram_cache(xml_path, calc, [mrc])
            self.assertEqual(len(calls), 2)


class TestPickleKey(unittest.TestCase):

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.idoc = os.path.join(self._tmp.name, '0691', '1.idoc')
        os.makedirs(os.path.dirname(self.idoc))

    def _write_idoc(self, text: str) -> None:
        with open(self.idoc, 'w', encoding='utf-8') as f:
            f.write(text)
        os.utime(self.idoc, (_PAST, _PAST))
        cache_key._digest_memo.clear()  # another capture: another import run

    def test_a_pickle_of_another_idoc_is_not_loaded(self) -> None:
        self._write_idoc('capture A\n')
        serialem_utils.PickleSave({'parsed': 'A'}, self.idoc)
        self.assertEqual(serialem_utils.PickleLoad(self.idoc, lambda obj: None), {'parsed': 'A'})
        self._write_idoc('capture B\n')
        self.assertIsNone(serialem_utils.PickleLoad(self.idoc, lambda obj: None))
        self.assertFalse(os.path.exists(self.idoc + '.pickle'))

    def test_a_pickle_from_before_the_hash_is_not_loaded(self) -> None:
        self._write_idoc('capture A\n')
        with open(self.idoc + '.pickle', 'wb') as f:
            pickle.dump({'parsed': 'A'}, f)
        self.assertIsNone(serialem_utils.PickleLoad(self.idoc, lambda obj: None))


class TestCacheInputsState(unittest.TestCase):

    def test_key_follows_names_sizes_and_idoc_not_times(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            inputs = _write_capture(tmp, seed=1, sigma=40.0, idoc_text='a\n')
            state = cache_key.cache_inputs_state(inputs)
            later = time.time()
            os.utime(inputs[0], (later, later))
            touched = cache_key.cache_inputs_state(inputs)
            self.assertEqual(touched.key, state.key)  # another mount's sub-second times do not recompute
            self.assertGreater(touched.newest_mtime_ns, state.newest_mtime_ns)
            self.assertNotEqual(cache_key.cache_inputs_state(inputs[1:]).key, state.key)
            with open(inputs[-1], 'w', encoding='utf-8') as f:
                f.write('b\n')
            self.assertNotEqual(cache_key.cache_inputs_state(inputs).key, state.key)

    def test_no_new_io_on_the_tiles(self) -> None:
        """The key uses the tile stats the importer already made and reads the .idoc once (James, 2026-12-07)."""
        with tempfile.TemporaryDirectory() as tmp:
            inputs = _write_capture(tmp, seed=1, sigma=40.0, idoc_text='a\n', count=3)
            tiles, idoc = inputs[:-1], inputs[-1]
            stats = {path: os.stat(path) for path in tiles}
            expected = cache_key.cache_inputs_state(inputs)
            stat_calls: list[str] = []
            opened: list[str] = []
            real_stat, real_open = os.stat, open

            def counting_stat(path, *args, **kwargs):
                stat_calls.append(os.path.basename(path))
                return real_stat(path, *args, **kwargs)

            def counting_open(path, *args, **kwargs):
                opened.append(os.path.basename(path))
                return real_open(path, *args, **kwargs)

            with mock.patch.object(cache_key.os, 'stat', counting_stat), \
                    mock.patch('builtins.open', counting_open):
                for _ in range(3):  # gains, noise and histogram of one section
                    self.assertEqual(cache_key.cache_inputs_state(inputs, stats), expected)
                cache_key.source_digest(idoc)  # and the .idoc pickle
            self.assertEqual(set(stat_calls), {'1.idoc'})
            self.assertEqual(opened, [])  # the .idoc was hashed once, when ``expected`` was computed


if __name__ == '__main__':
    unittest.main()
