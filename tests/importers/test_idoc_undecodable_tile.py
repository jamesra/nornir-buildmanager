"""A source tile whose header reads but whose pixel data does not decode is dropped like an unreadable one.

RC2 19_250/50736.tif (and 43 tiles of section 3, more in 29 and 291): a ZIP-compressed TIF with a valid header and a
corrupt deflate stream. ``RemoveMissingTiles`` opened only the header, so the tile passed; the gain solve then decoded
it and the whole section import failed (libtiff "ZIPDecode: Decoding error at scanline 167, incorrect header check",
PIL ``OSError: decoder error -2``). Such a tile is now dropped and named in the same "not readable images" line as
RC2 29_*/30570.tif, and the rest of the section imports.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from typing import Any, cast
from unittest import mock

import numpy as np
from nornir_imageregistration.files import mosaicfile
from PIL import Image

from nornir_buildmanager.importers import idoc, shared
from nornir_buildmanager.volumemanager import VolumeManager

TILE = 256
PITCH = 192  # 64 pixels of overlap between neighbours
GRID = 3
BAD = 4  # the centre tile: it has four neighbours, so its overlaps are part of the gain solve


def _write_zip_tif(path: str, image: np.ndarray) -> None:
    Image.fromarray(image).save(path, compression='tiff_adobe_deflate')


def corrupt_deflate_stream(path: str) -> None:
    """Overwrite the zlib header of a strip a third of the way down; the TIF header still reads."""
    with Image.open(path) as im:
        offsets = cast(Any, im).tag_v2[273]
    strip = offsets[len(offsets) // 3]
    with open(path, 'r+b') as f:
        f.seek(strip)
        data = bytearray(f.read(16))
        f.seek(strip)
        f.write(bytes(b ^ 0xFF for b in data))


def write_section(directory: str) -> list[str]:
    """A 3x3 grid of ZIP-compressed 16-bit tiles with a SerialEM idoc; returns the tile file names."""
    size = TILE + (GRID - 1) * PITCH
    rng = np.random.default_rng(3)
    scene = 6000 + 1500 * np.kron(rng.normal(size=(size // 8 + 1, size // 8 + 1)), np.ones((8, 8)))[:size, :size]
    lines = [f'ImageSize = {TILE} {TILE}', 'DataMode = 6', 'PixelSpacing = 2.18', '',
             '[T = SerialEM: Digitized by a test fixture 03-Dec-26  12:00:00    ]', '']
    names = []
    for number in range(GRID * GRID):
        y, x = (number // GRID) * PITCH, (number % GRID) * PITCH
        tile = np.clip(scene[y:y + TILE, x:x + TILE] + rng.normal(0, 60, (TILE, TILE)), 0, 65535).astype(np.uint16)
        name = f'{number:03d}.tif'
        _write_zip_tif(os.path.join(directory, name), tile)
        names.append(name)
        lines += [f'[Image = {name}]', f'PieceCoordinates = {x} {y} 0',
                  f'MinMaxMean = {int(tile.min())} {int(tile.max())} {float(tile.mean()):.1f}', '']
    with open(os.path.join(directory, '19.idoc'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    return names


class _ImportFixture(unittest.TestCase):

    def setUp(self) -> None:
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.section_dir = os.path.join(self.root, 'import', '0019')
        os.makedirs(self.section_dir)
        self.names = write_section(self.section_dir)
        self.cache_root = os.path.join(self.root, 'cache')
        patcher = mock.patch.dict(os.environ, {'NORNIR_IMPORT_CACHE_PATH': self.cache_root})
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_import(self, **kwargs) -> tuple[Any, list[str]]:
        volume = VolumeManager.Load(os.path.join(self.root, 'volume'), Create=True)
        errors: list[str] = []
        with mock.patch.object(idoc.prettyoutput, 'LogErr', side_effect=lambda m, *a, **k: errors.append(str(m))):
            for node in idoc.SerialEMIDocImport.ToMosaic(cast(Any, volume), os.path.join(self.section_dir, '19.idoc'),
                                                         (0.0001, 0.9999), **kwargs):
                node.Save()  # as the pipeline does for each yielded node
        return volume, errors

    def stage_tiles(self, volume) -> list[str]:
        channel = volume.find('Block').GetSection(19).GetChannel('TEM')
        mfile = mosaicfile.MosaicFile.Load(os.path.join(channel.FullPath, 'Stage.mosaic'))
        return sorted(mfile.ImageToTransformString.keys())

    def assert_dropped_and_named(self, errors: list[str]) -> None:
        named = [m for m in errors if 'not readable images' in m]
        self.assertEqual(1, len(named), errors)
        self.assertIn(f'1 of {GRID * GRID}', named[0])
        self.assertIn(f'{BAD:03d}.tif', named[0])


class TestTheCorruptTileReproduces(_ImportFixture):

    def test_header_reads_and_pixels_do_not(self) -> None:
        path = os.path.join(self.section_dir, f'{BAD:03d}.tif')
        corrupt_deflate_stream(path)
        with Image.open(path) as im:
            self.assertEqual((TILE, TILE), im.size)
            with self.assertRaises(OSError) as raised:
                im.load()
        self.assertIn('decoder error', str(raised.exception))


class TestACrushedImportDropsTheTile(_ImportFixture):
    """The default import (crushed, gain first): the gain pass is the first full read and finds the tile."""

    def test_the_tile_is_dropped_logged_and_the_rest_imports(self) -> None:
        corrupt_deflate_stream(os.path.join(self.section_dir, f'{BAD:03d}.tif'))
        volume, errors = self.run_import()
        self.assert_dropped_and_named(errors)
        expected = sorted(f'{n:03d}.png' for n in range(GRID * GRID) if n != BAD)
        self.assertEqual(expected, self.stage_tiles(volume))
        level = volume.find('Block').GetSection(19).GetChannel('TEM').GetFilter('Quantized').TilePyramid.GetLevel(1)
        self.assertEqual(expected, sorted(f for f in os.listdir(level.FullPath) if f.endswith('.png')))

    def test_one_gain_pass_finds_every_undecodable_tile(self) -> None:
        """RC2 section 3 has 43 such tiles: the pass names them all, so the section is imported again only once."""
        for number in (1, BAD, 8):
            corrupt_deflate_stream(os.path.join(self.section_dir, f'{number:03d}.tif'))
        with mock.patch.object(idoc.prettyoutput, 'Log', wraps=idoc.prettyoutput.Log) as log:
            volume, errors = self.run_import()
        again = [c.args[0] for c in log.call_args_list if 'importing the section again' in str(c.args[0])]
        self.assertEqual(1, len(again), again)
        named = [m for m in errors if 'not readable images' in m]
        self.assertEqual(1, len(named), errors)
        self.assertIn(f'3 of {GRID * GRID}', named[0])
        self.assertEqual(GRID * GRID - 3, len(self.stage_tiles(volume)))

    def test_a_rerun_drops_it_without_reading_it(self) -> None:
        corrupt_deflate_stream(os.path.join(self.section_dir, f'{BAD:03d}.tif'))
        self.run_import()
        bad = os.path.join(self.section_dir, f'{BAD:03d}.tif')
        real_open = Image.open
        opened: list[str] = []

        def tracking_open(fp, *args, **kwargs):
            if isinstance(fp, str):
                opened.append(os.path.basename(fp))
            return real_open(fp, *args, **kwargs)

        with mock.patch('PIL.Image.open', side_effect=tracking_open):
            volume, errors = self.run_import()
        self.assert_dropped_and_named(errors)
        self.assertNotIn(os.path.basename(bad), opened, 'the recorded tile was read again')
        self.assertEqual(GRID * GRID - 1, len(self.stage_tiles(volume)))

    def test_a_replaced_tile_is_checked_again(self) -> None:
        bad = os.path.join(self.section_dir, f'{BAD:03d}.tif')
        good = os.path.join(self.root, 'good.tif')
        shutil.copyfile(bad, good)
        corrupt_deflate_stream(bad)
        self.run_import()
        shutil.copyfile(good, bad)
        os.utime(bad, ns=(os.stat(bad).st_atime_ns, os.stat(bad).st_mtime_ns + 5_000_000_000))
        volume, errors = self.run_import()
        self.assertFalse([m for m in errors if 'not readable images' in m], errors)
        self.assertEqual(GRID * GRID, len(self.stage_tiles(volume)))


class TestOtherImportsDropTheTile(_ImportFixture):

    def test_legacy_contrast_stretch(self) -> None:
        corrupt_deflate_stream(os.path.join(self.section_dir, f'{BAD:03d}.tif'))
        volume, errors = self.run_import(NoCrush=True, CameraBpp=16)
        self.assert_dropped_and_named(errors)
        self.assertEqual(GRID * GRID - 1, len(self.stage_tiles(volume)))

    def test_crushed_without_gains(self) -> None:
        """A crushed filter made before gain-first imports keeps its kind; no full pass precedes the crush."""
        corrupt_deflate_stream(os.path.join(self.section_dir, f'{BAD:03d}.tif'))
        with mock.patch.object(shared, 'GainFirstAllowed', return_value=False):
            volume, errors = self.run_import()
        self.assert_dropped_and_named(errors)
        self.assertEqual(GRID * GRID - 1, len(self.stage_tiles(volume)))


class TestTheRecord(_ImportFixture):

    def test_the_record_names_the_tile_and_its_error(self) -> None:
        corrupt_deflate_stream(os.path.join(self.section_dir, f'{BAD:03d}.tif'))
        self.run_import()
        found = []
        for dirpath, _, files in os.walk(self.cache_root):
            found += [os.path.join(dirpath, f) for f in files if f == idoc.UNDECODABLE_TILES_RECORD]
        self.assertEqual(1, len(found))
        with open(found[0], encoding='utf-8') as f:
            record = json.load(f)
        self.assertEqual([f'{BAD:03d}.tif'], sorted(record['tiles']))
        self.assertIn('decoder error', record['tiles'][f'{BAD:03d}.tif']['error'])


if __name__ == '__main__':
    unittest.main()


class TestAShortImportIsRecorded(_ImportFixture):
    """A tile the idoc names but the folder lacks is recorded on the filter and reported for the whole import."""

    def test_the_dropped_tile_is_on_the_filter_and_in_the_short_imports(self) -> None:
        os.remove(os.path.join(self.section_dir, f'{BAD:03d}.tif'))
        short: dict[str, str] = {}
        volume, errors = self.run_import(short_imports=short)
        filter_node = volume.find('Block').GetSection(19).GetChannel('TEM').GetFilter('Quantized')
        self.assertEqual(f'{BAD:03d}.tif', filter_node.attrib[shared.TILES_DROPPED_ATTRIB])
        self.assertEqual(str(GRID * GRID), filter_node.attrib[shared.TILES_NAMED_ATTRIB])
        self.assertEqual(str(GRID * GRID - 1), filter_node.attrib[shared.TILES_IMPORTED_ATTRIB])
        self.assertEqual(1, len(short))
        self.assertIn(f'{BAD:03d}.tif', next(iter(short.values())))

    def test_a_complete_import_records_nothing(self) -> None:
        short: dict[str, str] = {}
        volume, errors = self.run_import(short_imports=short)
        filter_node = volume.find('Block').GetSection(19).GetChannel('TEM').GetFilter('Quantized')
        self.assertNotIn(shared.TILES_DROPPED_ATTRIB, filter_node.attrib)
        self.assertEqual({}, short)
