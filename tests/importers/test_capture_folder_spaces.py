"""A capture folder whose name has a space is renamed with underscores, and the same run imports from the new name.

James, q001062 (2026-12-07): spaces once broke tools and Viking URLs downstream, so the rename stays, but only the
folder's own name changes and the import uses the new path. Before this, the rename replaced spaces in the whole
path (a space in a parent folder sent the move into another tree), and the first import of '693 b' kept the old
path: "813 of 813 tiles ... not on disk", 0 tiles imported, exit code 0. A second run imported normally.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from typing import Any, cast
from unittest import mock

import numpy as np
from nornir_imageregistration.files import mosaicfile
from PIL import Image

from nornir_buildmanager.exceptions import NornirUserException
from nornir_buildmanager.importers import idoc, serialem_utils
from nornir_buildmanager.volumemanager import VolumeManager

TILE = 256
PITCH = 192  # 64 pixels of overlap between neighbours
GRID = 3


def write_section(directory: str, idoc_name: str, seed: int) -> None:
    """A 3x3 grid of 16-bit tiles with a SerialEM idoc."""
    os.makedirs(directory)
    size = TILE + (GRID - 1) * PITCH
    rng = np.random.default_rng(seed)
    scene = 6000 + 1500 * np.kron(rng.normal(size=(size // 8 + 1, size // 8 + 1)), np.ones((8, 8)))[:size, :size]
    lines = [f'ImageSize = {TILE} {TILE}', 'DataMode = 6', 'PixelSpacing = 2.18', '',
             '[T = SerialEM: Digitized by a test fixture 07-Dec-26  12:00:00    ]', '']
    for number in range(GRID * GRID):
        y, x = (number // GRID) * PITCH, (number % GRID) * PITCH
        tile = np.clip(scene[y:y + TILE, x:x + TILE] + rng.normal(0, 60, (TILE, TILE)), 0, 65535).astype(np.uint16)
        name = f'{number:03d}.tif'
        Image.fromarray(tile).save(os.path.join(directory, name))
        lines += [f'[Image = {name}]', f'PieceCoordinates = {x} {y} 0',
                  f'MinMaxMean = {int(tile.min())} {int(tile.max())} {float(tile.mean()):.1f}', '']
    with open(os.path.join(directory, idoc_name), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


class _Fixture(unittest.TestCase):

    def setUp(self) -> None:
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.capture = os.path.join(self.root, 'capture with space')
        self.cache_root = os.path.join(self.root, 'cache')
        patcher = mock.patch.dict(os.environ, {'NORNIR_IMPORT_CACHE_PATH': self.cache_root})
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_import(self) -> Any:
        volume = VolumeManager.Load(os.path.join(self.root, 'volume'), Create=True)
        for node in idoc.Import(cast(Any, volume), self.capture, Min=0.0001, Max=0.9999):
            if node is not None:
                node.Save()  # as the pipeline does for each yielded node
        return volume

    def stage_tiles(self, volume: Any, section: int) -> list[str]:
        channel = volume.find('Block').GetSection(section).GetChannel('TEM')
        mfile = mosaicfile.MosaicFile.Load(os.path.join(channel.FullPath, 'Stage.mosaic'))
        return sorted(mfile.ImageToTransformString.keys())


class TestOnlyTheLastFolderNameIsRenamed(_Fixture):

    def test_a_space_in_a_parent_folder_is_left_alone(self) -> None:
        section = os.path.join(self.capture, '0019 b')
        os.makedirs(section)
        idoc_path = os.path.join(section, '19.idoc')
        open(idoc_path, 'w').close()

        result = serialem_utils.GetPathWithoutSpaces(idoc_path)

        self.assertEqual(os.path.join(self.capture, '0019_b', '19.idoc'), result)
        self.assertTrue(os.path.isfile(result))
        self.assertFalse(os.path.exists(section))
        self.assertFalse(os.path.exists(os.path.join(self.root, 'capture_with_space')))

    def test_each_folder_is_renamed_once_for_all_its_files(self) -> None:
        """Two idocs in one folder (a two-part capture), and a folder inside another that is renamed too."""
        outer = os.path.join(self.capture, '20 a')
        inner = os.path.join(outer, '21 b')
        os.makedirs(inner)
        paths = [os.path.join(outer, '1.idoc'), os.path.join(outer, '2.idoc'), os.path.join(inner, '3.idoc')]
        for path in paths:
            open(path, 'w').close()

        result = serialem_utils.GetPathsWithoutSpaces(paths)

        expected = [os.path.join(self.capture, '20_a', '1.idoc'), os.path.join(self.capture, '20_a', '2.idoc'),
                    os.path.join(self.capture, '20_a', '21_b', '3.idoc')]
        self.assertEqual(expected, result)
        self.assertTrue(all(os.path.isfile(p) for p in result))

    def test_a_path_without_spaces_is_returned_unchanged(self) -> None:
        path = os.path.join(self.root, 'plain', '19.idoc')
        with mock.patch.object(serialem_utils.os, 'rename') as rename:
            self.assertEqual(path, serialem_utils.GetPathWithoutSpaces(path))
        rename.assert_not_called()


class TestTheFirstRunImportsEveryTile(_Fixture):

    def test_the_renamed_section_imports_every_tile(self) -> None:
        write_section(os.path.join(self.capture, '0019 b'), '19.idoc', seed=3)

        volume = self.run_import()

        self.assertEqual(sorted(f'{n:03d}.png' for n in range(GRID * GRID)), self.stage_tiles(volume, 19))
        self.assertTrue(os.path.isdir(os.path.join(self.capture, '0019_b')))
        self.assertFalse(os.path.exists(os.path.join(self.capture, '0019 b')))

    def test_the_second_run_reuses_the_caches_of_the_first(self) -> None:
        """The caches are made at the renamed path in the first run, so the second run finds them (cache_key)."""
        write_section(os.path.join(self.capture, '0019 b'), '19.idoc', seed=3)
        self.run_import()
        caches = {os.path.join(d, f): os.stat(os.path.join(d, f)).st_mtime_ns
                  for (d, _, names) in os.walk(self.cache_root) for f in names}
        self.assertTrue(caches)
        self.assertTrue(all('0019_b' in p and '0019 b' not in p for p in caches), caches)

        self.run_import()

        again = {os.path.join(d, f): os.stat(os.path.join(d, f)).st_mtime_ns
                 for (d, _, names) in os.walk(self.cache_root) for f in names}
        self.assertEqual(caches, again)


class TestTheNameIsTaken(_Fixture):

    def test_neither_folder_is_touched_and_both_are_named(self) -> None:
        section = os.path.join(self.capture, '0019 b')
        taken = os.path.join(self.capture, '0019_b')
        os.makedirs(section)
        os.makedirs(taken)
        idoc_path = os.path.join(section, '19.idoc')
        open(idoc_path, 'w').close()

        with self.assertRaises(NornirUserException) as raised:
            serialem_utils.GetPathWithoutSpaces(idoc_path)

        self.assertIn(section, str(raised.exception))
        self.assertIn(taken, str(raised.exception))
        self.assertTrue(os.path.isfile(idoc_path))
        self.assertEqual([], os.listdir(taken))


class TestAReadOnlySource(_Fixture):

    def test_it_imports_from_where_it_is_with_one_warning(self) -> None:
        section = os.path.join(self.capture, '0019 b')
        write_section(section, '19.idoc', seed=3)
        real_rename = os.rename

        def rename(src: str, dst: str) -> None:
            if os.path.normpath(src) == section:
                raise PermissionError(13, 'Read-only file system', src)
            real_rename(src, dst)

        with mock.patch.object(serialem_utils.os, 'rename', side_effect=rename), \
                mock.patch.object(serialem_utils.prettyoutput, 'Log',
                                  wraps=serialem_utils.prettyoutput.Log) as log:
            volume = self.run_import()

        warnings = [c.args[0] for c in log.call_args_list if 'could not rename' in str(c.args[0])]
        self.assertEqual(1, len(warnings), warnings)
        self.assertTrue(os.path.isdir(section))
        self.assertFalse(os.path.exists(os.path.join(self.capture, '0019_b')))
        self.assertEqual(sorted(f'{n:03d}.png' for n in range(GRID * GRID)), self.stage_tiles(volume, 19))


class TestASectionWithNoTilesOnDiskFailsTheImport(_Fixture):

    def test_the_other_sections_import_and_the_run_fails(self) -> None:
        empty = os.path.join(self.capture, '0019')
        write_section(empty, '19.idoc', seed=3)
        for name in os.listdir(empty):
            if name.endswith('.tif'):
                os.remove(os.path.join(empty, name))
        write_section(os.path.join(self.capture, '0020'), '20.idoc', seed=4)

        with self.assertRaises(NornirUserException) as raised:
            self.run_import()

        self.assertIn(os.path.join(empty, '19.idoc'), str(raised.exception))
        volume = VolumeManager.Load(os.path.join(self.root, 'volume'))
        self.assertEqual(GRID * GRID, len(self.stage_tiles(volume, 20)))


if __name__ == '__main__':
    unittest.main()
