"""A re-import that changes only tile pixels keeps Stage.mosaic byte-identical, with its recorded checksum.

RC3-v2 1506 (2026-12-03): a gain-fix re-import cleaned the Quantized filter, rewrote every tile and with them
Stage.mosaic, reset its checksum, and so invalidated Prune, Translated_Prune and Grid. Stage is placed from the idoc's
stage positions, which a pixel change does not move. A locked Stage is kept even when the placement would change.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import tempfile
import unittest
from typing import Any, cast
from unittest import mock

from nornir_imageregistration.files import mosaicfile

from nornir_buildmanager.importers import idoc
from nornir_buildmanager.volumemanager import VolumeManager

# Shared fixture loaded by path: test packages of several repos are each named `tests` (CI-hygiene).
_spec = importlib.util.spec_from_file_location(
    "_idoc_undecodable_fixture", os.path.join(os.path.dirname(__file__), "test_idoc_undecodable_tile.py"))
assert _spec is not None and _spec.loader is not None
_fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fixture)


def _md5(path: str) -> str:
    with open(path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()


class TestStageKept(unittest.TestCase):

    def setUp(self) -> None:
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.section_dir = os.path.join(self.root, 'import', '0019')
        os.makedirs(self.section_dir)
        _fixture.write_section(self.section_dir)
        patcher = mock.patch.dict(os.environ, {'NORNIR_IMPORT_CACHE_PATH': os.path.join(self.root, 'cache')})
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_import(self) -> Any:
        volume = VolumeManager.Load(os.path.join(self.root, 'volume'), Create=True)
        for node in idoc.SerialEMIDocImport.ToMosaic(cast(Any, volume), os.path.join(self.section_dir, '19.idoc'),
                                                     (0.0001, 0.9999)):
            node.Save()
        return volume

    def stage(self, volume) -> Any:
        return volume.find('Block').GetSection(19).GetChannel('TEM').GetChildByAttrib('Transform', 'Name', 'Stage')

    def rewrite_all_tiles(self, volume) -> None:
        """As a gain change does: the Quantized filter's level-1 tiles are gone, so every tile is written again."""
        level = volume.find('Block').GetSection(19).GetChannel('TEM').GetFilter('Quantized').TilePyramid.GetLevel(1)
        for name in os.listdir(level.FullPath):
            if name.endswith('.png'):
                os.remove(os.path.join(level.FullPath, name))

    def move_tile_in_idoc(self, number: int, dx: int) -> None:
        """Move one tile's stage position in the idoc; the idoc becomes newer than Stage."""
        path = os.path.join(self.section_dir, '19.idoc')
        with open(path, encoding='utf-8') as f:
            lines = f.read().split('\n')
        at = lines.index(f'[Image = {number:03d}.tif]') + 1
        x, y, z = (int(v) for v in lines[at].split('=')[1].split())
        lines[at] = f'PieceCoordinates = {x + dx} {y} {z}'
        with open(path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        later = os.stat(path).st_mtime_ns + 10_000_000_000
        os.utime(path, ns=(later, later))

    def test_rewritten_tiles_keep_stage_bytes_and_checksum(self) -> None:
        volume = self.run_import()
        stage = self.stage(volume)
        before = (_md5(stage.FullPath), stage.attrib['Checksum'])
        self.rewrite_all_tiles(volume)
        stage = self.stage(self.run_import())
        self.assertEqual(before, (_md5(stage.FullPath), stage.attrib['Checksum']))

    def test_a_legacy_checksum_survives(self) -> None:
        """A checksum stored before the 2026-08-10 format change is what dependents recorded; it must not be reset."""
        volume = self.run_import()
        stage = self.stage(volume)
        legacy = mosaicfile.MosaicFile.Load(stage.FullPath).LegacyChecksum
        self.assertNotEqual(legacy, stage.attrib['Checksum'])
        stage.attrib['Checksum'] = legacy
        stage._AttributesChanged = True
        stage.Parent.Save()
        self.assertEqual(legacy, self.stage(VolumeManager.Load(os.path.join(self.root, 'volume'))).attrib['Checksum'])
        self.rewrite_all_tiles(volume)
        self.assertEqual(legacy, self.stage(self.run_import()).attrib['Checksum'])

    def test_an_older_number_format_is_kept(self) -> None:
        """An older writer's ``vp 3 0 54060 61268 fp 2 0 0`` is the same placement as ``0.0 54060.0 ...``: the file,
        its checksum and so every transform built on it stay as they are."""
        volume = self.run_import()
        stage = self.stage(volume)
        mfile = mosaicfile.MosaicFile.Load(stage.FullPath)
        for tile, transform in list(mfile.ImageToTransformString.items()):
            mfile.ImageToTransformString[tile] = ' '.join(
                t[:-2] if t.endswith('.0') else t for t in transform.split())
        mfile.Save(stage.FullPath)
        self.assertIn(' 0 ', open(stage.FullPath, encoding='utf-8').read())
        stage.ResetChecksum()
        stage.Parent.Save()
        before = (_md5(stage.FullPath), stage.attrib['Checksum'])
        self.rewrite_all_tiles(volume)
        stage = self.stage(self.run_import())
        self.assertEqual(before, (_md5(stage.FullPath), stage.attrib['Checksum']))

    def test_a_moved_tile_rewrites_an_unlocked_stage(self) -> None:
        volume = self.run_import()
        stage = self.stage(volume)
        before = (_md5(stage.FullPath), stage.attrib['Checksum'])
        self.move_tile_in_idoc(4, 7)
        stage = self.stage(self.run_import())
        self.assertNotEqual(before[0], _md5(stage.FullPath))
        self.assertNotEqual(before[1], stage.attrib['Checksum'])
        self.assertEqual(mosaicfile.MosaicFile.LoadChecksum(stage.FullPath), stage.attrib['Checksum'])

    def test_a_locked_stage_is_kept_when_a_tile_moves(self) -> None:
        volume = self.run_import()
        stage = self.stage(volume)
        stage.Locked = True
        stage.Parent.Save()
        before = (_md5(stage.FullPath), stage.attrib['Checksum'])
        self.move_tile_in_idoc(4, 7)
        self.rewrite_all_tiles(volume)
        stage = self.stage(self.run_import())
        self.assertEqual(before, (_md5(stage.FullPath), stage.attrib['Checksum']))


if __name__ == '__main__':
    unittest.main()
