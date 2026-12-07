"""A re-import whose .mrc is newer than Stage.mosaic leaves a valid Stage transform after one run.

Docs RC round 39 (2026-12-07, SmallMouse MRC copies): an .mrc newer than Stage.mosaic (changed, touched, or copied
without times) had Stage.mosaic deleted and written again, but the node kept the checksum recorded for the old file.
When the new bytes differed (an older writer's number format, or a moved tile), the next validation reported "File
checksum does not match meta-data", removed the file and dropped the Stage transform; a second import restored it.
As for IDoc imports, a rewrite that places the same tiles now keeps the old bytes and checksum, and a new placement
resets the checksum.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import struct
import tempfile
import unittest
from typing import Any, cast
from unittest import mock

import numpy as np
from nornir_imageregistration.files import mosaicfile

from nornir_buildmanager.importers import mrc
from nornir_buildmanager.volumemanager import VolumeManager

# Shared fixture loaded by path: test packages of several repos are each named `tests` (CI-hygiene).
_spec = importlib.util.spec_from_file_location(
    "_mrc_synthetic_fixture", os.path.join(os.path.dirname(__file__), "test_mrc_synthetic_stacks.py"))
assert _spec is not None and _spec.loader is not None
_fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fixture)

_TILES = 3


def _md5(path: str) -> str:
    with open(path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()


class TestMrcStageKept(unittest.TestCase):

    def setUp(self) -> None:
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        section_dir = os.path.join(self.root, 'import', '0001')
        os.makedirs(section_dir)
        self.mrc_path = os.path.join(section_dir, '1.mrc')
        frames = np.random.default_rng(1).integers(1000, 3000, size=(_TILES, 32, 32)).astype(np.uint16)
        _fixture._write_mrc(self.mrc_path, frames, 6)
        patcher = mock.patch.dict(os.environ, {'NORNIR_IMPORT_CACHE_PATH': os.path.join(self.root, 'cache')})
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_import(self) -> Any:
        volume = VolumeManager.Load(os.path.join(self.root, 'volume'), Create=True)
        for node in mrc.MRCImport.ToMosaic(cast(Any, volume), self.mrc_path, (0.0001, 0.9999)):
            node.Save()
        return volume

    def stage(self) -> Any:
        """The Stage node as the next pipeline sees it: loaded from disk."""
        volume = VolumeManager.Load(os.path.join(self.root, 'volume'))
        return volume.find('Block').GetSection(1).GetChannel('TEM').GetChildByAttrib('Transform', 'Name', 'Stage')

    def record_checksum(self) -> None:
        """As a pipeline built on Stage does: the node's checksum is stored in VolumeData.xml."""
        stage = self.stage()
        stage.ResetChecksum()
        stage.Parent.Save()

    def write_older_number_format(self) -> None:
        """An older writer's ``vp 3 0 500 0`` for today's ``0.0 500.0 0.0``: the same placement, other bytes."""
        stage = self.stage()
        mfile = mosaicfile.MosaicFile.Load(stage.FullPath)
        for tile, transform in list(mfile.ImageToTransformString.items()):
            mfile.ImageToTransformString[tile] = ' '.join(
                t.removesuffix('.0') for t in transform.split())
        mfile.Save(stage.FullPath)

    def touch_mrc(self, move_tile: int | None = None) -> None:
        """Make the .mrc newer than Stage.mosaic, optionally moving one tile's stage X position."""
        if move_tile is not None:
            with open(self.mrc_path, 'r+b') as f:
                f.seek(mrc.MRCFile.HeaderLength + 4 * move_tile)
                f.write(struct.pack('<hh', 25 * move_tile + 7, 0))
        later = os.stat(self.stage().FullPath).st_mtime_ns + 10_000_000_000
        os.utime(self.mrc_path, ns=(later, later))

    def assertStageValid(self) -> Any:
        stage = self.stage()
        self.assertIsNotNone(stage, "Stage transform was dropped")
        self.assertTrue(os.path.exists(stage.FullPath))
        (valid, reason) = stage.IsValid()
        self.assertTrue(valid, reason)
        return stage

    def test_unchanged_mrc_leaves_stage_untouched(self) -> None:
        self.run_import()
        self.record_checksum()
        stage = self.stage()
        before = (_md5(stage.FullPath), os.stat(stage.FullPath).st_mtime_ns, stage.attrib['Checksum'])
        self.run_import()
        stage = self.assertStageValid()
        self.assertEqual(before, (_md5(stage.FullPath), os.stat(stage.FullPath).st_mtime_ns, stage.attrib['Checksum']))

    def test_touched_mrc_keeps_an_older_format_stage(self) -> None:
        """The Docs RC round 39 case: one re-import, and Stage is valid with its bytes and checksum unchanged."""
        self.run_import()
        self.write_older_number_format()
        self.record_checksum()
        stage = self.stage()
        before = (_md5(stage.FullPath), stage.attrib['Checksum'])
        self.touch_mrc()
        self.run_import()
        stage = self.assertStageValid()
        self.assertEqual(before, (_md5(stage.FullPath), stage.attrib['Checksum']))

    def test_moved_tile_rewrites_stage_with_a_matching_checksum(self) -> None:
        self.run_import()
        self.record_checksum()
        stage = self.stage()
        before = (_md5(stage.FullPath), stage.attrib['Checksum'])
        self.touch_mrc(move_tile=2)
        self.run_import()
        stage = self.assertStageValid()
        self.assertNotEqual(before[0], _md5(stage.FullPath))
        self.assertEqual(mosaicfile.MosaicFile.LoadChecksum(stage.FullPath), stage.attrib['Checksum'])


if __name__ == '__main__':
    unittest.main()
