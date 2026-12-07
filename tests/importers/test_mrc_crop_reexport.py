"""A re-import whose crop border differs from the one recorded in the export marker re-exports the section.

q001075 (James, 2026-12-07: "reexport"). A re-import with another -CropTo kept the old tiles, Stage.mosaic and marker
and only logged that they were kept. The section's tiles and Stage transform are now cleaned (so everything built on
them is invalidated the normal way) and exported again, for crushed (Quantized) and -NoCrush (Raw8) imports. The
decision reads only the marker already read for a finished section; a re-import with the same crop changes nothing.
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

import numpy as np
from PIL import Image

from nornir_buildmanager.importers import mrc
from nornir_buildmanager.volumemanager import VolumeManager

# Shared fixture loaded by path: test packages of several repos are each named `tests` (CI-hygiene).
_spec = importlib.util.spec_from_file_location(
    "_mrc_synthetic_fixture", os.path.join(os.path.dirname(__file__), "test_mrc_synthetic_stacks.py"))
assert _spec is not None and _spec.loader is not None
_fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fixture)

_FRAME = 40
_CROP_TO = 32
_TILES = 3


def _md5(path: str) -> str:
    with open(path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()


class _CropReexport:
    """Shared cases; subclasses name the filter and whether the import crushes."""

    filter_name: str
    no_crush: bool

    def setUp(self) -> None:
        self.root = tempfile.mkdtemp()
        cast(unittest.TestCase, self).addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.mrc_path = os.path.join(self.root, 'import', '0001', '1.mrc')
        os.makedirs(os.path.dirname(self.mrc_path))
        frames = np.random.default_rng(5).integers(1000, 3000, size=(_TILES, _FRAME, _FRAME)).astype(np.uint16)
        _fixture._write_mrc(self.mrc_path, frames, 6)
        patcher = mock.patch.dict(os.environ, {'NORNIR_IMPORT_CACHE_PATH': os.path.join(self.root, 'cache')})
        patcher.start()
        cast(unittest.TestCase, self).addCleanup(patcher.stop)
        self.channel_dir = os.path.join(self.root, 'volume', 'TEM', '0001', 'TEM')
        self.level_dir = os.path.join(self.channel_dir, self.filter_name, 'TilePyramid', '001')
        self.stage_path = os.path.join(self.channel_dir, 'Stage.mosaic')

    def run_import(self, crop_to: int) -> None:
        volume = VolumeManager.Load(os.path.join(self.root, 'volume'), Create=True)
        for node in mrc.MRCImport.ToMosaic(cast(Any, volume), self.mrc_path, (0.0001, 0.9999), NoCrush=self.no_crush,
                                           CropTo=crop_to):
            node.Save()

    def stage(self) -> Any:
        volume = VolumeManager.Load(os.path.join(self.root, 'volume'))
        return volume.find('Block').GetSection(1).GetChannel('TEM').GetChildByAttrib('Transform', 'Name', 'Stage')

    def tile_sizes(self) -> set[tuple[int, int]]:
        sizes = set()
        for f in os.listdir(self.level_dir):
            if f.endswith('.png'):
                with Image.open(os.path.join(self.level_dir, f)) as im:
                    sizes.add(im.size)
        return sizes

    def snapshot(self) -> dict[str, tuple[str, int]]:
        """md5 and mtime of every tile and of Stage.mosaic."""
        paths = [os.path.join(self.level_dir, f) for f in sorted(os.listdir(self.level_dir)) if f.endswith('.png')]
        paths.append(self.stage_path)
        return {p: (_md5(p), os.stat(p).st_mtime_ns) for p in paths}

    def test_new_crop_reexports_tiles_and_stage(self) -> None:
        case = cast(unittest.TestCase, self)
        self.run_import(0)
        case.assertEqual({(_FRAME, _FRAME)}, self.tile_sizes())
        stage = self.stage()
        stage.ResetChecksum()  # as a pipeline built on Stage records it
        stage.Parent.Save()
        # A uniform crop moves every tile by the same border, which TranslateToZeroOrigin removes, so the rewritten
        # file can hold the same bytes; it must be a new file.
        # Backdated (the .mrc further still, so Stage stays newer than it) to see the rewrite on a coarse clock.
        now = os.stat(self.stage_path).st_mtime_ns
        os.utime(self.mrc_path, ns=(now - 20_000_000_000, now - 20_000_000_000))
        os.utime(self.stage_path, ns=(now - 10_000_000_000, now - 10_000_000_000))
        old_stage = os.stat(self.stage_path).st_mtime_ns

        self.run_import(_CROP_TO)
        case.assertEqual({(_CROP_TO, _CROP_TO)}, self.tile_sizes())
        case.assertNotEqual(old_stage, os.stat(self.stage_path).st_mtime_ns)
        stage = self.stage()
        case.assertIsNotNone(stage)
        (valid, reason) = stage.IsValid()
        case.assertTrue(valid, reason)

    def test_same_crop_changes_nothing(self) -> None:
        case = cast(unittest.TestCase, self)
        self.run_import(_CROP_TO)
        before = self.snapshot()
        self.run_import(_CROP_TO)
        case.assertEqual(before, self.snapshot())


class TestCrushedCropReexport(_CropReexport, unittest.TestCase):
    filter_name = 'Quantized'
    no_crush = False


class TestNoCrushCropReexport(_CropReexport, unittest.TestCase):
    filter_name = 'Raw8'
    no_crush = True


if __name__ == '__main__':
    unittest.main()
