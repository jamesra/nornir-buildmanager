"""A section listed in FlipList.txt keeps MRC's pixel flip, and its Stage mosaic is written with Y un-inverted.

q001074 (James, 2026-12-07: "invert-y"). IDoc writes a listed section's mosaic with ``Flip=not Flip`` (Y not
inverted); MRC's ``stage_to_mosaic_offset`` inverts Y for every section, so a listed MRC section now places its tiles
with stage Y as is. No flipped MRC dataset exists, so this is checked on a synthetic stack only.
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
from nornir_buildmanager.importers.mrc import (
    DEFAULT_FLIP_UD,
    flip_ud_for_section,
    invert_y_for_section,
)
from nornir_buildmanager.volumemanager import VolumeManager

# Shared fixture loaded by path: test packages of several repos are each named `tests` (CI-hygiene).
_spec = importlib.util.spec_from_file_location(
    "_mrc_synthetic_fixture", os.path.join(os.path.dirname(__file__), "test_mrc_synthetic_stacks.py"))
assert _spec is not None and _spec.loader is not None
_fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fixture)

_SECTION = 3
# Raw stage shorts (x, y); 25 is 1 um, 500 px at the fixture's 2 nm pixels, so 32 px tiles never overlap.
_STAGE = [(0, 0), (25, 0), (0, 50), (25, 75)]


def _write_stack(path: str) -> None:
    """Four 32x32 uint16 tiles at distinct stage X and Y."""
    frames = np.random.default_rng(3).integers(1000, 3000, size=(len(_STAGE), 32, 32)).astype(np.uint16)
    _fixture._write_mrc(path, frames, 6)
    with open(path, 'r+b') as f:
        for (i, (x, y)) in enumerate(_STAGE):
            f.seek(mrc.MRCFile.HeaderLength + 4 * i)
            f.write(struct.pack('<hh', x, y))


def _md5(path: str) -> str:
    with open(path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()


def _read(path: str) -> str:
    with open(path, encoding='utf-8') as f:
        return f.read()


class TestFlipListInvertsY(unittest.TestCase):

    def _import(self, flip_list: list[int] | None, no_crush: bool = False) -> str:
        """Import the stack as section 3; the section's channel folder."""
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        path = os.path.join(root, 'in', f'{_SECTION:04d}', f'{_SECTION}.mrc')
        os.makedirs(os.path.dirname(path))
        _write_stack(path)
        with mock.patch.dict(os.environ, {'NORNIR_IMPORT_CACHE_PATH': os.path.join(root, 'cache')}):
            volume = VolumeManager.Load(os.path.join(root, 'vol'), Create=True)
            for node in mrc.MRCImport.ToMosaic(cast(Any, volume), path, (0.0001, 0.9999), FlipList=flip_list,
                                               NoCrush=no_crush):
                node.Save()
        return os.path.join(root, 'vol', 'TEM', f'{_SECTION:04d}', 'TEM')

    @staticmethod
    def _offsets(channel_dir: str) -> dict[str, tuple[float, float]]:
        """Tile -> (Y, X) offset in Stage.mosaic."""
        mfile = mosaicfile.MosaicFile.Load(os.path.join(channel_dir, 'Stage.mosaic'))
        offsets = {}
        for (tile, transform) in mfile.ImageToTransformString.items():
            tokens = transform.split()
            vp = tokens.index('vp')
            # Rigid2DTransform_double_2_2 vp 3 <angle> <X> <Y>
            offsets[tile] = (float(tokens[vp + 4]), float(tokens[vp + 3]))
        return offsets

    @staticmethod
    def _tile_digests(channel_dir: str, filter_name: str) -> dict[str, str]:
        level = os.path.join(channel_dir, filter_name, 'TilePyramid', '001')
        return {f: _md5(os.path.join(level, f)) for f in sorted(os.listdir(level)) if f.endswith('.png')}

    def test_listed_section_mirrors_y_and_keeps_x(self) -> None:
        unlisted = self._offsets(self._import(None))
        listed = self._offsets(self._import([_SECTION]))
        self.assertEqual(set(unlisted), set(listed))
        span = max(y for (y, _) in unlisted.values())
        self.assertGreater(span, 0)
        for tile in unlisted:
            with self.subTest(tile=tile):
                self.assertAlmostEqual(unlisted[tile][1], listed[tile][1])  # X unchanged
                self.assertAlmostEqual(span - unlisted[tile][0], listed[tile][0])  # Y mirrored

    def test_listed_section_keeps_the_pixels(self) -> None:
        for (filter_name, no_crush) in (('Quantized', False), ('Raw8', True)):
            with self.subTest(filter=filter_name):
                unlisted = self._tile_digests(self._import(None, no_crush), filter_name)
                listed = self._tile_digests(self._import([_SECTION], no_crush), filter_name)
                self.assertEqual(len(_STAGE), len(unlisted))
                self.assertEqual(unlisted, listed)

    def test_other_sections_in_the_list_change_nothing(self) -> None:
        unlisted = self._import(None)
        other = self._import([_SECTION + 1])
        self.assertEqual(_md5(os.path.join(unlisted, 'Stage.mosaic')), _md5(os.path.join(other, 'Stage.mosaic')))

    def _reimport(self, channel_dir: str, flip_list: list[int] | None) -> None:
        """Import the same, untouched stack again into the volume that holds *channel_dir*."""
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(channel_dir))))
        path = os.path.join(root, 'in', f'{_SECTION:04d}', f'{_SECTION}.mrc')
        with mock.patch.dict(os.environ, {'NORNIR_IMPORT_CACHE_PATH': os.path.join(root, 'cache')}):
            volume = VolumeManager.Load(os.path.join(root, 'vol'))
            for node in mrc.MRCImport.ToMosaic(cast(Any, volume), path, (0.0001, 0.9999), FlipList=flip_list):
                node.Save()

    def test_listing_after_import_rewrites_stage(self) -> None:
        """Docs RC round 43: listing a section after its import re-solves the gains for the mirrored layout, so
        Stage.mosaic must follow, without the .mrc being touched; un-listing it again goes back."""
        expected = self._offsets(self._import([_SECTION]))
        channel = self._import(None)
        unlisted = self._offsets(channel)
        metadata = os.path.join(channel, 'VolumeData.xml')
        self.assertNotIn(mrc.STAGE_INVERT_Y_ATTRIB, _read(metadata))  # unlisted sections gain no attribute
        self._reimport(channel, [_SECTION])
        self.assertEqual(expected, self._offsets(channel))
        self.assertIn(f'{mrc.STAGE_INVERT_Y_ATTRIB}="0"', _read(metadata))
        self._reimport(channel, None)
        self.assertEqual(unlisted, self._offsets(channel))
        self.assertNotIn(mrc.STAGE_INVERT_Y_ATTRIB, _read(metadata))

    def test_unlisted_reimport_keeps_stage(self) -> None:
        """A section whose FlipList state did not change keeps Stage.mosaic's bytes and mtime."""
        for flip_list in (None, [_SECTION]):
            with self.subTest(flip_list=flip_list):
                channel = self._import(flip_list)
                stage = os.path.join(channel, 'Stage.mosaic')
                before = (_md5(stage), os.stat(stage).st_mtime_ns)
                self._reimport(channel, flip_list)
                self.assertEqual(before, (_md5(stage), os.stat(stage).st_mtime_ns))

    def test_flags(self) -> None:
        self.assertTrue(invert_y_for_section(_SECTION, None))
        self.assertTrue(invert_y_for_section(_SECTION, [_SECTION + 1]))
        self.assertFalse(invert_y_for_section(_SECTION, [_SECTION]))
        self.assertEqual(DEFAULT_FLIP_UD, flip_ud_for_section(_SECTION, [_SECTION]))


if __name__ == '__main__':
    unittest.main()
