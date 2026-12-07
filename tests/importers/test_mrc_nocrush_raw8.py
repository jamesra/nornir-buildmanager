"""ImportMRC -NoCrush writes 8-bit Raw8 tiles with the IDoc -NoCrush stretch, so TEMBuildLegacy builds them.

q001076 (James, 2026-12-07: "raw8"). MRC -NoCrush wrote 16-bit Raw16 (0-32767) with its own stretch, which no TEM build
script reads. Float32 stacks (mode 2) go to Raw8 too: the conversion handles float pixels (the Raw32 path they took
before called ``np.iinfo`` on a float dtype and raised).
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import tempfile
import unittest
from unittest import mock

import nornir_imageregistration
import numpy as np
from PIL import Image

from nornir_buildmanager.importers import mrc, shared
from nornir_buildmanager.importers.mrc import MRCFile, MRCImport
from nornir_buildmanager.volumemanager import VolumeManager

# Shared fixture loaded by path: test packages of several repos are each named `tests` (CI-hygiene).
_spec = importlib.util.spec_from_file_location(
    "_mrc_synthetic_fixture", os.path.join(os.path.dirname(__file__), "test_mrc_synthetic_stacks.py"))
assert _spec is not None and _spec.loader is not None
_fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fixture)
_write_mrc = _fixture._write_mrc


def _frames(dtype, nz: int = 4, size: int = 64) -> np.ndarray:
    """Noisy frames around 4000 counts, with a gradient so a flip or a wrong stretch shows."""
    rng = np.random.default_rng(7)
    gradient = np.linspace(-1500, 1500, size)[None, :, None]
    return (rng.normal(4000, 400, (nz, size, size)) + gradient).astype(dtype)


def _import(root: str, frames: np.ndarray, mode: int, camera_bpp: int | None = None):
    """Import *frames* as section 3 with -NoCrush; the section's TEM channel."""
    path = os.path.join(root, 'in', '0003', '3.mrc')
    os.makedirs(os.path.dirname(path))
    _write_mrc(path, frames, mode)
    with mock.patch.dict(os.environ, {'NORNIR_IMPORT_CACHE_PATH': os.path.join(root, 'cache')}):
        volume = VolumeManager.Load(os.path.join(root, 'vol'), Create=True)
        for node in mrc.MRCImport.ToMosaic(volume, path, (0.0001, 0.9999), NoCrush=True, CameraBpp=camera_bpp):
            node.Save()
    return volume.find('Block').GetSection(3).GetChannel('TEM')


def _tiles(filter_node) -> list[Image.Image]:
    level = os.path.join(filter_node.FullPath, 'TilePyramid', '001')
    return [Image.open(os.path.join(level, f)) for f in sorted(os.listdir(level)) if f.endswith('.png')]


class TestNoCrushWritesRaw8(unittest.TestCase):

    def _check_raw8(self, channel) -> None:
        filters = list(channel.findall('Filter'))
        self.assertEqual(['Raw8'], [f.Name for f in filters])
        self.assertEqual(8, int(filters[0].BitsPerPixel))
        for im in _tiles(filters[0]):
            with im:
                self.assertEqual('L', im.mode)
                pixels = np.asarray(im)
                self.assertGreater(int(pixels.max()) - int(pixels.min()), 200)  # stretched over the 8-bit range

    def _tmp(self) -> str:
        """A scratch folder removed after the test (the importer's MRC handle may still be open on Windows)."""
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        return tmp

    def test_uint16_stack(self) -> None:
        self._check_raw8(_import(self._tmp(), _frames(np.uint16), mode=6))

    def test_int16_stack(self) -> None:
        self._check_raw8(_import(self._tmp(), _frames(np.int16), mode=1))

    def test_float32_stack(self) -> None:
        """Float pixels are stretched like integer ones; -CameraBpp sets the histogram range, as for integers."""
        self._check_raw8(_import(self._tmp(), _frames(np.float32), mode=2, camera_bpp=16))

    def test_float32_stack_without_camera_bpp(self) -> None:
        """Float pixels have no bit depth: with no -CameraBpp the histogram spans the data, not 0..2^32.

        A stack in 0..3.5 came out nearly black: the auto-level histogram ran 0..2^32 with the default CameraBpp of 32,
        so every pixel fell in its first bin, and the contrast was rounded to whole counts.
        """
        rng = np.random.default_rng(11)
        gradient = np.linspace(-1.0, 1.0, 64)[None, :, None]
        frames = np.clip(rng.normal(1.75, 0.3, (4, 64, 64)) + gradient, 0.0, 3.5).astype(np.float32)
        channel = _import(self._tmp(), frames, mode=2)
        self._check_raw8(channel)
        raw8 = channel.GetFilter('Raw8')
        self.assertLess(float(raw8.MaxIntensityCutoff), 4.0)
        self.assertGreater(float(raw8.MaxIntensityCutoff), float(raw8.MinIntensityCutoff))
        for im in _tiles(raw8):
            with im:
                self.assertGreater(float(np.asarray(im).mean()), 64)  # mid-grey on average, not nearly black


class TestSameStretchAsIDoc(unittest.TestCase):
    """A tile's Raw8 PNG holds the pixels IDoc's ConvertImagesInDict writes for the same raw tile and contrast."""

    def test_pixels_match_convert_images_in_dict(self) -> None:
        contrast = shared.MinMaxGamma(min=2900.0, max=5200.0, gamma=1.3)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, '3.mrc')
            _write_mrc(path, _frames(np.uint16, nz=1), mode=6)
            mrc_obj = MRCFile.Load(path)
            try:
                raw = np.array(mrc_obj.get_tile_as_numpy_memmap(0))
                for gain in (None, 0.8):
                    with self.subTest(gain=gain):
                        out = os.path.join(tmp, f'mrc_{gain}')
                        os.makedirs(out)
                        self.assertTrue(MRCImport.ExportImage(mrc_obj, out, '.png', 0, contrast, flip_ud=True,
                                                              gain=gain))
                        source = os.path.join(tmp, f'raw_{gain}.png')
                        Image.fromarray(raw).save(source)  # a 16-bit raw tile, as SerialEM writes beside an idoc
                        idoc_out = os.path.join(tmp, f'idoc_{gain}.png')
                        nornir_imageregistration.ConvertImagesInDict(
                            {source: idoc_out}, Flip=True, InputBpp=16, OutputBpp=8,
                            MinMax=(contrast.min, contrast.max), Gamma=contrast.gamma,
                            SourceGains=None if gain is None else {source: gain})
                        with Image.open(os.path.join(out, '000.png')) as a, Image.open(idoc_out) as b:
                            self.assertEqual('L', a.mode)
                            np.testing.assert_array_equal(np.asarray(b), np.asarray(a))
            finally:
                mrc_obj.mrc.close()


if __name__ == '__main__':
    unittest.main()
