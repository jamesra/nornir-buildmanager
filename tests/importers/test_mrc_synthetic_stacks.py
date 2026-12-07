"""MRCFile on small synthetic stacks: pixel size per mode, and non-square frames read as (rows, cols).

Docs RC round 38 (2026-12-07): mode 2 (float32) was given 2 bytes per pixel, so HealthProblem's expected size and every
frame offset after the first were wrong; img_shape was (XDim, YDim), so a non-square frame was reshaped to the wrong
shape. The MRC stores X fastest (mapc=1), so a frame is a (YDim, XDim) array.
"""

from __future__ import annotations

import os
import struct
import tempfile
import unittest

import numpy as np

from nornir_buildmanager.importers.mrc import MRCFile

_TILE_HEADER_BYTES = 4  # stage coordinates only (two shorts)
_STAGE_COORD_FLAG = 4


def _write_mrc(path: str, frames: np.ndarray, mode: int) -> None:
    """Write *frames* (nz, ny, nx) as a little-endian SerialEM-style MRC of the given *mode*."""
    (nz, ny, nx) = frames.shape
    header = bytearray(MRCFile.HeaderLength)
    struct.pack_into('<IIII', header, 0x00, nx, ny, nz, mode)
    struct.pack_into('<III', header, 0x1C, nx, ny, nz)
    struct.pack_into('<fff', header, 0x28, 20.0 * nx, 20.0 * ny, 20.0 * nz)  # 2 nm pixels
    struct.pack_into('<III', header, 0x40, 1, 2, 3)
    struct.pack_into('<I', header, 0x5C, nz * _TILE_HEADER_BYTES)
    struct.pack_into('<HH', header, 0x80, _TILE_HEADER_BYTES, _STAGE_COORD_FLAG)
    struct.pack_into('<I', header, 0xD4, 68)  # little endian stamp
    with open(path, 'wb') as f:
        f.write(header)
        for i in range(nz):
            f.write(struct.pack('<hh', 25 * i, 0))
        f.write(np.ascontiguousarray(frames).tobytes())


def _pattern(nz: int, ny: int, nx: int, dtype) -> np.ndarray:
    """Frames whose value encodes (frame, row, col), so any misplaced pixel shows."""
    (z, y, x) = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing='ij')
    return (z * 10000 + y * 100 + x).astype(dtype)


class _TempDirCase(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)

    def _load(self, frames: np.ndarray, mode: int) -> tuple[str, MRCFile]:
        path = os.path.join(self._dir.name, f'mode{mode}.mrc')
        _write_mrc(path, frames, mode)
        mrc = MRCFile.Load(path)
        self.addCleanup(mrc.mrc.close)
        return path, mrc


class TestBytesPerPixel(_TempDirCase):
    """Every mode's size matches its numpy dtype (IMOD mrc_format.txt mode table)."""

    def test_size_matches_dtype_for_every_mode(self) -> None:
        expected = {0: 1, 1: 2, 2: 4, 3: 4, 4: 8, 6: 2, 16: 3}
        for (mode, size) in expected.items():
            mrc = MRCFile(None)
            mrc.img_pixel_mode = mode
            with self.subTest(mode=mode):
                self.assertEqual(size, mrc.bytes_per_pixel)
                self.assertEqual(size, np.dtype(mrc.pixel_dtype).itemsize)

    def test_float32_stack_is_healthy_and_every_frame_reads_back(self) -> None:
        frames = _pattern(3, 8, 8, np.float32) + np.float32(0.25)
        (path, mrc) = self._load(frames, mode=2)
        self.assertIsNone(MRCFile.HealthProblem(path))
        for i in range(3):
            np.testing.assert_array_equal(frames[i], mrc.get_tile_as_numpy(i))
            np.testing.assert_array_equal(frames[i], mrc.get_tile_as_numpy_memmap(i))

    def test_truncated_float32_stack_is_reported(self) -> None:
        (path, mrc) = self._load(_pattern(3, 8, 8, np.float32), mode=2)
        mrc.mrc.close()
        with open(path, 'r+b') as f:
            f.truncate(os.path.getsize(path) - 4)
        self.assertIn("truncated", MRCFile.HealthProblem(path))


class TestNonSquareFrames(_TempDirCase):
    """A 6 wide by 4 high frame reads as a (4, 6) array with the pixels where they were written."""

    def test_img_shape_is_rows_then_columns(self) -> None:
        (_, mrc) = self._load(_pattern(2, 4, 6, np.uint16), mode=6)
        self.assertEqual((4, 6), tuple(mrc.img_shape))

    def test_numpy_reads_are_not_transposed(self) -> None:
        frames = _pattern(2, 4, 6, np.uint16)
        (_, mrc) = self._load(frames, mode=6)
        for i in range(2):
            np.testing.assert_array_equal(frames[i], mrc.get_tile_as_numpy(i))
            np.testing.assert_array_equal(frames[i], mrc.get_tile_as_numpy_memmap(i))

    def test_pillow_image_is_width_by_height(self) -> None:
        frames = _pattern(2, 4, 6, np.uint16)
        (_, mrc) = self._load(frames, mode=6)
        im = mrc.get_tile_as_image(1)
        self.assertEqual((6, 4), im.size)
        np.testing.assert_array_equal(frames[1].astype(np.int32), np.asarray(im))
