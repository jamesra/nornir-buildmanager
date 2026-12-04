"""A Manual .stos drawn at another downsample is rescaled when copied into its group root.

RebaseCopiedStosPaths used to rewrite only the image paths, so a hand fix drawn on
ds32 images and saved into a ds64 group installed a pose twice too large.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace

import nornir_imageregistration.transforms
import numpy as np
import pytest
from nornir_buildmanager.exceptions import NornirUserException
from nornir_buildmanager.operations import block
from nornir_imageregistration import core
from nornir_imageregistration.files.stosfile import StosFile

GROUP_DOWNSAMPLE = 64
# Group images at ds64, (height, width).
CONTROL_HW_DS64 = (81, 101)
MAPPED_HW_DS64 = (71, 93)


class _FakeImage:
    """Stands in for an ImageNode: only FullPath is read."""
    FullPath: str

    def __init__(self, full_path: str) -> None:
        self.FullPath = full_path


class _FakeFilter:
    """Stands in for a FilterNode with images at one downsample and no masks."""
    _image: _FakeImage

    def __init__(self, image_path: str) -> None:
        self._image = _FakeImage(image_path)

    def GetImage(self, downsample: int) -> _FakeImage:
        """Return the filter's image at *downsample*."""
        return self._image

    def GetMaskImage(self, downsample: int) -> None:
        """No mask images."""
        return


def _write_png(path: Path, hw: tuple[int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    core.SaveImage(str(path), np.zeros(hw, dtype=np.uint8))


def _rigid(scale: float) -> nornir_imageregistration.transforms.Rigid:
    """The same pose expressed in pixels of a level ``scale`` times larger than ds64."""
    return nornir_imageregistration.transforms.Rigid(
        target_offset=(7.25 * scale, -11.5 * scale),
        source_rotation_center=(35.0 * scale, 46.0 * scale),
        angle=0.05)


def _write_stos(path: Path, ctrl: Path, mapped: Path, scale: float,
                dims_scale: tuple[float, float] | None = None) -> None:
    """Write a Manual .stos whose transform and dims are in pixels ``scale`` times ds64's."""
    (cs, ms) = dims_scale if dims_scale is not None else (scale, scale)
    stos = StosFile()
    stos.ControlImageFullPath = str(ctrl)
    stos.MappedImageFullPath = str(mapped)
    stos.ControlImageDim = [1.0, 1.0, round(CONTROL_HW_DS64[1] * cs), round(CONTROL_HW_DS64[0] * cs)]
    stos.MappedImageDim = [1.0, 1.0, round(MAPPED_HW_DS64[1] * ms), round(MAPPED_HW_DS64[0] * ms)]
    stos.Transform = nornir_imageregistration.transforms.TransformToIRToolsString(_rigid(scale))
    path.parent.mkdir(parents=True, exist_ok=True)
    stos.Save(str(path), relative_paths=True)


@pytest.fixture
def group(tmp_path: Path) -> SimpleNamespace:
    """A ds64 group with control and mapped images on disk."""
    images = tmp_path / 'Images'
    ctrl = images / 'ctrl_064.png'
    mapped = images / 'map_064.png'
    _write_png(ctrl, CONTROL_HW_DS64)
    _write_png(mapped, MAPPED_HW_DS64)
    root = tmp_path / 'StosBrute64'
    return SimpleNamespace(root=root, manual=root / 'Manual', ctrl=ctrl, mapped=mapped,
                           control_filter=_FakeFilter(str(ctrl)), mapped_filter=_FakeFilter(str(mapped)))


def _install(group: SimpleNamespace, name: str) -> Path:
    """Copy Manual/<name> to the group root and rebase it as StosBrute/refine do."""
    group.root.mkdir(parents=True, exist_ok=True)
    out = group.root / name
    shutil.copy(group.manual / name, out)
    block.RebaseCopiedStosPaths(str(out), group.control_filter, group.mapped_filter,  # type: ignore[arg-type]
                                GROUP_DOWNSAMPLE, False)
    return out


def _full_res_points(stos_path: Path, downsample: float) -> np.ndarray:
    """Map a grid of full-resolution mapped points through the stos into full-resolution control space."""
    stos = StosFile.Load(str(stos_path))
    assert stos.Transform is not None
    transform =nornir_imageregistration.transforms.LoadTransform(stos.Transform, pixelSpacing=1)
    points_ds64 = np.array([[y, x] for y in (0.0, 30.0, 70.0) for x in (0.0, 45.0, 92.0)])
    points_full = points_ds64 * GROUP_DOWNSAMPLE
    return np.asarray(transform.Transform(points_full / downsample)) * downsample


def test_ds32_manual_in_ds64_group_lands_at_ds64_pose(group: SimpleNamespace) -> None:
    """A ds32 hand fix installed in a ds64 group gives the same full-res pose as the ds64 one."""
    _write_stos(group.manual / 'ds64.stos', group.ctrl, group.mapped, scale=1.0)
    _write_stos(group.manual / 'ds32.stos', group.ctrl, group.mapped, scale=2.0)

    ds64_out = _install(group, 'ds64.stos')
    ds32_out = _install(group, 'ds32.stos')

    installed = StosFile.Load(str(ds32_out))
    assert installed.ControlImageDim is not None and installed.MappedImageDim is not None
    assert installed.ControlImageDim[2:] == [CONTROL_HW_DS64[1], CONTROL_HW_DS64[0]]
    assert installed.MappedImageDim[2:] == [MAPPED_HW_DS64[1], MAPPED_HW_DS64[0]]
    np.testing.assert_allclose(_full_res_points(ds32_out, GROUP_DOWNSAMPLE),
                               _full_res_points(ds64_out, GROUP_DOWNSAMPLE), atol=1e-6)
    # Before the fix the ds32 pose was read as ds64: off by the whole offset at full resolution.
    reference = _full_res_points(group.manual / 'ds32.stos', 32)
    np.testing.assert_allclose(_full_res_points(ds32_out, GROUP_DOWNSAMPLE), reference, atol=1e-6)


def test_matching_dims_leave_file_byte_identical(group: SimpleNamespace) -> None:
    """Dims that match the group's images: the installed file equals the path-only rebase of before."""
    _write_stos(group.manual / 'ds64.stos', group.ctrl, group.mapped, scale=1.0)
    group.root.mkdir(parents=True, exist_ok=True)
    expected = group.root / 'expected.stos'
    shutil.copy(group.manual / 'ds64.stos', expected)
    block.UpdateStosImagePaths(str(expected), str(group.ctrl), str(group.mapped))  # pre-fix behaviour

    assert block.RescaleStosToGroupImages(str(group.manual / 'ds64.stos'), str(group.ctrl),
                                          str(group.mapped), GROUP_DOWNSAMPLE) is False
    out = _install(group, 'ds64.stos')
    assert out.read_bytes() == expected.read_bytes()


def test_inconsistent_dims_raise_and_name_both_sizes(group: SimpleNamespace) -> None:
    """Control at ds32 but mapped at ds64 dims: no single factor, so installing raises."""
    _write_stos(group.manual / 'bad.stos', group.ctrl, group.mapped, scale=2.0, dims_scale=(2.0, 1.0))
    with pytest.raises(NornirUserException) as excinfo:
        block.RescaleStosToGroupImages(str(group.manual / 'bad.stos'), str(group.ctrl), str(group.mapped),
                                       GROUP_DOWNSAMPLE)
    message = str(excinfo.value)
    assert 'bad.stos' in message
    assert f'{CONTROL_HW_DS64[1] * 2}x{CONTROL_HW_DS64[0] * 2}' in message
    assert f'{CONTROL_HW_DS64[1]}x{CONTROL_HW_DS64[0]}' in message


def test_same_level_dims_off_by_reassembly_install_as_drawn(group: SimpleNamespace,
                                                            caplog: pytest.LogCaptureFixture) -> None:
    """Dims a few px off at the same downsample (section re-assembled since): unchanged, with a warning."""
    _write_stos(group.manual / 'ds64.stos', group.ctrl, group.mapped, scale=1.0, dims_scale=(1.05, 1.0))
    before = (group.manual / 'ds64.stos').read_bytes()
    with caplog.at_level('WARNING'):
        changed = block.RescaleStosToGroupImages(str(group.manual / 'ds64.stos'), str(group.ctrl),
                                                 str(group.mapped), GROUP_DOWNSAMPLE)
    assert changed is False
    assert (group.manual / 'ds64.stos').read_bytes() == before
    assert 'same downsample' in caplog.text
