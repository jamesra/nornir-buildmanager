"""Assemble and AssembleTiles survive a full shared GPU while the mosaic file is parsed.

RC3 srv-2f, 2026-12-12/13: 56 sections failed in Assemble with "Out of memory allocating 2,048 bytes" raised by
``GridTransform_GPUComponent`` while ``Mosaic.LoadFromMosaicFile`` parsed the Grid mosaic, before the NumPy fallback
around the assembly began. The load now runs inside the fallback, so the section finishes on NumPy.
"""
from __future__ import annotations

import importlib.util
import os
from collections.abc import Callable, Iterator
from unittest import mock

import nornir_imageregistration
import pytest

# Loaded by path: umbrella pytest (--import-mode=importlib) keeps only the first top-level `tests` package (CI-hygiene).
_spec = importlib.util.spec_from_file_location(
    '_assemble_tile_shading_helpers', os.path.join(os.path.dirname(__file__), 'test_assemble_tile_shading.py'))
assert _spec is not None and _spec.loader is not None
_helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helpers)
_assemble, _assemble_tiles, _make_volume = _helpers._assemble, _helpers._assemble_tiles, _helpers._make_volume
base_dir = _helpers.base_dir  # the pytest fixture: a temp folder per test


@pytest.fixture
def gpu_full_while_loading() -> Iterator[list[str]]:
    """Pretend CuPy is active and every mosaic load on it is out of memory; record the backend of each load.

    The real backend stays NumPy (SetActiveComputationLib is recorded, not applied), so the retry computes normally.
    """
    cupy, numpy_lib = nornir_imageregistration.ComputationLib.cupy, nornir_imageregistration.ComputationLib.numpy
    state = {'lib': cupy}
    loads: list[str] = []
    real_load: Callable = nornir_imageregistration.Mosaic.LoadFromMosaicFile

    def load(path: str, *args, **kwargs):
        loads.append('cupy' if state['lib'] == cupy else 'numpy')
        if state['lib'] == cupy:
            raise MemoryError("Out of memory allocating 2,048 bytes (allocated so far: 0 bytes) [out of memory]")
        return real_load(path, *args, **kwargs)

    def set_lib(lib, **_kwargs) -> None:
        state['lib'] = lib

    patches = [
        mock.patch.object(nornir_imageregistration, 'GetActiveComputationLib', side_effect=lambda: state['lib']),
        mock.patch.object(nornir_imageregistration, 'SetActiveComputationLib', side_effect=set_lib),
        mock.patch.object(nornir_imageregistration, 'UsingCupy', side_effect=lambda: state['lib'] == cupy),
        mock.patch.object(nornir_imageregistration, 'ReleaseCupyMemoryPools'),
        mock.patch.object(nornir_imageregistration.Mosaic, 'LoadFromMosaicFile', side_effect=load),
    ]
    for patch in patches:
        patch.start()
    try:
        yield loads
    finally:
        for patch in reversed(patches):
            patch.stop()
    assert state['lib'] == cupy or state['lib'] == numpy_lib


def test_assemble_finishes_on_numpy_when_the_mosaic_load_runs_out_of_gpu_memory(base_dir: str,
                                                                                 gpu_full_while_loading) -> None:
    volume_dir = _make_volume(base_dir, {})
    assert os.path.isfile(_assemble(volume_dir))
    assert gpu_full_while_loading == ['cupy', 'numpy']


def test_assemble_tiles_finishes_on_numpy_when_the_mosaic_load_runs_out_of_gpu_memory(base_dir: str,
                                                                                      gpu_full_while_loading) -> None:
    volume_dir = _make_volume(base_dir, {})
    level_dir = _assemble_tiles(volume_dir)
    assert any(name.endswith('.png') for name in os.listdir(level_dir))
    assert gpu_full_while_loading[:2] == ['cupy', 'numpy']
