"""GridTransform prints its RefineGridMosaic summary with the section and mosaic path, without -debug.

The "RefineGridMosaic completed ... converged=..." line named no section and went to the stage logger at INFO,
which the default WARN level hides, so it appeared only with -debug (Docs RC round 40, 2026-12-07).
"""
from __future__ import annotations

import logging
import os
from types import SimpleNamespace
from typing import cast
from unittest import mock

import nornir_imageregistration

from nornir_buildmanager.operations import registration
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    SectionNode,
    TransformNode,
    VolumeManager,
    XContainerElementWrapper,
)

_MOSAIC = """format_version_number: 1
number_of_images: 1
pixel_spacing: 1
use_std_mask: 0
image:
000.png
Rigid2DTransform_double_2_2 vp 3 0 0 0 fp 2 0 0
"""


class _FakeMosaic:
    """Stands in for the refined mosaic: writes the one-tile transform."""

    def SaveToMosaicFile(self, path: str) -> None:
        with open(path, 'w', newline='') as f:
            f.write(_MOSAIC)


def test_summary_names_section_and_mosaic_and_is_printed(tmp_path) -> None:
    volume = cast(XContainerElementWrapper, VolumeManager.Load(str(tmp_path / 'vol'), Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(695), 'Number')
    _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    _, filter_node = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Raw8'), 'Name')
    stage = TransformNode.Create('Translated_Prune', 'Translated_Prune', 'Translated_Prune.mosaic')
    channel.append(stage)
    os.makedirs(os.path.dirname(stage.FullPath), exist_ok=True)
    with open(stage.FullPath, 'w', newline='') as f:
        f.write(_MOSAIC)
    stage.ResetChecksum()

    diagnostics = SimpleNamespace(iterations_completed=3, converged=True,
                                  average_displacement_per_iteration=[2.0, 0.5, 0.2],
                                  max_displacement_per_iteration=[5.0, 1.0, 0.4])
    printed: list[str] = []
    level = SimpleNamespace(Downsample=4, FullPath=str(tmp_path / 'level4'))
    with mock.patch.object(type(filter_node.TilePyramid), 'GetOrCreateLevel', return_value=[False, level]), \
            mock.patch.object(nornir_imageregistration, 'RefineGridMosaic', return_value=(_FakeMosaic(), diagnostics)), \
            mock.patch.object(registration, 'TransformNodeToZeroOrigin'), \
            mock.patch.object(registration.prettyoutput, 'Log', side_effect=lambda text, *a, **k: printed.append(text)):
        registration.GridTransform({'it': 1, 'Cell': 128}, stage, filter_node, 4,
                                   logging.getLogger(__name__), OutputTransform='Grid')

    summaries = [line for line in printed if 'RefineGridMosaic completed' in line]
    assert len(summaries) == 1
    assert summaries[0].startswith('Section 695: RefineGridMosaic completed 3 pass(es), converged=True')
    grid = channel.find("Transform[@Name='Grid']")
    assert grid is not None
    assert summaries[0].endswith(grid.FullPath)


def test_gpu_out_of_memory_reruns_refine_on_numpy(tmp_path) -> None:
    """Dominic 2616567 on build2 (2026-12-12): RC lanes held 23.6 of 24 GB and refine's prewarp upload failed with
    no fallback. GridTransform now runs RefineGridMosaic again on NumPy, as Assemble does."""
    volume = cast(XContainerElementWrapper, VolumeManager.Load(str(tmp_path / 'vol'), Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(695), 'Number')
    _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    _, filter_node = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Raw8'), 'Name')
    stage = TransformNode.Create('Translated_Prune', 'Translated_Prune', 'Translated_Prune.mosaic')
    channel.append(stage)
    os.makedirs(os.path.dirname(stage.FullPath), exist_ok=True)
    with open(stage.FullPath, 'w', newline='') as f:
        f.write(_MOSAIC)
    stage.ResetChecksum()

    diagnostics = SimpleNamespace(iterations_completed=1, converged=True, average_displacement_per_iteration=[0.1],
                                  max_displacement_per_iteration=[0.2])
    backends: list[str] = []

    def refine(*args, **kwargs):
        backends.append('cupy' if nornir_imageregistration.UsingCupy() else 'numpy')
        if len(backends) == 1:
            raise MemoryError('Out of memory allocating 2,097,152 bytes')
        return _FakeMosaic(), diagnostics

    level = SimpleNamespace(Downsample=4, FullPath=str(tmp_path / 'level4'))
    with mock.patch.object(type(filter_node.TilePyramid), 'GetOrCreateLevel', return_value=[False, level]), \
            mock.patch.object(nornir_imageregistration, 'RefineGridMosaic', side_effect=refine), \
            mock.patch.object(nornir_imageregistration, 'UsingCupy',
                              side_effect=lambda: nornir_imageregistration.GetActiveComputationLib()
                              != nornir_imageregistration.ComputationLib.numpy), \
            mock.patch.object(nornir_imageregistration.mosaic_tileset, '_is_gpu_out_of_memory',
                              side_effect=lambda e: isinstance(e, MemoryError)), \
            mock.patch.object(nornir_imageregistration, 'ReleaseCupyMemoryPools'), \
            mock.patch.object(nornir_imageregistration, 'GetActiveComputationLib',
                              return_value=nornir_imageregistration.ComputationLib.cupy), \
            mock.patch.object(registration, 'TransformNodeToZeroOrigin'):
        registration.GridTransform({'it': 1, 'Cell': 128}, stage, filter_node, 4,
                                   logging.getLogger(__name__), OutputTransform='Grid')

    assert len(backends) == 2
    assert channel.find("Transform[@Name='Grid']") is not None
