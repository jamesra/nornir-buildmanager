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
