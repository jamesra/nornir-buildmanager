"""A .stos edited in place makes the transforms built from it stale; the next run rebuilds them.

Docs RC, 1.7.35 (2026-12-06): after a control point in a SliceToVolume1 .stos was moved by 50 px,
``TEMAlign -start-at LinearizeVolume`` left SliceToVolumeLinear1 byte-identical. Outputs compare their recorded
InputTransformChecksum with the input node's cached ``Checksum`` attribute, which the edit did not change.
SliceToVolume had the same gap for an edited Grid16 pair, and never replaced a pair mapped directly to the center.
"""
from __future__ import annotations

import hashlib
import os
from typing import cast

import nornir_imageregistration
import numpy as np
import pytest
from nornir_imageregistration.files import stosfile

from nornir_buildmanager import build
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    SectionNode,
    StosGroupNode,
    TransformNode,
    VolumeManager,
    XContainerElementWrapper,
)

LINEARIZE = ['LinearizeVolume', '-InputGroup', 'SliceToVolume', '-InputDownsample', '1',
             '-OutputGroup', 'SliceToVolumeLinear', '-workers', '1']
SLICE_TO_VOLUME = ['SliceToVolume', '-InputGroup', 'Grid', '-Downsample', '16', '-OutputGroup', 'SliceToVolume',
                   '-InputMap', 'FinalStosMap', '-NoLinearBlend']


def _write_stos(path: str, shift: float = 0.0) -> None:
    """Write a mesh .stos; ``shift`` moves one control point, as a hand edit in Pyre would."""
    points = np.array([[0, 0, 0, 0], [0, 1000, 0, 1100], [1000, 0, 1050, 0], [1000, 1000, 1100, 1080],
                       [500, 500, 520 + shift, 550]], float)
    stos = stosfile.StosFile.Create('control.png', 'mapped.png',
                                    nornir_imageregistration.transforms.MeshWithRBFFallback(points))
    stos.ControlImageDim = [1.0, 1.0, 1100, 1100]
    stos.MappedImageDim = [1.0, 1.0, 1100, 1100]
    stos.Save(path)


def _add(group: StosGroupNode, mapped: int, control: int) -> None:
    path = StosGroupNode.GenerateStosFilenameFromParts(mapped, control, 'TEM', 'Leveled', 'TEM', 'Leveled')
    node = TransformNode.Create(f'{mapped}-{control}', 'Grid', path, {
        'ControlSectionNumber': str(control), 'MappedSectionNumber': str(mapped),
        'ControlChannelName': 'TEM', 'ControlFilterName': 'Leveled',
        'MappedChannelName': 'TEM', 'MappedFilterName': 'Leveled'})
    _, mapping = group.GetOrCreateSectionMapping(mapped)
    mapping.append(node)
    os.makedirs(os.path.dirname(node.FullPath), exist_ok=True)
    _write_stos(node.FullPath)
    node.ResetChecksum()  # The stage that writes a .stos stores its checksum, and that is saved.


@pytest.fixture
def volume_dir(tmp_path) -> str:
    """Sections 1-3, Grid16 pairs 2->1 and 3->2 with FinalStosMap centered on 1, SliceToVolume1 for 2 and 3."""
    path = os.path.join(str(tmp_path), 'vol')
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    for number in (1, 2, 3):
        _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(number), 'Number')
        _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
        channel.UpdateOrAddChildByAttrib(FilterNode.Create('Leveled'), 'Name')
    _, grid = block.GetOrCreateStosGroup('Grid16', 16)
    _add(grid, 2, 1)
    _add(grid, 3, 2)
    stos_map = block.GetOrCreateStosMap('FinalStosMap')
    stos_map.AddMapping(1, 2)
    stos_map.AddMapping(2, 3)
    stos_map.CenterSection = 1
    _, slice_to_volume = block.GetOrCreateStosGroup('SliceToVolume1', 1)
    _add(slice_to_volume, 2, 1)
    _add(slice_to_volume, 3, 1)
    VolumeManager.Save(volume)
    return path


def _stos(volume_dir: str, group: str, name: str) -> str:
    return os.path.join(volume_dir, 'TEM', group,
                        StosGroupNode.GenerateStosFilenameFromParts(*name.split('-'), 'TEM', 'Leveled', 'TEM', 'Leveled'))


def _state(volume_dir: str, group: str) -> dict[str, tuple[str, int]]:
    """sha256 and mtime of each .stos in ``group``."""
    result = {}
    for name in ('2-1', '3-1'):
        path = _stos(volume_dir, group, name)
        with open(path, 'rb') as f:
            result[name] = (hashlib.sha256(f.read()).hexdigest(), os.stat(path).st_mtime_ns)
    return result


def _lock(volume_dir: str, group: str, name: str) -> None:
    volume = VolumeManager.Load(volume_dir)
    group_node = volume.find(f"Block/StosGroup[@Name='{group}']")
    mapped, control = (int(n) for n in name.split('-'))
    node = next(t for t in group_node.findall('SectionMappings/Transform')
                if (t.MappedSectionNumber, t.ControlSectionNumber) == (mapped, control))
    node.Locked = True
    VolumeManager.Save(volume)


def test_linearize_rebuilds_output_of_edited_input_only(volume_dir: str) -> None:
    build.Execute([volume_dir, '-debug', *LINEARIZE])
    before = _state(volume_dir, 'SliceToVolumeLinear1')

    _write_stos(_stos(volume_dir, 'SliceToVolume1', '2-1'), shift=50)
    build.Execute([volume_dir, '-debug', *LINEARIZE])
    after = _state(volume_dir, 'SliceToVolumeLinear1')
    assert after['2-1'][0] != before['2-1'][0]
    assert after['3-1'] == before['3-1']

    build.Execute([volume_dir, '-debug', *LINEARIZE])
    assert _state(volume_dir, 'SliceToVolumeLinear1') == after


def test_linearize_keeps_locked_output(volume_dir: str) -> None:
    build.Execute([volume_dir, '-debug', *LINEARIZE])
    before = _state(volume_dir, 'SliceToVolumeLinear1')
    _lock(volume_dir, 'SliceToVolumeLinear1', '2-1')

    _write_stos(_stos(volume_dir, 'SliceToVolume1', '2-1'), shift=50)
    build.Execute([volume_dir, '-debug', *LINEARIZE])
    assert _state(volume_dir, 'SliceToVolumeLinear1') == before


def test_slice_to_volume_rebuilds_after_grid_edit(volume_dir: str) -> None:
    build.Execute([volume_dir, '-debug', *SLICE_TO_VOLUME])
    before = _state(volume_dir, 'SliceToVolume16')

    # 2->1 maps straight to the center (a copy); 3->1 is composed through 2.
    _write_stos(_stos(volume_dir, 'Grid16', '2-1'), shift=50)
    build.Execute([volume_dir, '-debug', *SLICE_TO_VOLUME])
    after = _state(volume_dir, 'SliceToVolume16')
    assert after['2-1'][0] != before['2-1'][0]
    assert after['3-1'][0] != before['3-1'][0]

    build.Execute([volume_dir, '-debug', *SLICE_TO_VOLUME])
    assert _state(volume_dir, 'SliceToVolume16') == after


def test_slice_to_volume_keeps_locked_outputs(volume_dir: str) -> None:
    build.Execute([volume_dir, '-debug', *SLICE_TO_VOLUME])
    before = _state(volume_dir, 'SliceToVolume16')
    _lock(volume_dir, 'SliceToVolume16', '2-1')
    _lock(volume_dir, 'SliceToVolume16', '3-1')

    _write_stos(_stos(volume_dir, 'Grid16', '2-1'), shift=50)
    _write_stos(_stos(volume_dir, 'Grid16', '3-2'), shift=50)
    build.Execute([volume_dir, '-debug', *SLICE_TO_VOLUME])
    assert _state(volume_dir, 'SliceToVolume16') == before
