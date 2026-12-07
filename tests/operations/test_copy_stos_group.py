"""CopyStosGroup copies a group's transforms; a missing source group fails without creating it.

Docs RC (2026-12-06, prod-1.7.34): ``CopyStosGroup -Input Grid -Output GridBefore -Downsample 32`` failed with
"AttributeError: SourceSectionNumber" (SectionMappingsNode names it MappedSectionNumber), and
``CopyStosGroup -Input Gird ...`` exited 0 with an empty output folder because the source group was created.
"""
from __future__ import annotations

import os
from typing import cast

import pytest

from nornir_buildmanager import build
from nornir_buildmanager.exceptions import NornirUserException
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

STOS_TEXT = "control.png\nmapped.png\n0\n0\n1 1 1 1\n1 1 1 1\nRigid2DTransform_double_2_2 vp 3 0 0 0 fp 3 0 0 0\n"


def _section(block: BlockNode, number: int) -> None:
    _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(number), 'Number')
    _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    channel.UpdateOrAddChildByAttrib(FilterNode.Create('Leveled'), 'Name')


def _transform(group: StosGroupNode, mapped: int, control: int) -> None:
    _, mapping = group.GetOrCreateSectionMapping(mapped)
    path = StosGroupNode.GenerateStosFilenameFromParts(mapped, control, 'TEM', 'Leveled', 'TEM', 'Leveled')
    node = TransformNode.Create(str(control), 'Grid', path, {
        'ControlSectionNumber': str(control), 'MappedSectionNumber': str(mapped),
        'ControlChannelName': 'TEM', 'ControlFilterName': 'Leveled',
        'MappedChannelName': 'TEM', 'MappedFilterName': 'Leveled'})
    mapping.append(node)
    os.makedirs(os.path.dirname(node.FullPath), exist_ok=True)
    with open(node.FullPath, 'w') as f:
        f.write(STOS_TEXT)


def make_volume(base: str) -> str:
    """A volume with sections 695 and 696 and stos group Grid32 holding the pair 696 -> 695."""
    path = os.path.join(base, 'vol')
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    for number in (695, 696):
        _section(block, number)
    _, group = block.GetOrCreateStosGroup('Grid32', 32)
    _transform(group, 696, 695)
    VolumeManager.Save(volume)
    return path


def _groups(volume_dir: str) -> dict[str, list[TransformNode]]:
    volume = VolumeManager.Load(volume_dir)
    return {sg.Name: list(sg.findall('SectionMappings/Transform')) for sg in volume.find('Block').StosGroups}


def test_copy_stos_group_copies_transforms_and_files(tmp_path) -> None:
    volume_dir = make_volume(str(tmp_path))

    build.Execute([volume_dir, '-debug', 'CopyStosGroup', '-Input', 'Grid', '-Output', 'GridBefore',
                   '-Downsample', '32'])

    groups = _groups(volume_dir)
    assert set(groups) == {'Grid32', 'GridBefore32'}
    (copied,) = groups['GridBefore32']
    (source,) = groups['Grid32']
    assert (copied.MappedSectionNumber, copied.ControlSectionNumber) == (696, 695)
    assert copied.Path == source.Path
    assert os.path.dirname(copied.FullPath) != os.path.dirname(source.FullPath)
    with open(copied.FullPath) as f:
        assert f.read() == STOS_TEXT


def test_copy_from_missing_group_fails_and_creates_nothing(tmp_path) -> None:
    volume_dir = make_volume(str(tmp_path))

    with pytest.raises(NornirUserException) as excinfo:
        build.Execute([volume_dir, '-debug', 'CopyStosGroup', '-Input', 'Gird', '-Output', 'GridX',
                       '-Downsample', '32'])

    message = str(excinfo.value)
    assert 'Gird32' in message
    assert 'Grid32 (-Downsample 32)' in message
    assert set(_groups(volume_dir)) == {'Grid32'}
    assert not os.path.exists(os.path.join(volume_dir, 'TEM', 'Gird32'))
    assert not os.path.exists(os.path.join(volume_dir, 'TEM', 'GridX32'))


def test_list_group_section_mappings_prints_the_pairs(tmp_path, capsys) -> None:
    volume_dir = make_volume(str(tmp_path))

    build.Execute([volume_dir, '-debug', 'ListGroupSectionMappings', '-StosGroup', 'Grid', '-Downsample', '32'])

    out = capsys.readouterr().out
    assert any(line.split()[:6] == ['696', 'TEM', 'Leveled', '695', 'TEM', 'Leveled'] for line in out.splitlines())
