"""RepairStosAngles: a -StosGroup pattern that matches no group fails; it never flips a file it cannot prove unmigrated.

Docs RC (prod-1.7.34, 2026-12-06):

* With the default ``-StosGroup *`` the pipeline matched no group (``*`` went into ``StosGroup[@Name='*']``, a
  literal name) and exited 0 having changed nothing.
* It chose which .stos files to flip by file modification time alone, so a migrated file restored with an old mtime
  would be flipped a second time. Nothing in the .stos file or its XML node records that the angle was already
  negated (the migration rewrites the file and its Checksum, CreationDate stays), so until such a marker exists the
  stage refuses, listing the files, instead of guessing.
"""
from __future__ import annotations

import datetime
import os
from typing import cast

import pytest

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

STOS_TEXT = "control.png\nmapped.png\n0\n0\n1 1 1 1\n1 1 1 1\nRigid2DTransform_double_2_2 vp 3 0.25 5 7 fp 3 0 0 0\n"

#: 2022-01-01, before the 2023-11-28 angle-convention change.
_OLD_TIME: float = datetime.datetime(2022, 1, 1).timestamp()
_OLD_CREATION_DATE: str = '2022-01-01 00:00:00'


def _make_volume(base: str, creation_date: str) -> tuple[str, str]:
    """A volume whose StosBrute32 group holds one rigid Brute transform 696 -> 695 last written in 2022."""
    path = os.path.join(base, 'vol')
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    for number in (695, 696):
        _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(number), 'Number')
        _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
        channel.UpdateOrAddChildByAttrib(FilterNode.Create('Leveled'), 'Name')
    _, group = block.GetOrCreateStosGroup('StosBrute32', 32)
    _, mapping = group.GetOrCreateSectionMapping(696)
    stos_name = StosGroupNode.GenerateStosFilenameFromParts(696, 695, 'TEM', 'Leveled', 'TEM', 'Leveled')
    node = TransformNode.Create('695', 'Brute', stos_name, {
        'ControlSectionNumber': '695', 'MappedSectionNumber': '696',
        'ControlChannelName': 'TEM', 'ControlFilterName': 'Leveled',
        'MappedChannelName': 'TEM', 'MappedFilterName': 'Leveled',
        'CreationDate': creation_date})
    mapping.append(node)
    os.makedirs(os.path.dirname(node.FullPath), exist_ok=True)
    with open(node.FullPath, 'w') as f:
        f.write(STOS_TEXT)
    stos_path = node.FullPath
    VolumeManager.Save(volume)
    os.utime(stos_path, (_OLD_TIME, _OLD_TIME))
    return path, stos_path


def _read(path: str) -> str:
    with open(path) as f:
        return f.read()


@pytest.mark.parametrize('group_args', [[], ['-StosGroup', '*'], ['-StosGroup', 'StosBrute32']])
def test_refuses_a_file_it_cannot_prove_unmigrated(tmp_path, group_args: list[str]) -> None:
    volume_dir, stos_path = _make_volume(str(tmp_path), _OLD_CREATION_DATE)

    with pytest.raises(Exception, match=os.path.basename(stos_path)):
        build.Execute([volume_dir, '-debug', 'RepairStosAngles', *group_args])

    assert _read(stos_path) == STOS_TEXT


def test_unknown_group_pattern_fails_listing_the_groups(tmp_path) -> None:
    volume_dir, stos_path = _make_volume(str(tmp_path), _OLD_CREATION_DATE)

    with pytest.raises(Exception, match='StosBrute32') as info:
        build.Execute([volume_dir, '-debug', 'RepairStosAngles', '-StosGroup', 'Brute32'])

    assert 'Brute32' in str(info.value)
    assert _read(stos_path) == STOS_TEXT


def test_transform_created_after_the_change_is_left_alone(tmp_path) -> None:
    """A node created after 2023-11-28 was written with the new convention, whatever its file's mtime says."""
    volume_dir, stos_path = _make_volume(str(tmp_path), '2024-03-01 00:00:00')

    build.Execute([volume_dir, '-debug', 'RepairStosAngles'])

    assert _read(stos_path) == STOS_TEXT
