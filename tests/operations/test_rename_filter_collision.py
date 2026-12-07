"""RenameFilter refuses a new name that is already taken, before it changes anything.

Docs RC, prod-1.7.34 tutorial volume (2026-12-06): ``RenameFilter -InputFilter Blob -OutputFilter Mask`` logged
"Not moving ... Mask already exists" and exited 0, but had already renamed the Blob filter to Mask (two filters
named Mask in the channel), renamed Blob's images to ``*_Mask.png`` and renamed the StosBrute64 .stos.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Iterator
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


def _make_volume(base: str, filters: dict[int, list[str]]) -> tuple[str, XContainerElementWrapper]:
    """A one-block volume whose sections hold the named TEM filters and a Blob 2->1 stos transform."""
    path = os.path.join(base, 'vol')
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    for number, names in filters.items():
        _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(number), 'Number')
        _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
        for name in names:
            _, filter_node = channel.UpdateOrAddChildByAttrib(FilterNode.Create(name), 'Name')
            os.makedirs(filter_node.FullPath, exist_ok=True)
            with open(os.path.join(filter_node.FullPath, 'marker.txt'), 'w') as f:
                f.write(name)

    _, group = block.GetOrCreateStosGroup('StosBrute64', 64)
    _, mapping = group.GetOrCreateSectionMapping(2)
    stos_path = StosGroupNode.GenerateStosFilenameFromParts(2, 1, 'TEM', 'Blob', 'TEM', 'Blob')
    node = TransformNode.Create('1', 'Brute', stos_path, {
        'ControlSectionNumber': '1', 'MappedSectionNumber': '2',
        'ControlChannelName': 'TEM', 'ControlFilterName': 'Blob',
        'MappedChannelName': 'TEM', 'MappedFilterName': 'Blob'})
    mapping.append(node)
    os.makedirs(os.path.dirname(node.FullPath), exist_ok=True)
    with open(node.FullPath, 'w') as f:
        f.write(STOS_TEXT)
    VolumeManager.Save(volume)
    return path, volume


def _snapshot(volume_dir: str) -> dict[str, bytes]:
    """Every file under the volume (except the run's logs and timings) and its bytes."""
    files: dict[str, bytes] = {}
    for root, dirs, names in os.walk(volume_dir):
        dirs[:] = [d for d in dirs if not (root == volume_dir and d == 'logs')]
        for name in names:
            if root == volume_dir and name in ('StageTimings.json', 'Timing.txt'):
                continue
            full = os.path.join(root, name)
            with open(full, 'rb') as f:
                files[os.path.relpath(full, volume_dir)] = f.read()
    return files


@pytest.fixture
def base() -> Iterator[str]:
    path = tempfile.mkdtemp(prefix='nornir_rename_filter_collision_')
    yield path
    shutil.rmtree(path, ignore_errors=True)


def test_rename_onto_existing_filter_changes_nothing(base: str) -> None:
    volume_dir, _ = _make_volume(base, {1: ['Blob', 'Mask'], 2: ['Blob', 'Mask']})
    before = _snapshot(volume_dir)

    with pytest.raises(NornirUserException, match='Mask'):
        build.Execute([volume_dir, '-debug', 'RenameFilter', '-InputFilter', 'Blob', '-OutputFilter', 'Mask'])

    assert _snapshot(volume_dir) == before


def test_rename_onto_existing_folder_changes_nothing(base: str) -> None:
    # Section 2 has no Mask filter in its metadata, but a non-empty Mask folder sits beside Blob on disk.
    volume_dir, _ = _make_volume(base, {1: ['Blob'], 2: ['Blob']})
    stray = os.path.join(volume_dir, 'TEM', '0002', 'TEM', 'Mask')
    os.makedirs(stray)
    with open(os.path.join(stray, 'keep.txt'), 'w') as f:
        f.write('someone else')
    before = _snapshot(volume_dir)

    with pytest.raises(NornirUserException, match='Mask'):
        build.Execute([volume_dir, '-debug', 'RenameFilter', '-InputFilter', 'Blob', '-OutputFilter', 'Mask'])

    assert _snapshot(volume_dir) == before


def test_rename_into_name_held_by_other_sections_still_works(base: str) -> None:
    # Section 2 was re-imported straight into Mask and has no Blob: not a collision (test_rename_filter_stos).
    volume_dir, _ = _make_volume(base, {1: ['Blob'], 2: ['Mask']})

    build.Execute([volume_dir, '-debug', 'RenameFilter', '-InputFilter', 'Blob', '-OutputFilter', 'Mask'])

    volume = VolumeManager.Load(volume_dir)
    names = sorted(f.Name for f in volume.findall('Block/Section/Channel/Filter'))
    assert names == ['Mask', 'Mask']
    assert os.path.isfile(os.path.join(volume_dir, 'TEM', '0001', 'TEM', 'Mask', 'marker.txt'))
