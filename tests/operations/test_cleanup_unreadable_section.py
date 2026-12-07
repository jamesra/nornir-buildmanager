"""Cleanup refuses to run when a section's VolumeData.xml is missing or unparseable, and changes nothing.

Docs RC, prod-1.7.34 tutorial volume (2026-12-06): with ``TEM/0696/VolumeData.xml`` moved aside, Cleanup removed
the section's link and then every stos entry naming section 696 from every StosGroup ("Removed stos file for
missing filters", six entries). Text after the closing tag of that file dropped the section the same way. The
registrations were intact; only metadata could not be read.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Iterator
from typing import cast

import pytest

from nornir_buildmanager import build
from nornir_buildmanager.exceptions import NornirRethrownException, NornirUserException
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


def _make_volume(base: str) -> str:
    """Sections 1-3 with a Leveled filter, and 2->1, 3->2 transforms in two stos groups."""
    path = os.path.join(base, 'vol')
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    for number in (1, 2, 3):
        _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(number), 'Number')
        _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
        channel.UpdateOrAddChildByAttrib(FilterNode.Create('Leveled'), 'Name')

    for name, downsample in (('Grid', 32), ('StosBrute', 64)):
        _, group = block.GetOrCreateStosGroup(f'{name}{downsample}', downsample)
        for mapped, control in ((2, 1), (3, 2)):
            _, mapping = group.GetOrCreateSectionMapping(mapped)
            stos_path = StosGroupNode.GenerateStosFilenameFromParts(mapped, control, 'TEM', 'Leveled', 'TEM',
                                                                    'Leveled')
            node = TransformNode.Create(str(control), name, stos_path, {
                'ControlSectionNumber': str(control), 'MappedSectionNumber': str(mapped),
                'ControlChannelName': 'TEM', 'ControlFilterName': 'Leveled',
                'MappedChannelName': 'TEM', 'MappedFilterName': 'Leveled'})
            mapping.append(node)
            os.makedirs(os.path.dirname(node.FullPath), exist_ok=True)
            with open(node.FullPath, 'w') as f:
                f.write(STOS_TEXT)
    VolumeManager.Save(volume)
    return path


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


def _transform_count(volume_dir: str) -> int:
    volume = VolumeManager.Load(volume_dir)
    return len(list(volume.findall('Block/StosGroup/SectionMappings/Transform')))


@pytest.fixture
def volume_dir() -> Iterator[str]:
    base = tempfile.mkdtemp(prefix='nornir_cleanup_unreadable_')
    yield _make_volume(base)
    shutil.rmtree(base, ignore_errors=True)


def test_cleanup_keeps_everything_when_healthy(volume_dir: str) -> None:
    build.Execute([volume_dir, '-debug', 'Cleanup'])
    assert _transform_count(volume_dir) == 4


@pytest.mark.parametrize('sections', [None, '1'])
def test_cleanup_refuses_missing_section_xml(volume_dir: str, sections: str | None) -> None:
    xml = os.path.join(volume_dir, 'TEM', '0002', 'VolumeData.xml')
    os.remove(xml)
    before = _snapshot(volume_dir)

    args = [volume_dir, '-debug', 'Cleanup'] + (['-Sections', sections] if sections else [])
    with pytest.raises(NornirUserException) as raised:
        build.Execute(args)

    message = str(raised.value)
    assert xml in message
    assert 'missing' in message
    assert _snapshot(volume_dir) == before


def test_cleanup_refuses_trailing_text_and_names_repairxml(volume_dir: str) -> None:
    xml = os.path.join(volume_dir, 'TEM', '0002', 'VolumeData.xml')
    with open(xml, 'ab') as f:
        f.write(b'ion>\n')
    before = _snapshot(volume_dir)

    with pytest.raises(NornirUserException) as raised:
        build.Execute([volume_dir, '-debug', 'Cleanup'])

    message = str(raised.value)
    assert xml in message
    assert 'RepairXML' in message
    assert _snapshot(volume_dir) == before


def test_cleanup_refuses_without_debug_and_changes_nothing(volume_dir: str) -> None:
    # Without -debug the pipeline wraps stage exceptions; the volume must still be left as it was.
    os.remove(os.path.join(volume_dir, 'TEM', '0003', 'VolumeData.xml'))
    before = _snapshot(volume_dir)

    with pytest.raises(NornirRethrownException):
        build.Execute([volume_dir, 'Cleanup'])

    assert _snapshot(volume_dir) == before
