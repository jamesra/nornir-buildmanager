"""AlignSections refuses a -Center that is not a section, naming the nearest sections below and above.

Docs RC (2026-12-07, prod-1.7.35): -Center 700 was saved as the StosMap center while the registration tree was built
toward the nearest section, and the next stage failed with a cycle.
"""
from __future__ import annotations

import importlib.util
import os
from typing import cast

import pytest

from nornir_buildmanager import build
from nornir_buildmanager.exceptions import NornirUserException
from nornir_buildmanager.operations import stosmap
from nornir_buildmanager.volumemanager import (
    BlockNode,
    VolumeManager,
    XContainerElementWrapper,
)

_spec = importlib.util.spec_from_file_location(
    '_copy_stos_group_fixture', os.path.join(os.path.dirname(__file__), 'test_copy_stos_group.py'))
assert _spec is not None and _spec.loader is not None
_fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fixture)

SECTIONS = (695, 696, 698, 699)


def _make_volume(base: str) -> str:
    """Sections 695, 696, 698 and 699 (697 is missing); no StosMap yet."""
    path = os.path.join(base, 'vol')
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    for number in SECTIONS:
        _fixture._section(block, number)
    VolumeManager.Save(volume)
    return path


@pytest.mark.parametrize('center, nearest', [(700, '699 below, none above'), (697, '696 below, 698 above'),
                                             (10, 'none below, 695 above')])
def test_unknown_center_is_refused_before_the_map_is_created(tmp_path, center: int, nearest: str) -> None:
    volume_dir = _make_volume(str(tmp_path))

    with pytest.raises(NornirUserException) as excinfo:
        build.Execute([volume_dir, '-debug', 'AlignSections', '-Downsample', '32', '-Center', str(center)])

    message = str(excinfo.value)
    assert f"Center section {center} does not exist" in message
    assert nearest in message
    volume = VolumeManager.Load(volume_dir)
    assert volume.find("Block/StosMap") is None


def test_set_center_refuses_an_unknown_section(tmp_path) -> None:
    volume = VolumeManager.Load(_make_volume(str(tmp_path)))
    block = volume.find('Block')
    stos_map = block.GetOrCreateStosMap('FinalStosMap')
    stos_map.CenterSection = 695

    with pytest.raises(NornirUserException, match='698 above'):
        stosmap.SetCenter(block, 'FinalStosMap', 697)
    assert stos_map.CenterSection == 695

    stosmap.SetCenter(block, 'FinalStosMap', 698)
    assert stos_map.CenterSection == 698
