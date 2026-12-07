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


def _temalign_chain(volume_dir: str, *align_args: str) -> list[str]:
    """TEMAlign's alignment steps (scripts/TEMAlign.sh), AlignSections through SliceToVolume, as one chain."""
    return [volume_dir, '-debug',
            'AlignSections', '-NumAdjacentSections', '1', '-Filters', 'Leveled', '-Downsample', '64', '-Channels',
            'TEM', *align_args,
            '--then', 'AssembleStosOverlays', '-StosGroup', 'StosBrute', '-Downsample', '64', '-StosMap',
            'PotentialRegistrationChain',
            '--then', 'SelectBestRegistrationChain', '-StosGroup', 'StosBrute', '-Downsample', '64', '-InputStosMap',
            'PotentialRegistrationChain', '-OutputStosMap', 'FinalStosMap',
            '--then', 'RefineSectionAlignment', '-InputGroup', 'StosBrute', '-InputDownsample', '64', '-OutputGroup',
            'Grid', '-OutputDownsample', '32', '-Filters', 'Leveled',
            '--then', 'SliceToVolume', '-Downsample', '32', '-InputGroup', 'Grid', '-OutputGroup', 'SliceToVolume',
            '-NoLinearBlend']


def test_temalign_chain_with_a_center_past_the_last_section_stops_at_align_sections(tmp_path) -> None:
    # Docs RC, prod-1.7.36: -Center 700 on sections 690-698 built the volume toward 698 and exited 0.
    volume_dir = _make_volume(str(tmp_path))

    with pytest.raises(NornirUserException, match="Center section 700 does not exist.*699 below, none above"):
        build.Execute(_temalign_chain(volume_dir, '-Center', '700'))

    volume = VolumeManager.Load(volume_dir)
    assert volume.find("Block/StosMap") is None
    assert volume.find("Block/StosGroup") is None


def test_temalign_chain_on_a_map_saved_with_an_unknown_center_stops(tmp_path) -> None:
    """A volume 1.7.36 aligned with -Center 700: rerunning without -Center refuses the saved center."""
    volume_dir = _make_volume(str(tmp_path))
    volume = VolumeManager.Load(volume_dir)
    block = volume.find('Block')
    for name in ('PotentialRegistrationChain', 'FinalStosMap'):
        saved = block.GetOrCreateStosMap(name)
        saved.CenterSection = 700
        saved.AddMapping(699, 698)
    VolumeManager.Save(volume)

    with pytest.raises(NornirUserException,
                       match="StosMap PotentialRegistrationChain's saved center 700 does not exist"):
        build.Execute(_temalign_chain(volume_dir))

    volume = VolumeManager.Load(volume_dir)
    assert volume.find("Block/StosGroup") is None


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
