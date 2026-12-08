"""SelectBestRegistrationChain removes FinalStosMap rows whose mapped section left the input map.

Docs RC (2026-12-06, prod-1.7.35 tutorial capture): a section dropped from PotentialRegistrationChain kept its
FinalStosMap row, so SliceToVolume later stopped with "no transform in Grid16" for a pair nothing registers any more.
A row whose pair has a locked transform stays, with a warning. A row whose mapped section has no channel the input
StosGroup registers (a CMP section in a TEMAlign volume) stays too.
"""
from __future__ import annotations

import importlib.util
import logging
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

_spec = importlib.util.spec_from_file_location(
    '_copy_stos_group_fixture', os.path.join(os.path.dirname(__file__), 'test_copy_stos_group.py'))
assert _spec is not None and _spec.loader is not None
_fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fixture)

SECTIONS = (695, 696, 697, 698)


def _make_volume(base: str) -> str:
    """Sections 695-698; StosBrute32 holds 696->695 and 697->696; FinalStosMap also maps 698 onto 697."""
    path = os.path.join(base, 'vol')
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    for number in SECTIONS:
        _fixture._section(block, number)
    _, group = block.GetOrCreateStosGroup('StosBrute32', 32)
    _fixture._transform(group, 696, 695)
    _fixture._transform(group, 697, 696)
    _fixture._transform(group, 698, 697)

    potential = block.GetOrCreateStosMap('PotentialRegistrationChain')
    potential.CenterSection = 695
    potential.AddMapping(695, 696)
    potential.AddMapping(696, 697)

    final = block.GetOrCreateStosMap('FinalStosMap')
    final.CenterSection = 695
    final.AddMapping(695, 696)
    final.AddMapping(696, 697)
    final.AddMapping(697, 698)
    VolumeManager.Save(volume)
    return path


def _final_mappings(volume_dir: str) -> dict[int, set[int]]:
    volume = VolumeManager.Load(volume_dir)
    stos_map = volume.find("Block/StosMap[@Name='FinalStosMap']")
    return {int(m.Control): set(m.Mapped) for m in stos_map.Mappings}


def _select_best(volume_dir: str) -> None:
    build.Execute([volume_dir, '-debug', 'SelectBestRegistrationChain', '-StosGroup', 'StosBrute',
                   '-Downsample', '32', '-InputStosMap', 'PotentialRegistrationChain',
                   '-OutputStosMap', 'FinalStosMap'])


def test_row_of_a_section_dropped_from_the_input_map_is_removed(tmp_path, caplog) -> None:
    volume_dir = _make_volume(str(tmp_path))

    with caplog.at_level(logging.INFO):
        _select_best(volume_dir)

    assert _final_mappings(volume_dir) == {695: {696}, 696: {697}}
    removed = [r for r in caplog.records if r.levelno == logging.INFO and '698' in r.getMessage()
               and 'PotentialRegistrationChain' in r.getMessage()]
    assert removed, "an INFO line must name the removed 698 -> 697 row"


def test_locked_row_of_a_dropped_section_stays_with_a_warning(tmp_path, caplog) -> None:
    volume_dir = _make_volume(str(tmp_path))
    volume = VolumeManager.Load(volume_dir)
    transform = volume.find("Block/StosGroup[@Name='StosBrute32']/SectionMappings[@MappedSectionNumber='698']/Transform")
    transform.Locked = True
    VolumeManager.Save(volume)

    with caplog.at_level(logging.INFO):
        _select_best(volume_dir)

    assert _final_mappings(volume_dir) == {695: {696}, 696: {697}, 697: {698}}
    warned = [r for r in caplog.records if r.levelno == logging.WARNING and '698' in r.getMessage()
              and 'locked' in r.getMessage().lower()]
    assert warned, "a WARNING must say the locked 698 -> 697 row was kept"


CMP_SECTION = 699


def _add_cmp_section(volume_dir: str, with_transform: bool) -> None:
    """Add CMP section 699 (only a Glycine channel) and its FinalStosMap row 699 -> 698, as AddToStosMap does.

    With ``with_transform`` the pair also has a Glycine-onto-TEM transform in StosGroup CMP16, as AddStos makes it.
    """
    volume = VolumeManager.Load(volume_dir)
    block = volume.find("Block[@Name='TEM']")
    _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(CMP_SECTION), 'Number')
    _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('Glycine'), 'Name')
    channel.UpdateOrAddChildByAttrib(FilterNode.Create('ShadingCorrected'), 'Name')
    if with_transform:
        _, group = block.GetOrCreateStosGroup('CMP16', 16)
        _, mapping = group.GetOrCreateSectionMapping(CMP_SECTION)
        path = StosGroupNode.GenerateStosFilenameFromParts(CMP_SECTION, 698, 'TEM', 'Leveled', 'Glycine',
                                                           'ShadingCorrected')
        node = TransformNode.Create('698', 'Grid', path, {
            'ControlSectionNumber': '698', 'MappedSectionNumber': str(CMP_SECTION),
            'ControlChannelName': 'TEM', 'ControlFilterName': 'Leveled',
            'MappedChannelName': 'Glycine', 'MappedFilterName': 'ShadingCorrected'})
        mapping.append(node)
        os.makedirs(os.path.dirname(node.FullPath), exist_ok=True)
        with open(node.FullPath, 'w') as f:
            f.write(_fixture.STOS_TEXT)
    block.find("StosMap[@Name='FinalStosMap']").AddMapping(698, CMP_SECTION)
    VolumeManager.Save(volume)


@pytest.mark.parametrize('with_transform', [True, False], ids=['transform', 'section-channels'])
def test_row_of_a_cmp_section_survives_reselecting_the_chain(tmp_path, caplog, with_transform: bool) -> None:
    """TEMAlign registers TEM only; a CMP section is never in PotentialRegistrationChain, and its row stays
    (James, review q001233). The dropped TEM section 698 is still removed."""
    volume_dir = _make_volume(str(tmp_path))
    _add_cmp_section(volume_dir, with_transform)

    with caplog.at_level(logging.INFO):
        _select_best(volume_dir)

    assert _final_mappings(volume_dir) == {695: {696}, 696: {697}, 698: {CMP_SECTION}}
    kept = [r for r in caplog.records if r.levelno == logging.INFO and f'section {CMP_SECTION} has no TEM channel'
            in r.getMessage() and 'not part of this registration' in r.getMessage()]
    assert len(kept) == 1, "one INFO line must name the kept CMP row"
    removed = [r for r in caplog.records if r.levelno == logging.INFO and 'Removed' in r.getMessage()
               and '698 -> 697' in r.getMessage()]
    assert removed, "the dropped TEM section's row must still be removed"


@pytest.mark.parametrize('rerun', [1, 2])
def test_rows_still_in_the_input_map_are_kept(tmp_path, rerun: int) -> None:
    volume_dir = _make_volume(str(tmp_path))
    for _ in range(rerun):
        _select_best(volume_dir)

    final = _final_mappings(volume_dir)
    assert final[695] == {696} and final[696] == {697}
