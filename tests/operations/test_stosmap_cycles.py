"""AddToStosMap refuses unknown sections and cycles; SelectBestRegistrationChain never outputs a cycle.

Docs RC (2026-12-06, prod-1.7.34): ``AddToStosMap -ControlSection 695 -MappedSection 999`` added a section the
block does not have, ``AddToStosMap -ControlSection 696 -MappedSection 695`` next to 695 <- 696 made a cycle, and
SelectBestRegistrationChain kept that cycle in FinalStosMap.
"""
from __future__ import annotations

import logging
import os
from typing import cast

import pytest

from nornir_buildmanager import build
from nornir_buildmanager.exceptions import NornirUserException
from nornir_buildmanager.operations import block as block_ops
from nornir_buildmanager.operations import stosmap as stosmap_ops
from nornir_buildmanager.volumemanager import (
    BlockNode,
    SectionNode,
    StosMapNode,
    VolumeManager,
    XContainerElementWrapper,
)


def _make_volume(base: str, sections: tuple[int, ...] = (694, 695, 696)) -> str:
    """A volume whose TEM block has *sections* and FinalStosMap 695 <- 696."""
    path = os.path.join(base, 'vol')
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    for number in sections:
        block.UpdateOrAddChildByAttrib(SectionNode.Create(number), 'Number')
    block.GetOrCreateStosMap('FinalStosMap').AddMapping(695, 696)
    VolumeManager.Save(volume)
    return path


def _mappings(volume_dir: str) -> dict[int, set[int]]:
    volume = VolumeManager.Load(volume_dir)
    stos_map = volume.find("Block/StosMap[@Name='FinalStosMap']")
    return {int(m.Control): set(m.Mapped) for m in stos_map.Mappings}


def _add(volume_dir: str, control: int, mapped: int) -> None:
    build.Execute([volume_dir, '-debug', 'AddToStosMap', '-Name', 'FinalStosMap',
                   '-ControlSection', str(control), '-MappedSection', str(mapped)])


@pytest.mark.parametrize('control, mapped', [(695, 999), (999, 695)])
def test_add_to_stos_map_refuses_a_missing_section(tmp_path, control: int, mapped: int) -> None:
    volume_dir = _make_volume(str(tmp_path))

    with pytest.raises(NornirUserException, match='999'):
        _add(volume_dir, control, mapped)

    assert _mappings(volume_dir) == {695: {696}}


@pytest.mark.parametrize('control, mapped', [(696, 695), (695, 695)])
def test_add_to_stos_map_refuses_a_cycle(tmp_path, control: int, mapped: int) -> None:
    volume_dir = _make_volume(str(tmp_path))

    with pytest.raises(NornirUserException, match='cycle'):
        _add(volume_dir, control, mapped)

    assert _mappings(volume_dir) == {695: {696}}


def test_add_to_stos_map_refuses_a_longer_cycle(tmp_path) -> None:
    volume_dir = _make_volume(str(tmp_path))
    _add(volume_dir, 694, 695)

    with pytest.raises(NornirUserException, match='694 <- 695 <- 696 <- 694'):
        _add(volume_dir, 696, 694)

    assert _mappings(volume_dir) == {694: {695}, 695: {696}}


def test_add_to_stos_map_accepts_a_second_control(tmp_path) -> None:
    volume_dir = _make_volume(str(tmp_path))

    _add(volume_dir, 694, 696)

    assert _mappings(volume_dir) == {694: {696}, 695: {696}}


def test_find_cycle() -> None:
    stos_map = StosMapNode.Create('m')
    stos_map.AddMapping(695, 696)
    assert stos_map.FindCycle() is None
    assert stos_map.FindCycle((696, 695)) == [695, 696, 695]
    stos_map.AddMapping(696, 695)
    cycle = stos_map.FindCycle()
    assert cycle is not None and set(cycle) == {695, 696} and cycle[0] == cycle[-1]


def _select_best(input_map: StosMapNode, output_map: StosMapNode | None) -> None:
    """Run SelectBestRegistrationChain's checks on a block holding the two maps (no transforms needed)."""
    block = BlockNode.Create('TEM')
    block.append(input_map)
    if output_map is not None:
        block.append(output_map)
    group = block.GetOrCreateStosGroup('StosBrute64', 64)[1]
    for _ in block_ops.SelectBestRegistrationChain(Parameters={}, InputGroupNode=group, InputStosMapNode=input_map,
                                                    OutputStosMapName='FinalStosMap',
                                                    Logger=logging.getLogger(__name__)):
        pass


def test_select_best_fails_on_a_cycle_in_the_input_map() -> None:
    input_map = StosMapNode.Create('PotentialRegistrationChain', CenterSection='695')
    input_map.AddMapping(695, 696)
    input_map.AddMapping(696, 695)

    with pytest.raises(NornirUserException, match=r'PotentialRegistrationChain.*cycle'):
        _select_best(input_map, None)


def test_select_best_fails_on_a_cycle_left_in_the_output_map() -> None:
    input_map = StosMapNode.Create('PotentialRegistrationChain', CenterSection='695')
    input_map.AddMapping(695, 696)
    output_map = StosMapNode.Create('FinalStosMap', CenterSection='695')
    output_map.AddMapping(695, 696)
    output_map.AddMapping(696, 695)

    with pytest.raises(NornirUserException, match=r'FinalStosMap.*cycle'):
        _select_best(input_map, output_map)


def _block_with_damaged_694() -> BlockNode:
    """A TEM block with sections 694-696, FinalStosMap 695 <- 696, and 694 in NonStosSectionNumbers."""
    block = BlockNode.Create('TEM')
    for number in (694, 695, 696):
        block.UpdateOrAddChildByAttrib(SectionNode.Create(number), 'Number')
    block.GetOrCreateStosMap('FinalStosMap').AddMapping(695, 696)
    block.NonStosSectionNumbers = frozenset({694})
    return block


def test_add_to_stos_map_warns_on_a_damaged_control(caplog) -> None:
    """Docs RC round 41 (2026-12-07): a NonStos control was added silently; TEMAlign removes it later."""
    block = _block_with_damaged_694()

    with caplog.at_level(logging.WARNING, logger='nornir_buildmanager.operations.stosmap'):
        stosmap_ops.AddMapping(block, 'FinalStosMap', 694, 695)

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert '694' in warnings[0].getMessage() and 'TEMAlign' in warnings[0].getMessage()
    mappings = {int(m.Control): set(m.Mapped) for m in block.GetStosMap('FinalStosMap').Mappings}
    assert mappings == {694: {695}, 695: {696}}


def test_add_to_stos_map_does_not_warn_on_a_good_control(caplog) -> None:
    block = _block_with_damaged_694()

    with caplog.at_level(logging.WARNING, logger='nornir_buildmanager.operations.stosmap'):
        stosmap_ops.AddMapping(block, 'FinalStosMap', 696, 694)

    assert not [r for r in caplog.records if r.levelno == logging.WARNING]
