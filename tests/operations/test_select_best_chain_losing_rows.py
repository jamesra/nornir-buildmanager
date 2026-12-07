"""SelectBestRegistrationChain keeps only the winning control of each mapped section.

Docs RC (2026-12-07, prod-1.7.35): after AlignSections -NumAdjacentSections 1 -> 2 the old FinalStosMap row stayed
as a candidate, lost, and was kept beside the new winner, so the section had two controls and SliceToVolume kept the
old placement through a damaged section. A losing row whose pair has a locked transform stays, with a warning.
"""
from __future__ import annotations

import importlib.util
import logging
import os
from typing import cast

import nornir_pools
import pytest

from nornir_buildmanager import build
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ImageNode,
    VolumeManager,
    XContainerElementWrapper,
)

_spec = importlib.util.spec_from_file_location(
    '_copy_stos_group_fixture', os.path.join(os.path.dirname(__file__), 'test_copy_stos_group.py'))
assert _spec is not None and _spec.loader is not None
_fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fixture)

SECTIONS = (695, 696, 697, 698)
PAIRS = ((696, 695), (697, 696), (697, 695), (698, 697), (698, 696))
# Lower ImageMagick mean wins: 697 -> 695 beats the old 697 -> 696; 698 -> 697 stays the winner.
MEANS = {(696, 695): 0.1, (697, 696): 0.5, (697, 695): 0.2, (698, 697): 0.1, (698, 696): 0.6}


class _Task:
    """Stands in for an ImageMagick task: returns the mean listed for its overlay image."""
    _mean: float

    def __init__(self, mean: float) -> None:
        self._mean = mean

    def wait_return(self) -> str:
        return str(self._mean)


class _Pool:
    """Stands in for the local machine pool; the task name is the overlay image's Path."""

    def add_process(self, name: str, *args: object, **kwargs: object) -> _Task:
        mapped, control = (int(s) for s in os.path.splitext(os.path.basename(name))[0].split('-'))
        return _Task(MEANS[(mapped, control)])


def _make_volume(base: str, final_rows: tuple[tuple[int, int], ...]) -> str:
    """Sections 695-698; candidates grew to two neighbours; FinalStosMap holds ``final_rows`` as (mapped, control)."""
    path = os.path.join(base, 'vol')
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    for number in SECTIONS:
        _fixture._section(block, number)
    _, group = block.GetOrCreateStosGroup('StosBrute32', 32)
    potential = block.GetOrCreateStosMap('PotentialRegistrationChain')
    potential.CenterSection = 695
    for mapped, control in PAIRS:
        _fixture._transform(group, mapped, control)
        (transform,) = group.TransformsForMapping(mapped, control)
        with open(transform.FullPath, 'w') as f:  # distinct checksum per pair, so each overlay matches one transform
            f.write(_fixture.STOS_TEXT.replace('vp 3 0 0 0', f'vp 3 0 {mapped} {control}'))
        transform.attrib.pop('Checksum', None)
        image_path = os.path.join(os.path.dirname(transform.FullPath), f"{mapped}-{control}.png")
        with open(image_path, 'wb') as f:
            f.write(b'png')
        group.GetSectionMapping(mapped).append(
            ImageNode.Create(os.path.basename(image_path), attrib={'InputTransformChecksum': transform.Checksum}))
        potential.AddMapping(control, mapped)

    final = block.GetOrCreateStosMap('FinalStosMap')
    final.CenterSection = 695
    for mapped, control in final_rows:
        final.AddMapping(control, mapped)
    VolumeManager.Save(volume)
    return path


def _final_mappings(volume_dir: str) -> dict[int, set[int]]:
    volume = VolumeManager.Load(volume_dir)
    stos_map = volume.find("Block/StosMap[@Name='FinalStosMap']")
    return {int(m.Control): set(m.Mapped) for m in stos_map.Mappings}


def _select_best(volume_dir: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nornir_pools, 'GetLocalMachinePool', lambda *a, **k: _Pool())
    build.Execute([volume_dir, '-debug', 'SelectBestRegistrationChain', '-StosGroup', 'StosBrute',
                   '-Downsample', '32', '-InputStosMap', 'PotentialRegistrationChain',
                   '-OutputStosMap', 'FinalStosMap'])


# The map one adjacent section built, and the two-control map 1.7.35 left after the candidates grew.
@pytest.mark.parametrize('final_rows', [((696, 695), (697, 696), (698, 697)),
                                        ((696, 695), (697, 696), (697, 695), (698, 697))])
def test_losing_row_is_removed_when_a_new_control_wins(tmp_path, caplog, monkeypatch,
                                                       final_rows: tuple[tuple[int, int], ...]) -> None:
    volume_dir = _make_volume(str(tmp_path), final_rows)

    with caplog.at_level(logging.INFO):
        _select_best(volume_dir, monkeypatch)

    assert _final_mappings(volume_dir) == {695: {696, 697}, 697: {698}}
    removed = [r for r in caplog.records if r.levelno == logging.INFO and '697 -> 696' in r.getMessage()
               and 'lost' in r.getMessage()]
    assert removed, "an INFO line must name the removed 697 -> 696 row"


def test_locked_losing_row_stays_with_a_warning(tmp_path, caplog, monkeypatch) -> None:
    volume_dir = _make_volume(str(tmp_path), ((696, 695), (697, 696), (698, 697)))
    volume = VolumeManager.Load(volume_dir)
    (transform,) = volume.find('Block').GetStosGroup('StosBrute32', 32).TransformsForMapping(697, 696)
    transform.Locked = True
    VolumeManager.Save(volume)

    with caplog.at_level(logging.INFO):
        _select_best(volume_dir, monkeypatch)

    assert _final_mappings(volume_dir) == {695: {696, 697}, 696: {697}, 697: {698}}
    warned = [r for r in caplog.records if r.levelno == logging.WARNING and '697 -> 696' in r.getMessage()
              and 'locked' in r.getMessage().lower()]
    assert warned, "a WARNING must say the locked 697 -> 696 row was kept"
