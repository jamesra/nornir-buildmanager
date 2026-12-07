"""Pipelines that take a stos group by name fail, listing the existing groups, when it does not exist.

Docs RC (2026-12-06, prod-1.7.34): ``AddStos -StosGroup Imported`` without the group printed
"No stos group found with name Imported32" and exited 0.
"""
from __future__ import annotations

import importlib.util
import os

import pytest

from nornir_buildmanager import build
from nornir_buildmanager.exceptions import NornirUserException
from nornir_buildmanager.pipelinemanager import PipelineError
from nornir_buildmanager.volumemanager import VolumeManager

_spec = importlib.util.spec_from_file_location(
    '_copy_stos_group_fixture', os.path.join(os.path.dirname(__file__), 'test_copy_stos_group.py'))
assert _spec is not None and _spec.loader is not None
_fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fixture)
make_volume = _fixture.make_volume
STOS_TEXT = _fixture.STOS_TEXT


def _group_names(volume_dir: str) -> set[str]:
    volume = VolumeManager.Load(volume_dir)
    return {sg.Name for sg in volume.find('Block').StosGroups}


def test_add_stos_to_missing_group_fails(tmp_path) -> None:
    volume_dir = make_volume(str(tmp_path))
    stos_path = os.path.join(str(tmp_path), 'outside.stos')
    with open(stos_path, 'w') as f:
        f.write(STOS_TEXT)

    with pytest.raises(NornirUserException) as excinfo:
        build.Execute([volume_dir, '-debug', 'AddStos', '-File', stos_path, '-StosGroup', 'Imported',
                       '-ControlSection', '695', '-ControlChannel', 'TEM', '-ControlFilter', 'Leveled',
                       '-ControlDownsample', '32', '-MappedSection', '696', '-MappedChannel', 'TEM',
                       '-MappedFilter', 'Leveled', '-MappedDownsample', '32', '-Type', 'Grid'])

    message = str(excinfo.value)
    assert 'Imported32' in message
    assert 'Grid32 (-Downsample 32)' in message
    assert _group_names(volume_dir) == {'Grid32'}


def test_list_group_section_mappings_of_missing_group_fails(tmp_path) -> None:
    volume_dir = make_volume(str(tmp_path))

    with pytest.raises(NornirUserException, match=r'Grid16.*Grid32 \(-Downsample 32\)'):
        build.Execute([volume_dir, '-debug', 'ListGroupSectionMappings', '-StosGroup', 'Grid', '-Downsample', '16'])


@pytest.mark.parametrize('args', [
    ['ScaleVolumeTransforms', '-InputGroup', 'Gird', '-InputDownsample', '32', '-OutputDownsample', '16'],
    ['LinearizeVolume', '-InputGroup', 'Gird', '-InputDownsample', '32', '-OutputGroup', 'Linear'],
    ['MosaicToVolume', '-InputGroup', 'Gird', '-InputDownsample', '32', '-InputMap', 'FinalStosMap'],
    ['SliceToVolume', '-InputGroup', 'Gird', '-Downsample', '32', '-InputMap', 'FinalStosMap'],
    ['VolumeImage', '-InputGroup', 'Gird', '-InputDownsample', '32'],
])
def test_xml_stos_group_select_of_missing_group_fails(tmp_path, args: list[str]) -> None:
    volume_dir = make_volume(str(tmp_path))
    volume = VolumeManager.Load(volume_dir)
    volume.find('Block').GetOrCreateStosMap('FinalStosMap').AddMapping(695, 696)
    VolumeManager.Save(volume)

    with pytest.raises(Exception) as excinfo:
        build.Execute([volume_dir, '-debug', *args])

    # Inside the Block Iterate the PipelineError is rethrown; it is the root cause.
    error: BaseException = excinfo.value
    while error.__cause__ is not None:
        error = error.__cause__
    assert isinstance(error, PipelineError)
    assert "StosGroup[@Name='Gird32']" in str(error)
    assert 'Existing StosGroup: Grid32' in str(error)

    assert _group_names(volume_dir) == {'Grid32'}
