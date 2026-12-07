"""A stos group transform whose .stos file was deleted: listed as MISSING FILE, rebuilt by the next registration.

Docs RC (2026-12-06, prod-1.7.35 tutorial capture): ListGroupSectionMappings still listed a pair after its .stos
file was deleted. The listing reads metadata only; validation and the registration stages handle the missing file.
"""
from __future__ import annotations

import importlib.util
import os

from nornir_buildmanager import build
from nornir_buildmanager.operations import stosgroup_workers
from nornir_buildmanager.volumemanager import VolumeManager

_spec = importlib.util.spec_from_file_location(
    '_copy_stos_group_fixture', os.path.join(os.path.dirname(__file__), 'test_copy_stos_group.py'))
assert _spec is not None and _spec.loader is not None
_fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fixture)


def _stos_path(volume_dir: str) -> str:
    volume = VolumeManager.Load(volume_dir)
    return volume.find("Block/StosGroup[@Name='Grid32']/SectionMappings/Transform").FullPath


def _listing(volume_dir: str, capsys) -> list[str]:
    build.Execute([volume_dir, '-debug', 'ListGroupSectionMappings', '-StosGroup', 'Grid', '-Downsample', '32'])
    return [line for line in capsys.readouterr().out.splitlines() if line.split()[:1] == ['696']]


def test_listing_marks_a_transform_whose_stos_is_missing(tmp_path, capsys) -> None:
    volume_dir = _fixture.make_volume(str(tmp_path))
    (present,) = _listing(volume_dir, capsys)
    assert 'MISSING FILE' not in present

    os.remove(_stos_path(volume_dir))

    (missing,) = _listing(volume_dir, capsys)
    assert missing.split()[:7] == ['696', 'TEM', 'Leveled', '695', 'TEM', 'Leveled', 'Grid']
    assert 'MISSING FILE' in missing


def test_validation_removes_a_transform_whose_stos_is_missing(tmp_path) -> None:
    """Transforms written by the stages carry a Checksum; with the file gone, validation cleans the entry."""
    volume_dir = _fixture.make_volume(str(tmp_path))
    volume = VolumeManager.Load(volume_dir)
    mapping = volume.find("Block/StosGroup[@Name='Grid32']/SectionMappings")
    (transform,) = list(mapping.Transforms)
    transform.ResetChecksum()
    os.remove(transform.FullPath)

    mapping.CleanIfInvalid()

    assert list(mapping.Transforms) == []


def test_refine_rebuilds_a_pair_whose_output_stos_is_missing(tmp_path) -> None:
    snapshot = stosgroup_workers.RefineScanSnapshot(
        output_stos_path=str(tmp_path / 'missing.stos'), input_stos_path=str(tmp_path / 'in.stos'),
        input_checksum='x', input_transform_path=None, locked=True, has_input_transform_checksum_attr=True,
        stored_input_transform_checksum='x', manual_path=None, mapped_section=696, control_section=695,
        image_checks=())

    decision = stosgroup_workers.decide_stos_grid_refine_need(snapshot)

    assert decision.decision == stosgroup_workers.RefineScanDecision.REFINE
