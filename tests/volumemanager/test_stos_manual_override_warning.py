"""PathToManualTransform warns about Manual .stos files it ignores because of their name.

A hand fix is found only under the group-root file's basename. RC1_Crush Grid16 (2026-11-11): 91 hand fixes left
under the old filter's name after a rename were silently not used.
"""
from __future__ import annotations

import logging
import os
from unittest import mock

import pytest

from nornir_buildmanager.operations import block
from nornir_buildmanager.volumemanager import StosGroupNode, stosgroupnode

EXPECTED = StosGroupNode.GenerateStosFilenameFromParts(2, 1, 'TEM', 'Quantized', 'TEM', 'Quantized')
OLD_NAME = StosGroupNode.GenerateStosFilenameFromParts(2, 1, 'TEM', 'Raw8', 'TEM', 'Raw8')
OTHER_PAIR = StosGroupNode.GenerateStosFilenameFromParts(12, 1, 'TEM', 'Raw8', 'TEM', 'Raw8')
LOGGER = stosgroupnode.__name__ + '.PathToManualTransform'


@pytest.fixture
def group(tmp_path, monkeypatch: pytest.MonkeyPatch) -> StosGroupNode:
    manual_dir = tmp_path / 'Manual'
    manual_dir.mkdir()
    monkeypatch.setattr(StosGroupNode, 'ManualInputDirectory', property(lambda self: str(manual_dir)))
    monkeypatch.setattr(stosgroupnode, '_warned_misnamed_manual_transforms', set())
    monkeypatch.setattr(stosgroupnode, '_manual_folder_listings', {}, raising=False)
    return StosGroupNode.Create('Grid', 16)


@pytest.fixture
def listdir_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Paths passed to os.listdir (each one a NAS round trip on a volume)."""
    calls: list[str] = []
    real_listdir = os.listdir

    def counting_listdir(path='.'):
        calls.append(os.fspath(path))
        return real_listdir(path)

    monkeypatch.setattr(os, 'listdir', counting_listdir)
    return calls


def _touch(group: StosGroupNode, name: str) -> str:
    path = os.path.join(group.ManualInputDirectory, name)
    with open(path, 'w') as f:
        f.write('stos')
    return path


def _root(name: str) -> str:
    return os.path.join('volume', 'Grid16', name)


def test_misnamed_manual_for_the_pair_is_ignored_with_a_warning(group: StosGroupNode, caplog) -> None:
    ignored = _touch(group, OLD_NAME)
    _touch(group, OTHER_PAIR)

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert group.PathToManualTransform(_root(EXPECTED)) is None
        assert group.PathToManualTransform(_root(EXPECTED)) is None  # warned once per file

    warnings = [r.getMessage() for r in caplog.records if r.name == LOGGER]
    assert len(warnings) == 1, warnings
    assert ignored in warnings[0] and EXPECTED in warnings[0]
    assert OTHER_PAIR not in warnings[0]


def test_matching_manual_is_used_without_a_warning(group: StosGroupNode, caplog) -> None:
    expected = _touch(group, EXPECTED)
    _touch(group, OLD_NAME)

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert group.PathToManualTransform(_root(EXPECTED)) == expected

    assert not [r for r in caplog.records if r.name == LOGGER]


def test_manual_used_by_another_transform_of_the_group_is_not_reported(group: StosGroupNode, caplog) -> None:
    _touch(group, OLD_NAME)
    other = mock.Mock(Path=OLD_NAME)

    with mock.patch.object(StosGroupNode, 'findall', return_value=[other]), \
            caplog.at_level(logging.WARNING, logger=LOGGER):
        assert group.PathToManualTransform(_root(EXPECTED)) is None

    assert not [r for r in caplog.records if r.name == LOGGER]


def test_no_manual_directory(group: StosGroupNode, caplog) -> None:
    os.rmdir(group.ManualInputDirectory)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert group.PathToManualTransform(_root(EXPECTED)) is None
    assert not caplog.records


def test_manual_folder_is_listed_once_for_all_pairs_of_a_group(group: StosGroupNode, listdir_calls, caplog) -> None:
    """q001016: the warning lists the Manual folder once per process, not once per call."""
    ignored = _touch(group, OLD_NAME)
    pairs = [StosGroupNode.GenerateStosFilenameFromParts(m, m - 1, 'TEM', 'Quantized', 'TEM', 'Quantized')
             for m in range(2, 52)]

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        for name in pairs:
            assert group.PathToManualTransform(_root(name)) is None
            assert group.PathToManualTransform(_root(name)) is None

    assert len(listdir_calls) == 1, listdir_calls
    warnings = [r.getMessage() for r in caplog.records if r.name == LOGGER]
    assert len(warnings) == 1 and ignored in warnings[0], warnings


def test_manual_written_mid_process_is_found(group: StosGroupNode, listdir_calls) -> None:
    """The listing cache only feeds the warning: a Manual file saved after the folder was listed is still used."""
    assert group.PathToManualTransform(_root(EXPECTED)) is None
    expected = _touch(group, EXPECTED)
    assert group.PathToManualTransform(_root(EXPECTED)) == expected
    assert len(listdir_calls) == 1, listdir_calls


def test_rename_by_this_process_refreshes_the_listing(group: StosGroupNode, listdir_calls, caplog) -> None:
    """A Manual file this process renames is seen under its new name by the next warning check."""
    _touch(group, OLD_NAME)
    renamed = StosGroupNode.GenerateStosFilenameFromParts(2, 1, 'TEM', 'Raw16', 'TEM', 'Raw16')
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert group.PathToManualTransform(_root(EXPECTED)) is None
        block._rename_manual_override(group, OLD_NAME, renamed, logging.getLogger(__name__))
        assert group.PathToManualTransform(_root(EXPECTED)) is None

    warnings = [r.getMessage() for r in caplog.records if r.name == LOGGER]
    assert len(warnings) == 2, warnings
    assert OLD_NAME in warnings[0] and renamed in warnings[1]
    assert len(listdir_calls) == 2, listdir_calls
