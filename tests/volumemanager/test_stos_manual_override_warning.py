"""PathToManualTransform warns about Manual .stos files it ignores because of their name.

A hand fix is found only under the group-root file's basename. RC1_Crush Grid16 (2026-11-11): 91 hand fixes left
under the old filter's name after a rename were silently not used.
"""
from __future__ import annotations

import logging
import os
from unittest import mock

import pytest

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
    return StosGroupNode.Create('Grid', 16)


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
