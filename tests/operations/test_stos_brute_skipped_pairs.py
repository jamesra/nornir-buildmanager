"""StosBrute pairs whose image cannot be made are reported and counted, not skipped silently.

Docs RC (2026-12-06, read in code): prepare_filter_to_filter_brute_registration returned None for such a pair with
no ERROR and no failure count, so AlignSections could finish with pairs missing and exit 0.
"""
from __future__ import annotations

import logging
from unittest import mock

import nornir_buildmanager.operations.block as block_mod
import nornir_imageregistration.settings
import pytest
from nornir_buildmanager.exceptions import NornirUserException

_LOG_POLAR = nornir_imageregistration.settings.SliceToSliceMethod.LogPolar


def _filter(section: int, name: str = 'Blob') -> mock.Mock:
    """A filter mock whose FindParent('Section') has ``section`` as its Number."""
    filter_node = mock.Mock()
    filter_node.Name = name
    filter_node.FullPath = f'/vol/TEM/{section:04d}/TEM/{name}'
    filter_node.FindParent.side_effect = lambda tag: mock.Mock(Number=section, Name='TEM')
    return filter_node


def _group() -> mock.Mock:
    group = mock.Mock()
    group.Name = 'StosBrute64'
    group.Downsample = 64
    group.GetStosTransformNode.return_value = None
    group.GetOrCreateSectionMapping.return_value = (False, mock.Mock())
    return group


@pytest.mark.parametrize('images, reason', [
    (NornirUserException('/vol/TEM/0696/TEM/Blob/Images cannot generate downsample 64 image'),
     'cannot generate downsample 64'),
    ((None, None), 'image'),
])
def test_prepare_logs_an_error_naming_the_pair(images, reason: str) -> None:
    logger = mock.Mock(spec=logging.Logger)
    patch = (mock.patch.object(block_mod, 'GetOrCreateRegistrationImageNodes', side_effect=images)
             if isinstance(images, Exception) else
             mock.patch.object(block_mod, 'GetOrCreateRegistrationImageNodes', return_value=images))
    with patch, mock.patch.object(block_mod, 'pair_uses_masks', return_value=False):
        prepared = block_mod.prepare_filter_to_filter_brute_registration(
            _group(), _filter(695), _filter(696), 'Brute', '696-695.stos', use_masks=False, logger=logger)

    assert prepared is None
    messages = [call.args[0] % call.args[1:] for call in logger.error.call_args_list]
    assert any('696' in m and '695' in m and reason in m for m in messages), messages


def _tasks(count: int) -> list[block_mod._BrutePairTask]:
    return [block_mod._BrutePairTask(mapping_index=i, mapped_section=700 + i, mapped_filter=mock.Mock(FullPath=f'm{i}'),
                                     control_filter=mock.Mock(FullPath=f'c{i}'), needs_work=True)
            for i in range(count)]


def _run(prepared: list, logger: logging.Logger) -> list:
    with mock.patch.object(block_mod, 'prepare_filter_to_filter_brute_registration', side_effect=prepared), \
            mock.patch.object(block_mod, 'finish_filter_to_filter_brute_registration'), \
            mock.patch.object(block_mod.nornir_buildmanager.volumemanager.stosgroupnode.StosGroupNode,
                              'GenerateStosFilename', side_effect=lambda c, m: f'{m.FullPath}.stos'), \
            mock.patch.object(block_mod, 'report_stos_work_progress'):
        return list(block_mod._stos_brute_pairs({}, _tasks(len(prepared)), len(prepared), _group(), _LOG_POLAR,
                                                logger, block_mod.stos_brute_pairs.InProcessPairExecutor()))


def test_skipped_pairs_are_counted_in_the_summary() -> None:
    logger = mock.Mock(spec=logging.Logger)
    current = block_mod.BrutePairPrepared(stos_node=mock.Mock(BruteAngle=None, BruteWeight=None),
                                          action=block_mod.BrutePairAction.CURRENT)

    _run([None, current, None], logger)

    messages = [call.args[0] % call.args[1:] for call in logger.error.call_args_list]
    summary = [m for m in messages if '2 of 3' in m]
    assert summary and 'm0.stos' in summary[0] and 'm2.stos' in summary[0], messages


def test_every_pair_skipped_raises() -> None:
    with pytest.raises(NornirUserException, match='2 of 2'):
        _run([None, None], mock.Mock(spec=logging.Logger))
