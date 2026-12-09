"""A StosBrute run whose every chosen pose is ambiguous stops with the list of pairs (James, q001269).

Docs RC (prod-1.7.43): a fresh RC2_4Square copy brute-registered 694->693 at -80 deg (w1.88), 695->694 at -8 deg
(w1.88) and 691->693 at 78 deg (w2.06), all flagged ambiguous; Grid refine started from them and the run exited 0.
"""
from __future__ import annotations

import concurrent.futures
import itertools
import logging
import os
from pathlib import Path
from unittest import mock

import nornir_imageregistration.settings
import pytest

import nornir_buildmanager.operations.block as block_mod
from nornir_buildmanager.exceptions import AllBrutePosesAmbiguousError
from nornir_buildmanager.operations import stos_brute_pairs
from nornir_buildmanager.volumemanager.transformnode import TransformNode

_LOG_POLAR = nornir_imageregistration.settings.SliceToSliceMethod.LogPolar


def _filter(section: int) -> mock.Mock:
    """A Blob filter mock whose FindParent('Section') has ``section`` as its Number."""
    filter_node = mock.Mock()
    filter_node.Name = 'Blob'
    filter_node.FullPath = f'/vol/TEM/{section:04d}/TEM/Blob'
    filter_node.FindParent.side_effect = lambda tag: mock.Mock(Number=section)
    return filter_node


def _task(index: int, mapped: int, control: int) -> block_mod._BrutePairTask:
    return block_mod._BrutePairTask(mapping_index=index, mapped_section=mapped, mapped_filter=_filter(mapped),
                                    control_filter=_filter(control), needs_work=True)


def _group(tmp_path: Path) -> mock.Mock:
    group = mock.Mock()
    group.Name = 'StosBrute64'
    group.FullPath = str(tmp_path)
    group.GetOrCreateSectionMapping.return_value = (False, mock.Mock())
    return group


def _computed(tmp_path: Path, name: str) -> block_mod.BrutePairPrepared:
    """A pair that must be computed; its node records the pose like a TransformNode."""
    job = stos_brute_pairs.StosBrutePairJob(pair_name=name, output_stos_path=str(tmp_path / name),
                                            target_image_path='t', source_image_path='s',
                                            target_mask_path=None, source_mask_path=None, downsample=64,
                                            method=_LOG_POLAR, staging_path=str(tmp_path / f'{name}.partial'))
    node = mock.Mock(BruteAngle=None, BruteWeight=None)
    node.FullPath = job.output_stos_path
    return block_mod.BrutePairPrepared(stos_node=node, action=block_mod.BrutePairAction.COMPUTE, job=job)


def _current(angle: float | None, weight: float | None) -> block_mod.BrutePairPrepared:
    """A pair kept from an earlier run, with the pose recorded then (None: not recorded)."""
    return block_mod.BrutePairPrepared(stos_node=mock.Mock(BruteAngle=angle, BruteWeight=weight),
                                       action=block_mod.BrutePairAction.CURRENT)


def _manual() -> block_mod.BrutePairPrepared:
    return block_mod.BrutePairPrepared(stos_node=mock.Mock(BruteAngle=None, BruteWeight=None),
                                       action=block_mod.BrutePairAction.MANUAL)


class _PoseExecutor:
    """Writes the staged .stos and reports the given (angle, weight) per pair."""

    max_in_flight: int = 1
    description: str = 'poses'

    def __init__(self, poses: dict[str, tuple[float, float]]) -> None:
        self.poses = poses

    def submit(self, job: stos_brute_pairs.StosBrutePairJob) -> concurrent.futures.Future:
        """Finish the pair at once."""
        Path(str(job.staging_path)).write_text(job.pair_name)
        angle, weight = self.poses[job.pair_name]
        future: concurrent.futures.Future = concurrent.futures.Future()
        future.set_result(stos_brute_pairs.StosBrutePairResult(job.pair_name, str(job.staging_path), 0.0,
                                                               os.getpid(), angle=angle, offset_yx=(0.0, 0.0),
                                                               scale=1.0, flipped_ud=False, weight=weight))
        return future

    def shutdown(self, cancel_pending: bool = False) -> None:
        """Nothing to stop."""


def _finish(stos_group, prepared, control, mapped):
    """Publish like finish_filter_to_filter_brute_registration: move the staged file, clear the pose."""
    if prepared.job is not None:
        os.replace(prepared.job.staging_path, prepared.stos_node.FullPath)
    prepared.stos_node.BruteAngle = None
    prepared.stos_node.BruteWeight = None
    return prepared.stos_node


def _run(tasks: list, prepared: list, group: mock.Mock, poses: dict[str, tuple[float, float]] | None = None,
         saved: list | None = None) -> list:
    """Run _stos_brute_pairs with prepare/finish stand-ins; ``saved`` collects what was yielded before a raise."""
    out = saved if saved is not None else []
    with mock.patch.object(block_mod, 'prepare_filter_to_filter_brute_registration', side_effect=prepared), \
            mock.patch.object(block_mod, 'finish_filter_to_filter_brute_registration', side_effect=_finish), \
            mock.patch.object(block_mod.nornir_buildmanager.volumemanager.stosgroupnode.StosGroupNode,
                              'GenerateStosFilename', side_effect=lambda c, m: f'{m.FullPath}.stos'), \
            mock.patch.object(block_mod, 'report_stos_work_progress'), \
            mock.patch.object(block_mod.prettyoutput, 'LogErr'):
        out.extend(block_mod._stos_brute_pairs({}, tasks, len(tasks), group, _LOG_POLAR,
                                               mock.Mock(spec=logging.Logger), _PoseExecutor(poses or {})))
    return out


def _docs_rc_run(tmp_path: Path) -> tuple[list, list, dict[str, tuple[float, float]]]:
    tasks = [_task(0, 694, 693), _task(1, 695, 694), _task(2, 691, 693)]
    prepared = [_computed(tmp_path, n) for n in ('694-693', '695-694', '691-693')]
    poses = {'694-693': (-80.0, 1.88), '695-694': (-8.0, 1.88), '691-693': (78.0, 2.06)}
    return tasks, prepared, poses


def test_every_pose_ambiguous_raises_after_writing_and_saving_each_pair(tmp_path: Path) -> None:
    tasks, prepared, poses = _docs_rc_run(tmp_path)
    group = _group(tmp_path)
    saved: list = []
    with pytest.raises(AllBrutePosesAmbiguousError) as err:
        _run(tasks, prepared, group, poses, saved)

    message = str(err.value)
    assert 'every one of the 3 pair(s)' in message
    assert '694 -> 693 (Blob -> Blob): angle -80.00 deg, weight 1.88' in message
    assert '695 -> 694 (Blob -> Blob): angle -8.00 deg, weight 1.88' in message
    assert '691 -> 693 (Blob -> Blob): angle 78.00 deg, weight 2.06' in message
    assert os.path.join(str(tmp_path), 'Manual') in message and '-AngleRange' in message
    assert [w for _n, _a, w in err.value.pairs] == [1.88, 1.88, 2.06]
    for name in poses:
        assert (tmp_path / name).exists(), "each pair is written before the run stops"
    assert saved == [group], "the written pairs are saved before the error propagates"
    assert [p.stos_node.BruteWeight for p in prepared] == [1.88, 1.88, 2.06], "poses are recorded on the nodes"
    assert [p.stos_node.BruteAngle for p in prepared] == [-80.0, -8.0, 78.0]


def test_one_unambiguous_pair_keeps_per_pair_flags_only(tmp_path: Path) -> None:
    tasks, prepared, poses = _docs_rc_run(tmp_path)
    poses['695-694'] = (-1.5, 4.2)
    assert _run(tasks, prepared, _group(tmp_path), poses)


def test_rerun_with_every_kept_pair_ambiguous_still_raises(tmp_path: Path) -> None:
    """Kept (current) pairs feed the next stage too: their recorded weights count."""
    tasks = [_task(0, 694, 693), _task(1, 695, 694)]
    with pytest.raises(AllBrutePosesAmbiguousError, match='angle -80.00 deg, weight 1.88'):
        _run(tasks, [_current(-80.0, 1.88), _current(-8.0, 1.88)], _group(tmp_path))


@pytest.mark.parametrize('other', [_current(None, None), _current(2.0, 5.5), _manual()],
                         ids=['kept-without-recorded-weight', 'kept-unambiguous', 'manual'])
def test_a_pair_without_an_ambiguous_pose_keeps_the_run_going(tmp_path: Path, other) -> None:
    tasks = [_task(0, 694, 693), _task(1, 695, 694)]
    prepared = [_computed(tmp_path, '694-693'), other]
    _run(tasks, prepared, _group(tmp_path), {'694-693': (-80.0, 1.88)})


def test_a_pair_published_after_a_timed_save_is_saved_again(tmp_path: Path) -> None:
    """A timed save between submitting and publishing a pair must not leave that pair unsaved (q001270 testing).

    The finer brute level made SliceToSliceRegistrationBruteOnlyTest's pairs slower than the 15 s save interval;
    the last pair then kept no checksum or pose in VolumeData.xml.
    """
    tasks, prepared, poses = _docs_rc_run(tmp_path)
    tasks, prepared = tasks[:2], prepared[:2]
    poses = {name: (angle, 4.5) for name, (angle, _w) in poses.items()}
    executor = _PoseExecutor(poses)
    executor.max_in_flight = 2  # both pairs are submitted before the first is published
    # The clock passes the save interval once: the first publish saves, the second comes within the interval.
    clock = itertools.chain([0.0], itertools.repeat(100.0))
    weights_at_last_save: list = []
    with mock.patch.object(block_mod, 'prepare_filter_to_filter_brute_registration', side_effect=prepared), \
            mock.patch.object(block_mod, 'finish_filter_to_filter_brute_registration', side_effect=_finish), \
            mock.patch.object(block_mod.nornir_buildmanager.volumemanager.stosgroupnode.StosGroupNode,
                              'GenerateStosFilename', side_effect=lambda c, m: f'{m.FullPath}.stos'), \
            mock.patch.object(block_mod, 'report_stos_work_progress'), \
            mock.patch.object(block_mod.time, 'monotonic', side_effect=lambda: next(clock)):
        for _saved in block_mod._stos_brute_pairs({}, tasks, len(tasks), _group(tmp_path), _LOG_POLAR,
                                                  mock.Mock(spec=logging.Logger), executor,
                                                  save_interval_seconds=15.0):
            weights_at_last_save = [p.stos_node.BruteWeight for p in prepared]
    assert weights_at_last_save == [4.5, 4.5], "the last save must follow the last published pair"


def test_no_chosen_pairs_does_not_raise_ambiguity(tmp_path: Path) -> None:
    assert _run([], [], _group(tmp_path)) == []


def test_transform_node_records_brute_pose() -> None:
    node = TransformNode.Create('694-693', 'Brute', Path='694-693.stos')
    assert node.BruteAngle is None and node.BruteWeight is None
    node.BruteAngle = -80.123
    node.BruteWeight = 1.8812
    assert node.attrib['BruteAngle'] == '-80.12' and node.attrib['BruteWeight'] == '1.881'
    assert node.BruteWeight == pytest.approx(1.881)
    node.BruteAngle = None
    node.BruteWeight = None
    assert 'BruteAngle' not in node.attrib and 'BruteWeight' not in node.attrib


def test_finish_clears_an_earlier_pose(tmp_path: Path) -> None:
    """A manual copy published over a node that held a brute pose must not keep that pose."""
    node = TransformNode.Create('694-693', 'Brute', Path='694-693.stos')
    node.BruteAngle = -80.0
    node.BruteWeight = 1.88
    prepared = block_mod.BrutePairPrepared(stos_node=node, action=block_mod.BrutePairAction.MANUAL)
    with mock.patch.object(TransformNode, 'ResetChecksum'):
        block_mod.finish_filter_to_filter_brute_registration(mock.Mock(), prepared, mock.Mock(), mock.Mock())
    assert node.BruteAngle is None and node.BruteWeight is None
