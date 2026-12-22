"""Tests for StosBruteAll: pair job, prepare/finish split, the pair loop, staging and batched saves."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import os
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from unittest import mock

import nornir_buildmanager.operations.block as block_mod
import nornir_imageregistration
import nornir_imageregistration.mosaic_tileset
import nornir_imageregistration.settings
import numpy as np
import pytest
from nornir_buildmanager.operations import stos_brute_pairs
from PIL import Image

# PROVISIONAL: hang guard for one brute-force future; settled by the longest observed run on the build host,
# times a safety factor.
FUTURE_TIMEOUT_S = 600  # seconds

_REAL_IMAGE = '0017_TEM_Leveled_image__feabinary_Cel64_Mes8_sp4_Mes8.png'
_REAL_MASK = '0017_TEM_Leveled_mask__feabinary_Cel64_Mes8_sp4_Mes8.png'
_SIZE = 290
_LOG_POLAR = nornir_imageregistration.settings.SliceToSliceMethod.LogPolar


def _target_image() -> tuple[Image.Image, Image.Image]:
    """Real TEM image and mask at _SIZE when TESTINPUTPATH has them, else a smooth texture."""
    root = os.environ.get('TESTINPUTPATH')
    if root:
        image_path = Path(root) / 'Images' / _REAL_IMAGE
        mask_path = Path(root) / 'Images' / _REAL_MASK
        if image_path.exists() and mask_path.exists():
            return (Image.open(image_path).convert('L').resize((_SIZE, _SIZE)),
                    Image.open(mask_path).convert('L').resize((_SIZE, _SIZE), Image.Resampling.NEAREST))
    rng = np.random.default_rng(17)
    noise = rng.random((_SIZE // 10, _SIZE // 10))
    texture = Image.fromarray((noise * 255).astype(np.uint8)).resize((_SIZE, _SIZE), Image.Resampling.BICUBIC)
    return texture, Image.new('L', (_SIZE, _SIZE), 255)


@pytest.fixture(scope='module')
def image_pair(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    """Target, mask and a rotated + shifted source image, small enough for ~2 s registrations."""
    folder = tmp_path_factory.mktemp('stos_brute_pair')
    target, mask = _target_image()
    source = target.rotate(5, fillcolor=128).transform(
        target.size, Image.Transform.AFFINE, (1, 0, 8, 0, 1, -5), fillcolor=128)
    paths = {'target': str(folder / 'target.png'), 'source': str(folder / 'source.png'),
             'mask': str(folder / 'mask.png')}
    target.save(paths['target'])
    source.save(paths['source'])
    mask.save(paths['mask'])
    return paths


def _job(image_pair: dict[str, str], output: Path, name: str = 'pair', **overrides) -> stos_brute_pairs.StosBrutePairJob:
    """A job for the test image pair."""
    job = stos_brute_pairs.StosBrutePairJob(pair_name=name,
                                            output_stos_path=str(output),
                                            target_image_path=image_pair['target'],
                                            source_image_path=image_pair['source'],
                                            target_mask_path=image_pair['mask'],
                                            source_mask_path=image_pair['mask'],
                                            downsample=1,
                                            method=_LOG_POLAR,
                                            test_for_flip=False)
    return dataclasses.replace(job, **overrides)


@pytest.fixture
def numpy_backend():
    """Run with the NumPy backend and restore the previous one afterwards."""
    previous = nornir_imageregistration.GetActiveComputationLib()
    nornir_imageregistration.SetActiveComputationLib(nornir_imageregistration.ComputationLib.numpy)
    yield
    nornir_imageregistration.SetActiveComputationLib(previous)


def test_job_round_trip_recovers_rotation(image_pair: dict[str, str], tmp_path: Path, numpy_backend) -> None:
    """run_stos_brute_pair writes a .stos whose rigid transform undoes the ~5 degree rotation."""
    output = tmp_path / 'pair.stos'
    result = stos_brute_pairs.run_stos_brute_pair(_job(image_pair, output))
    assert result.output_stos_path == str(output)
    assert result.pid == os.getpid()
    assert output.exists()
    stos = nornir_imageregistration.files.stosfile.StosFile.Load(str(output))
    params = str(stos.Transform).split()
    angle_degrees = np.degrees(float(params[4]))
    assert abs(abs(angle_degrees) - 5) < 1.5, stos.Transform
    # The result carries the registration for the per-pair log line.
    assert result.angle is not None and abs(abs(result.angle) - 5) < 1.5
    assert result.weight is not None and result.weight > 0
    assert result.scale is not None and result.offset_yx is not None
    assert result.pair_name in f"StosBrute {result.pair_name}" and 'weight' in result.describe()


def test_job_writes_staging_path(image_pair: dict[str, str], tmp_path: Path, numpy_backend) -> None:
    """With staging_path set the output .stos is not written; the staging file is."""
    output = tmp_path / 'pair.stos'
    staging = tmp_path / 'pair.stos.partial'
    result = stos_brute_pairs.run_stos_brute_pair(_job(image_pair, output, staging_path=str(staging)))
    assert result.output_stos_path == str(staging)
    assert staging.exists()
    assert not output.exists()


def test_job_reseeds_before_registering(tmp_path: Path) -> None:
    """Each pair reseeds the noise generator with its job's seed before registering."""
    calls: list[str] = []
    with mock.patch.object(stos_brute_pairs.nornir_imageregistration, 'seed_random_data',
                           side_effect=lambda seed: calls.append(f'seed {seed}')), \
            mock.patch.object(stos_brute_pairs.stos_brute, 'SliceToSliceRigidRegistration',
                              side_effect=lambda **kw: calls.append('register') or mock.Mock()):
        stos_brute_pairs.run_stos_brute_pair(_job({'target': 't', 'source': 's', 'mask': 'm'},
                                                  tmp_path / 'p.stos', random_seed=123))
    assert calls == ['seed 123', 'register']


def test_in_process_executor_runs_on_submit_and_captures_errors() -> None:
    """InProcessPairExecutor computes during submit; an Exception lands in the future."""
    executor = stos_brute_pairs.InProcessPairExecutor()
    assert executor.max_in_flight == 1
    done = mock.Mock()
    with mock.patch.object(stos_brute_pairs, 'run_stos_brute_pair', return_value=done) as run:
        future = executor.submit(mock.sentinel.job)
        run.assert_called_once_with(mock.sentinel.job)
    assert future.done() and future.result() is done

    with mock.patch.object(stos_brute_pairs, 'run_stos_brute_pair', side_effect=OSError('boom')):
        future = executor.submit(mock.sentinel.job)
    assert isinstance(future.exception(), OSError)

    with mock.patch.object(stos_brute_pairs, 'run_stos_brute_pair', side_effect=KeyboardInterrupt), \
            pytest.raises(KeyboardInterrupt):
        executor.submit(mock.sentinel.job)


def test_filter_to_filter_composes_prepare_compute_finish(tmp_path: Path) -> None:
    """Serial FilterToFilterBruteRegistration = prepare, run the job here, finish."""
    node = mock.Mock()
    job = mock.Mock()
    compute = block_mod.BrutePairPrepared(stos_node=node, action=block_mod.BrutePairAction.COMPUTE, job=job)
    with mock.patch.object(block_mod, 'prepare_filter_to_filter_brute_registration', return_value=compute), \
            mock.patch.object(block_mod.stos_brute_pairs, 'run_stos_brute_pair') as run, \
            mock.patch.object(block_mod, 'finish_filter_to_filter_brute_registration', return_value=node) as finish:
        result = block_mod.FilterToFilterBruteRegistration(mock.Mock(), mock.Mock(), mock.Mock(), 'Brute',
                                                           'x.stos', False)
    assert result is node
    run.assert_called_once_with(job)
    finish.assert_called_once()

    current = block_mod.BrutePairPrepared(stos_node=node, action=block_mod.BrutePairAction.CURRENT)
    for prepared in (None, current):
        with mock.patch.object(block_mod, 'prepare_filter_to_filter_brute_registration', return_value=prepared), \
                mock.patch.object(block_mod.stos_brute_pairs, 'run_stos_brute_pair') as run:
            assert block_mod.FilterToFilterBruteRegistration(mock.Mock(), mock.Mock(), mock.Mock(), 'Brute',
                                                             'x.stos', False) is None
        run.assert_not_called()


def test_finish_moves_staged_file_and_records_checksums(tmp_path: Path) -> None:
    """finish renames the staged .stos over the output, then resets checksums."""
    output = tmp_path / 'pair.stos'
    staging = tmp_path / 'pair.stos.partial'
    staging.write_text('staged')
    node = mock.Mock()
    node.FullPath = str(output)
    job = mock.Mock()
    job.staging_path = str(staging)
    group = mock.Mock()
    control, mapped = mock.Mock(), mock.Mock()
    prepared = block_mod.BrutePairPrepared(stos_node=node, action=block_mod.BrutePairAction.COMPUTE, job=job)
    assert block_mod.finish_filter_to_filter_brute_registration(group, prepared, control, mapped) is node
    assert output.read_text() == 'staged'
    assert not staging.exists()
    node.ResetChecksum.assert_called_once()
    group.AddChecksumsToStos.assert_called_once_with(node, control, mapped)


def _mapping(control: int, mapped: list[int]) -> mock.Mock:
    mapping = mock.Mock()
    mapping.Control = control
    mapping.Mapped = mapped
    return mapping


def test_stos_brute_all_runs_pairs_in_process_with_no_flip_check() -> None:
    """StosBruteAll enumerates every mapping's pairs and runs them on an in-process executor.

    NoFlipCheck arrives as a <Parameters> entry (AlignSections) and must reach the loop.
    """
    mappings = [_mapping(5, [4]), _mapping(5, [6]), _mapping(4, [3])]
    stos_map = mock.Mock()
    stos_map.Mappings = iter(mappings)
    block_node = mock.Mock()
    group = mock.Mock()
    block_node.GetOrCreateStosGroup.return_value = (False, group)
    seen: dict[str, object] = {}
    task = mock.Mock(needs_work=True)

    def _fake_pairs(Parameters, pair_tasks, mapping_count, stos_group_node, Method, Logger, executor, **kwargs):
        seen.update(tasks=pair_tasks, mapping_count=mapping_count, executor=executor,
                    no_flip=kwargs['NoFlipCheck'], group=stos_group_node)
        yield stos_group_node

    with mock.patch.object(block_mod, '_enumerate_brute_pair_tasks', return_value=[task]) as enumerate_tasks, \
            mock.patch.object(block_mod, '_stos_brute_pairs', side_effect=_fake_pairs), \
            mock.patch.object(block_mod.os, 'makedirs'):
        out = list(block_mod.StosBruteAll({'Downsample': 64, 'NoFlipCheck': True}, stos_map, block_node,
                                          'TEM', 'Blob', _LOG_POLAR, mock.Mock(), OutputGroup='StosBrute64'))
    assert out == [group]
    block_node.GetOrCreateStosGroup.assert_called_once_with('StosBrute64', downsample=64)
    assert enumerate_tasks.call_args.args[0] == mappings
    assert seen['tasks'] == [task] and seen['mapping_count'] == 3 and seen['group'] is group
    assert isinstance(seen['executor'], stos_brute_pairs.InProcessPairExecutor)
    assert seen['no_flip'] is True


def test_enumerate_skips_stale_mappings_quietly() -> None:
    """Mappings to sections not in the block (RC2: a 2019 Control=1 Mapped=0) are skipped at debug level."""
    sections = {5: mock.Mock(), 4: mock.Mock()}
    for section in sections.values():
        section.MatchChannelFilterPattern.return_value = [mock.Mock()]
    block_node = mock.Mock()
    block_node.GetSection.side_effect = sections.get
    mappings = [_mapping(5, [4, 0]), _mapping(1, [0])]
    logger = mock.Mock()

    with mock.patch.object(block_mod, 'brute_stos_needs_replacement', return_value=True), \
            mock.patch.object(block_mod.prettyoutput, 'LogErr') as log_err:
        tasks = block_mod._enumerate_brute_pair_tasks(mappings, block_node, 'TEM', 'Blob', mock.Mock(), False, logger)

    assert [(t.mapping_index, t.mapped_section) for t in tasks] == [(0, 4)]
    log_err.assert_not_called()
    logger.error.assert_not_called()
    assert logger.debug.call_count == 2


def _loop_fixture(jobs: list[stos_brute_pairs.StosBrutePairJob]):
    """Pair tasks, prepared results and a stos group mock for _stos_brute_pairs."""
    tasks = [block_mod._BrutePairTask(mapping_index=i, mapped_section=i, mapped_filter=mock.Mock(FullPath=f'm{i}'),
                                      control_filter=mock.Mock(FullPath=f'c{i}'), needs_work=True)
             for i in range(len(jobs))]
    prepared = []
    for job in jobs:
        node = mock.Mock()
        node.FullPath = job.output_stos_path
        prepared.append(block_mod.BrutePairPrepared(stos_node=node, action=block_mod.BrutePairAction.COMPUTE,
                                                    job=job))
    group = mock.Mock()
    group.Name = 'StosBrute64'
    group.GetOrCreateSectionMapping.return_value = (False, mock.Mock())
    return tasks, prepared, group


def _finish_recording(record: list[str]):
    """A finish stand-in that renames the staged file and records the pair."""

    def _finish(stos_group, prep, control, mapped):
        os.replace(prep.job.staging_path, prep.stos_node.FullPath)
        record.append(prep.job.pair_name)
        return prep.stos_node

    return _finish


def _patched_loop(prepared, finish, **extra):
    """Patch prepare/finish/progress/filenames around a _stos_brute_pairs run."""
    stack = [mock.patch.object(block_mod, 'prepare_filter_to_filter_brute_registration', side_effect=prepared),
             mock.patch.object(block_mod, 'finish_filter_to_filter_brute_registration', side_effect=finish),
             mock.patch.object(block_mod.nornir_buildmanager.volumemanager.stosgroupnode.StosGroupNode,
                               'GenerateStosFilename', side_effect=lambda c, m: f'{m.FullPath}.stos')]
    stack.append(mock.patch.object(block_mod, 'report_stos_work_progress', **extra))
    return stack


def test_loop_registers_every_pair_in_process(image_pair: dict[str, str], tmp_path: Path, numpy_backend) -> None:
    """Every pair is registered in this process, staged, published in order and saved."""
    jobs = [_job(image_pair, tmp_path / f'p{i}.stos', name=f'p{i}', staging_path=str(tmp_path / f'p{i}.partial'))
            for i in range(3)]
    tasks, prepared, group = _loop_fixture(jobs)
    published: list[str] = []
    patches = _patched_loop(prepared, _finish_recording(published))
    with patches[0] as prepare, patches[1], patches[2], patches[3] as report:
        out = list(block_mod._stos_brute_pairs({'UseMasks': True}, tasks, 3, group, _LOG_POLAR, mock.Mock(),
                                               stos_brute_pairs.InProcessPairExecutor(),
                                               save_interval_seconds=1e9,  # 3 real pairs can pass 15 s under load
                                               OutputGroup='StosBrute64', NoFlipCheck=True))
    assert published == ['p0', 'p1', 'p2']
    assert out == [group], "one save at the end when the save interval has not elapsed"
    assert all(c.kwargs['test_for_flip'] is False for c in prepare.call_args_list)
    assert all(c.kwargs['staging_suffix'] == '.partial' for c in prepare.call_args_list)
    # Per-pair reseeding: identical inputs give byte-identical outputs whatever ran before.
    reference = (tmp_path / 'p0.stos').read_bytes()
    assert (tmp_path / 'p1.stos').read_bytes() == reference == (tmp_path / 'p2.stos').read_bytes()
    assert not any(tmp_path.glob('*.partial'))
    pair_reports = [c.args[1] for c in report.call_args_list if c.args[0] == 'stos_brute:pairs']
    mapping_reports = [c.args[1] for c in report.call_args_list if c.args[0] == 'stos_brute:mappings']
    assert pair_reports == [0, 1, 2, 3]
    assert mapping_reports == [0, 1, 2, 3]


class _RecordingExecutor:
    """In-process stand-in that writes a fake staged .stos and records the call order."""

    max_in_flight: int = 1
    description: str = 'recording'

    def __init__(self, events: list[str], fail: set[str] | None = None) -> None:
        self.events = events
        self.fail = fail or set()
        self.shutdowns: list[bool] = []

    def submit(self, job: stos_brute_pairs.StosBrutePairJob) -> concurrent.futures.Future:
        """Write the staging file (or fail) immediately."""
        self.events.append(f'compute {job.pair_name}')
        future: concurrent.futures.Future = concurrent.futures.Future()
        staging = job.staging_path
        assert staging is not None
        if job.pair_name in self.fail:
            Path(staging).write_text('half written')
            future.set_exception(RuntimeError(f'cannot register {job.pair_name}'))
        else:
            Path(staging).write_text(job.pair_name)
            future.set_result(stos_brute_pairs.StosBrutePairResult(job.pair_name, staging, 0.0, os.getpid()))
        return future

    def shutdown(self, cancel_pending: bool = False) -> None:
        """Record the shutdown."""
        self.shutdowns.append(cancel_pending)


def _fake_jobs(tmp_path: Path, names: list[str]) -> list[stos_brute_pairs.StosBrutePairJob]:
    return [_job({'target': 't', 'source': 's', 'mask': 'm'}, tmp_path / f'{n}.stos', name=n,
                 staging_path=str(tmp_path / f'{n}.stos.partial')) for n in names]


def test_loop_order_is_prepare_compute_finish_per_pair(tmp_path: Path) -> None:
    """With one job in flight each pair is prepared, computed and published before the next."""
    events: list[str] = []
    tasks, prepared, group = _loop_fixture(_fake_jobs(tmp_path, ['a', 'b']))
    prepared_iter = iter(prepared)

    def _prepare(**kwargs):
        prep = next(prepared_iter)
        events.append(f'prepare {prep.job.pair_name}')
        return prep

    finished: list[str] = []

    def _finish(stos_group, prep, control, mapped):
        events.append(f'finish {prep.job.pair_name}')
        return _finish_recording(finished)(stos_group, prep, control, mapped)

    executor = _RecordingExecutor(events)
    patches = _patched_loop(_prepare, _finish)
    with patches[0], patches[1], patches[2], patches[3]:
        list(block_mod._stos_brute_pairs({}, tasks, 2, group, _LOG_POLAR, mock.Mock(), executor))
    assert events == ['prepare a', 'compute a', 'finish a', 'prepare b', 'compute b', 'finish b']
    assert executor.shutdowns == [False]
    assert (tmp_path / 'a.stos').read_text() == 'a'


class _SlowFirstExecutor(_RecordingExecutor):
    """Leaves pair 'slow' running until the pairs submitted after it have been published."""

    max_in_flight: int = 3

    def __init__(self, events: list[str]) -> None:
        super().__init__(events)
        self.slow: tuple[stos_brute_pairs.StosBrutePairJob, concurrent.futures.Future] | None = None

    def submit(self, job: stos_brute_pairs.StosBrutePairJob) -> concurrent.futures.Future:
        if job.pair_name != 'slow':
            return super().submit(job)
        self.events.append('compute slow')
        self.slow = (job, concurrent.futures.Future())
        return self.slow[1]

    def finish_slow(self) -> None:
        """Complete the slow pair, as its worker would."""
        assert self.slow is not None
        job, future = self.slow
        Path(job.staging_path).write_text(job.pair_name)
        future.set_result(stos_brute_pairs.StosBrutePairResult(job.pair_name, job.staging_path, 0.0, os.getpid()))


def test_loop_publishes_finished_pairs_while_an_earlier_pair_still_runs(tmp_path: Path) -> None:
    """RC1 2026-11-21: one slow pair (NumPy fallback) at the head of the queue left every other worker idle."""
    tasks, prepared, group = _loop_fixture(_fake_jobs(tmp_path, ['slow', 'a', 'b']))
    published: list[str] = []
    executor = _SlowFirstExecutor([])
    record = _finish_recording(published)

    def _finish(stos_group, prep, control, mapped):
        node = record(stos_group, prep, control, mapped)
        if published == ['a', 'b']:
            threading.Timer(0.05, executor.finish_slow).start()
        return node

    patches = _patched_loop(lambda **kwargs: prepared.pop(0), _finish)
    with patches[0], patches[1], patches[2], patches[3]:
        list(block_mod._stos_brute_pairs({}, tasks, 3, group, _LOG_POLAR, mock.Mock(), executor))
    assert published == ['a', 'b', 'slow']
    assert (tmp_path / 'slow.stos').read_text() == 'slow'


class _WeightedExecutor(_RecordingExecutor):
    """Reports a registration weight per pair, like a real LogPolar result."""

    def __init__(self, events: list[str], weights: dict[str, float]) -> None:
        super().__init__(events)
        self.weights = weights

    def submit(self, job: stos_brute_pairs.StosBrutePairJob) -> concurrent.futures.Future:
        future = super().submit(job)
        result = dataclasses.replace(future.result(), angle=0.0, offset_yx=(0.0, 0.0), scale=1.0,
                                     flipped_ud=False, weight=self.weights[job.pair_name])
        done: concurrent.futures.Future = concurrent.futures.Future()
        done.set_result(result)
        return done


def test_loop_flags_ambiguous_poses(tmp_path: Path) -> None:
    """A pose whose weight barely clears noise is warned about and listed once at the end (RC2 691-690)."""
    events: list[str] = []
    tasks, prepared, group = _loop_fixture(_fake_jobs(tmp_path, ['weak', 'strong']))
    prepared_iter = iter(prepared)
    logger = mock.Mock()
    executor = _WeightedExecutor(events, {'weak': 2.77, 'strong': 8.1})
    patches = _patched_loop(lambda **kwargs: next(prepared_iter), _finish_recording([]))
    with patches[0], patches[1], patches[2], patches[3], \
            mock.patch.object(block_mod.prettyoutput, 'LogErr') as log_err:
        list(block_mod._stos_brute_pairs({}, tasks, 2, group, _LOG_POLAR, logger, executor))

    warned = [c.args[1] for c in logger.warning.call_args_list]
    assert warned == ['weak']
    log_err.assert_called_once()
    assert 'weak' in log_err.call_args.args[0] and 'strong' not in log_err.call_args.args[0]
    assert not stos_brute_pairs.StosBrutePairResult('p', 'p.stos', 0.0, 1, weight=None).ambiguous


def test_loop_saves_in_batches(tmp_path: Path) -> None:
    """The StosGroup is yielded when the save interval has elapsed and at the end, not per pair.

    The fake clock advances 10 s per reading: start 0; pair a 10 (no save); b 20 (save,
    reset at 30); c 40 (no); d 50 (save, reset at 60); nothing unsaved at the end.
    """
    names = ['a', 'b', 'c', 'd']
    for interval, expected_saves in ((1e9, 1), (15.0, 2)):
        folder = tmp_path / str(int(min(interval, 99)))
        folder.mkdir()
        tasks, prepared, group = _loop_fixture(_fake_jobs(folder, names))
        published: list[str] = []
        patches = _patched_loop(prepared, _finish_recording(published))
        ticks = iter(range(0, 1000, 10))
        with patches[0], patches[1], patches[2], patches[3], \
                mock.patch.object(block_mod.time, 'monotonic', side_effect=lambda _ticks=ticks: float(next(_ticks))):
            out = list(block_mod._stos_brute_pairs({}, tasks, 4, group, _LOG_POLAR, mock.Mock(),
                                                   _RecordingExecutor([]), save_interval_seconds=interval))
        assert published == names
        assert all(item is group for item in out)
        assert len(out) == expected_saves, (interval, len(out))


def test_loop_failure_names_pair_and_keeps_completed(tmp_path: Path) -> None:
    """A failing pair stops new submissions; completed pairs are saved, then the error names it."""
    events: list[str] = []
    tasks, prepared, group = _loop_fixture(_fake_jobs(tmp_path, ['good0', '0007-0006_bad.stos', 'good1']))
    finished: list[str] = []
    executor = _RecordingExecutor(events, fail={'0007-0006_bad.stos'})
    yielded: list[object] = []
    patches = _patched_loop(prepared, _finish_recording(finished))
    with patches[0], patches[1], patches[2], patches[3]:
        gen = block_mod._stos_brute_pairs({}, tasks, 3, group, _LOG_POLAR, mock.Mock(), executor)
        with pytest.raises(stos_brute_pairs.StosBrutePairError) as err:
            yielded.extend(gen)  # items saved before the raise stay in the list

    assert '0007-0006_bad.stos' in str(err.value)
    assert err.value.pair_names == ['0007-0006_bad.stos']
    assert isinstance(err.value.__cause__, RuntimeError)
    assert finished == ['good0']
    assert events == ['compute good0', 'compute 0007-0006_bad.stos'], "no submissions after a failure"
    assert not (tmp_path / '0007-0006_bad.stos.partial').exists(), "a failed pair's staging file is removed"
    assert not (tmp_path / '0007-0006_bad.stos').exists()
    assert yielded and yielded[-1] is group, "completed pairs must be saved before the error propagates"


def test_loop_interrupt_discards_staging_and_saves(tmp_path: Path) -> None:
    """An interrupt during compute removes that pair's staging file, saves, cancels the executor."""
    tasks, prepared, group = _loop_fixture(_fake_jobs(tmp_path, ['a', 'b']))
    finished: list[str] = []

    class _Interrupting(_RecordingExecutor):
        def submit(self, job):
            if job.pair_name == 'b':
                Path(str(job.staging_path)).write_text('partial')
                raise KeyboardInterrupt
            return super().submit(job)

    executor = _Interrupting([])
    yielded: list[object] = []
    patches = _patched_loop(prepared, _finish_recording(finished))
    with patches[0], patches[1], patches[2], patches[3]:
        gen = block_mod._stos_brute_pairs({}, tasks, 2, group, _LOG_POLAR, mock.Mock(), executor)
        with pytest.raises(KeyboardInterrupt):
            yielded.extend(gen)
    assert finished == ['a']
    assert yielded == [group]
    assert executor.shutdowns == [True]
    assert not (tmp_path / 'b.stos.partial').exists()


def test_parse_gpu_workers() -> None:
    """Unset / empty / non-positive pipeline attribute means automatic (0)."""
    assert block_mod._parse_gpu_workers(None) == 0
    assert block_mod._parse_gpu_workers('') == 0
    assert block_mod._parse_gpu_workers('0') == 0
    assert block_mod._parse_gpu_workers('-3') == 0
    assert block_mod._parse_gpu_workers('1') == 1
    assert block_mod._parse_gpu_workers('4') == 4


def test_auto_gpu_worker_count_is_cores_capped_by_gpu_memory() -> None:
    """One worker per core, but never more than the GPU's free memory holds."""
    gib = 2 ** 30
    per = stos_brute_pairs.GPU_WORKER_DEVICE_BYTES
    reserve = stos_brute_pairs.GPU_WORKER_RESERVE_BYTES
    # srv: 128 cores, ~22.9 GB free on a 24 GB card with production running -> memory bound.
    assert stos_brute_pairs.auto_gpu_worker_count(128, int(22.9 * gib)) == (int(22.9 * gib) - reserve) // per
    # Few cores, plenty of memory -> core bound.
    assert stos_brute_pairs.auto_gpu_worker_count(6, 80 * gib) == 6
    # Almost no free memory still gives one worker.
    assert stos_brute_pairs.auto_gpu_worker_count(32, gib) == 1
    assert stos_brute_pairs.gpu_worker_memory_limit(reserve + 3 * per) == 3


def test_auto_workers_pool_cap_fits_a_masked_ds64_pair() -> None:
    """Automatic workers each get a pool cap above the 2.92 GB one masked ds64 pair held (RC1, 2026-11-21).

    RC1's GPU had ~8.6 GB in use by another lane; with the old 1.5 GB budget every pair hit the ~1.2 GB cap,
    and a 2.7 GB cap (-GpuWorkers 4) failed too. Expect at least 4 GB.
    """
    gib = 2 ** 30
    for free in (int(14.4 * gib), int(22.9 * gib), 6 * gib):
        workers = stos_brute_pairs.auto_gpu_worker_count(128, free)
        assert stos_brute_pairs.gpu_worker_pool_limit(workers, free) >= 4 * gib, (free, workers)


def test_create_executor_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """GPU workers for 0 (auto) or N > 1 on CuPy with more than one pair; capped at the pair count."""
    logger = mock.Mock()
    created: list[int] = []
    monkeypatch.setattr(block_mod.stos_brute_pairs, 'GpuWorkerPairExecutor',
                        lambda workers: created.append(workers) or mock.sentinel.gpu)
    monkeypatch.setattr(block_mod.stos_brute_pairs, 'gpu_worker_memory_limit', lambda free_bytes=None: 6)
    monkeypatch.setattr(block_mod.stos_brute_pairs, 'auto_gpu_worker_count', lambda: 6)

    monkeypatch.setattr(block_mod.nornir_imageregistration, 'UsingCupy', lambda: True)
    assert isinstance(block_mod._create_stos_brute_executor(1, 10, logger), stos_brute_pairs.InProcessPairExecutor)
    assert isinstance(block_mod._create_stos_brute_executor(4, 1, logger), stos_brute_pairs.InProcessPairExecutor)
    assert block_mod._create_stos_brute_executor(4, 10, logger) is mock.sentinel.gpu
    assert block_mod._create_stos_brute_executor(8, 3, logger) is mock.sentinel.gpu
    assert block_mod._create_stos_brute_executor(0, 10, logger) is mock.sentinel.gpu  # auto -> 6
    assert block_mod._create_stos_brute_executor(0, 2, logger) is mock.sentinel.gpu   # auto capped at pairs
    assert created == [4, 3, 6, 2]
    logger.warning.assert_not_called()
    assert block_mod._create_stos_brute_executor(16, 20, logger) is mock.sentinel.gpu  # over the memory fit
    logger.warning.assert_called_once()
    assert created[-1] == 16

    logger.reset_mock()
    monkeypatch.setattr(block_mod.nornir_imageregistration, 'UsingCupy', lambda: False)
    assert isinstance(block_mod._create_stos_brute_executor(4, 10, logger), stos_brute_pairs.InProcessPairExecutor)
    logger.warning.assert_called_once()
    assert isinstance(block_mod._create_stos_brute_executor(0, 10, logger), stos_brute_pairs.InProcessPairExecutor)
    logger.warning.assert_called_once()  # automatic on NumPy is quiet


def test_stos_brute_all_passes_gpu_workers_to_executor_choice() -> None:
    """The pipeline's GpuWorkers attribute and the count of pairs needing work pick the executor."""
    stos_map = mock.Mock()
    stos_map.Mappings = iter([_mapping(5, [4])])
    block_node = mock.Mock()
    block_node.GetOrCreateStosGroup.return_value = (False, mock.Mock())
    tasks = [mock.Mock(needs_work=True), mock.Mock(needs_work=False), mock.Mock(needs_work=True)]
    with mock.patch.object(block_mod, '_enumerate_brute_pair_tasks', return_value=tasks), \
            mock.patch.object(block_mod, '_create_stos_brute_executor', return_value=mock.sentinel.executor) as create, \
            mock.patch.object(block_mod, '_stos_brute_pairs', return_value=iter(())) as loop, \
            mock.patch.object(block_mod.os, 'makedirs'):
        list(block_mod.StosBruteAll({'Downsample': 16}, stos_map, block_node, 'TEM', 'Blob', _LOG_POLAR,
                                    mock.Mock(), GpuWorkers='3', OutputGroup='StosBrute16'))
    assert create.call_args.args[:2] == (3, 2)
    assert loop.call_args.args[6] is mock.sentinel.executor


def test_gpu_worker_entry_refuses_numpy(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A GPU worker that ended up on NumPy fails the pair instead of silently running on the CPU."""
    monkeypatch.setattr(stos_brute_pairs.nornir_imageregistration, 'UsingCupy', lambda: False)
    with mock.patch.object(stos_brute_pairs, 'run_stos_brute_pair') as run, \
            pytest.raises(RuntimeError, match='not on CuPy'):
        stos_brute_pairs.run_stos_brute_pair_on_gpu_worker(_fake_jobs(tmp_path, ['x'])[0])
    run.assert_not_called()


@pytest.fixture
def cupy_backend():
    """Run with the CuPy backend (skip without a usable GPU) and restore the previous one."""
    if not nornir_imageregistration.HasCupy():
        pytest.skip('CuPy not installed')
    previous = nornir_imageregistration.GetActiveComputationLib()
    nornir_imageregistration.SetActiveComputationLib(nornir_imageregistration.ComputationLib.cupy)
    if not nornir_imageregistration.UsingCupy():
        nornir_imageregistration.SetActiveComputationLib(previous)
        pytest.skip('CuPy runtime probe failed (no usable GPU)')
    yield
    nornir_imageregistration.SetActiveComputationLib(previous)


@pytest.mark.gpu
def test_gpu_workers_match_in_process_cupy(image_pair: dict[str, str], tmp_path: Path, cupy_backend) -> None:
    """Spawned CuPy workers write the same .stos bytes as an in-process CuPy registration."""
    reference = tmp_path / 'reference.stos'
    stos_brute_pairs.InProcessPairExecutor().submit(_job(image_pair, reference)).result()

    executor = stos_brute_pairs.GpuWorkerPairExecutor(2)
    try:
        futures = [executor.submit(_job(image_pair, tmp_path / f'w{i}.stos', name=f'w{i}')) for i in range(3)]
        results = [f.result(timeout=FUTURE_TIMEOUT_S) for f in futures]
    finally:
        executor.shutdown()

    assert all(r.pid != os.getpid() for r in results)
    assert all(r.gpu_pool_bytes is not None for r in results), 'workers must have run on CuPy'
    expected = reference.read_bytes()
    for i in range(3):
        assert (tmp_path / f'w{i}.stos').read_bytes() == expected


@pytest.mark.gpu
def test_gpu_worker_executor_cancel_stops_workers(image_pair: dict[str, str], tmp_path: Path, cupy_backend) -> None:
    """shutdown(cancel_pending=True) returns without waiting for queued registrations."""
    executor = stos_brute_pairs.GpuWorkerPairExecutor(1)
    futures = [executor.submit(_job(image_pair, tmp_path / f'c{i}.stos', name=f'c{i}')) for i in range(4)]
    started = time.perf_counter()
    executor.shutdown(cancel_pending=True)
    assert time.perf_counter() - started < 60
    assert not all(f.done() and not f.cancelled() and f.exception() is None for f in futures)


def _oom_fallback_job() -> stos_brute_pairs.StosBrutePairJob:
    """A job object for the OOM tests; run_stos_brute_pair is mocked, so only pair_name is read."""
    return mock.Mock(spec=stos_brute_pairs.StosBrutePairJob, pair_name='9-8')


def test_gpu_oom_pair_is_retried_after_releasing_memory():
    """RC1 2026-11-21: Thrust's std::bad_alloc in cupy.median stopped the stage; the pair must be retried."""
    done = mock.Mock(name='result')
    calls = [MemoryError('std::bad_alloc: cudaErrorMemoryAllocation: out of memory'), done]
    waits: list[float] = []
    with mock.patch.object(stos_brute_pairs, 'run_stos_brute_pair', side_effect=calls) as run, \
            mock.patch.object(stos_brute_pairs.nornir_imageregistration, 'ReleaseCupyMemoryPools') as release, \
            mock.patch.object(stos_brute_pairs.nornir_imageregistration, 'SetActiveComputationLib') as set_lib:
        assert stos_brute_pairs._run_pair_with_gpu_oom_fallback(_oom_fallback_job(), sleep=waits.append) is done
    assert run.call_count == 2
    assert release.call_count == 1
    assert waits == [stos_brute_pairs.GPU_WORKER_OOM_RETRY_WAITS_S[0]]
    set_lib.assert_not_called()


def _run_recording_gpu_calls(outcomes: Sequence[object], numpy_fallback: bool = True) -> tuple[object, list[object]]:
    """Run _run_pair_with_gpu_oom_fallback on scripted *outcomes*; return its result (or error) and the calls made.

    Each GPU attempt records 'run', each pool release 'release', each wait 'wait', each backend switch the library.
    """
    calls: list[object] = []
    remaining = list(outcomes)

    def run(_job: object) -> object:
        calls.append('run')
        outcome = remaining.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    with mock.patch.object(stos_brute_pairs, 'run_stos_brute_pair', side_effect=run), \
            mock.patch.object(nornir_imageregistration.mosaic_tileset, '_is_gpu_out_of_memory',
                              side_effect=lambda e: isinstance(e, (MemoryError, RuntimeError))), \
            mock.patch.object(stos_brute_pairs.nornir_imageregistration, 'ReleaseCupyMemoryPools',
                              side_effect=lambda: calls.append('release')), \
            mock.patch.object(stos_brute_pairs.nornir_imageregistration, 'SetActiveComputationLib',
                              side_effect=lambda lib, **_: calls.append(lib)):
        try:
            result: object = stos_brute_pairs._run_pair_with_gpu_oom_fallback(
                _oom_fallback_job(), sleep=lambda _s: calls.append('wait'), numpy_fallback=numpy_fallback)
        except Exception as e:  # noqa: BLE001 - the caller asserts on the error
            result = e
    return result, calls


def test_gpu_oom_pair_finishes_on_numpy_when_the_gpu_stays_full():
    done = mock.Mock(name='result')
    retries = len(stos_brute_pairs.GPU_WORKER_OOM_RETRY_WAITS_S)
    result, calls = _run_recording_gpu_calls([MemoryError('std::bad_alloc')] * (retries + 1) + [done])
    assert result is done
    lib = nornir_imageregistration.ComputationLib
    # The last GPU attempt's cache goes back to the driver before NumPy; then back to CuPy for the next pair.
    assert calls == ['run', 'release', 'wait'] * retries + ['run', 'release', lib.numpy, 'run', lib.cupy]


def test_gpu_oom_pair_deferred_by_the_worker_leaves_its_cache_returned():
    retries = len(stos_brute_pairs.GPU_WORKER_OOM_RETRY_WAITS_S)
    error, calls = _run_recording_gpu_calls([MemoryError('std::bad_alloc')] * (retries + 1), numpy_fallback=False)
    assert isinstance(error, stos_brute_pairs.GpuOutOfMemoryDeferredError)
    assert calls == ['run', 'release', 'wait'] * retries + ['run', 'release']


def test_pool_cap_pair_is_reported_at_once_with_its_cache_returned():
    """RC3-v2 2026-11-22: waiting cannot help a pair over the pool's own cap."""
    cap_oom = RuntimeError('Out of memory allocating 186,089,984 bytes (allocated so far: 4,813,854,720 bytes, '
                           'limit set to: 4,993,204,224 bytes).')
    error, calls = _run_recording_gpu_calls([cap_oom], numpy_fallback=False)
    assert isinstance(error, stos_brute_pairs.GpuPoolCapExceededError)
    assert calls == ['run', 'release']


def test_a_non_memory_error_is_not_retried():
    with mock.patch.object(stos_brute_pairs, 'run_stos_brute_pair', side_effect=ValueError('bad input')) as run, \
            mock.patch.object(stos_brute_pairs.nornir_imageregistration, 'ReleaseCupyMemoryPools') as release, \
            pytest.raises(ValueError):
        stos_brute_pairs._run_pair_with_gpu_oom_fallback(_oom_fallback_job(), sleep=lambda _s: None)
    assert run.call_count == 1
    release.assert_not_called()


def test_a_host_memory_error_is_not_a_gpu_oom():
    """A plain host MemoryError (no bad_alloc text) is not retried as a GPU shortage."""
    _is_gpu_out_of_memory = nornir_imageregistration.mosaic_tileset._is_gpu_out_of_memory
    assert _is_gpu_out_of_memory(MemoryError('std::bad_alloc'))
    assert not _is_gpu_out_of_memory(MemoryError('Unable to allocate 3.2 GiB for an array'))


def _brute_trace(control_number: int, mapped_numbers: list[int], missing_sections: set[int],
                 needs_work: dict[tuple[str, str], bool]) -> list[tuple]:
    """Run StosBrute on mock sections and return every observable effect, in order.

    Two filters per section (multi-filter), so the mapped x control order is visible.
    """
    names = {5: 'c', 4: 'a', 6: 'b', 3: 'd'}
    sections: dict[int, mock.Mock] = {}
    for number, label in names.items():
        if number in missing_sections:
            continue
        section = mock.Mock()
        section.MatchChannelFilterPattern.return_value = [mock.Mock(FullPath=f'{label}1'),
                                                           mock.Mock(FullPath=f'{label}2')]
        sections[number] = section
    block_node = mock.Mock()
    block_node.GetSection.side_effect = sections.get
    group = mock.Mock()
    group.FullPath = 'group'
    group.GetOrCreateSectionMapping.side_effect = lambda m: (True, mock.Mock(Parent=f'parent{m}'))
    block_node.GetOrCreateStosGroup.return_value = (True, group)
    logger = mock.Mock()
    trace: list[tuple] = []

    def _register(**kw):
        trace.append(('register', kw['mapped_filter'].FullPath, kw['control_filter'].FullPath, kw['output_path'],
                      kw['output_type'], kw['use_masks'], kw['test_for_flip']))
        return mock.Mock(Parent=f"done:{kw['mapped_filter'].FullPath}") if kw['mapped_filter'].FullPath != 'b2' \
            else None

    def _needs(stos_group, control, mapped, use_masks):
        return needs_work[(mapped.FullPath, control.FullPath)]

    with mock.patch.object(block_mod, 'brute_stos_needs_replacement', side_effect=_needs), \
            mock.patch.object(block_mod, 'FilterToFilterBruteRegistration', side_effect=_register), \
            mock.patch.object(block_mod, 'report_stos_work_progress',
                              side_effect=lambda *a, **k: trace.append(('progress', a, tuple(sorted(k.items()))))), \
            mock.patch.object(block_mod.nornir_buildmanager.volumemanager.stosgroupnode.StosGroupNode,
                              'GenerateStosFilename', side_effect=lambda c, m: f'{m.FullPath}-{c.FullPath}.stos'), \
            mock.patch.object(block_mod.os, 'makedirs'), \
            mock.patch('builtins.print', side_effect=lambda *a, **k: trace.append(('print',) + a)):
        mapping = _mapping(control_number, mapped_numbers)
        for yielded in block_mod.StosBrute({'Downsample': 32}, mapping, block_node, 'TEM', 'Blob', _LOG_POLAR,
                                           logger):
            trace.append(('yield', yielded if isinstance(yielded, str) else
                          getattr(yielded, 'Parent', yielded) if yielded is not block_node else 'block'))
    trace.append(('debug', tuple(c.args for c in logger.debug.call_args_list)))
    trace.append(('other_logs', logger.error.call_count, logger.warning.call_count, logger.info.call_count))
    return trace


def test_stos_brute_pair_order_logs_and_progress_unchanged() -> None:
    """StosBrute visits mapped x control pairs in the same order with the same logs and progress totals.

    Mapped 4, a stale section 99 (skipped, debug log), and mapped 6 whose second filter yields no stos.
    The pair at (mapped a2, control c1) does not need work, so the progress total is 7 of 8.
    """
    needs = {(m + str(i), 'c' + str(j)): True for m in 'ab' for i in (1, 2) for j in (1, 2)}
    needs[('a2', 'c1')] = False
    trace = _brute_trace(5, [4, 99, 6], {99}, needs)
    expected_pairs = [('a1', 'c1'), ('a1', 'c2'), ('a2', 'c1'), ('a2', 'c2'),
                      ('b1', 'c1'), ('b1', 'c2'), ('b2', 'c1'), ('b2', 'c2')]
    registers = [t for t in trace if t[0] == 'register']
    assert [(t[1], t[2]) for t in registers] == expected_pairs
    assert [t[3] for t in registers] == [f'{m}-{c}.stos' for m, c in expected_pairs]
    assert [t[0] for t in trace].count('progress') == 1 + 6  # initial 0/7 plus completed non-None pairs
    progress = [(t[1], t[2]) for t in trace if t[0] == 'progress']
    assert progress[0][0][1:3] == (0, 7)
    assert [p[0][1] for p in progress] == [0, 1, 2, 3, 4, 5, 6]
    assert {p[0][2] for p in progress} == {7}
    stale = "StosBrute skips mapping 5 <- 99: section 99 is not in the block (stale mapping)"
    assert trace[-2] == ('debug', ((stale,),))
    assert trace[-1] == ('other_logs', 0, 0, 0)
    assert [t for t in trace if t[0] == 'print'][:4] == [('print', '\tMap - a1'), ('print', '\tCtrl - c1'),
                                                         ('print', '\tMap - a1'), ('print', '\tCtrl - c2')]
    kinds = [t[0] if t[0] != 'yield' else t[1] for t in trace]
    assert kinds[:8] == ['block', 'progress', 'print', 'print', 'parent4', 'register', 'progress', 'done:a1']


def test_stos_brute_stale_control_logs_and_registers_nothing() -> None:
    """A control section missing from the block gives one debug log and no work."""
    trace = _brute_trace(5, [4], {5}, {})
    stale = "StosBrute skips mappings to control section 5: it is not in the block (stale mapping)"
    assert trace == [('debug', ((stale,),)), ('other_logs', 0, 0, 0)]
