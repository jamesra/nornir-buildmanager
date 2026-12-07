"""Picklable workers and bounded pool dispatch for STOS group operations."""

from __future__ import annotations

import collections
import logging
import os
import shutil
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

import nornir_imageregistration
import nornir_imageregistration.transforms
import nornir_shared.files
from nornir_imageregistration.files import stosfile
from nornir_buildmanager.validation.stos_image_check import (
    ImageCheckSnapshot,
    is_stos_input_image_outdated,
)
import nornir_pools

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LinearBlendResult:
    """Outcome of linear-blending one STOS file."""

    changed: bool
    inv_corr_before: float
    inv_corr_after: float
    flip_ud: bool
    max_displacement: float
    orientation_flipped: bool


@dataclass(frozen=True)
class ScaleStosResult:
    """Outcome of scaling one STOS file."""

    generated: bool


class RefineScanDecision(Enum):
    """Outcome of a path-based STOS grid refine need-check."""

    SKIP = 'skip'
    MANUAL_COPY = 'manual_copy'
    REFINE = 'refine'
    INVALIDATE_THEN_REFINE = 'invalidate_then_refine'


@dataclass(frozen=True)
class RefineScanSnapshot:
    """Read-only facts for deciding whether a STOS pair needs grid refine."""

    output_stos_path: str
    input_stos_path: str
    input_checksum: str
    input_transform_path: str | None
    locked: bool
    has_input_transform_checksum_attr: bool
    stored_input_transform_checksum: str | None
    manual_path: str | None
    mapped_section: int
    control_section: int
    image_checks: tuple[ImageCheckSnapshot, ...]
    input_transform_name: str | None = None
    input_transform_type: str | None = None
    input_transform_cropbox: Any = None
    output_input_transform: str | None = None
    output_input_transform_type: str | None = None
    output_input_transform_cropbox: Any = None


@dataclass(frozen=True)
class RefineScanDecisionResult:
    """Decision plus human-readable reason for one refine scan snapshot."""

    decision: RefineScanDecision
    reason: str


@dataclass
class StosGroupPoolJob:
    """One parallel STOS group task; context stays on the main process."""

    name: str
    func: Callable[..., Any]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    context: Any = None


def linear_blend_stos_file(input_path: str,
                           output_path: str,
                           min_blend: float | None,
                           travel_limit: float | None,
                           ignore_rotation: bool,
                           reblend_iterations: int,
                           reblend_tolerance: float | None,
                           max_blend: float | None = None) -> LinearBlendResult:
    """Copy, linear-blend, and save one STOS transform file."""
    shutil.copyfile(input_path, output_path)
    loaded_output_stos = stosfile.StosFile.Load(output_path)
    transform_obj = nornir_imageregistration.transforms.LoadTransform(
        loaded_output_stos.Transform)  # type: ignore[arg-type]

    inv_corr_before = 0.0
    flip_ud = False
    max_displacement = 0.0
    inv_corr_after = 0.0

    if isinstance(transform_obj, nornir_imageregistration.IControlPoints):
        inv_corr_before = nornir_imageregistration.transforms.utils.estimate_inverse_map_y_correlation(
            transform_obj)
        rigid_fit = nornir_imageregistration.transforms.converters.ConvertControlPointsToRigidTransformForBlend(
            transform_obj,
            ignore_rotation=ignore_rotation)
        flip_ud = bool(getattr(rigid_fit, 'flip_ud', False))

    blend_kwargs: dict[str, Any] = {
        'min_blend': min_blend,
        'travel_limit': travel_limit,
        'ignore_rotation': ignore_rotation,
        'reblend_iterations': reblend_iterations,
    }
    if reblend_tolerance is not None:
        blend_kwargs['reblend_tolerance'] = reblend_tolerance
    if max_blend is not None:
        blend_kwargs['max_blend'] = max_blend

    transform_changed = loaded_output_stos.BlendWithLinear(**blend_kwargs)

    if isinstance(transform_obj, nornir_imageregistration.IControlPoints):
        output_transform = nornir_imageregistration.transforms.LoadTransform(
            loaded_output_stos.Transform)  # type: ignore[arg-type]
        if not isinstance(output_transform, nornir_imageregistration.IControlPoints):
            # min_blend 1 returns the rigid fit itself. Viking reads only control-point (and Rigid2D) stos
            # transforms, so write the rigid fit at the input's control points, keeping its mesh or grid type.
            output_transform = nornir_imageregistration.transforms.utils.BlendTransforms(
                transform_obj, output_transform, min_blend=1.0)
            loaded_output_stos.Transform = output_transform.ToITKString()
            transform_changed = True
        inv_corr_after = nornir_imageregistration.transforms.utils.estimate_inverse_map_y_correlation(
            output_transform)
        before_targets = nornir_imageregistration.transforms.utils._as_numpy_points(
            transform_obj.TargetPoints)
        after_targets = nornir_imageregistration.transforms.utils._as_numpy_points(
            output_transform.TargetPoints)
        max_displacement = float(np.max(np.linalg.norm(after_targets - before_targets, axis=1)))

    orientation_flipped = (
        abs(inv_corr_before) >=
        nornir_imageregistration.transforms.utils.INVERSE_MAP_Y_CORRELATION_THRESHOLD
        and inv_corr_after != 0.0
        and np.sign(inv_corr_before) != np.sign(inv_corr_after))

    log_msg = (
        f"LinearBlend {output_path}: "
        f"inv_corr {inv_corr_before:.6f} -> {inv_corr_after:.6f}, "
        f"flip_ud={flip_ud}, max_displacement={max_displacement:.3f}, "
        f"changed={transform_changed}")
    if orientation_flipped:
        _logger.warning("%s ORIENTATION_SIGN_FLIP", log_msg)
    else:
        _logger.info(log_msg)

    if transform_changed:
        loaded_output_stos.Save(output_path)

    return LinearBlendResult(
        changed=transform_changed,
        inv_corr_before=inv_corr_before,
        inv_corr_after=inv_corr_after,
        flip_ud=flip_ud,
        max_displacement=max_displacement,
        orientation_flipped=orientation_flipped,
    )


def scale_stos_file(input_stos_path: str,
                    output_stos_path: str,
                    input_downsample: int,
                    output_downsample: int,
                    control_image_path: str,
                    mapped_image_path: str,
                    control_mask_path: str | None,
                    mapped_mask_path: str | None,
                    use_masks: bool | None) -> ScaleStosResult:
    """Scale one STOS file to a new downsample level when metadata differs."""
    input_stos = stosfile.StosFile.Load(input_stos_path)
    if stosfile.transform_text_contains_nonfinite(input_stos.Transform):
        raise ValueError(f"NaN/Inf values in input STOS transform: {input_stos_path}")
    if use_masks is None:
        use_masks = input_stos.HasMasks

    if not (stosfile.paths_refer_to_same_file(input_stos.ControlImageFullPath, control_image_path) and
            stosfile.paths_refer_to_same_file(input_stos.MappedImageFullPath, mapped_image_path) and
            stosfile.paths_refer_to_same_file(input_stos.ControlMaskFullPath, control_mask_path) and
            stosfile.paths_refer_to_same_file(input_stos.MappedMaskFullPath, mapped_mask_path) and
            output_downsample == input_downsample and
            input_stos.HasMasks == use_masks):
        modified_input_stos = input_stos.ChangeTransformPixelSpacing(
            oldspacing=input_downsample,
            newspacing=output_downsample,
            ControlImageFullPath=control_image_path,
            MappedImageFullPath=mapped_image_path,
            ControlMaskFullPath=control_mask_path,
            MappedMaskFullPath=mapped_mask_path)
        modified_input_stos.Save(output_stos_path)
        return ScaleStosResult(generated=True)

    return ScaleStosResult(generated=False)


def resolve_stos_group_workers(workers: int | None) -> int | None:
    """Return the effective STOS group worker count for the active computation backend."""
    if workers == 1:
        return 1
    if nornir_imageregistration.UsingCupy() and (workers is None or workers > 1):
        if workers is not None and workers > 1:
            _logger.warning(
                "STOS group workers capped to 1 with CuPy backend (requested %s); "
                "multiple CUDA worker processes are unsafe on a single GPU.",
                workers,
            )
        return 1
    return workers


def default_max_in_flight(workers: int | None) -> int:
    """Return the in-flight task cap for STOS group parallel dispatch."""
    workers = resolve_stos_group_workers(workers)
    if workers is not None and workers > 0:
        return workers
    return os.cpu_count() or 4


def default_refine_scan_workers() -> int:
    """Return the thread-pool size for path-based STOS refine scan checks."""
    return min(32, (os.cpu_count() or 4) + 4)


def _input_file_newer_than_output(input_path: str | None, output_path: str) -> bool:
    """True when the input transform file mtime is significantly newer than the output file.

    "Significantly" absorbs SMB client/server mtime skew; see
    :func:`nornir_shared.files.mtime_skew_tolerance_ns`.
    """
    if not input_path or not os.path.exists(input_path) or not os.path.exists(output_path):
        return False
    try:
        return bool(nornir_shared.files.path_is_significantly_newer(input_path, output_path))
    except OSError:
        return False


def _output_matches_input_checksum(snapshot: RefineScanSnapshot) -> bool:
    """Return whether stored output metadata matches the scanned input checksum."""
    if snapshot.stored_input_transform_checksum != snapshot.input_checksum:
        return False
    if snapshot.input_transform_name is not None:
        if snapshot.output_input_transform != snapshot.input_transform_name:
            return False
        if snapshot.output_input_transform_type != snapshot.input_transform_type:
            return False
        if snapshot.output_input_transform_cropbox != snapshot.input_transform_cropbox:
            return False
    return True


def _manual_override_needs_copy(snapshot: RefineScanSnapshot) -> tuple[bool, str]:
    """Return whether output-group Manual must be copied onto the group-root product.

    Contract (same as StosBrute ``brute_stos_needs_replacement``):
    A ``Manual/<pair>.stos`` under the *output* StosGroup is the product for that
    pair. Refine must not run. Copy Manual to the group root when the root file is
    missing, unloadable, or its transform checksum differs from Manual. Also recopy
    when VolumeData ``InputTransformChecksum`` does not equal the Manual checksum
    (meta can claim Manual while a prior Automatic/Grid file still sits on disk).

    Downstream stages then scale that root file into the next group's ``Automatic/``.
    """
    assert snapshot.manual_path is not None
    try:
        manual_checksum = stosfile.StosFile.LoadChecksum(snapshot.manual_path)
    except (OSError, FileNotFoundError, ValueError, TypeError) as exc:
        return True, f'manual override unreadable ({exc})'

    if not os.path.exists(snapshot.output_stos_path):
        return True, 'manual override present and output missing'

    try:
        output_checksum = stosfile.StosFile.LoadChecksum(snapshot.output_stos_path)
    except (OSError, FileNotFoundError, ValueError, TypeError):
        return True, 'manual override present; existing output is not a valid STOS file'

    if output_checksum != manual_checksum:
        return True, 'manual override checksum differs from group-root output'

    stored = snapshot.stored_input_transform_checksum
    if stored is not None and stored != manual_checksum:
        return True, 'InputTransformChecksum does not match manual override'

    return False, 'output matches manual override'


def decide_stos_grid_refine_need(snapshot: RefineScanSnapshot) -> RefineScanDecisionResult:
    """Decide whether a STOS pair needs refine using path/checksum facts only.

    Manual override (output-group ``Manual/``) always wins over refine: see
    :func:`_manual_override_needs_copy`. Without Manual, rebuild when images,
    ``InputTransformChecksum``, or input-file mtime say the product is stale.
    """
    output_exists = os.path.exists(snapshot.output_stos_path)

    # Manual is the product. Never refine when it is present; only copy or skip.
    if snapshot.manual_path is not None:
        needs_copy, reason = _manual_override_needs_copy(snapshot)
        if not needs_copy:
            return RefineScanDecisionResult(RefineScanDecision.SKIP, reason)
        if snapshot.locked:
            return RefineScanDecisionResult(
                RefineScanDecision.SKIP,
                'output transform is locked')
        return RefineScanDecisionResult(RefineScanDecision.MANUAL_COPY, reason)

    if not output_exists:
        return RefineScanDecisionResult(
            RefineScanDecision.REFINE,
            'output transform file missing')

    rebuild_reason: str | None = None
    for check in snapshot.image_checks:
        if is_stos_input_image_outdated(check, snapshot.output_stos_path):
            rebuild_reason = 'input images outdated'
            break

    if rebuild_reason is None and not snapshot.has_input_transform_checksum_attr:
        rebuild_reason = (
            'InputTransformChecksum attribute is required on transform element and was not found')

    if rebuild_reason is None and not _output_matches_input_checksum(snapshot):
        rebuild_reason = 'input transform checksum mismatch'

    if rebuild_reason is None and _input_file_newer_than_output(
            snapshot.input_transform_path, snapshot.output_stos_path):
        rebuild_reason = 'input transform file is newer than refine output'

    if rebuild_reason is None and not stosfile.StosFile.IsValid(snapshot.output_stos_path):
        rebuild_reason = 'existing refine output is not a valid STOS file'

    if rebuild_reason is not None:
        if snapshot.locked:
            return RefineScanDecisionResult(
                RefineScanDecision.SKIP,
                'output transform is locked')
        return RefineScanDecisionResult(
            RefineScanDecision.INVALIDATE_THEN_REFINE,
            rebuild_reason)

    if snapshot.locked:
        return RefineScanDecisionResult(
            RefineScanDecision.SKIP,
            'output transform is locked')

    return RefineScanDecisionResult(
        RefineScanDecision.SKIP,
        'existing output matches input transform')


def decide_stos_grid_refine_needs(
        snapshots: Sequence[RefineScanSnapshot],
        *,
        max_workers: int | None = None) -> list[RefineScanDecisionResult]:
    """Run :func:`decide_stos_grid_refine_need` over *snapshots* with a thread pool."""
    if not snapshots:
        return []

    if len(snapshots) == 1:
        return [decide_stos_grid_refine_need(snapshots[0])]

    workers = max_workers if max_workers is not None else default_refine_scan_workers()
    workers = max(1, min(workers, len(snapshots)))
    with nornir_pools.InstrumentedThreadPoolExecutor('stos-refine-scan', max_workers=workers) as executor:
        return list(executor.map(decide_stos_grid_refine_need, snapshots))


def refine_scan_sort_key(snapshot: RefineScanSnapshot) -> tuple[int, int, str]:
    """Stable sort key for refine work: mapped section, control section, basename."""
    return (
        snapshot.mapped_section,
        snapshot.control_section,
        os.path.basename(snapshot.output_stos_path),
    )


def run_bounded_stos_jobs(pool: Any,
                        jobs: Sequence[StosGroupPoolJob],
                        *,
                        max_in_flight: int | None = None) -> Iterator[tuple[StosGroupPoolJob, Any]]:
    """Submit STOS jobs with bounded concurrency; yield each completed job and result."""
    if not jobs:
        return

    if max_in_flight is None:
        max_in_flight = default_max_in_flight(None)
    max_in_flight = max(1, max_in_flight)

    if len(jobs) <= 1 or pool is None:
        for job in jobs:
            yield job, job.func(*job.args, **job.kwargs)
        return

    pending: collections.deque[StosGroupPoolJob] = collections.deque(jobs)
    in_flight: collections.deque[tuple[StosGroupPoolJob, Any]] = collections.deque()

    while pending or in_flight:
        while pending and len(in_flight) < max_in_flight:
            job = pending.popleft()
            task = pool.add_task(job.name, job.func, *job.args, **job.kwargs)
            in_flight.append((job, task))
        if not in_flight:
            break
        job, task = in_flight.popleft()
        yield job, task.wait_return()
