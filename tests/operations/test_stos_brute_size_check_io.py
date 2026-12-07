"""StosBrute's input-image size check costs no I/O on current pairs and no header reads on unchanged images.

James, q001067 (2026-12-07), "both": the size check (7ed250d) runs only for pairs StosBrute will compute, and takes
sizes from the recorded Dimensions, trusted while the file is unchanged since its ValidationTime (one stat), instead
of reading headers. A rescaled input image changes its file size, so its .stos is stale and the pair reaches the check.
"""
from __future__ import annotations

import builtins
import collections
import contextlib
import importlib.util
import logging
import os
import time
from collections.abc import Iterator
from typing import cast
from unittest import mock

import numpy as np
from nornir_imageregistration.files.stosfile import StosFile
from nornir_imageregistration.transforms.factory import CreateRigidTransform
from PIL import Image

import nornir_buildmanager.operations.block as block_mod
from nornir_buildmanager.volumemanager import (
    BlockNode,
    FilterNode,
    StosGroupNode,
    XContainerElementWrapper,
)

_spec = importlib.util.spec_from_file_location(
    '_stos_brute_image_size_fixture', os.path.join(os.path.dirname(__file__), 'test_stos_brute_image_size.py'))
assert _spec is not None and _spec.loader is not None
_fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fixture)

_STAT_FUNCTIONS = (('os', 'stat'), ('os.path', 'exists'), ('os.path', 'isfile'), ('os.path', 'isdir'),
                   ('os.path', 'getsize'), ('os.path', 'getmtime'))


@contextlib.contextmanager
def _count_io(base: str) -> Iterator[collections.Counter[str]]:
    """Count stat-like calls ('stat') and file opens ('open', 'image_open' for .png) on paths under ``base``."""
    counts: collections.Counter[str] = collections.Counter()
    base = os.path.normcase(os.path.abspath(base))

    def _under_base(path: object) -> bool:
        return isinstance(path, (str, os.PathLike)) and os.path.normcase(
            os.path.abspath(os.fspath(path))).startswith(base)  # type: ignore[arg-type]

    def _wrap(kind: str, real):
        def _counted(path, *args, **kwargs):
            if _under_base(path):
                counts[kind] += 1
                if kind == 'open' and os.fspath(path).lower().endswith('.png'):
                    counts['image_open'] += 1
            return real(path, *args, **kwargs)
        return _counted

    with contextlib.ExitStack() as stack:
        for module_name, name in _STAT_FUNCTIONS:
            module = os if module_name == 'os' else os.path
            stack.enter_context(mock.patch.object(module, name, _wrap('stat', getattr(module, name))))
        stack.enter_context(mock.patch.object(builtins, 'open', _wrap('open', builtins.open)))
        yield counts


def _block(volume: XContainerElementWrapper) -> BlockNode:
    return cast(BlockNode, volume.find('Block'))


def _filters(volume: XContainerElementWrapper, number: int) -> list[FilterNode]:
    channel = _block(volume).GetSection(number).GetChannel('TEM')
    return [cast(FilterNode, channel.GetFilter('Mask')), cast(FilterNode, channel.GetFilter('Blob'))]


def _group(volume: XContainerElementWrapper) -> StosGroupNode:
    return cast(StosGroupNode, _block(volume).GetStosGroup('StosBrute', _fixture.DOWNSAMPLE))


def _record_validated_metadata(volume: XContainerElementWrapper) -> None:
    """Record Dimensions, Checksum and ValidationTime on every image, as a validated volume has them."""
    for number in (695, 696):
        for filter_node in _filters(volume, number):
            for image in filter_node.Imageset.Images:
                _ = image.Dimensions
                _ = image.Checksum
                image.UpdateValidationTime()


def _register(volume: XContainerElementWrapper) -> None:
    """Write the pair's .stos and record its input checksums, as a finished StosBrute does."""
    prepared = _fixture._prepare(volume, mock.Mock(spec=logging.Logger))
    assert prepared is not None and prepared.action == block_mod.BrutePairAction.COMPUTE
    job = prepared.job
    shape = np.array((120, 160))
    transform = CreateRigidTransform((0, 0), 0.0, shape, shape)
    StosFile.Create(job.target_image_path, job.source_image_path, transform,
                    job.target_mask_path, job.source_mask_path).Save(prepared.stos_node.FullPath)
    block_mod.finish_filter_to_filter_brute_registration(
        _group(volume),
        block_mod.BrutePairPrepared(stos_node=prepared.stos_node, action=block_mod.BrutePairAction.MANUAL),
        _filters(volume, 695)[1], _filters(volume, 696)[1])


def _measure(volume: XContainerElementWrapper, base: str, *, check: bool):
    """Prepare the pair once, counting I/O; with ``check`` False the size check is replaced by a no-op."""
    logger = mock.Mock(spec=logging.Logger)
    with contextlib.ExitStack() as stack:
        if not check:
            stack.enter_context(mock.patch.object(block_mod, 'registration_image_size_error', return_value=None))
        counts = stack.enter_context(_count_io(base))
        prepared = _fixture._prepare(volume, logger)
    return prepared, counts


def test_a_current_pair_pays_no_io_for_the_size_check(tmp_path) -> None:
    volume, _ = _fixture._volume(str(tmp_path))
    _record_validated_metadata(volume)
    _register(volume)
    _measure(volume, str(tmp_path), check=True)  # warm per-process caches

    prepared, without_check = _measure(volume, str(tmp_path), check=False)
    assert prepared is not None and prepared.action == block_mod.BrutePairAction.CURRENT
    prepared, with_check = _measure(volume, str(tmp_path), check=True)
    assert prepared is not None and prepared.action == block_mod.BrutePairAction.CURRENT

    assert with_check == without_check


def test_a_computed_pair_with_unchanged_images_reads_no_headers(tmp_path) -> None:
    volume, _ = _fixture._volume(str(tmp_path))
    _record_validated_metadata(volume)
    _measure(volume, str(tmp_path), check=True)  # warm per-process caches

    prepared, without_check = _measure(volume, str(tmp_path), check=False)
    assert prepared is not None and prepared.action == block_mod.BrutePairAction.COMPUTE
    prepared, with_check = _measure(volume, str(tmp_path), check=True)
    assert prepared is not None and prepared.action == block_mod.BrutePairAction.COMPUTE

    assert with_check['image_open'] == without_check['image_open'] == 0
    assert with_check['open'] == without_check['open']
    # One stat per input image and mask (4), the ValidationTime test; none for the reference images.
    assert with_check['stat'] - without_check['stat'] == 4


def test_an_image_rescaled_after_its_stos_was_written_makes_the_pair_stale_and_fails_it(tmp_path) -> None:
    volume, paths = _fixture._volume(str(tmp_path))
    _record_validated_metadata(volume)
    _register(volume)
    blob = paths[696]['blob']
    half = (_fixture.FULL[1] // _fixture.DOWNSAMPLE // 2, _fixture.FULL[0] // _fixture.DOWNSAMPLE // 2)
    Image.open(blob).resize(half).save(blob)
    later = time.time() + 10  # rescaled well after the .stos was written and the image validated
    os.utime(blob, (later, later))
    logger = mock.Mock(spec=logging.Logger)

    prepared = _fixture._prepare(volume, logger)

    assert prepared is None
    messages = [call.args[0] % call.args[1:] for call in logger.error.call_args_list]
    assert any('696 -> 695' in m and '160x120' in m and '80x60' in m for m in messages), messages
    group = _group(volume)
    control_blob, mapped_blob = _filters(volume, 695)[1], _filters(volume, 696)[1]
    assert group.GetStosTransformNode(control_blob, mapped_blob) is None
    image = cast(FilterNode, mapped_blob).Imageset.GetImage(_fixture.DOWNSAMPLE)
    assert image is not None and image.attrib['Dimensions'] == '80 60'  # the header was read and recorded


def test_an_image_without_recorded_dimensions_has_its_header_read_and_recorded(tmp_path) -> None:
    volume, _ = _fixture._volume(str(tmp_path))  # images carry no Dimensions or ValidationTime
    for number in (695, 696):
        for filter_node in _filters(volume, number):
            for image in filter_node.Imageset.Images:
                _ = image.Checksum
    logger = mock.Mock(spec=logging.Logger)

    prepared = _fixture._prepare(volume, logger)

    assert prepared is not None and prepared.action == block_mod.BrutePairAction.COMPUTE
    logger.error.assert_not_called()
    image = _filters(volume, 696)[1].Imageset.GetImage(_fixture.DOWNSAMPLE)
    assert image is not None and image.attrib['Dimensions'] == '160 120'
    assert not image.NeedsValidation  # the size matched the recorded Checksum, so the next run trusts the record
