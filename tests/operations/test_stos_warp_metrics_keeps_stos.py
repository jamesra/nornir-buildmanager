"""CalculateStosGroupWarpMetrics must never delete the group's .stos files.

Docs RC (2026-12-06, prod-1.7.34 and dev): a second identical ``CalculateStosGroupWarpMetrics`` run deleted
the group's .stos pair files, and so did a re-run after touching the .stos. GetOrCreateHistogramNodeHelper
compared the input transform node with itself (``InputTransformNode.CleanIfInputTransformMismatched(
InputTransformNode)``); a transform's own InputTransform attributes name its input, not itself, so the
check failed and cleaned the transform node and its file. Under ``-no-delete`` the same bug appended one
more <Histogram> node per run.
"""
from __future__ import annotations

import os
from typing import cast

import numpy as np
import pytest
from nornir_imageregistration.transforms import MeshWithRBFFallback

from nornir_buildmanager import build, no_delete
from nornir_buildmanager.metadatautils import (
    GetOrCreateHistogramNodeHelper,
    GetOrCreateImageNodeHelper,
)
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    SectionMappingsNode,
    SectionNode,
    StosGroupNode,
    TransformNode,
    VolumeManager,
    XContainerElementWrapper,
)

MAPPED = 696
CONTROL = 695


def _stos_text() -> str:
    """A small mesh .stos whose centre point is displaced, so the warp metrics are non-trivial."""
    target = np.array([[0, 0], [0, 100], [100, 0], [100, 100], [50, 50]], dtype=float)
    source = target.copy()
    source[4] += (8, 3)
    transform = MeshWithRBFFallback(np.hstack([target, source]))
    return f"control.png\nmapped.png\n0\n0\n1 1 101 101\n1 1 101 101\n{transform.ToITKString()}\n"


def _section(block: BlockNode, number: int) -> None:
    _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(number), 'Number')
    _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    channel.UpdateOrAddChildByAttrib(FilterNode.Create('Leveled'), 'Name')


def make_volume(base: str) -> str:
    """Sections 695 and 696, stos group Grid32 holding the mesh pair 696 -> 695, and FinalStosMap 695 <- 696."""
    path = os.path.join(base, 'vol')
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    for number in (CONTROL, MAPPED):
        _section(block, number)
    _, group = block.GetOrCreateStosGroup('Grid32', 32)
    _, mapping = group.GetOrCreateSectionMapping(MAPPED)
    stos_path = StosGroupNode.GenerateStosFilenameFromParts(MAPPED, CONTROL, 'TEM', 'Leveled', 'TEM', 'Leveled')
    node = TransformNode.Create(str(CONTROL), 'Grid', stos_path, {
        'ControlSectionNumber': str(CONTROL), 'MappedSectionNumber': str(MAPPED),
        'ControlChannelName': 'TEM', 'ControlFilterName': 'Leveled',
        'MappedChannelName': 'TEM', 'MappedFilterName': 'Leveled'})
    # A stos transform names its own input (here the Grid64 pair it was refined from), never itself.
    node.attrib.update({'InputTransform': 'Grid64', 'InputTransformType': 'Grid', 'InputTransformChecksum': 'abc'})
    mapping.append(node)
    os.makedirs(os.path.dirname(node.FullPath), exist_ok=True)
    with open(node.FullPath, 'w') as f:
        f.write(_stos_text())
    block.GetOrCreateStosMap('FinalStosMap').AddMapping(CONTROL, MAPPED)
    VolumeManager.Save(volume)
    return path


def _run(volume_dir: str, *extra: str) -> None:
    build.Execute([volume_dir, '-debug', *extra, 'CalculateStosGroupWarpMetrics', '-StosGroup', 'Grid',
                   '-Downsample', '32', '-StosMap', 'FinalStosMap'])


def _mapping(volume_dir: str) -> SectionMappingsNode:
    volume = VolumeManager.Load(volume_dir)
    group = volume.find('Block').GetStosGroup('Grid32', 32)
    return group.GetSectionMapping(MAPPED)


def _assert_stos_kept(volume_dir: str) -> SectionMappingsNode:
    mapping = _mapping(volume_dir)
    transforms = list(mapping.findall('Transform'))
    assert len(transforms) == 1, 'the .stos transform node was removed'
    assert os.path.exists(transforms[0].FullPath), 'the .stos file was deleted'
    return mapping


@pytest.fixture(autouse=True)
def _reset_no_delete():
    yield
    no_delete.set_no_delete(False)


def test_second_identical_run_keeps_stos(tmp_path) -> None:
    volume_dir = make_volume(str(tmp_path))
    _run(volume_dir)
    mapping = _assert_stos_kept(volume_dir)
    assert len(list(mapping.findall('Histogram'))) == 1
    group_dir = os.path.dirname(mapping.find('Transform').FullPath)
    assert os.path.exists(os.path.join(group_dir, 'warp_' + mapping.find('Transform').Path[:-5] + '.png'))

    _run(volume_dir)
    mapping = _assert_stos_kept(volume_dir)
    assert len(list(mapping.findall('Histogram'))) == 1


def test_rerun_after_touching_stos_keeps_stos(tmp_path) -> None:
    volume_dir = make_volume(str(tmp_path))
    _run(volume_dir)
    stos_path = _assert_stos_kept(volume_dir).find('Transform').FullPath
    later = os.path.getmtime(stos_path) + 120
    os.utime(stos_path, (later, later))

    _run(volume_dir)
    _assert_stos_kept(volume_dir)


def test_rerun_after_deleting_histogram_keeps_stos(tmp_path) -> None:
    volume_dir = make_volume(str(tmp_path))
    _run(volume_dir)
    histogram = _assert_stos_kept(volume_dir).find('Histogram')
    os.remove(histogram.DataFullPath)

    _run(volume_dir)
    mapping = _assert_stos_kept(volume_dir)
    histograms = list(mapping.findall('Histogram'))
    assert len(histograms) == 1
    assert os.path.exists(histograms[0].DataFullPath)


def test_no_delete_reruns_keep_one_histogram_node(tmp_path) -> None:
    volume_dir = make_volume(str(tmp_path))
    for _ in range(4):
        _run(volume_dir, '-no-delete')
    mapping = _assert_stos_kept(volume_dir)
    assert len(list(mapping.findall('Histogram'))) == 1


def _changed_stos_mapping(tmp_path) -> tuple[SectionMappingsNode, TransformNode]:
    """A mapping whose histogram and warp image were made from an earlier version of the .stos."""
    volume_dir = make_volume(str(tmp_path))
    _run(volume_dir)
    mapping = _assert_stos_kept(volume_dir)
    transform = mapping.find('Transform')
    for node in [mapping.find('Histogram'), *mapping.findall('Image')]:
        node.attrib['InputTransformChecksum'] = 'older-stos'
    return mapping, transform


def test_histogram_helper_replaces_mismatched_histogram(tmp_path) -> None:
    mapping, transform = _changed_stos_mapping(tmp_path)
    old = mapping.find('Histogram')

    created, histogram = GetOrCreateHistogramNodeHelper(mapping, old.DataNode.Path, old.ImageNode.Path,
                                                        transform, Type=old.attrib['Type'])

    assert created
    assert histogram is not old
    assert list(mapping.findall('Histogram')) == [histogram]
    assert histogram.InputTransformChecksum == transform.Checksum
    assert list(mapping.findall('Transform')) == [transform]
    assert os.path.exists(transform.FullPath)


def test_image_helper_keeps_transform(tmp_path) -> None:
    mapping, transform = _changed_stos_mapping(tmp_path)
    old = mapping.find('Image')

    created, image = GetOrCreateImageNodeHelper(mapping, old.Path, transform)

    assert created
    assert image is not old
    assert list(mapping.findall('Transform')) == [transform]
    assert os.path.exists(transform.FullPath)


def test_histogram_helper_reuses_mismatched_histogram_under_no_delete(tmp_path) -> None:
    mapping, transform = _changed_stos_mapping(tmp_path)
    old = mapping.find('Histogram')
    no_delete.set_no_delete(True)

    created, histogram = GetOrCreateHistogramNodeHelper(mapping, old.DataNode.Path, old.ImageNode.Path,
                                                        transform, Type=old.attrib['Type'])

    assert not created
    assert histogram is old
    assert list(mapping.findall('Histogram')) == [old]
    assert list(mapping.findall('Transform')) == [transform]


def test_image_helper_reuses_mismatched_image_under_no_delete(tmp_path) -> None:
    mapping, transform = _changed_stos_mapping(tmp_path)
    old = mapping.find('Image')
    no_delete.set_no_delete(True)

    created, image = GetOrCreateImageNodeHelper(mapping, old.Path, transform)

    assert not created
    assert image is old
    assert list(mapping.findall('Image')) == [old]


def test_two_transforms_in_a_mapping_keep_their_own_histograms(tmp_path) -> None:
    """Each transform's histogram is found by its data file, not as the mapping's first Histogram."""
    volume_dir = make_volume(str(tmp_path))
    volume = VolumeManager.Load(volume_dir)
    mapping = volume.find('Block').GetStosGroup('Grid32', 32).GetSectionMapping(MAPPED)
    first = mapping.find('Transform')
    second = TransformNode.Create(str(CONTROL), 'Refine', 'second_' + first.Path, dict(first.attrib))
    second.attrib['Type'] = 'Refine'
    second.attrib['Path'] = 'second_' + first.Path
    mapping.append(second)
    with open(first.FullPath) as src, open(second.FullPath, 'w') as dst:
        dst.write(src.read())
    VolumeManager.Save(volume)

    for _ in range(2):
        _run(volume_dir)

    mapping = _mapping(volume_dir)
    histograms = list(mapping.findall('Histogram'))
    data_files = sorted(h.DataNode.Path for h in histograms)
    assert data_files == sorted('warpHistogram_' + os.path.splitext(t.Path)[0] + '.xml'
                                for t in mapping.findall('Transform'))
    assert all(os.path.exists(h.DataFullPath) for h in histograms)
    assert all(os.path.exists(t.FullPath) for t in mapping.findall('Transform'))
