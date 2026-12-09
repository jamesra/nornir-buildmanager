"""Small sections brute-register at a finer existing level, scaled back into the group's level (James, q001270).

Docs RC's RC2_4Square sections were about 122 px wide at downsample 64 and a pair registered wrongly; downsample
16 fixed it. A pair whose smaller section is under STOS_BRUTE_MIN_SECTION_PX on its shorter side at the group's
level registers at the coarsest finer level both filters have where it reaches that size (else the finest), and
the .stos is scaled to the group's level and names that level's images, so StosBrute64 and the stages reading it
do not change.
"""
from __future__ import annotations

import logging
import os
from typing import cast
from unittest import mock

import nornir_imageregistration
import nornir_imageregistration.settings
import numpy as np
import pytest
from PIL import Image

import nornir_buildmanager.operations.block as block_mod
from nornir_buildmanager.operations import stos_brute_pairs
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    ImageNode,
    SectionNode,
    VolumeManager,
    XContainerElementWrapper,
)
from nornir_buildmanager.volumemanager.transformnode import TransformNode

MIN_PX = block_mod.STOS_BRUTE_MIN_SECTION_PX
FULL = (1200, 1600)  # (height, width) of the assembled level-1 image
GROUP_DOWNSAMPLE = 8  # 150 x 200 px: under the minimum


# --- choose_brute_registration_downsample ---------------------------------------------------------------------

def _fake_filter(levels: list[int]) -> mock.Mock:
    filter_node = mock.Mock()
    filter_node.HasImageset = True
    filter_node.Imageset.Levels = [mock.Mock(Downsample=level, **{'find.return_value': object()})
                                   for level in levels]
    return filter_node


def _fake_image(height: int, width: int) -> mock.Mock:
    return mock.Mock(Dimensions=(height, width))


@pytest.mark.parametrize('control_hw, mapped_hw, levels, expected', [
    ((2000, 3000), (2100, 2900), [16, 32, 64], 64),  # real sections: thousands of px at 64, unchanged
    ((122, 130), (125, 140), [16, 32, 64], 16),  # RC2_4Square: 122 px at 64 -> 244 at 32 -> 488 at 16 (finest)
    ((122, 130), (125, 140), [8, 16, 32, 64], 8),  # 976 px at 8 is the coarsest that reaches 512
    ((300, 400), (600, 800), [16, 32, 64], 32),  # the smaller section decides: 300 -> 600 px at 32
    ((122, 130), (125, 140), [64], 64),  # no finer level: the group's level
])
def test_level_choice(control_hw, mapped_hw, levels, expected) -> None:
    level = block_mod.choose_brute_registration_downsample(_fake_filter(levels), _fake_filter(levels),
                                                           _fake_image(*control_hw), _fake_image(*mapped_hw), 64)
    assert level == expected


def test_level_must_exist_for_both_sections() -> None:
    level = block_mod.choose_brute_registration_downsample(_fake_filter([16, 32, 64]), _fake_filter([32, 64]),
                                                           _fake_image(122, 130), _fake_image(125, 140), 64)
    assert level == 32


# --- scale_stos_to_output_level ---------------------------------------------------------------------------------

def _write_image(path: str, shape: tuple[int, int]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rng = np.random.default_rng(len(path))
    Image.fromarray((rng.random(shape) * 255).astype(np.uint8)).save(path)


def test_pose_scales_to_the_group_level_and_names_its_images(tmp_path) -> None:
    fine = {name: str(tmp_path / 'fine' / f'{name}.png') for name in ('control', 'mapped')}
    coarse = {name: str(tmp_path / 'coarse' / f'{name}.png') for name in ('control', 'mapped')}
    for name in ('control', 'mapped'):
        _write_image(fine[name], (400, 480))
        _write_image(coarse[name], (100, 120))
    record = nornir_imageregistration.AlignmentRecord(peak=(40.0, -20.0), weight=5.0, angle=10.0)
    fine_stos = record.ToStos(fine['control'], fine['mapped'], PixelSpacing=2)
    fine_transform = nornir_imageregistration.transforms.LoadTransform(fine_stos.Transform, pixelSpacing=1)
    job = stos_brute_pairs.StosBrutePairJob(
        pair_name='p', output_stos_path=str(tmp_path / 'p.stos'), target_image_path=fine['control'],
        source_image_path=fine['mapped'], target_mask_path=None, source_mask_path=None, downsample=2,
        method=nornir_imageregistration.settings.SliceToSliceMethod.LogPolar, output_downsample=8,
        output_target_image_path=coarse['control'], output_source_image_path=coarse['mapped'])

    scaled = stos_brute_pairs.scale_stos_to_output_level(fine_stos, job)
    scaled.Save(job.output_stos_path)
    loaded = nornir_imageregistration.StosFile.Load(job.output_stos_path)

    assert os.path.normcase(loaded.ControlImageFullPath) == os.path.normcase(coarse['control'])
    assert os.path.normcase(loaded.MappedImageFullPath) == os.path.normcase(coarse['mapped'])
    assert [int(v) for v in loaded.ControlImageDim[2:]] == [120, 100]
    coarse_transform = nornir_imageregistration.transforms.LoadTransform(loaded.Transform, pixelSpacing=1)
    points = np.array([[0.0, 0.0], [100.0, 200.0], [380.0, 60.0]])
    np.testing.assert_allclose(coarse_transform.Transform(points / 4.0), fine_transform.Transform(points) / 4.0,
                               atol=1e-3)


# --- prepare_filter_to_filter_brute_registration on a small volume -------------------------------------------

def _add_image(filter_node: FilterNode, downsample: int, assembled: bool) -> ImageNode:
    shape = (FULL[0] // downsample, FULL[1] // downsample)
    _, level = filter_node.Imageset.GetOrCreateLevel(downsample, GenerateData=False)
    attrib = {'InputTransform': 'Grid', 'InputTransformType': '_Grid'} if assembled else {}
    image = ImageNode.Create(f'{filter_node.Name}.png', attrib=attrib)
    level.append(image)
    _write_image(image.FullPath, shape)
    image.Dimensions = shape  # recorded, as a run that registered the pair before leaves it
    return image


def _section(block: BlockNode, number: int, blob_levels: tuple[int, ...]) -> None:
    _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(number), 'Number')
    _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    _, mask = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Mask'), 'Name')
    _, blob = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Blob'), 'Name')
    blob.MaskName = 'Mask'
    _add_image(mask, 1, assembled=True)
    for level in blob_levels:
        _add_image(mask, level, assembled=False)
        _add_image(blob, level, assembled=False)


def _volume(base: str, blob_levels: tuple[int, ...] = (2, 4, GROUP_DOWNSAMPLE)) -> XContainerElementWrapper:
    volume = cast(XContainerElementWrapper, VolumeManager.Load(os.path.join(base, 'vol'), Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    for number in (695, 696):
        _section(block, number, blob_levels)
    block.GetOrCreateStosGroup('StosBrute', GROUP_DOWNSAMPLE)
    VolumeManager.Save(volume)
    return volume


def _nodes(volume: XContainerElementWrapper):
    block = volume.find('Block')
    group = block.GetStosGroup('StosBrute', GROUP_DOWNSAMPLE)
    group.GetOrCreateSectionMapping(696)
    control = block.GetSection(695).GetChannel('TEM').GetFilter('Blob')
    mapped = block.GetSection(696).GetChannel('TEM').GetFilter('Blob')
    return group, control, mapped


def _prepare(volume: XContainerElementWrapper, logger: logging.Logger, use_masks: bool = True):
    group, control, mapped = _nodes(volume)
    return block_mod.prepare_filter_to_filter_brute_registration(group, control, mapped, 'Brute', '696-695.stos',
                                                                 use_masks=use_masks, logger=logger)


def _info_messages(logger: mock.Mock) -> list[str]:
    return [call.args[0] % call.args[1:] for call in logger.info.call_args_list]


def test_small_pair_registers_finer_and_writes_the_group_level(tmp_path) -> None:
    volume = _volume(str(tmp_path))
    logger = mock.Mock(spec=logging.Logger)

    prepared = _prepare(volume, logger)

    assert prepared is not None and prepared.action == block_mod.BrutePairAction.COMPUTE
    job = prepared.job
    _group, control, mapped = _nodes(volume)
    # 150 px at 8 -> 300 at 4 -> 600 at 2: the coarsest level reaching 512 px.
    assert job.downsample == 2 and job.output_downsample == GROUP_DOWNSAMPLE
    assert job.target_image_path == control.GetImage(2).FullPath
    assert job.source_image_path == mapped.GetImage(2).FullPath
    assert job.output_target_image_path == control.GetImage(GROUP_DOWNSAMPLE).FullPath
    assert job.output_source_image_path == mapped.GetImage(GROUP_DOWNSAMPLE).FullPath
    assert job.target_mask_path == control.GetMaskImage(2).FullPath
    assert job.output_target_mask_path == control.GetMaskImage(GROUP_DOWNSAMPLE).FullPath
    assert any('q001270' in m and 'registering at downsample 2' in m and '150 px' in m
               for m in _info_messages(logger)), _info_messages(logger)
    logger.error.assert_not_called()


def test_without_a_level_reaching_the_minimum_the_finest_is_used(tmp_path) -> None:
    volume = _volume(str(tmp_path), blob_levels=(4, GROUP_DOWNSAMPLE))

    prepared = _prepare(volume, mock.Mock(spec=logging.Logger))

    assert prepared is not None and prepared.job.downsample == 4


def _existing_pair(volume: XContainerElementWrapper, brute_downsample: float | None) -> TransformNode:
    """A published pair at the group's level, as a run before q001270 (None) or after it left it."""
    group, control, mapped = _nodes(volume)
    node = group.CreateStosTransformNode(control, mapped, 'Brute', '696-695.stos')
    record = nornir_imageregistration.AlignmentRecord(peak=(0.0, 0.0), weight=5.0)
    record.ToStos(control.GetImage(GROUP_DOWNSAMPLE).FullPath, mapped.GetImage(GROUP_DOWNSAMPLE).FullPath,
                  PixelSpacing=GROUP_DOWNSAMPLE).Save(node.FullPath)
    node.ResetChecksum()
    group.AddChecksumsToStos(node, control, mapped)
    node.BruteDownsample = brute_downsample
    return node


def test_a_pair_registered_at_the_group_level_before_q001270_is_redone_finer(tmp_path) -> None:
    volume = _volume(str(tmp_path))
    _existing_pair(volume, None)

    prepared = _prepare(volume, mock.Mock(spec=logging.Logger), use_masks=False)

    assert prepared is not None and prepared.action == block_mod.BrutePairAction.COMPUTE
    assert prepared.job.downsample == 2


def test_a_pair_recorded_at_the_chosen_level_is_kept(tmp_path) -> None:
    volume = _volume(str(tmp_path))
    node = _existing_pair(volume, 2)

    prepared = _prepare(volume, mock.Mock(spec=logging.Logger), use_masks=False)

    assert prepared is not None and prepared.action == block_mod.BrutePairAction.CURRENT
    assert prepared.stos_node is node or prepared.stos_node.FullPath == node.FullPath


def test_finish_records_the_registration_level_and_a_manual_copy_clears_it(tmp_path) -> None:
    node = TransformNode.Create('696-695', 'Brute', Path='696-695.stos')
    job = stos_brute_pairs.StosBrutePairJob(
        pair_name='p', output_stos_path='x', target_image_path='t', source_image_path='s', target_mask_path=None,
        source_mask_path=None, downsample=16, method=nornir_imageregistration.settings.SliceToSliceMethod.LogPolar)
    with mock.patch.object(TransformNode, 'ResetChecksum'):
        block_mod.finish_filter_to_filter_brute_registration(
            mock.Mock(), block_mod.BrutePairPrepared(node, block_mod.BrutePairAction.COMPUTE, job),
            mock.Mock(), mock.Mock())
        assert node.BruteDownsample == 16.0 and node.attrib['BruteDownsample'] == '16'
        block_mod.finish_filter_to_filter_brute_registration(
            mock.Mock(), block_mod.BrutePairPrepared(node, block_mod.BrutePairAction.MANUAL),
            mock.Mock(), mock.Mock())
    assert node.BruteDownsample is None
