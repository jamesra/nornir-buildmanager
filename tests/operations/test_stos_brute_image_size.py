"""StosBrute refuses a pair whose input image does not have the size its downsample level implies.

Docs RC (2026-12-06, prod-1.7.35 tutorial capture): a Blob image rescaled to half size was registered (weight 1.88,
likely wrong) with only the ambiguous-pose warning. The expected size comes from the section's assembled image
(the finest image recorded with its mosaic InputTransform, in the filter or its mask filter) scaled to the level.
"""
from __future__ import annotations

import logging
import os
from typing import cast
from unittest import mock

import nornir_buildmanager.operations.block as block_mod
import numpy as np
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    ImageNode,
    SectionNode,
    VolumeManager,
    XContainerElementWrapper,
)
from PIL import Image

FULL = (480, 640)  # (height, width) of the assembled level-1 image
DOWNSAMPLE = 4


def _write_image(path: str, shape: tuple[int, int]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rng = np.random.default_rng(len(path))
    Image.fromarray((rng.random(shape) * 255).astype(np.uint8)).save(path)


def _add_image(filter_node: FilterNode, downsample: int, shape: tuple[int, int], assembled: bool) -> str:
    _, level = filter_node.Imageset.GetOrCreateLevel(downsample, GenerateData=False)
    attrib = {'InputTransform': 'Grid', 'InputTransformType': '_Grid'} if assembled else {}
    image = ImageNode.Create(f'{filter_node.Name}.png', attrib=attrib)
    level.append(image)
    _write_image(image.FullPath, shape)
    return image.FullPath


def _section(block: BlockNode, number: int) -> dict[str, str]:
    """Section with an assembled Mask filter and a Blob filter (no InputTransform, like CreateBlobFilter writes)."""
    _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(number), 'Number')
    _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    _, mask = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Mask'), 'Name')
    _, blob = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Blob'), 'Name')
    blob.MaskName = 'Mask'
    level_shape = (FULL[0] // DOWNSAMPLE, FULL[1] // DOWNSAMPLE)
    _add_image(mask, 1, FULL, assembled=True)
    _add_image(mask, DOWNSAMPLE, level_shape, assembled=False)
    return {'blob': _add_image(blob, DOWNSAMPLE, level_shape, assembled=False)}


def _volume(base: str) -> tuple[XContainerElementWrapper, dict[int, dict[str, str]]]:
    volume = cast(XContainerElementWrapper, VolumeManager.Load(os.path.join(base, 'vol'), Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    paths = {number: _section(block, number) for number in (695, 696)}
    block.GetOrCreateStosGroup('StosBrute', DOWNSAMPLE)
    VolumeManager.Save(volume)
    return volume, paths


def _prepare(volume: XContainerElementWrapper, logger: logging.Logger):
    block = volume.find('Block')
    group = block.GetStosGroup('StosBrute', DOWNSAMPLE)
    group.GetOrCreateSectionMapping(696)
    control = block.GetSection(695).GetChannel('TEM').GetFilter('Blob')
    mapped = block.GetSection(696).GetChannel('TEM').GetFilter('Blob')
    return block_mod.prepare_filter_to_filter_brute_registration(group, control, mapped, 'Brute', '696-695.stos',
                                                                 use_masks=True, logger=logger)


def test_images_of_the_expected_size_are_registered(tmp_path) -> None:
    volume, _ = _volume(str(tmp_path))
    logger = mock.Mock(spec=logging.Logger)

    prepared = _prepare(volume, logger)

    assert prepared is not None and prepared.action == block_mod.BrutePairAction.COMPUTE
    logger.error.assert_not_called()


def test_a_rescaled_image_fails_the_pair_naming_both_sizes(tmp_path) -> None:
    volume, paths = _volume(str(tmp_path))
    blob = paths[696]['blob']
    Image.open(blob).resize((FULL[1] // DOWNSAMPLE // 2, FULL[0] // DOWNSAMPLE // 2)).save(blob)
    logger = mock.Mock(spec=logging.Logger)

    prepared = _prepare(volume, logger)

    assert prepared is None
    messages = [call.args[0] % call.args[1:] for call in logger.error.call_args_list]
    assert any('696 -> 695' in m and '160x120' in m and '80x60' in m for m in messages), messages
