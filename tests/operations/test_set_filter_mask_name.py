"""SetFilterMaskName refuses a mask filter that does not exist; the full-frame fallback warns by section and filter.

Docs RC (2026-12-06, prod-1.7.34): ``SetFilterMaskName -InputFilter Leveled -MaskName NoSuchMask`` was accepted, and
RefineSectionAlignment then registered full-frame. Every registration uses the masks (James, 2026-11-20).
"""
from __future__ import annotations

import logging
import os
from typing import cast

import pytest

from nornir_buildmanager import build
from nornir_buildmanager.exceptions import NornirUserException
from nornir_buildmanager.operations import block as block_ops
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    SectionNode,
    VolumeManager,
    XContainerElementWrapper,
)


def _make_volume(base: str) -> str:
    """Sections 695 and 696, channel TEM, filters Leveled and Mask."""
    path = os.path.join(base, 'vol')
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    for number in (695, 696):
        _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(number), 'Number')
        _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
        for name in ('Leveled', 'Mask'):
            channel.UpdateOrAddChildByAttrib(FilterNode.Create(name), 'Name')
    VolumeManager.Save(volume)
    return path


def _mask_names(volume_dir: str) -> set[str | None]:
    volume = VolumeManager.Load(volume_dir)
    return {f.MaskName for f in volume.findall("Block/Section/Channel/Filter[@Name='Leveled']")}


def test_missing_mask_filter_is_refused(tmp_path) -> None:
    volume_dir = _make_volume(str(tmp_path))

    with pytest.raises(NornirUserException) as excinfo:
        build.Execute([volume_dir, '-debug', 'SetFilterMaskName', '-InputFilter', 'Leveled', '-MaskName', 'NoSuchMask'])

    message = str(excinfo.value)
    assert 'NoSuchMask' in message and '695' in message and 'Leveled, Mask' in message
    assert _mask_names(volume_dir) == {None}


def test_existing_mask_filter_is_set(tmp_path) -> None:
    volume_dir = _make_volume(str(tmp_path))

    build.Execute([volume_dir, '-debug', 'SetFilterMaskName', '-InputFilter', 'Leveled', '-MaskName', 'Mask'])

    assert _mask_names(volume_dir) == {'Mask'}


def test_full_frame_fallback_warns_with_section_filter_and_mask(caplog) -> None:
    block = BlockNode.Create('TEM')
    filters = []
    for number in (697, 698):
        _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(number), 'Number')
        _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
        _, leveled = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Leveled'), 'Name')
        leveled.MaskName = 'NoSuchMask'
        filters.append(leveled)

    with caplog.at_level(logging.WARNING, logger=block_ops.__name__):
        assert block_ops.pair_uses_masks(filters[0], filters[1]) is False

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any('Section 697' in w and 'filter Leveled' in w and 'NoSuchMask' in w for w in warnings)
    assert any('Section 698' in w for w in warnings)
