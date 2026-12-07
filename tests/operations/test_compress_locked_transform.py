"""C13-B001 (nornir-review#260): CompressTransforms must never rewrite a locked transform.

AdoptVikingVolume locks the Stage/Grid transforms of an annotated volume without setting ``Compressed``. Prune
(and Mosaic) ran CompressTransforms on them, which rewrote the file with 6-digit ``%g`` and moved tiles whose
stage coordinates were 100000 px or more.
"""
from __future__ import annotations

import os
from typing import cast

import pytest

from nornir_buildmanager import build
from nornir_buildmanager.exceptions import NornirRethrownException
from nornir_buildmanager.operations import registration
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    SectionNode,
    TransformNode,
    VolumeManager,
    XContainerElementWrapper,
)

# Stage coordinates past 100000 px: %g keeps six significant digits, so compression would change them.
_MOSAIC = """format_version_number: 1
number_of_images: 2
pixel_spacing: 1
use_std_mask: 0
image:
000.png
Rigid2DTransform_double_2_2 vp 3 0 123456.789 234567.891 fp 2 0 0
image:
001.png
Rigid2DTransform_double_2_2 vp 3 0 127456.789 234567.891 fp 2 0 0
"""


def _make_volume(base: str, locked: bool) -> str:
    """Write a one-section volume whose TEM channel holds a Stage transform without a Compressed attribute."""
    path = os.path.join(base, 'vol')
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(1), 'Number')
    _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    transform = TransformNode.Create('Stage', 'Stage', 'Stage.mosaic')
    channel.append(transform)
    os.makedirs(os.path.dirname(transform.FullPath), exist_ok=True)
    with open(transform.FullPath, 'w', newline='') as f:
        f.write(_MOSAIC)
    transform.ResetChecksum()
    transform.Locked = locked
    VolumeManager.Save(volume)
    return path


def _stage(volume_dir: str) -> TransformNode:
    volume = VolumeManager.Load(volume_dir)
    return volume.find('Block/Section/Channel/Transform[@Name="Stage"]')


def _read_bytes(path: str) -> bytes:
    with open(path, 'rb') as f:
        return f.read()


def _prune_without_filter(volume_dir: str) -> None:
    """Run Prune on a volume that has a Stage transform but no tile filter.

    Prune's first step is CompressTransforms on the input transform. Its input-filter Select then matches nothing in
    any section, so the run ends with an error (buildmanager 817d1eb, Select Required="Any") after the compress step.
    """
    with pytest.raises(NornirRethrownException) as err:
        build.Execute([volume_dir, '-debug', 'Prune', '-DefaultThreshold', '1.0'])
    assert "Filter" in err.value.__cause__.message


def test_prune_leaves_locked_stage_mosaic_unchanged(tmp_path) -> None:
    volume_dir = _make_volume(str(tmp_path), locked=True)
    before = _stage(volume_dir)
    before_bytes = _read_bytes(before.FullPath)
    before_checksum = before.Checksum

    _prune_without_filter(volume_dir)

    after = _stage(volume_dir)
    assert _read_bytes(after.FullPath) == before_bytes
    assert after.Checksum == before_checksum
    assert after.Locked
    assert 'Compressed' not in after.attrib


def test_prune_still_compresses_unlocked_stage_mosaic(tmp_path) -> None:
    volume_dir = _make_volume(str(tmp_path), locked=False)
    before_bytes = _read_bytes(_stage(volume_dir).FullPath)

    _prune_without_filter(volume_dir)

    after = _stage(volume_dir)
    assert _read_bytes(after.FullPath) != before_bytes
    assert after.Compressed


def test_zero_origin_leaves_locked_transform_unchanged(tmp_path) -> None:
    volume_dir = _make_volume(str(tmp_path), locked=True)
    node = _stage(volume_dir)
    before_bytes = _read_bytes(node.FullPath)

    assert registration.TransformNodeToZeroOrigin(node) is None
    assert _read_bytes(node.FullPath) == before_bytes
