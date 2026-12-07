"""RemoveTransform end to end: remove an extra transform from a section's channel, locked and unlocked.

Docs RC (2026-12-06) could not make RemoveTransform remove an extra transform. The pipeline validated transforms
before matching the name (no ``Validate="False"``), and with ``-IgnoreLock`` a locked transform was logged as
removed while ``Clean`` refused to delete it.
"""
from __future__ import annotations

import os
from typing import cast
from xml.etree import ElementTree as ETree

import pytest

import nornir_buildmanager
from nornir_buildmanager import build
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    SectionNode,
    TransformNode,
    VolumeManager,
    XContainerElementWrapper,
)

PIPELINES_XML: str = os.path.join(os.path.dirname(nornir_buildmanager.__file__), 'config', 'Pipelines.xml')

_MOSAIC = """format_version_number: 1
number_of_images: 1
pixel_spacing: 1
use_std_mask: 0
image:
000.png
Rigid2DTransform_double_2_2 vp 3 0 0 0 fp 2 0 0
"""


def _write_transform(channel: ChannelNode, name: str, input_transform: TransformNode | None = None) -> TransformNode:
    transform = TransformNode.Create(name, name, f'{name}.mosaic')
    channel.append(transform)
    os.makedirs(os.path.dirname(transform.FullPath), exist_ok=True)
    with open(transform.FullPath, 'w', newline='') as f:
        f.write(_MOSAIC)
    transform.ResetChecksum()
    if input_transform is not None:
        transform.SetTransform(input_transform)
    return transform


def _make_volume(base: str, locked: bool) -> str:
    """One section; its TEM channel holds Stage and an extra transform 'Extra' that names Stage as its input."""
    path = os.path.join(base, 'vol')
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(1), 'Number')
    _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    stage = _write_transform(channel, 'Stage')
    extra = _write_transform(channel, 'Extra', input_transform=stage)
    extra.Locked = locked
    VolumeManager.Save(volume)
    return path


def _transform_names(volume_dir: str) -> set[str]:
    volume = VolumeManager.Load(volume_dir)
    return {t.Name for t in volume.findall('Block/Section/Channel/Transform')}


def _remove(volume_dir: str, *extra_args: str) -> None:
    build.Execute([volume_dir, '-debug', 'RemoveTransform', '-Sections', '1', '-Transform', '^Extra$', *extra_args])


@pytest.mark.parametrize('ignore_lock', [False, True])
def test_unlocked_extra_transform_is_removed(tmp_path, ignore_lock: bool) -> None:
    volume_dir = _make_volume(str(tmp_path), locked=False)
    extra_file = os.path.join(volume_dir, 'TEM', '0001', 'TEM', 'Extra.mosaic')
    assert os.path.exists(extra_file)

    _remove(volume_dir, *(['-IgnoreLock'] if ignore_lock else []))

    assert _transform_names(volume_dir) == {'Stage'}
    assert not os.path.exists(extra_file)


def test_locked_extra_transform_is_kept_without_ignore_lock(tmp_path) -> None:
    volume_dir = _make_volume(str(tmp_path), locked=True)

    _remove(volume_dir)

    assert _transform_names(volume_dir) == {'Stage', 'Extra'}


def test_locked_extra_transform_is_removed_with_ignore_lock(tmp_path) -> None:
    volume_dir = _make_volume(str(tmp_path), locked=True)
    extra_file = os.path.join(volume_dir, 'TEM', '0001', 'TEM', 'Extra.mosaic')

    _remove(volume_dir, '-IgnoreLock')

    assert _transform_names(volume_dir) == {'Stage'}
    assert not os.path.exists(extra_file)


def test_only_the_named_transform_is_removed(tmp_path) -> None:
    volume_dir = _make_volume(str(tmp_path), locked=False)

    _remove(volume_dir)

    assert 'Stage' in _transform_names(volume_dir)


def test_remove_transform_does_not_validate_transforms() -> None:
    """Like SetMosaicLock: the transform loop must not validate (and possibly clean) nodes before matching."""
    pipeline = ETree.parse(PIPELINES_XML).getroot().find(".//Pipeline[@Name='RemoveTransform']")
    assert pipeline is not None
    iterate = pipeline.find(".//Iterate[@VariableName='TransformNode']")
    assert iterate is not None
    assert iterate.get('Validate') == 'False'
