"""Transform-name patterns of the lock and remove pipelines match the whole name.

``SetMosaicLock -Transforms Grid`` also locked trial transforms named ``Grid...``, because RequireMatch used
``re.match`` (anchored at the start only). The four pipelines that pick transforms by ``-Transform(s)`` now set
``FullMatch="True"`` (Docs RC round 40, 2026-12-07). Regular expressions and ``*`` still work.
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

TRANSFORM_PIPELINES: tuple[str, ...] = ('SetTransformLock', 'ForceUpdateInputTransform', 'RemoveTransform',
                                        'SetMosaicLock')

_MOSAIC = """format_version_number: 1
number_of_images: 1
pixel_spacing: 1
use_std_mask: 0
image:
000.png
Rigid2DTransform_double_2_2 vp 3 0 0 0 fp 2 0 0
"""


def _write_transform(channel: ChannelNode, name: str, input_transform: TransformNode | None = None) -> TransformNode:
    """Add a one-tile .mosaic transform *name* to *channel*."""
    transform = TransformNode.Create(name, name, f'{name}.mosaic')
    channel.append(transform)
    os.makedirs(os.path.dirname(transform.FullPath), exist_ok=True)
    with open(transform.FullPath, 'w', newline='') as f:
        f.write(_MOSAIC)
    transform.ResetChecksum()
    if input_transform is not None:
        transform.SetTransform(input_transform)
    return transform


def _make_volume(base: str) -> str:
    """One section whose TEM channel holds Stage, Grid and a trial transform GridCell512, all unlocked."""
    path = os.path.join(base, 'vol')
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(1), 'Number')
    _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    stage = _write_transform(channel, 'Stage')
    _write_transform(channel, 'Grid', input_transform=stage)
    _write_transform(channel, 'GridCell512', input_transform=stage)
    VolumeManager.Save(volume)
    return path


def _locked_names(volume_dir: str) -> set[str]:
    volume = VolumeManager.Load(volume_dir)
    return {t.Name for t in volume.findall('Block/Section/Channel/Transform') if t.Locked}


def _transform_names(volume_dir: str) -> set[str]:
    volume = VolumeManager.Load(volume_dir)
    return {t.Name for t in volume.findall('Block/Section/Channel/Transform')}


@pytest.mark.parametrize('pipeline, flag', [('SetMosaicLock', '-Transforms'), ('SetTransformLock', '-Transform')])
def test_lock_by_plain_name_locks_only_that_transform(tmp_path, pipeline: str, flag: str) -> None:
    volume_dir = _make_volume(str(tmp_path))

    build.Execute([volume_dir, '-debug', pipeline, '-Locked', '1', '-Sections', '1', flag, 'Grid'])

    assert _locked_names(volume_dir) == {'Grid'}


def test_lock_by_regex_still_matches_several(tmp_path) -> None:
    volume_dir = _make_volume(str(tmp_path))

    build.Execute([volume_dir, '-debug', 'SetMosaicLock', '-Locked', '1', '-Sections', '1', '-Transforms', 'Grid.*'])

    assert _locked_names(volume_dir) == {'Grid', 'GridCell512'}


def test_lock_star_selects_every_transform(tmp_path) -> None:
    volume_dir = _make_volume(str(tmp_path))

    build.Execute([volume_dir, '-debug', 'SetTransformLock', '-Locked', '1', '-Sections', '1', '-Transform', '*'])

    assert _locked_names(volume_dir) == {'Stage', 'Grid', 'GridCell512'}


def test_remove_by_plain_name_keeps_longer_names(tmp_path) -> None:
    volume_dir = _make_volume(str(tmp_path))

    build.Execute([volume_dir, '-debug', 'RemoveTransform', '-Sections', '1', '-Transform', 'GridCell512'])
    assert _transform_names(volume_dir) == {'Stage', 'Grid'}

    volume_dir2 = _make_volume(str(tmp_path / 'b'))
    build.Execute([volume_dir2, '-debug', 'RemoveTransform', '-Sections', '1', '-Transform', 'Grid'])
    assert _transform_names(volume_dir2) == {'Stage', 'GridCell512'}


@pytest.mark.parametrize('name', TRANSFORM_PIPELINES)
def test_transform_pipelines_use_full_match(name: str) -> None:
    pipeline = ETree.parse(PIPELINES_XML).getroot().find(f".//Pipeline[@Name='{name}']")
    assert pipeline is not None
    match = pipeline.find(".//RequireMatch[@RegEx='#TransformRegEx']")
    assert match is not None
    assert match.get('FullMatch') == 'True'
