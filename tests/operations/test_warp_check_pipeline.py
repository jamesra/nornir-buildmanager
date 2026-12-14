"""WarpCheck: a separate pipeline spot-checks a translate mosaic for tissue warping between captures.

James, 2026-12-12: the warp test "is only done on the center seam and maybe 5% of the remaining seams ... I would
make it not part of the actual Nornir build pipeline. It is its own pipeline that runs on translate .mosaic files
with configurable parameters." The centre seam is where SerialEM's centre-outward capture returns to overlaps
the beam already exposed (the 82 minute gap on Dominic's capture).
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Iterator
from typing import cast

import nornir_imageregistration
import numpy as np
import pytest
import scipy.ndimage
from nornir_buildmanager import build
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    LevelNode,
    SectionNode,
    TransformNode,
    VolumeManager,
    XContainerElementWrapper,
)
from PIL import Image

_TILE = 512  # image px
_SCALE = 4  # the tile level checked
_STEP = _TILE - 128  # B starts 128 px before A's right edge


def _write_tiles(level_dir: str, warp: float) -> list[str]:
    """Tiles 0 and 1 side by side from one tissue field; tile 1 sees its top and bottom displaced by -warp, +warp."""
    rng = np.random.default_rng(5)
    pad = 64
    field = scipy.ndimage.gaussian_filter(rng.standard_normal((_TILE + 2 * pad, _STEP + _TILE + 2 * pad)), 2.0)
    rows, cols = np.mgrid[0:_TILE, 0:_TILE].astype(np.float64)
    third = _TILE / 3.0
    shift = np.where(rows < third, -warp, np.where(rows < 2 * third, 0.0, warp))
    shift = scipy.ndimage.gaussian_filter1d(shift[:, 0], 15.0, mode='nearest')[:, None]
    tiles = (field[pad:pad + _TILE, pad:pad + _TILE],
             scipy.ndimage.map_coordinates(field, [rows + pad, cols + pad + _STEP + shift], order=1))
    os.makedirs(level_dir, exist_ok=True)
    names = []
    for i, tile in enumerate(tiles):
        tile = tile + 0.3 * rng.standard_normal(tile.shape)
        tile = (tile - tile.min()) / (tile.max() - tile.min())
        name = f'{i:03d}.png'
        Image.fromarray(np.rint(tile * 255).astype(np.uint8)).save(os.path.join(level_dir, name))
        names.append(name)
    return names


@pytest.fixture
def volume_dir() -> Iterator[str]:
    base = tempfile.mkdtemp(prefix='nornir_warp_check_')
    path = os.path.join(base, 'vol')
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(1), 'Number')
    _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    _, filter_node = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Raw8'), 'Name')
    _, level = filter_node.TilePyramid.UpdateOrAddChildByAttrib(LevelNode.Create(Level=_SCALE), 'Downsample')
    names = _write_tiles(level.FullPath, warp=12.0)

    shape = np.array((_TILE, _TILE)) * _SCALE
    transforms = [nornir_imageregistration.transforms.factory.CreateRigidTransform(
        target_image_shape=shape, source_image_shape=shape, rangle=0,
        warped_offset=np.array((0.0, i * _STEP * _SCALE))) for i in range(2)]
    tileset = nornir_imageregistration.mosaic_tileset.Create(
        transforms, [os.path.join(level.FullPath, n) for n in names], _SCALE)
    mosaic_name = 'Translated_Prune_Max0.5.mosaic'
    tileset.SaveMosaic(os.path.join(channel.FullPath, mosaic_name))
    transform = TransformNode.Create(Name='Translated_Prune', Path=mosaic_name, Type='Test')
    channel.UpdateOrAddChildByAttrib(transform, 'Path')
    transform.ResetChecksum()
    VolumeManager.Save(volume)
    yield path
    shutil.rmtree(base, ignore_errors=True)


def _run(volume_dir: str, *extra: str) -> None:
    build.Execute([volume_dir, '-debug', 'WarpCheck', '-InputFilter', 'Raw8', '-Transform', 'Translated_Prune', *extra])


def test_the_pipeline_reports_a_warped_return_seam(volume_dir):
    # Two tiles, numbers 0 and 1: with -SeamGapFraction 0.5 their overlap is on the return seam.
    _run(volume_dir, '-SeamGapFraction', '0.5')
    channel = VolumeManager.Load(volume_dir).find('Block/Section/Channel')
    report_node = channel.GetChildByAttrib('Data', 'Name', 'Warp Check')
    assert report_node is not None
    with open(report_node.FullPath, encoding='utf-8') as f:
        report = json.load(f)
    assert report['seam_pairs'] == 1
    assert report['measured_pairs'] == 1
    assert [(w['A'], w['B']) for w in report['warped_pairs']] == [(0, 1)]
    assert report['capture_warnings'] and 'tissue warping' in report['capture_warnings'][0]
    assert report['warp_image'] == 'Translated_Prune_WarpCheck.png'
    assert os.path.exists(os.path.join(channel.FullPath, report['warp_image']))
    assert channel.GetChildByAttrib('Data', 'Name', 'Warp Check Image') is not None

    # Same mosaic, same settings: skipped (the report is not rewritten).
    mtime = os.path.getmtime(report_node.FullPath)
    _run(volume_dir, '-SeamGapFraction', '0.5')
    assert os.path.getmtime(report_node.FullPath) == mtime


def test_a_pair_off_the_seam_is_only_measured_when_sampled(volume_dir):
    # A gap fraction no pair reaches: the one overlap is only measured as part of the sample.
    _run(volume_dir, '-SeamGapFraction', '2', '-MinSamplePairs', '0', '-SampleFraction', '0')
    channel = VolumeManager.Load(volume_dir).find('Block/Section/Channel')
    with open(channel.GetChildByAttrib('Data', 'Name', 'Warp Check').FullPath, encoding='utf-8') as f:
        report = json.load(f)
    assert (report['seam_pairs'], report['sampled_pairs'], report['measured_pairs']) == (0, 0, 0)
    assert report['warped_pairs'] == [] and report['capture_warnings'] == [] and report['warp_image'] is None
