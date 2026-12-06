"""SetContrast must change the contrast that AdjustContrast applies (Docs RC, 2026-12-06).

Legacy volumes: SetContrast wrote its AutoLevelHint on the first ``Histogram`` of the filter, the import's
``RawDataHistogram``, but AdjustContrast reads the histogram built from its input transform (``_Thr*``), so Leveled
never changed. It also unlocked the input filter instead of the Leveled filter built from the histogram.

Crushed volumes: their filters have no ``Histogram``; SetContrast must fail and name the pipeline that works.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import cast

import nornir_imageregistration
import numpy as np
import pytest
from nornir_buildmanager import build
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    DataNode,
    FilterNode,
    HistogramNode,
    SectionNode,
    TransformNode,
    VolumeManager,
    XContainerElementWrapper,
)

_TILE_SHAPE = (64, 64)
_TILE_OFFSETS = ((0, 0), (0, 60), (60, 0), (60, 60))


def _tile(seed: int) -> np.ndarray:
    """A noisy tile spanning most of the 8-bit range so the auto-levelled cutoffs differ from the test's values."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=_TILE_SHAPE, dtype=np.uint8)


def _mosaic_text() -> str:
    lines = ['format_version_number: 1', f'number_of_images: {len(_TILE_OFFSETS)}', 'pixel_spacing: 1',
             'use_std_mask: 0']
    for i, (y, x) in enumerate(_TILE_OFFSETS):
        lines += ['image:', f'{i:03d}.png', f'Rigid2DTransform_double_2_2 vp 3 0 {x} {y} fp 2 0 0']
    return '\n'.join(lines) + '\n'


def _make_legacy_volume(base: str) -> str:
    """One section with a Raw8 filter holding level-1 tiles, a Stage transform and the import's RawDataHistogram."""
    path = os.path.join(base, 'vol')
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(1), 'Number')
    _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    _, raw8 = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Raw8'), 'Name')
    raw8.BitsPerPixel = 8
    _, pyramid = raw8.GetOrCreateTilePyramid()
    pyramid.attrib['LevelFormat'] = '%03d'
    pyramid.attrib['ImageFormatExt'] = '.png'
    pyramid.NumberOfTiles = len(_TILE_OFFSETS)
    _, level = pyramid.GetOrCreateLevel(1, GenerateData=False)
    os.makedirs(level.FullPath, exist_ok=True)
    tile_paths = [os.path.join(level.FullPath, f'{i:03d}.png') for i in range(len(_TILE_OFFSETS))]
    for i, tile_path in enumerate(tile_paths):
        nornir_imageregistration.SaveImage(tile_path, _tile(i))

    # The importer's RawDataHistogram (shared.py), with its data file, is the first Histogram: XPath="Histogram" selects it.
    raw_histogram = HistogramNode.Create(Type='RawDataHistogram')
    raw8.append(raw_histogram)
    data = DataNode.Create(Path='RawDataHistogram.xml', attrib={'Name': 'RawDataHistogram'})
    raw_histogram.append(data)
    os.makedirs(os.path.dirname(data.FullPath), exist_ok=True)
    nornir_imageregistration.Histogram(tile_paths, Bpp=8, numBins=256).Save(data.FullPath)
    raw_histogram.GetOrCreateAutoLevelHint()

    stage = TransformNode.Create('Stage', 'Stage', 'Stage.mosaic')
    channel.append(stage)
    os.makedirs(os.path.dirname(stage.FullPath), exist_ok=True)
    with open(stage.FullPath, 'w', newline='') as f:
        f.write(_mosaic_text())
    stage.ResetChecksum()
    VolumeManager.Save(volume)
    return path


def _run(volume_dir: str, *args: str) -> None:
    build.Execute([volume_dir, '-debug', *args])


def _build_through_adjust_contrast(volume_dir: str) -> None:
    _run(volume_dir, 'Prune', '-DefaultThreshold', '0', '-Downsample', '1')
    _run(volume_dir, 'Histogram', '-Filters', 'Raw8', '-Downsample', '1', '-InputTransform', 'Prune')
    _run(volume_dir, 'AdjustContrast', '-InputFilter', 'Raw8', '-InputTransform', 'Prune')


def _filter(volume_dir: str, name: str) -> FilterNode:
    volume = VolumeManager.Load(volume_dir)
    node = volume.find(f'Block/Section/Channel/Filter[@Name="{name}"]')
    assert node is not None, name
    return node


def _leveled_tile_bytes(volume_dir: str) -> bytes:
    leveled = _filter(volume_dir, 'Leveled')
    with open(os.path.join(leveled.TilePyramid.GetLevel(1).FullPath, '000.png'), 'rb') as f:
        return f.read()


@pytest.mark.parametrize('lock_leveled', [False, True])
def test_set_contrast_then_adjust_contrast_rebuilds_leveled(tmp_path: Path, lock_leveled: bool) -> None:
    volume_dir = _make_legacy_volume(str(tmp_path))
    _build_through_adjust_contrast(volume_dir)
    leveled = _filter(volume_dir, 'Leveled')
    assert (leveled.MinIntensityCutoff, leveled.MaxIntensityCutoff) != (40, 190)
    old_tile = _leveled_tile_bytes(volume_dir)
    if lock_leveled:
        _run(volume_dir, 'SetFilterLock', '-Sections', '1', '-Filters', 'Leveled', '-Locked', '1')
        assert _filter(volume_dir, 'Leveled').Locked

    _run(volume_dir, 'SetContrast', '-Sections', '1', '-Filters', 'Raw8', '-Min', '40', '-Max', '190')
    _run(volume_dir, 'AdjustContrast', '-InputFilter', 'Raw8', '-InputTransform', 'Prune')

    leveled = _filter(volume_dir, 'Leveled')
    assert (leveled.MinIntensityCutoff, leveled.MaxIntensityCutoff) == (40, 190)
    assert not leveled.Locked
    assert _leveled_tile_bytes(volume_dir) != old_tile
    assert not _filter(volume_dir, 'Raw8').Locked


def test_set_contrast_does_not_unlock_input_filter(tmp_path: Path) -> None:
    volume_dir = _make_legacy_volume(str(tmp_path))
    _build_through_adjust_contrast(volume_dir)
    _run(volume_dir, 'SetFilterLock', '-Sections', '1', '-Filters', 'Raw8', '-Locked', '1')

    _run(volume_dir, 'SetContrast', '-Sections', '1', '-Filters', 'Raw8', '-Min', '40', '-Max', '190')

    assert _filter(volume_dir, 'Raw8').Locked


def test_set_contrast_on_crushed_filter_names_compute_code_histograms(tmp_path: Path) -> None:
    path = os.path.join(str(tmp_path), 'vol')
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(1), 'Number')
    _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    _, quantized = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Quantized'), 'Name')
    quantized.attrib.update(nornir_imageregistration.noise_crush.CrushParams(
        k=1.0, step=40, sigma=40.0, offset=0, bits=8, source_dtype='uint16').to_attributes())
    VolumeManager.Save(volume)

    with pytest.raises(Exception, match=r'ComputeCodeHistograms.*-Min.*-Max.*-Force'):
        _run(path, 'SetContrast', '-Sections', '1', '-Min', '40', '-Max', '190')
