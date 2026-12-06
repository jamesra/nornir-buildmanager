"""TEMAlign's registered export works for crushed sections, and Assemble fails loudly when it cannot.

Docs tutorial on RC2_4Square (nornir:prod 1.7.31, 2026-12-06): TEMAlign ran
``Assemble -Filters Leveled -Transform ChannelToVolume -ChannelPrefix Registered_``. A crushed section's Leveled holds
only the assembled images AdjustAssembledContrast made (its tiles are in Quantized), so Assemble logged a WARNING per
section, made no Registered_ channel, and ExportImages wrote no Registered/ folder.

TEMAlign now assembles ``^(Leveled|Quantized)$`` into Registered_ and runs AdjustAssembledContrast on the Registered
channel, so legacy (Leveled tiles) and crushed (Quantized tiles) sections both export Leveled images. Assemble with
-ChannelPrefix stops with an error when the filters it was given have no tiles but the channel has tiles elsewhere.
The tests run the pipelines on a synthetic two-tile section.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Iterator
from typing import cast

import nornir_imageregistration
import numpy as np
import pytest
from nornir_buildmanager import build
from nornir_buildmanager.exceptions import NornirUserException
from nornir_buildmanager.importers import shared
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    LevelNode,
    SectionNode,
    TilePyramidNode,
    TransformNode,
    VolumeManager,
    XContainerElementWrapper,
)
from nornir_imageregistration import noise_crush
from nornir_imageregistration.noise_crush import CrushParams
from nornir_imageregistration.transforms.rigid import RigidNoRotation
from PIL import Image

_PARAMS = CrushParams(k=2.5, step=100, sigma=40.0, offset=0, bits=6, source_dtype='uint16')
_DISPLAY_RANGE = (10.0, 50.0)
_LEVEL = 8
#: Level-8 tile size; the mosaics place tiles in full-resolution coordinates (8x).
_TILE = 64
_TILE_OFFSETS = ((0, 0), (40 * 8, 48 * 8))
#: ChannelToVolume moves the section, as MosaicToVolume's transform would.
_VOLUME_SHIFT = (24, 16)


def _save_mosaic(channel: ChannelNode, name: str, transform_type: str, shift: tuple[int, int]) -> None:
    image_to_transform = {f'{i:03d}.png': RigidNoRotation(target_offset=(y + shift[0], x + shift[1]))
                          for (i, (y, x)) in enumerate(_TILE_OFFSETS)}
    nornir_imageregistration.Mosaic(image_to_transform).SaveToMosaicFile(os.path.join(channel.FullPath, f'{name}.mosaic'))
    _, transform_node = channel.UpdateOrAddChildByAttrib(
        TransformNode.Create(name, transform_type, Path=f'{name}.mosaic'), 'Name')
    transform_node.ResetChecksum()


def _add_tiles(filter_node: FilterNode, crushed: bool) -> None:
    filter_node.append(TilePyramidNode.Create(NumberOfTiles=len(_TILE_OFFSETS)))
    pyramid = filter_node.TilePyramid
    pyramid.UpdateOrAddChildByAttrib(LevelNode.Create(_LEVEL), 'Downsample')
    level_dir = os.path.join(pyramid.FullPath, f'{_LEVEL:03d}')
    os.makedirs(level_dir, exist_ok=True)
    rng = np.random.default_rng(5)
    for i in range(len(_TILE_OFFSETS)):
        path = os.path.join(level_dir, f'{i:03d}.png')
        if crushed:
            noise_crush.save_crushed_png(path, rng.integers(1, _PARAMS.max_code, size=(_TILE, _TILE),
                                                            dtype=np.uint8), _PARAMS)
        else:
            nornir_imageregistration.SaveImage(path, rng.integers(40, 220, size=(_TILE, _TILE), dtype=np.uint8))


def _make_volume(base: str, crushed: bool) -> str:
    """One section: crushed (Quantized tiles) or legacy (Leveled tiles), with Grid and ChannelToVolume mosaics."""
    path = os.path.join(base, 'vol')
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(1), 'Number')
    _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    os.makedirs(channel.FullPath, exist_ok=True)
    _, filter_node = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Quantized' if crushed else 'Leveled'), 'Name')
    if crushed:
        shared.SetFilterCrushAttributes(filter_node, _PARAMS)
        filter_node.BitsPerPixel = _PARAMS.bits
        filter_node.CrushDisplayRange = _DISPLAY_RANGE
    else:
        filter_node.BitsPerPixel = 8
    _add_tiles(filter_node, crushed)
    _save_mosaic(channel, 'Grid', 'Grid', (0, 0))
    _save_mosaic(channel, 'ChannelToVolume', 'MosaicToVolume_Untranslated', _VOLUME_SHIFT)
    VolumeManager.Save(volume)
    if crushed:
        # TEMBuildQuantized: assemble Quantized, then Leveled from its assembled images (no Leveled tiles).
        build.Execute([path, '-debug', 'Assemble', '-Channels', 'TEM', '-Filters', 'Quantized', '-Downsample',
                       str(_LEVEL), '-NoInterlace', '-Transform', 'Grid'])
        build.Execute([path, '-debug', 'AdjustAssembledContrast', '-Channels', 'TEM', '-InputFilter', 'Quantized',
                       '-OutputFilter', 'Leveled', '-Downsample', str(_LEVEL)])
    return path


def _assemble_registered(volume_dir: str, filters: str) -> None:
    build.Execute([volume_dir, '-debug', 'Assemble', '-Channels', '(?!Registered)', '-Filters', filters,
                   '-Downsample', str(_LEVEL), '-NoInterlace', '-Transform', 'ChannelToVolume',
                   '-ChannelPrefix', 'Registered_'])


def _temalign_export(volume_dir: str, output_dir: str) -> None:
    """TEMAlign's last steps: Assemble into Registered_, level the crushed ones, export Leveled."""
    _assemble_registered(volume_dir, '^(Leveled|Quantized)$')
    build.Execute([volume_dir, '-debug', 'AdjustAssembledContrast', '-Channels', 'Registered', '-InputFilter',
                   'Quantized', '-OutputFilter', 'Leveled', '-Downsample', str(_LEVEL)])
    build.Execute([volume_dir, '-debug', 'ExportImages', '-Channels', 'Registered', '-Filters', 'Leveled',
                   '-Downsample', str(_LEVEL), '-Output', output_dir])


def _channel(volume_dir: str, name: str) -> ChannelNode | None:
    volume = VolumeManager.Load(volume_dir)
    assert volume is not None
    return cast(ChannelNode | None, volume.find(f"Block/Section/Channel[@Name='{name}']"))


@pytest.fixture
def base_dir() -> Iterator[str]:
    base = tempfile.mkdtemp(prefix='nornir_assemble_registered_')
    yield base
    shutil.rmtree(base, ignore_errors=True)


@pytest.mark.parametrize('crushed', [True, False], ids=['crushed', 'legacy'])
def test_temalign_exports_registered_leveled_images(base_dir: str, crushed: bool) -> None:
    volume_dir = _make_volume(base_dir, crushed)
    output_dir = os.path.join(base_dir, 'Registered')
    _temalign_export(volume_dir, output_dir)

    registered = _channel(volume_dir, 'Registered_TEM')
    assert registered is not None
    leveled = registered.GetFilter('Leveled')
    assert leveled is not None
    image = leveled.GetImage(_LEVEL)
    assert image is not None and os.path.isfile(image.FullPath)
    assert os.path.isfile(os.path.join(output_dir, image.Path))
    with Image.open(image.FullPath) as im:
        assert im.mode == 'L'
    # Placed by ChannelToVolume, not Grid: the canvas covers the tiles at the shifted origin.
    assert leveled.Imageset.attrib.get('InputTransform') == 'ChannelToVolume'

    quantized = registered.GetFilter('Quantized')
    if crushed:
        assert quantized is not None
        # Assemble carries the display range into the new channel; AdjustAssembledContrast maps with it.
        assert quantized.CrushDisplayRange == _DISPLAY_RANGE
        assert (leveled.MinIntensityCutoff, leveled.MaxIntensityCutoff) == _DISPLAY_RANGE
    else:
        assert quantized is None


def test_registered_assemble_of_a_filter_without_tiles_fails(base_dir: str) -> None:
    """The old TEMAlign step on a crushed section: an error naming the filter that has the tiles."""
    volume_dir = _make_volume(base_dir, crushed=True)
    with pytest.raises(NornirUserException, match='Quantized'):
        _assemble_registered(volume_dir, 'Leveled')
    assert _channel(volume_dir, 'Registered_TEM') is None


def test_in_place_assemble_of_a_filter_without_tiles_still_skips(base_dir: str) -> None:
    """TEMBuildLegacy's Assemble passing over a built crushed section keeps its Leveled images and does not fail."""
    volume_dir = _make_volume(base_dir, crushed=True)
    build.Execute([volume_dir, '-debug', 'Assemble', '-Channels', 'TEM', '-Filters', 'Leveled', '-Downsample',
                   str(_LEVEL), '-NoInterlace', '-Transform', 'Grid'])
    channel = _channel(volume_dir, 'TEM')
    assert channel is not None
    leveled = channel.GetFilter('Leveled')
    assert leveled is not None and not leveled.HasTilePyramid
    image = leveled.GetImage(_LEVEL)
    assert image is not None and os.path.isfile(image.FullPath)
