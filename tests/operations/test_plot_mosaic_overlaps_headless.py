"""GenerateMosaicLayoutSVG writes its layout SVG when headless; the Mosaic stage still skips the plot.

Docs RC (prod-1.7.34, 2026-12-06): in the build appliance (NORNIR_HEADLESS) GenerateMosaicLayoutSVG exited 0 and
wrote nothing, because PlotMosaicOverlaps returned before plotting whenever headless. Saving uses its own Agg
figure (views.plot_tile_overlaps), so it needs no display. Mosaic calls the same stage for every section; a
headless build must not pay for that plot, so only GenerateMosaicLayoutSVG passes plot_when_headless.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import cast
from xml.etree import ElementTree

import nornir_imageregistration
import numpy as np
import pytest
from nornir_imageregistration import mosaic
from nornir_imageregistration.grid_subdivision import ITKGridDivision
from nornir_imageregistration.transforms.gridwithrbffallback import GridWithRBFFallback
from PIL import Image

import nornir_buildmanager
from nornir_buildmanager import build
from nornir_buildmanager.operations import diagnostics
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    SectionNode,
    TransformNode,
    VolumeManager,
    XContainerElementWrapper,
)

_TILE_SHAPE: tuple[int, int] = (100, 100)
#: Two tiles side by side with a 20 px overlap.
_TILE_OFFSETS: dict[str, tuple[float, float]] = {'000.png': (0.0, 0.0), '001.png': (0.0, 80.0)}


def _make_channel(base: Path) -> ChannelNode:
    """A section whose TEM channel has a Leveled level-1 pyramid of two tiles and a Prune mosaic placing them."""
    volume = cast(XContainerElementWrapper, VolumeManager.Load(str(base / 'vol'), Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(1), 'Number')
    _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    _, filter_node = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Leveled'), 'Name')
    _, pyramid = filter_node.GetOrCreateTilePyramid()
    _, level = pyramid.GetOrCreateLevel(1, GenerateData=False)
    os.makedirs(level.FullPath, exist_ok=True)
    tiles = {}
    for name, offset in _TILE_OFFSETS.items():
        Image.fromarray(np.full(_TILE_SHAPE, 128, dtype=np.uint8)).save(os.path.join(level.FullPath, name))
        tiles[name] = GridWithRBFFallback(ITKGridDivision(
            source_shape=_TILE_SHAPE, cell_size=(32, 32), grid_spacing=(32, 32),
            transform=nornir_imageregistration.transforms.Rigid(target_offset=offset)))
    _, transform = channel.UpdateOrAddChildByAttrib(TransformNode.Create('Prune', 'Prune'), 'Name')
    mosaic.Mosaic(tiles).SaveToMosaicFile(transform.FullPath)
    return channel


def _mosaic_plot_calls() -> dict[str, list[ElementTree.Element]]:
    """PlotMosaicOverlaps PythonCall elements of each pipeline in the packaged Pipelines.xml, by pipeline name."""
    xml_path = os.path.join(os.path.dirname(nornir_buildmanager.__file__), 'config', 'Pipelines.xml')
    calls: dict[str, list[ElementTree.Element]] = {}
    for pipeline in ElementTree.parse(xml_path).getroot().iter('Pipeline'):
        found = [c for c in pipeline.iter('PythonCall') if c.get('Function') == 'diagnostics.PlotMosaicOverlaps']
        if found:
            calls[pipeline.get('Name', '')] = found
    return calls


def test_only_generate_mosaic_layout_svg_plots_when_headless() -> None:
    calls = _mosaic_plot_calls()
    assert {c.get('plot_when_headless') for c in calls['GenerateMosaicLayoutSVG']} == {'True'}
    assert {c.get('plot_when_headless') for c in calls['Mosaic']} == {None}


def test_mosaic_stage_call_skips_when_headless(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The Mosaic pipeline's call (no plot_when_headless) writes nothing under NORNIR_HEADLESS."""
    monkeypatch.setenv('NORNIR_HEADLESS', '1')
    monkeypatch.delenv('NORNIR_SKIP_MOSAIC_PLOTS', raising=False)
    channel = _make_channel(tmp_path)

    assert diagnostics.PlotMosaicOverlaps(channel, 'Prune', 'Layout', Filter='Leveled', Downsample=1) is None

    assert not (Path(channel.FullPath) / 'Layout_Prune.svg').exists()


def test_generate_mosaic_layout_svg_writes_when_headless(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('NORNIR_HEADLESS', '1')
    monkeypatch.delenv('NORNIR_SKIP_MOSAIC_PLOTS', raising=False)
    channel = _make_channel(tmp_path)
    VolumeManager.Save(channel.FindParent('Volume'))

    build.Execute([str(tmp_path / 'vol'), '-debug', 'GenerateMosaicLayoutSVG', '-Transform', 'Prune',
                   '-Filter', 'Leveled', '-Downsample', '1'])

    svg = Path(channel.FullPath) / 'Layout_Prune.svg'
    assert svg.is_file() and svg.stat().st_size > 0
    assert svg.read_text(encoding='utf-8').lstrip().startswith('<?xml')
