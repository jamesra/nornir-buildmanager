"""PrintContrast shows a crushed filter's display range and noise step instead of nan (Docs RC, 2026-12-06)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import cast

import pytest
from nornir_buildmanager import build
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    SectionNode,
    VolumeManager,
    XContainerElementWrapper,
)
from nornir_imageregistration import noise_crush

_PARAMS = noise_crush.CrushParams(k=1.5, step=42, sigma=28.0, offset=7, bits=8, source_dtype='uint16')


def _make_volume(base: str, display_range: tuple[float, float] | None) -> str:
    """One section with a crushed Quantized filter and a legacy Leveled filter."""
    path = os.path.join(base, 'vol')
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(1), 'Number')
    _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    _, quantized = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Quantized'), 'Name')
    quantized.attrib.update(_PARAMS.to_attributes())
    quantized.CrushDisplayRange = display_range
    _, leveled = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Leveled'), 'Name')
    leveled.SetContrastValues(12, 210, 1.0)
    VolumeManager.Save(volume)
    return path


def _print_contrast(volume_dir: str, capsys: pytest.CaptureFixture[str]) -> dict[str, str]:
    capsys.readouterr()
    build.Execute([volume_dir, '-debug', 'PrintContrast', '-Sections', '1'])
    lines = capsys.readouterr().out.splitlines()
    rows = {name: line for line in lines for name in ('Quantized', 'Leveled') if f' {name} ' in f' {line} '}
    assert set(rows) == {'Quantized', 'Leveled'}, lines
    return rows


def test_print_contrast_shows_crush_display_range_and_step(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rows = _print_contrast(_make_volume(str(tmp_path), (3, 201.5)), capsys)

    quantized = rows['Quantized']
    assert 'nan' not in quantized
    assert '3' in quantized.split() and '201.5' in quantized.split()
    assert 'step' in quantized and '42' in quantized.split()

    leveled = rows['Leveled'].split()
    assert leveled[3:6] == ['12', '210', '1']


def test_print_contrast_crushed_without_display_range(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rows = _print_contrast(_make_volume(str(tmp_path), None), capsys)

    quantized = rows['Quantized']
    assert 'nan' not in quantized
    assert 'ComputeCodeHistograms' in quantized
    assert '42' in quantized.split()
