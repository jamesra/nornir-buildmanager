"""MosaicReport does not crash when an assembled image's file was deleted.

Docs RC, prod-1.7.37: with a section's ``Registered_TEM/*/Images`` files deleted, TEMBuild's MosaicReport raised
``AttributeError: 'NoneType' object has no attribute 'FullPath'`` (ImgTagFromImageSetNode used the None that
``ImageSet.GetImage`` returns for a missing file), the build exited 1 and ``Mosaic.VikingXML`` was not written.
The report cannot rebuild a Registered image (that is Assemble's job), so it shows a placeholder and warns.
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from collections.abc import Iterator

import nornir_imageregistration
import numpy as np
import pytest
from nornir_buildmanager import build
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    SectionNode,
    VolumeManager,
)


@pytest.fixture
def volume_dir() -> Iterator[str]:
    """An empty folder under TESTOUTPUTPATH (or the system temp folder) for the volume."""
    parent = os.environ.get('TESTOUTPUTPATH') or None
    if parent is not None:
        os.makedirs(parent, exist_ok=True)
    path = tempfile.mkdtemp(prefix='nornir-mosaic-report-missing-', dir=parent)
    yield path
    shutil.rmtree(path, ignore_errors=True)


def _add_assembled_filter(volume_dir: str, section_number: int, levels: list[int]) -> list[str]:
    """Add section ``section_number`` with a Registered_TEM Leveled image at each level; return the image paths."""
    volume = VolumeManager.Load(volume_dir, Create=True)
    (_, block) = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    (_, section) = block.UpdateOrAddChildByAttrib(SectionNode.Create(section_number), 'Number')
    (_, channel) = section.UpdateOrAddChildByAttrib(ChannelNode.Create('Registered_TEM'), 'Name')
    (_, filter_node) = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Leveled'), 'Name')
    paths = []
    for level in levels:
        image = filter_node.Imageset.GetOrCreateImage(level, Path=f'{section_number:04d}_TEM_Leveled.png',
                                                      GenerateData=False)
        size = 1024 // level
        nornir_imageregistration.SaveImage(image.FullPath, np.full((size, size), 0.5, dtype=np.float32), bpp=8)
        paths.append(image.FullPath)
    VolumeManager.Save(volume)
    return paths


def _report(volume_dir: str) -> str:
    """Run MosaicReport as TEMBuild does and return the report page's HTML."""
    build.Execute([volume_dir, '-debug', 'MosaicReport', '-PruneFilter', 'Quantized', '-ContrastFilter',
                   'Quantized', '-AssembleFilter', 'Leveled', '-AssembleDownsample', '16', '-Output',
                   'MosaicReport'])
    with open(os.path.join(volume_dir, 'MosaicReport.html'), encoding='utf-8') as report:
        return report.read()


def test_deleted_only_image_gives_placeholder(volume_dir: str, caplog: pytest.LogCaptureFixture) -> None:
    """The deleted image's cell is a placeholder naming it, with a WARNING; the other section still shows."""
    (missing,) = _add_assembled_filter(volume_dir, 690, [32])
    _add_assembled_filter(volume_dir, 691, [32])
    os.remove(missing)

    with caplog.at_level(logging.WARNING):
        html = _report(volume_dir)

    assert 'Image missing' in html
    assert '0690_TEM_Leveled.png' in html
    assert '<img src=' in html  # section 691's image is still shown
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(missing in message for message in warnings), warnings


def test_deleted_finest_image_uses_coarser_one(volume_dir: str) -> None:
    """With the finest level deleted the cell shows a coarser level that exists instead of crashing."""
    (finest, _) = _add_assembled_filter(volume_dir, 690, [16, 32])
    os.remove(finest)

    html = _report(volume_dir)

    assert '<img src=' in html
    assert 'Image missing' not in html


def test_all_levels_deleted_gives_placeholder(volume_dir: str) -> None:
    """Every level deleted: FindDownsampleForSize no longer dereferences None, and the cell is a placeholder."""
    for path in _add_assembled_filter(volume_dir, 690, [16, 32, 64]):
        os.remove(path)

    html = _report(volume_dir)

    assert 'Image missing' in html
