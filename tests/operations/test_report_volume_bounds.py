"""ReportVolumeBounds prints the bounding box of the sections' mosaics in a StosMap.

Docs RC (prod-1.7.34, 2026-12-06): the pipeline exited 2 with "XPath variable not defined. XPath:
StosBrute#StosBruteDownsample". Its body was a copy of StosBrute from the commit that added it (555a6ce, 2016),
which also added ``block.ReportVolumeBounds``; the pipeline never called it. ``FetchVolumeTransforms`` also
matched the transform pattern against channel names instead of the channels' transforms.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Iterator
from typing import cast

import nornir_imageregistration
import pytest
from nornir_imageregistration import mosaic
from nornir_imageregistration.grid_subdivision import ITKGridDivision
from nornir_imageregistration.transforms.gridwithrbffallback import GridWithRBFFallback

from nornir_buildmanager import build
from nornir_buildmanager.operations.helpers import mosaicvolume
from nornir_buildmanager.volumemanager import (
    BlockNode,
    SectionNode,
    TransformNode,
    VolumeManager,
    XContainerElementWrapper,
)

#: Section number -> rigid offset of its single tile.
_OFFSETS: dict[int, tuple[float, float]] = {1: (0.0, 0.0), 2: (40.0, 70.0), 3: (500.0, 500.0)}


def _write_mosaic(path: str, offset: tuple[float, float]) -> None:
    grid = GridWithRBFFallback(ITKGridDivision(
        source_shape=(100, 100), cell_size=(32, 32), grid_spacing=(32, 32),
        transform=nornir_imageregistration.transforms.Rigid(target_offset=offset)))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mosaic.Mosaic({'tile.png': grid}).SaveToMosaicFile(path)


@pytest.fixture
def volume_dir() -> Iterator[str]:
    base = tempfile.mkdtemp(prefix='nornir_volume_bounds_')
    path = os.path.join(base, 'vol')
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    for number, offset in _OFFSETS.items():
        _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(number), 'Number')
        _, channel = section.GetOrCreateChannel('TEM')
        _, transform = channel.UpdateOrAddChildByAttrib(TransformNode.Create('Grid', 'Grid'), 'Name')
        _write_mosaic(transform.FullPath, offset)
    stos_map = block.GetOrCreateStosMap('FinalStosMap')
    stos_map.AddMapping(1, 2)  # section 3 is not in the map, so it must not widen the bounds
    VolumeManager.Save(volume)
    yield path
    shutil.rmtree(base, ignore_errors=True)


def _expected_bounds(path: str) -> str:
    volume = VolumeManager.Load(path)
    nodes = [volume.find(f"Block/Section[@Number='{n}']/Channel[@Name='TEM']/Transform[@Name='Grid']")
             for n in (1, 2)]
    return str(mosaicvolume.MosaicVolume.Load(nodes).VolumeBounds)


def test_prints_the_bounds_of_the_mapped_sections(volume_dir: str, capsys: pytest.CaptureFixture[str]) -> None:
    expected = _expected_bounds(volume_dir)
    capsys.readouterr()

    build.Execute([volume_dir, '-debug', 'ReportVolumeBounds', '-Channels', 'TEM', '-Transforms', 'Grid',
                   '-StosMap', 'FinalStosMap'])

    assert expected in capsys.readouterr().out


def test_no_matching_transform_fails(volume_dir: str) -> None:
    with pytest.raises(Exception, match='NoSuchTransform'):
        build.Execute([volume_dir, '-debug', 'ReportVolumeBounds', '-Channels', 'TEM',
                       '-Transforms', 'NoSuchTransform', '-StosMap', 'FinalStosMap'])
