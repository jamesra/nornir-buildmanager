"""Level 1 of a filter an importer created is never cleaned automatically (James, q001250).

Nothing can regenerate the import's level 1 (Raw8, Raw16, ...), so a level that fails validation is reported and its
files stay. Level 1 of a derived filter (Leveled, marked by AdjustContrast's ``HistogramChecksum``) and the coarser
levels of any filter can be rebuilt, so they are still cleaned. CreateVikingXML on a copy of the 2014 test volume
RC2_4Square_Aligned deleted Raw8/001 of four sections before this.
"""

from __future__ import annotations

import os
import shutil
import tempfile

import nornir_imageregistration
import numpy as np
import pytest
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    LevelNode,
    SectionNode,
    TilePyramidNode,
    VolumeManager,
    tilepyramidnode,
)

_EXPECTED_TILES = 4
_TILES_ON_DISK = 2


@pytest.fixture
def volume_dir():
    path = tempfile.mkdtemp(prefix='nornir-imported-level-')
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def reports(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Messages the pyramid logs as errors."""
    messages: list[str] = []
    monkeypatch.setattr(tilepyramidnode.prettyoutput, 'LogErr', lambda msg, *a, **k: messages.append(str(msg)))
    return messages


def _short_level(volume_dir: str, filter_name: str, downsample: int, **filter_attrib: str) -> LevelNode:
    """A level of *filter_name* holding 2 of the pyramid's 4 tiles, never validated."""
    volume = VolumeManager.Load(volume_dir, Create=True)
    assert volume is not None
    (_, block) = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    (_, section) = block.UpdateOrAddChildByAttrib(SectionNode.Create(693), 'Number')
    (_, channel) = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    (_, filter_node) = channel.UpdateOrAddChildByAttrib(FilterNode.Create(filter_name), 'Name')
    for key, value in filter_attrib.items():
        filter_node.attrib[key] = value
    filter_node.append(TilePyramidNode.Create(NumberOfTiles=_EXPECTED_TILES))
    pyramid = filter_node.TilePyramid
    (_, level) = pyramid.UpdateOrAddChildByAttrib(LevelNode.Create(downsample), 'Downsample')
    os.makedirs(level.FullPath, exist_ok=True)
    rng = np.random.default_rng(693)
    for i in range(_TILES_ON_DISK):
        nornir_imageregistration.SaveImage(os.path.join(level.FullPath, f'{i:03d}.png'),
                                           rng.random((64, 64)).astype(np.float32), bpp=8)
    VolumeManager.Save(volume)
    return level


def test_imported_short_level_1_is_reported_and_kept(volume_dir: str, reports: list[str]) -> None:
    level = _short_level(volume_dir, 'Raw8', 1, BitsPerPixel='8')
    pyramid = level.Parent
    assert pyramid is not None

    (cleaned, reason) = level.CleanIfInvalid()

    assert cleaned is False
    assert reason
    assert len(os.listdir(level.FullPath)) == _TILES_ON_DISK
    assert level in list(pyramid)
    assert len(reports) == 1
    for expected in ('section 693', 'channel TEM', 'filter Raw8', 'level 1', reason,
                     f'expects {_EXPECTED_TILES} tiles', level.FullPath):
        assert expected in reports[0]


def test_leveled_level_1_that_fails_is_still_cleaned(volume_dir: str, reports: list[str]) -> None:
    level = _short_level(volume_dir, 'Leveled', 1, BitsPerPixel='8', HistogramChecksum='825bce8f')
    pyramid = level.Parent
    assert pyramid is not None

    (cleaned, _) = level.CleanIfInvalid()

    assert cleaned is True
    assert not os.path.exists(level.FullPath)
    assert level not in list(pyramid)
    assert not any('Not cleaning' in message for message in reports)


def test_coarse_level_of_imported_filter_is_still_cleaned(volume_dir: str, reports: list[str]) -> None:
    level = _short_level(volume_dir, 'Raw8', 4, BitsPerPixel='8')
    pyramid = level.Parent
    assert pyramid is not None

    (cleaned, _) = level.CleanIfInvalid()

    assert cleaned is True
    assert not os.path.exists(level.FullPath)
    assert level not in list(pyramid)
    assert not any('Not cleaning' in message for message in reports)
