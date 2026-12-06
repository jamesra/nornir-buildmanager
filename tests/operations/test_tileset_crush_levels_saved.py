"""Every coarse level of a crushed tileset keeps LineageComplete, CrushStep and CrushOffset in the saved metadata.

Docs tutorial 1.7.32, sections 695 and 696: a 16x16 grid of 512 px tiles ends at downsample 16, a power-of-2 level.
Levels 2-8 were saved with their marks, level 16 (the last one built) without them, and the Tileset had no
CrushLevelRule. The marks were set with ``attrib[...] =``, which does not flag the node as changed, so the saves
after them skipped VolumeData.xml; a level's marks only reached the disk when the next level was added.
"""
from __future__ import annotations

import os
from typing import Any
from unittest import mock

import numpy as np
import pytest
from nornir_buildmanager.importers import shared
from nornir_buildmanager.operations import crushlevels
from nornir_buildmanager.operations import tile as tile_ops
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    LevelNode,
    SectionNode,
    TilesetNode,
    VolumeManager,
)
from nornir_imageregistration import noise_crush
from nornir_imageregistration.noise_crush import CrushParams

_PARAMS = CrushParams(k=2.5, step=100, sigma=40.0, offset=0, bits=8, source_dtype='uint16')
_CUTOFFS = (0.001, 0.999)
_TILE = 16
_PREFIX = 'Quantized_'
_POSTFIX = '.png'
_TILESET_XPATH = 'Block/Section/Channel/Filter/Tileset'


def _codes(grid: tuple[int, int]) -> np.ndarray:
    """Level-1 codes of a low-contrast section of *grid* (columns, rows) tiles: tissue spanning 17 sigma plus noise."""
    rng = np.random.default_rng(11)
    height, width = grid[1] * _TILE, grid[0] * _TILE
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    tissue = 5000.0 + 17.0 * _PARAMS.sigma * (x / width + 0.05 * np.sin(y / 5.0))
    counts = tissue + rng.normal(0.0, _PARAMS.sigma, size=tissue.shape)
    return noise_crush.crush(np.clip(counts, 0, 65535).astype(np.uint16), _PARAMS)


def _crushed_tileset(volume_dir: str, grid: tuple[int, int]) -> None:
    """A saved volume whose Quantized filter has a level-1 tileset of *grid* (columns, rows) crushed tiles."""
    volume = VolumeManager.Load(volume_dir, Create=True)
    assert volume is not None
    (_, block) = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    (_, section) = block.UpdateOrAddChildByAttrib(SectionNode.Create(695), 'Number')
    (_, channel) = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    (_, filter_node) = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Quantized'), 'Name')
    shared.SetFilterCrushAttributes(filter_node, _PARAMS)
    codes = _codes(grid)
    shared.SetFilterCodeHistogram(filter_node, np.bincount(codes.ravel(), minlength=256), _CUTOFFS)
    (_, tile_set) = filter_node.UpdateOrAddChildByAttrib(TilesetNode.Create(), 'Path')
    tile_set.TileXDim = str(_TILE)
    tile_set.TileYDim = str(_TILE)
    tile_set.FilePrefix = _PREFIX
    tile_set.FilePostfix = _POSTFIX
    (_, level) = tile_set.UpdateOrAddChildByAttrib(LevelNode.Create(1), 'Downsample')
    level.GridDimX = grid[0]
    level.GridDimY = grid[1]
    os.makedirs(level.FullPath, exist_ok=True)
    for iy in range(grid[1]):
        for ix in range(grid[0]):
            name = tile_ops.nornir_buildmanager.templates.Current.GridTileName(_PREFIX, ix, iy, _POSTFIX)
            noise_crush.save_crushed_png(os.path.join(level.FullPath, name),
                                         codes[iy * _TILE:(iy + 1) * _TILE, ix * _TILE:(ix + 1) * _TILE], _PARAMS)
    VolumeManager.Save(volume)


def _run_pyramid(volume_dir: str, root: str) -> None:
    """Run the tileset pyramid on the saved volume as the pipeline does: load, then save every node the stage yields."""
    volume = VolumeManager.Load(volume_dir)
    assert volume is not None
    tile_set = volume.find(_TILESET_XPATH)
    assert tile_set is not None
    with mock.patch.object(tile_ops, 'get_temp_dir_for_tileset_level',
                           side_effect=lambda level: os.path.join(root, 'tmp', os.path.basename(level.FullPath))):
        for node in tile_ops._build_tileset_pyramid_levels(tile_set):
            VolumeManager.Save(node)


def _saved_tileset(volume_dir: str) -> Any:
    """The tileset as a fresh load of the volume's metadata sees it."""
    volume = VolumeManager.Load(volume_dir)
    assert volume is not None
    tile_set = volume.find(_TILESET_XPATH)
    assert tile_set is not None
    return tile_set


def _assert_every_coarse_level_recorded(volume_dir: str, downsamples: list[int]) -> None:
    tile_set = _saved_tileset(volume_dir)
    filter_node = tile_set.FindParent('Filter')
    assert [int(level.Downsample) for level in tile_set.Levels] == downsamples
    for level in tile_set.Levels:
        if level.Downsample <= 1:
            continue
        expected = crushlevels.level_params(filter_node, level.Downsample)
        assert expected is not None
        assert level.attrib.get(tile_ops.LINEAGE_COMPLETE_ATTRIB) == '1', f'level {level.Downsample:g}'
        assert float(level.attrib['CrushStep']) == expected.step, f'level {level.Downsample:g}'
        assert float(level.attrib['CrushOffset']) == expected.offset, f'level {level.Downsample:g}'
        assert crushlevels.level_is_current(level, filter_node)
    assert crushlevels.has_rule(tile_set)


@pytest.mark.parametrize(('grid', 'downsamples'), [
    ((4, 4), [1, 2, 4]),  # The finest grid ends at a power-of-2 level, as the docs tutorial's 16x16 grid does
    ((5, 4), [1, 2, 4, 5]),  # The coarsest level is resampled at a downsample that is not a power of 2
])
def test_every_coarse_level_is_saved_with_its_marks(tmp_path, grid, downsamples) -> None:
    volume_dir = str(tmp_path / 'volume')
    _crushed_tileset(volume_dir, grid)

    _run_pyramid(volume_dir, str(tmp_path))

    _assert_every_coarse_level_recorded(volume_dir, downsamples)


def _run_pyramid_counting_builds(volume_dir: str, root: str) -> list[str]:
    """Run the tileset pyramid; the level directories it built, finest first."""
    with mock.patch.object(tile_ops, 'BuildTilesetLevelWithPillow',
                           side_effect=tile_ops.BuildTilesetLevelWithPillow) as pyramid_build, \
            mock.patch.object(tile_ops, '_build_rescaled_tileset_level',
                              side_effect=tile_ops._build_rescaled_tileset_level) as final_build:
        _run_pyramid(volume_dir, root)
    return [os.path.basename(call.args[1]) for call in pyramid_build.call_args_list] + \
        [os.path.basename(call.args[1].FullPath) for call in final_build.call_args_list]


@pytest.mark.parametrize('grid', [(4, 4), (5, 4)])
def test_a_rerun_of_a_current_tileset_builds_nothing(tmp_path, grid) -> None:
    # One-row levels (1x1, 2x1) included: TilesetNode.IsLevelValid never checked the last row, so they were rebuilt
    volume_dir = str(tmp_path / 'volume')
    _crushed_tileset(volume_dir, grid)
    _run_pyramid(volume_dir, str(tmp_path))

    assert _run_pyramid_counting_builds(volume_dir, str(tmp_path)) == []


@pytest.mark.parametrize(('grid', 'downsamples'), [((4, 4), [1, 2, 4]), ((5, 4), [1, 2, 4, 5])])
def test_a_rerun_repairs_a_coarsest_level_saved_without_its_marks(tmp_path, grid, downsamples) -> None:
    volume_dir = str(tmp_path / 'volume')
    _crushed_tileset(volume_dir, grid)
    _run_pyramid(volume_dir, str(tmp_path))
    # The docs tutorial's state: the coarsest level and the Tileset lost their marks
    tile_set = _saved_tileset(volume_dir)
    coarsest = tile_set.Levels[-1]
    for name in (tile_ops.LINEAGE_COMPLETE_ATTRIB, 'CrushStep', 'CrushOffset'):
        delattr(coarsest, name)
    delattr(tile_set, noise_crush.LEVEL_RULE_ATTRIB)
    VolumeManager.Save(tile_set)
    assert not crushlevels.has_rule(_saved_tileset(volume_dir))

    rebuilt = _run_pyramid_counting_builds(volume_dir, str(tmp_path))

    _assert_every_coarse_level_recorded(volume_dir, downsamples)
    # Only the coarsest level is rebuilt; the finer levels are current and keep their tiles
    assert rebuilt == [f'{downsamples[-1]:03d}']
