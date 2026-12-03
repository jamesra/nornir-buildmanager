"""The level rule for crushed filters (crushlevels; James, 2026-12-03): every level coarser than 1 has its own step.

BuildTilePyramids quantizes each coarser tile-pyramid level with ``noise_crush.level_params``, records
``CrushStep``/``CrushOffset`` on its ``<Level>`` and ``CrushLevelRule="1"`` on the ``<TilePyramid>``, and rebuilds the
levels a pyramid built before the rule holds. Level 1 is never rewritten. CreateVikingXML copies the attributes, Prune
scores stay in level-1 noise steps, and display tables map a level's codes to the same gray as level 1.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import xml.etree.ElementTree as ETree

import numpy as np
import pytest
from annotation_crops import crush_display
from nornir_buildmanager.importers import shared
from nornir_buildmanager.operations import crushlevels, vikingxml
from nornir_buildmanager.operations import tile as tile_ops
from nornir_buildmanager.operations.pruneobj import PruneObj
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    LevelNode,
    SectionNode,
    TilePyramidNode,
    VolumeManager,
)
from nornir_imageregistration import noise_crush
from nornir_imageregistration.noise_crush import CrushParams
from PIL import Image

_PARAMS = CrushParams(k=2.5, step=100, sigma=40.0, offset=0, bits=8, source_dtype='uint16')
_CUTOFFS = (0.001, 0.999)
_TILES = 4
_SIZE = 256


def _tiles() -> list[np.ndarray]:
    """Level-1 codes of a low-contrast section: tissue spanning 17 sigma plus noise."""
    rng = np.random.default_rng(11)
    y, x = np.mgrid[0:_SIZE, 0:_SIZE].astype(np.float64)
    out = []
    for i in range(_TILES):
        tissue = 5000.0 + 17.0 * _PARAMS.sigma * ((x + i * _SIZE) / (_TILES * _SIZE) + 0.05 * np.sin(y / 20.0))
        counts = tissue + rng.normal(0.0, _PARAMS.sigma, size=tissue.shape)
        out.append(noise_crush.crush(np.clip(counts, 0, 65535).astype(np.uint16), _PARAMS))
    return out


def _sha(path: str) -> str:
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


@pytest.fixture
def volume_dir():
    path = tempfile.mkdtemp(prefix='nornir-crush-levels-')
    yield path
    shutil.rmtree(path, ignore_errors=True)


def _crushed_pyramid(volume_dir: str, histogram: bool = True) -> FilterNode:
    volume = VolumeManager.Load(volume_dir, Create=True)
    (_, block) = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    (_, section) = block.UpdateOrAddChildByAttrib(SectionNode.Create(521), 'Number')
    (_, channel) = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    (_, filter_node) = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Quantized'), 'Name')
    shared.SetFilterCrushAttributes(filter_node, _PARAMS)
    tiles = _tiles()
    if histogram:
        shared.SetFilterCodeHistogram(filter_node, sum(np.bincount(t.ravel(), minlength=256) for t in tiles),
                                      _CUTOFFS)
    filter_node.append(TilePyramidNode.Create(NumberOfTiles=_TILES))
    pyramid = filter_node.TilePyramid
    pyramid.UpdateOrAddChildByAttrib(LevelNode.Create(1), 'Downsample')
    level_dir = os.path.join(pyramid.FullPath, '001')
    os.makedirs(level_dir, exist_ok=True)
    for (i, codes) in enumerate(tiles):
        noise_crush.save_crushed_png(os.path.join(level_dir, f'{i:03d}.png'), codes, _PARAMS)
    VolumeManager.Save(volume)
    return filter_node


def _level_paths(filter_node: FilterNode, level: int) -> list[str]:
    return [os.path.join(filter_node.TilePyramid.FullPath, f'{level:03d}', f'{i:03d}.png') for i in range(_TILES)]


def _codes(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im)


class TestTilePyramid:
    def test_levels_get_their_own_quantization_and_level_one_is_untouched(self, volume_dir):
        filter_node = _crushed_pyramid(volume_dir)
        before = [_sha(p) for p in _level_paths(filter_node, 1)]

        tile_ops.BuildTilePyramids(PyramidNode=filter_node.TilePyramid, Levels=[1, 2, 4, 8, 16])

        assert [_sha(p) for p in _level_paths(filter_node, 1)] == before
        pyramid = filter_node.TilePyramid
        assert pyramid.attrib[noise_crush.LEVEL_RULE_ATTRIB] == '1'
        assert 'CrushStep' not in pyramid.GetLevel(1).attrib
        for ds in (2, 4, 8, 16):
            expected = crushlevels.level_params(filter_node, ds)
            assert expected is not None and expected.bits == 8
            level = pyramid.GetLevel(ds)
            assert float(level.attrib['CrushStep']) == expected.step
            assert float(level.attrib['CrushOffset']) == expected.offset
            for path in _level_paths(filter_node, ds):
                assert noise_crush.read_crush_params(path) == expected

    def test_coarse_levels_resolve_the_tissue(self, volume_dir):
        filter_node = _crushed_pyramid(volume_dir, histogram=False)
        tile_ops.BuildTilePyramids(PyramidNode=filter_node.TilePyramid, Levels=[1, 2, 4, 8, 16])
        legacy = len(np.unique(np.concatenate([_codes(p).ravel() for p in _level_paths(filter_node, 16)])))
        assert noise_crush.LEVEL_RULE_ATTRIB not in filter_node.TilePyramid.attrib  # no histogram: old behaviour

        # The histogram arrives (ComputeCodeHistograms): the levels built without the rule are stale and rebuilt.
        shared.SetFilterCodeHistogram(
            filter_node, sum(np.bincount(t.ravel(), minlength=256) for t in _tiles()), _CUTOFFS)
        assert not crushlevels.level_is_current(filter_node.TilePyramid.GetLevel(16), filter_node)
        tile_ops.BuildTilePyramids(PyramidNode=filter_node.TilePyramid, Levels=[1, 2])
        rule = len(np.unique(np.concatenate([_codes(p).ravel() for p in _level_paths(filter_node, 16)])))

        print(f"distinct values at ds16 (legacy, level rule): {legacy}, {rule}")
        assert legacy <= 12 and rule >= 30
        assert crushlevels.has_rule(filter_node.TilePyramid)
        assert noise_crush.read_crush_params(_level_paths(filter_node, 16)[0]) == \
            crushlevels.level_params(filter_node, 16)

    def test_assemble_refreshes_a_stale_level(self, volume_dir):
        filter_node = _crushed_pyramid(volume_dir)
        tile_ops.BuildTilePyramids(PyramidNode=filter_node.TilePyramid, Levels=[1, 2, 4])
        level = filter_node.TilePyramid.GetLevel(4)
        del level.attrib['CrushStep']  # as a pyramid built before the rule
        assert tile_ops.RefreshCrushedTilePyramidLevel(filter_node.TilePyramid, 4, tile_ops.logging.getLogger())
        assert crushlevels.level_is_current(filter_node.TilePyramid.GetLevel(4), filter_node)
        assert not tile_ops.RefreshCrushedTilePyramidLevel(filter_node.TilePyramid, 4, tile_ops.logging.getLogger())


class TestReaders:
    def test_viking_xml_carries_the_level_quantization(self, volume_dir):
        filter_node = _crushed_pyramid(volume_dir)
        tile_ops.BuildTilePyramids(PyramidNode=filter_node.TilePyramid, Levels=[1, 2, 4])
        pyramid = vikingxml.ParsePyramidNode(filter_node, filter_node.TilePyramid, ETree.Element('Section'))

        assert pyramid.attrib['CrushLevelRule'] == '1'
        assert pyramid.attrib['CrushStep'] == '100'  # level 1 keeps the node's own
        levels = {level.attrib['Downsample']: level.attrib for level in pyramid.findall('Level')}
        assert 'CrushStep' not in levels['1']
        expected = crushlevels.level_params(filter_node, 4)
        assert float(levels['4']['CrushStep']) == expected.step
        assert float(levels['4']['CrushOffset']) == expected.offset

    def test_prune_scores_stay_in_level_one_steps(self, volume_dir):
        filter_node = _crushed_pyramid(volume_dir)
        tile_ops.BuildTilePyramids(PyramidNode=filter_node.TilePyramid, Levels=[1, 2, 4])
        expected = crushlevels.level_params(filter_node, 4)
        assert PruneObj.LevelCodeScale(filter_node, 4) == pytest.approx(expected.step / _PARAMS.step)
        assert PruneObj.LevelCodeScale(filter_node, 1) == 1.0
        assert PruneObj.CrushedScoreUnits(filter_node) == 'Level1NoiseSteps'

    def test_display_lut_shows_the_same_counts_as_the_same_gray(self, volume_dir):
        filter_node = _crushed_pyramid(volume_dir)
        level = crushlevels.level_params(filter_node, 16)
        info = crush_display.CrushInfo.from_attributes(
            filter_node.attrib, filter_node.CodeHistogram, ((16.0, level.step, level.offset),))
        level_one = crush_display.display_lut(info)
        coarse = crush_display.display_lut(info, downsample=16)
        np.testing.assert_array_equal(crush_display.display_lut(info, downsample=4), level_one)  # no rule for 4
        for code in (49, 52, 55):  # level-1 codes inside the tissue
            level_code = round(noise_crush.convert_codes(code, _PARAMS, level))
            assert abs(int(coarse[level_code]) - int(level_one[code])) <= 2

    def test_level_rules_need_the_rule_attribute(self):
        level = ETree.Element('Level', {'Downsample': '4', 'CrushStep': '25.0', 'CrushOffset': '4850.0'})
        assert crush_display.level_rules({}, [level]) == ()
        assert crush_display.level_rules({'CrushLevelRule': '1'}, [level]) == ((4.0, 25.0, 4850.0),)

    def test_leveled_maps_the_display_range_into_each_level(self, volume_dir):
        """AdjustAssembledContrast: the same counts get the same Leveled gray at level 1 and at a coarse level."""
        filter_node = _crushed_pyramid(volume_dir)
        filter_node.CrushDisplayRange = (48.0, 58.0)  # level-1 codes
        coarse = crushlevels.level_params(filter_node, 16)
        # Codes inside the histogram's p0.1-p99.9 (outside it, coarse levels clip by design)
        (low, high) = noise_crush.level_code_range(_PARAMS, filter_node.CodeHistogram)
        level_one_codes = np.arange(low, high + 1, dtype=np.uint8).reshape(1, -1)
        images = {1: (level_one_codes, _PARAMS),
                  16: (noise_crush.quantize_counts(noise_crush.uncrush(level_one_codes, _PARAMS), coarse), coarse)}
        leveled = {}
        for (ds, (codes, params)) in images.items():
            image = filter_node.Imageset.GetOrCreateImage(ds, f'{ds}.png', GenerateData=False)
            os.makedirs(os.path.dirname(image.FullPath), exist_ok=True)
            noise_crush.save_crushed_png(image.FullPath, codes, params)
        list(tile_ops.PrepareAssembledContrastFilter(filter_node, 'Leveled'))
        for ds in images:
            level_node = filter_node.Imageset.GetLevel(ds)
            assert tile_ops.AutolevelAssembledImage(level_node, 'Leveled') is not None
            output = filter_node.Parent.GetFilter('Leveled').Imageset.GetImage(ds)
            leveled[ds] = _codes(output.FullPath).astype(int)
        assert np.abs(leveled[16] - leveled[1]).max() <= 2
        assert leveled[1].max() - leveled[1].min() > 150  # the window spreads these codes over most of 8 bits
