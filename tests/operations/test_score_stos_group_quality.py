"""Tests for ScoreStosGroupQuality cache + PairZNCC attrib updates."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import nornir_imageregistration.core as core
from nornir_buildmanager.operations import block
from nornir_imageregistration.files.stosfile import StosFile
from nornir_imageregistration.stos_quality import load_quality_cache
from nornir_imageregistration.transforms import factory


def _identity_transform(shape: tuple[int, int] = (32, 32)):
    dims = np.asarray(shape, dtype=np.float64)
    return factory.CreateRigidTransform((0, 0), 0.0, dims, dims)


def _write_stos(group: Path, name: str = '2-1_ctrl-TEM_map-TEM.stos') -> Path:
    images = group.parent / 'images'
    ctrl = images / 'ctrl.png'
    mapped = images / 'map.png'
    images.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    image = rng.integers(32, 224, size=(32, 32), dtype=np.uint8)
    core.SaveImage(str(ctrl), image)
    core.SaveImage(str(mapped), image)
    group.mkdir(parents=True, exist_ok=True)
    stos_path = group / name
    stos = StosFile()
    stos.ControlImageFullPath = str(ctrl)
    stos.MappedImageFullPath = str(mapped)
    stos.ControlImageDim = [1.0, 1.0, 32, 32]
    stos.MappedImageDim = [1.0, 1.0, 32, 32]
    stos.Downsample = 1
    stos.Transform = _identity_transform()
    stos.Save(str(stos_path))
    return stos_path


def test_score_stos_group_quality_writes_cache_and_attrib(tmp_path: Path) -> None:
    """Batch scorer writes JSON and sets PairZNCC on the transform node."""
    group_dir = tmp_path / 'Grid16'
    stos_path = _write_stos(group_dir)

    transform_node = MagicMock()
    transform_node.FullPath = str(stos_path)
    transform_node.Path = stos_path.name
    transform_node.PairZNCC = None
    transform_node.FindParent = MagicMock(return_value=None)

    group_node = MagicMock()
    group_node.FullPath = str(group_dir)
    group_node.TransformsForMapping = MagicMock(return_value=[transform_node])
    group_node.PathToManualTransform = MagicMock(return_value=None)
    group_node.FindParent = MagicMock(return_value=None)

    mapping = MagicMock()
    mapping.Mapped = [2]
    mapping.Control = 1
    stos_map = MagicMock()
    stos_map.Mappings = [mapping]

    logger = MagicMock()
    with patch.object(block, "report_stos_work_progress") as report:
        result = block.ScoreStosGroupQuality(
            {},
            stos_map_node=stos_map,
            group_node=group_node,
            Logger=logger,
            MaxSide=64,
        )
    assert result is group_node
    assert report.call_args_list[0].args[0] == "stos_quality:files"
    assert report.call_args_list[0].args[2] == 1
    assert report.call_args_list[0].args[1] == 0
    assert report.call_args_list[-1].args[1] == 1
    assert result is group_node

    cache = load_quality_cache(str(group_dir))
    assert stos_path.name in cache.entries
    assert cache.entries[stos_path.name]['pair_zncc'] > 0.95
    assert transform_node.PairZNCC == pytest.approx(cache.entries[stos_path.name]['pair_zncc'])


def test_merge_refine_quality_summary(tmp_path: Path) -> None:
    """Refine diagnostics merge into the quality cache without requiring pair ZNCC."""
    group_dir = tmp_path / 'Grid16'
    stos_path = _write_stos(group_dir)
    # Refine writes the pair's passes under refine_diagnostics/<stos stem>.
    npz_dir = group_dir / 'refine_diagnostics' / stos_path.stem
    npz_dir.mkdir(parents=True)
    npz = npz_dir / 'refine_pass02_diagnostics.npz'
    zncc = np.asarray([0.4, 0.8], dtype=np.float64)
    locked = np.asarray([True, True], dtype=bool)
    role = np.asarray([2, 2], dtype=np.int64)
    np.savez_compressed(npz, zncc=zncc, locked=locked, role=role)
    # A folder-level file names no pair and is ignored, even with a later pass.
    np.savez_compressed(group_dir / 'refine_pass05_diagnostics.npz', zncc=np.asarray([0.1]),
                        locked=np.asarray([True]), role=np.asarray([2]))

    block._merge_refine_quality_summary(str(stos_path))
    cache = load_quality_cache(str(group_dir))
    entry = cache.entries[stos_path.name]
    assert entry['refine']['pass'] == 2
    assert entry['refine']['median_lock_zncc'] == pytest.approx(0.6)


def _mock_group(group_dir: Path, stos_path: Path) -> tuple[MagicMock, MagicMock]:
    """Return (stos_map, group_node) mocks with one transform for *stos_path*."""
    transform_node = MagicMock()
    transform_node.FullPath = str(stos_path)
    transform_node.Path = stos_path.name
    transform_node.PairZNCC = None

    group_node = MagicMock()
    group_node.FullPath = str(group_dir)
    group_node.Name = group_dir.name
    group_node.TransformsForMapping = MagicMock(return_value=[transform_node])
    group_node.PathToManualTransform = MagicMock(return_value=None)
    group_node.FindParent = MagicMock(return_value=None)

    mapping = MagicMock()
    mapping.Mapped = [2]
    mapping.Control = 1
    stos_map = MagicMock()
    stos_map.Mappings = [mapping]
    return stos_map, group_node


def test_score_stos_group_quality_fails_when_every_pair_fails(tmp_path: Path) -> None:
    """No pair scored: the stage raises, naming the missing image and the downsample that exists."""
    group_dir = tmp_path / 'SliceToVolume1'
    stos_path = _write_stos(group_dir)
    stos = StosFile.Load(str(stos_path))
    # The images exist only at downsample 008; the stos names downsample 001 copies.
    ds8 = tmp_path / 'Images' / '008'
    ds8.mkdir(parents=True)
    for attr in ('ControlImageFullPath', 'MappedImageFullPath'):
        src = Path(getattr(stos, attr))
        (ds8 / src.name).write_bytes(src.read_bytes())
        setattr(stos, attr, str(tmp_path / 'Images' / '001' / src.name))
    stos.Save(str(stos_path))

    stos_map, group_node = _mock_group(group_dir, stos_path)
    with patch.object(block, "report_stos_work_progress"), \
            patch.object(block.prettyoutput, "Log") as log, \
            pytest.raises(block.NornirUserException) as raised:
        block.ScoreStosGroupQuality({}, stos_map_node=stos_map, group_node=group_node,
                                    Logger=MagicMock(), MaxSide=64)
    message = str(raised.value)
    assert str(tmp_path / 'Images' / '001' / 'ctrl.png') in message
    assert '008' in message
    assert any('failed=1' in str(c.args[0]) for c in log.call_args_list)


def test_score_stos_group_quality_reports_failed_count(tmp_path: Path) -> None:
    """One pair scores and one fails: the stage succeeds and prints the failed count."""
    group_dir = tmp_path / 'Grid16'
    good = _write_stos(group_dir)
    bad = _write_stos(group_dir, name='3-2_ctrl-TEM_map-TEM.stos')
    stos = StosFile.Load(str(bad))
    stos.ControlImageFullPath = str(tmp_path / 'missing' / 'ctrl.png')
    stos.Save(str(bad))

    stos_map, group_node = _mock_group(group_dir, good)
    nodes = [group_node.TransformsForMapping.return_value[0], MagicMock(FullPath=str(bad), PairZNCC=None)]
    group_node.TransformsForMapping = MagicMock(return_value=nodes)
    with patch.object(block, "report_stos_work_progress"), patch.object(block.prettyoutput, "Log") as log:
        block.ScoreStosGroupQuality({}, stos_map_node=stos_map, group_node=group_node,
                                    Logger=MagicMock(), MaxSide=64)
    summary = [str(c.args[0]) for c in log.call_args_list if 'scored=' in str(c.args[0])]
    assert summary and 'scored=1' in summary[0] and 'failed=1' in summary[0]
