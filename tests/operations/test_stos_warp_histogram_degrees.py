"""CalculateStosGroupWarpMetrics plots the warp histogram in degrees and keeps the data file in radians.

The warp map's colour bar is in degrees (nornir-imageregistration 71c4e50); the histogram plot was still
drawn over 0..pi/12 radians. warpHistogram_*.xml files store the radian bins, so only the plot changes.
"""
from __future__ import annotations

import builtins
import importlib.util
import os
from typing import Any

import numpy as np
import pytest
from nornir_shared import histogram

from nornir_buildmanager.operations import block
from nornir_buildmanager.volumemanager import VolumeManager

MAPPED = 696


def _load_warp_metrics_helpers() -> Any:
    """Load the volume fixture from test_stos_warp_metrics_keeps_stos.py by path (see CI-hygiene)."""
    path = os.path.join(os.path.dirname(__file__), 'test_stos_warp_metrics_keeps_stos.py')
    spec = importlib.util.spec_from_file_location('_warp_metrics_helpers', path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_warp_histogram_plot_is_degrees_data_is_radians(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    helpers = _load_warp_metrics_helpers()
    plotted: list[tuple[histogram.Histogram, dict[str, Any]]] = []
    real_plot = block.plot.Histogram

    def record_plot(h, image_path, **kwargs):
        plotted.append((h, kwargs))
        return real_plot(h, image_path, **kwargs)

    monkeypatch.setattr(block.plot, 'Histogram', record_plot)

    volume_dir = helpers.make_volume(str(tmp_path))
    helpers._run(volume_dir)

    (plotted_h, kwargs), = plotted
    assert 'degrees' in kwargs['xlabel']

    histogram_node = helpers._mapping(volume_dir).find('Histogram')
    saved = histogram.Histogram.Load(histogram_node.DataFullPath)
    assert saved is not None
    assert saved.MaxValue == pytest.approx(np.pi / 12.0), 'the stored data file must keep radians'

    assert plotted_h.Bins == saved.Bins
    assert plotted_h.BinWidth == pytest.approx(np.degrees(saved.BinWidth))


def test_new_histogram_has_120_bins_over_0_to_pi_over_12(tmp_path) -> None:
    helpers = _load_warp_metrics_helpers()
    volume_dir = helpers.make_volume(str(tmp_path))
    helpers._run(volume_dir)

    saved = histogram.Histogram.Load(helpers._mapping(volume_dir).find('Histogram').DataFullPath)
    assert saved is not None
    assert not saved.IntegerValues
    assert saved.NumBins == 120
    assert saved.MinValue == 0
    assert saved.BinValue(119, fraction=1.0) == pytest.approx(np.pi / 12.0)


def _histogram_node(volume_dir: str) -> Any:
    return _load_warp_metrics_helpers()._mapping(volume_dir).find('Histogram')


def _make_node_predate_bin_format(volume_dir: str) -> None:
    """Drop the IntegerValues attribute, as on Histogram nodes written before 2026-12-07."""
    group = VolumeManager.Load(volume_dir).find('Block').GetStosGroup('Grid32', 32)
    del group.GetSectionMapping(MAPPED).find('Histogram').IntegerValues  # marks the node changed
    VolumeManager.Save(group)  # the group keeps its own VolumeData.xml


@pytest.fixture
def histogram_file_reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """warpHistogram_*.xml paths opened while the fixture is active (each one a NAS round trip on a volume)."""
    reads: list[str] = []
    real_open = builtins.open

    def counting_open(file, mode='r', *args, **kwargs):
        name = os.path.basename(os.fspath(file)) if isinstance(file, (str, os.PathLike)) else ''
        if name.startswith('warpHistogram_') and name.endswith('.xml') and 'r' in mode:
            reads.append(os.fspath(file))
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, 'open', counting_open)
    return reads


def test_old_integer_bin_histogram_is_rebuilt(tmp_path) -> None:
    """A warpHistogram_*.xml written with integer bins (0..72 degrees) is rebuilt on the next run, no hand cleanup.

    Such files come with Histogram nodes written before the bin format was recorded on the node (no IntegerValues
    attribute). After the rebuild the node records the format.
    """
    helpers = _load_warp_metrics_helpers()
    volume_dir = helpers.make_volume(str(tmp_path))
    helpers._run(volume_dir)
    data_path = _histogram_node(volume_dir).DataFullPath

    old = histogram.Histogram.Init(0, np.pi / 12.0, 120)  # the format written before 2026-12-06
    old.Add([0.5])  # one radian-wide bin: lands in bin 47, about 27 degrees on the old axis
    for xml_text in (old.ToXML(), old.ToXML().replace(' IntegerValues="True"', '')):  # stated, then absent
        with open(data_path, 'w') as handle:
            handle.write(xml_text)
        _make_node_predate_bin_format(volume_dir)

        helpers._run(volume_dir)

        rebuilt = histogram.Histogram.Load(data_path)
        assert rebuilt is not None
        assert not rebuilt.IntegerValues
        assert rebuilt.NumBins == 120
        assert rebuilt.BinWidth == pytest.approx(np.pi / 12.0 / 120)
        assert len(list(helpers._mapping(volume_dir).findall('Histogram'))) == 1
        assert _histogram_node(volume_dir).attrib.get('IntegerValues') == 'False'


def test_rerun_reads_no_histogram_file(tmp_path, histogram_file_reads: list[str]) -> None:
    """q001064: the stale check reads the node's IntegerValues attribute, not the warpHistogram_*.xml file."""
    helpers = _load_warp_metrics_helpers()
    volume_dir = helpers.make_volume(str(tmp_path))
    helpers._run(volume_dir)
    assert _histogram_node(volume_dir).attrib.get('IntegerValues') == 'False'
    data_path = _histogram_node(volume_dir).DataFullPath
    written = os.path.getmtime(data_path)

    histogram_file_reads.clear()
    helpers._run(volume_dir)

    assert histogram_file_reads == []
    assert os.path.getmtime(data_path) == written


def test_node_without_bin_format_reads_current_file_once(tmp_path, histogram_file_reads: list[str]) -> None:
    """A current file under a node written before the attribute is read once, confirmed, and not rebuilt."""
    helpers = _load_warp_metrics_helpers()
    volume_dir = helpers.make_volume(str(tmp_path))
    helpers._run(volume_dir)
    data_path = _histogram_node(volume_dir).DataFullPath
    written = os.path.getmtime(data_path)
    _make_node_predate_bin_format(volume_dir)

    histogram_file_reads.clear()
    helpers._run(volume_dir)
    assert len(histogram_file_reads) == 1, histogram_file_reads
    assert _histogram_node(volume_dir).attrib.get('IntegerValues') == 'False'
    assert os.path.getmtime(data_path) == written

    histogram_file_reads.clear()
    helpers._run(volume_dir)
    assert histogram_file_reads == []
