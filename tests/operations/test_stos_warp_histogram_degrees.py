"""CalculateStosGroupWarpMetrics plots the warp histogram in degrees and keeps the data file in radians.

The warp map's colour bar is in degrees (nornir-imageregistration 71c4e50); the histogram plot was still
drawn over 0..pi/12 radians. warpHistogram_*.xml files store the radian bins, so only the plot changes.
"""
from __future__ import annotations

import importlib.util
import os
from typing import Any

import numpy as np
import pytest
from nornir_shared import histogram

from nornir_buildmanager.operations import block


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


def test_old_integer_bin_histogram_is_rebuilt(tmp_path) -> None:
    """A warpHistogram_*.xml written with integer bins (0..72 degrees) is rebuilt on the next run, no hand cleanup."""
    helpers = _load_warp_metrics_helpers()
    volume_dir = helpers.make_volume(str(tmp_path))
    helpers._run(volume_dir)
    data_path = helpers._mapping(volume_dir).find('Histogram').DataFullPath

    old = histogram.Histogram.Init(0, np.pi / 12.0, 120)  # the format written before 2026-12-06
    old.Add([0.5])  # one radian-wide bin: lands in bin 47, about 27 degrees on the old axis
    for xml_text in (old.ToXML(), old.ToXML().replace(' IntegerValues="True"', '')):  # stated, then absent
        with open(data_path, 'w') as handle:
            handle.write(xml_text)

        helpers._run(volume_dir)

        rebuilt = histogram.Histogram.Load(data_path)
        assert rebuilt is not None
        assert not rebuilt.IntegerValues
        assert rebuilt.NumBins == 120
        assert rebuilt.BinWidth == pytest.approx(np.pi / 12.0 / 120)
        assert len(list(helpers._mapping(volume_dir).findall('Histogram'))) == 1
