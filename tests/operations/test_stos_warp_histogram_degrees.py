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
