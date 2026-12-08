"""Mosaic's translate step writes the final relaxed graph beside its TranslateReport.

S0 of the mosaic-repair process (James, 2026-12-08: cut bad seams, relax the thinned graph, then merge layouts):
``Translated_<InputTransform>_Graph.tsv`` lists every edge translate relaxed, so a later step can see which
seams held and which pulled. The pipeline runs on a small imported MRC stack whose three tiles are cut from
one texture, and stops once the report and graph are saved.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import struct
import tempfile
import unittest
from typing import Any, cast
from unittest import mock

import nornir_buildmanager.build
import nornir_imageregistration
import numpy as np
import scipy.ndimage
from nornir_buildmanager.importers import mrc
from nornir_buildmanager.operations import registration
from nornir_buildmanager.volumemanager import VolumeManager
from nornir_imageregistration.translate_report import load_graph

# The synthetic MRC writer; loaded by path because test packages of several repos are each named `tests`.
_spec = importlib.util.spec_from_file_location(
    "_mrc_synthetic_fixture",
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "importers", "test_mrc_synthetic_stacks.py"))
assert _spec is not None and _spec.loader is not None
_fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fixture)

_TILE = 512
_STEP_STAGE = 20  # raw stage units; 25 is 1 um, 500 px at the fixture's 2 nm pixels
_STEP_PX = 400
_TILES = 3  # one row along X


class _Stop(BaseException):
    """Ends the pipeline once the translate report and graph are written."""


def _write_row(path: str) -> None:
    """Three overlapping uint16 tiles in a row, cut from one smooth texture."""
    width = _STEP_PX * (_TILES - 1) + _TILE
    texture = scipy.ndimage.gaussian_filter(np.random.default_rng(11).random((_TILE, width)), 4.0)
    texture = (texture - texture.min()) / (texture.max() - texture.min())
    frames = np.stack([texture[:, i * _STEP_PX:i * _STEP_PX + _TILE] for i in range(_TILES)])
    _fixture._write_mrc(path, (1000 + frames * 2000).astype(np.uint16), 6)
    with open(path, 'r+b') as f:
        for i in range(_TILES):
            f.seek(mrc.MRCFile.HeaderLength + 4 * i)
            f.write(struct.pack('<hh', _STEP_STAGE * i, 0))


class TestMosaicWritesTranslateGraph(unittest.TestCase):

    def setUp(self) -> None:
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        path = os.path.join(root, 'in', '0003', '3.mrc')
        os.makedirs(os.path.dirname(path))
        _write_row(path)
        self.volume = os.path.join(root, 'vol')
        with mock.patch.dict(os.environ, {'NORNIR_IMPORT_CACHE_PATH': os.path.join(root, 'cache')}):
            volume = VolumeManager.Load(self.volume, Create=True)
            for node in mrc.MRCImport.ToMosaic(cast(Any, volume), path, (0.0001, 0.9999)):
                node.Save()

    def test_the_graph_file_lists_the_edges_of_the_final_layout(self) -> None:
        layouts: list = []
        saved: list[str] = []
        translate = nornir_imageregistration.TranslateTiles2
        save_report = registration._SaveTranslateReport

        def keep_layout(*args, **kwargs):
            result = translate(*args, **kwargs)
            layouts.append(result[0])
            return result

        def save_then_stop(report, report_full_path, *args, **kwargs):
            save_report(report, report_full_path, *args, **kwargs)
            saved.append(report_full_path)
            raise _Stop()

        with mock.patch.object(nornir_imageregistration, 'TranslateTiles2', side_effect=keep_layout), \
                mock.patch.object(registration, '_SaveTranslateReport', side_effect=save_then_stop), \
                self.assertRaises(_Stop):
            nornir_buildmanager.build.Execute(buildArgs=[
                '-debug', self.volume, 'Mosaic', '-InputFilter', 'Quantized', '-InputTransform', 'Stage'])

        self.assertEqual(1, len(layouts))
        self.assertEqual(1, len(saved))
        self.assertTrue(saved[0].endswith('Translated_Stage_TranslateReport.json'), saved[0])
        graph_path = os.path.join(os.path.dirname(saved[0]), 'Translated_Stage_Graph.tsv')
        self.assertTrue(os.path.exists(graph_path))

        layout = layouts[0]
        edges = load_graph(graph_path)
        self.assertEqual([(0, 1), (1, 2)], sorted(layout.linked_nodes))
        self.assertEqual(sorted(layout.linked_nodes), sorted((e.A, e.B) for e in edges))
        for edge in edges:
            self.assertEqual('measured', edge.source)
            self.assertEqual((0, 0), (edge.component_A, edge.component_B))
            self.assertAlmostEqual(layout.nodes[edge.A].GetWeight(edge.B), edge.weight, places=5)
            self.assertTrue(np.isfinite(edge.ncc))
            self.assertLess(edge.residual_px, 2.0)


if __name__ == '__main__':
    unittest.main()
