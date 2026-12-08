"""Mosaic's -inter_tile_distance and -first_pass_inter_tile_distance reach the translate settings.

q001170 (James, 2026-12-07: "wire"). Pipelines.xml passed ``inter_tile_distance=`` to TranslateTransform, which
takes ``inter_tile_distance_scale`` (the value fell into **kwargs), and TranslateTransform passed None for the first
pass, so neither option did anything. The defaults must stay what TranslateSettings used: 1.0, and half of it for
the first pass. The pipeline runs on a small imported volume and stops when the settings are about to be saved.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import tempfile
import unittest
from typing import Any, cast
from unittest import mock

import nornir_imageregistration.settings

import nornir_buildmanager.build
from nornir_buildmanager.importers import mrc
from nornir_buildmanager.volumemanager import VolumeManager

# A small synthetic MRC stack; loaded by path because test packages of several repos are each named `tests`.
_spec = importlib.util.spec_from_file_location(
    "_mrc_fliplist_fixture",
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "importers", "test_mrc_fliplist.py"))
assert _spec is not None and _spec.loader is not None
_fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fixture)


class _Stop(BaseException):
    """Ends the pipeline once the translate settings are known."""


class TestMosaicInterTileDistance(unittest.TestCase):

    _volume: str

    @classmethod
    def setUpClass(cls) -> None:
        root = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, root, ignore_errors=True)
        path = os.path.join(root, 'in', '0003', '3.mrc')
        os.makedirs(os.path.dirname(path))
        _fixture._write_stack(path)
        cls._volume = os.path.join(root, 'vol')
        with mock.patch.dict(os.environ, {'NORNIR_IMPORT_CACHE_PATH': os.path.join(root, 'cache')}):
            volume = VolumeManager.Load(cls._volume, Create=True)
            for node in mrc.MRCImport.ToMosaic(cast(Any, volume), path, (0.0001, 0.9999)):
                node.Save()

    def _settings(self, *options: str) -> nornir_imageregistration.settings.TranslateSettings:
        """The TranslateSettings a Mosaic run with *options* would save."""
        captured: list = []

        def stop(settings, path):
            captured.append(settings)
            raise _Stop()

        with mock.patch.object(nornir_imageregistration.settings, 'GetOrSaveTranslateSettings', side_effect=stop), \
                self.assertRaises(_Stop):
            nornir_buildmanager.build.Execute(buildArgs=[
                '-debug', self._volume, 'Mosaic', '-InputFilter', 'Quantized', '-InputTransform', 'Stage', *options])
        self.assertEqual(1, len(captured))
        return captured[0]

    def test_defaults_are_unchanged(self) -> None:
        settings = self._settings()
        self.assertEqual(1.0, settings.inter_tile_distance_scale)
        self.assertIsInstance(settings.inter_tile_distance_scale, float)  # the settings file writes 1.0, not 1
        self.assertEqual(0.5, settings.first_pass_inter_tile_distance_scale)

    def test_values_reach_the_settings(self) -> None:
        settings = self._settings('-inter_tile_distance', '0.4', '-first_pass_inter_tile_distance', '0.3')
        self.assertEqual(0.4, settings.inter_tile_distance_scale)
        self.assertEqual(0.3, settings.first_pass_inter_tile_distance_scale)

    def test_first_pass_defaults_to_half(self) -> None:
        settings = self._settings('-inter_tile_distance', '0.4')
        self.assertEqual(0.4, settings.inter_tile_distance_scale)
        self.assertEqual(0.2, settings.first_pass_inter_tile_distance_scale)


if __name__ == '__main__':
    unittest.main()
