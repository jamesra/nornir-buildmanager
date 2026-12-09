"""A crushed IDoc import does not re-read the tiles it has just written.

RC2-v2 1434 on storage2, 2026-12-09: the post-import check (``RemoveInvalidMosaicImages``) re-opened every level-1
tile, and one the import had just written answered EAGAIN, then hung reads for 1 h 54 min; the section failed.
``CrushTiles`` raises on a tile it could not write and counts the ones it wrote, so a full count proves the level
without I/O. The legacy (uncrushed) conversion logs and skips a failed tile, so it keeps the check.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import tempfile
import unittest
from typing import Any, cast
from unittest import mock

from nornir_buildmanager.importers import idoc
from nornir_buildmanager.volumemanager import VolumeManager
from nornir_imageregistration.files import mosaicfile

# Shared fixture loaded by path: test packages of several repos are each named `tests` (CI-hygiene).
_spec = importlib.util.spec_from_file_location(
    "_idoc_undecodable_fixture_reread", os.path.join(os.path.dirname(__file__), "test_idoc_undecodable_tile.py"))
assert _spec is not None and _spec.loader is not None
_fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fixture)


class TestNoRereadAfterCrush(unittest.TestCase):

    def setUp(self) -> None:
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.section_dir = os.path.join(self.root, 'import', '0019')
        os.makedirs(self.section_dir)
        _fixture.write_section(self.section_dir)
        patcher = mock.patch.dict(os.environ, {'NORNIR_IMPORT_CACHE_PATH': os.path.join(self.root, 'cache')})
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_import(self, **kwargs) -> mock.MagicMock:
        """Import section 19 and return the spy on ``RemoveInvalidMosaicImages`` (it still runs)."""
        volume = VolumeManager.Load(os.path.join(self.root, 'volume'), Create=True)
        real = mosaicfile.MosaicFile.RemoveInvalidMosaicImages
        with mock.patch.object(mosaicfile.MosaicFile, 'RemoveInvalidMosaicImages', autospec=True,
                               side_effect=real) as spy:
            for node in idoc.SerialEMIDocImport.ToMosaic(cast(Any, volume), os.path.join(self.section_dir, '19.idoc'),
                                                         (0.0001, 0.9999), **kwargs):
                node.Save()  # as the pipeline does for each yielded node
        return spy

    def test_crushed_import_skips_the_reread(self) -> None:
        self.run_import().assert_not_called()

    def test_legacy_conversion_keeps_the_check(self) -> None:
        self.run_import(NoCrush=True).assert_called_once()


if __name__ == '__main__':
    unittest.main()
