"""Imports record on the filter which nornir release wrote its tiles (``ImportVersion``, ``ImportRevision``).

James, 2026-12-08: "I need nornir imports to start tagging imported filters with the version used to import the data."
The attributes change only when an import writes tiles into the filter: a re-run that writes nothing leaves the
filter's VolumeData.xml untouched.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import sqlite3
import tempfile
import unittest
from typing import Any, cast
from unittest import mock

from nornir_buildmanager.importers import idoc, mrc, shared
from nornir_buildmanager.volumemanager import FilterNode, VolumeManager
from nornir_shared.release import NornirRelease

# Shared fixture loaded by path: test packages of several repos are each named `tests` (CI-hygiene).
_spec = importlib.util.spec_from_file_location(
    "_idoc_undecodable_fixture_stamp", os.path.join(os.path.dirname(__file__), "test_idoc_undecodable_tile.py"))
assert _spec is not None and _spec.loader is not None
_fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fixture)

_OLD = NornirRelease('1.7.46', 'a' * 40)
_NEW = NornirRelease('1.7.47', 'b' * 40 + '-dirty')

_MRC_SECTION = os.path.join(os.environ.get('TESTINPUTPATH', ''), 'PlatformRaw', 'MRC', 'SmallMouse', '0001', '1.mrc')


def _stamp(filter_node: Any) -> tuple[str | None, str | None]:
    return (filter_node.attrib.get(shared.IMPORT_VERSION_ATTRIB), filter_node.attrib.get(shared.IMPORT_REVISION_ATTRIB))


class TestStampImportVersion(unittest.TestCase):

    def test_sets_both_and_reports_a_change_once(self) -> None:
        node = FilterNode.Create(Name='Quantized')
        node._AttributesChanged = False
        with mock.patch.object(shared.release, 'GetNornirRelease', return_value=_NEW):
            self.assertTrue(shared.StampImportVersion(node))
            self.assertEqual(('1.7.47', 'b' * 40 + '-dirty'), _stamp(node))
            node._AttributesChanged = False
            self.assertFalse(shared.StampImportVersion(node))
            self.assertFalse(node.AttributesChanged)


class TestIDocImportStamp(unittest.TestCase):

    def setUp(self) -> None:
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.section_dir = os.path.join(self.root, 'import', '0019')
        os.makedirs(self.section_dir)
        _fixture.write_section(self.section_dir)
        patcher = mock.patch.dict(os.environ, {'NORNIR_IMPORT_CACHE_PATH': os.path.join(self.root, 'cache')})
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_import(self, found: NornirRelease, **kwargs) -> Any:
        volume = VolumeManager.Load(os.path.join(self.root, 'volume'), Create=True)
        with mock.patch.object(shared.release, 'GetNornirRelease', return_value=found):
            for node in idoc.SerialEMIDocImport.ToMosaic(cast(Any, volume), os.path.join(self.section_dir, '19.idoc'),
                                                         (0.0001, 0.9999), **kwargs):
                node.Save()  # as the pipeline does for each yielded node
        return volume

    def filter(self, volume: Any, name: str) -> Any:
        return volume.find('Block').GetSection(19).GetChannel('TEM').GetFilter(name)

    def saved_filter(self, name: str) -> Any:
        """The filter as a fresh load of the volume's XML reads it."""
        return self.filter(VolumeManager.Load(os.path.join(self.root, 'volume')), name)

    def remove_tiles(self, name: str) -> None:
        """As a gain change or re-crush does: the filter's level-1 tiles are gone, so every tile is written again."""
        level = self.filter(VolumeManager.Load(os.path.join(self.root, 'volume')), name).TilePyramid.GetLevel(1)
        for entry in os.listdir(level.FullPath):
            if entry.endswith('.png'):
                os.remove(os.path.join(level.FullPath, entry))

    def check_cycle(self, name: str, **kwargs) -> None:
        self.run_import(_OLD, **kwargs)
        self.assertEqual(tuple(_OLD), _stamp(self.saved_filter(name)))

        # A re-run that writes nothing keeps the stamp and does not rewrite the filter's metadata.
        filter_xml = os.path.join(self.saved_filter(name).FullPath, 'VolumeData.xml')
        with open(filter_xml, 'rb') as f:
            before = f.read()
        self.run_import(_NEW, **kwargs)
        self.assertEqual(tuple(_OLD), _stamp(self.saved_filter(name)))
        with open(filter_xml, 'rb') as f:
            self.assertEqual(before, f.read())

        # A run that writes the tiles again records its own release.
        self.remove_tiles(name)
        self.run_import(_NEW, **kwargs)
        self.assertEqual(tuple(_NEW), _stamp(self.saved_filter(name)))

    def test_crushed_import(self) -> None:
        self.check_cycle(shared.CRUSHED_FILTER_NAME)

    def test_legacy_nocrush_import(self) -> None:
        self.check_cycle('Raw8', NoCrush=True)

    def test_existing_filter_without_a_stamp_is_left_alone(self) -> None:
        """A section imported before this change gains no stamp from a re-run that writes no tiles."""
        volume = self.run_import(_OLD)
        filter_node = self.filter(volume, shared.CRUSHED_FILTER_NAME)
        del filter_node.attrib[shared.IMPORT_VERSION_ATTRIB]
        del filter_node.attrib[shared.IMPORT_REVISION_ATTRIB]
        filter_node._AttributesChanged = True
        filter_node.Save()
        self.run_import(_NEW)
        self.assertEqual((None, None), _stamp(self.saved_filter(shared.CRUSHED_FILTER_NAME)))

    def test_stamp_reaches_the_sqlite_shadow(self) -> None:
        with mock.patch.dict(os.environ, {'NORNIR_VOLUME_METADATA_SHADOW_SQLITE': '1'}):
            self.run_import(_OLD)
        db = os.path.join(self.root, 'volume', 'VolumeData.db')
        self.assertTrue(os.path.isfile(db))
        conn = sqlite3.connect(db)
        try:
            rows = conn.execute("SELECT n.tag, a.key, a.value FROM node_attribs a JOIN nodes n ON n.id = a.node_id "
                                "WHERE a.key IN (?, ?)",
                                (shared.IMPORT_VERSION_ATTRIB, shared.IMPORT_REVISION_ATTRIB)).fetchall()
        finally:
            conn.close()
        self.assertIn(('Filter', shared.IMPORT_VERSION_ATTRIB, _OLD.version), rows)
        self.assertIn(('Filter', shared.IMPORT_REVISION_ATTRIB, _OLD.revision), rows)


@unittest.skipUnless(os.path.isfile(_MRC_SECTION), 'needs_data: SmallMouse MRC not under TESTINPUTPATH')
class TestMRCImportStamp(unittest.TestCase):

    def setUp(self) -> None:
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        patcher = mock.patch.dict(os.environ, {'NORNIR_IMPORT_CACHE_PATH': os.path.join(self.root, 'cache')})
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_import(self, found: NornirRelease) -> Any:
        volume = VolumeManager.Load(os.path.join(self.root, 'volume'), Create=True)
        with mock.patch.object(shared.release, 'GetNornirRelease', return_value=found):
            for node in mrc.MRCImport.ToMosaic(cast(Any, volume), _MRC_SECTION, (0.0001, 0.9999)):
                node.Save()  # as the pipeline does for each yielded node
        reloaded = cast(Any, VolumeManager.Load(os.path.join(self.root, 'volume')))
        return reloaded.find('Block').GetSection(1).GetChannel('TEM').GetFilter(shared.CRUSHED_FILTER_NAME)

    def test_fresh_noop_and_rewrite(self) -> None:
        self.assertEqual(tuple(_OLD), _stamp(self.run_import(_OLD)))
        self.assertEqual(tuple(_OLD), _stamp(self.run_import(_NEW)))
        filter_node = self.run_import(_NEW)
        level = filter_node.TilePyramid.GetLevel(1).FullPath
        os.remove(os.path.join(level, min(e for e in os.listdir(level) if e.endswith('.png'))))
        self.assertEqual(tuple(_NEW), _stamp(self.run_import(_NEW)))


if __name__ == '__main__':
    unittest.main()
