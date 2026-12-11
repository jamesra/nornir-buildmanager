"""Manual offsets survive a lost file, and the translate report surfaces a bad join.

RC3 1637's manual offsets went missing at some point. TranslateTransform then wrote an empty
offsets file, which also made it newer than the mosaic, so the next build would have rebuilt the
section without the fix and said nothing. The translate report now records the offsets a mosaic
was built with, so a missing file is restored from it; if it cannot be, the mosaic is left alone.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import nornir_imageregistration
import numpy as np
from nornir_buildmanager.operations import registration
from nornir_imageregistration.settings import LoadMosaicOffsets, TileOffset
from nornir_imageregistration.translate_report import TranslateReport, WarpedPair
from PIL import Image


class _FakeTransformNode:
    def __init__(self, attrib: dict[str, str] | None = None):
        self.attrib = dict(attrib or {})
        self.FullPath = 'Translated_Prune_Max0.5.mosaic'


class _FakeParentNode:
    def __init__(self):
        self.children = []

    def UpdateOrAddChildByAttrib(self, node, attrib_name):
        for i, child in enumerate(self.children):
            if child.attrib[attrib_name] == node.attrib[attrib_name]:
                self.children[i] = node
                return False, node
        self.children.append(node)
        return True, node

    def GetChildByAttrib(self, element_name, attrib_name, value):
        return next((c for c in self.children if c.tag == element_name and c.attrib.get(attrib_name) == value), None)

    def remove(self, node):
        self.children.remove(node)


class _TempDir(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='test_manual_offsets_')
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.offsets_path = os.path.join(self.tmpdir, 'Translated_Prune_ManualOffsets.csv')
        self.report_path = os.path.join(self.tmpdir, 'Translated_Prune_TranslateReport.json')


class TestRestoreManualOffsets(_TempDir):

    def write_report(self, offsets):
        report = TranslateReport()
        report.set_known_offsets(offsets, [])
        report.save(self.report_path)

    def test_a_missing_file_is_restored_from_the_report(self):
        used = [TileOffset(A=445, B=17, Y=-4800.0, X=1300.0, Comment='1637 block')]
        self.write_report(used)
        logger = mock.Mock()
        with mock.patch.object(registration.prettyoutput, 'LogErr') as logged_err, \
                mock.patch.object(registration.prettyoutput, 'Log') as logged:
            self.assertTrue(registration._RestoreManualOffsets(self.offsets_path, self.report_path,
                                                               _FakeTransformNode({'ManualOffsetsCount': '1'}), logger))
        self.assertEqual(used, LoadMosaicOffsets(self.offsets_path))
        self.assertIn('restored 1 offsets', str(logged.call_args))
        # A successful restore is reported at info, not as an error or warning.
        logged_err.assert_not_called()
        logger.info.assert_called_once()
        logger.warning.assert_not_called()
        logger.error.assert_not_called()

    def test_offsets_that_cannot_be_restored_block_the_rebuild(self):
        with mock.patch.object(registration.prettyoutput, 'LogErr'):
            self.assertFalse(registration._RestoreManualOffsets(
                self.offsets_path, self.report_path, _FakeTransformNode({'ManualOffsetsCount': '3'}), None))
        self.assertFalse(os.path.exists(self.offsets_path))

    def test_a_mosaic_built_without_offsets_proceeds(self):
        for node in (None, _FakeTransformNode(), _FakeTransformNode({'ManualOffsetsCount': '0'})):
            with self.subTest(node=node):
                self.assertTrue(registration._RestoreManualOffsets(self.offsets_path, self.report_path, node, None))

    def test_no_overlap_rows_are_restored_from_the_report(self):
        # A pair answered "no overlap" (pair_rounds.py) is a row too: losing it would rebuild the mosaic
        # with the false match it removed.
        used = [TileOffset(A=12, B=13, Y=40.0, X=3010.0, Comment='q000700'),
                TileOffset.CreateNoOverlap(13, 30, Comment='no overlap q000701')]
        self.write_report(used)
        with mock.patch.object(registration.prettyoutput, 'LogErr'):
            self.assertTrue(registration._RestoreManualOffsets(self.offsets_path, self.report_path,
                                                               _FakeTransformNode({'ManualOffsetsCount': '2'}), None))
        loaded = LoadMosaicOffsets(self.offsets_path)
        self.assertEqual(used, loaded)
        self.assertTrue(loaded[1].IsNoOverlap)

    def test_a_report_with_no_offsets_restores_nothing(self):
        self.write_report([])
        self.assertTrue(registration._RestoreManualOffsets(self.offsets_path, self.report_path, None, None))
        self.assertFalse(os.path.exists(self.offsets_path))


class TestLoadManualOffsetsIfPresent(_TempDir):
    """The offsets file is checked by opening it: one renamed away after an exists() check is "missing", not a
    crash (Dominic 2616563, 2026-12-11), so Translate takes the restore path again."""

    def test_a_missing_file_is_none(self):
        self.assertIsNone(registration._LoadManualOffsetsIfPresent(self.offsets_path))

    def test_a_present_file_is_loaded(self):
        used = [TileOffset(A=13, B=258, Y=-85.0, X=3490.0, Comment='q001416')]
        nornir_imageregistration.settings.SaveMosaicOffsets(used, self.offsets_path)
        self.assertEqual(used, registration._LoadManualOffsetsIfPresent(self.offsets_path))

    def test_a_header_only_file_is_no_offsets(self):
        nornir_imageregistration.settings.SaveMosaicOffsets(None, self.offsets_path)
        self.assertEqual([], registration._LoadManualOffsetsIfPresent(self.offsets_path))


class TestSaveTranslateReport(_TempDir):

    def test_a_join_needing_review_marks_the_transform_and_logs_why(self):
        report = TranslateReport(review_reasons=['Join between group 0 (553 tiles) and group 1 (300 tiles) ...'])
        node = _FakeTransformNode()
        parent = _FakeParentNode()
        with mock.patch.object(registration.prettyoutput, 'Log') as logged:
            registration._SaveTranslateReport(report, self.report_path, os.path.basename(self.report_path),
                                              parent, node, None, graph_path='Translated_Prune_Graph.tsv')
        self.assertEqual('1', node.attrib['NeedsReview'])
        self.assertIn('group 1 (300 tiles)', str(logged.call_args))
        with open(self.report_path) as f:
            self.assertTrue(json.load(f)['needs_review'])
        self.assertEqual(['Translate Report', 'Translate Graph'], [c.attrib['Name'] for c in parent.children])
        self.assertTrue(os.path.exists(os.path.join(self.tmpdir, 'Translated_Prune_Graph.tsv')))

    def test_a_clean_report_clears_an_old_review_mark(self):
        node = _FakeTransformNode({'NeedsReview': '1'})
        registration._SaveTranslateReport(TranslateReport(), self.report_path, os.path.basename(self.report_path),
                                          _FakeParentNode(), node, None, graph_path='Translated_Prune_Graph.tsv')
        self.assertNotIn('NeedsReview', node.attrib)


class TestSaveTranslateReportWarpImage(_TempDir):
    """A report with warped pairs writes the overlay beside it; a later report without removes it."""

    def test_the_overlay_is_written_registered_and_removed(self):
        rng = np.random.default_rng(2)
        tiles = {}
        for tile_id in (13, 258):
            path = os.path.join(self.tmpdir, f'{tile_id:03d}.png')
            Image.fromarray(rng.integers(0, 255, (256, 256), dtype=np.uint8)).save(path)
            tiles[tile_id] = mock.Mock(ImagePath=path, image_to_source_space_scale=4.0)
        warped = WarpedPair(A=13, B=258, long_axis='y', centre_dy=-85.0, centre_dx=870.0, first_dy=-150.0,
                            first_dx=880.0, last_dy=-20.0, last_dx=860.0, whole_dy=-157.0, whole_dx=875.0,
                            end_shift_px=131.5, warp_px=60.0, centre_peak_ratio=2.0, first_peak_ratio=1.8, last_peak_ratio=1.7,
                            centre_ncc=0.3, first_ncc=0.2, last_ncc=0.2)
        warp_path = 'Translated_Prune_Warp.png'
        warp_full_path = os.path.join(self.tmpdir, warp_path)
        report = TranslateReport()
        report.set_warped_pairs([warped])
        node = _FakeTransformNode()
        parent = _FakeParentNode()
        with mock.patch.object(registration.prettyoutput, 'Log') as logged:
            registration._SaveTranslateReport(report, self.report_path, os.path.basename(self.report_path), parent,
                                              node, None, graph_path='Translated_Prune_Graph.tsv',
                                              warp_path=warp_path, tileset=tiles)
        self.assertTrue(os.path.exists(warp_full_path))
        self.assertIn('Translate Warp', [c.attrib['Name'] for c in parent.children])
        self.assertNotIn('NeedsReview', node.attrib)  # a capture warning, not a misplacement
        self.assertIn('tissue warping', str(logged.call_args_list))
        with open(self.report_path) as f:
            data = json.load(f)
        self.assertEqual(warp_path, data['warp_image'])
        self.assertEqual([13, 258], [data['warped_pairs'][0]['A'], data['warped_pairs'][0]['B']])

        registration._SaveTranslateReport(TranslateReport(), self.report_path, os.path.basename(self.report_path),
                                          parent, node, None, graph_path='Translated_Prune_Graph.tsv',
                                          warp_path=warp_path, tileset=tiles)
        self.assertFalse(os.path.exists(warp_full_path))
        self.assertNotIn('Translate Warp', [c.attrib['Name'] for c in parent.children])
        with open(self.report_path) as f:
            self.assertIsNone(json.load(f)['warp_image'])


class TestOffsetsChecksumDecidesTheRebuild(unittest.TestCase):
    """TranslateTransform compares the recorded content checksum, not file timestamps."""

    def test_the_comparison_uses_the_recorded_content_checksum(self):
        import inspect
        source = inspect.getsource(registration.TranslateTransform)
        self.assertIn("attrib.get('ManualOffsetsChecksum')", source)
        self.assertIn("attrib['ManualOffsetsChecksum'] = manual_offsets_checksum", source)
        self.assertIn('report=translate_report', source)

    def test_restored_offsets_match_the_recorded_checksum(self):
        used = [TileOffset(A=17, B=445, Y=4800.0, X=-1300.0, Comment='1637 block')]
        recorded = nornir_imageregistration.settings.MosaicOffsetsChecksum(used)
        tmpdir = tempfile.mkdtemp(prefix='test_manual_offsets_')
        self.addCleanup(shutil.rmtree, tmpdir, ignore_errors=True)
        path = os.path.join(tmpdir, 'offsets.csv')
        nornir_imageregistration.settings.SaveMosaicOffsets(used, path)
        self.assertEqual(recorded, nornir_imageregistration.settings.MosaicOffsetsChecksum(LoadMosaicOffsets(path)))

    def test_a_new_no_overlap_row_changes_the_checksum_so_translate_reruns(self):
        tmpdir = tempfile.mkdtemp(prefix='test_manual_offsets_')
        self.addCleanup(shutil.rmtree, tmpdir, ignore_errors=True)
        path = os.path.join(tmpdir, 'Translated_Prune_ManualOffsets.csv')
        placed = TileOffset(A=12, B=13, Y=40.0, X=3010.0, Comment='q000700')
        nornir_imageregistration.settings.SaveMosaicOffsets([placed], path)
        recorded = nornir_imageregistration.settings.MosaicOffsetsChecksum(LoadMosaicOffsets(path))
        with open(path, 'a') as f:
            f.write('  13   30      nan      nan no overlap q000701' + os.linesep)
        now = nornir_imageregistration.settings.MosaicOffsetsChecksum(LoadMosaicOffsets(path))
        self.assertNotEqual(recorded, now)


if __name__ == '__main__':
    unittest.main()
