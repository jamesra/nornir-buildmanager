"""Unit tests for TransformRefineOrchestrator."""

from __future__ import annotations

import os
import tempfile
import unittest
from types import SimpleNamespace

from nornir_imageregistration.files import stosfile

from nornir_buildmanager.operations.transform_refine_orchestrator import (
    TransformRefineOrchestrator,
)

_STOS_TEXT = "control.png\nmapped.png\n0\n0\n1 1 1 1\n1 1 1 1\nRigid2DTransform_double_2_2 vp 3 0 0 0 fp 3 0 0 0\n"


class TestTransformRefineOrchestrator(unittest.TestCase):
    """Checksum / stale-output skip decisions."""

    def test_skip_when_checksum_matches(self) -> None:
        """Matching InputTransformChecksum skips refine."""
        with tempfile.TemporaryDirectory() as tmp:
            input_path = os.path.join(tmp, 'in.mosaic')
            output_path = os.path.join(tmp, 'out.mosaic')
            with open(input_path, 'w', encoding='utf-8') as handle:
                handle.write('in')
            with open(output_path, 'w', encoding='utf-8') as handle:
                handle.write('out')
            os.utime(input_path, (1, 1))
            os.utime(output_path, (2, 2))
            input_node = SimpleNamespace(Checksum='abc', FullPath=input_path)
            output_node = SimpleNamespace(
                Locked=False,
                FullPath=output_path,
                InputTransformChecksum='abc',
                attrib={'InputTransformChecksum': 'abc'},
            )
            decision = TransformRefineOrchestrator().should_skip_refine(
                input_node, output_node, input_checksum='abc')
            self.assertTrue(decision.skip)

    def test_no_skip_when_input_newer(self) -> None:
        """Newer input transform file forces rebuild."""
        with tempfile.TemporaryDirectory() as tmp:
            input_path = os.path.join(tmp, 'in.mosaic')
            output_path = os.path.join(tmp, 'out.mosaic')
            with open(input_path, 'w', encoding='utf-8') as handle:
                handle.write('in')
            with open(output_path, 'w', encoding='utf-8') as handle:
                handle.write('out')
            os.utime(output_path, (1, 1))
            os.utime(input_path, (100, 100))
            input_node = SimpleNamespace(Checksum='abc', FullPath=input_path)
            output_node = SimpleNamespace(
                Locked=False,
                FullPath=output_path,
                InputTransformChecksum='abc',
                attrib={'InputTransformChecksum': 'abc'},
            )
            decision = TransformRefineOrchestrator().should_skip_refine(
                input_node, output_node, input_checksum='abc')
            self.assertFalse(decision.skip)
            self.assertIn('newer', decision.reason)

    def test_skip_when_newer_input_has_recorded_content(self) -> None:
        """An input rebuilt with identical content (newer mtime, same checksum) keeps the refine output."""
        with tempfile.TemporaryDirectory() as tmp:
            input_path = os.path.join(tmp, 'in.stos')
            output_path = os.path.join(tmp, 'out.stos')
            with open(input_path, 'w', encoding='utf-8') as handle:
                handle.write(_STOS_TEXT)
            with open(output_path, 'w', encoding='utf-8') as handle:
                handle.write('out')
            os.utime(output_path, (1, 1))
            os.utime(input_path, (100, 100))
            checksum = stosfile.StosFile.LoadChecksum(input_path)
            input_node = SimpleNamespace(Checksum=checksum, FullPath=input_path)
            output_node = SimpleNamespace(
                Locked=False,
                FullPath=output_path,
                InputTransformChecksum=checksum,
                attrib={'InputTransformChecksum': checksum},
            )
            decision = TransformRefineOrchestrator().should_skip_refine(
                input_node, output_node, input_checksum=checksum)
            self.assertTrue(decision.skip, decision.reason)

    def test_skip_when_input_newer_within_smb_skew(self) -> None:
        """A matching checksum with an input mtime only slightly ahead is SMB skew, not an edit."""
        with tempfile.TemporaryDirectory() as tmp:
            input_path = os.path.join(tmp, 'in.mosaic')
            output_path = os.path.join(tmp, 'out.mosaic')
            with open(input_path, 'w', encoding='utf-8') as handle:
                handle.write('in')
            with open(output_path, 'w', encoding='utf-8') as handle:
                handle.write('out')
            os.utime(output_path, (1000, 1000))
            os.utime(input_path, (1001, 1001))
            input_node = SimpleNamespace(Checksum='abc', FullPath=input_path)
            output_node = SimpleNamespace(
                Locked=False,
                FullPath=output_path,
                InputTransformChecksum='abc',
                attrib={'InputTransformChecksum': 'abc'},
            )
            decision = TransformRefineOrchestrator().should_skip_refine(
                input_node, output_node, input_checksum='abc')
            self.assertTrue(decision.skip)

    def test_skip_with_input_checksum_when_source_file_missing(self) -> None:
        """Provided input_checksum avoids loading a missing source transform path."""
        with tempfile.TemporaryDirectory() as tmp:
            output_path = os.path.join(tmp, 'out.mosaic')
            missing_input_path = os.path.join(tmp, 'missing.mosaic')
            with open(output_path, 'w', encoding='utf-8') as handle:
                handle.write('out')
            input_node = SimpleNamespace(
                Name='InputTransform',
                Type='Leveled',
                CropBox=None,
                FullPath=missing_input_path,
            )
            output_node = SimpleNamespace(
                Locked=False,
                FullPath=output_path,
                InputTransform='InputTransform',
                InputTransformType='Leveled',
                InputTransformChecksum='abc',
                InputTransformCropBox=None,
                attrib={'InputTransformChecksum': 'abc'},
            )
            decision = TransformRefineOrchestrator().should_skip_refine(
                input_node, output_node, input_checksum='abc')
            self.assertTrue(decision.skip)


if __name__ == '__main__':
    unittest.main()
