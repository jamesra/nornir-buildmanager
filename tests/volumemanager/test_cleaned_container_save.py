"""A linked container that was cleaned and then added back saves without a false re-read error.

Tutorial volume copy, nornir:prod 1.7.32 (2026-12-06): a Tileset rebuild after a mosaic change cleans the loaded
Tileset (removing its folder and VolumeData.xml), adds the same node back and saves it. The save's check for links
another process wrote re-read the deleted VolumeData.xml and logged "Could not re-read VolumeData.xml under
.../Quantized/Tileset ... No such file" at ERROR.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from unittest import mock

from nornir_buildmanager.volumemanager import (
    BlockNode,
    SectionNode,
    VolumeManager,
    container_storage,
)
from nornir_buildmanager.volumemanager.blocknode import BlockNode as BlockNodeType
from nornir_buildmanager.volumemanager.volumenode import VolumeNode


def _load(path: str, create: bool = False) -> VolumeNode:
    volume = VolumeManager.Load(path, Create=create)
    assert isinstance(volume, VolumeNode)
    return volume


def _block(volume: VolumeNode) -> BlockNodeType:
    block = volume.GetBlock('TEM')
    assert block is not None
    return block


class TestCleanedContainerSave(unittest.TestCase):
    """Saving a cleaned-then-re-added linked container does not try to merge links from its deleted file."""

    _temp_dir: str

    def setUp(self) -> None:
        self._temp_dir = tempfile.mkdtemp(prefix='nornir-cleaned-container-')
        self.addCleanup(lambda: shutil.rmtree(self._temp_dir, ignore_errors=True))
        volume = _load(self._temp_dir, create=True)
        _, block = volume.UpdateOrAddChild(BlockNode.Create('TEM'))
        assert isinstance(block, BlockNodeType)
        block.UpdateOrAddChildByAttrib(SectionNode.Create(1, '1', '1'), 'Number')
        VolumeManager.Save(volume)

    def _section_xml(self) -> str:
        return os.path.join(self._temp_dir, 'TEM', '1', 'VolumeData.xml')

    def test_cleaned_and_re_added_container_saves_without_error(self) -> None:
        volume = _load(self._temp_dir)
        block = _block(volume)
        section = block.GetSection(1)
        assert section is not None
        self.assertTrue(os.path.exists(self._section_xml()))

        section.Clean("test: rebuild")
        self.assertFalse(os.path.exists(self._section_xml()))
        _, section = block.UpdateOrAddChildByAttrib(section, 'Number')
        section.Rebuilt = '1'

        with mock.patch.object(container_storage.prettyoutput, 'LogErr') as logged_err:
            VolumeManager.Save(volume)

        reread_errors = [c for c in logged_err.call_args_list if 'Could not re-read' in str(c)]
        self.assertEqual(reread_errors, [])
        self.assertTrue(os.path.exists(self._section_xml()))

    def test_a_missing_file_of_a_container_not_cleaned_is_still_an_error(self) -> None:
        """A VolumeData.xml removed behind the pipeline's back is still reported."""
        volume = _load(self._temp_dir)
        section = _block(volume).GetSection(1)
        assert section is not None
        os.remove(self._section_xml())
        section.Changed = '1'

        with mock.patch.object(container_storage.prettyoutput, 'LogErr') as logged_err:
            VolumeManager.Save(volume)

        self.assertTrue(any('Could not re-read' in str(c) for c in logged_err.call_args_list))


if __name__ == '__main__':
    unittest.main()
