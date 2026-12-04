"""Two runs that load one volume and each add a linked child must not lose each other's link on save.

RC2-v2 on build2 (2026-12-03): two ImportIDoc lanes each loaded <vol>/TEM/VolumeData.xml, added their own
Section_Link and saved the whole file, so the later save dropped the other's new sections (72, 635, 640, 695).
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from unittest import mock
from xml.etree import ElementTree

from nornir_buildmanager.volumemanager import BlockNode, SectionNode, VolumeManager
from nornir_buildmanager.volumemanager.blocknode import BlockNode as BlockNodeType
from nornir_buildmanager.volumemanager.container_storage import XmlContainerStorage
from nornir_buildmanager.volumemanager.volumenode import VolumeNode


def _add_section(block: BlockNodeType, number: int) -> None:
    section = SectionNode.Create(number, str(number), str(number))
    block.UpdateOrAddChildByAttrib(section, 'Number')


def _block(volume: VolumeNode) -> BlockNodeType:
    block = volume.GetBlock('TEM')
    assert block is not None
    return block


def _load(path: str, create: bool = False) -> VolumeNode:
    volume = VolumeManager.Load(path, Create=create)
    assert isinstance(volume, VolumeNode)
    return volume


class TestConcurrentLinkSave(unittest.TestCase):
    """Section_Links added by two loaded copies of one volume both survive, whichever saves last."""

    _temp_dir: str

    def setUp(self) -> None:
        self._temp_dir = tempfile.mkdtemp(prefix='nornir-concurrent-links-')
        self.addCleanup(lambda: shutil.rmtree(self._temp_dir, ignore_errors=True))
        volume = _load(self._temp_dir, create=True)
        _, block = volume.UpdateOrAddChild(BlockNode.Create('TEM'))
        assert isinstance(block, BlockNodeType)
        _add_section(block, 1)
        VolumeManager.Save(volume)

    def _block_xml(self) -> str:
        return os.path.join(self._temp_dir, 'TEM', 'VolumeData.xml')

    def _section_links(self) -> set[str]:
        root = ElementTree.parse(self._block_xml()).getroot()
        return {link.attrib['Path'] for link in root.findall('Section_Link')}

    def _two_runs_add(self, first: int, second: int) -> tuple[VolumeNode, VolumeNode]:
        run_a = _load(self._temp_dir)
        run_b = _load(self._temp_dir)
        _add_section(_block(run_a), first)
        _add_section(_block(run_b), second)
        return run_a, run_b

    def test_both_links_survive_a_then_b(self) -> None:
        run_a, run_b = self._two_runs_add(2, 3)
        VolumeManager.Save(run_a)
        VolumeManager.Save(run_b)
        self.assertEqual(self._section_links(), {'1', '2', '3'})

    def test_both_links_survive_b_then_a(self) -> None:
        run_a, run_b = self._two_runs_add(2, 3)
        VolumeManager.Save(run_b)
        VolumeManager.Save(run_a)
        self.assertEqual(self._section_links(), {'1', '2', '3'})

    def test_merged_link_stays_on_later_saves(self) -> None:
        """The merged link joins the run's tree, so its next save, which sees no outside change, keeps it."""
        run_a, run_b = self._two_runs_add(2, 3)
        VolumeManager.Save(run_a)
        VolumeManager.Save(run_b)
        _add_section(_block(run_b), 4)
        VolumeManager.Save(run_b)
        self.assertEqual(self._section_links(), {'1', '2', '3', '4'})

    def test_removed_link_stays_removed(self) -> None:
        run_a = _load(self._temp_dir)
        run_b = _load(self._temp_dir)
        block_a = _block(run_a)
        block_a.remove(block_a.GetSection(1))
        _add_section(_block(run_b), 3)
        VolumeManager.Save(run_b)
        VolumeManager.Save(run_a)
        self.assertEqual(self._section_links(), {'3'})

    def test_unchanged_file_is_not_reread(self) -> None:
        """With no other writer the save only checks the signature; it never parses the file again."""
        run_a = _load(self._temp_dir)
        real = XmlContainerStorage.read_links_if_changed
        results: list[object] = []

        def recording(storage: XmlContainerStorage, container_dir: str, known: tuple[int, int, int]):
            result = real(storage, container_dir, known)
            results.append(result[1])
            return result

        with mock.patch.object(XmlContainerStorage, 'read_links_if_changed', autospec=True, side_effect=recording):
            _add_section(_block(run_a), 2)
            VolumeManager.Save(run_a)
            _add_section(_block(run_a), 3)
            VolumeManager.Save(run_a)
        self.assertTrue(results)
        self.assertTrue(all(links is None for links in results), results)
        self.assertEqual(self._section_links(), {'1', '2', '3'})

    def test_no_temp_files_left(self) -> None:
        run_a, run_b = self._two_runs_add(2, 3)
        VolumeManager.Save(run_a)
        VolumeManager.Save(run_b)
        for dirpath, _, files in os.walk(self._temp_dir):
            self.assertFalse([f for f in files if f.endswith('.tmp')], dirpath)

    def test_backup_keeps_previous_file(self) -> None:
        with open(self._block_xml(), 'rb') as handle:
            before = handle.read()
        run_a = _load(self._temp_dir)
        _add_section(_block(run_a), 2)
        VolumeManager.Save(run_a)
        with open(self._block_xml() + '.backup.xml', 'rb') as handle:
            self.assertEqual(handle.read(), before)


class TestStorageSignature(unittest.TestCase):
    """XmlContainerStorage reports the signature of what it wrote and notices another writer's file."""

    def test_saved_signature_matches_file_and_changes_on_rewrite(self) -> None:
        temp_dir = tempfile.mkdtemp(prefix='nornir-signature-')
        self.addCleanup(lambda: shutil.rmtree(temp_dir, ignore_errors=True))
        storage = XmlContainerStorage()
        first = storage.save_container(temp_dir, ElementTree.Element('Volume', attrib={'Name': 'a'}))
        assert first is not None
        self.assertEqual(storage.read_links_if_changed(temp_dir, first), (first, None))

        # Same size, so only the inode (and maybe mtime) tells the files apart.
        other = XmlContainerStorage().save_container(temp_dir, ElementTree.Element('Volume', attrib={'Name': 'b'}))
        assert other is not None
        self.assertNotEqual(other, first)
        signature, links = storage.read_links_if_changed(temp_dir, first)
        self.assertEqual(signature, other)
        self.assertEqual(links, [])


if __name__ == '__main__':
    unittest.main()
