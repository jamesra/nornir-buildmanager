from __future__ import annotations

import concurrent.futures
import logging
import os
import sys
from typing import ClassVar
from xml.etree import ElementTree as ElementTree
from xml.parsers import expat

from nornir_buildmanager.exceptions import UnreadableLinkedMetadataError
from nornir_buildmanager.metadata import shadow_write
from nornir_buildmanager.volumemanager import fs_checks
from nornir_buildmanager.volumemanager.container_storage import (
    VOLUME_DATA_FILENAME,
    XML_CONTAINER_STORAGE,
    ContainerSignature,
    ContainerStorage,
    take_loaded_signature,
)
from nornir_buildmanager.volumemanager.exceptions import DuplicateElementError, MissingElementError
from nornir_buildmanager.volumemanager.validation import ValidateAttributesAreStrings
from nornir_buildmanager.volumemanager.elementwrapping import WrapElement, SetElementParent
from nornir_buildmanager.volumemanager.xelementwrapper import XElementWrapper
from nornir_buildmanager.volumemanager.xresourceelementwrapper import XResourceElementWrapper
from nornir_shared import prettyoutput as prettyoutput
from nornir_shared.files import ensure_directory
import nornir_pools


_JUNK_AFTER_ROOT_CODE: int = expat.errors.codes[expat.errors.XML_ERROR_JUNK_AFTER_DOC_ELEMENT]


def _log_removed_link(path: str, e: IOError) -> None:
    """A link whose folder is gone is dropped and the pipeline rebuilds it, so that case is a warning."""
    if isinstance(e, FileNotFoundError):
        logging.getLogger(__name__).warning("Removing link to %s: the folder no longer exists (%s)", path, e)
    else:
        prettyoutput.LogErr(f"Removing link node after IOError loading linked XML file: {path}\n{e}")


def _folder_holds_anything(path: str) -> bool:
    """True when *path* is a folder with at least one entry (hidden ones such as .desktop_ini aside).

    A linked container whose folder is gone or empty has nothing to lose, and an import writes the parent's link
    before the new child's VolumeData.xml, so such a link is dropped and rebuilt as before. A folder that cannot be
    read, after transient share errors are retried, counts as holding something: its link is kept, not dropped.
    """
    try:
        return fs_checks.folder_has_entry(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as e:
        logging.getLogger(__name__).warning("Keeping the link to %s: its folder could not be read (%s)", path, e)
        return True


def _unreadable_link_message(container_path: str, volume_dir: str, e: BaseException) -> str:
    """Name the unreadable VolumeData.xml under *container_path*, say its link is kept, and give its repair."""
    xml = os.path.join(container_path, VOLUME_DATA_FILENAME)
    if isinstance(e, ElementTree.ParseError) and e.code == _JUNK_AFTER_ROOT_CODE:
        repair = f"run 'nornir-build RepairXML {volume_dir}'"
    elif isinstance(e, ElementTree.ParseError):
        repair = f"restore it from {VOLUME_DATA_FILENAME}.backup.xml in the same folder, or fix it by hand"
    elif isinstance(e, FileNotFoundError):
        repair = f"restore it, e.g. from {VOLUME_DATA_FILENAME}.backup.xml in the same folder"
    else:
        repair = "check the share and its permissions"
    return (f"Cannot read {xml} ({e}). Its link is kept and the container is skipped; anything that needs it "
            f"stops until it is repaired: {repair}.")


def _link_key(child: ElementTree.Element) -> tuple[str, str] | None:
    """``(link tag, Path)`` a child is written as in its parent's VolumeData.xml, or None when it is not a link."""
    if child.tag.endswith('_Link'):
        return child.tag, child.attrib.get('Path', '')
    if isinstance(child, XContainerElementWrapper) and child.SaveAsLinkedElement:
        return f'{child.tag}_Link', child.attrib.get('Path', '')
    return None


def _save_link_element(tag: str, attrib: dict) -> ElementTree.Element:
    """Build a transient link without wrapper bookkeeping when attributes are valid."""
    if all(isinstance(key, str) and isinstance(value, str) for key, value in attrib.items()):
        return ElementTree.Element(tag, attrib=dict(attrib))
    return XElementWrapper(tag, attrib=attrib)


class XContainerElementWrapper(XResourceElementWrapper):
    """XML meta-data for a container whose sub-elements are contained within a directory on the file system.  The directories container will always be the same, such as TilePyramid"""

    storage: ClassVar[ContainerStorage] = XML_CONTAINER_STORAGE

    # Signature of this container's VolumeData.xml when this process last loaded or saved it; None for a container
    # this process has not read or written. A different signature at save time means another process saved it.
    _disk_signature: ContainerSignature | None = None

    # Links this process removed (cleaned, replaced or deleted): merging another process's links never restores them.
    _removed_link_keys: frozenset[tuple[str, str]] = frozenset()

    # Links whose container exists but whose VolumeData.xml could not be read, with the error message. The stub
    # stays a child (so saves keep it), is not loaded again, and a lookup that reaches it raises.
    _unreadable_links: dict[tuple[str, str], str] | None = None

    # The subset of _unreadable_links whose VolumeData.xml was missing (FileNotFoundError), not damaged.
    _missing_xml_links: frozenset[tuple[str, str]] = frozenset()

    def _volume_dir(self) -> str:
        """FullPath of the root of the tree this container is in (the volume, when loaded from one)."""
        root = self
        while root.Parent is not None:
            root = root.Parent
        return root.FullPath

    def _is_unreadable_link(self, link_node: ElementTree.Element) -> bool:
        """True when *link_node* is a stub this container already failed to load and kept."""
        return bool(self._unreadable_links) and _link_key(link_node) in self._unreadable_links  # type: ignore[operator]

    def _handle_link_load_error(self, link_node: ElementTree.Element, container_path: str, e: Exception) -> None:
        """Deal with a linked container whose VolumeData.xml could not be loaded.

        A folder that no longer exists, or is empty, is dropped as before: there is nothing on disk to lose and the
        pipeline rebuilds it. When the file is damaged, or missing from a folder that holds anything, the data may
        not be lost: the link is
        kept (Docs RC, 2026-12-06: dropping it lost a section on the next save of the block), an ERROR names the
        file and its repair, and :meth:`RaiseIfUnreadableLinks` stops lookups that reach it.
        """
        if not isinstance(e, ElementTree.ParseError) and not _folder_holds_anything(container_path):
            self.remove(link_node)
            _log_removed_link(container_path, e)  # type: ignore[arg-type]
            return

        key = _link_key(link_node)
        if key is None:
            return
        message = _unreadable_link_message(container_path, self._volume_dir(), e)
        self._unreadable_links = {**(self._unreadable_links or {}), key: message}
        if isinstance(e, FileNotFoundError):
            self._missing_xml_links = self._missing_xml_links | {key}
        prettyoutput.LogErr(message)

    def ReleaseMissingLink(self, xpath: str) -> str | None:
        """Drop the kept link matching *xpath* when its VolumeData.xml was missing, not damaged.

        Only for a caller that rebuilds the container from its files at once (an import resumed after its files
        were moved but before the XML was written). Returns the dropped link's Path, or None when no kept link
        matches or its file is damaged or unreadable for another reason; that link stays and lookups still raise.
        """
        if not self._missing_xml_links:
            return None
        for link in ElementTree.Element.findall(self, xpath):
            key = _link_key(link)
            if key in self._missing_xml_links:
                self.remove(link)
                self._missing_xml_links = self._missing_xml_links - {key}
                del self._unreadable_links[key]  # type: ignore[union-attr]
                return key[1]  # type: ignore[index]
        return None

    def RaiseIfUnreadableLinks(self, link_nodes: list[ElementTree.Element]) -> None:
        """Raise UnreadableLinkedMetadataError when any of *link_nodes* is a kept, unreadable stub of ours."""
        if not self._unreadable_links:
            return
        for link in link_nodes:
            key = _link_key(link)
            if key in self._unreadable_links and any(child is link for child in self):
                raise UnreadableLinkedMetadataError(self._unreadable_links[key])

    @property
    def SaveAsLinkedElement(self) -> bool:
        """True when this container owns its own VolumeData.xml under FullPath.

        Linked containers (default True) are referenced from the parent as a
        ``*_Link`` stub and persist independently: each owns its dirty flags
        (``AttributesChanged`` / ``ChildrenChanged``). Nested linked dirtiness
        does not bubble to the parent. When False, meta-data remains embedded in
        the parent's XML so parent save consults nested non-linked dirty flags.
        """
        return True

    @property
    def SortKey(self) -> str:
        """The default key used for sorting elements"""

        tag = self.tag
        if tag.endswith("_Link"):
            tag = tag[:-len("_Link")]
            tag += "Node"

            current_module = sys.modules[__name__]
            if hasattr(current_module, tag):
                tagClass = getattr(current_module, tag)
                # nornir_shared.Reflection.get_class(tag)

                if tagClass is not None:
                    if hasattr(tagClass, "ClassSortKey"):
                        return tagClass.ClassSortKey(self)

        return self.tag

    @property
    def Path(self) -> str:
        return self.attrib.get('Path', '')

    @Path.setter
    def Path(self, val: str):

        super(XContainerElementWrapper, self.__class__).Path.fset(self, val)  # type: ignore[attr-defined]

        try:
            ensure_directory(self.FullPath)
        except (OSError, ValueError) as e:
            if not os.path.isdir(self.FullPath):
                raise ValueError(
                    "{0}.Path property was set to an existing file or non-directory file system object {1}".format(
                        self.__class__, self.FullPath)) from e

        return

    def IsValid(self) -> tuple[bool, str]:
        """Invalid when the container's folder is missing or holds no file or folder (hidden entries aside).

        A folder that cannot be read is not invalid: transient share errors are retried (``fs_checks``) and any other
        error, or the last transient one, propagates, so ``CleanIfInvalid`` never deletes a container over a failed
        read.
        """
        ResourcePath = self.FullPath

        if self.Parent is not None:  # Don't check for validity if our node has not been added to the tree yet
            try:
                if not fs_checks.folder_has_entry(ResourcePath, files_and_folders_only=True):
                    return False, f'Directory is empty: {ResourcePath}'
            except FileNotFoundError:
                return False, f'{ResourcePath} does not exist'

        elif not fs_checks.is_directory(ResourcePath):
            return False, 'Directory does not exist'

        return super(XContainerElementWrapper, self).IsValid()

    def RepairMissingLinkElements(self, recurse: bool = True) -> int:
        """
        Searches all subdirectories under the element.  Any VolumeData.xml files
        found are loaded and a link is created for the top level element.  Written
        to repair the case where a VolumeData.xml is deleted and we want to recover
        at least some of the data.

        Returns the number of links added, here and (with *recurse*) below.
        """

        if self.SaveAsLinkedElement is False:
            return 0  # This element is not saved as a linked element

        found = 0
        with os.scandir(self.FullPath) as pathscan:
            for path in filter(lambda p: p.is_dir() and p.name[0] != '.', pathscan):

                # possible_meta_data_path = os.path.join(path, 'VolumeData.XML')

                # prettyoutput.Log("Found potential linked element: {0}".format(item.path))

                dirname = path.path

                # expected_path = path.name

                # Check to be sure that this is a new node
                try:
                    existingChild = self.find(f"*[@Path='{path.name}']")
                except (DuplicateElementError, UnreadableLinkedMetadataError):
                    continue  # Linked already; an unreadable one keeps its link and is reported when loaded

                if existingChild is not None:
                    continue

                # Load the VolumeData.xml, take the root element name and create a link in our element
                try:
                    loadedElement = self._load_wrap_setparent_link_element(dirname)
                    if loadedElement is not None:
                        self.append(loadedElement)
                        # prettyoutput.Log("\tAdded: {0}".format(loadedElement))
                        self.ChildrenChanged = True
                        found += 1
                        prettyoutput.Log(f"Found missing linked container {dirname}")
                except FileNotFoundError:
                    prettyoutput.Log("Could not open {0}".format(dirname))
                    continue

            if recurse:
                for child in self:
                    if hasattr(child, "RepairMissingLinkElements"):
                        found += child.RepairMissingLinkElements(recurse)  # type: ignore[union-attr]

        return found

    @staticmethod
    def _load_wrap_link_element(fullpath: str):
        """Loads an xml file containing a subset of our meta-data referred to by a LINK element.  Wraps the loaded XML in the correct meta-data class"""

        XMLElement = XContainerElementWrapper.storage.load_container(fullpath)
        signature = take_loaded_signature(fullpath)
        (wrapped, NewElement) = WrapElement(XMLElement)
        # SubContainer = XContainerElementWrapper.wrap(XMLElement)
        if isinstance(NewElement, XContainerElementWrapper):
            NewElement._disk_signature = signature

        return wrapped, NewElement

    def _load_wrap_setparent_link_element(self, fullpath: str):
        """Loads an xml file containing a subset of our meta-data referred to by a LINK element.  Wraps the loaded XML in the correct meta-data class"""

        XMLElement = XContainerElementWrapper.storage.load_container(fullpath)
        signature = take_loaded_signature(fullpath)
        (wrapped, NewElement) = WrapElement(XMLElement)
        # SubContainer = XContainerElementWrapper.wrap(XMLElement)
        if isinstance(NewElement, XContainerElementWrapper):
            NewElement._disk_signature = signature

        if wrapped:
            SetElementParent(NewElement, self)

        return NewElement

    def _replace_link(self, link_node, fullpath: str | None = None) -> XElementWrapper | None:
        """Load the linked node.  Remove link node and replace with loaded node.  Checks that the loaded node is valid"""

        if fullpath is None:
            fullpath = self.FullPath

        if self._is_unreadable_link(link_node):
            return None

        SubContainerPath = os.path.join(fullpath, link_node.attrib["Path"])

        try:
            loaded_element = self._load_wrap_setparent_link_element(SubContainerPath)
        except (OSError, ElementTree.ParseError) as e:
            self._handle_link_load_error(link_node, SubContainerPath, e)
            return None
        except Exception as e:
            # logger = logging.getLogger(__name__ + '.' + '_load_link_element')
            prettyoutput.LogErr("Unexpected error loading linked XML file: {0}\n{1}".format(fullpath, str(e)))
            raise e

        try:
            self._ReplaceChildElementInPlace(old=link_node, new=loaded_element)
        except MissingElementError as e:
            # A nested call replaced this link first: validating a sibling regenerates levels, which reads
            # TilePyramid.Levels again. The multi-link path below already tolerates this (RC2_4Square_Aligned, 2026-12-07).
            prettyoutput.Log(f"Link already replaced by a nested load: {e}")
            return None

        # Check to ensure the newly loaded element is valid
        if loaded_element.NeedsValidation:
            cleaned, reason = loaded_element.CleanIfInvalid()
            if cleaned:
                return None

        return loaded_element

    def _replace_links(self, link_nodes: list[ElementTree.Element], fullpath: str | None = None):
        """Load the linked nodes.  Remove link node and replace with loaded node.  Checks that the loaded node is valid"""

        # Stubs already found unreadable stay as they are and are not read again.
        link_nodes = [link for link in link_nodes if not self._is_unreadable_link(link)]

        # Ensure we are actually working on a list
        if len(link_nodes) == 0:
            return []
        elif len(link_nodes) == 1:
            return [self._replace_link(link_nodes[0], fullpath=fullpath)]

        if fullpath is None:
            fullpath = self.FullPath

        SubContainerPaths = [os.path.join(fullpath, link_node.attrib["Path"]) for link_node in link_nodes]

        loaded_elements = []

        # Use a different threadpool so that if callars are already on a thread we don't create deadlocks where they are waiting for load tasks to be returned from the Queue
        with nornir_pools.InstrumentedThreadPoolExecutor('metadata-links') as pool:
            # pool = nornir_pools.GetThreadPool('ReplaceLinks')

            tasks = []
            for i, sub_container_path in enumerate(SubContainerPaths):
                t = pool.submit(XContainerElementWrapper._load_wrap_link_element, sub_container_path)
                t.link_node = link_nodes[i]  # type: ignore[attr-defined]
                # Carry the path so the error handlers below can name the file that
                # actually failed. Looping over `fullpath` rebound the parameter, so
                # every message reported the last path in the list instead.
                t.fullpath = sub_container_path  # type: ignore[attr-defined]
                tasks.append(t)

            clean_tasks = []

            for task in concurrent.futures.as_completed(tasks):
                task_fullpath = task.fullpath  # type: ignore[attr-defined]
                try:
                    link_node = task.link_node  # type: ignore[attr-defined]
                    (wrapped, wrapped_loaded_element) = task.result()
                except (OSError, ElementTree.ParseError) as e:
                    self._handle_link_load_error(link_node, task_fullpath, e)
                    continue
                except Exception as e:
                    # logger = logging.getLogger(__name__ + '.' + '_load_link_element')
                    prettyoutput.LogErr(
                        "Unexpected error loading linked XML file: {0}\n{1}".format(task_fullpath, str(e)))
                    # Match the single-link path: unexpected errors must not leave an
                    # unresolved *_Link stub while the caller believes loading succeeded (#137).
                    raise

                # (wrapped, wrapped_loaded_element) = VolumeManager.WrapElement(loaded_element)
                # SubContainer = XContainerElementWrapper.wrap(XMLElement)

                try:
                    if wrapped:
                        SetElementParent(wrapped_loaded_element, self)

                    self._ReplaceChildElementInPlace(old=link_node, new=wrapped_loaded_element)
                except MissingElementError as e:
                    # TODO: Check if the replaced element we expect exists in the tree
                    prettyoutput.LogErr(f"Missing element when replacing link: {e}, it may have already been replaced")
                    continue

                # Check to ensure the newly loaded element is valid
                if wrapped_loaded_element.NeedsValidation:
                    t = pool.submit(wrapped_loaded_element.IsValid)
                    # Bind the element to its own task. The validity loop below used to
                    # read `wrapped_loaded_element` directly, which by then held whatever
                    # this loop last assigned, so it appended that one element once per
                    # task and would have cleaned it in place of the invalid one.
                    t.element = wrapped_loaded_element  # type: ignore[attr-defined]
                    clean_tasks.append(t)
                else:
                    # Elements that need no validation are loaded and staying, so they
                    # belong in the result. Only the validity loop used to append, which
                    # dropped these from the returned list entirely.
                    loaded_elements.append(wrapped_loaded_element)

            for clean_task in concurrent.futures.as_completed(clean_tasks):
                element = clean_task.element  # type: ignore[attr-defined]
                # IsValid returns (bool, reason). Testing the tuple itself was always
                # truthy, so the clean branch never ran and invalid linked containers
                # survived on this path -- while the single-link path through
                # _replace_link has always cleaned them.
                # CleanIfInvalid below recomputes the reason and logs it, so it is not
                # needed here; subclasses override CleanIfInvalid, so call that rather
                # than Clean directly.
                is_valid, _ = clean_task.result()

                if is_valid:
                    loaded_elements.append(element)
                else:
                    cleaned, _ = element.CleanIfInvalid()
                    if not cleaned:
                        # Not removed after all, e.g. no-delete mode, so the caller
                        # should still see it.
                        loaded_elements.append(element)

        return loaded_elements

    def __init__(self, tag, attrib=None, **extra):

        if attrib is None:
            attrib = {}

        super(XContainerElementWrapper, self).__init__(tag=tag, attrib=attrib, **extra)

        # if Path is None:
        assert ('Path' in self.attrib)

        # else:
        # self.attrib['Path'] = Path

    def remove(self, Child):
        """Remove *Child*; a removed link is remembered so a merge before saving does not bring it back."""
        key = _link_key(Child)
        super().remove(Child)
        if key is not None:
            self._removed_link_keys = self._removed_link_keys | {key}

    def Clean(self, reason: str | None = None):
        """Remove this container's directory and node; forget the VolumeData.xml signature once it is gone.

        A stage that rebuilds a container (e.g. a Tileset after its mosaic changed) cleans it and adds the same
        node back. Without a file there is nothing another process could have saved, so the next save must not
        re-read the deleted VolumeData.xml to merge links (a false "Could not re-read" error).
        """
        result = super().Clean(reason=reason)
        if not os.path.exists(os.path.join(self.FullPath, VOLUME_DATA_FILENAME)):
            self._disk_signature = None
        return result

    def _merge_links_saved_elsewhere(self, children: list[ElementTree.Element]) -> bool:
        """Add the ``*_Link`` children another process saved to this container's VolumeData.xml since we read it.

        Two runs on one volume (e.g. ImportIDoc lanes) each load a block, add their own sections and save the
        whole file, so the later save dropped the other's new Section_Links (RC2-v2, 2026-12-03). When the file's
        signature differs from the one this process last loaded or wrote, its link children that are neither in
        memory nor removed by this process are added to this container. Only links are merged; other children
        and attributes stay last-writer-wins. Returns True when a link was added.
        """
        known = self._disk_signature
        if known is None:
            return False

        signature, disk_links = XContainerElementWrapper.storage.read_links_if_changed(self.FullPath, known)
        if disk_links is None:
            return False

        present = {key for key in map(_link_key, children) if key is not None}
        added = False
        for link in disk_links:
            key = (link.tag, link.attrib.get('Path', ''))
            if key in present or key in self._removed_link_keys:
                continue
            # A raw stub, as links are held before they are loaded; Element.append skips the Parent bookkeeping.
            ElementTree.Element.append(self, ElementTree.Element(link.tag, attrib=dict(link.attrib)))
            present.add(key)
            added = True
            self.logger.info(
                f"Keeping {link.tag}[@Path='{key[1]}'] that another process saved under {self.FullPath}")

        if added:
            self.ChildrenChanged = True
        self._disk_signature = signature
        return added

    @staticmethod
    def RaiseOnDuplicateLink(child: XElementWrapper, SaveElement: ElementTree.Element):
        link_tag = f'{child.tag}_Link'
        path = child.attrib.get('Path', '')
        find_str = f"{link_tag}[@Path='{path}']"
        existingNode = SaveElement.find(find_str)
        if existingNode is not None:
            raise DuplicateElementError(child,
                                        f"Found duplicate element when saving {ElementTree.tostring(SaveElement, encoding='utf-8')}\nDuplicate: {ElementTree.tostring(existingNode, encoding='utf-8')}")

    @staticmethod
    def _link_path_xpath(link_tag: str, path: str) -> str:
        return f"{link_tag}[@Path='{path}']"

    def _cleanup_duplicate_linked_container(
            self,
            child: XContainerElementWrapper,
            SaveElement: ElementTree.Element) -> bool:
        """Drop same-Path duplicates from the in-memory tree when a link collides.

        Prefers a loaded container over a bare ``*_Link`` stub. Otherwise keeps
        the link already present in *SaveElement* and removes *child*.

        :return: True if the caller should append a link for *child*.
        """
        path = child.attrib.get('Path', '')
        link_tag = f'{child.tag}_Link'

        stubs = [
            sibling for sibling in list(self)
            if sibling is not child
            and sibling.tag == link_tag
            and sibling.attrib.get('Path', '') == path
        ]

        if stubs:
            for stub in stubs:
                self.logger.warning(
                    f"Removing duplicate link stub {stub.tag}[@Path='{path}'] under {self.FullPath}; "
                    f"keeping loaded {child.tag}")
                # Stubs are appended to SaveElement by reference; drop them there too.
                if stub in list(SaveElement):
                    SaveElement.remove(stub)
                if stub in self:
                    self.remove(stub)
            if SaveElement.find(self._link_path_xpath(link_tag, path)) is not None:
                # Another full container already contributed a link; drop this child.
                self.logger.warning(
                    f"Removing duplicate loaded {child.tag}[@Path='{path}'] under {self.FullPath}")
                if child in self:
                    self.remove(child)
                return False
            return True

        self.logger.warning(
            f"Removing duplicate loaded {child.tag}[@Path='{path}'] under {self.FullPath}; "
            f"keeping existing link already queued for save")
        if child in self:
            self.remove(child)
        return False

    def _cleanup_duplicate_link_stub(
            self,
            stub: ElementTree.Element,
            SaveElement: ElementTree.Element) -> bool:
        """Drop a ``*_Link`` stub when SaveElement already has that Path.

        Prefers whatever is already queued (often from a loaded container).

        :return: True if the caller should append *stub* to *SaveElement*.
        """
        path = stub.attrib.get('Path', '')
        link_tag = stub.tag
        existing = SaveElement.find(self._link_path_xpath(link_tag, path))
        if existing is None:
            return True

        self.logger.warning(
            f"Removing duplicate link stub {link_tag}[@Path='{path}'] under {self.FullPath}; "
            f"keeping existing link already queued for save")
        if stub in self:
            self.remove(stub)
        return False

    def Save(self, tabLevel: int | None = None, recurse: bool = True):
        """
        Public version of Save, if this element is not flagged SaveAsLinkedElement
        then we need to save the parent to ensure our data is retained
        """

        if self.SaveAsLinkedElement:
            # One SQLite shadow connection for every container this save writes.
            with shadow_write.save_session():
                return self._Save(tabLevel=tabLevel, recurse=recurse)

        elif self.Parent is not None:
            return self.Parent.Save(tabLevel=tabLevel, recurse=recurse)

        raise NotImplementedError("Cannot save a container node that is not linked without a parent node to save it under")

    def _Save(self, tabLevel: int | None = None, recurse: bool = True):
        """
        Called by another Save function.  This function is either called by a
        parent element or by ourselves if SaveAsLinkedElement is True.

        If recurse = False we only save this element, no child elements are saved
        """
        try:
            # Lock when child meta-data is not in the child directory (e.g. concurrent
            # pyramid level validation may save the same parent concurrently).
            self._save_lock.acquire(blocking=True)

            AnyChangesFound = self.ElementHasChangesToSave

            if tabLevel is None:
                tabLevel = 0

            # Write children in tree order (loaded order, or sort() order after a
            # child-list change) so repeated saves write identical bytes.
            children_snapshot = list(self)
            if not AnyChangesFound:
                seen_link_keys: set[tuple[str, str]] = set()
                can_skip_serialization = True
                for child in children_snapshot:
                    if child.tag.endswith('_Link'):
                        link_key = (child.tag, child.attrib.get('Path', ''))
                    elif isinstance(child, XContainerElementWrapper) and child.SaveAsLinkedElement:
                        if child.AttributesChanged:
                            can_skip_serialization = False
                            break
                        link_key = (f'{child.tag}_Link', child.attrib.get('Path', ''))
                    else:
                        continue
                    if link_key in seen_link_keys:
                        can_skip_serialization = False
                        break
                    seen_link_keys.add(link_key)

                if can_skip_serialization:
                    if recurse:
                        for child in children_snapshot:
                            if isinstance(child, XContainerElementWrapper):
                                child._Save(tabLevel + 1)
                    self.logger.debug(
                        f'Skipping VolumeData.xml under {self.FullPath} '
                        f'(no dirty flags on this container; nested linked containers may still have written)')
                    return

            if self.SaveAsLinkedElement and self._merge_links_saved_elsewhere(children_snapshot):
                AnyChangesFound = True

            if self.ChildrenChanged:
                self.sort(recurse=False)
                children_snapshot = list(self)

            if self.AttributesChanged:
                ValidateAttributesAreStrings(self)

            xmlfilename = VOLUME_DATA_FILENAME

            # Shallow copy for serialization so we do not mutate the live tree mid-pipeline.
            SaveElement = ElementTree.Element(self.tag, attrib=self.attrib)
            if self.text is not None:
                SaveElement.text = self.text

            if self.tail is not None:
                SaveElement.tail = self.tail

            # Linked children become *_Link stubs; their VolumeData.xml lives in the child folder.
            # Snapshot children so removals during duplicate cleanup do not re-visit nodes.
            live_child_ids: set[int] | None = None
            queued_link_keys: set[tuple[str, str]] = set()
            for child in children_snapshot:
                if live_child_ids is not None and id(child) not in live_child_ids:
                    continue
                if child.tag.endswith('_Link'):
                    link_key = (child.tag, child.attrib.get('Path', ''))
                    if link_key not in queued_link_keys:
                        SaveElement.append(child)
                        queued_link_keys.add(link_key)
                    elif self._cleanup_duplicate_link_stub(child, SaveElement):
                        SaveElement.append(child)
                    else:
                        AnyChangesFound = True
                elif isinstance(child, XContainerElementWrapper):
                    # Link stubs mirror child attribs; keep parent XML in sync when they change.
                    AnyChangesFound = AnyChangesFound or child.AttributesChanged

                    # Save the child first so it can validate attributes before we attempt to copy them to a link element
                    if recurse:
                        child._Save(tabLevel + 1)

                    if child.SaveAsLinkedElement:
                        linktag = f'{child.tag}_Link'
                        link_key = (linktag, child.attrib.get('Path', ''))

                        # Sanity check to prevent duplicate link bugs; clean the
                        # in-memory tree when Path collides (prefer loaded over stub).
                        if link_key not in queued_link_keys:
                            LinkElement = _save_link_element(linktag, child.attrib)
                            SaveElement.append(LinkElement)
                            queued_link_keys.add(link_key)
                        else:
                            self.logger.error(
                                f"Duplicate link element found when saving {self.FullPath}:\n{SaveElement}")
                            if self._cleanup_duplicate_linked_container(child, SaveElement):
                                LinkElement = _save_link_element(linktag, child.attrib)
                                SaveElement.append(LinkElement)
                            live_child_ids = {id(current) for current in self}
                            AnyChangesFound = True

                    else:
                        SaveElement.append(child)
                else:
                    if isinstance(child, XElementWrapper):
                        # Unwrapped ElementTree nodes are treated as immutable for dirty flags.
                        AnyChangesFound = AnyChangesFound or child.AttributesChanged or child.ChildrenChanged

                        if child.AttributesChanged:
                            ValidateAttributesAreStrings(child)

                        if child.ChildrenChanged:
                            child.sort()

                    SaveElement.append(child)

            if AnyChangesFound and self.SaveAsLinkedElement:
                msg = f'Writing {xmlfilename} under {self.FullPath}'
                self.logger.info(msg)
                prettyoutput.Log(msg)
                self._disk_signature = XContainerElementWrapper.storage.save_container(self.FullPath, SaveElement)
                self.ResetElementChangeFlags()
            elif not AnyChangesFound and self.SaveAsLinkedElement:
                # Clean linked containers are a routine no-op; keep out of info/prettyoutput spam.
                self.logger.debug(
                    f'Skipping {xmlfilename} under {self.FullPath} '
                    f'(no dirty flags on this container; nested linked containers may still have written)')
        finally:
            self._save_lock.release()
