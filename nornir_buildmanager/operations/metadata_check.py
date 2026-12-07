"""Checks that a volume's container metadata can be read before a stage that cleans what it cannot find.

Loading a ``*_Link`` whose VolumeData.xml was missing or unparseable used to drop the link from its parent in
memory. Cleanup then saw the section's filters as missing and removed every stos transform naming that section
from every StosGroup, and saved the parent without the section's link (Docs RC, prod-1.7.34 tutorial volume,
2026-12-06). The registrations themselves were intact. Loading now keeps such links and lookups that reach them
raise (``XContainerElementWrapper._handle_link_load_error``); Cleanup still checks first so it stops before any
change and lists every unreadable file at once.
"""
from __future__ import annotations

import concurrent.futures
import logging
import os
from collections.abc import Iterator
from xml.etree import ElementTree
from xml.parsers import expat

from nornir_buildmanager.exceptions import NornirUserException
from nornir_buildmanager.volumemanager.container_storage import VOLUME_DATA_FILENAME
from nornir_buildmanager.volumemanager.xelementwrapper import XElementWrapper

# Links followed below a block: sections (their filters hold the images stos transforms name) and stos groups
# (the registrations themselves).
_BLOCK_CHILD_LINK_TAGS: frozenset[str] = frozenset({'Section_Link', 'StosGroup_Link'})

# Bounded thread count for the small reads, which are latency-bound on a NAS share.
_MAX_READ_THREADS: int = 16

_JUNK_AFTER_ROOT_CODE: int = expat.errors.codes[expat.errors.XML_ERROR_JUNK_AFTER_DOC_ELEMENT]


def _read_problem(container_dir: str, volume_dir: str) -> tuple[ElementTree.Element | None, str | None]:
    """Parse ``<container_dir>/VolumeData.xml``; return its root, or a line naming the problem and its repair."""
    xml = os.path.join(container_dir, VOLUME_DATA_FILENAME)
    try:
        with open(xml, 'rb') as f:
            data = f.read()
    except FileNotFoundError:
        return None, (f"{xml} is missing. Restore it (its folder may hold {VOLUME_DATA_FILENAME}.backup.xml); "
                      f"if an earlier run already dropped its link, then run "
                      f"'nornir-build RecoverLinks {volume_dir} -recurse -save'.")
    except OSError as e:
        return None, f"{xml} cannot be read ({e}). Check the share and its permissions."

    try:
        return ElementTree.fromstring(data), None
    except ElementTree.ParseError as e:
        if e.code == _JUNK_AFTER_ROOT_CODE:
            return None, (f"{xml} has text after its closing tag ({e}). "
                          f"Run 'nornir-build RepairXML {volume_dir}'.")
        return None, (f"{xml} cannot be parsed ({e}). Restore it from {VOLUME_DATA_FILENAME}.backup.xml in the "
                      f"same folder, or fix it by hand.")


def _links(root: ElementTree.Element, tags: frozenset[str]) -> Iterator[str]:
    """Paths of *root*'s direct ``*_Link`` children whose tag is in *tags*."""
    for child in root:
        if child.tag in tags and child.attrib.get('Path'):
            yield child.attrib['Path']


def UnreadableSectionMetadata(volume_dir: str) -> list[str]:
    """Problems with the VolumeData.xml of every block, section and stos group linked from the files on disk.

    Reads the files, not the in-memory tree, because loading has already dropped the links it could not follow.
    """
    volume_root, problem = _read_problem(volume_dir, volume_dir)
    if volume_root is None:
        return [problem] if problem else []

    problems: list[str] = []
    child_dirs: list[str] = []
    for block_path in _links(volume_root, frozenset({'Block_Link'})):
        block_dir = os.path.join(volume_dir, block_path)
        block_root, problem = _read_problem(block_dir, volume_dir)
        if block_root is None:
            problems.append(problem or block_dir)
            continue
        child_dirs.extend(os.path.join(block_dir, path) for path in _links(block_root, _BLOCK_CHILD_LINK_TAGS))

    with concurrent.futures.ThreadPoolExecutor(max_workers=_MAX_READ_THREADS) as pool:
        for _, problem in pool.map(lambda d: _read_problem(d, volume_dir), child_dirs):
            if problem:
                problems.append(problem)

    return problems


def RequireReadableSectionMetadata(VolumeNode: XElementWrapper, Logger: logging.Logger | None = None,
                                   **kwargs) -> None:
    """Stop the pipeline, before it changes anything, when a block, section or stos group cannot be read.

    Cleanup runs this first: it would otherwise treat an unreadable section as missing and remove the section's
    link and every stos transform that names it. Every section is checked, whatever ``-Sections`` says.
    """
    volume_dir = VolumeNode.FullPath
    problems = UnreadableSectionMetadata(volume_dir)
    if not problems:
        return

    if Logger is None:
        Logger = logging.getLogger(__name__ + '.RequireReadableSectionMetadata')
    for problem in problems:
        Logger.error(problem)

    raise NornirUserException(
        f"Refused, nothing was changed: {len(problems)} VolumeData.xml file(s) in {volume_dir} cannot be read. "
        f"Running on would remove those sections' links and every stos transform that names them. Repair these "
        f"first:\n  " + "\n  ".join(problems))
