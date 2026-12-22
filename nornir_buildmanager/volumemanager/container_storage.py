"""Storage seam for container meta-data (metadata port stage 1).

Containers read and write their meta-data through a :class:`ContainerStorage`.
:class:`XmlContainerStorage`, which reads and writes ``VolumeData.xml`` in the
container directory, is the only implementation and the source of truth; the
opt-in SQLite read (stage 5) only replaces a loaded tree with an equal one.
"""

from __future__ import annotations

import errno
import io
import os
import shutil
import threading
import time
from typing import Protocol
from xml.etree import ElementTree

from nornir_shared import prettyoutput
from nornir_shared.files import ensure_directory

from nornir_buildmanager.metadata import shadow_write, sqlite_read

VOLUME_DATA_FILENAME = 'VolumeData.xml'

# Retry limits for saving VolumeData.xml over SMB/CIFS, where a directory can be briefly invisible after a Clean or
# a folder move and a handle can stay open on it (WinError 32). Retry policy, not a result: values from a9db3cb
# (AdoptVikingVolume folder moves); no measurement recorded. AdoptVikingVolume's own save retry reads the SAVE_ ones.
#: Attempts to write the temporary file while its folder is missing; waits grow by _MISSING_DIR_BACKOFF_S each try.
_WRITE_TEMP_ATTEMPTS = 5
#: Attempts to replace VolumeData.xml with the temporary file.
SAVE_REPLACE_ATTEMPTS = 8
_MISSING_DIR_BACKOFF_S = 0.05
#: Doubling wait for a file still in use, capped at SAVE_IN_USE_BACKOFF_MAX_S.
SAVE_IN_USE_BACKOFF_S = 0.5
SAVE_IN_USE_BACKOFF_MAX_S = 8.0

ContainerSignature = tuple[int, int, int]
"""``(size, mtime_ns, inode)`` of a container file. Another writer's save replaces the file, so the inode changes
even when the size matches and both writes fall inside one timestamp tick."""

# Signature of the file XmlContainerStorage.load_container last read on this thread, handed to the caller through
# take_loaded_signature. A thread-local keeps load_container's return type, which storages in tests override.
_loaded_signature = threading.local()


def _signature(stat: os.stat_result) -> ContainerSignature:
    return stat.st_size, stat.st_mtime_ns, stat.st_ino


def take_loaded_signature(container_dir: str) -> ContainerSignature | None:
    """The signature of the file the last ``load_container(container_dir)`` on this thread read; None otherwise."""
    pending = getattr(_loaded_signature, 'pending', None)
    _loaded_signature.pending = None
    if pending is None or pending[0] != container_dir:
        return None
    return pending[1]

# Container directories this process has already passed through ensure_directory. On CIFS that
# call lists every ancestor directory and writes a probe file, and per-pair stages save the same
# StosGroup container hundreds of times. A directory removed by someone else later still recovers:
# the write and replace retries below call ensure_directory again on FileNotFoundError.
_verified_container_dirs: set[str] = set()
_verified_container_dirs_lock = threading.Lock()


def _ensure_container_directory(container_dir: str) -> str:
    """``ensure_directory`` the first time a process saves into *container_dir*; afterwards return it as is."""
    key = os.path.normcase(os.path.abspath(container_dir))
    with _verified_container_dirs_lock:
        if key in _verified_container_dirs:
            return container_dir
    container_dir = ensure_directory(container_dir)
    with _verified_container_dirs_lock:
        _verified_container_dirs.add(key)
    return container_dir


class ContainerStorage(Protocol):
    """Reads and writes the meta-data element owned by one container directory."""

    def load_container(self, container_dir: str) -> ElementTree.Element:
        """Return the root element stored for *container_dir*."""
        ...

    def save_container(self, container_dir: str, element: ElementTree.Element) -> ContainerSignature | None:
        """Replace the meta-data stored for *container_dir* with *element*; return the new file's signature."""
        ...

    def read_links_if_changed(self, container_dir: str, known: ContainerSignature
                              ) -> tuple[ContainerSignature | None, list[ElementTree.Element] | None]:
        """The stored file's signature, and its ``*_Link`` children when the signature is not *known*."""
        ...


class XmlContainerStorage:
    """``VolumeData.xml`` in the container directory, written via temp file, backup, and replace."""

    filename: str

    def __init__(self, filename: str = VOLUME_DATA_FILENAME) -> None:
        self.filename = filename

    def load_container(self, container_dir: str) -> ElementTree.Element:
        """Parse ``<container_dir>/<filename>`` and return its root element.

        Raises ``OSError`` when the file cannot be read and ``ElementTree.ParseError``
        when it is not well-formed XML. For ``VolumeData.xml`` with
        ``NORNIR_VOLUME_METADATA_READ_SQLITE`` on, :func:`sqlite_read.load_container_element`
        returns an equal tree built from the volume's SQLite rows instead, or the parsed
        file when the database cannot stand in for it. With the SQLite shadow on, a file that
        changed since its rows were last synced (a hand edit) is re-synced first
        (:func:`shadow_write.after_container_loaded`).
        """
        # I could use ElementTree.parse here.  However, there was a rare
        # bug where saving the file would encounter a permissions error
        # loading the file and closing it myself seems to have solved
        # the problem
        with open(os.path.join(container_dir, self.filename), 'rb') as hFile:
            # Taken from the open handle, before the read: no extra round trip on a share, and a
            # file replaced mid-read looks changed on its next load rather than unchanged.
            stat = os.fstat(hFile.fileno())
            RawXML = hFile.read()
        element = ElementTree.fromstring(RawXML)
        _loaded_signature.pending = (container_dir, _signature(stat))
        if self.filename == VOLUME_DATA_FILENAME:
            shadow_write.after_container_loaded(container_dir, RawXML, (stat.st_size, stat.st_mtime_ns))
            return sqlite_read.load_container_element(container_dir, element)
        return element

    def read_links_if_changed(self, container_dir: str, known: ContainerSignature
                              ) -> tuple[ContainerSignature | None, list[ElementTree.Element] | None]:
        """The stored file's signature, and its ``*_Link`` children when the signature is not *known*.

        Returns ``(None, None)`` when the file cannot be read or parsed, and ``(signature, None)`` when it is
        unchanged. The signature comes from the open handle, the same way :meth:`load_container` takes it.
        """
        try:
            with open(os.path.join(container_dir, self.filename), 'rb') as hFile:
                signature = _signature(os.fstat(hFile.fileno()))
                if signature == known:
                    return signature, None
                RawXML = hFile.read()
            root = ElementTree.fromstring(RawXML)
        except (OSError, ElementTree.ParseError) as e:
            prettyoutput.LogErr(f"Could not re-read {self.filename} under {container_dir} before saving: {e}")
            return None, None
        return signature, [child for child in root if child.tag.endswith('_Link')]

    def save_container(self, container_dir: str, element: ElementTree.Element) -> ContainerSignature | None:
        """Indent *element* in place and atomically replace ``<container_dir>/<filename>``.

        The bytes go to a private temp file beside the target, then ``os.replace`` swaps it in, so
        the file is never missing or partial for a reader or another writer. A non-empty existing
        file is hard-linked (or copied) to ``<filename>.backup.xml`` first. Writes and replaces
        retry on the transient errors seen on CIFS/NFS shares. After a successful
        ``VolumeData.xml`` replace, :func:`shadow_write.after_container_saved` mirrors the
        container into SQLite unless ``NORNIR_VOLUME_METADATA_SHADOW_SQLITE`` is off (it is on by
        default); it never raises.

        Returns the new file's signature (taken from the temp file just before the replace, so
        another writer's later replace cannot be mistaken for this one), or None when it could not
        be read.
        """
        try:
            ElementTree.indent(element, space='  ')
        except Exception as e:
            prettyoutput.Log(f"Cannot encode output XML:\n{e}")
            raise

        container_dir = _ensure_container_directory(container_dir)

        BackupXMLFilename = f"{os.path.basename(self.filename)}.backup.xml"
        BackupXMLFullPath = os.path.join(container_dir, BackupXMLFilename)
        XMLFilename = os.path.join(container_dir, self.filename)
        # Private to this writer: two processes saving one container must not share (and truncate) one temp file.
        TmpFilename = f"{XMLFilename}.{os.getpid()}.{time.time_ns()}.tmp"

        # Serialized once: the same bytes go to the file and to the SQLite shadow, which parses
        # them instead of reading the file back over the share.
        buffer = io.BytesIO()
        try:
            ElementTree.ElementTree(element).write(
                buffer,
                encoding='utf-8',
                xml_declaration=False,
                short_empty_elements=True,
            )
        except Exception as e:
            prettyoutput.Log(f"Cannot encode output XML:\n{e}")
            raise
        payload = buffer.getvalue()

        def write_temp_file() -> None:
            try:
                with open(TmpFilename, 'wb') as hFile:
                    hFile.write(payload)
            except Exception as e:
                try:
                    os.remove(TmpFilename)
                except FileNotFoundError:
                    pass
                if isinstance(e, OSError):
                    raise
                prettyoutput.Log(f"Cannot encode output XML:\n{e}")
                raise

            if os.path.getsize(TmpFilename) == 0:
                raise Exception(
                    f"No meta data produced for XML element {element} writing to {self.filename}")

        last_open_error: OSError | None = None
        for attempt in range(_WRITE_TEMP_ATTEMPTS):
            try:
                write_temp_file()
                break
            except FileNotFoundError as e:
                last_open_error = e
                ensure_directory(container_dir)
                time.sleep(_MISSING_DIR_BACKOFF_S * (attempt + 1))
            except OSError as e:
                if e.errno == errno.EMFILE:
                    raise OSError(
                        errno.EMFILE,
                        "Too many open files; raise ulimit -n or reduce tile I/O concurrency",
                        XMLFilename,
                    ) from e
                raise
        else:
            raise FileNotFoundError(
                f"Unable to write {TmpFilename} after retries; last error: {last_open_error}"
            ) from last_open_error

        # If the current VolumeData.xml has data, then keep a backup copy of it. The backup is a hard link (or a
        # copy), not a rename: renaming the file away left no VolumeData.xml until the replace below, and a
        # concurrent run loading it then dropped its link as missing (RC2-v2, 2026-12-03).
        try:
            statinfo = os.stat(XMLFilename)
            if statinfo.st_size > 0:

                try:
                    # Attempt to create a backup of the meta-data file before we replace it, just in case
                    os.remove(BackupXMLFullPath)
                except FileNotFoundError:
                    # It is OK if a backup file does not exist
                    pass
                except PermissionError:
                    prettyoutput.LogErr(f"Permission error removing backup of {XMLFilename} before write")
                    raise

                self._backup_existing_file(XMLFilename, BackupXMLFullPath)

            else:
                # This is a rare issue where I'd write a file but have zero bytes on disk.
                # If this error occurs check into replacing the zero byte file with the backup if it exists
                prettyoutput.LogErr(f"{XMLFilename} had zero size, did not backup on write")
        except FileNotFoundError:
            pass

        for attempt in range(SAVE_REPLACE_ATTEMPTS):
            written_signature = _stat_signature(TmpFilename)
            try:
                os.replace(TmpFilename, XMLFilename)
            except FileNotFoundError as e:
                # Parent dir vanished or not yet visible (Clean race / CIFS cache).
                last_open_error = e
                ensure_directory(container_dir)
                write_temp_file()
                time.sleep(_MISSING_DIR_BACKOFF_S * (attempt + 1))
            except PermissionError as e:
                # SMB/CIFS often holds a directory handle after a large folder move
                # (WinError 32). Back off and retry the replace.
                last_open_error = e
                prettyoutput.Log(
                    f"XML replace retry {attempt + 1}/{SAVE_REPLACE_ATTEMPTS}, file in use: {XMLFilename}")
                time.sleep(min(SAVE_IN_USE_BACKOFF_MAX_S, SAVE_IN_USE_BACKOFF_S * (2 ** attempt)))
            except OSError as e:
                _remove_quietly(TmpFilename)
                if e.errno == errno.EMFILE:
                    raise OSError(
                        errno.EMFILE,
                        "Too many open files; raise ulimit -n or reduce tile I/O concurrency",
                        XMLFilename,
                    ) from e
                raise
            else:
                if self.filename == VOLUME_DATA_FILENAME:
                    # The temp file's signature, which the replace keeps: a stat of XMLFilename now could
                    # already see another writer's file and record it against these bytes.
                    shadow_signature = (written_signature[:2] if written_signature is not None
                                        else shadow_write.file_signature(XMLFilename))
                    shadow_write.after_container_saved(container_dir, payload, shadow_signature)
                return written_signature

        _remove_quietly(TmpFilename)
        if last_open_error is not None:
            raise last_open_error
        raise FileNotFoundError(f"Unable to write {XMLFilename} after retries")

    @staticmethod
    def _backup_existing_file(XMLFilename: str, BackupXMLFullPath: str) -> None:
        """Hard-link *XMLFilename* to *BackupXMLFullPath*, or copy it where links are not supported."""
        try:
            os.link(XMLFilename, BackupXMLFullPath)
            return
        except FileNotFoundError:
            # Another writer replaced the file between the stat and the link; its own save keeps a backup.
            return
        except OSError as e:
            if e.errno == errno.EMFILE:
                prettyoutput.LogErr(
                    f"Too many open files backing up {XMLFilename}; continuing without backup. "
                    "Raise ulimit -n or reduce tile I/O concurrency.")
                return
            if isinstance(e, FileExistsError):
                # Another writer made the backup between our remove and link.
                return
        try:
            shutil.copyfile(XMLFilename, BackupXMLFullPath)
        except OSError as e:
            prettyoutput.LogErr(
                f"Could not backup {XMLFilename} to {BackupXMLFullPath} ({e}); continuing without backup")


def _stat_signature(path: str) -> ContainerSignature | None:
    """:data:`ContainerSignature` of *path*, or None when it cannot be stat'ed."""
    try:
        return _signature(os.stat(path))
    except OSError:
        return None


def _remove_quietly(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


XML_CONTAINER_STORAGE = XmlContainerStorage()
