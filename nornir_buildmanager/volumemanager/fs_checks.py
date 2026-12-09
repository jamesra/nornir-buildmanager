"""Existence checks for ``IsValid`` that tell "missing" from "the share could not answer".

``os.path.exists`` and ``os.path.isdir`` return False for any OSError, so one EAGAIN from a CIFS share reads as
"missing": ``IsValid`` reports the node invalid and ``CleanIfInvalid`` deletes it, files included. These checks retry
transient share errors with ``nornir_shared.files.retry_transient_read`` (the backoff other share reads use) and
answer "absent" only for a path that is not there. Any other error, and the last transient one, propagates, so a node
is never cleaned because its files could not be read (RC2-v2 on storage2, 2026-12-08: EAGAIN scanning another
section's channel folder failed ImportIDoc of sections 1337 and 1381).
"""
from __future__ import annotations

import os
import stat
import time
from collections.abc import Callable

import nornir_shared.files

#: Errors that mean the path is not there. ValueError (a NUL in the path) is what ``os.path.exists`` also reads as
#: absent.
_ABSENT_ERRORS = (FileNotFoundError, NotADirectoryError, ValueError)


def _stat(path: str) -> os.stat_result:
    return nornir_shared.files.retry_transient_read(lambda: os.stat(path), path)


def path_exists(path: str) -> bool:
    """``os.path.exists`` that retries transient share errors and raises, not returns False, when it cannot tell."""
    try:
        _stat(path)
    except _ABSENT_ERRORS:
        return False
    return True


def is_directory(path: str) -> bool:
    """``os.path.isdir`` that retries transient share errors and raises, not returns False, when it cannot tell."""
    try:
        return stat.S_ISDIR(_stat(path).st_mode)
    except _ABSENT_ERRORS:
        return False


def folder_has_entry(path: str, files_and_folders_only: bool = False) -> bool:
    """True when folder *path* has an entry whose name does not start with '.' (``.desktop_ini`` and the like).

    With *files_and_folders_only*, other entries (a broken link, a socket) do not count. Transient share errors are
    retried; FileNotFoundError, and any other error after the retries, propagate.
    """

    def scan() -> bool:
        with os.scandir(path) as entries:
            for entry in entries:
                if entry.name.startswith('.'):
                    continue
                if not files_and_folders_only or entry.is_file() or entry.is_dir():
                    return True
        return False

    return nornir_shared.files.retry_transient_read(scan, path)


#: Seconds to wait before each rescan that confirms a folder is empty. A CIFS listing can come back empty, or answer
#: ENOENT, for a moment: RC1_Crush on storage2 (1.7.40 to 1.7.46) cleaned the full, served tilesets of sections 100, 177,
#: 197 and 225 (4 of 252) as "Tileset empty". The mount caches directory data for up to 20 s (actimeo=20), so the
#: rescans span longer than that. They cost time only when a folder looks empty.
EMPTY_CONFIRM_DELAYS_S = (2.0, 10.0, 30.0)


def folder_is_confirmed_empty(path: str, files_and_folders_only: bool = False,
                              delays_s: tuple[float, ...] | None = None,
                              sleep: Callable[[float], None] = time.sleep) -> bool:
    """True only when *path* is missing or has no entry (:func:`folder_has_entry`) on every scan, one more than delays.

    Use before deleting anything because a folder looks empty: one scan of a share is not proof. *delays_s* defaults
    to :data:`EMPTY_CONFIRM_DELAYS_S`, read at call time.
    """
    for delay in (0.0, *(EMPTY_CONFIRM_DELAYS_S if delays_s is None else delays_s)):
        if delay:
            sleep(delay)
        try:
            if folder_has_entry(path, files_and_folders_only=files_and_folders_only):
                return False
        except FileNotFoundError:
            pass
    return True
