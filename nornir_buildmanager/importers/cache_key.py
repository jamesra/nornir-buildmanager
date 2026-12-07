"""Keys that tie an import cache to the capture it was computed from.

Import caches (``Histogram.cache.json``, ``Histogram.noise.json``, ``Histogram.gains.json``, the ``.idoc`` and
``.log`` pickles) live beside the capture, or under ``NORNIR_IMPORT_CACHE_PATH`` in a folder named after the capture's
path. Matching a cache by file names and "no input is newer" alone reused one capture's noise and gains for another
imported at the same path (Docs RC, 1.7.37: capture B got capture A's sigma 79.7 and step 199 instead of 70.8 and
177). The key adds no I/O on the tiles: it uses the one ``stat`` per tile that the "no input is newer" check already
made (computed once per section and shared by its caches), and one read of the ``.idoc``, which the import parses
anyway (memoized, so the section's caches and pickle share it):

- every input's file name and size (so the tile count too);
- the whole ``.idoc``: it holds every tile's stage position and time, so two captures differ in it;
- an MRC stack's header and extended header (its per-frame stage positions), not its pixels.

Modification times are left to the existing "an input is newer than the cache" check: the same file read through
two mounts (Windows UNC, Linux CIFS) can report different sub-second times, and a key on exact times would
recompute a cache beside the capture each time another host read it.
"""

import hashlib
import os
from collections.abc import Mapping, Sequence
from typing import NamedTuple

#: Capture metadata hashed whole.
_HASHED_WHOLE_EXTENSIONS: frozenset[str] = frozenset({'.idoc'})
#: Stacks whose header, not their pixels, is hashed.
_MRC_EXTENSIONS: frozenset[str] = frozenset({'.mrc'})
_MRC_HEADER_BYTES: int = 1024
#: ``nsymbt``, the extended header's size in bytes, is the int32 at this offset of an MRC header.
_MRC_NSYMBT_OFFSET: int = 92
_HASH_CHUNK_BYTES: int = 1 << 20
#: Digests kept by ``_memoized_digest``: one or two per section imported, so this spans any import run.
_DIGEST_MEMO_ENTRIES: int = 4096
_digest_memo: dict[tuple[str, int, int, str], str] = {}


class CacheInputsState(NamedTuple):
    """The key of a set of cache inputs and the newest modification time among them."""
    key: str
    newest_mtime_ns: int | None


def file_content_digest(path: str) -> str:
    """SHA-256 of a whole file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _mrc_header_digest(path: str) -> str:
    """SHA-256 of an MRC file's header and extended header (stage positions), without its pixels."""
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        header = f.read(_MRC_HEADER_BYTES)
        digest.update(header)
        if len(header) == _MRC_HEADER_BYTES:
            extended = int.from_bytes(header[_MRC_NSYMBT_OFFSET:_MRC_NSYMBT_OFFSET + 4], 'little', signed=True)
            if extended < 0 or extended > os.fstat(f.fileno()).st_size:
                extended = int.from_bytes(header[_MRC_NSYMBT_OFFSET:_MRC_NSYMBT_OFFSET + 4], 'big', signed=True)
            if 0 < extended <= os.fstat(f.fileno()).st_size:
                digest.update(f.read(extended))
    return digest.hexdigest()


def _memoized_digest(path: str, stat: os.stat_result, kind: str) -> str:
    """``file_content_digest`` (kind 'whole') or ``_mrc_header_digest`` (kind 'mrc'), read once per file version.

    A section's caches and pickles all key on its one .idoc; the memo keeps that to one read of it per import.
    """
    memo_key = (os.path.abspath(path), stat.st_size, stat.st_mtime_ns, kind)
    digest = _digest_memo.get(memo_key)
    if digest is None:
        digest = file_content_digest(path) if kind == 'whole' else _mrc_header_digest(path)
        if len(_digest_memo) >= _DIGEST_MEMO_ENTRIES:
            _digest_memo.clear()
        _digest_memo[memo_key] = digest
    return digest


def source_digest(path: str) -> str:
    """SHA-256 of a whole capture metadata file (.idoc, .log), read once per version of the file."""
    return _memoized_digest(path, os.stat(path), 'whole')


def _content_digest(path: str, stat: os.stat_result) -> str:
    """The part of an input's contents that goes into the key: all of an ``.idoc``, an MRC header, else nothing."""
    extension = os.path.splitext(path)[1].lower()
    if extension in _HASHED_WHOLE_EXTENSIONS:
        return _memoized_digest(path, stat, 'whole')
    if extension in _MRC_EXTENSIONS:
        return _memoized_digest(path, stat, 'mrc')
    return ''


def cache_inputs_state(cache_inputs: Sequence[str],
                       stats: Mapping[str, os.stat_result] | None = None) -> CacheInputsState:
    """Key the cache inputs by name, size and capture metadata (see the module docstring).

    ``stats`` holds the ``os.stat`` of inputs the caller has already made (the IDoc importer stats every tile when
    it checks that the tile is there); only the others are stat'ed here. A missing input is keyed as missing, so a
    cache made while it was missing does not match once it is back.
    """
    digest = hashlib.sha256()
    newest: int | None = None
    for path in sorted(cache_inputs, key=os.path.basename):
        name = os.path.basename(path)
        try:
            stat = stats.get(path) if stats is not None else None
            if stat is None:
                stat = os.stat(path)
            content = _content_digest(path, stat)
        except OSError:
            digest.update(f"{name}\0missing\n".encode())
            continue
        newest = stat.st_mtime_ns if newest is None else max(newest, stat.st_mtime_ns)
        digest.update(f"{name}\0{stat.st_size}\0{content}\n".encode())
    return CacheInputsState(digest.hexdigest(), newest)
