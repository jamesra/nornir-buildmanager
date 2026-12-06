"""The SQLite shadow notices a VolumeData.xml that changed outside the pipeline when it is loaded.

Saves record each container file's ``(size, mtime_ns)`` beside its rows. A load compares the
file it just read with that signature and re-syncs the container from the bytes read when they
differ: on RC3 (2026-11-02) three hand-edited sections stayed out of step with the database
until the pipeline happened to save them again.
"""

from __future__ import annotations

import contextlib
import importlib.util
import logging
import os
import sqlite3
import sys
import types
from pathlib import Path
from typing import Any, cast

import pytest

import nornir_buildmanager.volumemanager as vm
from nornir_buildmanager.metadata import feature_flags, shadow_write
from nornir_buildmanager.metadata.migrate import compare_trees
from nornir_buildmanager.metadata.sqlite_backend import (
    DEFAULT_DB_FILENAME,
    SQLiteMetadataBackend,
)
from nornir_buildmanager.metadata.xml_backend import XMLMetadataBackend


def _load_sibling(module_name: str) -> types.ModuleType:
    """Load a module next to this file by path, not through the top-level ``tests`` package.

    Umbrella pytest collects several checkouts that each contain a ``tests`` package, and
    ``--import-mode=importlib`` keeps the first one in ``sys.modules``, so a relative import
    of a helper here looks in the wrong tree. Cached under a buildmanager-specific name.
    """
    unique_name = f"nornir_buildmanager_tests_{module_name}"
    if unique_name in sys.modules:
        return sys.modules[unique_name]
    path = Path(__file__).resolve().with_name(f"{module_name}.py")
    spec = importlib.util.spec_from_file_location(unique_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[unique_name] = module
    spec.loader.exec_module(module)
    return module


_metadata_port_characterize_data = _load_sibling("metadata_port_characterize_data")
build_volume = _metadata_port_characterize_data.build_volume
record_container_sources = _metadata_port_characterize_data.record_container_sources

FLAG = feature_flags.SHADOW_SQLITE_ENV


@pytest.fixture(autouse=True, params=['xml', 'sqlite'])
def read_source(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """Shadow on, parity checks on, and an empty signature cache, as in a newly started process.

    Every test runs with container reads on XML and on SQLite (metadata port stage 5 gate);
    ``test_containers_load_from_the_parametrized_source`` fails if the read flag stops following the param.
    """
    monkeypatch.setenv(FLAG, '1')
    monkeypatch.setenv(feature_flags.SHADOW_VERIFY_ENV, '1')
    if request.param == 'sqlite':
        monkeypatch.setenv(feature_flags.READ_SQLITE_ENV, '1')
    else:
        monkeypatch.delenv(feature_flags.READ_SQLITE_ENV, raising=False)
    monkeypatch.setattr(shadow_write, '_known_signatures', {})
    monkeypatch.setattr(shadow_write, '_outside_change_reported', set())
    return request.param


def _volume(tmp_path: Any) -> str:
    root = os.path.join(str(tmp_path), 'vol')
    build_volume(root)
    shadow_write._known_signatures.clear()  # the next load sees only what the database holds
    return root


def _load_all(root: str) -> None:
    volume = cast(vm.XContainerElementWrapper, vm.VolumeManager.Load(root))
    volume.LoadAllLinkedNodes()


def _section_dir(root: str) -> str:
    return os.path.join(root, 'TEM', '0001')


def _hand_edit(container_dir: str) -> None:
    """Add an attribute to the container's root element, as a person editing the file would."""
    path = os.path.join(container_dir, 'VolumeData.xml')
    with open(path, 'rb') as handle:
        raw = handle.read()
    tag_end = raw.index(b'>')
    if raw[tag_end - 1:tag_end] == b'/':
        tag_end -= 1
    with open(path, 'wb') as handle:
        handle.write(raw[:tag_end] + b' HandEdited="yes"' + raw[tag_end:])


def _differences(root: str) -> list:
    xml = XMLMetadataBackend(root).load()
    db = SQLiteMetadataBackend(root).load()
    assert xml is not None and db is not None
    return compare_trees(xml, db)


def _stored_signature(root: str, container_dir: str) -> tuple[int, int] | None:
    key = shadow_write.container_key(os.path.abspath(root), os.path.abspath(container_dir))
    with contextlib.closing(sqlite3.connect(os.path.join(root, DEFAULT_DB_FILENAME))) as conn:
        row = conn.execute("SELECT size, mtime_ns FROM container_signatures WHERE path = ?", (key,)).fetchone()
    return None if row is None else (row[0], row[1])


def _count_syncs(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    synced: list[str] = []
    real = shadow_write._shadow_container

    def spy(container_dir, saved_xml=None, written_signature=None):
        synced.append(container_dir)
        return real(container_dir, saved_xml, written_signature)

    monkeypatch.setattr(shadow_write, '_shadow_container', spy)
    return synced


def test_containers_load_from_the_parametrized_source(monkeypatch, tmp_path, read_source) -> None:
    root = _volume(tmp_path)
    sources = record_container_sources(monkeypatch)

    _load_all(root)

    assert len(sources) > 1, 'the volume and its linked containers'
    assert all(used is (read_source == 'sqlite') for used in sources.values()), sources


def test_saves_record_each_container_signature(tmp_path) -> None:
    root = _volume(tmp_path)
    section = _section_dir(root)
    assert _stored_signature(root, section) == shadow_write.file_signature(os.path.join(section, 'VolumeData.xml'))
    assert _stored_signature(root, root) is not None


def test_hand_edited_file_is_resynced_on_load(monkeypatch, tmp_path, caplog) -> None:
    root = _volume(tmp_path)
    section = _section_dir(root)
    _hand_edit(section)
    assert _differences(root), 'the database lags the hand edit until the section is loaded'
    synced = _count_syncs(monkeypatch)

    with caplog.at_level(logging.INFO, logger=shadow_write.__name__):
        _load_all(root)

    assert synced == [os.path.abspath(section)]
    assert _differences(root) == []
    assert _stored_signature(root, section) == shadow_write.file_signature(os.path.join(section, 'VolumeData.xml'))
    assert any('changed outside the pipeline' in r.getMessage() and section in r.getMessage()
               for r in caplog.records)


def test_a_copied_volume_logs_one_info_line_not_one_per_folder(monkeypatch, tmp_path, caplog) -> None:
    """Every container of a copy refreshes, but only the first is logged at info (tutorial volume, 2026-12-06).

    Shifting every VolumeData.xml's mtime stands in for ``cp -r`` (copy time) or ``cp -a`` onto a bind mount
    that keeps whole-second mtimes; both left every stored signature stale.
    """
    root = _volume(tmp_path)
    containers = [dirpath for dirpath, _, filenames in os.walk(root) if 'VolumeData.xml' in filenames]
    assert len(containers) > 2
    for container in containers:
        path = os.path.join(container, 'VolumeData.xml')
        mtime_ns = os.stat(path).st_mtime_ns
        os.utime(path, ns=(mtime_ns, mtime_ns - 1_500_000_000))
    synced = _count_syncs(monkeypatch)

    with caplog.at_level(logging.DEBUG, logger=shadow_write.__name__):
        _load_all(root)

    assert sorted(synced) == sorted(os.path.abspath(c) for c in containers)
    outside = [r for r in caplog.records if 'changed outside the pipeline' in r.getMessage()]
    assert len(outside) == len(containers)
    assert [r.levelno for r in outside].count(logging.INFO) == 1
    assert _differences(root) == []


def test_unchanged_files_cause_no_database_write(monkeypatch, tmp_path) -> None:
    root = _volume(tmp_path)
    synced = _count_syncs(monkeypatch)
    connections: list[str] = []

    # Patched on shadow_write only: the SQLite read path opens its own connection per container load.
    class CountingBackend(SQLiteMetadataBackend):
        def _get_connection(self):
            connections.append(self.db_path)
            return super()._get_connection()

    monkeypatch.setattr(shadow_write, 'SQLiteMetadataBackend', CountingBackend)

    _load_all(root)
    _load_all(root)

    assert synced == []
    assert len(connections) == 1, 'one read of the signature table per volume per process'


def test_shadow_off_does_nothing(monkeypatch, tmp_path) -> None:
    root = _volume(tmp_path)
    section = _section_dir(root)
    before = _stored_signature(root, section)
    _hand_edit(section)
    monkeypatch.setenv(FLAG, '0')
    synced = _count_syncs(monkeypatch)

    _load_all(root)

    assert synced == []
    assert _stored_signature(root, section) == before
    assert _differences(root), 'the hand edit is not mirrored while the shadow is off'


def test_missing_stored_signature_syncs(monkeypatch, tmp_path) -> None:
    """A database from before signatures existed (no table) is signed container by container as they load."""
    root = _volume(tmp_path)
    with contextlib.closing(sqlite3.connect(os.path.join(root, DEFAULT_DB_FILENAME))) as conn:
        conn.execute("DROP TABLE container_signatures")
        conn.commit()
    synced = _count_syncs(monkeypatch)

    _load_all(root)

    assert os.path.abspath(_section_dir(root)) in synced
    assert _stored_signature(root, _section_dir(root)) is not None
    assert _differences(root) == []
    synced.clear()
    shadow_write._known_signatures.clear()
    _load_all(root)
    assert synced == [], 'once signed, a later process loads without writing'


def test_signature_newer_than_this_process_cache_is_read_not_rewritten(monkeypatch, tmp_path) -> None:
    """Another process synced the file after this one cached the table: one lookup, no write."""
    root = _volume(tmp_path)
    _load_all(root)  # caches the table
    section = _section_dir(root)
    key = shadow_write.container_key(os.path.abspath(root), os.path.abspath(section))
    cached = shadow_write._known_signatures[os.path.abspath(root)]
    assert cached is not None
    cached[key] = (-1, -1)
    synced = _count_syncs(monkeypatch)

    _load_all(root)

    assert synced == []
