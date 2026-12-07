"""RepairXML keeps an older VolumeData.bak and writes the new backup under another name.

Docs RC, prod-1.7.34 tutorial volume (2026-12-06): RepairXML wrote the damaged file to ``VolumeData.bak`` over a
backup already there, so the older backup was lost.
"""
from __future__ import annotations

import glob
import os
import shutil
import tempfile
from collections.abc import Iterator
from typing import cast

import pytest

from nornir_buildmanager import build
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    SectionNode,
    VolumeManager,
    XContainerElementWrapper,
)


@pytest.fixture
def section_dir() -> Iterator[str]:
    base = tempfile.mkdtemp(prefix='nornir_repair_xml_')
    path = os.path.join(base, 'vol')
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(1), 'Number')
    section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    VolumeManager.Save(volume)
    yield os.path.join(path, 'TEM', '0001')
    shutil.rmtree(base, ignore_errors=True)


def _read(path: str) -> bytes:
    with open(path, 'rb') as f:
        return f.read()


def _damage(section_dir: str) -> tuple[bytes, bytes]:
    """Append text after the closing tag; return the good and the damaged bytes."""
    xml = os.path.join(section_dir, 'VolumeData.xml')
    good = _read(xml)
    damaged = good + b'ion>\n'
    with open(xml, 'wb') as f:
        f.write(damaged)
    return good, damaged


def _volume_dir(section_dir: str) -> str:
    return os.path.dirname(os.path.dirname(section_dir))


def test_repair_keeps_existing_backup(section_dir: str) -> None:
    old_backup = os.path.join(section_dir, 'VolumeData.bak')
    with open(old_backup, 'wb') as f:
        f.write(b'older backup')
    good, damaged = _damage(section_dir)

    build.Execute([_volume_dir(section_dir), 'RepairXML'])

    assert _read(os.path.join(section_dir, 'VolumeData.xml')) == good
    assert _read(old_backup) == b'older backup'
    new_backups = [p for p in glob.glob(os.path.join(section_dir, 'VolumeData*.bak')) if p != old_backup]
    assert len(new_backups) == 1
    assert _read(new_backups[0]) == damaged


def test_repair_twice_keeps_both_backups(section_dir: str) -> None:
    damaged_texts = []
    for _ in range(2):
        _, damaged = _damage(section_dir)
        damaged_texts.append(damaged)
        build.Execute([_volume_dir(section_dir), 'RepairXML'])

    backups = sorted(_read(p) for p in glob.glob(os.path.join(section_dir, 'VolumeData*.bak')))
    assert backups == sorted(damaged_texts)
    assert _read(os.path.join(section_dir, 'VolumeData.bak')) == damaged_texts[0]
