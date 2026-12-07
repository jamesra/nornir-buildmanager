"""RecoverLinks on the volume folder needs -recurse to find sections; without it, it says so.

Docs RC, prod-1.7.34 tutorial volume (2026-12-06): after a section's link was dropped, ``RecoverLinks <volume>
-save`` found nothing and said only "Recovered links saved (if found)". Sections sit one level down (under the
block folder), so only ``-recurse`` reaches them, while the help said the command "does not need to be run on
the top-level volume directory".
"""
from __future__ import annotations

import argparse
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


def _section_links(volume_dir: str) -> list[str]:
    with open(os.path.join(volume_dir, 'TEM', 'VolumeData.xml'), encoding='utf-8') as f:
        text = f.read()
    return [n for n in ('0001', '0002') if f'Path="{n}"' in text]


@pytest.fixture
def volume_dir() -> Iterator[str]:
    """Two sections; section 2's link is then cut out of the block's VolumeData.xml."""
    base = tempfile.mkdtemp(prefix='nornir_recover_links_')
    path = os.path.join(base, 'vol')
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    for number in (1, 2):
        _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(number), 'Number')
        section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    VolumeManager.Save(volume)

    block_xml = os.path.join(path, 'TEM', 'VolumeData.xml')
    with open(block_xml, encoding='utf-8', newline='') as f:
        lines = f.readlines()
    with open(block_xml, 'w', encoding='utf-8', newline='') as f:
        f.writelines(line for line in lines if not ('<Section_Link' in line and 'Path="0002"' in line))
    assert _section_links(path) == ['0001']

    yield path
    shutil.rmtree(base, ignore_errors=True)


def test_without_recurse_warns_and_names_recurse(volume_dir: str, capsys: pytest.CaptureFixture[str]) -> None:
    build.Execute([volume_dir, 'RecoverLinks', '-save'])

    out = capsys.readouterr()
    assert '-recurse' in out.out + out.err
    assert _section_links(volume_dir) == ['0001']


def test_with_recurse_finds_the_section(volume_dir: str) -> None:
    build.Execute([volume_dir, 'RecoverLinks', '-recurse', '-save'])

    assert _section_links(volume_dir) == ['0001', '0002']


def test_help_says_when_recurse_is_needed() -> None:
    parser = build.BuildParserRoot()
    subparsers = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    help_text = ' '.join(a.help or '' for a in subparsers._choices_actions if a.dest == 'RecoverLinks')

    assert 'does not need to be run on the top-level volume directory' not in help_text
    assert '-recurse' in help_text
