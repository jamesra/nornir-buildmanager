"""RemoveStosGroup fails loudly when the named group does not exist.

Docs RC (2026-12-06): -Downsample defaults to 1, so ``RemoveStosGroup -StosGroup Grid`` looked for Grid1, printed
"Stos group Grid1 did not exist" and exited 0.
"""
from __future__ import annotations

import os
from typing import cast

import pytest

from nornir_buildmanager import build
from nornir_buildmanager.exceptions import NornirUserException
from nornir_buildmanager.volumemanager import (
    BlockNode,
    VolumeManager,
    XContainerElementWrapper,
)


def _make_volume(base: str) -> str:
    """A volume whose TEM block holds stos group Grid16 at downsample 16."""
    path = os.path.join(base, 'vol')
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    block.GetOrCreateStosGroup('Grid16', 16)
    VolumeManager.Save(volume)
    return path


def _group_names(volume_dir: str) -> set[str]:
    volume = VolumeManager.Load(volume_dir)
    return {sg.Name for sg in volume.find('Block').StosGroups}


def test_missing_group_raises_and_lists_existing_groups(tmp_path) -> None:
    volume_dir = _make_volume(str(tmp_path))

    with pytest.raises(NornirUserException) as excinfo:
        build.Execute([volume_dir, '-debug', 'RemoveStosGroup', '-StosGroup', 'Grid'])

    message = str(excinfo.value)
    assert 'Grid1 ' in message
    assert 'Grid16 (-Downsample 16)' in message
    assert _group_names(volume_dir) == {'Grid16'}


def test_existing_group_is_removed(tmp_path) -> None:
    volume_dir = _make_volume(str(tmp_path))

    build.Execute([volume_dir, '-debug', 'RemoveStosGroup', '-StosGroup', 'Grid', '-Downsample', '16'])

    assert _group_names(volume_dir) == set()
