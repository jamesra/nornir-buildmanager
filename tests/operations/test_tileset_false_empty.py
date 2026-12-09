"""A tileset is cleaned as empty only when its level-1 folder stays empty over several scans.

RC1_Crush on storage2 (1.7.40 to 1.7.46): AssembleTiles logged "Tileset empty" and deleted the full, served tilesets of
sections 100, 177, 197 and 225 (4 of 252 sections), and section 227's was left broken when its rebuild was killed. One
scan of the level-1 folder found no tile; a CIFS listing can come back empty or ENOENT for a moment.
"""
from __future__ import annotations

import errno
import logging
import os
import shutil
import tempfile
from collections.abc import Iterator
from unittest import mock

import pytest
from nornir_buildmanager.operations import tile
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    LevelNode,
    SectionNode,
    TilesetNode,
    TransformNode,
    VolumeManager,
    fs_checks,
)

_TILE = (256, 256)


class _StopAtLevelOneBuild(Exception):
    """Raised where level 001 would be assembled, so the test needs no images."""


@pytest.fixture
def no_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fs_checks, 'EMPTY_CONFIRM_DELAYS_S', (0.0, 0.0))


@pytest.fixture
def current_tileset() -> Iterator[tuple[FilterNode, TransformNode, str]]:
    """A current tileset (newer than its transform, right tile size) with a level-1 folder on disk."""
    base = tempfile.mkdtemp(prefix='nornir_tileset_false_empty_')
    volume = VolumeManager.Load(os.path.join(base, 'vol'), Create=True)
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('Block'), 'Name')
    _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(1), 'Number')
    _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    _, filter_node = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Quantized'), 'Name')
    _, transform = channel.UpdateOrAddChildByAttrib(
        TransformNode.Create('Grid', 'Mosaic', Path='Grid.mosaic', attrib={'Checksum': 'grid'}), 'Name')
    transform.attrib['CreationDate'] = '2026-01-01 00:00:00+00:00'
    _, tileset = filter_node.UpdateOrAddChildByAttrib(TilesetNode.Create(), 'Path')
    tileset.attrib.update({'CreationDate': '2026-06-01 00:00:00+00:00', 'TileXDim': '256', 'TileYDim': '256'})
    _, level = tileset.UpdateOrAddChildByAttrib(LevelNode.Create(Level=1), 'Downsample')
    os.makedirs(level.FullPath, exist_ok=True)
    yield filter_node, transform, level.FullPath
    shutil.rmtree(base, ignore_errors=True)


def _assemble_with_false_empty_scan(filter_node: FilterNode, transform: TransformNode) -> mock.Mock:
    """Run AssembleTilesetNumpy with the first-tile scan finding nothing; return the Clean spy.

    Clean is only spied on, so the level-1 node stays and the level-1 build is skipped either way.
    """
    pyramid = mock.Mock()
    pyramid.FindParent.return_value = filter_node
    with mock.patch.object(TilesetNode, 'GetTileAtLevel', return_value=None), \
            mock.patch.object(TilesetNode, 'Clean', autospec=True) as clean, \
            mock.patch.object(tile, '_cap_cupy_pool_for_assembly', side_effect=_StopAtLevelOneBuild):
        try:
            tile.AssembleTilesetNumpy({}, filter_node, pyramid, transform, _TILE, Logger=logging.getLogger(__name__))
        except _StopAtLevelOneBuild:
            pass
    return clean


def test_a_tileset_with_files_is_kept_when_one_scan_finds_no_tile(current_tileset, no_waits):
    filter_node, transform, level_dir = current_tileset
    with open(os.path.join(level_dir, 'Quantized_X000_Y000.png'), 'wb') as f:
        f.write(b'tile')
    _assemble_with_false_empty_scan(filter_node, transform).assert_not_called()


def test_an_empty_level_folder_still_cleans_the_tileset(current_tileset, no_waits):
    filter_node, transform, _ = current_tileset
    clean = _assemble_with_false_empty_scan(filter_node, transform)
    clean.assert_called_once()
    assert clean.call_args.args[1] == 'Tileset empty'


class TestFolderIsConfirmedEmpty:

    def test_files_on_a_rescan_mean_not_empty(self, tmp_path):
        """The first listing comes back empty, as on storage2; the rescan sees the tile."""
        (tmp_path / 'tile.png').write_bytes(b'x')
        real_scandir = os.scandir
        scans = []

        def scandir(path):
            scans.append(path)
            return real_scandir(tempfile.mkdtemp(dir=tmp_path.parent)) if len(scans) == 1 else real_scandir(path)

        waits: list[float] = []
        with mock.patch.object(fs_checks.os, 'scandir', scandir):
            assert not fs_checks.folder_is_confirmed_empty(str(tmp_path), delays_s=(2.0, 10.0), sleep=waits.append)
        assert waits == [2.0]

    def test_enoent_then_files_mean_not_empty(self, tmp_path):
        (tmp_path / 'tile.png').write_bytes(b'x')
        real_scandir = os.scandir
        scans = []

        def scandir(path):
            scans.append(path)
            if len(scans) == 1:
                raise FileNotFoundError(errno.ENOENT, 'No such file or directory', path)
            return real_scandir(path)

        with mock.patch.object(fs_checks.os, 'scandir', scandir):
            assert not fs_checks.folder_is_confirmed_empty(str(tmp_path), delays_s=(1.0,), sleep=lambda s: None)

    def test_empty_or_missing_on_every_scan_is_empty(self, tmp_path):
        waits: list[float] = []
        assert fs_checks.folder_is_confirmed_empty(str(tmp_path), delays_s=(2.0, 10.0, 30.0), sleep=waits.append)
        assert waits == [2.0, 10.0, 30.0]
        assert fs_checks.folder_is_confirmed_empty(str(tmp_path / 'missing'), delays_s=(1.0,), sleep=lambda s: None)
