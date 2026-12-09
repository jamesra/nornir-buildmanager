"""A folder the share cannot read for a moment is retried, and is never read as missing or empty.

RC2-v2 on storage2 (2026-12-08): ImportIDoc of sections 1337 and 1381 failed when ``XContainerElementWrapper.IsValid``
scanned another section's channel folder and the CIFS share answered EAGAIN once. ``os.path.isdir`` and
``os.path.exists`` read such an error as "missing", and ``CleanIfInvalid`` then deletes the node and its files.
"""

from __future__ import annotations

import errno
import functools
import os
import shutil
import stat
import tempfile
from collections.abc import Callable, Iterator

import nornir_shared.files
import pytest
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    LevelNode,
    SectionNode,
    TilePyramidNode,
    VolumeManager,
    xcontainerelementwrapper,
)


@pytest.fixture
def volume_dir() -> Iterator[str]:
    path = tempfile.mkdtemp(prefix='nornir-isvalid-read-')
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def delays(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Retry waits requested by ``retry_transient_read``, which here does not sleep."""
    waits: list[float] = []
    monkeypatch.setattr(nornir_shared.files, 'retry_transient_read',
                        functools.partial(nornir_shared.files.retry_transient_read, sleep=waits.append))
    return waits


def _flaky(real: Callable, path: str, failures: int, calls: list[str]) -> Callable:
    """*real* (``os.scandir`` or ``os.stat``), raising EAGAIN for *path* the first *failures* times."""

    def call(target, *args, **kwargs):
        if os.fspath(target) == path:
            calls.append(path)
            if len(calls) <= failures:
                raise BlockingIOError(errno.EAGAIN, os.strerror(errno.EAGAIN), path)
        return real(target, *args, **kwargs)

    return call


def _isdir_as_on_linux(path: str) -> bool:
    """``os.path.isdir`` as Linux runs it (``genericpath``): ``os.stat``, with any OSError read as False.

    Windows uses ``nt._path_isdir``, which a patched ``os.stat`` does not reach.
    """
    try:
        return stat.S_ISDIR(os.stat(path).st_mode)
    except (OSError, ValueError):
        return False


def _channel(volume_dir: str) -> tuple[SectionNode, ChannelNode]:
    """Section 360 with a TEM channel whose folder holds a file: a valid channel."""
    volume = VolumeManager.Load(volume_dir, Create=True)
    assert volume is not None
    (_, block) = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    (_, section) = block.UpdateOrAddChildByAttrib(SectionNode.Create(360), 'Number')
    (_, channel) = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    os.makedirs(channel.FullPath, exist_ok=True)
    with open(os.path.join(channel.FullPath, 'data.txt'), 'w') as f:
        f.write('kept')
    VolumeManager.Save(volume)
    return section, channel


def test_eagain_scanning_a_container_is_retried(volume_dir: str, delays: list[float],
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    section, channel = _channel(volume_dir)
    calls: list[str] = []
    monkeypatch.setattr(os, 'scandir', _flaky(os.scandir, channel.FullPath, 2, calls))

    (cleaned, _) = channel.CleanIfInvalid()

    assert cleaned is False
    assert len(calls) == 3
    assert len(delays) == 2
    assert channel in list(section)
    assert os.path.isfile(os.path.join(channel.FullPath, 'data.txt'))


def test_persistent_eagain_scanning_a_container_propagates_and_cleans_nothing(
        volume_dir: str, delays: list[float], monkeypatch: pytest.MonkeyPatch) -> None:
    section, channel = _channel(volume_dir)
    calls: list[str] = []
    monkeypatch.setattr(os, 'scandir', _flaky(os.scandir, channel.FullPath, 1000, calls))

    with pytest.raises(BlockingIOError):
        channel.CleanIfInvalid()

    assert len(calls) == nornir_shared.files.READ_RETRY_ATTEMPTS
    assert channel in list(section)
    assert os.path.isfile(os.path.join(channel.FullPath, 'data.txt'))


def test_eagain_validating_a_linked_section_on_load_is_retried(volume_dir: str, delays: list[float],
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    """The failing stack: loading a block's section links validates each section's channel folder."""
    channel_path = _channel(volume_dir)[1].FullPath
    volume = VolumeManager.Load(volume_dir, UseCache=False)
    assert volume is not None
    block = volume.find('Block')
    assert block is not None
    calls: list[str] = []
    monkeypatch.setattr(os, 'scandir', _flaky(os.scandir, channel_path, 2, calls))

    section = block.find("Section[@Number='360']")
    assert section is not None
    channels = list(section.findall('Channel'))

    assert [c.FullPath for c in channels] == [channel_path]
    assert len(calls) >= 3
    assert os.path.isfile(os.path.join(channel_path, 'data.txt'))


def test_level_whose_folder_cannot_be_read_is_not_cleaned(volume_dir: str, delays: list[float],
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    """``os.path.isdir`` read a failed stat as "Directory does not exist" and ``CleanIfInvalid`` removed the level."""
    _, channel = _channel(volume_dir)
    (_, filter_node) = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Raw8'), 'Name')
    filter_node.append(TilePyramidNode.Create(NumberOfTiles=1))
    pyramid = filter_node.TilePyramid
    (_, level) = pyramid.UpdateOrAddChildByAttrib(LevelNode.Create(2), 'Downsample')
    os.makedirs(level.FullPath, exist_ok=True)
    tile = os.path.join(level.FullPath, '000.png')
    with open(tile, 'wb') as f:
        f.write(b'tile')
    calls: list[str] = []
    monkeypatch.setattr(os, 'stat', _flaky(os.stat, level.FullPath, 1000, calls))
    monkeypatch.setattr(os.path, 'isdir', _isdir_as_on_linux)

    with pytest.raises(BlockingIOError):
        level.CleanIfInvalid()

    monkeypatch.undo()
    assert level in list(pyramid)
    assert os.path.isfile(tile)


def test_unreadable_link_folder_counts_as_holding_something(volume_dir: str, delays: list[float],
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """A link whose VolumeData.xml failed to load is dropped only when its folder is really gone or empty."""
    _, channel = _channel(volume_dir)
    calls: list[str] = []
    monkeypatch.setattr(os, 'scandir', _flaky(os.scandir, channel.FullPath, 1000, calls))

    assert xcontainerelementwrapper._folder_holds_anything(channel.FullPath) is True
    assert len(calls) == nornir_shared.files.READ_RETRY_ATTEMPTS
    assert xcontainerelementwrapper._folder_holds_anything(os.path.join(volume_dir, 'missing')) is False
