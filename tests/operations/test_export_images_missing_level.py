"""ExportImages (reporting.CopyImage) fails when the requested level of an assembled image does not exist.

Docs RC, prod-1.7.36: ``ExportImages -Channels Registered -Filters Leveled -Downsample 8`` on a volume assembled
only at 32 logged a warning per section, exported nothing, and exited 0.
"""

from __future__ import annotations

import os
import shutil
import tempfile

import nornir_imageregistration
import numpy as np
import pytest

from nornir_buildmanager.exceptions import NornirUserException
from nornir_buildmanager.operations import reporting
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    SectionNode,
    VolumeManager,
)


@pytest.fixture
def volume_dir():
    path = tempfile.mkdtemp(prefix='nornir-export-images-')
    yield path
    shutil.rmtree(path, ignore_errors=True)


def _channel(volume_dir: str) -> ChannelNode:
    """Section 697 with a Registered_TEM channel; filters are added by the tests."""
    volume = VolumeManager.Load(volume_dir, Create=True)
    (_, block) = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    (_, section) = block.UpdateOrAddChildByAttrib(SectionNode.Create(697), 'Number')
    (_, channel) = section.UpdateOrAddChildByAttrib(ChannelNode.Create('Registered_TEM'), 'Name')
    return channel


def _assembled_filter(channel: ChannelNode, name: str, level: int) -> FilterNode:
    """A filter with an assembled image at ``level`` only, as Assemble -Downsample 32 leaves it."""
    (_, filter_node) = channel.UpdateOrAddChildByAttrib(FilterNode.Create(name), 'Name')
    image = filter_node.Imageset.GetOrCreateImage(level, Path=f'0697_TEM_{name}.png', GenerateData=False)
    nornir_imageregistration.SaveImage(image.FullPath, np.full((8, 8), 0.5, dtype=np.float32), bpp=8)
    return filter_node


def test_existing_level_is_copied(volume_dir: str) -> None:
    filter_node = _assembled_filter(_channel(volume_dir), 'Leveled', 32)
    out = os.path.join(volume_dir, 'out')
    reporting.CopyImage(filter_node, Downsample=32, OutputDir=out)
    assert os.listdir(out) == ['0697_TEM_Leveled.png']


def test_missing_level_of_an_assembled_filter_fails(volume_dir: str) -> None:
    """A finer level than any assembled cannot be made: the export fails naming section, filter and level."""
    filter_node = _assembled_filter(_channel(volume_dir), 'Leveled', 32)
    out = os.path.join(volume_dir, 'out')
    with pytest.raises(NornirUserException) as excinfo:
        reporting.CopyImage(filter_node, Downsample=8, OutputDir=out)
    message = str(excinfo.value)
    assert '697' in message
    assert 'Leveled' in message
    assert 'downsample 8' in message
    assert '32' in message  # the levels that do exist
    assert os.listdir(out) == []


def test_filter_never_assembled_is_skipped(volume_dir: str) -> None:
    """The default -Filters matches every filter; one with no assembled image at all is skipped, not an error."""
    channel = _channel(volume_dir)
    _assembled_filter(channel, 'Leveled', 32)
    (_, raw) = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Raw8'), 'Name')
    out = os.path.join(volume_dir, 'out')
    assert reporting.CopyImage(raw, Downsample=32, OutputDir=out) is None
    assert os.listdir(out) == []
    assert not raw.HasImageset  # skipping does not add an empty ImageSet to the filter
