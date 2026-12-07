"""TEMAlign's MissingMaskError says when a section's Assemble never finished.

Docs RC, prod-1.7.38: after a TEMBuild that stopped at Assemble on a damaged tile, TEMAlign failed with
"MissingMaskError: No Assemble mask ..." and nothing said why.
"""

from __future__ import annotations

import os
import shutil
import tempfile

import nornir_imageregistration
import numpy as np
import pytest
from nornir_buildmanager.exceptions import MissingMaskError
from nornir_buildmanager.operations import block
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    SectionNode,
    VolumeManager,
)


@pytest.fixture
def volume_dir():
    parent = os.environ.get('TESTOUTPUTPATH') or None
    path = tempfile.mkdtemp(prefix='nornir-unfinished-assemble-', dir=parent)
    yield path
    shutil.rmtree(path, ignore_errors=True)


def _filter_with_image(volume_dir: str, mask_levels: list[int]) -> FilterNode:
    """Section 695's Leveled filter with a level-64 image, and a Mask filter with images at ``mask_levels``."""
    volume = VolumeManager.Load(volume_dir, Create=True)
    (_, blk) = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    (_, section) = blk.UpdateOrAddChildByAttrib(SectionNode.Create(695), 'Number')
    (_, channel) = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    (_, filter_node) = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Leveled'), 'Name')
    image = filter_node.Imageset.GetOrCreateImage(64, Path='0695_TEM_Leveled.png', GenerateData=False)
    nornir_imageregistration.SaveImage(image.FullPath, np.full((16, 16), 0.5, dtype=np.float32), bpp=8)
    if mask_levels:
        (_, mask_filter) = filter_node.GetOrCreateMaskFilter()
        for level in mask_levels:
            mask = mask_filter.Imageset.GetOrCreateImage(level, Path='0695_TEM_Mask.png', GenerateData=False)
            nornir_imageregistration.SaveImage(mask.FullPath, np.ones((16, 16), dtype=np.float32), bpp=8)
    VolumeManager.Save(volume)
    return filter_node


def test_section_never_assembled_says_so(volume_dir: str) -> None:
    filter_node = _filter_with_image(volume_dir, mask_levels=[])
    with pytest.raises(MissingMaskError) as excinfo:
        block.GetOrCreateRegistrationImageNodes(filter_node, 64, get_mask=True)
    message = str(excinfo.value)
    assert 'Section 695' in message
    assert 'Assemble did not finish' in message
    assert 're-run TEMBuild' in message


def test_mask_missing_one_level_only_gets_no_assemble_hint(volume_dir: str) -> None:
    """A mask that exists at another (coarser) level was assembled: the hint would mislead, so it is left out."""
    filter_node = _filter_with_image(volume_dir, mask_levels=[128])
    with pytest.raises(MissingMaskError) as excinfo:
        block.GetOrCreateRegistrationImageNodes(filter_node, 64, get_mask=True)
    assert 'Assemble did not finish' not in str(excinfo.value)
