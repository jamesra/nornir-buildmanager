"""RemoveChannelChildNode lock checks, and the lock flags of the pipelines that call it or set locks.

Docs RC review 2026-12-06: the function looked up the channel's lock instead of the filter's, raised UnboundLocalError
for a FilterNode, and logged an error for a transform directly under a channel. RemoveTransform's -IgnoreLock was a
required store_true flag, so every run ignored locks, and SetMosaicLock validated (and could delete) the transforms it
was asked to lock.
"""
from __future__ import annotations

import os
from xml.etree import ElementTree as ETree

import nornir_buildmanager
from nornir_buildmanager import argparsexml
from nornir_buildmanager.operations import general
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    ImageNode,
    ImageSetNode,
    SectionNode,
    TransformNode,
    VolumeManager,
)

PIPELINES_XML: str = os.path.join(os.path.dirname(nornir_buildmanager.__file__), 'config', 'Pipelines.xml')


def _channel(tmp_path) -> ChannelNode:
    """Build an empty volume with one section and channel under ``tmp_path``."""
    volume = VolumeManager.Load(str(tmp_path / 'volume'), Create=True)
    (_, block) = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    (_, section) = block.UpdateOrAddChildByAttrib(SectionNode.Create(1), 'Number')
    (_, channel) = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    return channel


def _filter(channel: ChannelNode, locked: bool) -> FilterNode:
    (_, filter_node) = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Raw8'), 'Name')
    filter_node.Locked = locked
    return filter_node


def _image_in_filter(filter_node: FilterNode) -> ImageNode:
    """An image node inside the filter's ImageSet; its file does not need to exist for the lock check."""
    imageset = ImageSetNode.Create()
    filter_node.append(imageset)
    image = ImageNode.Create('001.png')
    imageset.append(image)
    return image


def _transform(channel: ChannelNode, locked: bool = False) -> TransformNode:
    transform = TransformNode.Create(Name='Grid', Type='Grid', Path='Grid.mosaic')
    channel.append(transform)
    transform.Locked = locked
    return transform


class TestRemoveChannelChildNode:
    def test_filter_node_unlocked_is_removed(self, tmp_path):
        channel = _channel(tmp_path)
        filter_node = _filter(channel, locked=False)
        assert general.RemoveChannelChildNode(filter_node, IgnoreLock=False) is channel
        assert channel.GetFilter('Raw8') is None

    def test_filter_node_locked_is_kept(self, tmp_path):
        channel = _channel(tmp_path)
        filter_node = _filter(channel, locked=True)
        assert general.RemoveChannelChildNode(filter_node, IgnoreLock=False) is None
        assert channel.GetFilter('Raw8') is filter_node

    def test_child_of_locked_filter_is_kept(self, tmp_path):
        channel = _channel(tmp_path)
        image = _image_in_filter(_filter(channel, locked=True))
        parent = image.Parent
        assert general.RemoveChannelChildNode(image, IgnoreLock=False) is None
        assert image in list(parent)

    def test_child_of_locked_filter_is_removed_with_ignore_lock(self, tmp_path):
        channel = _channel(tmp_path)
        image = _image_in_filter(_filter(channel, locked=True))
        parent = image.Parent
        assert general.RemoveChannelChildNode(image, IgnoreLock=True) is parent
        assert image not in list(parent)

    def test_child_of_unlocked_filter_is_removed(self, tmp_path):
        channel = _channel(tmp_path)
        image = _image_in_filter(_filter(channel, locked=False))
        parent = image.Parent
        assert general.RemoveChannelChildNode(image, IgnoreLock=False) is parent
        assert image not in list(parent)

    def test_transform_under_channel_is_removed_without_error(self, tmp_path, monkeypatch):
        channel = _channel(tmp_path)
        _filter(channel, locked=True)  # a locked sibling filter does not protect the transform
        transform = _transform(channel)
        errors: list[str] = []
        monkeypatch.setattr(general.prettyoutput, 'LogErr', lambda *a, **k: errors.append(str(a)))
        assert general.RemoveChannelChildNode(transform, IgnoreLock=False) is channel
        assert channel.GetTransform('Grid') is None
        assert errors == []

    def test_locked_transform_is_kept(self, tmp_path):
        channel = _channel(tmp_path)
        transform = _transform(channel, locked=True)
        assert general.RemoveChannelChildNode(transform, IgnoreLock=False) is None
        assert channel.GetTransform('Grid') is transform


def _pipeline(name: str) -> ETree.Element:
    pipeline = ETree.parse(PIPELINES_XML).getroot().find(f".//Pipeline[@Name='{name}']")
    assert pipeline is not None, name
    return pipeline


class TestLockPipelinesXml:
    def test_remove_transform_ignore_lock_is_optional(self):
        arg = _pipeline('RemoveTransform').find("Arguments/Argument[@flag='-IgnoreLock']")
        assert arg is not None
        assert arg.get('action') == 'store_true'
        assert arg.get('required') == 'False'

    def test_remove_transform_respects_locks_by_default(self):
        parser = argparsexml.CreateOrExtendParserForArguments(_pipeline('RemoveTransform').findall('Arguments/Argument'))
        assert parser.parse_args(['-Sections', '1', '-Transform', 'Grid']).IgnoreLock is False
        assert parser.parse_args(['-Sections', '1', '-Transform', 'Grid', '-IgnoreLock']).IgnoreLock is True

    def test_set_mosaic_lock_does_not_validate_transforms(self):
        for name in ('SetMosaicLock', 'SetTransformLock'):
            iterate = _pipeline(name).find(".//Iterate[@VariableName='TransformNode']")
            assert iterate is not None, name
            assert iterate.get('Validate') == 'False', name
