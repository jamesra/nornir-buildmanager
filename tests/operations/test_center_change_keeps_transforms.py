"""A center change rebuilds what depends on it once, and Cleanup keeps every current transform.

Docs RC, prod-1.7.35 (2026-12-07), sections 690-698 after -Center 694 -> 695: once a section mapping held transforms
to two control sections, the input-transform check compared each element with the first transform of its input
type in that mapping. Every run cleaned the second transform's overlay, diff and warped images, Cleanup deleted
Grid16/695-696 and the new slice-to-volume transforms, and SliceToVolumeLinear1 kept pairs SliceToVolume had replaced.
"""
from __future__ import annotations

import hashlib
import os
from typing import cast

import nornir_imageregistration
import numpy as np
import pytest
from nornir_imageregistration import mosaic
from nornir_imageregistration.files import stosfile
from nornir_imageregistration.grid_subdivision import ITKGridDivision
from nornir_imageregistration.transforms.gridwithrbffallback import GridWithRBFFallback

from nornir_buildmanager import build
from nornir_buildmanager.operations import block as block_ops
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    ImageNode,
    SectionNode,
    StosGroupNode,
    TransformNode,
    VolumeManager,
    XContainerElementWrapper,
)

SLICE_TO_VOLUME = ['SliceToVolume', '-InputGroup', 'Grid', '-Downsample', '16', '-OutputGroup', 'SliceToVolume',
                   '-InputMap', 'FinalStosMap', '-NoLinearBlend']
LINEARIZE = ['LinearizeVolume', '-InputGroup', 'SliceToVolume', '-InputDownsample', '16',
             '-OutputGroup', 'SliceToVolumeLinear', '-workers', '1']
MOSAIC_TO_VOLUME = ['MosaicToVolume', '-InputDownsample', '16']
OLD_PAIRS = [(1, 2), (3, 2), (4, 3), (5, 4)]  # (mapped, control), center 2
NEW_PAIRS = [(1, 2), (2, 3), (3, 4), (5, 4)]  # center 4: 3 now has controls 2 (old) and 4 (new)


def _write_stos(path: str, shift: float) -> None:
    """Write a small mesh .stos; ``shift`` makes the file differ per registration run."""
    points = np.array([[0, 0, 0, 0], [0, 1000, 0, 1100], [1000, 0, 1050, 0], [1000, 1000, 1100, 1080],
                       [500, 500, 520 + shift, 550]], float)
    stos = stosfile.StosFile.Create('control.png', 'mapped.png',
                                    nornir_imageregistration.transforms.MeshWithRBFFallback(points))
    stos.ControlImageDim = [1.0, 1.0, 1100, 1100]
    stos.MappedImageDim = [1.0, 1.0, 1100, 1100]
    stos.Save(path)


def _add(group: StosGroupNode, mapped: int, control: int, transform_type: str,
         input_node: TransformNode | None, shift: float) -> TransformNode:
    """Add a transform as the registration stages record it, with its overlay image as AssembleStosOverlays does."""
    path = StosGroupNode.GenerateStosFilenameFromParts(mapped, control, 'TEM', 'Leveled', 'TEM', 'Leveled')
    node = TransformNode.Create(str(control), transform_type, path, {
        'ControlSectionNumber': str(control), 'MappedSectionNumber': str(mapped),
        'ControlChannelName': 'TEM', 'ControlFilterName': 'Leveled',
        'MappedChannelName': 'TEM', 'MappedFilterName': 'Leveled'})
    _, mapping = group.GetOrCreateSectionMapping(mapped)
    mapping.append(node)
    os.makedirs(os.path.dirname(node.FullPath), exist_ok=True)
    _write_stos(node.FullPath, shift)
    node.ResetChecksum()
    if input_node is not None:
        node.SetTransform(input_node)

    overlay = ImageNode.Create('overlay_' + os.path.splitext(path)[0] + '.png')
    mapping.append(overlay)
    with open(overlay.FullPath, 'wb') as f:
        f.write(b'\0' * 64)
    overlay.Type = 'Overlay_' + transform_type
    overlay.SetTransform(node)
    return node


def _add_mosaic(channel: ChannelNode, number: int) -> None:
    """Give ``channel`` a one-tile Grid mosaic, offset per section so each file differs."""
    tile_grid = GridWithRBFFallback(ITKGridDivision(
        source_shape=(100, 100), cell_size=(32, 32), grid_spacing=(32, 32),
        transform=nornir_imageregistration.transforms.Rigid(target_offset=(10.0 * number, 5.0 * number))))
    node = TransformNode.Create('Grid', 'Grid', 'Grid.mosaic')
    channel.AddChild(node)
    os.makedirs(os.path.dirname(node.FullPath), exist_ok=True)
    mosaic.Mosaic({'tile.png': tile_grid}).ToMosaicFile().Save(node.FullPath)
    node.ResetChecksum()


def _register(block: BlockNode, pairs: list[tuple[int, int]], shift: float) -> None:
    """Record StosBrute64 -> Grid32 -> Grid16 transforms for ``pairs``."""
    _, brute = block.GetOrCreateStosGroup('StosBrute64', 64)
    _, grid32 = block.GetOrCreateStosGroup('Grid32', 32)
    _, grid16 = block.GetOrCreateStosGroup('Grid16', 16)
    for mapped, control in pairs:
        brute_node = _add(brute, mapped, control, 'Brute', None, shift)
        grid32_node = _add(grid32, mapped, control, 'Grid', brute_node, shift)
        _add(grid16, mapped, control, 'Grid', grid32_node, shift)


def _set_map(block: BlockNode, center: int, pairs: list[tuple[int, int]]) -> None:
    block.RemoveStosMap(map_name='FinalStosMap')
    stos_map = block.GetOrCreateStosMap('FinalStosMap')
    for mapped, control in pairs:
        stos_map.AddMapping(control, mapped)
    stos_map.CenterSection = center


def _run(volume_dir: str, *args: str) -> None:
    build.Execute([volume_dir, '-debug', *args])


def _stages(volume_dir: str) -> None:
    _run(volume_dir, *SLICE_TO_VOLUME)
    _run(volume_dir, *LINEARIZE)


def _pairs(volume_dir: str, group: str) -> set[str]:
    """``T<mapped>-<control>`` for each transform and ``I<file>`` for each image recorded in ``group``."""
    volume = VolumeManager.Load(volume_dir)
    group_node = volume.find(f"Block/StosGroup[@Name='{group}']")
    result = set()
    for mapping in group_node.findall('SectionMappings'):
        result |= {f'T{t.MappedSectionNumber}-{t.ControlSectionNumber}' for t in mapping.findall('Transform')}
        result |= {f'I{i.Path}' for i in mapping.findall('Image')}
    return result


def _files(volume_dir: str, group: str) -> dict[str, tuple[str, int]]:
    """sha256 and mtime of each .stos in ``group``'s folder."""
    folder = os.path.join(volume_dir, 'TEM', group)
    result = {}
    for name in sorted(os.listdir(folder)):
        if name.endswith('.stos'):
            path = os.path.join(folder, name)
            with open(path, 'rb') as f:
                result[name] = (hashlib.sha256(f.read()).hexdigest(), os.stat(path).st_mtime_ns)
    return result


def _create_volume(path: str, mosaics: bool = False) -> None:
    """Sections 1-5 registered with center 2; with ``mosaics``, each section's channel has a Grid mosaic."""
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    for number in (1, 2, 3, 4, 5):
        _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(number), 'Number')
        _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
        channel.UpdateOrAddChildByAttrib(FilterNode.Create('Leveled'), 'Name')
        if mosaics:
            _add_mosaic(channel, number)
    _register(block, OLD_PAIRS, 0)
    _set_map(block, 2, OLD_PAIRS)
    VolumeManager.Save(volume)


def _move_center(path: str, center: int, pairs: list[tuple[int, int]]) -> None:
    """Register the pairs center 4 needs (AlignSections and refine) and save the map with ``center``."""
    volume = VolumeManager.Load(path)
    block = volume.find('Block')
    if center == 4:
        _register(block, [(2, 3), (3, 4)], 7)
    _set_map(block, center, pairs)
    VolumeManager.Save(volume)


@pytest.fixture
def volume_dir(tmp_path) -> str:
    """Sections 1-5 registered and built with center 2, then registered again for center 4."""
    path = os.path.join(str(tmp_path), 'vol')
    _create_volume(path)
    _stages(path)
    _move_center(path, 4, NEW_PAIRS)
    return path


def test_center_change_rebuilds_once_and_cleanup_keeps_current_transforms(volume_dir: str) -> None:
    registered = {group: _pairs(volume_dir, group) for group in ('StosBrute64', 'Grid32', 'Grid16')}
    assert {'T3-2', 'T3-4'} <= registered['Grid16']

    _stages(volume_dir)
    slice_to_volume = _pairs(volume_dir, 'SliceToVolume16')
    # The transforms to the old center (1-2, 3-2, 4-2, 5-2) are gone, and the linearized group follows.
    assert slice_to_volume == {'T1-4', 'T2-4', 'T3-4', 'T5-4'}
    assert _pairs(volume_dir, 'SliceToVolumeLinear16') == slice_to_volume
    built = {group: _files(volume_dir, group) for group in ('SliceToVolume16', 'SliceToVolumeLinear16')}
    assert set(built['SliceToVolume16']) == set(built['SliceToVolumeLinear16']) == {
        StosGroupNode.GenerateStosFilenameFromParts(mapped, 4, 'TEM', 'Leveled', 'TEM', 'Leveled')
        for mapped in (1, 2, 3, 5)}

    _run(volume_dir, 'CleanupStos')
    _run(volume_dir, 'Cleanup')
    for group, recorded in registered.items():
        assert _pairs(volume_dir, group) == recorded, group
    assert _pairs(volume_dir, 'SliceToVolume16') == slice_to_volume
    assert _pairs(volume_dir, 'SliceToVolumeLinear16') == slice_to_volume

    # A second rerun, after Cleanup, rewrites nothing.
    _stages(volume_dir)
    assert {group: _files(volume_dir, group) for group in built} == built
    for group, recorded in registered.items():
        assert _pairs(volume_dir, group) == recorded, group


def test_image_of_changed_transform_is_still_invalid(volume_dir: str) -> None:
    """The input check still finds a real change: the overlay of a rewritten transform is invalid."""
    volume = VolumeManager.Load(volume_dir)
    mapping = volume.find("Block/StosGroup[@Name='Grid16']/SectionMappings[@MappedSectionNumber='3']")
    transform = next(t for t in mapping.findall('Transform') if t.ControlSectionNumber == 4)
    overlay = next(i for i in mapping.findall('Image') if i.Path.startswith('overlay_3-4'))
    sibling_overlay = next(i for i in mapping.findall('Image') if i.Path.startswith('overlay_3-2'))
    assert overlay.InputTransformIsValid()[0]
    assert sibling_overlay.InputTransformIsValid()[0]

    _write_stos(transform.FullPath, shift=50)
    transform.ResetChecksum()
    assert not overlay.InputTransformIsValid()[0]
    assert sibling_overlay.InputTransformIsValid()[0]


def test_center_change_keeps_locked_slice_to_volume_transform(volume_dir: str) -> None:
    """A locked transform to the old center is kept; the rest are replaced."""
    volume = VolumeManager.Load(volume_dir)
    mapping = volume.find("Block/StosGroup[@Name='SliceToVolume16']/SectionMappings[@MappedSectionNumber='3']")
    next(t for t in mapping.findall('Transform') if t.ControlSectionNumber == 2).Locked = True
    VolumeManager.Save(volume)

    _run(volume_dir, *SLICE_TO_VOLUME)
    assert _pairs(volume_dir, 'SliceToVolume16') == {'T1-4', 'T2-4', 'T3-2', 'T3-4', 'T5-4'}


def test_scale_and_linear_keep_slice_to_slice_outputs(volume_dir: str) -> None:
    """A slice-to-slice output group can hold pairs another stage wrote; the output cleanup leaves them alone."""
    volume = VolumeManager.Load(volume_dir)
    block = volume.find('Block')
    grid16 = block.find("StosGroup[@Name='Grid16']")
    _, grid1 = block.GetOrCreateStosGroup('Grid1', 1)
    _add(grid1, 3, 2, 'Grid', None, 0)  # e.g. refined at downsample 1; Grid16 maps 3 to 2 and 4
    _add(grid1, 1, 5, 'Grid', None, 0)  # a control Grid16 does not have for section 1
    assert not block_ops._clean_outputs_without_input('ScaleStosGroup', grid16, grid1)
    assert _pairs_in(grid1) == {'T3-2', 'T1-5'}


def _volume_mosaics(volume_dir: str) -> dict[int, dict[str, bytes]]:
    """Per section, the bytes of its Grid mosaic and its ChannelToVolume outputs."""
    result = {}
    for number in (1, 2, 3, 4, 5):
        folder = os.path.join(volume_dir, 'TEM', f'{number:04d}', 'TEM')
        result[number] = {}
        for name in ('Grid.mosaic', 'ChannelToVolume_Untranslated.mosaic', 'ChannelToVolume.mosaic'):
            with open(os.path.join(folder, name), 'rb') as f:
                result[number][name] = f.read()
    return result


def _center_mosaic_is_its_own(volume_dir: str, center: int) -> dict[int, dict[str, bytes]]:
    """Run SliceToVolume and MosaicToVolume; the center's untranslated volume mosaic is a copy of its own."""
    _run(volume_dir, *SLICE_TO_VOLUME)
    _run(volume_dir, *MOSAIC_TO_VOLUME)
    built = _volume_mosaics(volume_dir)
    assert built[center]['ChannelToVolume_Untranslated.mosaic'] == built[center]['Grid.mosaic'], center
    for number in set(built) - {center}:
        assert built[number]['ChannelToVolume_Untranslated.mosaic'] != built[number]['Grid.mosaic'], number
    return built


def test_center_change_copies_new_center_mosaic(tmp_path) -> None:
    """After a center change the new center's volume mosaic is its own mosaic, not one built in the old frame.

    Docs RC, prod-1.7.36 (2026-12-07), sections 690-698: after -Center 694 -> 696, section 696 kept the
    ChannelToVolume mosaic composed with its old transform to 695; on the move back 694 was off by 5.75 grey levels.
    The center still had a section mapping in SliceToVolume16 from when it was mapped, so no transform matched it
    and its old output was never rebuilt.
    """
    path = os.path.join(str(tmp_path), 'vol')
    _create_volume(path, mosaics=True)
    _center_mosaic_is_its_own(path, 2)

    _move_center(path, 4, NEW_PAIRS)
    _center_mosaic_is_its_own(path, 4)

    _move_center(path, 2, OLD_PAIRS)
    _center_mosaic_is_its_own(path, 2)

    # The outputs, deleted by hand, are built again.
    for number in (1, 2, 3, 4, 5):
        for name in ('ChannelToVolume_Untranslated.mosaic', 'ChannelToVolume.mosaic'):
            os.remove(os.path.join(path, 'TEM', f'{number:04d}', 'TEM', name))
    _center_mosaic_is_its_own(path, 2)


def _pairs_in(group: StosGroupNode) -> set[str]:
    return {f'T{t.MappedSectionNumber}-{t.ControlSectionNumber}'
            for mapping in group.findall('SectionMappings') for t in mapping.findall('Transform')}
