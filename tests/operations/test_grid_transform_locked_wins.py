"""GridTransform keeps one output transform per name (q001169, James: locked-wins + reuse settings; q001263: replace).

``Mosaic -CellArea 512`` wrote ``Grid_Cel512_...`` beside the default ``Grid_Cel128_...`` because the settings are in
the file name, and the next default run refined the default one again even when the custom one was locked.
"""
from __future__ import annotations

import logging
import os
from types import SimpleNamespace
from typing import cast
from unittest import mock

import nornir_imageregistration
from nornir_buildmanager import build
from nornir_buildmanager.operations import registration
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    SectionNode,
    TransformNode,
    VolumeManager,
    XContainerElementWrapper,
)
from nornir_shared import misc

_MOSAIC = """format_version_number: 1
number_of_images: 1
pixel_spacing: 1
use_std_mask: 0
image:
000.png
Rigid2DTransform_double_2_2 vp 3 0 0 0 fp 2 0 0
"""

_DEFAULTS = {'MeshWidth': 8, 'MeshHeight': 8, 'Cell': 128, 'Threshold': 0.25, 'it': 10}
_CUSTOM_TYPE = '_Cel512_Mes8_Mes8_Thr0.25_it10_sp4'


class _FakeMosaic:
    """Stands in for the refined mosaic: writes the one-tile transform."""

    def SaveToMosaicFile(self, path: str) -> None:
        with open(path, 'w', newline='') as f:
            f.write(_MOSAIC)


def _write(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        f.write(_MOSAIC)


def _channel_with_custom_grid(tmp_path, locked: bool):
    """A channel with Translated_Prune and an up-to-date ``Grid`` refined with CellArea 512."""
    volume = cast(XContainerElementWrapper, VolumeManager.Load(str(tmp_path / 'vol'), Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    _, section = block.UpdateOrAddChildByAttrib(SectionNode.Create(691), 'Number')
    _, channel = section.UpdateOrAddChildByAttrib(ChannelNode.Create('TEM'), 'Name')
    _, filter_node = channel.UpdateOrAddChildByAttrib(FilterNode.Create('Quantized'), 'Name')
    translated = TransformNode.Create('Translated_Prune', 'Translated_Prune', 'Translated_Prune.mosaic')
    channel.append(translated)
    _write(translated.FullPath)
    translated.ResetChecksum()

    grid = TransformNode.Create('Grid', _CUSTOM_TYPE, 'Grid' + _CUSTOM_TYPE + '.mosaic')
    channel.append(grid)
    _write(grid.FullPath)
    grid.ResetChecksum()
    grid.SetTransform(translated)
    if locked:
        grid.Locked = True
    return channel, filter_node, translated


def _run(tmp_path, channel, filter_node, translated, **kwargs):
    """Run GridTransform with the default Mosaic settings; return the cell sizes RefineGridMosaic was called with."""
    diagnostics = SimpleNamespace(iterations_completed=1, converged=True,
                                  average_displacement_per_iteration=[0.1],
                                  max_displacement_per_iteration=[0.2])
    level = SimpleNamespace(Downsample=4, FullPath=str(tmp_path / 'level4'))
    with mock.patch.object(type(filter_node.TilePyramid), 'GetOrCreateLevel', return_value=[False, level]), \
            mock.patch.object(nornir_imageregistration, 'RefineGridMosaic',
                              return_value=(_FakeMosaic(), diagnostics)) as refine, \
            mock.patch.object(registration, 'TransformNodeToZeroOrigin'), \
            mock.patch.object(registration.prettyoutput, 'Log'):
        registration.GridTransform(dict(_DEFAULTS), translated, filter_node, 4, logging.getLogger(__name__),
                                   OutputTransform='Grid', **kwargs)
    return [call.kwargs['cell_size'] for call in refine.call_args_list]


def _grid_types(channel) -> list[str]:
    return [t.Type for t in channel.findall("Transform[@Name='Grid']")]


def test_settings_round_trip_through_type() -> None:
    settings = dict(_DEFAULTS, Cell=512, sp=4)
    mangled = misc.GenNameFromDict(settings)
    assert mangled == _CUSTOM_TYPE
    assert registration._SettingsFromType(mangled, settings.keys()) == settings


def test_settings_from_type_rejects_other_layouts() -> None:
    keys = dict(_DEFAULTS, sp=4).keys()
    assert registration._SettingsFromType('_Cel512_Mes8_Thr0.25_it10_sp4', keys) is None
    assert registration._SettingsFromType('_Fea1_Min0.05_Ten0.5_acc1_exc1.0_it1', keys) is None
    assert registration._SettingsFromType('Stage', keys) is None


def test_locked_grid_wins_over_explicit_settings(tmp_path) -> None:
    channel, filter_node, translated = _channel_with_custom_grid(tmp_path, locked=True)
    assert _run(tmp_path, channel, filter_node, translated, ExplicitArguments=frozenset({'CellArea'})) == []
    assert _grid_types(channel) == [_CUSTOM_TYPE]


def test_locked_grid_wins_when_settings_are_unknown(tmp_path) -> None:
    channel, filter_node, translated = _channel_with_custom_grid(tmp_path, locked=True)
    assert _run(tmp_path, channel, filter_node, translated) == []
    assert _grid_types(channel) == [_CUSTOM_TYPE]


def test_default_rerun_reuses_unlocked_grid_settings(tmp_path) -> None:
    channel, filter_node, translated = _channel_with_custom_grid(tmp_path, locked=False)
    # The input transform changed: the grid is refined again, with its own CellArea, not the default.
    with open(translated.FullPath, 'w', newline='') as f:
        f.write(_MOSAIC.replace('vp 3 0 0 0 fp', 'vp 3 0 5 7 fp'))
    translated.ResetChecksum()

    cells = _run(tmp_path, channel, filter_node, translated, ExplicitArguments=frozenset({'Downsample'}))
    assert cells == [(512, 512)]
    assert _grid_types(channel) == [_CUSTOM_TYPE]


def test_default_rerun_of_current_grid_does_nothing(tmp_path) -> None:
    channel, filter_node, translated = _channel_with_custom_grid(tmp_path, locked=False)
    assert _run(tmp_path, channel, filter_node, translated, ExplicitArguments=frozenset()) == []
    assert _grid_types(channel) == [_CUSTOM_TYPE]


def test_explicit_settings_replace_unlocked_grid(tmp_path) -> None:
    """q001263 (James: "replace"): one Grid per channel; the old node and its .mosaic are cleaned."""
    channel, filter_node, translated = _channel_with_custom_grid(tmp_path, locked=False)
    old_path = channel.find("Transform[@Name='Grid']").FullPath
    cells = _run(tmp_path, channel, filter_node, translated, ExplicitArguments=frozenset({'CellArea'}))
    assert cells == [(128, 128)]
    assert _grid_types(channel) == ['_Cel128_Mes8_Mes8_Thr0.25_it10_sp4']
    assert not os.path.exists(old_path)
    assert os.path.exists(channel.find("Transform[@Name='Grid']").FullPath)
    # Translated_Prune (and its ManualOffsets, keyed by its name) is untouched.
    assert os.path.exists(translated.FullPath)
    assert channel.find("Transform[@Name='Translated_Prune']") is translated


def test_unknown_explicit_arguments_replace_unlocked_grid(tmp_path) -> None:
    """A caller passing its own settings (ExplicitArguments None) gets them, replacing the old Grid."""
    channel, filter_node, translated = _channel_with_custom_grid(tmp_path, locked=False)
    old_path = channel.find("Transform[@Name='Grid']").FullPath
    assert _run(tmp_path, channel, filter_node, translated) == [(128, 128)]
    assert _grid_types(channel) == ['_Cel128_Mes8_Mes8_Thr0.25_it10_sp4']
    assert not os.path.exists(old_path)


def test_failed_refine_keeps_the_old_grid(tmp_path) -> None:
    """The old Grid is cleaned only after the new one is written."""
    channel, filter_node, translated = _channel_with_custom_grid(tmp_path, locked=False)
    old_path = channel.find("Transform[@Name='Grid']").FullPath
    level = SimpleNamespace(Downsample=4, FullPath=str(tmp_path / 'level4'))
    with mock.patch.object(type(filter_node.TilePyramid), 'GetOrCreateLevel', return_value=[False, level]), \
            mock.patch.object(nornir_imageregistration, 'RefineGridMosaic', side_effect=RuntimeError('boom')), \
            mock.patch.object(registration.prettyoutput, 'Log'):
        try:
            registration.GridTransform(dict(_DEFAULTS), translated, filter_node, 4, logging.getLogger(__name__),
                                       OutputTransform='Grid', ExplicitArguments=frozenset({'CellArea'}))
        except RuntimeError:
            pass
        else:
            raise AssertionError('RefineGridMosaic error was swallowed')
    assert _grid_types(channel) == [_CUSTOM_TYPE]
    assert os.path.exists(old_path)


def test_locked_grid_is_not_replaced(tmp_path) -> None:
    channel, filter_node, translated = _channel_with_custom_grid(tmp_path, locked=True)
    old_path = channel.find("Transform[@Name='Grid']").FullPath
    assert _run(tmp_path, channel, filter_node, translated, ExplicitArguments=frozenset({'CellArea'})) == []
    assert _grid_types(channel) == [_CUSTOM_TYPE]
    assert os.path.exists(old_path)


def test_build_records_explicit_arguments_only() -> None:
    parser = build.BuildParserRoot()
    argv = ['Mosaic', 'vol', '-InputFilter', 'Quantized', '-CellArea', '128']
    explicit = build._explicit_argument_dests(parser, argv)
    assert {'CellArea', 'InputFilter', 'volumepath'} <= explicit
    assert 'MeshSize' not in explicit
    assert 'DisplacementThreshold' not in explicit
    # Defaults are restored for the real parse.
    args = parser.parse_args(argv)
    assert args.MeshSize == 8 and args.CellArea == 128


def test_build_explicit_arguments_handles_append_options() -> None:
    parser = build.BuildParserRoot()
    argv = ['CreateVikingXML', 'vol', '-OutputFile', 'Mosaic', '-StosGroup', 'Grid32', '-StosGroup', 'Grid16']
    assert 'StosGroup' in build._explicit_argument_dests(parser, argv)
    assert parser.parse_args(argv).StosGroup == ['Grid32', 'Grid16']
