"""MosaicReport's filter cell: the Optimized/Unoptimized label on legacy and crushed sections."""

from __future__ import annotations

from nornir_buildmanager.operations.reporting import HTMLFromFilterNode
from nornir_buildmanager.volumemanager import ChannelNode, FilterNode, TilesetNode

# The filter cell as it rendered before crushed sections were special-cased (legacy output must not change).
_LEGACY_UNOPTIMIZED = (
    '<TABLE><CAPTION align="top">TEM.Leveled</CAPTION><TR>'
    '<TD align="center" bgcolor="#FFA0A0">Unoptimized</TD>'
    '<TD align="center"  bgcolor="#AAAAAA">Unlocked</TD></TR></TABLE>'
)
_LEGACY_OPTIMIZED = _LEGACY_UNOPTIMIZED.replace(
    'bgcolor="#FFA0A0">Unoptimized', 'bgcolor="#A0FFA0">Optimized')


def _channel(*filters: tuple[str, bool]) -> ChannelNode:
    """A TEM channel holding the named filters, each with a Tileset child when its flag is set."""
    channel = ChannelNode.Create('TEM')
    for (name, has_tileset) in filters:
        (_, filter_node) = channel.UpdateOrAddChildByAttrib(FilterNode.Create(name), 'Name')
        if has_tileset:
            filter_node.append(TilesetNode.Create())
    return channel


def _cell(channel: ChannelNode, name: str) -> str:
    return HTMLFromFilterNode(channel.GetFilter(name), htmlpaths=None).replace('\n', '')


def test_legacy_section_output_unchanged() -> None:
    assert _cell(_channel(('Raw8', True), ('Leveled', False)), 'Leveled') == _LEGACY_UNOPTIMIZED
    assert _cell(_channel(('Raw8', True), ('Leveled', True)), 'Leveled') == _LEGACY_OPTIMIZED


def test_crushed_section_reports_quantized_tiles() -> None:
    html = _cell(_channel(('Quantized', True), ('Leveled', False)), 'Leveled')
    assert '>Optimized (Quantized)</TD>' in html
    assert 'Unoptimized' not in html


def test_crushed_section_without_quantized_tiles_is_unoptimized() -> None:
    html = _cell(_channel(('Quantized', False), ('Leveled', False)), 'Leveled')
    assert '>Unoptimized (Quantized)</TD>' in html


def test_quantized_filter_itself_keeps_plain_label() -> None:
    assert '>Optimized</TD>' in _cell(_channel(('Quantized', True),), 'Quantized')
    assert '>Unoptimized</TD>' in _cell(_channel(('Quantized', False),), 'Quantized')
