"""
Per-level quantization of a crushed filter's coarser images (``noise_crush.LEVEL_RULE``, James 2026-12-03).

Level 1 holds the section's codes (step ``k * sigma``). Every coarser level of the tile pyramid, the optimized tileset
and the assembled images has its own 8-bit step and offset from ``noise_crush.level_params``: the filter's crush
parameters and its level-1 ``<CodeHistogram>`` fix them, so any reader can compute them. The writers record them:

- ``CrushLevelRule="1"`` on the ``<TilePyramid>`` / ``<Tileset>`` once every level is built under the rule;
- ``CrushStep`` and ``CrushOffset`` (floats) on each of their ``<Level>`` nodes coarser than 1;
- each image's ``nornir_crush`` chunk.

A level coarser than 1 whose recorded step and offset differ from the rule's (built before the rule, or the histogram
changed) is stale; the stages that write it rebuild it. A filter without a usable histogram keeps the old behaviour
(level-1 codes copied through the shrink) and is never reported stale.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable
from typing import Any

from nornir_imageregistration import noise_crush
from nornir_imageregistration.noise_crush import CrushParams

#: ``<Level>`` attributes holding a coarse level's quantization.
LEVEL_STEP_ATTRIB = 'CrushStep'
LEVEL_OFFSET_ATTRIB = 'CrushOffset'


def filter_crush_params(filter_node: Any) -> CrushParams | None:
    """The crush parameters of *filter_node* (level 1), or None for an uncrushed filter."""
    if filter_node is None:
        return None
    return CrushParams.from_attributes(filter_node.attrib)


def _filter_histogram(filter_node: Any, params: CrushParams) -> Any:
    """The filter's level-1 code histogram when it has one bin per code, else None."""
    counts = getattr(filter_node, 'CodeHistogram', None)
    if counts is None or len(counts) != params.max_code + 1:
        return None
    return counts


def rule_applies(filter_node: Any) -> bool:
    """True when *filter_node* is crushed and its code histogram can place the coarser levels."""
    params = filter_crush_params(filter_node)
    if params is None or _filter_histogram(filter_node, params) is None:
        return False
    return noise_crush.level_code_range(params, _filter_histogram(filter_node, params)) is not None


def level_params(filter_node: Any, downsample: float) -> CrushParams | None:
    """
    The quantization of *filter_node*'s images at *downsample* under the level rule.

    The filter's own parameters at level 1. None for an uncrushed filter, and for a coarser level of a filter whose
    histogram cannot place it (see :func:`rule_applies`).
    """
    params = filter_crush_params(filter_node)
    if params is None:
        return None
    if float(downsample) <= 1:
        return params
    histogram = _filter_histogram(filter_node, params)
    if histogram is None or noise_crush.level_code_range(params, histogram) is None:
        return None
    return noise_crush.level_params(params, histogram, float(downsample))


def write_params(filter_node: Any, downsample: float) -> CrushParams | None:
    """The parameters a writer quantizes a level with: the rule's, else (no histogram) the filter's own."""
    params = level_params(filter_node, downsample)
    return params if params is not None else filter_crush_params(filter_node)


def _format(value: float) -> str:
    return repr(float(value))


def mark_attributes_changed(node: Any) -> None:
    """
    Flag a metadata node whose ``attrib`` was written directly, so the next save writes it.

    ``node.attrib[...] = ...`` bypasses the node's change flag; without this the save after it skips the node's
    VolumeData.xml (and VolumeData.db). Nodes without the flag (plain elements, test stand-ins) are left alone.
    """
    if hasattr(type(node), 'AttributesChanged'):
        node.AttributesChanged = True


def level_is_current(level_node: Any, filter_node: Any) -> bool:
    """
    True when a ``<Level>`` of a pyramid or tileset holds the quantization the rule gives it.

    Level 1 is always current here (its codes are the import's). A coarser level is current when its recorded
    ``CrushStep``/``CrushOffset`` equal the rule's, or when the rule does not apply to the filter.
    """
    downsample = float(level_node.Downsample)
    if downsample <= 1:
        return True
    expected = level_params(filter_node, downsample)
    if expected is None:
        return True
    return (level_node.attrib.get(LEVEL_STEP_ATTRIB) == _format(expected.step)
            and level_node.attrib.get(LEVEL_OFFSET_ATTRIB) == _format(expected.offset))


def record_level(level_node: Any, params: CrushParams) -> bool:
    """Record a coarse level's step and offset on its ``<Level>``; True when an attribute changed."""
    if float(level_node.Downsample) <= 1:
        return False
    changed = False
    for (name, value) in ((LEVEL_STEP_ATTRIB, params.step), (LEVEL_OFFSET_ATTRIB, params.offset)):
        text = _format(value)
        if level_node.attrib.get(name) != text:
            level_node.attrib[name] = text
            changed = True
    if changed:
        mark_attributes_changed(level_node)
    return changed


def has_rule(container_node: Any) -> bool:
    """True when a TilePyramid / Tileset node records that its coarse levels follow the level rule."""
    return container_node is not None and \
        container_node.attrib.get(noise_crush.LEVEL_RULE_ATTRIB) == str(noise_crush.LEVEL_RULE)


def update_rule(container_node: Any, filter_node: Any, levels: Iterable[Any]) -> bool:
    """
    Set ``CrushLevelRule`` on *container_node* when every one of its *levels* is current, else remove it.

    Returns True when the attribute changed. A filter the rule does not apply to gets no attribute.
    """
    current = rule_applies(filter_node) and all(level_is_current(level, filter_node) for level in levels)
    had = has_rule(container_node)
    if current and not had:
        container_node.attrib[noise_crush.LEVEL_RULE_ATTRIB] = str(noise_crush.LEVEL_RULE)
        mark_attributes_changed(container_node)
        return True
    if not current and noise_crush.LEVEL_RULE_ATTRIB in container_node.attrib:
        del container_node.attrib[noise_crush.LEVEL_RULE_ATTRIB]
        mark_attributes_changed(container_node)
        return True
    return False


def held_params(filter_node: Any, container_node: Any, downsample: float) -> CrushParams | None:
    """
    The quantization the images at *downsample* of a pyramid or tileset hold now, for readers.

    The step and offset the level records, else the filter's own (a level built before the rule holds level-1
    codes). None for an uncrushed filter.
    """
    params = filter_crush_params(filter_node)
    if params is None or float(downsample) <= 1 or container_node is None:
        return params
    for level in container_node.findall('Level'):
        if float(level.attrib.get('Downsample', 0)) != float(downsample):
            continue
        step = level.attrib.get(LEVEL_STEP_ATTRIB)
        offset = level.attrib.get(LEVEL_OFFSET_ATTRIB)
        if step is None or offset is None:
            return params
        return dataclasses.replace(params, step=float(step), offset=float(offset), bits=noise_crush.LEVEL_BITS)
    return params
