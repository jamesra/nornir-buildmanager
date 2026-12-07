"""SliceToVolume stops when its StosMap has no pairs or does not chain every section to the center.

Docs RC (2026-12-06): an empty FinalStosMap returned early and left the old SliceToVolume map, transforms and
VikingXML in place with exit 0; a map split by a removed middle pair passed silently and put the volume in two
frames.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from nornir_buildmanager.exceptions import NornirUserException
from nornir_buildmanager.operations import block


@dataclass
class _Mapping:
    Control: int
    Mapped: list[int]


@dataclass
class _StosMap:
    Name: str
    Mappings: list[_Mapping]
    CenterSection: int | None = None


@dataclass
class _Section:
    Number: int


class _Block:
    """Sections 690-699; fails the test if SliceToVolume starts writing output."""
    Name: str = "TEM"
    Sections: tuple[_Section, ...] = tuple(_Section(n) for n in range(690, 700))

    def GetOrCreateStosGroup(self, *args, **kwargs):
        raise AssertionError("SliceToVolume wrote output although the map is unusable")

    def RemoveStosMap(self, *args, **kwargs):
        raise AssertionError("SliceToVolume removed the output map although the map is unusable")


@dataclass
class _Group:
    """Input StosGroup holding a transform for every pair."""
    FullPath: str = "unused"
    Name: str = "Grid16"
    Downsample: int = 16
    Parent: _Block = field(default_factory=_Block)
    SectionMappings: list[object] = field(default_factory=list)

    def TransformsForMapping(self, mapped: int, control: int) -> list[object]:
        return [object()]


def _run(stos_map: _StosMap) -> str:
    stage = block.BuildSliceToVolumeTransforms(stos_map, _Group(), OutputMap="SliceToVolume",  # type: ignore[arg-type]
                                               OutputGroupName="SliceToVolume", Downsample=16, Enrich=False,
                                               Tolerance=None)
    with pytest.raises(NornirUserException) as excinfo:
        next(stage)
    return str(excinfo.value)


def test_empty_map_raises_naming_the_map() -> None:
    message = _run(_StosMap("FinalStosMap", [], CenterSection=695))
    assert "FinalStosMap" in message
    assert "no section pairs" in message


def test_split_chain_raises_naming_each_detached_root() -> None:
    # Center 695; 694 -> 695 kept, 696 -> 695 removed, so 696 and 697 hang off 696.
    stos_map = _StosMap("FinalStosMap", [_Mapping(695, [694]), _Mapping(696, [697])], CenterSection=695)
    message = _run(stos_map)
    assert "FinalStosMap" in message
    assert "section 696 has no control in FinalStosMap" in message
    assert "[696, 697]" in message
    assert "section 695 has no control" not in message


def test_split_chain_without_center_lists_every_root() -> None:
    stos_map = _StosMap("FinalStosMap", [_Mapping(695, [694]), _Mapping(696, [697])])
    message = _run(stos_map)
    assert "section 695 has no control in FinalStosMap" in message
    assert "section 696 has no control in FinalStosMap" in message


def test_single_chain_passes_the_check() -> None:
    stos_map = _StosMap("FinalStosMap", [_Mapping(695, [694, 696]), _Mapping(696, [697])], CenterSection=695)
    stage = block.BuildSliceToVolumeTransforms(stos_map, _Group(), OutputMap="SliceToVolume",  # type: ignore[arg-type]
                                               OutputGroupName="SliceToVolume", Downsample=16, Enrich=False,
                                               Tolerance=None)
    with pytest.raises(AssertionError, match="wrote output"):
        next(stage)


def test_unknown_center_raises_before_writing() -> None:
    # Docs RC, prod-1.7.36: a map saved with -Center 700 on sections 690-698 was built toward 698 with exit 0.
    stos_map = _StosMap("FinalStosMap", [_Mapping(699, [698])], CenterSection=705)
    message = _run(stos_map)
    assert "StosMap FinalStosMap's center 705 does not exist" in message
    assert "699 below, none above" in message
