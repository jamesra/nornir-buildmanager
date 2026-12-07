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


class _Block:
    """Fails the test if SliceToVolume starts writing output."""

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
