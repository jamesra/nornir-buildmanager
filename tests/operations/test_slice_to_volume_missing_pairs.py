"""SliceToVolume stops on StosMap pairs with no input transform (RC1 2026-12-01: 185 of 343 updated, exit 0)."""

from __future__ import annotations

import os
import tempfile
import unittest
from dataclasses import dataclass, field

from nornir_imageregistration.transforms import registrationtree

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
        raise AssertionError("SliceToVolume wrote output although a pair is missing")


@dataclass
class _Group:
    """Input StosGroup holding transforms for ``pairs`` (mapped, control) only."""
    FullPath: str
    pairs: set[tuple[int, int]]
    Name: str = "GridM16"
    Downsample: int = 16
    Parent: _Block = field(default_factory=_Block)

    @property
    def ManualInputDirectory(self) -> str:
        return os.path.join(self.FullPath, "Manual")

    def TransformsForMapping(self, mapped: int, control: int) -> list[object]:
        return [object()] if (mapped, control) in self.pairs else []


def _chain() -> tuple[_StosMap, registrationtree.RegistrationTree]:
    """Center 219; 223 maps to 219 and 224, 225 hang below 223; 218 maps to 219."""
    stos_map = _StosMap("FinalStosMap", [_Mapping(219, [223, 218]), _Mapping(223, [224]), _Mapping(224, [225])])
    rt = registrationtree.RegistrationTree()
    for m in stos_map.Mappings:
        for mapped in m.Mapped:
            rt.AddPair(m.Control, mapped)
    return stos_map, rt


class TestSliceToVolumeMissingPairs(unittest.TestCase):
    def test_lists_missing_pair_and_its_subtree(self) -> None:
        _, rt = _chain()
        group = _Group("unused", {(218, 219), (224, 223), (225, 224)})
        self.assertEqual(block.slice_to_volume_missing_pairs(rt, group), [(223, 219, [223, 224, 225])])

    def test_complete_map_has_no_missing_pairs(self) -> None:
        _, rt = _chain()
        group = _Group("unused", {(223, 219), (218, 219), (224, 223), (225, 224)})
        self.assertEqual(block.slice_to_volume_missing_pairs(rt, group), [])

    def test_message_names_manual_override_that_never_reached_the_root(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "Manual"))
            manual = "223-219_ctrl-TEM_Leveled_map-TEM_Leveled.stos"
            open(os.path.join(d, "Manual", manual), "w").close()
            open(os.path.join(d, "Manual", "2230-219_ctrl-TEM_Leveled_map-TEM_Leveled.stos"), "w").close()
            group = _Group(d, set())
            self.assertEqual([os.path.basename(p) for p in block.manual_overrides_for_pair(group, 223, 219)], [manual])
            msg = block.missing_pairs_message([(223, 219, [223, 224, 225])], _StosMap("FinalStosMap", []), group)
        self.assertIn("223 -> 219", msg)
        self.assertIn("[223, 224, 225]", msg)
        self.assertIn(manual, msg)
        self.assertIn("3 section(s) would get no updated volume transform", msg)

    def test_build_raises_before_writing(self) -> None:
        stos_map, _ = _chain()
        group = _Group("unused", {(218, 219), (224, 223), (225, 224)})
        stage = block.BuildSliceToVolumeTransforms(stos_map, group, OutputMap="SliceToVolume",  # type: ignore[arg-type]
                                                   OutputGroupName="SliceToVolume", Downsample=16, Enrich=False,
                                                   Tolerance=None)
        with self.assertRaises(NornirUserException) as cm:
            next(stage)
        self.assertIn("SliceToVolume stopped before writing", str(cm.exception))


class TestStosGroupStageFailures(unittest.TestCase):
    def test_no_failures_returns(self) -> None:
        block._raise_if_stos_group_failures("ScaleStosGroup", _Group("unused", set()), [])  # type: ignore[arg-type]

    def test_failures_raise_with_list(self) -> None:
        failures = [f"/v/TEM/SliceToVolume1/{i}-219.stos: input .stos is missing" for i in range(25)]
        with self.assertRaises(NornirUserException) as cm:
            block._raise_if_stos_group_failures("LinearBlendStosGroup", _Group("unused", set()), failures)  # type: ignore[arg-type]
        text = str(cm.exception)
        self.assertIn("25 transform(s) could not be written", text)
        self.assertIn("0-219.stos", text)
        self.assertIn("... and 5 more", text)


if __name__ == "__main__":
    unittest.main()
