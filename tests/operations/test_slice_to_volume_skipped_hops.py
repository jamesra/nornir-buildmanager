"""A SliceToVolume hop that is skipped must not leave a Transform node in the output group.

RC1 2026-12-01 (image 1.7.19): 137 sections skipped with "223 -> 219 mapping does not have a .stos transform" /
"Could not find 223 -> 219" each left a copy of their GridM16 input node (Path ``224-223_ctrl-...``) in
SliceToVolume16. The next ScaleVolumeTransforms then failed on 137 missing .stos files.
"""

from __future__ import annotations

import os
import tempfile
import typing
import unittest

from nornir_buildmanager.operations import block
from nornir_buildmanager.operations.stos_scan import iter_stos_group_transforms
from nornir_buildmanager.volumemanager import (
    BlockNode,
    StosGroupNode,
    TransformNode,
    VolumeManager,
    XContainerElementWrapper,
)
from nornir_imageregistration.transforms import registrationtree

STOS_TEXT = "control.png\nmapped.png\n0\n0\n1 1 1 1\n1 1 1 1\nRigid2DTransform_double_2_2 vp 3 0 0 0 fp 3 0 0 0\n"

def _add_stos(group: StosGroupNode, mapped: int, control: int, write_file: bool) -> TransformNode:
    """Add a mapped -> control Transform node to ``group``; write its .stos file only when ``write_file``."""
    path = f"{mapped}-{control}_ctrl-TEM_Quantized_map-TEM_Quantized.stos"
    node = TransformNode.Create(Name=f"{mapped}-{control}", Type="Grid", Path=path)
    node.ControlSectionNumber = control
    node.MappedSectionNumber = mapped
    for attr in ("ControlChannelName", "MappedChannelName"):
        node.attrib[attr] = "TEM"
    for attr in ("ControlFilterName", "MappedFilterName"):
        node.attrib[attr] = "Quantized"
    (_, mapping) = group.GetOrCreateSectionMapping(mapped)
    mapping.AddOrUpdateTransform(node)
    if write_file:
        with open(node.FullPath, "w") as handle:
            handle.write(STOS_TEXT)
    return node


def _chain() -> registrationtree.RegistrationTree:
    """Center 219; 223 maps to 219; 224 maps to 223."""
    rt = registrationtree.RegistrationTree()
    rt.AddPair(219, 223)
    rt.AddPair(223, 224)
    return rt


class TestSliceToVolumeSkippedHops(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = self._tmp.name
        self.input_group = StosGroupNode.Create("GridM16", 16)
        self.input_group.attrib["Path"] = os.path.join(root, "GridM16")
        self.output_group = StosGroupNode.Create("SliceToVolume16", 16)
        self.output_group.attrib["Path"] = os.path.join(root, "SliceToVolume16")
        os.makedirs(self.input_group.FullPath)
        os.makedirs(self.output_group.FullPath)

    def _run(self) -> list[str]:
        rt = _chain()
        errors: list[str] = []
        for section in rt.RootNodes:
            for _ in block.SliceToVolumeFromRegistrationTreeNode(
                    rt, rt.Nodes[section], InputGroupNode=self.input_group, OutputGroupNode=self.output_group,
                    errors=errors):
                pass
        return errors

    def _output_names(self) -> list[str]:
        return [t.Name for t in iter_stos_group_transforms(self.output_group)]

    def test_missing_pair_adds_no_output_transform_for_dependents(self) -> None:
        """223 -> 219 has no input node: neither 223 nor 224 may gain an output Transform."""
        _add_stos(self.input_group, 224, 223, write_file=True)
        errors = self._run()
        self.assertTrue(any("223 -> 219 mapping does not have a .stos" in e for e in errors), errors)
        self.assertTrue(any("Could not find 223 -> 219" in e for e in errors), errors)
        self.assertEqual(self._output_names(), [])

    def test_missing_input_file_adds_no_output_transform(self) -> None:
        """223 -> 219 node exists but its .stos is gone: no output Transform for 223 or 224."""
        _add_stos(self.input_group, 223, 219, write_file=False)
        _add_stos(self.input_group, 224, 223, write_file=True)
        errors = self._run()
        self.assertTrue(any("Missing input mapped→control .stos" in e for e in errors), errors)
        self.assertTrue(any("Could not find 223 -> 219" in e for e in errors), errors)
        self.assertEqual(self._output_names(), [])

    def test_complete_chain_writes_one_transform_per_section(self) -> None:
        """Control: with every input present, 223 and 224 each get a transform to the center 219."""
        _add_stos(self.input_group, 223, 219, write_file=True)
        _add_stos(self.input_group, 224, 223, write_file=True)
        self.assertEqual(self._run(), [])
        outputs = list(iter_stos_group_transforms(self.output_group))
        self.assertEqual([t.Name for t in outputs], ["223-219", "224-219"])
        self.assertTrue(all(os.path.exists(t.FullPath) for t in outputs))


class TestStosGroupStagesCleanMissingInputs(unittest.TestCase):
    """ScaleStosGroup and LinearBlendStosGroup clean an input Transform whose .stos is gone instead of failing."""

    def _volume_with_stray_node(self, root: str) -> tuple[XContainerElementWrapper, StosGroupNode]:
        volume = typing.cast(XContainerElementWrapper, VolumeManager.Load(os.path.join(root, "vol"), Create=True))
        _, block_node = volume.UpdateOrAddChildByAttrib(BlockNode.Create("TEM"), "Name")
        _, group = block_node.GetOrCreateStosGroup("SliceToVolume", 16)
        os.makedirs(group.FullPath, exist_ok=True)
        _add_stos(group, 224, 223, write_file=False)
        return volume, group

    def _check_stage_cleans(self, run_stage: typing.Callable[[StosGroupNode], typing.Iterator[object]]) -> None:
        with tempfile.TemporaryDirectory() as root:
            _, group = self._volume_with_stray_node(root)
            saved = list(run_stage(group))
            self.assertEqual(list(iter_stos_group_transforms(group)), [])
            self.assertIn(group, saved)

    def test_scale_stos_group_cleans_missing_input(self) -> None:
        self._check_stage_cleans(lambda g: block.ScaleStosGroup(g, 1, "SliceToVolume1", workers=1))

    def test_linear_blend_stos_group_cleans_missing_input(self) -> None:
        self._check_stage_cleans(lambda g: block.LinearBlendStosGroup(g, "SliceToVolumeLinear16", workers=1))


if __name__ == "__main__":
    unittest.main()
