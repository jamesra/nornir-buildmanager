"""ExportTrainingData refuses a -Filters with no Tileset where another filter of the channel has one.

A TEMBuildQuantized volume has its Viking tiles only under Quantized; the default -Filters Leveled used to skip
every section and export nothing (Docs RC, 2026-12-06). CheckTrainingSet now fails first with a hint. A section
where no filter of the channel has a Tileset is unbuilt and is still skipped.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from nornir_buildmanager.exceptions import NornirUserException
from nornir_buildmanager.operations.segmentationtraining.pipeline import (
    ExportRemoteSections,
    TilesetOverrides,
    _resolve_tileset,
    check_local_filters_have_tilesets,
    check_remote_filters_have_tilesets,
)
from nornir_buildmanager.operations.segmentationtraining.remote_tiles import (
    parse_viking_xml,
)
from nornir_buildmanager.operations.segmentationtraining.training_set import (
    CheckTrainingSet,
)
from nornir_buildmanager.volumemanager import (
    BlockNode,
    ChannelNode,
    FilterNode,
    SectionNode,
    TilesetNode,
    VolumeManager,
)

QUANTIZED_HINT = (
    "No Tileset on filter TEM/Leveled in section 12; filters with a Tileset: Quantized. Pass -Filters Quantized."
)


def _volume(tmp_path: Path, tiled_filters: tuple[str, ...]) -> Any:
    """A volume whose section 12 has TEM Leveled and Quantized filters; ``tiled_filters`` get a Tileset."""
    volume = VolumeManager.Load(str(tmp_path / "volume"), Create=True)
    (_, block) = volume.UpdateOrAddChildByAttrib(BlockNode.Create("TEM"), "Name")
    (_, section) = block.UpdateOrAddChildByAttrib(SectionNode.Create(12), "Number")
    (_, channel) = section.UpdateOrAddChildByAttrib(ChannelNode.Create("TEM"), "Name")
    for name in ("Leveled", "Quantized"):
        (_, filter_node) = channel.UpdateOrAddChildByAttrib(FilterNode.Create(name), "Name")
        if name in tiled_filters:
            filter_node.append(TilesetNode.Create())
    return volume


def _check_args(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    """What the pipeline passes CheckTrainingSet, with ``overrides`` on top."""
    arguments: dict[str, Any] = {
        "OutputPath": str(tmp_path / "out"),
        "Pad": 1.0,
        "Downsample": 1,
        "Exporter": "tiled",
        "Channels": "TEM",
        "Filters": "Leveled",
        "OData": "http://lab.example/RC1/OData",
    }
    arguments.update(overrides)
    return arguments


# ---------------------------------------------------------------------- local volume


def test_wrong_filter_while_another_has_a_tileset_fails_before_any_write(tmp_path: Path) -> None:
    volume = _volume(tmp_path, tiled_filters=("Quantized",))
    with pytest.raises(NornirUserException) as raised:
        CheckTrainingSet(**_check_args(tmp_path, VolumeNode=volume))
    assert str(raised.value) == QUANTIZED_HINT
    assert not (tmp_path / "out").exists()


def test_right_filter_or_a_pattern_that_includes_it_passes(tmp_path: Path) -> None:
    volume = _volume(tmp_path, tiled_filters=("Quantized",))
    for filters in ("Quantized", "Leveled|Quantized", "*"):
        CheckTrainingSet(**_check_args(tmp_path, VolumeNode=volume, Filters=filters))


def test_only_the_selected_sections_are_checked(tmp_path: Path) -> None:
    volume = _volume(tmp_path, tiled_filters=("Quantized",))
    check_local_filters_have_tilesets(volume, channels="TEM", filters="Leveled", sections=[13])
    with pytest.raises(NornirUserException, match="Pass -Filters Quantized"):
        check_local_filters_have_tilesets(volume, channels="TEM", filters="Leveled", sections=[12])


def test_cleanup_is_not_checked(tmp_path: Path) -> None:
    volume = _volume(tmp_path, tiled_filters=("Quantized",))
    CheckTrainingSet(**_check_args(tmp_path, VolumeNode=volume, Cleanup=True))


def test_unbuilt_section_is_still_skipped(tmp_path: Path) -> None:
    """No filter of the channel has a Tileset: the check passes and the section export logs and skips as before."""
    volume = _volume(tmp_path, tiled_filters=())
    CheckTrainingSet(**_check_args(tmp_path, VolumeNode=volume))
    leveled = volume.find("Block/Section/Channel/Filter[@Name='Leveled']")
    assert leveled is not None and leveled.Tileset is None
    resolve: dict[str, Any] = {
        "downsample": 1,
        "overrides": TilesetOverrides(),
        "channel_name": "TEM",
        "filter_name": "Leveled",
    }
    assert _resolve_tileset(leveled, fail_missing=False, **resolve) is None
    with pytest.raises(NornirUserException, match="No Tileset on filter"):
        _resolve_tileset(leveled, fail_missing=True, **resolve)


# ---------------------------------------------------------------------- remote volume (-VikingXML)

VIKING_XML = """<?xml version="1.0" encoding="utf-8"?>
<Volume Version="2" Name="RemoteLab" path="http://lab.example/vol">
  <Sections>
    <Section Number="1" Path="sec1" Name="1">
      <Tileset path="TEM/Leveled/Tileset" name="TEM.Leveled" TileXDim="8" TileYDim="8" FilePostfix=".png">
        <Level path="001" Downsample="1" GridDimX="4" GridDimY="4" />
      </Tileset>
      <Tileset path="TEM/Raw/Tileset" name="TEM.Raw" TileXDim="8" TileYDim="8" FilePostfix=".png">
        <Level path="001" Downsample="1" GridDimX="4" GridDimY="4" />
      </Tileset>
    </Section>
    <Section Number="2" Path="sec2" Name="2" />
  </Sections>
</Volume>
"""

REMOTE_HINT = (
    "No Tileset on filter TEM/Quantized in section 1; filters with a Tileset: Leveled, Raw. "
    "Pass -Filters one of Leveled, Raw."
)


def _viking_xml_file(tmp_path: Path) -> str:
    path = tmp_path / "volume.vikingxml"
    path.write_text(VIKING_XML, encoding="utf-8")
    return str(path)


def test_remote_wrong_filter_raises_with_the_hint(tmp_path: Path) -> None:
    volume = parse_viking_xml(VIKING_XML, source="http://lab.example/vol/volume.vikingxml")
    with pytest.raises(NornirUserException) as raised:
        check_remote_filters_have_tilesets(volume, channels="TEM", filters="Quantized", sections=[1, 2])
    assert str(raised.value) == REMOTE_HINT
    # Section 2 has no tileset at all: unbuilt, not a wrong flag.
    check_remote_filters_have_tilesets(volume, channels="TEM", filters="Quantized", sections=[2])
    # Another channel's tilesets are no evidence about this one.
    check_remote_filters_have_tilesets(volume, channels="SEM", filters="Quantized", sections=[1])
    check_remote_filters_have_tilesets(volume, channels="TEM", filters="Leveled", sections=[1, 2])


def test_check_training_set_reads_the_viking_xml_up_front(tmp_path: Path) -> None:
    source = _viking_xml_file(tmp_path)
    with pytest.raises(NornirUserException) as raised:
        CheckTrainingSet(**_check_args(tmp_path, VikingXML=source, Filters="Quantized"))
    assert str(raised.value) == REMOTE_HINT
    CheckTrainingSet(**_check_args(tmp_path, VikingXML=source, Filters="Quantized", Sections=[2]))
    CheckTrainingSet(**_check_args(tmp_path, VikingXML=source, Filters="Leveled"))
    assert not (tmp_path / "out").exists()


def test_export_remote_sections_raises_before_exporting(tmp_path: Path) -> None:
    source = _viking_xml_file(tmp_path)
    with pytest.raises(NornirUserException) as raised:
        ExportRemoteSections(OutputPath=str(tmp_path / "out"), VikingXML=source, Filters="Quantized")
    assert str(raised.value) == REMOTE_HINT
    assert not (tmp_path / "out" / "images").exists()
