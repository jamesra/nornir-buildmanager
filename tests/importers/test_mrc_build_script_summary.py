"""ImportMRC ends by naming the TEM build script that reads the filter it wrote (Docs RC round 37, 2026-12-07)."""

from __future__ import annotations

from nornir_buildmanager.importers.mrc import BuildScriptSummary


def test_crushed_tiles_point_to_tembuild() -> None:
    assert BuildScriptSummary({'Quantized'}) == ["Tiles in Quantized: build with TEMBuild."]


def test_raw8_tiles_point_to_tembuildlegacy() -> None:
    assert BuildScriptSummary({'Raw8'}) == ["Tiles in Raw8: build with TEMBuildLegacy."]


def test_raw16_tiles_say_no_script_reads_them() -> None:
    """A 16-bit -NoCrush import writes Raw16, which neither TEM build script reads."""
    (line,) = BuildScriptSummary({'Raw16'})
    assert "no TEM build script reads this filter" in line
    assert "import again without -NoCrush" in line


def test_one_line_per_filter_and_none_without_sections() -> None:
    assert len(BuildScriptSummary({'Raw16', 'Quantized'})) == 2
    assert BuildScriptSummary(set()) == []
