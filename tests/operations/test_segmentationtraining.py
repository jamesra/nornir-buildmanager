"""Tests for SegmentationTraining ingest, freshness, crops, and pools."""

from __future__ import annotations

import json
import logging
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree

import numpy as np
import pytest
from hypothesis import example, given, settings, strategies as st
from PIL import Image

from nornir_imageregistration.computational_lib import ComputationLib
from nornir_imageregistration.type_info import Shape
from nornir_shared.reflection import get_module_class

from nornir_buildmanager.exceptions import NornirUserException
from nornir_buildmanager.operations.segmentationtraining.workdir import work_root
from nornir_buildmanager.operations.segmentationtraining.catalog import (
    ignore_locations,
    list_catalog_rows,
    load_ignore_ids,
    rebuild_catalog,
    upsert_catalog,
)
from nornir_buildmanager.operations.segmentationtraining.freshness import (
    EXPORTER_LEGACY,
    EXPORTER_TILED,
    GEOMETRY_LEGACY,
    GEOMETRY_TILED,
    ExportParams,
    ResolvedTileset,
    SectionCropRun,
    SectionWatermark,
    geometry_version_for,
    save_section_watermark,
    section_is_fresh,
)
from nornir_buildmanager.operations.segmentationtraining.geometry import (
    choose_downsample,
    pixel_rings_in_crop,
    place_mask_windows,
)
from nornir_buildmanager.operations.segmentationtraining.grouping import (
    group_snaps,
    sanitize_volume_token,
)
from nornir_buildmanager.operations.segmentationtraining.ingest import (
    ODATA_FILTER_NODE_MARGIN,
    ODATA_MAX_FILTER_NODES,
    _chunk_z_for_odata_filter,
    _combined_z_filter,
    _odata_z_filter,
    ensure_export_source,
    estimate_odata_filter_nodes,
    ingest_to_section_files,
    load_section_records,
    odata_url_from_output,
    record_export_exporter,
    write_export_source,
)
from nornir_buildmanager.operations.segmentationtraining.masks import encode_coco_rle
from nornir_buildmanager.operations.segmentationtraining.pipeline import (
    ExportSectionCrops,
    IngestGeometries,
    RepairAnnotationOverlays,
    TilesetOverrides,
    _resolve_tileset,
    _resolve_volume_name,
    export_section_crops,
    force_numpy_computation,
    repair_overlays,
    reset_section_visit_order,
    section_visit_index,
)
from nornir_buildmanager.operations.segmentationtraining.cleanup import (
    CleanupAnnotationCrops,
    cleanup_annotation_crops,
)
from nornir_buildmanager.operations.segmentationtraining.planning import plan_section_crops
from nornir_buildmanager.operations.segmentationtraining.poolutil import submit_bounded
from nornir_buildmanager.operations.segmentationtraining.records import (
    DEFAULT_ODATA_FILTER,
    LocationRecord,
    LocationType,
    odata_filter_for_structure_type_ids,
    resolve_odata_filter,
)
from nornir_buildmanager.operations.segmentationtraining.update import (
    refresh_existing_location_masks,
    update_section_crops,
)
from nornir_buildmanager.operations.segmentationtraining.sam2.write import (
    _OVERLAY_COLOR_ALPHA,
    OVERLAY_COLORS,
    ensure_sa1b_odata,
    hcl_to_rgb,
    max_chroma_at_luma,
    perceptual_luma,
    rgb_to_hcl,
    write_overlay,
    write_sa1b_json,
)
from nornir_buildmanager.operations.segmentationtraining.stitch import (
    DEFAULT_STAGE_TILES_ROOT,
    StitchJob,
    TileLayout,
    downsample_stage_dir,
    probe_tile_pixel_size,
    resolve_section_stage_root,
    saturated_fraction,
    stitch_from_loader,
    sweep_stitch_jobs,
    tile_filename,
    wait_stage_cleanup,
)

_PIPELINES = (
    Path(__file__).resolve().parents[2]
    / "nornir_buildmanager"
    / "config"
    / "Pipelines.xml"
)


def _box_wkt(x0: float, y0: float, x1: float, y1: float) -> str:
    return f"POLYGON(({x0} {y0},{x1} {y0},{x1} {y1},{x0} {y1},{x0} {y0}))"


def _record(
    loc_id: int,
    z: int,
    wkt: str,
    *,
    last_modified: str = "2020-01-01T00:00:00+00:00",
    label: str | None = None,
    type_name: str | None = "Cell",
) -> LocationRecord:
    return LocationRecord(
        id=loc_id,
        z=z,
        wkt=wkt,
        parent_id=10,
        off_edge=False,
        last_modified=datetime.fromisoformat(last_modified),
        type_id=1,
        type_name=type_name,
        structure_label=label,
        type_code=LocationType.POLYGON,
    )


def _entity(
    loc_id: int,
    z: int,
    wkt: str,
    *,
    last_modified: str = "2020-01-01T00:00:00Z",
    label: str | None = None,
    type_name: str | None = "Cell",
    off_edge: bool = False,
    type_code: int = LocationType.POLYGON,
) -> dict:
    return {
        "ID": loc_id,
        "Z": z,
        "ParentID": 10,
        "TypeCode": type_code,
        "OffEdge": off_edge,
        "LastModified": last_modified,
        "MosaicShape": {"Geometry": {"WellKnownText": wkt}},
        "Parent": {
            "ID": 10,
            "TypeID": 1,
            "Label": label,
            "Type": {"ID": 1, "Name": type_name, "ParentID": None},
        },
    }


def _getter(entities: list[dict]) -> object:
    calls: list[str] = []

    def getter(url: str) -> dict:
        calls.append(url)
        decoded = unquote(url)
        if "MosaicShape" in decoded:
            return {"value": entities, "@odata.count": len(entities)}
        thin = [
            {key: item[key] for key in ("ID", "Z", "LastModified", "ParentID", "OffEdge")}
            for item in entities
        ]
        return {"value": thin, "@odata.count": len(thin)}

    getter.calls = calls  # type: ignore[attr-defined]
    return getter


def _is_circle_query(url: str) -> bool:
    return "TypeCode eq 1)" in unquote(url)


def _polygon_pass_b_count(getter: object) -> int:
    """MosaicShape requests for closed polygons; the circle query always runs and is excluded."""
    return sum(
        "MosaicShape" in unquote(url) and not _is_circle_query(url)
        for url in getter.calls  # type: ignore[attr-defined]
    )


def _params(**overrides) -> ExportParams:
    payload = dict(
        pad=0.15,
        downsample=1,
        max_texture=4096,
        min_process_pixels=16,
        include_off_edge=False,
        channel="TEM",
        filter_name="Leveled",
        volume="TestVolume",
    )
    payload.update(overrides)
    tile_x = int(payload.pop("tile_x_dim", 0))
    tile_y = int(payload.pop("tile_y_dim", 0))
    payload["tile_shape"] = Shape.from_xy(x=tile_x, y=tile_y)
    return ExportParams(**payload)


def _tileset_for(
    level: Path,
    *,
    tile: int = 8,
    mtime: float | None = 3.0,
    available: list[int] | None = None,
) -> ResolvedTileset:
    return ResolvedTileset(
        tile_shape=Shape.from_xy(x=tile, y=tile),
        available=[1] if available is None else available,
        level_dirs={1: str(level)},
        prefix="",
        postfix=".png",
        mtime=mtime,
    )


def _section_run(
    level: Path,
    params: ExportParams,
    *,
    tile: int = 8,
    mtime: float = 3.0,
    overlay: bool = False,
    max_tiles: int = 8,
) -> SectionCropRun:
    return SectionCropRun(
        params=params,
        tileset=_tileset_for(level, tile=tile, mtime=mtime),
        exporter=EXPORTER_TILED,
        max_tiles_x=max_tiles,
        max_tiles_y=max_tiles,
        workers=1,
        mask_workers=1,
        stage_tiles=None,
        overlay=overlay,
    )


def test_pipelines_xml_registers_export_annotation_crops() -> None:
    tree = ElementTree.parse(_PIPELINES)
    pipeline = tree.find(".//Pipeline[@Name='ExportTrainingData']")
    assert pipeline is not None
    assert pipeline.get("NoDelete") == "True"
    iterates = pipeline.findall(".//Iterate")
    assert iterates
    assert all(node.get("Validate") == "False" for node in iterates)
    functions = [node.get("Function") for node in pipeline.findall(".//PythonCall")]
    assert "segmentationtraining.IngestGeometries" in functions
    assert "segmentationtraining.ExportSectionCrops" in functions
    assert "segmentationtraining.CleanupAnnotationCrops" in functions
    assert "WriteGallery" in functions
    assert pipeline.find(".//Argument[@dest='Cleanup']") is not None
    assert pipeline.find(".//Argument[@dest='RefreshOData']") is not None
    assert pipeline.find(".//Argument[@dest='StructureTypeId']") is not None
    assert pipeline.find(".//Argument[@dest='Update']") is not None
    assert pipeline.find(".//Argument[@dest='Repair']") is not None
    ingest_call = pipeline.find(".//PythonCall[@Function='segmentationtraining.IngestGeometries']")
    export_call = pipeline.find(".//PythonCall[@Function='segmentationtraining.ExportSectionCrops']")
    assert ingest_call.get("StructureTypeId") == "#StructureTypeId"
    assert export_call.get("Update") == "#Update"
    assert ingest_call.get("Repair") == "#Repair"
    assert export_call.get("Repair") == "#Repair"
    assert pipeline.find(".//Argument[@dest='Exporter']").get("default") == "tiled"
    gallery = [node for node in pipeline.findall(".//PythonCall") if node.get("Function") == "WriteGallery"]
    assert gallery[0].get("Module") == "nornir_buildmanager.operations.segmentationtraining.sam2"
    repair = tree.find(".//Pipeline[@Name='RepairAnnotationOverlays']")
    assert repair is not None
    repair_functions = [node.get("Function") for node in repair.findall(".//PythonCall")]
    assert repair_functions == ["segmentationtraining.RepairAnnotationOverlays"]
    assert repair.find(".//Argument[@dest='ForceOverlays']") is None


def test_pipeline_entry_points_resolve() -> None:
    ingest = get_module_class(
        "nornir_buildmanager.operations",
        "segmentationtraining.IngestGeometries",
    )
    export = get_module_class(
        "nornir_buildmanager.operations",
        "segmentationtraining.ExportSectionCrops",
    )
    repair = get_module_class(
        "nornir_buildmanager.operations",
        "segmentationtraining.RepairAnnotationOverlays",
    )
    cleanup = get_module_class(
        "nornir_buildmanager.operations",
        "segmentationtraining.CleanupAnnotationCrops",
    )
    gallery = get_module_class(
        "nornir_buildmanager.operations.segmentationtraining.sam2",
        "WriteGallery",
    )
    assert ingest is IngestGeometries
    assert export is ExportSectionCrops
    assert repair is RepairAnnotationOverlays
    assert cleanup is CleanupAnnotationCrops
    assert callable(gallery)


def test_force_numpy_computation_restores_prior(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[ComputationLib] = []
    monkeypatch.setattr(
        "nornir_buildmanager.operations.segmentationtraining.pipeline.GetActiveComputationLib",
        lambda: ComputationLib.cupy,
    )
    monkeypatch.setattr(
        "nornir_buildmanager.operations.segmentationtraining.pipeline.SetActiveComputationLib",
        lambda lib: calls.append(lib),
    )
    with force_numpy_computation():
        assert calls == [ComputationLib.numpy]
    assert calls == [ComputationLib.numpy, ComputationLib.cupy]


def test_force_numpy_computation_restores_prior_on_error(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[ComputationLib] = []
    monkeypatch.setattr(
        "nornir_buildmanager.operations.segmentationtraining.pipeline.GetActiveComputationLib",
        lambda: ComputationLib.cupy,
    )
    monkeypatch.setattr(
        "nornir_buildmanager.operations.segmentationtraining.pipeline.SetActiveComputationLib",
        lambda lib: calls.append(lib),
    )
    with pytest.raises(RuntimeError, match="boom"):
        with force_numpy_computation():
            raise RuntimeError("boom")
    assert calls == [ComputationLib.numpy, ComputationLib.cupy]


def test_structure_type_id_filter_is_exact_and_yields_to_odata_filter() -> None:
    one = odata_filter_for_structure_type_ids([1])
    assert one == "(TypeCode eq 4 or TypeCode eq 6) and (Parent/TypeID eq 1)"
    assert "ParentID" not in one.split("TypeCode")[-1]
    both = odata_filter_for_structure_type_ids([1, 42])
    assert "Parent/TypeID eq 1" in both and "Parent/TypeID eq 42" in both
    assert resolve_odata_filter(None, None) == DEFAULT_ODATA_FILTER
    assert resolve_odata_filter(None, [1]) == one
    assert resolve_odata_filter("TypeCode eq 4", [1]) == "TypeCode eq 4"
    with pytest.raises(ValueError):
        odata_filter_for_structure_type_ids([])
    with pytest.raises(ValueError):
        odata_filter_for_structure_type_ids([0])


def test_structure_type_id_is_sent_on_odata_ingest(tmp_path: Path) -> None:
    entity = _entity(9, 4, _box_wkt(0, 0, 4, 4))
    getter = _getter([entity])
    ingest_to_section_files(
        output_path=tmp_path / "out",
        odata="http://example/odata",
        geometries=None,
        structure_type_ids=[1],
        http_get=getter,  # type: ignore[arg-type]
    )
    decoded = unquote(getter.calls[0])  # type: ignore[attr-defined]
    assert "Parent/TypeID eq 1" in decoded
    assert "Parent/Type/ParentID" not in decoded


def test_structure_type_id_accepts_a_list(tmp_path: Path) -> None:
    entity = _entity(9, 4, _box_wkt(0, 0, 4, 4))
    getter = _getter([entity])
    IngestGeometries(
        OutputPath=str(tmp_path / "out"),
        OData="http://example/odata",
        StructureTypeId="1, 42,5-6",
        http_get=getter,  # type: ignore[arg-type]
    )
    decoded = unquote(getter.calls[0])  # type: ignore[attr-defined]
    for type_id in (1, 42, 5, 6):
        assert f"Parent/TypeID eq {type_id}" in decoded


def test_odata_filter_overrides_structure_type_id(tmp_path: Path) -> None:
    entity = _entity(9, 4, _box_wkt(0, 0, 4, 4))
    getter = _getter([entity])
    ingest_to_section_files(
        output_path=tmp_path / "out",
        odata="http://example/odata",
        geometries=None,
        odata_filter="TypeCode eq 4",
        structure_type_ids=[1],
        http_get=getter,  # type: ignore[arg-type]
    )
    decoded = unquote(getter.calls[0])  # type: ignore[attr-defined]
    assert "TypeCode eq 4" in decoded
    assert "Parent/TypeID eq 1" not in decoded


def test_ingest_requires_exactly_one_source(tmp_path: Path) -> None:
    with pytest.raises(NornirUserException):
        ingest_to_section_files(output_path=tmp_path, odata=None, geometries=None)
    with pytest.raises(NornirUserException):
        ingest_to_section_files(
            output_path=tmp_path,
            odata="http://example/odata",
            geometries=tmp_path / "dump.json",
        )


def test_ingest_writes_source_json_with_odata_url(tmp_path: Path) -> None:
    entity = _entity(9, 4, _box_wkt(0, 0, 4, 4))
    out = tmp_path / "out"
    ingest_to_section_files(
        output_path=out,
        odata="http://example/odata",
        geometries=None,
        http_get=_getter([entity]),  # type: ignore[arg-type]
    )
    source = json.loads((out / "source.json").read_text(encoding="utf-8"))
    assert source["kind"] == "odata"
    assert source["odata"] == "http://example/odata"
    assert source["filter"] == DEFAULT_ODATA_FILTER


def test_sql_source_json_omits_the_connection(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    write_export_source(
        out,
        {
            "source": {
                "kind": "sql",
                "connection": "Server=db;Password=secret",
                "url": "Server=db;Password=secret",
                "path": r"Server=db;Password=secret",
            },
            "filter": "closed",
            "ingestedAt": "2020-01-01T00:00:00+00:00",
        },
    )
    text = (out / "source.json").read_text(encoding="utf-8")
    source = json.loads(text)
    assert source["kind"] == "sql"
    assert "odata" not in source
    assert "path" not in source
    assert "connection" not in source
    assert "Password" not in text
    assert "secret" not in text


def test_sql_source_keeps_an_odata_url_saved_later(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "source.json").write_text(
        json.dumps({"kind": "sql", "odata": "https://websvc.example/RC1/OData"}),
        encoding="utf-8",
    )
    write_export_source(out, {"source": {"kind": "sql", "connection": "Server=db"}})
    source = json.loads((out / "source.json").read_text(encoding="utf-8"))
    assert source["kind"] == "sql"
    assert source["odata"] == "https://websvc.example/RC1/OData"
    assert "connection" not in source


def test_odata_url_falls_back_to_cache_meta(tmp_path: Path) -> None:
    entity = _entity(9, 4, _box_wkt(0, 0, 4, 4))
    out = tmp_path / "out"
    ingest_to_section_files(
        output_path=out,
        odata="http://example/odata",
        geometries=None,
        http_get=_getter([entity]),  # type: ignore[arg-type]
    )
    (out / "source.json").unlink()
    assert odata_url_from_output(out) == "http://example/odata"
    ensure_export_source(out)
    restored = json.loads((out / "source.json").read_text(encoding="utf-8"))
    assert restored["odata"] == "http://example/odata"


def test_geometries_ingest_preserves_prior_odata_url(tmp_path: Path) -> None:
    entity = _entity(9, 4, _box_wkt(0, 0, 4, 4))
    out = tmp_path / "out"
    ingest_to_section_files(
        output_path=out,
        odata="http://example/odata",
        geometries=None,
        http_get=_getter([entity]),  # type: ignore[arg-type]
    )
    dump = tmp_path / "dump.jsonl"
    dump.write_text(json.dumps(entity) + "\n", encoding="utf-8")
    ingest_to_section_files(output_path=out, odata=None, geometries=dump)
    source = json.loads((out / "source.json").read_text(encoding="utf-8"))
    assert source["kind"] == "geometries"
    assert source["odata"] == "http://example/odata"
    assert source["path"] == str(dump)


def test_export_records_odata_url_in_sa1b_and_catalog(tmp_path: Path) -> None:
    level = tmp_path / "tiles" / "001"
    level.mkdir(parents=True)
    tile_path = level / tile_filename("", ".png", 0, 0)
    Image.fromarray(np.full((8, 8), 128, dtype=np.uint8), mode="L").save(tile_path)
    record = _record(11, 7, _box_wkt(1, 1, 6, 6), label=None, type_name=None)
    out = tmp_path / "export"
    out.mkdir()
    (out / "source.json").write_text(
        json.dumps({
            "kind": "odata",
            "odata": "http://connectomes.utah.edu/RC1/OData",
            "filter": DEFAULT_ODATA_FILTER,
        }),
        encoding="utf-8",
    )
    keys = export_section_crops(
        output_path=out,
        z=7,
        records=[record],
        run=_section_run(level, _params(pad=0.0, max_texture=8), mtime=1.0, overlay=True),
        force=False,
    )
    assert keys
    payload = json.loads((out / "images" / f"{keys[0]}.json").read_text(encoding="utf-8"))
    assert payload["image"]["odata"] == "http://connectomes.utah.edu/RC1/OData"
    recorded = json.loads((out / "source.json").read_text(encoding="utf-8"))
    assert recorded["exporter"] == "tiled"


def test_fresh_skip_stamps_odata_on_existing_json(tmp_path: Path) -> None:
    level = tmp_path / "tiles" / "001"
    level.mkdir(parents=True)
    Image.fromarray(np.full((8, 8), 90, dtype=np.uint8), mode="L").save(
        level / tile_filename("", ".png", 0, 0)
    )
    record = _record(4, 1, _box_wkt(1, 1, 6, 6), label="soma")
    out = tmp_path / "export"
    params = _params(pad=0.0, max_texture=8)
    run = _section_run(level, params, mtime=5.0)
    keys = export_section_crops(output_path=out, z=1, records=[record], run=run, force=False)
    json_path = out / "images" / f"{keys[0]}.json"
    crop = out / "images" / f"{keys[0]}.png"
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert "odata" not in payload["image"]
    crop_mtime = crop.stat().st_mtime
    (out / "source.json").write_text(
        json.dumps({"kind": "odata", "odata": "http://example/odata"}),
        encoding="utf-8",
    )
    from nornir_buildmanager.operations.segmentationtraining.freshness import load_section_watermark

    previous = load_section_watermark(out, 1)
    export_section_crops(
        output_path=out, z=1, records=[record], run=run, force=False, previous=previous
    )
    assert crop.stat().st_mtime == crop_mtime
    stamped = json.loads(json_path.read_text(encoding="utf-8"))
    assert stamped["image"]["odata"] == "http://example/odata"


def test_cleanup_backfills_odata_on_crop_json(tmp_path: Path) -> None:
    crop, _mask, _overlay = _annotation_crop_tree(tmp_path)
    key = crop.stem
    (tmp_path / "images" / f"{key}.json").write_text(
        json.dumps({
            "image": {"file_name": crop.name, "width": 8, "height": 8},
            "annotations": [{"id": 99, "area": 16}],
        }),
        encoding="utf-8",
    )
    (tmp_path / "source.json").write_text(
        json.dumps({"kind": "odata", "odata": "http://example/odata"}),
        encoding="utf-8",
    )
    summary = cleanup_annotation_crops(tmp_path)
    assert summary.rewritten_json == 1
    updated = json.loads((tmp_path / "images" / f"{key}.json").read_text(encoding="utf-8"))
    assert updated["image"]["odata"] == "http://example/odata"


def test_write_sa1b_json_records_odata_and_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "crop.json"
    write_sa1b_json(
        path,
        file_name="crop.png",
        width=8,
        height=8,
        annotations=[],
        odata="http://example/odata",
    )
    assert json.loads(path.read_text(encoding="utf-8"))["image"]["odata"] == "http://example/odata"
    assert ensure_sa1b_odata(path, "http://example/odata") is False
    assert ensure_sa1b_odata(path, "http://other/odata") is True
    assert json.loads(path.read_text(encoding="utf-8"))["image"]["odata"] == "http://other/odata"


def test_refresh_odata_forces_ingest_pass_b(tmp_path: Path) -> None:
    entity = _entity(9, 4, _box_wkt(0, 0, 4, 4))
    getter = _getter([entity])
    out = tmp_path / "out"
    ingest_to_section_files(
        output_path=out,
        odata="http://example/odata",
        geometries=None,
        http_get=getter,  # type: ignore[arg-type]
    )
    getter2 = _getter([entity])
    IngestGeometries(
        OutputPath=str(out),
        OData="http://example/odata",
        RefreshOData=True,
        http_get=getter2,  # type: ignore[arg-type]
    )
    assert sum("MosaicShape" in unquote(url) for url in getter2.calls) >= 1  # type: ignore[attr-defined]


def test_refresh_odata_reruns_masks_when_last_modified_changed(tmp_path: Path) -> None:
    """With -RefreshOData: same LastModified → skip; bumped LastModified → mask_only."""
    from nornir_buildmanager.operations.segmentationtraining.freshness import (
        image_rebuild_mode,
        load_section_watermark,
    )

    level = tmp_path / "tiles" / "001"
    level.mkdir(parents=True)
    Image.fromarray(np.full((8, 8), 40, dtype=np.uint8), mode="L").save(
        level / tile_filename("", ".png", 0, 0)
    )
    first = _record(8, 2, _box_wkt(1, 1, 4, 4), last_modified="2020-01-01T00:00:00+00:00")
    out = tmp_path / "export"
    params = _params(pad=0.0, max_texture=8)
    run = _section_run(level, params, mtime=3.0)
    export_section_crops(output_path=out, z=2, records=[first], run=run, force=False)
    crop = next((out / "images").glob("*.png"))
    crop_mtime = crop.stat().st_mtime
    previous = load_section_watermark(out, 2)
    previous_mark = previous.images[0]
    image_path = out / "images" / crop.name
    json_path = out / "images" / f"{previous_mark.key}.json"

    # Same LastModified → skip (DB trigger did not fire; geometry unchanged).
    assert (
        image_rebuild_mode(
            previous_mark,
            previous_mark,
            image_path=image_path,
            json_path=json_path,
            params_hash=params.hash(),
            previous_params_hash=params.hash(),
            tileset_mtime=3.0,
            previous_tileset_mtime=3.0,
            force=False,
            refresh_odata=True,
        )
        == "skip"
    )

    # LastModified bumped (DB trigger fired on MosaicShape change) → mask_only.
    updated = _record(8, 2, _box_wkt(1, 1, 5, 5), last_modified="2021-06-01T00:00:00+00:00")
    from nornir_buildmanager.operations.segmentationtraining.planning import image_watermark
    plans, _ = plan_section_crops(
        [updated],
        params=_params(pad=0.0, max_texture=8, min_process_pixels=16, volume="volume", tile_x_dim=8, tile_y_dim=8),
        tileset=_tileset_for(level, mtime=None),
    )
    updated_mark = image_watermark(plans[0], {updated.id: updated})
    assert (
        image_rebuild_mode(
            updated_mark,
            previous_mark,
            image_path=image_path,
            json_path=json_path,
            params_hash=params.hash(),
            previous_params_hash=params.hash(),
            tileset_mtime=3.0,
            previous_tileset_mtime=3.0,
            force=False,
            refresh_odata=True,
        )
        == "mask_only"
    )

    # Full export with refresh: unchanged record leaves crop PNG untouched.
    export_section_crops(
        output_path=out, z=2, records=[first], run=run, force=False, previous=previous, refresh_odata=True
    )
    assert crop.stat().st_mtime == crop_mtime


def test_section_visit_index_counts_up_for_either_z_direction() -> None:
    """Progress follows visit order, whether the volume walks high Z or low Z first."""
    high_first = "/vol/high"
    low_first = "/vol/low"
    reset_section_visit_order(high_first)
    reset_section_visit_order(low_first)
    assert [section_visit_index(high_first, z) for z in (1136, 941, 206, 205)] == [0, 1, 2, 3]
    assert [section_visit_index(low_first, z) for z in (324, 325, 326)] == [0, 1, 2]
    assert section_visit_index(high_first, 1136) == 0
    reset_section_visit_order(high_first)
    reset_section_visit_order(low_first)


def test_refresh_odata_skip_leaves_existing_overlay(tmp_path: Path) -> None:
    """Skip mode stats overlay vs crop/masks only; rewrites when a mask is newer."""
    from nornir_buildmanager.operations.segmentationtraining.freshness import (
        load_section_watermark,
    )

    level = tmp_path / "tiles" / "001"
    level.mkdir(parents=True)
    Image.fromarray(np.full((8, 8), 40, dtype=np.uint8), mode="L").save(
        level / tile_filename("", ".png", 0, 0)
    )
    first = _record(8, 2, _box_wkt(1, 1, 4, 4), last_modified="2020-01-01T00:00:00+00:00")
    out = tmp_path / "export"
    params = _params(pad=0.0, max_texture=8)
    run = _section_run(level, params, mtime=3.0, overlay=True)
    export_section_crops(output_path=out, z=2, records=[first], run=run, force=False)
    previous = load_section_watermark(out, 2)
    assert previous is not None
    overlay = next((out / "overlays").glob("*.png"))
    overlay_mtime = overlay.stat().st_mtime

    export_section_crops(
        output_path=out, z=2, records=[first], run=run, force=False, previous=previous, refresh_odata=True
    )
    assert overlay.stat().st_mtime == overlay_mtime

    from nornir_buildmanager.operations.segmentationtraining.product_index import (
        get_product_index,
    )

    mask = next((out / "masks").glob("*.png"))
    newer = overlay_mtime + 5.0
    os.utime(mask, (newer, newer))
    get_product_index(out).note("masks", mask.name)
    export_section_crops(
        output_path=out, z=2, records=[first], run=run, force=False, previous=previous, refresh_odata=True
    )
    assert overlay.stat().st_mtime > overlay_mtime

    overlay.unlink()
    get_product_index(out).forget("overlays", overlay.name)
    export_section_crops(
        output_path=out, z=2, records=[first], run=run, force=False, previous=previous, refresh_odata=True
    )
    assert overlay.is_file()


def test_product_index_prefix_and_write_through(tmp_path: Path) -> None:
    """Index lookups and prefix filters stay in memory after one scan."""
    from nornir_buildmanager.operations.segmentationtraining.product_index import (
        drop_product_index,
        get_product_index,
    )

    images = tmp_path / "images"
    masks = tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    crop = images / "RC1_1_D1_X0-1_Y0-1.png"
    kept = masks / "RC1_1_D1_X0-1_Y0-1_9.png"
    other = masks / "other_3.png"
    crop.write_bytes(b"png")
    kept.write_bytes(b"m")
    other.write_bytes(b"o")
    drop_product_index(tmp_path)
    index = get_product_index(tmp_path)
    assert index.exists("images", crop.name)
    assert index.mtime("masks", kept.name) == kept.stat().st_mtime
    assert set(index.iter_names("masks")) == {kept.name, other.name}
    assert list(index.iter_names("missing")) == []
    added = masks / "RC1_1_D1_X0-1_Y0-1_10.png"
    added.write_bytes(b"n")
    index.note_path(added)
    assert index.exists("masks", added.name)
    added.unlink()
    index.forget("masks", added.name)
    assert not index.exists("masks", added.name)
    assert get_product_index(tmp_path) is index
    drop_product_index(tmp_path)


def test_second_lookup_skips_product_folder_listings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """After the index is built, catalog and cleanup lookups do not list those folders again."""
    from nornir_buildmanager.operations.segmentationtraining.catalog import _collect_location_rows
    from nornir_buildmanager.operations.segmentationtraining.cleanup import _candidate_keys
    from nornir_buildmanager.operations.segmentationtraining.pipeline import (
        _iter_crop_images,
        _mask_paths_for_key,
    )
    from nornir_buildmanager.operations.segmentationtraining.product_index import (
        drop_product_index,
        get_product_index,
    )

    key = "Vol_1_D1_X0-1_Y0-1"
    other = "Vol_2_D1_X0-1_Y0-1"
    images = tmp_path / "images"
    masks = tmp_path / "masks"
    ignored = tmp_path / "ignored"
    images.mkdir()
    masks.mkdir()
    ignored.mkdir()
    (images / f"{key}.json").write_text(
        json.dumps({"annotations": [{"id": 5, "area": 10}]}),
        encoding="utf-8",
    )
    (images / f"{key}.png").write_bytes(b"png")
    (images / f"{key}.jpg").write_bytes(b"jpg")
    (masks / f"{key}_5.png").write_bytes(b"m")
    (ignored / f"{other}_9.png").write_bytes(b"i")
    drop_product_index(tmp_path)
    get_product_index(tmp_path)

    listed = {"images", "masks", "ignored"}
    original_scandir = os.scandir
    original_glob = Path.glob

    def guarded_scandir(path, *args, **kwargs):
        if Path(path).name in listed:
            raise AssertionError(f"unexpected scandir {path}")
        return original_scandir(path, *args, **kwargs)

    def guarded_glob(self: Path, pattern: str):
        if self.name in listed:
            raise AssertionError(f"unexpected glob {self} {pattern}")
        return original_glob(self, pattern)

    monkeypatch.setattr(os, "scandir", guarded_scandir)
    monkeypatch.setattr(Path, "glob", guarded_glob)

    keyed = list(_collect_location_rows(tmp_path, {}, set(), z=1, image_keys={key}))
    assert {(row["location_id"], row["image_key"]) for row in keyed} == {(5, key)}
    walked = list(_collect_location_rows(tmp_path, {}, set(), z=None, image_keys=None))
    assert {(row["location_id"], row["image_key"]) for row in walked} == {(5, key), (9, other)}
    assert _candidate_keys(tmp_path, None) == [key, other]
    assert [path.name for path in _iter_crop_images(tmp_path)] == [f"{key}.png"]
    assert _mask_paths_for_key(tmp_path, key, None) == [str(masks / f"{key}_5.png")]
    assert _mask_paths_for_key(tmp_path, key, [5]) == [str(masks / f"{key}_5.png")]


def test_ignore_move_updates_product_index_without_rescan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Moving a mask into ignored/ is visible in the index without another folder scan."""
    from nornir_buildmanager.operations.segmentationtraining.catalog import (
        apply_ignore_moves,
        save_ignore_ids,
    )
    from nornir_buildmanager.operations.segmentationtraining.product_index import (
        drop_product_index,
        get_product_index,
    )

    name = "Vol_1_D1_X0-1_Y0-1_5.png"
    masks = tmp_path / "masks"
    masks.mkdir()
    (masks / name).write_bytes(b"m")
    drop_product_index(tmp_path)
    index = get_product_index(tmp_path)
    assert index.exists("masks", name)

    listed = {"images", "masks", "ignored"}
    original_scandir = os.scandir
    original_glob = Path.glob

    def guarded_scandir(path, *args, **kwargs):
        if Path(path).name in listed:
            raise AssertionError(f"unexpected scandir {path}")
        return original_scandir(path, *args, **kwargs)

    def guarded_glob(self: Path, pattern: str):
        if self.name in listed:
            raise AssertionError(f"unexpected glob {self} {pattern}")
        return original_glob(self, pattern)

    monkeypatch.setattr(os, "scandir", guarded_scandir)
    monkeypatch.setattr(Path, "glob", guarded_glob)

    save_ignore_ids(tmp_path, [5])
    assert apply_ignore_moves(tmp_path) == 1
    assert not index.exists("masks", name)
    assert index.exists("ignored", name)
    assert (tmp_path / "ignored" / name).is_file()
    assert not (masks / name).exists()


def test_purge_empty_section_deletes_members_without_per_key_glob(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty-section purge must use the folder index, not one directory listing per image key."""
    from nornir_buildmanager.operations.segmentationtraining.pipeline import _purge_empty_section
    from nornir_buildmanager.operations.segmentationtraining.product_index import drop_product_index

    key = "RC2_211_D1_X0-1_Y0-1"
    other = "RC2_212_D1_X0-1_Y0-1"
    masks = tmp_path / "masks"
    masks.mkdir()
    stale = masks / f"{key}_14.png"
    kept = masks / f"{other}_9.png"
    stale.write_bytes(b"stale")
    kept.write_bytes(b"kept")
    save_section_watermark(
        tmp_path,
        211,
        SectionWatermark(
            ids=[14],
            max_last_modified="2020-01-01T00:00:00+00:00",
            tileset_mtime=1.0,
            params_hash="hash",
            image_keys=[key],
        ),
    )
    drop_product_index(tmp_path)

    def fail_glob(self: Path, pattern: str) -> list[Path]:
        raise AssertionError(f"unexpected directory glob {self} {pattern}")

    monkeypatch.setattr(Path, "glob", fail_glob)
    _purge_empty_section(tmp_path, 211)
    assert not stale.exists()
    assert kept.is_file()
    assert not (work_root(tmp_path) / "section_211.meta.json").exists()
    drop_product_index(tmp_path)


def test_ingest_geometries_jsonl_and_value_array(tmp_path: Path) -> None:
    entity = _entity(5, 3, _box_wkt(0, 0, 10, 10), label="")
    jsonl = tmp_path / "dump.jsonl"
    jsonl.write_text(json.dumps(entity) + "\n", encoding="utf-8")
    ingest_to_section_files(output_path=tmp_path / "out1", odata=None, geometries=jsonl)
    records = load_section_records(tmp_path / "out1", 3)
    assert len(records) == 1
    assert records[0].category_name() == "Cell"
    assert records[0].type_code == LocationType.POLYGON

    dump = tmp_path / "dump.json"
    dump.write_text(json.dumps({"value": [entity]}), encoding="utf-8")
    ingest_to_section_files(output_path=tmp_path / "out2", odata=None, geometries=dump)
    assert load_section_records(tmp_path / "out2", 3)[0].id == 5


def test_ingest_skips_curvepolygon(tmp_path: Path) -> None:
    entity = _entity(1, 1, "CURVEPOLYGON(CIRCULARSTRING(0 0, 1 1, 0 0))")
    path = tmp_path / "dump.jsonl"
    path.write_text(json.dumps(entity) + "\n", encoding="utf-8")
    ingest_to_section_files(output_path=tmp_path / "out", odata=None, geometries=path)
    assert load_section_records(tmp_path / "out", 1) == []


def test_ingest_skips_point_polyline_circle_wkt(tmp_path: Path) -> None:
    rows = [
        _entity(1, 2, "POINT (0 0)"),
        _entity(2, 2, "LINESTRING(0 0, 10 10)"),
        _entity(3, 2, "CIRCLE((5 5), 3)"),
        _entity(4, 2, _box_wkt(0, 0, 4, 4), type_code=LocationType.POINT),
        _entity(5, 2, _box_wkt(0, 0, 4, 4)),
    ]
    path = tmp_path / "dump.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    ingest_to_section_files(output_path=tmp_path / "out", odata=None, geometries=path)
    kept = load_section_records(tmp_path / "out", 2)
    assert [record.id for record in kept] == [5]


def test_mock_odata_two_phase_and_pass_b_skip(tmp_path: Path) -> None:
    entity = _entity(9, 4, _box_wkt(0, 0, 4, 4))
    getter = _getter([entity])
    out = tmp_path / "out"
    ingest_to_section_files(
        output_path=out,
        odata="http://example/odata",
        geometries=None,
        http_get=getter,  # type: ignore[arg-type]
    )
    decoded = [unquote(url) for url in getter.calls]  # type: ignore[attr-defined]
    assert any("MosaicShape" in url for url in decoded)
    assert any("LastModified" in url and "MosaicShape" not in unquote(url) for url in getter.calls)  # type: ignore[attr-defined]
    first_pass_b = _polygon_pass_b_count(getter)

    getter2 = _getter([entity])
    ingest_to_section_files(
        output_path=out,
        odata="http://example/odata",
        geometries=None,
        http_get=getter2,  # type: ignore[arg-type]
    )
    assert _polygon_pass_b_count(getter2) == 0
    assert any(_is_circle_query(url) for url in getter2.calls)  # type: ignore[attr-defined]
    assert load_section_records(out, 4)[0].id == 9
    assert load_section_records(out, 4)[0].type_code == LocationType.POLYGON
    assert first_pass_b >= 1


def test_ingest_persists_curved_polygon_type_code(tmp_path: Path) -> None:
    entity = _entity(12, 2, _box_wkt(0, 0, 8, 8), type_code=LocationType.CURVEPOLYGON)
    path = tmp_path / "dump.jsonl"
    path.write_text(json.dumps(entity) + "\n", encoding="utf-8")
    ingest_to_section_files(output_path=tmp_path / "out", odata=None, geometries=path)
    records = load_section_records(tmp_path / "out", 2)
    assert records[0].type_code == LocationType.CURVEPOLYGON


def test_odata_refetches_when_cached_type_code_missing(tmp_path: Path) -> None:
    entity = _entity(9, 4, _box_wkt(0, 0, 4, 4), type_code=LocationType.CURVEPOLYGON)
    out = tmp_path / "out"
    stale = LocationRecord(
        id=9,
        z=4,
        wkt=_box_wkt(0, 0, 4, 4),
        parent_id=10,
        off_edge=False,
        last_modified=datetime.fromisoformat("2020-01-01T00:00:00+00:00"),
        type_id=1,
        type_name="Cell",
        structure_label=None,
        type_code=None,
    )
    from nornir_buildmanager.operations.segmentationtraining.ingest import write_section_jsonl

    write_section_jsonl(out, [stale], prune_missing=False)
    getter = _getter([entity])
    ingest_to_section_files(
        output_path=out,
        odata="http://example/odata",
        geometries=None,
        http_get=getter,  # type: ignore[arg-type]
    )
    assert sum("MosaicShape" in unquote(url) for url in getter.calls) >= 1  # type: ignore[attr-defined]
    assert load_section_records(out, 4)[0].type_code == LocationType.CURVEPOLYGON


def test_odata_z_filter_collapses_runs_and_keeps_gaps() -> None:
    zs = list(range(1, 11)) + list(range(13, 37)) + [39] + list(range(41, 46))
    assert _odata_z_filter(zs) == (
        "(Z ge 1 and Z le 10) or (Z ge 13 and Z le 36) or Z eq 39 or (Z ge 41 and Z le 45)"
    )
    or_eq = "(" + DEFAULT_ODATA_FILTER + ") and (" + " or ".join(f"Z eq {z}" for z in zs) + ")"
    ranged = _combined_z_filter(DEFAULT_ODATA_FILTER, zs)
    assert estimate_odata_filter_nodes(or_eq) > ODATA_MAX_FILTER_NODES
    assert estimate_odata_filter_nodes(ranged) <= ODATA_MAX_FILTER_NODES - ODATA_FILTER_NODE_MARGIN
    chunks = list(_chunk_z_for_odata_filter(zs, DEFAULT_ODATA_FILTER))
    assert chunks == [zs]


def test_sparse_z_is_split_under_node_limit() -> None:
    zs = list(range(1, 160, 2))
    chunks = list(_chunk_z_for_odata_filter(zs, DEFAULT_ODATA_FILTER))
    budget = ODATA_MAX_FILTER_NODES - ODATA_FILTER_NODE_MARGIN
    assert len(chunks) > 1
    assert sorted(z for chunk in chunks for z in chunk) == zs
    for chunk in chunks:
        assert estimate_odata_filter_nodes(_combined_z_filter(DEFAULT_ODATA_FILTER, chunk)) <= budget


@given(st.lists(st.integers(min_value=1, max_value=400), min_size=1, max_size=120))
@settings(max_examples=40)
def test_chunk_z_covers_values_under_node_budget(zs: list[int]) -> None:
    chunks = list(_chunk_z_for_odata_filter(zs, DEFAULT_ODATA_FILTER))
    budget = ODATA_MAX_FILTER_NODES - ODATA_FILTER_NODE_MARGIN
    assert sorted({z for chunk in chunks for z in chunk}) == sorted(set(zs))
    for chunk in chunks:
        assert estimate_odata_filter_nodes(_combined_z_filter(DEFAULT_ODATA_FILTER, chunk)) <= budget


def test_odata_pass_b_uses_z_ranges(tmp_path: Path) -> None:
    zs = list(range(1, 11)) + list(range(13, 37)) + [39] + list(range(41, 46))
    entities = [_entity(index, z, _box_wkt(0, 0, 2, 2)) for index, z in enumerate(zs, start=1)]
    getter = _getter(entities)
    ingest_to_section_files(
        output_path=tmp_path / "out",
        odata="http://example/odata",
        geometries=None,
        http_get=getter,  # type: ignore[arg-type]
    )
    pass_b = [
        unquote(url)
        for url in getter.calls  # type: ignore[attr-defined]
        if "MosaicShape" in unquote(url) and not _is_circle_query(url)
    ]
    assert len(pass_b) == 1
    assert "Z ge 1 and Z le 10" in pass_b[0]
    assert "Z eq 1 or Z eq 2" not in pass_b[0]


def test_section_freshness_id_set_and_last_modified(tmp_path: Path) -> None:
    records = [_record(1, 2, _box_wkt(0, 0, 2, 2)), _record(2, 2, _box_wkt(4, 4, 6, 6))]
    params = _params()
    watermark = SectionWatermark(
        ids=[1, 2],
        max_last_modified=max(item.last_modified for item in records).isoformat(),
        tileset_mtime=10.0,
        params_hash=params.hash(),
    )
    save_section_watermark(tmp_path, 2, watermark)
    assert section_is_fresh(records, watermark=watermark, params=params, tileset_mtime=10.0, force=False)
    # LastModified bumped → stale (DB trigger fires on MosaicShape change).
    edited = [_record(1, 2, _box_wkt(0, 0, 2, 2), last_modified="2021-01-01T00:00:00+00:00"), records[1]]
    assert not section_is_fresh(edited, watermark=watermark, params=params, tileset_mtime=10.0, force=False)
    deleted = [records[0]]
    assert not section_is_fresh(deleted, watermark=watermark, params=params, tileset_mtime=10.0, force=False)
    assert not section_is_fresh(records, watermark=watermark, params=params, tileset_mtime=10.0, force=True)


def test_choose_downsample_small_compact_and_long() -> None:
    available = [1, 2, 4, 8]
    small = choose_downsample(
        width_mosaic=32,
        height_mosaic=32,
        finest=1,
        available=available,
        max_texture=4096,
        min_process_pixels=16,
    )
    compact = choose_downsample(
        width_mosaic=8000,
        height_mosaic=8000,
        finest=1,
        available=available,
        max_texture=4096,
        min_process_pixels=16,
    )
    long_process = choose_downsample(
        width_mosaic=20000,
        height_mosaic=200,
        finest=1,
        available=available,
        max_texture=4096,
        min_process_pixels=16,
    )
    assert small == 1
    assert compact == 2
    assert long_process == 8


def _plan_kwargs(**overrides: object) -> dict:
    tile_x = int(overrides.pop("tile_x_dim", 1024))  # type: ignore[arg-type]
    tile_y = int(overrides.pop("tile_y_dim", 1024))  # type: ignore[arg-type]
    available = list(overrides.pop("available", [1, 2, 4, 8]))  # type: ignore[arg-type]
    params = ExportParams(
        pad=float(overrides.pop("pad", 0.0)),  # type: ignore[arg-type]
        downsample=int(overrides.pop("downsample", 1)),  # type: ignore[arg-type]
        max_texture=int(overrides.pop("max_texture", 1024)),  # type: ignore[arg-type]
        min_process_pixels=int(overrides.pop("min_process_pixels", 16)),  # type: ignore[arg-type]
        include_off_edge=False,
        channel="TEM",
        filter_name="Leveled",
        volume=str(overrides.pop("volume", "volume")),
        tile_shape=Shape.from_xy(x=tile_x, y=tile_y),
    )
    overrides.pop("max_tiles_x", None)
    overrides.pop("max_tiles_y", None)
    if overrides:
        raise TypeError(f"unexpected plan overrides: {sorted(overrides)}")
    tileset = ResolvedTileset(
        tile_shape=Shape.from_xy(x=tile_x, y=tile_y),
        available=available,
        level_dirs={},
        prefix="",
        postfix=".png",
        mtime=None,
    )
    return {"params": params, "tileset": tileset}


def test_long_mask_stays_at_requested_downsample_and_splits() -> None:
    record = _record(3, 1, _box_wkt(0, 0, 1124, 100))
    plans, polygons = plan_section_crops([record], **_plan_kwargs())
    assert len(plans) == 2
    assert {plan.downsample for plan in plans} == {1}
    assert {plan.window_of[3][1] for plan in plans} == {2}
    origins = {(plan.window.origin_x, plan.window.origin_y) for plan in plans}
    assert origins == {(-512, 0), (512, 0)}
    for plan in plans:
        width, height = plan.output_size()
        origin_x, origin_y = plan.mosaic_origin()
        rings = pixel_rings_in_crop(
            polygons[3],
            origin_x=origin_x,
            origin_y=origin_y,
            downsample=1.0,
            width=width,
            height=height,
        )
        xs = [pt[0] for ring in rings[0] for pt in ring]
        ys = [pt[1] for ring in rings[0] for pt in ring]
        assert rings
        assert max(xs) <= width
        assert max(ys) <= height
        assert min(xs) >= 0
        overlap = min(1124, plan.window.origin_x + plan.window.width) - max(0, plan.window.origin_x)
        assert overlap >= 512


def test_split_mask_overview_lists_clickable_parts(tmp_path: Path) -> None:
    from nornir_buildmanager.operations.segmentationtraining.freshness import ImageWatermark
    from nornir_buildmanager.operations.segmentationtraining.overview import write_split_mask_overviews

    output = tmp_path / "crops"
    left = ImageWatermark(
        key="Vol_1_D1_X0-8_Y0-8", downsample=1, ix0=0, ix1=1, iy0=0, iy1=1,
        member_ids=[3], max_last_modified="", origin_x=0, origin_y=0, width=8, height=8,
    )
    right = ImageWatermark(
        key="Vol_1_D1_X8-16_Y0-8", downsample=1, ix0=1, ix1=2, iy0=0, iy1=1,
        member_ids=[3], max_last_modified="", origin_x=8, origin_y=0, width=8, height=8,
    )
    for mark, fill in ((left, 255), (right, 255)):
        folder = output / "masks"
        folder.mkdir(parents=True, exist_ok=True)
        Image.new("L", (8, 8), fill).save(folder / f"{mark.key}_3.png")
    assert write_split_mask_overviews(output, [left, right], {3}, max_edge=8, png=True) == 1
    payload = json.loads((output / "overlays" / "parts" / "3.json").read_text(encoding="utf-8"))
    assert (payload["width"], payload["height"]) == (16, 8)
    assert (payload["gridColumns"], payload["gridRows"]) == (2, 1)
    assert [(part["imageKey"], part["x"], part["gridX"]) for part in payload["parts"]] == [
        (left.key, 0, 0),
        (right.key, 8, 1),
    ]
    with Image.open(output / "overlays" / "parts" / "3.png") as overview:
        assert overview.size == (16, 8)
    assert write_split_mask_overviews(output, [left], {3}, max_edge=8) == 0
    assert not (output / "overlays" / "parts" / "3.json").exists()


def test_split_overview_keeps_a_1x3_tile_stack(tmp_path: Path) -> None:
    from nornir_buildmanager.operations.segmentationtraining.freshness import ImageWatermark
    from nornir_buildmanager.operations.segmentationtraining.overview import write_split_mask_overviews

    output = tmp_path / "crops"
    marks = []
    for row in range(3):
        mark = ImageWatermark(
            key=f"Vol_1_D1_X0-1024_Y{row * 1024}-{(row + 1) * 1024}",
            downsample=1, ix0=0, ix1=1, iy0=row, iy1=row + 1,
            member_ids=[9], max_last_modified="",
            origin_x=0, origin_y=row * 1024, width=1024, height=1024,
        )
        marks.append(mark)
        folder = output / "masks"
        folder.mkdir(parents=True, exist_ok=True)
        Image.new("L", (1024, 1024), 255).save(folder / f"{mark.key}_9.png")
    assert write_split_mask_overviews(output, marks, {9}, max_edge=1024, png=True) == 1
    payload = json.loads((output / "overlays" / "parts" / "9.json").read_text(encoding="utf-8"))
    assert (payload["width"], payload["height"]) == (1024, 3072)
    assert (payload["gridColumns"], payload["gridRows"]) == (1, 3)
    assert [part["gridY"] for part in payload["parts"]] == [0, 1, 2]
    with Image.open(output / "overlays" / "parts" / "9.png") as overview:
        assert overview.size == (1024, 3072)
def test_split_overview_writes_the_png_only_when_asked(tmp_path: Path) -> None:
    from nornir_buildmanager.operations.segmentationtraining.freshness import ImageWatermark
    from nornir_buildmanager.operations.segmentationtraining.overview import write_split_mask_overviews

    output = tmp_path / "crops"
    marks = [
        ImageWatermark(
            key=f"Vol_1_D1_X{x}-{x + 8}_Y0-8", downsample=1, ix0=i, ix1=i + 1, iy0=0, iy1=1,
            member_ids=[5], max_last_modified="", origin_x=x, origin_y=0, width=8, height=8,
        )
        for i, x in enumerate((0, 8))
    ]
    (output / "masks").mkdir(parents=True)
    for mark in marks:
        Image.new("L", (8, 8), 255).save(output / "masks" / f"{mark.key}_5.png")
    assert write_split_mask_overviews(output, marks, {5}, max_edge=8) == 1
    assert (output / "overlays" / "parts" / "5.json").is_file()
    assert not (output / "overlays" / "parts" / "5.png").exists()
    assert write_split_mask_overviews(output, marks, {5}, max_edge=8, png=True) == 1
    assert (output / "overlays" / "parts" / "5.png").is_file()




def test_contained_mask_uses_nearest_center_once() -> None:
    record = _record(1, 1, _box_wkt(700, 700, 1000, 1000))
    plans, _polygons = plan_section_crops([record], **_plan_kwargs())
    assert len(plans) == 1
    assert plans[0].window_of[1] == (0, 1)
    assert (plans[0].window.origin_x, plans[0].window.origin_y) == (512, 512)
    assert plans[0].image_key.endswith("_D1_X512-1536_Y512-1536")


def test_masks_share_image_only_when_they_choose_the_same_window() -> None:
    near = _record(1, 1, _box_wkt(700, 700, 900, 900))
    also_near = _record(2, 1, _box_wkt(720, 720, 880, 880))
    shared, _polygons = plan_section_crops([near, also_near], **_plan_kwargs())
    assert len(shared) == 1
    assert set(shared[0].location_ids) == {1, 2}

    left = _record(1, 1, _box_wkt(400, 400, 600, 600))
    right = _record(2, 1, _box_wkt(700, 700, 900, 900))
    separate, _polygons = plan_section_crops([left, right], **_plan_kwargs())
    assert len(separate) == 2
    by_id = {plan.location_ids[0]: plan.window.origin_x for plan in separate}
    assert by_id[1] == 0
    assert by_id[2] == 512


def test_legacy_exporter_coarsens_a_long_mask_to_one_crop() -> None:
    record = _record(1, 1, _box_wkt(0, 0, 2500, 100))
    kwargs = _plan_kwargs()
    tiled, _polygons = plan_section_crops([record], **kwargs)
    legacy, _polygons = plan_section_crops([record], exporter=EXPORTER_LEGACY, **kwargs)
    assert len(tiled) > 1
    assert {plan.downsample for plan in tiled} == {1}
    assert len(legacy) == 1
    assert legacy[0].downsample > 1
    assert legacy[0].window_of[1] == (0, 1)


def test_exporter_geometry_versions_hash_apart() -> None:
    tiled = _params()
    legacy = _params(geometry_version=geometry_version_for(EXPORTER_LEGACY))
    assert tiled.geometry_version == GEOMETRY_TILED
    assert legacy.geometry_version == GEOMETRY_LEGACY
    assert tiled.hash() != legacy.hash()


def _min_phase_overlap_width(x0: int, x1: int, crop: int, phase: int) -> int:
    """Smallest positive x-overlap of one non-overlapping phase with [x0, x1]."""
    widths: list[int] = []
    k_min = (x0 - crop - phase) // crop - 1
    k_max = (x1 - phase + crop - 1) // crop + 1
    for k in range(k_min, k_max + 1):
        origin = phase + k * crop
        overlap = min(x1, origin + crop) - max(x0, origin)
        if overlap > 0:
            widths.append(overlap)
    return min(widths) if widths else 0


@given(
    x0=st.integers(min_value=-4000, max_value=4000),
    width=st.integers(min_value=1025, max_value=2048),
    height=st.integers(min_value=1, max_value=512),
)
@example(x0=0, width=1124, height=100)
@settings(max_examples=40, deadline=None)
def test_split_phase_maximizes_minimum_piece_width(x0: int, width: int, height: int) -> None:
    crop = 1024
    x1 = x0 + width
    ring = (
        (float(x0), 0.0),
        (float(x1), 0.0),
        (float(x1), float(height)),
        (float(x0), float(height)),
        (float(x0), 0.0),
    )
    windows = place_mask_windows(
        [(ring,)],
        (float(x0), 0.0, float(x1), float(height)),
        downsample=1,
        crop_width=crop,
        crop_height=crop,
    )
    assert len(windows) >= 2
    chosen = min(
        min(x1, window.origin_x + window.width) - max(x0, window.origin_x)
        for window in windows
    )
    best = max(_min_phase_overlap_width(x0, x1, crop, phase) for phase in (0, crop // 2))
    assert chosen >= best
    assert len({window.origin_x % crop for window in windows}) == 1
    assert len({window.origin_y % crop for window in windows}) == 1


def test_group_identical_snaps() -> None:
    from nornir_buildmanager.operations.segmentationtraining.geometry import TileRect

    snap = TileRect(0, 2, 0, 2)
    groups = group_snaps([(1, snap, snap, 1), (2, snap, snap, 1)], max_tiles_x=8, max_tiles_y=8)
    assert len(groups) == 1
    assert set(groups[0].location_ids) == {1, 2}


def test_submit_bounded_does_not_grow_unbounded_queue() -> None:
    peaks: list[int] = []
    submitted = 0

    def submit(_item: int) -> int:
        nonlocal submitted
        submitted += 1
        return submitted

    list(submit_bounded(submit, range(20), max_in_flight=3, on_in_flight=peaks.append))
    assert max(peaks) <= 3
    assert submitted == 20


def test_encode_coco_rle_fortran_ones() -> None:
    mask = np.ones((2, 2), dtype=bool)
    rle = encode_coco_rle(mask)
    assert rle["size"] == [2, 2]
    assert rle["counts"] == [0, 4]


def test_empty_label_still_exported(tmp_path: Path) -> None:
    level = tmp_path / "tiles" / "001"
    level.mkdir(parents=True)
    tile_path = level / tile_filename("", ".png", 0, 0)
    Image.fromarray(np.full((8, 8), 128, dtype=np.uint8), mode="L").save(tile_path)
    record = _record(11, 7, _box_wkt(1, 1, 6, 6), label=None, type_name=None)
    out = tmp_path / "export"
    params = _params(pad=0.0, max_texture=8)
    keys = export_section_crops(
        output_path=out,
        z=7,
        records=[record],
        run=_section_run(level, params, mtime=1.0, overlay=True),
        force=False,
    )
    assert keys
    assert keys[0].startswith("TestVolume_7_")
    payload = json.loads((out / "images" / f"{keys[0]}.json").read_text(encoding="utf-8"))
    assert payload["annotations"][0]["category_name"] == "unlabeled"
    assert payload["image"]["downsample"] == 1
    assert payload["image"]["file_name"] == f"{keys[0]}.png"
    assert payload["image"]["volume"] == "TestVolume"
    assert (out / "images" / f"{keys[0]}.png").is_file()
    assert (out / "images" / f"{keys[0]}.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert (out / "masks" / f"{keys[0]}_{record.id}.png").is_file()
    overlay = np.asarray(Image.open(out / "overlays" / f"{keys[0]}.png").convert("RGB"))
    crop = np.asarray(Image.open(out / "images" / f"{keys[0]}.png").convert("RGB"))
    assert overlay.shape == crop.shape
    assert np.array_equal(overlay[0, 0], crop[0, 0])
    interior = overlay[3, 3]
    assert interior[0] > interior[1]
    assert interior[0] > interior[2]


def test_write_overlay_red_is_quarter_transparent(tmp_path: Path) -> None:
    tem = tmp_path / "tem.png"
    mask_path = tmp_path / "mask.png"
    out = tmp_path / "overlay.png"
    Image.fromarray(np.full((4, 4, 3), 128, dtype=np.uint8), mode="RGB").save(tem)
    mask = np.zeros((4, 4), dtype=np.uint8)
    mask[1:3, 1:3] = 255
    Image.fromarray(mask, mode="L").save(mask_path)
    write_overlay(out, width=4, height=4, mask_paths=[str(mask_path)], tem_path=tem)
    overlay = np.asarray(Image.open(out).convert("RGB"))
    assert np.array_equal(overlay[0, 0], (128, 128, 128))
    tem_rgb = np.full((4, 4, 3), 128 / 255.0)
    hue, chroma, _color_luma = rgb_to_hcl(OVERLAY_COLORS[0])
    luma = perceptual_luma(tem_rgb)[1, 1]
    limited = np.minimum(chroma, max_chroma_at_luma(hue, luma))
    full = hcl_to_rgb(hue, limited, luma)
    expected = np.clip(
        np.rint(((1.0 - _OVERLAY_COLOR_ALPHA) * tem_rgb[1, 1] + _OVERLAY_COLOR_ALPHA * full) * 255.0),
        0,
        255,
    ).astype(np.uint8)
    assert _OVERLAY_COLOR_ALPHA == 0.25
    assert np.array_equal(overlay[1, 1], expected)


def _annotation_crop_tree(root: Path, key: str = "RC2_1_D1_X0-0_Y0-0") -> tuple[Path, Path, Path]:
    images = root / "images"
    masks = root / "masks"
    overlays = root / "overlays"
    images.mkdir(parents=True, exist_ok=True)
    masks.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((8, 8, 3), 128, dtype=np.uint8), mode="RGB").save(images / f"{key}.png")
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[2:6, 2:6] = 255
    Image.fromarray(mask, mode="L").save(masks / f"{key}_99.png")
    return images / f"{key}.png", masks / f"{key}_99.png", overlays / f"{key}.png"


def test_repair_overlays_writes_missing(tmp_path: Path) -> None:
    crop, _mask, overlay = _annotation_crop_tree(tmp_path)
    crop_bytes = crop.read_bytes()
    assert not overlay.is_file()
    assert repair_overlays(tmp_path) == 1
    assert overlay.is_file()
    assert crop.read_bytes() == crop_bytes
    image = np.asarray(Image.open(overlay).convert("RGB"))
    assert image[0, 0, 0] == image[0, 0, 1]
    assert image[3, 3, 0] > image[3, 3, 1]


def test_repair_overlays_rewrites_existing(tmp_path: Path) -> None:
    _crop, _mask, overlay = _annotation_crop_tree(tmp_path)
    overlay.parent.mkdir(parents=True, exist_ok=True)
    overlay.write_bytes(b"stale-overlay")
    assert repair_overlays(tmp_path) == 1
    with Image.open(overlay) as image:
        assert image.size == (8, 8)


def test_repair_annotation_overlays_writes_gallery(tmp_path: Path) -> None:
    _annotation_crop_tree(tmp_path)
    RepairAnnotationOverlays(OutputPath=str(tmp_path))
    assert (tmp_path / "overlays" / "RC2_1_D1_X0-0_Y0-0.png").is_file()
    rows = list_catalog_rows(tmp_path)
    assert len(rows) == 1
    assert rows[0]["location_id"] == 99
    assert rows[0]["image_relpath"].endswith(".png")


def test_repair_overlays_sections_filter(tmp_path: Path) -> None:
    _annotation_crop_tree(tmp_path, "RC2_1_D1_X0-0_Y0-0")
    _annotation_crop_tree(tmp_path, "RC2_2_D1_X0-0_Y0-0")
    assert repair_overlays(tmp_path, sections=[2]) == 1
    assert not (tmp_path / "overlays" / "RC2_1_D1_X0-0_Y0-0.png").is_file()
    assert (tmp_path / "overlays" / "RC2_2_D1_X0-0_Y0-0.png").is_file()


def test_fresh_section_export_skips_restitch(tmp_path: Path) -> None:
    level = tmp_path / "tiles" / "001"
    level.mkdir(parents=True)
    Image.fromarray(np.full((8, 8), 90, dtype=np.uint8), mode="L").save(
        level / tile_filename("", ".png", 0, 0)
    )
    record = _record(4, 1, _box_wkt(1, 1, 6, 6), label="soma")
    out = tmp_path / "export"
    params = _params(pad=0.0, max_texture=8)
    run = _section_run(level, params, mtime=5.0)
    export_section_crops(output_path=out, z=1, records=[record], run=run, force=False)
    crop = next((out / "images").glob("*.png"))
    mtime = crop.stat().st_mtime
    from nornir_buildmanager.operations.segmentationtraining.freshness import load_section_watermark

    previous = load_section_watermark(out, 1)
    export_section_crops(output_path=out, z=1, records=[record], run=run, force=False, previous=previous)
    assert crop.stat().st_mtime == mtime


def test_section_rebuild_plan_logs_left_alone_vs_regenerate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    level = tmp_path / "tiles" / "001"
    level.mkdir(parents=True)
    Image.fromarray(np.full((8, 8), 90, dtype=np.uint8), mode="L").save(
        level / tile_filename("", ".png", 0, 0)
    )
    record = _record(4, 1, _box_wkt(1, 1, 6, 6), label="soma")
    out = tmp_path / "export"
    params = _params(pad=0.0, max_texture=8)
    run = _section_run(level, params, mtime=5.0)
    export_section_crops(output_path=out, z=1, records=[record], run=run, force=False)
    from nornir_buildmanager.operations.segmentationtraining.freshness import load_section_watermark
    from nornir_buildmanager.operations.segmentationtraining import pipeline as pipeline_mod

    previous = load_section_watermark(out, 1)
    messages: list[str] = []
    monkeypatch.setattr(pipeline_mod.prettyoutput, "Log", messages.append)
    export_section_crops(output_path=out, z=1, records=[record], run=run, force=False, previous=previous)
    rebuild = [msg for msg in messages if "left alone" in msg]
    assert len(rebuild) == 1
    assert "1 annotation(s) left alone" in rebuild[0]
    assert "0 need regeneration" in rebuild[0]
    assert "crops skip=1" in rebuild[0]


def test_mask_only_when_geometry_changes_but_tiles_do_not(tmp_path: Path) -> None:
    level = tmp_path / "tiles" / "001"
    level.mkdir(parents=True)
    Image.fromarray(np.full((8, 8), 40, dtype=np.uint8), mode="L").save(
        level / tile_filename("", ".png", 0, 0)
    )
    first = _record(8, 2, _box_wkt(1, 1, 4, 4), last_modified="2020-01-01T00:00:00+00:00")
    out = tmp_path / "export"
    params = _params(pad=0.0, max_texture=8)
    run = _section_run(level, params, mtime=3.0)
    export_section_crops(output_path=out, z=2, records=[first], run=run, force=False)
    crop = next((out / "images").glob("*.png"))
    crop_mtime = crop.stat().st_mtime
    from nornir_buildmanager.operations.segmentationtraining.freshness import load_section_watermark

    previous = load_section_watermark(out, 2)
    edited = _record(8, 2, _box_wkt(1, 1, 5, 5), last_modified="2022-01-01T00:00:00+00:00")
    export_section_crops(output_path=out, z=2, records=[edited], run=run, force=False, previous=previous)
    assert crop.stat().st_mtime == crop_mtime
    payload = json.loads(next((out / "images").glob("*.json")).read_text(encoding="utf-8"))
    assert payload["annotations"][0]["last_modified"].startswith("2022-01-01")


def _export_base(tmp_path: Path, out: Path) -> SectionCropRun:
    level = tmp_path / "tiles" / "001"
    level.mkdir(parents=True, exist_ok=True)
    for ix in (0, 4, 5):
        Image.fromarray(np.full((8, 8), 40, dtype=np.uint8), mode="L").save(
            level / tile_filename("", ".png", ix, 0)
        )
    return _section_run(
        level,
        _params(pad=0.0, max_texture=8, volume="TestVolume"),
        mtime=3.0,
    )


def test_update_prunes_removed_masks_and_leaves_survivors(tmp_path: Path) -> None:
    from nornir_buildmanager.operations.segmentationtraining.freshness import load_section_watermark

    out = tmp_path / "export"
    base = _export_base(tmp_path, out)
    kept = _record(8, 2, _box_wkt(1, 1, 4, 4))
    dropped = _record(9, 2, _box_wkt(1, 1, 4, 4))
    export_section_crops(output_path=out, z=2, run=base, records=[kept, dropped], force=False)  # type: ignore[arg-type]
    previous = load_section_watermark(out, 2)
    kept_mask = next(path for path in (out / "masks").glob("*.png") if path.name.endswith("_8.png"))
    dropped_mask = next(path for path in (out / "masks").glob("*.png") if path.name.endswith("_9.png"))
    crop = out / "images" / f"{kept_mask.name[: -len('_8.png')]}.png"
    crop_mtime = crop.stat().st_mtime
    kept_mtime = kept_mask.stat().st_mtime
    update_section_crops(
        output_path=out,
        z=2,
        run=base,
        records=[kept],
        previous=previous,
    )
    assert not dropped_mask.exists()
    assert kept_mask.stat().st_mtime == kept_mtime
    assert crop.stat().st_mtime == crop_mtime
    payload = json.loads((out / "images" / f"{crop.stem}.json").read_text(encoding="utf-8"))
    assert [item["id"] for item in payload["annotations"]] == [8]
    manifest = (out / "manifest.jsonl").read_text(encoding="utf-8")
    assert "9" not in manifest or '"locationIds":[8]' in manifest.replace(" ", "")


def test_update_prune_unlinks_computed_paths_without_mask_glob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nornir_buildmanager.operations.segmentationtraining.freshness import load_section_watermark

    out = tmp_path / "export"
    base = _export_base(tmp_path, out)
    kept = _record(8, 2, _box_wkt(1, 1, 4, 4))
    dropped_a = _record(9, 2, _box_wkt(1, 1, 4, 4))
    dropped_b = _record(10, 2, _box_wkt(1, 1, 4, 4))
    export_section_crops(output_path=out, z=2, run=base, records=[kept, dropped_a, dropped_b], force=False)  # type: ignore[arg-type]
    previous = load_section_watermark(out, 2)
    masks = [path for path in (out / "masks").glob("*.png") if path.name.endswith(("_9.png", "_10.png"))]
    assert len(masks) == 2
    mask_globs: list[str] = []
    real_glob = Path.glob

    def _tracking_glob(self: Path, pattern: str):
        if self.name == "masks":
            mask_globs.append(pattern)
        return real_glob(self, pattern)

    monkeypatch.setattr(Path, "glob", _tracking_glob)
    update_section_crops(
        output_path=out,
        z=2,
        run=base,
        records=[kept],
        previous=previous,
    )
    assert mask_globs == []
    assert all(not path.exists() for path in masks)
    assert any(path.name.endswith("_8.png") for path in real_glob(out / "masks", "*.png"))


def test_refresh_existing_location_does_not_add_a_crop(tmp_path: Path) -> None:
    out = tmp_path / "export"
    base = _export_base(tmp_path, out)
    kept = _record(8, 2, _box_wkt(1, 1, 4, 4))
    export_section_crops(output_path=out, z=2, run=base, records=[kept], force=False)  # type: ignore[arg-type]
    crop = next((out / "images").glob("*.png"))
    mask = next(path for path in (out / "masks").glob("*.png") if path.name.endswith("_8.png"))
    before_images = {path.name for path in (out / "images").glob("*.png")}
    crop_mtime = crop.stat().st_mtime
    edited = _record(8, 2, _box_wkt(1, 1, 6, 6), last_modified="2022-01-01T00:00:00+00:00")
    keys = refresh_existing_location_masks(out, edited, exporter="legacy")
    assert crop.stem in keys
    assert {path.name for path in (out / "images").glob("*.png")} == before_images
    assert crop.stat().st_mtime == crop_mtime
    assert mask.read_bytes()
    stranger = _record(99, 2, _box_wkt(1, 1, 3, 3))
    assert refresh_existing_location_masks(out, stranger) == []
    assert not any(path.name.endswith("_99.png") for path in (out / "masks").glob("*.png"))
    (out / "ignore.json").write_text("[8, 99]", encoding="utf-8")
    decoy = out / "masks" / "decoy_99.png"
    decoy.write_bytes(b"leave-me")
    refresh_existing_location_masks(out, edited, exporter="legacy")
    assert not mask.exists()
    assert (out / "ignored" / mask.name).is_file()
    assert decoy.read_bytes() == b"leave-me"


def test_record_export_exporter_rejects_unknown_mode(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        record_export_exporter(tmp_path, "sql")


def test_update_remasks_only_a_changed_survivor(tmp_path: Path) -> None:
    from nornir_buildmanager.operations.segmentationtraining.freshness import load_section_watermark

    out = tmp_path / "export"
    base = _export_base(tmp_path, out)
    kept = _record(8, 2, _box_wkt(1, 1, 4, 4))
    other = _record(9, 2, _box_wkt(1, 1, 4, 4))
    export_section_crops(output_path=out, z=2, run=base, records=[kept, other], force=False)  # type: ignore[arg-type]
    previous = load_section_watermark(out, 2)
    crop = next((out / "images").glob("*.png"))
    changed_mask = next(path for path in (out / "masks").glob("*.png") if path.name.endswith("_8.png"))
    other_mask = next(path for path in (out / "masks").glob("*.png") if path.name.endswith("_9.png"))
    crop_mtime = crop.stat().st_mtime
    other_bytes = other_mask.read_bytes()
    edited = _record(8, 2, _box_wkt(1, 1, 6, 6), last_modified="2022-01-01T00:00:00+00:00")
    update_section_crops(
        output_path=out,
        z=2,
        run=base,
        records=[edited, other],
        previous=previous,
    )
    assert crop.stat().st_mtime == crop_mtime
    assert other_mask.read_bytes() == other_bytes
    assert changed_mask.read_bytes() != other_bytes
    payload = json.loads((out / "images" / f"{crop.stem}.json").read_text(encoding="utf-8"))
    by_id = {item["id"]: item for item in payload["annotations"]}
    assert by_id[8]["last_modified"].startswith("2022-01-01")
    assert by_id[9]["last_modified"].startswith("2020-01-01")


def test_update_tag_only_edit_rewrites_manifest_row_without_remask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Questionable tag added or removed (LastModified bumped) changes only ``questionableIds``."""
    from nornir_buildmanager.operations.segmentationtraining import (
        update as update_module,
    )
    from nornir_buildmanager.operations.segmentationtraining.freshness import (
        load_section_watermark,
    )
    from nornir_buildmanager.operations.segmentationtraining.shapes import (
        write_location_shapes,
    )

    out = tmp_path / "export"
    base = _export_base(tmp_path, out)
    odata = "http://example/odata"
    plain = [_entity(8, 2, _box_wkt(1, 1, 4, 4)), _entity(9, 2, _box_wkt(1, 1, 4, 4))]

    def run_update(entities: list[dict]) -> list[LocationRecord]:
        ingest_to_section_files(output_path=out, odata=odata, geometries=None, http_get=_getter(entities))  # type: ignore[arg-type]
        records = load_section_records(out, 2)
        update_section_crops(
            output_path=out, z=2, run=base, records=records, previous=load_section_watermark(out, 2)
        )
        write_location_shapes(out, http_get=_getter([]), refresh=True)  # type: ignore[arg-type]
        return records

    ingest_to_section_files(output_path=out, odata=odata, geometries=None, http_get=_getter(plain))  # type: ignore[arg-type]
    export_section_crops(output_path=out, z=2, run=base, records=load_section_records(out, 2), force=False)  # type: ignore[arg-type]
    write_location_shapes(out, http_get=_getter([]))  # type: ignore[arg-type]
    rows = [json.loads(line) for line in (out / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows and all("questionableIds" not in row for row in rows)

    def products() -> dict[str, tuple[int, bytes]]:
        return {
            f"{path.parent.name}/{path.name}": (path.stat().st_mtime_ns, path.read_bytes())
            for folder in ("images", "masks")
            for path in (out / folder).iterdir()
        }

    before = products()
    redraws: list[object] = []
    real_run_mask_jobs = update_module.run_mask_jobs

    def counting_run_mask_jobs(jobs, **kwargs):  # type: ignore[no-untyped-def]
        redraws.extend(jobs)
        return real_run_mask_jobs(jobs, **kwargs)

    monkeypatch.setattr(update_module, "run_mask_jobs", counting_run_mask_jobs)

    tag = '<Structure><Attrib Name="Questionable" Value="Outline" By="jdoe" /></Structure>'
    tagged = [dict(plain[0], LastModified="2022-01-01T00:00:00Z", Tags=tag), plain[1]]
    records = run_update(tagged)
    by_id = {record.id: record for record in records}
    assert by_id[8].questionable is True and by_id[8].last_modified.year == 2022
    assert by_id[8].mask_modified.year == 2020
    rows = [json.loads(line) for line in (out / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    holding = [row for row in rows if 8 in row["locationIds"]]
    assert holding and all(row["questionableIds"] == [8] for row in holding)
    assert all("questionableIds" not in row for row in rows if 8 not in row["locationIds"])
    assert redraws == [] and products() == before

    untagged = [dict(plain[0], LastModified="2023-01-01T00:00:00Z", Tags=None), plain[1]]
    run_update(untagged)
    rows = [json.loads(line) for line in (out / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all("questionableIds" not in row for row in rows)
    assert redraws == [] and products() == before

    # An outline edit after the tag edits is still remasked.
    moved = [dict(plain[0], LastModified="2024-01-01T00:00:00Z", MosaicShape={"Geometry": {"WellKnownText": _box_wkt(1, 1, 6, 6)}}), plain[1]]
    run_update(moved)
    assert redraws
    crop_json = next((out / "images").glob("*.json"))
    annotations = {item["id"]: item for item in json.loads(crop_json.read_text(encoding="utf-8"))["annotations"]}
    assert annotations[8]["last_modified"].startswith("2024-01-01")
    assert annotations[9]["last_modified"].startswith("2020-01-01")


def test_update_adds_mask_on_existing_crop_without_restitch(tmp_path: Path) -> None:
    from nornir_buildmanager.operations.segmentationtraining.freshness import load_section_watermark

    out = tmp_path / "export"
    base = _export_base(tmp_path, out)
    kept = _record(8, 2, _box_wkt(1, 1, 4, 4))
    extra = _record(11, 2, _box_wkt(1, 1, 4, 4))
    export_section_crops(output_path=out, z=2, run=base, records=[kept], force=False)  # type: ignore[arg-type]
    previous = load_section_watermark(out, 2)
    crop = next((out / "images").glob("*.png"))
    crop_mtime = crop.stat().st_mtime
    update_section_crops(
        output_path=out,
        z=2,
        run=base,
        records=[kept, extra],
        previous=previous,
    )
    assert crop.stat().st_mtime == crop_mtime
    assert (out / "masks").glob(f"{crop.stem}_11.png") or any(
        path.name.endswith("_11.png") for path in (out / "masks").glob("*.png")
    )
    payload = json.loads((out / "images" / f"{crop.stem}.json").read_text(encoding="utf-8"))
    assert {item["id"] for item in payload["annotations"]} == {8, 11}


def test_update_stitches_only_a_new_crop(tmp_path: Path) -> None:
    from nornir_buildmanager.operations.segmentationtraining.freshness import load_section_watermark

    out = tmp_path / "export"
    base = _export_base(tmp_path, out)
    kept = _record(8, 2, _box_wkt(1, 1, 4, 4))
    far = _record(12, 2, _box_wkt(40, 1, 44, 4))
    export_section_crops(output_path=out, z=2, run=base, records=[kept], force=False)  # type: ignore[arg-type]
    previous = load_section_watermark(out, 2)
    existing = {path.name for path in (out / "images").glob("*.png")}
    existing_mtime = {path.name: path.stat().st_mtime for path in (out / "images").glob("*.png")}
    update_section_crops(
        output_path=out,
        z=2,
        run=base,
        records=[kept, far],
        previous=previous,
    )
    current = {path.name: path.stat().st_mtime for path in (out / "images").glob("*.png")}
    assert existing <= set(current)
    for name, mtime in existing_mtime.items():
        assert current[name] == mtime
    assert len(current) > len(existing)
    assert any(path.name.endswith("_12.png") for path in (out / "masks").glob("*.png"))


def test_update_rejects_force() -> None:
    with pytest.raises(NornirUserException, match="-Update"):
        ExportSectionCrops(OutputPath="/tmp/unused", Update=True, Force=True, Z=1)


def test_repair_rejects_force() -> None:
    with pytest.raises(NornirUserException, match="-Repair"):
        ExportSectionCrops(OutputPath="/tmp/unused", Repair=True, Force=True, Z=1)


def test_repair_replaces_only_the_missing_crop(tmp_path: Path) -> None:
    out = tmp_path / "export"
    level = tmp_path / "tiles" / "001"
    base = _export_base(tmp_path, out)
    Image.fromarray(np.full((8, 8), 40, dtype=np.uint8), mode="L").save(
        level / tile_filename("", ".png", 4, 0)
    )
    near = _record(8, 2, _box_wkt(1, 1, 4, 4))
    far = _record(12, 2, _box_wkt(40, 1, 44, 4))
    export_section_crops(output_path=out, z=2, run=base, records=[near, far], force=False)
    pngs = list((out / "images").glob("*.png"))
    assert len(pngs) == 2
    far_mask = next((out / "masks").glob("*_12.png"))
    far_png = out / "images" / f"{far_mask.name[: -len('_12.png')]}.png"
    near_png = next(path for path in pngs if path != far_png)
    near_mtime = near_png.stat().st_mtime
    near_mask = next((out / "masks").glob("*_8.png"))
    near_mask_mtime = near_mask.stat().st_mtime
    far_png.unlink()
    written = ExportSectionCrops(
        VolumeName="Vol",
        OutputPath=str(out),
        Repair=True,
        Z=2,
        LevelDirs={1: str(level)},
        TileXDim=8,
        TileYDim=8,
        FilePrefix="",
        FilePostfix=".png",
        Downsample=1,
        MaxTexture=8,
        Pad=0.0,
        Channels="TEM",
        Filters="Leveled",
        StageTiles=str(tmp_path / "stage"),
    )
    assert written is None
    assert far_png.is_file()
    assert far_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert near_png.stat().st_mtime == near_mtime
    assert near_mask.stat().st_mtime == near_mask_mtime
    assert len(list((out / "images").glob("*.png"))) == 2


def test_repair_skips_section_when_every_image_is_indexed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nornir_buildmanager.operations.segmentationtraining import pipeline as pipeline_mod

    out = tmp_path / "export"
    level = tmp_path / "tiles" / "001"
    base = _export_base(tmp_path, out)
    record = _record(8, 2, _box_wkt(1, 1, 4, 4))
    export_section_crops(output_path=out, z=2, run=base, records=[record], force=False)
    png = next((out / "images").glob("*.png"))
    mtime = png.stat().st_mtime

    def _fail_sweep(*_args, **_kwargs):
        raise AssertionError("repair restiched a crop that the image index already has")

    monkeypatch.setattr(pipeline_mod, "sweep_stitch_jobs", _fail_sweep)
    ExportSectionCrops(
        OutputPath=str(out),
        Repair=True,
        Z=2,
        LevelDirs={1: str(level)},
        TileXDim=8,
        TileYDim=8,
        FilePrefix="",
        FilePostfix=".png",
        Downsample=1,
        MaxTexture=8,
        Pad=0.0,
        StageTiles=str(tmp_path / "stage"),
    )
    assert png.stat().st_mtime == mtime


def test_sanitize_volume_token() -> None:
    assert sanitize_volume_token("RC2") == "RC2"
    assert sanitize_volume_token("RC2 / foo") == "RC2_foo"
    assert sanitize_volume_token("") == "volume"
    assert sanitize_volume_token(None) == "volume"


def test_resolve_volume_name_from_volume_node() -> None:
    class _Volume:
        tag = "Volume"
        Name = "RC2"

    class _Filter:
        tag = "Filter"
        Name = "Leveled"

        def FindParent(self, parent_tag: str) -> _Volume | None:
            return _Volume() if parent_tag == "Volume" else None

    assert _resolve_volume_name(_Volume()) == "RC2"
    assert _resolve_volume_name(None, _Filter()) == "RC2"
    assert _resolve_volume_name(None) is None


def test_volume_prefix_change_removes_old_files(tmp_path: Path) -> None:
    level = tmp_path / "tiles" / "001"
    level.mkdir(parents=True)
    Image.fromarray(np.full((8, 8), 90, dtype=np.uint8), mode="L").save(
        level / tile_filename("", ".png", 0, 0)
    )
    record = _record(4, 1, _box_wkt(1, 1, 6, 6), label="soma")
    out = tmp_path / "export"
    from dataclasses import replace

    run = _section_run(level, _params(pad=0.0, max_texture=8, volume="RC2"), mtime=5.0)
    export_section_crops(output_path=out, z=1, records=[record], run=run, force=False)
    old = next((out / "images").glob("*.png"))
    assert old.name.startswith("RC2_")
    from nornir_buildmanager.operations.segmentationtraining.freshness import load_section_watermark

    previous = load_section_watermark(out, 1)
    export_section_crops(
        output_path=out,
        z=1,
        records=[record],
        run=replace(run, params=_params(pad=0.0, max_texture=8, volume="RPC1")),
        force=False,
        previous=previous,
    )
    assert not old.is_file()
    renamed = next((out / "images").glob("*.png"))
    assert renamed.name.startswith("RPC1_")


@given(
    loc_id=st.integers(min_value=1, max_value=10_000),
    label=st.one_of(st.none(), st.text(min_size=1, max_size=12, alphabet=st.characters(whitelist_categories=("L", "N")))),
)
@settings(max_examples=25, deadline=None)
def test_location_record_json_roundtrip(loc_id: int, label: str | None) -> None:
    record = _record(loc_id, 9, _box_wkt(0, 0, 3, 3), label=label)
    restored = LocationRecord.from_json(record.to_json())
    assert restored.id == record.id
    assert restored.structure_label == record.structure_label
    assert restored.category_name() == record.category_name()
    assert restored.type_code == LocationType.POLYGON


def test_probe_tile_pixel_size_uses_largest_png(tmp_path: Path) -> None:
    Image.fromarray(np.zeros((512, 512), dtype=np.uint8), mode="L").save(tmp_path / "a.png")
    Image.fromarray(np.zeros((1024, 1024), dtype=np.uint8), mode="L").save(tmp_path / "b.png")
    assert probe_tile_pixel_size(str(tmp_path), samples=8) == (1024, 1024)


def test_probe_tile_pixel_size_snaps_edge_511_to_512(tmp_path: Path) -> None:
    Image.fromarray(np.zeros((512, 511), dtype=np.uint8), mode="L").save(tmp_path / "edge.png")
    Image.fromarray(np.zeros((512, 511), dtype=np.uint8), mode="L").save(tmp_path / "edge2.png")
    assert probe_tile_pixel_size(str(tmp_path), samples=8) == (512, 512)


def test_resolve_tileset_corrects_wrong_tile_dims(tmp_path: Path) -> None:
    Image.fromarray(np.zeros((1024, 1024), dtype=np.uint8), mode="L").save(
        tmp_path / "Leveled_X000_Y000.png"
    )

    class _Level:
        Downsample = 1
        FullPath = str(tmp_path)
        ValidationTime = None

    class _Tileset:
        TileXDim = 512
        TileYDim = 512
        FilePrefix = "Leveled_"
        FilePostfix = ".png"
        Levels = [_Level()]

    class _Filter:
        Tileset = _Tileset()
        FullPath = str(tmp_path)

    tileset = _Filter.Tileset
    info = _resolve_tileset(
        _Filter(),
        downsample=1,
        fail_missing=False,
        overrides=TilesetOverrides(),
        channel_name="TEM",
        filter_name="Leveled",
    )
    assert info is not None
    assert info.tile_shape.y == 1024
    assert info.tile_shape.x == 1024
    assert tileset.TileXDim == 1024
    assert tileset.TileYDim == 1024
    assert info.save_node is tileset


def test_resolve_section_stage_root_defaults_and_override() -> None:
    assert resolve_section_stage_root(None, volume="RC2", z=12) == os.path.join(
        DEFAULT_STAGE_TILES_ROOT, "RC2", "z12"
    )
    assert resolve_section_stage_root("", volume="RC2 / foo", z=3) == os.path.join(
        DEFAULT_STAGE_TILES_ROOT, "RC2_foo", "z3"
    )
    assert resolve_section_stage_root("/scratch", volume="RPC1", z=9) == os.path.join(
        "/scratch", "RPC1", "z9"
    )
    assert downsample_stage_dir("/scratch/RPC1/z9", 1) == os.path.join("/scratch/RPC1/z9", "D1")


def test_sweep_removes_staged_tiles_when_no_longer_needed(tmp_path: Path) -> None:
    from nornir_buildmanager.operations.segmentationtraining.geometry import TileRect

    source = tmp_path / "source"
    stage = tmp_path / "stage"
    out = tmp_path / "out"
    source.mkdir()
    stage.mkdir()
    out.mkdir()
    for ix in (0, 1, 2):
        Image.fromarray(np.full((8, 8), ix + 1, dtype=np.uint8), mode="L").save(
            source / tile_filename("", ".png", ix, 0)
        )
    jobs = [
        StitchJob(
            image_key=f"c{ix}",
            snap=TileRect(ix, ix + 1, 0, 1),
            downsample=1,
            tile_shape=Shape.from_xy(x=8, y=8),
            image_path=str(out / f"c{ix}.png"),
        )
        for ix in (0, 1, 2)
    ]
    sweep_stitch_jobs(
        jobs,
        source_dir=str(source),
        layout=TileLayout("", ".png", 8, 8),
        workers=1,
        stage_dir=str(stage),
        use_shared_memory=False,
        column_band=1,
    )
    wait_stage_cleanup()
    assert not stage.exists() or not any(stage.iterdir())
    assert all((out / f"c{ix}.png").is_file() for ix in (0, 1, 2))


def test_sweep_reports_column_strips(tmp_path: Path) -> None:
    from nornir_buildmanager.operations.segmentationtraining.geometry import TileRect
    from nornir_buildmanager.operations.segmentationtraining.stitch import count_column_bands

    source = tmp_path / "source"
    out = tmp_path / "out"
    source.mkdir()
    out.mkdir()
    for ix in (0, 1, 2, 3):
        Image.fromarray(np.full((8, 8), ix + 1, dtype=np.uint8), mode="L").save(
            source / tile_filename("", ".png", ix, 0)
        )
    jobs = [
        StitchJob(
            image_key=f"c{ix}",
            snap=TileRect(ix, ix + 1, 0, 1),
            downsample=1,
            tile_shape=Shape.from_xy(x=8, y=8),
            image_path=str(out / f"c{ix}.png"),
        )
        for ix in (0, 1, 2, 3)
    ]
    assert count_column_bands(jobs, column_band=1) == 4
    bands: list[tuple[int, int, str]] = []
    sweep_stitch_jobs(
        jobs,
        source_dir=str(source),
        layout=TileLayout("", ".png", 8, 8),
        workers=1,
        stage_dir=None,
        use_shared_memory=False,
        column_band=1,
        on_band=lambda done, total, element: bands.append((done, total, element)),
    )
    assert bands[0] == (0, 4, "X0-1")
    assert bands[-1] == (4, 4, "X3-4")
    assert [item[0] for item in bands] == [0, 1, 1, 2, 2, 3, 3, 4]


def test_stitch_crops_half_tile_step() -> None:
    from nornir_buildmanager.operations.segmentationtraining.geometry import TileRect

    job = StitchJob(
        image_key="half",
        snap=TileRect(0, 2, 0, 1),
        downsample=1,
        tile_shape=Shape.from_xy(x=1024, y=1024),
        image_path="unused.png",
        crop_x=512,
        crop_y=0,
        crop_width=1024,
        crop_height=1024,
    )

    def loader(ix: int, iy: int) -> np.ndarray:
        del iy
        return np.full((1024, 1024), ix + 1, dtype=np.uint8)

    canvas = stitch_from_loader(job, loader)
    assert canvas.shape == (1024, 1024)
    assert int(canvas[0, 0]) == 1
    assert int(canvas[0, 511]) == 1
    assert int(canvas[0, 512]) == 2
    assert int(canvas[0, 1023]) == 2


def test_catalog_keeps_each_mask_fragment(tmp_path: Path) -> None:
    import sqlite3

    key_a = "Vol_3_D1_X0-1024_Y0-1024"
    key_b = "Vol_3_D1_X512-1536_Y0-1024"
    images = tmp_path / "images"
    masks = tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    for key in (key_a, key_b):
        payload = {"annotations": [{"id": 5, "area": 40}]}
        (images / f"{key}.json").write_text(json.dumps(payload), encoding="utf-8")
        Image.fromarray(np.zeros((8, 8), dtype=np.uint8), mode="L").save(masks / f"{key}_5.png")
    db_path = tmp_path / "annotation_crops.sqlite"
    legacy = sqlite3.connect(db_path)
    legacy.execute(
        """
        CREATE TABLE locations (
            location_id INTEGER PRIMARY KEY,
            z INTEGER NOT NULL,
            structure_id INTEGER,
            structure_label TEXT,
            type_id INTEGER,
            type_name TEXT,
            radius REAL,
            image_key TEXT NOT NULL,
            image_relpath TEXT,
            mask_relpath TEXT,
            ignored INTEGER NOT NULL DEFAULT 0,
            sam2PredIou REAL,
            sam2ObjectScore REAL,
            sam2Stability REAL,
            sam2GtIou REAL,
            sam2Checkpoint TEXT,
            sam2ScoredAt TEXT
        )
        """
    )
    legacy.execute(
        "INSERT INTO locations (location_id, z, image_key, sam2PredIou) VALUES (?, ?, ?, ?)",
        (5, 3, key_a, 0.5),
    )
    legacy.commit()
    legacy.close()

    assert rebuild_catalog(tmp_path) == 2
    rows = list_catalog_rows(tmp_path)
    assert {(row["location_id"], row["image_key"]) for row in rows} == {(5, key_a), (5, key_b)}
    scores = {row["image_key"]: row["sam2PredIou"] for row in rows}
    assert scores[key_a] == 0.5
    assert scores[key_b] is None
    assert ignore_locations(tmp_path, [5]) == 1
    assert not list(masks.glob("*_5.png"))
    assert len(list((tmp_path / "ignored").glob("*_5.png"))) == 2


def test_upsert_catalog_scopes_to_section_image_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Per-section upsert must not open every volume JSON (avoids EMFILE)."""
    from nornir_buildmanager.operations.segmentationtraining import catalog as catalog_mod

    images = tmp_path / "images"
    masks = tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    key_z1 = "Vol_1_D4_X0-1024_Y0-1024"
    key_z2 = "Vol_2_D4_X0-1024_Y0-1024"
    for key, loc_id in ((key_z1, 10), (key_z2, 20)):
        (images / f"{key}.json").write_text(
            json.dumps({"annotations": [{"id": loc_id, "area": 10}]}),
            encoding="utf-8",
        )
        Image.fromarray(np.zeros((4, 4), dtype=np.uint8), mode="L").save(
            masks / f"{key}_{loc_id}.png"
        )

    opened: list[str] = []
    real_read = catalog_mod._read_json_object

    def tracking_read(path: Path):
        opened.append(path.name)
        return real_read(path)

    monkeypatch.setattr(catalog_mod, "_read_json_object", tracking_read)
    written = upsert_catalog(tmp_path, {10}, z=1, image_keys=[key_z1])
    assert written == 1
    assert opened == [f"{key_z1}.json"]
    rows = list_catalog_rows(tmp_path)
    assert {(row["location_id"], row["image_key"]) for row in rows} == {(10, key_z1)}

    opened.clear()
    written = upsert_catalog(tmp_path, {20}, z=2, image_keys=[key_z2])
    assert written == 1
    assert opened == [f"{key_z2}.json"]
    rows = list_catalog_rows(tmp_path)
    assert {(row["location_id"], row["image_key"]) for row in rows} == {
        (10, key_z1),
        (20, key_z2),
    }


def test_stitch_pastes_native_1024_tiles() -> None:
    from nornir_buildmanager.operations.segmentationtraining.geometry import TileRect

    job = StitchJob(
        image_key="RC2_3_D1_X124-126_Y117-118",
        snap=TileRect(124, 126, 117, 118),
        downsample=1,
        tile_shape=Shape.from_xy(x=1024, y=1024),
        image_path="unused.png",
    )

    def loader(ix: int, iy: int) -> np.ndarray:
        return np.full((1024, 1024), ix % 255, dtype=np.uint8)

    canvas = stitch_from_loader(job, loader)
    assert canvas.shape == (1024, 2048)
    assert int(canvas[0, 0]) == 124 % 255
    assert int(canvas[0, 1024]) == 125 % 255


def test_missing_tiles_omit_masks_and_delete_black_crop(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A crop with a missing tileset tile is logged and not exported.

    A crop whose tiles are present still gets a mask. A black PNG and mask
    already written for the missing window are deleted.
    """
    level = tmp_path / "tiles" / "001"
    level.mkdir(parents=True)
    Image.fromarray(np.full((8, 8), 40, dtype=np.uint8), mode="L").save(
        level / tile_filename("", ".png", 0, 0)
    )
    present = _record(8, 2, _box_wkt(1, 1, 4, 4))
    absent = _record(9, 2, _box_wkt(20, 1, 24, 4))
    params = _params(pad=0.0, max_texture=8, volume="TestVolume")
    tileset = _tileset_for(level)
    plans, _polygons = plan_section_crops(
        [present, absent],
        params=params,
        tileset=tileset,
    )
    absent_plan = next(plan for plan in plans if 9 in plan.location_ids)
    out = tmp_path / "export"
    (out / "images").mkdir(parents=True)
    (out / "masks").mkdir()
    black = out / "images" / f"{absent_plan.image_key}.png"
    stale_mask = out / "masks" / f"{absent_plan.image_key}_9.png"
    Image.fromarray(np.zeros((8, 8), dtype=np.uint8), mode="L").save(black)
    stale_mask.write_bytes(b"mask")
    run = _section_run(level, params)
    with caplog.at_level(logging.INFO):
        export_section_crops(output_path=out, z=2, records=[present, absent], run=run, force=False)
    assert "missing tiles" in caplog.text
    assert "masks not included" in caplog.text
    assert not black.exists()
    assert not stale_mask.exists()
    assert not list((out / "masks").glob("*_9.png"))
    written = list((out / "masks").glob("*_8.png"))
    assert len(written) == 1
    assert written[0].is_file()


def test_fresh_section_drops_crop_when_tile_disappears(tmp_path: Path) -> None:
    """A later run deletes a crop whose tileset tile is no longer on disk."""
    from nornir_buildmanager.operations.segmentationtraining.freshness import load_section_watermark
    from nornir_buildmanager.operations.segmentationtraining.pipeline import (
        drop_recorded_crops_missing_tiles,
    )

    level = tmp_path / "tiles" / "001"
    level.mkdir(parents=True)
    tile = level / tile_filename("", ".png", 0, 0)
    Image.fromarray(np.full((8, 8), 40, dtype=np.uint8), mode="L").save(tile)
    record = _record(8, 2, _box_wkt(1, 1, 4, 4))
    out = tmp_path / "export"
    params = _params(pad=0.0, max_texture=8, volume="TestVolume")
    run = _section_run(level, params)
    export_section_crops(output_path=out, z=2, records=[record], run=run, force=False)
    mask = next((out / "masks").glob("*_8.png"))
    watermark = load_section_watermark(out, 2)
    tile.unlink()
    assert drop_recorded_crops_missing_tiles(out, 2, watermark, run.tileset)
    assert not mask.exists()
    assert not list((out / "images").glob("*.png"))
    reloaded = load_section_watermark(out, 2)
    assert reloaded is not None
    assert reloaded.image_keys == []
    assert reloaded.ids == []


def test_repair_tile_check_skips_crops_that_already_have_pngs(tmp_path: Path) -> None:
    """only_keys leaves an on-disk crop alone even when its tiles are gone."""
    from nornir_buildmanager.operations.segmentationtraining.freshness import (
        ImageWatermark,
        SectionWatermark,
        load_section_watermark,
        save_section_watermark,
    )
    from nornir_buildmanager.operations.segmentationtraining.pipeline import (
        drop_recorded_crops_missing_tiles,
    )

    level = tmp_path / "tiles" / "001"
    level.mkdir(parents=True)
    out = tmp_path / "export"
    (out / "images").mkdir(parents=True)
    (out / "masks").mkdir()
    kept_key = "Vol_2_D1_kept"
    drop_key = "Vol_2_D1_drop"
    for key, location_id in ((kept_key, 8), (drop_key, 9)):
        (out / "images" / f"{key}.png").write_bytes(b"png")
        (out / "masks" / f"{key}_{location_id}.png").write_bytes(b"mask")
    tileset = _tileset_for(level)

    def mark(key: str, location_id: int, ix: int) -> ImageWatermark:
        return ImageWatermark(
            key=key,
            downsample=1,
            ix0=ix,
            ix1=ix + 1,
            iy0=0,
            iy1=1,
            member_ids=[location_id],
            max_last_modified="",
            origin_x=ix * 8,
            origin_y=0,
            width=8,
            height=8,
        )

    save_section_watermark(
        out,
        2,
        SectionWatermark(
            ids=[8, 9],
            max_last_modified="",
            tileset_mtime=1.0,
            params_hash="abc",
            downsample=1,
            image_keys=[kept_key, drop_key],
            images=[mark(kept_key, 8, 0), mark(drop_key, 9, 1)],
        ),
    )
    assert drop_recorded_crops_missing_tiles(
        out, 2, load_section_watermark(out, 2), tileset, only_keys={drop_key}
    )
    assert (out / "images" / f"{kept_key}.png").is_file()
    assert (out / "masks" / f"{kept_key}_8.png").is_file()
    assert not (out / "images" / f"{drop_key}.png").exists()
    assert not (out / "masks" / f"{drop_key}_9.png").exists()


@settings(max_examples=40)
@given(st.lists(st.integers(min_value=0, max_value=255), min_size=1, max_size=64))
@example([255, 255, 255, 255])
@example([0, 0, 0, 0])
@example([0, 128])
@example([40, 40, 40, 40])
def test_saturated_fraction_is_zero_or_255_count(values: list[int]) -> None:
    """Saturated fraction is the 0/255 count over the array, blank only above one half."""
    array = np.asarray(values, dtype=np.uint8)
    expected = sum(value in (0, 255) for value in values) / len(values)
    fraction = saturated_fraction(array)
    assert fraction == pytest.approx(expected)
    assert saturated_fraction(array.reshape(1, -1)) == fraction


def test_export_ignores_white_crop_and_keeps_png(tmp_path: Path) -> None:
    """A fully white crop is listed in ignore.json; its mask moves and the TEM PNG stays."""
    level = tmp_path / "tiles" / "001"
    level.mkdir(parents=True)
    Image.fromarray(np.full((8, 8), 255, dtype=np.uint8), mode="L").save(
        level / tile_filename("", ".png", 0, 0)
    )
    record = _record(8, 2, _box_wkt(0, 0, 8, 8))
    out = tmp_path / "export"
    export_section_crops(
        output_path=out,
        z=2,
        records=[record],
        run=_section_run(level, _params(pad=0.0, max_texture=8, volume="TestVolume"), mtime=1.0),
        force=False,
    )
    assert load_ignore_ids(out) == {8}
    images = list((out / "images").glob("*.png"))
    assert len(images) == 1
    assert images[0].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert not list((out / "masks").glob("*_8.png"))
    ignored = list((out / "ignored").glob("*_8.png"))
    assert len(ignored) == 1


def test_watermark_mtime_comparisons_tolerate_smb_skew(tmp_path: Path) -> None:
    """Tileset and crop mtimes within the SMB skew tolerance count as unchanged."""
    from nornir_buildmanager.operations.segmentationtraining.freshness import (
        _mtime_equal,
        image_output_fresh,
    )

    assert _mtime_equal(1000.0, 1001.0)
    assert not _mtime_equal(1000.0, 1030.0)
    assert _mtime_equal(None, None)
    assert not _mtime_equal(1000.0, None)

    crop = tmp_path / "crop.png"
    crop.write_bytes(b"x")
    os.utime(crop, (1000.0, 1000.0))
    assert image_output_fresh(crop, 1001.0)
    assert not image_output_fresh(crop, 1030.0)
    assert image_output_fresh(crop, 900.0)


# ---------------------------------------------------------------------------
# circle_annotations.json
# ---------------------------------------------------------------------------

_CIRCLE_WKT = (
    "CURVEPOLYGON(CIRCULARSTRING ({x0} {y} 5, {x} {y1} 5, {x1} {y} 5, {x} {y0} 5, {x0} {y} 5))"
)


def _circle_wkt(x: float, y: float, radius: float) -> str:
    return _CIRCLE_WKT.format(x0=x - radius, x1=x + radius, y0=y - radius, y1=y + radius, x=x, y=y)


def _circle_entity(loc_id: int, z: int, x: float, y: float, radius: float, *, label: str | None = None) -> dict:
    entity = _entity(loc_id, z, _circle_wkt(x, y, radius), label=label, type_code=LocationType.CIRCLE)
    entity["Radius"] = radius
    return entity


def _c_shape_polygon() -> list:
    """A square with a slot cut from the right, so the area centroid lies in the slot (outside)."""
    ring = (
        (0.0, 0.0), (100.0, 0.0), (100.0, 30.0), (30.0, 30.0),
        (30.0, 70.0), (100.0, 70.0), (100.0, 100.0), (0.0, 100.0), (0.0, 0.0),
    )
    return [(ring,)]


# Largest circle in the C: it sits in a corner and touches the slot's inner corner (30, 30).
_C_SHAPE_RADIUS = 30.0 * math.sqrt(2.0) / (1.0 + math.sqrt(2.0))


def _point_in_c_shape(x: float, y: float) -> bool:
    return 0.0 <= x <= 100.0 and 0.0 <= y <= 100.0 and not (x > 30.0 and 30.0 < y < 70.0)


def test_inscribed_circle_of_c_shape_is_inside_when_centroid_is_not() -> None:
    from nornir_buildmanager.operations.segmentationtraining.circles import max_inscribed_circle

    polygons = _c_shape_polygon()
    # Shoelace centroid of the C: x = 46.9..., y = 50. That point is inside the slot.
    assert not _point_in_c_shape(46.0, 50.0)
    center_x, center_y, radius = max_inscribed_circle(polygons)  # type: ignore[misc]
    assert radius == pytest.approx(_C_SHAPE_RADIUS, abs=0.1)
    assert _point_in_c_shape(center_x, center_y)
    # Every sample on the circle's rim stays inside the polygon (it really fits).
    for angle in np.linspace(0.0, 2.0 * math.pi, 90, endpoint=False):
        rim_x = center_x + (radius - 0.05) * math.cos(angle)
        rim_y = center_y + (radius - 0.05) * math.sin(angle)
        assert _point_in_c_shape(rim_x, rim_y)


def test_inscribed_circle_caps_the_raster_and_stays_precise() -> None:
    from nornir_buildmanager.operations.segmentationtraining.circles import max_inscribed_circle

    scaled = [
        tuple(tuple((x * 100.0, y * 100.0) for x, y in ring) for ring in rings)
        for rings in _c_shape_polygon()
    ]
    _, _, radius = max_inscribed_circle(scaled)  # type: ignore[misc]
    assert radius == pytest.approx(_C_SHAPE_RADIUS * 100.0, abs=2.0)


def test_inscribed_circle_ignores_holes() -> None:
    from nornir_buildmanager.operations.segmentationtraining.circles import max_inscribed_circle

    outer = ((0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0), (0.0, 0.0))
    hole = ((15.0, 15.0), (25.0, 15.0), (25.0, 25.0), (15.0, 25.0), (15.0, 15.0))
    center_x, center_y, radius = max_inscribed_circle([(outer, hole)])  # type: ignore[misc]
    assert radius == pytest.approx(20.0, abs=0.1)
    assert (center_x, center_y) == pytest.approx((20.0, 20.0), abs=0.5)


def test_mosaic_to_crop_pixels_and_y_convention() -> None:
    from nornir_buildmanager.operations.segmentationtraining.circles import circle_in_crop_pixels
    from nornir_buildmanager.operations.segmentationtraining.geometry import CropWindow

    window = CropWindow(origin_x=1000, origin_y=500, width=1024, height=1024)
    # Crop origin is (4000, 2000) in mosaic at D4. Larger mosaic y means a larger image row.
    assert circle_in_crop_pixels(4040.0, 2080.0, 40.0, window=window, downsample=4) == (10.0, 20.0, 10.0)
    assert circle_in_crop_pixels(3996.0, 1996.0, 8.0, window=window, downsample=4) == (-1.0, -1.0, 2.0)


def test_window_from_image_key_round_trips_the_pixel_extents() -> None:
    from nornir_buildmanager.operations.segmentationtraining.circles import window_from_image_key
    from nornir_buildmanager.operations.segmentationtraining.geometry import CropWindow

    decoded = window_from_image_key("RC2_73_D1_X44032-45056_Y42496-43520")
    assert decoded == (1, CropWindow(44032, 42496, 1024, 1024))
    assert window_from_image_key("not_a_key") is None


def test_window_from_image_key_accepts_windows_that_hang_over_the_mosaic_edge() -> None:
    from nornir_buildmanager.operations.segmentationtraining.circles import window_from_image_key
    from nornir_buildmanager.operations.segmentationtraining.geometry import CropWindow

    assert window_from_image_key("RPC1_5_D1_X-512-512_Y0-1024") == (1, CropWindow(-512, 0, 1024, 1024))
    assert window_from_image_key("RPC1_5_D1_X0-1024_Y-512-512") == (1, CropWindow(0, -512, 1024, 1024))
    assert window_from_image_key("RPC1_5_D2_X-4096--2048_Y-512-1536") == (2, CropWindow(-4096, -512, 2048, 2048))
    assert window_from_image_key("RPC1_5_D1_X512-0_Y0-1024") is None


def _crops() -> list:
    from nornir_buildmanager.operations.segmentationtraining.circles import CropRef
    from nornir_buildmanager.operations.segmentationtraining.geometry import CropWindow

    return [
        CropRef("V_1_D1_X0-1024_Y0-1024", 1, CropWindow(0, 0, 1024, 1024)),
        CropRef("V_1_D1_X1024-2048_Y0-1024", 1, CropWindow(1024, 0, 1024, 1024)),
    ]


def test_annotated_circle_straddling_two_crops_is_unclipped_in_both() -> None:
    from nornir_buildmanager.operations.segmentationtraining.circles import MosaicCircle, cells_for_circles

    circle = MosaicCircle(7, 1020.0, 500.0, 100.0, "mito", False, "annotated")
    cells = cells_for_circles(_crops(), [circle])
    left = cells["V_1_D1_X0-1024_Y0-1024"][0]
    right = cells["V_1_D1_X1024-2048_Y0-1024"][0]
    assert (left["center_x"], left["center_y"], left["radius"]) == (1020.0, 500.0, 100.0)
    assert (right["center_x"], right["center_y"], right["radius"]) == (-4.0, 500.0, 100.0)
    assert left["source"] == "annotated" and left["has_polygon_mask"] is False


def test_circle_outside_every_crop_is_dropped() -> None:
    from nornir_buildmanager.operations.segmentationtraining.circles import MosaicCircle, cells_for_circles

    far = MosaicCircle(8, 9000.0, 9000.0, 50.0, "", False, "annotated")
    touching = MosaicCircle(9, 2048.0 + 80.0, 500.0, 80.0, "", False, "annotated")
    assert cells_for_circles(_crops(), [far, touching]) == {}


def _write_circle_volume(out: Path) -> None:
    """Dump with one polygon and two circles, manifest rows, and crop PNGs for z=1."""
    entities = [
        _entity(1, 1, _box_wkt(100, 100, 300, 200), label="axon"),
        _circle_entity(2, 1, 1020.0, 500.0, 100.0, label="mito"),
        _circle_entity(3, 1, 9000.0, 9000.0, 50.0),
    ]
    dump = out.parent / "dump.jsonl"
    dump.write_text("\n".join(json.dumps(item) for item in entities) + "\n", encoding="utf-8")
    ingest_to_section_files(output_path=out, odata=None, geometries=dump)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for key, members in (("V_1_D1_X0-1024_Y0-1024", [1]), ("V_1_D1_X1024-2048_Y0-1024", [])):
        (out / "images" / f"{key}.png").write_bytes(b"png")
        rows.append({"z": 1, "volume": "V", "imageKey": key, "downsample": 1, "locationIds": members})
    (out / "manifest.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _volume_images(out: Path):
    return lambda name: (out / "images" / name).is_file()


def test_write_circle_annotations_schema_sources_and_true_radii(tmp_path: Path) -> None:
    from nornir_buildmanager.operations.segmentationtraining.circles import write_circle_annotations

    out = tmp_path / "AnnotationCrops"
    _write_circle_volume(out)
    path = write_circle_annotations(out, image_exists=_volume_images(out))
    assert path is not None
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["version"] == 1
    assert document["diameter_scale"] == 1.0  # radii are unscaled; the trainer applies its own scale
    left = document["grid_cells"]["V_1_D1_X0-1024_Y0-1024"]
    right = document["grid_cells"]["V_1_D1_X1024-2048_Y0-1024"]
    by_id = {entry["location_id"]: entry for entry in left}
    assert set(by_id) == {1, 2}
    assert [entry["location_id"] for entry in right] == [2]
    polygon, circle = by_id[1], by_id[2]
    assert polygon["source"] == "inscribed" and polygon["has_polygon_mask"] is True
    assert polygon["structure_label"] == "axon"
    assert polygon["radius"] == pytest.approx(50.0, abs=0.1)  # the full inscribed radius
    assert polygon["center_y"] == pytest.approx(150.0, abs=1.0)
    assert 100.0 <= polygon["center_x"] <= 300.0
    assert circle["source"] == "annotated" and circle["has_polygon_mask"] is False
    assert circle["structure_label"] == "mito"
    assert (circle["center_x"], circle["center_y"], circle["radius"]) == (1020.0, 500.0, 100.0)
    assert right[0]["center_x"] == -4.0
    assert 3 not in {entry["location_id"] for entry in left + right}  # circle 3 is over no crop


def test_circles_never_become_mask_records(tmp_path: Path) -> None:
    from nornir_buildmanager.operations.segmentationtraining.ingest import load_circle_records

    out = tmp_path / "AnnotationCrops"
    _write_circle_volume(out)
    assert [record.id for record in load_section_records(out, 1)] == [1]
    circles = load_circle_records(out, 1)
    assert [record.id for record in circles] == [2, 3]
    assert all(record.type_code == LocationType.CIRCLE and record.radius for record in circles)


def test_circle_annotations_regenerate_when_manifest_images_or_circles_change(tmp_path: Path) -> None:
    from nornir_buildmanager.operations.segmentationtraining.circles import write_circle_annotations

    out = tmp_path / "AnnotationCrops"
    _write_circle_volume(out)
    exists = _volume_images(out)
    path = write_circle_annotations(out, image_exists=exists)
    assert path is not None
    first = path.read_text(encoding="utf-8")
    mtime = path.stat().st_mtime_ns
    assert write_circle_annotations(out, image_exists=exists) == path
    assert path.read_text(encoding="utf-8") == first
    assert path.stat().st_mtime_ns == mtime  # unchanged content is not rewritten
    assert json.loads(first)["grid_cells"]["V_1_D1_X1024-2048_Y0-1024"][0]["radius"] == 100.0

    (out / "images" / "V_1_D1_X1024-2048_Y0-1024.png").unlink()  # e.g. -Cleanup removed the crop
    write_circle_annotations(out, image_exists=exists)
    assert "V_1_D1_X1024-2048_Y0-1024" not in json.loads(path.read_text(encoding="utf-8"))["grid_cells"]

    (out / "manifest.jsonl").write_text("", encoding="utf-8")  # every section purged
    write_circle_annotations(out, image_exists=exists)
    assert json.loads(path.read_text(encoding="utf-8"))["grid_cells"] == {}


def test_circle_annotations_skipped_without_manifest_or_file(tmp_path: Path) -> None:
    from nornir_buildmanager.operations.segmentationtraining.circles import write_circle_annotations

    assert write_circle_annotations(tmp_path) is None
    assert not (tmp_path / "circle_annotations.json").exists()


def test_odata_ingest_queries_circles_separately(tmp_path: Path) -> None:
    from nornir_buildmanager.operations.segmentationtraining.ingest import load_circle_records
    from nornir_buildmanager.operations.segmentationtraining.records import (
        DEFAULT_CIRCLE_ODATA_FILTER,
        circle_odata_filter,
    )

    assert DEFAULT_CIRCLE_ODATA_FILTER == (
        "(TypeCode eq 1) and (Parent/TypeID eq 1 or Parent/Type/ParentID eq 1)"
    )
    assert circle_odata_filter(None, None) == DEFAULT_CIRCLE_ODATA_FILTER
    assert circle_odata_filter(None, [5]) == "(TypeCode eq 1) and (Parent/TypeID eq 5)"
    assert circle_odata_filter("TypeCode eq 4", None) is None

    polygon = _entity(1, 3, _box_wkt(0, 0, 4, 4))
    circle = _circle_entity(2, 3, 50.0, 60.0, 10.0, label="vesicle")

    def getter(url: str) -> dict:
        decoded = unquote(url)
        if _is_circle_query(url):
            return {"value": [circle]}
        if "MosaicShape" in decoded:
            return {"value": [polygon]}
        return {"value": [{key: polygon[key] for key in ("ID", "Z", "LastModified", "ParentID", "OffEdge")}]}

    out = tmp_path / "out"
    meta = ingest_to_section_files(
        output_path=out, odata="http://example/odata", geometries=None, http_get=getter
    )
    assert [record.id for record in load_section_records(out, 3)] == [1]
    stored = load_circle_records(out, 3)
    assert [record.id for record in stored] == [2]
    assert stored[0].structure_label == "vesicle" and stored[0].radius == 10.0
    assert meta["circleCounts"] == {"3": 1}

    def getter_empty(url: str) -> dict:
        return {"value": [] if _is_circle_query(url) else [polygon]}

    # A rerun that finds no circles removes the stale spill.
    ingest_to_section_files(
        output_path=out, odata="http://example/odata", geometries=None, http_get=getter_empty, force=True
    )
    assert load_circle_records(out, 3) == []


def test_export_training_data_pipeline_output_is_optional() -> None:
    root = ElementTree.parse(_PIPELINES)
    assert root.find(".//Pipeline[@Name='ExportAnnotationCrops']") is None  # renamed
    pipeline = root.find(".//Pipeline[@Name='ExportTrainingData']")
    assert pipeline is not None
    output = pipeline.find(".//Argument[@flag='-Output']")
    assert output is not None and output.get("dest") == "OutputPath" and output.get("required") == "False"


def test_pipelines_xml_wires_write_circle_annotations() -> None:
    pipeline = ElementTree.parse(_PIPELINES).find(".//Pipeline[@Name='ExportTrainingData']")
    assert pipeline is not None
    call = pipeline.find(".//PythonCall[@Function='segmentationtraining.WriteCircleAnnotations']")
    assert call is not None and call.get("OutputPath") == "#OutputPath"
    from nornir_buildmanager.operations.segmentationtraining.circles import WriteCircleAnnotations

    assert (
        get_module_class("nornir_buildmanager.operations", "segmentationtraining.WriteCircleAnnotations")
        is WriteCircleAnnotations
    )


@settings(max_examples=40)
@given(
    st.sampled_from([np.uint8, np.uint16, np.int16, np.float32, np.float64]),
    st.lists(st.sampled_from([0, 1, 127, 254, 255, 256, -1]), min_size=0, max_size=64),
    st.sampled_from([(-1,), (1, -1), (-1, 1)]),
)
def test_saturated_fraction_matches_or_mask_reference(dtype, values: list[int], shape: tuple[int, ...]) -> None:
    """Fraction equals the (==0)|(==255) mask count for any dtype and shape; empty is 1.0."""
    array = np.asarray(values).astype(dtype)
    if len(values) == 0:
        assert saturated_fraction(array) == 1.0
        return
    array = array.reshape(shape if shape == (-1,) else (len(values), 1) if shape == (-1, 1) else (1, len(values)))
    reference = int(np.count_nonzero((array == 0) | (array == 255))) / array.size
    assert saturated_fraction(array) == reference
