"""Pipeline entry points for ExportTrainingData. PythonCalls return None."""

from __future__ import annotations

import json
import logging
import math
import os
import re
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import nornir_pools
from nornir_imageregistration.pillow_helpers import load_image_array
from nornir_imageregistration.type_info import Shape
from nornir_imageregistration.computational_lib import (
    ComputationLib,
    GetActiveComputationLib,
    SetActiveComputationLib,
)
from nornir_shared import prettyoutput
from nornir_shared.argparse_helpers import IntegerList

from annotation_crops.maskname import MaskName

from nornir_buildmanager.exceptions import NornirUserException
from nornir_buildmanager.operations.segmentationtraining.atomic_io import (
    MANIFEST_FILENAME,
    read_manifest_rows,
    write_manifest_rows,
)
from nornir_buildmanager.operations.segmentationtraining.freshness import (
    EXPORTER_TILED,
    ExportParams,
    ImageWatermark,
    ResolvedTileset,
    SectionCropRun,
    SectionWatermark,
    geometry_version_for,
    id_set,
    REBUILD_FULL,
    REBUILD_MASK_ONLY,
    REBUILD_SKIP,
    RebuildMode,
    image_rebuild_mode,
    load_section_watermark,
    max_last_modified,
    save_section_watermark,
    section_is_fresh,
    section_meta_path,
    seconds_significantly_newer,
)
from nornir_buildmanager.operations.segmentationtraining.geometry import CropWindow, TileRect
from nornir_buildmanager.operations.segmentationtraining.grouping import sanitize_volume_token, volume_name_from_odata_url
from nornir_buildmanager.operations.segmentationtraining.ingest import (
    ensure_export_source,
    ingest_to_section_files,
    record_export_exporter,
    load_cache_meta_sections,
    load_section_records,
    odata_url_from_output,
)
from nornir_buildmanager.operations.segmentationtraining.workdir import RLE_FOLDER, rle_dir, work_root
from annotation_crops.rle import bbox_area_from_rle as _bbox_area_from_rle

from nornir_buildmanager.operations.segmentationtraining.masks import MaskJob, mask_jobs_for_plan, run_mask_jobs
from nornir_buildmanager.operations.segmentationtraining.overview import write_split_mask_overviews
from nornir_buildmanager.operations.segmentationtraining.planning import (
    PlannedCrop,
    image_key_matches_sections,
    image_watermark,
    plan_section_crops,
)
from nornir_buildmanager.operations.segmentationtraining.product_index import (
    IMAGES_FOLDER,
    MASKS_FOLDER,
    OVERLAYS_FOLDER,
    CropProductIndex,
    get_product_index,
)
from nornir_buildmanager.operations.segmentationtraining.progress import (
    MASKS_LABEL,
    MASKS_TRACK_ID,
    SECTIONS_LABEL,
    SECTIONS_TRACK_ID,
    STITCH_LABEL,
    STITCH_TRACK_ID,
    STRIPS_LABEL,
    STRIPS_TRACK_ID,
)
from nornir_buildmanager.progress import report_iterate
from nornir_buildmanager.operations.segmentationtraining.catalog import (
    apply_ignore_moves,
    ignore_blank_crops,
    mark_catalog_dirty,
    prune_catalog_section,
    upsert_catalog,
)
from nornir_buildmanager.operations.segmentationtraining.cleanup import (
    remove_image_key_products,
    remove_member_files_not_in,
)
from nornir_buildmanager.operations.segmentationtraining.records import LocationRecord
from nornir_buildmanager.operations.segmentationtraining.update import update_section_crops
from nornir_buildmanager.operations.segmentationtraining.sam2 import WriteGallery
from nornir_buildmanager.operations.segmentationtraining.sam2.write import (
    ensure_sa1b_odata,
    replace_manifest_rows,
    sa1b_annotation,
    write_overlay,
    write_sa1b_json,
)
from nornir_buildmanager.operations.segmentationtraining.stitch import (
    BlankCrop,
    StitchJob,
    TileExistenceMemo,
    TileLayout,
    count_column_bands,
    crop_image_filename,
    default_column_band,
    downsample_stage_dir,
    finer_dirs_for_downsample,
    log_missing_crop_tiles,
    missing_covering_tiles,
    missing_tiles_for_window,
    probe_tile_pixel_size,
    resolve_crop_image,
    resolve_section_stage_root,
    schedule_remove_stage_tree,
    stitch_job_for_plan,
    sweep_stitch_jobs,
)

if TYPE_CHECKING:
    from nornir_buildmanager.operations.segmentationtraining.remote_tiles import (
        RemoteVolume,
    )

_logger = logging.getLogger(__name__)


@contextmanager
def force_numpy_computation() -> Iterator[None]:
    """Use NumPy for this pipeline, then restore the process backend."""
    prior = GetActiveComputationLib()
    SetActiveComputationLib(ComputationLib.numpy)
    try:
        yield
    finally:
        if prior is not None:
            SetActiveComputationLib(prior)


def IngestGeometries(
    OutputPath: str | None = None,
    OData: str | None = None,
    Geometries: str | None = None,
    ODataFilter: str | None = None,
    StructureTypeId: list[int] | None = None,
    Sections: list[int] | None = None,
    IncludeOffEdge: bool = False,
    Force: bool = False,
    RefreshOData: bool = False,
    Cleanup: bool = False,
    Update: bool = False,
    Repair: bool = False,
    http_get: Callable[[str], dict[str, Any]] | None = None,
    **kwargs: Any,
) -> None:
    """Volume-level ingest. Writes `section_{z}.jsonl` in the work folder only."""
    del kwargs
    if not OutputPath:
        raise NornirUserException("ExportTrainingData needs an output folder (-Output)")
    _reject_repair_combination(
        repair=bool(Repair),
        force=bool(Force),
        update=bool(Update),
        refresh_odata=bool(RefreshOData),
        cleanup=bool(Cleanup),
    )
    if Cleanup or Repair:
        return None
    reset_section_visit_order(OutputPath)
    ingest_to_section_files(
        output_path=OutputPath,
        odata=_empty_to_none(OData),
        geometries=_empty_to_none(Geometries),
        odata_filter=_empty_to_none(ODataFilter),
        structure_type_ids=_as_int_list(StructureTypeId),
        sections=_as_int_list(Sections),
        include_off_edge=bool(IncludeOffEdge),
        http_get=http_get,
        force=bool(Force or RefreshOData),
    )
    return None


def RepairAnnotationOverlays(
    OutputPath: str | None = None,
    Sections: list[int] | None = None,
    **kwargs: Any,
) -> None:
    """Rebuild QA overlays from existing TEM crops and masks. Returns None."""
    del kwargs
    if not OutputPath:
        raise NornirUserException("RepairAnnotationOverlays requires -Output")
    apply_ignore_moves(OutputPath)
    written = repair_overlays(OutputPath, sections=_as_int_list(Sections))
    prettyoutput.Log(f"RepairAnnotationOverlays: wrote {written} overlay(s)")
    WriteGallery(OutputPath=OutputPath)
    return None


def repair_overlays(
    output_path: str | os.PathLike[str],
    *,
    sections: list[int] | None = None,
) -> int:
    """Rewrite overlays from existing TEM crops and 1-bit masks. Returns the number written."""
    with force_numpy_computation():
        output = Path(output_path)
        written = 0
        for key, member_ids in _overlay_repair_keys(output, sections):
            if _repair_one_overlay(output, key, member_ids):
                written += 1
        return written


def _overlay_repair_keys(
    output: Path,
    sections: list[int] | None,
) -> list[tuple[str, list[int] | None]]:
    """Image keys and optional mask member order from watermarks, else crop stems."""
    wanted = set(sections) if sections is not None else None
    jobs: list[tuple[str, list[int] | None]] = []
    seen: set[str] = set()
    for z in _section_meta_numbers(output):
        if wanted is not None and z not in wanted:
            continue
        watermark = load_section_watermark(output, z)
        if watermark is None:
            continue
        members_by_key = {item.key: item.member_ids for item in (watermark.images or [])}
        for key in watermark.image_keys or members_by_key:
            if key in seen:
                continue
            seen.add(key)
            jobs.append((key, members_by_key.get(key)))
    if jobs:
        return jobs
    for image in _iter_crop_images(output):
        key = image.stem
        if wanted is not None and not image_key_matches_sections(key, wanted):
            continue
        jobs.append((key, None))
    return jobs


def _iter_crop_images(output: Path) -> Iterator[Path]:
    """PNG crops first; leftover JPEGs only when PNG is missing for that stem."""
    products = get_product_index(output)
    images = output / IMAGES_FOLDER
    chosen: dict[str, str] = {}
    for name in products.iter_names(IMAGES_FOLDER):
        if name.endswith(".png"):
            chosen[Path(name).stem] = name
    for name in products.iter_names(IMAGES_FOLDER):
        if name.endswith(".jpg"):
            chosen.setdefault(Path(name).stem, name)
    for name in chosen.values():
        yield images / name


def _section_meta_numbers(output: Path) -> list[int]:
    """Section numbers that already have a watermark in the work folder."""
    work = work_root(output)
    if not work.is_dir():
        return []
    numbers: list[int] = []
    for path in work.glob("section_*.meta.json"):
        token = path.name[len("section_") : -len(".meta.json")]
        if token.isdigit():
            numbers.append(int(token))
    return sorted(numbers)


def _repair_one_overlay(
    output: Path,
    key: str,
    member_ids: list[int] | None,
) -> bool:
    """Rewrite one QA overlay from the crop image and its masks."""
    tem = resolve_crop_image(output / IMAGES_FOLDER, key)
    overlay = output / OVERLAYS_FOLDER / f"{key}.png"
    if not tem.is_file():
        return False
    mask_paths = _mask_paths_for_key(output, key, member_ids)
    pixels = load_image_array(str(tem))
    height, width = pixels.shape[:2]
    write_overlay(
        overlay,
        width=width,
        height=height,
        mask_paths=mask_paths,
        tem_path=tem,
    )
    return True


def _mask_paths_for_key(
    output: Path,
    key: str,
    member_ids: list[int] | None,
) -> list[str]:
    """Mask paths for one crop. Known member ids avoid scanning the folder map."""
    products = get_product_index(output)
    masks = output / MASKS_FOLDER
    if member_ids:
        names = (MaskName(key, location_id).format() for location_id in member_ids)
        return [str(masks / name) for name in names if products.exists(MASKS_FOLDER, name)]
    found = [
        (location_id, name)
        for location_id, name in products.members(MASKS_FOLDER, key)
        if name.endswith(".png")
    ]
    found.sort(key=lambda item: item[0])
    return [str(masks / name) for _, name in found]


def ExportSectionCrops(
    OutputPath: str | None = None,
    FilterNode: Any = None,
    section_node: Any = None,
    VolumeElement: Any = None,
    VolumeNode: Any = None,
    Pad: float = 1.0,
    Downsample: int = 1,
    Exporter: str = EXPORTER_TILED,
    MaxTexture: int | None = None,
    MaxTiles: int | None = None,
    MinProcessPixels: int = 16,
    IncludeOffEdge: bool = False,
    Channels: str = "TEM",
    Filters: str = "Leveled",
    Workers: int | None = None,
    MaskWorkers: int | None = None,
    StageTiles: str | None = None,
    Force: bool = False,
    FailMissingTileset: bool = False,
    Overlay: bool = False,
    TileXDim: int | None = None,
    TileYDim: int | None = None,
    LevelDirs: dict[int, str] | None = None,
    FilePrefix: str | None = None,
    FilePostfix: str | None = None,
    TilesetMtime: float | None = None,
    AvailableDownsamples: list[int] | None = None,
    TileFetcher: Callable[[int, Iterable[tuple[int, int]]], None] | None = None,
    Crush: Any = None,
    VolumeName: str | None = None,
    Cleanup: bool = False,
    RefreshOData: bool = False,
    Update: bool = False,
    Repair: bool = False,
    **kwargs: Any,
) -> Any:
    """Per-section crop/mask/SA-1B write. Returns a Tileset node only if TileXDim/TileYDim were corrected."""
    if not OutputPath:
        raise NornirUserException("ExportTrainingData needs an output folder (-Output)")
    if Cleanup:
        return None
    _reject_repair_combination(
        repair=bool(Repair),
        force=bool(Force),
        update=bool(Update),
        refresh_odata=bool(RefreshOData),
        cleanup=False,
    )
    if bool(Update) and bool(Force):
        raise NornirUserException("ExportTrainingData -Update cannot be combined with -Force")
    filter_node = FilterNode if FilterNode is not None else VolumeElement
    section = section_node
    if section is None and filter_node is not None and hasattr(filter_node, "FindParent"):
        section = filter_node.FindParent("Section")
    z = int(section.Number) if section is not None else int(kwargs.get("Z", 0))
    sections = load_cache_meta_sections(OutputPath)
    if z in sections:
        report_iterate(
            SECTIONS_TRACK_ID,
            section_visit_index(OutputPath, z),
            len(sections),
            SECTIONS_LABEL,
            depth=0,
            section=z,
        )
    try:
        return _export_section_crops_entry(
            OutputPath=OutputPath,
            VolumeNode=VolumeNode,
            Pad=Pad,
            Downsample=Downsample,
            Exporter=Exporter,
            MaxTexture=MaxTexture,
            MaxTiles=MaxTiles,
            MinProcessPixels=MinProcessPixels,
            IncludeOffEdge=IncludeOffEdge,
            Channels=Channels,
            Filters=Filters,
            Workers=Workers,
            MaskWorkers=MaskWorkers,
            StageTiles=StageTiles,
            Force=Force,
            RefreshOData=RefreshOData,
            Update=Update,
            Repair=Repair,
            FailMissingTileset=FailMissingTileset,
            Overlay=Overlay,
            overrides=TilesetOverrides(
                tile_x_dim=TileXDim,
                tile_y_dim=TileYDim,
                level_dirs=LevelDirs,
                file_prefix=FilePrefix,
                file_postfix=FilePostfix,
                mtime=TilesetMtime,
                available=AvailableDownsamples,
                fetch_tiles=TileFetcher,
                crush=Crush,
            ),
            VolumeName=VolumeName,
            filter_node=filter_node,
            section=section,
            z=z,
        )
    finally:
        if z in sections:
            report_iterate(
                SECTIONS_TRACK_ID,
                section_visit_index(OutputPath, z) + 1,
                len(sections),
                SECTIONS_LABEL,
                depth=0,
                section=z,
            )


def ExportRemoteSections(
    OutputPath: str | None = None,
    VikingXML: str | None = None,
    TileHost: str | None = None,
    TileCache: str | None = None,
    TileRevalidate: str | None = None,
    Sections: list[int] | str | None = None,
    Channels: str = "TEM",
    Filters: str = "Leveled",
    Pad: float = 1.0,
    Downsample: int = 1,
    Exporter: str = EXPORTER_TILED,
    MaxTexture: int | None = None,
    MaxTiles: int | None = None,
    MinProcessPixels: int = 16,
    IncludeOffEdge: bool = False,
    Workers: int | None = None,
    MaskWorkers: int | None = None,
    Force: bool = False,
    RefreshOData: bool = False,
    Update: bool = False,
    Repair: bool = False,
    FailMissingTileset: bool = False,
    Overlay: bool = False,
    Cleanup: bool = False,
    VolumeName: str | None = None,
    http_get: Any = None,
    **kwargs: Any,
) -> None:
    """Export sections of a volume that lives on another server, tiles read through its VikingXML.

    A no-op without ``-VikingXML``. Sections come from the ingest (the annotated ones), limited to
    ``-Sections`` and to those the VikingXML has a matching Channel.Filter tileset for. Tiles are
    fetched into a validated cache folder (see :mod:`remote_tiles`) and the rest is the normal
    section export, so crops, masks and the other products are the same as for a local volume.
    """
    del kwargs
    source = _empty_to_none(VikingXML)
    if source is None or Cleanup:
        return None
    if not OutputPath:
        raise NornirUserException("ExportTrainingData needs an output folder (-Output)")
    from nornir_buildmanager.operations.segmentationtraining.ingest import (
        _write_source_document,
        load_export_source,
    )
    from nornir_buildmanager.operations.segmentationtraining.remote_tiles import (
        RemoteSession,
        load_viking_xml,
        parse_revalidate,
    )

    try:
        volume = load_viking_xml(str(source), host=_empty_to_none(TileHost), http_get=http_get)
        policy = parse_revalidate(_empty_to_none(TileRevalidate))
    except (OSError, ValueError) as exc:
        raise NornirUserException(f"ExportTrainingData -VikingXML {source}: {exc}") from exc
    volume_name = _resolve_export_volume_name(_empty_to_none(VolumeName), volume.name, OutputPath)
    cache_root = Path(_empty_to_none(TileCache) or work_root(OutputPath) / "remote_tiles")
    session = RemoteSession(volume, cache_root, http_get=http_get, revalidate=policy)

    ingested = load_cache_meta_sections(OutputPath)
    wanted = _as_int_list(Sections)
    candidates = ingested or volume.sections()
    if wanted is not None:
        wanted_set = set(wanted)
        candidates = [z for z in candidates if z in wanted_set]
    check_remote_filters_have_tilesets(volume, channels=str(Channels), filters=str(Filters), sections=candidates)
    channel_pattern, filter_pattern = re.compile(str(Channels)), re.compile(str(Filters))
    for z in sorted(set(candidates)):
        matches = [
            item
            for item in volume.tilesets.get(z, ())
            if channel_pattern.match(item.channel) and filter_pattern.match(item.filter)
        ]
        if not matches:
            prettyoutput.Log(f"ExportTrainingData: section {z} has no {Channels}.{Filters} tileset in the VikingXML")
            continue
        if len(matches) > 1:
            prettyoutput.Log(
                f"ExportTrainingData: section {z} has {len(matches)} matching tilesets; using {matches[0].name}"
            )
        tileset = matches[0]
        tiles = session.source_for(tileset)
        ExportSectionCrops(
            OutputPath=OutputPath,
            Z=z,
            VolumeName=volume_name,
            Pad=Pad,
            Downsample=Downsample,
            Exporter=Exporter,
            MaxTexture=MaxTexture,
            MaxTiles=MaxTiles,
            MinProcessPixels=MinProcessPixels,
            IncludeOffEdge=IncludeOffEdge,
            Channels=Channels,
            Filters=Filters,
            Workers=Workers,
            MaskWorkers=MaskWorkers,
            Force=Force,
            RefreshOData=RefreshOData,
            Update=Update,
            Repair=Repair,
            FailMissingTileset=FailMissingTileset,
            Overlay=Overlay,
            TileXDim=tileset.tile_x,
            TileYDim=tileset.tile_y,
            LevelDirs=tiles.level_dirs,
            FilePrefix=tileset.prefix,
            FilePostfix=tileset.postfix,
            AvailableDownsamples=sorted(tileset.levels),
            TileFetcher=tiles.fetch,
            Crush=tileset.crush,
        )
    session.finish()
    prettyoutput.Log(f"ExportTrainingData: {session.summary()}")
    document = load_export_source(OutputPath)
    document["tiles"] = {"vikingXml": str(source), "base": volume.base_url, "cache": str(cache_root)}
    _write_source_document(OutputPath, document)
    return None


_section_visit_order: dict[str, dict[int, int]] = {}
_repair_image_scan: set[str] = set()


def _reject_repair_combination(
    *,
    repair: bool,
    force: bool,
    update: bool,
    refresh_odata: bool,
    cleanup: bool,
) -> None:
    """-Repair fills missing crop PNGs only. It does not rebuild or refresh."""
    if not repair:
        return
    if force or update or refresh_odata or cleanup:
        raise NornirUserException(
            "ExportTrainingData -Repair cannot be combined with "
            "-Force, -Update, -RefreshOData, or -Cleanup"
        )


def _images_index_for_repair(output: Path) -> CropProductIndex:
    """One images/ scandir per output tree, then in-memory existence checks."""
    products = get_product_index(output)
    key = str(products.output)
    if key not in _repair_image_scan:
        products.rescan(IMAGES_FOLDER)
        _repair_image_scan.add(key)
    return products


def _crop_image_indexed(products: CropProductIndex, image_key: str) -> bool:
    """True when the product index already has this crop PNG or a leftover JPEG."""
    if products.exists(IMAGES_FOLDER, crop_image_filename(image_key)):
        return True
    return products.exists(IMAGES_FOLDER, f"{image_key}.jpg")


def missing_crop_marks(
    watermark: SectionWatermark | None,
    products: CropProductIndex,
) -> list[ImageWatermark]:
    """Watermark crops whose image file is absent from the product index."""
    if watermark is None:
        return []
    missing: list[ImageWatermark] = []
    seen: set[str] = set()
    for mark in watermark.images or []:
        if mark.key in seen:
            continue
        seen.add(mark.key)
        if not _crop_image_indexed(products, mark.key):
            missing.append(mark)
    return missing


def _log_repair_keys_without_geometry(
    z: int,
    watermark: SectionWatermark,
    products: CropProductIndex,
) -> None:
    """Log image keys that have no stored crop window, so they cannot be restitched."""
    known = {mark.key for mark in (watermark.images or [])}
    for key in watermark.image_keys or []:
        if key in known or _crop_image_indexed(products, key):
            continue
        prettyoutput.Log(
            f"ExportTrainingData -Repair: section {z} image {key} "
            "is missing and has no crop geometry; skipping"
        )


def reset_section_visit_order(output_path: str) -> None:
    """Clear the section progress cursor for one output tree."""
    _section_visit_order.pop(str(output_path), None)


def section_visit_index(output_path: str, z: int) -> int:
    """Zero-based index that increases in the order sections are entered.

    Volume XML may visit high Z first (RPC2) or low Z first (RPC1). The bar
    follows that visit order instead of the ascending ingest list.
    """
    order = _section_visit_order.setdefault(str(output_path), {})
    return order.setdefault(z, len(order))


@contextmanager
def _staged_section_work(stage_tiles: str | None) -> Iterator[None]:
    """Run one section's stitch work under NumPy.

    Stage pools are released only when the work succeeds; removal of the section
    stage tree is scheduled either way.
    """
    try:
        with force_numpy_computation():
            yield
            nornir_pools.ReleaseStagePools()
    finally:
        # Different sections use distinct z{n} roots; do not block the next section.
        schedule_remove_stage_tree(stage_tiles)


def _export_section_crops_entry(
    *,
    OutputPath: str,
    VolumeNode: Any,
    Pad: float,
    Downsample: int,
    Exporter: str,
    MaxTexture: int | None,
    MaxTiles: int | None,
    MinProcessPixels: int,
    IncludeOffEdge: bool,
    Channels: str,
    Filters: str,
    Workers: int | None,
    MaskWorkers: int | None,
    StageTiles: str | None,
    Force: bool,
    RefreshOData: bool,
    Update: bool,
    Repair: bool,
    FailMissingTileset: bool,
    Overlay: bool,
    overrides: TilesetOverrides,
    VolumeName: str | None,
    filter_node: Any,
    section: Any,
    z: int,
) -> Any:
    """Body of ExportSectionCrops after the sections progress track is opened."""
    repair_marks: list[ImageWatermark] | None = None
    if Repair:
        products = _images_index_for_repair(Path(OutputPath))
        prior = load_section_watermark(OutputPath, z)
        if prior is None:
            prettyoutput.Log(
                f"ExportTrainingData -Repair: section {z} has no watermark, skipping"
            )
            return None
        repair_marks = missing_crop_marks(prior, products)
        _log_repair_keys_without_geometry(z, prior, products)
        if not repair_marks:
            recorded = len({mark.key for mark in (prior.images or [])})
            prettyoutput.Log(
                f"ExportTrainingData -Repair: section {z} — "
                f"all {recorded} images present, skipping"
            )
            return None

    if repair_marks is None:
        records = load_section_records(OutputPath, z)
        if not IncludeOffEdge:
            records = [record for record in records if not record.off_edge]
        if not records:
            prettyoutput.Log(f"ExportTrainingData: no geometries for section {z}")
            _purge_empty_section(Path(OutputPath), z)
            return None
    else:
        records = []

    tileset = _resolve_tileset(
        filter_node,
        downsample=int(Downsample),
        fail_missing=bool(FailMissingTileset),
        overrides=overrides,
        channel_name=str(Channels),
        filter_name=str(Filters),
    )
    if tileset is None:
        return None
    save_node = tileset.save_node

    max_texture = resolve_max_texture(MaxTexture)
    max_tiles_x, max_tiles_y = _max_tiles(
        MaxTiles, max_texture, tileset.tile_shape.x, tileset.tile_shape.y
    )
    volume = sanitize_volume_token(VolumeName) if VolumeName else (
        _resolve_volume_name(VolumeNode, filter_node, section)
        or _resolve_export_volume_name(None, None, OutputPath)
    )
    exporter = (Exporter or EXPORTER_TILED).strip().lower()
    try:
        geometry_version = geometry_version_for(exporter)
    except ValueError as exc:
        raise NornirUserException(str(exc)) from exc
    params = ExportParams(
        pad=float(Pad),
        downsample=int(Downsample),
        max_texture=max_texture,
        min_process_pixels=int(MinProcessPixels),
        include_off_edge=bool(IncludeOffEdge),
        channel=str(Channels),
        filter_name=str(Filters),
        volume=volume,
        geometry_version=geometry_version,
        tile_shape=tileset.tile_shape,
    )
    run = SectionCropRun(
        params=params,
        tileset=tileset,
        exporter=exporter,
        max_tiles_x=max_tiles_x,
        max_tiles_y=max_tiles_y,
        workers=int(Workers) if Workers else (os.cpu_count() or 1),
        mask_workers=int(MaskWorkers) if MaskWorkers else (os.cpu_count() or 1),
        stage_tiles=resolve_section_stage_root(
            _empty_to_none(StageTiles),
            volume=volume,
            z=z,
        ),
        overlay=bool(Overlay),
    )
    if Repair:
        output = Path(OutputPath)
        # Tile stats only for crops that have no PNG. Crops already on disk are
        # not rechecked; a full-volume stat of every window is minutes on CIFS.
        drop_recorded_crops_missing_tiles(
            output,
            z,
            load_section_watermark(OutputPath, z),
            tileset,
            only_keys={mark.key for mark in (repair_marks or [])},
        )
        prior = load_section_watermark(OutputPath, z)
        products = get_product_index(output)
        repair_marks = missing_crop_marks(prior, products)
        if not repair_marks:
            return save_node
        with _staged_section_work(run.stage_tiles):
            stitch_missing_crop_marks(
                output_path=OutputPath,
                z=z,
                marks=repair_marks,
                run=run,
            )
        return save_node
    watermark = load_section_watermark(OutputPath, z)
    if not Update and section_is_fresh(
        records,
        watermark=watermark,
        params=params,
        tileset_mtime=tileset.mtime,
        force=bool(Force),
        refresh_odata=bool(RefreshOData),
    ):
        if not drop_recorded_crops_missing_tiles(Path(OutputPath), z, watermark, tileset):
            prettyoutput.Log(
                f"ExportTrainingData: section {z} is fresh, skipping "
                f"({len(records)} annotation(s))"
            )
        return save_node
    if Update:
        with _staged_section_work(run.stage_tiles):
            update_section_crops(
                output_path=OutputPath,
                z=z,
                records=records,
                previous=watermark,
                run=run,
            )
        return save_node

    with _staged_section_work(run.stage_tiles):
        export_section_crops(
            output_path=OutputPath,
            z=z,
            records=records,
            run=run,
            force=bool(Force),
            refresh_odata=bool(RefreshOData),
            previous=watermark,
        )
    return save_node


def _prefetch_tiles(tileset: ResolvedTileset, requests: Iterable[tuple[int, TileRect | None]]) -> None:
    """Make the tiles under each ``(downsample, tile rectangle)`` current when the tileset is remote.

    Local tilesets have no fetcher and this does nothing. It runs before every check for missing
    tiles, so a cache that is empty or stale is filled first instead of its crops being dropped.
    """
    fetch = tileset.fetch_tiles
    if fetch is None:
        return
    by_downsample: dict[int, list[tuple[int, int]]] = {}
    for downsample, rect in requests:
        if rect is None:
            continue
        by_downsample.setdefault(int(downsample), []).extend(
            (ix, iy) for iy in range(rect.iy0, rect.iy1) for ix in range(rect.ix0, rect.ix1)
        )
    for downsample in sorted(by_downsample):
        fetch(downsample, by_downsample[downsample])


def _tile_layout(tileset: ResolvedTileset, downsample: int = 1) -> TileLayout:
    """Tile naming and pixel size of *tileset*, with the display table of its level at *downsample*.

    A quantized tileset's coarse levels can hold their own codes (``CrushLevelRule``); the table maps them to the
    same gray as level 1.
    """
    lut = None
    if tileset.crush is not None and tileset.crush.is_supported:
        from annotation_crops.crush_display import display_lut

        lut = display_lut(tileset.crush, downsample=downsample)
    return TileLayout(tileset.prefix, tileset.postfix, tileset.tile_shape.x, tileset.tile_shape.y, lut)


def _missing_tiles_for_plan(
    plan: PlannedCrop,
    tileset: ResolvedTileset,
    known: TileExistenceMemo | None = None,
) -> list[tuple[int, int]]:
    """Covering tiles for *plan* that are not in the tileset level directory."""
    window = plan.window
    return missing_tiles_for_window(
        window.origin_x,
        window.origin_y,
        window.width,
        window.height,
        layout=_tile_layout(tileset),
        level_dir=tileset.level_dirs.get(int(plan.downsample)),
        known=known,
    )


def retain_plans_with_tiles(
    output: Path,
    z: int,
    plans: list[PlannedCrop],
    tileset: ResolvedTileset,
    products: CropProductIndex,
) -> list[PlannedCrop]:
    """Drop crops that need a tileset file that is not on disk.

    Dropped crops are counted in one section line. Any TEM image, mask, and
    RLE already written for that image key is deleted.
    """
    kept: list[PlannedCrop] = []
    skipped = 0
    dropped_ids: list[int] = []
    _prefetch_tiles(
        tileset,
        (
            (plan.downsample, plan.window.covering_tiles(tileset.tile_shape.x, tileset.tile_shape.y))
            for plan in plans
        ),
    )
    known: TileExistenceMemo = {}
    for plan in plans:
        missing = _missing_tiles_for_plan(plan, tileset, known)
        if not missing:
            kept.append(plan)
            continue
        skipped += 1
        dropped_ids.extend(plan.location_ids)
        remove_image_key_products(output, plan.image_key, products=products)
    log_missing_crop_tiles(z, skipped, dropped_ids)
    return kept


def _tiles_for_watermark_image(
    mark: ImageWatermark,
    tile_x_dim: int,
    tile_y_dim: int,
) -> TileRect | None:
    """Tile span recorded for one crop, or None when the mark has no extent."""
    if mark.width > 0 and mark.height > 0 and tile_x_dim > 0 and tile_y_dim > 0:
        return CropWindow(mark.origin_x, mark.origin_y, mark.width, mark.height).covering_tiles(
            tile_x_dim, tile_y_dim
        )
    if mark.ix1 > mark.ix0 and mark.iy1 > mark.iy0:
        return TileRect(mark.ix0, mark.ix1, mark.iy0, mark.iy1)
    return None


def drop_recorded_crops_missing_tiles(
    output: Path,
    z: int,
    watermark: SectionWatermark | None,
    tileset: ResolvedTileset,
    only_keys: set[str] | None = None,
) -> bool:
    """Delete already-exported crops whose tiles are gone. Returns True if any were dropped.

    Location ids that have no remaining crop are removed from the watermark,
    catalog, and manifest. Their masks, JSON, and crop files are deleted.

    *only_keys* limits the tile check to those image keys. Other recorded crops
    stay without a tileset stat. ``None`` checks every recorded crop.
    """
    if watermark is None:
        return False
    marks = list(watermark.images or [])
    if not marks:
        return False
    products = get_product_index(output)
    tile_x = tileset.tile_shape.x
    tile_y = tileset.tile_shape.y
    kept: list[ImageWatermark] = []
    dropped_keys: list[str] = []
    dropped_ids: list[int] = []
    skipped = 0
    _prefetch_tiles(
        tileset,
        (
            (mark.downsample, _tiles_for_watermark_image(mark, tile_x, tile_y))
            for mark in marks
            if only_keys is None or mark.key in only_keys
        ),
    )
    known: TileExistenceMemo = {}
    for mark in marks:
        if only_keys is not None and mark.key not in only_keys:
            kept.append(mark)
            continue
        rect = _tiles_for_watermark_image(mark, tile_x, tile_y)
        level_dir = tileset.level_dirs.get(int(mark.downsample))
        missing = (
            missing_covering_tiles(rect, level_dir, tileset.prefix, tileset.postfix, known)
            if rect is not None
            else []
        )
        if not missing:
            kept.append(mark)
            continue
        skipped += 1
        dropped_ids.extend(mark.member_ids)
        remove_image_key_products(output, mark.key, products=products)
        dropped_keys.append(mark.key)
    log_missing_crop_tiles(z, skipped, dropped_ids)
    if not dropped_keys:
        return False
    mark_catalog_dirty()
    kept_ids = {member for mark in kept for member in mark.member_ids}
    save_section_watermark(
        output,
        z,
        SectionWatermark(
            ids=[item for item in watermark.ids if int(item) in kept_ids],
            max_last_modified=watermark.max_last_modified,
            tileset_mtime=watermark.tileset_mtime,
            params_hash=watermark.params_hash,
            downsample=watermark.downsample,
            image_keys=[mark.key for mark in kept],
            images=kept,
        ),
    )
    prune_catalog_section(output, z, kept_ids)
    _strip_manifest_keys(output, z, set(dropped_keys))
    return True


def _strip_manifest_keys(output: Path, z: int, image_keys: set[str]) -> None:
    """Remove manifest rows for *image_keys* on section *z*."""
    if not (output / MANIFEST_FILENAME).is_file() or not image_keys:
        return
    write_manifest_rows(
        output,
        [
            item
            for item in read_manifest_rows(output)
            if not (int(item.get("z", -1)) == int(z) and item.get("imageKey") in image_keys)
        ],
    )


def _run_stitch_jobs(
    jobs: list[StitchJob],
    *,
    z: int,
    tileset: ResolvedTileset,
    workers: int,
    stage_tiles: str | None,
    products: CropProductIndex,
) -> list[BlankCrop]:
    """Stitch *jobs* only. Tile reads stay inside the jobs' tile windows.

    Returns crops whose stitched pixels are more than half saturated.
    """
    if not jobs:
        return []
    blank_crops: list[BlankCrop] = []
    level_dirs = tileset.level_dirs
    tile_shape = tileset.tile_shape
    by_d: dict[int, list[StitchJob]] = {}
    for job in jobs:
        by_d.setdefault(job.downsample, []).append(job)
    stitch_reporter = prettyoutput.TaskProgressReporter(
        STITCH_TRACK_ID,
        len(jobs),
        name=STITCH_LABEL,
        section=z,
    )
    stitch_reporter.start()
    stitch_offset = 0
    try:
        for downsample in sorted(by_d):
            level_dir = level_dirs.get(downsample)
            group = by_d[downsample]
            layout = _tile_layout(tileset, downsample)
            if not level_dir:
                _logger.warning("No tileset level for downsample %s, skipping stitch", downsample)
                stitch_offset += len(group)
                stitch_reporter.update(stitch_offset)
                continue
            stage_dir = None
            if stage_tiles:
                stage_dir = downsample_stage_dir(stage_tiles, downsample)
                os.makedirs(stage_dir, exist_ok=True)
            offset = stitch_offset
            band_width = default_column_band(
                workers,
                group,
                tile_x_dim=tile_shape.x,
                tile_y_dim=tile_shape.y,
            )
            strip_total = count_column_bands(group, band_width)
            strip_reporter: prettyoutput.TaskProgressReporter | None = None
            if strip_total > 0:
                strip_reporter = prettyoutput.TaskProgressReporter(
                    STRIPS_TRACK_ID,
                    strip_total,
                    name=STRIPS_LABEL,
                    section=z,
                )
                strip_reporter.start()

            def on_stitch_progress(done: int, _total: int, _offset: int = offset) -> None:
                """Advance the section stitch bar. The offset is bound here so the next downsample does not move it."""
                stitch_reporter.update(_offset + done)

            def on_band(
                done: int,
                _total: int,
                element: str,
                _reporter: prettyoutput.TaskProgressReporter | None = strip_reporter,
            ) -> None:
                """Advance the column-strip bar. The reporter is bound here for this downsample only."""
                if _reporter is not None:
                    _reporter.update(done, element=element)

            try:
                sweep_stitch_jobs(
                    group,
                    source_dir=level_dir,
                    layout=layout,
                    workers=workers,
                    stage_dir=stage_dir,
                    use_shared_memory=workers > 1,
                    finer_dirs=finer_dirs_for_downsample(downsample, level_dirs) or None,
                    column_band=band_width,
                    on_progress=on_stitch_progress,
                    on_band=on_band if strip_reporter is not None else None,
                    blank_crops=blank_crops,
                )
            finally:
                if strip_reporter is not None:
                    strip_reporter.complete()
            for job in group:
                products.note_path(job.image_path)
                leftover = Path(job.image_path).with_suffix(".jpg")
                if leftover.name != Path(job.image_path).name:
                    products.forget(IMAGES_FOLDER, leftover.name)
            stitch_offset += len(group)
    finally:
        stitch_reporter.complete()
    return blank_crops


def _stitch_job_from_mark(mark: ImageWatermark, tile_shape: Shape, image_path: Path) -> StitchJob | None:
    """Rebuild one stitch job from the watermark crop window. None when extent was not recorded."""
    if mark.width <= 0 or mark.height <= 0 or tile_shape.x <= 0 or tile_shape.y <= 0:
        return None
    window = CropWindow(mark.origin_x, mark.origin_y, mark.width, mark.height)
    snap = window.covering_tiles(tile_shape.x, tile_shape.y)
    crop_x, crop_y = window.crop_offset(tile_shape.x, tile_shape.y)
    return StitchJob(
        image_key=mark.key,
        snap=snap,
        downsample=mark.downsample,
        tile_shape=tile_shape,
        image_path=str(image_path),
        crop_x=crop_x,
        crop_y=crop_y,
        crop_width=mark.width,
        crop_height=mark.height,
    )


def stitch_missing_crop_marks(
    *,
    output_path: str | os.PathLike[str],
    z: int,
    marks: list[ImageWatermark],
    run: SectionCropRun,
) -> int:
    """Write crop PNGs for *marks* only. Masks, JSON, and other images stay as they are."""
    output = Path(output_path)
    products = get_product_index(output)
    tileset = run.tileset
    tile_shape = tileset.tile_shape
    jobs: list[StitchJob] = []
    skipped = 0
    _prefetch_tiles(
        tileset,
        (
            (mark.downsample, _tiles_for_watermark_image(mark, tile_shape.x, tile_shape.y))
            for mark in marks
        ),
    )
    known: TileExistenceMemo = {}
    layout = _tile_layout(tileset)
    for mark in marks:
        image_path = output / IMAGES_FOLDER / crop_image_filename(mark.key)
        job = _stitch_job_from_mark(mark, tile_shape, image_path)
        if job is None:
            prettyoutput.Log(
                f"ExportTrainingData -Repair: section {z} image {mark.key} "
                "has no stored crop window; skipping"
            )
            continue
        missing = missing_tiles_for_window(
            mark.origin_x,
            mark.origin_y,
            mark.width,
            mark.height,
            layout=layout,
            level_dir=tileset.level_dirs.get(int(mark.downsample)),
            known=known,
        )
        if missing:
            skipped += 1
            continue
        jobs.append(job)
    blank = _run_stitch_jobs(
        jobs,
        z=z,
        tileset=tileset,
        workers=run.workers,
        stage_tiles=run.stage_tiles,
        products=products,
    )
    ignore_blank_crops(
        output,
        z,
        blank,
        {mark.key: mark.member_ids for mark in marks},
    )
    if jobs or blank:
        mark_catalog_dirty()
    prettyoutput.Log(
        f"ExportTrainingData -Repair: section {z} — "
        f"{len(jobs)} image(s) written, {skipped} crop(s) skipped for missing tiles"
    )
    return len(jobs)


def export_section_crops(
    *,
    output_path: str | os.PathLike[str],
    z: int,
    records: list[LocationRecord],
    run: SectionCropRun,
    force: bool,
    refresh_odata: bool = False,
    previous: SectionWatermark | None = None,
) -> list[str]:
    """Plan, stitch, rasterize, and write SA-1B products for one section."""
    params = run.params
    tileset = run.tileset
    tile_shape = tileset.tile_shape
    tileset_mtime = tileset.mtime
    exporter = run.exporter
    workers = run.workers
    mask_workers = run.mask_workers
    stage_tiles = run.stage_tiles
    overlay = run.overlay
    with force_numpy_computation():
        output = Path(output_path)
        ensure_export_source(output)
        record_export_exporter(output, exporter)
        odata = odata_url_from_output(output)
        products = get_product_index(output)
        plans, polygons_by_id = plan_section_crops(
            records,
            params=params,
            tileset=tileset,
            exporter=exporter,
        )
        plans = retain_plans_with_tiles(output, z, plans, tileset, products)
        by_id = {record.id: record for record in records}
        previous_images = {item.key: item for item in (previous.images or [])} if previous else {}
        previous_hash = previous.params_hash if previous else None
        previous_mtime = previous.tileset_mtime if previous else None
        current_keys = {plan.image_key for plan in plans}
        previous_keys = set(previous.image_keys or []) if previous else set()
        _remove_stale_image_products(output, previous_keys - current_keys, products=products)
        for plan in plans:
            remove_member_files_not_in(
                output, plan.image_key, set(plan.location_ids), products=products
            )

        mask_jobs: list[MaskJob] = []
        stitch_jobs: list[StitchJob] = []
        join_specs: list[tuple[PlannedCrop, RebuildMode]] = []
        manifest_rows: list[dict[str, Any]] = []

        for plan in plans:
            image_path = output / IMAGES_FOLDER / crop_image_filename(plan.image_key)
            json_path = output / IMAGES_FOLDER / f"{plan.image_key}.json"
            current_mark = image_watermark(plan, by_id)
            mode = image_rebuild_mode(
                current_mark,
                previous_images.get(plan.image_key),
                image_path=image_path,
                json_path=json_path,
                params_hash=params.hash(),
                previous_params_hash=previous_hash,
                tileset_mtime=tileset_mtime,
                previous_tileset_mtime=previous_mtime,
                force=force,
                refresh_odata=refresh_odata,
                products=products,
            )
            if mode == REBUILD_SKIP:
                join_specs.append((plan, mode))
                manifest_rows.append(_manifest_row(plan, z, params.volume))
                continue
            mask_jobs.extend(mask_jobs_for_plan(output, plan, polygons_by_id))
            if mode == REBUILD_FULL:
                if not force and products.exists(IMAGES_FOLDER, image_path.name):
                    # PNG already on disk; skip restitch unless -Force was passed.
                    # Masks still run below since we may have no prior watermark.
                    mode = REBUILD_MASK_ONLY
                else:
                    stitch_jobs.append(stitch_job_for_plan(plan, tile_shape, image_path))
            join_specs.append((plan, mode))

        _log_section_rebuild_plan(z, join_specs)

        mask_results: list[dict[str, Any]] = []
        if mask_jobs:
            mask_reporter = prettyoutput.TaskProgressReporter(
                MASKS_TRACK_ID,
                len(mask_jobs),
                name=MASKS_LABEL,
                section=z,
            )
            mask_reporter.start()
            try:
                mask_results = run_mask_jobs(
                    mask_jobs,
                    workers=mask_workers,
                    on_complete=mask_reporter.update,
                )
            finally:
                mask_reporter.complete()
            for job in mask_jobs:
                products.note_path(job.mask_path)
                products.note_path(job.rle_path)
        apply_ignore_moves(output)

        blank_crops = _run_stitch_jobs(
            stitch_jobs,
            z=z,
            tileset=tileset,
            workers=workers,
            stage_tiles=stage_tiles,
            products=products,
        )

        mask_by_member = {(item["image_key"], item["location_id"]): item for item in mask_results}
        image_marks: list[ImageWatermark] = []
        for plan, mode in join_specs:
            image_marks.append(image_watermark(plan, by_id))
            if mode == REBUILD_SKIP:
                # Crop/mask membership and OData LastModified already matched. Only
                # ``stat`` overlay vs on-disk TEM/masks — never load pixels or restitch.
                json_path = output / IMAGES_FOLDER / f"{plan.image_key}.json"
                if ensure_sa1b_odata(json_path, odata):
                    products.note_path(json_path)
                if overlay and not _overlay_is_fresh(output, plan, products):
                    _write_plan_overlay(output, plan, tile_shape.x, tile_shape.y, products)
                continue
            width, height = plan.output_size()
            annotations: list[dict[str, Any]] = []
            mask_paths: list[str] = []
            for location_id in plan.location_ids:
                rle_name = f"{plan.image_key}_{location_id}.json"
                mask_name = MaskName(plan.image_key, location_id).format()
                rle_path = rle_dir(output) / rle_name
                mask_path = output / MASKS_FOLDER / mask_name
                if not products.exists(RLE_FOLDER, rle_name):
                    continue
                try:
                    rle = json.loads(rle_path.read_text(encoding="utf-8"))
                except OSError:
                    products.refresh_one(RLE_FOLDER, rle_name)
                    continue
                record = by_id[location_id]
                window_index, window_count = plan.window_of.get(location_id, (0, 1))
                stats = mask_by_member.get((plan.image_key, location_id), {})
                bbox = stats.get("bbox") or _bbox_area_from_rle(rle)[0]
                area = stats.get("area")
                if area is None:
                    _, area = _bbox_area_from_rle(rle)
                annotations.append(
                    sa1b_annotation(
                        record,
                        rle=rle,
                        bbox=bbox,
                        area=int(area),
                        window_index=window_index,
                        window_count=window_count,
                        origin_x=plan.window.origin_x,
                        origin_y=plan.window.origin_y,
                    )
                )
                if products.exists(MASKS_FOLDER, mask_name):
                    mask_paths.append(str(mask_path))
            image_name = crop_image_filename(plan.image_key)
            json_path = output / IMAGES_FOLDER / f"{plan.image_key}.json"
            write_sa1b_json(
                json_path,
                file_name=image_name,
                width=width,
                height=height,
                annotations=annotations,
                downsample=plan.downsample,
                volume=params.volume,
                odata=odata,
            )
            products.note_path(json_path)
            if overlay:
                overlay_path = output / OVERLAYS_FOLDER / f"{plan.image_key}.png"
                write_overlay(
                    overlay_path,
                    width=width,
                    height=height,
                    mask_paths=mask_paths,
                    tem_path=output / IMAGES_FOLDER / image_name,
                )
                products.note_path(overlay_path)
            manifest_rows.append(_manifest_row(plan, z, params.volume))

        replace_manifest_rows(output, z, manifest_rows)
        save_section_watermark(
            output,
            z,
            SectionWatermark(
                ids=sorted(id_set(records)),
                max_last_modified=max_last_modified(records).isoformat(),
                tileset_mtime=tileset_mtime,
                params_hash=params.hash(),
                downsample=params.downsample,
                image_keys=[plan.image_key for plan in plans],
                images=image_marks,
            ),
        )
        image_keys = [plan.image_key for plan in plans]
        exported_ids = {location_id for plan in plans for location_id in plan.location_ids}
        ignore_blank_crops(
            output,
            z,
            blank_crops,
            {plan.image_key: plan.location_ids for plan in plans},
        )
        write_split_mask_overviews(
            output, image_marks, exported_ids, max_edge=params.max_texture, png=overlay
        )
        upsert_catalog(output, exported_ids, z=z, image_keys=image_keys)
        prune_catalog_section(output, z, exported_ids)
        return image_keys


def resolve_max_texture(flag: int | None) -> int:
    """Return -MaxTexture if set, otherwise 1024 pixels per crop axis."""
    if flag:
        return int(flag)
    return 1024


def _max_tiles(
    override: int | None,
    max_texture: int,
    tile_x_dim: int,
    tile_y_dim: int,
) -> tuple[int, int]:
    """Tiles per crop axis from ``-MaxTiles``, else ``MaxTexture`` divided by tile size."""
    if override:
        value = max(1, int(override))
        return value, value
    if tile_x_dim <= 0 or tile_y_dim <= 0:
        raise NornirUserException("Tileset TileXDim/TileYDim must be positive")
    return max(1, math.floor(max_texture / tile_x_dim)), max(1, math.floor(max_texture / tile_y_dim))


@dataclass(frozen=True, slots=True)
class TilesetOverrides:
    """Explicit ExportSectionCrops tileset values (all set by ExportRemoteSections for a VikingXML tileset).

    With ``level_dirs`` and both tile dims set the Filter is not consulted; otherwise each
    non-None value overrides the matching Tileset field and ``fetch_tiles`` is unused.
    """

    tile_x_dim: int | None = None
    tile_y_dim: int | None = None
    level_dirs: dict[int, str] | None = None
    file_prefix: str | None = None
    file_postfix: str | None = None
    mtime: float | None = None
    available: list[int] | None = None
    #: ``(downsample, tile coords) -> None``: make those tiles current in ``level_dirs``.
    fetch_tiles: Callable[[int, Iterable[tuple[int, int]]], None] | None = None
    #: Quantized-tile display parameters (``annotation_crops.crush_display.CrushInfo``), or None.
    crush: Any = None


def _resolve_tileset(
    filter_node: Any,
    *,
    downsample: int,
    fail_missing: bool,
    overrides: TilesetOverrides,
    channel_name: str,
    filter_name: str,
) -> ResolvedTileset | None:
    """Tile size and level directories from the filter, or from explicit overrides.

    A sampled PNG wins over ``TileXDim`` / ``TileYDim`` when they disagree, and
    the tileset node is updated so later stages see the real size.
    """
    o = overrides
    if o.level_dirs is not None and o.tile_x_dim and o.tile_y_dim:
        return ResolvedTileset(
            tile_shape=Shape.from_xy(x=int(o.tile_x_dim), y=int(o.tile_y_dim)),
            available=o.available or sorted(o.level_dirs),
            level_dirs={int(k): str(v) for k, v in o.level_dirs.items()},
            prefix=o.file_prefix or "",
            postfix=o.file_postfix or ".png",
            mtime=o.mtime,
            fetch_tiles=o.fetch_tiles,
            crush=o.crush,
        )
    if filter_node is None or not hasattr(filter_node, "Tileset"):
        return _missing_tileset("ExportTrainingData needs a Filter with a Tileset", fail_missing)
    tileset = filter_node.Tileset
    if tileset is None:
        where = getattr(filter_node, "FullPath", channel_name + "/" + filter_name)
        return _missing_tileset(f"No Tileset on filter {where}", fail_missing)
    levels = list(getattr(tileset, "Levels", []) or [])
    available_levels = sorted({int(level.Downsample) for level in levels if int(level.Downsample) >= 1}) or [downsample]
    dirs: dict[int, str] = {}
    mtimes: list[float] = []
    for level in levels:
        d = int(level.Downsample)
        dirs[d] = level.FullPath
        stamp = _level_mtime(level)
        if stamp is not None:
            mtimes.append(stamp)
    declared_x = int(o.tile_x_dim or tileset.TileXDim or 0)
    declared_y = int(o.tile_y_dim or tileset.TileYDim or 0)
    prefix = o.file_prefix if o.file_prefix is not None else (tileset.FilePrefix or "")
    postfix = o.file_postfix if o.file_postfix is not None else (tileset.FilePostfix or ".png")
    resolved_mtime = o.mtime if o.mtime is not None else (max(mtimes) if mtimes else None)
    finest = min(dirs) if dirs else int(downsample)
    sample_dir = dirs.get(finest)
    actual = probe_tile_pixel_size(sample_dir, postfix=str(postfix)) if sample_dir else None
    resolved_x, resolved_y = declared_x, declared_y
    save_node = None
    if actual is not None:
        resolved_x, resolved_y = actual
        if resolved_x != declared_x or resolved_y != declared_y:
            prettyoutput.Log(
                f"ExportTrainingData: tileset PNG is {resolved_x}x{resolved_y} but "
                f"TileXDim/TileYDim is {declared_x}x{declared_y}; updating VolumeData"
            )
            tileset.TileXDim = resolved_x
            tileset.TileYDim = resolved_y
            save_node = tileset
    return ResolvedTileset(
        tile_shape=Shape.from_xy(x=resolved_x, y=resolved_y),
        available=o.available or available_levels,
        level_dirs=dirs,
        prefix=prefix,
        postfix=postfix,
        mtime=resolved_mtime,
        save_node=save_node,
        crush=o.crush or _filter_crush(filter_node),
    )


def _filter_crush(filter_node: Any) -> Any:
    """Display parameters of a quantized filter (its ``Crush*`` attributes and ``CodeHistogram``), or None.

    The coarse levels of its Tileset that hold their own quantization (``CrushLevelRule``) are included.
    """
    from annotation_crops.crush_display import CrushInfo, level_rules

    attributes = getattr(filter_node, "attrib", None)
    if not isinstance(attributes, Mapping):
        return None
    tileset = getattr(filter_node, "Tileset", None)
    tileset_attributes = getattr(tileset, "attrib", None)
    levels = level_rules(tileset_attributes, list(tileset.findall("Level"))) \
        if tileset is not None and isinstance(tileset_attributes, Mapping) else ()
    return CrushInfo.from_attributes(attributes, getattr(filter_node, "CodeHistogram", None), levels)


def _missing_tileset(message: str, fail_missing: bool) -> None:
    """Raise ``message`` as ``NornirUserException`` when ``fail_missing``, else log it."""
    if fail_missing:
        raise NornirUserException(message)
    prettyoutput.Log(message)


def _wrong_filter_message(z: int, channel: str, wanted: str, with_tileset: Iterable[str]) -> str:
    """The error for a ``-Filters`` with no Tileset in section ``z`` where other filters of ``channel`` have one."""
    names = sorted(set(with_tileset))
    advice = names[0] if len(names) == 1 else "one of " + ", ".join(names)
    return (
        f"No Tileset on filter {channel}/{wanted} in section {z}; "
        f"filters with a Tileset: {', '.join(names)}. Pass -Filters {advice}."
    )


def _name_matcher(pattern: str) -> Callable[[str], bool]:
    """Match a name the way the pipeline's ``RequireMatch`` does: ``*`` matches all, else ``re.match``."""
    text = str(pattern)
    if text == "*":
        return lambda _name: True
    compiled = re.compile(text)
    return lambda name: compiled.match(name) is not None


def check_local_filters_have_tilesets(
    volume_node: Any,
    *,
    channels: str,
    filters: str,
    sections: Iterable[int] | None,
) -> None:
    """Refuse a ``-Filters`` that has no Tileset in a section where another filter of the same channel has one.

    Without it, ``-Filters Leveled`` on a ``TEMBuildQuantized`` volume (Viking tiles only under ``Quantized``)
    skips every section and exports nothing. A section where no filter of the channel has a Tileset is unbuilt,
    not a wrong flag: it passes here, and ``_resolve_tileset`` skips it later (or raises under
    ``-FailMissingTileset``). Raises ``NornirUserException`` at the first wrong section.
    """
    if volume_node is None or not hasattr(volume_node, "findall"):
        return
    wanted = None if sections is None else sorted({int(z) for z in sections})
    channel_matches, filter_matches = _name_matcher(channels), _name_matcher(filters)
    for block in volume_node.findall("Block"):
        section_nodes = block.Sections if wanted is None else block.IterSectionsByNumber(wanted)
        for section in section_nodes:
            for channel in section.findall("Channel"):
                channel_name = str(channel.Name)
                if not channel_matches(channel_name):
                    continue
                matched: list[str] = []
                with_tileset: list[str] = []
                for filter_node in channel.findall("Filter"):
                    filter_name = str(filter_node.Name)
                    has_tileset = filter_node.Tileset is not None
                    if filter_matches(filter_name):
                        if has_tileset:
                            break
                        matched.append(filter_name)
                    elif has_tileset:
                        with_tileset.append(filter_name)
                else:
                    if matched and with_tileset:
                        raise NornirUserException(
                            _wrong_filter_message(
                                int(section.Number), channel_name, ", ".join(matched), with_tileset
                            )
                        )


def check_remote_filters_have_tilesets(
    volume: RemoteVolume,
    *,
    channels: str,
    filters: str,
    sections: Iterable[int],
) -> None:
    """Refuse a ``-Filters`` that matches no VikingXML tileset in a section that has tilesets of the same channel.

    The remote counterpart of :func:`check_local_filters_have_tilesets`. A section with no tileset of the channel
    is unbuilt and passes; ``ExportRemoteSections`` logs and skips it.
    """
    channel_matches, filter_matches = _name_matcher(channels), _name_matcher(filters)
    for z in sorted(set(sections)):
        same_channel = [item for item in volume.tilesets.get(z, ()) if channel_matches(item.channel)]
        if not same_channel or any(filter_matches(item.filter) for item in same_channel):
            continue
        channel = min(item.channel for item in same_channel)
        raise NornirUserException(
            _wrong_filter_message(
                z, channel, str(filters), [item.filter for item in same_channel if item.channel == channel]
            )
        )


def check_export_filters(
    VolumeNode: Any = None,
    VikingXML: str | None = None,
    TileHost: str | None = None,
    Sections: list[int] | str | None = None,
    Channels: str = "TEM",
    Filters: str = "Leveled",
    Cleanup: bool = False,
    http_get: Any = None,
    **kwargs: Any,
) -> None:
    """Up-front check, run by ``CheckTrainingSet``: refuse a ``-Filters`` that would skip sections that have tiles.

    Checks the local volume's selected sections and, with ``-VikingXML``, the remote volume's, before the
    ingest and any export. ``-Cleanup`` stitches nothing and is not checked. Writes nothing.
    """
    del kwargs
    if Cleanup:
        return
    wanted = _as_int_list(Sections)
    check_local_filters_have_tilesets(VolumeNode, channels=str(Channels), filters=str(Filters), sections=wanted)
    source = _empty_to_none(VikingXML)
    if source is None:
        return
    from nornir_buildmanager.operations.segmentationtraining.remote_tiles import (
        load_viking_xml,
    )

    try:
        volume = load_viking_xml(str(source), host=_empty_to_none(TileHost), http_get=http_get)
    except (OSError, ValueError) as exc:
        raise NornirUserException(f"ExportTrainingData -VikingXML {source}: {exc}") from exc
    remote_sections = volume.sections()
    if wanted is not None:
        wanted_set = set(wanted)
        remote_sections = [z for z in remote_sections if z in wanted_set]
    check_remote_filters_have_tilesets(volume, channels=str(Channels), filters=str(Filters), sections=remote_sections)


def _level_mtime(level: Any) -> float | None:
    """Level timestamp from ``ValidationTime``, else the level directory mtime."""
    validation = getattr(level, "ValidationTime", None)
    if isinstance(validation, datetime) and validation != datetime.min:
        try:
            return validation.timestamp()
        except (OSError, OverflowError, ValueError):
            # Naive dates outside the platform's time_t range (e.g. year 1 or 9999 on Windows).
            pass
    path = getattr(level, "FullPath", None)
    if path and os.path.isdir(path):
        return os.path.getmtime(path)
    return None


def _overlay_is_fresh(output: Path, plan: PlannedCrop, products: CropProductIndex) -> bool:
    """True when the QA overlay exists and is at least as new as TEM crop and masks.

    Uses indexed mtimes only. OData LastModified is already handled by
    ``image_rebuild_mode`` before skip.
    """
    del output
    overlay_mtime = products.mtime(OVERLAYS_FOLDER, f"{plan.image_key}.png")
    if overlay_mtime is None:
        return False
    tem_name = f"{plan.image_key}.png"
    if not products.exists(IMAGES_FOLDER, tem_name):
        tem_name = f"{plan.image_key}.jpg"
    tem_mtime = products.mtime(IMAGES_FOLDER, tem_name)
    if tem_mtime is not None and seconds_significantly_newer(tem_mtime, overlay_mtime):
        return False
    for location_id in plan.location_ids:
        mask_mtime = products.mtime(MASKS_FOLDER, MaskName(plan.image_key, location_id).format())
        if mask_mtime is not None and seconds_significantly_newer(mask_mtime, overlay_mtime):
            return False
    return True


def _write_plan_overlay(
    output: Path,
    plan: PlannedCrop,
    tile_x_dim: int,
    tile_y_dim: int,
    products: CropProductIndex,
) -> None:
    """Rebuild a QA overlay from the on-disk TEM crop and 1-bit masks.

    Does not restitch mosaic tiles. Callers should use :func:`_overlay_is_fresh`
    first when only timestamps may have changed.
    """
    del tile_x_dim, tile_y_dim
    width, height = plan.output_size()
    tem_name = f"{plan.image_key}.png"
    if not products.exists(IMAGES_FOLDER, tem_name) and products.exists(IMAGES_FOLDER, f"{plan.image_key}.jpg"):
        tem_name = f"{plan.image_key}.jpg"
    tem = output / IMAGES_FOLDER / tem_name
    mask_names = (MaskName(plan.image_key, location_id).format() for location_id in plan.location_ids)
    mask_paths = [str(output / MASKS_FOLDER / name) for name in mask_names if products.exists(MASKS_FOLDER, name)]
    overlay_path = output / OVERLAYS_FOLDER / f"{plan.image_key}.png"
    write_overlay(
        overlay_path,
        width=width,
        height=height,
        mask_paths=mask_paths,
        tem_path=tem,
    )
    products.note_path(overlay_path)


def _manifest_row(plan: PlannedCrop, z: int, volume: str) -> dict[str, Any]:
    """One ``manifest.jsonl`` row for a planned crop."""
    return {
        "z": z,
        "volume": volume,
        "imageKey": plan.image_key,
        "downsample": plan.downsample,
        "image": f"images/{crop_image_filename(plan.image_key)}",
        "json": f"images/{plan.image_key}.json",
        "locationIds": plan.location_ids,
    }


def _purge_empty_section(output: Path, z: int) -> None:
    """Remove crop products and catalog rows for a Z that no longer has locations."""
    watermark = load_section_watermark(output, z)
    keys: set[str] = set()
    if watermark is not None:
        keys.update(watermark.image_keys or [])
        keys.update(item.key for item in (watermark.images or []))
    # One folder scan for the whole tree. Per-key globs re-list masks/ on CIFS.
    products = get_product_index(output)
    _remove_stale_image_products(output, keys, products=products)
    replace_manifest_rows(output, z, [])
    section_meta_path(output, z).unlink(missing_ok=True)
    prune_catalog_section(output, z, set())


def _remove_stale_image_products(
    output: Path,
    stale_keys: set[str],
    *,
    products: CropProductIndex | None = None,
) -> None:
    """Delete prior crop products whose keys are no longer emitted for this Z."""
    for key in stale_keys:
        remove_image_key_products(output, key, products=products)


def _resolve_volume_name(*nodes: Any) -> str | None:
    """Volume XML Name, sanitized for filenames, or None when no node names the volume."""
    for node in nodes:
        if node is None:
            continue
        tag = getattr(node, "tag", None)
        name = getattr(node, "Name", None)
        if tag == "Volume" and name:
            return sanitize_volume_token(str(name))
        finder = getattr(node, "FindParent", None)
        if not callable(finder):
            continue
        parent = finder("Volume")
        parent_name = getattr(parent, "Name", None) if parent is not None else None
        if parent_name:
            return sanitize_volume_token(str(parent_name))
    return None


def _resolve_export_volume_name(explicit: str | None, declared: str | None, output_path: str | None) -> str:
    """Volume name for the manifest, image keys and links: ``-VolumeName``, then the volume's own name,
    then the name of the annotation server. Raises when none of them names the volume, because a guessed
    placeholder ends up in every manifest row and in the links built from it."""
    for name in (explicit, declared):
        if name and str(name).strip():
            return sanitize_volume_token(str(name))
    odata = odata_url_from_output(output_path) if output_path else None
    derived = volume_name_from_odata_url(odata)
    if derived:
        prettyoutput.Log(f"ExportTrainingData: volume has no name; using {derived} from the annotation server {odata}")
        return sanitize_volume_token(derived)
    raise NornirUserException(
        "ExportTrainingData cannot tell what the volume is called: the VikingXML has no Name"
        + (f" and the annotation server {odata} does not name it" if odata else " and no annotation server is recorded")
        + ". Pass -VolumeName."
    )


def _log_section_rebuild_plan(z: int, join_specs: list[tuple[PlannedCrop, RebuildMode]]) -> None:
    """Log how many annotations and crops are skipped vs regenerated for one Z."""
    left_alone: set[int] = set()
    regenerate: set[int] = set()
    crops_skip = 0
    crops_mask_only = 0
    crops_full = 0
    for plan, mode in join_specs:
        members = set(plan.location_ids)
        if mode == REBUILD_SKIP:
            crops_skip += 1
            left_alone |= members
        elif mode == REBUILD_MASK_ONLY:
            crops_mask_only += 1
            regenerate |= members
        else:
            crops_full += 1
            regenerate |= members
    # A location on both a skipped crop and a regen crop still needs work.
    left_alone -= regenerate
    prettyoutput.Log(
        f"ExportTrainingData: section {z} — "
        f"{len(left_alone)} annotation(s) left alone, "
        f"{len(regenerate)} need regeneration "
        f"({crops_mask_only} crop(s) mask-only, {crops_full} crop(s) full stitch); "
        f"crops skip={crops_skip} mask_only={crops_mask_only} full={crops_full}"
    )


def _empty_to_none(value: Any) -> Any:
    """Treat ``None`` and blank strings as missing."""
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return value


def _as_int_list(value: Any) -> list[int] | None:
    """Normalize a scalar, list, or ``-Sections``-style ``1,3,5-7`` string."""
    if value is None or value == "":
        return None
    if isinstance(value, str):
        parsed = IntegerList(value)
        return parsed or None
    if isinstance(value, list):
        flattened: list[int] = []
        for item in value:
            if isinstance(item, str) and ("," in item or "-" in item.strip()):
                flattened.extend(IntegerList(item))
            else:
                flattened.append(int(item))
        return flattened or None
    return [int(value)]
