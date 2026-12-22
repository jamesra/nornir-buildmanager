"""OData and Geometries-dump ingest into per-section JSONL."""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Iterable, Iterator
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote, urljoin, urlparse
from urllib.request import Request, urlopen

from nornir_buildmanager.exceptions import NornirUserException
from nornir_buildmanager.operations.segmentationtraining.atomic_io import atomic_write_text, read_json_object
from nornir_buildmanager.operations.segmentationtraining.workdir import work_root
from nornir_buildmanager.operations.segmentationtraining.progress import (
    INGEST_LABEL,
    INGEST_TRACK_ID,
    IterateProgressReporter,
)
from nornir_buildmanager.operations.segmentationtraining.records import (
    SCHEMA_VERSION,
    LocationRecord,
    circle_odata_filter,
    parse_datetime,
    resolve_odata_filter,
)
from nornir_buildmanager.operations.segmentationtraining.wkt import (
    circle_from_odata_entity,
    location_from_odata_entity,
)

_logger = logging.getLogger(__name__)

# Locations per OData request: throughput only (the export pages through all of them). Value from a9db3cb.
ODATA_PAGE_SIZE = 16384
# ASP.NET EnableQueryAttribute default; $filter AST nodes above this return 400.
ODATA_MAX_FILTER_NODES = 100
# Nodes kept free below ODATA_MAX_FILTER_NODES in case estimate_odata_filter_nodes undercounts the server's
# parse tree (a9db3cb); a request limit, not a result.
ODATA_FILTER_NODE_MARGIN = 10
# Socket timeout per blocking operation (connect, or a gap between reads), not a cap on the
# whole page. Generous because the server may compute a full ODATA_PAGE_SIZE page before the
# first byte; it exists so a stalled server fails the run instead of hanging it forever.
ODATA_TIMEOUT_SECONDS = 300.0
_ODATA_FILTER_TOKEN = re.compile(
    r"'(?:''|[^'])*'|[A-Za-z_][A-Za-z0-9_]*|[+-]?\d+(?:\.\d+)?"
)
_ODATA_COMPARISON = frozenset({"eq", "ne", "gt", "ge", "lt", "le"})
HttpGet = Callable[[str], dict[str, Any]]


def work_dir(output_path: str | os.PathLike[str]) -> Path:
    """Return the work folder for *output_path* (outside it; see ``workdir``), creating it."""
    path = work_root(output_path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def section_jsonl_path(output_path: str | os.PathLike[str], z: int) -> Path:
    """Per-section spill file used by ExportSectionCrops."""
    return work_dir(output_path) / f"section_{z}.jsonl"


def circles_jsonl_path(output_path: str | os.PathLike[str], z: int) -> Path:
    """Per-section circle spill. Never read by mask planning; only by ``circles.py``."""
    return work_dir(output_path) / f"circles_{z}.jsonl"


def cache_meta_path(output_path: str | os.PathLike[str]) -> Path:
    """Sidecar describing the ingest snapshot."""
    return work_dir(output_path) / "cache.meta.json"


def export_source_path(output_path: str | os.PathLike[str]) -> Path:
    """Durable provenance file next to crops, not in the work folder."""
    return Path(output_path) / "source.json"


def load_cache_meta(output_path: str | os.PathLike[str]) -> dict[str, Any]:
    """Return the ingest cache sidecar, or `{}` when it is missing or invalid."""
    return read_json_object(cache_meta_path(output_path)) or {}


def load_cache_meta_sections(output_path: str | os.PathLike[str]) -> list[int]:
    """Section numbers recorded by the last ingest, in cache order."""
    sections: list[int] = []
    for item in load_cache_meta(output_path).get("sections") or []:
        try:
            sections.append(int(item))
        except (TypeError, ValueError):
            continue
    return sections


_SOURCE_EXPORTERS = frozenset({"tiled", "legacy"})
_SOURCE_SECRET_KEYS = frozenset({
    "connection",
    "connectionstring",
    "connection_string",
    "server",
    "password",
    "user",
    "uid",
    "pwd",
    "credentials",
})


def _stripped_text(value: Any) -> str | None:
    """`value` stripped of surrounding whitespace, or None if it is not a non-blank string."""
    if isinstance(value, str):
        text = value.strip()
        if text:
            return text
    return None


def _exporter_name(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    key = value.strip().lower()
    if key in _SOURCE_EXPORTERS:
        return key
    return None


def _source_from_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """Public source.json fields. A SQL export keeps kind only, never a connection."""
    source = meta.get("source") if isinstance(meta.get("source"), dict) else {}
    kind = source.get("kind")
    payload: dict[str, Any] = {
        "kind": kind,
        "filter": meta.get("filter") or source.get("filter"),
        "includeOffEdge": bool(meta.get("includeOffEdge")),
        "ingestedAt": meta.get("ingestedAt"),
    }
    exporter = _exporter_name(meta.get("exporter") or source.get("exporter"))
    if exporter:
        payload["exporter"] = exporter
    if kind == "sql":
        return payload
    url = _stripped_text(source.get("url"))
    if url:
        payload["odata"] = url
    dump_path = source.get("path")
    if dump_path:
        payload["path"] = str(dump_path)
    return payload


def _write_source_document(output_path: str | os.PathLike[str], payload: dict[str, Any]) -> None:
    """Write source.json after dropping connection secrets."""
    cleaned = {
        key: value
        for key, value in payload.items()
        if str(key).lower() not in _SOURCE_SECRET_KEYS
    }
    export_source_path(output_path).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(export_source_path(output_path), json.dumps(cleaned, indent=2))


def write_export_source(
    output_path: str | os.PathLike[str],
    meta: dict[str, Any],
) -> None:
    """Write `{Output}/source.json` from an ingest meta document.

    ``odata`` stores the service root. ``geometries`` stores the dump path and
    does not invent a URL. ``sql`` stores ``kind`` only: no connection string,
    server, or credentials. An OData URL already saved on a SQL export is kept.
    """
    payload = _source_from_meta(meta)
    existing = read_json_object(export_source_path(output_path)) or {}
    if "exporter" not in payload:
        prior_exporter = _exporter_name(existing.get("exporter"))
        if prior_exporter:
            payload["exporter"] = prior_exporter
    if payload.get("kind") == "sql" and "odata" not in payload:
        prior_url = _stripped_text(existing.get("odata"))
        if prior_url:
            payload["odata"] = prior_url
    _write_source_document(output_path, payload)


def record_export_exporter(output_path: str | os.PathLike[str], exporter: str) -> None:
    """Remember the -Exporter value this volume actually used."""
    key = _exporter_name(exporter)
    if key is None:
        raise ValueError("exporter must be tiled or legacy")
    current = load_export_source(output_path)
    current["exporter"] = key
    _write_source_document(output_path, current)


def load_export_source(output_path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load `source.json`, or reconstruct it from the work folder's `cache.meta.json`."""
    payload = read_json_object(export_source_path(output_path))
    if payload:
        return payload
    meta = load_cache_meta(output_path)
    if not meta:
        return {}
    return {key: value for key, value in _source_from_meta(meta).items() if value is not None}


def odata_url_from_output(output_path: str | os.PathLike[str]) -> str | None:
    """OData service root recorded for this export, or None."""
    return _stripped_text(load_export_source(output_path).get("odata"))


def odata_filter_from_output(output_path: str | os.PathLike[str]) -> str | None:
    """``$filter`` the export's locations were ingested with, or None."""
    return _stripped_text(load_export_source(output_path).get("filter"))


def odata_url_for_export(
    output_path: str | os.PathLike[str],
    image_meta: dict[str, Any] | None = None,
) -> str | None:
    """Prefer the volume `source.json` URL, else one already on a crop JSON."""
    url = odata_url_from_output(output_path)
    if url:
        return url
    if image_meta is None:
        return None
    return _stripped_text(image_meta.get("odata"))


def ensure_export_source(output_path: str | os.PathLike[str]) -> None:
    """Create `source.json` from cache.meta when the durable file is missing."""
    if export_source_path(output_path).is_file():
        return
    meta = load_cache_meta(output_path)
    if meta:
        write_export_source(output_path, meta)


def ingest_to_section_files(
    *,
    output_path: str | os.PathLike[str],
    odata: str | None,
    geometries: str | os.PathLike[str] | None,
    odata_filter: str | None = None,
    structure_type_ids: list[int] | None = None,
    sections: list[int] | None = None,
    include_off_edge: bool = False,
    http_get: HttpGet | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Write per-section JSONL from exactly one of OData or a Geometries dump."""
    if bool(odata) == bool(geometries):
        raise NornirUserException(
            "ExportTrainingData requires exactly one of -OData or -Geometries"
        )
    try:
        filter_text = resolve_odata_filter(odata_filter, structure_type_ids)
    except ValueError as exc:
        raise NornirUserException(str(exc)) from exc
    prior_odata = odata_url_from_output(output_path)
    circle_records: Iterable[LocationRecord] = ()
    if odata:
        circle_filter = circle_odata_filter(odata_filter, structure_type_ids)
        if circle_filter is None:
            _logger.warning(
                "ExportTrainingData: -ODataFilter has no closed-polygon TypeCode clause; "
                "circle_annotations.json will have no annotated circles"
            )
        else:
            circle_records = iter_odata_circles(
                odata,
                filter_text=circle_filter,
                include_off_edge=include_off_edge,
                sections=sections,
                http_get=http_get,
            )
        records: Iterable[LocationRecord] = iter_odata_locations(
            odata,
            filter_text=filter_text,
            include_off_edge=include_off_edge,
            sections=sections,
            http_get=http_get,
            output_path=output_path,
            force=force,
        )
        source = {"kind": "odata", "url": odata, "filter": filter_text}
    else:
        dump_entities = list(_parse_odata_dump(Path(geometries).read_text(encoding="utf-8")))  # type: ignore[arg-type]
        records = iter_geometries_dump(
            Path(geometries),  # type: ignore[arg-type]
            include_off_edge=include_off_edge,
            sections=sections,
            entities=dump_entities,
        )
        circle_records = iter_geometries_dump_circles(
            dump_entities,
            include_off_edge=include_off_edge,
            sections=sections,
        )
        source = {"kind": "geometries", "path": str(geometries), "filter": filter_text}
        if prior_odata:
            source["url"] = prior_odata

    written = write_section_jsonl(
        output_path,
        records,
        prune_missing=sections is None,
    )
    written_circles = write_circle_jsonl(
        output_path,
        circle_records,
        sections=sections,
    )
    meta = {
        "schemaVersion": SCHEMA_VERSION,
        "source": source,
        "filter": filter_text,
        "includeOffEdge": include_off_edge,
        "ingestedAt": datetime.now(timezone.utc).isoformat(),
        "sections": sorted(written.keys()),
        "counts": {str(z): len(rows) for z, rows in written.items()},
        "circleCounts": {str(z): len(rows) for z, rows in written_circles.items()},
    }
    atomic_write_text(cache_meta_path(output_path), json.dumps(meta, indent=2))
    write_export_source(output_path, meta)
    return meta


def _jsonl_text(group: list[LocationRecord]) -> str:
    """Return ``group`` as compact JSON, one record per line, for an atomic spill write."""
    return "".join(json.dumps(item.to_json(), separators=(",", ":")) + "\n" for item in group)


def write_section_jsonl(
    output_path: str | os.PathLike[str],
    records: Iterable[LocationRecord],
    *,
    prune_missing: bool = True,
) -> dict[int, list[LocationRecord]]:
    """Flush records grouped by Z into section JSONL files. Returns the groups."""
    by_z: dict[int, list[LocationRecord]] = {}
    for record in records:
        by_z.setdefault(record.z, []).append(record)
    work = work_dir(output_path)
    existing = {path for path in work.glob("section_*.jsonl")}
    kept: set[Path] = set()
    for z, group in by_z.items():
        group.sort(key=lambda item: item.id)
        path = section_jsonl_path(output_path, z)
        atomic_write_text(path, _jsonl_text(group))
        kept.add(path)
    if prune_missing:
        for stale in existing - kept:
            stale.unlink(missing_ok=True)
    return by_z


def write_circle_jsonl(
    output_path: str | os.PathLike[str],
    records: Iterable[LocationRecord],
    *,
    sections: list[int] | None = None,
) -> dict[int, list[LocationRecord]]:
    """Flush circle records grouped by Z into ``circles_{z}.jsonl`` in the work folder.

    With *sections* None every circle spill not rewritten is removed. With
    *sections* only those Z are replaced, so a partial ingest leaves other
    sections' circles alone but still clears a listed section that lost all of
    its circles. Returns the groups written.
    """
    by_z: dict[int, list[LocationRecord]] = {}
    for record in records:
        by_z.setdefault(record.z, []).append(record)
    work = work_dir(output_path)
    existing = {path: _circle_spill_z(path) for path in work.glob("circles_*.jsonl")}
    for z, group in by_z.items():
        group.sort(key=lambda item: item.id)
        atomic_write_text(circles_jsonl_path(output_path, z), _jsonl_text(group))
    replaced = set(sections) if sections else None
    for path, z in existing.items():
        if z in by_z:
            continue
        if replaced is None or z in replaced:
            path.unlink(missing_ok=True)
    return by_z


def _circle_spill_z(path: Path) -> int | None:
    token = path.stem[len("circles_"):]
    return int(token) if token.isdigit() else None


def load_circle_records(output_path: str | os.PathLike[str], z: int) -> list[LocationRecord]:
    """Read the circle spill for one section. Missing file means no circles."""
    path = circles_jsonl_path(output_path, z)
    if not path.is_file():
        return []
    records: list[LocationRecord] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(LocationRecord.from_json(json.loads(line)))
    return records


def load_section_records(output_path: str | os.PathLike[str], z: int) -> list[LocationRecord]:
    """Read the ingest spill for one section."""
    path = section_jsonl_path(output_path, z)
    if not path.is_file():
        return []
    records: list[LocationRecord] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(LocationRecord.from_json(json.loads(line)))
    return records


def iter_geometries_dump(
    path: Path,
    *,
    include_off_edge: bool,
    sections: list[int] | None,
    entities: list[dict[str, Any]] | None = None,
) -> Iterator[LocationRecord]:
    """Yield closed-polygon LocationRecords from an OData dump (JSONL or {value:[]}).

    *entities* lets the caller parse the dump once and share it with
    :func:`iter_geometries_dump_circles`.
    """
    if entities is None:
        entities = list(_parse_odata_dump(path.read_text(encoding="utf-8")))
    section_set = set(sections) if sections else None
    reporter = IterateProgressReporter(
        INGEST_TRACK_ID, len(entities), label=INGEST_LABEL, depth=0
    )
    reporter.start()
    try:
        for index, entity in enumerate(entities, start=1):
            record = location_from_odata_entity(
                entity, include_off_edge=include_off_edge
            )
            if record is not None and (
                section_set is None or record.z in section_set
            ):
                yield record
            reporter.update(index)
    finally:
        reporter.complete()


def iter_geometries_dump_circles(
    entities: Iterable[dict[str, Any]],
    *,
    include_off_edge: bool,
    sections: list[int] | None,
) -> Iterator[LocationRecord]:
    """Yield circle (TypeCode 1) records from already-parsed dump entities.

    A dump that was saved without circles simply yields nothing.
    """
    section_set = set(sections) if sections else None
    for entity in entities:
        record = circle_from_odata_entity(entity, include_off_edge=include_off_edge)
        if record is not None and (section_set is None or record.z in section_set):
            yield record


def _parse_odata_dump(text: str) -> Iterator[dict[str, Any]]:
    """Yield entities from concatenated JSON documents, or from JSONL if that fails."""
    stripped = text.strip()
    if not stripped:
        return
    if stripped[0] == "{":
        try:
            decoder = json.JSONDecoder()
            offset = 0
            while offset < len(stripped):
                while offset < len(stripped) and stripped[offset].isspace():
                    offset += 1
                if offset >= len(stripped):
                    break
                doc, offset = decoder.raw_decode(stripped, offset)
                yield from _entities_from_odata_document(doc)
            return
        except json.JSONDecodeError:
            pass
    for line in stripped.splitlines():
        line = line.strip()
        if not line:
            continue
        yield json.loads(line)


def _entities_from_odata_document(doc: Any) -> list[dict[str, Any]]:
    """Entities from an OData ``value`` array, a bare list, or one object with ``ID``."""
    if isinstance(doc, list):
        return [item for item in doc if isinstance(item, dict)]
    if isinstance(doc, dict) and "value" in doc:
        value = doc["value"]
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    if isinstance(doc, dict) and "ID" in doc:
        return [doc]
    return []


def iter_odata_locations(
    base_url: str,
    *,
    filter_text: str,
    include_off_edge: bool,
    sections: list[int] | None,
    http_get: HttpGet | None = None,
    output_path: str | os.PathLike[str] | None = None,
    force: bool = False,
) -> Iterator[LocationRecord]:
    """Two-phase OData ingest: IDs first, MosaicShape only for dirty Z."""
    getter = http_get or http_get_json
    section_set = set(sections) if sections else None
    pass_a = _fetch_odata_entities(
        _odata_locations_url(
            base_url,
            filter_text=filter_text,
            select="ID,Z,LastModified,ParentID,OffEdge",
            expand=None,
        ),
        getter,
    )
    by_z: dict[int, list[dict[str, Any]]] = {}
    for entity in pass_a:
        z = int(entity["Z"])
        if section_set is not None and z not in section_set:
            continue
        by_z.setdefault(z, []).append(entity)
    if not by_z:
        return

    dirty: list[int] = []
    for z, entities in by_z.items():
        if force or output_path is None or _section_needs_geometry(
            output_path, z, entities, include_off_edge=include_off_edge
        ):
            dirty.append(z)
        else:
            yield from load_section_records(output_path, z)

    dirty_total = sum(len(by_z[z]) for z in dirty)
    reporter = IterateProgressReporter(
        INGEST_TRACK_ID, dirty_total, label=INGEST_LABEL, depth=0
    )
    reporter.start()
    seen = 0
    # The previous spill of the section being read, to carry mask_last_modified over edits
    # that change only tags. Pages arrive ordered by Z, so one section is held at a time.
    prior_z: int | None = None
    prior: dict[int, LocationRecord] = {}
    try:
        for chunk in _chunk_z_for_odata_filter(dirty, filter_text):
            pass_b_filter = _combined_z_filter(filter_text, chunk)
            for entity in _iter_odata_pages(
                _odata_locations_url(
                    base_url,
                    filter_text=pass_b_filter,
                    select="ID,ParentID,TypeCode,Z,OffEdge,MosaicShape,LastModified,Radius,Tags",
                    expand="Parent($select=ID,TypeID,Label;$expand=Type($select=ID,Name,ParentID))",
                ),
                getter,
            ):
                seen += 1
                reporter.update(seen)
                record = location_from_odata_entity(
                    entity, include_off_edge=include_off_edge
                )
                if record is None:
                    continue
                if section_set is not None and record.z not in section_set:
                    continue
                if record.questionable is None:
                    # Tags was selected; a server that omits a null property means no tags.
                    record = replace(record, questionable=False)
                if not force and output_path is not None:
                    if record.z != prior_z:
                        prior_z = record.z
                        prior = {old.id: old for old in load_section_records(output_path, record.z)}
                    record = carry_mask_last_modified(record, prior.get(record.id))
                yield record
    finally:
        reporter.complete()


def iter_odata_circles(
    base_url: str,
    *,
    filter_text: str,
    include_off_edge: bool,
    sections: list[int] | None,
    http_get: HttpGet | None = None,
) -> Iterator[LocationRecord]:
    """Second OData query: circle locations, kept apart from the mask records.

    Circles are re-fetched on every OData ingest because they are small and have
    no mask products to protect with a LastModified pass. A *sections* subset
    narrows the server query with the same Z-range chunking as the polygon pass.
    """
    getter = http_get or http_get_json
    select = "ID,ParentID,TypeCode,Z,OffEdge,MosaicShape,LastModified,Radius,Username"
    expand = "Parent($select=ID,TypeID,Label;$expand=Type($select=ID,Name,ParentID))"
    section_set = set(sections) if sections else None
    if section_set is None:
        filters = [filter_text]
    else:
        filters = [
            _combined_z_filter(filter_text, chunk)
            for chunk in _chunk_z_for_odata_filter(section_set, filter_text)
        ]
    for page_filter in filters:
        for entity in _iter_odata_pages(
            _odata_locations_url(base_url, filter_text=page_filter, select=select, expand=expand),
            getter,
        ):
            record = circle_from_odata_entity(entity, include_off_edge=include_off_edge)
            if record is None:
                continue
            if section_set is not None and record.z not in section_set:
                continue
            yield record


def carry_mask_last_modified(record: LocationRecord, old: LocationRecord | None) -> LocationRecord:
    """*record* with the previous spill's mask time when only its tags (or nothing) changed.

    A Questionable tag edit bumps ``LastModified`` but leaves the outline alone. Keeping the
    old mask time lets freshness and ``-Update`` skip the crop and its masks, while the record's
    own ``last_modified`` stays the server's, so pass A does not refetch the section next run.
    """
    if old is None or not record.same_mask_inputs(old):
        return record
    mask_time = old.mask_modified
    return replace(record, mask_last_modified=None if mask_time == record.last_modified else mask_time)


def _section_needs_geometry(
    output_path: str | os.PathLike[str],
    z: int,
    pass_a: list[dict[str, Any]],
    *,
    include_off_edge: bool,
) -> bool:
    """True when pass B must download MosaicShape for *z*."""
    incoming = [
        entity
        for entity in pass_a
        if include_off_edge or not bool(entity.get("OffEdge", False))
    ]
    existing = load_section_records(output_path, z)
    if not incoming and not existing:
        return False
    if not existing:
        return True
    if any(record.type_code is None for record in existing):
        return True
    if any(record.questionable is None for record in existing):
        # Spilled before Tags were selected: read the section once more for its tags.
        return True
    existing_ids = {record.id for record in existing}
    incoming_ids = {int(entity["ID"]) for entity in incoming}
    if existing_ids != incoming_ids:
        return True
    existing_lm = {record.id: record.last_modified for record in existing}
    for entity in incoming:
        loc_id = int(entity["ID"])
        incoming_lm = parse_datetime(entity.get("LastModified"))
        if existing_lm[loc_id] != incoming_lm:
            return True
    return False


def _consecutive_ranges(values: Iterable[int]) -> list[tuple[int, int]]:
    """Collapse sorted unique integers into inclusive (start, end) runs."""
    ordered = sorted(set(values))
    if not ordered:
        return []
    ranges: list[tuple[int, int]] = []
    start = previous = ordered[0]
    for value in ordered[1:]:
        if value == previous + 1:
            previous = value
            continue
        ranges.append((start, previous))
        start = previous = value
    ranges.append((start, previous))
    return ranges


def _odata_z_filter(values: Iterable[int]) -> str:
    """OData predicate for Z membership using ge/le runs instead of eq/or chains."""
    predicates: list[str] = []
    for start, end in _consecutive_ranges(values):
        if start == end:
            predicates.append(f"Z eq {start}")
        else:
            predicates.append(f"(Z ge {start} and Z le {end})")
    return " or ".join(predicates)


def _combined_z_filter(base_filter: str, values: list[int]) -> str:
    """AND a Z-membership predicate onto the caller's ``$filter``."""
    z_filter = _odata_z_filter(values)
    if not z_filter:
        return base_filter
    return f"({base_filter}) and ({z_filter})"


def estimate_odata_filter_nodes(filter_text: str) -> int:
    """Conservative count of ASP.NET OData $filter AST nodes.

    Each identifier, literal, and operator is one node. Comparison operators
    add one more for the implicit Convert node ODataLib often inserts.
    """
    count = 0
    comparisons = 0
    for match in _ODATA_FILTER_TOKEN.finditer(filter_text):
        token = match.group(0)
        count += 1
        if token.lower() in _ODATA_COMPARISON:
            comparisons += 1
    return count + comparisons


def _chunk_z_for_odata_filter(values: Iterable[int], base_filter: str) -> Iterator[list[int]]:
    """Yield Z lists whose combined $filter stays under MaxNodeCount."""
    budget = ODATA_MAX_FILTER_NODES - ODATA_FILTER_NODE_MARGIN
    chunk: list[int] = []
    for start, end in _consecutive_ranges(values):
        addition = list(range(start, end + 1))
        trial = chunk + addition
        if chunk and estimate_odata_filter_nodes(_combined_z_filter(base_filter, trial)) > budget:
            yield chunk
            chunk = addition
        else:
            chunk = trial
        nodes = estimate_odata_filter_nodes(_combined_z_filter(base_filter, chunk))
        if nodes > budget:
            raise NornirUserException(
                "OData $filter exceeds the server MaxNodeCount of "
                f"{ODATA_MAX_FILTER_NODES}; shorten -ODataFilter."
            )
    if chunk:
        yield chunk


def _odata_locations_url(
    base_url: str,
    *,
    filter_text: str,
    select: str,
    expand: str | None,
) -> str:
    """Locations query with paging, count, and a stable ``Z,ID`` order."""
    root = base_url.rstrip("/")
    query = (
        f"$filter={quote(filter_text, safe='()/')}"
        f"&$orderby=Z,ID"
        f"&$select={quote(select, safe=',')}"
        f"&$count=true"
        f"&$top={ODATA_PAGE_SIZE}"
    )
    if expand:
        query += f"&$expand={quote(expand, safe='();$,')}"
    url = f"{root}/Locations?{query}"
    return url


def _odata_next_link(document: Any) -> Any:
    """The raw ``@odata.nextLink`` of *document*, or None when absent or *document* is not a dict."""
    return document.get("@odata.nextLink") if isinstance(document, dict) else None


def _odata_count(document: Any) -> int | None:
    """Return ``@odata.count`` when it is a positive integer; None when *document* is not a dict."""
    if not isinstance(document, dict):
        return None
    raw = document.get("@odata.count")
    if raw is None:
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _iter_odata_documents(url: str, getter: HttpGet) -> Iterator[dict[str, Any]]:
    """Follow ``@odata.nextLink``; without one, continue with ``$skip`` while the result is incomplete.

    The Viking OData service caps a page (16384 rows) and sends no ``@odata.nextLink``, so a
    page that is as large as ``$top`` or short of ``@odata.count`` means more rows remain.
    """
    next_url: str | None = url
    top = _query_top(url)
    fetched = 0
    while next_url:
        document = getter(next_url)
        yield document
        page_size = len(_entities_from_odata_document(document))
        fetched += page_size
        link = _odata_next_link(document)
        if link:
            next_url = _absolute_next_link(next_url, str(link))
            continue
        total = _odata_count(document)
        full_page = top is not None and page_size >= top
        if page_size == 0 or not (full_page or (total is not None and fetched < total)):
            break
        next_url = _with_skip(url, fetched)


def _query_top(url: str) -> int | None:
    """The ``$top`` of *url*, or None."""
    values = parse_qs(urlparse(url).query).get("$top")
    try:
        return int(values[0]) if values else None
    except ValueError:
        return None


def _with_skip(url: str, skip: int) -> str:
    """*url* with its ``$skip`` set to *skip*."""
    parts = urlparse(url)
    pairs = [pair for pair in parts.query.split("&") if pair and not pair.startswith("$skip=")]
    pairs.append(f"$skip={skip}")
    return parts._replace(query="&".join(pairs)).geturl()


def _fetch_odata_entities(url: str, getter: HttpGet) -> list[dict[str, Any]]:
    """Download every OData page and publish ingest progress when a total is known."""
    collected: list[dict[str, Any]] = []
    reporter: IterateProgressReporter | None = None
    try:
        for document in _iter_odata_documents(url, getter):
            page = _entities_from_odata_document(document)
            if reporter is None:
                total = _odata_count(document)
                has_next = bool(_odata_next_link(document))
                if total is None and not has_next:
                    total = len(page)
                if total:
                    created = IterateProgressReporter(
                        INGEST_TRACK_ID, total, label=INGEST_LABEL, depth=0
                    )
                    created.start()
                    reporter = created
            collected.extend(page)
            if reporter is not None:
                reporter.update(len(collected))
        if reporter is None and collected:
            created = IterateProgressReporter(
                INGEST_TRACK_ID, len(collected), label=INGEST_LABEL, depth=0
            )
            created.start()
            created.update(len(collected))
            reporter = created
    finally:
        if reporter is not None:
            reporter.complete()
    return collected


def _iter_odata_pages(url: str, getter: HttpGet) -> Iterator[dict[str, Any]]:
    """Yield entities from every page of an OData query."""
    for document in _iter_odata_documents(url, getter):
        yield from _entities_from_odata_document(document)


def _absolute_next_link(current: str, link: str) -> str:
    """Use an absolute nextLink as-is; resolve a relative one against the current page."""
    if urlparse(link).scheme:
        return link
    return urljoin(current, link)


def http_get_json(url: str) -> dict[str, Any]:
    """GET JSON from *url* with an OData Accept header.

    Raises NornirUserException on HTTP, connection, or timeout failures. A read stall raises
    TimeoutError directly (urlopen wraps only connect failures in URLError), so it is caught too.
    """
    request = Request(url, headers={"Accept": "application/json"})
    try:
        with urlopen(request, timeout=ODATA_TIMEOUT_SECONDS) as response:
            payload = response.read().decode("utf-8")
    except (HTTPError, URLError, TimeoutError, ValueError) as exc:
        if isinstance(exc, ValueError) and not isinstance(exc, (HTTPError, URLError)):
            raise
        detail = str(exc)
        if isinstance(exc, HTTPError):
            try:
                body = exc.read().decode("utf-8", errors="replace").strip()
            except Exception:
                body = ""
            if body:
                detail = f"{exc}\n{body[:2000]}"
        raise NornirUserException(f"OData request failed: {url}\n{detail}") from exc
    return json.loads(payload)
