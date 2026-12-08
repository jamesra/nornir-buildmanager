"""Shared Location records for SegmentationTraining ingest and crop."""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timezone
from enum import IntEnum
from typing import Any
from xml.etree import ElementTree

_logger = logging.getLogger(__name__)

SCHEMA_VERSION = 3

DEFAULT_ODATA_FILTER = (
    "(TypeCode eq 4 or TypeCode eq 6) and "
    "(Parent/TypeID eq 1 or Parent/Type/ParentID eq 1)"
)

CLOSED_POLYGON_TYPE_FILTER = "(TypeCode eq 4 or TypeCode eq 6)"

CIRCLE_TYPE_FILTER = "(TypeCode eq 1)"

DEFAULT_CIRCLE_ODATA_FILTER = DEFAULT_ODATA_FILTER.replace(CLOSED_POLYGON_TYPE_FILTER, CIRCLE_TYPE_FILTER)


class LocationType(IntEnum):
    """Viking ``Locations.TypeCode``. WKT is control points; only 6 is curve-fit."""

    POINT = 0
    CIRCLE = 1
    ELLIPSE = 2
    POLYLINE = 3
    POLYGON = 4
    OPENCURVE = 5
    CURVEPOLYGON = 6
    CLOSEDCURVE = 7


# Circles (1) never produce masks. They are ingested on a separate path and feed
# only circle_annotations.json (see circles.py and ingest.iter_odata_circles).
SKIP_MASK_TYPE_CODES = frozenset({
    LocationType.POINT,
    LocationType.CIRCLE,
    LocationType.ELLIPSE,
    LocationType.POLYLINE,
})


@dataclass(frozen=True)
class LocationRecord:
    """One annotation used for crop/mask, independent of ingest source.

    *type_code* is Viking ``Locations.TypeCode``. Type 6 stores control-point
    POLYGON WKT; the crop path Catmull-Rom-fits those rings before rasterize.
    """

    id: int
    z: int
    wkt: str
    parent_id: int | None
    off_edge: bool
    last_modified: datetime
    type_id: int | None
    type_name: str | None
    structure_label: str | None
    type_code: int | None = None
    radius: float | None = None
    username: str | None = None
    """Viking ``Locations.Username``: the account that last saved the location. Only the circle
    query requests it, so circle quality can be reviewed per annotator; None elsewhere."""
    questionable: bool | None = None
    """True when ``Locations.Tags`` has a ``Questionable`` attribute (:func:`tags_mark_questionable`).
    None when the tags were never read: a spill written before Tags were selected, or a
    ``-Geometries`` dump without a ``Tags`` key. Written to the manifest as ``questionableIds``."""
    mask_last_modified: datetime | None = None
    """``LastModified`` of the last edit that changed what the mask is drawn from, when a later
    edit changed only something else (the Questionable tag). None means ``last_modified``.
    Crop freshness and remasking compare :attr:`mask_modified`, so a tag-only edit rewrites the
    manifest row but never a crop or a mask."""

    @property
    def mask_modified(self) -> datetime:
        """``LastModified`` of the last edit that changed this location's mask inputs."""
        return self.mask_last_modified or self.last_modified

    def same_mask_inputs(self, other: LocationRecord) -> bool:
        """True when *other* draws the same mask and annotation: every field but tags, user and times."""
        return (
            self.id == other.id
            and self.z == other.z
            and self.wkt == other.wkt
            and self.parent_id == other.parent_id
            and self.off_edge == other.off_edge
            and self.type_id == other.type_id
            and self.type_name == other.type_name
            and self.structure_label == other.structure_label
            and self.type_code == other.type_code
            and self.radius == other.radius
        )

    def to_json(self) -> dict[str, Any]:
        """Serialize for section JSONL. Keep this shape stable for a later SQL ingest."""
        payload = asdict(self)
        payload.pop("last_modified")
        payload["lastModified"] = self.last_modified.astimezone(timezone.utc).isoformat()
        payload["parentId"] = payload.pop("parent_id")
        payload["offEdge"] = payload.pop("off_edge")
        payload["typeId"] = payload.pop("type_id")
        payload["typeName"] = payload.pop("type_name")
        payload["structureLabel"] = payload.pop("structure_label")
        payload["typeCode"] = payload.pop("type_code")
        payload["radius"] = payload.pop("radius")
        if payload.get("username") is None:
            payload.pop("username")
        if payload.get("questionable") is None:
            payload.pop("questionable")
        payload.pop("mask_last_modified")
        if self.mask_last_modified is not None:
            payload["maskLastModified"] = self.mask_last_modified.astimezone(UTC).isoformat()
        return payload

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> LocationRecord:
        """Load a cache JSONL row written by :meth:`to_json`."""
        return cls(
            id=int(payload["id"]),
            z=int(payload["z"]),
            wkt=str(payload["wkt"]),
            parent_id=_optional_int(payload.get("parentId", payload.get("parent_id"))),
            off_edge=bool(payload.get("offEdge", payload.get("off_edge", False))),
            last_modified=parse_datetime(payload.get("lastModified") or payload.get("last_modified")),
            type_id=_optional_int(payload.get("typeId", payload.get("type_id"))),
            type_name=_optional_str(payload.get("typeName", payload.get("type_name"))),
            structure_label=_optional_str(payload.get("structureLabel", payload.get("structure_label"))),
            type_code=_optional_int(payload.get("typeCode", payload.get("type_code"))),
            radius=_optional_float(payload.get("radius")),
            username=_optional_str(payload.get("username")),
            questionable=None if payload.get("questionable") is None else bool(payload["questionable"]),
            mask_last_modified=(
                parse_datetime(payload["maskLastModified"]) if payload.get("maskLastModified") else None
            ),
        )

    def category_name(self) -> str:
        """COCO category: structure Label, else type name, else unlabeled."""
        if self.structure_label:
            return self.structure_label
        if self.type_name:
            return self.type_name
        return "unlabeled"


QUESTIONABLE_ATTRIB = "Questionable"

_QUESTIONABLE_TEXT = re.compile(r"<\s*Attrib\b[^>]*\bName\s*=\s*[\"']\s*Questionable\s*[\"']", re.IGNORECASE)


def tags_mark_questionable(tags: Any) -> bool:
    """True when a Viking ``Locations.Tags`` XML string has an ``<Attrib Name="Questionable">``.

    The value does not matter: old tags hold a username, new ones ``Link`` or ``Outline``
    (why it is questionable). None or blank is not questionable. Malformed XML logs a warning
    and falls back to a text search for the same attribute, so a damaged tag that still names
    Questionable keeps the location out of training rather than in it.
    """
    if tags is None:
        return False
    text = str(tags).strip()
    if not text:
        return False
    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError as error:
        found = bool(_QUESTIONABLE_TEXT.search(text))
        _logger.warning(
            "Location Tags are not valid XML (%s); questionable=%s from a text search: %.200s",
            error,
            found,
            text,
        )
        return found
    return any(
        (attrib.get("Name") or "").strip().lower() == QUESTIONABLE_ATTRIB.lower()
        for attrib in root.iter()
        if attrib.tag == "Attrib"
    )


def _optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def odata_filter_for_structure_type_ids(ids: list[int]) -> str:
    """Closed polygons whose parent TypeID is one of *ids*. No subtype expansion."""
    if not ids:
        raise ValueError("StructureTypeId requires at least one id")
    clauses: list[str] = []
    for raw in ids:
        type_id = int(raw)
        if type_id <= 0:
            raise ValueError(f"StructureTypeId must be positive, got {type_id}")
        clauses.append(f"Parent/TypeID eq {type_id}")
    return f"{CLOSED_POLYGON_TYPE_FILTER} and ({' or '.join(clauses)})"


def resolve_odata_filter(
    odata_filter: str | None,
    structure_type_ids: list[int] | None,
) -> str:
    """Prefer an explicit $filter, else exact StructureTypeId, else the Cell default."""
    if odata_filter:
        return odata_filter
    if structure_type_ids:
        return odata_filter_for_structure_type_ids(structure_type_ids)
    return DEFAULT_ODATA_FILTER


def circle_odata_filter(
    odata_filter: str | None,
    structure_type_ids: list[int] | None,
) -> str | None:
    """``$filter`` for circle annotations that mirrors the polygon filter's parent clause.

    The polygon filter is resolved first (explicit filter, else exact
    StructureTypeId, else the Cell default) and its closed-polygon TypeCode
    clause is swapped for ``TypeCode eq 1``. A custom ``-ODataFilter`` that does
    not contain the standard clause cannot be rewritten safely, so it yields
    None and the caller skips circle ingest.
    """
    polygon_filter = resolve_odata_filter(odata_filter, structure_type_ids)
    if CLOSED_POLYGON_TYPE_FILTER not in polygon_filter:
        return None
    return polygon_filter.replace(CLOSED_POLYGON_TYPE_FILTER, CIRCLE_TYPE_FILTER)


def parse_datetime(value: Any) -> datetime:
    """Parse OData or ISO timestamps to aware UTC."""
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    if value is None:
        return datetime.min.replace(tzinfo=timezone.utc)
    text = str(value).strip()
    if text.startswith("/Date(") and text.endswith(")/"):
        millis = int(text[6:-2].split("+")[0].split("-")[0])
        return datetime.fromtimestamp(millis / 1000.0, tz=timezone.utc)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)
