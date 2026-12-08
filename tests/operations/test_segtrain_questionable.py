"""Questionable Viking tags: Tags parsing, the spill record, and manifest ``questionableIds``."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import pytest

from nornir_buildmanager.operations.segmentationtraining.ingest import (
    carry_mask_last_modified,
    ingest_to_section_files,
    load_section_records,
)
from nornir_buildmanager.operations.segmentationtraining.records import (
    LocationRecord,
    LocationType,
    tags_mark_questionable,
)
from nornir_buildmanager.operations.segmentationtraining.shapes import (
    write_location_shapes,
)
from nornir_buildmanager.operations.segmentationtraining.wkt import (
    location_from_odata_entity,
)

OLD_TAG = '<Structure><Attrib Name="Questionable" Value="jdoe"/></Structure>'
NEW_TAG = '<Structure><Attrib Name="Questionable" Value="Link" By="jdoe" /></Structure>'


@pytest.mark.parametrize(
    "tags",
    [
        OLD_TAG,
        NEW_TAG,
        '<Structure><Attrib Name="Questionable" Value="Outline" By="jdoe" Reviewed="no"/></Structure>',
        '<Structure><Attrib Name="Questionable" /></Structure>',
        '<Structure><Attrib Name="Questionable" Value=""/></Structure>',
        '<Structure><Attrib Name="Note" Value="x"/><Attrib Name="Questionable" Value="Link"/></Structure>',
        '<Attrib Name="Questionable" Value="Link" By="jdoe"/>',
    ],
)
def test_questionable_attrib_whatever_its_value_or_other_attributes(tags: str) -> None:
    assert tags_mark_questionable(tags) is True


@pytest.mark.parametrize(
    "tags",
    [
        None,
        "",
        "   ",
        "<Structure/>",
        '<Structure><Attrib Name="Note" Value="Questionable"/></Structure>',
        '<Structure><Attrib Name="Questionable2" Value="Link"/></Structure>',
        '<Structure><Other Name="Questionable"/></Structure>',
    ],
)
def test_no_questionable_attrib(tags: str | None) -> None:
    assert tags_mark_questionable(tags) is False


def test_malformed_xml_warns_and_falls_back_to_a_text_search(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        assert tags_mark_questionable('<Structure><Attrib Name="Questionable" Value="Link">') is True
        assert tags_mark_questionable('<Structure><Attrib Name="Note" Value="x">') is False
    assert sum("not valid XML" in message for message in caplog.messages) == 2


def _entity(loc_id: int, z: int, wkt: str, **extra: object) -> dict:
    entity = {
        "ID": loc_id,
        "Z": z,
        "ParentID": 77,
        "TypeCode": LocationType.POLYGON,
        "OffEdge": False,
        "LastModified": "2020-01-01T00:00:00Z",
        "MosaicShape": {"Geometry": {"WellKnownText": wkt}},
        "Parent": {"ID": 77, "TypeID": 1, "Label": "BC", "Type": {"ID": 1, "Name": "Cell", "ParentID": None}},
    }
    entity.update(extra)
    return entity


def _box(x0: float, y0: float, x1: float, y1: float) -> str:
    return f"POLYGON(({x0} {y0},{x1} {y0},{x1} {y1},{x0} {y1},{x0} {y0}))"


def test_entity_tags_map_to_the_record() -> None:
    def record(**extra: object) -> LocationRecord:
        result = location_from_odata_entity(_entity(1, 1, _box(0, 0, 4, 4), **extra), include_off_edge=False)
        assert result is not None
        return result

    assert record(Tags=NEW_TAG).questionable is True
    assert record(Tags=None).questionable is False
    assert record().questionable is None  # Tags not selected (old spill, dump without Tags)


def _record(**overrides: object) -> LocationRecord:
    fields: dict = {
        "id": 1, "z": 1, "wkt": _box(0, 0, 4, 4), "parent_id": 77, "off_edge": False,
        "last_modified": datetime(2022, 1, 1, tzinfo=UTC), "type_id": 1, "type_name": "Cell",
        "structure_label": "BC", "type_code": LocationType.POLYGON,
    }
    fields.update(overrides)
    return LocationRecord(**fields)


def test_spill_round_trip_keeps_the_flag_and_mask_time() -> None:
    mask_time = datetime(2020, 1, 1, tzinfo=UTC)
    record = _record(questionable=True, mask_last_modified=mask_time)
    payload = record.to_json()
    assert payload["questionable"] is True and payload["maskLastModified"].startswith("2020-01-01")
    assert LocationRecord.from_json(json.loads(json.dumps(payload))) == record
    plain = _record().to_json()
    assert "questionable" not in plain and "maskLastModified" not in plain and "mask_last_modified" not in plain
    assert LocationRecord.from_json(plain).questionable is None
    assert _record(questionable=False).to_json()["questionable"] is False


def test_mask_time_carries_over_a_tag_only_edit_but_not_an_outline_edit() -> None:
    old = _record(last_modified=datetime(2020, 1, 1, tzinfo=UTC), questionable=False)
    tagged = carry_mask_last_modified(_record(questionable=True), old)
    assert tagged.mask_modified == old.last_modified and tagged.last_modified.year == 2022
    # A second tag edit keeps the original mask time.
    again = carry_mask_last_modified(_record(last_modified=datetime(2023, 1, 1, tzinfo=UTC), questionable=False), tagged)
    assert again.mask_modified == old.last_modified
    moved = carry_mask_last_modified(_record(wkt=_box(0, 0, 5, 5), questionable=True), old)
    assert moved.mask_last_modified is None and moved.mask_modified.year == 2022
    relabelled = carry_mask_last_modified(_record(structure_label="AC"), old)
    assert relabelled.mask_last_modified is None
    assert carry_mask_last_modified(_record(), None).mask_last_modified is None


def _manifest(out: Path) -> list[dict]:
    return [json.loads(line) for line in (out / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]


def _ingest_dump(tmp_path: Path, out: Path, entities: list[dict]) -> None:
    dump = tmp_path / "dump.jsonl"
    dump.write_text("\n".join(json.dumps(item) for item in entities) + "\n", encoding="utf-8")
    ingest_to_section_files(output_path=out, odata=None, geometries=dump)


def test_manifest_lists_questionable_ids_only_where_there_are_some(tmp_path: Path) -> None:
    out = tmp_path / "AnnotationCrops"
    _ingest_dump(
        tmp_path,
        out,
        [
            _entity(11, 1, _box(0, 0, 4, 4), Tags=OLD_TAG),
            _entity(12, 1, _box(0, 0, 4, 4), Tags=None),
            _entity(13, 1, _box(0, 0, 4, 4), Tags=NEW_TAG),
            _entity(21, 2, _box(0, 0, 4, 4)),
        ],
    )
    rows = [
        {"z": 1, "imageKey": "V_1", "locationIds": [13, 12, 11]},
        {"z": 2, "imageKey": "V_2", "locationIds": [21]},
    ]
    (out / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    write_location_shapes(out)
    first, second = _manifest(out)
    assert first["questionableIds"] == [13, 11]  # in locationIds order
    assert "questionableIds" not in second

    # The tags are removed: the next run drops the key.
    _ingest_dump(
        tmp_path,
        out,
        [_entity(11, 1, _box(0, 0, 4, 4)), _entity(12, 1, _box(0, 0, 4, 4), Tags=None),
         _entity(13, 1, _box(0, 0, 4, 4), Tags="<Structure/>"), _entity(21, 2, _box(0, 0, 4, 4))],
    )
    assert {record.id: record.questionable for record in load_section_records(out, 1)} == {11: None, 12: False, 13: False}
    write_location_shapes(out)
    assert all("questionableIds" not in row for row in _manifest(out))
