"""The object table: CSV and JSON written and read with line numbers
(Phase 8 M7, verification criteria), Qt-free."""

import json
import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

from tededit import kernel, object_table
from tededit.object_table import COLUMNS, TableRefused
from editing_helpers import object_map

HEADER = ",".join(COLUMNS)


def _doc():
    doc = object_map()
    doc.set_object_fields((12,), "marker_hint", "Guard\nthe gate")
    return doc


def _names(obj):
    return {11: "PROP_A", 12: "PROP_A", 13: "PROP_A"}.get(obj.objectid, "PROP_B")


def _type_name(doc):
    crc = kernel.import_kernel_module("crc").eaw_crc32
    names = {crc("PROP_A"): "PROP_A", crc("PROP_B"): "PROP_B"}
    return lambda obj: names.get(obj.type_crc, f"0x{obj.type_crc:08X}")


def _write(tmp_path, name, text, encoding="utf-8"):
    path = tmp_path / name
    path.write_bytes(text.encode(encoding))
    return path


def _bits(value):
    return np.float32(value).tobytes()


@pytest.mark.parametrize("fmt", ["csv", "json"])
def test_round_trip_is_exact(tmp_path, fmt):
    doc = _doc()
    ids = [o.objectid for o in doc.objects]
    records = object_table.records(doc, ids, _type_name(doc))
    text = object_table.to_csv(records) if fmt == "csv" else object_table.to_json(records, doc.kind)
    path = _write(tmp_path, f"t.{fmt}", text)
    rows, problems = object_table.read_table(path, doc.kind)
    assert problems == () and len(rows) == len(ids)
    for row, oid in zip(rows, ids):
        obj = doc.object(oid)
        carried = doc.carried_values(oid)
        assert [_bits(v) for v in (row.x, row.y, row.z)] == [_bits(v) for v in obj.position]
        assert [_bits(v) for v in (row.angle_x, row.angle_y, row.heading)] == [_bits(v) for v in obj.rotation]
        assert dict(row.raw) == dict(carried.raw) and row.raw
        assert row.marker_hint == carried.marker_hint and row.starting_object == carried.starting_object
        assert row.team_entry == obj.has_team_entry
        assert row.type == _type_name(doc)(obj)
    assert rows[1].marker_hint == "Guard\nthe gate"


def test_json_has_one_object_per_line(tmp_path):
    doc = _doc()
    text = object_table.to_json(object_table.records(doc, [11, 12], _type_name(doc)), "land")
    lines = text.splitlines()
    data = json.loads(text)
    assert data["format"] == 1 and data["kind"] == "land" and len(data["objects"]) == 2
    assert sum(1 for line in lines if line.lstrip().startswith('{"id"')) == 2
    assert not text.endswith("\r\n") and "\r" not in text


def test_csv_is_lf_utf8_without_bom():
    doc = _doc()
    text = object_table.to_csv(object_table.records(doc, [11], _type_name(doc)))
    assert text.startswith("id,type,") and "\r" not in text and not text.startswith("﻿")


def test_line_numbers_count_quoted_newlines(tmp_path):
    text = (HEADER + "\n"
            + ',PROP_A,1,2,0,,,,,,,,,,,"a hint\nover two lines",\n'
            + ",PROP_A,nan,2,0,,,,,,,,,,,,\n")
    rows, problems = object_table.read_table(_write(tmp_path, "t.csv", text), "land")
    assert len(rows) == 1 and rows[0].marker_hint == "a hint\nover two lines" and rows[0].line == 2
    assert [p.line for p in problems] == [4] and "x" in problems[0].text


@pytest.mark.parametrize("column, cell, reason", [
    ("x", "nan", "finite"), ("x", "inf", "finite"), ("x", "1e40", "binary32"), ("owner", str(2 ** 40), "32-bit"),
    ("type", "", "type"), ("x", "12,5", "number"), ("team_entry", "yes", "team"), ("heading", "-inf", "finite"),
    ("starting_object", "1.5", "starting"), ("health", "1e39", "binary32")])
def test_bad_values_by_line(tmp_path, column, cell, reason):
    good = {"type": "PROP_A", "x": "10", "y": "20", "z": "0"}
    bad = dict(good, **{column: cell})

    def row(values):
        import csv
        import io
        out = io.StringIO()
        csv.writer(out, lineterminator="\n").writerow([values.get(c, "") for c in COLUMNS])
        return out.getvalue()
    text = HEADER + "\n" + row(good) + row(bad) + row(good)
    rows, problems = object_table.read_table(_write(tmp_path, "t.csv", text), "land")
    assert [r.line for r in rows] == [2, 4]
    assert len(problems) == 1 and problems[0].line == 3 and reason in problems[0].text


def test_json_bad_items_by_number(tmp_path):
    data = {"format": 1, "kind": "land", "objects": [
        {"type": "PROP_A", "x": 1.0, "y": 2.0}, {"type": "PROP_A", "x": "1", "y": 2.0},
        {"type": "PROP_A", "x": float("nan"), "y": 2.0}, {"type": "PROP_A", "x": 1.0, "y": 2.0, "owner": 2 ** 40},
        [1, 2]]}
    rows, problems = object_table.read_table(_write(tmp_path, "t.json", json.dumps(data)), "land")
    assert [r.line for r in rows] == [1]
    assert [p.line for p in problems] == [2, 3, 4, 5]
    assert all(p.text.startswith(f"object {p.line}") for p in problems)


@pytest.mark.parametrize("name, data, reason", [
    ("t.csv", HEADER + ",colour\n", "colour"),
    ("t.csv", "type,y\nPROP_A,1\n", "x"),
    ("t.json", json.dumps({"format": 2, "kind": "land", "objects": []}), "newer"),
    ("t.json", json.dumps({"format": 1, "kind": "space", "objects": []}), "space"),
    ("t.json", json.dumps({"format": 1, "kind": "land", "objects": [{"type": "A", "x": 1, "y": 2, "colour": 1}]}),
     "colour"),
    ("t.json", "{not json", "JSON"),
    ("t.txt", "type,x,y\n", "csv"),
])
def test_file_level_refusals(tmp_path, name, data, reason):
    with pytest.raises(TableRefused) as caught:
        object_table.read_table(_write(tmp_path, name, data), "land")
    assert reason in str(caught.value)


def test_encoding_bom_and_row_limit(tmp_path):
    with pytest.raises(TableRefused, match="UTF-8"):
        object_table.read_table(_write(tmp_path, "t.csv", "type,x,y\nPROP_é,1,2\n", "cp1252"), "land")
    rows, problems = object_table.read_table(_write(tmp_path, "b.csv", "﻿type,x,y\nPROP_A,1,2\n"), "land")
    assert len(rows) == 1 and problems == ()
    many = "type,x,y\n" + "PROP_A,1,2\n" * (object_table.MAX_ROWS + 1)
    with pytest.raises(TableRefused, match="rows"):
        object_table.read_table(_write(tmp_path, "m.csv", many), "land")


def test_unreadable_carried_value_refuses_records(monkeypatch):
    doc = _doc()
    read = doc.marker_hint

    def hint(objectid):
        if objectid == 13:
            raise ValueError("damaged leaf")
        return read(objectid)
    monkeypatch.setattr(doc, "marker_hint", hint)
    with pytest.raises(kernel.WriteRefusal) as caught:
        object_table.records(doc, [11, 13], _type_name(doc))
    assert "13" in str(caught.value)


def test_a_csv_parse_error_refuses_the_file(tmp_path):
    import csv
    huge = "x" * (csv.field_size_limit() + 10)
    text = ("type,x,y,marker_hint\nPROP_A,1,2,\nPROP_A,1,2,\"" + huge + "\"\n"
            "PROP_A,3,4,\n")
    with pytest.raises(TableRefused, match="line 3"):
        object_table.read_table(_write(tmp_path, "t.csv", text), "land")


def test_records_split_at_the_snapshot(tmp_path):
    """The export reads the document on the GUI thread (snapshot) and names
    and formats in the worker (records_from, with a copied name table)."""
    doc = _doc()
    ids = [o.objectid for o in doc.objects]
    snap = object_table.snapshot(doc, ids)
    doc.delete_objects((11,))                       # later edits do not reach the snapshot
    assert object_table.records_from(snap, _type_name(doc)) == object_table.records(_doc(), ids, _type_name(doc))
    crc = kernel.import_kernel_module("crc").eaw_crc32
    names = object_table.name_function({crc("PROP_A"): "prop_a"})
    expected = ["PROP_A"] * 3 + [f"0x{crc('PROP_B'):08X}"] * 3
    assert [r["type"] for r in object_table.records_from(snap, names)] == expected


@pytest.mark.parametrize("text", [
    'type,x,y,marker_hint\nPROP_A,1,2,"an open quote\nPROP_A,3,4,\nPROP_A,5,6,\n',
    'type,x,y,marker_hint\nPROP_A,1,2,"closed" then text\nPROP_A,3,4,\n',
])
def test_a_malformed_csv_refuses_the_whole_file(tmp_path, text):
    """An unterminated quote would swallow the rows after it into one cell;
    any malformed quoting refuses the file instead of placing what is left."""
    with pytest.raises(TableRefused, match="line 2"):
        object_table.read_table(_write(tmp_path, "t.csv", text), "land")


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("field, index", [("position", 0), ("position", 2), ("rotation", 2)])
def test_a_non_finite_value_refuses_the_export(monkeypatch, field, index, value):
    """The import refuses nan and inf, so the export refuses to write them."""
    from dataclasses import replace
    doc = _doc()
    read = doc.object

    def broken(objectid):
        obj = read(objectid)
        if objectid != 13:
            return obj
        values = list(getattr(obj, field))
        values[index] = value
        return replace(obj, **{field: tuple(values)})
    monkeypatch.setattr(doc, "object", broken)
    with pytest.raises(kernel.WriteRefusal) as caught:
        object_table.snapshot(doc, [11, 13])
    assert "13" in str(caught.value) and "finite" in str(caught.value)


def test_finite_values_whose_sum_overflows_are_exported(monkeypatch):
    """The snapshot checks an object's sum first: finite values whose sum
    overflows to inf are checked one by one and written, not refused."""
    from dataclasses import replace
    doc = _doc()
    read = doc.object
    big = 1.5e308

    def large(objectid):
        obj = read(objectid)
        return replace(obj, position=(big, big, obj.position[2])) if objectid == 13 else obj
    monkeypatch.setattr(doc, "object", large)
    snap = object_table.snapshot(doc, [11, 13])
    assert snap[1][0].position[:2] == (big, big)
