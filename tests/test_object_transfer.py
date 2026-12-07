"""Object export and import through the transfer controller, headless
(Phase 8 M7, verification criteria)."""

import csv
import hashlib
import io
import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")

from tededit import kernel, object_table
from tededit.document import Carried, PrefabPlacement
from tededit.object_layers import AutoLayer, UserLayer
from tededit.object_table import COLUMNS
from tededit.templates import TemplateChoice
from editing_helpers import (app, auto_map, bumpy_map, fake_provider, flat_map, layered,  # noqa: F401
                             make_editable_map, object_map)
from transfer_helpers import Host, collect, digest, drain, make_hub, run, state

crc = kernel.import_kernel_module("crc").eaw_crc32
LABEL = "Import objects"


def _csv(tmp_path, rows, name="t.csv"):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(COLUMNS)
    for row in rows:
        writer.writerow([row.get(column, "") for column in COLUMNS])
    path = tmp_path / name
    path.write_bytes(out.getvalue().encode("utf-8"))
    return path


def _hub(doc, host=None):
    hub = make_hub(doc, host)
    hub.objects.provider = fake_provider(doc)
    return hub


def _import(hub, path, answer=None):
    hub.prompts.paths.append(str(path))
    if answer is not None:
        hub.prompts.answers.append(answer)
    return hub.transfer.import_objects()


def _records(doc):
    """Each object's record bytes (sha256) by id."""
    m = kernel._modules()
    tree = m.format.parse(doc.preview_bytes)
    pre = m.populate.preflight(tree)
    out = {}
    for obj in doc.objects:
        span = pre.object_list.body.children[m.objects.resolve_objectid(tree, obj.objectid)].src_span
        out[obj.objectid] = hashlib.sha256(doc.preview_bytes[span.offset:span.offset + span.length]).hexdigest()
    return out


def test_place_prefab_absolute_z_and_default_unchanged(bumpy_map):
    doc = bumpy_map
    provider = fake_provider(doc)
    carried = Carried((), None, None)
    choice = TemplateChoice("INDEX_ONLY", "index")
    z = float(np.float32(37.123))
    result = doc.place_prefab(provider, [PrefabPlacement(choice, 320.0, 320.0, z, (0.0, 0.0, 0.0), None, carried)],
                              absolute_z=True)
    assert doc.object(result.ids[0]).position[2] == z
    ground = doc.ground_offsets()
    result = doc.place_prefab(provider, [PrefabPlacement(choice, 320.0, 320.0, 5.0, (0.0, 0.0, 0.0), None, carried)])
    assert ground == {k: v for k, v in doc.ground_offsets().items() if k in ground}
    assert doc.ground_offsets()[result.ids[0]] == pytest.approx(5.0, abs=1e-3)
    result = doc.place_prefab(provider, [PrefabPlacement(choice, 320.0, 320.0, None, (0.0, 0.0, 0.0), None,
                                                         carried)], absolute_z=True)
    assert doc.ground_offsets()[result.ids[0]] == pytest.approx(0.0, abs=1e-3)


def test_import_is_one_entry_with_new_ids(tmp_path, app):
    doc = object_map()
    hub = _hub(doc)
    found = collect(hub)
    before_records, before = _records(doc), digest(doc)
    top = max(o.objectid for o in doc.objects)
    rows = [{"id": str(o.objectid), "type": "PROP_A" if o.objectid < 14 else "PROP_B", "x": "100", "y": "200",
             "z": "3.5", "owner": "1"} for o in doc.objects]
    ids = _import(hub, _csv(tmp_path, rows))
    assert len(ids) == len(rows) and min(ids) > top
    assert doc.history.labels == (LABEL,)
    after = _records(doc)
    assert {oid: after[oid] for oid in before_records} == before_records
    assert set(hub.objects.selected_ids()) == set(ids)
    assert "new ids" in found[-1][1]
    for oid in ids:
        assert doc.object(oid).position == pytest.approx((100.0, 200.0, 3.5))
    doc.undo()
    assert digest(doc) == before


def test_bad_rows_ask_place_or_cancel(tmp_path, app):
    doc = object_map()
    hub = _hub(doc)
    rows = [{"type": "PROP_A", "x": str(20 * n), "y": "40"} for n in range(5)]
    rows[1]["x"] = "nan"
    rows[3]["type"] = ""
    path = _csv(tmp_path, rows)
    before = state(doc)
    assert _import(hub, path, answer="Cancel") is None
    assert state(doc) == before
    assert _import(hub, path) is None            # the prompt's default is Cancel
    assert state(doc) == before
    kind, title, text = hub.prompts.asked[-1]
    assert (kind, title) == ("ask", LABEL) and "line 3" in text and "line 5" in text and "2 of 5" in text
    ids = _import(hub, path, answer="Place")
    assert len(ids) == 3 and doc.history.labels == (LABEL,)
    all_bad = _csv(tmp_path, [{"type": "", "x": "1", "y": "1"}], name="bad.csv")
    before = state(doc)
    found = collect(hub)
    assert _import(hub, all_bad) is None
    assert state(doc) == before and found[-1][0] == "warning" and hub.prompts.asked[-1][0] == "warn"


def test_map_changed_during_the_prompt_places_nothing(tmp_path, monkeypatch, app):
    doc = object_map()
    hub = _hub(doc)
    found = collect(hub)
    path = _csv(tmp_path, [{"type": "PROP_A", "x": "10", "y": "10"}, {"type": "NOPE", "x": "10", "y": "10"}])

    def ask(*args, **kwargs):
        doc.delete_objects((11,))
        return "Place"
    monkeypatch.setattr(hub.prompts, "ask", ask)
    assert _import(hub, path) is None
    assert doc.history.labels == ("Delete objects",) and len(doc.objects) == 5
    assert found[-1] == ("warning", "The map changed while the import was prepared; import again")


def test_binary32_edges(tmp_path, app):
    doc = object_map()          # 33 vertices: x and y from 0 to 640
    hub = _hub(doc)
    rows = [{"type": "PROP_A", "x": "640.00002", "y": "100"},
            {"type": "PROP_A", "x": "640.0001", "y": "100"},
            {"type": "PROP_A", "x": "-0.00001", "y": "100"}]
    ids = _import(hub, _csv(tmp_path, rows), answer="Place")
    assert len(ids) == 1 and doc.object(ids[0]).position[0] == 640.0
    text = hub.prompts.asked[-1][2]
    assert "line 3" in text and "line 4" in text and "outside the map" in text
    xs = sorted(o.position[0] for o in doc.objects)
    assert xs[0] >= 0.0 and xs[-1] <= 640.0


def test_unknown_types_by_line_and_crc_names(tmp_path, app):
    doc = object_map()
    hub = _hub(doc)
    rows = [{"type": "NO_SUCH_TYPE", "x": "10", "y": "10"},
            {"type": f"0x{crc('PROP_B'):08X}", "x": "20", "y": "20"},
            {"type": "0x12345678", "x": "30", "y": "30"}]
    ids = _import(hub, _csv(tmp_path, rows), answer="Place")
    assert len(ids) == 1 and doc.object(ids[0]).type_crc == crc("PROP_B")
    text = hub.prompts.asked[-1][2]
    assert "line 2" in text and "NO_SUCH_TYPE" in text and "line 4" in text


def test_never_snaps(tmp_path, app):
    doc = object_map()
    hub = _hub(doc)
    hub.objects.set("cell_snap", True)
    ids = _import(hub, _csv(tmp_path, [{"type": "PROP_A", "x": "101.5", "y": "203.25", "z": "1"}]))
    assert doc.object(ids[0]).position[:2] == (101.5, 203.25)


def test_hidden_layer_note(tmp_path, app):
    doc = auto_map(object_map())
    layered(doc, auto_layers=(AutoLayer("Other props", hidden=True),))
    hub = _hub(doc)
    hub.objects.refresh_layers()
    found = collect(hub)
    _import(hub, _csv(tmp_path, [{"type": "PROP_A", "x": "10", "y": "10"}]))
    assert "some are in a hidden or locked layer" in found[-1][1]


def _export(hub, scope, path):
    hub.prompts.paths.append(str(path))
    return hub.transfer.export_objects(scope)


def test_export_scopes_include_hidden_and_locked(tmp_path, app):
    doc = object_map()
    layered(doc, layers=(UserLayer("Hidden", (11,), hidden=True), UserLayer("Locked", (12,), locked=True)))
    host = Host()
    hub = _hub(doc, host)
    _export(hub, "all", tmp_path / "all.csv")
    drain(host)
    rows, _ = object_table.read_table(tmp_path / "all.csv", "land")
    assert len(rows) == len(doc.objects)
    hub.objects.select((13, 14))
    _export(hub, "selection", tmp_path / "sel.json")
    drain(host)
    rows, _ = object_table.read_table(tmp_path / "sel.json", "land")
    assert len(rows) == 2


def test_export_refusals_write_nothing(tmp_path, monkeypatch, app):
    doc = object_map()
    host = Host()
    hub = _hub(doc, host)
    found = collect(hub)
    (tmp_path / "keep.csv").write_bytes(b"keep")
    listing = sorted(p.name for p in tmp_path.iterdir())
    for name in ("objects", "objects.txt", "map.tededit.json"):
        assert _export(hub, "all", tmp_path / name) is False and found[-1][0] == "warning"
    read = doc.marker_hint

    def hint(objectid):
        if objectid == 13:
            raise ValueError("damaged")
        return read(objectid)
    monkeypatch.setattr(doc, "marker_hint", hint)
    assert _export(hub, "all", tmp_path / "keep.csv") is False
    assert "13" in found[-1][1]
    monkeypatch.undo()
    assert host.jobs == [] and sorted(p.name for p in tmp_path.iterdir()) == listing
    assert (tmp_path / "keep.csv").read_bytes() == b"keep"

    def fail(*args):
        raise OSError("disk full")
    _export(hub, "all", tmp_path / "keep.csv")
    monkeypatch.setattr(os, "replace", fail)
    drain(host)
    monkeypatch.undo()
    assert (tmp_path / "keep.csv").read_bytes() == b"keep" and list(tmp_path.glob("*.part")) == []
    assert found[-1][0] == "error"


def test_export_refused_during_a_stroke_and_holds_the_command_state(tmp_path, app):
    doc = object_map()
    host = Host()
    hub = _hub(doc, host)
    doc.begin_stroke("Raise")
    try:
        assert _export(hub, "all", tmp_path / "s.csv") is False
    finally:
        doc.history.cancel_stroke()

    def stroke_opens(*args):
        doc.begin_stroke("Raise")
        return str(tmp_path / "s.csv")
    hub.prompts.choose_save = stroke_opens
    try:
        assert _export(hub, "all", tmp_path / "unused.csv") is False
    finally:
        doc.history.cancel_stroke()
        del hub.prompts.choose_save
    hub.prompts.paths.clear()
    assert host.jobs == [] and not (tmp_path / "s.csv").exists()
    _export(hub, "all", tmp_path / "s.csv")
    doc.delete_objects((11,))
    drain(host)
    rows, _ = object_table.read_table(tmp_path / "s.csv", "land")
    assert len(rows) == 6


def test_export_reads_the_map_before_the_save_dialog(tmp_path, app):
    """The ids and records are one snapshot taken before the dialog: an
    edit while it is open (a delivered import, say) is not exported."""
    doc = object_map()
    host = Host()
    hub = _hub(doc, host)
    path = tmp_path / "s.csv"

    def edit_then_choose(*args):
        doc.set_object_fields((12,), "marker_hint", "Changed in the dialog")
        doc.delete_objects((11,))
        return str(path)
    hub.prompts.choose_save = edit_then_choose
    count = len(doc.objects)
    assert hub.transfer.export_objects("all") is True
    drain(host)
    rows, _ = object_table.read_table(path, "land")
    assert len(rows) == count
    assert all(row.marker_hint != "Changed in the dialog" for row in rows)


def test_export_writes_the_values_at_the_command_whatever_runs_before_the_worker(tmp_path, app):
    """The worker builds the records from the objects taken at the command
    (frozen ObjectInfo, tuples of immutable values): an edit after the
    command and before the worker runs reaches neither the raw values, the
    position nor the behaviours written."""
    doc = object_map()
    doc.set_object_fields((12,), "marker_hint", "Before")
    host = Host()
    hub = _hub(doc, host)
    path = tmp_path / "s.csv"
    before = {obj.objectid: obj for obj in doc.objects}
    raw_before = dict(dict(before[12].fields))
    assert _export(hub, "all", path) is True
    doc.set_object_fields((12,), "health", 7.5)
    doc.set_object_fields((12,), "owner", 3)
    doc.set_object_fields((12,), "marker_hint", "After")
    doc.move_objects({12: (100.0, 100.0)})
    assert doc.object(12).position[:2] == (100.0, 100.0)
    drain(host)
    rows, _ = object_table.read_table(path, "land")
    row = next(r for r in rows if r.marker_hint == "Before")
    assert (row.x, row.y) == pytest.approx(before[12].position[:2])
    raw = dict(row.raw)
    for name in ("object.health", "object.owner"):
        assert raw.get(name) == pytest.approx(raw_before.get(name)), name
    assert all(r.marker_hint != "After" for r in rows)


def test_a_non_finite_value_refuses_the_export_before_any_job(tmp_path, monkeypatch, app):
    """A nan is refused at the command: no job is queued and no file, not
    even a partial one, is written."""
    from dataclasses import replace
    doc = object_map()
    host = Host()
    hub = _hub(doc, host)
    found = collect(hub)
    read = doc.object
    monkeypatch.setattr(doc, "object", lambda oid: replace(read(oid), rotation=(0.0, 0.0, float("nan")))
                        if oid == 13 else read(oid))
    assert _export(hub, "all", tmp_path / "s.csv") is False
    assert "13" in found[-1][1] and host.jobs == []
    assert list(tmp_path.iterdir()) == []


def test_stale_parse_is_dropped(tmp_path, app):
    doc = object_map()
    host = Host()
    hub = _hub(doc, host)
    found = collect(hub)
    path = _csv(tmp_path, [{"type": "PROP_A", "x": "10", "y": "10"}])
    before = state(doc)
    _import(hub, path)
    job = host.take()
    other = object_map()
    hub.session.set_document("map", other)
    run(job)
    assert other.history.labels == () and found == []
    hub.session.set_document("map", doc)
    hub.objects.provider = fake_provider(doc)
    _import(hub, path)
    job = host.take()
    host.game_generation += 1
    run(job)
    assert state(doc) == before and found == []
    _import(hub, path)
    first = host.take()
    _import(hub, path)
    run(first)
    assert state(doc) == before
    run(host.take())
    assert doc.history.labels == (LABEL,)
