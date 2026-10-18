"""Roster preflight, atomic multi-object commits and ordered save replay."""
from dataclasses import replace
import pytest
from editing_helpers import app, object_map, fake_provider
from tededit import kernel
from tededit.controllers import Controllers
from tededit.session import Session
from tededit.document import MapDocument
from tededit.object_fields import FIELDS, MIXED, PreparedTarget, field_gate, field_for


@pytest.fixture
def objects(app):
    hub = Controllers(Session()); hub.session.set_document("map", object_map())
    hub.objects.provider = fake_provider(hub.session.map_document)
    hub.objects.select([11, 12])
    return hub.objects


VALUES = {"angle_x": 40., "angle_y": 50., "angle_z": 90., "health": 10.,
          "enable_level": 2, "reflection": True, "refraction": True, "owner": 3,
          "spawns_garrisons": True, "ai_usable": False}


@pytest.mark.parametrize("key,value", VALUES.items())
def test_each_field_round_trips(objects, tmp_path, key, value):
    doc = objects.session.map_document; raw = doc.preview_bytes
    assert objects.set_field(key, value)
    assert doc.dirty and len(doc.history.labels) == 1 and objects.session.selection == (11, 12)
    doc.save(tmp_path / "fields.ted"); reopened = MapDocument(doc.path)
    assert reopened.field_values([11, 12], key) == pytest.approx(value)
    assert doc.undo() and doc.preview_bytes == raw


def test_angles_absolute_on_whole_selection(objects):
    objects.select([11, 12, 13]); assert objects.set_field("angle_z", 90)
    doc = objects.session.map_document
    assert all(doc.object(i).rotation[2] == 90 for i in objects.selected_ids())
    assert doc.history.labels == ("Edit Z Angle",)


def test_health_percent_maps_to_fraction(objects):
    assert objects.set_field("health", 10)
    assert objects.session.map_document.object(11).health == pytest.approx(.1)


def test_render_flag_bits_independent(objects):
    assert objects.set_field("refraction", True); assert objects.set_field("reflection", True)
    assert objects.session.map_document.field_values([11,12], "refraction") is True


def test_mixed_selection_field_gates(objects):
    doc = objects.session.map_document
    doc.set_object_fields([11], "health", 10)
    assert doc.field_values([11,12], "health") is MIXED
    assert objects.field_state("vertical_offset")[:2] == (False, "No verified kernel writer for this field")
    target = PreparedTarget(id(doc), (11,12))
    objects.hub.view.set("faction_filter", frozenset({0})); before = doc.preview_bytes
    assert not objects.set_field("health", 50, target=target) and doc.preview_bytes == before
    objects.session.set_document("map", object_map("space")); objects.select([11,12])
    for field in FIELDS:
        if field.applicability == "land" and field.key in VALUES:
            assert objects.field_state(field.key)[:2] == (False, "Not editable on space maps")


def test_new_kernel_row_enables_field(objects, monkeypatch):
    registry = kernel.import_kernel_module("ted_fields").REGISTRY
    monkeypatch.setitem(registry, "object.vertical_offset", replace(registry["object.health"], name="object.vertical_offset"))
    assert objects.field_state("vertical_offset")[0]


def corrupt_member(objects, mini_id, variant):
    doc = objects.session.map_document
    tree = kernel._modules().format.parse(doc.preview_bytes)
    record = kernel._modules().objects._object_records(tree)[1]
    node = record.body.children[1].body.children[0]
    minis = node.body.minis
    chosen = next(m for m in minis if m.mini_id == mini_id)
    if variant == "missing": minis.remove(chosen)
    elif variant == "duplicate": minis.append(replace(chosen))
    elif variant == "invalid": chosen.payload = b"bad"
    elif variant == "degraded":
        node.body = kernel._modules().format.RawBody(b"bad")
    replacement = MapDocument.from_bytes(tree.to_bytes(), doc.path)
    objects.session.set_document("map", replacement); objects.select([11,12])
    return replacement


@pytest.mark.parametrize("variant", ["missing", "duplicate", "degraded"])
def test_field_gate_missing_occurrence_on_one_member(objects, variant):
    doc = corrupt_member(objects, 3, variant); before = doc.preview_bytes
    enabled, reason = field_gate(field_for("health"),doc,(11,12))
    edit=kernel._modules().edit
    with pytest.raises(Exception) as refusal:
        edit.plan_ops(doc._object_preview_bytes,[edit.SetField("object.health",{"objectid":i},.5) for i in (11,12)],doc.kind)
    assert not enabled and f"OBJECTID {11 if variant == 'degraded' else 12}:" in reason
    if variant != "degraded": assert str(refusal.value) in reason
    assert not objects.set_field("health", 50)
    assert doc.preview_bytes == before and not doc.history.labels


def test_field_gate_read_only_member(objects, monkeypatch):
    registry = kernel.import_kernel_module("ted_fields").REGISTRY
    row = registry["object.health"]
    monkeypatch.setitem(registry, row.name, replace(row, access="read-only"))
    doc = objects.session.map_document; raw = doc.preview_bytes
    assert not objects.field_state("health")[0]
    assert "read-only" in objects.field_state("health")[1]
    assert not objects.set_field("health", 50) and doc.preview_bytes == raw and not doc.history.labels


def test_rotation_gate_flag_off(objects, monkeypatch):
    monkeypatch.setattr(kernel._modules().edit, "OBJECT_WRITES_VERIFIED", False)
    doc = objects.session.map_document; raw = doc.preview_bytes
    assert not objects.field_state("angle_x")[0] and not objects.set_field("angle_x", 20)
    assert doc.preview_bytes == raw and not doc.history.labels


def _rotation_gate_mirror(objects, variant):
    doc = corrupt_member(objects, 0x12, variant); before = doc.preview_bytes
    enabled, reason, _ = objects.field_state("angle_z")
    edit = kernel._modules().edit
    with pytest.raises(Exception) as refusal:
        edit.plan_ops(doc._object_preview_bytes,
                      [edit.SetField("object.rotation", {"objectid": oid}, doc.object(oid).rotation)
                       for oid in (11, 12)], doc.kind)
    assert not enabled and reason.startswith("OBJECTID 12:") and str(refusal.value) in reason
    assert not objects.set_field("angle_z", 90)
    assert doc.preview_bytes == before and not doc.history.labels



def test_rotation_gate_mirror_missing(objects): _rotation_gate_mirror(objects,"missing")
def test_rotation_gate_mirror_duplicated(objects): _rotation_gate_mirror(objects,"duplicate")
def test_rotation_gate_mirror_invalid(objects): _rotation_gate_mirror(objects,"invalid")


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_rotation_gate_mirror_nonfinite(objects, value):
    import struct
    doc = objects.session.map_document
    tree = kernel._modules().format.parse(doc.preview_bytes)
    record = kernel._modules().objects._object_records(tree)[1]
    mirror = next(m for m in kernel._modules().objects._transform_minis(record) if m.mini_id == 0x12)
    mirror.payload = struct.pack("<3f", value, 0, 0)
    doc = MapDocument.from_bytes(tree.to_bytes())
    objects.session.set_document("map", doc); objects.select([11, 12])
    enabled, reason, _ = objects.field_state("angle_z")
    assert not enabled and reason.startswith("OBJECTID 12:") and "non-finite" in reason


@pytest.mark.parametrize("variant", ["duplicate", "missing", "hidden"])
def test_field_gate_target_identity_and_visibility(objects, variant):
    doc = objects.session.map_document
    if variant == "duplicate": doc.objects += (doc.object(12),)
    if variant == "missing": doc.objects = tuple(o for o in doc.objects if o.objectid != 12)
    enabled, reason = field_gate(field_for("health"), doc, (11, 12),
                                 hidden_ids={12} if variant == "hidden" else frozenset())
    assert not enabled and reason.startswith("OBJECTID 12:")
    assert {"duplicate": "duplicated", "missing": "missing", "hidden": "Hidden"}[variant] in reason


def test_field_batch_survives_save_replay(objects, tmp_path):
    doc = object_map(count=50); objects.session.set_document("map", doc)
    objects.select(o.objectid for o in doc.objects)
    assert objects.set_field("health", 10) and len(doc.history.labels) == 1
    assert len({op.batch for op in doc.pending_object_ops}) == 1
    doc.save(tmp_path / "batch.ted")
    assert MapDocument(doc.path).field_values(range(11,61), "health") == pytest.approx(10)


def _successive_edits(objects, tmp_path, keys, values):
    doc = objects.session.map_document
    for key, value in zip(keys,values): assert objects.set_field(key,value)
    assert len({op.batch for op in doc.pending_object_ops}) == 2
    doc.save(tmp_path / "successive.ted"); reopened = MapDocument(doc.path)
    for key, value in zip(keys,values): assert reopened.field_values([11,12],key) == pytest.approx(value)



def test_successive_angle_edits_survive_save(objects,tmp_path):
    _successive_edits(objects,tmp_path,("angle_x","angle_z"),(40,90))


def test_successive_render_bit_edits_survive_save(objects,tmp_path):
    _successive_edits(objects,tmp_path,("reflection","refraction"),(True,True))


def test_mixed_place_field_place_survives_save(objects, tmp_path):
    doc = objects.session.map_document
    choice = objects.provider.choices()[0]
    first = doc.place_object(objects.provider, choice, 120,120)
    objects.select([first]); assert objects.set_field("angle_z", 90)
    second = doc.place_object(objects.provider, choice, 140,140)
    doc.save(tmp_path / "ordered.ted"); reopened = MapDocument(doc.path)
    assert reopened.object(first).rotation[2] == 90 and reopened.object(second)
    assert len(reopened.objects) == 8


def test_position_delta_moves_selection(objects):
    doc = objects.session.map_document; before = [doc.object(i).position for i in (11,12)]
    assert objects.move_selection_by(10,0)
    assert [doc.object(i).position[0] for i in (11,12)] == [p[0]+10 for p in before]
    assert doc.history.labels == ("Move objects",) and objects.session.selection == (11,12)


def test_unbatched_operations_stage_individually(objects,monkeypatch):
    doc=objects.session.map_document;raw=doc.preview_bytes;counts=[]
    edit=kernel._modules().edit;original=edit.apply_edits
    def apply(before,ops,**kw): counts.append(len(ops));return original(before,ops,**kw)
    monkeypatch.setattr(edit,"apply_edits",apply)
    ops=[kernel.ObjectOperation("move",oid,(100.,100.,0.)) for oid in (11,12)]
    staged=kernel.stage_operations(raw,ops)
    assert counts == [1,1] and all(o.position == (100,100,0) for o in kernel.object_roster(staged)[:2])
    assert doc.preview_bytes == raw and not doc.history.labels and objects.session.selection == (11,12)


def test_rotation_same_value_repairs_display_mirror(objects,tmp_path):
    import struct
    doc=objects.session.map_document;tree=kernel._modules().format.parse(doc.preview_bytes)
    record=kernel._modules().objects._object_records(tree)[1]
    mirror=next(m for m in kernel._modules().objects._transform_minis(record) if m.mini_id == 0x12)
    mirror.payload=struct.pack("<3f",0,0,0)
    doc=MapDocument.from_bytes(tree.to_bytes(),tmp_path / "mirror.ted")
    objects.session.set_document("map",doc);objects.select([11,12]);before=doc.preview_bytes
    assert objects.set_field("angle_z",15)
    assert doc.preview_bytes != before and doc.dirty and doc.history.labels == ("Edit Z Angle",)
    doc.save();reopened=kernel._modules().format.parse(doc.path.read_bytes())
    for record in kernel._modules().objects._object_records(reopened)[:2]:
        minis=kernel._modules().objects._transform_minis(record)
        assert next(m.payload for m in minis if m.mini_id==5) == next(m.payload for m in minis if m.mini_id==0x12)
    assert doc.undo() and doc.preview_bytes == before and objects.session.selection == (11,12)


def test_field_gate_never_calls_kernel_planner(objects, monkeypatch):
    doc = object_map(count=50)
    objects.session.set_document("map", doc)
    objects.select(o.objectid for o in doc.objects)
    def forbidden(*args, **kwargs):
        raise AssertionError("Selection must use held roster data")
    edit = kernel._modules().edit
    monkeypatch.setattr(edit, "plan_ops", forbidden)
    monkeypatch.setattr(edit, "resolve_write", forbidden)
    monkeypatch.setattr(kernel, "parse_readonly", forbidden)
    for field in FIELDS:
        enabled, reason, _ = objects.field_state(field.key)
        assert enabled == (field.key in VALUES), (field.key, reason)


def test_commit_refuses_atomically_when_kernel_planning_fails(objects, monkeypatch):
    doc = objects.session.map_document
    assert objects.field_state("health")[0]
    before = (doc.preview_bytes, doc.objects, doc.history.labels, doc.dirty,
              tuple(doc.pending_operations), tuple(doc.pending_object_ops))
    reports = []
    objects.status.connect(lambda level, message: reports.append((level, message)))
    edit = kernel._modules().edit
    original = edit.resolve_write
    resolved = []
    def resolve(view, op, kind):
        resolved.append(op.target["objectid"])
        if op.target == {"objectid": 12}:
            raise edit.FieldReadOnly("OBJECTID 12: member is read-only at commit")
        return original(view, op, kind)
    monkeypatch.setattr(edit, "resolve_write", resolve)
    assert not objects.set_field("health", 50)
    assert resolved == [11, 12]
    assert (doc.preview_bytes, doc.objects, doc.history.labels, doc.dirty,
            tuple(doc.pending_operations), tuple(doc.pending_object_ops)) == before
    assert doc.history.stroke is None
    assert reports == [("warning", "Object edit refused: FieldReadOnly: OBJECTID 12: member is read-only at commit")]


def test_field_state_memoised_until_edit(objects, monkeypatch):
    from collections import Counter
    from tededit import object_fields
    from tededit.ui.docks import PropertiesDock
    calls = Counter()
    original = object_fields.field_gate
    def gate(field, *args, **kwargs):
        calls[field.key] += 1
        return original(field, *args, **kwargs)
    monkeypatch.setattr(object_fields, "field_gate", gate)
    dock = PropertiesDock(controllers=objects.hub)
    def refresh(): dock.configure(None, {}, True)
    expected = {field.key: 1 for field in FIELDS}
    try:
        refresh(); refresh()
        assert calls == expected
        # Ordered selection ids are part of the memo key.
        objects.select([12, 11]); refresh(); refresh()
        assert calls == {key: 2 for key in expected}
        doc = objects.session.map_document
        assert objects.set_field("health", 25)
        refresh(); refresh()
        assert calls == {key: 3 for key in expected}
        assert objects.field_state("health")[2] == pytest.approx(25)
        assert doc.undo()
        refresh(); refresh()
        assert calls == {key: 4 for key in expected}
        # Non-object edits also invalidate the state, even with identical preview bytes.
        doc._notify()
        refresh(); refresh()
        assert calls == {key: 5 for key in expected}
        objects.hub.view.set("faction_filter", frozenset({0}))
        refresh(); refresh()
        assert calls == {key: 6 for key in expected}
        objects.session.set_document("map", object_map())
        objects.select([11, 12]); refresh(); refresh()
        assert calls == {key: 7 for key in expected}
    finally:
        dock.release(); dock.close()


def test_multi_select_refresh_bounded(objects, monkeypatch):
    from tededit.ui.docks import PropertiesDock
    doc = object_map(count=200)
    objects.session.set_document("map", doc)
    edit = kernel._modules().edit
    original_plan, original_apply = edit.plan_ops, edit.apply_edits
    calls = {"plan": 0, "apply": 0}
    def plan(*args, **kwargs):
        calls["plan"] += 1
        return original_plan(*args, **kwargs)
    def apply(*args, **kwargs):
        calls["apply"] += 1
        return original_apply(*args, **kwargs)
    monkeypatch.setattr(edit, "plan_ops", plan)
    monkeypatch.setattr(edit, "apply_edits", apply)
    objects.select(o.objectid for o in doc.objects)
    assert len(objects.selected_ids()) == 200 and calls == {"plan": 0, "apply": 0}
    dock = PropertiesDock(controllers=objects.hub)
    try:
        for _ in range(2): dock.configure(None, {}, True)
        assert calls == {"plan": 0, "apply": 0}
        assert objects.set_field("health", 10)
        assert calls == {"plan": 1, "apply": 1}
        assert doc.field_values(objects.selected_ids(), "health") == pytest.approx(10)
        assert doc.history.labels == ("Edit Initial Health",)
    finally:
        dock.release(); dock.close()
