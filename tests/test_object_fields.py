"""Roster preflight, atomic multi-object commits and ordered save replay."""
from dataclasses import replace
from typing import cast
import pytest
from editing_helpers import app, object_map, pad_map, fake_provider, fx
from tededit import kernel
from tededit.controllers import Controllers
from tededit.controllers.objects import ObjectsController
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
HEALTH_MINI_ID = 0x03
CORRUPTED_OBJECT_ID = 12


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
    assert objects.field_state("vertical_offset")[:2] == (False, "Layer_Z_Adjust needs the game XML")
    target = PreparedTarget(id(doc), (11,12))
    objects.hub.view.set("faction_filter", frozenset({0})); before = doc.preview_bytes
    assert not objects.set_field("health", 50, target=target) and doc.preview_bytes == before
    objects.session.set_document("map", object_map("space")); objects.select([11,12])
    for field in FIELDS:
        if field.applicability == "land" and field.key in VALUES:
            assert objects.field_state(field.key)[:2] == (False, "Not editable on space maps")


def test_catalogue_hook_enables_vertical_offset(objects):
    doc = objects.session.map_document
    doc.layer_z_adjust = lambda type_crc: 0.0
    objects.select([11])   # the field-state cache keys on the catalogue identity, not the hook
    assert objects.field_state("vertical_offset") == (True, "", 0.0)
    objects.select([11, 12])   # z 0 and 5 on flat ground
    assert objects.field_state("vertical_offset") == (True, "", MIXED)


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


@pytest.mark.parametrize("variant", ["duplicate", "invalid"])
def test_roster_skips_ambiguous_or_malformed_health(objects: ObjectsController, variant: str) -> None:
    original: tuple[tuple[str, object], ...] = objects.session.map_document.object(CORRUPTED_OBJECT_ID).fields
    assert "object.health" in dict(original)
    document: MapDocument = corrupt_member(objects, HEALTH_MINI_ID, variant)

    original_minis = cast(tuple[tuple[int, bytes], ...], dict(original)["object.transform_minis"])
    if variant == "duplicate":
        health_mini = next(mini for mini in original_minis if mini[0] == HEALTH_MINI_ID)
        expected_minis = (*original_minis, health_mini)
    else:
        expected_minis = tuple((mini_id, b"bad" if mini_id == HEALTH_MINI_ID else payload)
                               for mini_id, payload in original_minis)
    expected_decoded = tuple((name, value) for name, value in original[1:]
                             if name != "object.health")
    assert document.object(CORRUPTED_OBJECT_ID).fields == (
        ("object.transform_minis", expected_minis), *expected_decoded
    )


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
    original=kernel._apply_object_edits
    def apply(before,tree,ops,kind): counts.append(len(ops));return original(before,tree,ops,kind)
    monkeypatch.setattr(kernel,"_apply_object_edits",apply)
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
        # The Marker Hint needs no kernel row, pad or game XML (M3).
        assert enabled == (field.key in VALUES or field.key == "marker_hint"), (field.key, reason)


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
        # A rebuilt catalogue (game or mod change) clears the memo, whatever its id().
        objects.provider.xml = catalogue()
        refresh(); refresh()
        assert calls == {key: 7 for key in expected}
        objects.provider.xml = catalogue()
        refresh(); refresh()
        assert calls == {key: 8 for key in expected}
        objects.session.set_document("map", object_map())
        objects.select([11, 12]); refresh(); refresh()
        assert calls == {key: 9 for key in expected}
    finally:
        dock.release(); dock.close()


def test_multi_select_refresh_bounded(objects, monkeypatch):
    from tededit.ui.docks import PropertiesDock
    doc = object_map(count=200)
    objects.session.set_document("map", doc)
    edit = kernel._modules().edit
    # "apply" counts object staging's kernel call (kernel._apply_object_edits,
    # ted_edit.apply_edits on the cached parse).
    original_plan, original_apply = edit.plan_ops, kernel._apply_object_edits
    calls = {"plan": 0, "apply": 0}
    def plan(*args, **kwargs):
        calls["plan"] += 1
        return original_plan(*args, **kwargs)
    def apply(*args, **kwargs):
        calls["apply"] += 1
        return original_apply(*args, **kwargs)
    monkeypatch.setattr(edit, "plan_ops", plan)
    monkeypatch.setattr(kernel, "_apply_object_edits", apply)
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


# --- Phase 6 M3 verification criteria: behaviour operation kinds in the kernel bridge ---

def _hints():
    return kernel.import_kernel_module("ted_marker_hints")


def _pads():
    return kernel.import_kernel_module("ted_build_pads")


def _read_hint(raw, objectid):
    return _hints().marker_hint(kernel.parse_readonly(raw), objectid)


@pytest.fixture
def verified_behaviours(monkeypatch):
    from tededit import document
    monkeypatch.setattr(document, "MARKER_HINT_WRITES_VERIFIED", True)
    monkeypatch.setattr(document, "STARTING_OBJECT_WRITES_VERIFIED", True)


@pytest.fixture
def unverified_behaviours(monkeypatch):
    """The gates as they stood before the lead confirmed pass54 §5."""
    from tededit import document
    monkeypatch.setattr(document, "MARKER_HINT_WRITES_VERIFIED", False)
    monkeypatch.setattr(document, "STARTING_OBJECT_WRITES_VERIFIED", False)


def test_marker_hint_operation_writes_the_0x482_leaf(verified_behaviours):
    doc = object_map(); raw = doc.preview_bytes
    assert _read_hint(raw, 11) is None
    staged = kernel.stage_object_operations(raw, [kernel.ObjectOperation("marker_hint", 11, ("pointguard",))])
    assert _read_hint(staged, 11) == "pointguard" and _read_hint(staged, 12) is None
    assert _hints().hint_behaviour(kernel.parse_readonly(staged), 11) is not None
    replaced = kernel.stage_object_operations(staged, [kernel.ObjectOperation("marker_hint", 11, ("guard",))])
    assert _read_hint(replaced, 11) == "guard"
    # 1,672 of the 4,160 shipped hints are empty (pass16 §3): an empty text is
    # a hint of its own, the leaf stays.
    emptied = kernel.stage_object_operations(replaced, [kernel.ObjectOperation("marker_hint", 11, ("",))])
    assert _read_hint(emptied, 11) == ""
    assert kernel.object_roster(emptied)[0].position == kernel.object_roster(raw)[0].position


def test_starting_object_operation_writes_mini_02(verified_behaviours):
    doc = pad_map(); raw = doc.preview_bytes
    pads = _pads()
    assert pads.starting_object(kernel.parse_readonly(raw), 11) == 0
    crc = pads.type_crc("UC_Rebel_Buildable_Anti_Vehicle_Turret")
    staged = kernel.stage_object_operations(raw, [kernel.ObjectOperation("starting_object", 11, (crc,))])
    assert pads.starting_object(kernel.parse_readonly(staged), 11) == crc == 0xAF40FB28
    cleared = kernel.stage_object_operations(staged, [kernel.ObjectOperation("starting_object", 11, (0,))])
    assert pads.starting_object(kernel.parse_readonly(cleared), 11) == 0
    with pytest.raises(kernel.WriteRefusal, match="no 0x476") as info:
        kernel.stage_object_operations(raw, [kernel.ObjectOperation("starting_object", 12, (crc,))])
    assert info.value.error_class == "starting-object-invalid"


@pytest.mark.parametrize("text", ["nul\0here", "snow☃", "x" * 255])
def test_marker_hint_refuses_invalid_text_before_writing(verified_behaviours, text):
    doc = object_map(); raw = doc.preview_bytes
    ops = [kernel.ObjectOperation("marker_hint", 11, ("fine",)), kernel.ObjectOperation("marker_hint", 12, (text,))]
    with pytest.raises(kernel.WriteRefusal) as info:
        kernel.stage_object_operations(raw, ops)
    assert info.value.error_class == "marker-hint-invalid"
    assert doc.preview_bytes == raw and _read_hint(raw, 11) is None
    with pytest.raises(kernel.WriteRefusal):
        doc._apply_objects(ops, "Edit Marker Hint")
    assert doc.preview_bytes == raw and not doc.dirty and not doc.history.labels


@pytest.mark.parametrize("kind,value,code", [
    ("marker_hint", ("pointguard",), "marker-hint-unverified"),
    ("starting_object", (0xAF40FB28,), "starting-object-unverified")])
def test_behaviour_kinds_refuse_while_unverified(unverified_behaviours, kind, value, code):
    doc = pad_map(); raw = doc.preview_bytes
    with pytest.raises(kernel.WriteRefusal) as info:
        kernel.stage_object_operations(raw, [kernel.ObjectOperation(kind, 11, value)])
    assert info.value.error_class == code
    with pytest.raises(kernel.WriteRefusal) as info:
        doc._apply_objects([kernel.ObjectOperation(kind, 11, value)], "Edit")
    assert info.value.error_class == code and doc.preview_bytes == raw and not doc.dirty


def test_behaviour_kinds_batch_with_one_call_id_and_replay_through_save(verified_behaviours, tmp_path, monkeypatch):
    doc = object_map()
    stagings = []
    original = kernel._stage_behaviours
    monkeypatch.setattr(kernel, "_stage_behaviours", lambda before, group: stagings.append(len(group)) or original(before, group))
    ops = [kernel.ObjectOperation("marker_hint", oid, ("objective",)) for oid in (11, 12)]
    assert doc._apply_objects(ops, "Edit Marker Hint")
    assert len({op.batch for op in doc.pending_object_ops}) == 1 and stagings == [2]
    assert len(list(kernel._object_groups(doc.pending_object_ops))) == 1
    assert doc.dirty and doc.history.labels == ("Edit Marker Hint",)
    doc.save(tmp_path / "hints.ted")
    reopened = MapDocument(doc.path)
    assert [_read_hint(reopened.preview_bytes, oid) for oid in (11, 12, 13)] == ["objective", "objective", None]
    assert doc.undo() and _read_hint(doc.preview_bytes, 11) is None


# --- Phase 6 M3 verification criteria: the three fields through the controller ---

MARKER_HINT_GATE = "Marker hint writes are blocked until verified"
STARTING_OBJECT_GATE = "Starting object writes are blocked until verified"
NO_CATALOGUE = "Layer_Z_Adjust needs the game XML"


def catalogue():
    """A tiny XML catalogue: PROP_A is a pad with a faction-headed buildables
    list (the editor's shape, pass16 §6) and a Layer_Z_Adjust; PROP_B inherits
    its adjust from a base type."""
    from tededit.templates import XmlCatalogue
    parser = kernel.import_kernel_module("xml_tolerant")
    root, _ = parser.parse_bytes(b"""<Objects>
      <GroundBuildable Name="PROP_A">
        <Behavior>TACTICAL_BUILD_OBJECTS, REVEAL</Behavior>
        <Tactical_Buildable_Objects_Multiplayer>
          Empire, UC_E_Turret,
          Rebel, UC_R_Turret, UC_R_Bacta
        </Tactical_Buildable_Objects_Multiplayer>
        <Layer_Z_Adjust>3.0</Layer_Z_Adjust>
      </GroundBuildable>
      <Props Name="PROP_B"><Variant_Of_Existing_Type>PROP_BASE</Variant_Of_Existing_Type></Props>
      <Props Name="PROP_BASE"><Layer_Z_Adjust>-1.5</Layer_Z_Adjust></Props>
    </Objects>""")
    definitions = {child.attrib["Name"].upper(): child for child in root.children}
    return XmlCatalogue(definitions, ["Rebel", "Empire", "Neutral"], tuple(definitions),
                        {"land": (), "space": ()})


def hub_for(doc, *, xml=None):
    hub = Controllers(Session()); hub.session.set_document("map", doc)
    hub.objects.provider = fake_provider(doc)
    hub.objects.provider.xml = xml
    return hub


def test_marker_hint_text_round_trip(objects, verified_behaviours, tmp_path):
    doc = objects.session.map_document; raw = doc.preview_bytes
    assert objects.field_state("marker_hint") == (True, "", None)
    assert objects.set_field("marker_hint", "pointguard")
    assert doc.marker_hint(11) == doc.marker_hint(12) == "pointguard" and doc.marker_hint(13) is None
    assert doc.dirty and doc.history.labels == ("Edit Marker Hint",) and objects.session.selection == (11, 12)
    assert objects.field_state("marker_hint") == (True, "", "pointguard")
    doc.save(tmp_path / "hint.ted")
    assert MapDocument(doc.path).marker_hint(12) == "pointguard"
    assert doc.undo() and doc.preview_bytes == raw


def test_first_hint_insert_undo_restores_bytes(objects, verified_behaviours):
    doc = objects.session.map_document; raw = doc.preview_bytes
    objects.select([11])
    assert objects.set_field("marker_hint", "guard")
    assert doc.marker_hint(11) == "guard" and doc.preview_bytes != raw
    assert doc.undo() and doc.preview_bytes == raw and not doc.dirty
    assert objects.field_state("marker_hint") == (True, "", None)


def test_behaviour_fields_report_their_gates_while_unverified(app, unverified_behaviours):
    hub = hub_for(pad_map(), xml=catalogue())
    hub.objects.select([11, 12])
    assert hub.objects.field_state("marker_hint")[:2] == (False, MARKER_HINT_GATE)
    hub.objects.select([11])
    assert hub.objects.field_state("starting_object")[:2] == (False, STARTING_OBJECT_GATE)
    hub.objects.select([12])
    assert hub.objects.field_state("starting_object")[:2] == (False, "Not a build pad")


def test_starting_object_choice_gated_to_pads(app, verified_behaviours, tmp_path):
    doc = pad_map(); hub = hub_for(doc, xml=catalogue()); pads = _pads()
    hub.objects.select([11])
    assert hub.objects.field_state("starting_object") == (True, "", 0)
    turret, bacta = (pads.type_crc(name) for name in ("UC_R_TURRET", "UC_R_BACTA"))
    assert hub.objects.field_choices("starting_object") == (("None", 0), ("UC_R_TURRET", turret), ("UC_R_BACTA", bacta))
    assert hub.objects.set_field("starting_object", turret)
    assert doc.starting_object(11) == turret and doc.history.labels == ("Edit Starting Object",) and doc.dirty
    assert hub.objects.field_state("starting_object") == (True, "", turret)
    doc.save(tmp_path / "pad.ted")
    assert MapDocument(doc.path).starting_object(11) == turret
    hub.objects.select([12])
    assert hub.objects.field_state("starting_object")[:2] == (False, "Not a build pad")
    assert hub.objects.field_choices("starting_object") == ()
    bare = hub_for(pad_map()); bare.objects.select([11])
    assert bare.objects.field_state("starting_object")[:2] == (False, "Buildables need the game XML")


def test_starting_object_mixed_selection_refuses_as_a_whole(app, verified_behaviours):
    doc = pad_map(); hub = hub_for(doc, xml=catalogue()); raw = doc.preview_bytes
    hub.objects.select([11, 12])   # a pad and a prop
    assert hub.objects.field_state("starting_object")[:2] == (False, "Not a build pad")
    assert not hub.objects.set_field("starting_object", 0x1234)
    assert doc.preview_bytes == raw and not doc.history.labels and not doc.dirty
    doc = pad_map(pads=(11, 12)); hub = hub_for(doc, xml=catalogue())   # a Rebel and an Empire pad
    hub.objects.select([11, 12])
    assert hub.objects.field_state("starting_object")[:2] == (False, "Build pads offer different objects")
    doc = pad_map(pads=(11, 13)); hub = hub_for(doc, xml=catalogue())   # two Rebel pads
    hub.objects.select([11, 13])
    bacta = _pads().type_crc("UC_R_BACTA")
    assert hub.objects.field_state("starting_object")[0] and hub.objects.set_field("starting_object", bacta)
    assert doc.starting_object(11) == doc.starting_object(13) == bacta and len(doc.history.labels) == 1


def test_buildables_and_layer_z_adjust_from_the_catalogue():
    from tededit.templates import buildables_for, layer_z_adjust
    cat = catalogue()
    assert buildables_for(cat, "PROP_A", 0) == ("UC_R_TURRET", "UC_R_BACTA")
    assert buildables_for(cat, "PROP_A", 1) == ("UC_E_TURRET",)
    assert buildables_for(cat, "PROP_A", 2) == () and buildables_for(cat, "PROP_B", 0) == ()
    assert buildables_for(cat, "NOT_A_TYPE", 0) is None
    # An owner past the faction list has no section (tokens before the first header never leak).
    assert buildables_for(cat, "PROP_A", 99) == () and buildables_for(cat, "PROP_A", -1) == ()
    assert layer_z_adjust(cat, "PROP_A") == 3.0 and layer_z_adjust(cat, "prop_b") == -1.5
    assert layer_z_adjust(cat, "PROP_BASE") == -1.5 and layer_z_adjust(cat, "NOT_A_TYPE") is None


@pytest.mark.parametrize("kind", ["land", "space"])
def test_vertical_offset_is_ground_relative(app, tmp_path, kind):
    """z = terrain + Layer_Z_Adjust + offset on land, Layer_Z_Adjust + offset
    on space (pass54 §3); the field shows the offset back."""
    import numpy as np
    from editing_helpers import make_editable_map
    from tededit.terrain import sample_height
    if kind == "land":
        values = np.zeros((33, 33), dtype=np.int16); values[16, 16] = 4096   # 200 world units at (320, 320)
        doc = make_editable_map(tmp_path, values, objects=(
            fx.modern_object_record(11, 123, (320, 320, 0), (0, 0, 0)),
            fx.modern_object_record(12, 123, (330, 320, 75), (0, 0, 0))))
        world = doc.heights.astype(np.float32) * doc.height_scale
        ground = lambda obj: float(sample_height(world, *obj.position[:2]))
    else:
        doc = object_map("space"); ground = lambda obj: 0.
    hub = hub_for(doc); hub.objects.select([11, 12])
    assert hub.objects.field_state("vertical_offset")[:2] == (False, NO_CATALOGUE)
    doc.layer_z_adjust = lambda type_crc: 3.0
    hub = hub_for(doc); hub.objects.select([11, 12])
    assert hub.objects.field_state("vertical_offset")[0]
    assert hub.objects.set_field("vertical_offset", 2)
    for oid in (11, 12):
        obj = doc.object(oid)
        assert obj.position[2] == pytest.approx(ground(obj) + 3 + 2, abs=1e-4)
    assert doc.field_values([11, 12], "vertical_offset") == pytest.approx(2, abs=1e-4)
    assert doc.history.labels == ("Edit Vertical Offset",) and doc.dirty
    if kind == "land":
        assert doc.object(11).position[2] == pytest.approx(205, abs=1e-3)


def test_ground_height_matches_sampling_the_scaled_map():
    """ground_height converts only the four cells it blends; the value is
    bit-identical to sample_height over the whole scaled map, edges and
    clamps included."""
    import numpy as np
    from types import SimpleNamespace
    from tededit.object_fields import ground_height
    from tededit.terrain import sample_height
    rng = np.random.default_rng(3)
    heights = rng.integers(-32768, 32767, size=(37, 53), dtype=np.int16)
    doc = SimpleNamespace(kind="land", heights=heights, height_scale=0.0471)
    world = heights.astype(np.float32) * doc.height_scale
    points = [(rng.uniform(-200, 1300), rng.uniform(-200, 900)) for _ in range(500)]
    points += [(0., 0.), (52 * 20., 36 * 20.), (52 * 20. + 5, 36 * 20. + 5), (10., 719.99), (-1., -1.)]
    for x, y in points:
        assert ground_height(doc, x, y) == sample_height(world, x, y)
    assert ground_height(SimpleNamespace(kind="space", heights=heights, height_scale=1.), 10., 10.) == 0.


EMPTY_TAGS = b"""<Objects>
  <Props Name="PROP_EMPTY"><Layer_Z_Adjust/></Props>
  <Props Name="PROP_BLANK"><Layer_Z_Adjust>   </Layer_Z_Adjust></Props>
  <Props Name="PROP_EMPTY_VARIANT"><Variant_Of_Existing_Type>PROP_SET</Variant_Of_Existing_Type><Layer_Z_Adjust/></Props>
  <Props Name="PROP_SET"><Layer_Z_Adjust>4</Layer_Z_Adjust></Props>
  <Props Name="PROP_UNSET"><Behavior>IDLE</Behavior></Props>
  <Props Name="PROP_JUNK"><Layer_Z_Adjust>abc</Layer_Z_Adjust></Props>
  <GroundBuildable Name="PAD_EMPTY"><Tactical_Buildable_Objects_Multiplayer/></GroundBuildable>
</Objects>"""


def test_an_empty_layer_z_adjust_is_unknown():
    """``<Layer_Z_Adjust/>`` (or only spaces) gives no
    value, so it reads as unknown (None, as a type the catalogue lacks), never
    raises and is never guessed as 0; unparseable text is unknown too (step-3
    row 30), and only an unset value is 0. An empty buildables list is no list. Every reader of the value
    (the Vertical Offset field, C2, the space facts) already takes None as
    "unknown"."""
    from tededit import space_props
    from tededit.templates import XmlCatalogue, buildables_for, layer_z_adjust
    parser = kernel.import_kernel_module("xml_tolerant")
    root, _ = parser.parse_bytes(EMPTY_TAGS)
    definitions = {child.attrib["Name"].upper(): child for child in root.children}
    # The kernel's reader gives an empty element the text ""; a Node built
    # with text None must not raise either.
    assert definitions["PROP_EMPTY"].children[0].text == ""
    for name, tag in (("PROP_NONE", "Layer_Z_Adjust"), ("PAD_NONE", "Tactical_Buildable_Objects_Multiplayer")):
        node = replace(definitions["PROP_EMPTY"], attrib={"Name": name})
        node.children = [replace(definitions["PROP_EMPTY"].children[0], tag=tag, text=None)]
        definitions[name] = node
    cat = XmlCatalogue(definitions, ["Rebel", "Empire", "Neutral"], tuple(definitions), {"land": (), "space": ()})
    got = {name: layer_z_adjust(cat, name) for name in definitions}
    assert got == {"PROP_EMPTY": None, "PROP_BLANK": None, "PROP_EMPTY_VARIANT": None, "PROP_SET": 4.0,
                   "PROP_UNSET": 0.0, "PROP_JUNK": None, "PAD_EMPTY": 0.0, "PROP_NONE": None, "PAD_NONE": 0.0}
    assert buildables_for(cat, "PAD_EMPTY", 0) == () and buildables_for(cat, "PAD_NONE", 0) == ()
    assert space_props.read(cat, "PROP_EMPTY") is None            # its space facts are unknown
    # The Vertical Offset field is gated for it, saying the type's value is unknown.
    doc = object_map()
    doc.layer_z_adjust = lambda type_crc: layer_z_adjust(cat, "PROP_EMPTY")
    hub = hub_for(doc, xml=cat); hub.objects.select([11])
    # The XML is there: the type's own value is unknown, not the XML missing.
    from tededit.object_fields import UNKNOWN_LAYER_Z
    assert hub.objects.field_state("vertical_offset")[:2] == (False, UNKNOWN_LAYER_Z)
    assert UNKNOWN_LAYER_Z != NO_CATALOGUE and "unknown" in UNKNOWN_LAYER_Z


@pytest.mark.parametrize("kind", ["land", "space"])
def test_an_absolute_vertical_offset_on_an_unknown_depth_is_refused(app, tmp_path, kind):
    """the direct setters (the document's and the
    controller's, which do not ask field_gate) refuse an absolute Vertical
    Offset when the type's Layer_Z_Adjust is unknown (junk XML text reads
    None), never sitting it on 0; no byte, history entry or dirty flag
    changes."""
    import numpy as np
    from editing_helpers import make_editable_map
    from tededit.object_fields import UNKNOWN_LAYER_Z
    if kind == "land":
        doc = make_editable_map(tmp_path, np.zeros((33, 33), dtype=np.int16), objects=(
            fx.modern_object_record(11, 123, (320, 320, 0), (0, 0, 0)),
            fx.modern_object_record(12, 123, (330, 320, 75), (0, 0, 0))))
    else:
        doc = object_map("space")
    doc.layer_z_adjust = lambda type_crc: None
    hub = hub_for(doc); hub.objects.select([11, 12])
    statuses = []
    hub.objects.status.connect(lambda level, text: statuses.append((level, text)))
    before = (doc.preview_bytes, doc.objects, doc.history.labels, doc.dirty)
    with pytest.raises(kernel.WriteRefusal, match="Layer_Z_Adjust is unknown") as refused:
        doc.set_object_fields([11, 12], "vertical_offset", 2)
    assert refused.value.error_class == "unknown-layer-z"
    assert (doc.preview_bytes, doc.objects, doc.history.labels, doc.dirty) == before
    assert not hub.objects.set_field("vertical_offset", 2)
    assert (doc.preview_bytes, doc.objects, doc.history.labels, doc.dirty) == before
    assert statuses == [("warning", f"Object edit refused: unknown-layer-z: Object 11: {UNKNOWN_LAYER_Z}")]
