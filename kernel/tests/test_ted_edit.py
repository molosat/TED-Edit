from dataclasses import replace
import struct

import pytest
import ted_fixtures

from eaw_formats import ted_edit, ted_fields, ted_objects
from eaw_formats.ted_edit import (
    AmbiguousPlacement,
    BackupFailed,
    CodecMismatch,
    ConflictingOps,
    ConstraintViolation,
    DegradedRegion,
    Delete,
    DeleteObject,
    DuplicateTarget,
    FieldAbsent,
    FieldBlocked,
    FieldInapplicable,
    FieldReadOnly,
    InstallFailed,
    MoveObject,
    ObjectCouplingAmbiguous,
    ObjectCouplingUndecodable,
    ObjectResolutionError,
    ObjectWriteBlocked,
    OpResult,
    PostconditionFailed,
    PlannedOp,
    PlannedWrite,
    Replace,
    ResolvedWrite,
    RotateObject,
    ScriptConflict,
    SetField,
    TedEditError,
    UnexpectedBytes,
    WriterBounds,
    apply_edits,
    apply_file,
    derive_script,
    plan_ops,
    resolve_write,
    verify_identity,
    verify_readback,
)
from eaw_formats import ted_format
from eaw_formats.ted_format import ChunkBody, MiniBody, RawBody, parse
from eaw_formats.ted_views import MapView, _resolve_single
from ted_fixtures import (
    chunk,
    env_record_body,
    file,
    mini,
    object_map,
    object_record,
    properties_chunk,
    wind_env_map,
    wrapped_env_map,
    wrapped_map,
)


REFUSALS = (
    FieldAbsent,
    FieldReadOnly,
    FieldBlocked,
    ObjectWriteBlocked,
    ObjectCouplingAmbiguous,
    ObjectCouplingUndecodable,
    ObjectResolutionError,
    FieldInapplicable,
    CodecMismatch,
    ConstraintViolation,
    ConflictingOps,
    ScriptConflict,
    UnexpectedBytes,
    PostconditionFailed,
    AmbiguousPlacement,
    DuplicateTarget,
    BackupFailed,
    InstallFailed,
    WriterBounds,
    DegradedRegion,
)


def _view(data: bytes, kind: str = "Unknown") -> MapView:
    return MapView(parse(data), kind=kind)


def _assert_refusal(data, op, kind, refusal):
    view = _view(data, kind=kind)
    before = view.ted.to_bytes()
    with pytest.raises(refusal) as caught:
        resolve_write(view, op, kind)
    assert caught.value.reason == refusal.__name__
    assert view.ted.to_bytes() == before == data
    return caught.value


@pytest.mark.parametrize("refusal", REFUSALS)
def test_every_refusal_carries_typed_reason_and_message(refusal):
    error = refusal("specific refusal")

    assert isinstance(error, TedEditError)
    assert error.reason == refusal.__name__
    assert error.message == "specific refusal"
    assert str(error) == "specific refusal"


def test_operation_types_are_frozen_value_objects():
    set_op = SetField("map.name", None, "NEW NAME")
    delete_op = DeleteObject(123)

    assert (set_op.field_name, set_op.target, set_op.value) == (
        "map.name", None, "NEW NAME")
    assert delete_op.objectid == 123
    with pytest.raises(AttributeError):
        set_op.value = "OTHER"
    with pytest.raises(AttributeError):
        delete_op.objectid = 456


def test_delete_gate_mechanism_still_refuses_when_unverified(monkeypatch):
    # The oracle passed 2026-09-01 (flags default True), but the gate stays
    # the pattern for future op classes: an unverified flag must refuse.
    monkeypatch.setattr(ted_edit, "OBJECT_DELETE_VERIFIED", False)
    before = object_map(
        object_record(1001, 0xAA, (1.0, 2.0, 3.0), (0.0, 0.0, 0.0)),
        team_entries=(ted_fixtures.team_entry(1001),),
    )

    with pytest.raises(ObjectWriteBlocked):
        apply_edits(before, [DeleteObject(1001)], kind="land")


def test_resolve_write_refuses_read_only_field_without_mutation():
    # env.name has no mutation-kind fixing (the name edit only creates NEW
    # sets via Add), so it stays read-only and any write refuses.
    data = wrapped_env_map(
        env_record_body(mini(0x14, b"OLD_NAME\x00")))

    _assert_refusal(
        data,
        SetField("env.name", {"env": 0}, "NEW_NAME"),
        "land",
        FieldReadOnly,
    )


def _object_panel_map():
    return object_map(
        object_record(1001, 0xAA, (1.0, 2.0, 3.0), (0.0, 0.0, 90.0),
                      panel_fields={}),
        object_record(1002, 0xBB, (4.0, 5.0, 6.0), (0.0, 0.0, 45.0),
                      panel_fields={}),
    )


@pytest.mark.parametrize("name,mini_id,fmt,value,invalid", [
    ("owner", 0x02, "<I", 0, 12),
    ("health", 0x03, "<f", 0.01, 1.5),
    ("enable_level", 0x0B, "<B", 2, 256),
    ("ai_usable", 0x28, "<B", 0, 2),
    ("spawns_garrisons", 0x29, "<B", 1, 2),
    ("render_flags", 0x34, "<B", 0, 4),
])
def test_object_panel_write_targets_only_its_mini_payload(
        name, mini_id, fmt, value, invalid):
    data = _object_panel_map()
    target = {"objectid": 1002}
    op = SetField("object." + name, target, value)
    # Independently locate the target's payload in the original file.
    record = ted_objects._object_records(parse(data))[1]
    transform = ted_objects._transform_chunk(record)
    stored = next(m for m in transform.body.minis if m.mini_id == mini_id)
    start = ted_format.mini_span(transform, stored).offset + 2
    expected = bytearray(data)
    expected[start:start + len(stored.payload)] = struct.pack(fmt, value)

    after, results = apply_edits(data, [op], kind="land")

    assert after != data
    assert after == bytes(expected)  # all headers and other minis untouched
    assert results[0].status == "applied"
    assert _view(after, kind="land").get(op.field_name, target).value == (
        pytest.approx(value))
    with pytest.raises(ConstraintViolation):
        apply_edits(data, [SetField(op.field_name, target, invalid)], kind="land")
    _assert_refusal(data, SetField(op.field_name, None, value),
                    "land", DuplicateTarget)


@pytest.mark.parametrize("name,invalid", [
    ("owner", -1), ("owner", True), ("owner", 1.5),
    ("health", -0.01), ("health", 1.00000001),
    ("health", float("inf")), ("health", float("nan")),
    ("enable_level", -1), ("enable_level", True),
    ("ai_usable", -1), ("spawns_garrisons", -1), ("render_flags", -1),
])
def test_object_panel_invalid_values_refuse_without_mutation(name, invalid):
    with pytest.raises(ConstraintViolation):
        apply_edits(
            _object_panel_map(),
            [SetField("object." + name, {"objectid": 1002}, invalid)],
            kind="land")


def test_resolve_write_refuses_untargeted_object_position_as_duplicate():
    data = object_map(
        object_record(1001, 0xAA, (1.0, 2.0, 3.0), (0.0, 0.0, 90.0)),
        object_record(1002, 0xBB, (4.0, 5.0, 6.0), (0.0, 0.0, 45.0)),
    )
    _assert_refusal(
        data,
        SetField("object.position", None, (1.0, 2.0, 3.0)),
        "land",
        DuplicateTarget,
    )


@pytest.mark.parametrize(
    "siblings",
    [
        b"",
        chunk(0x00, mini(29, b"VALID.TGA\x00")),
        chunk(0x00, mini(29, b"A.TGA\x00") + mini(29, b"B.TGA\x00")),
        chunk(0x00, mini(29, b"A.TGA\x00"))
        + chunk(0x00, mini(29, b"B.TGA\x00")),
    ],
    ids=("otherwise-absent", "plus-valid", "before-duplicate", "before-multiple"),
)
def test_resolve_write_degraded_precedes_all_later_resolution_and_read_only_gates(
        siblings):
    degraded_props = chunk(0x00, b"\xff")
    data = chunk(0x01, chunk(0x101, degraded_props + siblings))
    view = _view(data, kind="land")
    assert view.ted.degradations
    before = view.ted.to_bytes()

    with pytest.raises(DegradedRegion):
        resolve_write(
            view,
            SetField("terrain.water_bump_high", None, "NEW.TGA"),
            "land",
        )

    assert view.ted.to_bytes() == before == data


def test_resolve_write_duplicate_precedes_read_only_gate_without_mutation():
    data = wrapped_env_map(env_record_body(
        mini(0x11, struct.pack("<f", 80.0)),
        mini(0x11, struct.pack("<f", 10.0)),
    ))

    _assert_refusal(
        data,
        SetField("env.fog_start", {"env": 0}, 90.0),
        "land",
        DuplicateTarget,
    )


def test_resolve_write_refuses_absent_field_without_mutation():
    data = wrapped_env_map(env_record_body())

    _assert_refusal(
        data,
        SetField("env.dome1_tilt", {"env": 0}, 12.0),
        "land",
        FieldAbsent,
    )


def _synthetic_multiple_row():
    row = ted_fields.REGISTRY["env.dome1_tilt"]
    root_placement = ted_fields.PlacementSpec(
        (("c", 0x00),),
        True,
        "test:root-properties",
        "OBSERVED",
    )
    return replace(row, name="test.multi", paths=(root_placement, row.paths[0]))


def _multiple_fixture():
    payload = struct.pack("<f", 12.0)
    return file(
        properties_chunk(mini(0x1D, payload)),
        wrapped_env_map(env_record_body(mini(0x1D, payload))),
    )


def test_resolve_single_classifies_synthetic_two_placement_row_as_multiple():
    view = _view(_multiple_fixture(), kind="land")

    result = _resolve_single(view, _synthetic_multiple_row(), None)

    assert result[0] == "multiple"
    assert len(result[1]) == 2


def test_resolve_write_maps_synthetic_multiple_to_ambiguous_without_mutation(
        monkeypatch):
    data = _multiple_fixture()
    monkeypatch.setitem(
        ted_fields.REGISTRY, "test.multi", _synthetic_multiple_row())

    _assert_refusal(
        data,
        SetField("test.multi", None, 15.0),
        "land",
        AmbiguousPlacement,
    )


def test_resolve_write_applicability_precedes_stored_codec_check_and_names_kind_flag():
    # env.wind_heading stays land-only after the q-series applicability
    # audit (no tprops on space maps), so it still exercises the
    # kind-mismatch refusal; env.dome1_tilt flipped to "both".
    invalid = b"\xff\xff\x80\x7f"
    data = wrapped_env_map(env_record_body(mini(0x2B, invalid)))

    error = _assert_refusal(
        data,
        SetField("env.wind_heading", {"env": 0}, 12.0),
        "space",
        FieldInapplicable,
    )
    assert "--kind" in error.message


def test_resolve_write_refuses_codec_invalid_stored_payload_without_mutation():
    invalid = b"\xff\xff\x80\x7f"
    data = wrapped_env_map(env_record_body(mini(0x1D, invalid)))

    _assert_refusal(
        data,
        SetField("env.dome1_tilt", {"env": 0}, 12.0),
        "land",
        CodecMismatch,
    )


def test_resolve_write_returns_frozen_placement_and_occurrence_without_mutation():
    payload = struct.pack("<f", 12.0)
    data = wrapped_env_map(env_record_body(mini(0x1D, payload)))
    view = _view(data, kind="land")
    before = view.ted.to_bytes()

    resolved = resolve_write(
        view,
        SetField("env.dome1_tilt", {"env": 0}, 15.0),
        "land",
    )

    assert isinstance(resolved, ResolvedWrite)
    assert resolved.placement == ted_fields.REGISTRY["env.dome1_tilt"].paths[0]
    assert resolved.occurrence["payload"] == payload
    with pytest.raises(AttributeError):
        resolved.placement = None
    assert view.ted.to_bytes() == before == data


@pytest.mark.parametrize(
    ("field_name", "target", "data", "tag", "state", "ambiguous_kind"),
    [
        ("object.position", None, object_map(
            object_record(1001, 0xAA, (1.0, 2.0, 3.0), (0.0, 0.0, 90.0)),
            object_record(1002, 0xBB, (4.0, 5.0, 6.0), (0.0, 0.0, 45.0))),
         "duplicate", "ambiguous", "duplicate-target"),
        ("terrain.water_bump_high", None,
         chunk(0x01, chunk(0x101, chunk(0x00, b"\xff"))),
         "degraded", "unknown", None),
        ("env.fog_start", {"env": 0}, wrapped_env_map(env_record_body(
            mini(0x11, struct.pack("<f", 80.0)),
            mini(0x11, struct.pack("<f", 10.0)))),
         "duplicate", "ambiguous", "duplicate-target"),
        ("env.dome1_tilt", {"env": 0}, wrapped_env_map(env_record_body()),
         "absent", "absent", None),
        ("env.dome1_tilt", {"env": 0}, wrapped_env_map(env_record_body(
            mini(0x1D, struct.pack("<f", 12.0)))),
         "one", "value", None),
        ("env.skydome_secondary", {"env": 0}, wrapped_env_map(env_record_body(
            mini(0x1A, b"\x00"))),
         "one", "unset", None),
        ("env.dome1_tilt", {"env": 0}, wrapped_env_map(env_record_body(
            mini(0x1D, b"\xff\xff\x80\x7f"))),
         "one", "ambiguous", "codec-invalid"),
    ],
    ids=("object-duplicate", "degraded", "duplicate", "absent", "value", "unset", "codec-invalid"),
)
def test_resolve_single_tag_matches_map_view_get_state(
        field_name, target, data, tag, state, ambiguous_kind):
    view = _view(data)
    row = ted_fields.REGISTRY[field_name]

    classification = _resolve_single(view, row, target)
    read = view.get(field_name, target)

    assert classification[0] == tag
    assert read.state == state
    assert read.ambiguous_kind == ambiguous_kind


def test_synthetic_multiple_tag_matches_map_view_get_state(monkeypatch):
    row = _synthetic_multiple_row()
    monkeypatch.setitem(ted_fields.REGISTRY, row.name, row)
    view = _view(_multiple_fixture())

    classification = _resolve_single(view, row, None)
    read = view.get(row.name, None)

    assert classification[0] == "multiple"
    assert read.state == "ambiguous"
    assert read.ambiguous_kind == "multiple-placements"


def _occurrence_path(*ids):
    return tuple(((kind, ident), 0) for kind, ident in ids)


def _node_at(ted, occurrence_path):
    nodes = ted.roots
    node = None
    for index, ((kind, ident), occurrence) in enumerate(occurrence_path):
        if kind == "c":
            matches = [candidate for candidate in nodes
                       if candidate.type_id == ident]
            node = matches[occurrence]
            nodes = (node.body.children
                     if isinstance(node.body, ChunkBody) else [])
        else:
            assert index == len(occurrence_path) - 1
            assert isinstance(node.body, MiniBody)
            matches = [candidate for candidate in node.body.minis
                       if candidate.mini_id == ident]
            node = matches[occurrence]
    return node


def _assert_sorted_disjoint(script):
    assert script == sorted(script, key=lambda entry: entry.start)
    assert all(left.end <= right.start
               for left, right in zip(script, script[1:]))


def _encode_planned_after(before, remaining_ops):
    """Apply planned operations to a fresh tree, then force a real re-encode."""
    tree = parse(before)
    for planned in remaining_ops:
        if isinstance(planned.op, DeleteObject):
            path = planned.resolved.occurrence["path"]
            parent = _node_at(tree, path[:-1])
            target = _node_at(tree, path)
            parent.body.children.remove(target)
            for write in planned.writes:
                path = write.resolved.occurrence["path"]
                parent = _node_at(tree, path[:-1])
                target = _node_at(tree, path)
                parent.body.children.remove(target)
            continue
        for write in planned.writes:
            target = _node_at(tree, write.resolved.occurrence["path"])
            target.payload = write.new_payload
    return tree.to_bytes(use_cache=False)


def test_plan_zero_ops_derives_empty_script():
    data = wrapped_env_map(env_record_body(
        mini(0x1D, struct.pack("<f", 12.0))))

    remaining, satisfied = plan_ops(data, [], "land")

    assert remaining == []
    assert satisfied == []
    assert derive_script(data, remaining) == []


def test_plan_already_satisfied_compares_encoded_quantized_payload_bytes():
    codec = ted_fields.REGISTRY["env.dome1_tilt"].codec
    payload = codec.encode(0.1)
    quantized_target = codec.decode(payload)
    data = wrapped_env_map(env_record_body(mini(0x1D, payload)))
    op = SetField("env.dome1_tilt", {"env": 0}, quantized_target)

    remaining, satisfied = plan_ops(data, [op], "land")

    assert remaining == []
    assert satisfied == [op]
    assert derive_script(data, remaining) == []


def test_satisfied_primary_with_stale_concomitant_is_planned_and_repaired(
        monkeypatch):
    base = ted_fields.REGISTRY["env.dome1_tilt"]
    row = replace(
        base,
        name="test.dome-pair",
        concomitants=({
            "path": base.paths[0].path,
            "mini_id": 0x1E,
            "encoding": "decoded",
            "note": "synthetic writable companion",
        },),
    )
    monkeypatch.setitem(ted_fields.REGISTRY, row.name, row)
    target = 12.0
    target_payload = row.codec.encode(target)
    stale_payload = row.codec.encode(7.0)
    data = wrapped_env_map(env_record_body(
        mini(0x1D, target_payload), mini(0x1E, stale_payload)))
    op = SetField(row.name, {"env": 0}, target)

    remaining, satisfied = plan_ops(data, [op], "land")
    script = derive_script(data, remaining)

    assert satisfied == []
    assert len(remaining) == 1
    assert len(remaining[0].writes) == 2
    companion_path = remaining[0].writes[1].resolved.occurrence["path"]
    tree = parse(data)
    companion = ted_format.mini_span(_node_at(tree, companion_path[:-1]),
                                     _node_at(tree, companion_path))
    replacement = next(entry for entry in script
                       if entry.start == companion.offset + 1)
    assert replacement.new_bytes == bytes((len(target_payload),)) + target_payload


def test_plan_refuses_duplicate_field_target_even_when_values_differ():
    data = wrapped_env_map(env_record_body(
        mini(0x1D, struct.pack("<f", 12.0))))

    with pytest.raises(ConflictingOps):
        plan_ops(data, [
            SetField("env.dome1_tilt", {"env": 0}, 15.0),
            SetField("env.dome1_tilt", {"env": 0}, 20.0),
        ], "land")


def test_plan_refuses_object_write_inside_deleted_record(monkeypatch):
    monkeypatch.setattr(ted_edit, "OBJECT_WRITES_VERIFIED", True)
    monkeypatch.setattr(ted_edit, "OBJECT_DELETE_VERIFIED", True)
    data = object_map(
        object_record(42, 0xAA, (1.0, 2.0, 3.0), (0.0, 0.0, 0.0)))

    with pytest.raises(ConflictingOps):
        plan_ops(data, [
            MoveObject(42, to=(7.0, 8.0, 9.0)),
            DeleteObject(42),
        ], "land")


def _one():
    return object_map(
        object_record(1001, 0xAA, (1.0, 2.0, 3.0), (0.0, 0.0, 90.0)))


def _delete_map(team=()):
    return object_map(
        object_record(1001, 0xAA, (1.0, 2.0, 3.0), (0.0, 0.0, 0.0)),
        object_record(1002, 0xBB, (4.0, 5.0, 6.0), (0.0, 0.0, 0.0)),
        team_entries=team,
    )


def test_delete_object_removes_record_and_keyed_team_entry(monkeypatch):
    monkeypatch.setattr(ted_edit, "OBJECT_DELETE_VERIFIED", True)
    data = _delete_map(team=(
        ted_fixtures.team_entry(1001), ted_fixtures.team_entry(1002)))

    remaining, _ = plan_ops(data, [DeleteObject(1001)], "land")
    script = derive_script(data, remaining)
    before_tree = parse(data)
    record_path = remaining[0].resolved.occurrence["path"]
    team_path = remaining[0].writes[0].resolved.occurrence["path"]
    record = _node_at(before_tree, record_path)
    team_entry = _node_at(before_tree, team_path)
    expected_ancestors = {
        _node_at(before_tree, record_path[:depth]).src_span.offset
        for depth in range(1, len(record_path))
    } | {
        _node_at(before_tree, team_path[:depth]).src_span.offset
        for depth in range(1, len(team_path))
    }

    assert {
        (entry.start, entry.end) for entry in script
        if isinstance(entry, Delete)
    } == {
        (record.src_span.offset,
         record.src_span.offset + record.src_span.length),
        (team_entry.src_span.offset,
         team_entry.src_span.offset + team_entry.src_span.length),
    }
    assert {
        entry.start - 4 for entry in script
        if isinstance(entry, Replace)
    } == expected_ancestors

    after, _ = apply_edits(data, [DeleteObject(1001)], kind="land")

    ids = [o.objectid for o in ted_objects.objects_roster(parse(after))]
    assert ids == [1002]
    assert ted_objects.team_entry_indices(parse(after), 1001) == []
    assert ted_objects.team_entry_indices(parse(after), 1002) != []


def test_delete_absent_team_table_is_zero_coupling(monkeypatch):
    monkeypatch.setattr(ted_edit, "OBJECT_DELETE_VERIFIED", True)

    after, _ = apply_edits(
        _delete_map(), [DeleteObject(1002)], kind="land")

    assert [o.objectid for o in ted_objects.objects_roster(parse(after))] == [1001]


def test_delete_refuses_present_but_opaque_team_table(monkeypatch):
    monkeypatch.setattr(ted_edit, "OBJECT_DELETE_VERIFIED", True)
    data = file(_delete_map(), chunk(0x02, b"\xAA\xAA\xAA\xAA\xAA"))
    root_02 = [root for root in parse(data).roots if root.type_id == 0x02]

    assert len(root_02) == 1
    assert not isinstance(root_02[0].body, ChunkBody)
    with pytest.raises(ObjectCouplingUndecodable):
        apply_edits(data, [DeleteObject(1001)], kind="land")


def test_delete_duplicate_team_entry_refuses():
    data = _delete_map(team=(
        ted_fixtures.team_entry(1001), ted_fixtures.team_entry(1001)))

    with pytest.raises(ObjectCouplingAmbiguous):
        apply_edits(data, [DeleteObject(1001)], kind="land")


def test_delete_missing_object_refuses_before_open_gate(monkeypatch):
    monkeypatch.setattr(ted_edit, "OBJECT_DELETE_VERIFIED", True)

    with pytest.raises(ObjectResolutionError, match="no object with OBJECTID 7777"):
        apply_edits(_delete_map(), [DeleteObject(7777)], kind="land")


@pytest.mark.parametrize(
    ("deleted", "expected_ids"),
    [
        (1002, [1001, 1003]),
        (1003, [1001, 1002]),
    ],
)
def test_delete_nonfirst_team_entry_preserves_keyed_roster(
        monkeypatch, deleted, expected_ids):
    monkeypatch.setattr(ted_edit, "OBJECT_DELETE_VERIFIED", True)
    data = object_map(
        object_record(1001, 0xAA, (1.0, 2.0, 3.0), (0.0, 0.0, 0.0)),
        object_record(1002, 0xBB, (4.0, 5.0, 6.0), (0.0, 0.0, 0.0)),
        object_record(1003, 0xCC, (7.0, 8.0, 9.0), (0.0, 0.0, 0.0)),
        team_entries=(
            ted_fixtures.team_entry(1001),
            ted_fixtures.team_entry(1002),
            ted_fixtures.team_entry(1003),
        ),
    )

    after, _ = apply_edits(data, [DeleteObject(deleted)], kind="land")
    roundtrip = parse(parse(after).to_bytes(use_cache=False))

    assert [obj.objectid for obj in ted_objects.objects_roster(roundtrip)] == expected_ids
    assert ted_objects.team_entry_indices(roundtrip, deleted) == []
    assert {
        objectid: ted_objects.team_entry_indices(roundtrip, objectid)
        for objectid in expected_ids
    } == {objectid: [index] for index, objectid in enumerate(expected_ids)}


def test_delete_undecodable_team_entry_refuses():
    malformed = chunk(0x0B, mini(0x0D, struct.pack("<I", 7)))
    data = _delete_map(team=(malformed,))

    with pytest.raises(ObjectCouplingUndecodable):
        apply_edits(data, [DeleteObject(1001)], kind="land")


def test_move_object_absolute_sets_position(monkeypatch):
    monkeypatch.setattr(ted_edit, "OBJECT_WRITES_VERIFIED", True)
    after, results = apply_edits(
        _one(), [MoveObject(1001, to=(7.0, 8.0, 9.0))], kind="land")
    roster = ted_objects.objects_roster(parse(after))
    assert roster[0].position == (7.0, 8.0, 9.0)
    assert results[0].status == "applied"


def test_move_object_relative_adds_delta(monkeypatch):
    monkeypatch.setattr(ted_edit, "OBJECT_WRITES_VERIFIED", True)
    after, _ = apply_edits(
        _one(), [MoveObject(1001, by=(1.0, 1.0, 1.0))], kind="land")
    assert ted_objects.objects_roster(parse(after))[0].position == (2.0, 3.0, 4.0)


def _record_mini_vec3(data, objectid, mini_id):
    for rec in ted_objects._object_records(parse(data)):
        minis = ted_objects._transform_minis(rec)
        if minis is None or ted_objects._u32(minis, 0x00) != objectid:
            continue
        for m in minis:
            if m.mini_id == mini_id:
                return struct.unpack("<3f", m.payload)
    return None


@pytest.mark.parametrize("relative", [False, True])
def test_s_move_space_transforms_identity_readback_and_reapply(relative):
    before = ted_fixtures.space_map(
        object_record(67669, 0xAA, (-271.0, -259.0, 0.0), (0.0, 0.0, 0.0)),
        object_record(40328, 0xBB, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        object_record(2763, 0xCC, (100.0, 200.0, -141.0), (0.0, 0.0, 0.0)),
        dims=(13000.0, 13000.0))
    snapshot = bytes(before)
    if relative:
        ops = [MoveObject(67669, by=(-1229.0, -2241.0, 0.0)),
               RotateObject(40328, by=(0.0, 0.0, 90.0)),
               MoveObject(2763, by=(0.0, 0.0, -259.0))]
    else:
        ops = [MoveObject(67669, to=(-1500.0, -2500.0, 0.0)),
               RotateObject(40328, to=(0.0, 0.0, 90.0)),
               MoveObject(2763, to=(100.0, 200.0, -400.0))]

    remaining, satisfied = plan_ops(before, ops, "space")
    assert satisfied == []
    assert [len(item.writes) for item in remaining] == [1, 2, 1]
    script = derive_script(before, remaining)
    after, results = apply_edits(before, ops, kind="space")
    verify_identity(before, after, script)
    verify_readback(before, after, remaining, script)
    assert before == snapshot
    assert len(after) == len(before)
    assert all(result.status == "applied" for result in results)
    roster = {obj.objectid: obj for obj in ted_objects.objects_roster(parse(after))}
    assert roster[67669].position == (-1500.0, -2500.0, 0.0)
    assert roster[2763].position == (100.0, 200.0, -400.0)
    assert roster[40328].rotation == (0.0, 0.0, 90.0)
    assert _record_mini_vec3(after, 40328, 0x12) == \
        _record_mini_vec3(after, 40328, 0x05) == (0.0, 0.0, 90.0)
    view = MapView(parse(after), kind="space")
    assert view.get("object.position", target={"objectid": 2763}).value == \
        (100.0, 200.0, -400.0)
    assert view.get("object.rotation", target={"objectid": 40328}).value == \
        (0.0, 0.0, 90.0)
    # Re-assert absolute targets, including after relative operations.
    again, results = apply_edits(after, [item.op for item in remaining], kind="space")
    assert again == after
    assert all(result.status == "applied(already-satisfied)" for result in results)


def test_s_move_space_rotation_repairs_stale_mirror_and_requires_it():
    record = object_record(40328, 0xBB, (0.0, 0.0, 0.0), (0.0, 0.0, 90.0),
                           rot_mirror=(0.0, 0.0, 30.0))
    before = ted_fixtures.space_map(record)
    op = RotateObject(40328, to=(0.0, 0.0, 90.0))
    after, results = apply_edits(before, [op], kind="space")
    assert results[0].status == "applied"
    assert _record_mini_vec3(after, 40328, 0x12) == (0.0, 0.0, 90.0)
    missing = ted_fixtures.space_map(object_record(
        40328, 0xBB, (0.0, 0.0, 0.0), (0.0, 0.0, 90.0), rot_mirror=None))
    with pytest.raises(FieldAbsent):
        apply_edits(missing, [op], kind="space")


@pytest.mark.parametrize("op", [MoveObject(1001, to=(7.0, 8.0, 9.0)),
                               RotateObject(1001, to=(0.0, 0.0, 90.0))])
def test_s_move_space_keeps_object_write_gate(monkeypatch, op):
    monkeypatch.setattr(ted_edit, "OBJECT_WRITES_VERIFIED", False)
    before = ted_fixtures.space_map(object_record(
        1001, 0xAA, (1.0, 2.0, 3.0), (0.0, 0.0, 0.0)))
    with pytest.raises(ObjectWriteBlocked):
        apply_edits(before, [op], kind="space")


def test_rotate_object_absolute_sets_rotation_and_display_mirror(monkeypatch):
    # The editor renders rotation from the 0x12 mirror, not 0x05 (render A/B
    # 2026-09-01), so a rotate write must update both minis together.
    monkeypatch.setattr(ted_edit, "OBJECT_WRITES_VERIFIED", True)
    after, _ = apply_edits(
        _one(), [RotateObject(1001, to=(0.0, 0.0, 180.0))], kind="land")
    assert ted_objects.objects_roster(parse(after))[0].rotation == (0.0, 0.0, 180.0)
    assert _record_mini_vec3(after, 1001, 0x12) == (0.0, 0.0, 180.0)


def test_rotate_object_repairs_stale_display_mirror(monkeypatch):
    # A record whose mirror already drifted from 0x05 gets both minis set to
    # the target value (mixed display/roster state is never left behind).
    monkeypatch.setattr(ted_edit, "OBJECT_WRITES_VERIFIED", True)
    data = object_map(object_record(
        1001, 0xAA, (1.0, 2.0, 3.0), (0.0, 0.0, 90.0),
        rot_mirror=(0.0, 0.0, 30.0)))
    after, _ = apply_edits(
        data, [RotateObject(1001, to=(0.0, 0.0, 180.0))], kind="land")
    assert _record_mini_vec3(after, 1001, 0x05) == (0.0, 0.0, 180.0)
    assert _record_mini_vec3(after, 1001, 0x12) == (0.0, 0.0, 180.0)


def test_rotate_object_refuses_when_display_mirror_absent(monkeypatch):
    monkeypatch.setattr(ted_edit, "OBJECT_WRITES_VERIFIED", True)
    data = object_map(object_record(
        1001, 0xAA, (1.0, 2.0, 3.0), (0.0, 0.0, 90.0), rot_mirror=None))
    with pytest.raises(FieldAbsent):
        apply_edits(data, [RotateObject(1001, to=(0.0, 0.0, 180.0))], kind="land")


def test_move_object_leaves_mini_0x15_alone(monkeypatch):
    # m:0x15 is NOT a position mirror in evolved maps (baseline holds
    # 0x15 != 0x04); display position follows 0x04 (render A/B 2026-09-01),
    # so a move must not touch 0x15.
    monkeypatch.setattr(ted_edit, "OBJECT_WRITES_VERIFIED", True)
    minis = (mini(0x00, struct.pack("<I", 1001))
             + mini(0x01, struct.pack("<I", 0xAA))
             + mini(0x04, struct.pack("<3f", 1.0, 2.0, 3.0))
             + mini(0x05, struct.pack("<3f", 0.0, 0.0, 90.0))
             + mini(0x12, struct.pack("<3f", 0.0, 0.0, 90.0))
             + mini(0x15, struct.pack("<3f", 111.0, 222.0, 333.0)))
    rec = chunk(0x44C,
                chunk(0x454, mini(0x00, b"\x00" * 8) + mini(0x01, b"\x00" * 8))
                + chunk(0x459, chunk(0x4B0, minis), container_bit=True),
                container_bit=True)
    data = object_map(rec)
    after, _ = apply_edits(
        data, [MoveObject(1001, to=(7.0, 8.0, 9.0))], kind="land")
    assert _record_mini_vec3(after, 1001, 0x04) == (7.0, 8.0, 9.0)
    assert _record_mini_vec3(after, 1001, 0x15) == (111.0, 222.0, 333.0)


def test_relative_move_requires_exactly_one_vector():
    with pytest.raises(ConstraintViolation):
        apply_edits(_one(), [MoveObject(1001)], kind="land")


def test_object_write_gate_mechanism_still_refuses_when_unverified(monkeypatch):
    monkeypatch.setattr(ted_edit, "OBJECT_WRITES_VERIFIED", False)
    with pytest.raises(ObjectWriteBlocked):
        apply_edits(
            _one(), [MoveObject(1001, to=(7.0, 8.0, 9.0))], kind="land")


def test_length_change_owns_mini_length_cell_and_every_ancestor_size_word():
    old_payload = b"SKY\x00"
    new_value = "A_MUCH_LONGER_SKY"
    data = wrapped_env_map(env_record_body(mini(0x19, old_payload)))
    op = SetField("env.skydome_primary", {"env": 0}, new_value)

    remaining, satisfied = plan_ops(data, [op], "land")
    script = derive_script(data, remaining)

    assert satisfied == []
    tree = parse(data)
    mini_path = remaining[0].resolved.occurrence["path"]
    mini_node = ted_format.mini_span(_node_at(tree, mini_path[:-1]), _node_at(tree, mini_path))
    assert any(entry.start == mini_node.offset + 1
               and entry.end == mini_node.offset + mini_node.length
               for entry in script)
    ancestor_paths = [
        _occurrence_path(("c", 0x01)),
        _occurrence_path(("c", 0x01), ("c", 0x100)),
        _occurrence_path(("c", 0x01), ("c", 0x100), ("c", 0x4)),
        _occurrence_path(
            ("c", 0x01), ("c", 0x100), ("c", 0x4), ("c", 0x6)),
    ]
    expected_size_cells = {
        _node_at(tree, path).src_span.offset + 4 for path in ancestor_paths
    }
    assert expected_size_cells <= {entry.start for entry in script}
    _assert_sorted_disjoint(script)


def test_two_length_changes_dedupe_shared_ancestors_with_aggregate_size():
    primary = b"A\x00"
    secondary = b"\x00"
    data = wrapped_env_map(env_record_body(
        mini(0x19, primary), mini(0x1A, secondary)))
    ops = [
        SetField("env.skydome_primary", {"env": 0}, "PRIMARY_LONG"),
        SetField("env.skydome_secondary", {"env": 0}, "SECONDARY_LONG"),
    ]

    remaining, _ = plan_ops(data, ops, "land")
    script = derive_script(data, remaining)

    tree = parse(data)
    root = tree.roots[0]
    root_entries = [entry for entry in script
                    if entry.start == root.src_span.offset + 4]
    delta = (len(ted_fields.asciiz.encode("PRIMARY_LONG")) - len(primary)
             + len(ted_fields.asciiz_or_unset.encode("SECONDARY_LONG"))
             - len(secondary))
    assert len(root_entries) == 1
    assert root_entries[0].new_bytes == struct.pack(
        "<I", (root.raw_size_word & 0x80000000)
        | ((root.raw_size_word & 0x7FFFFFFF) + delta))
    _assert_sorted_disjoint(script)


def test_unset_to_string_replace_owns_length_cell():
    data = wrapped_env_map(env_record_body(mini(0x1A, b"\x00")))
    op = SetField("env.skydome_secondary", {"env": 0}, "STARS")

    remaining, _ = plan_ops(data, [op], "land")
    script = derive_script(data, remaining)

    mini_path = remaining[0].resolved.occurrence["path"]
    tree = parse(data)
    mini_node = ted_format.mini_span(_node_at(tree, mini_path[:-1]),
                                     _node_at(tree, mini_path))
    payload = ted_fields.asciiz_or_unset.encode("STARS")
    entry = next(item for item in script
                 if item.start == mini_node.offset + 1)
    assert entry == Replace(
        mini_node.offset + 1,
        mini_node.offset + mini_node.length,
        bytes((len(payload),)) + payload,
    )


def test_delete_script_removes_whole_record_updates_ancestors_and_is_canonical():
    data = file(
        properties_chunk(mini(0x08, "MAP".encode("utf-16-le") + b"\x00\x00")),
        wrapped_env_map(env_record_body(mini(0x1D, struct.pack("<f", 12.0)))),
    )
    record_path = _occurrence_path(
        ("c", 0x01), ("c", 0x100), ("c", 0x4), ("c", 0x6))
    record = _node_at(parse(data), record_path)
    planned = PlannedOp(
        DeleteObject(42),
        ResolvedWrite(None, {"path": record_path, "payload": b""}),
        (),
    )

    script = derive_script(data, [planned])

    assert Delete(record.src_span.offset,
                  record.src_span.offset + record.src_span.length) in script
    assert sum(isinstance(entry, Delete) for entry in script) == 1
    assert sum(isinstance(entry, Replace) for entry in script) == 3
    _assert_sorted_disjoint(script)


def test_verify_identity_rejects_fault_injected_replace_without_mutation():
    before = wrapped_env_map(env_record_body(mini(0x19, b"SKY\x00")))
    remaining, _ = plan_ops(before, [
        SetField("env.skydome_primary", {"env": 0}, "LONGER_SKY"),
    ], "land")
    valid_script = derive_script(before, remaining)
    after = _encode_planned_after(before, remaining)
    replacement_index = next(
        index for index, entry in enumerate(valid_script)
        if isinstance(entry, Replace) and len(entry.new_bytes) != entry.end - entry.start
    )
    entry = valid_script[replacement_index]
    bad_bytes = bytes((entry.new_bytes[0] ^ 0x01,)) + entry.new_bytes[1:]
    faulty_script = list(valid_script)
    faulty_script[replacement_index] = replace(entry, new_bytes=bad_bytes)
    before_snapshot = bytes(before)
    after_snapshot = bytes(after)

    with pytest.raises(UnexpectedBytes):
        verify_identity(before, after, faulty_script)

    assert before == before_snapshot
    assert after == after_snapshot


def test_verify_identity_accepts_real_reencode_for_valid_nonempty_script():
    before = wrapped_env_map(env_record_body(mini(0x19, b"SKY\x00")))
    remaining, _ = plan_ops(before, [
        SetField("env.skydome_primary", {"env": 0}, "LONGER_SKY"),
    ], "land")
    script = derive_script(before, remaining)
    after = _encode_planned_after(before, remaining)

    verify_identity(before, after, script)


def test_verify_readback_rejects_encoder_noop_that_keeps_old_payload():
    before = wrapped_env_map(env_record_body(
        mini(0x1D, struct.pack("<f", 12.0))))
    remaining, _ = plan_ops(before, [
        SetField("env.dome1_tilt", {"env": 0}, 15.0),
    ], "land")
    script = derive_script(before, remaining)
    after = parse(before).to_bytes(use_cache=False)

    with pytest.raises(PostconditionFailed):
        verify_readback(before, after, remaining, script)


def test_env_edit_verify_readback_skips_object_roster(monkeypatch):
    def fail_if_called(_ted):
        raise AssertionError("pure env edit must not read the object roster")

    monkeypatch.setattr(ted_objects, "objects_roster", fail_if_called)
    before = wrapped_env_map(env_record_body(
        mini(0x1D, struct.pack("<f", 12.0))))

    after, results = apply_edits(before, [
        SetField("env.dome1_tilt", {"env": 0}, 15.0),
    ], kind="land")

    assert after != before
    assert results[0].status == "applied"


def test_verify_readback_requires_deleted_record_absent_from_reparsed_roster():
    before = wrapped_env_map(env_record_body(
        mini(0x1D, struct.pack("<f", 12.0))))
    record_path = _occurrence_path(
        ("c", 0x01), ("c", 0x100), ("c", 0x4), ("c", 0x6))
    planned = PlannedOp(
        DeleteObject(42),
        ResolvedWrite(None, {"path": record_path, "payload": b""}),
        (),
    )
    remaining = [planned]
    script = derive_script(before, remaining)
    after = _encode_planned_after(before, remaining)

    verify_readback(before, after, remaining, script)
    with pytest.raises(PostconditionFailed):
        verify_readback(before, before, remaining, script)


def test_verify_identity_zero_op_requires_exact_bytes():
    before = wrapped_env_map()

    verify_identity(before, before, [])
    with pytest.raises(UnexpectedBytes):
        verify_identity(before, before + b"\x00", [])


def _large_disjoint_script(entry_count):
    """A sorted disjoint script of non-empty spans, and its encoded after."""
    before = bytes(range(256)) * (entry_count // 8 + 1)
    script = []
    after = bytearray()
    cursor = 0
    for index in range(entry_count):
        start = 8 * index + 2
        end = start + 1 + index % 3
        after += before[cursor:start]
        if index % 4 == 3:
            script.append(Delete(start, end))
        else:
            new_bytes = bytes((index & 0xFF,)) * (index % 5)
            script.append(Replace(start, end, new_bytes))
            after += new_bytes
        cursor = end
    after += before[cursor:]
    return before, bytes(after), script


def test_after_offset_map_matches_entrywise_sum_for_any_script():
    import random

    def entrywise(script, offset):
        return offset + sum(ted_edit._script_delta(entry) for entry in script
                            if entry.end <= offset)

    rng = random.Random(313)
    for _ in range(200):
        script = []
        for _ in range(rng.randrange(0, 12)):
            start = rng.randrange(0, 60)
            end = start + rng.randrange(0, 6)
            if rng.random() < 0.3:
                script.append(Delete(start, end))
            else:
                script.append(Replace(start, end,
                                      b"x" * rng.randrange(0, 9)))
        after_offset = ted_edit._after_offset_map(script)
        for offset in range(0, 70):
            assert after_offset(offset) == entrywise(script, offset)


def test_verify_identity_computes_each_script_delta_once(monkeypatch):
    before, after, script = _large_disjoint_script(2000)
    calls = 0
    script_delta = ted_edit._script_delta

    def counting(entry):
        nonlocal calls
        calls += 1
        return script_delta(entry)

    monkeypatch.setattr(ted_edit, "_script_delta", counting)

    verify_identity(before, after, script)

    assert calls == len(script)


def test_verify_identity_large_script_still_names_the_faulty_replacement():
    before, after, script = _large_disjoint_script(2000)
    index = 1001
    entry = script[index]
    assert isinstance(entry, Replace) and entry.new_bytes
    faulty = list(script)
    faulty[index] = replace(entry, new_bytes=b"\xEE" * len(entry.new_bytes))

    with pytest.raises(UnexpectedBytes, match=(
            rf"replacement at before interval \[{entry.start}, "
            rf"{entry.end}\) differs from the planned bytes")):
        verify_identity(before, after, faulty)


def test_verify_readback_maps_downstream_degradation_offset_after_length_change():
    editable = wrapped_env_map(env_record_body(mini(0x19, b"SKY\x00")))
    degraded = chunk(0x01, chunk(0x101, chunk(0x00, b"\xff")))
    before = file(editable, degraded)
    remaining, _ = plan_ops(before, [
        SetField("env.skydome_primary", {"env": 0}, "MUCH_LONGER_SKY"),
    ], "land")
    script = derive_script(before, remaining)
    after = _encode_planned_after(before, remaining)
    before_degradations = parse(before).degradations
    after_degradations = parse(after).degradations

    assert before_degradations[0].path == after_degradations[0].path
    assert before_degradations[0].offset != after_degradations[0].offset
    delta = sum(
        len(entry.new_bytes) - (entry.end - entry.start)
        if isinstance(entry, Replace) else -(entry.end - entry.start)
        for entry in script
        if entry.end <= before_degradations[0].offset
    )
    assert after_degradations[0].offset == before_degradations[0].offset + delta
    verify_readback(before, after, remaining, script)


def test_verify_readback_rejects_genuinely_new_degradation():
    editable = wrapped_env_map(env_record_body(
        mini(0x1D, struct.pack("<f", 12.0))))
    healthy = wrapped_map()
    before = file(editable, healthy)
    remaining, _ = plan_ops(before, [
        SetField("env.dome1_tilt", {"env": 0}, 15.0),
    ], "land")
    script = derive_script(before, remaining)
    tree = parse(before)
    target = _node_at(
        tree, remaining[0].writes[0].resolved.occurrence["path"])
    target.payload = remaining[0].writes[0].new_payload
    terrain_props = tree.roots[1].body.children[0].body.children[0]
    terrain_props.body = RawBody(b"\xff")
    after = tree.to_bytes(use_cache=False)

    assert parse(before).degradations == []
    assert parse(after).degradations
    with pytest.raises(PostconditionFailed):
        verify_readback(before, after, remaining, script)


def test_apply_file_backup_preserves_original_and_suffixes_collision(tmp_path):
    original = wrapped_env_map(env_record_body(
        mini(0x1D, struct.pack("<f", 12.0))))
    path = tmp_path / "map.ted"
    path.write_bytes(original)
    fixed_now = lambda: "20260826T120000Z"

    first_results = apply_file(
        path,
        [SetField("env.dome1_tilt", {"env": 0}, 15.0)],
        kind="land",
        backup=True,
        _utcnow=fixed_now,
    )
    first_after = path.read_bytes()
    second_results = apply_file(
        path,
        [SetField("env.dome1_tilt", {"env": 0}, 20.0)],
        kind="land",
        backup=True,
        _utcnow=fixed_now,
    )

    assert first_results == [OpResult(
        field_name="env.dome1_tilt",
        target={"env": 0},
        status="applied",
    )]
    assert second_results[0].status == "applied"
    assert path.read_bytes() != first_after != original
    assert (tmp_path / "map.ted.20260826T120000Z.bak").read_bytes() == original
    assert (tmp_path / "map.ted.20260826T120000Z-1.bak").read_bytes() == first_after


def test_backup_failure_aborts_apply_and_removes_backup_temp(tmp_path, monkeypatch):
    import eaw_formats.ted_edit as ted_edit

    original = wrapped_env_map(env_record_body(
        mini(0x1D, struct.pack("<f", 12.0))))
    path = tmp_path / "map.ted"
    path.write_bytes(original)
    real_replace = ted_edit.os.replace

    def fail_backup_replace(source, destination):
        if str(destination).endswith(".bak"):
            raise OSError("injected backup replace failure")
        return real_replace(source, destination)

    monkeypatch.setattr(ted_edit.os, "replace", fail_backup_replace)

    with pytest.raises(BackupFailed):
        apply_file(
            path,
            [SetField("env.dome1_tilt", {"env": 0}, 15.0)],
            kind="land",
            backup=True,
            _utcnow=lambda: "20260826T120000Z",
        )

    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_install_failure_leaves_target_and_removes_temp(tmp_path, monkeypatch):
    import eaw_formats.ted_edit as ted_edit

    original = wrapped_env_map(env_record_body(
        mini(0x1D, struct.pack("<f", 12.0))))
    path = tmp_path / "map.ted"
    path.write_bytes(original)

    def fail_target_replace(source, destination):
        raise OSError("injected target replace failure")

    monkeypatch.setattr(ted_edit.os, "replace", fail_target_replace)

    with pytest.raises(InstallFailed):
        apply_file(
            path,
            [SetField("env.dome1_tilt", {"env": 0}, 15.0)],
            kind="land",
            backup=False,
        )

    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_idempotent_reapply_reports_satisfied_and_preserves_bytes(tmp_path):
    original = wrapped_env_map(env_record_body(
        mini(0x1D, struct.pack("<f", 12.0))))
    path = tmp_path / "map.ted"
    path.write_bytes(original)
    op = SetField("env.dome1_tilt", {"env": 0}, 15.0)

    assert apply_file(path, [op], kind="land", backup=False)[0].status == "applied"
    first_after = path.read_bytes()
    results = apply_file(path, [op], kind="land", backup=False)

    assert results == [OpResult(
        field_name="env.dome1_tilt",
        target={"env": 0},
        status="applied(already-satisfied)",
    )]
    assert path.read_bytes() == first_after


def test_refused_apply_file_never_writes_target_or_backup(tmp_path):
    # env.name stays read-only (no rename write path), so the apply must
    # refuse without touching disk.
    original = wrapped_env_map(env_record_body(
        mini(0x14, b"OLD_NAME\x00")))
    path = tmp_path / "map.ted"
    path.write_bytes(original)

    with pytest.raises(FieldReadOnly):
        apply_file(
            path,
            [SetField("env.name", {"env": 0}, "NEW_NAME")],
            kind="land",
            backup=True,
            _utcnow=lambda: "20260826T120000Z",
        )

    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_apply_edits_is_pure_for_nonempty_edit(tmp_path, monkeypatch):
    import eaw_formats.ted_edit as ted_edit

    before = wrapped_env_map(env_record_body(
        mini(0x1D, struct.pack("<f", 12.0))))

    def unexpected_tempfile(*args, **kwargs):
        raise AssertionError("pure apply_edits attempted to create a temp file")

    monkeypatch.setattr(ted_edit.tempfile, "mkstemp", unexpected_tempfile)

    after, results = apply_edits(before, [
        SetField("env.dome1_tilt", {"env": 0}, 15.0),
    ], kind="land")

    assert after != before
    assert results[0].status == "applied"
    assert list(tmp_path.iterdir()) == []


def test_apply_edits_zero_ops_return_exact_before_image():
    before = wrapped_env_map()

    after, results = apply_edits(before, [], kind="land")

    assert after is before
    assert results == []


def test_h_series_scene_scalars_round_trip():
    """The 2026-08-31 h-series promoted 10 Scene-panel scalars to read-write:
    sun intensity, the six sun/fill angles, two bloom fields, and the weather
    cutoff. Each is a single-site env-record write (captures
    pc_drive_h)."""
    before = wrapped_env_map(env_record_body(
        mini(0x05, struct.pack("<f", 0.0))   # sun_intensity
        + mini(0x08, struct.pack("<f", 0.0))  # sun_z (radians codec)
        + mini(0x0B, struct.pack("<f", 0.0))  # sun_tilt
        + mini(0x23, struct.pack("<f", 0.0))  # bloom_strength
        + mini(0x28, struct.pack("<f", 0.0))  # bloom_size
        + mini(0x24, struct.pack("<f", 0.0))  # weather_cutoff
    ))

    after, results = apply_edits(before, [
        SetField("env.sun_intensity", {"env": 0}, 0.5),
        SetField("env.sun_z", {"env": 0}, 60.0),
        SetField("env.sun_tilt", {"env": 0}, 22.0),
        SetField("env.bloom_strength", {"env": 0}, 0.8),
        SetField("env.bloom_size", {"env": 0}, 0.3),
        SetField("env.weather_cutoff", {"env": 0}, 0.4),
    ], kind="land")

    assert all(r.status == "applied" for r in results)
    view = MapView(parse(after), kind="land")
    assert view.get("env.sun_intensity").value == pytest.approx(0.5)
    # f32_radians rows accept/surface degrees.
    assert view.get("env.sun_z").value == pytest.approx(60.0, abs=1e-4)
    assert view.get("env.sun_tilt").value == pytest.approx(22.0, abs=1e-4)
    assert view.get("env.bloom_strength").value == pytest.approx(0.8)
    assert view.get("env.bloom_size").value == pytest.approx(0.3)
    assert view.get("env.weather_cutoff").value == pytest.approx(0.4)


def test_n_series_fill_intensities_round_trip():
    """The 2026-08-31 n-series promoted the two fill intensities: the editor's
    spins silently clamp typed values to [0, 0.5], which is why every earlier
    probe saw "no isolated site". Below-clamp commits are plain single-site
    env-record writes (m:0x06 / m:0x07, captures pc_drive_n); the
    CLI imposes no clamp (vanilla carries values up to 1.0)."""
    before = wrapped_env_map(env_record_body(
        mini(0x06, struct.pack("<f", 0.5))
        + mini(0x07, struct.pack("<f", 0.5))
    ))

    after, results = apply_edits(before, [
        SetField("env.fill1_intensity", {"env": 0}, 0.2),
        SetField("env.fill2_intensity", {"env": 0}, 0.9),
    ], kind="land")

    assert all(r.status == "applied" for r in results)
    view = MapView(parse(after), kind="land")
    assert view.get("env.fill1_intensity").value == pytest.approx(0.2)
    assert view.get("env.fill2_intensity").value == pytest.approx(0.9)


def test_o_series_water_sky_color_round_trip():
    """o-series 2026-08-31: the Water panel's Sky Color swatch (1160)
    writes env m:0x15 — the long-unexposed env.unknown_0x15 is the water
    sky color (vec3 RGB/255, isolated single site, no couplings)."""
    before = wrapped_env_map(env_record_body(
        mini(0x15, struct.pack("<fff", 0.3, 0.3, 0.7))))

    after, results = apply_edits(before, [
        SetField("env.water_sky_color", {"env": 0},
                 (70 / 255, 80 / 255, 90 / 255)),
    ], kind="land")

    assert all(r.status == "applied" for r in results)
    view = MapView(parse(after), kind="land")
    assert view.get("env.water_sky_color").value == pytest.approx(
        (70 / 255, 80 / 255, 90 / 255))


def _tprops_mini(data, mini_id):
    node = parse(data).find_all((("c", 0x01), ("c", 0x101), ("c", 0x00)))[0]
    for m in node.body.minis:
        if m.mini_id == mini_id:
            return m.payload
    return None


# Live-editor wind vectors from the i-series drives (pc_drive_i):
# the editor computes speed2*(cos,sin)(radians(heading)) with every step
# rounded to f32, and these captured payloads are its bit-exact output.
_VEC_H90_S30 = struct.pack("<fff", -1.3113416343912832e-06, 30.0, 0.0)
_VEC_H90_S12 = struct.pack("<fff", -5.245366310191457e-07, 12.0, 0.0)


def test_wind_speed_write_is_isolated():
    """wind_speed (0x2C) is a single-site write: the tprops vector and the
    cloud-size mirror stay byte-identical (i-series isolation drive)."""
    before = wind_env_map()

    after, results = apply_edits(before, [
        SetField("env.wind_speed", {"env": 0}, 7.5),
    ], kind="land")

    assert results[0].status == "applied"
    view = MapView(parse(after), kind="land")
    assert view.get("env.wind_speed").value == pytest.approx(7.5)
    assert _tprops_mini(after, 0x10) == _tprops_mini(before, 0x10)
    assert _tprops_mini(after, 0x0F) == _tprops_mini(before, 0x0F)


def test_wind_heading_write_derives_the_tprops_vector():
    """A heading write dual-writes the env mini and the tprops m:0x10 vector
    computed from the NEW heading and the CURRENT speed2 — bit-exact against
    the live editor's save at heading 90 / speed2 30."""
    before = wind_env_map(heading=0.0, speed2=30.0, vector=(30.0, 0.0, 0.0))

    after, results = apply_edits(before, [
        SetField("env.wind_heading", {"env": 0}, 90.0),
    ], kind="land")

    assert results[0].status == "applied"
    view = MapView(parse(after), kind="land")
    assert view.get("env.wind_heading").value == pytest.approx(90.0)
    assert _tprops_mini(after, 0x10) == _VEC_H90_S30


def test_wind_speed2_write_derives_with_current_heading():
    """A speed2 (Cloud Speed) write recomputes the vector from the CURRENT
    heading — bit-exact against the live editor at heading 90 / speed2 12."""
    before = wind_env_map(heading=90.0, speed2=30.0,
                          vector=struct.unpack("<fff", _VEC_H90_S30))

    after, results = apply_edits(before, [
        SetField("env.wind_speed2", {"env": 0}, 12.0),
    ], kind="land")

    assert results[0].status == "applied"
    view = MapView(parse(after), kind="land")
    assert view.get("env.wind_speed2").value == pytest.approx(12.0)
    assert _tprops_mini(after, 0x10) == _VEC_H90_S12


def test_wind_size_write_mirrors_into_tprops():
    """wind_size (Cloud Size) dual-writes a same-value mirror at tprops
    m:0xF (byte-identical i-series dual site; 172/172 corpus lockstep)."""
    before = wind_env_map(size=500.0, mirror=500.0)

    after, results = apply_edits(before, [
        SetField("env.wind_size", {"env": 0}, 150.0),
    ], kind="land")

    assert results[0].status == "applied"
    view = MapView(parse(after), kind="land")
    assert view.get("env.wind_size").value == pytest.approx(150.0)
    assert _tprops_mini(after, 0x0F) == struct.pack("<f", 150.0)


def test_wind_write_repairs_stale_vector():
    """Re-asserting the stored heading still repairs a drifted tprops vector
    (the plan is unsatisfied while any owned payload differs)."""
    before = wind_env_map(heading=0.0, speed2=30.0, vector=(999.0, 0.0, 0.0))

    after, results = apply_edits(before, [
        SetField("env.wind_heading", {"env": 0}, 0.0),
    ], kind="land")

    assert results[0].status == "applied"
    assert _tprops_mini(after, 0x10) == struct.pack("<fff", 30.0, 0.0, 0.0)


def test_wind_heading_and_speed2_conflict_in_one_edit():
    """heading and speed2 both derive the same tprops vector span; one edit
    set carrying both refuses deterministically."""
    before = wind_env_map()

    with pytest.raises(ConflictingOps, match="overlapping"):
        apply_edits(before, [
            SetField("env.wind_heading", {"env": 0}, 90.0),
            SetField("env.wind_speed2", {"env": 0}, 12.0),
        ], kind="land")


def test_wind_write_refuses_when_tprops_absent():
    before = wind_env_map(include_terrain=False)

    with pytest.raises(FieldAbsent):
        apply_edits(before, [
            SetField("env.wind_heading", {"env": 0}, 90.0)], kind="land")


def test_wind_write_refuses_on_bad_vector_length():
    before = wind_env_map(tprops_minis=(
        mini(0x0F, struct.pack("<f", 500.0))
        + mini(0x10, struct.pack("<ff", 30.0, 0.0))))  # 8 bytes, not vec3

    with pytest.raises(CodecMismatch):
        apply_edits(before, [
            SetField("env.wind_heading", {"env": 0}, 90.0)], kind="land")


def test_wind_size_write_refuses_when_mirror_absent():
    before = wind_env_map(tprops_minis=(
        mini(0x10, struct.pack("<fff", 30.0, 0.0, 0.0))))  # no m:0xF

    with pytest.raises(FieldAbsent):
        apply_edits(before, [
            SetField("env.wind_size", {"env": 0}, 150.0)], kind="land")


def _weather_map(weather=0, mask=1, mask_payload=None):
    if mask_payload is None:
        mask_payload = struct.pack("<I", mask)
    return ted_fixtures.file(
        properties_chunk(mini(0x04, mask_payload)),
        wrapped_env_map(env_record_body(
            mini(0x13, struct.pack("<I", weather)))),
    )


def _props_mask(data):
    node = parse(data).find_all(((("c", 0x00)),))[0]
    for m in node.body.minis:
        if m.mini_id == 0x04:
            return struct.unpack("<I", m.payload)[0]
    return None


def test_weather_write_derives_the_props_mask():
    """A weather write sets env m:0x13 AND rewrites the map-props mask
    c:0/m:0x04 to 1 << index — the j-series 2-site combo cycle."""
    before = _weather_map(weather=0, mask=1)

    after, results = apply_edits(before, [
        SetField("env.weather", {"env": 0}, "Snow"),
    ], kind="land")

    assert results[0].status == "applied"
    view = MapView(parse(after), kind="land")
    assert view.get("env.weather").value == "Snow"
    assert _props_mask(after) == 4


def test_weather_write_rewrites_multibit_mask_like_the_editor():
    """63/381 vanilla maps carry multi-bit supported-weather masks; the
    editor rewrites the mask to the current weather's single bit on every
    combo change, and the derived concomitant replicates that exactly —
    re-asserting the stored weather also repairs the mask."""
    before = _weather_map(weather=1, mask=0b11)  # Rain + Clear|Rain mask

    after, results = apply_edits(before, [
        SetField("env.weather", {"env": 0}, "Rain"),
    ], kind="land")

    assert results[0].status == "applied"
    assert _props_mask(after) == 2


def test_weather_write_refuses_when_mask_mini_absent():
    before = ted_fixtures.file(
        properties_chunk(mini(0x02, struct.pack("<I", 1))),  # no m:0x04
        wrapped_env_map(env_record_body(
            mini(0x13, struct.pack("<I", 0)))),
    )

    with pytest.raises(FieldAbsent):
        apply_edits(before, [
            SetField("env.weather", {"env": 0}, "Rain")], kind="land")


def test_weather_write_refuses_on_bad_mask_length():
    before = _weather_map(weather=0, mask_payload=b"\x01")  # 1 byte, not u32

    with pytest.raises(CodecMismatch):
        apply_edits(before, [
            SetField("env.weather", {"env": 0}, "Rain")], kind="land")


def test_weather_scenario_write_is_single_site():
    """k-series: a scenario change writes only env m:0x29 (asciiz +
    ancestor size words); the weather enum, props mask, and fog state are
    untouched."""
    before = ted_fixtures.file(
        properties_chunk(mini(0x04, struct.pack("<I", 1))),
        wrapped_env_map(env_record_body(
            mini(0x13, struct.pack("<I", 0))
            + mini(0x29, b"\x00"))),  # unset sentinel
    )

    after, results = apply_edits(before, [
        SetField("env.weather_scenario", {"env": 0}, "RAIN_CONSTANT"),
    ], kind="land")

    assert results[0].status == "applied"
    view = MapView(parse(after), kind="land")
    assert view.get("env.weather_scenario").value == "RAIN_CONSTANT"
    assert view.get("env.weather").value == "Clear"
    assert _props_mask(after) == 1


def test_cloud_texture_write_mirrors_into_tprops():
    """l-series: a cloud-texture write sets env m:0x2F AND the byte-identical
    terrain-props m:0x0E mirror — a length-changing dual asciiz write."""
    before = chunk(0x01,
        chunk(0x100, ted_fixtures.env_body(env_record_body(
            mini(0x2F, b"W_Clouds00.tga\x00"))))
        + chunk(0x101, chunk(0x00,
            mini(0x0E, b"W_Clouds00.tga\x00")
            + mini(29, b"WATER0.TGA\x00"))))

    after, results = apply_edits(before, [
        SetField("env.cloud_texture", {"env": 0}, "w_clouds01"),
    ], kind="land")

    assert results[0].status == "applied"
    view = MapView(parse(after), kind="land")
    assert view.get("env.cloud_texture").value == "w_clouds01"
    assert _tprops_mini(after, 0x0E) == b"w_clouds01\x00"


def test_cloud_texture_write_refuses_when_mirror_absent():
    before = chunk(0x01,
        chunk(0x100, ted_fixtures.env_body(env_record_body(
            mini(0x2F, b"W_Clouds00.tga\x00"))))
        + chunk(0x101, chunk(0x00, mini(29, b"WATER0.TGA\x00"))))  # no 0x0E

    with pytest.raises(FieldAbsent):
        apply_edits(before, [
            SetField("env.cloud_texture", {"env": 0}, "w_clouds01")],
            kind="land")


def test_wind_heading_write_refuses_when_speed2_source_absent():
    record = env_record_body(
        mini(0x2B, struct.pack("<f", 0.0)))  # heading only, no speed2
    before = chunk(0x01, chunk(0x100, ted_fixtures.env_body(record))
                   + chunk(0x101, chunk(0x00,
                       mini(0x0F, struct.pack("<f", 500.0))
                       + mini(0x10, struct.pack("<fff", 30.0, 0.0, 0.0)))))

    with pytest.raises(FieldAbsent):
        apply_edits(before, [
            SetField("env.wind_heading", {"env": 0}, 90.0)], kind="land")


def _fog_map(blob=None, enabled=1, start=1000.0, end=5000.0):
    return wrapped_env_map(env_record_body(
        mini(0x10, bytes((enabled,)))
        + mini(0x11, struct.pack("<f", start))
        + mini(0x12, struct.pack("<f", end))),
        global_37=blob if blob is not None else ted_fixtures.fog_blob(
            enabled=enabled, start=start, end=end))


def _fog_blob_payload(data):
    return parse(data).find_all(
        (("c", 0x01), ("c", 0x100), ("c", 0x02)))[0].body.payload


def test_fog_writes_couple_the_blob_cells():
    """The editor writes each fog control to the env mini AND the c:100/c:2
    fog-record TLV in lockstep (h-series 2-site drives); the CLI dual-writes
    via the raw-offset concomitant, preserving the blob's length."""
    before = _fog_map()

    after, results = apply_edits(before, [
        SetField("env.fog_enabled", {"env": 0}, 0),
        SetField("env.fog_start", {"env": 0}, 777.0),
        SetField("env.fog_end", {"env": 0}, 4321.0),
    ], kind="land")

    assert all(r.status == "applied" for r in results)
    view = MapView(parse(after), kind="land")
    assert view.get("env.fog_enabled").value == 0
    assert view.get("env.fog_start").value == pytest.approx(777.0)
    assert view.get("env.fog_end").value == pytest.approx(4321.0)
    blob = _fog_blob_payload(after)
    assert len(blob) == 37
    assert blob[24] == 0
    assert struct.unpack("<f", blob[27:31])[0] == pytest.approx(777.0)
    assert struct.unpack("<f", blob[33:37])[0] == pytest.approx(4321.0)


def test_fog_write_repairs_stale_blob_cell():
    """A vanilla map whose blob drifted from the env mini (74/381 in the
    corpus) gets both locations set to the written value."""
    before = _fog_map(blob=ted_fixtures.fog_blob(start=9999.0))

    remaining, satisfied = plan_ops(before, [
        SetField("env.fog_start", {"env": 0}, 1000.0)], "land")

    # primary mini already holds 1000.0, but the stale blob keeps the op live
    assert satisfied == []
    assert len(remaining) == 1
    assert len(remaining[0].writes) == 2
    after, results = apply_edits(before, [
        SetField("env.fog_start", {"env": 0}, 1000.0)], kind="land")
    assert results[0].status == "applied"
    blob = _fog_blob_payload(after)
    assert struct.unpack("<f", blob[27:31])[0] == pytest.approx(1000.0)


def test_fog_write_refuses_on_blob_layout_mismatch():
    """A blob whose TLV tag/length guard bytes do not match the corpus
    shape refuses cleanly instead of writing blind."""
    before = _fog_map(blob=ted_fixtures.fog_blob(start_tag=0x07))

    with pytest.raises(CodecMismatch):
        apply_edits(before, [
            SetField("env.fog_start", {"env": 0}, 777.0)], kind="land")


def test_fog_write_refuses_when_blob_chunk_absent():
    before = ted_fixtures.chunk(
        0x01, ted_fixtures.chunk(0x100, ted_fixtures.chunk(
            0x04, ted_fixtures.chunk(0x06, env_record_body(
                mini(0x11, struct.pack("<f", 1000.0))))
            + ted_fixtures.chunk(0x05, b""))))

    with pytest.raises(FieldAbsent):
        apply_edits(before, [
            SetField("env.fog_start", {"env": 0}, 777.0)], kind="land")


def test_fog_color_write_couples_the_blob_tag0_cell():
    """q-series 2026-09-01 (q2 space + q3 land micro-drive): the fog-color
    swatch dual-writes env m:0x0F AND the c:100/c:2 blob tag0 color cell in
    lockstep on both kinds, so env.fog_color carries the same raw-offset
    concomitant as the fog scalars (value at offset 10, guard 00 0C)."""
    before = wrapped_env_map(env_record_body(
        mini(0x0F, struct.pack("<fff", 1.0, 1.0, 1.0))),
        global_37=ted_fixtures.fog_blob())

    for kind in ("land", "space"):
        after, results = apply_edits(before, [
            SetField("env.fog_color", {"env": 0}, (0.2, 0.4, 0.6)),
        ], kind=kind)
        assert results[0].status == "applied", kind
        view = MapView(parse(after), kind=kind)
        assert view.get("env.fog_color").value == pytest.approx((0.2, 0.4, 0.6))
        blob = _fog_blob_payload(after)
        assert len(blob) == 37
        assert struct.unpack("<3f", bytes(blob[10:22])) == \
            pytest.approx((0.2, 0.4, 0.6))


def test_fog_color_write_refuses_on_blob_guard_mismatch():
    before = wrapped_env_map(env_record_body(
        mini(0x0F, struct.pack("<fff", 1.0, 1.0, 1.0))),
        global_37=b"\x00" * 37)  # zero header/guards, not the fog TLV shape

    with pytest.raises(CodecMismatch):
        apply_edits(before, [
            SetField("env.fog_color", {"env": 0}, (0.2, 0.4, 0.6)),
        ], kind="land")
