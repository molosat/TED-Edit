"""Family transactions: differential proof, readback, refusals and editor replay."""
import json
import math
import struct
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from eaw_formats import ted_edit as edit, ted_family_edit as families
from eaw_formats import ted_decals, ted_tracks, ted_hint_zones
from eaw_formats.ted_format import parse
from ted_fixtures import chunk, mini
from test_ted_decals import EDITOR_PAIR
from test_ted_tracks import track_bytes, PROPERTY_SLOTS, property_offset
from test_ted_hint_zones import properties, zone


DECAL = EDITOR_PAIR[:83]
UNKNOWN = chunk(0xfeed, b"opaque\xff", container_bit=True)
ZONE = zone(properties(7, "Alpha", [("Base", 2.0), ("Retreat", 3.0)]))
FLAGS = [name for name in vars(edit) if name.startswith(("DECAL_", "TRACK_", "HINT_ZONE_"))
         and name.endswith("VERIFIED")]


def image(*, d=None, t=None, z=None):
    if d is None:
        d = chunk(0x10, DECAL[8:] + mini(0xf0, b"keep\xff")) + UNKNOWN + EDITOR_PAIR[83:]
    if t is None:
        t = track_bytes(extras=True) + chunk(0xabc, b"raw") + track_bytes()
    if z is None:
        z = zone(properties(7, "Alpha", [("Base", 2.0), ("Retreat", 3.0)])
                 + mini(0xf1, b"keep\xff")) + chunk(0xabc, b"raw") + zone(properties(8, "Beta"))
    # Root suffix and a degraded sibling exercise mapped offsets after growth.
    return (chunk(1, chunk(0x101, chunk(6, d, container_bit=bool(d))
                          + chunk(9, t, container_bit=bool(t)))
                  + chunk(0x10B, z, container_bit=True), container_bit=True)
            + chunk(0x13, b"preview\xff", container_bit=True) + b"tail")


def read(raw, name):
    node = parse(raw).find_all(families.PATHS[name])[0]
    return families._read(node.body.payload, name)


def decal_expected(raw):
    return read(raw, "decals").decals[0].to_bytes()


@pytest.fixture
def enabled(monkeypatch):
    # Evidence-only overrides also exercise the unverified membership paths.
    for flag in FLAGS:
        monkeypatch.setattr(edit, flag, True)


CASES = [
    ("add_decal", lambda b: edit.AddDecal((10, 20, 99), picker=(3, 2))),
    ("decal_position", lambda b: edit.SetDecal(0, decal_expected(b), "position", (11, 22, 0))),
    ("decal_angle", lambda b: edit.SetDecal(0, decal_expected(b), "angle", 0.75)),
    ("decal_scale", lambda b: edit.SetDecal(0, decal_expected(b), "scale", (4, 5))),
    ("decal_intensity", lambda b: edit.SetDecal(0, decal_expected(b), "intensity", 0.5)),
    ("decal_render_mode", lambda b: edit.SetDecal(0, decal_expected(b), "render_mode", 4)),
    ("decal_picker", lambda b: edit.SetDecal(0, decal_expected(b), "picker", (2, 3))),
    ("delete_decal", lambda b: edit.DeleteDecal(0, decal_expected(b))),
    ("track_property", lambda b: edit.SetTrackProperty(0, "opacity", 0.75)),
    ("track_width", lambda b: edit.SetTrackWidth(0, 1, 54)),
    ("point_width", lambda b: edit.SetPointWidth(0, 1, 12)),
    ("move_point", lambda b: edit.MovePoint(0, 1, (9, 8, 7))),
    ("add_point", lambda b: edit.AddPoint(0, 1, (9, 8, 7), 12)),
    ("delete_point", lambda b: edit.DeletePoint(0, 1)),
    ("add_track", lambda b: edit.AddTrack(track_bytes(extras=True))),
    ("delete_track", lambda b: edit.DeleteTrack(0)),
    ("zone_name", lambda b: edit.SetZoneName(7, "Longer name")),
    ("add_hint", lambda b: edit.AddHint(7, "High_Ground", 7.25)),
    ("remove_hint", lambda b: edit.RemoveHint(7, "Base")),
    ("hint_value", lambda b: edit.SetHintValue(7, "Base", 7.25)),
    ("hint_token", lambda b: edit.SetHintToken(7, "Base", "Base_Entry")),
]


@pytest.mark.parametrize("label,make", CASES, ids=[c[0] for c in CASES])
def test_success_identity_readback_and_unknown_preservation(label, make, enabled):
    before = image()
    op = make(before)
    with pytest.raises(FrozenInstanceError):
        op.extra = 0
    plans, satisfied = edit.plan_ops(before, [op], "land")
    assert len(plans) == 1 and not satisfied
    script = edit.derive_script(before, plans)
    after, results = edit.apply_edits(before, [op], "land")
    edit.verify_identity(before, after, script)
    edit.verify_readback(before, after, plans, script)
    assert results[0].status == "applied"
    assert results[0].field_name == type(op).__name__
    name = families.family(op)
    original = read(before, name)
    actual = read(after, name)
    # Every non-target record, including unknown chunks, survives in wire order.
    if label.startswith("add_") and label in ("add_decal", "add_track"):
        assert [c.to_bytes() for c in actual.chunks[:-1]] == [c.to_bytes() for c in original.chunks]
    else:
        assert [c.to_bytes() for c in actual.chunks[-2:]] == [c.to_bytes() for c in original.chunks[-2:]]
    if label not in ("delete_decal", "delete_track"):
        marker = b"keep\xff" if name != "tracks" else b"width extra"
        assert marker in actual.to_bytes()
    # Script authority is limited to family size/payload + ancestor size words.
    ted = parse(before)
    node, ancestors, _ = edit._locate_occurrence(ted, plans[0].resolved.occurrence["path"])
    allowed = {(node.src_span.offset + 4, node.src_span.offset + node.src_span.length)}
    allowed.update((a.src_span.offset + 4, a.src_span.offset + 8) for a in ancestors)
    assert {(s.start, s.end) for s in script} <= allowed


@pytest.mark.parametrize("label,make", CASES, ids=[c[0] for c in CASES])
def test_exact_flag_false_reason(label, make, monkeypatch):
    before = image()
    op = make(before)
    flag = families._flag(op)
    monkeypatch.setattr(edit, flag, False)
    with pytest.raises(edit.TedEditError) as error:
        edit.apply_edits(before, [op], "land")
    assert error.value.reason == flag + "Blocked"
    assert flag in error.value.message


@pytest.mark.parametrize("label,make", CASES, ids=[c[0] for c in CASES])
@pytest.mark.parametrize("kind", ["space", "Unknown"])
def test_land_only(label, make, kind, enabled):
    before = image()
    with pytest.raises(edit.FieldInapplicable):
        edit.apply_edits(before, [make(before)], kind)


@pytest.mark.parametrize("label,make", CASES, ids=[c[0] for c in CASES])
def test_bad_targets_are_classed(label, make, enabled):
    before = image()
    op = make(before)
    if isinstance(op, edit.AddDecal):
        # Add has a family target, no existing-record target.
        before = chunk(1, chunk(0x101, chunk(9, b"")))
        expected = edit.FieldAbsent
    elif isinstance(op, edit.AddTrack):
        op = replace(op, record=track_bytes() + track_bytes())
        expected = edit.ConstraintViolation
    elif isinstance(op, families.DECAL_OPS):
        op = replace(op, decal_index=99)
        expected = edit.FamilyResolutionError
    elif isinstance(op, families.TRACK_OPS):
        op = replace(op, track_index=99)
        expected = edit.FamilyResolutionError
    else:
        op = replace(op, zone_id=99)
        expected = edit.FamilyResolutionError
    with pytest.raises(expected):
        edit.apply_edits(before, [op], "land")


@pytest.mark.parametrize("op", [edit.MovePoint(0, -1, (1, 2, 3)),
    edit.SetPointWidth(0, True, 1), edit.SetTrackWidth(0, 3, 1),
    edit.AddPoint(0, 4, (1, 2, 3), 1), edit.DeletePoint(0, -1)])
def test_bad_point_targets(op, enabled):
    with pytest.raises((edit.FamilyResolutionError, edit.ConstraintViolation)):
        edit.apply_edits(image(), [op], "land")


@pytest.mark.parametrize("op", [edit.RemoveHint(7, "absent"),
    edit.SetHintValue(7, "absent", 1), edit.SetHintToken(7, "absent", "Base_Entry")])
def test_missing_hint_targets(op, enabled):
    with pytest.raises(edit.FamilyResolutionError):
        edit.apply_edits(image(), [op], "land")


@pytest.mark.parametrize("op", [edit.AddHint(7, "Base"), edit.SetHintToken(7, "Base", "Retreat")])
def test_duplicate_hint_refusal(op, enabled):
    with pytest.raises(edit.DuplicateTarget):
        edit.apply_edits(image(), [op], "land")


def test_hint_token_replace_preserves_weight_count_and_other_pair(enabled):
    before = image()
    after, _ = edit.apply_edits(before, [edit.SetHintToken(7, "Base", "Base_Entry")], "land")
    target = read(after, "zones").zones[0]
    assert target.hints == [ted_hint_zones.Hint("Retreat", 3.0), ted_hint_zones.Hint("Base_Entry", 2.0)]
    assert target.hint_count == 2
    again, results = edit.apply_edits(after, [edit.SetHintToken(7, "Base_Entry", "Base_Entry")], "land")
    assert again == after and results[0].status == "applied(already-satisfied)"


@pytest.mark.parametrize("op", [edit.AddHint(7, "bad\0token"),
    edit.SetHintValue(7, "Base", math.nan), edit.SetZoneName(7, "x" * 255),
    edit.SetHintToken(7, "Base", "bad\0token"), edit.MovePoint(0, 0, (1, 2)),
    edit.AddPoint(0, 0, (1, 2, math.inf), 1), edit.SetTrackWidth(0, 0, 1e100)])
def test_invalid_values(op, enabled):
    with pytest.raises(edit.ConstraintViolation):
        edit.apply_edits(image(), [op], "land")


def test_stale_decal_content_check(enabled):
    with pytest.raises(edit.FamilyResolutionError):
        edit.apply_edits(image(), [edit.DeleteDecal(0, DECAL)], "land")


@pytest.mark.parametrize("name", ["decals", "tracks", "zones"])
def test_missing_duplicate_and_malformed_family_chunks(name, enabled):
    op = {"decals": edit.AddDecal((1, 2, 3)), "tracks": edit.AddTrack(track_bytes()),
          "zones": edit.SetZoneName(7, "Changed")}[name]
    leaf = families.PATHS[name][-1][1]
    def wrapped(body):
        return chunk(1, chunk(0x101, body) if name != "zones" else body)
    for body, error in [(b"", edit.FieldAbsent), (chunk(leaf, b"") * 2, edit.DuplicateTarget),
                        (chunk(leaf, b"truncated"), edit.CodecMismatch)]:
        with pytest.raises(error):
            edit.apply_edits(wrapped(body), [op], "land")


def test_duplicate_zone_id_and_hint_shape(enabled):
    for payload, error in [(ZONE + ZONE, edit.DuplicateTarget),
                          (zone(properties(7, "bad", [("Base", 0), ("Base", 1)])), edit.DuplicateTarget),
                          (ZONE.replace(mini(4, struct.pack("<I", 2)), mini(4, struct.pack("<I", 99))), edit.CodecMismatch)]:
        with pytest.raises(error):
            edit.apply_edits(image(z=payload), [edit.SetHintValue(7, "Base", 7)], "land")


@pytest.mark.parametrize("ops", [
    [edit.SetPointWidth(0, 0, 1), edit.SetTrackWidth(0, 1, 2)],
    [edit.DeleteTrack(0), edit.MovePoint(0, 0, (1, 2, 3))],
    [edit.AddPoint(0, 0, (1, 2, 3), 1), edit.DeletePoint(0, 1)],
    [edit.AddHint(7, "High_Ground"), edit.RemoveHint(7, "Base")],
    [edit.SetHintValue(7, "Base", 4), edit.SetHintValue(7, "Base", 5)],
    [edit.DeleteTrack(0), edit.DeleteTrack(0)],
    [edit.SetHintToken(7, "Base", "Base_Entry"), edit.SetHintValue(7, "Base", 5)],
])
def test_conflicting_ops(ops, enabled):
    with pytest.raises(edit.ConflictingOps):
        edit.apply_edits(image(), ops, "land")


def test_batch_before_image_identity_disjoint_edits_and_membership(enabled):
    before = image()
    expected = decal_expected(before)
    after, _ = edit.apply_edits(before, [
        edit.SetDecal(0, expected, "scale", (7, 8)),
        edit.SetDecal(0, expected, "position", (1, 2, 0)),
        edit.DeleteTrack(0), edit.SetPointWidth(1, 1, 12),
        edit.SetHintValue(7, "Base", 4), edit.SetHintValue(7, "Retreat", 5),
    ], "land")
    assert read(after, "decals").decals[0].scale == (7, 8)
    assert read(after, "tracks").tracks[0].widths == [66, 12, 78]
    assert [h.value for h in read(after, "zones").zones[0].hints] == [4, 5]


def test_empty_family_growth_and_final_delete(enabled):
    before = image(d=b"", t=b"")
    after, _ = edit.apply_edits(before, [edit.AddDecal((1, 2, 99)), edit.AddTrack(track_bytes())], "land")
    assert read(after, "decals").decals[0].position == (1, 2, 0)
    restored, _ = edit.apply_edits(after, [edit.DeleteDecal(0, decal_expected(after)), edit.DeleteTrack(0)], "land")
    assert restored == before


def test_mixed_registry_and_family_batch(enabled):
    before = chunk(0, mini(8, "Original".encode("utf-16le") + b"\0\0")) + image()
    after, results = edit.apply_edits(before, [edit.SetField("map.name", None, "Longer Name"),
        edit.AddHint(7, "High_Ground"), edit.AddDecal((1, 2, 0))], "land")
    assert len(results) == 3
    assert read(after, "zones").zones[0].hint_count == 3


def test_faults_fail_identity_readback_or_structural_gate(enabled, monkeypatch):
    before = image()
    op = edit.SetHintValue(7, "Base", 7.25)
    plans, _ = edit.plan_ops(before, [op], "land")
    after, _ = edit.apply_edits(before, [op], "land")
    with pytest.raises(edit.UnexpectedBytes):
        edit.verify_identity(before, after[:-1] + b"!", edit.derive_script(before, plans))
    with pytest.raises(edit.PostconditionFailed):
        edit.verify_readback(before, before, plans, [])
    # A writer must not damage untargeted records inside its family envelope.
    saved = ted_decals.write_decals
    def corrupt(ted, collection):
        saved(ted, collection)
        node = ted.find_all(families.PATHS["decals"])[0]
        node.body.payload = node.body.payload.replace(b"opaque\xff", b"damage\xff")
    monkeypatch.setattr(ted_decals, "write_decals", corrupt)
    # Planner independently freezes the record roster, not the writer's output.
    with pytest.raises(edit.UnexpectedBytes):
        edit.apply_edits(before, [edit.AddDecal((1, 2, 0))], "land")
    from eaw_formats import ted_populate
    def refuse(*args):
        raise ted_populate.PopulateRefusal("kernel-gate", "injected")
    monkeypatch.setattr(ted_populate, "kernel_gate", refuse)
    with pytest.raises(edit.PostconditionFailed, match="structural kernel gate"):
        edit.apply_edits(before, [op], "land")


VECTORS = json.loads((Path(__file__).parent / "data/ted_family_gesture_vectors.json").read_text())


def test_recorded_editor_decal_drag_and_delete_replay():
    raw = bytes.fromhex(VECTORS["decals"]["b_placed_EF"])
    dragged = bytes.fromhex(VECTORS["decals"]["b_drag_E"])
    deleted = bytes.fromhex(VECTORS["decals"]["b_del_undo_redo"])
    before = image(d=raw)
    target = ted_decals.parse_decals(dragged).decals[0].position
    after, _ = edit.apply_edits(before, [edit.SetDecal(0, decal_expected(before), "position", target)], "land")
    assert after == image(d=dragged)
    records = read(after, "decals").decals
    after, _ = edit.apply_edits(after, [edit.DeleteDecal(1, records[1].to_bytes())], "land")
    assert after == image(d=deleted)


def test_recorded_editor_decal_placement_replay_and_picker_bounds():
    first = ted_decals.parse_decals(DECAL).decals[0]
    before = image(d=b"")
    after, _ = edit.apply_edits(before, [edit.AddDecal(first.position, picker=first.picker)], "land")
    assert after == image(d=DECAL)
    # Pass12's second placement was out of atlas bounds (pass14 section 1).
    with pytest.raises(edit.ConstraintViolation, match="4x4"):
        edit.apply_edits(before, [edit.AddDecal((1, 2, 0), picker=(1, 4))], "land")


def test_recorded_editor_hint_gesture_replay():
    assert ted_hint_zones.editor_hint_order(["Chokepoint", "High_Ground"]) == ["Chokepoint", "High_Ground"]
    heads = {k: bytes.fromhex(v) for k, v in VECTORS["hints"].items()}
    before = image(z=zone(heads["warm1"]))
    zone_id = read(before, "zones").zones[0].zone_id
    for name, op in [("h1_addhint", edit.AddHint(zone_id, "Chokepoint")),
                     ("h1_value", edit.SetHintValue(zone_id, "Chokepoint", 7.25)),
                     ("h2_addhint", edit.AddHint(zone_id, "High_Ground")),
                     ("h2_value", edit.SetHintValue(zone_id, "High_Ground", 3.5))]:
        before, _ = edit.apply_edits(before, [op], "land")
        assert before == image(z=zone(heads[name]))


@pytest.mark.parametrize("property_name,slot", list(PROPERTY_SLOTS.items()))
def test_all_track_property_operations_only_change_owned_scalar(property_name, slot, enabled):
    before = image()
    value = True if property_name.startswith("clamp") else 1 if property_name in ("segment_width", "track_type") else 0.5
    after, _ = edit.apply_edits(before, [edit.SetTrackProperty(0, property_name, value)], "land")
    raw = bytearray(track_bytes(extras=True))
    offset = property_offset(raw, *slot[:3])
    encoded = struct.pack("<" + slot[3], value)
    raw[offset:offset + len(encoded)] = encoded
    assert after == image(t=bytes(raw) + chunk(0xabc, b"raw") + track_bytes())


def test_codec_noop_and_unowned_mini_mutation_refuse(enabled, monkeypatch):
    before = image()
    monkeypatch.setattr(ted_tracks.Track, "move_point", lambda *args: None)
    with pytest.raises(edit.PostconditionFailed):
        edit.apply_edits(before, [edit.MovePoint(0, 0, (1, 2, 3))], "land")
    original = ted_tracks.Track.set_property
    def corrupt(record, name, value):
        original(record, name, value)
        record.chunks[0].minis[-1].payload = b"damaged unknown mini"
    monkeypatch.setattr(ted_tracks.Track, "set_property", corrupt)
    with pytest.raises(edit.UnexpectedBytes, match="unowned target-record"):
        edit.apply_edits(before, [edit.SetTrackProperty(0, "opacity", 0.75)], "land")


def test_readback_refuses_untouched_record_and_unknown_content_corruption(enabled):
    before = image()
    op = edit.SetHintValue(7, "Base", 7.25)
    plans, _ = edit.plan_ops(before, [op], "land")
    after, _ = edit.apply_edits(before, [op], "land")
    for corrupted in (after.replace(b"Beta\0", b"Oops\0"),
                      after.replace(b"keep\xff", b"gone\xff")):
        with pytest.raises(edit.PostconditionFailed):
            edit.verify_readback(before, corrupted, plans, [])


@pytest.mark.parametrize("name", ["decals", "tracks", "zones"])
def test_unowned_nonfinite_float_bits_preserved(name, enabled):
    nan = struct.pack("<I", 0x7f800001)
    if name == "decals":
        raw = image(d=DECAL.replace(mini(4, struct.pack("<f", 0)), mini(4, nan)))
        op = edit.SetDecal(0, decal_expected(raw), "position", (1, 2, 0))
    elif name == "tracks":
        original = track_bytes(extras=True)
        payload = original.replace(mini(8, struct.pack("<f", 66)), mini(8, nan))
        raw = image(t=payload)
        op = edit.AddPoint(0, 1, (1, 2, 3), 10)
    else:
        payload = ZONE.replace(mini(9, struct.pack("<f", 2)), mini(9, nan))
        raw = image(z=payload)
        op = edit.SetHintToken(7, "Base", "Base_Entry")
    after, _ = edit.apply_edits(raw, [op], "land")
    assert nan in read(after, name).to_bytes()


def test_malformed_stored_track_shape_is_codec_refusal(enabled):
    damaged = track_bytes().replace(mini(6, struct.pack("<I", 3)), mini(6, struct.pack("<I", 2)))
    with pytest.raises(edit.CodecMismatch):
        edit.apply_edits(image(t=damaged), [edit.DeletePoint(0, 0)], "land")


def test_coincident_point_deletion_removes_the_addressed_occurrence(enabled):
    raw = track_bytes().replace(mini(7, struct.pack("<3f", 120, 240, 3.5)),
                               mini(7, struct.pack("<3f", 100, 200, 0)))
    after, _ = edit.apply_edits(image(t=raw), [edit.DeletePoint(0, 1)], "land")
    assert read(after, "tracks").tracks[0].widths == [66, 78]
    assert read(after, "tracks").tracks[0].points == [(100, 200, 0), (-50, 300, -2)]


def test_river_only_property_and_read_only_properties(enabled):
    river = ted_tracks.parse_tracks(track_bytes())
    river.tracks[0].set_property("track_type", "road")
    with pytest.raises(edit.FieldInapplicable):
        edit.apply_edits(image(t=river.to_bytes()), [edit.SetTrackProperty(0, "z_adjust", 10)], "land")
    for name in ("spacing", "display_flags", "point_count", "edge_middle", "texture"):
        with pytest.raises(edit.ConstraintViolation):
            edit.apply_edits(image(), [edit.SetTrackProperty(0, name, 1)], "land")


def test_family_below_degraded_ancestor_refuses(enabled):
    damaged = chunk(1, chunk(0x101, b"bad children"))
    with pytest.raises(edit.DegradedRegion):
        edit.apply_edits(damaged, [edit.AddDecal((1, 2, 0))], "land")


def test_family_below_duplicate_ancestors_refuses(enabled):
    before = chunk(1, chunk(0x101, b"")) + image()
    with pytest.raises(edit.DuplicateTarget, match="ancestor"):
        edit.apply_edits(before, [edit.AddDecal((1, 2, 0))], "land")


def test_duplicate_decal_field_refuses(enabled):
    payload = chunk(0x10, DECAL[8:] + mini(3, struct.pack("<3f", 1, 2, 0)))
    before = image(d=payload)
    with pytest.raises(edit.DuplicateTarget):
        edit.apply_edits(before, [edit.SetDecal(0, decal_expected(before), "position", (3, 4, 0))], "land")


def test_unknown_only_decal_chunk_retains_unknown_record_and_empty_flag(enabled):
    before = image(d=UNKNOWN)
    grown, _ = edit.apply_edits(before, [edit.AddDecal((1, 2, 0))], "land")
    after, _ = edit.apply_edits(grown, [edit.DeleteDecal(0, decal_expected(grown))], "land")
    # The established decal writer clears bit 31 when no known decals remain.
    assert read(after, "decals").to_bytes() == UNKNOWN
    assert parse(after).find_all(families.PATHS["decals"])[0].raw_size_word == len(UNKNOWN)


def test_family_apply_file_uses_atomic_install_and_preserves_backup(tmp_path, monkeypatch):
    target = tmp_path / "family.ted"
    before = image(d=b"")
    target.write_bytes(before)
    result = edit.apply_file(target, [edit.AddDecal((1, 2, 0))], kind="land", backup=True,
                             _utcnow=lambda: "family-test")
    assert result[0].status == "applied"
    assert target.with_name("family.ted.family-test.bak").read_bytes() == before
    assert read(target.read_bytes(), "decals").decals[0].position == (1, 2, 0)
    # A gated family op cannot reach backup creation or replacement.
    monkeypatch.setattr(edit, "TRACK_MEMBERSHIP_WRITES_VERIFIED", False)
    installed = target.read_bytes()
    with pytest.raises(edit.TRACK_MEMBERSHIP_WRITES_VERIFIEDBlocked):
        edit.apply_file(target, [edit.DeleteTrack(0)], kind="land", backup=True)
    assert target.read_bytes() == installed
    assert sorted(p.name for p in tmp_path.iterdir()) == ["family.ted", "family.ted.family-test.bak"]


@pytest.mark.parametrize("label,make", CASES, ids=[c[0] for c in CASES])
def test_family_wave_production_flags(label, make):
    before = image()
    op = make(before)
    flag = families._flag(op)
    if isinstance(op, (edit.AddTrack, edit.DeleteTrack)):
        assert flag == "TRACK_MEMBERSHIP_WRITES_VERIFIED"
    elif isinstance(op, families.TRACK_OPS):
        assert flag == "TRACK_WRITES_VERIFIED"  # original import still works
    assert getattr(edit, flag) is True
    _, results = edit.apply_edits(before, [op], "land")
    assert results[0].status == "applied"


def test_track_membership_refusal_keeps_original_track_class(monkeypatch):
    before = image()
    monkeypatch.setattr(edit, "TRACK_MEMBERSHIP_WRITES_VERIFIED", False)
    with pytest.raises(edit.TRACK_MEMBERSHIP_WRITES_VERIFIEDBlocked) as error:
        edit.apply_edits(before, [edit.DeleteTrack(0)], "land")
    assert isinstance(error.value, edit.TRACK_WRITES_VERIFIEDBlocked)


@pytest.mark.parametrize("tokens,op,expected", [
    (["Chokepoint"], edit.AddHint(7, "Ambush", 7.25), ["Ambush", "Chokepoint"]),
    (["Chokepoint", "Ambush", "Base"], edit.RemoveHint(7, "Base"), ["Ambush", "Chokepoint"]),
    (["Base", "Chokepoint", "Retreat"], edit.SetHintToken(7, "Base", "Ambush"),
     ["Ambush", "Chokepoint", "Retreat"]),
])
def test_hint_reordering_mapping_count_and_differential(tokens, op, expected):
    hints = [(token, float(i + 1)) for i, token in enumerate(tokens)]
    body = properties(7, "Alpha", hints)
    # Unknown content between token/value slots must survive canonicalization.
    body = body.replace(mini(9, struct.pack("<f", 1)),
                        mini(0xf3, b"between") + mini(9, struct.pack("<f", 1)))
    before = image(z=zone(body))
    plans, _ = edit.plan_ops(before, [op], "land")
    after, _ = edit.apply_edits(before, [op], "land")
    script = edit.derive_script(before, plans)
    edit.verify_identity(before, after, script)
    edit.verify_readback(before, after, plans, script)
    target = read(after, "zones").zones[0]
    mapping = dict(hints)
    if isinstance(op, edit.AddHint):
        mapping[op.token] = op.value
    elif isinstance(op, edit.RemoveHint):
        del mapping[op.token]
    else:
        mapping[op.to] = mapping.pop(op.token)
    assert [h.token for h in target.hints] == expected
    assert {h.token: h.value for h in target.hints} == mapping
    assert target.hint_count == len(mapping)
    assert mini(0xf3, b"between") in target.to_bytes()


@pytest.mark.parametrize("fault", ["order", "values"])
def test_hint_planner_refuses_wrong_order_or_value_mapping(monkeypatch, fault):
    original = ted_hint_zones.Zone._order_hints
    def corrupt(record, pairs=None):
        if fault == "order":
            return  # adding Ambush must reorder the Chokepoint bucket
        original(record, pairs)
        slots = record._hint_pairs()
        a, b = (record.minis[v] for _, v in slots)
        a.payload, b.payload = b.payload, a.payload
    monkeypatch.setattr(ted_hint_zones.Zone, "_order_hints", corrupt)
    before = image(z=zone(properties(7, "Alpha", [("Chokepoint", 2)])))
    with pytest.raises(edit.PostconditionFailed):
        edit.apply_edits(before, [edit.AddHint(7, "Ambush", 7.25)], "land")


ZONE_CASES = [case for case in CASES if case[0] in
              ("zone_name", "add_hint", "remove_hint", "hint_value", "hint_token")]


def zone_width_image(width):
    # Authored records only. Shipped property order has mini 13 before hints.
    body = properties(7, "Alpha", [("Base", 2), ("Retreat", 3)], id_width=width)
    tail = mini(13, struct.pack("<I", 0))
    body = body[:-len(tail)].replace(mini(8, b"Base\0"), tail + mini(8, b"Base\0"))
    body += mini(0xf1, b"keep\xff")
    return image(z=zone(body, [(8, 32), (7, 128)], [(1, 2, 255)],
                        connection_width=width)
                 + chunk(0xabc, b"raw") + zone(properties(8, "Beta", id_width=width),
                                  [(7, 32)], connection_width=width))


@pytest.mark.parametrize("label,make", ZONE_CASES, ids=[c[0] for c in ZONE_CASES])
@pytest.mark.parametrize("width", [4, 8])
def test_zone_id_width_operations_identity_and_readback(label, make, width):
    before = zone_width_image(width)
    op = make(before)
    plans, satisfied = edit.plan_ops(before, [op], "land")
    assert not satisfied
    script = edit.derive_script(before, plans)
    after, results = edit.apply_edits(before, [op], "land")
    edit.verify_identity(before, after, script)
    edit.verify_readback(before, after, plans, script)
    assert results[0].status == "applied"
    original = read(before, "zones")
    actual = read(after, "zones")
    target = actual.zones[0]
    assert target.zone_id == 7 and target.zone_id_width == width
    assert next(m.payload for m in target.minis if m.mini_id == 2) == (7).to_bytes(width, "little")
    assert target.connections == original.zones[0].connections
    assert target.cells == original.zones[0].cells
    mapping = {"Base": 2.0, "Retreat": 3.0}
    if label == "zone_name":
        assert target.name == op.name
    elif label == "add_hint":
        mapping[op.token] = op.value
    elif label == "remove_hint":
        del mapping[op.token]
    elif label == "hint_value":
        mapping[op.token] = op.value
    else:
        mapping[op.to] = mapping.pop(op.token)
    assert {h.token: h.value for h in target.hints} == mapping
    assert target.hint_count == len(mapping)
    # Rebuild solely from the edited properties leaf and the BEFORE image's
    # other bytes. Equality limits all changes to that leaf and derived sizes.
    expected_zone = chunk(0, target.children[0].to_bytes()
                          + b"".join(c.to_bytes() for c in original.zones[0].children[1:]),
                          container_bit=True)
    expected_family = expected_zone + b"".join(c.to_bytes() for c in original.chunks[1:])
    assert after == image(z=expected_family)
    owned = {"zone_name": {1}, "add_hint": {4, 8, 9}, "remove_hint": {4, 8, 9},
             "hint_value": {9}, "hint_token": {8, 9}}[label]
    assert [(m.mini_id, m.payload) for m in target.minis if m.mini_id not in owned] == [
        (m.mini_id, m.payload) for m in original.zones[0].minis if m.mini_id not in owned]


@pytest.mark.parametrize("label,make", ZONE_CASES, ids=[c[0] for c in ZONE_CASES])
def test_legacy_zone_gate_refusal_is_atomic_and_modern_unaffected(label, make, monkeypatch, tmp_path):
    monkeypatch.setattr(edit, "HINT_ZONE_LEGACY_IDS_VERIFIED", False)
    before = zone_width_image(4)
    target = tmp_path / "legacy.ted"
    target.write_bytes(before)
    op = make(before)
    with pytest.raises(edit.HINT_ZONE_LEGACY_IDS_VERIFIEDBlocked) as error:
        edit.apply_edits(before, [op], "land")
    assert error.value.reason == "HINT_ZONE_LEGACY_IDS_VERIFIEDBlocked"
    assert "HINT_ZONE_LEGACY_IDS_VERIFIED=True" in error.value.message
    with pytest.raises(edit.HINT_ZONE_LEGACY_IDS_VERIFIEDBlocked):
        edit.apply_file(target, [op], kind="land", backup=True)
    assert target.read_bytes() == before
    assert list(tmp_path.iterdir()) == [target]
    # The gate follows the target, even when another zone is legacy.
    modern = zone(properties(7, "Alpha", [("Base", 2), ("Retreat", 3)]))
    mixed = image(z=modern + zone(properties(8, "Beta", id_width=4)))
    _, results = edit.apply_edits(mixed, [make(mixed)], "land")
    assert results[0].status == "applied"


@pytest.mark.parametrize("label,make", ZONE_CASES, ids=[c[0] for c in ZONE_CASES])
def test_legacy_zone_still_requires_operation_gate(label, make, monkeypatch):
    before = zone_width_image(4)
    op = make(before)
    flag = families._flag(op)
    monkeypatch.setattr(edit, flag, False)
    with pytest.raises(getattr(edit, flag + "Blocked")):
        edit.apply_edits(before, [op], "land")


@pytest.mark.parametrize("widths", [(4, 4), (4, 8), (8, 4), (8, 8)])
def test_zone_resolution_requires_unique_id_across_widths(widths):
    before = image(z=b"".join(zone(properties(7, "Alpha", id_width=w)) for w in widths))
    with pytest.raises(edit.DuplicateTarget):
        edit.apply_edits(before, [edit.SetZoneName(7, "Changed")], "land")


@pytest.mark.parametrize("width", [4, 8])
@pytest.mark.parametrize("extra", [b"", mini(2, struct.pack("<I", 7)),
                                  mini(2, struct.pack("<Q", 7))])
def test_zone_validation_rejects_invalid_width_or_duplicate_id_mini(width, extra):
    body = properties(7, "Alpha", id_width=width)
    if extra:
        body += extra
        error = edit.DuplicateTarget
    else:
        body = body.replace(mini(2, (7).to_bytes(width, "little")), mini(2, b"bad"))
        error = edit.CodecMismatch
    record = ted_hint_zones.parse(zone(body)).zones[0]
    with pytest.raises(error):
        families._validate_zone(record)
    if extra:
        with pytest.raises(error):
            edit.apply_edits(image(z=zone(body)), [edit.SetZoneName(7, "Changed")], "land")
