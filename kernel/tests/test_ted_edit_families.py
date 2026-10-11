"""Family transactions: differential proof, readback, refusals and editor replay."""
import json
import math
import os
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
from test_ted_hint_zones import properties, zone, EDITOR_ZONES_PASS29
from test_ted_zone_autoconnect import autoconnect_image


DECAL = EDITOR_PAIR[:83]
UNKNOWN = chunk(0xfeed, b"opaque\xff", container_bit=True)
ZONE = zone(properties(7, "Alpha", [("Base", 2.0), ("Retreat", 3.0)]))
FLAGS = [name for name in vars(edit) if name.startswith(("DECAL_", "TRACK_", "HINT_ZONE_", "ZONE_"))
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


MEMBERSHIP_OPS = [edit.AddZone((1.25, -2.5, 3.75)), edit.DeleteZone(7)]


def membership_apply(before, ops):
    plans, satisfied = edit.plan_ops(before, ops, "land")
    assert len(plans) == 1 and not satisfied
    script = edit.derive_script(before, plans)
    after, results = edit.apply_edits(before, ops, "land")
    edit.verify_identity(before, after, script)
    edit.verify_readback(before, after, plans, script)
    assert all(r.status == "applied" for r in results)
    node, ancestors, _ = edit._locate_occurrence(parse(before), plans[0].resolved.occurrence["path"])
    allowed = {(node.src_span.offset + 4, node.src_span.offset + node.src_span.length)}
    allowed.update((a.src_span.offset + 4, a.src_span.offset + 8) for a in ancestors)
    assert {(s.start, s.end) for s in script} <= allowed
    return after


@pytest.mark.parametrize("raw", EDITOR_ZONES_PASS29)
def test_add_zone_editor_pass29_replay(raw, enabled):
    editor = ted_hint_zones.parse(raw).zones[0]
    synthetic = b"".join(zone(properties(i, "Existing")) for i in range(editor.list_index))
    before = image(z=synthetic)
    after = membership_apply(before, [edit.AddZone(editor.centre, zone_id=editor.zone_id)])
    assert after == image(z=synthetic + raw)


@pytest.mark.parametrize("width", [4, 8])
@pytest.mark.parametrize("initial_count", [0, 2])
def test_add_zone_defaults_palette_cycle_and_fresh_ids(width, initial_count, enabled):
    prior = b"".join(zone(properties(i, "New Zone 3", id_width=width))
                     for i in range(initial_count)) + chunk(0xabc, b"keep opaque")
    before = image(z=prior)
    after = membership_apply(before, [edit.AddZone((i + .1, 2, 3)) for i in range(7)])
    records = read(after, "zones").zones
    assert len({r.zone_id for r in records}) == initial_count + 7
    expected_width = width if initial_count else 8
    assert all(r.zone_id_width == expected_width for r in records[initial_count:])
    assert read(after, "zones").to_bytes().startswith(prior)
    palette = [(1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1),
               (1, 1, 0, 1), (1, 0, 1, 1), (0, 1, 1, 1)]
    for index, record in enumerate(records[initial_count:], initial_count):
        assert record.name == f"New Zone {index + 1}"
        assert record.colour == palette[index % 6]
        assert record.list_index == index
        assert record.hint_count == record.cell_count == 0
        assert record.hints == record.cells == record.connections == []


@pytest.mark.parametrize("width,existing,expected", [
    (8, [], 1), (8, [0, 7, 3], 8), (4, [0xffffffff], 1), (4, [0xffffffff, 1, 2], 3)])
def test_add_zone_default_id_is_never_zero(width, existing, expected, enabled):
    before = image(z=b"".join(zone(properties(i, "Z", id_width=width)) for i in existing))
    after = membership_apply(before, [edit.AddZone((1, 2, 3))])
    assert read(after, "zones").zones[-1].zone_id == expected


@pytest.mark.parametrize("width", [4, 8])
def test_add_zone_explicit_fields_and_duplicate_names(width, enabled):
    before = image(z=zone(properties(7, "Alpha", id_width=width)))
    op = edit.AddZone((.1, -2, 3), name="Alpha", colour=(.2, .3, .4, .5),
                      zone_id=(1 << (8 * width)) - 1)
    with pytest.raises(FrozenInstanceError):
        op.name = "Other"
    after = membership_apply(before, [op])
    added = read(after, "zones").zones[-1]
    assert added.name == "Alpha" and added.zone_id == op.zone_id
    assert added.centre == struct.unpack("<3f", struct.pack("<3f", *op.centre))
    assert added.colour == struct.unpack("<4f", struct.pack("<4f", *op.colour))


@pytest.mark.parametrize("width", [4, 8])
def test_add_zone_explicit_id_collision(width, enabled):
    before = image(z=zone(properties(7, "Alpha", id_width=width)))
    with pytest.raises(edit.DuplicateTarget):
        edit.apply_edits(before, [edit.AddZone((0, 0, 0), zone_id=7)], "land")


@pytest.mark.parametrize("centre", [(math.nan, 0, 0), (0, math.inf, 0),
                                    (0, 0, -math.inf), (0, 0, 1e100), (1, 2),
                                    (True, 0, 0), None])
def test_add_zone_invalid_centre(centre, enabled):
    with pytest.raises(edit.ConstraintViolation):
        edit.apply_edits(image(), [edit.AddZone(centre)], "land")


@pytest.mark.parametrize("width,ident", [(4, 1 << 32), (8, 1 << 64), (4, -1),
                                        (8, True), (8, 1.5)])
def test_add_zone_id_must_fit_width(width, ident, enabled):
    with pytest.raises(edit.ConstraintViolation):
        edit.apply_edits(image(z=zone(properties(7, "A", id_width=width))),
                         [edit.AddZone((0, 0, 0), zone_id=ident)], "land")


def test_add_zone_mixed_width_refuses_ambiguous_new_id_width(enabled):
    before = image(z=zone(properties(7, "A", id_width=4))
                   + zone(properties(8, "B", id_width=8)))
    with pytest.raises(edit.CodecMismatch, match="uniform"):
        edit.apply_edits(before, [edit.AddZone((0, 0, 0))], "land")


def connected_zones(width):
    # Zone 7 receives two edges from 8 and one from 9; 9 loses its last edge.
    # Noncanonical indices ensure DeleteZone rewrites even earlier survivors.
    graph = [[(8, 32), (9, 128)], [(7, 32), (9, 128), (7, 128)], [(7, 128)], []]
    records = []
    for i, edges in enumerate(graph):
        props = properties(7 + i, "Same name", [("Base", 2.0), ("Retreat", 3.0)], id_width=width)
        props = props.replace(mini(13, struct.pack("<I", 0)), mini(13, struct.pack("<I", 10 + i)))
        props += mini(0xf1, b"keep\xff") + mini(0xf1, b"other")
        raw = zone(props, edges, [(1, 2, 255), (5, 6, 0)], connection_width=width)
        decoded = ted_hint_zones.parse(raw)
        # Unknown connection minis must stay attached to surviving records.
        for connection in decoded.zones[0].children[1].children:
            connection.minis.append(ted_hint_zones.Mini(0xf2, b"edge\xff"))
        records.append(decoded.to_bytes())
    return records[0] + chunk(0xabc, b"opaque\xff") + b"".join(records[1:])


@pytest.mark.parametrize("width", [4, 8])
@pytest.mark.parametrize("deleted_id", [7, 8, 9, 10])
def test_delete_zone_connections_indices_and_byte_preservation(width, deleted_id, enabled):
    before = image(z=connected_zones(width))
    original = read(before, "zones")
    op = edit.DeleteZone(deleted_id)
    with pytest.raises(FrozenInstanceError):
        op.zone_id = 99
    after = membership_apply(before, [op])
    actual = read(after, "zones")
    survivors = [r for r in original.zones if r.zone_id != deleted_id]
    assert [z.zone_id for z in actual.zones] == [z.zone_id for z in survivors]
    expected_chunks = []
    index = 0
    for c in original.chunks:
        if c.chunk_id != 0 or not c.container_flag:
            expected_chunks.append(c.to_bytes())
            continue
        z = ted_hint_zones.Zone(c)
        if z.zone_id == deleted_id:
            continue
        target = actual.zones[index]
        assert target.list_index == index and target.zone_id_width == width
        assert target.connections == [v for v in z.connections if v.target_id != deleted_id]
        assert target.cells == z.cells and target.hints == z.hints
        children = []
        for child in z.children:
            if child.chunk_id == 0:
                props = child.to_bytes()[8:].replace(
                    mini(13, struct.pack("<I", z.list_index)), mini(13, struct.pack("<I", index)))
                children.append(chunk(0, props))
            elif child.chunk_id == 14:
                retained = [r for r in child.children
                            if int.from_bytes(r.minis[0].payload, "little") != deleted_id]
                removed = len(retained) < len(child.children)
                children.append(chunk(14, b"".join(r.to_bytes() for r in retained),
                                      container_bit=bool(retained) if removed else child.container_flag))
            else:
                children.append(child.to_bytes())
        expected_chunks.append(chunk(0, b"".join(children), container_bit=True))
        index += 1
    assert after == image(z=b"".join(expected_chunks))
    if deleted_id == 7:
        empty = actual.zones[1].children[1]
        assert empty.to_bytes() == chunk(14, b"") and not empty.container_flag


def test_delete_only_zone_preserves_opaque_records(enabled):
    before = image(z=chunk(0xabc, b"opaque") + ZONE + chunk(0xdef, b"tail"))
    after = membership_apply(before, [edit.DeleteZone(7)])
    assert after == image(z=chunk(0xabc, b"opaque") + chunk(0xdef, b"tail"))
    assert read(after, "zones").zones == []


@pytest.mark.parametrize("ident", [99, -1, True, 1 << 64])
def test_delete_zone_unknown_or_invalid_id(ident, enabled):
    with pytest.raises(edit.FamilyResolutionError):
        edit.apply_edits(image(), [edit.DeleteZone(ident)], "land")


@pytest.mark.parametrize("op", MEMBERSHIP_OPS)
def test_zone_membership_refusal_is_atomic(op, tmp_path, monkeypatch):
    assert edit.ZONE_MEMBERSHIP_WRITES_VERIFIED is True  # zone membership wave 2026-10-11
    monkeypatch.setattr(edit, "ZONE_MEMBERSHIP_WRITES_VERIFIED", False)
    before = image()
    target = tmp_path / "membership.ted"
    target.write_bytes(before)
    original_payload = read(before, "zones").to_bytes()
    for action in (lambda: edit.apply_edits(before, [op], "land"),
                   lambda: edit.apply_file(target, [op], kind="land", backup=True)):
        with pytest.raises(edit.ZONE_MEMBERSHIP_WRITES_VERIFIEDBlocked) as error:
            action()
        assert error.value.reason == "ZONE_MEMBERSHIP_WRITES_VERIFIEDBlocked"
    assert target.read_bytes() == before
    assert read(target.read_bytes(), "zones").to_bytes() == original_payload
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("op", MEMBERSHIP_OPS)
def test_zone_membership_legacy_gate(op, enabled, monkeypatch):
    monkeypatch.setattr(edit, "HINT_ZONE_LEGACY_IDS_VERIFIED", False)
    with pytest.raises(edit.HINT_ZONE_LEGACY_IDS_VERIFIEDBlocked):
        edit.apply_edits(zone_width_image(4), [op], "land")
    membership_apply(zone_width_image(8), [op])


@pytest.mark.parametrize("op", MEMBERSHIP_OPS)
def test_legacy_zone_membership_still_requires_own_gate(op, enabled, monkeypatch):
    monkeypatch.setattr(edit, "ZONE_MEMBERSHIP_WRITES_VERIFIED", False)
    with pytest.raises(edit.ZONE_MEMBERSHIP_WRITES_VERIFIEDBlocked):
        edit.apply_edits(zone_width_image(4), [op], "land")


@pytest.mark.parametrize("op", MEMBERSHIP_OPS)
def test_zone_membership_gate_covers_legacy_neighbours(op, enabled, monkeypatch):
    before = image(z=zone(properties(7, "Modern"))
                   + zone(properties(8, "Legacy", id_width=4), [(7, 32)], connection_width=4))
    monkeypatch.setattr(edit, "HINT_ZONE_LEGACY_IDS_VERIFIED", False)
    with pytest.raises(edit.HINT_ZONE_LEGACY_IDS_VERIFIEDBlocked):
        edit.apply_edits(before, [op], "land")


@pytest.mark.parametrize("op", MEMBERSHIP_OPS)
@pytest.mark.parametrize("kind", ["space", "Unknown"])
def test_zone_membership_land_only(op, kind, enabled):
    with pytest.raises(edit.FieldInapplicable):
        edit.apply_edits(image(), [op], kind)


@pytest.mark.parametrize("ops", [[edit.DeleteZone(7), edit.DeleteZone(7)],
                                [edit.SetZoneName(7, "Changed"), edit.DeleteZone(7)],
                                [edit.DeleteZone(7), edit.SetZoneName(7, "Changed")]])
def test_zone_membership_conflicts(ops, enabled):
    with pytest.raises(edit.ConflictingOps):
        edit.apply_edits(image(), ops, "land")


def test_multiple_zone_deletes_update_final_roster_readback(enabled):
    after = membership_apply(image(z=connected_zones(8)), [edit.DeleteZone(7), edit.DeleteZone(8)])
    assert [(r.zone_id, r.list_index, r.connections) for r in read(after, "zones").zones] == [
        (9, 0, []), (10, 1, [])]


@pytest.mark.parametrize("ops", [[edit.DeleteZone(7), edit.AddZone((0, 0, 0))],
                                [edit.AddZone((0, 0, 0)), edit.DeleteZone(7)]])
def test_zone_add_delete_batch_readback_and_default_numbering(ops, enabled):
    after = membership_apply(image(z=connected_zones(8)), ops)
    records = read(after, "zones").zones
    assert [r.zone_id for r in records[:3]] == [8, 9, 10]
    assert records[-1].name == ("New Zone 4" if isinstance(ops[0], edit.DeleteZone) else "New Zone 5")
    assert records[-1].list_index == 3


def test_delete_zone_retains_unfamiliar_connection_children(enabled):
    decoded = read(image(z=connected_zones(8)), "zones")
    neighbour = decoded.zones[2]
    neighbour.children[1].children.append(ted_hint_zones.Chunk(0xabc, payload=b"edge opaque"))
    before = image(z=decoded.to_bytes())
    after = membership_apply(before, [edit.DeleteZone(7)])
    child = read(after, "zones").zones[1].children[1]
    assert child.container_flag
    assert child.to_bytes() == chunk(14, chunk(0xabc, b"edge opaque"), container_bit=True)


@pytest.mark.parametrize("method,op", [("append_zone", MEMBERSHIP_OPS[0]),
                                     ("delete_zone", MEMBERSHIP_OPS[1])])
def test_zone_membership_rejects_unowned_codec_mutation(method, op, enabled, monkeypatch):
    original = getattr(ted_hint_zones.HintZones, method)
    def corrupt(self, *args):
        result = original(self, *args)
        self.zones[0].minis.append(ted_hint_zones.Mini(0xf3, b"corrupt"))
        return result
    monkeypatch.setattr(ted_hint_zones.HintZones, method, corrupt)
    with pytest.raises(edit.UnexpectedBytes, match="before-image byte goals"):
        edit.apply_edits(image(), [op], "land")


def test_delete_zone_rejects_missing_connection_cleanup(enabled, monkeypatch):
    def incomplete(self, target):
        self.chunks.remove(target.chunk)
        for index, other in enumerate(self.zones):
            next(m for m in other.minis if m.mini_id == 13).payload = struct.pack("<I", index)
    monkeypatch.setattr(ted_hint_zones.HintZones, "delete_zone", incomplete)
    with pytest.raises(edit.UnexpectedBytes, match="before-image byte goals"):
        edit.apply_edits(image(z=connected_zones(8)), [edit.DeleteZone(7)], "land")


@pytest.mark.parametrize("op", MEMBERSHIP_OPS)
def test_zone_membership_semantic_readback_is_independent(op, enabled, monkeypatch):
    before = image()
    plans, _ = edit.plan_ops(before, [op], "land")
    script = edit.derive_script(before, plans)
    after, _ = edit.apply_edits(before, [op], "land")
    # Exact record bytes still match; a faulty decoder must fail semantic readback.
    monkeypatch.setattr(ted_hint_zones.Zone, "list_index", property(lambda self: 999))
    with pytest.raises(edit.PostconditionFailed, match="list_index"):
        edit.verify_readback(before, after, plans, script)


PASS30_OPS = [edit.PaintZoneCells(7, ((3, 2), (4, 1))),
              edit.EraseZoneCells(7, ((1, 2),)),
              edit.ConnectZones(7, 8, 2), edit.DisconnectZones(7, 8, 32),
              edit.SetZoneCentre(7, (.1, -20, 9))]


def pass30_image(width=8, *, a_cells=((1, 2, 255),), b_cells=((2, 2, 0),),
                 a_edges=((8, 32), (9, 128)), b_edges=((9, 64),)):
    collection = ted_hint_zones.HintZones()
    for ident, cells, edges in ((7, a_cells, a_edges), (8, b_cells, b_edges), (9, (), ())):
        z = collection.append_zone((1, 2, 3), f"Zone {ident}", (1, 0, 0, 1), ident, width)
        z.minis.append(ted_hint_zones.Mini(0xf1, b"keep\xff"))
        z.paint_cells(tuple((x, y) for x, y, _ in cells))
        for record, (_, _, flag) in zip(z._list_chunk(7).children, cells):
            record.minis[1].payload = bytes((flag,))
            record.minis.append(ted_hint_zones.Mini(0xf2, b"cell opaque"))
        for other, code in edges:
            z.set_connection_bit(other, code, width)
        for record in z._list_chunk(14).children:
            record.minis.append(ted_hint_zones.Mini(0xf3, b"edge opaque"))
        z.children.insert(2, ted_hint_zones.Chunk(0xabc, payload=b"zone opaque"))
    collection.chunks.insert(1, ted_hint_zones.Chunk(0xdef, payload=b"family opaque"))
    terrain = chunk(0, mini(0, struct.pack("<I", 6)) + mini(1, struct.pack("<I", 4)))
    terrain += chunk(5, b"\0" * (6 * 4 * 4))
    return (chunk(1, chunk(0x101, terrain) + chunk(0x10B, collection.to_bytes(), container_bit=True),
                  container_bit=True) + chunk(0x13, b"preview\xff", container_bit=True) + b"tail")


@pytest.mark.parametrize("width", [4, 8])
def test_zone_reset_closed_gate_is_atomic(width, tmp_path, monkeypatch):
    # Opened by the zone regeneration wave 2026-10-11; the closed gate stays atomic.
    assert edit.ZONE_RESET_WRITES_VERIFIED is True
    monkeypatch.setattr(edit, "ZONE_RESET_WRITES_VERIFIED", False)
    op = edit.ResetZoneConnections()
    assert isinstance(op, families.ZONE_OPS)
    assert families.family(op) == "zones"
    assert families._flag(op) == "ZONE_RESET_WRITES_VERIFIED"
    with pytest.raises(FrozenInstanceError):
        op.extra = 1
    before = pass30_image(width)
    path = tmp_path / "reset.ted"
    path.write_bytes(before)
    with pytest.raises(edit.ZONE_RESET_WRITES_VERIFIEDBlocked):
        edit.apply_edits(before, [op], "land")
    with pytest.raises(edit.ZONE_RESET_WRITES_VERIFIEDBlocked):
        edit.apply_file(path, [op], kind="land", backup=True)
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]


def zone_without_connections(record):
    return chunk(0, b"".join(c.to_bytes() for c in record.children if c.chunk_id != 14),
                 container_bit=True)


@pytest.mark.parametrize("width", [4, 8, "mixed"])
def test_zone_reset_identity_and_semantic_readback(width, monkeypatch):
    monkeypatch.setattr(edit, "ZONE_RESET_WRITES_VERIFIED", True)
    # Reset writes no ids and needs neither a uniform width nor the legacy gate.
    monkeypatch.setattr(edit, "HINT_ZONE_LEGACY_IDS_VERIFIED", False)
    before = pass30_image(4 if width == "mixed" else width,
                          a_edges=((8, 34), (9, 384)), b_edges=((9, 66),))
    original = read(before, "zones")
    original.zones[0].add_hint("Base", 2.0)
    if width == "mixed":
        original.zones[1].minis[0].payload = struct.pack("<Q", 8)
    before = image(z=original.to_bytes())
    old = read(before, "zones")
    after = membership_apply(before, [edit.ResetZoneConnections()])
    new = read(after, "zones")
    fresh = ted_hint_zones.HintZones().append_zone(
        (0, 0, 0), "Fresh", (1, 0, 0, 1), 99, 8)._list_chunk(14).to_bytes()
    assert fresh == struct.pack("<II", 14, 0)
    assert len(new.zones) == len(old.zones)
    assert new.chunks[1].to_bytes() == old.chunks[1].to_bytes()
    for prior, actual in zip(old.zones, new.zones):
        assert actual.connections == []
        assert actual._list_chunk(14).to_bytes() == fresh
        assert not actual._list_chunk(14).container_flag
        assert zone_without_connections(actual) == zone_without_connections(prior)
        if not prior.connections:
            assert actual.to_bytes() == prior.to_bytes()


@pytest.mark.parametrize("width", [4, 8])
@pytest.mark.parametrize("empty_roster", [False, True])
def test_zone_reset_satisfied_noop(width, empty_roster, monkeypatch):
    monkeypatch.setattr(edit, "ZONE_RESET_WRITES_VERIFIED", True)
    before = image(z=b"") if empty_roster else pass30_image(width, a_edges=(), b_edges=())
    if not empty_roster:
        collection = read(before, "zones")
        # Empty lists are preserved even when their existing container flag is set.
        collection.zones[0]._list_chunk(14).container_flag = True
        before = image(z=collection.to_bytes())
    op = edit.ResetZoneConnections()
    plans, satisfied = edit.plan_ops(before, [op], "land")
    assert not plans and satisfied == [op]
    after, results = edit.apply_edits(before, [op], "land")
    assert after == before and results[0].status == "applied(already-satisfied)"


@pytest.mark.parametrize("other", [edit.ConnectZones(7, 8, 2), edit.AddZone((0, 0, 0)),
                                  edit.SetZoneName(9, "Changed"), edit.ResetZoneConnections()])
@pytest.mark.parametrize("reverse", [False, True])
def test_zone_reset_conflicts_with_zone_ops(other, reverse, enabled):
    ops = [edit.ResetZoneConnections(), other]
    if reverse:
        ops.reverse()
    with pytest.raises(edit.ConflictingOps):
        edit.apply_edits(pass30_image(), ops, "land")


def test_zone_reset_rejects_unowned_codec_mutation(monkeypatch):
    monkeypatch.setattr(edit, "ZONE_RESET_WRITES_VERIFIED", True)
    original = ted_hint_zones.Zone.clear_connections
    def corrupt(self):
        original(self)
        self.minis.append(ted_hint_zones.Mini(0xf4, b"corrupt"))
    monkeypatch.setattr(ted_hint_zones.Zone, "clear_connections", corrupt)
    with pytest.raises(edit.UnexpectedBytes):
        edit.apply_edits(pass30_image(), [edit.ResetZoneConnections()], "land")


def test_zone_reset_semantic_readback_is_independent(monkeypatch):
    monkeypatch.setattr(edit, "ZONE_RESET_WRITES_VERIFIED", True)
    before = pass30_image()
    plans, _ = edit.plan_ops(before, [edit.ResetZoneConnections()], "land")
    script = edit.derive_script(before, plans)
    after, _ = edit.apply_edits(before, [edit.ResetZoneConnections()], "land")
    monkeypatch.setattr(ted_hint_zones.Zone, "connections", property(lambda self: None))
    with pytest.raises(edit.PostconditionFailed):
        edit.verify_readback(before, after, plans, script)


@pytest.mark.parametrize("width", [4, 8])
@pytest.mark.parametrize("op", PASS30_OPS, ids=lambda op: type(op).__name__)
def test_pass30_success_identity_semantics_and_unknowns(width, op, enabled):
    before = pass30_image(width)
    with pytest.raises(FrozenInstanceError):
        op.zone_id = 9
    after = membership_apply(before, [op])
    old = read(before, "zones")
    new = read(after, "zones")
    a, b, c = new.zones
    assert a.zone_id_width == b.zone_id_width == width
    assert c.to_bytes() == old.zones[2].to_bytes()
    assert new.chunks[1].to_bytes() == old.chunks[1].to_bytes()
    for prior, actual in zip(old.zones, new.zones):
        owned = {3} if isinstance(op, families.ZONE_CELL_OPS) and actual.zone_id == 7 else (
            {5} if isinstance(op, edit.SetZoneCentre) and actual.zone_id == 7 else set())
        assert [(m.mini_id, m.payload) for m in actual.minis if m.mini_id not in owned] == [
            (m.mini_id, m.payload) for m in prior.minis if m.mini_id not in owned]
        assert [ch.to_bytes() for ch in actual.children if ch.chunk_id not in (0, 7, 14)] == [
            ch.to_bytes() for ch in prior.children if ch.chunk_id not in (0, 7, 14)]
        if not isinstance(op, families.ZONE_CELL_OPS):
            assert actual._list_chunk(7).to_bytes() == prior._list_chunk(7).to_bytes()
        if not isinstance(op, families.ZONE_CONNECTION_OPS):
            assert actual._list_chunk(14).to_bytes() == prior._list_chunk(14).to_bytes()
    if isinstance(op, edit.PaintZoneCells):
        assert a.cells == [(1, 2, 255), (3, 2, 1), (4, 1, 1)] and a.cell_count == 3
    elif isinstance(op, edit.EraseZoneCells):
        assert a.cells == [] and a.cell_count == 0
        assert a._list_chunk(7).to_bytes() == chunk(7, b"")
    elif isinstance(op, edit.ConnectZones):
        assert a.connections == [ted_hint_zones.Connection(8, 34), ted_hint_zones.Connection(9, 128)]
        assert b.connections == [ted_hint_zones.Connection(9, 64), ted_hint_zones.Connection(7, 2)]
        assert len(b._list_chunk(14).children[-1].minis[0].payload) == width
    elif isinstance(op, edit.DisconnectZones):
        assert a.connections == [ted_hint_zones.Connection(9, 128)]
        assert b.to_bytes() == old.zones[1].to_bytes()
    else:
        assert a.centre == (families._float(.1), -20, 9)


def test_pass30_paint_skips_all_owners_in_request_order(enabled):
    before = pass30_image()
    after = membership_apply(before, [edit.PaintZoneCells(7, ((2, 2), (5, 3), (1, 2), (0, 0)))])
    actual = read(after, "zones")
    assert actual.zones[0].cells == [(1, 2, 255), (5, 3, 1), (0, 0, 1)]
    assert actual.zones[1].to_bytes() == read(before, "zones").zones[1].to_bytes()
    assert actual.zones[0].centre == (1, 2, 3)


@pytest.mark.parametrize("op", [edit.PaintZoneCells(7, ((1, 2), (2, 2))),
                               edit.PaintZoneCells(7, ()), edit.EraseZoneCells(7, ((5, 3),)),
                               edit.EraseZoneCells(7, ()), edit.ConnectZones(7, 8, 32),
                               edit.DisconnectZones(7, 8, 2), edit.SetZoneCentre(7, (1, 2, 3))])
def test_pass30_satisfied_noops_are_byte_exact(op, enabled):
    before = pass30_image(b_edges=((7, 32), (9, 64)))
    plans, satisfied = edit.plan_ops(before, [op], "land")
    assert not plans and satisfied == [op]
    after, results = edit.apply_edits(before, [op], "land")
    assert after == before and results[0].status == "applied(already-satisfied)"


@pytest.mark.parametrize("width", [4, 8])
def test_pass30_empty_lists_both_directions(width, enabled):
    before = pass30_image(width, a_cells=(), a_edges=(), b_edges=())
    painted = membership_apply(before, [edit.PaintZoneCells(7, ((5, 3),))])
    z = read(painted, "zones").zones[0]
    assert z._list_chunk(7).container_flag
    assert z._list_chunk(7).children[0].to_bytes() == chunk(
        0, mini(1, struct.pack("<2H", 5, 3)) + mini(2, b"\x01"))
    assert membership_apply(painted, [edit.EraseZoneCells(7, ((5, 3),))]) == before
    connected = membership_apply(before, [edit.ConnectZones(7, 8, 256)])
    assert all(z._list_chunk(14).container_flag for z in read(connected, "zones").zones[:2])
    assert membership_apply(connected, [edit.DisconnectZones(7, 8, 256)]) == before


@pytest.mark.parametrize("clear", [False, True])
def test_pass30_one_sided_other_bits_preserved(clear, enabled):
    before = pass30_image(a_edges=((8, 34),), b_edges=((7, 64),))
    op = edit.DisconnectZones(7, 8, 2) if clear else edit.ConnectZones(7, 8, 2)
    after = membership_apply(before, [op])
    a, b = read(after, "zones").zones[:2]
    assert a.connections == [ted_hint_zones.Connection(8, 32 if clear else 34)]
    assert b.connections == [ted_hint_zones.Connection(7, 64 if clear else 66)]
    assert b._list_chunk(14).children[0].minis[-1].payload == b"edge opaque"


@pytest.mark.parametrize("code", [1, 2, 4, 8, 16, 32, 64, 128, 256])
def test_pass30_all_registry_bits(code, enabled):
    before = pass30_image(a_edges=(), b_edges=())
    connected = membership_apply(before, [edit.ConnectZones(7, 8, code)])
    assert membership_apply(connected, [edit.DisconnectZones(7, 8, code)]) == before


@pytest.mark.parametrize("op", [
    edit.PaintZoneCells(7, ((6, 0),)), edit.PaintZoneCells(7, ((0, 4),)),
    edit.PaintZoneCells(7, ((-1, 0),)), edit.PaintZoneCells(7, ((1, 2), (1, 2))),
    edit.PaintZoneCells(7, ((True, 0),)), edit.PaintZoneCells(7, ((1.0, 0),)),
    edit.EraseZoneCells(7, ((1, 2), (1, 2))),
    edit.ConnectZones(7, 7, 1), edit.DisconnectZones(7, 7, 1),
    *[cls(7, 8, code) for cls in (edit.ConnectZones, edit.DisconnectZones)
      for code in (0, 3, 512, -1, True, 2.0)],
    *[edit.SetZoneCentre(7, centre) for centre in ((1, 2), (1, 2, math.nan),
                                                (1, math.inf, 3), (-math.inf, 2, 3))],
])
def test_pass30_constraints(op, enabled):
    with pytest.raises(edit.ConstraintViolation):
        edit.apply_edits(pass30_image(), [op], "land")


@pytest.mark.parametrize("op", PASS30_OPS)
@pytest.mark.parametrize("width", [4, 8])
def test_pass30_flag_false_atomic(op, width, enabled, monkeypatch, tmp_path):
    before = pass30_image(width)
    flag = families._flag(op)
    monkeypatch.setattr(edit, flag, False)
    path = tmp_path / "probe.ted"
    path.write_bytes(before)
    ops = [edit.SetZoneName(7, "Earlier"), op]
    with pytest.raises(getattr(edit, flag + "Blocked")):
        edit.apply_edits(before, ops, "land")
    with pytest.raises(getattr(edit, flag + "Blocked")):
        edit.apply_file(path, ops, kind="land", backup=True)
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("op", PASS30_OPS)
def test_pass30_legacy_gate(op, enabled, monkeypatch):
    monkeypatch.setattr(edit, "HINT_ZONE_LEGACY_IDS_VERIFIED", False)
    with pytest.raises(edit.HINT_ZONE_LEGACY_IDS_VERIFIEDBlocked):
        edit.apply_edits(pass30_image(4), [op], "land")
    edit.apply_edits(pass30_image(8), [op], "land")


@pytest.mark.parametrize("op", [edit.ConnectZones(7, 8, 2), edit.DisconnectZones(7, 8, 32)])
def test_pass30_secondary_legacy_gate(op, enabled, monkeypatch):
    before = pass30_image()
    collection = read(before, "zones")
    collection.zones[1].minis[0].payload = struct.pack("<I", 8)
    monkeypatch.setattr(edit, "HINT_ZONE_LEGACY_IDS_VERIFIED", False)
    with pytest.raises(edit.HINT_ZONE_LEGACY_IDS_VERIFIEDBlocked):
        edit.apply_edits(image(z=collection.to_bytes()), [op], "land")


@pytest.mark.parametrize("op", PASS30_OPS)
def test_pass30_resolution_and_land_only(op, enabled):
    for kind in ("space", "Unknown"):
        with pytest.raises(edit.FieldInapplicable):
            edit.apply_edits(pass30_image(), [op], kind)
    with pytest.raises(edit.FamilyResolutionError):
        edit.apply_edits(pass30_image(), [replace(op, zone_id=99)], "land")
    if isinstance(op, families.ZONE_CONNECTION_OPS):
        with pytest.raises(edit.FamilyResolutionError):
            edit.apply_edits(pass30_image(), [replace(op, other_id=99)], "land")


@pytest.mark.parametrize("ops", [
    [PASS30_OPS[0], PASS30_OPS[1]], [PASS30_OPS[2], PASS30_OPS[3]],
    [PASS30_OPS[2], edit.ConnectZones(8, 7, 64)],
    [PASS30_OPS[2], edit.DeleteZone(8)], [edit.DeleteZone(8), PASS30_OPS[2]],
    [PASS30_OPS[4], PASS30_OPS[4]],
])
def test_pass30_conflicts(ops, enabled):
    with pytest.raises(edit.ConflictingOps):
        edit.apply_edits(pass30_image(), ops, "land")


def test_pass30_disjoint_batch(enabled):
    after = membership_apply(pass30_image(), [edit.SetZoneName(7, "Changed"),
        PASS30_OPS[0], PASS30_OPS[2], PASS30_OPS[4], edit.ConnectZones(8, 9, 128)])
    a, b, c = read(after, "zones").zones
    assert a.name == "Changed" and a.cell_count == 3
    assert b.connections == [ted_hint_zones.Connection(9, 192), ted_hint_zones.Connection(7, 2)]
    assert c.connections == [ted_hint_zones.Connection(8, 128)]


@pytest.mark.parametrize("method,op", list(zip(
    ("paint_cells", "erase_cells", "set_connection_bit", "set_connection_bit", "set_centre"), PASS30_OPS)))
def test_pass30_independent_byte_goals_reject_codec_faults(method, op, enabled, monkeypatch):
    before = pass30_image()
    original = getattr(ted_hint_zones.Zone, method)
    def corrupt(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self.minis[-1].payload = b"corrupt"
    monkeypatch.setattr(ted_hint_zones.Zone, method, corrupt)
    with pytest.raises(edit.UnexpectedBytes):
        edit.apply_edits(before, [op], "land")


@pytest.mark.parametrize("op,key", [(PASS30_OPS[0], "cells"), (PASS30_OPS[1], "cell_count"),
                                    (PASS30_OPS[2], "connections"), (PASS30_OPS[3], "connections"),
                                    (PASS30_OPS[4], "centre")])
def test_pass30_semantic_readback_is_independent(op, key, enabled, monkeypatch):
    before = pass30_image()
    plans, _ = edit.plan_ops(before, [op], "land")
    script = edit.derive_script(before, plans)
    after, _ = edit.apply_edits(before, [op], "land")
    monkeypatch.setattr(ted_hint_zones.Zone, key, property(lambda self: None))
    with pytest.raises(edit.PostconditionFailed):
        edit.verify_readback(before, after, plans, script)


def test_pass30_gates_open_after_zone_geometry_wave():
    assert edit.ZONE_CELL_WRITES_VERIFIED is True
    assert edit.ZONE_CONNECTION_WRITES_VERIFIED is True
    assert edit.ZONE_CENTRE_WRITES_VERIFIED is True


def test_pass30_shared_input_and_erase_absent_cells(enabled):
    before = pass30_image(b_cells=((1, 2, 1), (2, 2, 0)))
    after = membership_apply(before, [edit.EraseZoneCells(7, ((1, 2), (2, 2), (5, 3)))])
    old, new = read(before, "zones"), read(after, "zones")
    assert new.zones[0].cells == []
    assert new.zones[0].centre == old.zones[0].centre
    assert new.zones[1].to_bytes() == old.zones[1].to_bytes()


@pytest.mark.parametrize("op,ident", [(PASS30_OPS[0], 7), (PASS30_OPS[1], 7),
                                     (PASS30_OPS[2], 14), (PASS30_OPS[3], 14)])
@pytest.mark.parametrize("fault", ["duplicate_list", "duplicate_record", "invalid_mini"])
def test_pass30_list_shape_refusals(op, ident, fault, enabled):
    collection = read(pass30_image(), "zones")
    z = collection.zones[0]
    node = z._list_chunk(ident)
    if fault == "duplicate_list":
        z.children.append(ted_hint_zones.Chunk(ident))
    elif fault == "duplicate_record":
        node.children.append(node.children[0])
    else:
        node.children[0].minis[0].payload = b"invalid width"
    with pytest.raises((edit.CodecMismatch, edit.DuplicateTarget)):
        edit.apply_edits(image(z=collection.to_bytes()), [op], "land")


def test_pass30_paint_requires_readable_height_grid(enabled):
    with pytest.raises(edit.CodecMismatch, match="zone cell grid"):
        edit.apply_edits(image(z=read(pass30_image(), "zones").to_bytes()), [PASS30_OPS[0]], "land")


@pytest.mark.parametrize("width", [4, 8])
def test_autoconnect_closed_gate_is_atomic(width, tmp_path, monkeypatch):
    assert edit.ZONE_AUTO_CONNECT_WRITES_VERIFIED is True
    monkeypatch.setattr(edit, "ZONE_AUTO_CONNECT_WRITES_VERIFIED", False)
    op = edit.AutoConnectZones()
    assert isinstance(op, families.ZONE_OPS)
    assert families.family(op) == "zones"
    assert families._flag(op) == "ZONE_AUTO_CONNECT_WRITES_VERIFIED"
    with pytest.raises(FrozenInstanceError):
        op.extra = 1
    before = autoconnect_image(width)
    path = tmp_path / "auto.ted"
    path.write_bytes(before)
    with pytest.raises(edit.ZONE_AUTO_CONNECT_WRITES_VERIFIEDBlocked):
        edit.apply_edits(before, [op], "land")
    with pytest.raises(edit.ZONE_AUTO_CONNECT_WRITES_VERIFIEDBlocked):
        edit.apply_file(path, [op], kind="land", backup=True)
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("width", [4, 8])
def test_autoconnect_identity_semantics_and_record_preservation(width, enabled):
    before = autoconnect_image(width)
    old = read(before, "zones")
    # Opaque list children must also survive when connections are reordered.
    old.zones[0]._list_chunk(14).children.insert(1, ted_hint_zones.Chunk(0xabc, payload=b"list opaque"))
    ted = parse(before)
    ted.find_all(families.PATHS["zones"])[0].body.payload = old.to_bytes()
    before = ted.to_bytes()
    after = membership_apply(before, [edit.AutoConnectZones()])
    new = read(after, "zones")
    expected = [[(8, 6), (10, 256), (9, 32)], [(7, 128)], [(7, 128)], []]
    assert [[(c.target_id, c.code) for c in z.connections] for z in new.zones] == expected
    assert new.chunks[1].to_bytes() == old.chunks[1].to_bytes()
    for prior, actual in zip(old.zones, new.zones):
        assert zone_without_connections(actual) == zone_without_connections(prior)
    assert new.zones[3].to_bytes() == old.zones[3].to_bytes()
    prior, actual = old.zones[0]._list_chunk(14), new.zones[0]._list_chunk(14)
    assert actual.children[1].to_bytes() == prior.children[1].to_bytes()
    assert actual.children[2].to_bytes() == prior.children[2].to_bytes()
    # An existing leaf retains mini order and opaque bytes; only code changes.
    assert actual.children[0].to_bytes() == chunk(0, b"".join(
        struct.pack("<BBI", 2, 4, 6) if m.mini_id == 2 else m.to_bytes()
        for m in prior.children[0].minis))
    assert actual.children[3].to_bytes() == chunk(
        0, mini(1, (9).to_bytes(width, "little")) + mini(2, struct.pack("<I", 32)))
    assert edit.apply_edits(after, [edit.AutoConnectZones()], "land")[0] == after


@pytest.mark.parametrize("roster", [[], [(7, ((2, 2),), ())],
                                    [(7, ((2, 2),), ((8, 3),)), (8, ((3, 2),), ((7, 3),))]])
def test_autoconnect_satisfied_noop(roster, enabled):
    before = autoconnect_image(roster=roster, codes={})
    op = edit.AutoConnectZones()
    plans, satisfied = edit.plan_ops(before, [op], "land")
    assert plans == [] and satisfied == [op]
    after, results = edit.apply_edits(before, [op], "land")
    assert after == before and results[0].status == "applied(already-satisfied)"


@pytest.mark.parametrize("other", [edit.ConnectZones(7, 8, 2), edit.AddZone((0, 0, 0)),
                                  edit.SetZoneName(9, "Changed"), edit.ResetZoneConnections(),
                                  edit.AutoConnectZones(), edit.PaintZoneCells(7, ((1, 2),))])
@pytest.mark.parametrize("reverse", [False, True])
def test_autoconnect_conflicts_with_other_zone_op(other, reverse, enabled):
    ops = [edit.AutoConnectZones(), other]
    if reverse:
        ops.reverse()
    with pytest.raises(edit.ConflictingOps):
        edit.apply_edits(autoconnect_image(), ops, "land")


@pytest.mark.parametrize("width", [4, 8])
def test_autoconnect_legacy_gate(width, enabled, monkeypatch):
    monkeypatch.setattr(edit, "HINT_ZONE_LEGACY_IDS_VERIFIED", False)
    before = autoconnect_image(width)
    if width == 4:
        with pytest.raises(edit.HINT_ZONE_LEGACY_IDS_VERIFIEDBlocked):
            edit.apply_edits(before, [edit.AutoConnectZones()], "land")
    else:
        edit.apply_edits(before, [edit.AutoConnectZones()], "land")


@pytest.mark.parametrize("fault", ["mixed_zones", "mixed_connections", "duplicate_id",
                                   "duplicate_list", "duplicate_edge", "invalid_cell"])
def test_autoconnect_invalid_roster_refusals(fault, enabled):
    ted = parse(autoconnect_image())
    node = ted.find_all(families.PATHS["zones"])[0]
    collection = ted_hint_zones.parse(node.body.payload)
    a, b = collection.zones[:2]
    if fault == "mixed_zones":
        families._unique_minis(b.minis, 2).payload = struct.pack("<I", 8)
    elif fault == "mixed_connections":
        a._list_chunk(14).children[0].minis[0].payload = struct.pack("<I", 8)
    elif fault == "duplicate_id":
        families._unique_minis(b.minis, 2).payload = struct.pack("<Q", 7)
    elif fault == "duplicate_list":
        a.children.append(ted_hint_zones.Chunk(14))
    elif fault == "duplicate_edge":
        a._list_chunk(14).children.append(a._list_chunk(14).children[0])
    else:
        a._list_chunk(7).children[0].minis[0].payload = b"bad"
    node.body.payload = collection.to_bytes()
    with pytest.raises((edit.CodecMismatch, edit.DuplicateTarget)):
        edit.apply_edits(ted.to_bytes(), [edit.AutoConnectZones()], "land")


@pytest.mark.parametrize("kind", ["space", "Unknown"])
def test_autoconnect_land_only(kind, enabled):
    with pytest.raises(edit.FieldInapplicable):
        edit.apply_edits(autoconnect_image(), [edit.AutoConnectZones()], kind)


def test_autoconnect_rejects_unowned_codec_mutation(enabled, monkeypatch):
    original = ted_hint_zones.Zone._set_records
    def corrupt(node, records):
        original(node, records)
        records[0].minis.append(ted_hint_zones.Mini(0xf4, b"corrupt"))
    monkeypatch.setattr(ted_hint_zones.Zone, "_set_records", staticmethod(corrupt))
    with pytest.raises(edit.UnexpectedBytes):
        edit.apply_edits(autoconnect_image(), [edit.AutoConnectZones()], "land")


def test_autoconnect_semantic_readback_is_independent(enabled, monkeypatch):
    before = autoconnect_image()
    plans, _ = edit.plan_ops(before, [edit.AutoConnectZones()], "land")
    script = edit.derive_script(before, plans)
    after, _ = edit.apply_edits(before, [edit.AutoConnectZones()], "land")
    monkeypatch.setattr(ted_hint_zones.Zone, "connections", property(lambda self: None))
    with pytest.raises(edit.PostconditionFailed):
        edit.verify_readback(before, after, plans, script)


def test_autoconnect_editor_capture_replay(monkeypatch):
    folder = os.environ.get("TED_AUTOCONNECT_CAPTURES")
    if not folder:
        pytest.skip("set TED_AUTOCONNECT_CAPTURES to editor before/after capture pairs")
    captures = sorted(Path(folder).glob("*_before.ted"))
    assert captures, "TED_AUTOCONNECT_CAPTURES contains no NAME_before.ted captures"
    monkeypatch.setattr(edit, "ZONE_AUTO_CONNECT_WRITES_VERIFIED", True)
    monkeypatch.setattr(edit, "HINT_ZONE_LEGACY_IDS_VERIFIED", True)
    for before_path in captures:
        after_path = before_path.with_name(before_path.name[:-len("_before.ted")] + "_after.ted")
        assert after_path.is_file(), f"missing paired capture: {after_path.name}"
        actual, _ = edit.apply_edits(before_path.read_bytes(), [edit.AutoConnectZones()], "land")
        assert actual == after_path.read_bytes(), before_path.name
