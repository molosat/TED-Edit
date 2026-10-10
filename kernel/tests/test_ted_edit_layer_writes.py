"""Layer write-promotion: concretized 0x03 placement,
eight promoted rows, codec-aware constraint enforcement."""
import os
import struct
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
from eaw_formats.ted_edit import (      # noqa: E402
    CodecMismatch, ConstraintViolation, DuplicateTarget, FieldAbsent,
    SetField, apply_edits, apply_file)
from eaw_formats.ted_fields import REGISTRY  # noqa: E402
from eaw_formats.ted_format import MiniBody, parse  # noqa: E402
from eaw_formats.ted_views import MapView  # noqa: E402
from ted_fixtures import (              # noqa: E402
    FOREIGN_LAYER_ID, LAYER_ID, chunk, file, mini, properties_chunk)


def _f32(v):
    return struct.pack("<f", v)


def _layer(minis: bytes) -> bytes:
    """One concrete 0x03 layer chunk holding the given mini bytes."""
    return chunk(LAYER_ID, minis)


def _full_layer_minis(scale=215.0, z=0.0, tilt=0.0, lock=0, hard=0,
                      surface=2, hole=0) -> bytes:
    """All seven promoted minis with authorable defaults (surface 2 = Dirt)."""
    return (mini(0x07, _f32(scale)) + mini(0x08, _f32(z))
            + mini(0x09, _f32(tilt)) + mini(0x0D, bytes((lock,)))
            + mini(0x12, bytes((hard,))) + mini(0x14, struct.pack("<I", surface))
            + mini(0x23, bytes((hole,))))


def _layer_map(*layers: bytes) -> bytes:
    """Wrapped land map: props (water mini) + layer-list with the given
    layer chunk byte-strings as children."""
    props = chunk(0x00, mini(29, b"W.TGA\x00"))
    body = chunk(0x01, chunk(0x101, props + chunk(0x02, b"".join(layers))))
    return file(properties_chunk(mini(0x08, b"\x00\x00")), body)


def _view(data: bytes) -> MapView:
    return MapView(parse(data), kind="land")


# --- §2.1 regressions: concrete typed semantics vs wildcard routing -------

def test_mixed_children_typed_reads_see_only_0x03():
    data = _layer_map(
        _layer(_full_layer_minis(scale=111.0)),
        chunk(FOREIGN_LAYER_ID, mini(0x07, _f32(999.0))),
        _layer(_full_layer_minis(scale=222.0)),
    )
    view = _view(data)
    slot0 = view.get("terrain.layer_texture_scale", target={"slot": 0})
    slot1 = view.get("terrain.layer_texture_scale", target={"slot": 1})
    assert slot0.value == 111.0
    assert slot1.value == 222.0          # foreign child does NOT occupy a slot
    # And the file round-trips byte-identically with the foreign child intact.
    assert parse(data).to_bytes() == data

    foreign = chunk(FOREIGN_LAYER_ID, mini(0x07, _f32(999.0)))
    after, results = apply_edits(
        data,
        [SetField("terrain.layer_texture_scale", {"slot": 1}, 444.0)],
        kind="land")
    assert [r.status for r in results] == ["applied"]
    view_after = _view(after)
    assert view_after.get("terrain.layer_texture_scale",
                          target={"slot": 1}).value == 444.0
    assert view_after.get("terrain.layer_texture_scale",
                          target={"slot": 0}).value == 111.0
    assert foreign in after


def test_foreign_child_still_decodes_as_mini_body():
    # Wildcard ROUTING is untouched: a foreign layer-list child decodes as a
    # MiniBody, not RawBody (byte round-trip alone cannot distinguish this).
    data = _layer_map(chunk(FOREIGN_LAYER_ID, mini(0x07, _f32(5.0))))
    ted = parse(data)
    wrapper = next(n for n in ted.roots if n.type_id == 0x01)
    terrain = next(n for n in wrapper.body.children if n.type_id == 0x101)
    layer_list = next(n for n in terrain.body.children if n.type_id == 0x02)
    (foreign,) = layer_list.body.children
    assert foreign.type_id == FOREIGN_LAYER_ID
    assert isinstance(foreign.body, MiniBody)


def test_degraded_foreign_child_does_not_poison_concrete_placement():
    # A malformed foreign child (mini tiling overrun: declared length runs
    # past the body) records a degradation, but the CONCRETE 0x03 layer
    # still resolves for typed read AND write, and the foreign raw bytes
    # pass through unchanged.
    malformed = chunk(FOREIGN_LAYER_ID, bytes((0x07, 200)) + b"\x01\x02")
    data = _layer_map(_layer(_full_layer_minis()), malformed)
    ted = parse(data)
    assert ted.degradations, "fixture must actually record a degradation"

    view = MapView(ted, kind="land")
    read = view.get("terrain.layer_texture_scale", target={"slot": 0})
    assert read.state == "value" and read.value == 215.0

    after, results = apply_edits(
        data,
        [SetField("terrain.layer_texture_scale", {"slot": 0}, 333.0)],
        kind="land")
    assert [r.status for r in results] == ["applied"]
    assert malformed in after            # foreign bytes byte-preserved


# --- §4.1 slot-targeted round-trips per codec class -----------------------

def _two_slot_map() -> bytes:
    return _layer_map(_layer(_full_layer_minis()),
                      _layer(_full_layer_minis()))


def test_f32_scale_and_radians_angle_write_round_trip():
    after, results = apply_edits(
        _two_slot_map(),
        [SetField("terrain.layer_texture_scale", {"slot": 1}, 333.0),
         SetField("terrain.layer_z_angle", {"slot": 1}, 60.0),
         SetField("terrain.layer_tilt_angle", {"slot": 1}, 15.0)],
        kind="land")
    assert [r.status for r in results] == ["applied"] * 3
    view = _view(after)
    assert view.get("terrain.layer_texture_scale", target={"slot": 1}).value == 333.0
    # f32_radians codec: API value is DEGREES, storage radians (60° ≈ 1.0472).
    assert view.get("terrain.layer_z_angle", target={"slot": 1}).value == pytest.approx(60.0)
    assert view.get("terrain.layer_tilt_angle", target={"slot": 1}).value == pytest.approx(15.0)
    assert struct.pack("<f", 1.0471975511965976) in after   # radians on disk
    # slot 0 untouched
    assert view.get("terrain.layer_texture_scale", target={"slot": 0}).value == 215.0


def test_u8_flag_and_enum_write_round_trip():
    after, results = apply_edits(
        _two_slot_map(),
        [SetField("terrain.layer_hole", {"slot": 0}, 1),
         SetField("terrain.layer_lock", {"slot": 0}, 1),
         SetField("terrain.layer_hard_edge", {"slot": 0}, 1),
         SetField("terrain.layer_surface_type", {"slot": 0}, "Snow")],
        kind="land")
    assert [r.status for r in results] == ["applied"] * 4
    view = _view(after)
    assert view.get("terrain.layer_hole", target={"slot": 0}).value == 1
    assert view.get("terrain.layer_lock", target={"slot": 0}).value == 1
    assert view.get("terrain.layer_hard_edge", target={"slot": 0}).value == 1
    assert view.get("terrain.layer_surface_type", target={"slot": 0}).value == "Snow"


# --- §4.6 the pass24 shininess control cycle ------------------------------

def _all_minis_layer(shininess=64.0) -> bytes:
    return _layer(_full_layer_minis()
                  + mini(0x06, _f32(shininess))
                  + mini(0x0A, struct.pack('<3f', 1.0, 1.0, 1.0))
                  + mini(0x0B, struct.pack('<3f', 0.3, 0.3, 0.3))
                  + mini(0x0C, b'X.TGA\x00')
                  + mini(0x13, b'XN.TGA\x00'))


def test_shininess_write_changes_only_the_target_mini_payload():
    before = _layer_map(_all_minis_layer(64.0), _all_minis_layer(80.0))
    assert _view(before).get(
        "terrain.layer_shininess", target={"slot": 0}).value == 64.0

    target_mini = mini(0x06, _f32(64.0))
    mini_start = before.index(target_mini)
    payload_start = mini_start + len(target_mini) - 4
    after, results = apply_edits(
        before,
        [SetField("terrain.layer_shininess", {"slot": 0}, 12.5)],
        kind="land")

    assert [r.status for r in results] == ["applied"]
    assert after == (before[:payload_start] + _f32(12.5)
                     + before[payload_start + 4:])
    view = _view(after)
    assert view.get("terrain.layer_shininess", target={"slot": 0}).value == 12.5
    assert view.get("terrain.layer_shininess", target={"slot": 1}).value == 80.0


@pytest.mark.parametrize("value", [0.5, 300.0, float("nan")])
def test_shininess_write_refuses_values_outside_finite_editor_range(value):
    with pytest.raises(ConstraintViolation):
        apply_edits(
            _layer_map(_all_minis_layer(), _all_minis_layer()),
            [SetField("terrain.layer_shininess", {"slot": 0}, value)],
            kind="land")


@pytest.mark.parametrize("value", [1.0, 256.0])
def test_shininess_write_accepts_inclusive_editor_range_bounds(value):
    after, results = apply_edits(
        _layer_map(_all_minis_layer(), _all_minis_layer()),
        [SetField("terrain.layer_shininess", {"slot": 0}, value)],
        kind="land")
    assert [r.status for r in results] == ["applied"]
    assert _view(after).get(
        "terrain.layer_shininess", target={"slot": 0}).value == value


def test_eseries_layer_rows_write_round_trip():
    # 2026-08-31 e-series promotion: diffuse/specular (isolated Color-dialog
    # cycles, m:10/m:11) and normal (isolated Bump Texture pick, m:19).
    before = _layer_map(_all_minis_layer(), _all_minis_layer())
    after, results = apply_edits(
        before,
        [SetField("terrain.layer_diffuse", {"slot": 0}, (1.0, 0.0, 0.0)),
         SetField("terrain.layer_specular", {"slot": 0}, (0.0, 0.0, 1.0)),
         SetField("terrain.layer_normal", {"slot": 0}, "w_512temperategrnd01_b")],
        kind="land")
    assert [r.status for r in results] == ["applied"] * 3
    view = _view(after)
    assert view.get("terrain.layer_diffuse", target={"slot": 0}).value == (1.0, 0.0, 0.0)
    assert view.get("terrain.layer_specular", target={"slot": 0}).value == (0.0, 0.0, 1.0)
    assert view.get("terrain.layer_normal", target={"slot": 0}).value == "w_512temperategrnd01_b"
    # slot 1 untouched
    assert view.get("terrain.layer_diffuse", target={"slot": 1}).value == (1.0, 1.0, 1.0)
    # the coupling is one-directional: a normal (bump) write must NOT touch the
    # color texture — only a layer_color write derives the bump (0x0C -> 0x13).
    assert view.get("terrain.layer_color", target={"slot": 0}).value == "X.TGA"


def test_layer_color_write_couples_derived_bump():
    # Promoting layer_color replicates the editor's Color Texture picker: the
    # picker is the ONLY way to change a layer's color, and it always derives
    # the bump = color + "_b" into mini 0x13 (e-series e3: color
    # w_512temperategrnd00 -> bump w_512temperategrnd00_b). So a faithful,
    # editor-valid write couples the bump via a value-transforming concomitant.
    before = _layer_map(_all_minis_layer(), _all_minis_layer())
    after, results = apply_edits(
        before,
        [SetField("terrain.layer_color", {"slot": 0}, "w_myterrain")],
        kind="land")
    assert [r.status for r in results] == ["applied"]
    view = _view(after)
    assert view.get("terrain.layer_color", target={"slot": 0}).value == "w_myterrain"
    # the derived bump concomitant landed on mini 0x13
    assert view.get("terrain.layer_normal", target={"slot": 0}).value == "w_myterrain_b"
    # slot 1 untouched (both color and its bump)
    assert view.get("terrain.layer_color", target={"slot": 1}).value == "X.TGA"
    assert view.get("terrain.layer_normal", target={"slot": 1}).value == "XN.TGA"


def test_layer_color_bump_coupling_needs_the_bump_mini_present():
    # The concomitant targets an existing mini 0x13; if the layer carries no
    # bump mini the write refuses cleanly (absent concomitant) rather than
    # silently dropping the derived bump.
    color_only = _layer(_full_layer_minis() + mini(0x0C, b"X.TGA\x00"))
    with pytest.raises(FieldAbsent):
        apply_edits(_layer_map(color_only),
                    [SetField("terrain.layer_color", {"slot": 0}, "w_new")],
                    kind="land")


def test_layer_color_latin1_companion_refused_before_file_write(tmp_path):
    before = _layer_map(_all_minis_layer())
    path = tmp_path / "layer.ted"
    path.write_bytes(before)
    color = bytes.fromhex("f6 3f b1 3e d0 f3 ce bd").decode("latin-1")
    with pytest.raises(ConstraintViolation, match=
                       "companion 'terrain.layer_normal'.*asciiz_or_unset"):
        apply_file(path, [SetField("terrain.layer_color", {"slot": 0}, color)],
                   kind="land", backup=True)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_layer_color_unset_is_refused_before_file_write(tmp_path):
    before = _layer_map(_all_minis_layer())
    path = tmp_path / "layer.ted"
    path.write_bytes(before)
    with pytest.raises(ConstraintViolation, match="unset value"):
        apply_file(path, [SetField("terrain.layer_color", {"slot": 0}, None)],
                   kind="land", backup=True)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_shipped_latin1_color_decodes_and_reencodes_through_owning_row():
    payload = bytes.fromhex("f6 3f b1 3e d0 f3 ce bd 00")
    data = _layer_map(_layer(mini(12, payload) + mini(19, b"XN.TGA\x00")))
    read = _view(data).get("terrain.layer_color", target={"slot": 0})
    assert read.state == "value"
    assert read.value == payload[:-1].decode("latin-1")
    assert REGISTRY["terrain.layer_color"].codec.encode(read.value) == payload


def test_layer_color_validates_existing_bump_with_owning_row_codec():
    data = _layer_map(_layer(mini(12, b"X.TGA\x00")
                            + mini(19, b"\xf6_b\x00")))
    with pytest.raises(CodecMismatch, match="terrain.layer_normal"):
        apply_edits(data, [SetField("terrain.layer_color", {"slot": 0}, "new")],
                    kind="land")


# --- §4.2 codec-aware constraint enforcement ------------------------------

@pytest.mark.parametrize("name", [
    "terrain.layer_hole", "terrain.layer_lock", "terrain.layer_hard_edge",
])
def test_u8_flag_rows_refuse_out_of_set_values(name):
    before = _two_slot_map()
    with pytest.raises(ConstraintViolation):
        apply_edits(before, [SetField(name, {"slot": 0}, 2)], kind="land")
    # refusal leaves the map untouched (apply_edits raised before writing)


def test_map_custom_2_refused_red_to_green():
    # map.custom carries {"values": (0, 1)} but a 2 write encodes today —
    # this is the spec's red→green hardening regression for the already-
    # promoted u8 flag row.
    props = properties_chunk(mini(0x0B, b"\x00"))
    body = chunk(0x01, chunk(0x101, chunk(0x00, mini(29, b"W.TGA\x00"))))
    data = file(props, body)
    with pytest.raises(ConstraintViolation):
        apply_edits(data, [SetField("map.custom", None, 2)], kind="land")


def test_surface_type_snow_accepted_and_out_of_table_rejected():
    before = _two_slot_map()
    after, results = apply_edits(
        before, [SetField("terrain.layer_surface_type", {"slot": 0}, "Snow")],
        kind="land")
    assert [r.status for r in results] == ["applied"]
    # Enum enforcement stays codec-owned: out-of-table NAME rejected by
    # encode; the blank editor index 17 has no name so it is unreachable
    #.
    with pytest.raises(ConstraintViolation):
        apply_edits(before,
                    [SetField("terrain.layer_surface_type", {"slot": 0},
                              "Blank17")],
                    kind="land")


# --- §4.3 byte-surgical invariance ----------------------------------------

def test_write_touches_only_the_targeted_mini_payload():
    before = _two_slot_map()
    after, _ = apply_edits(
        before, [SetField("terrain.layer_hole", {"slot": 1}, 1)],
        kind="land")
    assert len(after) == len(before)
    diffs = [i for i, (a, b) in enumerate(zip(before, after)) if a != b]
    assert len(diffs) == 1               # a u8 flag flip is one byte


# --- §4.4 slot-less semantics: the three classes --------------------------

@pytest.mark.parametrize(("name", "value"), [
    ("terrain.layer_hole", 1),
    ("terrain.layer_shininess", 12.5),
])
def test_slotless_write_multi_slot_refuses_duplicate_target(name, value):
    with pytest.raises(DuplicateTarget):
        apply_edits(
            _layer_map(_all_minis_layer(), _all_minis_layer()),
            [SetField(name, None, value)], kind="land")


def test_slotless_write_single_carrier_resolves():
    # Two layers, but only slot 1 carries mini 0x23: resolution filters
    # candidates to mini-carrying slots (ted_views mini-scoped ambiguity).
    bare = _layer(mini(0x07, _f32(100.0)))
    carrier = _layer(_full_layer_minis())
    after, results = apply_edits(
        _layer_map(bare, carrier),
        [SetField("terrain.layer_hole", None, 1)], kind="land")
    assert [r.status for r in results] == ["applied"]
    assert _view(after).get("terrain.layer_hole", target={"slot": 1}).value == 1


def test_slotless_write_absent_mini_reports_absence():
    bare = _layer(mini(0x07, _f32(100.0)))
    with pytest.raises(FieldAbsent):
        apply_edits(_layer_map(bare),
                    [SetField("terrain.layer_hole", None, 1)], kind="land")


# --- §4.5 out-of-range slot -----------------------------------------------

def test_out_of_range_slot_refuses():
    before = _two_slot_map()
    with pytest.raises(FieldAbsent):
        apply_edits(before,
                    [SetField("terrain.layer_hole", {"slot": 7}, 1)],
                    kind="land")


# --- §4.9 guarded real-map integration (auto-skip without an install) -----

_INSTALL = Path(os.environ.get(
    'EAW_INSTALL',
    r'C:\Program Files (x86)\Steam\steamapps\common\Star Wars Empire at War'))
_MAPS_MEG = _INSTALL / 'corruption' / 'Data' / 'maps.meg'


@pytest.mark.skipif(not _MAPS_MEG.exists(),
                    reason='no EaW installation with maps.meg available')
def test_real_map_write_revert_cycle():
    from eaw_formats import meg_format
    archive = meg_format.parse(_MAPS_MEG.read_bytes())
    before = None
    for entry in archive.entries:
        if not entry.name.upper().endswith('.TED'):
            continue
        data = archive.read(entry)
        try:
            view = MapView(parse(data), kind='land')
        except Exception:
            continue
        read = view.get('terrain.layer_texture_scale', target={'slot': 0})
        if read.state == 'value':
            before, original = data, read
            break
    if before is None:
        pytest.fail('installed maps.meg contains no map with a slot-0 '
                    'texture-scale mini — TED reader or registry regressed')
    after, results = apply_edits(
        before,
        [SetField('terrain.layer_texture_scale', {'slot': 0}, 333.25)],
        kind='land')
    assert [r.status for r in results] == ['applied']
    reverted, results = apply_edits(
        after,
        [SetField('terrain.layer_texture_scale', {'slot': 0}, original.value)],
        kind='land')
    assert [r.status for r in results] == ['applied']
    assert reverted == before
