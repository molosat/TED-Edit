"""Stored paths in the sidecar (X4, P8-D4): apply records, the restore rule,
the ``paths`` key and the sidecars this build did not write."""

import base64
import json
import math
import zlib
from dataclasses import replace

import numpy as np
import pytest

from tededit import paths, sidecar
from tededit.features import TrackInfo
from tededit.paths import ApplyRecord, Recipe, StoredPath, TrackRef
from tededit.sidecar import ProtectRegion, Sidecar
from editing_helpers import app, flat_map  # noqa: F401

SQUARE = ((100.0, 100.0), (300.0, 100.0), (300.0, 300.0), (100.0, 300.0))
SHAPE = (33, 33)


def planes(seed=0, shape=SHAPE):
    rng = np.random.default_rng(seed)
    return {"heights": rng.integers(-32768, 32767, shape, dtype=np.int16),
            "layers": rng.integers(0, 16, shape, dtype=np.uint8),
            "passability": rng.integers(0, 0x200, shape, dtype=np.uint16)}


def record_over(index, before, after, shape=SHAPE, track=None):
    index = np.asarray(index)
    return paths.make_record(shape, index, {k: v.reshape(-1)[index] for k, v in before.items()},
                             {k: v.reshape(-1)[index] for k, v in after.items()}, track)


def a_record(seed=3):
    index = np.sort(np.random.default_rng(seed).choice(SHAPE[0] * SHAPE[1], 40, replace=False))
    return record_over(index, planes(1), planes(2), track=TrackRef(2, "ab" * 32))


def stored(name="Path 1", record=None, recipe=None):
    return StoredPath(name, ((100.0, 200.0), (300.0, 200.0), (500.0, 260.0)),
                      recipe or paths.PRESETS["Road"], record)


def test_record_round_trip():
    record = a_record()
    data = paths.record_to_json(record)
    assert paths.record_from_json(json.loads(json.dumps(data))) == record
    assert "\\r" not in json.dumps(data) and "\r" not in json.dumps(data)
    index, arrays = paths.record_arrays(record)
    assert index.dtype == np.intp and len(index) == 40
    assert arrays["heights"][0].dtype == np.dtype("<i2") and arrays["passability"][1].dtype == np.dtype("<u2")


def _encode(raw):
    return base64.b64encode(zlib.compress(raw, 6)).decode("ascii")


@pytest.mark.parametrize("case", ["bad_base64", "bad_zlib", "short_plane", "shape_not_pair", "index_not_string"])
def test_record_from_json_rejects(case):
    data = paths.record_to_json(a_record())
    if case == "bad_base64":
        data["index"] = "@@@not base64@@@"
    elif case == "bad_zlib":
        data["index"] = base64.b64encode(b"not zlib at all").decode("ascii")
    elif case == "short_plane":
        before, after = data["planes"]["heights"]
        data["planes"]["heights"] = [_encode(b"\0" * 10), after]
    elif case == "shape_not_pair":
        data["shape"] = [33]
    else:
        data["index"] = 5
    assert paths.record_from_json(data) is None


def test_restore_exact_matches_per_plane():
    base = {"heights": np.zeros(SHAPE, np.int16), "layers": np.zeros(SHAPE, np.uint8)}
    after = {"heights": np.full(SHAPE, -30, np.int16), "layers": np.full(SHAPE, 2, np.uint8)}
    index = np.arange(100, 110)
    record = record_over(index, base, after)
    current = {"heights": np.zeros(SHAPE, np.int16), "layers": np.zeros(SHAPE, np.uint8)}
    current["heights"].reshape(-1)[index] = -30
    current["layers"].reshape(-1)[index] = 2
    current["heights"].reshape(-1)[index[:3]] = -10
    current["layers"].reshape(-1)[index[9]] = 3
    restored = paths.restore(current, record, None)
    h, layers = current["heights"].reshape(-1), current["layers"].reshape(-1)
    assert (h[index[3:]] == 0).all() and (h[index[:3]] == -10).all()
    assert (layers[index[:9]] == 0).all() and layers[index[9]] == 3
    assert restored.kept_vertices == 4 and not restored.stale
    assert sorted(restored.kept["heights"].tolist()) == index[:3].tolist()
    assert restored.kept["layers"].tolist() == [index[9]]
    assert restored.box == (slice(3, 4), slice(1, 11))


def test_restore_leaves_protected_vertices():
    base = {"heights": np.zeros(SHAPE, np.int16)}
    after = {"heights": np.full(SHAPE, -30, np.int16)}
    index = np.arange(100, 110)
    record = record_over(index, base, after)
    current = {"heights": np.zeros(SHAPE, np.int16)}
    current["heights"].reshape(-1)[index] = -30
    protected = np.zeros(SHAPE, bool)
    protected.reshape(-1)[index[:2]] = True
    restored = paths.restore(current, record, protected)
    h = current["heights"].reshape(-1)
    assert (h[index[:2]] == -30).all() and (h[index[2:]] == 0).all()
    assert restored.protected_kept == 2 and restored.kept_vertices == 0
    assert len(restored.kept["heights"]) == 0


def test_restore_of_another_size_restores_nothing():
    record = a_record()
    current = planes(5, (65, 65))
    copies = {k: v.copy() for k, v in current.items()}
    restored = paths.restore(copies, record, None)
    assert restored.stale and restored.box is None
    for name in current:
        assert (copies[name] == current[name]).all()


def info(points=((0.0, 0.0, 0.0), (100.0, 0.0, 0.0)), texture="W_Road.tga", raw="11" * 32):
    return TrackInfo(texture, points, (20.0, 20.0), (("track_type", 0),), raw)


def test_track_fingerprint_and_resolve():
    a, b = info(), info(texture="W_River.tga", raw="22" * 32)
    moved = info(points=((0.0, 0.0, 0.0), (120.0, 0.0, 0.0)), raw="33" * 32)
    ref = TrackRef(0, paths.track_fingerprint(a), a.raw_sha256)
    assert len(ref.fingerprint) == 64
    assert paths.resolve_track((a, b), ref) == 0
    # Only the recorded index, and only when no other track has the same bytes.
    assert paths.resolve_track((b, a), ref) is None
    assert paths.resolve_track((a, a), ref) is None
    assert paths.resolve_track((a, a), TrackRef(5, ref.fingerprint, ref.raw)) is None
    assert paths.resolve_track((moved, b), ref) is None
    assert paths.resolve_track((), ref) is None
    # The same decoded fields over other raw bytes (an unknown chunk): not proven.
    opaque = info(raw="44" * 32)
    assert paths.track_fingerprint(opaque) == ref.fingerprint
    assert paths.resolve_track((opaque, b), ref) is None
    # A record without the raw hash (written before it) never proves a track.
    assert paths.resolve_track((a, b), TrackRef(0, ref.fingerprint)) is None
    assert paths.resolve_track((info(raw=None), b), TrackRef(0, ref.fingerprint)) is None


def test_track_raw_hash_round_trips_and_is_optional():
    record = replace(a_record(), track=TrackRef(2, "ab" * 32, "cd" * 32))
    data = paths.record_to_json(record)
    assert data["track"]["raw"] == "cd" * 32
    assert paths.record_from_json(data) == record
    del data["track"]["raw"]
    assert paths.record_from_json(data).track == TrackRef(2, "ab" * 32, None)


@pytest.mark.parametrize("recipe", [paths.PRESETS["Path carve"], paths.PRESETS["Cliff"],
                                    replace(paths.PRESETS["Road"], texture_slot=2)])
@pytest.mark.parametrize("plane", ["heights", "layers", "passability"])
def test_record_missing_any_plane_is_held(plane, recipe):
    # Every record holds all three planes, whatever its latest recipe paints
    # (earlier recipes' entries are carried), so any missing plane is damage.
    item = paths.path_to_json(stored(record=a_record(), recipe=recipe))
    del item["record"]["planes"][plane]
    value, messages = sidecar.from_json({"format": 1, "paths": {"format": 1, "items": [item]}})
    path = value.paths[0]
    assert path.record is None and path.held() and "unreadable" in messages[0]
    assert sidecar.to_json(value)["paths"]["items"][0]["record"] == item["record"]


def test_unknown_record_and_track_fields_round_trip():
    item = paths.path_to_json(stored(record=a_record()))
    item["record"]["future_metadata"] = {"by": "a newer build"}
    item["record"]["track"]["future_metadata"] = 7
    value, messages = sidecar.from_json({"format": 1, "paths": {"format": 1, "items": [item]}})
    assert messages == () and value.paths[0].record == a_record() and not value.paths[0].held()
    assert sidecar.to_json(value)["paths"]["items"][0]["record"] == item["record"]
    # A new record replaces the source; the old JSON is never written for it.
    other = replace(value.paths[0], record=replace(a_record(), track=None))
    written = sidecar.to_json(replace(value, paths=(other,)))["paths"]["items"][0]["record"]
    assert "future_metadata" not in written and written["track"] is None


def test_sidecar_round_trip_with_paths(tmp_path):
    value = Sidecar((ProtectRegion("Region 1", SQUARE),),
                    paths=(stored("Road A", a_record()), stored("Road B", recipe=paths.PRESETS["River"])))
    path = tmp_path / "m.tededit.json"
    sidecar.write(path, value)
    assert sidecar.read(path) == (value, ())
    data = json.loads(path.read_bytes())
    assert data["format"] == 1 and data["paths"]["format"] == sidecar.PATHS_FORMAT == 1
    assert b"\r" not in path.read_bytes()


def test_sidecar_without_paths_writes_what_m1_wrote(tmp_path):
    region = ProtectRegion("Region 1", SQUARE)
    assert set(sidecar.to_json(Sidecar(protect=(region,)))) == {"format", "protect"}
    path = tmp_path / "m.tededit.json"
    m1 = {"format": 1, "protect": [{"name": "Region 1", "polygon": [list(p) for p in SQUARE]}],
          "future": {"x": 1}}
    path.write_text(json.dumps(m1, indent=1) + "\n", encoding="utf-8", newline="\n")
    original = path.read_bytes()
    value, messages = sidecar.read(path)
    assert messages == ()
    sidecar.write(path, value)
    assert path.read_bytes() == original


def test_newer_paths_format_is_kept_verbatim(tmp_path):
    raw = {"format": 2, "items": [{"x": 1}]}
    data = {"format": 1, "protect": [{"name": "a", "polygon": [list(p) for p in SQUARE]}], "paths": raw}
    value, messages = sidecar.from_json(data)
    assert value.paths == () and sidecar.paths_unreadable(value)
    assert len(messages) == 1 and "paths format 2" in messages[0]
    assert value.protect == (ProtectRegion("a", SQUARE),)
    assert sidecar.to_json(value)["paths"] == raw
    junk, messages = sidecar.from_json({"format": 1, "paths": [1, 2]})
    assert sidecar.paths_unreadable(junk) and "not readable" in messages[0]
    assert sidecar.to_json(junk)["paths"] == [1, 2]
    # Edits elsewhere keep the raw value.
    region_added = replace(value, protect=())
    assert sidecar.to_json(region_added)["paths"] == raw
    assert not sidecar.paths_unreadable(Sidecar())


def test_unknown_item_keys_are_kept():
    item = paths.path_to_json(stored())
    item["colour"] = "red"
    value, messages = sidecar.from_json({"format": 1, "paths": {"format": 1, "items": [item]}})
    assert messages == ()
    assert value.paths[0].extra == (("colour", '"red"'),)
    assert sidecar.to_json(value)["paths"]["items"][0]["colour"] == "red"


def test_unreadable_items_and_records():
    single = paths.path_to_json(stored())
    single["points"] = [[1, 2], [1, 2]]
    bad_record = paths.path_to_json(stored(record=a_record()))
    bad_record["record"]["index"] = "!!"
    value, messages = sidecar.from_json({"format": 1, "paths": {"format": 1, "items": [single, bad_record]}})
    assert len(value.paths) == 1 and value.paths[0].record is None
    assert messages[0] == "1 unreadable paths kept as written (not shown)"
    assert sidecar.to_json(value)["paths"]["items"][0] == single
    assert messages[1] == "1 path apply records unreadable (kept; those paths cannot be applied)"
    # Unknown means don't touch: the record is kept verbatim and the path held.
    assert value.paths[0].held()
    assert sidecar.to_json(value)["paths"]["items"][1]["record"] == bad_record["record"]
    renamed = replace(value, paths=(replace(value.paths[0], name="Other"),))
    written = sidecar.to_json(renamed)["paths"]["items"]
    assert written[0] == single and written[1]["record"] == bad_record["record"]


def test_unknown_recipe_keys_and_values_round_trip():
    item = paths.path_to_json(stored())
    item["recipe"]["shoulder"] = {"width": 12}
    value, messages = sidecar.from_json({"format": 1, "paths": {"format": 1, "items": [item]}})
    assert messages == () and not value.paths[0].held()
    assert sidecar.to_json(value)["paths"]["items"][0]["recipe"] == item["recipe"]
    newer = paths.path_to_json(stored())
    newer["recipe"]["kind"] = "Canal"
    newer["recipe"]["lining"] = "stone"
    value, messages = sidecar.from_json({"format": 1, "paths": {"format": 1, "items": [newer]}})
    assert value.paths[0].held() and value.paths[0].recipe.kind == "Corridor"
    assert "does not know" in messages[0]
    edited = replace(value, protect=(ProtectRegion("a", SQUARE),),
                     paths=(replace(value.paths[0], name="Other", points=((0.0, 0.0), (50.0, 0.0))),))
    assert sidecar.to_json(edited)["paths"]["items"][0]["recipe"] == newer["recipe"]


def test_read_prefixes_path_messages(tmp_path):
    single = paths.path_to_json(stored())
    single["points"] = [[1, 2]]
    path = tmp_path / "m.tededit.json"
    path.write_text(json.dumps({"format": 1, "paths": {"format": 1, "items": [single]}}), encoding="utf-8")
    value, messages = sidecar.read(path)
    assert messages == ("Sidecar m.tededit.json: 1 unreadable paths kept as written (not shown)",)


def test_held_record_of_another_size_keeps_its_original_json():
    item = paths.path_to_json(stored(record=a_record()))
    item["record"]["future_metadata"] = {"by": "a newer build"}
    item["record"]["track"]["future_metadata"] = 7
    value, _ = sidecar.from_json({"format": 1, "paths": {"format": 1, "items": [item]}})
    checked, messages = sidecar.validate(value, (65, 65))
    assert checked.paths[0].held() and "do not fit" in messages[0]
    assert sidecar.to_json(checked)["paths"]["items"][0]["record"] == item["record"]


def test_validate_holds_records_of_another_size():
    value = Sidecar(paths=(stored(record=a_record()),))
    checked, messages = sidecar.validate(value, (65, 65))
    assert checked.paths[0].record is None and checked.paths[0].points == value.paths[0].points
    assert checked.paths[0].held()
    assert sidecar.to_json(checked)["paths"]["items"][0]["record"] == paths.record_to_json(a_record())
    assert messages == ("1 path apply records do not fit the map's size (kept; those paths cannot be applied)",)
    same, none = sidecar.validate(value, SHAPE)
    assert same is value and none == ()


@pytest.mark.parametrize("kind", ["shift", "rotate", "resize"])
def test_transform_moves_points_and_drops_records(kind):
    value = Sidecar(paths=(stored(record=a_record()),))
    old = value.paths[0].points
    moved, messages = sidecar.transform(value, kind, dx=2, dy=0, angle=90.0, old_shape=SHAPE,
                                        new_shape=SHAPE)
    points = moved.paths[0].points
    if kind == "shift":
        assert points == tuple((x + 40.0, y) for x, y in old)
    elif kind == "rotate":
        c, s = math.cos(math.radians(90.0)), math.sin(math.radians(90.0))
        assert points == tuple(sidecar.rotate_point(x, y, SHAPE[0] * 20.0 / 2, c, s) for x, y in old)
    else:
        assert points == old
    assert moved.paths[0].record is None
    assert any("path apply records dropped" in m and {"shift": "shift", "rotate": "rotation",
                                                       "resize": "resize"}[kind] in m for m in messages)
    kept, _ = sidecar.transform(value, "reset_passability", old_shape=SHAPE, new_shape=SHAPE)
    assert kept.paths[0].record == value.paths[0].record


def test_transform_keeps_both_the_reference_and_the_records_message():
    """Review (Minor): a shift that drops path records and leaves the
    reference image off the grid says both."""
    from test_reference_image import PLACED
    value = Sidecar(paths=(stored(record=a_record()),), reference=PLACED)
    _, messages = sidecar.transform(value, "shift", dx=1000, dy=0, old_shape=SHAPE, new_shape=SHAPE)
    assert any("path apply records dropped" in m for m in messages)
    assert any("reference image now lies outside the map" in m for m in messages)


def future_item(**recipe_changes):
    item = paths.path_to_json(stored(record=a_record()))
    item["record"]["future_metadata"] = {"by": "a newer build"}
    item["record"]["track"]["future_metadata"] = 7
    item["recipe"].update(recipe_changes)
    return item


@pytest.mark.parametrize("kind", ["shift", "rotate", "resize"])
def test_transforms_keep_a_held_path_verbatim(kind):
    # Held for an unknown recipe value: Shift, Rotate and Resize leave its
    # record and recipe JSON exactly, and it stays held.
    item = future_item(kind="Canal", lining="stone")
    value, _ = sidecar.from_json({"format": 1, "paths": {"format": 1, "items": [item]}})
    assert value.paths[0].held()
    moved, messages = sidecar.transform(value, kind, dx=2, dy=0, angle=90.0, old_shape=SHAPE,
                                        new_shape=SHAPE)
    assert moved.paths[0].held() and not any("dropped" in m for m in messages)
    written = sidecar.to_json(moved)["paths"]["items"][0]
    assert written["record"] == item["record"] and written["recipe"] == item["recipe"]
    again, _ = sidecar.from_json(sidecar.to_json(moved))
    assert again.paths[0].held()
    assert sidecar.to_json(again)["paths"]["items"][0]["record"] == item["record"]


def test_held_marker_on_a_valid_record_stays_held():
    item = future_item()
    item["held"] = "kept by hand"
    value, messages = sidecar.from_json({"format": 1, "paths": {"format": 1, "items": [item]}})
    path = value.paths[0]
    assert path.record is None and path.held() == "Path 1 is held: kept by hand"
    assert any("held paths kept" in m for m in messages)
    assert sidecar.to_json(value)["paths"]["items"][0] == item
    # A marker that is not text still holds.
    item["held"] = True
    value, _ = sidecar.from_json({"format": 1, "paths": {"format": 1, "items": [item]}})
    assert value.paths[0].held() and value.paths[0].record is None


@pytest.mark.parametrize("marker", [None, 0, False, [], {}, "", "   "])
def test_any_held_key_holds_and_round_trips(marker):
    item = future_item()
    item["held"] = marker
    value, _ = sidecar.from_json({"format": 1, "paths": {"format": 1, "items": [item]}})
    assert value.paths[0].held() and value.paths[0].record is None
    assert sidecar.to_json(value)["paths"]["items"][0] == item


@pytest.mark.parametrize("why", ["marker", "unreadable", "grid"])
def test_held_paths_keep_a_sparse_recipe_verbatim(why):
    item = future_item()
    item["recipe"] = {"carve": 40}
    if why == "marker":
        item["held"] = "kept by hand"
    elif why == "unreadable":
        item["record"]["index"] = "!!"
    value, _ = sidecar.from_json({"format": 1, "paths": {"format": 1, "items": [item]}})
    if why == "grid":
        value, _ = sidecar.validate(value, (65, 65))
    assert value.paths[0].held()
    written = sidecar.to_json(value)["paths"]["items"][0]
    assert written["recipe"] == {"carve": 40} and written["record"] == item["record"]


@pytest.mark.parametrize("top", [{"format": 2}, {"protect": {"oops": 1}}, {"format": "two"}])
def test_unreadable_top_level_is_kept_verbatim(top):
    data = {"format": 1, "protect": [], "paths": {"format": 1, "items": [future_item()]}, "x": [1]}
    data.update(top)
    value, messages = sidecar.from_json(data)
    assert value.raw_top is not None and sidecar.paths_unreadable(value) and messages
    assert sidecar.to_json(value) == data
    again, _ = sidecar.from_json(sidecar.to_json(value))
    assert again.raw_top is not None and sidecar.to_json(again) == data


def test_unreadable_held_item_keeps_its_bytes():
    item = future_item()
    item["points"] = [[100, 200, 5], [300, 200, 5]]       # 3-D: a newer build's points
    item["held"] = None
    value, messages = sidecar.from_json({"format": 1, "paths": {"format": 1, "items": [item]}})
    assert value.paths == () and "kept as written" in messages[0]
    assert sidecar.to_json(value)["paths"]["items"] == [item]


def test_unreadable_items_are_marked_held_by_a_transform():
    plain = {"name": "N", "points": [[1, 2, 3]], "recipe": {}, "record": None}
    value, _ = sidecar.from_json({"format": 1, "paths": {"format": 1, "items": [plain, [7]]}})
    moved, _ = sidecar.transform(value, "shift", dx=1, dy=0, old_shape=SHAPE, new_shape=SHAPE)
    written = sidecar.to_json(moved)["paths"]["items"]
    assert written[0] == {**plain, "held": "the map was changed by a shift"} and written[1] == [7]


def test_held_item_keeps_integer_points_and_absent_keys():
    item = {"name": "H", "points": [[200, 640], [1080, 640]], "recipe": {"carve": 40}, "held": None,
            "future": {"a": 1}}
    value, _ = sidecar.from_json({"format": 1, "paths": {"format": 1, "items": [item]}})
    assert value.paths[0].held()
    assert json.dumps(sidecar.to_json(value)["paths"]["items"][0]) == json.dumps(item)
    renamed = replace(value, paths=(replace(value.paths[0], name="K"),))
    assert sidecar.to_json(renamed)["paths"]["items"][0] == {**item, "name": "K"}


def test_every_hold_writes_the_marker():
    unreadable = future_item()
    unreadable["record"]["index"] = "!!"
    unknown = future_item(grade="Terrace down")
    value, _ = sidecar.from_json({"format": 1, "paths": {"format": 1, "items": [unreadable, unknown]}})
    grid, _ = sidecar.validate(Sidecar(paths=(stored(record=a_record()),)), (65, 65))
    for checked in (value, grid):
        for item in sidecar.to_json(checked)["paths"]["items"]:
            assert isinstance(item["held"], str) and item["held"]


def test_protect_edits_keep_the_paths(app, flat_map):
    from test_mirror_strokes import hub_for
    hub = hub_for(flat_map)
    doc = flat_map
    doc.set_sidecar(replace(doc.sidecar, paths=(stored(),)), label="Add path")
    kept = doc.sidecar.paths
    assert hub.protect.add(SQUARE)
    assert doc.sidecar.paths == kept
    hub.protect.select(0)
    assert hub.protect.delete()
    assert doc.sidecar.paths == kept
    assert hub.protect.add(SQUARE)
    hub.prompts.answers = ["Yes"]
    assert hub.protect.clear()
    assert doc.sidecar.paths == kept and doc.sidecar.protect == ()
