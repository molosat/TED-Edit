"""Plan and apply a stored path (X4) in the document: one undo entry, the
re-apply rule (P8-K4), protection (P8-K2), the path's own track, and
refusals that change nothing."""

import json
import statistics
import time
from dataclasses import replace

import numpy as np
import pytest

from tededit import kernel, paths
from tededit.document import APPLY_PATH, MapDocument
from tededit.features import Capability
from tededit.paths import PRESETS, Recipe, StoredPath
from tededit.sidecar import ProtectRegion, Sidecar
from editing_helpers import big_map, path_map, object_offsets, read_only_map, fx, make_map  # noqa: F401
from test_map_transform import canvas_map  # noqa: F401
from test_river_passability import kernel_cells

ROAD = ((200.0, 640.0), (640.0, 640.0), (1080.0, 640.0))
# The kernel river rule marks nothing under an exactly horizontal track
# (its ribbon normal divides by dy), as the game does: rivers slant.
SLANT = ((200.0, 600.0), (640.0, 640.0), (1080.0, 700.0))
CARVE = replace(PRESETS["Path carve"], texture=True, texture_slot=2)
RIVER = replace(PRESETS["River"], texture_slot=2, end_height=-20.0)


def state(doc):
    return (doc.heights.tobytes(), doc.layers.tobytes(), doc.passability.tobytes(), doc.preview_bytes,
            doc.tracks, doc.objects, doc.sidecar, tuple(doc.history.labels), doc.dirty)


def apply(doc, path, index=None):
    return doc.apply_path(doc.plan_path(path, index=index))


def road(recipe, points=ROAD, name="Path 1"):
    return StoredPath(name, points, recipe)


def stored(doc, recipe=None, index=0):
    path = doc.sidecar.paths[index]
    return path if recipe is None else replace(path, recipe=recipe)


@pytest.fixture
def pmap(tmp_path):
    return path_map(tmp_path)


@pytest.fixture
def sloped(tmp_path):
    return path_map(tmp_path, slope=40)


def world(doc):
    return doc.heights.astype(np.float64) * doc.height_scale


def test_carve_and_paint_in_one_entry(pmap):
    doc = pmap
    labels = len(doc.history.labels)
    result = apply(doc, road(CARVE))
    assert len(doc.history.labels) == labels + 1 and doc.history.labels[-1] == APPLY_PATH
    assert result.changed > 0
    bed = world(doc)[32, 12:53]
    np.testing.assert_allclose(bed, -40.0, atol=doc.height_scale)
    assert (doc.layers[32, 12:53] == 2).all()
    assert (doc.layers[29, 12:53] == 0).all()       # 60 units out: past the texture's 50
    record = doc.sidecar.paths[0].record
    assert record is not None and record.shape == doc.heights.shape
    index, planes = paths.record_arrays(record)
    for name, (_, after) in planes.items():
        assert (getattr(doc, name).reshape(-1)[index] == after).all()
    assert doc.map_dirty and doc.sidecar_dirty


def without_history(value):
    return value[:7] + value[8:]


def test_undo_and_redo_restore_planes_tracks_and_records(pmap):
    doc = pmap
    before = state(doc)
    apply(doc, road(RIVER))
    after = state(doc)
    assert len(doc.tracks) == 2
    doc.undo()
    assert without_history(state(doc)) == without_history(before)
    doc.redo()
    assert without_history(state(doc)) == without_history(after)
    assert doc.sidecar.paths[0].record is not None


def test_same_recipe_twice_never_carves_twice(sloped):
    doc = sloped
    recipe = replace(PRESETS["Road"], texture_slot=2, carve=20.0)
    apply(doc, road(recipe))
    first = state(doc)
    record = doc.sidecar.paths[0].record
    plan = doc.plan_path(stored(doc), index=0)
    assert plan.kept_vertices == 0 and not plan.stale_record
    doc.apply_path(plan)
    assert state(doc)[:3] == first[:3]
    assert doc.sidecar.paths[0].record == record
    # Nothing changed: no entry.
    assert doc.history.labels == first[7]


def test_new_recipe_restores_the_old_footprint(pmap):
    doc = pmap
    wide = replace(PRESETS["Path carve"], width=120.0, carve=30.0)
    apply(doc, road(wide))
    assert (doc.heights[36, 14:50] != 0).all()        # 80 units out: the first bank
    apply(doc, stored(doc, replace(wide, width=60.0, carve=10.0)), index=0)
    assert (doc.heights[36, 14:50] == 0).all()        # beyond the new reach (70)
    assert (doc.heights[37:, :] == 0).all() and (doc.heights[:28, :] == 0).all()
    np.testing.assert_allclose(world(doc)[32, 12:53], -10.0, atol=doc.height_scale)


@pytest.mark.parametrize("grade", ["Descend", "Follow terrain"])
def test_edited_vertices_are_kept(tmp_path, grade):
    # The grade samples the ground under the record's "before" values, so the
    # edited (kept) ground does not pull it: the rest of the road matches a
    # map never edited, on every later re-apply too.
    recipe = replace(PRESETS["Path carve"], grade=grade, end_height=0.0, carve=30.0)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    doc = path_map(tmp_path / "a")
    twin = path_map(tmp_path / "b")
    apply(doc, road(recipe))
    apply(twin, road(recipe))
    rows, cols = slice(28, 37), slice(40, 50)
    raised = doc.heights[rows, cols] + 500
    assert doc._apply_plane("heights", rows, cols, raised.astype(np.int16), label="Raise")
    edited = np.zeros(doc.heights.shape, dtype=bool)
    edited[rows, cols] = True
    index, _ = paths.record_arrays(doc.sidecar.paths[0].record)
    in_record = np.zeros(doc.heights.size, dtype=bool)
    in_record[index] = True
    expected_kept = int(np.count_nonzero(edited.reshape(-1) & in_record))
    plan = doc.plan_path(stored(doc), index=0)
    assert plan.kept_vertices == expected_kept > 0
    doc.apply_path(plan)
    assert (doc.heights[rows, cols] == raised).all()
    np.testing.assert_array_equal(doc.heights[~edited], twin.heights[~edited])
    # A second re-apply still keeps them: the record carries their entries.
    plan = doc.plan_path(stored(doc), index=0)
    assert plan.kept_vertices == expected_kept
    doc.apply_path(plan)
    assert (doc.heights[rows, cols] == raised).all()
    np.testing.assert_array_equal(doc.heights[~edited], twin.heights[~edited])


def test_one_plane_edit_keeps_only_that_plane(pmap):
    doc = pmap
    apply(doc, road(CARVE))
    doc._apply_plane("layers", slice(32, 33), slice(20, 25), np.full((1, 5), 3, np.uint8), label="Paint")
    for carve in (20.0, 10.0):
        apply(doc, stored(doc, replace(CARVE, carve=carve)), index=0)
        np.testing.assert_allclose(world(doc)[32, 20:25], -carve, atol=doc.height_scale)
        assert (doc.layers[32, 20:25] == 3).all()
        assert (doc.layers[32, 26:30] == 2).all()


def square(x0, y0, x1, y1):
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def test_path_writes_honour_protection(pmap):
    doc = pmap
    doc.set_sidecar(Sidecar((ProtectRegion("Region 1", square(500, 560, 700, 720)),)), label="Protect region")
    guard = doc.protected.copy()
    planes = [doc.heights.copy(), doc.layers.copy(), doc.passability.copy()]
    recipe = replace(CARVE, passability="Water in the bed")
    result = apply(doc, road(recipe))
    assert result.protected_kept > 0
    for before, after in zip(planes, (doc.heights, doc.layers, doc.passability)):
        assert (after[guard] == before[guard]).all()
        assert (after[~guard] != before[~guard]).any()
    # A region drawn after the apply keeps its vertices on a re-apply.
    applied = [doc.heights.copy(), doc.layers.copy(), doc.passability.copy()]
    doc.set_sidecar(replace(doc.sidecar, protect=(*doc.sidecar.protect,
                                                  ProtectRegion("Region 2", square(880, 560, 1000, 720)))),
                    label="Protect region")
    later = doc.protected.copy()
    result = apply(doc, stored(doc, replace(recipe, carve=10.0, width=60.0)), index=0)
    assert result.protected_kept > 0
    for before, after in zip(applied, (doc.heights, doc.layers, doc.passability)):
        assert (after[later] == before[later]).all()


@pytest.mark.parametrize("grade", ["Follow terrain", "Flatten across", "Descend"])
def test_region_drawn_after_an_apply_never_carves_twice(pmap, grade):
    # Apply, protect part of the road, re-apply, remove the region, re-apply:
    # the map is what one apply gives, the protected part included.
    doc = pmap
    recipe = replace(PRESETS["Path carve"], grade=grade, end_height=-40.0, carve=30.0)
    apply(doc, road(recipe))
    once = [doc.heights.copy(), doc.layers.copy(), doc.passability.copy()]
    doc.set_sidecar(replace(doc.sidecar, protect=(ProtectRegion("Region 1", square(500, 560, 700, 720)),)),
                    label="Protect region")
    guard = doc.protected.copy()
    apply(doc, stored(doc), index=0)
    # The same recipe over a region: unprotected ground is as one apply left it.
    for before, after in zip(once, (doc.heights, doc.layers, doc.passability)):
        np.testing.assert_array_equal(after[~guard], before[~guard])
    doc.set_sidecar(replace(doc.sidecar, protect=()), label="Delete protect region")
    apply(doc, stored(doc), index=0)
    for before, after in zip(once, (doc.heights, doc.layers, doc.passability)):
        np.testing.assert_array_equal(after, before)


def test_record_after_a_resize_restores_nothing(canvas_map):
    doc, _ = canvas_map()
    recipe = PRESETS["Path carve"]
    apply(doc, road(recipe, ((100.0, 300.0), (500.0, 300.0))))
    assert doc.sidecar.paths[0].record is not None
    assert doc.resize_map(1, 1, confirm=lambda n: True)
    assert doc.sidecar.paths[0].record is None
    before = doc.heights.copy()
    plan = doc.plan_path(stored(doc), index=0)
    assert plan.kept_vertices == 0 and not plan.stale_record
    doc.apply_path(plan)
    index, planes = paths.record_arrays(doc.sidecar.paths[0].record)
    assert (planes["heights"][0] == before.reshape(-1)[index]).all()


def test_river_track_is_created_widened_and_typed(pmap):
    doc = pmap
    count = len(doc.tracks)
    result = apply(doc, road(RIVER))
    assert len(doc.tracks) == count + 1 and result.track == count
    track = doc.tracks[-1]
    assert all(w == pytest.approx(160.0) for w in track.widths)
    assert dict(track.properties)["track_type"] == 2
    record = doc.sidecar.paths[0].record
    assert record.track.fingerprint == paths.track_fingerprint(track)


@pytest.mark.parametrize("plane, recipe", [
    ("heights", replace(PRESETS["Path carve"], carve=40.0)),
    ("layers", CARVE),
    ("passability", replace(PRESETS["Path carve"], passability="Water in the bed")),
])
def test_incomplete_record_is_held_and_never_carves_twice(pmap, plane, recipe):
    # apply, remove a plane the recipe wrote from the
    # saved record, reload, re-apply: refused, the carve stays at one depth.
    from tededit import sidecar as sidecars
    doc = pmap
    apply(doc, road(recipe))
    once = world(doc)[32, 32]
    data = sidecars.to_json(doc.sidecar)
    del data["paths"]["items"][0]["record"]["planes"][plane]
    value, _messages = sidecars.from_json(data)
    doc.set_sidecar(value, label="Load")
    before = state(doc)
    with pytest.raises(kernel.WriteRefusal) as refused:
        doc.plan_path(stored(doc), index=0)
    assert refused.value.error_class == "path-held"
    assert state(doc) == before and world(doc)[32, 32] == once
    assert sidecars.to_json(doc.sidecar)["paths"]["items"][0]["record"] == data["paths"]["items"][0]["record"]


def cliff_face(doc):
    return doc.passability == paths.IMPASSABLE


@pytest.mark.parametrize("option", ["texture", "water", "river", "impassable"])
def test_option_switched_off_keeps_its_carried_plane(pmap, option):
    # apply with the option, protect part of the
    # path, re-apply with the option off, then (a) the record still holds the
    # plane, so removing the region and re-applying restores the old values
    # there; (b) with that plane deleted from the JSON the path is held.
    from tededit import sidecar as sidecars
    doc = pmap
    points = SLANT if option == "river" else ROAD
    on = {"texture": CARVE, "water": replace(CARVE, texture=False, passability="Water in the bed"),
          "river": replace(RIVER, end_height=-20.0),
          "impassable": PRESETS["Cliff"]}[option]
    off = {"texture": replace(on, texture=False), "water": replace(on, passability="Off"),
           "river": replace(on, passability="Off", track="None"),
           "impassable": replace(on, impassable=False)}[option]
    plane = "layers" if option == "texture" else "passability"
    original = getattr(doc, plane).copy()
    apply(doc, road(on, points))
    written = getattr(doc, plane) != original
    assert written.any()
    region = square(500, 400, 700, 900)
    doc.set_sidecar(replace(doc.sidecar, protect=(ProtectRegion("R", region),)), label="Protect region")
    guard = doc.protected.copy()
    assert (written & guard).any()
    apply(doc, stored(doc, off), index=0)
    assert {n for n, _ in doc.sidecar.paths[0].record.before} == set(paths.PLANE_DTYPES)
    data = sidecars.to_json(doc.sidecar)
    # (a) The carried entries restore the old values once unprotected.
    doc.set_sidecar(replace(doc.sidecar, protect=()), label="Delete protect region")
    apply(doc, stored(doc, off), index=0)
    np.testing.assert_array_equal(getattr(doc, plane)[written & guard], original[written & guard])
    doc.undo()
    doc.undo()
    # (b) The plane deleted from the JSON: held and refused.
    del data["paths"]["items"][0]["record"]["planes"][plane]
    value, _messages = sidecars.from_json(data)
    doc.set_sidecar(value, label="Load")
    assert doc.sidecar.paths[0].held()
    before = state(doc)
    with pytest.raises(kernel.WriteRefusal) as refused:
        doc.plan_path(stored(doc, off), index=0)
    assert refused.value.error_class == "path-held" and state(doc) == before


def test_held_record_survives_save_and_autosave(pmap):
    # A record of another grid with unknown fields: held at open, and its
    # JSON written back exactly by a save and carried by the autosave copy.
    from tededit import sidecar as sidecars
    doc = pmap
    item = paths.path_to_json(road(CARVE))
    shape = (33, 33)
    index = np.arange(0, 40, dtype=np.intp)
    zeros = {name: np.zeros(len(index), dtype=dtype) for name, dtype in paths.PLANE_DTYPES.items()}
    record = paths.make_record(shape, index, zeros, zeros, paths.TrackRef(1, "ab" * 32, "cd" * 32))
    item["record"] = paths.record_to_json(record)
    item["record"]["future_metadata"] = {"by": "a newer build"}
    item["record"]["track"]["future_metadata"] = 7
    original = dict(item["record"])
    sidecars.path_for(doc.path).write_text(
        json.dumps({"format": 1, "paths": {"format": 1, "items": [item]}}), encoding="utf-8")
    doc = MapDocument(doc.path)
    assert doc.sidecar.paths[0].held()
    assert sidecars.to_json(doc.sidecar)["paths"]["items"][0]["record"] == original
    doc.set_sidecar(replace(doc.sidecar, paths=(replace(doc.sidecar.paths[0], name="Renamed"),)), label="Rename")
    doc.save()
    reread = json.loads(sidecars.path_for(doc.path).read_text(encoding="utf-8"))
    assert reread["paths"]["items"][0]["record"] == original
    recovered = MapDocument.recover(doc.path.read_bytes(), doc.path, map_sidecar=sidecars.to_json(doc.sidecar))
    assert recovered.sidecar.paths[0].held()
    assert sidecars.to_json(recovered.sidecar)["paths"]["items"][0]["record"] == original


@pytest.mark.parametrize("route", ["reload", "save", "autosave"])
def test_grid_held_record_stays_held_after_a_resize(canvas_map, route):
    # a record held for another grid; the map is
    # resized to that grid; serialized and reloaded, saved and reopened, or
    # recovered from the autosave copy, the path is still held and refused.
    from tededit import sidecar as sidecars
    doc, _ = canvas_map()
    assert doc.resize_map(1, 1, confirm=lambda n: True)
    shape = doc.heights.shape
    doc.undo()
    assert doc.heights.shape != shape
    index = np.arange(0, 40, dtype=np.intp)
    values = {name: np.zeros(len(index), dtype=dtype) for name, dtype in paths.PLANE_DTYPES.items()}
    after = dict(values, heights=np.full(len(index), -500, dtype=np.int16))
    record = paths.make_record(shape, index, values, after, None)
    item = paths.path_to_json(road(PRESETS["Path carve"], ((100.0, 300.0), (500.0, 300.0))))
    item["record"] = paths.record_to_json(record)
    item["record"]["future_metadata"] = 1
    original = dict(item["record"])
    sidecars.path_for(doc.path).write_text(
        json.dumps({"format": 1, "paths": {"format": 1, "items": [item]}}), encoding="utf-8")
    doc = MapDocument(doc.path)
    assert doc.sidecar.paths[0].held() and not doc.dirty     # opening alone changes nothing
    assert doc.resize_map(1, 1, confirm=lambda n: True)
    assert doc.heights.shape == shape and doc.sidecar.paths[0].held()
    if route == "reload":
        value, _ = sidecars.from_json(sidecars.to_json(doc.sidecar))
        doc.set_sidecar(value, label="Load")
    elif route == "save":
        doc.save()
        doc = MapDocument(doc.path)
    else:
        doc.save()
        doc = MapDocument.recover(doc.path.read_bytes(), doc.path, map_sidecar=sidecars.to_json(doc.sidecar))
    assert doc.sidecar.paths[0].held() and doc.sidecar.paths[0].record is None
    assert sidecars.to_json(doc.sidecar)["paths"]["items"][0]["record"] == original
    before = state(doc)
    with pytest.raises(kernel.WriteRefusal) as refused:
        doc.plan_path(stored(doc), index=0)
    assert refused.value.error_class == "path-held" and state(doc) == before


def grid_held_map(canvas_map):
    """A map opened with an unmarked record of the grid a Resize (1, 1)
    gives: held at open; (document, that grid, the item as on disk)."""
    from tededit import sidecar as sidecars
    doc, _ = canvas_map()
    assert doc.resize_map(1, 1, confirm=lambda n: True)
    shape = doc.heights.shape
    doc.undo()
    index = np.arange(0, 40, dtype=np.intp)
    values = {name: np.zeros(len(index), dtype=dtype) for name, dtype in paths.PLANE_DTYPES.items()}
    after = dict(values, heights=np.full(len(index), -500, dtype=np.int16))
    item = paths.path_to_json(road(PRESETS["Path carve"], ((100.0, 300.0), (500.0, 300.0))))
    item["record"] = paths.record_to_json(paths.make_record(shape, index, values, after, None))
    item["recipe"] = {"carve": 40}           # sparse, as an older or other build may write it
    sidecars.path_for(doc.path).write_text(
        json.dumps({"format": 1, "paths": {"format": 1, "items": [item]}}), encoding="utf-8")
    doc = MapDocument(doc.path)
    assert doc.sidecar.paths[0].held() and not doc.dirty
    return doc, shape, item


def fail_writes(monkeypatch):
    from tededit import sidecar as sidecars
    calls = []

    def refuse(path, value):
        calls.append(path)
        raise OSError("disk full")
    monkeypatch.setattr(sidecars, "write", refuse)
    return calls


def test_failed_hold_write_saves_nothing(canvas_map, monkeypatch):
    # resize to the record's grid, Save with the
    # sidecar unwritable. The marker goes first, so the save fails whole:
    # the map file is untouched and the document stays dirty. The retry
    # writes both; reopened, the path is held.
    from tededit import sidecar as sidecars
    from tededit.document import SaveRefused
    real_write = sidecars.write
    doc, shape, item = grid_held_map(canvas_map)
    on_disk = doc.path.read_bytes()
    assert doc.resize_map(1, 1, confirm=lambda n: True) and doc.heights.shape == shape
    calls = fail_writes(monkeypatch)
    with pytest.raises(SaveRefused) as refused:
        doc.save()
    assert refused.value.error_class == "sidecar-write" and calls
    assert doc.path.read_bytes() == on_disk and doc.dirty
    monkeypatch.setattr(sidecars, "write", real_write)
    result = doc.save()
    assert result.written and not doc.dirty
    written = json.loads(sidecars.path_for(doc.path).read_text(encoding="utf-8"))["paths"]["items"][0]
    assert written["held"] and written["record"] == item["record"] and written["recipe"] == item["recipe"]
    reopened = MapDocument(doc.path)
    assert reopened.heights.shape == shape and reopened.sidecar.paths[0].held()


def test_save_of_an_unchanged_held_map_writes_nothing(canvas_map, monkeypatch):
    # no pending marker. A path held at open (its record does not
    # fit the grid) is held again by every open, so Save of the unchanged
    # document writes nothing and the path stays held on reopen.
    from tededit import sidecar as sidecars
    doc, shape, item = grid_held_map(canvas_map)
    on_disk = doc.path.read_bytes()
    side = sidecars.path_for(doc.path).read_bytes()
    calls = fail_writes(monkeypatch)
    result = doc.save()
    assert calls == [] and not result.written and not doc.dirty
    assert doc.path.read_bytes() == on_disk and sidecars.path_for(doc.path).read_bytes() == side
    monkeypatch.undo()
    assert MapDocument(doc.path).sidecar.paths[0].held()


@pytest.mark.parametrize("target", ["same", "new"])
def test_any_failed_sidecar_write_leaves_the_document_dirty(pmap, tmp_path, monkeypatch, target):
    from tededit import sidecar as sidecars
    real_write = sidecars.write
    doc = pmap
    apply(doc, road(CARVE))
    destination = doc.path if target == "same" else tmp_path / "copy.ted"
    fail_after_install(monkeypatch)
    result = doc.save(destination) if target == "new" else doc.save()
    assert result.written and result.sidecar_error and doc.dirty and doc.sidecar_dirty
    held, _ = sidecars.read(sidecars.path_for(destination))
    assert held.paths and all(p.held() for p in held.paths)
    monkeypatch.setattr(sidecars, "write", real_write)
    retry = doc.save()
    assert retry.sidecar_written and not doc.dirty
    reread, _ = sidecars.read(sidecars.path_for(destination))
    assert reread.paths[0].record == doc.sidecar.paths[0].record


def write_sidecar_json(doc, data):
    from tededit import sidecar as sidecars
    sidecars.path_for(doc.path).write_text(json.dumps(data), encoding="utf-8")


def fail_after(monkeypatch, allowed):
    """sidecars.write succeeds ``allowed`` times, then raises."""
    from tededit import sidecar as sidecars
    real, calls = sidecars.write, []

    def write(path, value):
        calls.append(path)
        if len(calls) > allowed:
            raise OSError("disk full")
        return real(path, value)
    monkeypatch.setattr(sidecars, "write", write)
    return calls


def fail_after_install(monkeypatch):
    """Sidecar writes succeed until the map file is installed, then raise:
    the final sidecar write of a save fails. Returns the written paths."""
    from tededit import sidecar as sidecars
    real_write, real_install, calls, installed = sidecars.write, kernel.install_document, [], []

    def install(*args, **kwargs):
        installed.append(True)
        return real_install(*args, **kwargs)

    def write(path, value):
        calls.append(path)
        if installed:
            raise OSError("disk full")
        return real_write(path, value)
    monkeypatch.setattr(kernel, "install_document", install)
    monkeypatch.setattr(sidecars, "write", write)
    return calls


def test_unreadable_top_level_is_never_rewritten_or_revived(pmap, tmp_path):
    # Adversarial F1: a newer-format sidecar; Save As, an edit, recovery.
    from tededit import sidecar as sidecars
    doc = pmap
    apply(doc, road(CARVE))
    doc.save()
    data = sidecars.to_json(doc.sidecar)
    data["format"] = 2
    write_sidecar_json(doc, data)
    doc = MapDocument(doc.path)
    assert doc.sidecar.raw_top is not None
    with pytest.raises(kernel.WriteRefusal):
        doc.plan_path(stored_or_first(doc), index=None)
    with pytest.raises(kernel.WriteRefusal) as refused:
        doc.set_sidecar(replace(doc.sidecar, protect=(ProtectRegion("New", square(0, 0, 100, 100)),)),
                        label="Protect region")
    assert refused.value.error_class == "sidecar-unreadable"
    with pytest.raises(kernel.WriteRefusal):
        doc.shift_map(3, 0)
    copy = tmp_path / "copy.ted"
    doc.save_copy(copy)
    assert json.loads(sidecars.path_for(copy).read_text(encoding="utf-8")) == data
    assert MapDocument(copy).sidecar.raw_top is not None
    recovered = MapDocument.recover(doc.path.read_bytes(), doc.path, map_sidecar=sidecars.to_json(doc.sidecar))
    assert sidecars.to_json(recovered.sidecar) == data and recovered.sidecar.raw_top is not None


def stored_or_first(doc):
    return paths.StoredPath("P", ROAD, CARVE)


def test_save_as_back_over_the_first_file_keeps_the_hold(canvas_map, tmp_path, monkeypatch):
    # Adversarial F2: open A (held at open), resize, Save As B, then save
    # over A with the document's own sidecar write failing.
    from tededit import sidecar as sidecars
    doc, shape, item = grid_held_map(canvas_map)
    first = doc.path
    assert doc.resize_map(1, 1, confirm=lambda n: True)
    doc.save(tmp_path / "b.ted")
    fail_after(monkeypatch, 1)          # the hardening of A's sidecar, then nothing
    result = doc.save_copy(first)
    assert result.written and result.sidecar_error and doc.dirty
    monkeypatch.undo()
    reopened = MapDocument(first)
    assert reopened.heights.shape == shape and reopened.sidecar.paths[0].held()
    with pytest.raises(kernel.WriteRefusal):
        reopened.plan_path(reopened.sidecar.paths[0], index=0)


def test_save_as_over_another_map_holds_its_records(tmp_path, monkeypatch):
    # Adversarial F3: Save As over X (with its own applied path) while this
    # document's sidecar write fails: X's records are held, never applicable.
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    x = path_map(tmp_path / "x")
    apply(x, road(CARVE))
    x.save()
    y = path_map(tmp_path / "y")
    y.set_sidecar(replace(y.sidecar, protect=(ProtectRegion("R", square(0, 0, 100, 100)),)), label="Protect region")
    fail_after(monkeypatch, 1)
    result = y.save(x.path)
    assert result.written and result.sidecar_error and y.dirty
    monkeypatch.undo()
    reopened = MapDocument(x.path)
    assert reopened.sidecar.paths[0].held()
    with pytest.raises(kernel.WriteRefusal):
        reopened.plan_path(reopened.sidecar.paths[0], index=0)
    # The retry writes this document's sidecar there.
    assert y.save().sidecar_written and not y.dirty
    assert MapDocument(x.path).sidecar.protect == y.sidecar.protect


def test_save_over_a_map_with_an_unreadable_sidecar_is_refused(tmp_path):
    from tededit import sidecar as sidecars
    from tededit.document import SaveRefused
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    x = path_map(tmp_path / "x")
    write_sidecar_json(x, {"format": 2, "paths": "newer"})
    before = x.path.read_bytes()
    y = path_map(tmp_path / "y")
    apply(y, road(CARVE))
    with pytest.raises(SaveRefused) as refused:
        y.save(x.path)
    assert refused.value.error_class == "sidecar-foreign" and x.path.read_bytes() == before


def test_newer_paths_format_refuses_moving_transforms(pmap):
    # Adversarial P2-a: raw paths cannot be moved, so the transform is refused.
    doc = pmap
    write_sidecar_json(doc, {"format": 1, "protect": [], "paths": {"format": 2, "items": [{"x": 1}]}})
    doc = MapDocument(doc.path)
    before = state(doc)
    for transform in (lambda: doc.shift_map(3, 0), lambda: doc.rotate_map(90.0),
                      lambda: doc.resize_map(1, 1, confirm=lambda n: True)):
        with pytest.raises(kernel.WriteRefusal) as refused:
            transform()
        assert refused.value.error_class == "sidecar-unreadable" and state(doc) == before


def test_height_map_load_drops_records_like_resize(canvas_map):
    # Adversarial P2-d: a height map load drops records; it does not hold.
    doc, _ = canvas_map()
    apply(doc, road(CARVE))
    red = np.zeros((94, 94), dtype=np.uint8)
    changed, resized = doc.load_height_map(red, 0, 100)
    assert changed and doc.sidecar.paths[0].record is None and not doc.sidecar.paths[0].held()


def test_unmarked_recipe_hold_is_written_before_the_map(canvas_map, monkeypatch):
    # Held at open for an unknown recipe value (no marker in the file). A
    # Save after a Shift hardens the file first (phase 1) and fails whole
    # when it cannot.
    from tededit import sidecar as sidecars
    from tededit.document import SaveRefused
    doc, _ = canvas_map()
    apply(doc, road(CARVE))
    doc.save()
    data = sidecars.to_json(doc.sidecar)
    data["paths"]["items"][0]["recipe"]["grade"] = "Terrace down"
    write_sidecar_json(doc, data)
    doc = MapDocument(doc.path)
    assert doc.sidecar.paths[0].held() and not doc.dirty
    assert doc.shift_map(2, 0)
    on_disk = doc.path.read_bytes()
    fail_after(monkeypatch, 0)
    with pytest.raises(SaveRefused):
        doc.save()
    assert doc.path.read_bytes() == on_disk
    monkeypatch.undo()
    doc.save()
    written = json.loads(sidecars.path_for(doc.path).read_text(encoding="utf-8"))["paths"]["items"][0]
    assert written["held"] and written["record"] == data["paths"]["items"][0]["record"]


def test_undo_and_redo_keep_the_held_state(pmap):
    from tededit import sidecar as sidecars
    doc = pmap
    apply(doc, road(CARVE))
    data = sidecars.to_json(doc.sidecar)
    data["paths"]["items"][0]["held"] = "kept by hand"
    value, _ = sidecars.from_json(data)
    doc.set_sidecar(value, label="Load")
    held = doc.sidecar
    doc.set_sidecar(replace(held, paths=(replace(held.paths[0], name="Renamed"),)), label="Rename path")
    doc.undo()
    assert doc.sidecar == held and doc.sidecar.paths[0].held()
    doc.redo()
    assert doc.sidecar.paths[0].held() and doc.sidecar.paths[0].name == "Renamed"
    assert sidecars.to_json(doc.sidecar)["paths"]["items"][0]["held"] == "kept by hand"


def test_incomplete_record_built_in_code_is_refused(pmap):
    doc = pmap
    apply(doc, road(CARVE))
    record = doc.sidecar.paths[0].record
    thin = replace(record, before=tuple(p for p in record.before if p[0] != "layers"),
                   after=tuple(p for p in record.after if p[0] != "layers"))
    doc.set_sidecar(replace(doc.sidecar, paths=(replace(doc.sidecar.paths[0], record=thin),)), label="Edit")
    before = state(doc)
    with pytest.raises(kernel.WriteRefusal) as refused:
        doc.plan_path(stored(doc), index=0)
    assert refused.value.error_class == "path-held" and state(doc) == before


def test_track_with_other_raw_bytes_is_left_in_place(pmap):
    # The path's track gains an unknown chunk: its decoded fields are the
    # same, its raw record bytes are not, so the re-apply keeps it.
    doc = pmap
    apply(doc, road(RIVER))
    doc.save()
    own = len(doc.tracks) - 1
    decoded = doc.tracks[own]
    ted_format = kernel.import_kernel_module("ted_format")
    ted_tracks = kernel.import_kernel_module("ted_tracks")
    tree = ted_format.parse(doc.path.read_bytes())
    tracks = ted_tracks.read_tracks(tree)
    tracks.tracks[own].chunk.children.append(ted_tracks.Chunk(0x7F, payload=b"opaque"))
    ted_tracks.write_tracks(tree, tracks)
    doc.path.write_bytes(tree.to_bytes(use_cache=False))
    doc = MapDocument(doc.path)
    changed = doc.tracks[own]
    assert (changed.texture, changed.points, changed.widths, changed.properties) == \
        (decoded.texture, decoded.points, decoded.widths, decoded.properties)
    assert changed.raw_sha256 != decoded.raw_sha256
    survivors = doc.tracks
    result = apply(doc, stored(doc, replace(RIVER, width=120.0)), index=0)
    assert result.track_lost
    assert doc.tracks[:len(survivors)] == survivors and len(doc.tracks) == len(survivors) + 1


def test_record_without_a_raw_track_hash_never_deletes(pmap):
    from tededit import sidecar as sidecars
    doc = pmap
    apply(doc, road(RIVER))
    data = sidecars.to_json(doc.sidecar)
    del data["paths"]["items"][0]["record"]["track"]["raw"]
    value, messages = sidecars.from_json(data)
    assert messages == ()
    doc.set_sidecar(value, label="Older record")
    survivors = doc.tracks
    result = apply(doc, stored(doc, replace(RIVER, width=120.0)), index=0)
    assert result.track_lost
    assert doc.tracks[:len(survivors)] == survivors and len(doc.tracks) == len(survivors) + 1


def test_reapply_replaces_its_own_track(pmap):
    doc = pmap
    fixture = doc.tracks[0]
    apply(doc, road(RIVER))
    old = doc.tracks[-1]
    count = len(doc.tracks)
    result = apply(doc, stored(doc, replace(RIVER, width=120.0)), index=0)
    assert len(doc.tracks) == count and not result.track_lost
    assert doc.tracks[0] == fixture and old not in doc.tracks
    assert doc.sidecar.paths[0].record.track.fingerprint == paths.track_fingerprint(doc.tracks[-1])


def test_same_river_twice_makes_no_entry(pmap):
    # The track is deleted and made again identically: nothing changed, so
    # the group is dropped (P7-D5) and the saved map stays clean.
    doc = pmap
    apply(doc, road(RIVER, SLANT))
    doc.save()
    first = state(doc)
    result = apply(doc, stored(doc), index=0)
    assert result.changed == 0 and result.track == first[4].index(doc.tracks[-1])
    assert state(doc) == first and not doc.dirty


@pytest.mark.parametrize("change", ["deleted", "moved", "retextured"])
def test_changed_or_missing_track_is_left_alone(pmap, change):
    doc = pmap
    fixture = doc.tracks[0]
    apply(doc, road(RIVER))
    last = len(doc.tracks) - 1
    if change == "deleted":
        doc.delete_track(last)
    elif change == "moved":
        doc.move_control_point(last, 1, 700.0, 700.0)
    else:
        doc.set_track_texture(last, "W_Other.tga")
    survivors = doc.tracks
    result = apply(doc, stored(doc), index=0)
    assert result.track_lost
    assert len(doc.tracks) == len(survivors) + 1
    assert doc.tracks[:len(survivors)] == survivors and doc.tracks[0] == fixture


def test_track_at_another_index_is_left_in_place(pmap):
    # Only the recorded index proves the track is the path's own: after an
    # earlier track is deleted, the old track stays and a new one is made.
    doc = pmap
    apply(doc, road(RIVER))
    doc.delete_track(0)
    survivors = doc.tracks
    result = apply(doc, stored(doc), index=0)
    assert result.track_lost and doc.tracks[:len(survivors)] == survivors
    assert len(doc.tracks) == len(survivors) + 1


def test_identical_twin_track_is_left_in_place(pmap):
    doc = pmap
    apply(doc, road(RIVER))
    own = len(doc.tracks) - 1
    twin = doc.tracks[own]
    doc.new_track(twin.points)
    doc.set_track_width(own + 1, 0, RIVER.width)
    doc.set_track_properties(own + 1, track_type=2)
    assert doc.tracks[own + 1] == twin
    survivors = doc.tracks
    result = apply(doc, stored(doc, replace(RIVER, width=120.0)), index=0)
    assert result.track_lost
    assert doc.tracks[:len(survivors)] == survivors and len(doc.tracks) == len(survivors) + 1


def corrupt_record(doc):
    from tededit import sidecar as sidecars
    data = sidecars.to_json(doc.sidecar)
    data["paths"]["items"][0]["record"]["index"] = "!!"
    value, messages = sidecars.from_json(data)
    assert messages and "unreadable" in messages[0]
    return value, data["paths"]["items"][0]["record"]


def test_unreadable_record_is_kept_and_refuses_apply(pmap):
    from tededit import sidecar as sidecars
    doc = pmap
    apply(doc, road(CARVE))
    bed = doc.heights[32, 30]
    value, raw = corrupt_record(doc)
    assert value.paths[0].record is None and value.paths[0].held()
    doc.set_sidecar(value, label="Load")
    before = state(doc)
    for recipe in (None, replace(CARVE, carve=10.0)):
        with pytest.raises(kernel.WriteRefusal) as refused:
            doc.plan_path(stored(doc, recipe), index=0)
        assert refused.value.error_class == "path-held"
        assert state(doc) == before and doc.heights[32, 30] == bed
    # Every write keeps it verbatim: a rename, a protect edit, a save.
    doc.set_sidecar(replace(doc.sidecar, paths=(replace(doc.sidecar.paths[0], name="Renamed"),),
                            protect=(ProtectRegion("R", square(0, 0, 100, 100)),)), label="Edit")
    assert sidecars.to_json(doc.sidecar)["paths"]["items"][0]["record"] == raw
    doc.save()
    reread, _ = sidecars.read(sidecars.path_for(doc.path))
    assert sidecars.to_json(reread)["paths"]["items"][0]["record"] == raw


def test_unknown_recipe_choice_refuses_apply(pmap):
    from tededit import sidecar as sidecars
    doc = pmap
    apply(doc, road(CARVE))
    data = sidecars.to_json(doc.sidecar)
    data["paths"]["items"][0]["recipe"]["grade"] = "Terrace down"
    data["paths"]["items"][0]["recipe"]["shoulder"] = 12
    value, messages = sidecars.from_json(data)
    assert any("does not know" in m for m in messages)
    doc.set_sidecar(value, label="Load")
    before = state(doc)
    with pytest.raises(kernel.WriteRefusal) as refused:
        doc.plan_path(stored(doc), index=0)
    assert refused.value.error_class == "path-held" and state(doc) == before
    assert sidecars.to_json(doc.sidecar)["paths"]["items"][0]["recipe"] == data["paths"]["items"][0]["recipe"]


def test_restore_into_a_locked_slot_is_refused(pmap):
    # Slot 2 painted over slot 0; slot 0 locked; texture off: the restore
    # would write slot 0 back, so the re-apply is refused and changes nothing.
    doc = pmap
    assert (doc.layers[32, 20:40] == 0).all()
    apply(doc, road(CARVE))
    assert (doc.layers[32, 20:40] == 2).all()
    doc.set_field("terrain.layer_lock", {"slot": 0}, 1)
    before = state(doc)
    with pytest.raises(kernel.WriteRefusal) as refused:
        doc.plan_path(stored(doc, replace(CARVE, texture=False)), index=0)
    assert refused.value.error_class == "layer-locked" and "Layer 0" in str(refused.value)
    assert state(doc) == before
    # The new paint into a locked slot is refused the same way.
    doc.set_field("terrain.layer_lock", {"slot": 0}, 0)
    doc.set_field("terrain.layer_lock", {"slot": 3}, 1)
    with pytest.raises(kernel.WriteRefusal) as refused:
        doc.plan_path(stored(doc, replace(CARVE, texture_slot=3)), index=0)
    assert refused.value.error_class == "layer-locked"


def test_river_rule_marks_the_kernel_cells(pmap):
    doc = pmap
    before = doc.passability.copy()
    result = apply(doc, road(RIVER, SLANT))
    cells = kernel_cells(doc, len(doc.tracks) - 1)
    assert cells and result.river_cells == len(cells)
    expected = before.copy()
    for row, column in cells:
        expected[row, column] = 0x20
    np.testing.assert_array_equal(doc.passability, expected)
    index, _ = paths.record_arrays(doc.sidecar.paths[0].record)
    width = doc.heights.shape[1]
    assert {r * width + c for r, c in cells} <= set(index.tolist())


def test_water_in_the_bed(pmap):
    doc = pmap
    recipe = replace(PRESETS["Path carve"], passability="Water in the bed")
    before = doc.passability.copy()
    apply(doc, road(recipe))
    curve, arc = paths.curve_of(ROAD)
    field = paths.path_field(curve, arc, doc.heights.shape, paths.reach_of(recipe))
    expected = before.copy()
    expected[field.rows, field.cols][field.inside & (field.distance <= 60)] = 0x20
    np.testing.assert_array_equal(doc.passability, expected)


def test_cliff_raises_one_side_and_marks_the_face(pmap):
    doc = pmap
    apply(doc, road(PRESETS["Cliff"], ((200.0, 640.0), (1080.0, 640.0))))
    top = world(doc)[35:44, 14:50]                   # left of travel (+y), 60-240 out
    np.testing.assert_allclose(top, 100.0, atol=doc.height_scale)
    assert (doc.heights[:32, :] == 0).all() and (doc.heights[32, :] == 0).all()
    assert (doc.passability[33:35, 14:50] == 0x100).all()
    assert (doc.passability[35:, :] == 1).all() and (doc.passability[:33, :] == 1).all()


def test_objects_keep_their_offsets(tmp_path):
    doc = path_map(tmp_path, objects=(
        fx.modern_object_record(11, 123, (640, 640, 0), (0, 0, 0)),
        fx.modern_object_record(12, 123, (650, 660, 75), (0, 0, 0)),
        fx.modern_object_record(13, 123, (900, 700, 100), (0, 0, 0))))
    offsets = object_offsets(doc)
    result = apply(doc, road(CARVE))
    assert result.reseated == 3
    assert object_offsets(doc) == pytest.approx(offsets, abs=1e-3)
    apply(doc, stored(doc, replace(CARVE, carve=10.0, width=200.0)), index=0)
    assert object_offsets(doc) == pytest.approx(offsets, abs=1e-3)


REFUSALS = ["read_only", "open_stroke", "river_without_track", "unnamed_slot", "off_map", "one_point",
            "stale_plan", "kernel_refusal", "paths_unreadable", "track_gate"]


@pytest.mark.parametrize("case", REFUSALS)
def test_refusals_change_nothing(case, pmap, read_only_map, monkeypatch):
    doc = read_only_map if case == "read_only" else pmap
    path = road(CARVE)
    index = None
    if case == "kernel_refusal":
        apply(doc, road(RIVER))
        path, index = stored(doc), 0
        module = kernel.import_kernel_module("ted_tracks")

        def refuse(*args, **kwargs):
            raise ValueError("refused")
        monkeypatch.setattr(module, "new_track_record", refuse)
    elif case == "river_without_track":
        path = road(replace(PRESETS["Path carve"], passability="River rule"))
    elif case == "unnamed_slot":
        path = road(replace(CARVE, texture_slot=64))
    elif case == "off_map":
        path = road(CARVE, ((5000.0, 5000.0), (6000.0, 5000.0)))
    elif case == "one_point":
        path = road(CARVE, ((100.0, 100.0), (100.0, 100.0)))
    elif case == "paths_unreadable":
        doc.set_sidecar(Sidecar(extra=(("paths", '{"format": 2}'),)), label="Raw")
    elif case == "track_gate":
        path = road(RIVER)
        real = doc.feature_capability
        monkeypatch.setattr(doc, "feature_capability", lambda family, command=None: (
            Capability(False, "no new tracks") if command == "new_track" else real(family, command)))
    plan = None
    if case == "stale_plan":
        plan = doc.plan_path(path, index=None)
        doc._apply_plane("heights", slice(0, 1), slice(0, 1), np.full((1, 1), 7, np.int16), label="Edit")
    elif case == "open_stroke":
        doc.begin_stroke("Open")
    view = state(doc) if case != "read_only" else (doc.preview_bytes, doc.sidecar, doc.history.labels)
    with pytest.raises(kernel.WriteRefusal) as caught:
        if plan is not None:
            doc.apply_path(plan)
        else:
            apply(doc, path, index)
    after = state(doc) if case != "read_only" else (doc.preview_bytes, doc.sidecar, doc.history.labels)
    assert after == view
    expected = {"read_only": "read-only-map", "open_stroke": "active-stroke", "river_without_track": "path-recipe",
                "unnamed_slot": "layer-slot-empty", "off_map": "path-off-map", "one_point": "path-degenerate",
                "stale_plan": "stale-plan", "kernel_refusal": "invalid-new-track",
                "paths_unreadable": "paths-unreadable", "track_gate": "feature-write-unverified"}[case]
    assert caught.value.error_class == expected
    if case == "open_stroke":
        doc.end_stroke()


def test_save_and_reopen_keep_paths_and_records(pmap):
    doc = pmap
    apply(doc, road(CARVE))
    doc.save()
    reopened = MapDocument.open(doc.path)
    assert reopened.sidecar == doc.sidecar and reopened.sidecar.paths[0].record is not None
    heights = reopened.heights.copy()
    apply(reopened, stored(reopened), index=0)
    np.testing.assert_array_equal(reopened.heights, heights)


def test_plan_and_apply_cost_offscreen(big_map):
    doc = big_map
    points = ((1000.0, 2000.0), (1500.0, 2060.0), (2000.0, 2000.0), (2500.0, 1940.0), (3000.0, 2000.0))
    path = road(replace(PRESETS["Road"], texture_slot=2), points)
    plans, applies = [], []
    for _ in range(5):
        start = time.perf_counter()
        plan = doc.plan_path(path, index=None)
        plans.append(time.perf_counter() - start)
        start = time.perf_counter()
        doc.apply_path(plan)
        applies.append(time.perf_counter() - start)
        doc.undo()
    assert statistics.median(plans) <= 0.150, plans
    assert statistics.median(applies) <= 0.300, applies


# one two-phase rule for every save that installs a map file.

def assert_held_on_disk(path):
    reopened = MapDocument(path)
    assert reopened.sidecar.paths and all(p.held() for p in reopened.sidecar.paths)
    with pytest.raises(kernel.WriteRefusal) as refused:
        reopened.plan_path(reopened.sidecar.paths[0], index=0)
    assert refused.value.error_class == "path-held"


def test_shift_rotate_then_save_with_the_final_write_failing_holds(canvas_map, monkeypatch):
    # a review (a): the records on disk were taken before the Shift and
    # Rotate; the document dropped them. The final write fails after the
    # install, so the hardened file is what stays beside the moved terrain.
    doc, _ = canvas_map()
    apply(doc, road(CARVE))
    doc.save()
    assert doc.shift_map(3, 0)
    doc.rotate_map(90.0, confirm=lambda n: True)
    assert doc.history.labels[-1] == "Rotate map"
    fail_after_install(monkeypatch)
    result = doc.save()
    assert result.written and result.sidecar_error and doc.dirty
    monkeypatch.undo()
    assert_held_on_disk(doc.path)
    retry = doc.save()
    assert retry.sidecar_written and not doc.dirty


def test_recovery_then_save_with_the_final_write_failing_holds(canvas_map, monkeypatch):
    # a review (a), recovery: Shift, autosave, recover, Save, with no
    # Save in between; the disk sidecar holds the pre-shift records.
    from tededit import sidecar as sidecars
    doc, _ = canvas_map()
    apply(doc, road(CARVE))
    doc.save()
    assert doc.shift_map(3, 0)
    staged = doc.autosave_job()()
    recovered = MapDocument.recover(staged, doc.path, source_digest=doc.source_digest,
                                    map_sidecar=sidecars.to_json(doc.sidecar))
    fail_after_install(monkeypatch)
    result = recovered.save()
    assert result.written and result.sidecar_error and recovered.dirty
    monkeypatch.undo()
    assert_held_on_disk(doc.path)


def fail_sidecar_reads(monkeypatch):
    import pathlib
    real_text, real_bytes = pathlib.Path.read_text, pathlib.Path.read_bytes

    def read_text(self, *args, **kwargs):
        if self.name.endswith(".tededit.json"):
            raise PermissionError("locked")
        return real_text(self, *args, **kwargs)

    def read_bytes(self):
        if self.name.endswith(".tededit.json"):
            raise PermissionError("locked")
        return real_bytes(self)
    monkeypatch.setattr(pathlib.Path, "read_text", read_text)
    monkeypatch.setattr(pathlib.Path, "read_bytes", read_bytes)


@pytest.mark.parametrize("route", ["save_as", "save_copy"])
def test_unreadable_target_sidecar_refuses_before_install(tmp_path, monkeypatch, route):
    # a review (b): an OSError reading the target's sidecar refuses
    # the save; the target map is not replaced.
    from tededit.document import SaveRefused
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    x = path_map(tmp_path / "x")
    apply(x, road(CARVE))
    x.save()
    before = x.path.read_bytes()
    y = path_map(tmp_path / "y")
    apply(y, road(CARVE))
    fail_sidecar_reads(monkeypatch)
    with pytest.raises(SaveRefused) as refused:
        y.save(x.path) if route == "save_as" else y.save_copy(x.path)
    assert refused.value.error_class == "sidecar-read" and x.path.read_bytes() == before and y.dirty


@pytest.mark.parametrize("route", ["save_as", "save_copy"])
def test_failed_hardening_write_refuses_before_install(pmap, tmp_path, monkeypatch, route):
    from tededit import sidecar as sidecars
    from tededit.document import SaveRefused
    doc = pmap
    apply(doc, road(CARVE))
    target = tmp_path / "copy.ted"
    calls = fail_writes(monkeypatch)
    with pytest.raises(SaveRefused) as refused:
        doc.save(target) if route == "save_as" else doc.save_copy(target)
    assert refused.value.error_class == "sidecar-write" and calls
    assert not target.exists() and doc.dirty
    assert not sidecars.path_for(target).exists()


def test_save_without_paths_writes_no_sidecar(canvas_map, monkeypatch):
    # The rule costs nothing where neither side has a path record: no
    # sidecar, or a protect-only one, is not written by a terrain save.
    from tededit import sidecar as sidecars
    doc, _ = canvas_map()
    assert doc.shift_map(3, 0)
    calls = fail_writes(monkeypatch)
    assert doc.save().written and calls == [] and not doc.dirty
    monkeypatch.undo()
    doc.set_sidecar(replace(doc.sidecar, protect=(ProtectRegion("R", square(0, 0, 100, 100)),)),
                    label="Protect region")
    doc.save()
    side = sidecars.path_for(doc.path).read_bytes()
    from tededit import brushes
    brushes.raise_height(doc, brushes.Brush(radius=55, strength=25), (60, 40))
    assert doc.dirty and not doc.sidecar_dirty
    calls = fail_writes(monkeypatch)
    assert doc.save().written and calls == [] and not doc.dirty
    assert sidecars.path_for(doc.path).read_bytes() == side


def items_on_disk(map_path):
    from tededit import sidecar as sidecars
    return json.loads(sidecars.path_for(map_path).read_text(encoding="utf-8"))["paths"]["items"]


def test_recovery_without_its_sidecar_holds_the_disk_records(canvas_map):
    # an autosave whose sidecar did not match (or a
    # legacy copy) is recovered with the disk sidecar, which was taken with
    # the file's terrain, not with the recovered bytes.
    doc, _ = canvas_map()
    apply(doc, road(CARVE))
    doc.save()
    assert doc.shift_map(3, 0)
    staged = doc.autosave_job()()
    recovered = MapDocument.recover(staged, doc.path, source_digest=doc.source_digest, map_sidecar=None)
    assert all(p.held() for p in recovered.sidecar.paths)
    with pytest.raises(kernel.WriteRefusal):
        recovered.plan_path(recovered.sidecar.paths[0], index=0)
    recovered.save()
    assert_held_on_disk(doc.path)


@pytest.mark.parametrize("data", [
    {"format": 1},
    {"format": 1, "protect": [{"name": "bad", "polygon": [[0, 0], [1, 1]]}], "future": 7},
    {"format": 1, "protect": [], "paths": {"format": 1, "items": []}},
    {"format": 1, "paths": {"format": 1, "items": [{"name": "P", "points": [[1.0, 2.0], [30.0, 2.0]],
                                                    "recipe": {"kind": "Corridor"}}]}},
])
def test_terrain_save_leaves_a_sidecar_without_records_alone(canvas_map, monkeypatch, data):
    # no record on either side, so a terrain save
    # does not write the sidecar, whatever form it was written in.
    from tededit import sidecar as sidecars
    doc, _ = canvas_map()
    sidecars.path_for(doc.path).write_text(json.dumps(data), encoding="utf-8")
    doc = MapDocument(doc.path)
    from tededit import brushes
    brushes.raise_height(doc, brushes.Brush(radius=55, strength=25), (60, 40))
    assert not doc.sidecar_dirty
    calls = fail_writes(monkeypatch)
    assert doc.save().written and calls == [] and not doc.dirty
    assert json.loads(sidecars.path_for(doc.path).read_text(encoding="utf-8")) == data


def test_failed_final_write_leaves_no_duplicate_of_a_saved_path(tmp_path, monkeypatch):
    # the same path on disk and in the document is
    # written once, whatever the hold reason of each copy.
    doc = path_map(tmp_path)
    apply(doc, road(CARVE))
    first = doc.path
    doc.save()
    doc.save_copy(tmp_path / "b.ted")
    from tededit import brushes
    brushes.raise_height(doc, brushes.Brush(radius=55, strength=25), (60, 40))
    fail_after_install(monkeypatch)
    doc.save(first)
    monkeypatch.undo()
    assert [item["name"] for item in items_on_disk(first)] == ["Path 1"]
    assert_held_on_disk(first)


def test_failed_copy_install_leaves_the_document_clean(pmap, tmp_path, monkeypatch):
    # phase 1 beside another file says nothing
    # about the document's own sidecar.
    from tededit.document import SaveRefused
    doc = pmap
    apply(doc, road(CARVE))
    doc.save()

    def refuse(*args, **kwargs):
        raise OSError("install failed")
    monkeypatch.setattr(kernel, "install_document", refuse)
    with pytest.raises(SaveRefused):
        doc.save_copy(tmp_path / "b.ted")
    assert not doc.dirty and not doc.sidecar_dirty


def test_sidecar_only_save_is_refused_after_another_save_replaced_the_map(canvas_map):
    # two documents on one file; the other one
    # shifts and saves; this one's sidecar-only save would pair its records
    # with the shifted terrain.
    from tededit import sidecar as sidecars
    from tededit.document import SaveRefused
    first, _ = canvas_map()
    apply(first, road(CARVE))
    first.save()
    other = MapDocument(first.path)
    assert other.shift_map(3, 0)
    other.save()
    side = sidecars.path_for(first.path).read_bytes()
    first.set_sidecar(replace(first.sidecar, protect=(ProtectRegion("R", square(0, 0, 100, 100)),)),
                      label="Protect region")
    with pytest.raises(SaveRefused) as refused:
        first.save()
    assert refused.value.error_class == "source-changed" and first.dirty
    assert sidecars.path_for(first.path).read_bytes() == side


# an earlier run.

def test_recovery_with_the_map_gone_holds_the_sidecar_records(canvas_map):
    # a review (1): the original .ted is gone but its sidecar remains;
    # nothing proves its records belong to the recovered bytes.
    from tededit import sidecar as sidecars
    doc, _ = canvas_map()
    apply(doc, road(CARVE))
    doc.save()
    assert doc.shift_map(3, 0)
    staged = doc.autosave_job()()
    doc.path.unlink()
    recovered = MapDocument.recover(staged, doc.path, map_sidecar=None)
    assert recovered.sidecar.paths and all(p.held() for p in recovered.sidecar.paths)
    with pytest.raises(kernel.WriteRefusal):
        recovered.plan_path(recovered.sidecar.paths[0], index=0)
    recovered.save()
    assert_held_on_disk(doc.path)


def test_recovery_of_identical_bytes_without_metadata_still_holds(canvas_map):
    # Unproven is unproven, even when the bytes match the file.
    doc, _ = canvas_map()
    apply(doc, road(CARVE))
    doc.save()
    recovered = MapDocument.recover(doc.path.read_bytes(), doc.path, map_sidecar=None)
    assert all(p.held() for p in recovered.sidecar.paths)
    from tededit import sidecar as sidecars
    import hashlib
    data = doc.path.read_bytes()
    proven = MapDocument.recover(data, doc.path, map_sidecar=sidecars.to_json(doc.sidecar),
                                 map_sidecar_sha256=hashlib.sha256(data).hexdigest())
    assert not proven.sidecar.paths[0].held()


def make_newer(doc):
    """The sidecar beside ``doc`` rewritten by a "newer TED-Edit" behind the
    document's back; returns its bytes."""
    from tededit import sidecar as sidecars
    data = json.loads(sidecars.path_for(doc.path).read_text(encoding="utf-8"))         if sidecars.path_for(doc.path).exists() else {"format": 1}
    data["format"] = 2
    write_sidecar_json(doc, data)
    return sidecars.path_for(doc.path).read_bytes()


@pytest.mark.parametrize("records", [True, False])
def test_newer_sidecar_beside_its_own_map_is_never_overwritten(canvas_map, records):
    # a review (2): a terrain and protect edit, then Save over a sidecar
    # a newer build wrote meanwhile: refused before the map is touched.
    from tededit import sidecar as sidecars
    from tededit.document import SaveRefused
    doc, _ = canvas_map()
    if records:
        apply(doc, road(CARVE))
    doc.save()
    newer = make_newer(doc)
    on_disk = doc.path.read_bytes()
    doc.set_sidecar(replace(doc.sidecar, protect=(ProtectRegion("R", square(0, 0, 100, 100)),)),
                    label="Protect region")
    assert doc.shift_map(3, 0)
    with pytest.raises(SaveRefused) as refused:
        doc.save()
    # The Shift dropped the records; the file changed since it was read.
    assert refused.value.error_class in ("sidecar-newer", "sidecar-changed")
    assert "save under another name" in str(refused.value)
    assert doc.path.read_bytes() == on_disk and sidecars.path_for(doc.path).read_bytes() == newer and doc.dirty


def test_newer_sidecar_and_a_recorded_path_refuse_a_terrain_save(canvas_map):
    # The document's records would sit beside new terrain with the newer
    # file in place: refused even though the sidecar did not change.
    from tededit import sidecar as sidecars
    from tededit.document import SaveRefused
    doc, _ = canvas_map()
    apply(doc, road(CARVE))
    doc.save()
    newer = make_newer(doc)
    from tededit import brushes
    brushes.raise_height(doc, brushes.Brush(radius=55, strength=25), (60, 40))
    with pytest.raises(SaveRefused) as refused:
        doc.save()
    assert refused.value.error_class == "sidecar-newer"
    assert sidecars.path_for(doc.path).read_bytes() == newer


def test_newer_sidecar_without_records_lets_a_terrain_save_through(canvas_map, monkeypatch):
    from tededit import sidecar as sidecars
    doc, _ = canvas_map()
    doc.set_sidecar(replace(doc.sidecar, protect=(ProtectRegion("R", square(0, 0, 100, 100)),)),
                    label="Protect region")
    doc.save()
    newer = make_newer(doc)
    from tededit import brushes
    brushes.raise_height(doc, brushes.Brush(radius=55, strength=25), (60, 40))
    calls = fail_writes(monkeypatch)
    assert doc.save().written and calls == [] and not doc.dirty
    assert sidecars.path_for(doc.path).read_bytes() == newer


def test_newer_sidecar_refuses_a_sidecar_only_save(canvas_map):
    from tededit import sidecar as sidecars
    from tededit.document import SaveRefused
    doc, _ = canvas_map()
    doc.save()
    newer = make_newer(doc)
    doc.set_sidecar(replace(doc.sidecar, protect=(ProtectRegion("R", square(0, 0, 100, 100)),)),
                    label="Protect region")
    with pytest.raises(SaveRefused) as refused:
        doc.save()
    assert refused.value.error_class == "sidecar-changed" and doc.dirty
    assert sidecars.path_for(doc.path).read_bytes() == newer


def test_sidecar_hardened_by_another_save_refuses_the_next_save(tmp_path, monkeypatch):
    # a review (3), under the A is open; another
    # document's save_copy over A hardens A's sidecar and then fails to
    # install. A's sidecar changed on disk since A read it, so A's next Save
    # is refused (A stays dirty, its records stay held on disk), never
    # reported clean beside a file that holds them forever.
    from tededit import sidecar as sidecars
    from tededit.document import SaveRefused
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a = path_map(tmp_path / "a")
    apply(a, road(CARVE))
    a.save()
    b = path_map(tmp_path / "b")
    real_install = kernel.install_document

    def refuse(*args, **kwargs):
        raise OSError("install failed")
    monkeypatch.setattr(kernel, "install_document", refuse)
    with pytest.raises(SaveRefused):
        b.save_copy(a.path)
    monkeypatch.setattr(kernel, "install_document", real_install)
    hardened = sidecars.path_for(a.path).read_bytes()
    on_disk = a.path.read_bytes()
    from tededit import brushes
    brushes.raise_height(a, brushes.Brush(radius=55, strength=25), (60, 40))
    with pytest.raises(SaveRefused) as refused:
        a.save()
    assert refused.value.error_class == "sidecar-changed" and a.dirty
    assert a.path.read_bytes() == on_disk and sidecars.path_for(a.path).read_bytes() == hardened
    assert all(p.held() for p in MapDocument(a.path).sidecar.paths)


def test_all_held_file_of_a_failed_save_still_gets_the_final_write(pmap, monkeypatch):
    # phase 1 of a failed own save left every record held;
    # the next Save finds nothing to harden and still writes the final
    # sidecar, so the records are not held forever.
    from tededit.document import SaveRefused
    doc = pmap
    apply(doc, road(CARVE))
    doc.save()
    from tededit import brushes
    brushes.raise_height(doc, brushes.Brush(radius=55, strength=25), (60, 40))
    real_install = kernel.install_document

    def refuse(*args, **kwargs):
        raise OSError("install failed")
    monkeypatch.setattr(kernel, "install_document", refuse)
    with pytest.raises(SaveRefused):
        doc.save()
    monkeypatch.setattr(kernel, "install_document", real_install)
    assert all(p.held() for p in MapDocument(doc.path).sidecar.paths)
    result = doc.save()
    assert result.sidecar_written and not doc.dirty
    assert not MapDocument(doc.path).sidecar.paths[0].held()


# an earlier run.

@pytest.mark.parametrize("proof", ["none", "mismatch"])
def test_recovery_trusts_the_autosaved_sidecar_only_with_a_matching_digest(pmap, proof):
    # a review (2): legacy (unhashed) or mismatched metadata proves
    # nothing; every record of the autosaved sidecar is held.
    from tededit import sidecar as sidecars
    doc = pmap
    apply(doc, road(CARVE))
    staged = doc.autosave_job()()
    recovered = MapDocument.recover(staged, doc.path, map_sidecar=sidecars.to_json(doc.sidecar),
                                    map_sidecar_sha256=None if proof == "none" else "0" * 64)
    assert recovered.sidecar.paths and all(p.held() for p in recovered.sidecar.paths)
    with pytest.raises(kernel.WriteRefusal):
        recovered.plan_path(recovered.sidecar.paths[0], index=0)


def test_legacy_orphan_carries_no_proof(tmp_path):
    from tededit import autosave
    data = tmp_path / "abc.ted"
    data.write_bytes(b"legacy bytes")
    (tmp_path / "abc.json").write_text(json.dumps({"map_path": None, "map_sidecar": {"format": 1}}),
                                       encoding="utf-8")
    store = autosave.AutosaveStore(tmp_path)
    found = store.orphans()
    try:
        assert found[0].map_sidecar == {"format": 1} and found[0].map_sidecar_sha256 is None
    finally:
        for orphan in found:
            orphan.release()


def recover_then_autosave_then_recover(doc, tmp_path):
    """Recover without proof, autosave the recovered document as a session
    does, then recover that copy: (first, second)."""
    from tededit import autosave
    from tededit import sidecar as sidecars
    staged = doc.autosave_job()()
    first = MapDocument.recover(staged, doc.path, map_sidecar=sidecars.to_json(doc.sidecar))
    store = autosave.AutosaveStore(tmp_path / "autosave")
    store.write(first.autosave_job()(), first.path, map_sidecar=sidecars.to_json(first.sidecar))
    store._lock.unlock()
    found = autosave.AutosaveStore(tmp_path / "autosave").orphans()
    try:
        orphan = found[0]
        second = MapDocument.recover(orphan.read(), orphan.map_path, map_sidecar=orphan.map_sidecar,
                                     map_sidecar_sha256=orphan.map_sidecar_sha256)
    finally:
        for orphan in found:
            orphan.release()
    return first, second


def test_recover_autosave_recover_stays_held(pmap, tmp_path):
    doc = pmap
    apply(doc, road(CARVE))
    first, second = recover_then_autosave_then_recover(doc, tmp_path)
    assert all(p.held() for p in first.sidecar.paths)
    assert second.sidecar.paths and all(p.held() for p in second.sidecar.paths)


def opaque_sidecar_map(canvas_map):
    """A map whose sidecar holds a paths section this build cannot read and
    a field it does not know; opened, with a Protect edit pending."""
    from tededit import sidecar as sidecars
    doc, _ = canvas_map()
    write_sidecar_json(doc, {"format": 1, "protect": [], "future": {"v": 1},
                             "paths": {"format": 2, "items": [{"x": 1}]}})
    doc = MapDocument(doc.path)
    assert sidecars.paths_unreadable(doc.sidecar)
    doc.set_sidecar(replace(doc.sidecar, protect=(ProtectRegion("R", square(0, 0, 100, 100)),)),
                    label="Protect region")
    return doc


def refused_untouched(doc, save):
    """``save`` is refused as sidecar-changed with the files, the dirty
    state and the undo history as they were."""
    from tededit import sidecar as sidecars
    from tededit.document import SaveRefused
    side, on_disk = sidecars.path_for(doc.path).read_bytes(), doc.path.read_bytes()
    before = (doc.dirty, doc.sidecar_dirty, tuple(doc.history.labels), doc.sidecar)
    with pytest.raises(SaveRefused) as refused:
        save()
    assert refused.value.error_class == "sidecar-changed"
    assert sidecars.path_for(doc.path).read_bytes() == side and doc.path.read_bytes() == on_disk
    assert (doc.dirty, doc.sidecar_dirty, tuple(doc.history.labels), doc.sidecar) == before


@pytest.mark.parametrize("route", ["sidecar_only", "with_map"])
def test_newer_editor_changing_another_opaque_field_is_never_overwritten(canvas_map, route):
    # a review (1), both probes: a newer editor changes a field this
    # build does not read while this document holds a Protect edit.
    doc = opaque_sidecar_map(canvas_map)
    write_sidecar_json(doc, {"format": 1, "protect": [], "future": {"v": 2},
                             "paths": {"format": 2, "items": [{"x": 1}]}})
    if route == "with_map":
        from tededit import brushes
        brushes.raise_height(doc, brushes.Brush(radius=55, strength=25), (60, 40))
    refused_untouched(doc, doc.save)


@pytest.mark.parametrize("route", ["sidecar_only", "with_map", "with_records"])
def test_current_format_sidecar_edited_elsewhere_is_refused(canvas_map, route):
    # A plain sidecar another program edited (a region added) while this
    # document holds its own change: refused rather than clobbered.
    from tededit import sidecar as sidecars
    from tededit import brushes
    doc, _ = canvas_map()
    if route == "with_records":
        apply(doc, road(CARVE))
    doc.save()
    data = sidecars.to_json(replace(doc.sidecar, protect=(ProtectRegion("Theirs", square(0, 0, 50, 50)),)))
    write_sidecar_json(doc, data)
    if route == "with_records":
        brushes.raise_height(doc, brushes.Brush(radius=55, strength=25), (60, 40))
    else:
        doc.set_sidecar(replace(doc.sidecar, protect=(ProtectRegion("Mine", square(0, 0, 100, 100)),)),
                        label="Protect region")
        if route == "with_map":
            brushes.raise_height(doc, brushes.Brush(radius=55, strength=25), (60, 40))
    refused_untouched(doc, doc.save)


def test_own_sidecar_writes_keep_later_saves_free(pmap, tmp_path):
    # The document's own writes (phase 1, the final write, a sidecar-only
    # save, Save As) never look like another program's.
    doc = pmap
    apply(doc, road(CARVE))
    doc.save()
    doc.set_sidecar(replace(doc.sidecar, protect=(ProtectRegion("R", square(0, 0, 100, 100)),)),
                    label="Protect region")
    doc.save()
    apply(doc, road(CARVE, name="Path 2"))
    doc.save()
    doc.save(tmp_path / "other.ted")
    doc.set_sidecar(replace(doc.sidecar, protect=()), label="Protect region")
    doc.save()
    assert not doc.dirty


# one sidecar baseline (SidecarBaseline).

def protect_edit(doc, name="Mine"):
    doc.set_sidecar(replace(doc.sidecar, protect=(ProtectRegion(name, square(0, 0, 100, 100)),)),
                    label="Protect region")


def raise_terrain(doc):
    from tededit import brushes
    brushes.raise_height(doc, brushes.Brush(radius=55, strength=25), (60, 40))


@pytest.mark.parametrize("start", ["future1", "absent"])
def test_terrain_save_never_adopts_the_disk_sidecar(canvas_map, start):
    # a review (1), and external creation: another editor writes the
    # sidecar; a terrain-only save leaves it alone without adopting it, so
    # the next sidecar save is refused instead of writing over it.
    from tededit import sidecar as sidecars
    doc, _ = canvas_map()
    if start == "future1":
        write_sidecar_json(doc, {"format": 1, "protect": [], "future": 1})
    doc = MapDocument(doc.path)
    write_sidecar_json(doc, {"format": 1, "protect": [], "future": 2})
    theirs = sidecars.path_for(doc.path).read_bytes()
    raise_terrain(doc)
    assert doc.save().written and not doc.dirty
    assert sidecars.path_for(doc.path).read_bytes() == theirs
    protect_edit(doc)
    refused_untouched(doc, doc.save)
    assert json.loads(theirs)["future"] == 2


@pytest.mark.parametrize("route", ["sidecar_only", "with_map", "with_records"])
def test_sidecar_deleted_elsewhere_is_not_recreated(canvas_map, route):
    # a review (2): present when read, deleted by another program:
    # absent versus present is a change; the save is refused.
    from tededit import sidecar as sidecars
    from tededit.document import SaveRefused
    doc, _ = canvas_map()
    if route == "with_records":
        apply(doc, road(CARVE))
    protect_edit(doc, "Old")
    doc.save()
    sidecars.path_for(doc.path).unlink()
    if route == "with_records":
        raise_terrain(doc)
    else:
        protect_edit(doc)
        if route == "with_map":
            raise_terrain(doc)
    on_disk = doc.path.read_bytes()
    before = (doc.dirty, tuple(doc.history.labels), doc.sidecar)
    with pytest.raises(SaveRefused) as refused:
        doc.save()
    assert refused.value.error_class == "sidecar-changed"
    assert not sidecars.path_for(doc.path).exists() and doc.path.read_bytes() == on_disk
    assert (doc.dirty, tuple(doc.history.labels), doc.sidecar) == before


def test_clean_copy_over_a_map_with_a_sidecar_adopts_what_it_wrote(tmp_path):
    # a review (3): a clean document without a sidecar copied over B,
    # which has one: the baseline is what the copy wrote at B, so the next
    # Protect Save there goes through.
    from tededit import sidecar as sidecars
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a = path_map(tmp_path / "a")
    b = path_map(tmp_path / "b")
    protect_edit(b, "B's")
    b.save()
    assert not a.dirty and not sidecars.path_for(a.path).exists()
    a.save_copy(b.path)
    assert a.path == b.path
    protect_edit(a)
    result = a.save()
    assert result.sidecar_written and not a.dirty
    assert sidecars.read(sidecars.path_for(b.path))[0].protect[0].name == "Mine"


@pytest.mark.parametrize("start", ["no_sidecar", "sidecar"])
def test_save_as_then_own_save_uses_the_new_files_state(pmap, tmp_path, start):
    # Save As resets the baseline to what it wrote (or found) at the new
    # path: the next own-file Save goes through, and a sidecar another
    # program creates or replaces there afterwards is still caught.
    from tededit import sidecar as sidecars
    from tededit.document import SaveRefused
    doc = pmap
    if start == "sidecar":
        protect_edit(doc, "Old")
        doc.save()
    raise_terrain(doc)
    other = tmp_path / "other.ted"
    doc.save(other)
    assert sidecars.path_for(other).exists() == (start == "sidecar")
    if start == "sidecar":
        doc.set_sidecar(replace(doc.sidecar, protect=()), label="Protect region")
    else:
        protect_edit(doc)
    assert doc.save().sidecar_written and not doc.dirty
    write_sidecar_json(doc, {"format": 1, "protect": [], "future": 3})
    protect_edit(doc, "Again")
    with pytest.raises(SaveRefused) as refused:
        doc.save()
    assert refused.value.error_class == "sidecar-changed"
