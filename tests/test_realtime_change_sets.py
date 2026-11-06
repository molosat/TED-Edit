"""RT2 (the design notes, Decision 3): change sets, delta view
updates and the coalesced chrome. After every edit kind, the delta-synced
views and chrome equal a forced full resync (realtime_equivalence)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

from tededit import kernel
from tededit.changes import FULL, Change, object_delta, operation_ids

from editing_helpers import app, fake_3d, fake_provider, make_window, pad_map, object_map  # noqa: F401
from realtime_equivalence import assert_equivalent, settle, state
from test_document_save import make_map  # noqa: F401
from test_features import build_feature_map
from test_map_transform import transform_map  # noqa: F401
from test_settings import settings_map  # noqa: F401
from test_ui_realtime_verify import checks  # noqa: F401
from test_realtime_length_changes import RT5, zone_map  # noqa: F401


@pytest.fixture
def behaviours(monkeypatch):
    from tededit import document
    monkeypatch.setattr(document, "MARKER_HINT_WRITES_VERIFIED", True)
    monkeypatch.setattr(document, "STARTING_OBJECT_WRITES_VERIFIED", True)


@pytest.fixture
def objects_window(make_window, app, behaviours):
    window = make_window()
    window.show_document(pad_map(count=40, pads=(11,)))
    settle(window, app)
    return window


@pytest.fixture
def features_window(make_window, app, settings_map):
    window = make_window()
    doc, _raw = build_feature_map(settings_map)
    window.show_document(doc)
    settle(window, app)
    return window


def changes_of(doc):
    seen = []
    doc.callbacks.append(lambda d: seen.append(d.change))
    return seen


def choose_tool(window, tool):
    hub = window.controllers
    hub.session_controller.set("tool", tool, force=True)
    if tool == "Paint texture":
        hub.texture.set("slot", hub.texture.choices("slot")[1].value)
    elif tool == "Paint passability":
        hub.passability.set("code", 2)
    elif tool == "Set height":
        hub.height.set("target", 300.)


def view_raster(window):
    image = window.view._raster.pixmap().toImage()
    return bytes(image.constBits())


def check_undo_redo(window, app, label):
    doc = window.document
    assert doc.undo(), label
    assert_equivalent(window, app, f"{label} undo")
    assert doc.redo(), label
    assert_equivalent(window, app, f"{label} redo")


# ---------------------------------------------------------------- change sets

def test_object_delta_by_identity_and_ids():
    doc = object_map(count=5)
    before = doc.objects
    assert object_delta(before, before) == (frozenset(), frozenset(), frozenset())
    doc.move_object(12, 50, 70)
    assert object_delta(before, doc.objects) == (frozenset(), frozenset(), frozenset({12}))
    moved = doc.objects
    doc.delete_objects([13, 14])
    assert object_delta(moved, doc.objects) == (frozenset(), frozenset({13, 14}), frozenset())
    assert object_delta(doc.objects, moved) == (frozenset({13, 14}), frozenset(), frozenset())


def test_edits_notify_what_they_changed(behaviours):
    doc = pad_map(count=6, pads=(11,))
    seen = changes_of(doc)
    doc.move_objects({12: (70, 70), 13: (90, 70)})
    assert seen[-1] == Change(objects_changed=frozenset({12, 13}))
    doc.set_object_fields([14], "marker_hint", "guard")
    assert seen[-1].objects_changed == {14} and not seen[-1].full
    doc.delete_objects([15])
    assert seen[-1].objects_removed == {15} and not seen[-1].objects_changed
    doc.undo()
    assert seen[-1].objects_added == {15}
    doc.undo()          # the marker hint: the roster entry may not change; its op does
    assert 14 in seen[-1].objects_changed
    doc.redo()
    assert 14 in seen[-1].objects_changed


def test_transforms_resync_everything(transform_map):
    doc, _raw = transform_map
    seen = changes_of(doc)
    doc.rotate_map(90)
    assert seen[-1] is FULL
    assert doc.undo() and seen[-1].full
    assert doc.redo() and seen[-1].full


def test_plane_edits_carry_their_window_and_the_stroke_closes_once():
    doc = object_map(count=2)
    seen = changes_of(doc)
    doc.begin_stroke("Raise")
    from tededit import brushes
    brush = brushes.Brush(radius=45, strength=25)
    brushes.raise_height(doc, brush, (200, 200))
    brushes.raise_height(doc, brush, (260, 200))
    stamps = list(seen)
    assert all(c.stroke_active and c.planes == {"heights"} and c.window is not None for c in stamps)
    doc.end_stroke()
    closing = seen[-1]
    assert len(seen) == len(stamps) + 1 and closing.stroke_end and not closing.stroke_active
    assert closing.planes == {"heights"}
    rows, columns = closing.window
    for change in stamps:
        r, c = change.window
        assert rows.start <= r.start and r.stop <= rows.stop and columns.start <= c.start and c.stop <= columns.stop
    assert doc.undo()
    undone = seen[-1]
    assert undone.planes == {"heights"} and not undone.stroke_active and not undone.full


def test_held_changes_merge_and_outlive_their_stroke():
    doc = object_map(count=4)
    seen = changes_of(doc)
    rows, cols = slice(5, 9), slice(5, 9)
    heights = doc.heights[rows, cols] + 100
    doc.apply_shape(rows, cols, heights, label="Ramp", offsets={o.objectid: 0. for o in doc.objects})
    assert len(seen) == 1
    change = seen[0]
    assert change.planes == {"heights"} and not change.stroke_active


def test_dirty_follows_the_content_and_is_kept_per_revision():
    doc = object_map(count=3)
    assert not doc.dirty
    doc.move_object(11, 50, 60)
    assert doc.dirty and doc._dirty_memo is not None
    memo = doc._dirty_memo
    assert doc.dirty and doc._dirty_memo is memo        # repeated reads reuse the comparison
    assert doc.undo() and not doc.dirty
    doc.heights[0, 0] += 1                                # direct plane edits notify nothing
    assert doc.dirty


def test_operation_ids_name_the_ops_only_one_side_has():
    a = [kernel.ObjectOperation("move", 1, (0, 0, 0)), kernel.ObjectOperation("marker_hint", 2, ("x",))]
    assert operation_ids(a[:1], a) == {2}
    assert operation_ids(a, a) == frozenset()


# ---------------------------------------------------------------- equivalence

def test_object_edits_match_a_full_resync(objects_window, app):
    window = objects_window
    doc = window.document
    hub = window.controllers
    hub.objects.select([12, 13, 14])
    assert_equivalent(window, app, "select 3")
    edits = [
        ("move", lambda: doc.move_objects({12: (130, 90), 13: (150, 110)})),
        ("rotate", lambda: doc.rotate_objects({14: 75.})),
        ("field", lambda: doc.set_object_fields([12], "health", 0.5)),
        ("marker", lambda: doc.set_object_fields([13], "marker_hint", "guard")),
        ("starting object", lambda: doc.set_object_fields(
            [11], "starting_object", kernel.import_kernel_module("ted_build_pads").type_crc(
                "UC_Rebel_Buildable_Anti_Vehicle_Turret"))),
        ("delete", lambda: doc.delete_objects([20, 21])),
        ("place", lambda: doc.place_objects(fake_provider(doc), fake_provider(doc).choices()[0],
                                            [(300, 300), (340, 320)])),
    ]
    for label, edit in edits:
        edit()
        assert_equivalent(window, app, label)
        check_undo_redo(window, app, label)
    # One entry that removes objects and moves a kept one: Undo adds and changes in one change.
    doc.begin_stroke("Delete and move")
    doc.delete_objects([25, 26])
    doc.move_objects({27: (260, 140)})
    doc.end_stroke()
    assert_equivalent(window, app, "delete+move")
    check_undo_redo(window, app, "delete+move")
    hub.objects.select([])
    assert_equivalent(window, app, "deselect")
    hub.objects.select(range(15, 40))
    assert_equivalent(window, app, "select 25")


@pytest.mark.parametrize("tool", ["Raise", "Lower", "Smooth", "Flatten", "Set height", "Noise",
                                  "Paint texture", "Paint passability"])
def test_brush_strokes_match_a_full_resync(objects_window, app, tool):
    window = objects_window
    doc = window.document
    if tool in ("Smooth", "Flatten"):
        from tededit import brushes
        brushes.raise_height(doc, brushes.Brush(radius=40, strength=200), (100, 60))
    choose_tool(window, tool)
    settle(window, app)
    before = state(window)
    entries = len(doc.history.labels)
    # Through the object row at y = 60: Raise and Lower reseat objects.
    assert window._begin_stroke(3, 3) is not False
    for x in (4, 5, 6):
        window._move_stroke(x, 3)
        app.processEvents()
        # A stamp draws its raster window at once (the 2D view, the rasters).
        rasters = {key: value.copy() for key, value in window._rasters.items()}
        shown = view_raster(window)
        window._render_rasters()
        for key, value in rasters.items():
            np.testing.assert_array_equal(value, window._rasters[key], err_msg=f"{tool} stamp {key}")
        window._update_raster()
        assert view_raster(window) == shown, f"{tool} stamp: the 2D view's raster"
    window._end_stroke()
    if len(doc.history.labels) == entries:
        pytest.skip(f"{tool} changed nothing here")
    assert_equivalent(window, app, tool)
    check_undo_redo(window, app, tool)
    assert doc.undo()
    after = assert_equivalent(window, app, f"{tool} undone")
    assert after["view"]["raster"] == before["view"]["raster"]


def test_reseat_on_release_matches_a_full_resync(objects_window, app):
    window = objects_window
    doc = window.document
    window.controllers.session_controller.set("tool", "Raise", force=True)
    window.controllers.height.set("radius", 80)
    z = {o.objectid: o.position[2] for o in doc.objects}
    window._begin_stroke(3, 3)
    window._move_stroke(5, 3)
    window._end_stroke()
    assert any(o.position[2] != z[o.objectid] for o in doc.objects)
    assert_equivalent(window, app, "reseat")
    check_undo_redo(window, app, "reseat")


def test_map_transform_and_shape_match_a_full_resync(make_window, app, transform_map):
    window = make_window()
    window.show_document(transform_map[0])
    settle(window, app)
    doc = window.document
    rows, cols = slice(4, 9), slice(4, 9)
    doc.apply_shape(rows, cols, doc.heights[rows, cols] + 300, label="Plateau",
                    offsets={o.objectid: 0. for o in doc.objects})
    assert_equivalent(window, app, "shape")
    check_undo_redo(window, app, "shape")
    doc.rotate_map(90)
    assert_equivalent(window, app, "rotate map")
    check_undo_redo(window, app, "rotate map")


def test_feature_and_settings_edits_match_a_full_resync(features_window, app):
    window = features_window
    doc = window.document
    edits = [
        ("decal move", lambda: doc.move_decal(0, 30, 50)),
        ("decal add", lambda: doc.add_decal(60, 60)),
        ("track point", lambda: doc.move_control_point(0, 0, 25, 35)),
        ("zone", lambda: doc.set_zone_parameters(0, name="Gamma")),
        ("zone add", lambda: doc.add_zone("Beta", (100., 100., 0.))),
        ("settings", lambda: doc.set_field("camera.pitch", None, 40)),
    ]
    for label, edit in edits:
        assert edit(), label
        assert_equivalent(window, app, label)
        check_undo_redo(window, app, label)


def test_length_changing_local_edits_match_a_full_resync(objects_window, make_window, app, zone_map):
    """RT5: deletes, placements, zone paint and erase and track point adds
    and deletes come back from the kernel's local path (on a kernel that
    stages them so) with a re-spanned tree; the views it feeds equal a full
    resync after each, and after its undo and redo."""
    window = objects_window
    doc = window.document
    provider = fake_provider(doc)
    choice = next(c for c in provider.choices() if c.source == "index")
    zones = make_window()
    zones.show_document(zone_map[0])
    settle(zones, app)
    zdoc = zones.document

    def free():
        owned = {tuple(cell[:2]) for zone in zdoc.zones for cell in zone.cells}
        return [(x, y) for y in range(zdoc.height) for x in range(zdoc.width) if (x, y) not in owned][:2]
    edits = [
        (window, "delete", lambda: doc.delete_objects([14, 30])),
        (window, "place", lambda: doc.place_objects(provider, choice, [(300, 300), (340, 320), (360, 280)])),
        (window, "place map type", lambda: doc.place_objects(provider, provider.choices()[0], [(200, 220)])),
        (zones, "zone paint", lambda: zdoc.paint_zone_cells(0, free())),
        (zones, "zone erase", lambda: zdoc.erase_zone_cells(0, [tuple(zdoc.zones[0].cells[0][:2])])),
        (zones, "track point add", lambda: zdoc.add_control_point(0, 20, 40)),
        (zones, "track point delete", lambda: zdoc.delete_control_point(0, 1)),
    ]
    for target, label, edit in edits:
        assert edit() is not False, label
        check = target.document.verification_check
        assert (check is not None and check.tree is not None) if RT5 else check is None, label
        assert_equivalent(target, app, label)
        check_undo_redo(target, app, label)


def test_zone_edits_rebuild_only_the_zones_they_change(make_window, app, zone_map):
    """The 2D view keeps the items of every zone an edit leaves as it was
    (same record, same connected centres, same index) and rebuilds the rest;
    the result, its stacking and the cell owners equal a full rebuild."""
    window = make_window()
    window.show_document(zone_map[0])
    settle(window, app)
    doc, view = window.document, window.view

    def groups():
        return [tuple(group[2]) for group in view._zone_groups[1]]

    def free():
        owned = {tuple(cell[:2]) for zone in doc.zones for cell in zone.cells}
        return [(x, y) for y in range(doc.height) for x in range(doc.width) if (x, y) not in owned][:2]
    before = groups()
    assert len(before) == 2 and all(before)
    assert doc.paint_zone_cells(1, free())
    settle(window, app)
    after = groups()
    assert after[0] == before[0] and after[1] != before[1]      # zone 0 kept, zone 1 rebuilt
    assert_equivalent(window, app, "paint zone 1")
    check_undo_redo(window, app, "paint zone 1")
    # Moving zone 1's centre moves zone 0's connection line to it: both rebuilt.
    before = groups()
    assert doc.set_zone_centre(1, (30., 30., 0.))
    settle(window, app)
    after = groups()
    assert after[0] != before[0] and after[1] != before[1]
    assert_equivalent(window, app, "zone centre")
    check_undo_redo(window, app, "zone centre")
    # Zone 0 rebuilt after zone 1 was kept still stacks under it.
    assert doc.erase_zone_cells(0, [tuple(doc.zones[0].cells[0][:2])])
    settle(window, app)
    zs = [item.zValue() for item in view.feature_items["zones"] if item.data(3) == "cells"]
    assert len(zs) == 2 and zs[0] < zs[1]
    assert doc.undo()
    settle(window, app)
    for label, edit in (("zone add", lambda: doc.add_zone("Delta", (50., 50., 0.))),
                        ("zone delete", lambda: doc.delete_zone(0)),
                        ("zone erase", lambda: doc.erase_zone_cells(0, [tuple(doc.zones[0].cells[0][:2])]))):
        assert edit(), label
        assert_equivalent(window, app, label)
        check_undo_redo(window, app, label)
    # Stacking follows the zone index, whatever was rebuilt last.
    stacked = [item.data(2)[1] for item in view.feature_items["zones"] if item.data(3) == "cells"]
    zs = [item.zValue() for item in view.feature_items["zones"] if item.data(3) == "cells"]
    assert stacked == sorted(stacked) and zs == sorted(zs)
    shown = [item for item in view.scene().items() if isinstance(item.data(2), tuple) and item.data(2)[0] == "zones"]
    assert {id(item) for item in shown} == {id(item) for item in view.feature_items["zones"]}
    assert len(shown) == len(view.feature_items["zones"])
    owners = {}
    for index, zone in enumerate(doc.zones):
        for x, y, _ in zone.cells:
            owners.setdefault((x, y), index)
    assert view._zone_owners == owners
    # Zones that share a cell (a map may store that): the lowest index owns
    # it, as a full rebuild's forward scan gives, whichever zone was rebuilt.
    from dataclasses import replace
    model = doc.to_model()
    first, second = model.zones[0], model.zones[1]
    shared = replace(second, cells=second.cells + first.cells[:1])
    view.sync_features(replace(model, zones=(first, shared)), families=("zones",))
    assert view._zone_owners[tuple(first.cells[0][:2])] == 0
    view.sync_features(replace(model, zones=(replace(first, name="Renamed"), shared)), families=("zones",))
    assert view._zone_owners[tuple(first.cells[0][:2])] == 0
    assert len(view._zone_owners) == len({tuple(c[:2]) for c in first.cells + shared.cells})


def test_modern_shell_matches_a_full_resync(objects_window, app):
    window = objects_window
    doc = window.document
    window._replace_shell("modern")
    settle(window, app)
    window.controllers.objects.select([12])
    doc.move_objects({12: (200, 200)})
    assert_equivalent(window, app, "modern move")
    check_undo_redo(window, app, "modern move")
    window.controllers.session_controller.set("tool", "Raise", force=True)
    window._begin_stroke(3, 3)
    window._move_stroke(5, 3)
    window._end_stroke()
    assert_equivalent(window, app, "modern raise")
    check_undo_redo(window, app, "modern raise")
    window._replace_shell("legacy")
    settle(window, app)
    assert_equivalent(window, app, "back to legacy")


def test_3d_view_receives_every_edit(objects_window, app):
    window = objects_window
    doc = window.document
    window.view_host.show_workspace("3d")
    settle(window, app)
    view = window.terrain_view
    assert view is not None and window.view_host.three_d_active()
    for edit in (lambda: doc.move_objects({12: (210, 200)}), lambda: doc.delete_objects([13]),
                 doc.undo, doc.redo):
        edit()
        settle(window, app)
        assert tuple(view.model.objects) == tuple(doc.objects)
    window.controllers.session_controller.set("tool", "Raise", force=True)
    window._begin_stroke(3, 3)
    window._move_stroke(5, 3)
    assert view.model.heights.tobytes() == doc.to_model().heights.tobytes()   # each stamp uploads
    window._end_stroke()
    settle(window, app)
    assert tuple(view.model.objects) == tuple(doc.objects)
    assert_equivalent(window, app, "3d")


# ---------------------------------------------------------------- coalescing

def test_one_chrome_refresh_per_turn_and_none_during_a_stroke(objects_window, app, monkeypatch):
    window = objects_window
    doc = window.document
    runs = []
    original = window._refresh_chrome
    monkeypatch.setattr(window, "_refresh_chrome", lambda parts: (runs.append(parts), original(parts)))
    for oid in (12, 13, 14):
        doc.move_objects({oid: (100 + oid, 100)})
    assert runs == []
    app.processEvents()
    assert len(runs) == 1
    runs.clear()
    window.controllers.session_controller.set("tool", "Raise", force=True)
    app.processEvents()
    runs.clear()
    window._begin_stroke(3, 3)
    for x in range(4, 9):
        window._move_stroke(x, 3)
        app.processEvents()
    assert runs == []                     # no refresh per stamp
    window._end_stroke()
    app.processEvents()
    assert len(runs) == 1                 # one at the release
    assert window.undo_action.isEnabled()


def test_a_stamp_skips_the_chrome_and_the_object_views(objects_window, app, monkeypatch):
    window = objects_window
    choose_tool(window, "Paint texture")
    settle(window, app)
    calls = []
    for name in ("sync_objects", "sync_features", "set_objects_visible"):
        original = getattr(window.view, name)
        monkeypatch.setattr(window.view, name, lambda *a, _n=name, _o=original, **k: (calls.append(_n), _o(*a, **k)))
    for name in ("document_changed",):
        original = getattr(window.controllers.objects, name)
        monkeypatch.setattr(window.controllers.objects, name,
                            lambda *a, _n=name, _o=original, **k: (calls.append(_n), _o(*a, **k)))
    window._begin_stroke(3, 3)
    window._move_stroke(6, 3)
    app.processEvents()
    assert calls == []
    window._end_stroke()
    app.processEvents()
    assert calls.count("document_changed") == 1


def test_brush_press_reads_offsets_only_near_the_stamp(objects_window, app):
    window = objects_window
    doc = window.document
    window.controllers.session_controller.set("tool", "Raise", force=True)
    window.controllers.height.set("radius", 25)
    strokes = window.controllers.strokes
    window._begin_stroke(2, 3)
    near = set(strokes.offsets)
    assert near and len(near) < len(doc.objects)
    window._end_stroke()
    # Every offset read equals the one the press would have read for it.
    doc.undo()
    from tededit.terrain import sample_height
    world = doc.to_model().heights
    window._begin_stroke(2, 3)
    window._move_stroke(6, 3)
    for oid, offset in strokes.offsets.items():
        obj = doc.object(oid)
        assert offset == obj.position[2] - sample_height(world, *obj.position[:2])
    window._end_stroke()


def test_nearest_marker_matches_the_linear_scan(objects_window, app):
    import math
    from PySide6.QtCore import QPointF
    window = objects_window
    view = window.view
    view.fit()
    app.processEvents()
    window.view.set_hidden_objects(frozenset({15}))

    def linear(position):
        candidates = [(math.hypot((p := view.mapFromScene(marker.pos())).x()-position.x(),
                                  p.y()-position.y()), marker)
                      for marker in view.markers if marker.isVisible()]
        distance, marker = min(candidates, default=(float("inf"), None), key=lambda pair: pair[0])
        return marker if distance <= 9 else None

    rng = np.random.default_rng(3)
    centres = [view.mapFromScene(m.pos()) for m in view.markers]
    points = [QPointF(c.x() + dx, c.y() + dy) for c in centres for dx, dy in rng.integers(-12, 13, (6, 2))]
    points += [QPointF(*xy) for xy in rng.uniform(0, 600, (200, 2))]
    for point in points:
        assert view._nearest_marker(point) is linear(point), point


def test_hover_without_an_overlay_change_repaints_nothing(objects_window, app, monkeypatch):
    from tededit.ui.viewport_input import ObjectOverlays
    window = objects_window
    view = window.view
    updates = []
    viewport = view.viewport()
    original = viewport.update
    monkeypatch.setattr(viewport, "update", lambda *a: (updates.append(a), original(*a)))
    view.set_object_overlays(ObjectOverlays())
    view.set_object_overlays(ObjectOverlays())
    assert updates == []
    view.set_object_overlays(ObjectOverlays(marquee=(10, 10, 40, 30)))
    assert len(updates) == 1 and updates[0]       # the marquee's own rectangle
    view.set_object_overlays(ObjectOverlays(ruler=((0, 0), (40, 40))))
    assert updates[-1] == ()                      # other overlays: the whole viewport


# ---------------------------------------------------------------- more edit kinds

def test_layers_filters_and_single_selection_match_a_full_resync(objects_window, app):
    window = objects_window
    doc = window.document
    hub = window.controllers
    hub.objects.select([12])
    assert_equivalent(window, app, "select 1")
    doc.set_object_fields([12], "health", 40)
    assert doc.object(12).health == pytest.approx(.4)
    after = assert_equivalent(window, app, "single field")
    assert window.properties_dock.objectid == 12
    check_undo_redo(window, app, "single field")
    for label, name, value in (("objects hidden", "objects_visible", False),
                               ("objects shown", "objects_visible", True),
                               ("objects opacity", "objects_opacity", 40),
                               ("faction filter", "faction_filter", frozenset({0}))):
        hub.view.set(name, value)
        assert_equivalent(window, app, label)
    # An edit that hides an object under the filter, and its undo/redo.
    hub.objects.select([13, 15])
    assert 13 not in hub.objects.hidden_ids()
    doc.set_object_fields([13], "owner", 1)
    assert 13 in hub.objects.hidden_ids()
    assert_equivalent(window, app, "owner hidden")
    check_undo_redo(window, app, "owner hidden")
    hub.view.set("faction_filter", frozenset())
    assert_equivalent(window, app, "filter cleared")
    assert after["dock"]["count"] == len(doc.objects)


def test_water_settings_match_a_full_resync(features_window, app):
    window = features_window
    doc = window.document
    hub = window.controllers
    assert doc.set_field("terrain.water_opacity", None, 0.5)
    assert_equivalent(window, app, "water opacity")
    assert hub.water.get("opacity") == pytest.approx(0.5)
    check_undo_redo(window, app, "water opacity")


@pytest.mark.parametrize("snap", [False, True])
def test_2d_drag_matches_a_full_resync_and_reads_obstacles_only_to_snap(objects_window, app, monkeypatch, snap):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtTest import QTest
    from tededit import placement_tools
    window = objects_window
    doc = window.document
    hub = window.controllers
    hub.session_controller.set("tool", "Select", force=True)
    hub.objects.set("cell_snap", snap)
    window.view.fit()
    hub.objects.select([12, 13])
    settle(window, app)
    reads, blocked = [], []
    cells, resolve = doc.obstacle_cells, placement_tools.resolve_move_positions
    monkeypatch.setattr(doc, "obstacle_cells", lambda **k: reads.append(k) or cells(**k))
    monkeypatch.setattr(placement_tools, "resolve_move_positions",
                        lambda *a, **k: blocked.append(k["blocked"]) or resolve(*a, **k))
    view = window.view
    marker = next(m for m in view.markers if m.data(1).objectid == 12)
    start = view.mapFromScene(marker.pos())
    viewport = view.viewport()
    QTest.mousePress(viewport, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start)
    pressed = {m.data(1).objectid: m.pos() for m in view.markers}
    for step in (1, 2, 3):
        point = QPointF(start.x() + 12 * step, start.y() + 7 * step)
        app.sendEvent(viewport, QMouseEvent(QMouseEvent.Type.MouseMove, point, point, Qt.MouseButton.NoButton,
                                            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
    # The preview moves the dragged markers, and only them.
    preview = {m.data(1).objectid: m.pos() for m in view.markers}
    assert {oid for oid in preview if preview[oid] != pressed[oid]} == {12, 13}
    running = view.object_input._drag_running
    for oid in (12, 13):
        assert preview[oid].x() == pytest.approx(running[oid][0] / 20)
        assert preview[oid].y() == pytest.approx(-running[oid][1] / 20)
    QTest.mouseRelease(viewport, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point.toPoint())
    assert blocked, "the drag previewed no frame"
    if snap:
        assert len(reads) == 1 and set(reads[0]["exclude"]) == {12, 13}
        assert all(b == cells(exclude=(12, 13)) for b in blocked)
    else:
        assert reads == [] and all(b == frozenset() for b in blocked)
    assert doc.history.labels[-1:] == ("Move objects",)
    assert_equivalent(window, app, f"drag snap={snap}")
    check_undo_redo(window, app, f"drag snap={snap}")


@pytest.mark.parametrize("shell", ["legacy", "modern"])
def test_stamps_feed_the_readouts_and_the_release_reaches_the_minimap(objects_window, app, shell):
    window = objects_window
    if shell == "modern":
        window._replace_shell("modern")
    window.controllers.session_controller.set("tool", "Raise", force=True)
    settle(window, app)
    minimap = getattr(window.shell, "minimap", None)
    edited = []

    def count(kind, _document):
        edited.append(kind)

    window.session.document_edited.connect(count)
    try:
        if minimap is not None:
            minimap._dirty = False
        window._begin_stroke(3, 3)
        for x in (4, 5, 6):
            window._move_stroke(x, 3)
            app.processEvents()
            # The status readout reads window.model: each stamp keeps it current.
            assert window.model.heights.tobytes() == window.document.to_model().heights.tobytes()
        assert edited == [] and (minimap is None or not minimap._dirty)
        window._end_stroke()
        # The release: the objects' reseat (Raise) and the stroke's closing change.
        assert 1 <= len(edited) <= 2 and set(edited) == {"map"}
        if minimap is not None:
            assert minimap._dirty or minimap.debounce.isActive()
        settle(window, app)
        assert_equivalent(window, app, f"{shell} release")
    finally:
        window.session.document_edited.disconnect(count)
    if shell == "modern":
        window._replace_shell("legacy")
        settle(window, app)


def test_viewport_object_commands_follow_the_selection(objects_window, app):
    # Q / E (rotate selection) are enabled only with a selection and the 3D
    # view live; a selection change refreshes them without a full actions pass.
    window = objects_window
    window.view_host.show_workspace("3d")
    settle(window, app)
    hub = window.controllers
    action = window.command_actions["objects.rotate_right"]
    for ids in ([12], [], [12, 13], []):
        hub.objects.select(ids)
        settle(window, app)
        assert action.isEnabled() == hub.registry.state("objects.rotate_right").enabled == bool(ids)
        assert_equivalent(window, app, f"select {ids}")


def test_modern_settings_and_texture_slot_match_a_full_resync(features_window, app):
    window = features_window
    doc = window.document
    hub = window.controllers
    window._replace_shell("modern")
    settle(window, app)
    for label, edit in (("modern pitch", lambda: doc.set_field("camera.pitch", None, 40)),
                        ("modern water", lambda: doc.set_field("terrain.water_opacity", None, 0.5)),
                        ("modern decal", lambda: doc.move_decal(0, 30, 50))):
        assert edit(), label
        assert_equivalent(window, app, label)
        check_undo_redo(window, app, label)
    choose_tool(window, "Paint texture")
    assert_equivalent(window, app, "modern slot")
    window._begin_stroke(3, 3)
    window._move_stroke(5, 3)
    window._end_stroke()
    assert_equivalent(window, app, "modern texture")
    window._replace_shell("legacy")
    settle(window, app)


# ---------------------------------------------------------------- review regressions (RT2 review of a8ab9ac)

def test_save_with_recomputed_lighting_shows_the_adopted_light(make_window, app, make_map):
    from tededit import brushes
    window = make_window()
    doc, _raw = make_map(14, 14, lighting=True)
    assert window.open_map(doc.path)
    settle(window, app)
    doc = window.document
    brushes.raise_height(doc, brushes.Brush(radius=35, strength=25), (40, 40))
    settle(window, app)
    assert doc.dirty
    before = doc.light.copy()
    doc.save(recompute_lighting=True)
    assert not np.array_equal(before, doc.light), "the bake must change the light plane"
    settle(window, app)
    assert np.array_equal(window.model.light, doc.light)
    assert_equivalent(window, app, "save with lighting")
    window.view_host.show_workspace("3d")
    settle(window, app)
    assert_equivalent(window, app, "save with lighting, 3D")


def test_a_closing_change_merged_with_an_undrawn_plane_change_is_not_closing():
    from tededit.changes import Change, plane_change
    window = (slice(0, 2), slice(0, 2))
    closing = plane_change("heights", window).with_flags(stroke_end=True)
    assert plane_change("heights", (slice(4, 6), slice(4, 6))).merge(closing).stroke_end is False
    assert closing.merge(plane_change("layers", window)).stroke_end is False
    assert closing.merge(closing).stroke_end is True
    # Object and family parts are not drawn as stamps: the flag survives them.
    assert closing.merge(Change(objects_changed=frozenset({3}))).stroke_end is True


def test_a_hold_across_the_stroke_close_draws_every_window(objects_window, app):
    from tededit import brushes
    window = objects_window
    doc = window.document
    brush = brushes.Brush(radius=40, strength=200)
    doc.begin_stroke("Raise")
    brushes.raise_height(doc, brush, (80, 80))          # dispatched: drawn as a stamp
    with doc.held_notifications():
        brushes.raise_height(doc, brush, (320, 260))    # held: never drawn as a stamp
        doc.end_stroke()
    assert_equivalent(window, app, "held stamp at close")


def test_the_first_object_edit_refreshes_the_placement_catalogue(objects_window, app):
    window = objects_window
    doc = window.document
    crc = doc.objects[-1].type_crc
    doc.delete_objects([o.objectid for o in doc.objects if o.type_crc == crc])
    settle(window, app)
    assert crc not in {o.type_crc for o in doc.objects}
    window.placement_dock.show()
    app.processEvents()
    assert window.placement_dock._template_inputs == window._template_inputs()


def test_the_type_list_replaces_only_the_rows_that_differ(objects_window, app, monkeypatch):
    """The placement type list after each catalogue change equals a list
    built afresh: texts, values, enabled states, tooltips and the current
    row; rows the change left alone keep their items."""
    from tededit import templates
    window = objects_window
    doc, dock = window.document, window.placement_dock
    picker = dock.types

    def rows():
        model = picker.model()
        return ([(picker.itemText(i), picker.itemData(i), model.item(i).isEnabled(), model.item(i).toolTip())
                 for i in range(picker.count())], picker.currentIndex())

    def rebuilt():
        dock._rows = None
        dock.refresh()
        return rows()

    def check(label, keeps=()):
        settle(window, app)
        delta = rows()
        model = picker.model()
        assert all(model.item(row) is item for row, item in keeps), label   # before the rebuild below
        # Enabled states from the document itself, not from the catalogue.
        types = {o.type_crc for o in doc.objects}
        for row in range(picker.count()):
            choice = picker.itemData(row)
            expected = (templates.IN_MAP_DUPLICATE_VERIFIED and choice.type_crc in types
                        if choice.source == "map" else choice.source in ("index", "game", "xml"))
            assert model.item(row).isEnabled() == expected, (label, choice)
        assert delta == rebuilt(), label
    provider = fake_provider(doc)
    window.template_provider.index = provider.index
    window._refresh_templates()
    check("index added")
    kept = [picker.model().item(i) for i in range(picker.count())]
    crc = doc.objects[-1].type_crc
    doc.delete_objects([o.objectid for o in doc.objects if o.type_crc == crc])     # a map type goes
    check("type removed", keeps=[(0, kept[0]), (1, kept[2])])
    assert doc.undo()
    check("type back")
    monkeypatch.setattr(templates, "IN_MAP_DUPLICATE_VERIFIED", False)           # map rows disabled
    window._refresh_templates()
    check("disabled")
    monkeypatch.setattr(templates, "IN_MAP_DUPLICATE_VERIFIED", True)
    window._refresh_templates()
    check("enabled")
    dock.search.setText("INDEX")
    check("search")
    dock.search.setText("")
    check("search cleared")
    # A type new to the map: its map row comes in enabled.
    before = {o.type_crc for o in doc.objects}
    index_choice = next(c for c in window.template_provider.choices() if c.source == "index")
    assert doc.place_objects(window.template_provider, index_choice, [(40, 40)])
    assert {o.type_crc for o in doc.objects} - before
    check("type added")


def test_a_failing_callback_never_loses_the_change_for_the_rest():
    doc = object_map(count=4)
    seen, failures = [], []

    def failing(document):
        if not failures:
            failures.append(document.change)
            raise RuntimeError("injected")

    doc.callbacks[:0] = [failing]
    doc.callbacks.append(lambda d: seen.append(d.change))
    with pytest.raises(RuntimeError):
        doc.move_objects({11: (60, 60)})
    assert seen == []
    doc.move_objects({12: (70, 70)})
    assert seen[-1].full or {11, 12} <= seen[-1].objects
    doc.move_objects({13: (80, 80)})
    assert not seen[-1].full and seen[-1].objects == {13}


def test_the_chrome_turn_resyncs_consumers_a_failed_dispatch_missed(objects_window, app):
    window = objects_window
    doc = window.document
    seen, failures = [], []

    def failing(document):
        if not failures:
            failures.append(1)
            raise RuntimeError("injected")

    doc.callbacks.append(failing)
    doc.callbacks.append(lambda d: seen.append(d.change))
    with pytest.raises(RuntimeError):
        doc.move_objects({12: (60, 60)})
    assert seen == []
    window.flush_chrome()                   # no further edit: the timer's turn
    assert len(seen) == 1 and seen[0].full
    assert_equivalent(window, app, "after a failed dispatch")


# ---------------------------------------------------------------- the harness's own negative controls

def test_equivalence_catches_an_omitted_3d_upload(objects_window, app, monkeypatch):
    window = objects_window
    window.view_host.show_workspace("3d")
    settle(window, app)
    with monkeypatch.context() as patch:
        patch.setattr(window.terrain_view, "set_model", lambda model: None)
        window.document.move_objects({12: (222, 111)})
        settle(window, app)
    with pytest.raises(AssertionError, match="terrain"):
        assert_equivalent(window, app, "omitted upload")


def test_equivalence_catches_a_stale_light_plane(make_window, app, make_map):
    window = make_window()
    doc, _raw = make_map(14, 14, lighting=True)
    assert window.open_map(doc.path)
    window.view_host.show_workspace("3d")
    settle(window, app)
    doc = window.document
    assert_equivalent(window, app, "lit map")
    # What the unfixed save did: the document adopts a new light plane and
    # nothing reaches the views.
    doc.light = doc._readonly(np.full_like(doc.light, 255))
    with pytest.raises(AssertionError):
        assert_equivalent(window, app, "stale light")


def test_equivalence_catches_a_stale_raster_window(objects_window, app, monkeypatch):
    window = objects_window
    choose_tool(window, "Raise")
    settle(window, app)
    with monkeypatch.context() as patch:
        patch.setattr(window, "_update_raster", lambda *a, **k: None)
        patch.setattr(window, "update_layers", lambda *a, **k: None)
        window._begin_stroke(3, 3)
        window._move_stroke(5, 3)
        window._end_stroke()
        settle(window, app)
    with pytest.raises(AssertionError, match="raster"):
        assert_equivalent(window, app, "stale raster")


# ---------------------------------------------------------------- before the coalesced refresh runs

def _untouched(doc):
    return (doc.preview_bytes, doc.history.labels, doc.objects)


def test_stale_actions_before_the_chrome_turn_act_safely(objects_window, app, behaviours):
    """Every equivalence check settles the chrome first. Here the chrome has
    not run: actions still show the previous state, and triggering them
    (QAction or dispatcher) must not act on a state they no longer fit."""
    window = objects_window
    doc = window.document
    hub = window.controllers
    hub.session_controller.set("tool", "Select", force=True)
    hub.objects.select([12, 13])
    settle(window, app)
    assert window.delete_action.isEnabled() and window.rotate_action.isEnabled()
    # The selection goes away before the turn: Delete / Rotate are stale-enabled.
    hub.objects.select([])
    before = _untouched(doc)
    for command_id in ("objects.delete", "objects.rotate", "objects.rotate_left", "objects.rotate_right",
                       "objects.duplicate", "objects.cut", "objects.copy"):
        action = window.command_actions.get(command_id)
        if action is not None:
            action.trigger()
        window.command_dispatcher.dispatch(command_id)
        assert _untouched(doc) == before, command_id
    settle(window, app)
    assert not window.delete_action.isEnabled()
    # The selection moves before the turn: Delete acts on the new one only.
    hub.objects.select([12, 13])
    settle(window, app)
    ids = {o.objectid for o in doc.objects}
    hub.objects.select([14])
    window.delete_action.trigger()
    assert {o.objectid for o in doc.objects} == ids - {14}
    settle(window, app)
    assert doc.undo()
    settle(window, app)
    # An edit, then Undo back to clean, then Save before the turn: Save is
    # stale-enabled on a clean map.
    doc.move_objects({14: (230, 230)})
    settle(window, app)
    assert doc.undo() and not doc.dirty
    raw = doc.path.read_bytes() if doc.path is not None and doc.path.exists() else None
    window.command_dispatcher.dispatch("file.save") if "file.save" in window.command_actions else None
    assert not doc.dirty and (raw is None or doc.path.read_bytes() == raw)
    # Undo with nothing left to undo, before the turn.
    labels = doc.history.labels
    window.undo_action.trigger()
    window.command_dispatcher.dispatch("edit.undo")
    assert doc.history.labels == labels and not doc.dirty
    settle(window, app)


# ---------------------------------------------------------------- the undo target: Properties and bindings

def test_bindings_refresh_once_per_edit_at_the_chrome_turn(objects_window, app, monkeypatch):
    window = objects_window
    doc = window.document
    binder = window.binder
    refreshes = []
    original = binder.refresh
    monkeypatch.setattr(binder, "refresh", lambda *a: (refreshes.append(doc.change), original(*a)))
    window.controllers.objects.select([12, 13])
    settle(window, app)
    refreshes.clear()
    doc.move_objects({12: (150, 150)})
    assert refreshes == []                   # none inside the notification
    window.flush_chrome()
    assert len(refreshes) == 1 and refreshes[0] is None
    assert_equivalent(window, app, "bindings after an edit")
    refreshes.clear()
    assert doc.undo()
    window.flush_chrome()
    assert len(refreshes) == 1
    assert_equivalent(window, app, "bindings after undo")


def _gates(controller, doc, ids):
    from tededit.object_fields import FIELDS, field_gate
    return {f.key: field_gate(f, doc, ids, hidden_ids=controller._hidden, provider=controller.provider)
            for f in FIELDS}


def test_the_record_gate_memo_matches_the_gate(objects_window, app, monkeypatch):
    from tededit.object_fields import FIELDS
    window = objects_window
    doc = window.document
    objects = window.controllers.objects
    ids = tuple(o.objectid for o in doc.objects[:6])
    objects.select(ids)
    settle(window, app)

    def memoised():
        return {f.key: objects.field_state(f.key)[:2] for f in FIELDS}

    assert memoised() == _gates(objects, doc, ids)
    doc.move_objects({ids[0]: (140, 160)})
    settle(window, app)
    assert memoised() == _gates(objects, doc, ids)
    hits = len(objects._record_gates)
    assert doc.undo()
    settle(window, app)
    # Undo restores the earlier records: their checks are answered again.
    assert memoised() == _gates(objects, doc, ids)
    assert len(objects._record_gates) == hits
    # A reader the checks depend on changes: the memo starts again.
    # A reader the checks depend on changes, with no notification: the memo
    # and the cached field states start again.
    monkeypatch.setattr(doc, "layer_z_adjust", lambda crc: 0.0)
    assert memoised() == _gates(objects, doc, ids)
    assert objects.field_state("vertical_offset")[0] is True
    monkeypatch.setattr(doc, "layer_z_adjust", lambda crc: None)
    assert memoised() == _gates(objects, doc, ids)
    assert objects.field_state("vertical_offset")[0] is False


def test_the_record_gate_memo_follows_a_corrupt_record(objects_window, app):
    """A record whose payload fails the codec is refused, memo or not, and
    a fixed record (a new object) is checked afresh."""
    from dataclasses import replace
    from tededit.object_fields import field_gate, field_for
    window = objects_window
    doc = window.document
    objects = window.controllers.objects
    good = doc.objects[2]
    minis = tuple((mini, b"\x00" if mini == 0x12 else payload)
                  for mini, payload in dict(good.fields)["object.transform_minis"])
    bad = replace(good, fields=tuple((k, minis if k == "object.transform_minis" else v) for k, v in good.fields))
    field = field_for("angle_z")
    calls = []

    def memo(key, record, compute, inputs=None):
        calls.append(record)
        objects._hold_record_gates()
        return objects._record_gate(key, record, compute, inputs)

    assert field_gate(field, doc, (good.objectid,), memo=memo) == field_gate(field, doc, (good.objectid,))
    roster = doc.objects
    try:
        doc.objects = tuple(bad if o is good else o for o in roster)
        expected = field_gate(field, doc, (good.objectid,))
        assert expected[0] is False
        assert field_gate(field, doc, (good.objectid,), memo=memo) == expected
    finally:
        doc.objects = roster
    assert calls[-1] is bad


# ---------------------------------------------------------------- recovery after a consumer raised (re-review)

def _fail_once(monkeypatch, owner, name):
    original = getattr(owner, name)
    failed = []

    def failing(*args, **kwargs):
        if not failed:
            failed.append(1)
            raise RuntimeError(f"injected in {name}")
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, failing)
    return failed


def test_a_failure_in_the_first_consumer_recovers_without_another_edit(objects_window, app):
    window = objects_window
    doc = window.document
    failed = []

    def first(document):
        if not failed:
            failed.append(1)
            raise RuntimeError("injected first")

    doc.callbacks.insert(0, first)
    with pytest.raises(RuntimeError):
        doc.move_objects({12: (200, 140)})
    assert len(doc._missed) > 1
    app.processEvents()                       # the event loop's next turn, no edit
    assert not doc._missed
    assert_equivalent(window, app, "first consumer failed")


@pytest.mark.parametrize("name", ["sync_objects", "set_feature_model"])
def test_a_failure_inside_the_window_sync_recovers_the_display(objects_window, app, monkeypatch, name):
    window = objects_window
    doc = window.document
    failed = _fail_once(monkeypatch, window.view, name)
    with pytest.raises(RuntimeError):
        doc.move_objects({13: (210, 150)})
    assert failed
    app.processEvents()
    assert not doc._missed
    assert_equivalent(window, app, f"{name} failed")


def test_a_failure_inside_feature_sync_recovers_the_display(features_window, app, monkeypatch):
    window = features_window
    doc = window.document
    failed = _fail_once(monkeypatch, window.view, "sync_features")
    with pytest.raises(RuntimeError):
        doc.move_decal(0, 30, 50)
    assert failed
    app.processEvents()
    assert not doc._missed
    assert_equivalent(window, app, "sync_features failed")


def test_field_states_follow_the_write_verification_flag(objects_window, app, monkeypatch):
    window = objects_window
    objects = window.controllers.objects
    objects.select([12, 13])
    settle(window, app)
    assert objects.field_state("angle_z")[0]
    # No notification: the kernel flag alone changes what is editable.
    monkeypatch.setattr(kernel.import_kernel_module("ted_edit"), "OBJECT_WRITES_VERIFIED", False)
    assert objects.field_state("angle_z")[:2] == (False, "Object writes are blocked until verified")


def test_a_consumer_that_keeps_failing_is_retried_once_per_notification(objects_window, app):
    window = objects_window
    doc = window.document
    calls = []

    def broken(document):
        calls.append(document.change)
        raise RuntimeError("always")

    doc.callbacks.append(broken)
    with pytest.raises(RuntimeError):
        doc.move_objects({12: (200, 140)})
    for _ in range(5):
        try:
            app.processEvents()
        except RuntimeError:
            pass
    assert len(calls) == 2 and calls[1].resync      # the edit, then one recovery turn
    doc.callbacks.remove(broken)
    doc.move_objects({13: (60, 60)})
    settle(window, app)
    assert_equivalent(window, app, "after a persistent failure")


# ---------------------------------------------------------------- RT3 verification through the change sets

def _failed_edit(window, app, checks):
    from tededit import verify
    doc = window.document
    checks.fail_all = True
    doc.move_objects({12: (205, 145)})
    assert doc.verification == verify.PENDING
    assert doc.verify_now() == verify.FAILED
    window._sync_verification()                     # what the idle verifier's finish does
    return doc


def test_the_unverified_indicator_follows_undo_and_redo_at_the_chrome_turn(objects_window, app, checks):
    from tededit import verify
    window = objects_window
    doc = _failed_edit(window, app, checks)
    assert not window.verification_status.isHidden()
    assert_equivalent(window, app, "failed pair")
    assert doc.undo()
    assert doc.verification == verify.VERIFIED
    assert not window.verification_status.isHidden()     # until the chrome turn
    window.flush_chrome()
    assert window.verification_status.isHidden()
    assert_equivalent(window, app, "undo to the verified pair")
    assert doc.redo()
    assert doc.verification == verify.FAILED
    window.flush_chrome()
    assert not window.verification_status.isHidden()
    assert_equivalent(window, app, "redo to the failed pair")


def test_the_indicator_shows_at_a_stroke_release(objects_window, app, checks):
    """The chrome is held while a stroke is open; the indicator a closing
    stroke brings back (an undo inside a held stroke is impossible, so a
    pair state change inside one arrives at its release)."""
    from tededit import verify
    window = objects_window
    doc = _failed_edit(window, app, checks)
    assert doc.undo()
    window.controllers.session_controller.set("tool", "Raise", force=True)
    settle(window, app)
    assert window.verification_status.isHidden()
    assert doc.redo()                               # the failed pair, then a stroke opens at once
    window._begin_stroke(3, 3)
    window._move_stroke(5, 3)
    app.processEvents()
    assert window.verification_status.isHidden()    # held with the chrome during the gesture
    window._end_stroke()
    app.processEvents()
    assert doc.verification == verify.FAILED and not window.verification_status.isHidden()
    assert_equivalent(window, app, "indicator at release")


@pytest.mark.parametrize("shell", ["legacy", "modern"])
def test_a_replay_from_the_checkpoint_takes_the_full_path(objects_window, app, checks, shell, monkeypatch):
    from tededit import verify
    window = objects_window
    if shell == "modern":
        window._replace_shell("modern")
        settle(window, app)
    doc = _failed_edit(window, app, checks)
    seen = []
    doc.callbacks.append(lambda d: seen.append(d.change))
    checks.fail_all = False
    assert window.replay_from_checkpoint()
    assert seen and seen[-1].full
    assert doc.verification == verify.VERIFIED
    settle(window, app)
    assert window.verification_status.isHidden()
    if shell == "modern":
        assert window.shell.verification_button.isHidden()
    assert_equivalent(window, app, f"replay ({shell})")


def test_the_indicator_shows_a_restored_failed_pair_while_recovery_keeps_failing(objects_window, app, checks):
    from tededit import verify
    window = objects_window
    doc = _failed_edit(window, app, checks)
    assert doc.undo()
    window.flush_chrome()
    assert window.verification_status.isHidden()

    def broken(document):
        raise RuntimeError("persistent")

    doc.callbacks.append(broken)
    with pytest.raises(RuntimeError):
        doc.redo()                                  # back to the failed pair; a consumer raises
    assert doc.verification == verify.FAILED
    for _ in range(3):
        try:
            app.processEvents()                     # the chrome turn; recovery fails again
        except RuntimeError:
            pass
    assert not window.verification_status.isHidden()
    doc.callbacks.remove(broken)


def test_quit_shows_why_an_already_failed_map_cannot_simply_be_saved(objects_window, app, checks, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    from tededit import verify
    window = objects_window
    doc = window.document
    checks.fail_all = True
    doc.move_objects({12: (205, 145)})
    assert doc.verify_now() == verify.FAILED       # failed; the indicator not yet synced
    assert window.verification_status.isHidden()
    prompts = []

    def question(parent, title, text, *args):
        prompts.append((title, text, window.verification_status.isHidden()))
        return QMessageBox.StandardButton.Cancel
    monkeypatch.setattr(QMessageBox, "question", question)
    window.close()
    title, text, hidden = prompts[0]
    assert title == "Unsaved map changes"
    assert not hidden and "whole-file check" in text
    assert window.isVisible()
    # Finish the close: a window left open would count as a live session
    # for later tests (the theme default).
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Discard)
    assert window.close()


def test_selection_commands_of_other_controllers_follow_the_selection(objects_window, app):
    # Save selection as prefab, Assign selection to layer and Export
    # selected objects depend on the object selection only: a selection change refreshes them without a
    # full actions pass, as it does the object commands.
    window = objects_window
    hub = window.controllers
    from dataclasses import replace
    from tededit.object_layers import UserLayer
    doc = window.document
    assert doc.set_sidecar(replace(doc.sidecar, layers=(UserLayer("Walls", (11,)),)), label="New layer")
    hub.object_layers.select(0)
    settle(window, app)
    for ids in ([12], [], [12, 13], []):
        hub.objects.select(ids)
        settle(window, app)
        for command in ("prefabs.save", "object_layers.assign", "object_layers.unassign",
                        "transfer.export_selected_objects"):
            enabled = hub.registry.state(command).enabled
            assert window.command_actions[command].isEnabled() == enabled == bool(ids), (command, ids)
        assert_equivalent(window, app, f"select {ids}")
