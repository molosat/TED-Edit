"""Stroke modifiers, holds, ownership and object seating use real documents."""
import numpy as np
import pytest
from tededit.document import MapDocument
from editing_helpers import (app, fake_3d, make_window, make_map, flat_map, bumpy_map, hub,
    legacy_window, read_only_map, seated_map, heights, roughness, passability_at, object_offsets)  # noqa: F401


def test_ctrl_inverts_raise_by_the_same_profile(hub, flat_map):
    hub.session_controller.set("tool", "Raise")
    hub.strokes.begin(16, 16, mode="invert"); hub.strokes.end()
    lowered = heights(flat_map).copy(); flat_map.undo()
    hub.session_controller.set("tool", "Lower")
    hub.strokes.begin(16, 16); hub.strokes.end()
    assert np.array_equal(heights(flat_map), lowered)


def test_mmb_smooth_is_one_stroke_per_hold(hub, bumpy_map):
    hub.session_controller.set("tool", "Raise"); before = roughness(bumpy_map)
    assert hub.strokes.begin(16, 16, mode="smooth")
    assert hub.height.get("build_up") is False
    first = heights(bumpy_map).copy()
    assert hub.strokes.hold(250) == 2
    assert not np.array_equal(first, heights(bumpy_map))
    hub.end_stroke()
    assert len(bumpy_map.history.labels) == 1 and roughness(bumpy_map) < before


def test_mmb_in_passability_paints_the_class(hub, flat_map):
    hub.session_controller.set("tool", "Paint passability"); hub.passability.set("code", 0x100)
    hub.strokes.begin(16, 16, mode="smooth"); hub.strokes.end()
    assert passability_at(flat_map, 16, 16) == 0x100


def test_build_up_off_by_default_and_100ms_when_on(hub, flat_map):
    hub.session_controller.set("tool", "Raise"); hub.strokes.begin(16, 16)
    assert hub.strokes.hold(250) == 0
    hub.height.set("build_up", True)
    assert hub.strokes.hold(250) == 2 and hub.strokes.hold(60) == 1
    hub.strokes.end(); assert len(flat_map.history.labels) == 1


def test_refused_stroke_leaves_no_entry(hub, read_only_map):
    assert not hub.strokes.begin(16, 16) and read_only_map.history.labels == ()


def test_objects_keep_height_above_ground_and_undo_redo(hub, seated_map, tmp_path):
    doc = seated_map; before = (doc.heights.copy(), doc.objects)
    hub.session_controller.set("tool", "Raise"); assert hub.strokes.begin(16, 16)
    assert hub.end_stroke()
    after = (doc.heights.copy(), doc.objects)
    assert object_offsets(doc) == pytest.approx((0.0, 75.0, 100.0), abs=1e-3)
    assert doc.object(13) == before[1][2]
    assert len(doc.history.labels) == 1 and doc.history.stroke is None
    doc.undo(); np.testing.assert_array_equal(doc.heights, before[0]); assert doc.objects == before[1]
    doc.redo(); np.testing.assert_array_equal(doc.heights, after[0]); assert doc.objects == after[1]
    path = tmp_path / "seated.ted"; doc.save(path)
    assert object_offsets(MapDocument(path)) == pytest.approx((0.0, 75.0, 100.0), abs=1e-3)


def test_modifier_changes_later_stamps_with_one_begin(hub, flat_map):
    hub.session_controller.set("tool", "Raise"); hub.height.set("build_up", True)
    assert hub.strokes.begin(16, 16)
    before = heights(flat_map).copy()
    hub.strokes.set_modifier(True); assert hub.strokes.hold(100) == 1
    assert heights(flat_map)[16, 16] < before[16, 16]
    hub.strokes.set_modifier(False); hub.strokes.hold(100); hub.end_stroke()
    assert flat_map.history.labels == ("Raise",)


@pytest.mark.parametrize("route", ["hub", "close", "engine", "transients", "host", "undo", "show", "detach"])
def test_finalization_prepares_before_single_document_commit(legacy_window, flat_map, monkeypatch, route):
    w = legacy_window; h = w.controllers
    h.session_controller.set("tool", "Raise"); h.strokes.begin(16, 16)
    calls = []
    prepare, commit = h.strokes._prepare_finish, flat_map.end_stroke
    def preparing():
        calls.append("prepare"); return prepare()
    def committing():
        calls.append("commit"); return commit()
    monkeypatch.setattr(h.strokes, "_prepare_finish", preparing)
    monkeypatch.setattr(flat_map, "end_stroke", committing)
    {"hub": h.end_stroke, "close": h.close_strokes, "engine": h.strokes.end,
     "transients": h.close_transients, "host": w._end_stroke, "undo": h.session_controller.undo,
     "show": lambda: w.show_document(flat_map), "detach": w._detach_document}[route]()
    assert calls == ["prepare", "commit"]
    assert not h.end_stroke()


def test_legacy_build_up_checkbox(legacy_window, flat_map):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    w = legacy_window; h = w.controllers
    h.session_controller.set("tool", "Raise")
    assert not w.tools_dock.build_up.isChecked()
    from PySide6.QtCore import QPoint
    box = w.tools_dock.build_up
    # On the indicator: under Legacy's Classic style only the box and its text take a click.
    QTest.mouseClick(box, Qt.LeftButton, pos=QPoint(5, box.height() // 2))
    h.strokes.begin(16, 16); assert h.strokes.hold(250) == 2
    w._end_stroke(); assert flat_map.history.labels == ("Raise",)


def test_unwritable_affected_object_refuses_before_terrain_stamp(hub, seated_map, monkeypatch):
    from tededit import kernel
    def refuse(view, objectids):
        raise kernel.WriteRefusal("object-refused", "Affected object cannot be moved")
    monkeypatch.setattr(kernel, "preflight_object_moves", refuse)
    before = seated_map.heights.copy(), seated_map.preview_bytes, seated_map.history.labels
    reports = []; hub.height.status.connect(lambda level, text: reports.append((level, text)))
    hub.session_controller.set("tool", "Raise")
    assert not hub.strokes.begin(16, 16)
    np.testing.assert_array_equal(seated_map.heights, before[0])
    assert (seated_map.preview_bytes, seated_map.history.labels) == before[1:]
    assert reports[-1][0] == "error" and seated_map.history.stroke is None


def test_new_unwritable_object_cancels_later_stamp(hub, seated_map, monkeypatch):
    from tededit import brushes, kernel

    doc = seated_map
    hub.session_controller.set("tool", "Raise")
    hub.height.set("radius", 20)
    before = (doc.heights.tobytes(), doc.preview_bytes, doc.objects,
              tuple(doc.pending_operations), doc.history.labels, doc.dirty)
    preflight, stamp = kernel.preflight_object_moves, brushes.raise_height
    checked, stamped = [], []
    refused = False

    def check(view, objectids):
        nonlocal refused
        ids = tuple(objectids)
        checked.extend(ids)
        if 13 in ids:
            # The new object's first terrain stamp has not run yet.
            assert doc.heights[1, 1] == 0
            refused = True
            raise kernel.WriteRefusal("object-refused", "New affected object cannot be moved")
        return preflight(view, ids)

    def apply_stamp(*args, **kwargs):
        assert not refused
        stamped.append(args[2])
        return stamp(*args, **kwargs)

    monkeypatch.setattr(kernel, "preflight_object_moves", check)
    monkeypatch.setattr(brushes, "raise_height", apply_stamp)
    reports = []
    hub.height.status.connect(lambda level, text: reports.append((level, text)))
    assert hub.strokes.begin(16, 16)
    assert set(checked) == {11, 12} and len(stamped) == 1
    assert doc.heights.tobytes() != before[0]
    hub.strokes.move(1, 1)
    assert refused and checked.count(13) == 1
    assert checked.count(11) == checked.count(12) == 1
    assert not hub.strokes.active and not hub.strokes.preflighted_objects
    assert doc.history.stroke is None and hub.pending_window is None
    assert (doc.heights.tobytes(), doc.preview_bytes, doc.objects,
            tuple(doc.pending_operations), doc.history.labels, doc.dirty) == before
    assert reports[-1][0] == "error"
    assert not hub.end_stroke()
    # Cancellation must also discard the successful objects' cached checks.
    refused = False
    assert hub.strokes.begin(16, 16)
    assert checked.count(11) == checked.count(12) == 2
    hub.end_stroke()


@pytest.mark.parametrize("three_d_active", [False, True])
def test_movement_reseating_refusal_restores_both_views(
        legacy_window, seated_map, app, monkeypatch, three_d_active):
    from tededit import kernel
    from tededit.controllers.base import Prompts
    w, h, doc = legacy_window, legacy_window.controllers, seated_map
    h.prompts = Prompts()
    h.session_controller.set("tool", "Raise")
    w.view_host.show_workspace("3d")
    terrain = w.terrain_view
    if not three_d_active:
        w.view_host.show_workspace("2d")
    app.processEvents()
    before = doc.heights.copy(), doc.preview_bytes, doc.objects, doc.dirty
    image = w.view._raster.pixmap().toImage().copy()
    rasters = {key: value.copy() for key, value in w._rasters.items()}
    terrain_heights = terrain.model.heights.copy()
    refreshed_models, raster_windows = [], []
    set_model, set_raster = terrain.set_model, w.view.set_raster
    def refresh_model(model):
        refreshed_models.append(model.heights.copy())
        set_model(model)
    def refresh_raster(rgba, window=None):
        raster_windows.append(window)
        set_raster(rgba, window)
    monkeypatch.setattr(terrain, "set_model", refresh_model)
    monkeypatch.setattr(w.view, "set_raster", refresh_raster)
    assert h.strokes.begin(16, 16)
    h.strokes.move(19, 16)
    assert h.strokes.active and np.count_nonzero(doc.heights != before[0]) > 1
    assert w.view._raster.pixmap().toImage() != image
    refreshed_models.clear()
    raster_windows.clear()
    def refuse(*_):
        raise kernel.WriteRefusal("movement-reseat-refused", "Movement reseating refused")
    monkeypatch.setattr(kernel, "preflight_object_moves", refuse)
    # Reach object 13, which has not been checked by earlier stamps.
    h.strokes.move(1, 1)
    np.testing.assert_array_equal(doc.heights, before[0])
    assert (doc.preview_bytes, doc.objects, doc.dirty) == before[1:]
    assert doc.history.labels == () and doc.history.stroke is None
    assert not h.strokes.active and h.pending_window is None
    assert w.view._raster.pixmap().toImage() == image
    assert raster_windows[-1] is None and raster_windows.count(None) == 1
    for key, expected in rasters.items():
        np.testing.assert_array_equal(w._rasters[key], expected)
    if not three_d_active:
        assert w._terrain_dirty and not refreshed_models
        w.view_host.show_workspace("3d")
    assert refreshed_models
    np.testing.assert_array_equal(refreshed_models[-1], terrain_heights)
    np.testing.assert_array_equal(terrain.model.heights, terrain_heights)


@pytest.mark.parametrize("route", ["release", "tool", "save", "switch"])
@pytest.mark.parametrize("failure", ["refusal", "after_reseat"])
def test_final_reseating_failure_rolls_back_and_releases_gesture(
        legacy_window, seated_map, app, monkeypatch, tmp_path, route, failure):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from tededit import kernel
    from test_ui_interface_switch import switch
    w, h, doc = legacy_window, legacy_window.controllers, seated_map
    h.session_controller.set("tool", "Raise")
    w.view_host.show_workspace("3d")
    terrain_heights = w.terrain_view.model.heights.copy()
    w.view_host.show_workspace("2d")
    image = w.view._raster.pixmap().toImage().copy()
    rasters = {key: value.copy() for key, value in w._rasters.items()}
    before = (doc.heights.tobytes(), doc.layers.tobytes(), doc.passability.tobytes(),
              doc.preview_bytes, doc.objects, tuple(doc.pending_operations), doc.history.labels, doc.dirty)
    reports = []
    h.height.status.connect(lambda level, text: reports.append((level, text)))
    w.view.fit(); app.processEvents()
    position = w.view.mapFromScene(w.view.grid_to_scene(16, 16))
    QTest.mousePress(w.view.viewport(), Qt.LeftButton, pos=position)
    assert h.strokes.active and doc.history.stroke is not None and w.view._drawing
    h.strokes.move(19, 16)
    assert doc.heights.tobytes() != before[0]
    assert w.view._raster.pixmap().toImage() != image
    assert not reports
    # The minimal fixture has no baked-lighting inputs; test terrain/object save.
    h.session_controller.set("recompute_lighting", False)
    with monkeypatch.context() as fault:
        if failure == "refusal":
            def refuse(*_):
                raise kernel.WriteRefusal("final-reseat-refused", "Final reseating refused")
            fault.setattr(kernel, "stage_object_operations", refuse)
        else:
            reseat = doc.reseat_objects
            def fail_after_reseat(*args):
                assert reseat(*args) > 0
                raise RuntimeError("Final reseating failed after object staging")
            fault.setattr(doc, "reseat_objects", fail_after_reseat)
        if route == "release":
            QTest.mouseRelease(w.view.viewport(), Qt.LeftButton, pos=position)
        elif route == "tool":
            assert h.session_controller.set("tool", "Paint texture")
        elif route == "save":
            assert w.save_map(path=tmp_path / "cancelled-stroke.ted")
        else:
            assert switch(w, app, "modern") == (True, "")
    assert reports and reports[-1][0] == "error" and "Final reseating" in reports[-1][1]
    assert not h.strokes.active and h.strokes.document is None and doc.history.stroke is None
    assert not w.view._drawing and not w.view._object_drag
    assert h.objects._drag_origin is None and h.objects._drag_positions is None
    assert (doc.heights.tobytes(), doc.layers.tobytes(), doc.passability.tobytes(),
            doc.preview_bytes, doc.objects, tuple(doc.pending_operations), doc.history.labels, doc.dirty) == before
    assert w.view._raster.pixmap().toImage() == image
    for key, expected in rasters.items():
        np.testing.assert_array_equal(w._rasters[key], expected)
    w._sync_terrain()
    np.testing.assert_array_equal(w.terrain_view.model.heights, terrain_heights)
    assert not h.end_stroke()
    if route == "save":
        reopened = MapDocument(tmp_path / "cancelled-stroke.ted")
        assert reopened.heights.tobytes() == before[0] and reopened.objects == before[4]
    h.session_controller.set("tool", "Raise")
    assert h.strokes.begin(16, 16) and h.end_stroke()
    assert doc.history.labels == ("Raise",)
    assert doc.undo() and doc.heights.tobytes() == before[0] and doc.objects == before[4]


def test_final_reseating_failure_preserves_existing_edit_and_redo(hub, seated_map, monkeypatch):
    from tededit import kernel
    doc = seated_map
    hub.session_controller.set("tool", "Raise")
    assert hub.strokes.begin(16, 16) and hub.end_stroke()
    assert hub.strokes.begin(16, 16) and hub.end_stroke()
    assert doc.undo()
    before = doc.heights.tobytes(), doc.preview_bytes, doc.objects, doc.history.labels, tuple(doc.history._redo), doc.dirty
    assert hub.strokes.begin(16, 16)
    with monkeypatch.context() as fault:
        def refuse(*_):
            raise kernel.WriteRefusal("final-reseat-refused", "Final reseating refused")
        fault.setattr(kernel, "stage_object_operations", refuse)
        assert not hub.end_stroke()
    assert (doc.heights.tobytes(), doc.preview_bytes, doc.objects, doc.history.labels, tuple(doc.history._redo), doc.dirty) == before
    assert doc.redo() and doc.history.labels == ("Raise", "Raise")


def test_halo_object_seated_and_captured_document_owns_finish(hub, seated_map, tmp_path):
    import numpy as np
    from editing_helpers import make_editable_map
    from tededit import kernel
    hub.session_controller.set("tool", "Raise"); hub.height.set("radius", 20)
    # The x=330 object uses vertex x=320 in its bilinear support.
    assert hub.strokes.begin(16, 16)
    replacement = make_editable_map(tmp_path, np.zeros((33, 33), dtype=np.int16))
    hub.session.set_document("map", replacement)
    assert hub.end_stroke()
    assert seated_map.history.labels == ("Raise",) and replacement.history.labels == ()
    assert object_offsets(seated_map)[:2] == pytest.approx((0, 75), abs=1e-3)


@pytest.mark.parametrize("position,pick", [((-100, 320, 75), (0, 16)), ((740, 320, 75), (32, 16)),
                                        ((320, -100, 75), (16, 0)), ((320, 740, 75), (16, 32))])
def test_outside_edge_objects_keep_their_clamped_support_offset(app, tmp_path, position, pick):
    from tededit.controllers import Controllers
    from tededit.session import Session
    from editing_helpers import fx, make_editable_map
    from tededit import kernel
    doc = make_editable_map(tmp_path, np.zeros((33, 33), dtype=np.int16), objects=(
        fx.modern_object_record(11, 123, position, (0, 0, 0)),))
    h = Controllers(Session()); h.session.set_document("map", doc)
    h.configure_tools(doc, kernel.known_passability_codes()); h.session_controller.set("tool", "Raise")
    initial = doc.heights.copy(), doc.objects
    assert h.strokes.begin(*pick); assert h.end_stroke()
    assert doc.objects[0].position[:2] == position[:2]
    assert doc.objects[0].position[2] > position[2]
    assert object_offsets(doc) == pytest.approx((75,), abs=1e-3)
    after = doc.heights.copy(), doc.objects
    assert doc.undo(); np.testing.assert_array_equal(doc.heights, initial[0]); assert doc.objects == initial[1]
    assert doc.redo(); np.testing.assert_array_equal(doc.heights, after[0]); assert doc.objects == after[1]


@pytest.mark.parametrize("boundary", ["failure", "renderer"])
def test_renderer_retirement_finalizes_before_cleanup_and_disconnects_old_input(legacy_window, seated_map, monkeypatch, boundary):
    from PySide6.QtCore import Signal
    from test_ui_shells import FakeTerrainView
    from tededit.ui import main_window
    class RetiringView(FakeTerrainView):
        stroke_started = Signal(float, float)
        stroke_moved = Signal(float, float)
        stroke_finished = Signal()
        cycle_placement = Signal(int)
    monkeypatch.setattr(main_window, "create_terrain_view", RetiringView)
    w = legacy_window; h = w.controllers
    w.view_host.show_workspace("3d"); old = w.terrain_view
    h.session_controller.set("tool", "Raise"); old.stroke_started.emit(16, 16)
    assert h.strokes.active and seated_map.history.stroke is not None
    observed = []
    def cleanup():
        observed.append((seated_map.history.stroke, h.strokes.active))
        old.stroke_started.emit(10, 10)
        observed.append((seated_map.history.stroke, h.strokes.active))
    monkeypatch.setattr(old, "cleanup", cleanup)
    if boundary == "failure":
        w._terrain_failed("Synthetic loss")
    else:
        w.set_terrain_renderer("Direct3D9")
    assert observed == [(None, False), (None, False)]
    assert seated_map.history.labels == ("Raise",) and seated_map.history.stroke is None
    assert object_offsets(seated_map) == pytest.approx((0, 75, 100), abs=1e-3)
    before = seated_map.heights.copy()
    old.stroke_started.emit(10, 10); old.stroke_moved.emit(11, 10); old.stroke_finished.emit()
    np.testing.assert_array_equal(seated_map.heights, before)
    assert seated_map.history.labels == ("Raise",) and not h.strokes.active
