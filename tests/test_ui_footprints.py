"""The Footprints layer in both shells (X3): background compute, stale
results, the selection highlight, the 2D item and the 3D overlays."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import threading
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication
from tededit.document import MapDocument
from tededit.ui.main_window import MainWindow

from tededit import footprints, placement_tools
from tededit.d3d import overlays as d3d_overlays
from editing_helpers import (app, fake_3d, make_editable_map, make_window, object_map,  # noqa: F401
                             seated_map)
from test_ui_shaping import shape_window, shell  # noqa: F401

DIMS = (40.0, 40.0, -20.0, -20.0)


@pytest.fixture
def jobs(shape_window, monkeypatch):
    found = []

    def record(name, operation, deliver):
        found.append((name, operation, deliver))
        return name
    monkeypatch.setattr(shape_window, "run_background", record)
    return found


@pytest.fixture
def resolved(shape_window, monkeypatch):
    """Every type's footprint already cached as DIMS (the ones in
    ``pending`` still resolving); ensure_occupancy calls are recorded."""
    state = SimpleNamespace(pending=set(), ensured=[])
    monkeypatch.setattr(shape_window, "_footprint_cached", lambda crc: crc not in state.pending)
    monkeypatch.setattr(shape_window, "_obstacle_footprint", lambda crc: DIMS)
    monkeypatch.setattr(shape_window, "ensure_occupancy", lambda: state.ensured.append(True) or False)
    return state


def deliver(job):
    _name, operation, deliver = job
    return deliver(operation())


def turn_on(window, jobs):
    assert window.controllers.view.set("footprints_visible", True)
    assert [name for name, *_ in jobs] == ["footprints"]
    return jobs.pop()


def recompute(overlays, jobs):
    timer = overlays._footprint_timer
    assert timer.isActive()
    timer.stop()
    timer.timeout.emit()
    assert [name for name, *_ in jobs] == ["footprints"]
    return jobs.pop()


def yellow_rows(state):
    rows = d3d_overlays.feature_overlay_lines(state)
    return int((rows[:, 3].copy().view(np.uint32) == d3d_overlays.YELLOW).sum()) if len(rows) else 0


def test_layer_is_off_by_default_listed_and_explained(
    shape_window: MainWindow, seated_map: MapDocument, shell: str, app: QApplication,
) -> None:
    window = shape_window
    view = window.controllers.view
    assert view.get("footprints_visible") is False
    assert "footprints" in __import__("tededit.controllers.view", fromlist=["x"]).TOGGLE_ONLY_LAYERS
    state = view.layer_applicability("footprints", slider=False)
    assert state.enabled and footprints.NOTE in state.tooltip
    if shell == "legacy":
        dock = window.layers_dock
        dock.show()
        app.processEvents()
        assert "footprints" in dock.checkboxes and not dock.checkboxes["footprints"].isChecked()
        assert not dock.sliders["footprints"].isVisibleTo(dock)
        assert footprints.NOTE in dock.checkboxes["footprints"].toolTip()
    else:
        right = window.shell.right_panel
        right.tabs.setCurrentWidget(right.layers)
        app.processEvents()
        assert "view.footprints_visible" in right.layer_controls
    assert "view.footprints_visible" in window.shell.reachable()


def test_turning_on_computes_in_the_background(shape_window, seated_map, jobs, resolved):
    window = shape_window
    overlays = window.controllers.overlays
    job = turn_on(window, jobs)
    assert window.view._footprint_item is None and overlays.footprints() is None
    assert deliver(job)
    shown = overlays.footprints()
    assert shown.objects == 3 and shown.unresolved == 0
    item = window.view._footprint_item
    assert item is not None and item.isVisible()
    assert (item.pixmap().width(), item.pixmap().height()) == (seated_map.width, seated_map.height)
    assert item.zValue() == 0.55 and item.opacity() == footprints.OPACITY_2D
    assert window.terrain_view._footprint_overlay is shown
    window.flush_chrome()
    assert shown.summary in window.statusBar().currentMessage()
    window.controllers.view.set("footprints_visible", False)
    assert window.view._footprint_item is None and window.terrain_view._footprint_overlay is None
    assert overlays.footprints() is None


def test_d3d_scene_draws_the_footprints(shape_window, seated_map, jobs, resolved, monkeypatch):
    from test_d3d_overlays import overlay_scene, CAMERA
    window = shape_window
    deliver(turn_on(window, jobs))
    shown = window.controllers.overlays.footprints()
    scene, renderer, _ = overlay_scene(monkeypatch)
    scene.set_footprints(shown)
    scene.sync(CAMERA, 800, 600)
    assert scene._footprints_for is shown and scene._footprints is not None
    assert scene._footprints[1:] == shown.tint.span() and not scene._footprint_failures
    texture = scene._footprints[0]
    scene.sync(CAMERA, 800, 600)
    assert scene._footprints[0] == texture               # rebuilt only for a new FootprintMap
    scene.set_footprints(None)
    scene.sync(CAMERA, 800, 600)
    assert scene._footprints is None
    scene.clear()


def test_selection_updates_only_the_highlight(shape_window, seated_map, jobs, resolved):
    window = shape_window
    hub = window.controllers
    deliver(turn_on(window, jobs))
    shown = hub.overlays.footprints()
    hub.objects.select((11,))
    assert jobs == [] and not hub.overlays._footprint_timer.isActive()
    assert hub.overlays.footprints() is shown
    expected = tuple((float(x) * 20, float(y) * 20) for x, y in shown.cells_of((11,)))
    assert expected and window.view._feature_overlays.footprint_selection == expected
    terrain_state = window.terrain_view._feature_overlays
    assert terrain_state.footprint_selection == expected
    assert yellow_rows(terrain_state) == 8 * len(expected)
    hub.objects.select(())
    assert window.view._feature_overlays.footprint_selection == ()
    # Off: no highlight, whatever is selected.
    hub.objects.select((12,))
    hub.view.set("footprints_visible", False)
    assert window.view._feature_overlays.footprint_selection == ()


def test_stale_results_are_dropped(shape_window, seated_map, jobs, resolved, tmp_path):
    window = shape_window
    hub = window.controllers
    overlays = hub.overlays
    first = turn_on(window, jobs)
    # A move of 11 while the job runs makes its result stale.
    seated_map.move_objects_keeping_offset({11: (400.0, 400.0)}, label="Move objects")
    assert not deliver(first) and overlays.footprints() is None
    second = recompute(overlays, jobs)
    assert deliver(second)
    cells = {tuple(c) for c in overlays.footprints().cells[11].tolist()}
    assert cells == placement_tools.footprint_cells(400.0, 400.0, 0.0, *DIMS)
    # Undo: one recompute.
    assert hub.registry.run("edit.undo")
    assert jobs == []
    third = recompute(overlays, jobs)
    assert deliver(third)
    assert {tuple(c) for c in overlays.footprints().cells[11].tolist()} == placement_tools.footprint_cells(
        320.0, 320.0, 0.0, *DIMS)
    # The layer turned off before the delivery: no item.
    overlays.request_footprints()
    fourth = jobs.pop()
    hub.view.set("footprints_visible", False)
    assert not deliver(fourth)
    assert window.view._footprint_item is None and window.terrain_view._footprint_overlay is None
    # Another map: the old map's result is dropped and the views are cleared.
    hub.view.set("footprints_visible", True)
    fifth = jobs.pop()
    assert deliver(fifth) and window.view._footprint_item is not None
    hub.overlays.request_footprints()
    sixth = jobs.pop()
    other = make_editable_map(tmp_path, np.zeros((17, 17), np.int16))
    window.show_document(other)
    assert window.view._footprint_item is None and window.terrain_view._footprint_overlay is None
    assert overlays.footprints() is None
    assert not deliver(sixth)
    assert window.view._footprint_item is None and overlays.footprints() is None
    seventh = jobs.pop()       # the new map, recomputed because the layer is on
    assert deliver(seventh)
    assert window.view._footprint_item.pixmap().width() == 17


def test_a_result_delivered_during_a_drag_is_rejected(shape_window, seated_map, jobs, resolved):
    window = shape_window
    overlays = window.controllers.overlays
    job = turn_on(window, jobs)
    seated_map.begin_stroke("Move objects")
    try:
        assert not deliver(job) and overlays.footprints() is None
        assert overlays._footprint_timer.isActive()
        overlays._footprint_timer.stop()
        overlays._footprint_timer.timeout.emit()
        assert jobs == [] and overlays._footprint_timer.isActive()   # waits for the stroke's end
    finally:
        seated_map.end_stroke()
    overlays._footprint_timer.stop()
    overlays._footprint_timer.timeout.emit()
    assert [name for name, *_ in jobs] == ["footprints"]


def test_types_resolving_later_recompute(shape_window, seated_map, jobs, resolved):
    window = shape_window
    overlays = window.controllers.overlays
    resolved.pending.add(seated_map.objects[0].type_crc)
    dims, missing = window.cached_footprints({o.type_crc for o in seated_map.objects})
    assert missing == 1 and dims == {} and resolved.ensured
    resolved.ensured.clear()
    job = turn_on(window, jobs)
    assert resolved.ensured
    assert deliver(job)
    assert overlays.footprints().unresolved == 1 and overlays.footprints().objects == 0
    window.flush_chrome()
    assert "1 types still resolving" in window.statusBar().currentMessage()
    resolved.pending.clear()
    overlays.footprints_arrived()
    assert [name for name, *_ in jobs] == ["footprints"]
    assert deliver(jobs.pop()) and overlays.footprints().objects == 3
    # Off: an arrival requests nothing.
    window.controllers.view.set("footprints_visible", False)
    overlays.footprints_arrived()
    assert jobs == []


def test_never_resolves_on_the_gui_thread(shape_window, seated_map, jobs, monkeypatch):
    window = shape_window
    calls = []

    def refuse(*args):
        calls.append(threading.current_thread() is threading.main_thread())
        raise AssertionError("obstacle_footprint called")
    monkeypatch.setattr(placement_tools, "obstacle_footprint", refuse)
    monkeypatch.setattr(window, "game_data", SimpleNamespace(root=None))
    monkeypatch.setattr(window.template_provider, "xml", SimpleNamespace(names=(), definitions={}, factions=[]))
    ensured = []
    monkeypatch.setattr(window, "ensure_occupancy", lambda: ensured.append(True) or False)
    job = turn_on(window, jobs)
    assert deliver(job)
    assert calls == [] and ensured
    assert window.controllers.overlays.footprints().unresolved == 1


def test_space_map_disables_the_layer(make_window, app):
    window = make_window()
    window.show_document(object_map("space"))
    app.processEvents()
    state = window.controllers.view.layer_applicability("footprints", slider=False)
    assert not state.enabled
    window.controllers.view.set("footprints_visible", True)
    assert window.controllers.overlays.footprints() is None


def test_no_host_reads_the_document(app, tmp_path):
    from test_mirror_strokes import hub_for
    from editing_helpers import fx
    doc = make_editable_map(tmp_path, np.zeros((33, 33), np.int16), objects=(
        fx.modern_object_record(11, 123, (320, 320, 0), (0, 0, 0)),))
    doc.obstacle_footprint = lambda crc: DIMS
    hub = hub_for(doc)
    hub.view.set("footprints_visible", True)
    shown = hub.overlays.footprints()
    assert shown is not None and set(shown.cells) == {11}


def test_footprint_overlay_separate_from_runtime_obstacles(shape_window, seated_map, jobs, resolved,
                                                           monkeypatch):
    window = shape_window
    view = window.terrain_view
    pushed = []
    monkeypatch.setattr(view, "set_obstacles", lambda *args: pushed.append(args))
    monkeypatch.setattr(type(view), "terrain_overlay_active", property(lambda self: True), raising=False)
    window._push_obstacles()
    before = pushed[-1]
    deliver(turn_on(window, jobs))
    window._push_obstacles()
    assert pushed[-1] == before
    window.controllers.view.set("footprints_visible", False)
    window._push_obstacles()
    assert pushed[-1] == before


def test_gl_view_draws_the_footprints_after_the_slope(app, monkeypatch):
    from tededit.ui.terrain3d import Terrain3DView
    shown = footprints.compute([(1, 7, 100.0, 100.0, 0.0, 0)], {7: DIMS}, (33, 33))
    view = Terrain3DView()
    try:
        drawn = []
        monkeypatch.setattr(view, "_draw_tint", lambda prefix, overlay, mvp, alpha: drawn.append((prefix, overlay, alpha)))
        view.set_slope_overlay(None)
        view.set_footprint_overlay(shown)
        view._draw_slope(None)
        view._draw_footprints(None)
        assert drawn == [("_slope", None, __import__("tededit.slope_map", fromlist=["x"]).MESH_ALPHA),
                         ("_footprint", shown, footprints.MESH_ALPHA)]
    finally:
        view.cleanup(); view.deleteLater(); app.processEvents()


def test_footprint_task_arrival_recomputes(shape_window, seated_map, jobs, resolved, monkeypatch):
    window = shape_window
    deliver(turn_on(window, jobs))
    types = (seated_map.objects[0].type_crc,)
    monkeypatch.setattr(window, "game_data", SimpleNamespace(root=None))
    monkeypatch.setattr(window.template_provider, "xml", SimpleNamespace(names=(), definitions={}, factions=[]))
    key = ("footprints", window._game_generation, id(window.game_data), id(window.template_provider.xml), types)

    window._apply_task_result(key, {types[0]: (DIMS, None)})
    assert [name for name, *_ in jobs] == ["footprints"]


def test_an_older_requests_worker_failure_is_stale(shape_window, seated_map, jobs, resolved):
    """request A, then B; B's result is shown; A's
    worker failure arriving last is stale: B's result stays, no error."""
    window = shape_window
    overlays = window.controllers.overlays
    found = []
    overlays.status.connect(lambda level, text: found.append((level, text)))
    first = turn_on(window, jobs)
    assert overlays.request_footprints()
    assert deliver(jobs.pop())
    shown = overlays.footprints()
    assert shown is not None
    _name, _operation, delivered = first
    assert not delivered(RuntimeError("worker failed"))
    assert overlays.footprints() is shown
    assert not [entry for entry in found if entry[0] == "error"]
    assert not overlays._footprint_timer.isActive() and not jobs


def test_a_result_from_the_previous_game_is_dropped(shape_window, seated_map, jobs, resolved):
    """the footprints are read from the game's
    catalogue, so the game generation and type table are one of the
    request's inputs: a delivery read under another game is dropped
    whatever its serial; a game switch clears the shown layer at once and
    recomputes at idle."""
    window = shape_window
    overlays = window.controllers.overlays
    old = turn_on(window, jobs)
    window._game_generation += 1             # another game, before any controller heard of it
    assert not deliver(old) and overlays.footprints() is None
    assert overlays.request_footprints()
    assert deliver(jobs.pop()) and overlays.footprints() is not None
    assert overlays.request_footprints()
    pending = jobs.pop()
    window.set_game_folder(None)              # the window's game switch
    assert overlays.footprints() is None and overlays.footprint_image() is None
    assert jobs == []                         # nothing read inside the switch
    assert not deliver(pending) and overlays.footprints() is None
    assert deliver(recompute(overlays, jobs)) and overlays.footprints() is not None
