"""The main window drives the D3D view's overlays and picking (pass48)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")

from test_objects import object_map
from test_ui_editor import app, window
from test_ui_objects import show_objects

from editing_helpers import (flat_map, bumpy_map, seated_map, two_layer_map, land_map, settings_map, event_pixel,
                             TerrainPickingD3DView, roughness)
from test_ui_shells import fake_3d, make_window
from test_ui_interface_switch import switch
from tededit.ui.terrain3d import Terrain3DView
from tededit.document import MapDocument
from tededit.ui.main_window import MainWindow
from PySide6.QtWidgets import QApplication


class CpuGL(Terrain3DView):
    def initializeGL(self): pass
    def paintGL(self): pass
    def editing_capabilities(self):
        from tededit.ui.recovery import DELIVERED_EDITING
        return DELIVERED_EDITING
    def expect_first_present(self):
        from tededit.ui.timers import call_later
        call_later(0, self, self._presented)
    def _presented(self):
        from time import perf_counter
        self.first_presented.emit(perf_counter())


@pytest.fixture(params=("d3d", "gl"))
def editing_window(request, make_window, monkeypatch, flat_map, app):
    """Real CPU camera/picking/setters; only presentation and GPU uploads replaced."""
    from time import perf_counter
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QWidget
    from tededit.ui import d3d_view, main_window
    from tededit.ui.terrain3d import Terrain3DView
    from test_d3d_view_lifecycle import FakeRenderer
    from tededit.d3d.camera import EditorCamera

    monkeypatch.setattr(d3d_view, "Renderer", FakeRenderer)
    monkeypatch.setattr(main_window, "create_terrain_view", TerrainPickingD3DView if request.param == "d3d" else CpuGL)
    window = make_window()
    monkeypatch.setattr(window, "_check_terrain_context", lambda: None)
    window.show_document(flat_map)
    window.view_host.show_workspace("3d"); app.processEvents()
    assert window.terrain_view is not None, window.renderer_failure
    window.terrain_view.camera = EditorCamera((320, 320, 0), 80, 0, 900)
    yield window
    window._retire_terrain_input()
    if window.terrain_view is not None:
        window.terrain_view.cleanup()


def test_gl_mainwindow_full_editing_contract(editing_window, flat_map, app):
    import numpy as np
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from tededit.camera_math import same_pose
    window = editing_window; view = window.terrain_view; hub = window.controllers
    for tool in ("Raise", "Paint texture", "Paint passability", "Water"):
        hub.session_controller.set("tool", tool)
        assert view.input.effective_tool == tool and view._tool == tool
        assert (view._brush is not None) == (tool != "Water")
    hub.session_controller.set("tool", "Raise")
    before = flat_map.heights.copy()
    QTest.mouseClick(view, Qt.LeftButton, pos=event_pixel(view, (320, 320, 0)))
    assert np.any(flat_map.heights != before) and len(flat_map.history.labels) == 1
    window.undo(); assert np.array_equal(flat_map.heights, before)
    QTest.mouseClick(view, Qt.LeftButton, Qt.ControlModifier, event_pixel(view, (320, 320, 0)))
    assert flat_map.heights[16, 16] < 0
    window.undo()
    hub.session_controller.set("tool", "Paint passability")
    hub.view.set("passability_visible", False)
    assert view.terrain_overlay_active
    hub.passability.set("code", 0x100)
    QTest.mouseClick(view, Qt.MiddleButton, pos=event_pixel(view, (320, 320, 0)))
    assert flat_map.passability[16, 16] == 0x100
    window.undo(); hub.session_controller.set("tool", "Water")
    assert not view.terrain_overlay_active and not hub.view.get("passability_visible")
    view.set_track_selection(2, 3); assert view._track_selection == (2, 3)
    view.set_features(None, None, None, .6, multiply=None, additive=None)
    retained = view.camera
    window.set_terrain_renderer("OpenGL"); app.processEvents()
    view = window.terrain_view
    assert view is not None and same_pose(view.camera, retained)
    assert view.input.effective_tool == "Water"


# Phase 4 makes Decals, Tracks and AI Zones live in the 3D view (test_viewport_features.py);
# Phase 5 makes Cinematics live (test_viewport_cinematics.py). Environment has no gestures.
@pytest.mark.parametrize("tool", ["Environment"])
def test_modern_deferred_tools_inert_on_real_events(editing_window, seated_map, app, tool):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from test_viewport_input import mouse_move, wheel
    window = editing_window; hub = window.controllers
    window.show_document(seated_map)
    flat_map = seated_map
    assert hub.session_controller.set("tool", tool)
    assert switch(window, app, "modern") == (True, "")
    for replacement in (False, True):
        if replacement:
            window.set_terrain_renderer("OpenGL"); app.processEvents()
        view = window.terrain_view
        assert view.input.effective_tool is None
        calls = []
        for signal in (view.stroke_started, view.objects_picked, view.feature_picked, view.cycle_placement):
            signal.connect(lambda *args: calls.append(args))
        before = (flat_map.preview_bytes, flat_map.heights.tobytes(), flat_map.layers.tobytes(),
                  flat_map.history.labels, set(flat_map.selection), tuple(window.view.pending_track_points))
        for mods in (Qt.NoModifier, Qt.ControlModifier, Qt.ShiftModifier):
            point = event_pixel(view, (320, 320, 0))
            QTest.mousePress(view, Qt.LeftButton, mods, point)
            view.input.move(mouse_move(point.x()+10, point.y(), Qt.LeftButton, mods))
            QTest.mouseRelease(view, Qt.LeftButton, mods, point)
        QTest.mouseClick(view, Qt.MiddleButton)
        view.input.wheel(wheel(120, Qt.ShiftModifier))
        assert not calls
        assert (flat_map.preview_bytes, flat_map.heights.tobytes(), flat_map.layers.tobytes(),
                flat_map.history.labels, set(flat_map.selection), tuple(window.view.pending_track_points)) == before
    window.interface_switcher.faults["layout"] = "rollback gate check"
    assert not switch(window, app, "legacy")[0]
    assert window.terrain_view.input.effective_tool is None
    window.interface_switcher.faults.clear()
    assert switch(window, app, "legacy") == (True, "")
    assert window.terrain_view.input.effective_tool == tool


def test_view_centre_uses_active_workspace(editing_window, seated_map, app):
    from PySide6.QtCore import QPointF
    window = editing_window
    window.show_document(seated_map)
    assert window.controllers.session_controller.set("tool", "AI Zones")
    assert switch(window, app, "modern") == (True, "")
    view = window.terrain_view
    assert view.input.effective_tool == "AI Zones"
    width, height = view.view_size()
    hit = view.pick_ground(QPointF(width / 2, height / 2))
    assert hit is not None
    assert window.view_centre_world() == pytest.approx(hit[:2])
    assert window.view_centre_ground() == pytest.approx(hit[:2])


def test_home_restores_saved_camera(editing_window, land_map, app):
    from dataclasses import replace
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from tededit.camera_math import same_pose
    from tededit.d3d.camera import map_camera
    window = editing_window
    window.show_document(land_map); app.processEvents()
    view = window.terrain_view
    saved = map_camera(land_map)
    assert same_pose(view.camera, saved)
    view.camera = replace(saved, target=(100, 200, 30), yaw_deg=63, pitch_deg=42, distance=777)
    view.setFocus(); app.processEvents(); QTest.keyClick(view, Qt.Key_Home)
    assert same_pose(view.camera, saved)


def test_restored_overhead_survives_reopen_and_another_map(editing_window, flat_map, app, tmp_path):
    from tededit.camera_math import overhead, same_pose
    from tededit.document import MapDocument
    window = editing_window
    path = tmp_path / "reopened.ted"
    flat_map.save_copy(path)
    window.settings.setValue("view/camera_mode", "Overhead")
    window.controllers.camera.attached()
    for doc in (MapDocument(path), MapDocument.new("space", extent="12000x8000")):
        window.show_document(doc); app.processEvents()
        assert window.terrain_view is not None, window.renderer_failure
        assert window.controllers.camera.get("mode") == "Overhead"
        assert same_pose(window.controllers.camera.current(), overhead(doc))
        assert same_pose(window.terrain_view.camera, overhead(doc))


def test_overhead_perspective_round_trip_after_reload(editing_window, land_map, app, tmp_path):
    from tededit.camera_math import overhead, same_pose
    from tededit.controllers.camera import CameraController
    from tededit.d3d.camera import EditorCamera
    from tededit.document import MapDocument
    window = editing_window
    camera = window.controllers.camera
    before = EditorCamera((120, 230, 34), 42, 63, 777, 61, 2, 45000, True)
    window.terrain_view.camera = before
    assert camera.overhead()
    assert same_pose(window.terrain_view.camera, overhead(window.document))
    assert camera.perspective()
    assert same_pose(window.terrain_view.camera, before)
    assert camera.overhead()
    path = tmp_path / "camera-reload.ted"
    land_map.save_copy(path)
    for doc in (MapDocument(path), MapDocument.new("space", extent="12000x8000")):
        # A fresh Perspective controller gives this document's saved/default pose.
        fresh = CameraController(window.controllers)
        fresh.configure(doc)
        expected = fresh.current()
        fresh.deleteLater()
        window.show_document(doc); app.processEvents()
        assert camera.get("mode") == "Overhead"
        assert same_pose(window.terrain_view.camera, overhead(doc))
        assert camera.perspective()
        assert same_pose(camera.current(), expected)
        assert same_pose(window.terrain_view.camera, expected)
        assert camera.overhead()
        assert same_pose(window.terrain_view.camera, overhead(doc))


@pytest.mark.parametrize("shell", ["legacy", "modern"])
@pytest.mark.parametrize("latched", [False, True])
def test_space_key_restores_exact_camera_state(editing_window, app, shell, latched):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from tededit.camera_math import game_pose, game_table, same_pose
    from tededit.d3d.camera import EditorCamera
    window = editing_window
    if shell == "modern":
        assert switch(window, app, shell) == (True, "")
    camera = window.controllers.camera
    view = window.terrain_view
    before = EditorCamera((120, 230, 34), 42, 63, 777, 61, 2, 45000, True)
    view.camera = before
    assert camera.perspective()
    if latched:
        assert window.controllers.registry.run("camera.game")
    key_down_pose = view.camera
    key_down_mode = camera.get("mode")
    view.setFocus(); app.processEvents()
    assert view.hasFocus()
    QTest.keyPress(view, Qt.Key_Space)
    assert same_pose(view.camera, game_pose(before, game_table(window.game_data, False)))
    QTest.keyRelease(view, Qt.Key_Space)
    assert camera.get("mode") == key_down_mode
    assert same_pose(camera.current(), key_down_pose)
    assert same_pose(view.camera, key_down_pose)
    camera.leaving()
    assert camera.get("mode") == "Perspective"
    assert same_pose(view.camera, before)


@pytest.mark.parametrize("shell", ["legacy", "modern"])
def test_global_shortcut_dispatches_once_with_3d_focus(editing_window, app, monkeypatch, shell):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from tededit.camera_math import overhead, same_pose
    window = editing_window
    if shell == "modern":
        assert switch(window, app, shell) == (True, "")
    view = window.terrain_view
    calls, router_keys = [], []
    original_run = window.controllers.registry.run
    original_key_press = view.input.key_press
    def run(command_id, **parameters):
        calls.append(command_id)
        return original_run(command_id, **parameters)
    def key_press(event):
        router_keys.append(event.key())
        return original_key_press(event)
    monkeypatch.setattr(window.controllers.registry, "run", run)
    monkeypatch.setattr(view.input, "key_press", key_press)
    view.setFocus(); app.processEvents()
    assert view.hasFocus()
    QTest.keyClick(view, Qt.Key_D, Qt.ControlModifier)
    assert calls == ["camera.overhead"]
    assert Qt.Key_D not in router_keys
    assert window.controllers.camera.get("mode") == "Overhead"
    assert same_pose(view.camera, overhead(window.document))


@pytest.mark.parametrize("shell", ["legacy", "modern"])
def test_digit_key_closes_active_stroke_exactly_once(editing_window, flat_map, app, monkeypatch, shell):
    import numpy as np
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    window = editing_window
    if shell == "modern":
        assert switch(window, app, shell) == (True, "")
    hub, view = window.controllers, window.terrain_view
    assert hub.session_controller.set("tool", "Raise")
    view.setFocus(); app.processEvents()
    assert view.hasFocus() and view.input.effective_tool == "Raise"
    calls, commits, finished = [], [], []
    original_run, original_end = hub.registry.run, flat_map.end_stroke
    def run(command_id, **parameters):
        calls.append(command_id)
        return original_run(command_id, **parameters)
    def end_stroke():
        commits.append(True)
        return original_end()
    monkeypatch.setattr(hub.registry, "run", run)
    monkeypatch.setattr(flat_map, "end_stroke", end_stroke)
    view.stroke_finished.connect(lambda: finished.append(True))
    before, labels = flat_map.heights.copy(), flat_map.history.labels
    point = event_pixel(view, (320, 320, 0))
    QTest.mousePress(view, Qt.LeftButton, pos=point)
    assert flat_map.history.stroke is not None and hub.strokes.active and view.input.active()
    assert np.any(flat_map.heights != before)
    QTest.keyClick(view, Qt.Key_2)
    assert calls == ["rail.2"]
    assert hub.tool() == "Paint texture" and view.input.effective_tool == "Paint texture"
    assert flat_map.history.stroke is None and not hub.strokes.active and not view.input.active()
    assert len(flat_map.history.labels) == len(labels) + 1
    assert flat_map.history.labels[:len(labels)] == labels
    assert commits == [True] and finished == [True]
    # Releasing the old pointer gesture must neither commit again nor paint texture.
    after_switch = flat_map.heights.copy(), flat_map.layers.copy(), flat_map.history.labels
    QTest.mouseRelease(view, Qt.LeftButton, pos=point)
    app.processEvents()
    assert commits == [True] and finished == [True]
    assert np.array_equal(flat_map.heights, after_switch[0])
    assert np.array_equal(flat_map.layers, after_switch[1])
    assert flat_map.history.labels == after_switch[2]
    window.undo()
    assert np.array_equal(flat_map.heights, before)


def test_game_camera_never_reaches_document_or_settings(editing_window, land_map, app, tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from tededit.camera_math import same_pose
    from tededit.document import MapDocument
    from tededit.fields import read_field
    window = editing_window
    window.show_document(land_map); app.processEvents()
    window.controllers.camera.perspective(); window.settings.sync()
    def camera_settings():
        return tuple((key, window.settings.value(key)) for key in sorted(window.settings.allKeys())
                     if key.startswith("view/camera"))
    def stored(doc):
        return tuple(repr(read_field(doc, "camera."+key).value) for key in ("target", "pitch", "yaw", "distance"))
    before = window.controllers.camera.current(); fields = stored(land_map); settings = camera_settings()
    view = window.terrain_view; view.setFocus(); app.processEvents()
    QTest.keyPress(view, Qt.Key_Space)
    assert window.controllers.camera.current().distance == 460
    assert window.save_map(path=tmp_path/"k21.ted")
    assert switch(window, app, "modern") == (True, "")
    QTest.keyRelease(window.terrain_view, Qt.Key_Space)
    assert same_pose(window.controllers.camera.current(), before)
    assert stored(MapDocument(tmp_path/"k21.ted")) == fields and camera_settings() == settings


def test_modern_raise_edits_after_switch_and_replacement(editing_window, flat_map, app):
    import numpy as np
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from tededit.d3d.camera import EditorCamera
    window = editing_window
    window.controllers.session_controller.set("tool", "Raise")
    assert switch(window, app, "modern") == (True, "")
    for replace_renderer in (False, True):
        if replace_renderer:
            window.set_terrain_renderer("OpenGL"); app.processEvents()
        view = window.terrain_view
        assert view.input.effective_tool == "Raise" and view._brush is not None
        view.camera = EditorCamera((320, 320, 0), 80, 0, 900)
        before = flat_map.heights.copy()
        QTest.mouseClick(view, Qt.LeftButton, pos=event_pixel(view, (320, 320, 0)))
        assert np.any(flat_map.heights != before) and len(flat_map.history.labels) == 1
        window.undo()
        assert np.array_equal(flat_map.heights, before)


def test_text_focus_refuses_hovered_viewport_wheel(editing_window, app):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QLineEdit
    from test_viewport_input import wheel
    window = editing_window
    field = QLineEdit(window); field.show(); field.setFocus(); app.processEvents()
    view = window.terrain_view
    assert field.hasFocus() and not view.hasFocus()
    before = view.camera
    app.sendEvent(view, wheel(120))
    assert view.camera.distance == before.distance
    field.deleteLater()


def test_camera_commands_before_first_3d_survive_attach(make_window, flat_map, app, monkeypatch):
    from tededit.ui import main_window, d3d_view
    from tededit.camera_math import same_pose
    from test_d3d_view_lifecycle import FakeRenderer
    monkeypatch.setattr(d3d_view, "Renderer", FakeRenderer)
    monkeypatch.setattr(main_window, "create_terrain_view", TerrainPickingD3DView)
    window = make_window(); window.show_document(flat_map)
    assert window.terrain_view is None
    assert window.controllers.camera.centre_on(200, 300)
    before = window.controllers.camera.current()
    window.view_host.show_workspace("3d"); app.processEvents()
    assert same_pose(window.terrain_view.camera, before)


def test_latched_game_restores_before_document_replacement(editing_window, land_map, app):
    from tededit.camera_math import same_pose
    from tededit.d3d.camera import map_camera
    window = editing_window
    assert window.controllers.camera.game()
    window.show_document(land_map); app.processEvents()
    saved = map_camera(land_map)
    assert same_pose(window.terrain_view.camera, saved)
    window.controllers.camera.perspective()
    assert same_pose(window.controllers.camera.current(), saved)
    assert same_pose(window.terrain_view.camera, saved)


def test_actual_mmb_smoothing_and_cursors(
    editing_window: MainWindow, bumpy_map: MapDocument, app: QApplication,
) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from tededit.d3d.camera import EditorCamera
    from tededit.ui.classic.cursors import rasterise_legacy_cursors

    window = editing_window
    window.show_document(bumpy_map); app.processEvents()
    hub = window.controllers; view = window.terrain_view
    view.camera = EditorCamera((320, 320, 200), 80, 0, 900)
    hub.session_controller.set("tool", "Raise")
    assert view.cursor().pixmap().cacheKey() == rasterise_legacy_cursors(view.devicePixelRatioF())["raise"].pixmap().cacheKey()
    point = event_pixel(view, (320, 320, 200))
    before = roughness(bumpy_map)
    QTest.mouseClick(view, Qt.MiddleButton, pos=point)
    assert roughness(bumpy_map) < before and len(bumpy_map.history.labels) == 1
    hub.session_controller.set("tool", "Select")
    assert view.cursor().shape() == Qt.ArrowCursor
    QTest.mousePress(view, Qt.RightButton, pos=point)
    assert view.cursor().shape() == Qt.SizeAllCursor
    QTest.mouseRelease(view, Qt.RightButton, pos=point)
    assert view.cursor().shape() == Qt.ArrowCursor

    assert switch(window, app, "modern") == (True, "")
    hub.session_controller.set("tool", "Raise")
    assert view.cursor().shape() == Qt.CrossCursor


def test_real_pixel_texture_sample_returns_to_draw(editing_window, two_layer_map, app):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from tededit.d3d.camera import EditorCamera
    window = editing_window; window.show_document(two_layer_map); app.processEvents()
    hub = window.controllers; view = window.terrain_view
    view.camera = EditorCamera((100, 100, 0), 80, 0, 300)
    assert hub.session_controller.set("tool", "Paint texture")
    hub.texture.set("slot", 0); hub.texture.set("mode", "Sample")
    pixel = event_pixel(view, (100, 100, 0))
    from PySide6.QtCore import QPointF
    assert view.pick_terrain(QPointF(pixel)) == pytest.approx((5, 5), abs=.1)
    assert view.input.effective_tool == "Paint texture" and hub.texture.get("mode") == "Sample"
    before = (two_layer_map.preview_bytes, two_layer_map.layers.tobytes(), two_layer_map.history.labels)
    QTest.mouseClick(view, Qt.LeftButton, pos=pixel)
    assert hub.texture.get("slot") == 2 and hub.texture.get("mode") == "Draw"
    assert (two_layer_map.preview_bytes, two_layer_map.layers.tobytes(), two_layer_map.history.labels) == before


def test_real_placement_wheel_changes_type_after_replacement(editing_window, seated_map, app, monkeypatch):
    from PySide6.QtCore import Qt
    from tededit.templates import TemplateChoice
    from test_viewport_input import wheel
    from tededit.camera_math import same_pose
    window = editing_window; window.show_document(seated_map); app.processEvents()
    hub = window.controllers
    values = tuple(TemplateChoice(name, "index", i) for i, name in enumerate(("A", "B", "C")))
    monkeypatch.setattr(window.template_provider, "choices", lambda: values)
    monkeypatch.setattr(window.template_provider, "enabled", lambda value: value.name != "B")
    hub.objects.set("placement_type", values[0])
    assert hub.session_controller.set("tool", "Place")
    before = seated_map.preview_bytes, seated_map.history.labels
    for replacement in (False, True):
        if replacement:
            window.set_terrain_renderer("OpenGL"); app.processEvents()
        view = window.terrain_view; view.setFocus(); app.processEvents()
        pose = view.camera
        hub.objects.set("placement_type", values[0])
        app.sendEvent(view, wheel(120, Qt.ShiftModifier))
        assert hub.objects.get("placement_type") == values[2]
        app.sendEvent(view, wheel(-120, Qt.ShiftModifier))
        assert hub.objects.get("placement_type") == values[0]
        assert same_pose(view.camera, pose)
    assert (seated_map.preview_bytes, seated_map.history.labels) == before


def test_real_pixel_texture_fill_is_one_command(editing_window, two_layer_map, app):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from tededit.d3d.camera import EditorCamera
    window = editing_window; window.show_document(two_layer_map); app.processEvents()
    hub = window.controllers; view = window.terrain_view
    view.camera = EditorCamera((100, 100, 0), 80, 0, 300)
    assert hub.session_controller.set("tool", "Paint texture")
    hub.texture.set("slot", 3); hub.texture.set("mode", "Fill")
    before = two_layer_map.layers.tobytes()
    QTest.mouseClick(view, Qt.LeftButton, pos=event_pixel(view, (100, 100, 0)))
    assert two_layer_map.layers[5, 5] == 3 and len(two_layer_map.history.labels) == 1
    assert two_layer_map.layers[0, 0] == 0
    window.undo(); assert two_layer_map.layers.tobytes() == before


class RecordingView:
    """Records every call the window makes on the terrain view."""

    terrain_overlay_active = False

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *args, **kwargs: self.calls.append((name, args))

    def last(self, name):
        return [c[1] for c in self.calls if c[0] == name][-1]


def test_window_pushes_tool_brush_and_selection_and_takes_picks(window, app, object_map):
    show_objects(window, app, object_map)
    view = RecordingView()
    window.terrain_view = view
    window.tools_dock.set_tool("Raise")
    assert view.last("set_tool") == ("Raise",)
    assert view.last("set_brush")[0] is not None
    window.tools_dock.set_tool("Select")
    assert view.last("set_tool") == ("Select",) and view.last("set_brush") == (None,)
    # A click in the 3D view selects; Ctrl or Shift toggles into the selection.
    window._terrain_objects_picked([11], False)
    assert window._selection_order == [11] and view.last("set_selection") == ([11],)
    window._terrain_objects_picked([12], True)
    assert window._selection_order == [11, 12]
    window._terrain_objects_picked([11], True)
    assert window._selection_order == [12] and view.last("set_selection") == ([12],)
    window._terrain_objects_picked([], False)
    assert window._selection_order == []
    # Track picks reach the Features dock and the view's Tracks display.
    window._feature_dock_selected("tracks", 0, 1)
    assert view.last("set_track_selection") == (0, 1)
    window.terrain_view = None


def test_obstacle_footprints_resolve_off_the_gui_thread(window, app, object_map, monkeypatch, tmp_path):
    from types import SimpleNamespace
    from tededit import placement_tools
    doc = show_objects(window, app, object_map)
    view = RecordingView()
    view.terrain_overlay_active = True
    window.terrain_view = view
    window.game_data = SimpleNamespace(root=tmp_path)
    window.template_provider.xml = SimpleNamespace(definitions={})
    resolved = []

    def footprint(data, catalogue, names, type_crc):
        resolved.append(type_crc)
        return (40., 40., 0., 0.)
    monkeypatch.setattr(placement_tools, "obstacle_footprint", footprint)
    # The runtime occupancy resolves in the same task (pass52).
    monkeypatch.setattr(placement_tools, "occupancy",
                        lambda data, catalogue, names, type_crc: ((40., 40., 0., 0.), None))
    monkeypatch.setattr("tededit.gamedata.GameData", lambda root, **kw: SimpleNamespace(root=root))
    tasks = []
    monkeypatch.setattr(window, "_start_task", lambda key, operation: tasks.append((key, operation)))
    window._push_obstacles()
    # Nothing resolves on the GUI thread: no obstacles yet, one task queued.
    assert resolved == [] and view.last("set_obstacles") == (set(), {}) and len(tasks) == 1
    key, operation = tasks[0]
    window._task_finished(key, operation())
    assert sorted(resolved) == sorted({obj.type_crc for obj in doc.objects})
    assert len(view.last("set_obstacles")[0]) > 0
    # Cached now: a second push starts no task.
    window._push_obstacles()
    assert len(tasks) == 1
    window.terrain_view = None


def test_a_failed_footprint_task_is_not_requeued(window, app, object_map, monkeypatch, tmp_path):
    from types import SimpleNamespace
    show_objects(window, app, object_map)
    view = RecordingView()
    view.terrain_overlay_active = True
    window.terrain_view = view
    window.game_data = SimpleNamespace(root=tmp_path)
    window.template_provider.xml = SimpleNamespace(definitions={})
    tasks = []
    monkeypatch.setattr(window, "_start_task", lambda key, operation: tasks.append(key))
    window._push_obstacles()
    window._task_finished(tasks[0], RuntimeError("archive unreadable"))
    window._push_obstacles()
    assert len(tasks) == 1 and "unavailable" in window.statusBar().currentMessage()
    window.terrain_view = None
