"""Grids and the compass in both shells (Phase 8 X8, M8 Decision 5): View >
Grid and Compass, the Custom grid dialog's number box, the 2D grid's level of
detail, the 3D mesh rebuilt at idle and never in a stroke, land maps only."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QLocale, QRectF, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog

from tededit import grid_lines, terrain_surface
from tededit.ui import view_dialogs
from editing_helpers import app, fake_3d, make_window, flat_map, object_map  # noqa: F401
from test_ui_interface_switch import switch
from test_ui_shaping import shape_window, shell, use, pixel  # noqa: F401
from test_ui_transfer_input import finish, replace_text


@pytest.fixture
def window(make_window, app, shell, flat_map):
    window = make_window()
    window.show_document(flat_map)
    window.view_host.show_workspace("2d")
    app.processEvents()
    if shell == "modern":
        assert switch(window, app, "modern") == (True, "")
    window.view.fit()
    app.processEvents()
    return window


def grid_actions(window):
    return {action.text(): action for action in window.grid_menu.actions() if action.isCheckable()}


def test_grid_menu_and_settings_reach_both_shells(window, app):
    hub = window.controllers
    actions = grid_actions(window)
    assert set(actions) == {"Off", "Cell", "Patch", "Custom"}
    assert actions["Off"].isChecked()
    for mode in ("Cell", "Patch", "Custom", "Off"):
        actions[mode].trigger()
        assert hub.view.get("grid") == mode
        assert actions[mode].isChecked()
    assert window.compass_action.isChecked() and hub.view.get("compass") is True
    window.compass_action.trigger()
    assert hub.view.get("compass") is False
    reachable = window.shell.reachable()
    assert {"view.grid", "view.compass", "view.grid_custom"} <= reachable


def run_custom(window, monkeypatch, act, how):
    seen = []

    def exec_(dialog):
        dialog.show()
        try:
            box = act(dialog)
            seen.append(finish(dialog, box, how))
            return dialog.result()
        finally:
            dialog.close()
    monkeypatch.setattr(view_dialogs.GridUnitsDialog, "exec", exec_)
    window.command_actions["view.grid_custom"].trigger()
    assert len(seen) == 1
    return seen[0]


@pytest.mark.parametrize("text", ["-5", "0.5", "1e", "", "100001"])
@pytest.mark.parametrize("how", ["ok", "focus", "enter"])
@pytest.mark.parametrize("paste", [False, True])
def test_custom_grid_dialog_refuses_text_that_is_not_a_value(window, monkeypatch, text, how, paste):
    hub = window.controllers
    before = hub.view.get("grid"), hub.view.get("grid_units")

    def act(dialog):
        edit = dialog.units_box.lineEdit()
        QTest.keyClick(edit, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
        QTest.keyClick(edit, Qt.Key.Key_Delete)          # typing "" over a selection keeps it
        replace_text(dialog.units_box, text, paste=paste)
        assert edit.text() == text
        return dialog.units_box
    assert run_custom(window, monkeypatch, act, how) is False
    assert (hub.view.get("grid"), hub.view.get("grid_units")) == before


@pytest.mark.parametrize("language", [QLocale.Language.English, QLocale.Language.German])
def test_custom_grid_dialog_accepts_a_value(window, monkeypatch, language):
    hub = window.controllers
    old = QLocale()
    QLocale.setDefault(QLocale(language))
    try:
        def act(dialog):
            replace_text(dialog.units_box, "75.5")
            return dialog.units_box
        assert run_custom(window, monkeypatch, act, "ok") is True
    finally:
        QLocale.setDefault(old)
    assert hub.view.get("grid_units") == 75.5 and hub.view.get("grid") == "Custom"
    assert grid_actions(window)["Custom"].isChecked()


class Recorder(QPainter):
    def __init__(self, device, lines):
        super().__init__(device)
        self.lines = lines

    def drawLine(self, *args):
        self.lines.append(args)
        return super().drawLine(*args)


def test_2d_grid_draws_only_exposed_lines(window, app):
    hub, view = window.controllers, window.view
    hub.view.set("grid", "Cell")
    app.processEvents()
    pixels_per_world = view.transform().m11() / 20
    step = grid_lines.screen_step(20.0, pixels_per_world)
    assert view.grid_step() == 20.0
    exposed = QRectF(4.0, -12.0, 10.0, 6.0)          # scene: x 80..280, y 120..240 in world units
    lines = []
    image = QImage(32, 32, QImage.Format_ARGB32)
    painter = Recorder(image, lines)
    view.drawForeground(painter, exposed)
    painter.end()
    assert lines
    xs, ys = set(), set()
    for line in lines:
        a, b = (line[0], line[1]) if len(line) == 2 else (None, None)
        assert a is not None
        if a.x() == b.x():
            xs.add(round(a.x() * 20, 3))
            assert a.x() * 20 >= 80 - 1e-6 and a.x() * 20 <= 280 + 1e-6
        else:
            ys.add(round(-a.y() * 20, 3))
            assert -a.y() * 20 >= 120 - 1e-6 and -a.y() * 20 <= 240 + 1e-6
    for values in (xs, ys):
        ordered = sorted(values)
        assert all(abs((b - a) - step) < 1e-6 for a, b in zip(ordered, ordered[1:])), ordered


def test_grid_is_land_only(make_window, app):
    window = make_window()
    doc = object_map("space")
    window.show_document(doc)
    app.processEvents()
    window.controllers.view.set("grid", "Cell")
    app.processEvents()
    assert window.view.grid_step() is None


def test_3d_grid_rebuilt_at_idle_not_in_a_stroke(shape_window, flat_map, app, monkeypatch):
    window = shape_window
    calls, pushed = [], []
    original = grid_lines.segments
    monkeypatch.setattr(grid_lines, "segments", lambda *a, **k: calls.append(1) or original(*a, **k))
    view = window.terrain_view
    monkeypatch.setattr(view, "set_grid_lines", lambda segments: pushed.append(segments), raising=False)
    window.controllers.view.set("grid", "Cell")
    app.processEvents()
    assert len(calls) == 1 and pushed and pushed[-1] is not None and len(pushed[-1])
    calls.clear(); pushed.clear()
    use(window, "Raise")
    window.controllers.height.set("strength", 5.0)
    view.setFocus()
    QTest.mousePress(view, Qt.LeftButton, Qt.NoModifier, pixel(window, 320.0, 320.0))
    for x in (330.0, 340.0, 350.0):
        QTest.mouseMove(view, pixel(window, x, 320.0))
        assert calls == []
    QTest.mouseRelease(view, Qt.LeftButton, Qt.NoModifier, pixel(window, 350.0, 320.0))
    assert calls == []                                   # not inside the release either
    app.processEvents()
    assert len(calls) == 1 and len(pushed) == 1
    expected, _ = original(flat_map.heights.astype(np.float64) * flat_map.height_scale, 20.0)
    np.testing.assert_allclose(pushed[0], expected, atol=1e-3)
    window.controllers.view.set("grid", "Off")
    app.processEvents()
    assert pushed[-1] is None


@pytest.mark.parametrize("renderer", ["D3D", "GL"])
def test_3d_grid_lies_on_the_views_own_triangles(shape_window, flat_map, app, monkeypatch, renderer):
    """the grid is built on the 3D view's terrain surface,
    its diagonal included (a custom spacing crosses the cells' middles)."""
    window, surface = shape_window, getattr(terrain_surface, renderer)
    view = window.terrain_view
    monkeypatch.setattr(view, "TERRAIN_SURFACE", surface, raising=False)
    pushed, used = [], []
    original = grid_lines.segments
    monkeypatch.setattr(grid_lines, "segments", lambda *a, **k: used.append(k.get("surface")) or original(*a, **k))
    monkeypatch.setattr(view, "set_grid_lines", lambda segments: pushed.append(segments), raising=False)
    window.controllers.view.set("grid_units", 10)
    window.controllers.view.set("grid", "Custom")
    app.processEvents()
    world = flat_map.heights.astype(np.float64) * flat_map.height_scale
    assert used and used[-1] is surface and pushed[-1] is not None
    expected, _ = original(world, 10.0, surface=surface)
    np.testing.assert_allclose(pushed[-1], expected, atol=1e-3)


def test_3d_grid_rebuild_waits_out_a_stroke_opened_before_idle(shape_window, app, monkeypatch):
    """A rebuild scheduled before a stroke opens waits for its release."""
    window = shape_window
    calls = []
    original = grid_lines.segments
    monkeypatch.setattr(grid_lines, "segments", lambda *a, **k: calls.append(1) or original(*a, **k))
    view = window.terrain_view
    monkeypatch.setattr(view, "set_grid_lines", lambda segments: None, raising=False)
    use(window, "Raise")
    window.controllers.height.set("strength", 5.0)
    window.controllers.view.set("grid", "Cell")          # scheduled, not yet run
    view.setFocus()
    QTest.mousePress(view, Qt.LeftButton, Qt.NoModifier, pixel(window, 320.0, 320.0))
    assert window.document.history.stroke is not None
    app.processEvents()
    assert calls == []
    QTest.mouseRelease(view, Qt.LeftButton, Qt.NoModifier, pixel(window, 320.0, 320.0))
    app.processEvents()
    assert len(calls) == 1


def test_3d_grid_rebuild_resumes_after_a_stroke_that_changed_nothing(shape_window, app, monkeypatch):
    """a no-op stroke sends no closing change; its close
    still resumes the rebuild it deferred."""
    window = shape_window
    calls = []
    original = grid_lines.segments
    monkeypatch.setattr(grid_lines, "segments", lambda *a, **k: calls.append(1) or original(*a, **k))
    monkeypatch.setattr(window.terrain_view, "set_grid_lines", lambda segments: None, raising=False)
    window.controllers.view.set("grid", "Cell")          # scheduled, not yet run
    doc = window.document
    doc.begin_stroke("Raise")
    app.processEvents()
    assert calls == [] and window._grid_dirty
    assert doc.end_stroke() is False
    app.processEvents()
    assert len(calls) == 1 and not window._grid_dirty


def test_compass_drawn_by_both_views(shape_window, app, monkeypatch):
    from test_d3d_overlays import CAMERA, overlay_scene
    from tededit.d3d import overlay_scene as scene_module
    from tededit.d3d.renderer import TOPOLOGY_LINES
    from tededit.ui.terrain3d import Terrain3DView
    window, hub = shape_window, shape_window.controllers
    seen = []
    monkeypatch.setattr(window.terrain_view, "set_compass", lambda visible: seen.append(visible), raising=False)
    hub.view.set("compass", False)
    hub.view.set("compass", True)
    assert seen[-2:] == [False, True]
    scene, renderer, _ = overlay_scene(monkeypatch)
    scene.set_compass(True)
    scene.sync(CAMERA, 640, 480)
    draw, = scene.compass_draws
    assert draw[8] == TOPOLOGY_LINES and draw[6] == scene_module.PRESET_SHAPE_XRAY_AFTER
    lines, _, _ = renderer.prim_meshes[draw[1]]
    assert {0xFFFF4040, 0xFF40FF40} <= set(lines["colour"].tolist())
    scene.set_compass(False)
    scene.sync(CAMERA, 640, 480)
    assert scene.compass_draws == []
    scene.set_grid_lines(np.zeros((4, 2, 3), np.float32))
    scene.sync(CAMERA, 640, 480)
    assert len(scene.grid_draws) == 1
    scene.set_grid_lines(None)
    scene.sync(CAMERA, 640, 480)
    assert scene.grid_draws == []
    gl = Terrain3DView()
    try:
        gl.set_compass(False)
        assert gl.compass_visible() is False
        gl.set_grid_lines(np.zeros((2, 2, 3), np.float32))
        assert gl.grid_line_count() == 2
    finally:
        gl.deleteLater()


STILL_FRAMES = 12
DEVICE_CALLS = ("set_mesh", "set_prim_mesh", "load_texture", "release_mesh", "release_texture")


def _count_device_calls(renderer, monkeypatch):
    calls = {name: 0 for name in DEVICE_CALLS}
    for name in DEVICE_CALLS:
        original = getattr(renderer, name)

        def counted(*args, _name=name, _original=original, **kwargs):
            calls[_name] += 1
            return _original(*args, **kwargs)
        monkeypatch.setattr(renderer, name, counted)
    return calls


def test_d3d_still_frames_build_and_upload_no_m8_overlay(monkeypatch):
    """The M8 frame cost (fix/m8-3d-frame-cost): with the compass on (the
    default), a grid and a reference image shown, frames of a still camera
    build nothing and upload nothing; the compass is rebuilt only when the
    camera or the view size changes, once each."""
    from dataclasses import replace as dc_replace
    from test_d3d_overlays import CAMERA, overlay_scene
    from test_ui_reference import PLACED
    from tededit import compass, reference_image
    scene, renderer, _ = overlay_scene(monkeypatch)
    scene.set_compass(True)
    scene.set_grid_lines(np.zeros((4, 2, 3), np.float32))
    vertices, quads = reference_image.drape(np.zeros((40, 40)), PLACED)
    scene.set_reference((np.full((32, 64, 4), 255, np.uint8), vertices, quads, 0.5))
    scene.sync(CAMERA, 640, 480)
    assert scene.compass_draws and scene.grid_draws and scene.reference_draws
    built = []
    original = compass.segments
    monkeypatch.setattr(compass, "segments", lambda *a, **k: built.append(1) or original(*a, **k))
    calls = _count_device_calls(renderer, monkeypatch)
    for _ in range(STILL_FRAMES):
        scene.sync(CAMERA, 640, 480)
    assert built == [] and not any(calls.values()), (built, calls)
    assert scene.compass_draws and scene.grid_draws and scene.reference_draws
    scene.sync(dc_replace(CAMERA, yaw_deg=CAMERA.yaw_deg + 10), 640, 480)
    scene.sync(dc_replace(CAMERA, yaw_deg=CAMERA.yaw_deg + 10), 640, 480)
    assert len(built) == 1 and calls["set_prim_mesh"] == 1 and calls["release_mesh"] == 1, (built, calls)
    scene.sync(dc_replace(CAMERA, yaw_deg=CAMERA.yaw_deg + 10), 800, 480)
    assert len(built) == 2 and calls["set_prim_mesh"] == 2 and calls["release_mesh"] == 2, (built, calls)
    scene.set_compass(False)
    scene.sync(CAMERA, 640, 480)
    assert scene.compass_draws == [] and len(built) == 2 and calls["release_mesh"] == 3
    scene.set_compass(True)
    scene.sync(CAMERA, 640, 480)
    assert scene.compass_draws and len(built) == 3


def test_gl_still_frames_upload_no_compass(monkeypatch, app):
    """The GL view's compass: computed and uploaded on the first frame and
    again only when the camera moves; every frame still draws it."""
    from dataclasses import replace as dc_replace
    from test_d3d_overlays import CAMERA
    from tededit import compass
    from tededit.ui import terrain3d
    from tededit.ui.terrain3d import Terrain3DView
    counts = {"glBufferData": 0, "glDrawArrays": 0}

    class RecordingGL:
        def __getattr__(self, name):
            if not name.startswith("gl"):
                return 0

            def call(*args, **kwargs):
                if name in counts:
                    counts[name] += 1
                return 1
            return call
    monkeypatch.setattr(terrain3d, "GL", RecordingGL())
    built = []
    original = compass.segments
    monkeypatch.setattr(compass, "segments", lambda *a, **k: built.append(1) or original(*a, **k))
    view = Terrain3DView()
    try:
        view.resize(640, 480)
        view._camera = CAMERA
        view._marker_program = 1
        view._compass_visible = True
        for _ in range(STILL_FRAMES):
            view._draw_compass()
        assert built == [1] and counts == {"glBufferData": 1, "glDrawArrays": STILL_FRAMES}, (built, counts)
        view._camera = dc_replace(CAMERA, yaw_deg=CAMERA.yaw_deg + 10)
        view._draw_compass()
        view._draw_compass()
        assert built == [1, 1] and counts["glBufferData"] == 2, (built, counts)
        view._compass_vao = view._compass_vbo = 0      # the context's buffers deleted
        view._draw_compass()
        assert built == [1, 1, 1] and counts["glBufferData"] == 3, (built, counts)
    finally:
        view._marker_program = view._compass_vao = view._compass_vbo = 0
        view.deleteLater()
