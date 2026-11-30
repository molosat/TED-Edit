"""Router tests connect the edit signals exactly once to real controllers."""
from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import QObject, QPointF, Qt, Signal, QEventLoop, QTimer
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtTest import QTest

from editing_helpers import app, hub, flat_map, bumpy_map, roughness, fake_3d, make_window  # noqa: F401
from tededit.d3d.camera import EditorCamera
from tededit.overlay_style import OverlayStyleName
from tededit.ui.viewport_input import ViewportInput


class FakeSurface(QObject):
    stroke_started = Signal(float, float, str)
    stroke_moved = Signal(float, float)
    stroke_finished = Signal()
    cursor_moved = Signal(float, float)
    cycle_placement = Signal(int)
    orbit_changed = Signal(object)
    camera_changed = Signal(object)

    def __init__(self):
        super().__init__()
        self.camera = EditorCamera((0, 0, 0), 40, 0, 900)
        self.pick = (10., 10.)
        self.hover = None
        self.picks = []

    effective_camera = property(lambda self: self.camera)

    @property
    def overlay_style(self) -> OverlayStyleName:
        return "legacy"

    def view_size(self): return (800, 600)
    def pick_terrain(self, pos): return self.pick
    def pick_object(self, pos, additive): self.picks.append(additive)
    def pick_track(self, pos): return False
    def set_hover(self, point): self.hover = point
    def request_frame(self): pass


def mouse(button, mods=Qt.NoModifier, x=0, y=0, kind=QMouseEvent.Type.MouseButtonPress):
    return QMouseEvent(kind, QPointF(x, y), QPointF(x, y), button,
        Qt.NoButton if kind == QMouseEvent.Type.MouseButtonRelease else button, mods)


def mouse_move(x, y, buttons=Qt.LeftButton, mods=Qt.NoModifier):
    return QMouseEvent(QMouseEvent.Type.MouseMove, QPointF(x, y), QPointF(x, y), Qt.NoButton, buttons, mods)


def wheel(delta, mods=Qt.NoModifier):
    from PySide6.QtCore import QPoint
    return QWheelEvent(QPointF(0, 0), QPointF(0, 0), QPoint(), QPoint(0, delta),
                       Qt.NoButton, mods, Qt.NoScrollPhase, False)


def event_delay(milliseconds):
    loop, timer = QEventLoop(), QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(loop.quit)
    timer.start(milliseconds)
    loop.exec()
    timer.stop()


def drag(router, button, x, y, mods=Qt.NoModifier):
    router.press(mouse(button, mods))
    router.move(mouse_move(x, y, button, mods))
    router.release(mouse(button, mods, x, y, QMouseEvent.Type.MouseButtonRelease))


@pytest.fixture
def surface():
    return FakeSurface()


@pytest.fixture
def router(surface, hub):
    result = ViewportInput(surface, hub)
    surface.stroke_started.connect(lambda x, y, mode: hub.strokes.begin(x, y, mode=mode))
    surface.stroke_moved.connect(hub.strokes.move)
    surface.stroke_finished.connect(hub.end_stroke)
    yield result
    result.focus_out()


def select(router, hub, tool):
    hub.session_controller.set("tool", tool)
    router.set_effective_tool(tool)


def test_lmb_strokes_and_ctrl_inverts(router, hub, surface, flat_map):
    started = []; surface.stroke_started.connect(lambda *args: started.append(args))
    select(router, hub, "Raise")
    router.press(mouse(Qt.LeftButton, Qt.ControlModifier)); router.release(mouse(Qt.LeftButton))
    assert started == [(10., 10., "invert")]
    assert flat_map.heights[10, 10] < 0 and len(flat_map.history.labels) == 1


def test_lmb_never_orbits(router, hub, surface):
    select(router, hub, "Select"); before = replace(surface.camera)
    drag(router, Qt.LeftButton, 50, 0)
    assert surface.camera.yaw_deg == before.yaw_deg
    assert np.array_equal(surface.camera.target, before.target)
    assert surface.picks == []


def test_rmb_pans_ctrl_rmb_orbits_and_ctrl_switches_mid_drag(router, surface):
    before = replace(surface.camera); drag(router, Qt.RightButton, 100, 0)
    assert not np.array_equal(surface.camera.target, before.target)
    assert surface.camera.yaw_deg == before.yaw_deg
    before = replace(surface.camera); drag(router, Qt.RightButton, 100, 0, Qt.ControlModifier)
    assert np.array_equal(surface.camera.target, before.target)
    assert surface.camera.yaw_deg == pytest.approx(before.yaw_deg+13.2)
    before = replace(surface.camera)
    router.press(mouse(Qt.RightButton))
    router.move(mouse_move(50, 0, Qt.RightButton))
    router.move(mouse_move(100, 0, Qt.RightButton, Qt.ControlModifier))
    router.release(mouse(Qt.RightButton))
    assert not np.array_equal(surface.camera.target, before.target)
    assert surface.camera.yaw_deg == pytest.approx(before.yaw_deg+6.6)


def test_mmb_smooths_in_height_and_orbits_in_select(router, hub, surface, bumpy_map):
    surface.pick = (16., 16.); started = []
    surface.stroke_started.connect(lambda *args: started.append(args))
    select(router, hub, "Raise"); drag(router, Qt.MiddleButton, 0, 0)
    assert started[-1][2] == "smooth"
    select(router, hub, "Select"); before = surface.camera.yaw_deg
    drag(router, Qt.MiddleButton, 40, 0)
    assert surface.camera.yaw_deg != before and len(started) == 1


def test_shift_wheel_cycles_placement_only_in_place(router, hub, surface):
    from editing_helpers import object_map, fake_provider
    hub.session.set_document("map", object_map())
    hub.objects.provider = fake_provider(hub.session.map_document)
    hub.objects.set("placement_type", hub.objects.provider.choices()[0])
    cycled = []; surface.cycle_placement.connect(cycled.append)
    select(router, hub, "Place"); before = surface.camera.distance
    router.wheel(wheel(120, Qt.ShiftModifier))
    assert cycled == [1] and surface.camera.distance == before
    select(router, hub, "Raise"); router.wheel(wheel(120, Qt.ShiftModifier))
    assert cycled == [1] and surface.camera.distance == before-50


def test_focus_loss_ends_stroke_as_one_entry(router, hub, surface, bumpy_map):
    surface.pick = (16., 16.); select(router, hub, "Raise")
    router.press(mouse(Qt.MiddleButton)); router.focus_out()
    assert len(bumpy_map.history.labels) == 1
    assert not router.active() and not router.held_keys() and not hub.strokes.active


def test_tool_switch_mid_stroke_closes_it(router, hub, flat_map):
    select(router, hub, "Raise"); router.press(mouse(Qt.LeftButton))
    hub.session_controller.set("tool", "Paint texture")
    router.set_effective_tool("Paint texture"); router.move(mouse_move(20, 20))
    assert len(flat_map.history.labels) == 1 and not hub.strokes.active


def test_stationary_smooth_hold_repeats_and_stops(router, hub, surface, bumpy_map, monkeypatch):
    surface.pick = (16., 16.); select(router, hub, "Raise")
    calls = []; original = hub.strokes.hold
    monkeypatch.setattr(hub.strokes, "hold", lambda dt: (calls.append(dt), original(dt)))
    router.press(mouse(Qt.MiddleButton)); first = roughness(bumpy_map)
    event_delay(350)
    router.release(mouse(Qt.MiddleButton))
    assert len(calls) == 3 and roughness(bumpy_map) < first
    assert len(bumpy_map.history.labels) == 1
    router.focus_out(); event_delay(120)
    assert len(calls) == 3 and not router.hold_timer.isActive()


def test_effective_tool_gate_refuses_stale_session_tool(router, hub, surface, flat_map):
    select(router, hub, "Raise"); router.set_effective_tool(None)
    before = flat_map.preview_bytes
    drag(router, Qt.LeftButton, 50, 0)
    assert not flat_map.history.labels and flat_map.preview_bytes == before


def test_hover_picking_skips_inactive_tools_and_navigation(router, hub, surface, monkeypatch):
    picks = []
    monkeypatch.setattr(surface, "pick_terrain", lambda pos: picks.append(pos) or surface.pick)
    for i in range(50):
        router.move(mouse_move(i, 0, Qt.NoButton))
    assert not picks and surface.hover is None
    select(router, hub, "Raise")
    router.move(mouse_move(0, 0, Qt.NoButton))
    assert len(picks) == 1 and surface.hover == surface.pick
    for button, mods in ((Qt.RightButton, Qt.NoModifier), (Qt.RightButton, Qt.ControlModifier)):
        router.press(mouse(button, mods))
        for i in range(50):
            router.move(mouse_move(i, 0, button, mods))
        router.release(mouse(button, mods, 49, 0, QMouseEvent.Type.MouseButtonRelease))
    assert len(picks) == 1 and surface.hover is None
    router._keys.add(Qt.Key_Left)
    router.move(mouse_move(20, 0, Qt.NoButton))
    assert len(picks) == 1
    router.focus_out()
    router.move(mouse_move(20, 0, Qt.NoButton))
    assert len(picks) == 2 and surface.hover == surface.pick


def _hold_arrow(view, app, key, mods, seconds):
    """Press ``key`` on the focused view, keep it held until the router's arrow
    timer has applied at least ``seconds`` of hold, release, and return the
    seconds the router applied (the ticks between the press and the last tick)."""
    from test_ui_session import run_until
    router = view.input
    QTest.keyPress(view, key, mods)
    assert key in router.held_keys() and router.arrow_timer.isActive()
    pressed = router._arrow_time
    run_until(app, lambda: router._arrow_time - pressed >= seconds, timeout=5000)
    applied = router._arrow_time - pressed
    QTest.keyRelease(view, key, mods)
    app.processEvents()
    assert not router.held_keys() and not router.arrow_timer.isActive()
    return applied


@pytest.mark.parametrize("shell_name", ("legacy", "modern"))
def test_arrow_hold_pans_and_ctrl_orbits_in_both_shells(make_window, monkeypatch, flat_map, app, shell_name):
    """E5 (the recorded test results): with viewport focus in the Legacy 3D
    tab and in Modern, a held arrow key reaches the router's key-hold row and
    pans the camera target on the time base of test_arrows_are_time_based (half
    a second at distance 900 pans 135: the applied hold within 5 percent of its
    camera_math.arrow amount), Ctrl+arrow turns the yaw by 1.5 degrees per 1/30 s,
    and a held arrow with the focus in a text field moves nothing."""
    from PySide6.QtWidgets import QApplication, QLineEdit
    from editing_helpers import TerrainPickingD3DView
    from tededit.camera_math import arrow
    from tededit.ui import d3d_view, main_window
    from test_d3d_view_lifecycle import FakeRenderer
    from test_ui_interface_switch import switch
    monkeypatch.setattr(d3d_view, "Renderer", FakeRenderer)
    monkeypatch.setattr(main_window, "create_terrain_view", TerrainPickingD3DView)
    window = make_window()
    monkeypatch.setattr(window, "_check_terrain_context", lambda: None)
    window.show_document(flat_map)
    if shell_name == "modern":
        assert switch(window, app, "modern") == (True, "")
        window.shell.hint.close_hint()
        field = window.shell.right_panel.outliner.search
    else:
        window.view_host.show_workspace("3d")
        field = next(f for f in window.findChildren(QLineEdit)
                     if f.isVisibleTo(window) and f.isEnabled() and not f.objectName().startswith("qt_"))
    app.processEvents()
    view = window.terrain_view
    assert view is not None, window.renderer_failure
    view.camera = EditorCamera((320, 320, 0), 40, 0, 900)
    window.activateWindow(); view.setFocus(); app.processEvents()
    assert QApplication.focusWidget() is view
    try:
        before = replace(view.camera)
        applied = _hold_arrow(view, app, Qt.Key_Left, Qt.NoModifier, .5)
        assert .5 <= applied < 2  # a loaded machine may overshoot the hold; the checks below scale with it
        expected = arrow(before, "Left", False, applied)
        moved = np.linalg.norm(view.camera.target - before.target)
        assert moved == pytest.approx(np.linalg.norm(expected.target - before.target), rel=.05)
        assert moved == pytest.approx(270*applied, rel=.05) and moved > 135*.95
        assert view.camera.target == pytest.approx(expected.target, rel=.05)
        assert (view.camera.yaw_deg, view.camera.pitch_deg, view.camera.distance) == (0, 40, 900)
        before = replace(view.camera)
        applied = _hold_arrow(view, app, Qt.Key_Right, Qt.ControlModifier, .5)
        expected = arrow(before, "Right", True, applied)
        assert view.camera.yaw_deg == pytest.approx(expected.yaw_deg, rel=.05)
        assert view.camera.yaw_deg == pytest.approx(45*applied, rel=.05) and view.camera.yaw_deg > 22.5*.95
        assert np.array_equal(view.camera.target, before.target) and view.camera.pitch_deg == 40
        # A held arrow with the focus in a text field never reaches the camera.
        before = replace(view.camera)
        field.setFocus(); app.processEvents()
        assert QApplication.focusWidget() is field
        QTest.keyPress(field, Qt.Key_Left)
        assert not view.input.held_keys() and not view.input.arrow_timer.isActive()
        event_delay(150)
        QTest.keyRelease(field, Qt.Key_Left)
        app.processEvents()
        assert np.array_equal(view.camera.target, before.target) and view.camera.yaw_deg == before.yaw_deg
        assert not flat_map.history.labels and not flat_map.dirty
    finally:
        window._retire_terrain_input()
        if window.terrain_view is not None:
            window.terrain_view.cleanup()
