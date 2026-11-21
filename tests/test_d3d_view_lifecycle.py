"""View lifecycle for the hot-swap: first presentation, suspension, gestures and
HWND replacement, with a fake renderer (no GPU, offscreen)."""

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QPointF, Qt
from PySide6.QtWidgets import QWidget

from tededit.d3d import renderer as renderer_module
from tededit.d3d.renderer import QualityLevels, RendererError, WindowLostError
from tededit.d3d.quality import GraphicsQuality, SHADER_LEVEL_MAX, WATER_LOD_HIGH, WATER_LOD_LOW, WATER_LOD_MEDIUM
from tededit.ui import d3d_view
from tededit.ui.d3d_view import D3DTerrainView, D3DView
from test_ui_smoke import app  # noqa: F401  (sets QT_QPA_PLATFORM=offscreen)


class FakeRenderer:
    log = []

    def __init__(self, hwnd, width, height):
        self.hwnd = hwnd
        self.closed = False
        self.result = True
        self.raise_next = None
        self.back_buffer_alpha = True
        self.graphics_quality = GraphicsQuality()
        FakeRenderer.log.append(("create", hwnd))

    # Real Renderer requires the quality exports in load_dll, even for old DLLs.
    def quality_levels(self) -> QualityLevels:
        quality: GraphicsQuality = self.graphics_quality
        shader: int = min(quality.requested_shader, quality.shader_limit)
        water_limit: int = WATER_LOD_HIGH if shader == SHADER_LEVEL_MAX else (
            WATER_LOD_MEDIUM if shader > WATER_LOD_LOW else WATER_LOD_LOW)
        return QualityLevels(quality.requested_shader, quality.requested_water,
                             shader, min(quality.requested_water, water_limit))

    def set_graphics_quality(self, quality: GraphicsQuality) -> tuple[int, int]:
        self.graphics_quality = quality
        levels: QualityLevels = self.quality_levels()
        return levels.current_shader, levels.current_water

    def render(self, r, g, b, draw_list):
        return self._frame_result()

    def capture(self, width, height, draw_list, clear=(0.12, 0.16, 0.20)):
        self._frame_result()
        return np.zeros((height, width, 4), dtype=np.uint8)

    def render_target(self, target, draw_list, argb=0xFF000000, face=0):
        return self._frame_result()

    def _frame_result(self):
        if self.raise_next is not None:
            error, self.raise_next = self.raise_next, None
            raise error
        return self.result

    def resize(self, width, height):
        return True

    def last_error(self):
        return "occluded"

    def close(self):
        self.closed = True
        FakeRenderer.log.append(("close", self.hwnd))


@pytest.fixture
def fake(monkeypatch):
    FakeRenderer.log = []
    monkeypatch.setattr(d3d_view, "Renderer", FakeRenderer)
    return FakeRenderer


@pytest.fixture
def view(app, fake):
    widget = D3DView()
    widget.resize(200, 150)
    widget.show()
    app.processEvents()
    yield widget
    widget.cleanup()
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


@pytest.mark.parametrize("view_type", [D3DView, D3DTerrainView])
@pytest.mark.parametrize("parent_shown", [False, True])
def test_parented_view_initializes_before_native_window_events(app, fake, monkeypatch,
                                                              view_type, parent_shown):
    set_attribute = D3DView.setAttribute

    def native_attribute(view, attribute, *args):
        set_attribute(view, attribute, *args)
        if attribute == Qt.WidgetAttribute.WA_NativeWindow:
            # Offscreen Qt need not emit the Windows plugin's synchronous event.
            app.sendEvent(view, QEvent(QEvent.Type.WinIdChange))

    monkeypatch.setattr(D3DView, "setAttribute", native_attribute)
    parent = QWidget()
    parent.resize(240, 180)
    widget = None
    try:
        if parent_shown:
            parent.show()
            app.processEvents()
        # WA_NativeWindow can synchronously send WinIdChange in __init__.
        widget = view_type(parent)
        assert widget.renderer is None and widget._hwnd is None
        assert widget.native_window_generation == 0 and not widget._failed
        assert not widget.rendering_suspended and not widget._awaiting_present
        failures, presented, replaced = [], [], []
        widget.failed.connect(failures.append)
        widget.first_presented.connect(presented.append)
        widget.native_window_replaced.connect(replaced.append)
        parent.show()
        widget.show()
        app.processEvents()
        assert isinstance(widget.renderer, fake), failures
        assert widget._hwnd == int(widget.winId()) == widget.renderer.hwnd
        widget.expect_first_present()
        widget.render()
        assert len(presented) == 1 and failures == []

        # WinIdChange must still schedule device recreation after construction.
        old = widget.renderer
        widget.winId = lambda: old.hwnd + 31
        app.sendEvent(widget, QEvent(QEvent.Type.WinIdChange))
        app.processEvents()
        assert old.closed and widget.renderer is not old
        assert widget._hwnd == old.hwnd + 31 == widget.renderer.hwnd
        assert replaced == [old.hwnd + 31] and widget.native_window_generation == 1
        assert failures == [] and not widget._failed
    finally:
        if widget is not None:
            widget.close()
            assert widget.renderer is None and not widget._timer.isActive()
        parent.close()
        parent.deleteLater()
        app.processEvents()


def test_first_present_is_emitted_once_per_request(view):
    seen = []
    view.first_presented.connect(seen.append)
    view.render()
    assert seen == []                      # nothing armed yet
    view.expect_first_present()
    view.render()
    view.render()
    assert len(seen) == 1 and isinstance(seen[0], float)


def test_a_skipped_frame_is_not_a_first_present(view):
    seen = []
    view.first_presented.connect(seen.append)
    view.expect_first_present()
    view.renderer.result = False
    view.render()
    assert seen == []
    view.renderer.result = True
    view.render()
    assert len(seen) == 1


def test_suspend_stops_frames_and_resume_restarts_them(view):
    calls = []
    view.before_render = lambda renderer: calls.append(1)
    view.suspend_rendering()
    assert view.rendering_suspended and not view._timer.isActive()
    view.render()
    assert calls == []
    view.resume_rendering()
    assert not view.rendering_suspended and view._timer.isActive()
    assert calls == [1]  # resume presents immediately, without waiting for the timer
    view.render()
    assert calls == [1, 1]


def test_suspended_resizes_reset_once_to_final_pixel_size_before_render(view):
    calls = []
    view.renderer.resize = lambda *size: calls.append(("resize", size))
    view.before_render = lambda renderer: calls.append(("render",))
    view.suspend_rendering()
    for size in ((240, 180), (360, 240), (480, 320)):
        view.resize(*size)
    assert calls == []
    view.resume_rendering()
    assert calls == [("resize", view._pixel_size()), ("render",)]
    view.resume_rendering()
    assert calls[-1] == ("render",) and sum(call[0] == "resize" for call in calls) == 1
    calls.clear()
    view.resize(500, 350)
    assert calls == [("resize", view._pixel_size())]


def test_screen_changes_recheck_allocation_and_coalesce_dpi_resizes(view, monkeypatch):
    from PySide6.QtCore import QObject, Signal

    class Screen(QObject):
        geometryChanged = Signal(object)
        logicalDotsPerInchChanged = Signal(float)
        physicalDotsPerInchChanged = Signal(float)

    screen = Screen()
    calls = []
    view.renderer.resize = lambda *size: calls.append(size) or True
    monkeypatch.setattr(d3d_view.QApplication, "screens", lambda: [screen])
    view._screens_changed()  # screen added, even with unchanged view dimensions
    assert calls == [view._pixel_size()]
    view._screens_changed()  # reconnecting must not double-connect DPI signals
    calls.clear()
    screen.geometryChanged.emit(None)
    assert calls == [view._pixel_size()]
    calls.clear()
    view.suspend_rendering()
    monkeypatch.setattr(view, "devicePixelRatioF", lambda: 2.0)
    screen.logicalDotsPerInchChanged.emit(192.0)
    screen.physicalDotsPerInchChanged.emit(192.0)
    assert calls == []
    view.resume_rendering()
    assert calls == [(view.width() * 2, view.height() * 2)]
    monkeypatch.setattr(d3d_view.QApplication, "screens", lambda: [])
    view._screens_changed()  # removed screen is disconnected; allocation is rechecked
    calls.clear()
    screen.geometryChanged.emit(None)
    assert calls == []


def test_device_pixel_ratio_event_resizes_without_logical_resize(app, view, monkeypatch):
    calls = []
    view.renderer.resize = lambda *size: calls.append(size) or True
    monkeypatch.setattr(view, "devicePixelRatioF", lambda: 1.5)
    app.sendEvent(view, QEvent(QEvent.Type.DevicePixelRatioChange))
    app.processEvents()
    assert calls and calls[-1] == view._pixel_size() == (300, 225)


def test_display_resize_window_loss_uses_existing_replacement_path(view):
    old = view.renderer
    failures = []
    view.failed.connect(failures.append)

    def lose_window(*size):
        view.winId = lambda: old.hwnd + 42
        raise WindowLostError("Renderer window was destroyed", renderer_module.WINDOW_LOST)

    old.resize = lose_window
    view._display_changed()
    assert old.closed and view.renderer.hwnd == old.hwnd + 42
    assert failures == [] and view.native_window_generation == 1


def test_window_lost_during_deferred_resize_recovers_and_presents(view):
    failures, presented, sizes, rebuilt = [], [], [], []
    view.failed.connect(failures.append)
    view.first_presented.connect(presented.append)
    view.initialize_renderer = rebuilt.append
    old = view.renderer

    def lose_window(*size):
        sizes.append(size)
        view.winId = lambda: old.hwnd + 11
        raise WindowLostError("Renderer window was destroyed", renderer_module.WINDOW_LOST)

    old.resize = lose_window
    view.suspend_rendering()
    view.resize(240, 180)
    view.resize(480, 320)
    view.expect_first_present()
    assert sizes == []
    view.resume_rendering()
    assert sizes == [view._pixel_size()] and failures == []
    assert old.closed and view.renderer.hwnd == old.hwnd + 11
    assert rebuilt == [view.renderer] and len(presented) == 1 and not view._failed


def test_a_new_hwnd_releases_the_device_before_recreating_it(view, fake):
    initialised, replaced = [], []
    view.initialize_renderer = initialised.append
    view.native_window_replaced.connect(replaced.append)
    pose = view.camera
    pose.yaw_deg, pose.distance = 33.0, 777.0
    view.camera = pose
    assert view.camera.distance == pose.distance and view.camera.yaw_deg == pose.yaw_deg
    old = view.renderer
    old_hwnd = old.hwnd
    view.winId = lambda: old_hwnd + 1000   # Qt replaced the native window
    fake.log.clear()
    view.render()
    assert fake.log == [("close", old_hwnd), ("create", old_hwnd + 1000)]
    assert old.closed and view.renderer is not old and view.renderer.hwnd == old_hwnd + 1000
    assert initialised == [view.renderer]          # every scene is rebuilt on the new device
    assert replaced == [old_hwnd + 1000] and view.native_window_generation == 1
    assert (view.camera.yaw_deg, view.camera.distance) == (33.0, 777.0)
    assert not view._failed


def test_window_lost_status_is_a_replacement_not_a_failure(view, fake):
    failures, replaced = [], []
    view.failed.connect(failures.append)
    view.native_window_replaced.connect(replaced.append)
    hwnd = view.renderer.hwnd
    view.renderer.raise_next = WindowLostError("Renderer window was destroyed", renderer_module.WINDOW_LOST)
    view.winId = lambda: hwnd + 1
    view.render()
    assert failures == [] and replaced == [hwnd + 1] and view.renderer.hwnd == hwnd + 1


def test_other_renderer_errors_still_fail_the_view(view):
    failures = []
    view.failed.connect(failures.append)
    view.renderer.raise_next = RendererError("device removed", -1)
    view.render()
    assert failures == ["device removed"] and view._failed and view.renderer is None


@pytest.mark.parametrize("during_reset", [False, True])
def test_window_lost_from_native_call_recreates_without_failure(view, fake, during_reset):
    failures, replaced = [], []
    view.failed.connect(failures.append)
    view.native_window_replaced.connect(replaced.append)
    old = view.renderer
    lost = WindowLostError("Renderer window was destroyed", renderer_module.WINDOW_LOST)

    def lose_window(*args):
        # Replacement occurs after render()'s initial HWND check.
        view.winId = lambda: old.hwnd + 9
        raise lost

    old.render = lose_window
    if during_reset:
        view.before_render = lambda renderer: (_ for _ in ()).throw(
            RendererError("Renderer is not ready", renderer_module.NOT_READY))
    view.render()
    assert failures == [] and replaced == [old.hwnd + 9]
    assert old.closed and view.renderer is not old and not view._failed


def test_window_lost_during_resize_recreates_without_failure(view):
    from PySide6.QtCore import QSize
    from PySide6.QtGui import QResizeEvent
    failures = []
    view.failed.connect(failures.append)
    old = view.renderer

    def lose_window(*args):
        view.winId = lambda: old.hwnd + 11
        raise WindowLostError("Renderer window was destroyed", renderer_module.WINDOW_LOST)

    old.resize = lose_window
    view.resizeEvent(QResizeEvent(QSize(240, 180), QSize(200, 150)))
    assert failures == [] and not view._failed
    assert old.closed and view.renderer.hwnd == old.hwnd + 11


@pytest.mark.parametrize("operation", ["capture", "render_target"])
def test_window_lost_from_auxiliary_render_recreates_and_presents(view, fake, operation):
    failures, replaced, presented, rebuilt, calls = [], [], [], [], []
    view.failed.connect(failures.append)
    view.native_window_replaced.connect(replaced.append)
    view.first_presented.connect(presented.append)
    view.initialize_renderer = rebuilt.append
    pose = view.camera
    pose.yaw_deg, pose.distance = 37.0, 812.0
    view.camera = pose
    assert view.camera.distance == pose.distance and view.camera.yaw_deg == pose.yaw_deg
    old = view.renderer
    old.raise_next = WindowLostError("Renderer window was destroyed", renderer_module.WINDOW_LOST)

    def before_render(renderer):
        if renderer is old:
            # Lose the window after the view's initial HWND check, inside scene work.
            view.winId = lambda: old.hwnd + 17
            calls.append(operation)
            if operation == "capture":
                renderer.capture(8, 6, [])
            else:
                renderer.render_target(0, [])

    view.before_render = before_render
    view.expect_first_present()
    fake.log.clear()
    view.render()
    assert calls == [operation] and failures == [] and presented == []
    assert fake.log == [("close", old.hwnd), ("create", old.hwnd + 17)]
    assert old.closed and view.renderer is not old and view.renderer.hwnd == old.hwnd + 17
    assert rebuilt == [view.renderer] and replaced == [old.hwnd + 17]
    assert view.native_window_generation == 1 and not view._failed
    assert (view.camera.yaw_deg, view.camera.distance) == (37.0, 812.0)
    view.render()
    assert len(presented) == 1


@pytest.mark.parametrize("scene_name", ["water", "objects"])
def test_terrain_target_window_loss_propagates_to_view_recovery(app, fake, scene_name):
    from types import SimpleNamespace

    widget = D3DTerrainView()
    widget.resize(200, 150)
    widget.show()
    app.processEvents()
    try:
        old = widget.renderer
        failures, presented, suspended, draws = [], [], [], []
        widget.failed.connect(failures.append)
        widget.first_presented.connect(presented.append)
        pose = widget.camera
        pose.yaw_deg = 53.0
        widget.camera = pose
        assert widget.camera.distance == pose.distance and widget.camera.yaw_deg == pose.yaw_deg
        widget._scene = SimpleNamespace(lighting=None)
        widget._shadows_drawn = lambda: False
        old.raise_next = WindowLostError("Renderer window was destroyed", renderer_module.WINDOW_LOST)
        old.render = lambda *args: draws.append(1) or True

        def sync(*args):
            widget.winId = lambda: old.hwnd + 23
            old.render_target(0, [])

        scene = SimpleNamespace(set_lighting=lambda value: None, set_shadows=lambda value: None,
                                sync=sync, suspend=lambda: suspended.append(1))
        setattr(widget, "_" + scene_name, scene)
        sync_scene = getattr(widget, "_sync_" + scene_name)
        widget.before_render = lambda renderer: sync_scene() if renderer is old else None
        widget.expect_first_present()
        widget.render()
        assert failures == [] and suspended == [] and draws == [] and presented == []
        assert old.closed and widget.renderer is not old and widget.renderer.hwnd == old.hwnd + 23
        assert not widget._failed and widget.native_window_generation == 1
        assert widget.camera.yaw_deg == 53.0
        widget.render()
        assert len(presented) == 1
    finally:
        widget.cleanup()
        widget.close()
        widget.deleteLater()
        app.processEvents()


@pytest.mark.parametrize("operation", ["capture", "render_target"])
def test_auxiliary_render_wrappers_map_window_lost(operation):
    import threading
    from types import SimpleNamespace

    raw = renderer_module.Renderer.__new__(renderer_module.Renderer)
    raw._closed = False
    raw._thread = threading.get_ident()
    calls = []

    def lose_window(*args):
        calls.append(operation)
        return renderer_module.WINDOW_LOST

    raw._dll = SimpleNamespace(**{"tr_" + operation: lose_window})
    raw.last_error = lambda: "Renderer window was destroyed"
    with pytest.raises(WindowLostError, match="Renderer window was destroyed") as caught:
        if operation == "capture":
            raw.capture(8, 6, [])
        else:
            raw.render_target(0, [])
    assert calls == [operation] and caught.value.status == renderer_module.WINDOW_LOST


def test_surface_destruction_releases_the_device_first(view, fake):
    old = view.renderer
    view._surface_destroying()
    assert old.closed and view.renderer is None and not view._failed
    view.winId = lambda: old.hwnd + 5
    view._check_native_window()
    assert view.renderer is not None and view.renderer.hwnd == old.hwnd + 5
    assert view.native_window_generation == 1


def test_a_hidden_view_recreates_on_show(app, view, fake):
    hwnd = view.renderer.hwnd
    view.hide()
    view.winId = lambda: hwnd + 7
    view.render()                           # hidden: nothing happens
    assert view.renderer.hwnd == hwnd
    view.show()
    app.processEvents()
    assert view.renderer.hwnd == hwnd + 7 and view.native_window_generation == 1


def test_terrain_view_cancel_gestures_drops_paint_click_and_hover(app, fake):
    view = D3DTerrainView()
    view._painting, view._click, view._hover = True, QPointF(3, 4), np.zeros(3)
    view._mouse = QPointF(1, 2)
    finished = []
    view.stroke_finished.connect(lambda: finished.append(1))
    view.cancel_gestures()
    assert (view._painting, view._click, view._hover, view._mouse) == (False, None, None, None)
    assert finished == []                  # the controllers close the stroke, not the view
    view.close()


def test_map_view_cancel_gestures_drops_drags_and_previews(app):
    from tededit.ui.map_view import MapView
    view = MapView()
    view._placement_drag = (1.0, 2.0, False)
    view.preview_placement([(0.0, 0.0, 0.0)], 0.0)
    view._decal_drag, view._zone_drag, view._drawing = (0, 1.0, 1.0), {"index": 0}, True
    view._object_drag, view._pan_position = True, QPointF(5, 5)
    view.cancel_gestures()
    assert view._placement_drag is None and view._placement_preview is None
    assert (view._decal_drag, view._zone_drag, view._drawing, view._object_drag, view._pan_position) == \
        (None, None, False, False, None)
    view.close()


def test_renderer_maps_window_lost_status():
    raw = renderer_module.Renderer.__new__(renderer_module.Renderer)
    with pytest.raises(WindowLostError) as caught:
        raw._check(renderer_module.WINDOW_LOST, "Renderer window was destroyed")
    assert caught.value.status == -5 and isinstance(caught.value, RendererError)
    assert renderer_module.NOT_READY == -4


def test_opengl_view_reports_first_present_and_suspends(app):
    pytest.importorskip("OpenGL", reason="PyOpenGL is unavailable")
    from tededit.ui.terrain3d import Terrain3DView
    view = Terrain3DView()
    seen = []
    view.first_presented.connect(seen.append)
    view._frame_swapped()
    assert seen == []
    view.expect_first_present()
    view._frame_swapped()
    view._frame_swapped()
    assert len(seen) == 1
    view.suspend_rendering()
    assert view.rendering_suspended and not view.updatesEnabled()
    view.resume_rendering()
    assert not view.rendering_suspended and view.updatesEnabled()
    view._last_mouse = QPointF(1, 1)
    view.cancel_gestures()
    assert view._last_mouse is None and view.native_window_generation == 0
    view.close()
    view.deleteLater()


def test_call_later_runs_while_the_context_lives_and_never_retains_it(app):
    import gc
    import weakref
    from PySide6.QtCore import QObject
    from tededit.ui.timers import call_later

    class Context(QObject):
        calls = []

        def tick(self, *targets):
            Context.calls.append(targets)

    live, target = Context(), Context()
    call_later(0, live, live.tick, target)
    QCoreApplication.processEvents()
    assert Context.calls == [(target,)]
    # A context destroyed before the timer fires must not keep its Python
    # state, or a target passed to it, alive through the scheduled functor.
    doomed, passenger = Context(), Context()
    refs = weakref.ref(doomed), weakref.ref(passenger)
    call_later(0, doomed, doomed.tick, passenger)
    doomed.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    del doomed, passenger
    gc.collect()
    QCoreApplication.processEvents()
    assert all(ref() is None for ref in refs) and len(Context.calls) == 1
    live.deleteLater(); target.deleteLater()
