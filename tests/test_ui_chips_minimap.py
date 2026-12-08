"""Bounded Modern overlays, camera feedback and minimap work scheduling."""
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QObject, Signal, Qt, QPoint, QEvent, QSettings, QSize
from PySide6.QtGui import QAction, QResizeEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QWidget, QTabWidget, QMainWindow

from editing_helpers import app, hub, flat_map, bumpy_map, big_map, make_map, fake_3d, make_window, fx  # noqa: F401
from tededit.controllers.view import OUTSIDE_DIM_SETTING
from tededit.d3d.camera import EditorCamera, LookThroughCamera
from tededit.ui import main_window
from tededit.ui.minimap import Minimap, capture_minimap, render_minimap, frustum_polygon
from tededit.ui.shells.chips import CameraChips, KeyHintStrip, LayerMenu
from tededit.ui.toasts import ToastHost
from tededit.ui.view_host import ViewHost, ViewportOverlays, native_overlays_available


class Host(QObject):
    camera_changed = Signal(object)
    viewport_changed = Signal()

    def widget_3d(self):
        return None


class Queue:
    def __init__(self):
        self.jobs = []

    def start(self, job):
        self.jobs.append(job)

    def finish(self, app):
        self.jobs.pop(0).run()
        app.processEvents()


def test_chips_camera_layers_hints_and_theme(hub, app):
    hub.view.configure_model(hub.session.map_document.to_model())
    camera, hints = CameraChips(hub), KeyHintStrip(hub)
    for group in (camera, hints):
        group.set_active(True)
        group.refresh()
        assert group.property("tedTheme")
    # The layers are one vertical checkable menu on the camera chips' Layers
    # button, not a chip grid over the view.
    layers = camera.layer_menu
    assert isinstance(layers, LayerMenu) and camera.layers_button.menu() is layers
    assert layers.property("tedTheme")
    assert list(layers.items) == ["objects", "passability", "wireframe", "particles", "shadows", "fog",
                                  "water", "decals", "tracks", "heat", "ranges", "zones", "outside_dim"]
    assert [action for action in layers.actions()] == list(layers.items.values())
    camera.buttons["Overhead"].click()
    camera.refresh()
    assert hub.camera.get("mode") == "Overhead"
    assert camera.buttons["Overhead"].isChecked()
    assert layers.items["objects"].isCheckable() and layers.items["objects"].isChecked()
    layers.items["objects"].trigger()
    assert not hub.view.get("objects_visible") and not layers.items["objects"].isChecked()
    # Without a 3D view the zones tint, like the other renderer layers, is unavailable.
    assert not layers.items["zones"].isEnabled()
    assert layers.items["zones"].toolTip() == "Unavailable in the installed renderer"
    hub.view.set("key_hints", False)
    hints.refresh()
    assert hints.isHidden()


def test_toasts_only_warnings_errors_and_no_replay(app):
    toast = ToastHost()
    toast.set_active(True)
    toast.show_status("info", "ignored")
    assert not toast.messages
    for index in range(4):
        toast.show_status("warning", str(index))
    assert toast.messages == ("1", "2", "3")
    assert toast.expiry.isActive()
    toast.set_active(False)
    assert not toast.expiry.isActive() and not toast.messages
    toast.show_status("error", "parked")
    toast.set_active(True)
    assert not toast.messages and toast.isHidden()


def test_bounded_snapshot_and_zero_kernel_work(hub, big_map, monkeypatch, app):
    from tededit import kernel, preview
    def forbidden(*args, **kwargs):
        pytest.fail("Minimap/chip path performed kernel, preview or full-model work")
    monkeypatch.setattr(big_map, "to_model", forbidden)
    monkeypatch.setattr(preview, "render_preview", forbidden)
    for name in ("stage_operations", "open_document", "preview_bytes"):
        if hasattr(kernel, name):
            monkeypatch.setattr(kernel, name, forbidden)
    snap = capture_minimap(big_map, 1)
    assert snap.heights.shape == (201, 201)
    assert not snap.heights.flags.writeable
    rgba = render_minimap(snap, lambda: False)
    assert rgba.shape == (256, 256, 4) and rgba.dtype == np.uint8
    assert render_minimap(snap, lambda: True) is None
    for cls in (CameraChips, LayerMenu, KeyHintStrip):
        widget = cls(hub)
        for _ in range(10):
            widget.refresh()
    large = SimpleNamespace(heights=np.zeros((900, 1100), np.int16), layers=None, light=None,
                            height_scale=1., kind="land", space_extent=None, width=1100, height=900)
    assert capture_minimap(large, 0).heights.shape == (257, 257)


def test_frustum_overhead_symmetric_and_degenerate():
    camera = EditorCamera((2000, 2000, 0), 80, 0, 1500)
    polygon = frustum_polygon(camera, 800, 600, None, (0, 0, 4000, 4000))
    assert len(polygon) == 4
    xs = sorted(x for x, _ in polygon)
    assert xs[0]+xs[-1] == pytest.approx(4000, abs=1e-4)
    assert xs[1]+xs[-2] == pytest.approx(4000, abs=1e-4)
    assert min(x for x, y in polygon) < 2000 < max(x for x, y in polygon)
    assert min(y for x, y in polygon) < 2000 < max(y for x, y in polygon)
    assert frustum_polygon(camera, 800, 600, None, None) == []
    away = LookThroughCamera((2000, 2000, 300), (2000, 2000, 600))
    assert frustum_polygon(away, 800, 600, None, (0, 0, 4000, 4000)) == []


def test_minimap_frustum_reused_until_camera_size_or_snapshot_changes(hub, flat_map, app, monkeypatch):
    from copy import deepcopy
    from tededit.ui import minimap
    widget = Minimap(hub, Host(), worker_pool=Queue())
    widget.snapshot = capture_minimap(flat_map, 1)
    widget.camera = EditorCamera((50, 50, 0), 80, 0, 100)
    size = [800, 600]
    monkeypatch.setattr(widget, "_pane_size", lambda: tuple(size))
    calls = []
    original = minimap.frustum_polygon

    def counted(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(minimap, "frustum_polygon", counted)
    first = widget._camera_polygon()
    widget.camera = deepcopy(widget.camera)
    assert widget._camera_polygon() is first
    assert len(calls) == 1
    widget.camera.target[0] += 10
    widget._camera_polygon()
    size[0] += 100
    widget._camera_polygon()
    widget.snapshot = capture_minimap(flat_map, 2)
    widget._camera_polygon()
    assert len(calls) == 4
    widget.deleteLater()


def test_minimap_frustum_key_holds_hor_plus(hub, flat_map, app, monkeypatch):
    """Two cameras that differ only in ``hor_plus`` (M11, Decision 2) give
    different projections: the minimap recomputes its frustum."""
    from dataclasses import replace
    from tededit.ui import minimap
    widget = Minimap(hub, Host(), worker_pool=Queue())
    widget.snapshot = capture_minimap(flat_map, 1)
    widget.camera = EditorCamera((50, 50, 0), 60, 0, 100)
    monkeypatch.setattr(widget, "_pane_size", lambda: (1600, 600))   # off the 4:3 reference aspect
    calls = []
    original = minimap.frustum_polygon

    def counted(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(minimap, "frustum_polygon", counted)
    first = widget._camera_polygon()
    widget.camera = replace(widget.camera, hor_plus=True)
    second = widget._camera_polygon()
    assert len(calls) == 2 and second != first
    widget.deleteLater()


def test_minimap_cache_cancel_and_park(hub, flat_map, app):
    queue, host = Queue(), Host()
    widget = Minimap(hub, host, worker_pool=queue)
    widget.bind()
    widget.set_active(True)
    widget._dispatch()
    assert len(queue.jobs) == 1
    queue.finish(app)
    assert widget.image is not None
    for index in range(10):
        host.camera_changed.emit(EditorCamera((index, 200, 0), 80, 0, 100))
    assert not queue.jobs and not widget.debounce.isActive()
    flat_map.heights[10, 10] = 100
    hub.session.document_edited.emit("map", flat_map)
    widget._dispatch()
    assert len(queue.jobs) == 1
    widget.set_active(False)
    queue.finish(app)
    assert not widget.debounce.isActive()
    widget.set_active(True)
    widget._dispatch()
    assert len(queue.jobs) == 1
    queue.finish(app)
    widget.set_active(False)
    widget.set_active(True)
    assert not queue.jobs and not widget.debounce.isActive()
    widget.set_active(False)
    flat_map.heights[10, 10] = 200
    hub.session.document_edited.emit("map", flat_map)
    assert not queue.jobs
    widget.set_active(True)
    widget._dispatch()
    assert len(queue.jobs) == 1
    queue.finish(app)
    widget.unbind()


class Paints(QObject):
    """Counts the paint events a widget receives."""

    def __init__(self, widget):
        super().__init__(widget)
        self.count = 0
        widget.installEventFilter(self)

    def eventFilter(self, _watched, event):
        if event.type() == QEvent.Type.Paint:
            self.count += 1
        return False


def test_minimap_repaints_on_footprint_changed(hub, flat_map, app):
    """M11 deferred minor (row 4): the tactical footprint moving repaints
    the bound minimap (its outline is the footprint); unbound, it does not."""
    widget = Minimap(hub, Host(), worker_pool=Queue())
    widget.resize(200, 200)
    widget.bind()
    widget.set_active(True)
    app.processEvents()
    paints = Paints(widget)
    hub.tactical.footprint_changed.emit()
    app.processEvents()
    assert paints.count >= 1
    widget.unbind()
    widget.show()
    app.processEvents()
    paints.count = 0
    hub.tactical.footprint_changed.emit()
    app.processEvents()
    assert paints.count == 0
    widget.deleteLater()


def test_minimap_session_states_and_replacement(hub, flat_map, make_map, app):
    read_only_map, _ = make_map(33, 33, kind=2)
    queue, host = Queue(), Host()
    widget = Minimap(hub, host, worker_pool=queue)
    widget.bind(); widget.set_active(True)
    widget._dispatch()
    hub.session.set_document("map", None)
    queue.finish(app)
    assert widget.image is None and widget.placeholder == "No map"
    assert widget.snapshot.bounds is None
    hub.session.set_document("map", read_only_map)
    widget._dispatch(); queue.finish(app)
    assert widget.image is not None
    for shape in ((0, 3), (1, 3), (3, 1)):
        doc = SimpleNamespace(heights=np.zeros(shape), layers=None, light=None, height_scale=1.,
                              kind="land", space_extent=None, width=3, height=3)
        assert render_minimap(capture_minimap(doc, 0), lambda: False).shape == (256, 256, 4)
    hub.session.set_document("map", flat_map)
    widget._dispatch(); queue.finish(app)
    widget.show()
    widget.resize(170, 170)          # the minimap sizes itself from the view it overlays (M1)
    QTest.mouseClick(widget, Qt.MouseButton.LeftButton, pos=QPoint(85, 85))
    assert hub.camera.current().target[:2] == pytest.approx((320, 320))
    widget.unbind()


@pytest.mark.parametrize("roll,fov", [(0, 60), (0, 90), (45, 60)])
def test_minimap_effective_camera_roll_fov_and_restore(roll, fov):
    camera = LookThroughCamera((2000, 1980, 300), (2000, 2000, 0), fov, roll)
    actual = frustum_polygon(camera, 800, 600, np.zeros((201, 201)), (0, 0, 4000, 4000))
    _, view, projection = camera.matrices(800, 600)
    inverse = np.linalg.inv(view.astype(np.float64) @ projection.astype(np.float64))
    expected = []
    for x, y in ((-1, 1), (1, 1), (1, -1), (-1, -1)):
        point = np.array((x, y, 0, 1)) @ inverse
        ray = point[:3]/point[3] - camera.eye
        hit = camera.eye + ray * (-camera.eye[2]/ray[2])
        expected.append(tuple(hit[:2]))
    assert np.asarray(actual) == pytest.approx(np.asarray(expected), abs=1e-4)


def test_host_camera_forwarding_and_overlay_native_parent(app):
    class Surface(QWidget):
        camera_changed = Signal(object)
        effective_camera = EditorCamera((50, 50, 0), 80, 0, 100)
    window, tabs = QMainWindow(), QTabWidget()
    old = Surface(); tabs.addTab(old, "3D"); tabs.addTab(QWidget(), "2D")   # the window's order
    host = ViewHost(window, tabs)
    events = []
    host.camera_changed.connect(events.append)
    new = Surface(); host.set_3d_widget(new)
    assert len(events) == 1
    old.camera_changed.emit(old.effective_camera)
    assert len(events) == 1
    new.camera_changed.emit(new.effective_camera)
    assert len(events) == 2
    overlays = ViewportOverlays(host)
    group = QWidget(); group.setFixedSize(50, 20)
    overlays.add(group, "top-left")
    overlays.set_active(True)
    assert group.parentWidget() is host._viewport_stack
    assert group.testAttribute(Qt.WidgetAttribute.WA_NativeWindow) == native_overlays_available()
    overlays.set_active(False)
    assert group.isHidden() and not group.isEnabled()
    overlays.release()
    window.close()


def test_view_resize_without_page_resize_refreshes_overlays(app):
    # Retry 3D can install a view whose size settles after installation while
    # the page keeps its size; the minimap frustum is computed from the view.
    window, tabs = QMainWindow(), QTabWidget()
    old = QWidget(); tabs.addTab(old, "3D"); tabs.addTab(QWidget(), "2D")   # the window's order
    host = ViewHost(window, tabs)
    new = QWidget(); host.set_3d_widget(new)
    seen = []
    host.viewport_changed.connect(lambda: seen.append(new.size()))
    app.sendEvent(new, QResizeEvent(QSize(320, 200), new.size()))
    assert len(seen) == 1
    app.sendEvent(old, QResizeEvent(QSize(320, 200), old.size()))
    assert len(seen) == 1
    window.close()


def test_all_overlay_groups_park_and_resume(make_window, flat_map, app):
    from test_ui_interface_switch import switch
    from tededit.ui.theme import unthemed_widgets
    window = make_window()
    window.show_document(flat_map)
    assert switch(window, app, "modern") == (True, "")
    shell = window.shell
    groups = shell.overlay_groups
    assert groups == (shell.camera_chips, shell.key_hint_strip, shell.minimap, shell.toasts, shell.hint_pill)
    assert all(widget in shell._allocations and widget in shell.theme_roots() for widget in groups)
    assert all(not unthemed_widgets(widget) for widget in groups)
    window.controllers.height.report("warning", "test refusal")
    assert shell.toasts.messages == ("test refusal",)
    assert switch(window, app, "legacy") == (True, "")
    for group in groups:
        assert group.isHidden() and not group.isEnabled()
        group.show()
        app.processEvents()
        assert group.isHidden()
    assert not shell.toasts.expiry.isActive() and not shell.minimap.debounce.isActive()
    window.controllers.height.report("warning", "while parked")
    assert switch(window, app, "modern") == (True, "")
    assert window.shell is shell
    assert all(group.isEnabled() for group in groups)
    assert not shell.toasts.messages
    window.controllers.height.report("warning", "one new message")
    assert shell.toasts.messages == ("one new message",)


def test_minimap_settled_edit_undo_and_unrelated_revision(hub, flat_map, app):
    queue, host = Queue(), Host()
    widget = Minimap(hub, host, worker_pool=queue)
    widget.bind(); widget.set_active(True); widget._dispatch(); queue.finish(app)
    hub.session_controller.set("tool", "Raise")
    assert hub.strokes.begin(16, 16)
    widget._dispatch()
    assert not queue.jobs  # a held stroke must settle first
    hub.end_stroke(); widget._dispatch()
    assert len(queue.jobs) == 1
    queue.finish(app)
    assert flat_map.undo()
    widget._dispatch(); assert len(queue.jobs) == 1
    queue.finish(app)
    hub.session.document_edited.emit("map", flat_map)
    widget._dispatch()
    assert not queue.jobs  # a nonvisual edit leaves the cached image intact
    widget.unbind()


def test_minimap_space_partial_and_orientation(hub, app):
    from tededit.document import MapDocument
    queue, host = Queue(), Host()
    widget = Minimap(hub, host, worker_pool=queue)
    widget.bind(); widget.set_active(True)
    space = MapDocument.from_bytes(fx.space_map())
    hub.session.set_document("map", space)
    hub.camera.configure(space)
    widget._dispatch(); queue.finish(app)
    # A space map's extent is centred on (0, 0) (kernel.space_extent).
    width, height = space.space_extent
    assert widget.snapshot.bounds == (-width/2, -height/2, width/2, height/2)
    assert widget.image is not None
    before = space.history.labels
    widget.show()
    QTest.mouseClick(widget, Qt.MouseButton.LeftButton, pos=QPoint(85, 85))
    assert hub.camera.current().target == pytest.approx((0, 0, 0), abs=height/100)
    QTest.mouseClick(widget, Qt.MouseButton.LeftButton, pos=QPoint(85, 0))
    assert hub.camera.current().target[1] == pytest.approx(height/2)
    QTest.mouseClick(widget, Qt.MouseButton.LeftButton, pos=QPoint(85, 169))
    assert hub.camera.current().target[1] < -height/2 + height/50
    assert space.history.labels == before
    unknown = SimpleNamespace(heights=None, layers=None, light=None, kind="land", width=0, height=0)
    hub.session.set_document("map", unknown)
    assert widget.placeholder == "Minimap unavailable" and widget.snapshot.bounds is None
    widget.unbind()


def test_chips_minimap_refresh_camera_zero_parse_encode(hub, flat_map, monkeypatch, app):
    from tededit import kernel
    modules = kernel._modules()
    counts = dict(parse=0, encode=0, stage=0, capture=0)
    def spy(name):
        def call(*args, **kwargs):
            counts[name] += 1
            pytest.fail("Unexpected expensive work: " + name)
        return call
    monkeypatch.setattr(modules.format, "parse", spy("parse"))
    monkeypatch.setattr(type(flat_map.tree), "to_bytes", spy("encode"))
    monkeypatch.setattr(kernel, "stage_operations", spy("stage"))
    queue, host = Queue(), Host()
    widget = Minimap(hub, host, worker_pool=queue)
    widget.bind(); widget.set_active(True); widget._dispatch(); queue.finish(app)
    import tededit.ui.minimap as module
    monkeypatch.setattr(module, "capture_minimap", spy("capture"))
    chips = (CameraChips(hub), LayerMenu(hub), KeyHintStrip(hub))
    for index in range(10):
        widget.refresh()
        host.camera_changed.emit(EditorCamera((index, 200, 0), 80, 0, 100))
        for chip in chips:
            chip.refresh()
    assert counts == dict(parse=0, encode=0, stage=0, capture=0)
    assert not queue.jobs and not widget.debounce.isActive()
    widget.unbind()


def test_right_panel_has_native_stable_resizable_splitter(make_window, flat_map, app):
    from test_ui_interface_switch import switch
    window = make_window()
    window.show_document(flat_map)
    assert switch(window, app, "modern") == (True, "")
    splitter = window.view_host.frame.panel_splitter
    assert splitter.count() == 2
    assert splitter.widget(0) is window.tabs
    before_parent = window.view_host.shortcut_owner().parentWidget()
    splitter.setSizes([600, 350])
    app.processEvents()
    assert splitter.sizes()[1] >= 200
    assert window.view_host.shortcut_owner().parentWidget() is before_parent


@pytest.mark.parametrize("renderer", ["D3D", "GL"])
def test_minimap_effective_adapter_roll_fov_and_restore(renderer, hub, big_map, app):
    from editing_helpers import TerrainPickingD3DView
    from tededit.ui.terrain3d import Terrain3DView
    view = TerrainPickingD3DView() if renderer == "D3D" else Terrain3DView()
    view.resize(800, 600)
    view.set_model(big_map.to_model())
    view.set_document(big_map)
    hub.camera.attach_surface(view)
    orbit = EditorCamera((2000, 2000, 0), 80, 0, 1500)
    view.camera = orbit
    window, tabs = QMainWindow(), QTabWidget()
    tabs.addTab(view, "3D"); tabs.addTab(QWidget(), "2D")   # the window's order
    host, queue = ViewHost(window, tabs), Queue()
    widget = Minimap(hub, host, worker_pool=queue)
    widget.bind(); widget.set_active(True); widget._dispatch(); queue.finish(app)
    before = frustum_polygon(widget.camera, 800, 600, widget.snapshot.heights, widget.snapshot.bounds)
    history = big_map.history.labels
    polygons = []
    events = []
    host.camera_changed.connect(events.append)
    for fov, roll in ((60, 0), (90, 0), (60, 45)):
        sample = SimpleNamespace(camera=(2000, 1980, 300), target=(2000, 2000, 0), fov=fov, roll=roll)
        view.set_cinematic_camera(sample)
        assert isinstance(widget.camera, LookThroughCamera)
        polygon = frustum_polygon(widget.camera, 800, 600, widget.snapshot.heights, widget.snapshot.bounds)
        expected = frustum_polygon(LookThroughCamera(sample.camera, sample.target, fov, roll),
                                   800, 600, None, widget.snapshot.bounds)
        assert np.asarray(polygon) == pytest.approx(np.asarray(expected), abs=1e-4)
        polygons.append(polygon)
        assert hub.camera.current().target == pytest.approx(orbit.target)
        assert not hub.camera.centre_on(1000, 1000)
        assert not queue.jobs and not widget.debounce.isActive()
    assert not np.allclose(polygons[0], polygons[1])
    assert not np.allclose(polygons[0], polygons[2])
    assert len(events) == 3
    view.set_cinematic_camera(None)
    restored = frustum_polygon(widget.camera, 800, 600, widget.snapshot.heights, widget.snapshot.bounds)
    assert np.asarray(restored) == pytest.approx(np.asarray(before), abs=1e-4)
    assert big_map.history.labels == history
    widget.unbind(); host.cleanup(); hub.camera.attach_surface(None)
    view.cleanup(); window.close()


def test_key_hints_persist_in_controller_restart(hub, tmp_path):
    from PySide6.QtCore import QSettings
    from tededit.controllers import Controllers
    from tededit.session import Session
    settings = QSettings(str(tmp_path / "view.ini"), QSettings.Format.IniFormat)
    first = Controllers(Session(), host=SimpleNamespace(settings=settings))
    assert first.view.get("key_hints") is True
    first.view.set("key_hints", False)
    settings.sync()
    second = Controllers(Session(), host=SimpleNamespace(settings=settings))
    assert second.view.get("key_hints") is False


def test_read_only_stroke_reports_toast(hub, make_map, app):
    from tededit import kernel
    document, _ = make_map(33, 33, kind=2)
    hub.session.set_document("map", document)
    hub.configure_tools(document, kernel.known_passability_codes())
    toast = ToastHost()
    toast.set_active(True)
    for controller in hub.all():
        controller.status.connect(toast.show_status)
    assert not hub.strokes.begin(16, 16)
    assert toast.messages and document.history.labels == ()


def test_each_layer_chip_updates_setting_and_view_setter(make_window, flat_map, monkeypatch, app):
    from test_ui_interface_switch import switch
    window = make_window()
    window.show_document(flat_map)
    assert switch(window, app, "modern") == (True, "")
    # Exercise all renderer-supported chips through their real window bindings.
    window.controllers.session_controller._values["renderer"] = "Direct3D9"
    window.shell.layer_menu.refresh()
    view = window.terrain_view
    calls = {}
    for method in ("set_show_objects", "set_overlay", "set_wireframe", "set_show_particles", "set_show_shadows",
                   "set_show_fog", "set_show_water", "set_post", "set_show_ranges", "set_decals", "set_tracks",
                   "set_zones"):
        monkeypatch.setattr(view, method, lambda *args, name=method: calls.__setitem__(name, args))
    setters = dict(objects="set_show_objects", passability="set_overlay", wireframe="set_wireframe",
                   particles="set_show_particles", shadows="set_show_shadows", fog="set_show_fog",
                   water="set_show_water", heat="set_post", ranges="set_show_ranges",
                   decals="set_decals", tracks="set_tracks", zones="set_zones")
    setters["outside_dim"] = "set_outside_dim_visible"
    monkeypatch.setattr(
        view, setters["outside_dim"],
        lambda visible: calls.__setitem__("set_outside_dim_visible", (visible,)),
        raising=False,
    )
    for key, button in window.shell.layer_menu.items.items():
        before = window.controllers.view.get(key + "_visible")
        if not button.isEnabled():
            assert button.toolTip(), key
            continue
        calls.clear()
        button.trigger()
        assert window.controllers.view.get(key + "_visible") is not before
        assert setters[key] in calls, key

    layers_entry: QAction = window.shell.layer_menu.items["outside_dim"]
    view_entry: QAction = window.outside_dim_action
    assert layers_entry.isChecked() and view_entry.isChecked()
    for checked in (False, True):
        calls.clear()
        view_entry.trigger()
        assert view_entry.isChecked() is checked
        assert layers_entry.isChecked() is checked
        assert calls[setters["outside_dim"]] == (checked,)
        window.settings.sync()
        settings: QSettings = main_window.QSettings("tededit", "tededit")
        assert settings.value(f"view/{OUTSIDE_DIM_SETTING}", type=bool) is checked


@pytest.mark.parametrize("shell", ["legacy", "modern"])
def test_layer_shortcut_commands_reach_the_view(make_window, flat_map, monkeypatch, app, shell):
    # D2/D5/D6: Ctrl+W/I/F run these commands; the flag flips and the 3D view's setter gets it.
    from test_ui_interface_switch import switch
    window = make_window()
    window.show_document(flat_map)
    if shell == "modern":
        assert switch(window, app, "modern") == (True, "")
    else:
        window.view_host.show_workspace("3d")                # Legacy builds its 3D view on first show
        app.processEvents()
    window.controllers.session_controller._values["renderer"] = "Direct3D9"
    view = window.terrain_view
    assert view is not None, window.renderer_failure
    calls = {}
    for method in ("set_wireframe", "set_show_water", "set_show_fog"):
        monkeypatch.setattr(view, method, lambda *args, name=method: calls.__setitem__(name, args))
    for key, setter in (("wireframe", "set_wireframe"), ("water", "set_show_water"), ("fog", "set_show_fog")):
        before = window.controllers.view.get(key + "_visible")
        calls.clear()
        window.controllers.registry.run("view.toggle_" + key)
        app.processEvents()
        assert window.controllers.view.get(key + "_visible") is not before, key
        assert calls[setter][0] is (not before), key


def test_minimap_deferred_delete_cancels_worker_before_late_delivery(hub, app):
    queue, host = Queue(), Host()
    widget = Minimap(hub, host, worker_pool=queue)
    widget.bind(); widget.set_active(True); widget._dispatch()
    cancelled = queue.jobs[0].cancelled
    widget.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert cancelled.is_set()
    queue.finish(app)  # a retired receiver must never install a late image


def test_minimap_unknown_bounds_can_become_available_without_replacement(hub, app):
    queue, host = Queue(), Host()
    widget = Minimap(hub, host, worker_pool=queue)
    document = SimpleNamespace(heights=None, layers=None, light=None, width=0, height=0, kind="land")
    hub.session.set_document("map", document)
    widget.bind(); widget.set_active(True)
    assert widget.snapshot.bounds is None
    document.width = document.height = 3
    hub.session.document_edited.emit("map", document)
    widget._dispatch()
    assert widget.snapshot.bounds == (0, 0, 40, 40)
    assert len(queue.jobs) == 1
    queue.finish(app)
    widget.unbind()


def test_overlay_groups_keep_chip_and_minimap_input_rects_separate(make_window, flat_map, app):
    from test_ui_interface_switch import switch
    window = make_window()
    window.show_document(flat_map)
    assert switch(window, app, "modern") == (True, "")
    window.resize(1024, 768)
    app.processEvents()
    shell = window.shell
    shell.overlays.layout()
    assert not shell.key_hint_strip.geometry().intersects(shell.minimap.geometry())
    # No free-floating chip grid: the camera chips (with the Layers button)
    # are the only group at the view's top edge.
    assert {group.objectName() for group in shell.overlay_groups} == {
        "cameraChips", "keyHintStrip", "minimap", "toastHost", "hintPill"}


def test_overlay_geometry_snaps_to_whole_device_pixels():
    """At 125% a 170 px minimap is 212.5 device px: its native window and its
    own render disagree by a column. Sizes and top-level offsets snap to the
    device step, growing within the maximum or shrinking within the minimum,
    and offsets move inward."""
    from tededit.ui.view_host import ViewportOverlays as overlays
    assert [overlays._device_step(r) for r in (1, 1.25, 1.5, 1.75, 2, 1.1)] == [1, 4, 2, 4, 1, 1]
    assert overlays._snap_length(170, 4, 0, 170) == 168        # at its maximum: shrink
    assert overlays._snap_length(170, 4, 170, 170) == 170      # fixed size: unchanged
    assert overlays._snap_length(41, 4, 0, 10000) == 44         # room to grow
    assert overlays._snap_length(41, 4, 41, 42) == 41           # neither fits: unchanged
    assert overlays._snap_length(41, 1, 0, 100) == 41
    assert overlays._snap_offset(10, 3, 4, -1) == 9 and (3+9) % 4 == 0
    assert overlays._snap_offset(10, 3, 4, 1) == 13 and (3+13) % 4 == 0
    assert overlays._snap_offset(13, 3, 4, 1) == 13
