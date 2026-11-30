"""M3 object gestures: real controllers, orthographic surface, no GPU."""
import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QKeyEvent, QMouseEvent

from editing_helpers import app, object_map, fake_provider
from test_viewport_input import FakeSurface, mouse, mouse_move, wheel
from test_ui_shells import make_window, fake_3d, FakeTerrainView
from tededit.controllers import Controllers
from tededit.session import Session
from tededit.document import MapDocument
from tededit.overlay_style import OverlayStyleName, validate_overlay_style
from tededit.ui.viewport_input import ViewportInput, ObjectOverlays


class ObjectSurface(FakeSurface):
    def __init__(self):
        super().__init__()
        self.hit = None
        self.overlays = ObjectOverlays()
        self.captured = False
        self.hidden_objects = frozenset()
        self.member_company = None   # what the D3D view's member pick would resolve to
        self.members = ()            # (company objectid, position) per drawn member

    def pick_object_at(self, pos): return self.hit if self.hit is not None else self.member_company
    def member_anchors(self): return self.members
    def pick_ground(self, pos): return (pos.x(), pos.y(), 0.)
    def ground_height_at(self, x, y): return 0.
    def project(self, points): return np.asarray(points)[:, :2]
    def set_object_overlays(self, overlays): self.overlays = overlays
    def set_cursor_shape(self, shape): self.cursor = shape
    def grabMouse(self): self.captured = True
    def releaseMouse(self): self.captured = False


class StatusMessages:
    def __init__(self): self.messages = []
    def received(self, level, text): self.messages.append(text)


@pytest.fixture
def rig(app):
    doc = object_map()
    hub = Controllers(Session())
    hub.session.set_document("map", doc)
    hub.objects.provider = fake_provider(doc)
    hub.objects.set("placement_type", hub.objects.provider.choices()[0])
    surface = ObjectSurface()
    router = ViewportInput(surface, hub)
    surface.cycle_placement.connect(hub.objects.cycle_placement)
    router.set_effective_tool("Select")
    yield doc, hub, surface, router
    router.focus_out()


def mode(rig, value):
    _, hub, _, router = rig
    hub.objects.set("mode", value)
    router.set_effective_tool(hub.tool())


def press(rig, x=40, y=60, mods=Qt.NoModifier):
    rig[3].press(mouse(Qt.LeftButton, mods, x, y))


def move(rig, x, y, mods=Qt.NoModifier, buttons=Qt.LeftButton):
    rig[3].move(mouse_move(x, y, buttons, mods))


def release(rig, x=40, y=60, mods=Qt.NoModifier):
    rig[3].release(mouse(Qt.LeftButton, mods, x, y, QMouseEvent.Type.MouseButtonRelease))


def click(rig, x=40, y=60, mods=Qt.NoModifier):
    press(rig, x, y, mods); release(rig, x, y, mods)


def test_drag_moves_selection_one_entry(rig):
    doc, hub, surface, router = rig
    hub.objects.select((11, 12)); surface.hit = 12
    before = {o.objectid: o.position for o in doc.objects}
    press(rig, 60, 60); move(rig, 100, 80, Qt.AltModifier); release(rig, 100, 80, Qt.AltModifier)
    for oid in (11, 12):
        assert doc.object(oid).position == pytest.approx((before[oid][0]+40, before[oid][1]+20, before[oid][2]))
    assert doc.history.entries()[0] == ("Move objects",)
    assert hub.session.selection == (11, 12)


@pytest.mark.parametrize("additive", [False, True])
def test_marquee_selects_visible_inside(rig, additive):
    doc, hub, surface, router = rig
    hub.objects.select((16,)); hub.view.set("faction_filter", frozenset({0}))
    hub.objects.select((15,))
    mods = Qt.ControlModifier if additive else Qt.NoModifier
    press(rig, 30, 40, mods); move(rig, 90, 80, mods)
    assert surface.overlays.marquee == (30, 40, 90, 80)
    release(rig, 90, 80, mods)
    assert hub.session.selection == ((15, 11, 13) if additive else (11, 13))
    assert surface.overlays.marquee is None and not surface.captured
    assert not doc.history.labels


def test_marquee_release_outside_and_focus_loss(rig):
    doc, hub, surface, router = rig
    hub.objects.select((16,))
    press(rig, 100, 100); move(rig, -50, -50); release(rig, -50, -50)
    assert hub.session.selection == (11, 12, 13, 14)
    assert surface.overlays.marquee is None
    original = hub.session.selection
    press(rig, 200, 200); move(rig, 0, 0); router.focus_out()
    assert hub.session.selection == original
    assert surface.overlays == ObjectOverlays() and not surface.captured


def test_double_click_selects_type(rig):
    doc, hub, surface, router = rig
    surface.hit = 12
    router.double_click(mouse(Qt.LeftButton, x=60, y=60, kind=QMouseEvent.Type.MouseButtonDblClick))
    assert hub.session.selection == (11, 13, 12)
    assert not doc.history.labels


# --- G19: company members resolve to their company (Phase 6 M2, P6-D11) ----
# The surface resolves a member hit to the company objectid (the D3D view,
# test_ui_object_overlays.py); the router treats it as any placed pick.

def test_member_pick_selects_company(rig):
    doc, hub, surface, router = rig
    surface.member_company = 12
    click(rig, 60, 60)
    assert hub.session.selection == (12,)
    click(rig, 60, 60, Qt.ControlModifier)
    assert hub.session.selection == ()
    assert not doc.history.labels


def test_marquee_and_double_click_resolve_members(rig):
    doc, hub, surface, router = rig
    # Company 14 stands at (100, 60), outside the marquee; two of its members are inside.
    surface.members = ((14, (50., 70., 0.)), (14, (70., 70., 0.)), (16, (300., 300., 0.)))
    press(rig, 30, 40); move(rig, 90, 80); release(rig, 90, 80)
    assert hub.session.selection == (11, 12, 13, 14)
    surface.hit = None; surface.member_company = 12
    router.double_click(mouse(Qt.LeftButton, x=50, y=70, kind=QMouseEvent.Type.MouseButtonDblClick))
    assert hub.session.selection == (11, 13, 12)
    assert not doc.history.labels


def test_member_pick_ignores_hidden_company_and_replacement(rig):
    doc, hub, surface, router = rig
    hub.view.set("faction_filter", frozenset({0}))   # owner 1 (12, 14, 16) hidden
    surface.member_company = 12
    click(rig, 60, 60)
    assert hub.session.selection == ()
    surface.member_company = None
    surface.members = ((14, (50., 70., 0.)),)
    press(rig, 30, 40); move(rig, 90, 80); release(rig, 90, 80)
    assert hub.session.selection == (11, 13)        # a hidden company's members select nothing
    # A map replacement during a marquee: the shell cancels the gesture; nothing is selected.
    press(rig, 30, 40); move(rig, 90, 80)
    assert surface.overlays.marquee == (30, 40, 90, 80)
    hub.session.set_document("map", object_map(count=2))
    router.focus_out()
    assert surface.overlays.marquee is None and hub.session.selection == ()
    release(rig, 90, 80)
    assert hub.session.selection == ()


def test_gl_and_2d_picks_unchanged_by_members(rig):
    import inspect
    from tededit.ui.map_view import MapView
    from tededit.ui.terrain3d import Terrain3DView
    for cls in (MapView, Terrain3DView):
        assert not hasattr(cls, "member_anchors")
        assert "member" not in inspect.getsource(cls.pick_object_at)
    doc, hub, surface, router = rig
    surface.member_anchors = None    # a surface without members: the marquee as before
    press(rig, 30, 40); move(rig, 90, 80); release(rig, 90, 80)
    assert hub.session.selection == (11, 12, 13)


@pytest.mark.parametrize("value,mods", [("Select", Qt.ShiftModifier), ("Place", Qt.NoModifier)])
def test_shift_ghost_in_select_and_place_in_place_mode(rig, value, mods):
    doc, hub, surface, router = rig
    mode(rig, value); before = doc.preview_bytes
    move(rig, 200, 200, mods, Qt.NoButton)
    assert surface.overlays.ghost[1] == (200, 200, 0)
    assert doc.preview_bytes == before and len(doc.objects) == 6
    click(rig, 200, 200, mods)
    assert len(doc.objects) == 7 and doc.history.entries()[0] == ("Place object",)


def test_ghost_never_in_document_or_saved_bytes(rig, tmp_path):
    doc, hub, surface, router = rig
    hub.objects.select((11,)); hub.objects.set_field("angle_z", 90)
    mode(rig, "Place"); move(rig, 200, 200, buttons=Qt.NoButton); press(rig, 200, 200)
    path = tmp_path / "ghost.ted"; doc.save(path)
    reopened = MapDocument(path)
    assert len(reopened.objects) == 6
    assert reopened.object(11).rotation[2] == pytest.approx(90)
    assert len(doc.history.labels) == 1


class WindowObjectView(FakeTerrainView):
    orbit_changed = Signal(object)
    camera_changed = Signal(object)
    pick_object_at = ObjectSurface.pick_object_at
    pick_ground = ObjectSurface.pick_ground
    ground_height_at = ObjectSurface.ground_height_at
    project = ObjectSurface.project
    set_object_overlays = ObjectSurface.set_object_overlays
    set_cursor_shape = ObjectSurface.set_cursor_shape
    view_size = FakeSurface.view_size
    effective_camera = FakeSurface.effective_camera
    set_hover = FakeSurface.set_hover
    request_frame = FakeSurface.request_frame
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.StrongFocus)
        self._overlay_style: OverlayStyleName = "legacy"
        self.hit = self.member_company = None; self.overlays = ObjectOverlays()
        self._hub = Controllers(Session())
        self.input = ViewportInput(self, self._hub)

    @property
    def overlay_style(self) -> OverlayStyleName:
        return self._overlay_style

    def set_overlay_style(self, name: str) -> None:
        self._overlay_style = validate_overlay_style(name)

    def set_tool(self, tool):
        self.tool = tool; self.input.set_effective_tool(tool)
    def cancel_gestures(self): self.input.cancel()
    def expect_first_present(self):
        from tededit.ui.timers import call_later
        call_later(0, self, self._presented)
    def _presented(self):
        from time import perf_counter
        self.first_presented.emit(perf_counter())


def test_save_map_and_swap_cancel_placement(make_window, monkeypatch, tmp_path, app):
    from tededit.ui import main_window
    monkeypatch.setattr(main_window, "create_terrain_view", WindowObjectView)
    window = make_window(); doc = object_map(); window.show_document(doc)
    hub = window.controllers
    hub.objects.provider = fake_provider(doc)
    hub.objects.set("placement_type", hub.objects.provider.choices()[0])
    hub.objects.select((11,)); hub.objects.set_field("angle_z", 90)
    window.view_host.show_workspace("3d")
    view = window.terrain_view
    # The router is driven directly; real save/shell transactions own cancellation.
    monkeypatch.setattr(view.input, "_focused", lambda: True)
    for action in ("save", "swap", "digit"):
        hub.objects.set("mode", "Place"); window._sync_terrain_tool()
        view.input.move(mouse_move(200, 200, Qt.NoButton))
        view.input.press(mouse(Qt.LeftButton, x=200, y=200))
        assert hub.objects.placement.pressed is not None
        if action == "save": assert window.save_map(path=tmp_path / "saved.ted")
        elif action == "swap":
            from test_thumbnail_worker import wait_until
            assert window.interface_switcher.request("modern")
            wait_until(lambda: window.interface_switcher.pending is None)
            assert window.shell.name == "modern"
            assert view.overlays == ObjectOverlays()
            assert window.interface_switcher.request("legacy")
            wait_until(lambda: window.interface_switcher.pending is None)
        else:
            from PySide6.QtTest import QTest
            window.view_host.show_workspace("3d")
            window.activateWindow()
            view.setFocus(); app.processEvents()
            from test_thumbnail_worker import wait_until
            wait_until(lambda: window.command_actions["rail.1"].isEnabled(), timeout=1000)
            assert view.hasFocus() and window.command_actions["rail.1"].isEnabled(), (
                view.isVisible(), window.view_host.three_d_active(), view.suspended)
            QTest.keyClick(view, Qt.Key_1)
            assert hub.tool() not in ("Select", "Place")
        assert hub.objects.placement.pressed is None
        assert view.overlays == ObjectOverlays() and not view.input.active()
        assert doc.history.entries()[0] == ("Edit Z Angle",)
    assert len(MapDocument(tmp_path / "saved.ted").objects) == 6


def test_mode_change_cancels_placement_scatter_drag(rig):
    doc, hub, surface, router = rig
    before = doc.preview_bytes
    mode(rig, "Place"); press(rig); mode(rig, "Scatter")
    assert not router.active() and not surface.captured
    press(rig, 200, 200); assert router.scatter_timer.isActive()
    mode(rig, "Ruler")
    assert doc.preview_bytes == before and not doc.history.labels
    assert not router.scatter_timer.isActive()
    click(rig); mode(rig, "Select")
    assert hub.objects.ruler.start is None
    hub.objects.select((11,)); surface.hit = 11
    press(rig); move(rig, 80, 80); mode(rig, "Eyedropper")
    assert doc.preview_bytes == before and not doc.history.labels
    assert not router.active() and surface.overlays == ObjectOverlays()


def test_shift_wheel_cycles_add_list_without_zoom(rig):
    doc, hub, surface, router = rig
    choices = hub.objects.provider.choices()
    hub.objects.set("add_list", tuple(choices[:2])); mode(rig, "Place")
    before = surface.camera.distance
    router.wheel(wheel(120, Qt.ShiftModifier))
    assert hub.objects.get("placement_type") == choices[1]
    assert surface.camera.distance == before


def test_eyedropper_cursor_and_return(rig):
    doc, hub, surface, router = rig
    from tededit.ui.viewport_input import eyedropper_cursor
    mode(rig, "Eyedropper"); move(rig, 20, 20, buttons=Qt.NoButton)
    assert surface.cursor is eyedropper_cursor(empty=True)          # drawn, with the slash (A14)
    surface.hit = 14; move(rig, 20, 20, buttons=Qt.NoButton)
    assert surface.cursor is eyedropper_cursor(empty=False)
    click(rig, mods=Qt.ControlModifier)
    assert hub.objects.get("mode") == "Eyedropper"
    click(rig)
    assert hub.objects.get("mode") == "Select"
    assert hub.objects.get("placement_type").type_crc == doc.object(14).type_crc


def test_scatter_timer_ticks_through_router(rig, monkeypatch):
    import tededit.ui.viewport_input as module
    import tededit.controllers.objects as objects
    doc, hub, surface, router = rig
    clock = [0.]
    monkeypatch.setattr(module, "monotonic", lambda: clock[0])
    monkeypatch.setattr(objects, "monotonic", lambda: clock[0])
    monkeypatch.setattr("tededit.ui.viewport_input.monotonic", lambda: clock[0])
    mode(rig, "Scatter"); press(rig, 300, 300)
    before = doc.preview_bytes
    for count, clock[0] in enumerate((.8, 1.6, 2.4), 2):
        router._scatter_tick()
        assert doc.preview_bytes == before and len(doc.objects) == 6
        assert len(surface.overlays.scatter_ghosts) == count
        assert surface.overlays.scatter_ghosts == hub.objects.scatter_ghosts
        assert not doc.history.labels and doc.history.stroke is None
    release(rig, 300, 300)
    assert len(doc.objects) == 10
    assert doc.history.entries()[0] == ("Scatter objects",)
    assert not router.scatter_timer.isActive()
    assert not surface.overlays.scatter_ghosts


def test_ruler_clicks_update_status(rig):
    doc, hub, surface, router = rig
    record = StatusMessages(); hub.objects.status.connect(record.received)
    mode(rig, "Ruler"); click(rig, 0, 0); move(rig, 60, 80, buttons=Qt.NoButton); click(rig, 60, 80)
    assert record.messages[-1] == "Ruler: 100.00 (2D 100.00) · 5.00 cells"
    assert surface.overlays.ruler == ((0., 0., 0.), (60., 80., 0.))
    assert not doc.history.labels and not doc.dirty


def test_pointer_leave_and_type_change_clear_placement(rig):
    doc, hub, surface, router = rig
    mode(rig, "Place"); move(rig, 200, 200, buttons=Qt.NoButton)
    assert surface.overlays.ghost is not None
    router.leave()
    assert surface.overlays.ghost is None and hub.objects.placement.ghost is None
    press(rig, 200, 200)
    choices = hub.objects.provider.choices()
    hub.objects.set("placement_type", choices[1])
    assert hub.objects.placement.pressed is None and not router.active()
    assert surface.overlays == ObjectOverlays() and not doc.history.labels


def test_navigation_press_cancels_open_placement(rig):
    doc, hub, surface, router = rig
    mode(rig, "Place"); press(rig, 200, 200)
    router.press(mouse(Qt.RightButton, x=200, y=200))
    router.release(mouse(Qt.RightButton, x=200, y=200, kind=QMouseEvent.Type.MouseButtonRelease))
    assert len(doc.objects) == 6 and not doc.history.labels
    assert hub.objects.placement.pressed is None and not router.active()


@pytest.mark.parametrize("gesture", ["place", "line", "scatter", "drag"])
@pytest.mark.parametrize("outside", [False, True])
def test_3d_release_through_mouse_grabber_closes_gestures(app, monkeypatch, gesture, outside):
    from PySide6.QtWidgets import QApplication, QWidget
    from tededit.ui.d3d_view import D3DTerrainView
    import tededit.controllers.objects as objects
    doc = object_map()
    hub = Controllers(Session()); hub.session.set_document("map", doc)
    hub.objects.provider = fake_provider(doc)
    hub.objects.set("placement_type", hub.objects.provider.choices()[0])
    view = D3DTerrainView()
    # Exercise the production QWidget event handlers/capture, with CPU-only
    # picking and no native device in an offscreen test.
    monkeypatch.setattr(view, "_start_renderer", lambda: None)
    monkeypatch.setattr(view, "pick_ground", lambda pos: None if pos.x() < 0 else (pos.x(), pos.y(), 0.))
    monkeypatch.setattr(view, "pick_object_at", lambda pos: 11 if gesture == "drag" else None)
    clock = [0.]
    monkeypatch.setattr(objects, "monotonic", lambda: clock[0])
    monkeypatch.setattr("tededit.ui.viewport_input.monotonic", lambda: clock[0])
    view.resize(800, 600); view.set_model(doc.to_model()); view.set_document(doc)
    view.input.bind_controllers(hub)
    hub.objects.set("mode", {"place": "Place", "line": "Place", "scatter": "Scatter", "drag": "Select"}[gesture])
    view.set_tool(hub.tool())
    view.show(); view.activateWindow(); view.setFocus(); app.processEvents()
    if gesture == "drag": hub.objects.select((11,))
    mods = Qt.ControlModifier | Qt.ShiftModifier if gesture == "line" else Qt.NoModifier
    try:
        QApplication.sendEvent(view, mouse(Qt.LeftButton, mods, 40, 60))
        assert QWidget.mouseGrabber() is view
        QApplication.sendEvent(QWidget.mouseGrabber(), mouse_move(140, 100, mods=mods))
        if gesture == "scatter":
            assert view.input.scatter_timer.isActive()
            clock[0] = .8; view.input._scatter_tick()
        line_count = len(view._object_overlays.line_preview)
        point = (-30, -30) if outside else (140, 100)
        event = mouse(Qt.LeftButton, mods, *point, QMouseEvent.Type.MouseButtonRelease)
        QApplication.sendEvent(QWidget.mouseGrabber(), event)
        assert doc.history.labels == ({"place": "Place object", "line": "Place line",
            "scatter": "Scatter objects", "drag": "Move objects"}[gesture],)
        assert len(doc.objects) == (6+line_count if gesture == "line" else
                                    7 if gesture == "place" else 8 if gesture == "scatter" else 6)
        if gesture == "drag": assert doc.object(11).position[:2] == (140., 100.)
        state = (doc.preview_bytes, doc.history.entries())
        QApplication.sendEvent(view, event)
        assert (doc.preview_bytes, doc.history.entries()) == state
        assert QWidget.mouseGrabber() is None and not view.input.active()
        assert not view.input.scatter_timer.isActive() and not view.input.hold_timer.isActive()
        assert not view.input.arrow_timer.isActive() and doc.history.stroke is None
        assert hub.objects.scatter is None and hub.objects.placement.pressed is None
        assert hub.objects._drag_origin is None
        assert view._object_overlays == ObjectOverlays() and not view._drag_preview
    finally:
        view.close(); view.deleteLater(); app.processEvents()


@pytest.mark.parametrize("commit", ["return", "refused", "unchanged"])
def test_noop_drag_keeps_redo(rig, monkeypatch, commit):
    from tededit import kernel
    doc, hub, surface, router = rig
    hub.objects.select((11,)); surface.hit = 11
    hub.objects.rotate_object(11, 90)
    assert doc.undo()
    before = doc.preview_bytes
    entries = doc.history.entries()
    preview = {}
    monkeypatch.setattr(surface, "set_object_drag_preview", lambda positions: preview.update(positions), raising=False)
    press(rig); move(rig, 100, 100)
    assert doc.history.stroke is None and doc.can_redo
    if commit == "refused":
        def refuse(*args, **kwargs):
            raise kernel.WriteRefusal("test-refusal", "Refused drag")
        monkeypatch.setattr(kernel, "stage_object_operations", refuse)
        end = (100, 100)
    elif commit == "unchanged":
        # The writer may accept an intent while finding no byte changes.
        monkeypatch.setattr(kernel, "stage_object_operations", lambda data, ops: data)
        end = (100, 100)
    else:
        move(rig, 40, 60)
        assert preview[11] == doc.object(11).position
        end = (40, 60)
    release(rig, *end)
    assert doc.preview_bytes == before and doc.object(11).position == (40., 60., 0.)
    assert doc.history.entries() == entries and doc.history.stroke is None
    assert not router.active() and not surface.captured
    assert surface.overlays == ObjectOverlays()
    assert doc.redo() and doc.object(11).rotation[2] == pytest.approx(90)


@pytest.mark.parametrize("kind", ["land", "space"])
@pytest.mark.parametrize("snap", [False, True])
@pytest.mark.parametrize("alt_moves", [(False, True, True), (True, False, False), (True, True, True)],
                         ids=["alt-pressed", "alt-released", "alt-throughout"])
def test_mid_drag_alt_toggle_matches_per_move_commit(app, monkeypatch, space_object_fields, kind, snap, alt_moves):
    import inspect
    from tededit import kernel
    from tededit.terrain import sample_height
    actual, expected = object_map(kind), object_map(kind)
    for doc in (actual, expected):
        if kind == "land":
            yy, xx = np.indices(doc.heights.shape)
            doc.heights[:] = xx*27 + yy*13
    old = Controllers(Session()); old.session.set_document("map", expected)
    old.objects.set("cell_snap", snap); old.objects.select((11, 12))
    steps = tuple(zip(((100, 80), (140, 100), (180, 120)), alt_moves))
    old.objects.begin_drag(3, 3)
    for (x, y), alt in steps:
        old.objects.move_drag(x/20, y/20, alt)
    old.objects.end_drag(); expected.end_stroke()
    wanted = {oid: expected.object(oid).position for oid in (11, 12)}

    hub = Controllers(Session()); hub.session.set_document("map", actual)
    hub.objects.set("cell_snap", snap); hub.objects.select((11, 12))
    surface = ObjectSurface(); surface.hit = 12
    heights = actual.to_model().heights
    monkeypatch.setattr(surface, "ground_height_at", lambda x, y: sample_height(heights, x, y), raising=False)
    previews = {}
    monkeypatch.setattr(surface, "set_object_drag_preview", lambda positions: previews.update(positions), raising=False)
    router = ViewportInput(surface, hub); router.set_effective_tool("Select")
    test_rig = actual, hub, surface, router
    press(test_rig, 60, 60)
    before = actual.preview_bytes
    calls = []
    def forbidden(*args, **kwargs):
        calls.append(True)
        raise AssertionError("kernel call during motion")
    try:
        with monkeypatch.context() as motion:
            for name, value in vars(kernel).items():
                if inspect.isfunction(value) and value.__module__ == kernel.__name__:
                    motion.setattr(kernel, name, forbidden)
            for (x, y), alt in steps:
                move(test_rig, x, y, Qt.AltModifier if alt else Qt.NoModifier)
        assert not calls and actual.preview_bytes == before and not actual.history.labels
        assert previews == wanted
        release(test_rig, 180, 120, Qt.AltModifier if alt_moves[-1] else Qt.NoModifier)
        assert {oid: actual.object(oid).position for oid in wanted} == wanted
        assert actual.history.labels == ("Move objects",)
    finally:
        router.focus_out()


@pytest.mark.parametrize("button", [Qt.RightButton, Qt.MiddleButton])
@pytest.mark.parametrize("gesture", ["scatter", "place", "line", "drag"])
def test_3d_navigation_cancels_object_gesture(rig, monkeypatch, button, gesture):
    doc, hub, surface, router = rig
    monkeypatch.setattr("tededit.controllers.objects.monotonic", lambda: 0.)
    monkeypatch.setattr("tededit.ui.viewport_input.monotonic", lambda: 10.)
    mode(rig, "Scatter" if gesture == "scatter" else "Select" if gesture == "drag" else "Place")
    if gesture == "drag":
        hub.objects.select((11,)); surface.hit = 11
    mods = Qt.ControlModifier | Qt.ShiftModifier if gesture == "line" else Qt.NoModifier
    before = (doc.preview_bytes, doc.history.entries(), tuple(doc.pending_operations))
    press(rig, 240, 240, mods); move(rig, 340, 240, mods)
    assert router.active() and surface.captured
    router.press(mouse(button, x=400, y=400))
    assert not surface.captured and not router.scatter_timer.isActive()
    assert hub.objects.scatter is None and hub.objects.placement.pressed is None
    assert hub.objects._drag_origin is None and surface.overlays == ObjectOverlays()
    router._scatter_tick()
    release(rig, 340, 240)
    router.release(mouse(button, x=400, y=400, kind=QMouseEvent.Type.MouseButtonRelease))
    assert not router.active() and not router.hold_timer.isActive()
    assert len(doc.objects) == 6 and doc.history.stroke is None
    assert (doc.preview_bytes, doc.history.entries(), tuple(doc.pending_operations)) == before


@pytest.mark.parametrize("end_x", [590., 580.], ids=["straddle_bound", "touch_bound"])
def test_3d_space_group_drag_preserves_m3_bounds(app, monkeypatch, space_object_fields, end_x):
    doc, expected = object_map("space"), object_map("space")
    for document in (doc, expected):
        document.move_objects({11: (550., 60.), 12: (570., 60.)}, keep_z=True)
        monkeypatch.setattr(document, "playable_bounds", lambda: ((-200., -160.), (600., 480.)))
    old = Controllers(Session()); old.session.set_document("map", expected)
    old.objects.select((11, 12)); old.objects.begin_drag(550/20, 60/20)
    old.objects.move_drag(end_x/20, 60/20, False)
    old.objects.end_drag(); expected.end_stroke()
    wanted = {oid: expected.object(oid).position for oid in (11, 12)}
    assert wanted == {11: (end_x, 60., 0.), 12: (end_x+20, 60., 5.)}

    hub = Controllers(Session()); hub.session.set_document("map", doc)
    hub.objects.select((11, 12))
    surface = ObjectSurface(); surface.hit = 11
    preview = {}
    monkeypatch.setattr(surface, "set_object_drag_preview", lambda positions: preview.update(positions), raising=False)
    router = ViewportInput(surface, hub); router.set_effective_tool("Select")
    test_rig = doc, hub, surface, router
    before = doc.preview_bytes
    try:
        press(test_rig, 550, 60); move(test_rig, end_x, 60)
        assert preview == wanted and doc.preview_bytes == before
        release(test_rig, end_x, 60)
        assert {oid: doc.object(oid).position for oid in wanted} == wanted
        assert doc.history.labels == ("Move objects", "Move objects")
    finally:
        router.focus_out()
