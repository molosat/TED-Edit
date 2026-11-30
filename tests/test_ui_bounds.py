"""The playable bounds in 2D and their edge handles (Phase 8 X6, Decisions
5-9): the 2D rectangle, Drag playable bounds through the shared router in
2D, the native 3D view and any surface (the GL view's), one undo entry per
drag, the clamp, and every way a drag ends without a write."""

import os
from collections.abc import Iterator
from dataclasses import replace

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QToolBar

from tededit import bounds_edit, fields, overlay_style, terrain_surface
from tededit.controllers import Controllers
from tededit.d3d import overlays as d3d_overlays
from tededit.d3d.camera import EditorCamera
from tededit.model import MapModel
from tededit.object_layers import UserLayer
from tededit.overlay_shapes import TOOL_GUIDE_LIFT_WORLD, bounds_handle_points
from tededit.session import Session
from tededit.ui import viewport_input
from tededit.ui.main_window import MainWindow
from tededit.ui.terrain3d import Terrain3DView
from tededit.ui.viewport_input import ViewportInput
from editing_helpers import app, fake_3d, layered, make_window, mirror_map, object_map  # noqa: F401
from toolbar_assertions import assert_modern_has_no_toolbars
from test_viewport_objects import ObjectSurface, move, press, release
from test_ui_shaping import shape_window, shell  # noqa: F401

RECT = ((100.0, 100.0), (500.0, 500.0))


@pytest.fixture
def rig(app, tmp_path):
    """The shared router on a surface whose pixels are world units (the
    router every view uses; the GL view's case)."""
    doc = mirror_map(tmp_path, bounds=RECT)
    hub = Controllers(Session())
    hub.session.set_document("map", doc)
    surface = ObjectSurface()
    router = ViewportInput(surface, hub)
    router.set_effective_tool("Select")
    yield doc, hub, surface, router
    router.focus_out()


def handles_on(hub):
    assert hub.bounds.set("handles", True)
    hub.bounds.prepare()          # the idle callback


def hover(rig, x, y):
    move(rig, x, y, buttons=Qt.NoButton)


def drag(rig, start, end):
    hover(rig, *start)
    press(rig, *start)
    move(rig, *end)
    release(rig, *end)


@pytest.fixture
def flat_map(tmp_path):
    """shape_window's document (its fallback fixture name)."""
    return mirror_map(tmp_path, bounds=RECT)


def test_2d_rectangle_drawn_for_land_and_space(make_window, app, tmp_path):
    window = make_window()
    doc = mirror_map(tmp_path, bounds=RECT)
    window.show_document(doc)
    item = window.view._bounds_item
    assert item is not None and item.isVisible() and item.zValue() == 19
    assert item.rect().getCoords() == pytest.approx((5.0, -25.0, 25.0, -5.0))
    assert item.acceptedMouseButtons() == Qt.MouseButton.NoButton
    assert doc.set_playable_bounds(((100.0, 100.0), (560.0, 500.0)))
    assert item.rect().getCoords() == pytest.approx((5.0, -25.0, 28.0, -5.0))
    assert doc.undo()
    assert window.view._bounds_item.rect().getCoords() == pytest.approx((5.0, -25.0, 25.0, -5.0))
    space = object_map("space")
    window.show_document(space)
    item = window.view._bounds_item
    assert item.isVisible() and item.rect().getCoords() == pytest.approx((-230.0, -230.0, 230.0, 230.0))
    assert window.view.space_boundary is not None
    assert window.view.space_boundary.rect().getCoords() == pytest.approx((-250.0, -250.0, 250.0, 250.0))


def test_handles_off_leaves_select_unchanged(rig):
    doc, hub, surface, router = rig
    hover(rig, 100, 300)
    assert hub.bounds.hover_edge is None
    press(rig, 100, 300)
    move(rig, 200, 400)
    assert surface.overlays.marquee is not None
    release(rig, 200, 400)
    assert not doc.can_undo and doc.playable_bounds() == RECT
    entry = next(g for g in hub.registry.gestures() if g.id == "bounds.edge")
    assert not hub.registry._gesture_available(entry)


def test_drag_left_edge_one_entry_gl(rig):
    doc, hub, surface, router = rig
    handles_on(hub)
    hover(rig, 104, 300)
    assert hub.bounds.hover_edge == "left" and surface.cursor == Qt.SizeHorCursor
    hover(rig, 300, 497)
    assert hub.bounds.hover_edge == "top" and surface.cursor == Qt.SizeVerCursor
    drag(rig, (104, 300), (160, 310))
    assert doc.history.entries()[0] == ("Playable bounds",)
    assert doc.playable_bounds() == ((160.0, 100.0), (500.0, 500.0))
    assert hub.bounds.draft is None and not hub.bounds.dragging()


def test_modern_bounds_release_outside_clears_hover(rig: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    doc, hub, surface, router = rig
    monkeypatch.setattr(ObjectSurface, "overlay_style", "modern")
    monkeypatch.setattr(surface, "view_size", lambda: (114, 600))
    handles_on(hub)
    drag(rig, (100, 220), (120, 220))
    assert doc.playable_bounds() == ((120.0, 100.0), (500.0, 500.0))
    assert hub.bounds.draft is None and router._bounds_action is None
    assert hub.bounds.hover_edge is None


@pytest.fixture
def modern_bounds_view(rig: tuple) -> Iterator[Terrain3DView]:
    doc, hub, _surface, _router = rig
    view = Terrain3DView()
    view.resize(800, 600)
    view.set_model(doc.to_model())
    view.set_overlay_style("modern")
    view.input.bind_controllers(hub)
    view.input.set_effective_tool("Select")
    handles_on(hub)
    try:
        yield view
    finally:
        view.close()


def test_modern_bounds_whole_edge_is_pickable_only_within_clip_depth(modern_bounds_view: Terrain3DView) -> None:
    view = modern_bounds_view
    edge_x, sample_y = 100.0, 220.0
    camera = EditorCamera((edge_x, sample_y, 0), 89, 0, 700, far=1000)
    view.camera = camera
    pointer = QPointF(*view.project([(edge_x, sample_y, view.ground_height_at(edge_x, sample_y))])[0])
    assert view.input._bounds_hover(pointer) == "left"
    view.camera = replace(camera, far=200)
    assert not len(view.object_overlay_screen_rows(*view.view_size(), 1.0))
    assert view.input._bounds_hover(pointer) is None


def test_modern_bounds_hover_batches_projection_and_depth_crossings(
    modern_bounds_view: Terrain3DView, monkeypatch: pytest.MonkeyPatch,
) -> None:
    view = modern_bounds_view
    view.camera = EditorCamera((300, 300, 0), 45, 0, 700, far=700)
    sampled: list[int] = []
    projected: list[np.ndarray] = []
    clipped: list[int] = []
    heights_at = terrain_surface.Surface.heights_at
    project_points = viewport_input.project_points
    clip_segments = overlay_style._clip_segments_to_frustum

    def sample(surface: terrain_surface.Surface, heights: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        sampled.append(len(x))
        return heights_at(surface, heights, x, y)

    def project(world: np.ndarray, view_matrix: np.ndarray, projection: np.ndarray,
                width: int, height: int) -> overlay_style.ProjectedPoints:
        projected.append(world)
        return project_points(world, view_matrix, projection, width, height)

    def clip(starts: np.ndarray, ends: np.ndarray, width: int, height: int,
             margin: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        depth = overlay_style.CLIP_DEPTH_COLUMN
        w = overlay_style.CLIP_W_COLUMN
        start_inside: np.ndarray = (starts[:, w] > 0) & (starts[:, depth] >= 0) & (starts[:, depth] <= starts[:, w])
        end_inside: np.ndarray = (ends[:, w] > 0) & (ends[:, depth] >= 0) & (ends[:, depth] <= ends[:, w])
        assert (start_inside ^ end_inside).all()
        clipped.append(len(starts))
        return clip_segments(starts, ends, width, height, margin)

    monkeypatch.setattr(terrain_surface.Surface, "heights_at", sample)
    monkeypatch.setattr(viewport_input, "project_points", project)
    monkeypatch.setattr(overlay_style, "_clip_segments_to_frustum", clip)

    pointer = QPointF()
    assert view.input._bounds_hover(pointer) is None
    assert len(projected) == 1
    assert sampled == [len(projected[0])]
    assert set(bounds_handle_points(RECT)) <= {tuple(point[:2]) for point in projected[0]}
    crossing_count, = clipped
    assert crossing_count > 1
    assert view.input._bounds_hover(pointer) is None
    assert len(projected) == 2 and projected[1] is projected[0]
    assert sampled == [len(projected[0])]
    assert clipped == [crossing_count, crossing_count]


def test_modern_bounds_hover_follows_in_place_height_edit(modern_bounds_view: Terrain3DView) -> None:
    view = modern_bounds_view
    model: MapModel = view._model
    edge_x, sample_y = 100.0, 200.0
    view.camera = EditorCamera((edge_x, sample_y, 0), 45, 0, 700)

    def edge_pixel() -> QPointF:
        height: float = view.ground_height_at(edge_x, sample_y) + TOOL_GUIDE_LIFT_WORLD
        return QPointF(*view.project([(edge_x, sample_y, height)])[0])

    before: QPointF = edge_pixel()
    assert view.input._bounds_hover(before) == "left"
    edge_column: int = int(edge_x / terrain_surface.CELL)
    model.heights[:, edge_column] += 180
    view.set_model(model)
    assert view.input._bounds_hover(before) is None
    assert view.input._bounds_hover(edge_pixel()) == "left"


def test_drag_left_edge_one_entry_2d(make_window, app, tmp_path):
    from test_ui_objects_2d import pixel
    window = make_window()
    doc = mirror_map(tmp_path, bounds=RECT)
    window.show_document(doc)
    window.view_host.show_workspace("2d")
    hub = window.controllers
    hub.session_controller.set("tool", "Select")
    window.view.fit()
    app.processEvents()
    handles_on(hub)
    view = window.view
    start, end = QPointF(pixel(view, 100, 300)), QPointF(pixel(view, 160, 300))
    QTest.mouseMove(view.viewport(), start.toPoint())
    QApplication.sendEvent(view.viewport(), QMouseEvent(QMouseEvent.Type.MouseMove, start, start, Qt.NoButton,
                                                        Qt.NoButton, Qt.NoModifier))
    assert hub.bounds.hover_edge == "left"
    assert view.viewport().cursor().shape() == Qt.SizeHorCursor or view.cursor().shape() == Qt.SizeHorCursor
    QTest.mousePress(view.viewport(), Qt.LeftButton, Qt.NoModifier, start.toPoint())
    QApplication.sendEvent(view.viewport(), QMouseEvent(QMouseEvent.Type.MouseMove, end, end, Qt.NoButton,
                                                        Qt.LeftButton, Qt.NoModifier))
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, Qt.NoModifier, end.toPoint())
    assert doc.history.entries()[0] == ("Playable bounds",)
    assert doc.playable_bounds()[0][0] == 160.0
    assert view._bounds_item.rect().left() == pytest.approx(8.0)


def send_move(widget, point, buttons):
    point = QPointF(point)
    QApplication.sendEvent(widget, QMouseEvent(QMouseEvent.Type.MouseMove, point, point, Qt.NoButton, buttons,
                                               Qt.NoModifier))


def test_drag_left_edge_one_entry_d3d(shape_window, monkeypatch):
    from PySide6.QtCore import QPoint
    window = shape_window
    hub = window.controllers
    hub.session_controller.set("tool", "Select")
    handles_on(hub)
    view = window.terrain_view
    x, y = view.project(np.array([(100.0, 320.0, view.ground_height_at(100.0, 320.0))]))[0]
    at = QPoint(round(float(x)), round(float(y)))
    target = {"xy": (100.0, 320.0)}          # the press picks the edge; the move travels 60 units
    monkeypatch.setattr(view, "pick_ground_plane", lambda pos: target["xy"] and (*target["xy"], 0.0),
                        raising=False)
    monkeypatch.setattr(view, "pick_ground", lambda pos: target["xy"] and (*target["xy"], 0.0))
    send_move(view, at, Qt.NoButton)
    assert hub.bounds.hover_edge == "left" and view.cursor().shape() == Qt.SizeHorCursor
    QTest.mousePress(view, Qt.LeftButton, Qt.NoModifier, at)
    assert hub.bounds.dragging()
    target["xy"] = (160.0, 320.0)
    send_move(view, at + QPoint(30, 0), Qt.LeftButton)
    assert hub.bounds.draft[0][0] == 160.0
    # Over the sky: the last draft stands, and the release commits it.
    target["xy"] = None
    send_move(view, QPoint(5, 5), Qt.LeftButton)
    assert hub.bounds.draft[0][0] == 160.0
    QTest.mouseRelease(view, Qt.LeftButton, Qt.NoModifier, QPoint(5, 5))
    doc = window.document
    assert doc.history.entries()[0] == ("Playable bounds",)
    assert doc.playable_bounds()[0][0] == 160.0


def test_drag_past_the_opposite_edge_is_clamped_and_ringed_from_the_clamp(rig):
    doc, hub, surface, router = rig
    handles_on(hub)
    hover(rig, 500, 300)
    press(rig, 500, 300)
    move(rig, -400, 300)
    draft = hub.bounds.draft
    assert draft == ((100.0, 100.0), (120.0, 500.0))
    positions = np.array([o.position[:2] for o in doc.objects])
    expected = tuple(map(tuple, positions[bounds_edit.outside(positions, draft)].tolist()))
    assert hub.bounds.overlay().outside == expected and len(expected) >= 3
    assert surface_bounds(router) == hub.bounds.overlay()
    release(rig, -400, 300)
    assert doc.playable_bounds() == ((100.0, 100.0), (120.0, 500.0))


def surface_bounds(router):
    return router._feature_overlays.bounds


def test_spin_draft_commits_before_the_drag(make_window, app, tmp_path):
    from test_ui_objects_2d import pixel
    window = make_window()
    window.show()
    doc = mirror_map(tmp_path, bounds=RECT)
    window.show_document(doc)
    window.view_host.show_workspace("2d")
    hub = window.controllers
    hub.session_controller.set("tool", "Select")
    window.view.fit()
    dock = window.settings_dock
    dock.show()
    editor = dock.editors["map.playable_min"]
    tabs = editor.parent()
    while tabs is not None and not hasattr(tabs, "setCurrentWidget"):
        tabs = tabs.parent()
    page = editor
    while tabs is not None and page.parent() is not None and tabs.indexOf(page) < 0:
        page = page.parent()
    if tabs is not None:
        tabs.setCurrentWidget(page)
    app.processEvents()
    handles_on(hub)
    spin = editor.spins[0]
    window.activateWindow()
    spin.setFocus(Qt.FocusReason.MouseFocusReason)
    app.processEvents()
    assert spin.hasFocus()
    spin.selectAll()
    QTest.keyClicks(spin, "140")
    assert doc.playable_bounds() == RECT                 # a draft: not committed yet
    view = window.view
    start = pixel(view, 140, 300)
    QApplication.sendEvent(view.viewport(), QMouseEvent(QMouseEvent.Type.MouseMove, QPointF(start), QPointF(start),
                                                        Qt.NoButton, Qt.NoButton, Qt.NoModifier))
    QTest.mousePress(view.viewport(), Qt.LeftButton, Qt.NoModifier, start)
    app.processEvents()
    assert doc.playable_bounds()[0][0] == 140.0          # the focus change committed the spin
    assert hub.bounds.dragging() and hub.bounds.edge == "left"
    end = QPointF(pixel(view, 180, 300))
    QApplication.sendEvent(view.viewport(), QMouseEvent(QMouseEvent.Type.MouseMove, end, end, Qt.NoButton,
                                                        Qt.LeftButton, Qt.NoModifier))
    assert hub.bounds.draft[0][0] == 180.0
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, Qt.NoModifier, end.toPoint())
    assert doc.history.entries()[0][-2:] == ("Set map.playable_min", "Playable bounds")
    assert doc.playable_bounds()[0][0] == 180.0


def test_esc_focus_loss_mode_off_and_undo(rig):
    from PySide6.QtGui import QKeyEvent
    doc, hub, surface, router = rig
    handles_on(hub)
    for end in ("esc", "focus", "off", "tool"):
        if not hub.bounds.get("handles"):
            handles_on(hub)
        hover(rig, 100, 300)
        press(rig, 100, 300)
        move(rig, 200, 300)
        assert hub.bounds.dragging()
        if end == "esc":
            router.key_press(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key_Escape, Qt.NoModifier))
        elif end == "focus":
            router.focus_out()
        elif end == "off":
            hub.bounds.set("handles", False)
        else:
            hub.session_controller.set("tool", "Raise")
            hub.session_controller.set("tool", "Select")
            router.set_effective_tool("Select")
        assert not hub.bounds.dragging() and router._bounds_action is None, end
        release(rig, 200, 300)
        assert not doc.can_undo and doc.playable_bounds() == RECT and not doc.dirty, end
    # Undo mid-drag cancels the drag and undoes the previous entry only.
    handles_on(hub)
    drag(rig, (500, 300), (520, 300))
    assert doc.playable_bounds()[1][0] == 520.0
    hover(rig, 100, 300)
    press(rig, 100, 300)
    move(rig, 200, 300)
    assert hub.registry.run("edit.undo")
    assert not hub.bounds.dragging() and router._bounds_action is None
    release(rig, 200, 300)
    assert doc.playable_bounds() == RECT and not doc.can_undo


def test_unchanged_release_writes_nothing(rig):
    doc, hub, surface, router = rig
    handles_on(hub)
    drag(rig, (100, 300), (104, 300))
    assert not doc.can_undo and doc.playable_bounds() == RECT


def test_handles_disabled_with_reasons(rig, monkeypatch, tmp_path):
    doc, hub, surface, router = rig
    state = hub.bounds.applicability("handles")
    assert state.enabled
    monkeypatch.setattr(type(doc), "settings_editable", property(lambda self: False))
    assert hub.bounds.applicability("handles").reason == "Settings editing is unavailable on this map"
    assert hub.registry.state("bounds.toggle").reason == "Settings editing is unavailable on this map"
    monkeypatch.undo()
    other = mirror_map(tmp_path, bounds=RECT, name="scalar.ted")
    real = fields.read_value
    monkeypatch.setattr(fields, "read_value", lambda d, name, target=None:
                        {"form": "scalar", "value": 3} if name == "map.playable_min" else real(d, name, target))
    hub.session.set_document("map", other)
    hub.bounds.prepare()
    reason = hub.bounds.applicability("handles").reason
    assert "cannot drag" in reason and hub.registry.state("bounds.toggle").reason == reason
    assert not hub.bounds.set("handles", True) or not hub.bounds.active()
    empty = Controllers(Session())
    assert empty.bounds.applicability("handles").reason == "Open a map"


def test_no_field_read_inside_a_press(rig, monkeypatch):
    doc, hub, surface, router = rig
    handles_on(hub)
    real = fields.read_value

    def refuse(*args, **kwargs):
        raise AssertionError("a field read inside the gesture")
    monkeypatch.setattr(fields, "read_value", refuse)
    hover(rig, 100, 300)
    press(rig, 100, 300)
    move(rig, 160, 300)
    assert hub.bounds.draft[0][0] == 160.0
    # The release is the write itself: it reads the corners it writes.
    monkeypatch.setattr(fields, "read_value", real)
    release(rig, 160, 300)
    assert doc.playable_bounds()[0][0] == 160.0


def test_bounds_overlay_in_every_view(shape_window, monkeypatch):
    from test_d3d_overlays import CAMERA, overlay_scene
    window = shape_window
    hub = window.controllers
    hub.session_controller.set("tool", "Select")
    handles_on(hub)
    hub.bounds.set_hover("left")
    overlay = hub.bounds.current_overlay()
    assert overlay is not None and overlay.hover_edge == "left"
    assert window.view._feature_overlays.bounds == overlay
    assert window.terrain_view._feature_overlays.bounds == overlay
    rows = d3d_overlays.feature_overlay_lines(window.terrain_view._feature_overlays)
    colours = rows[:, 3].copy().view(np.uint32)
    assert (colours == d3d_overlays.YELLOW).sum() >= 16
    assert hub.bounds.begin("left") and hub.bounds.drag(200, 300)
    rows = d3d_overlays.feature_overlay_lines(window.terrain_view._feature_overlays)
    assert (rows[:, 3].copy().view(np.uint32) == d3d_overlays.BOUNDS_DRAFT).any()
    scene, _renderer, _ = overlay_scene(monkeypatch)
    scene.set_feature_overlays(window.terrain_view._feature_overlays)
    scene.sync(CAMERA, 800, 600)
    assert not scene._line_failures
    scene.clear()
    hub.bounds.cancel()
    from tededit.ui.terrain3d import Terrain3DView
    gl = Terrain3DView()
    try:
        gl.set_feature_overlays(window.terrain_view._feature_overlays)
    finally:
        gl.cleanup(); gl.deleteLater()


def test_outside_objects_include_hidden(rig):
    doc, hub, surface, router = rig
    layered(doc, layers=(UserLayer("H", (12,), hidden=True),))     # PROP_A at (540, 200): outside
    handles_on(hub)
    assert (540.0, 200.0) in hub.bounds.overlay().outside


def test_bounds_reachable_in_both_shells(
    shape_window: MainWindow, shell: str, app: QApplication,
) -> None:
    window = shape_window
    hub = window.controllers
    assert {"bounds.handles", "bounds.toggle"} <= window.shell.reachable()
    panel = window.shell.right_panel.gameplay if shell == "modern" else window.gameplay_dock.panel
    assert panel.bounds_handles is not None
    tools = next(a.menu() for a in window.menuBar().actions() if a.text() == "&Tools")
    if window.shell.name == "legacy":
        tools = window.shell.classic_menus.ted_edit_menus["tools"]
    actions = tools.actions()
    if shell == "legacy":
        bounds_index: int = actions.index(window.bounds_handles_action)
        assert actions[bounds_index - 1].data() == "map.mirror_half"
        assert actions[bounds_index + 1].data() == "space.backdrop"
    else:
        assert actions.index(window.bounds_handles_action) == actions.index(window.check_map_action) + 1
    assert window.bounds_handles_action.text().replace("&", "") == "Drag playable bounds"
    assert hub.registry.gesture_conflicts() == []
    if window.shell.name == "modern":
        assert_modern_has_no_toolbars(window)
    assert not any(action.data() == "bounds.toggle"
                   for bar in window.findChildren(QToolBar) for action in bar.actions())


def test_click_on_an_edge_writes_nothing(app, tmp_path):
    """Review I1: a press and release on an edge (no travel, or under the
    click threshold) writes nothing, even on an edge off the 20-unit grid;
    a real drag moves the edge by the pointer's travel."""
    doc = mirror_map(tmp_path, bounds=((105.0, 100.0), (500.0, 500.0)))
    hub = Controllers(Session())
    hub.session.set_document("map", doc)
    surface = ObjectSurface()
    router = ViewportInput(surface, hub)
    router.set_effective_tool("Select")
    rig = (doc, hub, surface, router)
    try:
        handles_on(hub)
        for start, end in (((108, 300), (108, 300)), ((112, 300), (115, 301))):
            hover(rig, *start)
            assert hub.bounds.hover_edge == "left"
            press(rig, *start)
            move(rig, *end)
            release(rig, *end)
            assert not doc.can_undo and doc.playable_bounds() == ((105.0, 100.0), (500.0, 500.0)), (start, end)
        drag(rig, (108, 300), (160, 300))         # 105 + 52 = 157, snapped to 160
        assert doc.playable_bounds() == ((160.0, 100.0), (500.0, 500.0))
        assert doc.history.entries()[0] == ("Playable bounds",)
    finally:
        router.focus_out()


def test_degenerate_stored_bounds_disable_the_handles(app, tmp_path):
    """a stored zero-width or zero-height rectangle is
    a form the handles cannot drag (as an inverted one)."""
    for rect in (((100.0, 100.0), (100.0, 500.0)), ((100.0, 300.0), (500.0, 300.0))):
        doc = mirror_map(tmp_path, bounds=rect, name=f"flat{rect[1][0]:g}.ted")
        hub = Controllers(Session())
        hub.session.set_document("map", doc)
        hub.bounds.prepare()
        assert "cannot drag" in hub.bounds.applicability("handles").reason, rect
        assert not hub.bounds.active() and not hub.bounds.begin("top")


def test_drag_across_a_protect_region_is_refused(rig):
    """the release's write is refused by the document
    gate; the bytes and history stay, and the status says why."""
    import hashlib
    from tededit.sidecar import ProtectRegion, Sidecar
    doc, hub, surface, router = rig
    doc.set_sidecar(Sidecar((ProtectRegion("R", ((510, 200), (570, 200), (570, 300), (510, 300))),)),
                    label="Protect region")
    reports = []
    hub.bounds.status.connect(lambda level, text: reports.append((level, text)))
    handles_on(hub)
    entries, before = doc.history.entries(), hashlib.sha256(bytes(doc.preview_bytes)).hexdigest()
    drag(rig, (500, 300), (580, 300))
    assert doc.playable_bounds() == RECT and doc.history.entries() == entries
    assert hashlib.sha256(bytes(doc.preview_bytes)).hexdigest() == before
    assert reports and reports[-1][0] == "warning" and "protect region" in reports[-1][1]


def test_handles_need_the_whole_frame(app, tmp_path):
    """handles are unavailable, with the reason, when
    the outer extent or world size cannot be read, or when the stored
    rectangle lies outside the map; they are available on a good space map."""
    from test_bounds_edit import _space_maps
    maps = _space_maps(tmp_path)
    for name, doc in maps.items():
        hub = Controllers(Session())
        hub.session.set_document("map", doc)
        hub.bounds.prepare()
        state = hub.bounds.applicability("handles")
        if name == "good":
            assert state.enabled, state.reason
            assert hub.bounds._limits(doc)[0] == (-5000.0, 5000.0, -5000.0, 5000.0)
            continue
        assert not state.enabled and "extent" in state.reason, (name, state.reason)
        assert not hub.bounds.active() and not hub.bounds.begin("right")


def test_huge_stored_corner_never_breaks_the_hover(rig):
    """a finite binary32-maximum corner (stored through
    Map Properties) leaves the rectangle outside the map: the handles say
    so, and a hover does no unbounded work and does not raise."""
    import numpy as np
    doc, hub, surface, router = rig
    huge = float(np.float32(3.4028235e38))
    assert doc.set_field("map.playable_max", None, (huge, 500.0, 0.0))
    hub.bounds.prepare()
    assert "outside the map" in hub.bounds.applicability("handles").reason
    hub.bounds._values["handles"] = True        # on from before the edit
    hover(rig, 100, 300)
    assert hub.bounds.hover_edge is None
