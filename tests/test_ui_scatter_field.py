"""Ring and Polygon density fills, both shells (Phase 8 M9 verification criteria, Decision 6;
X9, Review Focus 3): clicks shape a pending field, its fill is computed at
idle and previewed as ghosts, Enter places it as one "Scatter objects" entry
and Esc discards it. Real input in the 2D view and the 3D view, on a space
map and a land map."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import hashlib
import math
from collections.abc import Callable

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QFocusEvent, QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QGroupBox, QPushButton, QWidget

from tededit import scatter, symmetry, terrain_surface
from tededit.controllers.density_tool import LABEL
from tededit.d3d import overlays
from tededit.d3d.camera import EditorCamera
from tededit.object_layers import UserLayer
from tededit.palette import Palette
from tededit.terrain import sample_height
from tededit.ui.main_window import MainWindow
from editing_helpers import (app, fake_3d, make_window, object_map, fake_provider, bumpy_map,  # noqa: F401
                             event_pixel, layered, TerrainPickingD3DView)
from gameplay_helpers import crc, record, space_catalogue, space_gameplay_map
from test_ui_interface_switch import switch
from test_ui_scatter_zspread import ROCKS, SMALL, HUGE, rock_provider
from test_ui_shaping import shell  # noqa: F401

LAND_PALETTE = Palette((("PROP_A", 50), ("PROP_B", 50)))
RINGS = {"space": ((0.0, 0.0), (600.0, 0.0)), "land": ((320.0, 320.0), (520.0, 320.0))}
CORNERS = {"space": ((-500.0, -400.0), (500.0, -400.0), (500.0, 400.0), (-500.0, 400.0)),
           "land": ((160.0, 160.0), (480.0, 160.0), (480.0, 480.0), (160.0, 480.0))}
BRUSH_ERASE = "Erase uses the Brush shape"


@pytest.fixture(params=["2d", "3d"])
def view(request):
    return request.param


@pytest.fixture(params=["space", "land"])
def kind(request):
    return request.param


def idle(app):
    """Run the zero-delay idle callbacks (the field's compute)."""
    for _ in range(3):
        app.processEvents()


def state(doc):
    return hashlib.sha256(doc.preview_bytes).hexdigest(), doc.history.entries(), doc.dirty


def statuses(objects):
    found = []
    objects.status.connect(lambda level, text: found.append((level, text)))
    return found


class Drive:
    """Real mouse and key events in the 2D view's viewport or the 3D view."""

    def __init__(self, window, view):
        self.window, self.view = window, view

    @property
    def target(self):
        return self.window.view.viewport() if self.view == "2d" else self.window.terrain_view

    @property
    def keys(self):
        return self.window.view if self.view == "2d" else self.window.terrain_view

    def pixel(self, x, y):
        if self.view == "2d":
            view = self.window.view
            return view.mapFromScene(view.grid_to_scene(x / 20, y / 20))
        doc = self.window.document
        z = 0.0 if doc.heights is None else float(sample_height(doc.heights, x, y)) * doc.height_scale
        return event_pixel(self.window.terrain_view, (x, y, z))

    def send(self, kind, x, y, button, buttons, mods=Qt.NoModifier):
        pos = QPointF(self.pixel(x, y))
        QApplication.sendEvent(self.target, QMouseEvent(kind, pos, pos, button, buttons, mods))

    def press(self, x, y, mods=Qt.NoModifier, button=Qt.LeftButton):
        self.send(QEvent.Type.MouseButtonPress, x, y, button, button, mods)

    def move(self, x, y, held=Qt.LeftButton):
        self.send(QEvent.Type.MouseMove, x, y, Qt.NoButton, held)

    def release(self, x, y, button=Qt.LeftButton):
        self.send(QEvent.Type.MouseButtonRelease, x, y, button, Qt.NoButton)

    def click(self, x, y, mods=Qt.NoModifier):
        self.press(x, y, mods)
        self.release(x, y)

    def key(self, code):
        QTest.keyClick(self.keys, code)


def open_field(make_window, monkeypatch, app, shell, view, kind, *, document=None, shape="Ring", zoom=1.0,
               palette=None):
    """A window on a space map (the rock palette) or a land map (PROP_A and
    PROP_B), in the Scatter mode's Density fill with ``shape``; the 3D view
    is the real Direct3D view with only GPU work replaced."""
    from tededit.ui import d3d_view, main_window
    from test_d3d_view_lifecycle import FakeRenderer
    if view == "3d":
        monkeypatch.setattr(d3d_view, "Renderer", FakeRenderer)
        monkeypatch.setattr(main_window, "create_terrain_view", TerrainPickingD3DView)
    window = make_window()
    monkeypatch.setattr(window, "_check_terrain_context", lambda: None)
    doc = document if document is not None else space_gameplay_map() if kind == "space" else object_map()
    window.show_document(doc)
    provider = rock_provider(doc) if doc.kind == "space" else fake_provider(doc)
    window.template_provider = provider
    window.controllers.objects.provider = provider
    window.view_host.show_workspace("3d" if view == "3d" else "2d")
    app.processEvents()
    if shell == "modern":
        assert switch(window, app, "modern") == (True, "")
        window.view_host.show_workspace("3d" if view == "3d" else "2d")
        app.processEvents()
    objects = window.controllers.objects
    names = palette if palette is not None else ROCKS if doc.kind == "space" else LAND_PALETTE
    first = next(c for c in provider.choices() if c.name.upper() == names.names[0].upper())
    assert objects.set("placement_type", first)
    assert objects.set("mode", "Scatter") and objects.set("scatter_fill", "Density")
    assert objects.set("palette", names)
    assert objects.set("scatter_shape", shape)
    if view == "3d":
        assert window.terrain_view is not None, window.renderer_failure
        if doc.kind == "space":
            window.terrain_view.camera = EditorCamera((0, 0, 0), 80, 0, 3000)
        else:
            window.terrain_view.camera = EditorCamera((320, 320, 0), 80, 0, 900)
        window.terrain_view.setFocus()
    else:
        window.view.fit()
        if zoom != 1.0:
            window.view.scale(zoom, zoom)
        window.view.setFocus()
    idle(app)
    return window, objects, Drive(window, view)


@pytest.fixture
def close_views():
    windows = []
    yield windows
    for window in windows:
        window._retire_terrain_input()
        if window.terrain_view is not None:
            window.terrain_view.cleanup()


def shown(window, view):
    return (window.view if view == "2d" else window.terrain_view)._object_overlays


def ring_of(objects):
    return objects.density.stroke.shape


def inside(shape, ghosts):
    return shape.contains(np.array([g[1][:2] for g in ghosts], dtype=float))


def bits(values):
    return np.asarray(values, dtype=np.float32).view(np.uint32)


# -- the flow ---------------------------------------------------------------------------

def test_ring_two_clicks_preview_then_enter(make_window, monkeypatch, app, shell, view, kind, close_views):
    window, objects, drive = open_field(make_window, monkeypatch, app, shell, view, kind)
    close_views.append(window)
    doc = window.document
    before = state(doc)
    centre, edge = RINGS[kind]
    drive.click(*centre)
    drive.click(*edge)
    density = objects.density
    assert density.field_pending() and len(density.field_points) == 2
    assert density.field_points[0] == pytest.approx(centre, abs=40.0)
    # No ghosts until the idle callback; the outline shows at once.
    assert not objects.scatter_ghosts and not shown(window, view).scatter_ghosts
    field = shown(window, view).field
    assert field is not None and len(field.handles) == 2 and len(field.outlines) == 2
    idle(app)
    ghosts = objects.scatter_ghosts
    shape = ring_of(objects)
    assert isinstance(shape, scatter.Ring) and len(ghosts) > 10
    assert inside(shape, ghosts).all()
    assert shown(window, view).scatter_ghosts == ghosts
    assert state(doc) == before
    drive.key(Qt.Key_Return)
    assert doc.history.labels[-1] == LABEL and len(doc.history.labels) == len(before[1][0]) + 1 and doc.dirty
    placed = doc.objects[-len(ghosts):]
    assert len(placed) == len(ghosts)
    assert np.array_equal(bits([g[1] for g in ghosts]), bits([o.position for o in placed]))
    assert [g[0] for g in ghosts] == [o.type_crc for o in placed]
    assert not density.field_pending() and not density.field_points
    assert shown(window, view).field is None and not shown(window, view).scatter_ghosts
    assert not window.controllers.registry.state("objects.field_apply").enabled


def test_polygon_clicks_backspace_and_esc(make_window, monkeypatch, app, shell, view, kind, close_views):
    window, objects, drive = open_field(make_window, monkeypatch, app, shell, view, kind, shape="Polygon")
    close_views.append(window)
    doc = window.document
    before = state(doc)
    for corner in CORNERS[kind]:
        drive.click(*corner)
    density = objects.density
    assert len(density.field_points) == 4
    idle(app)
    square = objects.scatter_ghosts
    assert square and inside(ring_of(objects), square).all()
    drive.key(Qt.Key_Backspace)
    assert len(density.field_points) == 3
    assert objects.scatter_ghosts == square              # recomputed at idle, not at the key
    idle(app)
    triangle = objects.scatter_ghosts
    shape = ring_of(objects)
    assert isinstance(shape, scatter.PolygonShape) and len(shape.points) == 3
    assert triangle and triangle != square and inside(shape, triangle).all()
    assert len(shown(window, view).field.handles) == 3
    # An input change recomputes at idle too, never inside the change.
    assert objects.set("scatter_density", 3.0)
    assert objects.scatter_ghosts == triangle
    idle(app)
    assert objects.scatter_ghosts != triangle and inside(shape, objects.scatter_ghosts).all()
    drive.key(Qt.Key_Escape)
    assert not density.field_pending() and not density.field_points and not objects.scatter_ghosts
    assert shown(window, view).field is None and not shown(window, view).scatter_ghosts
    idle(app)
    assert state(doc) == before


def test_enter_during_a_handle_drag_waits_for_the_release(make_window, monkeypatch, app, shell, view,
                                                          close_views):
    """M9 deferred minor (row 31): Enter while a field handle is held is
    consumed and applies nothing, as in the Spline, Path and shape tools
    (Escape there cancels the drag and the pending gesture); the drag goes
    on, and Enter after the release applies the moved field."""
    window, objects, drive = open_field(make_window, monkeypatch, app, shell, view, "space")
    close_views.append(window)
    density, doc = objects.density, window.document
    (cx, cy), (ex, ey) = RINGS["space"]
    drive.click(cx, cy)
    drive.click(ex, ey)
    idle(app)
    before = state(doc)
    drive.move(ex, ey, held=Qt.NoButton)
    drive.press(ex, ey)
    assert density.field_dragging == 1
    drive.key(Qt.Key_Return)
    assert state(doc) == before and density.field_pending() and density.field_dragging == 1
    drive.move(ex + 200.0, ey)
    drive.release(ex + 200.0, ey)
    assert density.field_dragging is None and density.field_pending()
    idle(app)
    drive.key(Qt.Key_Return)
    assert doc.history.labels[-1] == LABEL and not density.field_pending()


def test_handle_drag_moves_a_point_without_computing(make_window, monkeypatch, app, shell, view, close_views):
    window, objects, drive = open_field(make_window, monkeypatch, app, shell, view, "space")
    close_views.append(window)
    density = objects.density
    (cx, cy), (ex, ey) = RINGS["space"]
    drive.click(cx, cy)
    drive.click(ex, ey)
    idle(app)
    calls = []
    real = scatter.area_points
    monkeypatch.setattr(scatter, "area_points", lambda *a, **k: (calls.append(a), real(*a, **k))[1])
    drive.move(ex, ey, held=Qt.NoButton)                 # the hover finds the handle
    assert density.field_hover == 1
    drive.press(ex, ey)
    assert density.field_dragging == 1
    outlines = []
    for n in range(1, 6):
        drive.move(ex + 40.0 * n, ey)
        outlines.append(shown(window, view).field.outlines[0])
    assert not calls
    radius = math.hypot(*(np.subtract(density.field_points[1], density.field_points[0])))
    assert radius == pytest.approx(800.0, abs=40.0)
    assert len(set(outlines)) == 5                       # the outline followed every move
    drive.release(ex + 200.0, ey)
    assert density.field_dragging is None and not calls
    idle(app)
    assert len(calls) == 1
    assert ring_of(objects).outer == pytest.approx(radius, abs=1e-6)
    # Ctrl+click on a polygon corner removes it.
    assert objects.set("scatter_shape", "Polygon")
    for corner in CORNERS["space"]:
        drive.click(*corner)
    drive.move(*CORNERS["space"][1], held=Qt.NoButton)
    drive.click(*CORNERS["space"][1], Qt.ControlModifier)
    assert density.field_points == [pytest.approx(p, abs=40.0) for p in
                                    (CORNERS["space"][0], *CORNERS["space"][2:])]


# -- Review Focus 3: refusals -----------------------------------------------------------

SQUARE_9000 = ((-4500.0, -4500.0), (4500.0, -4500.0), (4500.0, 4500.0), (-4500.0, 4500.0))
OUTSIDE = ((3000.0, 3000.0), (3600.0, 3000.0), (3600.0, 3600.0), (3000.0, 3600.0))
REFUSALS = [
    pytest.param("Ring", {}, ((0.0, 0.0),), "Click the ring's outer edge", id="one-ring-point"),
    # The edge handle dragged onto the centre (a click there would drag the centre).
    pytest.param("Ring", {}, ((0.0, 0.0), (800.0, 0.0), ("drag", (800.0, 0.0), (0.0, 0.0))),
                 "A ring needs an outer radius above 0", id="radius-0"),
    pytest.param("Polygon", {}, ((0.0, 0.0), (800.0, 0.0)), "A polygon needs 3 corners", id="two-corners"),
    pytest.param("Polygon", {}, ((-800.0, 0.0), (0.0, 0.0), (800.0, 0.0)), "The polygon encloses no area",
                 id="collinear"),
    pytest.param("Polygon", {}, OUTSIDE, "Scatter objects: nothing placed", id="outside-the-extent"),
    pytest.param("Polygon", {"scatter_density": 50.0}, SQUARE_9000, "candidates at this density",
                 id="too-large"),
    pytest.param("Ring", {}, (), BRUSH_ERASE, id="ctrl-away-from-a-handle"),
]


@pytest.mark.parametrize("shape, settings, clicks, reason", REFUSALS)
def test_degenerate_shapes_refuse(make_window, monkeypatch, app, shell, shape, settings, clicks, reason,
                                  close_views):
    window, objects, drive = open_field(make_window, monkeypatch, app, shell, "2d", "space", shape=shape,
                                        zoom=0.25)
    close_views.append(window)
    for name, value in settings.items():
        assert objects.set(name, value)
    doc = window.document
    before = state(doc)
    found = statuses(objects)
    for point in clicks:
        if point[0] == "drag":
            _drag, start, end = point
            drive.move(*start, held=Qt.NoButton)
            drive.press(*start)
            drive.move(*end)
            drive.release(*end)
        else:
            drive.click(*point)
    idle(app)
    if clicks:
        assert not objects.scatter_ghosts
        drive.key(Qt.Key_Return)
        assert objects.density.field_pending()          # refused: still pending, to be fixed
    else:
        drive.click(300.0, 300.0, Qt.ControlModifier)
        assert not objects.density.field_pending()
    assert any(reason in text for _level, text in found), found
    assert state(doc) == before
    idle(app)
    assert state(doc) == before


def test_inner_95_percent_is_not_refused(make_window, monkeypatch, app, shell, close_views):
    window, objects, drive = open_field(make_window, monkeypatch, app, shell, "2d", "space")
    close_views.append(window)
    assert objects.set("scatter_ring_inner", 95) and objects.set("scatter_density", 10.0)
    drive.click(0.0, 0.0)
    drive.click(1200.0, 0.0)
    idle(app)
    ghosts = objects.scatter_ghosts
    shape = ring_of(objects)
    assert ghosts and shape.inner == pytest.approx(0.95 * shape.outer)
    radii = np.hypot(*(np.array([g[1][:2] for g in ghosts]) - (shape.cx, shape.cy)).T) / shape.outer
    assert ((radii >= 0.95 - 1e-6) & (radii <= 1.0 + 1e-6)).all()
    drive.key(Qt.Key_Return)
    assert window.document.history.labels[-1] == LABEL


def cancel_by(window, objects, how, app=None):
    if how == "shell":
        target = "legacy" if window.shell.name == "modern" else "modern"
        assert switch(window, app, target) == (True, "")
    elif how == "tool":
        assert window.controllers.session_controller.set("tool", "Cinematics")
    elif how == "mode":
        assert objects.set("mode", "Place")
    elif how == "fill":
        assert objects.set("scatter_fill", "Rate")
    elif how == "shape":
        assert objects.set("scatter_shape", "Polygon")
    elif how == "map":
        window.show_document(space_gameplay_map(path="other.ted"))
    elif how == "catalogue":
        window.template_provider.xml = space_catalogue()
        window._refresh_templates()
    elif how == "game":
        window.set_game_folder(None)               # the window's game switch


@pytest.mark.parametrize("how", ["tool", "mode", "fill", "shape", "map", "catalogue", "game", "shell"])
def test_pending_field_cancels(make_window, monkeypatch, app, shell, how, close_views):
    window, objects, drive = open_field(make_window, monkeypatch, app, shell, "2d", "space")
    close_views.append(window)
    doc = window.document
    before = state(doc)
    drive.click(*RINGS["space"][0])
    drive.click(*RINGS["space"][1])
    idle(app)
    assert objects.scatter_ghosts
    cancel_by(window, objects, how, app)
    density = objects.density
    assert not density.field_pending() and not density.field_points and not objects.scatter_ghosts
    assert window.view._object_overlays.field is None and not window.view._object_overlays.scatter_ghosts
    idle(app)
    assert not objects.scatter_ghosts and state(doc) == before


def test_mirror_images_count_toward_the_object_cap(make_window, monkeypatch, app, shell, close_views):
    """Final review 1: under live mirror the 1000-object cap counts each
    accepted point's images, and the refusal reports the real object count;
    the same ring under a two-image mirror fits and previews."""
    window, objects, drive = open_field(make_window, monkeypatch, app, shell, "2d", "land")
    close_views.append(window)
    doc = window.document
    assert objects.set("scatter_ring_inner", 0) and objects.set("scatter_density", 30.0)
    assert window.controllers.session_controller.set("mirror", "4-way")
    calls = []
    real = scatter.area_points

    def spy(*args, **kwargs):
        calls.append(kwargs.get("per_point", 1))
        return real(*args, **kwargs)
    monkeypatch.setattr(scatter, "area_points", spy)
    before = state(doc)
    found = statuses(objects)
    drive.click(*RINGS["land"][0])
    drive.click(*RINGS["land"][1])
    idle(app)
    assert calls[-1] == 4 and not objects.scatter_ghosts
    refused = [text for _level, text in found if "This fill would place" in text]
    assert refused, found
    count = int(refused[-1].split("would place ")[1].split(" objects")[0].replace(",", ""))
    assert count > scatter.MAX_FIELD_OBJECTS and count % 4 == 0 and count // 4 <= scatter.MAX_FIELD_OBJECTS
    drive.key(Qt.Key_Return)
    assert objects.density.field_pending() and state(doc) == before
    drive.key(Qt.Key_Escape)
    # One image: the same ring fits (half the objects), and previews.
    assert window.controllers.session_controller.set("mirror", "X")
    drive.click(*RINGS["land"][0])
    drive.click(*RINGS["land"][1])
    idle(app)
    assert calls[-1] == 2
    assert 0 < len(objects.scatter_ghosts) <= scatter.MAX_FIELD_OBJECTS
    assert state(doc) == before


def test_a_team_type_under_mirror_stays_inside_the_field(make_window, monkeypatch, app, shell, close_views):
    """Final review 2: a Team_NN type under live mirror is placed at the
    press, which for a ring is its centre: inside the hole, outside the
    shape. In a field fill such a claim is skipped, as any rejected
    candidate is."""
    import test_ui_scatter_field as module
    from test_ui_scatter_density import TEAM, team_provider
    monkeypatch.setattr(module, "fake_provider", team_provider)
    window, objects, drive = open_field(make_window, monkeypatch, app, shell, "2d", "land",
                                        palette=Palette((("PROP_A", 50), (TEAM, 50))))
    close_views.append(window)
    assert window.controllers.session_controller.set("mirror", "X")
    assert objects.set("scatter_density", 10.0)
    drive.click(*RINGS["land"][0])
    drive.click(*RINGS["land"][1])
    idle(app)
    ghosts = objects.scatter_ghosts
    shape = ring_of(objects)
    stroke = objects.density.stroke
    assert ghosts and shape.inner > 0 and not shape.contains([stroke.press])[0]     # the press is in the hole
    assert stroke.team == 1                                  # the Team_NN type was drawn (once)
    assert not [g for g in ghosts if g[0] == crc(TEAM)]
    drive.key(Qt.Key_Return)
    doc = window.document
    assert doc.history.labels[-1] == LABEL
    assert not [o for o in doc.objects if o.type_crc == crc(TEAM)]


FIELD_ORDER = ("objects.scatter_shape", "objects.scatter_ring_inner", "objects.scatter_depth",
               "objects.scatter_z_min", "objects.scatter_z_max", "objects.palette_load")


def test_field_rows_in_the_same_order_in_both_shells(
    make_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch, app: QApplication,
    shell: str, close_views: list[MainWindow],
) -> None:
    """Final review 4: Shape, Ring inner, Depth, Z min, Z max, Saved palettes."""
    from PySide6.QtWidgets import QFormLayout
    from test_ui_scatter_zspread import field_box
    window, objects, drive = open_field(make_window, monkeypatch, app, shell, "2d", "space")
    close_views.append(window)
    if shell == "modern":
        window.shell.right_panel.focus_details("objects")
        app.processEvents()
        controls = window.shell.right_panel.controls
    else:
        window.placement_dock.show()
        app.processEvents()
        controls = {key: widget for key in FIELD_ORDER for widget in window.shell.binder.widgets[key]
                    if window.placement_dock.isAncestorOf(widget)}
    box = field_box(window)
    assert box is not None
    layout = box.layout()

    def row(widget):
        if isinstance(layout, QFormLayout):
            return layout.getWidgetPosition(widget)[0]
        return layout.indexOf(widget)
    rows = [row(controls[key]) for key in FIELD_ORDER]
    assert all(r >= 0 for r in rows) and rows == sorted(rows), dict(zip(FIELD_ORDER, rows))


def test_focus_loss_keeps_the_field(make_window, monkeypatch, app, shell, view, close_views):
    """A pending field stays through focus loss, as a pending spline does."""
    window, objects, drive = open_field(make_window, monkeypatch, app, shell, view, "space")
    close_views.append(window)
    drive.click(*RINGS["space"][0])
    drive.click(*RINGS["space"][1])
    idle(app)
    ghosts = objects.scatter_ghosts
    QApplication.sendEvent(drive.keys, QFocusEvent(QEvent.Type.FocusOut, Qt.PopupFocusReason))
    assert objects.density.field_pending() and objects.scatter_ghosts == ghosts
    drive.keys.setFocus()
    drive.key(Qt.Key_Return)
    assert window.document.history.labels[-1] == LABEL


def test_undo_and_stale_enter(make_window, monkeypatch, app, shell, view, close_views):
    """An edit and its Undo under a pending ring recompute at idle; Enter
    before that idle turn replays first and places the current result."""
    doc = space_gameplay_map([record(1, SMALL, (450.0, 0.0, 0.0))])
    window, objects, drive = open_field(make_window, monkeypatch, app, shell, view, "space", document=doc)
    close_views.append(window)
    drive.click(*RINGS["space"][0])
    drive.click(*RINGS["space"][1])
    idle(app)
    first = objects.scatter_ghosts
    assert first
    assert doc.move_objects({1: (1400.0, 1400.0)})     # the rock leaves the ring
    assert objects.scatter_ghosts == first
    idle(app)
    moved = objects.scatter_ghosts
    assert moved != first and len(moved) == len(first) + 1        # the rock no longer counts
    window.undo_action.trigger()
    assert objects.scatter_ghosts == moved                       # stale until idle...
    drive.key(Qt.Key_Return)                                     # ...and Enter replays first
    placed = doc.objects[-len(first):]
    assert doc.history.labels[-1] == LABEL and len(doc.objects) == 1 + len(first)
    assert np.array_equal(bits([g[1] for g in first]), bits([o.position for o in placed]))


def test_mirror_and_protected_objects(make_window, monkeypatch, app, shell, close_views):
    doc = object_map()
    layered(doc, layers=[UserLayer("Locked", (11,), locked=True), UserLayer("Hidden", (12,), hidden=True)])
    window, objects, drive = open_field(make_window, monkeypatch, app, shell, "2d", "land", document=doc)
    close_views.append(window)
    assert window.controllers.session_controller.set("mirror", "X")
    assert objects.set("scatter_ring_inner", 0)
    samples = []
    real = scatter.area_points
    monkeypatch.setattr(scatter, "area_points", lambda *a, **k: samples.append(real(*a, **k)) or samples[-1])
    drive.click(90.0, 60.0)
    drive.click(250.0, 60.0)
    idle(app)
    assert samples[-1].existing == 6                  # every palette object inside, locked and hidden too
    accepted = np.asarray(samples[-1].points)
    ghosts = objects.scatter_ghosts
    assert len(ghosts) > len(accepted) > 0            # images placed beside the accepted points
    drive.key(Qt.Key_Return)
    assert doc.history.labels[-1] == LABEL
    assert {o.objectid for o in doc.objects} >= {11, 12, 13, 14, 15, 16}     # the fill only places
    placed = np.array([o.position[:2] for o in doc.objects[6:]], dtype=float)
    images = np.array([symmetry.map_point("X", x, y, doc.width, doc.height) for x, y in accepted])

    def near(points, pool):
        return np.array([np.hypot(*(pool - p).T).min() < 0.01 for p in points])
    # Each accepted candidate places itself or its image (whichever passes
    # on its own side), and every placed object is one of those.
    assert (near(accepted, placed) | near(images, placed)).all()
    from_image = ~near(placed, accepted)
    assert from_image.any() and near(placed[from_image], images).all()


def test_land_ring_drapes_and_filters(make_window, monkeypatch, app, shell, bumpy_map, close_views):
    window, objects, drive = open_field(make_window, monkeypatch, app, shell, "3d", "land", document=bumpy_map,
                                        palette=Palette((("INDEX_ONLY", 100),)))
    close_views.append(window)
    assert objects.set("scatter_density", 50.0)
    # Both loops pass the bump's cells (its vertices are (320, 320) and (340, 320)).
    drive.click(300.0, 320.0)
    drive.click(350.0, 320.0)
    idle(app)
    view = window.terrain_view
    surface = terrain_surface.of(view)
    geometry = view._heightfield_geometry()
    rows = overlays.object_overlay_lines(view._object_overlays, geometry, surface=surface)
    field = rows[rows[:, 3].view(np.uint32) == overlays.FIELD]
    assert len(field) > 2 * 2 * 128
    expected = surface.heights_at(geometry.heights, field[:, 0], field[:, 1]) + overlays.FEATURE_LIFT
    assert np.allclose(field[:, 2], expected, atol=1e-3)
    assert np.ptp(field[:, 2]) > 10.0                 # draped over the bump, not flat
    # The filters apply to the fill: a slope limit refuses the bump's cells,
    # and no allowed code places nothing.
    loose = objects.scatter_ghosts
    assert objects.set("scatter_max_slope", 2.0)
    idle(app)
    steep = objects.scatter_ghosts
    assert 0 < len(steep) < len(loose)
    ground = scatter.Ground.of(window.document)
    assert scatter.accept_mask([g[1][:2] for g in steep], ground, objects.density.filters()).all()
    assert objects.set("scatter_codes", frozenset({0x20}))
    idle(app)
    assert not objects.scatter_ghosts
    found = statuses(objects)
    before = state(window.document)
    drive.key(Qt.Key_Return)
    assert any("Scatter objects: nothing placed" in text for _level, text in found), found
    assert state(window.document) == before


def test_space_outline_is_flat(make_window, monkeypatch, app, shell, close_views):
    window, objects, drive = open_field(make_window, monkeypatch, app, shell, "3d", "space")
    close_views.append(window)
    drive.click(*RINGS["space"][0])
    drive.click(*RINGS["space"][1])
    rows = overlays.object_overlay_lines(window.terrain_view._object_overlays, None)
    field = rows[rows[:, 3].view(np.uint32) == overlays.FIELD]
    assert len(field) and np.all(field[:, 2] == np.float32(overlays.FEATURE_LIFT))


def test_layer_depth_in_a_ring(make_window, monkeypatch, app, shell, close_views):
    window, objects, drive = open_field(make_window, monkeypatch, app, shell, "2d", "space")
    close_views.append(window)
    assert objects.set("scatter_depth", "Layer depth")
    idle(app)
    drive.click(*RINGS["space"][0])
    drive.click(*RINGS["space"][1])
    idle(app)
    drive.key(Qt.Key_Return)
    doc = window.document
    placed = doc.objects
    assert placed and doc.history.labels[-1] == LABEL
    depth = {crc(SMALL): -20.0, crc(HUGE): -140.0}
    assert all(o.position[2] == depth[o.type_crc] for o in placed)


def test_gesture_rows_and_the_brush_shape(make_window, monkeypatch, app, shell, close_views):
    window, objects, drive = open_field(make_window, monkeypatch, app, shell, "2d", "space")
    close_views.append(window)
    registry = window.controllers.registry
    assert registry.gesture_conflicts() == []

    def lookup(mods=frozenset()):
        entry = registry.lookup_gesture(tool="Place", trigger="pointer", buttons=frozenset({"LMB"}), key=None,
                                        modifiers=frozenset(mods), scope="viewport", mode="Scatter")
        return entry.operation_id if entry else None
    drive.click(*RINGS["space"][0])
    drive.click(*RINGS["space"][1])
    drive.move(*RINGS["space"][1], held=Qt.NoButton)
    assert lookup() == "objects.field_drag" and lookup({"Ctrl"}) == "objects.field_remove"
    drive.move(300.0, 300.0, held=Qt.NoButton)
    assert lookup() == "objects.field_point" and lookup({"Ctrl"}) is None
    assert objects.set("scatter_shape", "Brush")
    assert lookup() == "objects.scatter" and lookup({"Ctrl"}) == "objects.scatter_erase"


# -- M8 rounds 5-6: one held gesture, one close path --------------------------------------

def interrupt(window, drive, how):
    view = window.view
    if how == "focus":
        QApplication.sendEvent(view, QFocusEvent(QEvent.Type.FocusOut, Qt.PopupFocusReason))
    elif how == "deactivate":
        QApplication.sendEvent(view, QEvent(QEvent.Type.WindowDeactivate))
    elif how == "buttonless":
        drive.move(900.0, 0.0, held=Qt.NoButton)
    elif how == "second-press":
        drive.press(900.0, 0.0, button=Qt.RightButton)
        drive.release(900.0, 0.0, button=Qt.RightButton)


@pytest.mark.parametrize("how", ["focus", "deactivate", "buttonless", "second-press"])
def test_2d_drag_interrupted_closes(make_window, monkeypatch, app, shell, how, close_views):
    window, objects, drive = open_field(make_window, monkeypatch, app, shell, "2d", "space")
    close_views.append(window)
    density, view = objects.density, window.view
    (cx, cy), (ex, ey) = RINGS["space"]
    drive.click(cx, cy)
    drive.click(ex, ey)
    idle(app)
    ended = []
    real = view._end_gesture
    monkeypatch.setattr(view, "_end_gesture", lambda: (ended.append(True), real())[1])
    drive.move(ex, ey, held=Qt.NoButton)
    drive.press(ex, ey)
    drive.move(ex + 100.0, ey)
    drive.move(ex + 200.0, ey)
    assert density.field_dragging == 1 and view._gesture_button == Qt.LeftButton
    moved = density.field_points[1]
    interrupt(window, drive, how)
    assert ended
    assert density.field_dragging is None and view._gesture_button is None and not view._holding()
    assert view.object_input._object_action is None
    assert density.field_points[1] == moved and density.field_pending()
    for x in (1200.0, 1300.0):
        drive.move(x, 0.0)
        drive.move(x, 100.0, held=Qt.NoButton)
    drive.release(1300.0, 100.0)
    assert density.field_points[1] == moved
    idle(app)
    assert ring_of(objects).outer == pytest.approx(math.hypot(moved[0] - cx, moved[1] - cy), abs=1e-6)


# -- both shells ---------------------------------------------------------------------------

def test_commands_reach_both_shells(
    make_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch, app: QApplication,
    shell: str, close_views: list[MainWindow],
) -> None:
    from tededit.ui.shells import right_panel
    window, objects, drive = open_field(make_window, monkeypatch, app, shell, "2d", "space")
    close_views.append(window)
    menu = window.scatter_field_menu.actions()
    labels = [action.text() for action in menu]
    assert labels[:2] == ["Place field", "Cancel field"] and "Z spread ±50" in labels
    for cid in ("objects.field_apply", "objects.field_cancel"):
        assert cid in right_panel.HIDDEN_COMMANDS and cid in window.shell.reachable()
        assert window.command_actions[cid] in menu
    for key in ("objects.scatter_shape", "objects.scatter_ring_inner"):
        assert key in window.shell.reachable()
    apply = window.command_actions["objects.field_apply"]
    assert not apply.isEnabled()
    drive.click(*RINGS["space"][0])
    drive.click(*RINGS["space"][1])
    idle(app)
    assert apply.isEnabled()
    apply.trigger()
    assert window.document.history.labels[-1] == LABEL
    if shell == "legacy":
        window.placement_dock.show()
        app.processEvents()
        group = window.placement_dock.findChild(QGroupBox, "fieldGroup")
        assert group is not None
        buttons = {b.objectName(): b for b in group.findChildren(QPushButton)}
        assert {"objects.field_apply", "objects.field_cancel"} <= set(buttons)
        assert buttons["objects.field_apply"].isVisibleTo(group)
        assert objects.set("scatter_shape", "Brush")
        app.processEvents()
        assert not buttons["objects.field_apply"].isVisibleTo(group)
        assert group.isVisibleTo(window.placement_dock)        # the Shape row still shows
