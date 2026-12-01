"""Exercise scatter fields through both shells and viewport routers.

The 3D tests replace GPU rendering, leaving picking and input under test.
"""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import hashlib
import math
from collections.abc import Callable
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QPointF, Qt, QTimer
from PySide6.QtGui import QFocusEvent, QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox, QDoubleSpinBox, QGroupBox, QLineEdit, QPushButton, QSpinBox, QWidget

from tededit import scatter, symmetry, terrain_surface
from tededit.controllers.density_tool import FIELD_PREVIEW_INTERVAL_MS, LABEL, DensityTool, Stroke, WorldPoint
from tededit.controllers.object_tools import FieldOverlay
from tededit.controllers.objects import ObjectsController
from tededit.d3d import overlays
from tededit.d3d.camera import EditorCamera
from tededit.document import MapDocument
from tededit.object_layers import UserLayer
from tededit.palette import Palette
from tededit.terrain import sample_height
from tededit.ui.main_window import MainWindow
from tededit.ui.shells.right_panel import DetailsForm
from tededit.ui.theme.widgets import ValueSlider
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
DRAG_DISTANCE_WORLD = 200.0
TEST_OUTER_RADIUS_WORLD = 700.25
TEST_INNER_RADIUS_WORLD = 260.5
FRACTIONAL_INNER_RADIUS_WORLD = 12.34
FIRST_LEGACY_RADIUS_WORLD = 100.0
SECOND_LEGACY_RADIUS_WORLD = 200.0
LEGACY_INNER_PERCENT = 60
OVERSIZE_DIMENSION_WORLD = 2_000_000.0
TEST_RECTANGLE_WIDTH_WORLD = 850.0
TEST_RECTANGLE_HEIGHT_WORLD = 650.0
TEST_FIELD_DENSITY = 0.25
MAP_PICK_TOLERANCE_WORLD = 40.0
BUILTIN_ROCK_SPACING_WORLD = 280.0
MAP_DIMENSION_PRECISION_WORLD = 0.01
TEST_PALETTE_WEIGHT = 50
TEST_FOOTPRINT_WIDTH_WORLD = 30.0
TEST_FOOTPRINT_HEIGHT_WORLD = 40.0
DRAG_STEP_WORLD = 40.0
DRAG_MOVE_COUNT = 5
FINAL_DRAG_DISTANCE_WORLD = 400.0
RING_CENTRE_HANDLE = 0
RING_INNER_HANDLE = 2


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


def open_field(
    make_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch, app: QApplication,
    shell: str, view: str, kind: str, *, document: MapDocument | None = None, shape: str = "Ring",
    zoom: float = 1.0, palette: Palette | None = None, fill: str = "Density",
) -> tuple[MainWindow, ObjectsController, Drive]:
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
    doc: MapDocument = document if document is not None else space_gameplay_map() if kind == "space" else object_map()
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
    assert objects.set("mode", "Scatter") and objects.set("scatter_fill", fill)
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
    assert field is not None and len(field.handles) == 3 and len(field.outlines) == 2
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
    assert objects.selected_ids()
    drive.key(Qt.Key_Escape)
    assert not objects.selected_ids()
    assert objects.get("mode") == "Scatter"


def edit_dimension(control: ValueSlider | QDoubleSpinBox | QSpinBox, value: float) -> None:
    editor: QLineEdit | QDoubleSpinBox | QSpinBox = control.inner if isinstance(control, ValueSlider) else control
    editor.setFocus()
    editor.selectAll()
    QTest.keyClicks(editor, f"{value:g}")
    QTest.keyClick(editor, Qt.Key_Return)


@pytest.mark.parametrize("shape", ["Ring", "Polygon", "Rectangle"])
def test_shape_buttons_choose_density(
    make_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch, app: QApplication,
    close_views: list[MainWindow], shape: str,
) -> None:
    window, objects, _drive = open_field(
        make_window, monkeypatch, app, "modern", "2d", "space", shape="Brush", fill="Rate",
    )
    close_views.append(window)
    assert not objects.field_ready()
    assert window.shell.right_panel.tabs.currentWidget() is window.shell.right_panel.details
    idle(app)
    shape_control: QWidget = window.shell.right_panel.controls["objects.scatter_shape"]
    button: QPushButton = next(button for button in shape_control.buttons if button.text() == shape)
    assert button.isVisibleTo(window) and button.isEnabled()
    QTest.mouseClick(button, Qt.LeftButton)
    assert objects.get("scatter_shape") == shape
    assert objects.get("scatter_fill") == "Density"


def test_ring_radius_fields_and_inner_handle(
    make_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch, app: QApplication,
    view: str, close_views: list[MainWindow],
) -> None:
    window, objects, drive = open_field(make_window, monkeypatch, app, "modern", view, "space")
    close_views.append(window)
    window.shell.right_panel.focus_details("objects")
    centre, edge = RINGS["space"]
    drive.click(*centre)
    drive.click(*edge)
    idle(app)
    controls: dict[str, QWidget] = window.shell.right_panel.controls
    outer: ValueSlider = controls["objects.scatter_ring_outer_radius"]
    inner: ValueSlider = controls["objects.scatter_ring_inner_radius"]
    assert outer.binding_value() == pytest.approx(ring_of(objects).outer, abs=MAP_DIMENSION_PRECISION_WORLD)
    assert inner.binding_value() == pytest.approx(ring_of(objects).inner, abs=MAP_DIMENSION_PRECISION_WORLD)
    edit_dimension(outer, TEST_OUTER_RADIUS_WORLD)
    edit_dimension(inner, TEST_INNER_RADIUS_WORLD)
    idle(app)
    assert objects.get("scatter_ring_outer_radius") == TEST_OUTER_RADIUS_WORLD
    assert objects.get("scatter_ring_inner_radius") == TEST_INNER_RADIUS_WORLD
    assert ring_of(objects).outer == pytest.approx(TEST_OUTER_RADIUS_WORLD)
    assert ring_of(objects).inner == pytest.approx(TEST_INNER_RADIUS_WORLD)
    overlay: FieldOverlay = shown(window, view).field
    inner_handle: tuple[float, float] = overlay.handles[-1]
    target_x: float = inner_handle[0] - DRAG_DISTANCE_WORLD
    drive.keys.setFocus()
    drive.press(*inner_handle)
    drive.move(target_x, inner_handle[1])
    drive.release(target_x, inner_handle[1])
    idle(app)
    assert ring_of(objects).inner == pytest.approx(
        TEST_INNER_RADIUS_WORLD + DRAG_DISTANCE_WORLD, abs=MAP_PICK_TOLERANCE_WORLD,
    )
    assert inner.binding_value() == pytest.approx(ring_of(objects).inner, abs=MAP_DIMENSION_PRECISION_WORLD)
    edit_dimension(outer, TEST_INNER_RADIUS_WORLD)
    idle(app)
    assert 0 < inner.binding_value() < outer.binding_value() and 0 < ring_of(objects).inner < ring_of(objects).outer
    edit_dimension(inner, 0)
    idle(app)
    assert ring_of(objects).inner == 0 and len(shown(window, view).field.outlines) == 1
    disc_centre: tuple[float, float] = shown(window, view).field.handles[-1]
    drive.keys.setFocus()
    drive.click(*disc_centre)
    assert objects.get("scatter_ring_inner_radius") == 0
    drive.press(*disc_centre)
    drive.release(disc_centre[0] - DRAG_DISTANCE_WORLD, disc_centre[1])
    idle(app)
    assert ring_of(objects).inner == pytest.approx(DRAG_DISTANCE_WORLD, abs=MAP_PICK_TOLERANCE_WORLD)


def test_selecting_an_asset_to_add_keeps_the_pending_field(
    make_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch, app: QApplication,  # noqa: F811
    close_views: list[MainWindow],
) -> None:
    window: MainWindow
    objects: ObjectsController
    drive: Drive
    window, objects, drive = open_field(
        make_window, monkeypatch, app, "modern", "2d", "land", palette=Palette((("PROP_A", TEST_PALETTE_WEIGHT),)),
    )
    close_views.append(window)
    for point in RINGS["land"]:
        drive.click(*point)
    idle(app)
    pending: Stroke | None = objects.density.stroke
    assert pending is not None and pending.field
    points: tuple[tuple[float, float], ...] = tuple(objects.density.field_points)
    assert window.shell.browser.focus_card("PROP_B")
    assert objects.density.stroke is pending
    window.shell.right_panel.focus_details("objects")
    add: QPushButton = window.shell.right_panel.findChild(QPushButton, "objects.palette_add")
    assert add.isVisibleTo(window) and add.isEnabled()
    QTest.mouseClick(add, Qt.LeftButton)
    idle(app)
    assert "PROP_B" in objects.get("palette").names
    assert objects.density.stroke is pending and tuple(objects.density.field_points) == points


def test_new_ring_centre_resets_the_radius_fields(
    make_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch, app: QApplication,  # noqa: F811
    close_views: list[MainWindow],
) -> None:
    window: MainWindow
    objects: ObjectsController
    drive: Drive
    window, objects, drive = open_field(make_window, monkeypatch, app, "modern", "2d", "space")
    close_views.append(window)
    window.shell.right_panel.focus_details("objects")
    outer: ValueSlider = window.shell.right_panel.controls["objects.scatter_ring_outer_radius"]
    inner: ValueSlider = window.shell.right_panel.controls["objects.scatter_ring_inner_radius"]
    centre: WorldPoint
    edge: WorldPoint
    centre, edge = RINGS["space"]
    drive.click(*centre)
    drive.click(*edge)
    edit_dimension(outer, TEST_OUTER_RADIUS_WORLD)
    edit_dimension(inner, FRACTIONAL_INNER_RADIUS_WORLD)
    assert objects.field_cancel()

    drive.click(*centre)
    idle(app)
    assert outer.isEnabled() and outer.binding_value() == 0
    assert inner.binding_value() is None
    inner.inner.setFocus()
    QTest.keyClick(inner.inner, Qt.Key_Return)
    edit_dimension(outer, TEST_OUTER_RADIUS_WORLD)
    idle(app)
    assert ring_of(objects).outer == pytest.approx(TEST_OUTER_RADIUS_WORLD)
    assert ring_of(objects).inner == pytest.approx(TEST_OUTER_RADIUS_WORLD * LEGACY_INNER_PERCENT / scatter.PERCENT_SCALE)
    assert inner.isEnabled()


def test_modern_ring_keeps_zero_committed_before_the_outer_edge(
    make_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch, app: QApplication,  # noqa: F811
    close_views: list[MainWindow],
) -> None:
    window: MainWindow
    objects: ObjectsController
    drive: Drive
    window, objects, drive = open_field(make_window, monkeypatch, app, "modern", "2d", "space")
    close_views.append(window)
    window.shell.right_panel.focus_details("objects")
    centre: WorldPoint
    edge: WorldPoint
    centre, edge = RINGS["space"]
    drive.click(*centre)
    idle(app)
    inner: ValueSlider = window.shell.right_panel.controls["objects.scatter_ring_inner_radius"]
    assert inner.isEnabled() and inner.binding_value() is None
    edit_dimension(inner, 0)
    assert objects.get("scatter_ring_inner_radius") == 0
    drive.click(*edge)
    idle(app)
    assert ring_of(objects).inner == 0
    assert len(shown(window, "2d").field.outlines) == 1


def test_modern_ring_release_highlights_the_inner_handle(
    make_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch, app: QApplication,  # noqa: F811
    close_views: list[MainWindow],
) -> None:
    window, objects, drive = open_field(make_window, monkeypatch, app, "modern", "2d", "space")
    close_views.append(window)
    centre, outer_edge = RINGS["space"]
    drive.click(*centre)
    drive.click(*outer_edge)
    assert objects.set("scatter_ring_inner_radius", 0.0)
    idle(app)
    density: DensityTool = objects.density
    drive.move(*centre, held=Qt.NoButton)
    assert density.field_hover == RING_CENTRE_HANDLE
    drive.press(*centre)
    assert density.field_dragging == RING_INNER_HANDLE
    inner_edge: WorldPoint = (centre[0] + DRAG_DISTANCE_WORLD, centre[1])
    drive.move(*inner_edge)
    drive.release(*inner_edge)

    assert density.field_dragging is None
    assert density.field_hover == RING_INNER_HANDLE
    field: FieldOverlay | None = shown(window, "2d").field
    assert field is not None and field.active_index == RING_INNER_HANDLE


def test_modern_ring_keeps_map_unit_precision_when_the_edge_moves(
    make_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch, app: QApplication,  # noqa: F811
    close_views: list[MainWindow],
) -> None:
    window: MainWindow
    objects: ObjectsController
    _drive: Drive
    window, objects, _drive = open_field(make_window, monkeypatch, app, "modern", "2d", "space")
    close_views.append(window)
    density: DensityTool = objects.density
    assert density.field_add_point(*RINGS["space"][0])
    assert objects.set("scatter_ring_inner_radius", FRACTIONAL_INNER_RADIUS_WORLD)
    assert len(density.field_points) == 1
    assert density.field_add_point(*RINGS["space"][1])
    idle(app)
    assert ring_of(objects).inner == pytest.approx(FRACTIONAL_INNER_RADIUS_WORLD)


def test_legacy_outer_handle_keeps_the_inner_percentage(
    make_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch, app: QApplication,  # noqa: F811
    close_views: list[MainWindow],
) -> None:
    window: MainWindow
    objects: ObjectsController
    _drive: Drive
    window, objects, _drive = open_field(make_window, monkeypatch, app, "legacy", "2d", "space")
    close_views.append(window)
    density: DensityTool = objects.density
    assert objects.set("scatter_ring_inner", LEGACY_INNER_PERCENT)
    assert density.field_add_point(0, 0) and density.field_add_point(FIRST_LEGACY_RADIUS_WORLD, 0)
    assert density.field_begin_drag(1) and density.field_drag_to(SECOND_LEGACY_RADIUS_WORLD, 0)
    assert density.field_end_drag()
    idle(app)
    assert objects.get("scatter_ring_inner") == LEGACY_INNER_PERCENT
    assert ring_of(objects).inner / ring_of(objects).outer == pytest.approx(LEGACY_INNER_PERCENT / scatter.PERCENT_SCALE)


def test_legacy_ring_remains_placeable_when_full_inner_percentage_is_entered(
    make_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch, app: QApplication,  # noqa: F811
    close_views: list[MainWindow],
) -> None:
    window: MainWindow
    objects: ObjectsController
    drive: Drive
    window, objects, drive = open_field(make_window, monkeypatch, app, "legacy", "2d", "space")
    close_views.append(window)
    window.placement_dock.show()
    idle(app)
    inner: QSpinBox = window.placement_dock.findChild(QSpinBox, "objects.scatter_ring_inner")
    centre: WorldPoint
    edge: WorldPoint
    centre, edge = RINGS["space"]
    drive.click(*centre)
    drive.click(*edge)
    idle(app)
    assert inner.isVisibleTo(window) and inner.isEnabled()
    edit_dimension(inner, scatter.PERCENT_SCALE)
    idle(app)
    ring: scatter.Ring | None = ring_of(objects)
    assert isinstance(ring, scatter.Ring) and ring.inner < ring.outer
    assert inner.maximum() < scatter.PERCENT_SCALE
    assert objects.scatter_ghosts
    drive.key(Qt.Key_Return)
    assert window.document.history.labels[-1] == LABEL


def test_legacy_shape_list_stays_usable_after_modern_rectangle(
    make_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch, app: QApplication,  # noqa: F811
    close_views: list[MainWindow],
) -> None:
    window: MainWindow
    objects: ObjectsController
    _drive: Drive
    window, objects, _drive = open_field(make_window, monkeypatch, app, "modern", "2d", "space", shape="Rectangle")
    close_views.append(window)
    sync_shell_panels: Callable[[], None] = window._sync_shell_panels

    def fail_legacy_sync() -> None:
        sync_shell_panels()
        if window.shell.name == "legacy":
            raise RuntimeError("Legacy switch failed after mounting")

    with monkeypatch.context() as patch:
        patch.setattr(window, "_sync_shell_panels", fail_legacy_sync)
        assert not switch(window, app, "legacy")[0]
    assert window.shell.name == "modern" and objects.get("scatter_shape") == "Rectangle"

    assert switch(window, app, "legacy") == (True, "")
    window.placement_dock.show()
    idle(app)
    shape: QComboBox = window.placement_dock.findChild(QComboBox, "objects.scatter_shape")
    assert [shape.itemText(index) for index in range(shape.count())] == ["Brush", "Ring", "Polygon"]
    assert shape.currentText() == objects.get("scatter_shape") == "Brush"


@pytest.mark.parametrize("shape", ["Ring", "Rectangle"])
def test_field_handle_drag_obeys_the_dimension_ranges(
    make_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch, app: QApplication,  # noqa: F811
    close_views: list[MainWindow], shape: str,
) -> None:
    window: MainWindow
    objects: ObjectsController
    _drive: Drive
    window, objects, _drive = open_field(make_window, monkeypatch, app, "modern", "2d", "space", shape=shape)
    close_views.append(window)
    density: DensityTool = objects.density
    assert density.field_add_point(0, 0)
    assert density.field_add_point(*RINGS["space"][1])
    dimension_names: tuple[str, ...]
    edge_index: int
    target: WorldPoint
    if shape == "Ring":
        dimension_names = ("scatter_ring_outer_radius",)
        edge_index = 1
        target = (OVERSIZE_DIMENSION_WORLD, 0.0)
    else:
        dimension_names = ("scatter_rectangle_width", "scatter_rectangle_height")
        edge_index = len(CORNERS["space"]) // 2
        target = (OVERSIZE_DIMENSION_WORLD, -OVERSIZE_DIMENSION_WORLD)
    assert density.field_begin_drag(edge_index) and density.field_drag_to(*target)
    assert density.field_end_drag()
    maximum_world: float = objects.setting(dimension_names[0]).bounds(objects)[1]
    for name in dimension_names:
        assert objects.get(name) == pytest.approx(maximum_world)
    expected: WorldPoint = (maximum_world, 0.0 if shape == "Ring" else -maximum_world)
    assert density.field_handles()[edge_index] == pytest.approx(expected)


def test_leaving_brush_stops_its_pending_preview(
    make_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch, app: QApplication,  # noqa: F811
    close_views: list[MainWindow],
) -> None:
    window: MainWindow
    objects: ObjectsController
    _drive: Drive
    window, objects, _drive = open_field(make_window, monkeypatch, app, "legacy", "2d", "space", shape="Brush")
    close_views.append(window)
    density: DensityTool = objects.density
    assert density.begin(RINGS["space"][0])
    with monkeypatch.context() as patch:
        patch.setattr(density, "_ready", lambda _document: False)
        density.refresh()
        assert density._replay_timer.isActive()
    assert window.controllers.session_controller.set("tool", "Cinematics")
    assert density.stroke is None
    assert not density._replay_timer.isActive()


def test_polygon_midpoint_drag_inserts_corner(
    make_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch, app: QApplication,
    view: str, close_views: list[MainWindow],
) -> None:
    window, objects, drive = open_field(make_window, monkeypatch, app, "modern", view, "space", shape="Polygon")
    close_views.append(window)
    for corner in CORNERS["space"]:
        drive.click(*corner)
    idle(app)
    midpoint: tuple[float, float] = shown(window, view).field.midpoints[0]
    target: tuple[float, float] = (midpoint[0], midpoint[1] - DRAG_DISTANCE_WORLD)
    drive.click(*midpoint)
    assert len(objects.density.field_points) == len(CORNERS["space"])
    drive.press(*midpoint)
    drive.move(*target)
    drive.release(*target)
    idle(app)
    points: list[tuple[float, float]] = objects.density.field_points
    assert len(points) == len(CORNERS["space"]) + 1
    assert points[1] == pytest.approx(target, abs=MAP_PICK_TOLERANCE_WORLD)
    assert tuple(points) == objects.density.stroke.shape.points


def test_rectangle_drag_dimensions_and_commit(
    make_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch, app: QApplication,
    view: str, close_views: list[MainWindow],
) -> None:
    window, objects, drive = open_field(make_window, monkeypatch, app, "modern", view, "space", shape="Rectangle")
    close_views.append(window)
    window.shell.right_panel.focus_details("objects")
    first, _next, opposite, _last = CORNERS["space"]
    drive.press(*first)
    drive.move(*opposite)
    drive.release(*opposite)
    idle(app)
    controls: dict[str, QWidget] = window.shell.right_panel.controls
    width: ValueSlider = controls["objects.scatter_rectangle_width"]
    height: ValueSlider = controls["objects.scatter_rectangle_height"]
    handles: tuple[tuple[float, float], ...] = shown(window, view).field.handles
    assert len(handles) == len(CORNERS["space"])
    assert width.binding_value() == pytest.approx(opposite[0] - first[0], abs=MAP_PICK_TOLERANCE_WORLD)
    assert height.binding_value() == pytest.approx(opposite[1] - first[1], abs=MAP_PICK_TOLERANCE_WORLD)
    drive.press(*handles[1])
    drive.move(handles[1][0] + DRAG_DISTANCE_WORLD, handles[1][1])
    drive.release(handles[1][0] + DRAG_DISTANCE_WORLD, handles[1][1])
    idle(app)
    assert width.binding_value() == pytest.approx(
        opposite[0] - first[0] + DRAG_DISTANCE_WORLD, abs=MAP_PICK_TOLERANCE_WORLD,
    )
    edit_dimension(width, TEST_RECTANGLE_WIDTH_WORLD)
    edit_dimension(height, TEST_RECTANGLE_HEIGHT_WORLD)
    idle(app)
    assert objects.get("scatter_rectangle_width") == TEST_RECTANGLE_WIDTH_WORLD
    assert objects.get("scatter_rectangle_height") == TEST_RECTANGLE_HEIGHT_WORLD
    shape: scatter.PolygonShape = objects.density.stroke.shape
    left, bottom, right, top = shape.bbox
    assert right - left == pytest.approx(TEST_RECTANGLE_WIDTH_WORLD)
    assert top - bottom == pytest.approx(TEST_RECTANGLE_HEIGHT_WORLD)
    ghosts: tuple = objects.scatter_ghosts
    assert ghosts and inside(shape, ghosts).all()
    drive.keys.setFocus()
    drive.key(Qt.Key_Return)
    assert window.document.history.labels == (LABEL,)
    assert np.array_equal(bits([ghost[1] for ghost in ghosts]), bits([obj.position for obj in window.document.objects]))


def test_density_accepts_a_quarter(
    make_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch, app: QApplication,
    close_views: list[MainWindow],
) -> None:
    window, objects, _drive = open_field(make_window, monkeypatch, app, "modern", "2d", "space")
    close_views.append(window)
    window.shell.right_panel.focus_details("objects")
    control: QWidget = window.shell.right_panel.controls["objects.scatter_density"]
    control.inner.selectAll()
    QTest.keyClicks(control.inner, str(TEST_FIELD_DENSITY))
    QTest.keyClick(control.inner, Qt.Key_Return)
    assert objects.get("scatter_density") == TEST_FIELD_DENSITY
    assert control.text() == str(TEST_FIELD_DENSITY)


def test_spacing_suggestion_waits_for_apply(
    make_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch, app: QApplication,
    close_views: list[MainWindow],
) -> None:
    window, objects, _drive = open_field(make_window, monkeypatch, app, "modern", "2d", "space")
    close_views.append(window)
    window.shell.right_panel.focus_details("objects", "objects.scatter_spacing")
    button: QPushButton = window.findChild(QPushButton, "scatterSpacingSuggestion")
    before: float = objects.get("scatter_spacing")
    assert objects.set("palette", Palette(((SMALL, TEST_PALETTE_WEIGHT),)))
    idle(app)
    assert str(int(BUILTIN_ROCK_SPACING_WORLD)) not in button.text()
    assert objects.set("palette", ROCKS)
    idle(app)
    assert str(int(BUILTIN_ROCK_SPACING_WORLD)) in button.text()
    assert objects.get("scatter_spacing") == before
    QTest.mouseClick(button, Qt.LeftButton)
    assert objects.get("scatter_spacing") == BUILTIN_ROCK_SPACING_WORLD


def test_spacing_suggestion_uses_idle_footprint_during_stroke(
    make_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch, app: QApplication,
    close_views: list[MainWindow],
) -> None:
    window, objects, _drive = open_field(make_window, monkeypatch, app, "modern", "2d", "land", shape="Brush")
    window.shell.right_panel.focus_details("objects", "objects.scatter_spacing")
    close_views.append(window)
    document: MapDocument = window.document
    fresh_type: str = "INDEX_ONLY"
    read_footprint: Mock = Mock(return_value=(TEST_FOOTPRINT_WIDTH_WORLD, TEST_FOOTPRINT_HEIGHT_WORLD, 0.0, 0.0))
    monkeypatch.setattr(document, "obstacle_footprint", read_footprint)
    density: DensityTool = objects.density
    assert density.begin(RINGS["land"][0])
    assert objects.set("palette", Palette(((fresh_type, TEST_PALETTE_WEIGHT),)))
    read_footprint.assert_not_called()
    idle(app)
    read_footprint.assert_called_once_with(crc(fresh_type))
    button: QPushButton = window.findChild(QPushButton, "scatterSpacingSuggestion")
    expected_world: float = math.hypot(TEST_FOOTPRINT_WIDTH_WORLD, TEST_FOOTPRINT_HEIGHT_WORLD)
    assert button.isVisible() and f"{expected_world:.1f}" in button.text()
    assert density.cancel()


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


def test_handle_drag_replays_with_a_throttle(
    make_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch, app: QApplication,
    shell: str, view: str, close_views: list[MainWindow],
) -> None:
    window, objects, drive = open_field(make_window, monkeypatch, app, shell, view, "space")
    close_views.append(window)
    density = objects.density
    (cx, cy), (ex, ey) = RINGS["space"]
    drive.click(cx, cy)
    drive.click(ex, ey)
    idle(app)
    radius_key: str = "scatter_ring_outer_radius"
    radius_before_drag: float = objects.get(radius_key)
    replay: Mock = Mock(wraps=scatter.area_points)
    monkeypatch.setattr(scatter, "area_points", replay)

    timer: QTimer = density._replay_timer
    start_timer: Callable[[int], None] = timer.start
    is_timer_active: Callable[[], bool] = timer.isActive
    schedule_drag_preview: Mock = Mock(side_effect=timer.setInterval)

    def start_replay(delay_ms: int) -> None:
        # Hold drag previews for manual delivery so slow moves cannot run out the timer.
        if delay_ms > 0:
            schedule_drag_preview(delay_ms)
            return
        schedule_drag_preview.reset_mock()
        start_timer(delay_ms)

    def is_replay_active() -> bool:
        return schedule_drag_preview.called or is_timer_active()

    monkeypatch.setattr(timer, "start", start_replay)
    monkeypatch.setattr(timer, "isActive", is_replay_active)
    drive.move(ex, ey, held=Qt.NoButton)                 # the hover finds the handle
    assert density.field_hover == 1
    drive.press(ex, ey)
    assert density.field_dragging == 1
    outlines: list[tuple[WorldPoint, ...]] = []
    for step in range(1, DRAG_MOVE_COUNT + 1):
        drive.move(ex + DRAG_STEP_WORLD * step, ey)
        outlines.append(shown(window, view).field.outlines[0])
    replay.assert_not_called()
    assert objects.get(radius_key) == radius_before_drag
    radius = math.hypot(*(np.subtract(density.field_points[1], density.field_points[0])))
    assert radius == pytest.approx(ex - cx + DRAG_DISTANCE_WORLD, abs=MAP_PICK_TOLERANCE_WORLD)
    assert len(set(outlines)) == DRAG_MOVE_COUNT
    idle(app)
    replay.assert_not_called()
    schedule_drag_preview.assert_called_once_with(FIELD_PREVIEW_INTERVAL_MS)
    assert timer.isSingleShot()
    schedule_drag_preview.reset_mock()
    timer.timeout.emit()
    idle(app)
    schedule_drag_preview.assert_not_called()
    replay.assert_called_once()
    assert density.field_dragging == 1
    assert ring_of(objects).outer == pytest.approx(radius)
    assert objects.get(radius_key) == pytest.approx(radius)
    replay.reset_mock()
    drive.move(ex + FINAL_DRAG_DISTANCE_WORLD, ey)
    schedule_drag_preview.assert_called_once_with(FIELD_PREVIEW_INTERVAL_MS)
    drive.release(ex + FINAL_DRAG_DISTANCE_WORLD, ey)
    assert density.field_dragging is None
    replay.assert_not_called()
    assert objects.get(radius_key) > radius
    idle(app)
    replay.assert_called_once()
    assert ring_of(objects).outer > radius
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


def test_field_rows_follow_each_shells_layout(
    make_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch, app: QApplication,
    shell: str, close_views: list[MainWindow],
) -> None:
    from test_ui_scatter_zspread import field_box
    window, objects, drive = open_field(make_window, monkeypatch, app, shell, "2d", "space")
    close_views.append(window)
    if shell == "modern":
        window.shell.right_panel.focus_details("objects")
        app.processEvents()
        controls: dict[str, QWidget] = window.shell.right_panel.controls
        dimension_keys: tuple[str, ...] = ("objects.scatter_shape", "objects.scatter_ring_outer_radius",
                                           "objects.scatter_ring_inner_radius")
        scatter_group: QGroupBox = controls["objects.scatter_shape"].parentWidget()
        assert scatter_group.title() == "Scatter"
        layout: DetailsForm = scatter_group.layout()
        rows: list[int] = [layout.getWidgetPosition(layout.setting_row(controls[key]))[0] for key in dimension_keys]
        assert all(row >= 0 for row in rows) and rows == sorted(rows)
        assert controls["objects.palette_preset"].parentWidget().title() == "Contents"
        return
    window.placement_dock.show()
    app.processEvents()
    controls = {key: widget for key in FIELD_ORDER for widget in window.shell.binder.widgets[key]
                if window.placement_dock.isAncestorOf(widget)}
    box: QGroupBox | None = field_box(window)
    assert box is not None
    legacy_layout = box.layout()
    rows = [legacy_layout.indexOf(controls[key]) for key in FIELD_ORDER]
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
    window, objects, drive = open_field(make_window, monkeypatch, app, shell, "2d", "space")
    close_views.append(window)
    menu = window.scatter_field_menu.actions()
    labels = [action.text() for action in menu]
    assert labels[:2] == ["Place field", "Cancel field"] and "Z spread ±50" in labels
    for cid in ("objects.field_apply", "objects.field_cancel"):
        assert cid in window.shell.reachable()
        assert window.command_actions[cid] in menu
    radius_key: str = "scatter_ring_inner" if shell == "legacy" else "scatter_ring_inner_radius"
    for key in ("objects.scatter_shape", f"objects.{radius_key}"):
        assert key in window.shell.reachable()
    apply = window.command_actions["objects.field_apply"]
    assert not apply.isEnabled()
    drive.click(*RINGS["space"][0])
    drive.click(*RINGS["space"][1])
    idle(app)
    assert apply.isEnabled()
    if shell == "modern":
        button: QPushButton = window.shell.right_panel.findChild(QPushButton, "objects.field_apply")
        assert button.isVisibleTo(window) and button.isEnabled()
        QTest.mouseClick(button, Qt.LeftButton)
    else:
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
