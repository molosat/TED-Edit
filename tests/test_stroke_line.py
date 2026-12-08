"""Exercise straight-stroke anchors, history and routing through real editors."""

from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from editing_helpers import (  # noqa: F401
    app, big_map, fake_3d, flat_map, hub, legacy_window, make_editable_map, make_window,
)
from tededit.brushes import BrushTip
from tededit.controllers import Controllers
from tededit.controllers.schema import Registry
from tededit.controllers.terrain import StrokeEngine
from tededit.document import MapDocument
from tededit.raster import grid_to_world
from tededit.shaping import CELL
from tededit.templates import TemplateChoice
from tededit.ui.main_window import MainWindow
from tededit.ui.map_view import MapView
from tededit.ui.viewport_input import ViewportInput
from test_shortcut_registry import lookup
from test_viewport_input import FakeSurface, mouse, mouse_move, router, select, surface  # noqa: F401

START_GRID = (10, 10)
END_GRID = (60, 10)
MIDPOINT_CELL = (10, 35)
OFF_LINE_CELL = (40, 35)
EDGE_BRUSH_RADIUS_WORLD = 120.0
EDGE_HIT_RADIUS_RATIO = 0.5
EDGE_TEST_VIEW_SCALE_RATIO = 2.0
TEXTURE_PAINT_SLOT = 1
TIP_SIDE_PX = 4


def test_finished_stroke_sets_the_family_last_point(hub: Controllers) -> None:
    strokes: StrokeEngine = hub.strokes
    hub.session_controller.set("tool", "Raise")
    end_grid = (30, 10)
    strokes.begin(*START_GRID)
    strokes.move(*end_grid)
    strokes.end()
    assert strokes.last_point("height") == end_grid
    hub.session_controller.set("tool", "Lower")
    assert strokes.last_point("height") == end_grid
    assert strokes.last_point("texture") is None


@pytest.mark.parametrize("cadence", ["Spaced", "Original"])
def test_line_to_is_one_undo_step_along_the_segment(hub: Controllers, big_map: MapDocument, cadence: str) -> None:
    hub.session_controller.set("tool", "Raise")
    hub.height.set("cadence", cadence)
    strokes: StrokeEngine = hub.strokes
    strokes.begin(*START_GRID)
    strokes.end()
    undo_depth: int = len(big_map.history.labels)
    assert strokes.line_to(*END_GRID)
    assert len(big_map.history.labels) == undo_depth + 1
    assert big_map.heights[MIDPOINT_CELL] > 0 and big_map.heights[OFF_LINE_CELL] == 0
    assert strokes.last_point("height") == END_GRID
    big_map.undo()
    assert big_map.heights[MIDPOINT_CELL] == 0 and strokes.last_point("height") == END_GRID
    big_map.redo()
    assert big_map.heights[MIDPOINT_CELL] > 0 and strokes.last_point("height") == END_GRID


def test_cancelled_stroke_and_new_map_leave_no_stale_point(hub: Controllers, tmp_path: Path) -> None:
    strokes: StrokeEngine = hub.strokes
    hub.session_controller.set("tool", "Raise")
    document: MapDocument = hub.session.map_document
    strokes.begin(*START_GRID)
    document.history.cancel_stroke()
    hub.end_stroke()
    assert strokes.last_point("height") is None
    strokes.begin(*START_GRID)
    strokes.end()
    assert strokes.last_point("height") == START_GRID
    replacement_dir: Path = tmp_path / "replacement"
    replacement_dir.mkdir()
    replacement: MapDocument = make_editable_map(replacement_dir, np.zeros_like(document.heights))
    hub.session.set_document("map", replacement)
    assert strokes.last_point("height") is None


def test_shift_click_resolves_to_line_only_for_line_tools(hub: Controllers) -> None:
    registry: Registry = hub.registry
    for tool, family in (("Raise", "height"), ("Paint texture", "texture")):
        hub.session_controller.set("tool", tool)
        hub.strokes.begin(*START_GRID)
        hub.strokes.end()
        assert hub.strokes.last_point(family) == START_GRID
        assert lookup(registry, tool, ("LMB",), ("Shift",)).operation_id == "terrain.line"
    for tool in ("Plateau", "Protect", "Fill texture", "Fill passability", "Mask polygon"):
        assert lookup(registry, tool, ("LMB",), ("Shift",)).operation_id == "shape.lasso"
    hub.objects.set("placement_type", TemplateChoice("TYPE", "index"))
    assert lookup(registry, "Select", ("LMB",), ("Shift",)).operation_id == "objects.place"


def test_2d_shift_click_falls_back_then_draws_a_line(
    legacy_window: MainWindow, app: QApplication, big_map: MapDocument,
) -> None:
    window: MainWindow = legacy_window
    window.view_host.show_workspace("2d")
    window.controllers.session_controller.set("tool", "Raise")
    app.processEvents()
    view: MapView = window.view
    start: QPoint = view.mapFromScene(view.grid_to_scene(*START_GRID))
    end: QPoint = view.mapFromScene(view.grid_to_scene(*END_GRID))
    QTest.mouseClick(view.viewport(), Qt.LeftButton, Qt.ShiftModifier, start)
    assert len(big_map.history.labels) == 1 and big_map.heights[MIDPOINT_CELL] == 0
    QTest.mouseMove(view.viewport(), end)
    QTest.keyPress(view, Qt.Key_Shift)
    assert view._feature_overlays.stroke_line is not None
    QTest.keyRelease(view, Qt.Key_Shift)
    assert view._feature_overlays.stroke_line is None
    QTest.mouseClick(view.viewport(), Qt.LeftButton, Qt.ShiftModifier, end)
    assert len(big_map.history.labels) == 2 and big_map.heights[MIDPOINT_CELL] > 0


def test_2d_shift_click_outside_the_map_paints_to_the_edge(
    legacy_window: MainWindow, app: QApplication, big_map: MapDocument,
) -> None:
    window: MainWindow = legacy_window
    window.view_host.show_workspace("2d")
    window.controllers.session_controller.set("tool", "Raise")
    assert window.controllers.height.set("radius", EDGE_BRUSH_RADIUS_WORLD)
    app.processEvents()
    view: MapView = window.view
    view.show_pose(*grid_to_world(*START_GRID), EDGE_TEST_VIEW_SCALE_RATIO)
    start: QPoint = view.mapFromScene(view.grid_to_scene(*START_GRID))
    outside_x_grid: float = -EDGE_HIT_RADIUS_RATIO * EDGE_BRUSH_RADIUS_WORLD / CELL
    end: QPoint = view.mapFromScene(view.grid_to_scene(outside_x_grid, START_GRID[1]))
    assert view.viewport().rect().contains(end) and view.pick_terrain(QPointF(end)) is None
    QTest.mouseClick(view.viewport(), Qt.LeftButton, Qt.NoModifier, start)
    assert big_map.heights[START_GRID[1], 0] == 0
    QTest.mouseClick(view.viewport(), Qt.LeftButton, Qt.ShiftModifier, end)
    assert big_map.heights[START_GRID[1], 0] > 0


def test_texture_shift_click_paints_a_line_with_a_height_image_enabled(
    legacy_window: MainWindow, app: QApplication, big_map: MapDocument,
) -> None:
    window: MainWindow = legacy_window
    window.view_host.show_workspace("2d")
    window.controllers.session_controller.set("tool", "Raise")
    tip_pixels: np.ndarray = np.ones((TIP_SIDE_PX, TIP_SIDE_PX), dtype=np.float32)
    window.controllers.height.tip = BrushTip(tip_pixels, "test image")
    assert window.controllers.height.set("tip_enabled", True)
    window.controllers.session_controller.set("tool", "Paint texture")
    window.controllers.texture.set("slot", TEXTURE_PAINT_SLOT)
    app.processEvents()
    assert window.controllers.height.tip_active()
    view: MapView = window.view
    start: QPoint = view.mapFromScene(view.grid_to_scene(*START_GRID))
    end: QPoint = view.mapFromScene(view.grid_to_scene(*END_GRID))
    QTest.mouseClick(view.viewport(), Qt.LeftButton, Qt.NoModifier, start)
    assert big_map.layers[MIDPOINT_CELL] == 0
    QTest.mouseClick(view.viewport(), Qt.LeftButton, Qt.ShiftModifier, end)
    assert big_map.layers[MIDPOINT_CELL] == TEXTURE_PAINT_SLOT


def test_3d_shift_previews_and_ctrl_shift_inverts(
    router: ViewportInput, hub: Controllers, surface: FakeSurface, big_map: MapDocument,
) -> None:
    select(router, hub, "Raise")
    hub.strokes.begin(*START_GRID)
    hub.strokes.end()
    surface.pick = END_GRID
    router.move(mouse_move(*END_GRID, buttons=Qt.NoButton))
    router.key_press(QKeyEvent(QEvent.Type.KeyPress, Qt.Key_Shift, Qt.ShiftModifier))
    assert router._feature_overlays.stroke_line == (grid_to_world(*START_GRID), grid_to_world(*END_GRID))
    router.press(mouse(Qt.LeftButton, Qt.ControlModifier | Qt.ShiftModifier))
    assert big_map.heights[MIDPOINT_CELL] < 0 and hub.strokes.last_point("height") == END_GRID
    router.leave()
    assert router._feature_overlays.stroke_line is None
