"""Check spline appearance, style swaps and device scaling offscreen."""

# ruff: noqa: F811

from collections.abc import Iterator
from dataclasses import replace

import numpy as np
import pytest
from editing_helpers import app, object_map  # noqa: F401
from OpenGL import GL
from PySide6.QtCore import QPointF
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QApplication
from test_terrain3d_editing import GLRecorder

from tededit import overlay_shapes
from tededit.brushes import Brush
from tededit.controllers.object_tools import SplineOverlay
from tededit.d3d.camera import EditorCamera
from tededit.d3d.objects import ObjectAssets
from tededit.model import MapModel, ObjectInfo
from tededit.overlay_shapes import PointWorld, SelectionBox
from tededit.overlay_style import (
    COLOUR_COLUMN,
    HALF_RATIO,
    MODERN_STYLE,
    VERTEX_COLUMNS,
    apply_opacity,
)
from tededit.ui import terrain3d
from tededit.ui.map_view import MapView
from tededit.ui.terrain3d import Terrain3DView
from tededit.ui.viewport_input import ObjectOverlays

VIEW_WIDTH_PX = 400
VIEW_HEIGHT_PX = 280
BACKGROUND = QColor("#808080")
AMBER_RGB = np.array([255, 176, 32])
WHITE_CHANNEL_MIN = 244
CORE_COVERAGE_CHANNEL_MIN = 180
RGB_CHANNELS = 3
RGBA_CHANNELS = 4
PROBE_RADIUS_PX = 5
GHOST_COUNT = 500
GHOST_VIEWPORT_PX = (1280, 720)
GHOST_VERTEX_LIMIT = 12
PIXEL_TOLERANCE_PX = 1.0
HANDLE_RIM_SAMPLE_CHANNEL = 88
TERRAIN_RAISE_WORLD = 100.0
SCENE_CENTRE = QPointF(0, 0)
VIEW_SCALE_RATIO = 5
POINTS_WORLD = ((-500.0, 0.0, 0.0), (0.0, 0.0, 0.0), (500.0, 0.0, 0.0))
CURVE_SAMPLE_WORLD = (-240.0, 0.0, 0.0)
GHOST_WORLD = (240.0, 200.0, 0.0)
GHOST_HEADING_DEGREES = 0.0
ACTIVE_INDEX = 1
DRAFT = ObjectOverlays(
    spline=SplineOverlay(
        POINTS_WORLD,
        POINTS_WORLD,
        ((1, GHOST_WORLD, GHOST_HEADING_DEGREES),),
        active_index=ACTIVE_INDEX,
    )
)
CAMERA = EditorCamera((0, 0, 0), 89, 0, 1300)
BRUSH_RADIUS_WORLD = 220.0
BRUSH_MOVE_GRID = (1.0, 1.0)
BRUSH_STAMP_SAMPLE = (10, 10)
BOUNDARY_SAMPLE = (6, 6)
BRUSH_FILL_PROBE_SCENE = QPointF(2, 0)
DIM_BOUNDS = ((120.0, 120.0), (280.0, 280.0))
DIM_MODEL_GRID = 21
DIM_INSIDE_GRID = QPointF(10, -10)
DIM_OUTSIDE_GRID = QPointF(3, -10)
DIM_BACKGROUND_GRID = QPointF(-3, -10)
DIM_BOUNDARY_GRID = QPointF(6, -10)
DIM_RGB_TOLERANCE = 1


@pytest.fixture
def map_view(app: QApplication) -> Iterator[MapView]:
    view = MapView()
    view.resize(VIEW_WIDTH_PX, VIEW_HEIGHT_PX)
    view.setBackgroundBrush(BACKGROUND)
    view.scale(VIEW_SCALE_RATIO, VIEW_SCALE_RATIO)
    view.show()
    view.centerOn(SCENE_CENTRE)
    app.processEvents()
    yield view
    view.close()


def _rgb(image: QImage) -> np.ndarray:
    image = image.convertToFormat(QImage.Format.Format_RGBA8888)
    return (
        np.frombuffer(image.constBits(), dtype=np.uint8)
        .reshape(image.height(), image.width(), RGBA_CHANNELS)[:, :, :RGB_CHANNELS]
        .copy()
    )


def _check_spline_pixels(
    plain: np.ndarray, marked: np.ndarray, curve_px: np.ndarray, active_px: np.ndarray
) -> None:
    curve_x, curve_y = np.rint(curve_px).astype(int)
    curve = marked[curve_y - PROBE_RADIUS_PX : curve_y + PROBE_RADIUS_PX + 1, curve_x]
    background = plain[
        curve_y - PROBE_RADIUS_PX : curve_y + PROBE_RADIUS_PX + 1, curve_x
    ]
    assert np.any(np.all(curve >= WHITE_CHANNEL_MIN, axis=1))
    assert np.any(np.all(curve < background, axis=1))
    active_x, active_y = np.rint(active_px).astype(int)
    np.testing.assert_array_equal(marked[active_y, active_x], AMBER_RGB)


def test_map_view_spline_style_hot_swap(map_view: MapView) -> None:
    plain = _rgb(map_view.viewport().grab().toImage())
    map_view.set_object_overlays(DRAFT)
    legacy = _rgb(map_view.viewport().grab().toImage())
    assert not np.array_equal(legacy, plain)
    map_view.set_overlay_style("modern")
    grab = map_view.viewport().grab()
    modern = _rgb(grab.toImage())
    ratio: float = grab.devicePixelRatio()
    curve, active, ghost = (
        map_view.project((CURVE_SAMPLE_WORLD, POINTS_WORLD[ACTIVE_INDEX], GHOST_WORLD))
        * ratio
    )
    _check_spline_pixels(plain, modern, curve, active)
    ghost_x, ghost_y = np.rint(ghost).astype(int)
    assert np.all(modern[ghost_y, ghost_x] > plain[ghost_y, ghost_x])
    tick_px = round(
        (MODERN_STYLE.ghost_radius_px + MODERN_STYLE.ghost_tick_px * HALF_RATIO) * ratio
    )
    assert np.all(
        modern[ghost_y - tick_px, ghost_x] > plain[ghost_y - tick_px, ghost_x]
    )
    map_view.set_overlay_style("legacy")
    np.testing.assert_array_equal(_rgb(map_view.viewport().grab().toImage()), legacy)
    map_view.set_overlay_style("modern")
    np.testing.assert_array_equal(_rgb(map_view.viewport().grab().toImage()), modern)
    assert map_view._object_overlays is DRAFT


def test_map_view_modern_brush_paints_centre_and_fill(map_view: MapView) -> None:
    cursor: QPointF = SCENE_CENTRE
    dot = map_view.mapFromScene(cursor)
    fill = map_view.mapFromScene(cursor + BRUSH_FILL_PROBE_SCENE)
    plain: np.ndarray = _rgb(map_view.viewport().grab().toImage())
    map_view.set_overlay_style("modern")
    map_view._cursor_point = cursor
    map_view.set_brush(Brush(radius=BRUSH_RADIUS_WORLD))
    marked: np.ndarray = _rgb(map_view.viewport().grab().toImage())
    assert (marked[dot.y(), dot.x()] >= WHITE_CHANNEL_MIN).all()
    assert (marked[fill.y(), fill.x()] > plain[fill.y(), fill.x()]).all()


def test_opengl_modern_brush_changes_screen_rows(app: QApplication) -> None:
    view = Terrain3DView()
    try:
        view.resize(*GHOST_VIEWPORT_PX)
        view.camera = CAMERA
        view.set_overlay_style("modern")
        view.set_hover((0.0, 0.0))
        view.set_brush(Brush(radius=BRUSH_RADIUS_WORLD))
        rows: np.ndarray = view.ground_overlay_screen_rows(*GHOST_VIEWPORT_PX, 1.0)
        colours: np.ndarray = rows[:, COLOUR_COLUMN].view(np.uint32)
        brush_fill: int = apply_opacity(
            MODERN_STYLE.neutral_argb, MODERN_STYLE.brush_fill_ratio
        )
        assert {MODERN_STYLE.neutral_argb, brush_fill} <= set(colours)
        view.set_overlay_style("legacy")
        assert not len(view.ground_overlay_screen_rows(*GHOST_VIEWPORT_PX, 1.0))
    finally:
        view.close()


def test_opengl_brush_move_reuses_guide_geometry(
    app: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    view: Terrain3DView = Terrain3DView()
    try:
        model: MapModel = object_map().to_model()
        view.set_model(model)
        view.camera = CAMERA
        view.set_overlay_style("modern")
        view.set_playable_bounds(DIM_BOUNDS)
        view.set_selection((model.objects[0].objectid,))
        view.set_brush(Brush(radius=BRUSH_RADIUS_WORLD))
        view.set_hover((0.0, 0.0))
        first_rows: np.ndarray = view.ground_overlay_screen_rows(*GHOST_VIEWPORT_PX, 1.0)

        def refuse_support_rebuild(brush: Brush) -> np.ndarray:
            pytest.fail("Moving the brush rebuilt its support or the selection support")

        def refuse_boundary_rebuild(
            bounds: overlay_shapes.WorldBounds | None,
            heights: np.ndarray | None,
            surface: overlay_shapes.Surface,
        ) -> tuple[overlay_shapes.Polyline, ...]:
            pytest.fail("Moving the brush rebuilt the map edge")

        monkeypatch.setattr(overlay_shapes, "outline_unit", refuse_support_rebuild)
        monkeypatch.setattr(terrain3d, "boundary_shapes", refuse_boundary_rebuild)
        view.set_hover(BRUSH_MOVE_GRID)
        moved_rows: np.ndarray = view.ground_overlay_screen_rows(*GHOST_VIEWPORT_PX, 1.0)
        assert len(moved_rows)
        assert not np.array_equal(moved_rows[:, :2], first_rows[:, :2])
    finally:
        view.close()


def test_opengl_brush_only_move_rebuilds_only_brush_screen_rows(
    app: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    view: Terrain3DView = Terrain3DView()
    view.resize(*GHOST_VIEWPORT_PX)
    try:
        model: MapModel = object_map().to_model()
        view.set_model(model)
        view.camera = CAMERA
        view.set_overlay_style("modern")
        view.set_playable_bounds(DIM_BOUNDS)
        view.set_selection((model.objects[0].objectid,))
        view.set_object_overlays(DRAFT)
        view.set_brush(Brush(radius=BRUSH_RADIUS_WORLD))
        view.set_hover((0.0, 0.0))
        recorder: GLRecorder = GLRecorder()
        monkeypatch.setattr(terrain3d, "GL", recorder)
        monkeypatch.setattr(view, "_compile", lambda vertex, fragment: 1)
        view._draw_screen_spline()
        static_rows: terrain3d._StaticGroundScreen | None = view._static_ground_screen
        spline_rows: np.ndarray = view._screen_spline_rows
        ground_rows: np.ndarray = view._ground_screen_rows
        assert static_rows is not None and len(static_rows.rows) and len(spline_rows)

        build_rows = terrain3d.ground_screen_triangles
        rebuilt_roles: list[overlay_shapes.ShapeRole] = []

        def record_ground_rows(
            shapes: tuple[overlay_shapes.Polyline | overlay_shapes.Marker, ...],
            camera_view: np.ndarray,
            projection: np.ndarray,
            width_px: int,
            height_px: int,
            ratio: float,
        ) -> np.ndarray:
            rebuilt_roles.extend(shape.role for shape in shapes)
            return build_rows(shapes, camera_view, projection, width_px, height_px, ratio)

        monkeypatch.setattr(terrain3d, "ground_screen_triangles", record_ground_rows)
        view.set_hover(BRUSH_MOVE_GRID)
        view._draw_screen_spline()
        view._draw_screen_spline()

        assert rebuilt_roles == [
            overlay_shapes.ShapeRole.BRUSH_OUTER,
            overlay_shapes.ShapeRole.BRUSH_HALF,
            overlay_shapes.ShapeRole.BRUSH_CENTRE,
        ]
        assert view._static_ground_screen is static_rows
        assert view._screen_spline_rows is spline_rows
        assert not np.array_equal(view._ground_screen_rows[:, :2], ground_rows[:, :2])
    finally:
        view.close()


def test_opengl_static_guides_follow_only_height_edits_under_their_paths(
    app: QApplication,
) -> None:
    view: Terrain3DView = Terrain3DView()
    try:
        model: MapModel = object_map().to_model()
        view.set_model(model)
        view.camera = CAMERA
        view.set_overlay_style("modern")
        view.set_playable_bounds(DIM_BOUNDS)
        view.set_selection((model.objects[0].objectid,))
        original_rows: np.ndarray = view.ground_overlay_screen_rows(*GHOST_VIEWPORT_PX, 1.0)
        original_guides: terrain3d._StaticGroundScreen | None = view._static_ground_screen
        assert original_guides is not None

        heights: np.ndarray = model.heights.copy()
        heights[BRUSH_STAMP_SAMPLE] += TERRAIN_RAISE_WORLD
        view.set_model(replace(model, heights=heights))
        view.ground_overlay_screen_rows(*GHOST_VIEWPORT_PX, 1.0)
        cached_guides: terrain3d._StaticGroundScreen | None = view._static_ground_screen
        assert cached_guides is not None and cached_guides.rows is original_guides.rows

        edge_heights: np.ndarray = heights.copy()
        edge_heights[BOUNDARY_SAMPLE] += TERRAIN_RAISE_WORLD
        view.set_model(replace(model, heights=edge_heights))
        edge_rows: np.ndarray = view.ground_overlay_screen_rows(*GHOST_VIEWPORT_PX, 1.0)
        assert not np.array_equal(edge_rows[:, :2], original_rows[:, :2])
    finally:
        view.close()


def test_opengl_selection_reuses_geometry_without_resolving_objects(
    app: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    view: Terrain3DView = Terrain3DView()
    try:
        model: MapModel = object_map().to_model()
        view.set_model(model)
        view.camera = CAMERA
        view.set_overlay_style("modern")
        view.set_selection((model.objects[0].objectid,))
        build_boxes = terrain3d.selection_box_for_object
        resolved_ids: list[int] = []

        def record_box(
            selected: ObjectInfo,
            position: PointWorld,
            assets: ObjectAssets | None,
        ) -> SelectionBox:
            resolved_ids.append(selected.objectid)
            return build_boxes(selected, position, assets)

        monkeypatch.setattr(terrain3d, "selection_box_for_object", record_box)
        rows: np.ndarray = view.ground_overlay_screen_rows(*GHOST_VIEWPORT_PX, 1.0)
        assert len(rows)
        assert view.ground_overlay_screen_rows(*GHOST_VIEWPORT_PX, 1.0) is rows
        assert resolved_ids == [model.objects[0].objectid]
        view.set_selection((model.objects[-1].objectid,))
        view.ground_overlay_screen_rows(*GHOST_VIEWPORT_PX, 1.0)
        assert resolved_ids == [model.objects[0].objectid, model.objects[-1].objectid]
    finally:
        view.close()


def test_map_view_modern_playable_edge_and_outside_dim(map_view: MapView) -> None:
    model: MapModel = object_map().to_model()
    heights: np.ndarray = np.zeros((DIM_MODEL_GRID, DIM_MODEL_GRID))
    map_view.show_model(
        replace(
            model,
            width=DIM_MODEL_GRID,
            height=DIM_MODEL_GRID,
            heights=heights,
            objects=(),
        )
    )
    map_view.centerOn(DIM_INSIDE_GRID)
    map_view.show_playable_bounds(DIM_BOUNDS)
    map_view.set_overlay_style("modern")
    plain: np.ndarray = _rgb(map_view.viewport().grab().toImage())
    edge = map_view.mapFromScene(DIM_BOUNDARY_GRID)
    assert plain[edge.y(), edge.x()].min() >= WHITE_CHANNEL_MIN
    across: np.ndarray = plain[
        edge.y(), edge.x() - PROBE_RADIUS_PX : edge.x() + PROBE_RADIUS_PX
    ]
    assert across.min() < plain[edge.y(), edge.x() - PROBE_RADIUS_PX].min()
    map_view.set_outside_dim_visible(True)
    dimmed: np.ndarray = _rgb(map_view.viewport().grab().toImage())
    for probe_grid in (DIM_INSIDE_GRID, DIM_BACKGROUND_GRID):
        probe = map_view.mapFromScene(probe_grid)
        np.testing.assert_array_equal(
            plain[probe.y(), probe.x()], dimmed[probe.y(), probe.x()]
        )
    outside = map_view.mapFromScene(DIM_OUTSIDE_GRID)
    np.testing.assert_allclose(
        dimmed[outside.y(), outside.x()],
        plain[outside.y(), outside.x()] * (1 - MODERN_STYLE.outside_dim_ratio),
        atol=DIM_RGB_TOLERANCE,
    )


def test_opengl_spline_ghosts_have_bounded_geometry(app: QApplication) -> None:
    view = Terrain3DView()
    view.resize(*GHOST_VIEWPORT_PX)
    view.camera = CAMERA
    view.set_overlay_style("modern")
    points = (*POINTS_WORLD, (600.0, 100.0, 0.0), (700.0, 0.0, 0.0))
    spline = SplineOverlay(points, points, active_index=ACTIVE_INDEX)
    view.set_object_overlays(ObjectOverlays(spline=spline))
    without_ghosts = view.object_overlay_screen_rows(*GHOST_VIEWPORT_PX, 1.0)
    ghosts = tuple(
        (1, (index - GHOST_COUNT * HALF_RATIO, GHOST_WORLD[1], 0.0), float(index))
        for index in range(GHOST_COUNT)
    )
    view.set_object_overlays(ObjectOverlays(spline=replace(spline, ghosts=ghosts)))
    with_ghosts = view.object_overlay_screen_rows(*GHOST_VIEWPORT_PX, 1.0)
    assert (
        0 < len(with_ghosts) - len(without_ghosts) <= GHOST_COUNT * GHOST_VERTEX_LIMIT
    )
    view.close()


@pytest.mark.parametrize("ratio", [1.5, 2.0])
def test_map_view_spline_dimensions_scale_with_dpi(
    map_view: MapView, ratio: float
) -> None:
    map_view.set_overlay_style("modern")
    map_view.set_object_overlays(DRAFT)
    width_px, height_px = map_view.view_size()
    image = QImage(
        round(width_px * ratio), round(height_px * ratio), QImage.Format.Format_RGBA8888
    )
    image.setDevicePixelRatio(ratio)
    image.fill(BACKGROUND)
    painter = QPainter(image)
    painter.setWorldTransform(map_view.viewportTransform())
    map_view.drawForeground(painter, map_view.sceneRect())
    painter.end()
    pixels = _rgb(image)
    curve, handle = map_view.project((CURVE_SAMPLE_WORLD, POINTS_WORLD[0])) * ratio
    curve_x, curve_y = np.rint(curve).astype(int)
    handle_x, handle_y = np.rint(handle).astype(int)
    half_coverage_width_px: int = int(
        np.count_nonzero(
            np.all(pixels[:, curve_x] >= CORE_COVERAGE_CHANNEL_MIN, axis=1)
        )
    )
    # Half-coverage includes half of the feather on each side of the core.
    expected_width_px: float = (
        MODERN_STYLE.spline_line_px + MODERN_STYLE.feather_px
    ) * ratio
    assert half_coverage_width_px == pytest.approx(
        expected_width_px, abs=PIXEL_TOLERANCE_PX
    )
    handle_top: int = int(
        np.flatnonzero(pixels[:, handle_x, 0] < HANDLE_RIM_SAMPLE_CHANNEL)[0]
    )
    expected_radius_px: float = MODERN_STYLE.handle_radius_px * ratio
    assert handle_y - handle_top == pytest.approx(
        expected_radius_px, abs=PIXEL_TOLERANCE_PX
    )
    assert curve_y == handle_y


@pytest.mark.parametrize("ratio", [1.5, 2.0])
def test_opengl_spline_uses_shared_screen_rows(app: QApplication, ratio: float) -> None:
    view = Terrain3DView()
    view.resize(VIEW_WIDTH_PX, VIEW_HEIGHT_PX)
    view.camera = CAMERA
    view.set_object_overlays(DRAFT)
    view.set_overlay_style("modern")
    assert not len(view.object_overlay_vertices())
    width_px: int = round(VIEW_WIDTH_PX * ratio)
    height_px: int = round(VIEW_HEIGHT_PX * ratio)
    rows = view.object_overlay_screen_rows(width_px, height_px, ratio)
    assert rows.shape[1] == VERTEX_COLUMNS
    colours = rows[:, COLOUR_COLUMN].view(np.uint32)
    ghost_argb: int = apply_opacity(
        MODERN_STYLE.neutral_argb, MODERN_STYLE.ghost_opacity_ratio
    )
    assert {MODERN_STYLE.neutral_argb, MODERN_STYLE.active_argb, ghost_argb} <= set(
        colours
    )
    # The headed preview reaches north by its radius plus the tick length.
    ghost_centre_y_px: float = view.project((GHOST_WORLD,))[0, 1] * ratio
    ghost_top_y_px: float = (
        (1 - rows[colours == ghost_argb, 1].max()) * height_px * HALF_RATIO
    )
    tick_reach_px: float = (
        MODERN_STYLE.ghost_radius_px + MODERN_STYLE.ghost_tick_px
    ) * ratio
    assert ghost_centre_y_px - ghost_top_y_px == pytest.approx(
        tick_reach_px, abs=PIXEL_TOLERANCE_PX
    )
    view.set_overlay_style("legacy")
    assert len(view.object_overlay_vertices())
    assert not len(view.object_overlay_screen_rows(width_px, height_px, ratio))
    view.close()


def test_opengl_rebuilds_spline_screen_rows_when_terrain_changes(
    app: QApplication,
) -> None:
    view = Terrain3DView()
    model = object_map().to_model()
    view.set_model(model)
    view.camera = CAMERA
    view.set_overlay_style("modern")
    view.set_object_overlays(DRAFT)
    rows = view.object_overlay_screen_rows(VIEW_WIDTH_PX, VIEW_HEIGHT_PX, 1.0)
    assert view.object_overlay_screen_rows(VIEW_WIDTH_PX, VIEW_HEIGHT_PX, 1.0) is rows
    view.set_model(replace(model, heights=model.heights + TERRAIN_RAISE_WORLD))
    changed = view.object_overlay_screen_rows(VIEW_WIDTH_PX, VIEW_HEIGHT_PX, 1.0)
    assert not np.array_equal(changed[:, :COLOUR_COLUMN], rows[:, :COLOUR_COLUMN])
    view.close()


def test_opengl_submits_and_caches_blended_spline_triangles(
    app: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    view = Terrain3DView()
    view.resize(VIEW_WIDTH_PX, VIEW_HEIGHT_PX)
    view.set_model(object_map().to_model())
    view.camera = CAMERA
    view.set_overlay_style("modern")
    view.set_object_overlays(DRAFT)
    recorder = GLRecorder()
    monkeypatch.setattr(terrain3d, "GL", recorder)
    monkeypatch.setattr(view, "_compile", lambda vertex, fragment: 1)
    for _frame in ("first", "cached"):
        view._draw_screen_spline()
    calls = recorder.calls
    uploads = [args for name, args in calls if name == "glBufferData"]
    assert len(uploads) == 1
    draws = [args for name, args in calls if name == "glDrawArrays"]
    expected_draw = (GL.GL_TRIANGLES, 0, len(view._screen_spline_rows))
    assert draws == [expected_draw, expected_draw]
    for index, (name, _args) in enumerate(calls):
        if name == "glDrawArrays":
            assert ("glDisable", (GL.GL_DEPTH_TEST,)) in calls[:index]
            assert ("glEnable", (GL.GL_BLEND,)) in calls[:index]
            assert ("glEnable", (GL.GL_DEPTH_TEST,)) in calls[index:]
    view.close()


def test_opengl_spline_framebuffer(app: QApplication) -> None:
    view = Terrain3DView()
    view.resize(VIEW_WIDTH_PX, VIEW_HEIGHT_PX)
    view.set_model(object_map().to_model())
    view.camera = CAMERA
    view.show()
    try:
        app.processEvents()
        if view.context() is None or not view.isValid():
            pytest.skip(
                "Qt offscreen platform does not provide a QOpenGLWidget context"
            )
        plain = _rgb(view.grabFramebuffer())
        view.set_overlay_style("modern")
        view.set_object_overlays(DRAFT)
        marked = _rgb(view.grabFramebuffer())
        curve, active, ghost = view.project(
            (CURVE_SAMPLE_WORLD, POINTS_WORLD[ACTIVE_INDEX], GHOST_WORLD)
        )
        ratio: float = view.devicePixelRatioF()
        _check_spline_pixels(plain, marked, curve * ratio, active * ratio)
        ghost_x, ghost_y = np.rint(ghost * ratio).astype(int)
        assert np.all(marked[ghost_y, ghost_x] > plain[ghost_y, ghost_x])
    finally:
        view.close()
