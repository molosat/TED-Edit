"""Check Modern overlay appearance, style swaps and device scaling offscreen."""

# ruff: noqa: F811

from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from editing_helpers import TerrainPickingD3DView, app, object_map, path_map  # noqa: F401
from OpenGL import GL
from PySide6.QtCore import QEvent, QPointF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QTransform
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from test_terrain3d_editing import GLRecorder

from tededit import drop_zones, overlay_shapes, space_guides
from tededit.balance import BalanceOverlay
from tededit.brushes import Brush
from tededit.cinematic import CinematicDocument
from tededit.controllers.bounds import BoundsOverlay
from tededit.controllers.cinematic_tools import CinematicOverlays, Marker as CinematicMarker
from tededit.controllers.object_tools import FieldOverlay, SplineOverlay
from tededit.d3d.camera import EditorCamera
from tededit.d3d.objects import ObjectAssets
from tededit.d3d.overlay_scene import OverlayScene
from tededit.d3d.prims import TerrainSampler, track_markers, track_spline
from tededit.d3d.overlays import ARRIVAL, CAMERA_PATH, TARGET_PATH, ZONES, range_rings
from tededit.d3d.renderer import TOPOLOGY_SCREEN
from tededit.document import MapDocument
from tededit.features import TrackInfo
from tededit.model import MapModel, ObjectInfo
from tededit.overlay_shapes import MAP_CINEMATIC_PATH_COLOURS, PointWorld, PointXY, SelectionBox
from tededit.paths import PathOverlay
from tededit.shaping import ShapeOverlay
from tededit.overlay_style import (
    COLOUR_COLUMN,
    HALF_RATIO,
    MITER_LIMIT_RATIO,
    MODERN_STYLE,
    VERTEX_COLUMNS,
    apply_opacity,
)
from tededit.terrain import CELL_SIZE
from tededit.ui import d3d_view, main_window, map_view as map_view_module, overlay_painter, terrain3d
from tededit.d3d import overlay_scene as overlay_scene_module
from tededit.ui.d3d_view import D3DTerrainView
from tededit.ui.map_view import MapView
from tededit.ui.main_window import MainWindow
from tededit.ui.recovery import DELIVERED_EDITING
from tededit.ui.terrain3d import Terrain3DView
from tededit.ui.viewport_input import FeatureOverlays, ObjectOverlays, ViewportInput
from tededit.symmetry import MirrorOverlay
from test_d3d_overlays import DRAW_MESH_INDEX, DRAW_TOPOLOGY_INDEX, OverlayRenderer, overlay_scene
from test_d3d_view_lifecycle import FakeRenderer
from test_ui_interface_switch import switch
from test_ui_shells import fake_3d, make_window  # noqa: F401
from test_features import feature_map, settings_map  # noqa: F401
from test_viewport_features import gesture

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
GUIDE_START_WORLD = (-80.0, 0.0, 0.0)
GUIDE_END_WORLD = (80.0, 0.0, 0.0)
GUIDE_CORNERS_WORLD = ((-80.0, 0.0), (80.0, 0.0), (80.0, 80.0), (-80.0, 80.0))
GUIDE_RECT_PX = (120, 90, 180, 135)
GUIDE_LASSO_PX = ((120, 90), (180, 90), (150, 135))
GUIDE_SQUARE_EDGE_WORLD = (0.0, 10.0, 0.0)
GUIDE_CAMERA_BEHIND_WORLD = (0.0, 0.0, 10000.0)
DPI_FIELD_HANDLES_WORLD = ((-80.0, 80.0), (80.0, 80.0))
DPI_HANDLE_PROBE_INSET_PX = 1.0
DPI_INACTIVE_INDEX = 0
MAX_MAP_ZOOM = 256.0
MIRROR_AXIS_CELLS = 256
AXIS_PAN_PX = 3
AXIS_SAMPLE_MARGIN_PX = 20
FRACTIONAL_HANDLE_CENTRE_PX = 0.4
FRACTIONAL_PICK_DISTANCE_PX = 6.2
FOOTPRINT_SELECTION_SIDE_CELLS = 10
FEATURE_LINE_WORLD: tuple[PointXY, ...] = GUIDE_CORNERS_WORLD[:2]
FEATURE_CELLS: frozenset[tuple[int, int]] = frozenset({(-1, 0), (0, 0)})
FEATURE_ZONE_EDGE_WORLD: PointWorld = (0.0, 20.0, 0.0)
FEATURE_LINE_MIDPOINT_WORLD: PointWorld = (0.0, 0.0, 0.0)
ZONE_PAINT_POINT_WORLD: PointWorld = (10.0, 10.0, 0.0)
ZONE_OWNED_POINT_WORLD: PointWorld = (30.0, 50.0, 0.0)
PATH_FIRST_POINT_WORLD: PointXY = (20.0, 20.0)
EDIT_TRACK_POINTS_WORLD: tuple[PointWorld, ...] = ((120.0, 100.0, 0.0), (200.0, 150.0, 0.0), (280.0, 100.0, 0.0))
TRACK_MOVE_TARGET_WORLD: PointWorld = (200.0, 230.0, 0.0)
TRACK_EDIT_TOLERANCE_WORLD = 2.0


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


@pytest.mark.parametrize(
    ("objects", "features", "probe", "core_argb"),
    [
        pytest.param(ObjectOverlays(ruler=(GUIDE_START_WORLD, GUIDE_END_WORLD)), FeatureOverlays(),
                     (0.0, 0.0, 0.0), MODERN_STYLE.neutral_argb, id="ruler"),
        pytest.param(ObjectOverlays(line_preview=(GUIDE_END_WORLD,)), FeatureOverlays(),
                     GUIDE_END_WORLD, MODERN_STYLE.neutral_argb, id="placement"),
        pytest.param(ObjectOverlays(field=FieldOverlay((GUIDE_CORNERS_WORLD,), GUIDE_CORNERS_WORLD,
                                                       active_index=ACTIVE_INDEX)),
                     FeatureOverlays(), (0.0, 0.0, 0.0), MODERN_STYLE.neutral_argb, id="scatter-field"),
        pytest.param(ObjectOverlays(scatter_ring=((0.0, 0.0, 0.0), GUIDE_END_WORLD[0])), FeatureOverlays(),
                     GUIDE_END_WORLD, MODERN_STYLE.neutral_argb, id="scatter-ring"),
        pytest.param(ObjectOverlays(marquee=GUIDE_RECT_PX), FeatureOverlays(),
                     (150.0, 90.0), MODERN_STYLE.active_argb, id="marquee"),
        pytest.param(ObjectOverlays(lasso=GUIDE_LASSO_PX), FeatureOverlays(),
                     (150.0, 90.0), MODERN_STYLE.active_argb, id="lasso"),
        pytest.param(ObjectOverlays(), FeatureOverlays(decal_footprint=GUIDE_CORNERS_WORLD),
                     (0.0, 0.0, 0.0), MODERN_STYLE.neutral_argb, id="decal-footprint"),
        pytest.param(ObjectOverlays(), FeatureOverlays(decal_selection=(GUIDE_CORNERS_WORLD,)),
                     (0.0, 0.0, 0.0), MODERN_STYLE.active_argb, id="decal-selection"),
        pytest.param(ObjectOverlays(), FeatureOverlays(footprint_selection=((0.0, 0.0),)),
                     GUIDE_SQUARE_EDGE_WORLD, MODERN_STYLE.active_argb, id="footprint-selection"),
        pytest.param(ObjectOverlays(), FeatureOverlays(mirror=MirrorOverlay("X", 1, 1, (GUIDE_CORNERS_WORLD[:2],))),
                     (0.0, 0.0, 0.0), MODERN_STYLE.neutral_argb, id="mirror"),
        pytest.param(ObjectOverlays(), FeatureOverlays(measure=GUIDE_CORNERS_WORLD[:2]),
                     (0.0, 0.0, 0.0), MODERN_STYLE.neutral_argb, id="measure"),
    ],
)
def test_object_tool_guides_follow_shell_style(
    map_view: MapView,
    monkeypatch: pytest.MonkeyPatch,
    objects: ObjectOverlays,
    features: FeatureOverlays,
    probe: tuple[float, float] | PointWorld,
    core_argb: int,
) -> None:
    _assert_guides_follow_shell_style(map_view, monkeypatch, objects, features, probe, core_argb)


def _assert_guides_follow_shell_style(
    map_view: MapView,
    monkeypatch: pytest.MonkeyPatch,
    objects: ObjectOverlays,
    features: FeatureOverlays,
    probe: tuple[float, float] | PointWorld,
    core_argb: int,
    marker_argb: int | None = None,
    *,
    extra_argb: frozenset[int] = frozenset(),
) -> None:
    view = Terrain3DView()
    view.resize(VIEW_WIDTH_PX, VIEW_HEIGHT_PX)
    view.camera = CAMERA
    scene, renderer, _loaded = overlay_scene(monkeypatch)
    size_px: tuple[int, int] = (VIEW_WIDTH_PX, VIEW_HEIGHT_PX)
    plain: np.ndarray = _rgb(map_view.viewport().grab().toImage())
    try:
        for surface in (map_view, view, scene):
            surface.set_object_overlays(objects)
            surface.set_feature_overlays(features)
        legacy_map: np.ndarray = _rgb(map_view.viewport().grab().toImage())
        legacy_objects: np.ndarray = view.object_overlay_vertices()
        legacy_features: np.ndarray = view.feature_overlay_vertices()
        scene.sync(CAMERA, *size_px)
        legacy_meshes: list[np.ndarray] = [
            renderer.prim_meshes[draw[DRAW_MESH_INDEX]][0].copy()
            for draw in (*scene.object_draws, *scene.feature_draws)
        ]
        assert not len(view.object_overlay_screen_rows(*size_px, 1.0))

        for surface in (map_view, view, scene):
            surface.set_overlay_style("modern")
        rows: np.ndarray = view.object_overlay_screen_rows(*size_px, 1.0)
        expected: set[int] = {core_argb, MODERN_STYLE.outline_argb, *extra_argb}
        if objects.field is not None:
            expected.add(MODERN_STYLE.active_argb)
        if marker_argb is not None:
            expected.add(marker_argb)
        assert expected <= set(rows[:, COLOUR_COLUMN].view(np.uint32))
        assert view.object_overlay_screen_rows(*size_px, 1.0) is rows
        assert not len(view.object_overlay_vertices())
        assert not len(view.feature_overlay_vertices())

        scene.sync(CAMERA, *size_px)
        assert not scene.feature_draws
        assert scene.object_draws and all(draw[DRAW_TOPOLOGY_INDEX] == TOPOLOGY_SCREEN for draw in scene.object_draws)
        d3d_rows: np.ndarray = _d3d_object_rows(scene, renderer)
        assert expected <= set(d3d_rows[:, COLOUR_COLUMN].view(np.uint32))
        draws: list[tuple[int, ...]] = scene.object_draws
        scene.sync(CAMERA, *size_px)
        assert scene.object_draws == draws

        marked: np.ndarray = _rgb(map_view.viewport().grab().toImage())
        probe_px: np.ndarray = map_view.project((probe,))[0] if len(probe) == 3 else np.asarray(probe)
        screen_x, screen_y = np.rint(probe_px * map_view.devicePixelRatioF()).astype(int)
        patch = np.s_[screen_y - PROBE_RADIUS_PX : screen_y + PROBE_RADIUS_PX + 1,
                      screen_x - PROBE_RADIUS_PX : screen_x + PROBE_RADIUS_PX + 1]
        core_rgb: tuple[int, int, int, int] = QColor.fromRgba(core_argb).getRgb()
        assert np.any(np.all(marked[patch] == core_rgb[:RGB_CHANNELS], axis=-1))
        assert np.any(np.all(marked[patch] < plain[patch], axis=-1))
        if marker_argb is not None:
            centre_px: np.ndarray = map_view.project((GUIDE_END_WORLD,))[0] * map_view.devicePixelRatioF()
            marker_x, marker_y = np.rint(centre_px).astype(int)
            assert tuple(marked[marker_y, marker_x]) == QColor.fromRgba(marker_argb).getRgb()[:RGB_CHANNELS]

        for surface in (map_view, view, scene):
            surface.set_overlay_style("legacy")
        scene.sync(CAMERA, *size_px)
        np.testing.assert_array_equal(_rgb(map_view.viewport().grab().toImage()), legacy_map)
        np.testing.assert_array_equal(view.object_overlay_vertices(), legacy_objects)
        np.testing.assert_array_equal(view.feature_overlay_vertices(), legacy_features)
        legacy_draws = (*scene.object_draws, *scene.feature_draws)
        assert len(legacy_draws) == len(legacy_meshes)
        for draw, vertices in zip(legacy_draws, legacy_meshes):
            np.testing.assert_array_equal(renderer.prim_meshes[draw[DRAW_MESH_INDEX]][0], vertices)
    finally:
        scene.clear()
        view.close()


def _d3d_object_rows(scene: OverlayScene, renderer: OverlayRenderer) -> np.ndarray:
    return np.concatenate([
        renderer.prim_meshes[draw[DRAW_MESH_INDEX]][0].view(np.float32).reshape(-1, VERTEX_COLUMNS)
        for draw in scene.object_draws
    ])


@pytest.mark.parametrize("gesture", ["marquee", "lasso"])
def test_selection_gesture_reuses_feature_rows(
    app: QApplication, monkeypatch: pytest.MonkeyPatch, gesture: str
) -> None:
    view = Terrain3DView()
    view.resize(VIEW_WIDTH_PX, VIEW_HEIGHT_PX)
    view.camera = CAMERA
    view.set_overlay_style("modern")
    scene, renderer, _loaded = overlay_scene(monkeypatch)
    scene.set_overlay_style("modern")
    gl_features = Mock(wraps=terrain3d.feature_tool_shapes)
    d3d_features = Mock(wraps=overlay_scene_module.feature_tool_shapes)
    monkeypatch.setattr(terrain3d, "feature_tool_shapes", gl_features)
    monkeypatch.setattr(overlay_scene_module, "feature_tool_shapes", d3d_features)
    centres: tuple[PointXY, ...] = tuple(
        (x * CELL_SIZE, y * CELL_SIZE)
        for x in range(FOOTPRINT_SELECTION_SIDE_CELLS)
        for y in range(FOOTPRINT_SELECTION_SIDE_CELLS)
    )
    features = FeatureOverlays(footprint_selection=centres)
    view.set_feature_overlays(features)
    scene.set_feature_overlays(features)
    if gesture == "marquee":
        states: tuple[ObjectOverlays, ObjectOverlays] = (
            ObjectOverlays(marquee=GUIDE_RECT_PX),
            ObjectOverlays(marquee=(*GUIDE_RECT_PX[:-1], GUIDE_RECT_PX[-1] + 1)),
        )
    else:
        last_x, last_y = GUIDE_LASSO_PX[-1]
        states = (
            ObjectOverlays(lasso=GUIDE_LASSO_PX),
            ObjectOverlays(lasso=(*GUIDE_LASSO_PX[:-1], (last_x, last_y + 1))),
        )
    try:
        gl_frames: list[np.ndarray] = []
        d3d_frames: list[np.ndarray] = []
        feature_meshes: list[int] = []
        for state in states:
            view.set_object_overlays(state)
            scene.set_object_overlays(state)
            gl_frames.append(view.object_overlay_screen_rows(VIEW_WIDTH_PX, VIEW_HEIGHT_PX, 1.0))
            scene.sync(CAMERA, VIEW_WIDTH_PX, VIEW_HEIGHT_PX)
            feature_meshes.append(scene.object_draws[0][DRAW_MESH_INDEX])
            d3d_frames.append(_d3d_object_rows(scene, renderer))

        assert (gl_features.call_count, d3d_features.call_count) == (1, 1)
        assert feature_meshes[0] == feature_meshes[1]
        assert not np.array_equal(gl_frames[0][:, :COLOUR_COLUMN], gl_frames[1][:, :COLOUR_COLUMN])
        assert not np.array_equal(d3d_frames[0][:, :COLOUR_COLUMN], d3d_frames[1][:, :COLOUR_COLUMN])

        changed = replace(features, footprint_selection=centres[:-1])
        view.set_feature_overlays(changed)
        scene.set_feature_overlays(changed)
        assert len(view.object_overlay_screen_rows(VIEW_WIDTH_PX, VIEW_HEIGHT_PX, 1.0)) < len(gl_frames[-1])
        scene.sync(CAMERA, VIEW_WIDTH_PX, VIEW_HEIGHT_PX)
        assert len(_d3d_object_rows(scene, renderer)) < len(d3d_frames[-1])
        assert (gl_features.call_count, d3d_features.call_count) == (2, 2)
    finally:
        scene.clear()
        view.close()


def test_map_mirror_axis_dashes_are_clipped_cached_and_keep_phase(
    map_view: MapView, monkeypatch: pytest.MonkeyPatch
) -> None:
    map_view.set_overlay_style("modern")
    half_axis_world: float = MIRROR_AXIS_CELLS * CELL_SIZE * HALF_RATIO
    mirror = MirrorOverlay("Y", MIRROR_AXIS_CELLS, MIRROR_AXIS_CELLS,
                           bounds_axes=(((-half_axis_world, 0.0), (half_axis_world, 0.0)),))
    map_view.set_feature_overlays(FeatureOverlays(mirror=mirror))
    dash_counts: list[int] = []
    split_dashes = overlay_painter.dash_runs

    def count_dashes(
        pixels: np.ndarray, dash_px: float, gap_px: float, *, phase_px: float = 0.0,
    ) -> list[np.ndarray]:
        runs: list[np.ndarray] = split_dashes(pixels, dash_px, gap_px, phase_px=phase_px)
        dash_counts.append(len(runs))
        return runs

    monkeypatch.setattr(overlay_painter, "dash_runs", count_dashes)
    width_px, height_px = map_view.view_size()
    axis_y_px: int = height_px // 2

    def paint_axis(pan_px: int) -> np.ndarray:
        transform = QTransform()
        transform.translate(width_px * HALF_RATIO + pan_px, axis_y_px)
        transform.scale(MAX_MAP_ZOOM, MAX_MAP_ZOOM)
        image = QImage(width_px, height_px, QImage.Format.Format_RGBA8888)
        image.fill(BACKGROUND)
        painter = QPainter(image)
        painter.setWorldTransform(transform)
        map_view._paint_object_tool_guides(painter)
        painter.end()
        return _rgb(image)

    first: np.ndarray = paint_axis(0)
    np.testing.assert_array_equal(paint_axis(0), first)
    dash_period_px: float = MODERN_STYLE.brush_dash_px + MODERN_STYLE.brush_dash_gap_px
    max_dashes: int = int(width_px / dash_period_px) + 2
    assert max(dash_counts) <= max_dashes
    assert len(dash_counts) == 1
    assert np.any(first[axis_y_px] != BACKGROUND.red())
    shifted: np.ndarray = paint_axis(AXIS_PAN_PX)
    assert len(dash_counts) == 2
    left_px: int = AXIS_SAMPLE_MARGIN_PX
    right_px: int = width_px - AXIS_SAMPLE_MARGIN_PX
    np.testing.assert_array_equal(
        shifted[:, left_px + AXIS_PAN_PX:right_px + AXIS_PAN_PX], first[:, left_px:right_px]
    )

    changed = replace(mirror, bounds_axes=(((0.0, 0.0), (half_axis_world, 0.0)),))
    map_view.set_feature_overlays(FeatureOverlays(mirror=changed))
    assert not np.array_equal(paint_axis(AXIS_PAN_PX), shifted)
    assert len(dash_counts) == 3


@pytest.mark.parametrize(
    ("features", "probe_world", "core_argb", "handle_argb"),
    [
        pytest.param(FeatureOverlays(zone_footprint=FEATURE_CELLS), FEATURE_ZONE_EDGE_WORLD,
                     MODERN_STYLE.neutral_argb, None, id="zone-footprint"),
        pytest.param(FeatureOverlays(zone_preview=FEATURE_CELLS, zone_preview_mode="paint"),
                     FEATURE_ZONE_EDGE_WORLD, MODERN_STYLE.zone_paint_argb, None, id="zone-paint"),
        pytest.param(FeatureOverlays(zone_preview=FEATURE_CELLS, zone_preview_mode="erase"),
                     FEATURE_ZONE_EDGE_WORLD, MODERN_STYLE.error_argb, None, id="zone-erase"),
        pytest.param(FeatureOverlays(pending_track=(GUIDE_START_WORLD, GUIDE_END_WORLD),
                                     track_drag=GUIDE_END_WORLD),
                     FEATURE_LINE_MIDPOINT_WORLD, MODERN_STYLE.neutral_argb,
                     MODERN_STYLE.active_argb, id="track"),
        pytest.param(FeatureOverlays(protect=(FEATURE_LINE_WORLD,), mask_polygon=(FEATURE_LINE_WORLD,),
                                     masked=(GUIDE_END_WORLD[:2],)),
                     FEATURE_LINE_MIDPOINT_WORLD, MODERN_STYLE.neutral_argb,
                     MODERN_STYLE.neutral_argb, id="protect-mask"),
        pytest.param(FeatureOverlays(shape=ShapeOverlay(outline=FEATURE_LINE_WORLD,
                                                       handles=(GUIDE_START_WORLD[:2],),
                                                       steep=(GUIDE_END_WORLD[:2],))),
                     FEATURE_LINE_MIDPOINT_WORLD, MODERN_STYLE.neutral_argb,
                     MODERN_STYLE.error_argb, id="ramp"),
        pytest.param(FeatureOverlays(shape=ShapeOverlay(outline=GUIDE_CORNERS_WORLD)),
                     FEATURE_LINE_MIDPOINT_WORLD, MODERN_STYLE.neutral_argb, None, id="plateau"),
        pytest.param(FeatureOverlays(path=PathOverlay(FEATURE_LINE_WORLD, np.asarray(FEATURE_LINE_WORLD),
                                                     (np.asarray(GUIDE_CORNERS_WORLD[2:]),), True),
                                     path_active_index=ACTIVE_INDEX),
                     FEATURE_LINE_MIDPOINT_WORLD, MODERN_STYLE.neutral_argb,
                     MODERN_STYLE.active_argb, id="path-tool"),
        pytest.param(FeatureOverlays(balance=BalanceOverlay((np.asarray(FEATURE_LINE_WORLD),))),
                     FEATURE_LINE_MIDPOINT_WORLD, MODERN_STYLE.neutral_argb, None, id="balance"),
    ],
)
def test_terrain_feature_guides_follow_shell_style(
    map_view: MapView,
    monkeypatch: pytest.MonkeyPatch,
    features: FeatureOverlays,
    probe_world: PointWorld,
    core_argb: int,
    handle_argb: int | None,
) -> None:
    _assert_guides_follow_shell_style(
        map_view, monkeypatch, ObjectOverlays(), features, probe_world, core_argb, handle_argb,
    )


GAMEPLAY_RADIUS_WORLD = 40.0
GAMEPLAY_CENTRE_WORLD = (0.0, 0.0, 0.0)
GAMEPLAY_RING_EDGE_WORLD = (GAMEPLAY_RADIUS_WORLD, 0.0, 0.0)
GAMEPLAY_CIRCLE_CENTRE_WORLD = (0.0, 80.0)
GAMEPLAY_BOUNDS = ((-80.0, -80.0), (80.0, 80.0))
GAMEPLAY_OUTSIDE_WORLD = (0.0, 120.0)
CINEMATIC_TARGET_PATH_WORLD = ((-80.0, 60.0, 0.0), (80.0, 60.0, 0.0))
CINEMATIC_TARGET_PATH_PROBE_WORLD = (0.0, 60.0, 0.0)


@pytest.mark.parametrize(
    ("features", "probe_world", "core_argb", "marker_argb", "extra_argb"),
    [
        pytest.param(
            FeatureOverlays(arrival=space_guides.ArrivalOverlay(
                (space_guides.Guide(1, GUIDE_START_WORLD[:2], GUIDE_END_WORLD[:2]),),
                (space_guides.Hazard(1, "Asteroids", *GAMEPLAY_CIRCLE_CENTRE_WORLD,
                                     GAMEPLAY_RADIUS_WORLD, space_guides.BLOCKING),),
            )),
            GAMEPLAY_CENTRE_WORLD, ARRIVAL["clear"], None, frozenset({ARRIVAL[space_guides.BLOCKING]}), id="arrival",
        ),
        pytest.param(
            FeatureOverlays(drop_zones=drop_zones.ZoneOverlay((
                drop_zones.Zone(1, "Drop point", *GAMEPLAY_CENTRE_WORLD[:2], GAMEPLAY_RADIUS_WORLD, drop_zones.DROP),
            ))),
            GAMEPLAY_RING_EDGE_WORLD, ZONES[drop_zones.DROP], None, frozenset(), id="drop-zones",
        ),
        pytest.param(
            FeatureOverlays(bounds=BoundsOverlay(
                GAMEPLAY_BOUNDS, GAMEPLAY_BOUNDS, "right", (GAMEPLAY_OUTSIDE_WORLD,),
            )),
            (-40.0, -80.0, 0.0), MODERN_STYLE.neutral_argb, MODERN_STYLE.active_argb,
            frozenset({MODERN_STYLE.error_argb}), id="bounds",
        ),
    ],
)
def test_gameplay_feature_guides_follow_shell_style(
    map_view: MapView, monkeypatch: pytest.MonkeyPatch, features: FeatureOverlays,
    probe_world: PointWorld, core_argb: int, marker_argb: int | None, extra_argb: frozenset[int],
) -> None:
    _assert_guides_follow_shell_style(
        map_view, monkeypatch, ObjectOverlays(), features, probe_world, core_argb, marker_argb, extra_argb=extra_argb,
    )


def test_bounds_hover_reuses_other_gameplay_guides(
    app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene, _renderer, _loaded = overlay_scene(monkeypatch)
    view = Terrain3DView()
    view.resize(VIEW_WIDTH_PX, VIEW_HEIGHT_PX)
    view.camera = CAMERA
    arrival = space_guides.ArrivalOverlay((space_guides.Guide(1, GUIDE_START_WORLD[:2], GUIDE_END_WORLD[:2]),), ())
    bounds = BoundsOverlay(GAMEPLAY_BOUNDS, GAMEPLAY_BOUNDS, None, ())
    state = FeatureOverlays(arrival=arrival, bounds=bounds)
    build_arrival = Mock(wraps=overlay_shapes.arrival_shapes)
    monkeypatch.setattr(overlay_shapes, "arrival_shapes", build_arrival)
    try:
        meshes: list[set[int]] = []
        frames: list[np.ndarray] = []
        for features in (state, replace(state, bounds=replace(bounds, hover_edge="right"))):
            for surface in (view, scene):
                surface.set_overlay_style("modern")
                surface.set_feature_overlays(features)
            frames.append(view.object_overlay_screen_rows(VIEW_WIDTH_PX, VIEW_HEIGHT_PX, 1.0))
            scene.sync(CAMERA, VIEW_WIDTH_PX, VIEW_HEIGHT_PX)
            meshes.append({draw[DRAW_MESH_INDEX] for draw in scene.object_draws})

        assert build_arrival.call_count == 2  # One build per backend.
        assert len(meshes[0] & meshes[1]) == 1  # Arrival kept its mesh, bounds replaced its own.
        assert not np.array_equal(frames[0], frames[1])
    finally:
        scene.clear()
        view.close()


@pytest.mark.parametrize("family", ["balance", "arrival", "drop_zones"])
def test_modern_map_reuses_projected_report_polygons(
    map_view: MapView, monkeypatch: pytest.MonkeyPatch, family: str,
) -> None:
    features: dict[str, BalanceOverlay | space_guides.ArrivalOverlay | drop_zones.ZoneOverlay] = {
        "balance": BalanceOverlay((np.asarray(FEATURE_LINE_WORLD),)),
        "arrival": space_guides.ArrivalOverlay(
            (space_guides.Guide(1, GUIDE_START_WORLD[:2], GUIDE_END_WORLD[:2]),), (),
        ),
        "drop_zones": drop_zones.ZoneOverlay((
            drop_zones.Zone(1, "Drop point", *GAMEPLAY_CENTRE_WORLD[:2], GAMEPLAY_RADIUS_WORLD, drop_zones.DROP),
        )),
    }
    map_view.set_overlay_style("modern")
    map_view.set_feature_overlays(FeatureOverlays(**{family: features[family]}))
    image = QImage(VIEW_WIDTH_PX, VIEW_HEIGHT_PX, QImage.Format.Format_RGBA8888)
    build_polygon = Mock(wraps=map_view_module.QPolygonF)
    monkeypatch.setattr(map_view_module, "QPolygonF", build_polygon)

    painter = QPainter(image)
    try:
        painter.setWorldTransform(map_view.viewportTransform())
        for _ in range(2):
            map_view._paint_object_tool_guides(painter)
        assert build_polygon.call_count == 1

        painter.translate(PROBE_RADIUS_PX, 0)
        map_view._paint_object_tool_guides(painter)
        assert build_polygon.call_count == 2

        map_view.set_feature_overlays(FeatureOverlays())
        map_view.set_feature_overlays(FeatureOverlays(**{family: features[family]}))
        map_view._paint_object_tool_guides(painter)
        assert build_polygon.call_count == 3
    finally:
        painter.end()


def test_gameplay_range_ring_uses_an_outlined_white_band(
    map_view: MapView, monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene, renderer, _loaded = overlay_scene(monkeypatch)
    rings = ((GAMEPLAY_CENTRE_WORLD, GAMEPLAY_RADIUS_WORLD),)
    view = Terrain3DView()
    view.resize(VIEW_WIDTH_PX, VIEW_HEIGHT_PX)
    view.camera = CAMERA
    view.set_range_rings(rings)
    scene.set_ranges(rings)
    map_view.set_range_rings(rings)
    size_px: tuple[int, int] = (VIEW_WIDTH_PX, VIEW_HEIGHT_PX)
    try:
        scene.sync(CAMERA, *size_px)
        legacy: np.ndarray = renderer.prim_meshes[scene.boundary_draws[-1][DRAW_MESH_INDEX]][0].copy()
        model: MapModel = scene._model
        np.testing.assert_array_equal(legacy, range_rings(rings, model.heights, scene._water()))
        assert not len(view.object_overlay_screen_rows(*size_px, 1.0))
        legacy_map: np.ndarray = _rgb(map_view.viewport().grab().toImage())
        scene.set_overlay_style("modern")
        map_view.set_overlay_style("modern")
        view.set_overlay_style("modern")
        scene.sync(CAMERA, *size_px)
        gl_rows: np.ndarray = view.object_overlay_screen_rows(*size_px, 1.0)
        for rows in (_d3d_object_rows(scene, renderer), gl_rows):
            assert {MODERN_STYLE.neutral_argb, MODERN_STYLE.outline_argb} <= set(rows[:, COLOUR_COLUMN].view(np.uint32))
        assert view.object_overlay_screen_rows(*size_px, 1.0) is gl_rows
        marked: np.ndarray = _rgb(map_view.viewport().grab().toImage())
        ratio: float = map_view.devicePixelRatioF()
        screen_x, screen_y = np.rint(map_view.project((GAMEPLAY_RING_EDGE_WORLD,))[0] * ratio).astype(int)
        assert np.all(marked[screen_y, screen_x] >= WHITE_CHANNEL_MIN)
        map_view.set_overlay_style("legacy")
        scene.set_overlay_style("legacy")
        scene.sync(CAMERA, *size_px)
        np.testing.assert_array_equal(_rgb(map_view.viewport().grab().toImage()), legacy_map)
        np.testing.assert_array_equal(renderer.prim_meshes[scene.boundary_draws[-1][DRAW_MESH_INDEX]][0], legacy)
    finally:
        view.close()
        scene.clear()


def test_cinematic_paths_and_handles_follow_shell_style(
    map_view: MapView, monkeypatch: pytest.MonkeyPatch,
) -> None:
    view = Terrain3DView()
    view.resize(VIEW_WIDTH_PX, VIEW_HEIGHT_PX)
    view.camera = CAMERA
    state = CinematicOverlays(
        camera=GUIDE_START_WORLD, target=GUIDE_END_WORLD,
        camera_path=((GUIDE_START_WORLD, GUIDE_END_WORLD),),
        target_path=(CINEMATIC_TARGET_PATH_WORLD,),
        keys=((0, 0, GUIDE_START_WORLD),), selected=(0, 0),
    )
    scene, renderer, _loaded = overlay_scene(monkeypatch)
    size_px: tuple[int, int] = (VIEW_WIDTH_PX, VIEW_HEIGHT_PX)
    for surface in (view, scene, map_view):
        surface.set_cinematic_overlays(state)
    scene.sync(CAMERA, *size_px)
    legacy_d3d: list[np.ndarray] = [
        renderer.prim_meshes[draw[DRAW_MESH_INDEX]][0].copy() for draw in scene.feature_draws
    ]
    legacy_paths: np.ndarray = view.feature_overlay_vertices()
    legacy_markers: np.ndarray = view.cinematic_marker_vertices()
    assert len(legacy_paths) and len(legacy_markers)
    for surface in (view, scene, map_view):
        surface.set_overlay_style("modern")
    try:
        paths, lines, keys, markers = view.cinematic_overlay_screen_rows(*size_px, 1.0)
        assert {CAMERA_PATH, TARGET_PATH, MODERN_STYLE.outline_argb} <= set(
            paths[:, COLOUR_COLUMN].view(np.uint32)
        )
        assert MODERN_STYLE.active_argb in keys[:, COLOUR_COLUMN].view(np.uint32)
        for part in (lines, markers):
            assert {MODERN_STYLE.neutral_argb, MODERN_STYLE.outline_argb} <= set(part[:, COLOUR_COLUMN].view(np.uint32))
        submitted = Mock()
        monkeypatch.setattr(view, "_draw_screen_rows", submitted)
        view._draw_screen_spline()
        for call, expected in zip(submitted.call_args_list, (paths, lines, keys, markers), strict=True):
            assert call.args[0] is expected
        scene.sync(CAMERA, *size_px)
        assert not scene.feature_draws
        path_draw, line_draw, key_draw, marker_draw = scene.object_draws
        for draw, expected_argb in ((line_draw, MODERN_STYLE.neutral_argb), (key_draw, MODERN_STYLE.active_argb)):
            rows: np.ndarray = renderer.prim_meshes[draw[DRAW_MESH_INDEX]][0].view(np.float32).reshape(-1, VERTEX_COLUMNS)
            assert expected_argb in rows[:, COLOUR_COLUMN].view(np.uint32)
        assert {CAMERA_PATH, TARGET_PATH, MODERN_STYLE.outline_argb, MODERN_STYLE.active_argb} <= set(
            _d3d_object_rows(scene, renderer)[:, COLOUR_COLUMN].view(np.uint32)
        )
        marked: np.ndarray = _rgb(map_view.viewport().grab().toImage())
        screen_x, screen_y = np.rint(
            map_view.project((CINEMATIC_TARGET_PATH_PROBE_WORLD,), fractional=True)[0]
            * map_view.devicePixelRatioF()
        ).astype(int)
        target_rgb = QColor.fromRgba(MAP_CINEMATIC_PATH_COLOURS[-1]).getRgb()[:RGB_CHANNELS]
        target_patch: np.ndarray = marked[screen_y - PROBE_RADIUS_PX:screen_y + PROBE_RADIUS_PX + 1,
                                          screen_x - PROBE_RADIUS_PX:screen_x + PROBE_RADIUS_PX + 1]
        assert np.any(np.all(target_patch == target_rgb, axis=-1))

        changed = replace(state, camera=GAMEPLAY_CENTRE_WORLD)
        view.set_cinematic_overlays(changed)
        scene.set_cinematic_overlays(changed)
        scene.sync(CAMERA, *size_px)
        new_path_draw, new_line_draw, new_key_draw, new_marker_draw = scene.object_draws
        assert new_path_draw == path_draw and new_key_draw == key_draw and new_marker_draw != marker_draw
        assert new_line_draw != line_draw
        changed_paths, _changed_lines, changed_keys, changed_markers = view.cinematic_overlay_screen_rows(*size_px, 1.0)
        assert changed_paths is paths and changed_keys is keys and changed_markers is not markers
        view.set_cinematic_overlays(replace(changed, keys=((0, 0, GUIDE_END_WORLD),)))
        linked_paths, _linked_lines, linked_keys, _linked_markers = view.cinematic_overlay_screen_rows(*size_px, 1.0)
        assert linked_paths is paths and linked_keys is not keys
        assert not len(view.feature_overlay_vertices())
        assert not len(view.cinematic_marker_vertices())
        for surface in (view, scene, map_view):
            surface.set_cinematic_overlays(state)
            surface.set_overlay_style("legacy")
        np.testing.assert_array_equal(view.feature_overlay_vertices(), legacy_paths)
        np.testing.assert_array_equal(view.cinematic_marker_vertices(), legacy_markers)
        scene.sync(CAMERA, *size_px)
        assert len(scene.feature_draws) == len(legacy_d3d)
        for draw, mesh in zip(scene.feature_draws, legacy_d3d):
            np.testing.assert_array_equal(renderer.prim_meshes[draw[DRAW_MESH_INDEX]][0], mesh)
    finally:
        view.close()
        scene.clear()


def test_cinematic_sight_line_leaves_active_key_and_drag_disc_amber(map_view: MapView) -> None:
    map_view.set_overlay_style("modern")
    state = CinematicOverlays(
        camera=GUIDE_START_WORLD, target=GUIDE_END_WORLD,
        keys=((0, 0, GUIDE_START_WORLD),), selected=(0, 0),
    )
    screen_x, screen_y = np.rint(
        map_view.project((GUIDE_START_WORLD,), fractional=True)[0] * map_view.devicePixelRatioF()
    ).astype(int)
    for shown in (state, replace(state, drag=GUIDE_START_WORLD)):
        map_view.set_cinematic_overlays(shown)
        pixels: np.ndarray = _rgb(map_view.viewport().grab().toImage())
        np.testing.assert_array_equal(pixels[screen_y, screen_x], AMBER_RGB)


def test_cinematic_playback_rechecks_hover_and_pick_at_moved_marker(
    map_view: MapView, monkeypatch: pytest.MonkeyPatch,
) -> None:
    map_view.set_overlay_style("modern")
    router = ViewportInput(map_view, None)
    monkeypatch.setattr(map_view, "object_input", router)
    controllers = Mock()
    monkeypatch.setattr(router, "controllers", controllers)
    monkeypatch.setattr(router, "_effective_tool", "Cinematics")
    controllers.cinematics.get.return_value = 0
    controllers.cinematics.session.record.return_value = None
    controllers.cinematics.overlay_state.return_value = CinematicOverlays(camera=GUIDE_START_WORLD)
    initial = CinematicMarker("camera", 0, None, GUIDE_START_WORLD)
    controllers.cinematics.markers.return_value = (initial,)
    pointer = QPointF(*map_view.project((initial.position,), fractional=True)[0])
    router.move(QMouseEvent(QEvent.Type.MouseMove, pointer, pointer, Qt.NoButton, Qt.NoButton, Qt.NoModifier))
    assert map_view._cinematic_overlays.hover_marker == initial.position

    # Move eight logical pixels, between the normal and active radii.
    nearby: PointWorld = (initial.position[0] + 32.0, *initial.position[1:])
    moved = replace(initial, position=nearby)
    controllers.cinematics.markers.return_value = (moved,)
    map_view.set_cinematic_overlays(CinematicOverlays(camera=nearby))
    assert map_view._cinematic_overlays.hover_marker == nearby
    assert router._pick_cinematic_marker(pointer) == moved

    controllers.cinematics.markers.return_value = (replace(initial, position=GUIDE_END_WORLD),)
    map_view.set_cinematic_overlays(CinematicOverlays(camera=GUIDE_END_WORLD))
    assert map_view._cinematic_overlays.hover_marker is None
    assert router._pick_cinematic_marker(pointer) is None


@pytest.mark.parametrize("ratio", [1.5, 2.0])
def test_cinematic_handle_size_and_picking_follow_device_scaling(
    map_view: MapView, monkeypatch: pytest.MonkeyPatch, ratio: float,
) -> None:
    map_view.set_overlay_style("modern")
    point: PointWorld = GUIDE_END_WORLD
    marker = CinematicMarker("camera", 0, None, point)
    map_view.set_cinematic_overlays(CinematicOverlays(camera=point))
    width_px, height_px = map_view.view_size()
    image = QImage(round(width_px * ratio), round(height_px * ratio), QImage.Format.Format_RGBA8888)
    image.setDevicePixelRatio(ratio)
    image.fill(BACKGROUND)
    painter = QPainter(image)
    painter.setWorldTransform(map_view.viewportTransform())
    map_view.drawForeground(painter, map_view.sceneRect())
    painter.end()
    screen_x, screen_y = map_view.project((point,), fractional=True)[0] * ratio
    radius_px: float = MODERN_STYLE.handle_radius_px * ratio
    rim_rows: np.ndarray = np.flatnonzero(_rgb(image)[:, round(screen_x), 0] < HANDLE_RIM_SAMPLE_CHANNEL)
    assert screen_y - rim_rows[0] == pytest.approx(radius_px, abs=PIXEL_TOLERANCE_PX)

    router = ViewportInput(map_view, None)
    controllers = Mock()
    controllers.cinematics.markers.return_value = (marker,)
    controllers.cinematics.get.return_value = 0
    controllers.cinematics.session.record.return_value = None
    monkeypatch.setattr(router, "controllers", controllers)
    inside = QPointF(screen_x, screen_y + radius_px - DPI_HANDLE_PROBE_INSET_PX) / ratio
    outside = QPointF(screen_x, screen_y + radius_px + DPI_HANDLE_PROBE_INSET_PX) / ratio
    assert router._pick_cinematic_marker(inside) == marker
    assert router._pick_cinematic_marker(outside) is None
    router.deleteLater()


def test_cinematic_bands_clip_to_the_camera_and_skip_degenerate_paths(app: QApplication) -> None:
    view = Terrain3DView()
    view.resize(VIEW_WIDTH_PX, VIEW_HEIGHT_PX)
    view.camera = CAMERA
    view.set_overlay_style("modern")
    size_px: tuple[int, int] = (VIEW_WIDTH_PX, VIEW_HEIGHT_PX)
    state = CinematicOverlays(
        camera_path=((GUIDE_START_WORLD, GUIDE_CAMERA_BEHIND_WORLD),),
        target_path=((GUIDE_END_WORLD,), (GUIDE_END_WORLD, GUIDE_END_WORLD)),
        keys=((0, 0, GUIDE_CAMERA_BEHIND_WORLD),), selected=(0, 0),
    )
    try:
        view.set_cinematic_overlays(state)
        paths, _lines, keys, _markers = view.cinematic_overlay_screen_rows(*size_px, 1.0)
        edge_px: float = MODERN_STYLE.line_px * HALF_RATIO + MODERN_STYLE.outline_px + MODERN_STYLE.feather_px
        limit: float = 1 + (MITER_LIMIT_RATIO + 1) * edge_px / (min(size_px) * HALF_RATIO)
        assert len(paths) and np.isfinite(paths[:, :COLOUR_COLUMN]).all()
        assert np.abs(paths[:, :COLOUR_COLUMN]).max() <= limit
        assert TARGET_PATH not in paths[:, COLOUR_COLUMN].view(np.uint32)
        assert np.isfinite(keys[:, :COLOUR_COLUMN]).all()
        assert MODERN_STYLE.active_argb not in keys[:, COLOUR_COLUMN].view(np.uint32)
    finally:
        view.close()


@pytest.mark.parametrize("ratio", [1.5, 2.0])
def test_cinematic_band_width_scales_in_both_3d_views(
    app: QApplication, monkeypatch: pytest.MonkeyPatch, ratio: float,
) -> None:
    view = Terrain3DView()
    view.resize(VIEW_WIDTH_PX, VIEW_HEIGHT_PX)
    view.camera = CAMERA
    scene, renderer, _loaded = overlay_scene(monkeypatch)
    state = CinematicOverlays(camera_path=((GUIDE_START_WORLD, GUIDE_END_WORLD),))
    size_px: tuple[int, int] = (round(VIEW_WIDTH_PX * ratio), round(VIEW_HEIGHT_PX * ratio))
    try:
        for surface in (view, scene):
            surface.set_overlay_style("modern")
            surface.set_cinematic_overlays(state)
        scene.set_object_overlays(None, ratio)
        scene.sync(CAMERA, *size_px)
        gl_paths, _lines, _keys, _markers = view.cinematic_overlay_screen_rows(*size_px, ratio)
        for rows in (_d3d_object_rows(scene, renderer), gl_paths):
            core: np.ndarray = rows[rows[:, COLOUR_COLUMN].view(np.uint32) == CAMERA_PATH, 1]
            measured_width_px: float = float(np.ptp(core)) * size_px[1] * HALF_RATIO
            assert measured_width_px == pytest.approx(MODERN_STYLE.line_px * ratio, abs=PIXEL_TOLERANCE_PX)
    finally:
        scene.clear()
        view.close()


def test_opengl_uploads_only_moving_cinematic_triangles_on_playback(
    app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    view = Terrain3DView()
    view.resize(VIEW_WIDTH_PX, VIEW_HEIGHT_PX)
    view.camera = CAMERA
    view.set_overlay_style("modern")
    state = CinematicOverlays(
        camera_path=((GUIDE_START_WORLD, GUIDE_END_WORLD),), camera=GUIDE_START_WORLD,
        keys=((0, 0, GUIDE_END_WORLD),),
    )
    recorder = GLRecorder()
    monkeypatch.setattr(terrain3d, "GL", recorder)
    monkeypatch.setattr(view, "_compile", lambda vertex, fragment: 1)
    try:
        view.set_cinematic_overlays(state)
        view._draw_screen_spline()
        guides: np.ndarray | None = view._screen_guides.uploaded_rows
        keys: np.ndarray | None = view._screen_cinematic_keys.uploaded_rows
        assert guides is not None and keys is not None
        recorder.calls.clear()
        view.set_cinematic_overlays(replace(state, camera=GAMEPLAY_CENTRE_WORLD))
        view._draw_screen_spline()
        uploads: list[tuple[object, ...]] = [args for name, args in recorder.calls if name == "glBufferData"]
        line_upload, marker_upload = uploads
        assert line_upload[-2] is view._screen_cinematic_lines.uploaded_rows
        assert marker_upload[-2] is view._screen_cinematic_markers.uploaded_rows
        assert view._screen_guides.uploaded_rows is guides
        assert view._screen_cinematic_keys.uploaded_rows is keys
    finally:
        view.close()


def test_modern_map_keeps_cinematic_key_tooltips(map_view: MapView) -> None:
    document = CinematicDocument.new()
    frame = 0
    row: int = document.add_key(0, frame)
    document.set_key_field(0, row, "position", GAMEPLAY_CENTRE_WORLD)
    map_view.set_cinematic(document, frame)
    (marker,) = map_view.cinematic_key_markers
    position = map_view.mapFromScene(marker.pos())
    assert marker in map_view.items(position)
    map_view.set_overlay_style("modern")
    assert marker in map_view.items(position)
    assert marker.toolTip() == "Camera key at frame 0"


def test_modern_map_zone_hover_and_strokes_show_shared_shapes(
    app: QApplication, make_window: Callable[[], MainWindow], feature_map: tuple[MapDocument, bytes],
) -> None:
    document, _raw = feature_map
    window: MainWindow = make_window()
    window.show_document(document)
    assert switch(window, app, "modern") == (True, "")
    window.view_host.show_workspace("2d")
    hub = window.controllers
    assert hub.session_controller.set("tool", "AI Zones")
    hub.zones.choose(0)
    view: MapView = window.view
    app.processEvents()
    screen_x, screen_y = view.project((ZONE_PAINT_POINT_WORLD,))[0]
    position = QPointF(screen_x, screen_y)
    hover = QMouseEvent(
        QEvent.Type.MouseMove, position, view.viewport().mapToGlobal(position),
        Qt.NoButton, Qt.NoButton, Qt.ShiftModifier,
    )
    app.sendEvent(view.viewport(), hover)
    assert view._feature_overlays.zone_footprint
    for button, mode, role, world in (
        (Qt.LeftButton, "paint", overlay_shapes.ShapeRole.ZONE_PAINT, ZONE_PAINT_POINT_WORLD),
        (Qt.MiddleButton, "erase", overlay_shapes.ShapeRole.ERROR, ZONE_OWNED_POINT_WORLD),
    ):
        position = QPointF(*view.project((world,))[0])
        QTest.mousePress(view.viewport(), button, Qt.ShiftModifier, position.toPoint())
        assert view._feature_overlays.zone_preview_mode == mode
        assert view._feature_overlays.zone_preview
        assert any(shape.role is role for shape in view._feature_tool_shapes)
        QTest.mouseRelease(view.viewport(), button, Qt.ShiftModifier, position.toPoint())
        assert not view._feature_overlays.zone_preview


@pytest.mark.parametrize(
    ("button", "world", "role"),
    [
        pytest.param(Qt.LeftButton, ZONE_OWNED_POINT_WORLD, overlay_shapes.ShapeRole.ZONE_PAINT, id="owned-paint"),
        pytest.param(Qt.MiddleButton, ZONE_PAINT_POINT_WORLD, overlay_shapes.ShapeRole.ERROR, id="empty-erase"),
    ],
)
def test_modern_map_zone_preview_skips_cells_release_cannot_change(
    app: QApplication, make_window: Callable[[], MainWindow], feature_map: tuple[MapDocument, bytes],
    button: Qt.MouseButton, world: PointWorld, role: overlay_shapes.ShapeRole,
) -> None:
    document, before = feature_map
    window: MainWindow = make_window()
    window.show_document(document)
    assert switch(window, app, "modern") == (True, "")
    window.view_host.show_workspace("2d")
    assert window.controllers.session_controller.set("tool", "AI Zones")
    window.controllers.zones.choose(0)
    app.processEvents()
    view: MapView = window.view
    position: QPointF = QPointF(*view.project((world,))[0])
    QTest.mousePress(view.viewport(), button, Qt.ShiftModifier, position.toPoint())
    assert view._zone_drag is not None
    assert not view._feature_overlays.zone_preview
    assert not any(shape.role is role for shape in view._feature_tool_shapes)
    QTest.mouseRelease(view.viewport(), button, Qt.ShiftModifier, position.toPoint())
    assert document.preview_bytes == before


def test_first_path_point_has_a_modern_handle(
    app: QApplication, make_window: Callable[[], MainWindow], feature_map: tuple[MapDocument, bytes],
) -> None:
    document, _raw = feature_map
    window: MainWindow = make_window()
    window.show_document(document)
    assert switch(window, app, "modern") == (True, "")
    window.view_host.show_workspace("2d")
    hub = window.controllers
    assert hub.session_controller.set("tool", "Path")
    assert hub.paths.add_point(*PATH_FIRST_POINT_WORLD)
    assert hub.paths.overlay() is None
    assert window.view._feature_tool_shapes == (
        overlay_shapes.Marker((*PATH_FIRST_POINT_WORLD, overlay_shapes.TOOL_GUIDE_LIFT_WORLD),
                              overlay_shapes.ShapeRole.HANDLE, None),
    )


def test_modern_map_track_drag_replaces_the_active_handle(
    app: QApplication, make_window: Callable[[], MainWindow], tmp_path: Path,
) -> None:
    document: MapDocument = path_map(tmp_path)
    track_index: int = document.new_track(EDIT_TRACK_POINTS_WORLD)
    window: MainWindow = make_window()
    window.show_document(document)
    assert switch(window, app, "modern") == (True, "")
    window.view_host.show_workspace("2d")
    hub = window.controllers
    assert hub.session_controller.set("tool", "Tracks")
    hub.tracks.choose(track_index)
    view: MapView = window.view
    app.processEvents()
    view.set_features_visible("tracks", True, 1.0)
    start, target = (QPointF(*point) for point in view.project((EDIT_TRACK_POINTS_WORLD[ACTIVE_INDEX],
                                                              TRACK_MOVE_TARGET_WORLD)))
    QTest.mousePress(view.viewport(), Qt.LeftButton, pos=start.toPoint())
    drag = QMouseEvent(
        QEvent.Type.MouseMove, target, view.viewport().mapToGlobal(target),
        Qt.NoButton, Qt.LeftButton, Qt.NoModifier,
    )
    app.sendEvent(view.viewport(), drag)
    active: list[overlay_shapes.Marker] = [
        shape for shape in view._feature_tool_shapes
        if isinstance(shape, overlay_shapes.Marker) and shape.role is overlay_shapes.ShapeRole.ACTIVE_HANDLE
    ]
    assert len(active) == 1
    assert active[0].point_world[:2] == pytest.approx(TRACK_MOVE_TARGET_WORLD[:2], abs=TRACK_EDIT_TOLERANCE_WORLD)
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, pos=target.toPoint())
    assert view._feature_overlays.track_drag is None
    assert document.tracks[track_index].points[ACTIVE_INDEX][:2] == pytest.approx(
        TRACK_MOVE_TARGET_WORLD[:2], abs=TRACK_EDIT_TOLERANCE_WORLD,
    )


@pytest.mark.parametrize(("backend", "stale_layer_model"), [
    ("map", False), ("d3d9", False), ("opengl", False), ("d3d9", True),
])
def test_modern_first_track_can_be_dragged(
    app: QApplication, make_window: Callable[[], MainWindow], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, backend: str, stale_layer_model: bool,
) -> None:
    monkeypatch.setattr(d3d_view, "Renderer", FakeRenderer)
    monkeypatch.setattr(
        main_window, "create_terrain_view", Terrain3DView if backend == "opengl" else TerrainPickingD3DView,
    )
    if backend == "opengl":
        def present(view: Terrain3DView) -> None:
            QTimer.singleShot(0, view, lambda: view.first_presented.emit(0.0))

        monkeypatch.setattr(Terrain3DView, "expect_first_present", present)
        monkeypatch.setattr(Terrain3DView, "editing_capabilities", lambda view: DELIVERED_EDITING)
    window: MainWindow = make_window()
    monkeypatch.setattr(window, "_check_terrain_context", lambda: None)
    before: MapDocument = path_map(tmp_path)
    assert before.delete_track(0)
    before.path.write_bytes(before.preview_bytes)
    document = MapDocument(before.path)
    window.show_document(document)
    assert not document.tracks
    hub = window.controllers
    assert hub.view.state("tracks") == (False, 1.0)
    if stale_layer_model:
        # Simulate the lagging layer snapshot using a map with a writable, empty track chunk.
        hub.view.configure_model(replace(document.to_model(), tracks=None))
        assert not hub.view.layer_available("tracks")
    switched, detail = switch(window, app, "modern")
    assert switched, detail
    window.view_host.show_workspace("2d" if backend == "map" else "3d")
    app.processEvents()
    view: MapView | D3DTerrainView | Terrain3DView | None = (
        window.view if backend == "map" else window.terrain_view
    )
    assert view is not None and view.overlay_style == "modern"
    if backend != "map":
        view.camera = EditorCamera(EDIT_TRACK_POINTS_WORLD[ACTIVE_INDEX], 45, 0, 600)
    assert hub.session_controller.set("tool", "Tracks")
    focus = view.viewport() if isinstance(view, MapView) else view
    window.activateWindow()
    focus.setFocus()
    app.processEvents()
    router: ViewportInput = view.object_input if backend == "map" else view.input
    assert router.effective_tool == "Tracks"
    start_modifier: Qt.KeyboardModifier = Qt.ControlModifier | Qt.ShiftModifier
    for point, modifiers in zip(EDIT_TRACK_POINTS_WORLD, (start_modifier, Qt.ShiftModifier, Qt.ShiftModifier)):
        gesture(router, Qt.LeftButton, [tuple(view.project((point,))[0])], modifiers)
    assert len(hub.tracks.pending.points) == len(EDIT_TRACK_POINTS_WORLD)
    assert hub.registry.run("tracks.finish_track")
    assert hub.view.layer_available("tracks") and view.tracks_visible
    (track,) = document.tracks
    middle: PointWorld = track.points[ACTIVE_INDEX]
    start, target = view.project((middle, TRACK_MOVE_TARGET_WORLD))
    gesture(router, Qt.LeftButton, [tuple(start), tuple(target)])
    assert document.history.labels[-1] == "Move track point"
    assert document.tracks[0].points[ACTIVE_INDEX][:2] == pytest.approx(
        TRACK_MOVE_TARGET_WORLD[:2], abs=TRACK_EDIT_TOLERANCE_WORLD,
    )
    assert hub.view.set("tracks_visible", False)
    assert router._pick_track_point(QPointF(*target)) is None


def test_modern_map_hidden_track_cannot_start_a_drag(
    app: QApplication, make_window: Callable[[], MainWindow], tmp_path: Path,
) -> None:
    document: MapDocument = path_map(tmp_path)
    assert document.new_track(EDIT_TRACK_POINTS_WORLD)
    track_index: int = len(document.tracks) - 1
    window: MainWindow = make_window()
    window.show_document(document)
    assert switch(window, app, "modern") == (True, "")
    window.view_host.show_workspace("2d")
    assert window.controllers.session_controller.set("tool", "Tracks")
    window.controllers.tracks.choose(track_index)
    app.processEvents()
    view: MapView = window.view
    view.set_features_visible("tracks", True, 1.0)
    position: QPointF = QPointF(*view.project((EDIT_TRACK_POINTS_WORLD[0],))[0])
    assert view.object_input._pick_track_point(position) == (track_index, 0)
    view.set_features_visible("tracks", False, 1.0)
    assert not view._feature_tool_shapes
    QTest.mousePress(view.viewport(), Qt.LeftButton, pos=position.toPoint())
    assert window.controllers.tracks.point_drag is None
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, pos=position.toPoint())


def test_d3d_hidden_track_suppresses_selected_guide_only(
    app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene, renderer, _loaded = overlay_scene(monkeypatch)
    view = D3DTerrainView()
    view._overlays = scene
    view.set_overlay_style("modern")
    selected = TrackInfo("", (GUIDE_END_WORLD,), (), ())
    view.set_feature_overlays(FeatureOverlays(selected_track=selected))
    size_px: tuple[int, int] = (VIEW_WIDTH_PX, VIEW_HEIGHT_PX)
    try:
        view.set_tracks((selected,), visible=True)
        assert not view._sync_overlays(CAMERA, size_px)
        assert scene.object_draws
        view.set_tracks((selected,), visible=False)
        assert not view._sync_overlays(CAMERA, size_px)
        assert not scene.object_draws
        view.set_feature_overlays(FeatureOverlays(selected_track=selected, pending_track=(GUIDE_START_WORLD,)))
        assert not view._sync_overlays(CAMERA, size_px)
        pending_rows: np.ndarray = _d3d_object_rows(scene, renderer).copy()
        view.set_feature_overlays(FeatureOverlays(pending_track=(GUIDE_START_WORLD,)))
        assert not view._sync_overlays(CAMERA, size_px)
        np.testing.assert_array_equal(pending_rows, _d3d_object_rows(scene, renderer))
    finally:
        view.close()


@pytest.mark.parametrize(("track_type", "water_height", "expected_z"), [(2, None, 100.0), (0, 120.0, 121.0)])
def test_d3d_track_guides_and_picks_use_ribbon_height_and_width(
    app: QApplication, monkeypatch: pytest.MonkeyPatch, track_type: int, water_height: float | None, expected_z: float,
) -> None:
    scene, _renderer, _loaded = overlay_scene(monkeypatch)
    monkeypatch.setattr("tededit.d3d.prim_scene.water_mode", lambda _document: int(water_height is not None))
    monkeypatch.setattr("tededit.d3d.prim_scene._read", lambda _document, _field, _target, _default: water_height)
    camera = EditorCamera((200.0, 150.0, 0.0), 35.0, 0.0, 340.0)
    points: tuple[PointWorld, ...] = ((120.0, 60.0, 0.0), (200.0, 150.0, 0.0), (280.0, 240.0, 0.0))
    track = TrackInfo("", points, (40.0, 60.0, 80.0), (("track_type", track_type), ("z_adjust", 100.0)))
    sampler = TerrainSampler(scene._model.heights, water=water_height)
    first_width_rows: np.ndarray = track_spline(sampler, track)["position"][:4]
    first_width: np.ndarray = first_width_rows[[0, 3]]
    shapes_drawn = Mock(wraps=overlay_scene_module.ground_screen_triangles)
    monkeypatch.setattr(overlay_scene_module, "ground_screen_triangles", shapes_drawn)
    scene.set_overlay_style("modern")
    scene.set_feature_overlays(FeatureOverlays(selected_track=track))
    scene.sync(camera, VIEW_WIDTH_PX, VIEW_HEIGHT_PX)
    shapes = shapes_drawn.call_args.args[0]
    guide_points: list[tuple[PointWorld, ...]] = [
        shape.points_world for shape in shapes if isinstance(shape, overlay_shapes.Polyline)
    ]
    assert len(guide_points) > 1
    for guide in guide_points:
        np.testing.assert_allclose(np.asarray(guide)[:, 2], expected_z)
    assert any(np.allclose((guide[0], guide[-1]), first_width) for guide in guide_points)
    markers: list[PointWorld] = [shape.point_world for shape in shapes if isinstance(shape, overlay_shapes.Marker)]
    marker_rows: np.ndarray = track_markers(sampler, track)["position"].reshape(len(points), -1, 3)
    np.testing.assert_allclose(markers, marker_rows.mean(axis=1))
    view = D3DTerrainView()
    try:
        view.resize(VIEW_WIDTH_PX, VIEW_HEIGHT_PX)
        view.set_model(scene._model)
        view.camera = camera
        view.set_overlay_style("modern")
        view.input.controllers = SimpleNamespace(tracks=SimpleNamespace(records=lambda: (track,), record=0))
        position: QPointF = QPointF(*view.project((markers[1],))[0])
        assert view.input._pick_track_point(position) == (0, 1)
    finally:
        view.close()


def test_map_track_pick_uses_the_fractional_painted_centre(map_view: MapView) -> None:
    map_view.set_overlay_style("modern")
    world_x: float = FRACTIONAL_HANDLE_CENTRE_PX * CELL_SIZE / VIEW_SCALE_RATIO
    track = TrackInfo("", ((world_x, 0.0, 0.0),), (), ())
    map_view.set_feature_overlays(FeatureOverlays(selected_track=track))
    centre_px: QPointF = map_view.viewportTransform().map(QPointF(world_x / CELL_SIZE, 0.0))
    pointer: QPointF = centre_px + QPointF(FRACTIONAL_PICK_DISTANCE_PX, 0.0)
    router = ViewportInput(map_view, None)
    router.controllers = SimpleNamespace(tracks=SimpleNamespace(records=lambda: (track,), record=0))
    assert router._pick_track_point(pointer) == (0, 0)
    router.deleteLater()


def test_track_guides_clip_hidden_points_and_keep_degenerate_handle(app: QApplication) -> None:
    view = Terrain3DView()
    view.resize(VIEW_WIDTH_PX, VIEW_HEIGHT_PX)
    view.camera = CAMERA
    view.set_overlay_style("modern")
    size_px: tuple[int, int] = (VIEW_WIDTH_PX, VIEW_HEIGHT_PX)
    try:
        track = TrackInfo("", (GUIDE_START_WORLD, GUIDE_CAMERA_BEHIND_WORLD), (), ())
        view.set_feature_overlays(FeatureOverlays(selected_track=track, track_active_index=ACTIVE_INDEX))
        clipped: np.ndarray = view.object_overlay_screen_rows(*size_px, 1.0)
        assert len(clipped)
        edge_px: float = MODERN_STYLE.line_px * HALF_RATIO + MODERN_STYLE.outline_px + MODERN_STYLE.feather_px
        limit: float = 1 + (MITER_LIMIT_RATIO + 1) * edge_px / (min(size_px) * HALF_RATIO)
        assert np.isfinite(clipped[:, :COLOUR_COLUMN]).all()
        assert np.abs(clipped[:, :COLOUR_COLUMN]).max() <= limit
        assert MODERN_STYLE.active_argb not in clipped[:, COLOUR_COLUMN].view(np.uint32)

        view.set_feature_overlays(FeatureOverlays(pending_track=(GUIDE_START_WORLD,)))
        handle: np.ndarray = view.object_overlay_screen_rows(*size_px, 1.0)
        view.set_feature_overlays(FeatureOverlays(pending_track=(GUIDE_START_WORLD, GUIDE_START_WORLD)))
        repeated: np.ndarray = view.object_overlay_screen_rows(*size_px, 1.0)
        assert len(handle)
        np.testing.assert_array_equal(repeated[:len(handle)], handle)
        np.testing.assert_array_equal(repeated[len(handle):], handle)
    finally:
        view.close()


@pytest.mark.parametrize("ratio", [1.5, 2.0])
def test_ramp_handle_radius_matches_pick_radius_at_dpi(
    map_view: MapView, monkeypatch: pytest.MonkeyPatch, ratio: float,
) -> None:
    handle: PointWorld = GUIDE_END_WORLD
    handles: tuple[PointXY, ...] = (handle[:2],)
    state = FeatureOverlays(shape=ShapeOverlay(handles=handles))
    map_view.set_overlay_style("modern")
    map_view.set_feature_overlays(state)
    width_px, height_px = map_view.view_size()
    image = QImage(round(width_px * ratio), round(height_px * ratio), QImage.Format.Format_RGBA8888)
    image.setDevicePixelRatio(ratio)
    image.fill(BACKGROUND)
    painter = QPainter(image)
    painter.setWorldTransform(map_view.viewportTransform())
    map_view.drawForeground(painter, map_view.sceneRect())
    painter.end()
    pixels: np.ndarray = _rgb(image)
    screen_x, screen_y = map_view.project((handle,))[0] * ratio
    radius_px: float = MODERN_STYLE.handle_radius_px * ratio
    rim_rows: np.ndarray = np.flatnonzero(pixels[:, round(screen_x), 0] < HANDLE_RIM_SAMPLE_CHANNEL)
    assert screen_y - rim_rows[0] == pytest.approx(radius_px, abs=PIXEL_TOLERANCE_PX)

    router = ViewportInput(map_view, None)
    inside = QPointF(screen_x, screen_y + radius_px - DPI_HANDLE_PROBE_INSET_PX) / ratio
    outside = QPointF(screen_x, screen_y + radius_px + DPI_HANDLE_PROBE_INSET_PX) / ratio
    assert router._pick_ground_handle(inside, handles, None, True) == 0
    assert router._pick_ground_handle(outside, handles, None, True) is None
    router.deleteLater()

    view = Terrain3DView()
    view.resize(VIEW_WIDTH_PX, VIEW_HEIGHT_PX)
    view.camera = CAMERA
    scene, renderer, _loaded = overlay_scene(monkeypatch)
    size_px: tuple[int, int] = (round(VIEW_WIDTH_PX * ratio), round(VIEW_HEIGHT_PX * ratio))
    try:
        for surface in (view, scene):
            surface.set_overlay_style("modern")
            surface.set_feature_overlays(state)
        scene.set_object_overlays(None, ratio)
        scene.sync(CAMERA, *size_px)
        for rows in (_d3d_object_rows(scene, renderer), view.object_overlay_screen_rows(*size_px, ratio)):
            radius_with_feather_px: float = float(np.ptp(rows[:, 1])) * size_px[1] * HALF_RATIO**2
            assert radius_with_feather_px == pytest.approx(
                (MODERN_STYLE.handle_radius_px + MODERN_STYLE.feather_px) * ratio, abs=PIXEL_TOLERANCE_PX,
            )
    finally:
        scene.clear()
        view.close()


@pytest.mark.parametrize("ratio", [1.5, 2.0])
def test_balance_band_width_scales_in_both_3d_views(
    app: QApplication, monkeypatch: pytest.MonkeyPatch, ratio: float,
) -> None:
    view = Terrain3DView()
    view.resize(VIEW_WIDTH_PX, VIEW_HEIGHT_PX)
    view.camera = CAMERA
    scene, renderer, _loaded = overlay_scene(monkeypatch)
    state = FeatureOverlays(balance=BalanceOverlay((np.asarray(FEATURE_LINE_WORLD),)))
    size_px: tuple[int, int] = (round(VIEW_WIDTH_PX * ratio), round(VIEW_HEIGHT_PX * ratio))
    try:
        for surface in (view, scene):
            surface.set_overlay_style("modern")
            surface.set_feature_overlays(state)
        scene.set_object_overlays(None, ratio)
        scene.sync(CAMERA, *size_px)
        for rows in (_d3d_object_rows(scene, renderer), view.object_overlay_screen_rows(*size_px, ratio)):
            core: np.ndarray = rows[rows[:, COLOUR_COLUMN].view(np.uint32) == MODERN_STYLE.neutral_argb, 1]
            width_px: float = float(np.ptp(core)) * size_px[1] * HALF_RATIO
            assert width_px == pytest.approx(MODERN_STYLE.line_px * ratio, abs=PIXEL_TOLERANCE_PX)
    finally:
        scene.clear()
        view.close()


def test_object_tool_guides_clip_behind_camera_and_reject_degenerate_paths(map_view: MapView) -> None:
    view = Terrain3DView()
    view.resize(VIEW_WIDTH_PX, VIEW_HEIGHT_PX)
    view.camera = CAMERA
    view.set_overlay_style("modern")
    size_px: tuple[int, int] = (VIEW_WIDTH_PX, VIEW_HEIGHT_PX)
    try:
        view.set_object_overlays(ObjectOverlays(ruler=(GUIDE_START_WORLD, GUIDE_CAMERA_BEHIND_WORLD)))
        rows: np.ndarray = view.object_overlay_screen_rows(*size_px, 1.0)
        assert len(rows)
        assert np.isfinite(rows[:, :COLOUR_COLUMN]).all()
        edge_px: float = MODERN_STYLE.line_px * HALF_RATIO + MODERN_STYLE.outline_px + MODERN_STYLE.feather_px
        clip_limit: float = 1 + (MITER_LIMIT_RATIO + 1) * edge_px / (min(size_px) * HALF_RATIO)
        assert np.abs(rows[:, :COLOUR_COLUMN]).max() <= clip_limit
        degenerate = ObjectOverlays(ruler=(GUIDE_START_WORLD, GUIDE_START_WORLD), lasso=(GUIDE_LASSO_PX[0],))
        view.set_object_overlays(degenerate)
        assert not len(view.object_overlay_screen_rows(*size_px, 1.0))
        map_view.set_overlay_style("modern")
        plain: np.ndarray = _rgb(map_view.viewport().grab().toImage())
        map_view.set_object_overlays(degenerate)
        np.testing.assert_array_equal(_rgb(map_view.viewport().grab().toImage()), plain)
    finally:
        view.close()


@pytest.mark.parametrize("ratio", [1.5, 2.0])
def test_object_tool_bands_and_handles_scale_in_both_3d_views(
    app: QApplication, monkeypatch: pytest.MonkeyPatch, ratio: float
) -> None:
    view = Terrain3DView()
    view.resize(VIEW_WIDTH_PX, VIEW_HEIGHT_PX)
    view.camera = CAMERA
    view.set_overlay_style("modern")
    scene, renderer, _loaded = overlay_scene(monkeypatch)
    scene.set_overlay_style("modern")
    objects = ObjectOverlays(ruler=(GUIDE_START_WORLD, GUIDE_END_WORLD))
    width_px: int = round(VIEW_WIDTH_PX * ratio)
    height_px: int = round(VIEW_HEIGHT_PX * ratio)
    try:
        view.set_object_overlays(objects)
        scene.set_object_overlays(objects, ratio)
        scene.sync(CAMERA, width_px, height_px)
        rows_d3d: np.ndarray = _d3d_object_rows(scene, renderer)
        rows_gl: np.ndarray = view.object_overlay_screen_rows(width_px, height_px, ratio)
        for rows in (rows_d3d, rows_gl):
            colours: np.ndarray = rows[:, COLOUR_COLUMN].view(np.uint32)
            core: np.ndarray = rows[colours == MODERN_STYLE.neutral_argb, 1]
            width_px_measured: float = float(np.ptp(core)) * height_px * HALF_RATIO
            assert width_px_measured == pytest.approx(MODERN_STYLE.line_px * ratio, abs=PIXEL_TOLERANCE_PX)

        objects = ObjectOverlays(field=FieldOverlay(handles=(DPI_FIELD_HANDLES_WORLD[DPI_INACTIVE_INDEX],)))
        view.set_object_overlays(objects)
        scene.set_object_overlays(objects, ratio)
        scene.sync(CAMERA, width_px, height_px)
        for rows in (_d3d_object_rows(scene, renderer), view.object_overlay_screen_rows(width_px, height_px, ratio)):
            radius_px: float = float(np.ptp(rows[:, 1])) * height_px * HALF_RATIO**2
            assert radius_px == pytest.approx((MODERN_STYLE.handle_radius_px + MODERN_STYLE.feather_px) * ratio,
                                              abs=PIXEL_TOLERANCE_PX)
    finally:
        scene.clear()
        view.close()


@pytest.mark.parametrize("ratio", [1.5, 2.0])
def test_map_scatter_handle_scale_and_pick_area(map_view: MapView, ratio: float) -> None:
    map_view.set_overlay_style("modern")
    field = FieldOverlay(handles=DPI_FIELD_HANDLES_WORLD, active_index=ACTIVE_INDEX)
    map_view.set_object_overlays(ObjectOverlays(field=field))
    width_px, height_px = map_view.view_size()
    image = QImage(round(width_px * ratio), round(height_px * ratio), QImage.Format.Format_RGBA8888)
    image.setDevicePixelRatio(ratio)
    image.fill(BACKGROUND)
    painter = QPainter(image)
    painter.setWorldTransform(map_view.viewportTransform())
    map_view.drawForeground(painter, map_view.sceneRect())
    painter.end()
    pixels: np.ndarray = _rgb(image)
    centres_world: tuple[PointWorld, ...] = tuple((x, y, 0.0) for x, y in field.handles)
    centres_px: np.ndarray = map_view.project(centres_world) * ratio
    active_x, active_y = np.rint(centres_px[ACTIVE_INDEX]).astype(int)
    np.testing.assert_array_equal(pixels[active_y, active_x], AMBER_RGB)

    router = ViewportInput(map_view, None)
    density = SimpleNamespace(field_hit_points=lambda: field.handles, field_hover=ACTIVE_INDEX)
    router.controllers = SimpleNamespace(objects=SimpleNamespace(density=density))
    for index, centre in enumerate(centres_px):
        is_active: bool = index == ACTIVE_INDEX
        radius_px: float = (MODERN_STYLE.active_radius_px if is_active else MODERN_STYLE.handle_radius_px) * ratio
        handle_x, handle_y = np.rint(centre).astype(int)
        rim: np.ndarray = pixels[:, handle_x, 0] < HANDLE_RIM_SAMPLE_CHANNEL
        rim_rows: np.ndarray = np.flatnonzero(rim)
        assert handle_y - rim_rows[0] == pytest.approx(radius_px, abs=PIXEL_TOLERANCE_PX)
        density.field_hover = ACTIVE_INDEX
        outside: QPointF = QPointF(float(centre[0]), float(centre[1] + radius_px + DPI_HANDLE_PROBE_INSET_PX)) / ratio
        assert router._update_field_hover(outside) is None
        density.field_hover = ACTIVE_INDEX
        inside: QPointF = QPointF(float(centre[0]), float(centre[1] + radius_px - DPI_HANDLE_PROBE_INSET_PX)) / ratio
        assert router._update_field_hover(inside) == index
    router.deleteLater()


def test_map_scatter_pick_uses_the_fractional_painted_centre(map_view: MapView) -> None:
    map_view.set_overlay_style("modern")
    world_x: float = FRACTIONAL_HANDLE_CENTRE_PX * CELL_SIZE / VIEW_SCALE_RATIO
    field = FieldOverlay(handles=((world_x, 0.0),))
    map_view.set_object_overlays(ObjectOverlays(field=field))
    centre_px: QPointF = map_view.viewportTransform().map(QPointF(world_x / CELL_SIZE, 0.0))
    pointer: QPointF = centre_px + QPointF(FRACTIONAL_PICK_DISTANCE_PX, 0.0)
    router = ViewportInput(map_view, None)
    density = SimpleNamespace(field_hit_points=lambda: field.handles, field_hover=None)
    router.controllers = SimpleNamespace(objects=SimpleNamespace(density=density))

    assert router._update_field_hover(pointer) == DPI_INACTIVE_INDEX
    router.deleteLater()


def test_map_scatter_active_handle_covers_coincident_inactive_handle(map_view: MapView) -> None:
    world: PointXY = DPI_FIELD_HANDLES_WORLD[DPI_INACTIVE_INDEX]
    field = FieldOverlay(handles=(world, world), active_index=DPI_INACTIVE_INDEX)
    map_view.set_overlay_style("modern")
    map_view.set_object_overlays(ObjectOverlays(field=field))
    centre_world: PointWorld = (*world, 0.0)
    centre: np.ndarray = map_view.project((centre_world,))[0] * map_view.devicePixelRatioF()
    screen_x, screen_y = np.rint(centre).astype(int)
    pixels: np.ndarray = _rgb(map_view.viewport().grab().toImage())
    np.testing.assert_array_equal(pixels[screen_y, screen_x], AMBER_RGB)


def test_map_xy_placement_preview_switches_styles(map_view: MapView) -> None:
    point_world: PointXY = GUIDE_END_WORLD[:2]
    map_view.preview_placement((point_world,), GHOST_HEADING_DEGREES)
    legacy: np.ndarray = _rgb(map_view.viewport().grab().toImage())
    map_view.set_overlay_style("modern")
    modern: np.ndarray = _rgb(map_view.viewport().grab().toImage())
    centre: np.ndarray = map_view.project((GUIDE_END_WORLD,))[0] * map_view.devicePixelRatioF()
    screen_x, screen_y = np.rint(centre).astype(int)
    assert (modern[screen_y, screen_x] > BACKGROUND.red()).all()
    map_view.set_overlay_style("legacy")
    np.testing.assert_array_equal(_rgb(map_view.viewport().grab().toImage()), legacy)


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
        spline_rows: np.ndarray = view._object_screen_rows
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
        assert view._object_screen_rows is spline_rows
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
    expected_draw = (GL.GL_TRIANGLES, 0, len(view._object_screen_rows))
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
