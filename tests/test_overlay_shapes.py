"""Verify viewport-independent guide roles and terrain draping."""

from types import SimpleNamespace

import numpy as np
import pytest

from tededit import terrain_surface
from tededit.alo import AloModel
from tededit.balance import BalanceOverlay
from tededit.brush_outline import OUTLINE_LIFT, brush_outline, outline_unit
from tededit.brushes import Brush, BrushTip, weights
from tededit.controllers.object_tools import PlacedSplineOverlay, SplineOverlay
from tededit.d3d.objects import ObjectAssets, ObjectRequest, ObjectType
from tededit.d3d.overlays import object_overlay_lines, selection_size
from tededit.model import ObjectInfo
from tededit.overlay_shapes import (
    TOOL_GUIDE_LIFT_WORLD,
    Marker,
    Polyline,
    SelectionBox,
    ShapeRole,
    ZoneCell,
    balance_path_shapes,
    brush_shapes,
    ground_screen_triangles,
    selection_box_for_object,
    selection_shapes,
    spline_shapes,
    zone_cell_shapes,
)
from tededit.overlay_style import COLOUR_COLUMN, MODERN_STYLE, apply_opacity
from tededit.ui.viewport_input import ObjectOverlays

POINTS = (
    (5.0, 5.0, 8.0),
    (15.0, 15.0, 8.0),
    (25.0, 10.0, 8.0),
    (30.0, 25.0, 8.0),
    (35.0, 35.0, 8.0),
)
ACTIVE_INDEX = 2
PLACED_LIFT_WORLD = 8.0
GHOST_HEADING_DEGREES = 135.0
SEGMENT_ENDPOINTS = 2
BRUSH_CENTRE = (100.0, 100.0, 0.0)
HALF_WEIGHT_SAMPLE = (100.0, 0.0, 0.0)
WEIGHT_GRID_SIZE = 20
WEIGHT_SAMPLE_ROW = 5
WEIGHT_SAMPLE_COLUMN = 10
SELECT_EXTENTS = (12.0, 8.0, 4.0)
SELECT_BOX_WORLD = 96.0
HALF_WEIGHT = 0.5
HALF_CONTOUR_RATIOS = {"linear": 0.5, "smooth": 0.5, "spherical": np.sqrt(0.75)}
STAMP: BrushTip = BrushTip(np.ones((2, 2), dtype=np.float32), "Stamp")
EDGE_BRUSH_CENTRE = (10.0, 25.0, OUTLINE_LIFT)
EDGE_BRUSH_RADIUS_WORLD = 18.0
EDGE_GRID_SHAPE = (4, 5)
DRAPE_GRID_SIZE = 64
UNEVEN_DRAPE_CENTRE_WORLD = (579.5, 650.5)
SCREEN_SIZE_PX = (400, 300)
NEAR_PLANE_RING = (
    (-0.5, -0.5, -0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5),
    (-0.5, 0.5, -0.5), (-0.5, -0.5, -0.5),
)
BOUNDLESS_MODEL_SCALE = 4.0
ZONE_RING_CELLS = frozenset({
    (0, 0), (1, 0), (2, 0),
    (0, 1),         (2, 1),
    (0, 2), (1, 2), (2, 2),
})
DIAGONAL_ZONE_CELLS = frozenset({(0, 0), (1, 1)})
ZONE_RING_POINT_COUNTS = (5, 13)
DIAGONAL_ZONE_POINT_COUNTS = (5, 5)


@pytest.mark.parametrize(
    ("cells", "point_counts"),
    [(ZONE_RING_CELLS, ZONE_RING_POINT_COUNTS), (DIAGONAL_ZONE_CELLS, DIAGONAL_ZONE_POINT_COUNTS)],
)
def test_zone_outlines_keep_holes_and_diagonal_contacts(cells: frozenset[ZoneCell], point_counts: tuple[int, ...]) -> None:
    outlines: tuple[Polyline, ...] = zone_cell_shapes(cells, ShapeRole.ZONE_PAINT, None, terrain_surface.D3D)
    assert tuple(sorted(len(outline.points_world) for outline in outlines)) == point_counts
    for outline in outlines:
        np.testing.assert_array_equal(outline.points_world[0], outline.points_world[-1])


def test_balance_guides_without_heights_keep_the_lifted_path_points() -> None:
    start: np.ndarray = np.array([(20.0, 40.0), (30.25, 45.0), (40.0, 60.0)])
    pad: np.ndarray = np.array([(40.0, 60.0), (-10.5, 50.0)], dtype=np.float32)
    empty: np.ndarray = np.empty((0, 2))
    paths: tuple[np.ndarray, ...] = (start, pad, empty)
    guides: tuple[Polyline, ...] = balance_path_shapes(
        BalanceOverlay(starts=(start,), pads=(pad, empty)), None, terrain_surface.D3D,
    )
    assert len(guides) == len(paths)
    for guide, path in zip(guides, paths):
        assert guide.role is ShapeRole.GUIDE
        assert isinstance(guide.points_world, np.ndarray)
        expected: np.ndarray = np.array([(x, y, TOOL_GUIDE_LIFT_WORLD) for x, y in path]).reshape(-1, 3)
        np.testing.assert_array_equal(guide.points_world, expected)


def test_pending_spline_yields_curve_and_one_handle_per_point() -> None:
    state = ObjectOverlays(
        spline=SplineOverlay(POINTS, POINTS, active_index=ACTIVE_INDEX)
    )
    curve, *handles = spline_shapes(state, None, terrain_surface.D3D)
    assert curve == Polyline(POINTS, ShapeRole.GUIDE)
    assert handles == [
        Marker(
            point,
            ShapeRole.ACTIVE_HANDLE if index == ACTIVE_INDEX else ShapeRole.HANDLE,
            None,
        )
        for index, point in enumerate(POINTS)
    ]


def test_placed_guides_are_placed_guide_role() -> None:
    guide_xy = tuple((x, y) for x, y, _height in POINTS)
    state = ObjectOverlays(
        placed_splines=(PlacedSplineOverlay(1, guide_xy, PLACED_LIFT_WORLD),)
    )
    assert spline_shapes(state, None, terrain_surface.D3D) == (
        Polyline(POINTS, ShapeRole.PLACED_GUIDE),
    )


def test_ghosts_keep_heading() -> None:
    state = ObjectOverlays(
        spline=SplineOverlay(ghosts=((1, POINTS[0], GHOST_HEADING_DEGREES),))
    )
    assert spline_shapes(state, None, terrain_surface.D3D) == (
        Marker(POINTS[0], ShapeRole.GHOST, GHOST_HEADING_DEGREES),
    )


@pytest.mark.parametrize("surface", [terrain_surface.D3D, terrain_surface.GL])
def test_spline_ghost_marker_stays_on_ground_below_elevated_preview(
    surface: terrain_surface.Surface,
) -> None:
    heights: np.ndarray = np.array([[0, 10], [20, 0]])
    geometry = SimpleNamespace(heights=heights)
    point = POINTS[0]
    state = ObjectOverlays(
        spline=SplineOverlay(ghosts=((1, point, GHOST_HEADING_DEGREES),))
    )
    (marker,) = spline_shapes(state, geometry, surface)
    x, y, _height = point
    expected_height: float = float(surface.heights_at(heights, x, y)) + OUTLINE_LIFT
    assert marker == Marker(
        (x, y, expected_height), ShapeRole.GHOST, GHOST_HEADING_DEGREES
    )


def test_no_spline_state_yields_no_shapes() -> None:
    assert spline_shapes(ObjectOverlays(), None, terrain_surface.D3D) == ()


@pytest.mark.parametrize("surface", [terrain_surface.D3D, terrain_surface.GL])
def test_pending_curve_matches_legacy_terrain_drape(
    surface: terrain_surface.Surface,
) -> None:
    geometry = SimpleNamespace(heights=np.array([[0, 5, 10], [20, 0, 10], [0, 15, 0]]))
    state = ObjectOverlays(spline=SplineOverlay(curve=POINTS, lift=PLACED_LIFT_WORLD))
    (curve,) = spline_shapes(state, geometry, surface)
    assert isinstance(curve, Polyline)
    points = np.array(curve.points_world)
    segments = np.column_stack((points[:-1], points[1:])).reshape(-1, len(POINTS[0]))
    legacy = object_overlay_lines(state, geometry, surface=surface)
    assert len(legacy) == (len(points) - 1) * SEGMENT_ENDPOINTS
    np.testing.assert_allclose(segments, legacy[:, :3], rtol=1e-6)


@pytest.mark.parametrize("falloff", tuple(HALF_CONTOUR_RATIOS))
def test_brush_inner_contour_follows_half_weight(falloff: str) -> None:
    radius_world: float = HALF_WEIGHT_SAMPLE[0] / HALF_CONTOUR_RATIOS[falloff]
    outer, inner, centre = brush_shapes(BRUSH_CENTRE, radius_world, falloff)
    brush = Brush(radius=radius_world, falloff=falloff)
    rows, columns, field = weights(
        brush, BRUSH_CENTRE[:2], WEIGHT_GRID_SIZE, WEIGHT_GRID_SIZE
    )
    assert field[
        WEIGHT_SAMPLE_ROW - rows.start, WEIGHT_SAMPLE_COLUMN - columns.start
    ] == pytest.approx(HALF_WEIGHT)
    assert outer.role is ShapeRole.BRUSH_OUTER
    assert inner.role is ShapeRole.BRUSH_HALF
    assert centre == Marker(BRUSH_CENTRE, ShapeRole.BRUSH_CENTRE, None)
    assert inner.points_world[0][0] == pytest.approx(
        BRUSH_CENTRE[0] + HALF_WEIGHT_SAMPLE[0]
    )


@pytest.mark.parametrize(
    "brush",
    [
        pytest.param(Brush(falloff="constant"), id="constant"),
        pytest.param(Brush(original_style="Circle Brush"), id="mask"),
        pytest.param(Brush(tip=STAMP), id="stamp"),
    ],
)
def test_brush_without_radial_falloff_has_no_inner_contour(brush: Brush) -> None:
    outer, centre = brush_shapes(BRUSH_CENTRE, brush.radius, brush.falloff, brush=brush)
    assert outer.role is ShapeRole.BRUSH_OUTER
    assert centre.role is ShapeRole.BRUSH_CENTRE


@pytest.mark.parametrize("surface", [terrain_surface.D3D, terrain_surface.GL])
def test_modern_brush_support_stops_at_terrain_edge(surface: terrain_surface.Surface) -> None:
    heights: np.ndarray = np.zeros(EDGE_GRID_SHAPE)
    brush: Brush = Brush(radius=EDGE_BRUSH_RADIUS_WORLD, falloff="constant")
    outer, _centre = brush_shapes(
        EDGE_BRUSH_CENTRE, brush.radius, brush.falloff, brush=brush,
        heights=heights, surface=surface,
    )
    (legacy_path,) = brush_outline(heights, EDGE_BRUSH_CENTRE[:2], brush, surface)
    points: np.ndarray = np.asarray(outer.points_world)
    assert points[:, 0].min() == 0
    assert outer.outline_world is not None
    (outline,) = outer.outline_world
    np.testing.assert_allclose(outline, legacy_path)
    for endpoint in legacy_path[[0, -1]]:
        assert np.any(np.all(np.isclose(points, endpoint), axis=1))


@pytest.mark.parametrize("surface", [terrain_surface.D3D, terrain_surface.GL])
@pytest.mark.parametrize(
    ("centre_xy", "radius", "is_flat"),
    [
        pytest.param(UNEVEN_DRAPE_CENTRE_WORLD, 100.0, False, id="batched"),
        pytest.param(UNEVEN_DRAPE_CENTRE_WORLD, 480.0, False, id="fallback"),
        pytest.param((500.0, 500.0), 27.0, True, id="near-chord-end"),
    ],
)
def test_batched_brush_drape_matches_individual_rings(
    surface: terrain_surface.Surface,
    centre_xy: tuple[float, float],
    radius: float,
    is_flat: bool,
) -> None:
    rows, columns = np.indices((DRAPE_GRID_SIZE, DRAPE_GRID_SIZE))
    heights: np.ndarray = (
        np.zeros_like(rows, dtype=float) if is_flat else np.sin(rows) * np.cos(columns)
    )
    outline: np.ndarray = outline_unit(Brush())
    closed_outline: np.ndarray = np.concatenate((outline, outline[:1]))
    radii: np.ndarray = np.array((radius, radius * HALF_WEIGHT))
    paths: np.ndarray = centre_xy + radii[:, None, None] * closed_outline
    rings, centre_z = surface.drape_rings(heights, paths, centre_xy, OUTLINE_LIFT)
    for path, ring in zip(paths, rings):
        np.testing.assert_array_equal(ring, surface.polyline(heights, path, OUTLINE_LIFT))
    assert centre_z == float(surface.heights_at(heights, *centre_xy)) + OUTLINE_LIFT


@pytest.mark.parametrize(
    ("role", "fill_argb"),
    [
        (ShapeRole.BRUSH_OUTER, apply_opacity(MODERN_STYLE.neutral_argb, MODERN_STYLE.brush_fill_ratio)),
        (ShapeRole.SELECTION, apply_opacity(MODERN_STYLE.active_argb, MODERN_STYLE.selection_fill_ratio)),
    ],
)
def test_ground_guide_fill_clips_at_near_plane(role: ShapeRole, fill_argb: int) -> None:
    identity: np.ndarray = np.eye(len(NEAR_PLANE_RING[0]) + 1)
    rows: np.ndarray = ground_screen_triangles(
        (Polyline(NEAR_PLANE_RING, role),), identity, identity, *SCREEN_SIZE_PX, 1.0,
    )
    fill: np.ndarray = rows[rows[:, COLOUR_COLUMN].view(np.uint32) == fill_argb]
    assert len(fill)
    assert fill[:, 0].min() == 0.0
    assert fill[:, 0].max() == max(point[0] for point in NEAR_PLANE_RING)


@pytest.mark.parametrize("select_box", [0.0, SELECT_BOX_WORLD])
def test_selection_rings_use_selection_highlight_size(select_box: float) -> None:
    (ring,) = selection_shapes(((BRUSH_CENTRE, SELECT_EXTENTS, select_box),))
    diameter_world: float = max(point[0] for point in ring.points_world) - min(
        point[0] for point in ring.points_world
    )
    assert ring.role is ShapeRole.SELECTION
    assert diameter_world == pytest.approx(selection_size(SELECT_EXTENTS, select_box))


def test_selection_ring_for_loaded_model_without_bounds_uses_d3d_point_box() -> None:
    object_type: ObjectType = ObjectType(1, "Prop", "PROP.ALO", scale=BOUNDLESS_MODEL_SCALE)
    assets: ObjectAssets = ObjectAssets(
        ObjectRequest("land", (object_type.crc,)),
        {object_type.crc: object_type},
        {object_type.model: AloModel((), (), {})},
        {},
        (),
    )
    selected: ObjectInfo = ObjectInfo(1, object_type.crc, BRUSH_CENTRE, (0.0, 0.0, 0.0), False)
    point_box: SelectionBox = BRUSH_CENTRE, (0.0, 0.0, 0.0), object_type.select_box
    selection_box: SelectionBox = selection_box_for_object(selected, BRUSH_CENTRE, assets)
    assert selection_shapes((selection_box,)) == selection_shapes((point_box,))
