"""Check Modern overlay tokens, projection and screen triangles without a GPU."""

import numpy as np
import pytest

from tededit.d3d.camera import perspective_fov_rh
from tededit.overlay_shapes import (
    Marker,
    PointWorld,
    ShapeRole,
    spline_screen_triangles,
)
from tededit.overlay_style import (
    MODERN_STYLE,
    ProjectedPoints,
    band_triangles,
    clip_polyline_runs,
    disc_triangles,
    pixels_to_clip,
    project_points,
)

WHITE_ARGB = 0xFFFFFFFF
DARK_ARGB = 0xFF101418
RGB_MASK = 0x00FFFFFF
VIEWPORT_WIDTH_PX = 800
VIEWPORT_HEIGHT_PX = 600
DISC_RADIUS_PX = 6.5
DISC_RIM_PX = 2.5
DISC_SEGMENTS = 24
PIXEL_TOLERANCE_PX = 0.001
FEATHER_SIDES = 2
MATRIX_DIMENSION = 4
VERTEX_COLUMNS = 6
VIEWPORT_CORNERS = 2
CAMERA_HEIGHT_WORLD = 100.0
CLIP_MARGIN_PX = 10.0
CAMERA_FOV_RADIANS: float = np.pi * 0.5
EXTREME_CLIP_X = 1e16



def test_band_is_constant_width_in_pixels() -> None:
    pixels = np.array([[10.0, 10.0], [110.0, 10.0]])
    rows = band_triangles(pixels, WHITE_ARGB, MODERN_STYLE.spline_line_px, MODERN_STYLE)
    colours = rows[:, 3].view(np.uint32)
    core_ys = rows[colours & RGB_MASK == RGB_MASK, 1]
    feathered_width_px = (
        MODERN_STYLE.spline_line_px + MODERN_STYLE.feather_px * FEATHER_SIDES
    )
    assert np.ptp(core_ys) == pytest.approx(feathered_width_px, abs=PIXEL_TOLERANCE_PX)


def test_band_draws_outline_under_core() -> None:
    pixels = np.array([[0.0, 0.0], [50.0, 0.0]])
    rows = band_triangles(pixels, WHITE_ARGB, MODERN_STYLE.line_px, MODERN_STYLE)
    first_colour = rows[:, 3].view(np.uint32)[0]
    assert first_colour & RGB_MASK == MODERN_STYLE.outline_argb & RGB_MASK


@pytest.mark.parametrize("sample_y_px", [-1.25, 1.25])
def test_bevel_keeps_the_incoming_band_at_full_width(sample_y_px: float) -> None:
    pixels = np.array([[0.0, 0.0], [100.0, 0.0], [20.0, 20.0]])
    rows = band_triangles(pixels, WHITE_ARGB, MODERN_STYLE.spline_line_px, MODERN_STYLE)
    triangles = rows.reshape(-1, 3, VERTEX_COLUMNS)
    core = triangles[
        (triangles[:, :, 3].view(np.uint32) == WHITE_ARGB).all(axis=1), :, :2
    ]
    edges = np.roll(core, -1, axis=1) - core
    offsets = np.array([75.0, sample_y_px]) - core
    sides = edges[:, :, 0] * offsets[:, :, 1] - edges[:, :, 1] * offsets[:, :, 0]
    assert ((sides > 0).all(axis=1) | (sides < 0).all(axis=1)).any()


@pytest.mark.parametrize(
    "points",
    [
        [[5.0, 5.0]],
        [[5.0, 5.0], [5.0, 5.0]],
        [[0.0, 0.0], [10.0, 0.0], [0.0, 0.1]],
    ],
)
def test_degenerate_polylines_produce_finite_geometry(
    points: list[list[float]],
) -> None:
    rows = band_triangles(
        np.array(points), WHITE_ARGB, MODERN_STYLE.line_px, MODERN_STYLE
    )
    # Packed ARGB occupies a float slot and can encode an IEEE NaN.
    assert np.isfinite(rows[:, :3]).all()
    assert np.isfinite(rows[:, 4:]).all()


def test_points_behind_camera_are_not_in_front() -> None:
    view = np.eye(MATRIX_DIMENSION)
    view[3, 2] = -CAMERA_HEIGHT_WORLD
    projection = np.eye(MATRIX_DIMENSION)
    projection[:, 3] = [0, 0, -1, 0]
    points = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 500.0]])
    projected = project_points(
        points, view, projection, VIEWPORT_WIDTH_PX, VIEWPORT_HEIGHT_PX
    )
    assert projected.in_front.tolist() == [True, False]


def test_clip_polyline_runs_keep_visible_segments_at_the_near_plane() -> None:
    projection = perspective_fov_rh(
        np.pi / 2, VIEWPORT_WIDTH_PX / VIEWPORT_HEIGHT_PX, 10.0, 100.0
    )
    points = np.array([[0.0, 0.0, -20.0], [8.0, 0.0, 20.0], [0.0, 8.0, -20.0]])
    projected = project_points(
        points,
        np.eye(MATRIX_DIMENSION),
        projection,
        VIEWPORT_WIDTH_PX,
        VIEWPORT_HEIGHT_PX,
    )
    first, last = clip_polyline_runs(
        projected, VIEWPORT_WIDTH_PX, VIEWPORT_HEIGHT_PX, CLIP_MARGIN_PX
    )
    np.testing.assert_allclose(
        first, [[400.0, 300.0], [460.0, 300.0]], atol=PIXEL_TOLERANCE_PX
    )
    np.testing.assert_allclose(
        last, [[460.0, 120.0], [400.0, 180.0]], atol=PIXEL_TOLERANCE_PX
    )


@pytest.mark.parametrize(
    ("start_world", "expected_pixels"),
    [
        ((0.0, 0.0, -50.0), [[400.0, 300.0], [445.0, 300.0]]),
        ((-1.0, 0.0, 0.0), [[432.0, 300.0], [459.0, 300.0]]),
    ],
)
def test_clip_polyline_runs_keeps_visible_segment_at_the_far_plane(
    start_world: PointWorld, expected_pixels: list[list[float]]
) -> None:
    near_world = 10.0
    far_world = 100.0
    projection: np.ndarray = perspective_fov_rh(
        CAMERA_FOV_RADIANS,
        VIEWPORT_WIDTH_PX / VIEWPORT_HEIGHT_PX,
        near_world,
        far_world,
    )
    points: np.ndarray = np.array([start_world, (30.0, 0.0, -150.0)])
    projected: ProjectedPoints = project_points(
        points,
        np.eye(MATRIX_DIMENSION),
        projection,
        VIEWPORT_WIDTH_PX,
        VIEWPORT_HEIGHT_PX,
    )
    run: np.ndarray
    (run,) = clip_polyline_runs(
        projected, VIEWPORT_WIDTH_PX, VIEWPORT_HEIGHT_PX, CLIP_MARGIN_PX
    )
    np.testing.assert_allclose(run, expected_pixels, atol=PIXEL_TOLERANCE_PX)


@pytest.mark.parametrize(
    "role", [ShapeRole.HANDLE, ShapeRole.ACTIVE_HANDLE, ShapeRole.GHOST]
)
def test_spline_markers_beyond_the_far_plane_are_discarded(role: ShapeRole) -> None:
    beyond_far_plane_world = (0.0, 0.0, 2.0)
    marker: Marker = Marker(beyond_far_plane_world, role, 0.0)
    rows: np.ndarray = spline_screen_triangles(
        (marker,),
        np.eye(MATRIX_DIMENSION),
        np.eye(MATRIX_DIMENSION),
        VIEWPORT_WIDTH_PX,
        VIEWPORT_HEIGHT_PX,
        1.0,
    )
    assert rows.size == 0


def test_clip_polyline_runs_drops_unprojectable_and_offscreen_segments() -> None:
    pixels = np.array([[1e308, 25.0], [-1e308, 50.0], [100.0, -100.0], [200.0, -100.0]])
    projected = ProjectedPoints(
        pixels, np.ones(len(pixels), dtype=bool)
    )
    assert not clip_polyline_runs(
        projected, VIEWPORT_WIDTH_PX, VIEWPORT_HEIGHT_PX, CLIP_MARGIN_PX
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_clip_polyline_runs_keeps_visible_band_to_an_extreme_side_endpoint(reverse: bool) -> None:
    points: np.ndarray = np.array([[0.0, 0.0, 0.5], [EXTREME_CLIP_X, 0.0, 0.5]])
    expected: np.ndarray = np.array([[400.0, 300.0], [810.0, 300.0]])
    if reverse:
        points = points[::-1]
        expected = expected[::-1]
    identity: np.ndarray = np.eye(MATRIX_DIMENSION)
    projected: ProjectedPoints = project_points(points, identity, identity, VIEWPORT_WIDTH_PX, VIEWPORT_HEIGHT_PX)
    (run,) = clip_polyline_runs(projected, VIEWPORT_WIDTH_PX, VIEWPORT_HEIGHT_PX, CLIP_MARGIN_PX)
    np.testing.assert_allclose(run, expected, atol=PIXEL_TOLERANCE_PX)


def test_disc_has_rim_and_fill() -> None:
    centre_px = np.array([[100.0, 100.0]])
    rows = disc_triangles(
        centre_px, DISC_RADIUS_PX, WHITE_ARGB, DARK_ARGB, DISC_RIM_PX, DISC_SEGMENTS
    )
    radii = np.linalg.norm(rows[:, :2] - centre_px, axis=1)
    assert radii.max() == pytest.approx(
        DISC_RADIUS_PX + MODERN_STYLE.feather_px, abs=PIXEL_TOLERANCE_PX
    )
    assert {WHITE_ARGB, DARK_ARGB} <= set(rows[:, 3].view(np.uint32))


def test_pixels_to_clip_maps_viewport_corners() -> None:
    rows = np.zeros((VIEWPORT_CORNERS, VERTEX_COLUMNS), dtype=np.float32)
    rows[1, :2] = VIEWPORT_WIDTH_PX, VIEWPORT_HEIGHT_PX
    clip = pixels_to_clip(rows, VIEWPORT_WIDTH_PX, VIEWPORT_HEIGHT_PX)
    np.testing.assert_array_equal(clip[:, :2], [[-1, 1], [1, -1]])


def test_tokens_match_the_spec() -> None:
    assert MODERN_STYLE.line_px == 2.5
    assert MODERN_STYLE.spline_line_px == 3.0
    assert MODERN_STYLE.handle_radius_px == 6.5
    assert MODERN_STYLE.active_radius_px == 9.0
    assert MODERN_STYLE.active_argb == 0xFFFFB020
    assert MODERN_STYLE.ghost_opacity_ratio == 0.65
    assert MODERN_STYLE.ghost_radius_px == 4.0
