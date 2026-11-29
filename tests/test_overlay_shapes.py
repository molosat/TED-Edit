"""Verify the viewport-independent roles and terrain drape of spline shapes."""

from types import SimpleNamespace

import numpy as np
import pytest

from tededit import terrain_surface
from tededit.controllers.object_tools import PlacedSplineOverlay, SplineOverlay
from tededit.d3d.overlays import object_overlay_lines
from tededit.overlay_shapes import Marker, Polyline, ShapeRole, spline_shapes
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
