"""D3DX formulas checked without Qt, a DLL, or a graphics device."""

import math

import numpy as np
import pytest

from tededit.d3d.camera import look_at_rh, orbit_eye, perspective_fov_rh


def test_projection_matches_hand_computed_d3dx_matrix():
    # 90-degree vertical FOV, aspect 2, near 2 and far 10:
    # yScale=1, xScale=1/2, zScale=-5/4, zTranslation=-5/2.
    matrix = perspective_fov_rh(math.pi / 2, 2, 2, 10)
    expected = ((0.5, 0, 0, 0), (0, 1, 0, 0),
                (0, 0, -1.25, -1), (0, 0, -2.5, 0))
    np.testing.assert_allclose(matrix, expected, atol=1e-7)
    assert matrix.dtype == np.float32 and matrix.flags.c_contiguous


@pytest.mark.parametrize("near,far", [(1, 10000), (2, 10), (0.1, 100)])
def test_projection_maps_near_and_far_to_d3d_depth(near, far):
    matrix = perspective_fov_rh(math.radians(55), 16 / 9, near, far)
    for distance, depth in ((near, 0), (far, 1)):
        clip = np.array((0, 0, -distance, 1)) @ matrix
        assert clip[3] == pytest.approx(distance)
        assert clip[2] / clip[3] == pytest.approx(depth, abs=2e-7)


def test_look_at_matches_hand_computed_z_up_basis():
    # From (0,-10,0) toward origin: right=+X, up=+Z, backward=-Y.
    view = look_at_rh((0, -10, 0), (0, 0, 0), (0, 0, 1))
    expected = ((1, 0, 0, 0), (0, 0, -1, 0),
                (0, 1, 0, 0), (0, 0, -10, 1))
    np.testing.assert_allclose(view, expected, atol=1e-7)
    np.testing.assert_allclose(np.array((0, -10, 0, 1)) @ view, (0, 0, 0, 1), atol=1e-7)
    assert view.dtype == np.float32 and view.flags.c_contiguous


def test_look_at_basis_is_orthonormal_and_right_handed():
    eye, target = (15, -23, 80), (30, 50, 7)
    view = look_at_rh(eye, target, (0, 0, 1))
    basis = view[:3, :3].astype(np.float64)
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-7)
    assert np.linalg.det(basis) == pytest.approx(1, abs=1e-7)
    np.testing.assert_allclose(np.append(eye, 1) @ view, (0, 0, 0, 1), atol=5e-6)
    target_view = np.append(target, 1) @ view
    assert target_view[2] == pytest.approx(-np.linalg.norm(np.subtract(eye, target)), abs=5e-6)


def test_target_projects_to_clip_centre():
    target = np.array((125, 200, 30))
    eye = orbit_eye(target, -0.8, 0.7, 500)
    view = look_at_rh(eye, target, (0, 0, 1))
    projection = perspective_fov_rh(math.radians(55), 1.5, 1, 10000)
    clip = np.append(target, 1) @ view @ projection
    np.testing.assert_allclose(clip[:2] / clip[3], (0, 0), atol=2e-7)
    assert 0 < clip[2] / clip[3] < 1


def test_orbit_uses_z_up_and_radians():
    target = (10, 20, 30)
    np.testing.assert_allclose(orbit_eye(target, 0, 0, 5), (15, 20, 30))
    np.testing.assert_allclose(orbit_eye(target, math.pi / 2, 0, 5), (10, 25, 30), atol=1e-6)
    np.testing.assert_allclose(orbit_eye(target, 0, math.pi / 2, 5), (10, 20, 35), atol=1e-6)


@pytest.mark.parametrize("args", [(0, 1, 1, 10), (math.pi, 1, 1, 10),
                                  (1, 0, 1, 10), (1, 1, 0, 10),
                                  (1, 1, 10, 10), (1, 1, 1, math.inf)])
def test_invalid_projection_is_rejected(args):
    with pytest.raises(ValueError):
        perspective_fov_rh(*args)


def test_degenerate_look_at_is_rejected():
    with pytest.raises(ValueError, match="differ"):
        look_at_rh((0, 0, 0), (0, 0, 0))
    with pytest.raises(ValueError, match="parallel"):
        look_at_rh((0, 0, 1), (0, 0, 0), (0, 0, 1))
