"""D3DX formulas checked without Qt, a DLL, or a graphics device."""

import math

import numpy as np
import pytest

from tededit.d3d.camera import EditorCamera, editor_camera_eye, look_at_rh, orbit_eye, perspective_fov_rh


def test_editor_camera_pose_and_clip_centre():
    camera = EditorCamera((125, 200, 30), 50, -35, 460)
    world, view, projection = camera.matrices(960, 540)
    for matrix in (world, view, projection):
        assert matrix.shape == (4, 4) and matrix.dtype == np.float32 and matrix.flags.c_contiguous
    clip = np.append(camera.target, 1) @ world @ view @ projection
    np.testing.assert_allclose(clip[:2] / clip[3], (0, 0), atol=2e-7)
    # DECOMPILED FUN_140282fe0: yaw 0 sits south of the target, yaw 90 west.
    np.testing.assert_allclose(editor_camera_eye((10, 20, 30), 0, 0, 5), (10, 15, 30), atol=1e-6)
    np.testing.assert_allclose(editor_camera_eye((10, 20, 30), 0, 90, 5), (5, 20, 30), atol=1e-6)
    # Pitch clamps to 80 (Overhead asks for 89) and distance to 0..60000.
    np.testing.assert_allclose(editor_camera_eye((0, 0, 0), 89, 0, 1),
                               editor_camera_eye((0, 0, 0), 80, 0, 1))
    assert editor_camera_eye((0, 0, 0), 90, 0, 1e6)[2] <= 60000


def test_editor_camera_keeps_horizontal_fov_at_the_pane_aspect():
    camera = EditorCamera((0, 0, 0), 30, 20, 460)
    for width, height in ((1200, 600), (600, 900)):
        projection = camera.matrices(width, height)[2]
        assert projection[0, 0] == pytest.approx(1 / math.tan(math.radians(27.5)), abs=1e-6)
        assert projection[1, 1] / projection[0, 0] == pytest.approx(width / height, rel=1e-6)


def test_editor_camera_editor_aspect_reproduces_the_stretched_frame():
    camera = EditorCamera((0, 0, 0), 30, 20, 460, fov_deg=55, editor_aspect=True)
    world, view, projection = camera.matrices(1200, 600)
    inverse_view = np.linalg.inv(view.astype(float))
    for distance, expected in ((camera.near, 0), (camera.far, 1)):
        point = np.array((0, 0, -distance, 1)) @ inverse_view
        clip = point @ world @ view @ projection
        assert clip[2] / clip[3] == pytest.approx(expected, abs=2e-7)
    # OBSERVED live editor matrix: 1.92098 and 2.56131, near 1, far 60000, for a 2271x1250 pane.
    assert (camera.near, camera.far) == (1, 60000)
    assert projection[0, 0] == pytest.approx(1.9209821, abs=1e-6)
    assert projection[1, 1] == pytest.approx(2.5613096, abs=1e-6)
    np.testing.assert_array_equal(projection, camera.matrices(2271, 1250)[2])


def test_editor_camera_from_kernel_fields(monkeypatch):
    from types import SimpleNamespace
    from tededit import fields
    from tededit.d3d.camera import map_camera
    values = {"camera.target": (30, 40, 5), "camera.pitch": 34,
              "camera.yaw": 120, "camera.distance": 460}
    calls = []
    document = object()
    def read(doc, name):
        assert doc is document
        calls.append(name)
        return SimpleNamespace(value=values[name])
    monkeypatch.setattr(fields, "read_field", read)
    camera = map_camera(document)
    assert set(calls) == set(values)
    assert camera.pitch_deg == 34 and camera.yaw_deg == 120 and camera.distance == 460
    np.testing.assert_allclose(camera.target, (30, 40, 5))
    values["camera.distance"] = None
    assert map_camera(document) is None


def test_editor_camera_pole_and_invalid_dimensions():
    camera = EditorCamera((0, 0, 0), 90, 0, 100)
    assert np.isfinite(camera.matrices(640, 480)[1]).all()
    with pytest.raises(ValueError):
        camera.matrices(640, 0)


def test_saved_camera_reads_actual_kernel_record():
    import sys
    from tededit import kernel
    from tededit.document import MapDocument
    from tededit.d3d.camera import map_camera
    try:
        tools = kernel.locate_kernel()
    except kernel.KernelNotFound as exc:
        pytest.skip(str(exc))
    sys.path.insert(0, str(tools / "tests"))
    import ted_fixtures as fx
    record = fx.camera_stream(target=(20, 30, 7), pitch=34, yaw=70, distance=460)
    document = MapDocument.from_bytes(fx.land_map(extra_terrain=fx.chunk(0x10C, record)), "camera.ted")
    camera = map_camera(document)
    assert camera.pitch_deg == 34 and camera.yaw_deg == 70 and camera.distance == 460
    np.testing.assert_allclose(camera.target, (20, 30, 7))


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


def test_space_maps_use_the_editors_space_planes():
    from types import SimpleNamespace
    from tededit.d3d.camera import SPACE_FAR, SPACE_NEAR, for_document
    camera = EditorCamera((0, 0, 0), 34, 0, 900)
    space = for_document(camera, SimpleNamespace(kind="space"))
    assert (space.near, space.far) == (SPACE_NEAR, SPACE_FAR) == (10., 100000.)
    _, _, projection = space.matrices(800, 600)
    # OBSERVED trace_space: P[2][2] -1.0001, P[3][2] -10.001.
    assert projection[2, 2] == pytest.approx(-1.0001, abs=1e-6) and projection[3, 2] == pytest.approx(-10.001, abs=1e-5)
    assert for_document(camera, SimpleNamespace(kind="land")) is camera
    assert for_document(None, SimpleNamespace(kind="space")) is None
