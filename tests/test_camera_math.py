"""Camera navigation is pure, time based, and safe at zero distance."""
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from editing_helpers import app, fake_3d, flat_map, hub, make_editable_map, make_window  # noqa: F401
from tededit import tactical
from tededit.camera_math import (GameCameraTable, arrow, game_pose, game_table,
                                 orbit, overhead, pan, same_pose, zoom)
from tededit.d3d.camera import EditorCamera, editor_view_basis, map_camera
from tededit.d3d.overlays import pick_terrain, view_ray
from test_tactical import LAND, SPACE, xml as tactical_xml


def cam(*, distance=900, pitch=40, yaw=0):
    return EditorCamera((0, 0, 0), pitch, yaw, distance)


def test_wheel_five_notches_900_to_650_and_clamps():
    original = cam()
    assert zoom(original, 5).distance == 650
    assert zoom(cam(distance=20), 1).distance == 0
    assert zoom(cam(distance=59990), -1).distance == 60000
    assert original.distance == 900


def test_orbit_dominant_axis_and_pitch_clamp():
    c = orbit(cam(), 100, 10)
    assert c.yaw_deg == pytest.approx(13.2) and c.pitch_deg == 40
    assert orbit(cam(pitch=79), 0, -1000).pitch_deg == 80
    assert orbit(cam(pitch=1), 0, 1000).pitch_deg == 0


def test_pan_half_width_moves_one_distance():
    original = cam()
    c = pan(original, 400, 0, view_width=800)
    assert np.linalg.norm(c.target[:2] - original.target[:2]) == pytest.approx(900)
    assert np.array_equal(original.target, (0, 0, 0))


def test_arrows_are_time_based():
    original = cam()
    a = arrow(original, "Left", False, 1)
    b = arrow(arrow(original, "Left", False, .5), "Left", False, .5)
    assert np.linalg.norm(a.target - original.target) == pytest.approx(270)
    assert a.target == pytest.approx(b.target)
    assert arrow(original, "Left", True, 1).yaw_deg == pytest.approx(-45)


def test_overhead_on_4360_map(tmp_path):
    doc = make_editable_map(tmp_path, np.zeros((219, 219), np.int16))
    c = overhead(doc)
    assert (c.pitch_deg, c.yaw_deg) == (80, 0)
    assert c.target == pytest.approx((2180, 2180, 0))
    assert c.distance == pytest.approx(4187.7, abs=.5)


@pytest.mark.parametrize("extent", ["12000x8000", "8000x12000"])
def test_overhead_frames_real_space_document(extent):
    from tededit.document import MapDocument
    from tededit.d3d.camera import SPACE_NEAR, SPACE_FAR
    doc = MapDocument.new("space", extent=extent)
    assert doc.heights is None and (doc.width, doc.height) == (0, 0)
    c = overhead(doc)
    assert c.target == pytest.approx((0, 0, 0))
    assert c.distance == pytest.approx(6000/math.tan(math.radians(27.5)))
    assert (c.pitch_deg, c.yaw_deg, c.near, c.far) == (80, 0, SPACE_NEAR, SPACE_FAR)
    assert np.isfinite(c.matrices(800, 600)).all()


def test_restored_overhead_applies_on_reopen_and_map_replacement(hub, flat_map, tmp_path):
    from PySide6.QtCore import QSettings
    from tededit.controllers.camera import CameraController
    from tededit.document import MapDocument
    from tededit.camera_math import same_pose
    settings_path = str(tmp_path / "camera.ini")
    settings = QSettings(settings_path, QSettings.IniFormat)
    settings.setValue("view/camera_mode", "Overhead")
    settings.sync()
    hub.host = SimpleNamespace(settings=QSettings(settings_path, QSettings.IniFormat))
    camera = CameraController(hub)
    camera.attached()
    flat_map.save_copy(tmp_path / "reopened.ted")
    reopened = MapDocument(tmp_path / "reopened.ted")
    for doc in (reopened, make_editable_map(tmp_path, np.zeros((65, 65), np.int16)),
                MapDocument.new("space", extent="12000x8000")):
        camera.configure(doc)
        assert camera.get("mode") == "Overhead"
        assert same_pose(camera.current(), overhead(doc))
        camera.hold_game(True)
        # E8 (Decision 2): land 55 at full zoom-out, space 50.
        assert camera.current().pitch_deg == (50 if doc.kind == "space" else 55)
        # Replacing a map must also leave its transient game camera.


@pytest.mark.parametrize("space, field", [(False, "Fov_Default"), (False, "Distance_Max"),
                                          (False, "Pitch_Spline"), (False, "Distance_Spline"),
                                          (True, "Fov_Default"), (True, "Distance_Min"),
                                          (True, "Distance_Max"), (True, "Pitch_Default")])
@pytest.mark.parametrize("empty", ["", "   "])
def test_empty_game_camera_fields_fall_back(space, field, empty):
    """E8 (Decision 2): game_table derives from tactical.table, which falls
    back whole on an empty field."""
    land, space_fields = dict(LAND), dict(SPACE)
    (space_fields if space else land)[field] = empty
    data = SimpleNamespace(read=lambda path: tactical_xml(land, space_fields))
    assert tactical.table(data, space).source.startswith("built-in (TACTICALCAMERAS.XML: ")
    assert game_table(data, space) == game_table(None, space)


def test_game_pose_reads_land_mode_and_restores(hub):
    content = tactical_xml(dict(LAND, Distance_Max="470", Distance_Spline="0 170, 0.3 220, 1 470",
                                Pitch_Spline="0 27, 0.35 45, 1 56"), SPACE)
    data = SimpleNamespace(read=lambda path: content)
    assert game_table(data, space=False) == GameCameraTable(56, 55, 470)
    # The opening pose: the pitch at full zoom-out and Distance_Max (E8, E9).
    assert game_table(None, space=False) == GameCameraTable(55, 55, 460)
    assert game_table(None, space=True) == GameCameraTable(50, 55, 1900)
    before = hub.camera.current()
    hub.camera.hold_game(True)
    assert hub.camera.current().distance == 460
    assert hub.camera.current().pitch_deg == 55
    hub.camera.hold_game(False)
    assert hub.camera.current().target == pytest.approx(before.target)
    assert hub.camera.current().distance == before.distance
    hub.camera.game(); hub.camera.leaving()
    assert hub.camera.current().distance == before.distance


def test_overhead_perspective_restores_exact_pose(hub):
    camera = hub.camera
    before = EditorCamera((120, 230, 34), 42, 63, 777, 61, 2, 45000, True)
    camera.set_pose(before)
    assert camera.overhead()
    assert same_pose(camera.current(), overhead(camera.map_document))
    # Repeating Overhead must not replace the saved Perspective pose.
    assert camera.overhead()
    assert camera.perspective() and camera.get("mode") == "Perspective"
    assert same_pose(camera.current(), before)
    assert camera.overhead()
    assert same_pose(camera.current(), overhead(camera.map_document))
    assert camera.perspective() and same_pose(camera.current(), before)


def test_space_hold_preserves_game_latch_and_saved_pose(hub):
    camera = hub.camera
    before = EditorCamera((120, 230, 34), 42, 63, 777, 61, 2, 45000, True)
    camera.set_pose(before)
    assert camera.game()
    latched = camera.current()
    camera.hold_game(True)
    camera.hold_game(False)
    assert camera.get("mode") == "Game camera"
    assert same_pose(camera.current(), latched)
    camera.leaving()
    assert camera.get("mode") == "Perspective"
    assert same_pose(camera.current(), before)
    camera.hold_game(True)
    assert same_pose(camera.current(), game_pose(before, game_table(None, False)))
    camera.hold_game(False)
    assert camera.get("mode") == "Perspective"
    assert same_pose(camera.current(), before)


def test_game_camera_hold_never_touches_the_document_or_settings(make_window, flat_map, app):
    """E8 / K21: a Space hold previews the game camera and writes nowhere.

    The editor overwrites the home pose, which its next save stores (H21).
    TED-Edit's hold leaves the map bytes, dirty state, history and stored
    camera alone, and the window persists no camera key.
    """
    from tededit.ui import main_window
    window = make_window()
    window.show_document(flat_map)
    doc = flat_map
    stored = map_camera(doc)
    before = (doc.preview_bytes, doc.dirty, doc.history.labels)
    camera = window.controllers.camera
    pose = camera.current()
    camera.hold_game(True)
    assert same_pose(camera.current(), game_pose(pose, game_table(None, False)))
    camera.hold_game(False)
    assert same_pose(camera.current(), pose)
    window._save_layout()
    assert (doc.preview_bytes, doc.dirty, doc.history.labels) == before
    after = map_camera(doc)
    assert (after is None and stored is None) or same_pose(after, stored)
    keys = [key for key in main_window.QSettings().allKeys()
            if any(word in key.lower() for word in ("camera", "pose", "game", "overhead"))]
    assert keys == []
    window.close()


def test_zero_distance_has_valid_basis_and_pick(flat_map):
    c = EditorCamera((320, 320, 100), 80, 0, 0)
    assert np.array_equal(c.eye, c.target)
    for matrix in c.matrices(800, 600):
        assert np.isfinite(matrix).all() and abs(np.linalg.det(matrix)) > 0
        assert matrix @ np.linalg.inv(matrix) == pytest.approx(np.eye(4), abs=1e-4)
    hit = pick_terrain(flat_map.to_model().heights, *view_ray(c, 800, 600, 400, 300))
    assert hit is not None and np.isfinite(hit).all()
    assert 0 <= hit[0] <= 640 and 0 <= hit[1] <= 640


def test_yaw_wraps_both_boundaries():
    assert orbit(cam(yaw=359), 100, 0).yaw_deg == pytest.approx(12.2)
    assert orbit(cam(yaw=-359), -100, 0).yaw_deg == pytest.approx(-12.2)
    assert np.asarray(editor_view_basis(40, 10)) == pytest.approx(np.asarray(editor_view_basis(40, 370)), abs=1e-6)
