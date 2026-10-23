"""Phase 7 verification criteria: the heading convention, mirror images, headings and
Team_NN renumbering (symmetry.py, gameplay.team_of / team_type)."""
import math

import numpy as np
import pytest

from tededit import gameplay, symmetry
from tededit.placement_tools import facing_angle
from editing_helpers import app  # noqa: F401

W, H = 33, 17        # centre (320, 160)


def test_heading_convention_matches_3d_and_kernel():
    from tededit.d3d.objects import object_matrix
    # The axis heading 0 sends to world +y (the model's +x, which the D3D
    # transform's Rz(90) turns), sent by heading 90 to world -x.
    forward = np.array((1.0, 0.0, 0.0, 0.0))
    assert np.allclose((forward @ object_matrix((0, 0, 0), (0, 0, 0)))[:3], (0, 1, 0), atol=1e-9)
    assert np.allclose((forward @ object_matrix((0, 0, 0), (0, 0, 90)))[:3], (-1, 0, 0), atol=1e-9)
    # facing_angle keeps the editor's float32 degree constant (89.99999 for -x).
    assert facing_angle((0, 0), (-1, 0)) == pytest.approx(90, abs=1e-4)
    assert min(facing_angle((0, 0), (0, 1)) % 360, 360 - facing_angle((0, 0), (0, 1)) % 360) < 1e-3
    assert abs(facing_angle((0, 0), (0, -1)) - 180) < 1e-3


def _tip(path):
    """The last segment of a glyph path, in scene units, from its start."""
    end = path.elementAt(path.elementCount() - 1)
    start = path.elementAt(path.elementCount() - 2)
    return end.x - start.x, end.y - start.y


@pytest.mark.parametrize("heading, world", ((0.0, (0.0, 1.0)), (90.0, (-1.0, 0.0)),
                                            (180.0, (0.0, -1.0)), (270.0, (1.0, 0.0))))
def test_2d_preview_heading_matches_convention(app, heading, world):
    from tededit.ui.map_view import MapView
    view = MapView()
    view.preview_placement([(100.0, 100.0)], heading)
    dx, dy = _tip(view._placement_preview.path())
    # Scene y is world -y.
    assert dx == pytest.approx(0.7 * world[0], abs=1e-9) and dy == pytest.approx(-0.7 * world[1], abs=1e-9)
    from PySide6.QtCore import QPointF
    from tededit.ui.map_view import heading_tip
    tip = heading_tip(QPointF(0, 0), heading, 1.0)
    assert (tip.x(), tip.y()) == pytest.approx((world[0], -world[1]), abs=1e-9)


def test_2d_object_marker_tick_matches_convention(app):
    from tededit.model import MapModel
    from tededit.ui.map_view import ObjectMarker
    from editing_helpers import object_map
    doc = object_map()
    model = doc.to_model()
    heading = model.objects[0].rotation[2]          # 15
    dx, dy = _tip(ObjectMarker(0, model).path())
    a = math.radians(heading)
    assert (dx, dy) == pytest.approx((-11 * math.sin(a), -11 * math.cos(a)), abs=1e-6)


def test_images_per_mode():
    x, y = 100.0, 40.0
    assert symmetry.images("Off", x, y, W, H) == ()
    assert symmetry.images("X", x, y, W, H) == ((540.0, 40.0, 1),)
    assert symmetry.images("Y", x, y, W, H) == ((100.0, 280.0, 1),)
    assert symmetry.images("180°", x, y, W, H) == ((540.0, 280.0, 1),)
    assert symmetry.images("4-way", x, y, W, H) == ((540.0, 40.0, 1), (100.0, 280.0, 2), (540.0, 280.0, 3))
    # Diagonal on a square map swaps x and y about the centre.
    assert symmetry.images("Diagonal", 100.0, 40.0, 17, 17) == ((40.0, 100.0, 1),)
    # A point on the axis is its own image (it is still listed).
    assert symmetry.images("X", 320.0, 10.0, W, H) == ((320.0, 10.0, 1),)
    with pytest.raises(ValueError):
        symmetry.images("Z", x, y, W, H)


def test_images_off_grid_are_dropped():
    assert symmetry.images("X", -30.0, 40.0, W, H) == ()
    # Every image of a point off the grid is off it too (the grid maps onto itself).
    assert symmetry.images("4-way", 100.0, -5.0, W, H) == ()
    assert symmetry.images("Diagonal", 400.0, 10.0, 17, 17) == ()
    # An image's index names its rule even when others are dropped.
    assert symmetry.images("4-way", 0.0, 0.0, W, H) == ((640.0, 0.0, 1), (0.0, 320.0, 2), (640.0, 320.0, 3))


def test_mirror_heading_rules():
    h = 30.0
    assert symmetry.mirror_heading("X", 1, h) == 330.0
    assert symmetry.mirror_heading("Y", 1, h) == 150.0
    assert symmetry.mirror_heading("Diagonal", 1, h) == 240.0
    assert symmetry.mirror_heading("180°", 1, h) == 210.0
    assert [symmetry.mirror_heading("4-way", k, h) for k in (1, 2, 3)] == [330.0, 150.0, 210.0]
    assert symmetry.mirror_heading("X", 1, 0.0) == 0.0 and symmetry.mirror_heading("180°", 1, 270.0) == 90.0
    for mode in ("X", "Y", "Diagonal"):
        for value in (0.0, 15.0, 90.0, 200.0, 359.0):
            assert symmetry.mirror_heading(mode, 1, symmetry.mirror_heading(mode, 1, value)) == pytest.approx(value)
    # Each rule mirrors the facing direction (-sin h, cos h) as it mirrors points.
    for mode, flip in (("X", (-1, 1)), ("Y", (1, -1)), ("180°", (-1, -1))):
        for value in (0.0, 30.0, 135.0, 300.0):
            m = math.radians(symmetry.mirror_heading(mode, 1, value))
            a = math.radians(value)
            assert (-math.sin(m), math.cos(m)) == pytest.approx((flip[0] * -math.sin(a), flip[1] * math.cos(a)))
    m, a = math.radians(symmetry.mirror_heading("Diagonal", 1, 30.0)), math.radians(30.0)
    assert (-math.sin(m), math.cos(m)) == pytest.approx((math.cos(a), -math.sin(a)))


def test_diagonal_unavailable_on_non_square():
    assert symmetry.available("Diagonal", W, H) == (False, "Diagonal mirror needs a square map")
    assert symmetry.available("Diagonal", 17, 17) == (True, "")
    for mode in ("Off", "X", "Y", "180°", "4-way"):
        assert symmetry.available(mode, W, H) == (True, "")
    assert symmetry.available("X", 0, 0)[0] is False


def test_team_renumber_examples():
    # One team per side -> 00 and 01.
    assert symmetry.team_renumber({0}, 1) == {(0, 1): 1}
    # 2v2 on one half -> 00, 01 and 02, 03.
    assert symmetry.team_renumber({0, 1}, 1) == {(0, 1): 2, (1, 1): 3}
    # One team per quadrant -> 00, 01, 02, 03.
    assert symmetry.team_renumber({0}, 3) == {(0, 1): 1, (0, 2): 2, (0, 3): 3}
    assert symmetry.team_renumber(set(), 1) == {}
    # Refusals: the teams are not 00 ..., or more than 8 teams.
    assert "not 00 to" in symmetry.team_renumber({1}, 1)
    assert "not 00 to" in symmetry.team_renumber({0, 2}, 1)
    assert "exceed the 8" in symmetry.team_renumber({0, 1, 2}, 3)
    assert symmetry.team_renumber({0, 1, 2, 3}, 1) == {(i, 1): 4 + i for i in range(4)}
    # A target type missing from the catalogue.
    names = ("Team_00_Base_Position_Marker", "TEAM_00_SPAWN_POINT_MARKER", "Prop_Tree")
    have = {"Team_01_Base_Position_Marker", "TEAM_01_SPAWN_POINT_MARKER"}
    mapping = symmetry.team_renumber({0}, 1)
    assert symmetry.renumbered_types(names, mapping, have.__contains__) == {
        ("Team_00_Base_Position_Marker", 1): "Team_01_Base_Position_Marker",
        ("TEAM_00_SPAWN_POINT_MARKER", 1): "TEAM_01_SPAWN_POINT_MARKER"}
    missing = symmetry.renumbered_types(names, mapping, {"Team_01_Base_Position_Marker"}.__contains__)
    assert missing == "TEAM_01_SPAWN_POINT_MARKER is not in the loaded catalogue"


def test_team_of_and_team_type():
    assert gameplay.team_of("Team_03_Base_Position_Marker") == 3
    assert gameplay.team_of("team_07_buildpads_position") == 7
    assert gameplay.team_of("Team_3_Base") is None and gameplay.team_of("Prop_Team_01_X") is None
    assert gameplay.team_of("") is None and gameplay.team_of(None) is None
    assert gameplay.team_type("team_00_Spawn_Point_Marker", 5) == "team_05_Spawn_Point_Marker"
    assert gameplay.team_type("TEAM_01_X", 0) == "TEAM_00_X"
    with pytest.raises(ValueError):
        gameplay.team_type("Prop", 1)


def test_bounds_symmetry_check():
    # The grid centre is (320, 160).
    assert symmetry.bounds_offset(((20.0, 20.0), (620.0, 300.0)), W, H) == 0.0
    assert symmetry.bounds_offset(((60.0, 20.0), (620.0, 300.0)), W, H) == 20.0
    assert symmetry.bounds_symmetric(((60.0, 20.0), (620.0, 300.0)), W, H)
    assert symmetry.bounds_offset(((100.0, 20.0), (620.0, 300.0)), W, H) == 40.0
    assert not symmetry.bounds_symmetric(((100.0, 20.0), (620.0, 300.0)), W, H)
    # Only the mode's own axes count.
    assert symmetry.bounds_offset(((20.0, 100.0), (620.0, 300.0)), W, H, "X") == 0.0
    assert symmetry.bounds_offset(((20.0, 100.0), (620.0, 300.0)), W, H, "Y") == 40.0
    assert symmetry.bounds_offset(((20.0, 40.0), (300.0, 300.0)), 17, 17, "Diagonal") == 10.0
    assert symmetry.bounds_offset(None, W, H) == 0.0


def test_mirrored_windows_map_vertices_exactly():
    rows, cols = slice(2, 5), slice(1, 4)
    a = np.arange(9, dtype=np.float32).reshape(3, 3)
    (r0, c0, (i,)), (r1, c1, (x,)) = symmetry.mirrored_windows("X", rows, cols, (a,), W, H)
    assert (r1, c1) == (slice(2, 5), slice(W - 4, W - 1))
    full = np.zeros((H, W)); full[rows, cols] = a
    mirrored = np.zeros((H, W)); mirrored[r1, c1] = x
    assert np.array_equal(mirrored, full[:, ::-1])
    for mode, flip in (("Y", lambda f: f[::-1, :]), ("180°", lambda f: f[::-1, ::-1])):
        (_, _, _), (r, c, (m,)) = symmetry.mirrored_windows(mode, rows, cols, (a,), W, H)
        out = np.zeros((H, W)); out[r, c] = m
        assert np.array_equal(out, flip(full))
    sq = np.zeros((17, 17)); sq[rows, cols] = a
    (_, _, _), (r, c, (m,)) = symmetry.mirrored_windows("Diagonal", rows, cols, (a,), 17, 17)
    out = np.zeros((17, 17)); out[r, c] = m
    assert np.array_equal(out, sq.T)
