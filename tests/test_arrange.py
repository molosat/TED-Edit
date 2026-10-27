"""Phase 8 M3 verification criteria: the Qt-free arrange geometry (align, distribute,
circle, grid, heading snap and face)."""
import math

import pytest

from tededit import arrange
from tededit.placement_tools import facing_angle


def test_align_min_centre_max():
    points = {1: (0, 0), 2: (10, 5), 3: (30, 9)}
    assert arrange.align(points, "x", "min") == {1: (0, 0), 2: (0, 5), 3: (0, 9)}
    assert arrange.align(points, "x", "centre") == {1: (15, 0), 2: (15, 5), 3: (15, 9)}
    assert arrange.align(points, "x", "max") == {1: (30, 0), 2: (30, 5), 3: (30, 9)}
    centred = arrange.align(points, "y", "centre")
    assert centred == {1: (0, 4.5), 2: (10, 4.5), 3: (30, 4.5)}
    assert list(centred) == [1, 2, 3]


def test_distribute_keeps_ends_and_orders_ties_by_id():
    points = {3: (0, 0), 1: (10, 0), 2: (10, 0), 4: (90, 0)}
    result = arrange.distribute(points, "x")
    assert {oid: xy[0] for oid, xy in result.items()} == {3: 0, 1: 30, 2: 60, 4: 90}
    assert list(result) == [3, 1, 2, 4]
    assert all(xy[1] == 0 for xy in result.values())
    two = {1: (5, 1), 2: (0, 7)}
    assert arrange.distribute(two, "y") == two


def test_circle_positions_and_order():
    # Corners of a square around (100, 100), at 45, 135, 225 and 315 degrees.
    points = {7: (110, 110), 5: (90, 110), 6: (90, 90), 8: (110, 90)}
    result = arrange.circle(points, 50, 0)
    assert list(result) == [7, 5, 6, 8]
    angles = {}
    for oid, (x, y) in result.items():
        assert math.hypot(x - 100, y - 100) == pytest.approx(50, abs=1e-9)
        angles[oid] = round(math.degrees(math.atan2(y - 100, x - 100))) % 360
    # Ordered by the current angle: 45 -> 0, 135 -> 90, 225 -> 180, 315 -> 270.
    assert angles == {7: 0, 5: 90, 6: 180, 8: 270}


def test_circle_ties_by_id_and_start():
    points = {2: (0, 0), 1: (0, 0)}
    result = arrange.circle(points, 10, 90)
    assert result[1] == pytest.approx((0, 10))
    assert result[2] == pytest.approx((0, -10))


def test_grid_rows_in_selection_order():
    points = {9: (50, 30), 3: (10, 70), 4: (20, 20), 1: (0, 0), 2: (5, 5)}
    result = arrange.grid(points, 2, 40)
    assert list(result) == [9, 3, 4, 1, 2]
    assert result == {9: (0, 0), 3: (40, 0), 4: (0, 40), 1: (40, 40), 2: (0, 80)}


def test_snap_heading():
    assert arrange.snap_heading(52, 45) == 45
    assert arrange.snap_heading(359, 15) == 0
    assert arrange.snap_heading(-20, 90) == 0
    # Python's round: half to even, so 1.5 steps rounds to 2 and 0.5 to 0.
    assert arrange.snap_heading(135, 90) == 180
    assert arrange.snap_heading(45, 90) == 0


def test_face_and_circle_heading_match_the_place_tool():
    assert arrange.face((0, 0), (0, 10)) == facing_angle((0, 0), (0, 10))
    assert arrange.circle_heading((10, 0), (0, 0), "Face centre") == facing_angle((10, 0), (0, 0))
    assert arrange.circle_heading((10, 0), (0, 0), "Face outward") == facing_angle((0, 0), (10, 0))
    assert arrange.circle_heading((10, 0), (0, 0), "Keep heading") is None
