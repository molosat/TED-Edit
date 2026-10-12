"""Synthetic rivers only; no map, game, or capture bytes."""
import math

import pytest

from eaw_formats.ted_river_passability import (
    _F, _hit, _ribbon, river_cells, river_cells_for_track,
)
from eaw_formats.ted_tracks import Mini, new_track_record, parse_tracks


def straightforward_cells(vertices, triangles, width, height):
    """Independent double-precision edge signs, scanning the entire grid."""
    def inside(x, y, indices):
        a, b, c = [tuple(float(v) for v in vertices[i]) for i in indices]
        if not all(math.isfinite(v) for point in (a, b, c) for v in point):
            return False
        area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if area == 0:
            return False
        signs = [(q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0])
                 for p, q in ((a, b), (b, c), (c, a))]
        return all(s >= 0 for s in signs) or all(s <= 0 for s in signs)

    return tuple((row, column) for row in range(height) for column in range(width)
                 if any(inside(20 * column, 20 * row, t) for t in triangles))


@pytest.mark.parametrize("spacing", [10, 50])
@pytest.mark.parametrize("ncol", [2, 3, 4])
@pytest.mark.parametrize("points,widths", [
    ([(0, 40, 0), (60, 40, 0), (120, 40, 0)], [40, 40, 40]),
    ([(3, 7, 0), (63, 67, 0), (123, 127, 0)], [33, 33, 33]),
    ([(7, 3, 0), (47, 63, 10), (113, 127, 3), (67, 187, 0)], [23, 77, 41, 103]),
    ([(7, 3, 0), (47, 63, 0), (113, 127, 0)], [35, 0, 65]),
])
def test_matches_independent_full_grid_scan(points, widths, spacing, ncol):
    vertices, triangles = _ribbon(points, widths, spacing, ncol)
    expected = straightforward_cells(vertices, triangles, 12, 12)
    assert river_cells(points, widths, spacing, 12, 12, ncol) == expected


def test_hand_computed_vertical_rectangle_includes_edges():
    points = [(40, 0, 0), (40, 40, 0), (40, 80, 0)]
    expected = tuple((row, column) for row in range(5) for column in (1, 2, 3))
    assert river_cells(points, [40] * 3, 50, 8, 8) == expected


@pytest.mark.parametrize("points", [[], [(0, 0, 0)], [(0, 0, 0), (20, 20, 0)]])
def test_fewer_than_three_points(points):
    assert river_cells(points, [20] * len(points), 10, 8, 8) == ()


def test_horizontal_tangent_retains_nan_behavior():
    points = [(0, 40, 0), (60, 40, 0), (120, 40, 0)]
    vertices, _ = _ribbon(points, [40] * 3, 10)
    assert all(math.isnan(y) for _, y in vertices)
    assert river_cells(points, [40] * 3, 10, 8, 8) == ()


def test_one_zero_dy_sample_does_not_discard_entire_river():
    points = [(20, 20, 0), (80, 80, 0), (140, 20, 0)]
    vertices, triangles = _ribbon(points, [45] * 3, 10)
    assert any(math.isnan(y) for _, y in vertices)
    actual = river_cells(points, [45] * 3, 10, 10, 10)
    assert actual
    assert actual == straightforward_cells(vertices, triangles, 10, 10)


def test_grid_clipping_and_row_column_order():
    points = [(0, -40, 0), (0, 40, 0), (0, 120, 0)]
    expected = tuple((row, column) for row in range(3) for column in range(2))
    assert river_cells(points, [40] * 3, 50, 2, 3) == expected
    assert river_cells(points, [40] * 3, 50, 0, 3) == ()
    assert river_cells(points, [40] * 3, 50, 2, 0) == ()


def test_track_convenience_reads_properties_widths_and_all_105_minis():
    track = parse_tracks(new_track_record([(3, 7, 0), (63, 67, 0), (123, 127, 0)])).tracks[0]
    track.set_property("track_type", 2)
    track.set_property("segment_width", 10)
    for index, width in enumerate((33, 55, 77)):
        track.set_point_width(index, width)
    # Unknown minis are still columns: NCOL counts minis, not just mini ID 9.
    leaf = next(c for c in track.chunks if c.chunk_id == 0x105)
    leaf.minis.append(Mini(0x94, b""))
    before = track.to_bytes()
    assert river_cells_for_track(track, 12, 12) == river_cells(
        track.points, track.widths, 10, 12, 12, ncol=4)
    assert track.to_bytes() == before


@pytest.mark.parametrize("track_type", [0, 1])
def test_track_convenience_refuses_non_rivers(track_type):
    track = parse_tracks(new_track_record([(0, 0, 0), (20, 20, 0), (40, 40, 0)])).tracks[0]
    track.set_property("track_type", track_type)
    with pytest.raises(ValueError, match="River"):
        river_cells_for_track(track, 8, 8)


def test_float32_rounding_and_ieee_zero_division():
    assert _F(16777216) + _F(1) == 16777216
    assert math.isnan(_F(0) / _F(0))
    assert _F(1) / _F(-0.0) == -math.inf
    assert math.isnan(_F(0) * _F(math.inf))


def test_inclusive_hit_and_degenerate_triangle():
    vertices = [(_F(x), _F(y)) for x, y in ((0, 0), (40, 0), (0, 40))]
    assert _hit(0, 0, *vertices)
    assert _hit(20, 20, *vertices)
    assert not _hit(40, 40, *vertices)
    assert not _hit(0, 0, vertices[0], vertices[0], vertices[0])
