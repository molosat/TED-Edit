"""Spline sampling for placement (W3, verification criteria), Qt-free."""

from collections.abc import Collection, Iterator
import math

import numpy as np
import pytest

from tededit import seeded, splines
from tededit.templates import TemplateChoice

POINTS = [(100.0, 100.0), (300.0, 180.0), (420.0, 400.0), (700.0, 380.0)]


def nearest_distance(curve, point):
    return float(np.min(np.hypot(curve[:, 0] - point[0], curve[:, 1] - point[1])))


def test_spline_passes_through_points():
    curve = splines.catmull_rom(POINTS)
    assert curve.shape[1] == 2 and len(curve) == 3 * 32 + 1
    assert tuple(curve[0]) == pytest.approx(POINTS[0]) and tuple(curve[-1]) == pytest.approx(POINTS[-1])
    for point in POINTS:
        assert nearest_distance(curve, point) < 1e-9
    # Centripetal: no cusp or loop on a tight turn, and a smooth (finite) curve.
    sharp = splines.catmull_rom([(0.0, 0.0), (100.0, 0.0), (100.0, 5.0), (0.0, 5.0)], samples_per_segment=64)
    assert np.isfinite(sharp).all()
    assert sharp[:, 0].max() < 130.0


# Chords 1, 16 and 81: the centripetal knots (square roots of the chords)
# are 0, 1, 5 and 14, so a hand evaluation stays exact.
UNEVEN = [(0.0, 0.0), (1.0, 0.0), (1.0, 16.0), (82.0, 16.0)]


def test_non_uniform_knots_match_hand_barry_goldman():
    """The middle span (p1 to p2, whose four points need no phantom) at its
    half-way sample, u = 3 on knots 0, 1, 5, 14, evaluated by hand:
    A1 = -2 p0 + 3 p1 = (3, 0); A2 = (p1 + p2) / 2 = (1, 8);
    A3 = 11/9 p2 - 2/9 p3 = (-17, 16); B1 = 2/5 A1 + 3/5 A2 = (9/5, 24/5);
    B2 = 11/13 A2 + 2/13 A3 = (-23/13, 120/13); C = (B1 + B2) / 2 = (1/65, 456/65).
    The uniform curve there is (-4, 8)."""
    curve = splines.catmull_rom(UNEVEN, 4)
    assert tuple(curve[4]) == pytest.approx(UNEVEN[1]) and tuple(curve[8]) == pytest.approx(UNEVEN[2])
    assert tuple(curve[6]) == pytest.approx((1 / 65, 456 / 65), abs=1e-12)


def test_non_uniform_knots_match_the_hermite_form():
    """The same span against an independent formulation: the cubic Hermite
    with the non-uniform Catmull-Rom tangents (scaled to the span), at every
    sample."""
    p0, p1, p2, p3 = (np.asarray(p) for p in UNEVEN)
    t0, t1, t2, t3 = 0.0, 1.0, 5.0, 14.0
    m1 = (t2 - t1) * ((p1 - p0) / (t1 - t0) - (p2 - p0) / (t2 - t0) + (p2 - p1) / (t2 - t1))
    m2 = (t2 - t1) * ((p2 - p1) / (t2 - t1) - (p3 - p1) / (t3 - t1) + (p3 - p2) / (t3 - t2))
    samples = 16
    curve = splines.catmull_rom(UNEVEN, samples)
    for k in range(samples):
        s = k / samples
        expected = ((2 * s**3 - 3 * s**2 + 1) * p1 + (s**3 - 2 * s**2 + s) * m1
                    + (-2 * s**3 + 3 * s**2) * p2 + (s**3 - s**2) * m2)
        assert np.allclose(curve[samples + k], expected, atol=1e-9), (k, curve[samples + k], expected)


def test_positions_spaced_by_interval_along_arc():
    curve = splines.catmull_rom(POINTS, samples_per_segment=2048)
    total = float(np.hypot(*np.diff(curve, axis=0).T).sum())
    positions = splines.spline_positions(POINTS, 50.0)
    assert len(positions) == math.floor(total / 50.0) + 1
    assert positions[0][:2] == pytest.approx(POINTS[0])
    # Each position lies on the curve, 50 units of arc after the last.
    lengths = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(curve, axis=0).T))))
    arcs = []
    for x, y, _h in positions:
        assert nearest_distance(curve, (x, y)) < 0.5
        arcs.append(float(lengths[np.argmin(np.hypot(curve[:, 0] - x, curve[:, 1] - y))]))
    gaps = np.diff(arcs)
    assert gaps == pytest.approx(np.full(len(gaps), 50.0), rel=0.01)


def test_tangent_heading_convention():
    up = splines.spline_positions([(0.0, 0.0), (0.0, 200.0)], 50.0)
    assert [h for _x, _y, h in up] == pytest.approx([0.0] * len(up), abs=1e-3)
    left = splines.spline_positions([(400.0, 0.0), (0.0, 0.0)], 50.0)
    assert [h for _x, _y, h in left] == pytest.approx([90.0] * len(left), abs=1e-3)
    down = splines.spline_positions([(0.0, 400.0), (0.0, 0.0)], 100.0)
    assert down[0][2] == pytest.approx(180.0, abs=1e-3)
    offset = splines.spline_positions([(0.0, 0.0), (0.0, 200.0)], 50.0, heading_offset=-30.0)
    assert offset[0][2] == pytest.approx(330.0, abs=1e-3)
    fixed = splines.spline_positions(POINTS, 80.0, heading_mode="fixed", fixed_heading=45.0)
    assert {h for _x, _y, h in fixed} == {45.0}
    rng = seeded.rng_for(1, 1)
    random = splines.spline_positions(POINTS, 80.0, heading_mode="random", rng=rng)
    assert all(0.0 <= h < 360.0 for _x, _y, h in random) and len({h for *_p, h in random}) == len(random)
    with pytest.raises(ValueError):
        splines.spline_positions(POINTS, 80.0, heading_mode="random")


def test_jitter_is_seeded_and_bounded():
    plain = splines.spline_positions([(0.0, 0.0), (1000.0, 0.0)], 100.0)
    first = splines.spline_positions([(0.0, 0.0), (1000.0, 0.0)], 100.0, jitter_along=10.0,
                                     jitter_across=25.0, rng=seeded.rng_for(4, 2))
    again = splines.spline_positions([(0.0, 0.0), (1000.0, 0.0)], 100.0, jitter_along=10.0,
                                     jitter_across=25.0, rng=seeded.rng_for(4, 2))
    other = splines.spline_positions([(0.0, 0.0), (1000.0, 0.0)], 100.0, jitter_along=10.0,
                                     jitter_across=25.0, rng=seeded.rng_for(5, 2))
    assert first == again and first != other
    assert len(first) == len(plain)
    for (x0, y0, _h0), (x, y, _h) in zip(plain, first):
        assert abs(x - x0) <= 10.0 + 1e-6 and abs(y - y0) <= 25.0 + 1e-6
    assert any(abs(y) > 1.0 for _x, y, _h in first)
    # The same draws whatever the heading mode, so a mode change keeps the jitter.
    random = splines.spline_positions([(0.0, 0.0), (1000.0, 0.0)], 100.0, jitter_along=10.0,
                                      jitter_across=25.0, rng=seeded.rng_for(4, 2), heading_mode="random")
    assert [p[:2] for p in random] == [p[:2] for p in first]
    with pytest.raises(ValueError):
        splines.spline_positions(POINTS, 50.0, jitter_along=5.0)


def test_two_points_is_a_line_and_one_point_is_empty():
    line = splines.spline_positions([(0.0, 0.0), (300.0, 400.0)], 100.0)
    assert np.allclose([p[:2] for p in line], [(0.0, 0.0), (60.0, 80.0), (120.0, 160.0),
                                               (180.0, 240.0), (240.0, 320.0), (300.0, 400.0)])
    assert splines.spline_positions([(5.0, 5.0)], 50.0) == []
    assert splines.spline_positions([], 50.0) == []
    assert splines.catmull_rom([]).shape == (0, 2)
    assert splines.catmull_rom([(5.0, 6.0)]).tolist() == [[5.0, 6.0]]
    for bad in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError):
            splines.spline_positions(POINTS, bad)


def test_collinear_and_duplicate_points_do_not_raise():
    collinear = splines.spline_positions([(0.0, 0.0), (100.0, 0.0), (250.0, 0.0), (400.0, 0.0)], 50.0)
    assert np.allclose([p[:2] for p in collinear], [(50.0 * k, 0.0) for k in range(9)], atol=1e-6)
    duplicate = splines.spline_positions([(0.0, 0.0), (0.0, 0.0), (100.0, 0.0), (100.0, 0.0)], 50.0)
    assert np.allclose([p[:2] for p in duplicate], [(0.0, 0.0), (50.0, 0.0), (100.0, 0.0)], atol=1e-6)
    assert splines.spline_positions([(3.0, 3.0)] * 4, 50.0) == []
    assert splines.spline_length([(3.0, 3.0)] * 4) == 0.0
    assert splines.spline_length([(0.0, 0.0), (30.0, 40.0)]) == pytest.approx(50.0)
    back = splines.catmull_rom([(0.0, 0.0), (100.0, 0.0), (0.0, 0.0)])
    assert np.isfinite(back).all()


@pytest.mark.parametrize("mode", ["Off", "X"])
def test_planner_does_not_copy_occupancy_without_skip(mode: str) -> None:
    class UnreadOccupancy(Collection[tuple[int, int]]):
        def __contains__(self, cell: object) -> bool:
            raise AssertionError("Filtering is disabled; occupancy must not be read")

        def __iter__(self) -> Iterator[tuple[int, int]]:
            raise AssertionError("Filtering is disabled; occupancy must not be copied")

        def __len__(self) -> int:
            raise AssertionError("Filtering is disabled; occupancy must not be measured")

    extent_world: tuple[float, float, float, float] = (0., 0., 640., 640.)
    grid_vertices = 33
    choice: TemplateChoice = TemplateChoice("Prop_Rock", "index")
    plan: splines.SplinePlan = splines.plan_positions(
        [(100., 100., 0.), (200., 100., 0.)], [choice, choice],
        extent=extent_world, blocked=UnreadOccupancy(), skip=False,
        mode=mode, width=grid_vertices, height=grid_vertices)
    expected: tuple[tuple[float, float], ...] = ((100., 100.), (200., 100.))
    if mode == "X":
        expected += ((540., 100.), (440., 100.))
    assert plan.positions == expected
    assert plan.skipped == 0
