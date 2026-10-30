"""Ring and Polygon area fills (Phase 8 M9 verification criteria, Decision 6; X9): the
shapes, ``area_points`` and its caps. Qt-free."""

import numpy as np
import pytest

from tededit import scatter
from tededit.scatter import AreaTooLarge, PolygonShape, Ring

BOW_TIE = PolygonShape(((0.0, 0.0), (100.0, 100.0), (100.0, 0.0), (0.0, 100.0)))


def accept_all(points):
    return np.ones(len(np.asarray(points).reshape(-1, 2)), dtype=bool)


def no_objects():
    return np.empty((0, 2))


def test_ring_geometry():
    ring = Ring(0.0, 0.0, 60.0, 100.0)
    assert ring.contains([(80.0, 0.0), (50.0, 0.0), (101.0, 0.0)]).tolist() == [True, False, False]
    assert ring.contains(np.array([[0.0, -70.0], [0.0, 100.0], [0.0, 60.0]])).tolist() == [True, True, True]
    assert ring.bbox == (-100.0, -100.0, 100.0, 100.0)
    outer, inner = ring.outline()
    for loop, radius in ((outer, 100.0), (inner, 60.0)):
        assert len(loop) == 129 and loop[0] == loop[-1]
        assert np.allclose(np.hypot(*np.asarray(loop).T), radius)
    assert len(Ring(5.0, 5.0, 0.0, 20.0).outline(segments=16)[0]) == 17
    with pytest.raises(Exception):
        ring.outer = 5.0                                   # frozen


def test_polygon_even_odd():
    # The bow-tie's two lobes are inside; the crossing's empty triangles are not.
    inside = BOW_TIE.contains([(10.0, 50.0), (90.0, 50.0), (50.0, 90.0), (50.0, 10.0), (150.0, 50.0)])
    assert inside.tolist() == [True, True, False, False, False]
    assert BOW_TIE.bbox == (0.0, 0.0, 100.0, 100.0)
    (loop,) = BOW_TIE.outline()
    assert loop == ((0.0, 0.0), (100.0, 100.0), (100.0, 0.0), (0.0, 100.0), (0.0, 0.0))


def sample(seed, existing=None, shape=Ring(0.0, 0.0, 300.0, 500.0), density=2.0):
    return scatter.area_points(np.random.default_rng(seed), shape, density, 0.0,
                               no_objects() if existing is None else existing, accept_all)


def test_area_points_counts_and_seed():
    ring = Ring(0.0, 0.0, 300.0, 500.0)
    first = sample(3)
    assert first.existing == 0 and len(first.points) == first.target - first.existing > 50
    assert ring.contains(first.points).all()
    again = sample(3)
    assert np.array_equal(again.points, first.points) and np.array_equal(again.picks, first.picks)
    assert not np.array_equal(sample(4).points[:5], first.points[:5])
    # The filters judge the probe and the candidates: half the plane refused.
    half = scatter.area_points(np.random.default_rng(3), ring, 2.0, 0.0, no_objects(),
                               lambda p: np.asarray(p).reshape(-1, 2)[:, 0] > 0)
    assert len(half.points) == half.target < first.target and (half.points[:, 0] > 0).all()


def test_present_objects_count():
    inside = [(400.0 * np.cos(a), 400.0 * np.sin(a)) for a in np.linspace(0, 6, 5)]
    outside = [(0.0, 0.0), (600.0, 0.0), (0.0, -650.0)]
    base = sample(3)
    found = sample(3, np.array(inside + outside))
    assert found.existing == 5 and found.target == base.target
    assert len(found.points) == len(base.points) - 5
    # An index carried in (a SpacingIndex) counts the same.
    index = scatter.SpacingIndex(inside + outside, 0.0)
    assert len(sample(3, index).points) == len(base.points) - 5


def test_caps_refuse_before_drawing():
    """Review Focus 3: a shape too large to sample refuses before any
    candidate is drawn; the generator holds only the rounding and probe."""
    big = PolygonShape(((0.0, 0.0), (9000.0, 0.0), (9000.0, 9000.0), (0.0, 9000.0)))
    rng = np.random.default_rng(1)
    with pytest.raises(AreaTooLarge) as caught:
        scatter.area_points(rng, big, 50.0, 0.0, no_objects(), accept_all)
    assert str(caught.value) == ("The shape's box holds 405,000 candidates at this density; lower the density "
                                 "or draw a smaller shape")
    fresh = np.random.default_rng(1)
    fresh.random()
    assert rng.bit_generator.state == fresh.bit_generator.state
    assert scatter.MAX_FIELD_PROBE == 100_000 and scatter.MAX_FIELD_OBJECTS == 1000

    square = PolygonShape(((0.0, 0.0), (1000.0, 0.0), (1000.0, 1000.0), (0.0, 1000.0)))
    rng = np.random.default_rng(2)
    with pytest.raises(AreaTooLarge) as caught:
        scatter.area_points(rng, square, 50.0, 0.0, no_objects(), accept_all)
    assert str(caught.value) == ("This fill would place 5,000 objects (1,000 at most); lower the density or "
                                 "the shape")
    fresh = np.random.default_rng(2)
    total = int(np.floor(5000.0 + fresh.random()))
    fresh.random((total, 2))
    assert rng.bit_generator.state == fresh.bit_generator.state
    # The count counts what is needed: objects already there lower it below the cap.
    present = np.array([(x, y) for x in np.linspace(5, 995, 70) for y in np.linspace(5, 995, 60)])
    placed = scatter.area_points(np.random.default_rng(2), square, 50.0, 0.0, present, accept_all)
    assert placed.existing == 4200 and len(placed.points) == placed.target - 4200 <= 1000


def test_object_cap_counts_mirror_images():
    """Final review 1: under live mirror each accepted point places itself
    and its images, so the cap compares needed * per_point with
    MAX_FIELD_OBJECTS and reports the real object count, still before any
    candidate is drawn. The default (per_point 1) is unchanged."""
    square = PolygonShape(((0.0, 0.0), (500.0, 0.0), (500.0, 500.0), (0.0, 500.0)))
    fresh = np.random.default_rng(5)
    total = int(np.floor(750.0 + fresh.random()))
    probe = fresh.random((total, 2)) * 500.0
    eligible = int(np.count_nonzero(square.contains(probe)))
    assert 500 < eligible <= 1000
    rng = np.random.default_rng(5)
    with pytest.raises(AreaTooLarge) as caught:
        scatter.area_points(rng, square, 30.0, 0.0, no_objects(), accept_all, per_point=2)
    assert str(caught.value) == (f"This fill would place {2 * eligible:,} objects (1,000 at most); lower the "
                                 "density or the shape")
    assert rng.bit_generator.state == fresh.bit_generator.state          # no candidate drawn
    plain = scatter.area_points(np.random.default_rng(5), square, 30.0, 0.0, no_objects(), accept_all)
    assert plain.target == eligible and 0 < len(plain.points) <= eligible
