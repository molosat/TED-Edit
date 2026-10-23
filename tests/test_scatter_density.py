"""Density scatter sampling, filters, erase and reapply (W5, Phase 7 verification criteria)."""

import math
from collections import namedtuple

import numpy as np
import pytest

from tededit import scatter, seeded, slope_rule
from tededit.scatter import Filters, Ground, SpacingIndex
from editing_helpers import flat_map  # noqa: F401

Obj = namedtuple("Obj", "objectid type_crc position rotation")
A, B, C = (scatter.name_crc(n) for n in ("PROP_A", "PROP_B", "PROP_C"))


def accept_all(points):
    return np.ones(len(np.asarray(points).reshape(-1, 2)), dtype=bool)


def flat_ground(size=33, *, heights=None, passability=None, occupied=None):
    heights = np.zeros((size, size), dtype=np.int16) if heights is None else heights
    passability = np.ones((size, size), dtype=np.uint16) if passability is None else passability
    return Ground.from_arrays(heights, 25 / 512, passability, occupied=occupied)


def test_name_crc_is_the_engine_crc():
    from tededit import kernel
    crc = kernel.import_kernel_module("crc").eaw_crc32
    assert scatter.name_crc("Prop_A") == crc("PROP_A") == A


def test_density_count_matches_target():
    """density * pi r^2 / 10,000 objects in the disc, rounded by one seeded
    draw (so the mean is the target), less the palette objects already there."""
    target = 2.0 * math.pi * 100.0 ** 2 / 10_000          # 6.28
    counts = []
    for gesture in range(300):
        sample = scatter.density_points(seeded.rng_for(1, gesture), (300.0, 300.0), 100.0, 2.0, 0.0,
                                        np.empty((0, 2)), accept_all)
        assert len(sample.points) in (6, 7)
        assert np.all(np.hypot(*(sample.points - 300.0).T) <= 100.0 + 1e-9)
        counts.append(len(sample.points))
    assert np.mean(counts) == pytest.approx(target, abs=0.1)
    # Existing palette objects inside the disc count; those outside do not.
    existing = np.array([(300.0, 300.0), (330.0, 310.0), (900.0, 900.0)])
    for gesture in range(20):
        fresh = scatter.density_points(seeded.rng_for(1, gesture), (300.0, 300.0), 100.0, 2.0, 0.0,
                                       np.empty((0, 2)), accept_all)
        topped = scatter.density_points(seeded.rng_for(1, gesture), (300.0, 300.0), 100.0, 2.0, 0.0,
                                        existing, accept_all)
        assert len(topped.points) == len(fresh.points) - 2 and topped.existing == 2


def test_target_follows_the_eligible_part_of_the_disc():
    """A disc half off the map (or half on water) gets the density on its
    eligible half, not the whole disc's count crowded into it."""
    def right_half(points):
        return np.asarray(points)[:, 0] >= 1000.0
    counts = [len(scatter.density_points(seeded.rng_for(3, g), (1000.0, 1000.0), 200.0, 2.0, 0.0,
                                         np.empty((0, 2)), right_half).points) for g in range(200)]
    full = 2.0 * math.pi * 200.0 ** 2 / 10_000           # 25.1
    assert np.mean(counts) == pytest.approx(full / 2, rel=0.15)


def test_repeated_pass_does_not_pile_up():
    existing = np.empty((0, 2))
    target = 2.0 * math.pi * 100.0 ** 2 / 10_000
    index = SpacingIndex(existing, 0.0)
    for gesture in range(12):
        scatter.density_points(seeded.rng_for(5, gesture), (300.0, 300.0), 100.0, 2.0, 0.0, index, accept_all)
    assert 6 <= len(index) <= math.ceil(target)
    # A pass over a filled disc adds nothing.
    again = scatter.density_points(seeded.rng_for(5, 99), (300.0, 300.0), 100.0, 2.0, 0.0,
                                   np.array(index.points()), accept_all)
    assert len(again.points) <= math.ceil(target) - len(index)


def test_spacing_respected_including_existing():
    existing = np.array([(300.0, 300.0), (340.0, 300.0), (300.0, 260.0)])
    sample = scatter.density_points(seeded.rng_for(1, 1), (300.0, 300.0), 150.0, 20.0, 30.0,
                                    existing, accept_all)
    assert len(sample.points) > 20
    every = np.vstack((existing, sample.points))
    gaps = np.hypot(*(every[:, None, :] - every[None, :, :]).transpose(2, 0, 1))
    np.fill_diagonal(gaps, np.inf)
    assert gaps.min() >= 30.0
    # Spacing too tight for the target: the 64-attempt budget ends the stamp.
    crowded = scatter.density_points(seeded.rng_for(1, 2), (300.0, 300.0), 40.0, 50.0, 60.0,
                                     np.empty((0, 2)), accept_all)
    assert 1 <= len(crowded.points) < crowded.target


def test_nothing_accepted_ends_within_the_budget():
    calls = []

    def nowhere(points):
        calls.append(len(points))
        return np.zeros(len(points), dtype=bool)
    sample = scatter.density_points(seeded.rng_for(1, 1), (0.0, 0.0), 100.0, 2.0, 0.0, np.empty((0, 2)), nowhere)
    assert len(sample.points) == 0 and sample.target == 0 and calls      # the probe found nothing eligible


def test_claim_rejects_and_places_extra_positions():
    """``claim`` judges each spaced candidate (occupancy) and returns what it
    places (a candidate and its images), which then space later candidates."""
    seen = []

    def claim(x, y, pick):
        seen.append((x, y))
        if len(seen) % 2:
            return None                                   # every other candidate refused
        return [(x, y), (2000.0 - x, y)]                  # and its mirror image
    index = SpacingIndex(np.empty((0, 2)), 10.0)
    sample = scatter.density_points(seeded.rng_for(1, 1), (300.0, 300.0), 100.0, 5.0, 10.0, index, accept_all,
                                    claim=claim)
    assert len(sample.points) == len(sample.picks) > 0
    assert len(index) == 2 * len(sample.points)
    assert all(0.0 <= u < 1.0 for u in sample.picks.ravel())


def test_a_refused_type_draw_does_not_stall_the_stamp():
    """Each candidate carries its own type and heading draw: a claim that
    refuses some draws (a Team_NN type already placed) leaves the rest of the
    stamp to fill (review fix 1)."""
    def claim(x, y, pick):
        return None if pick[0] < 0.5 else [(x, y)]
    for gesture in range(10):
        sample = scatter.density_points(seeded.rng_for(1, gesture), (300.0, 300.0), 100.0, 5.0, 0.0,
                                        np.empty((0, 2)), accept_all, claim=claim)
        assert len(sample.points) == sample.target > 0
        assert (sample.picks[:, 0] >= 0.5).all()


def test_palette_objects_in_an_image_disc_count():
    """Under live mirror the stamp's image discs are passed as ``discs``:
    the objects already there count as in the disc itself (the larger count
    of the discs), so repeated mirrored passes do not pile up."""
    image = np.array([(1700.0, 300.0), (1730.0, 310.0)])     # the X image of the disc at (300, 300)
    for gesture in range(10):
        fresh = scatter.density_points(seeded.rng_for(1, gesture), (300.0, 300.0), 100.0, 2.0, 0.0,
                                       np.empty((0, 2)), accept_all)
        topped = scatter.density_points(seeded.rng_for(1, gesture), (300.0, 300.0), 100.0, 2.0, 0.0,
                                        image, accept_all, discs=[(1700.0, 300.0)])
        assert topped.existing == 2 and len(topped.points) == max(len(fresh.points) - 2, 0)


def test_same_seed_same_points():
    """P7-K3: one seed and gesture give the same points in every run."""
    def run(seed, gesture):
        return scatter.density_points(seeded.rng_for(seed, gesture), (250.0, 410.0), 120.0, 3.0, 15.0,
                                      np.array([(250.0, 400.0)]), accept_all)
    first, second = run(7, 3), run(7, 3)
    assert np.array_equal(first.points, second.points) and np.array_equal(first.picks, second.picks)
    assert not np.array_equal(first.points, run(8, 3).points)
    assert not np.array_equal(first.points, run(7, 4).points)


def test_filters_slope_height_codes_occupied():
    heights = np.zeros((33, 33), dtype=np.int16)
    heights[:, 20:] = np.arange(13, dtype=np.int16) * 400          # a slope on the right
    heights[5:8, 5:8] = 2048                                      # a 100-unit block on the left
    passability = np.ones((33, 33), dtype=np.uint16)
    passability[20:, :10] = 0x20                                  # water bottom left
    occupied = np.zeros((33, 33), dtype=bool)
    occupied[2, 2] = True
    ground = flat_ground(heights=heights, passability=passability, occupied=occupied)
    slope = slope_rule.slope_degrees(heights, 500.0, 300.0)
    assert slope > 20
    points = np.array([(500.0, 300.0), (120.0, 120.0), (60.0, 500.0), (40.0, 40.0), (200.0, 200.0),
                       (-5.0, 100.0), (100.0, 641.0)])
    off = Filters(max_slope=0.0, height_min=None, height_max=None, codes=frozenset({1, 0x20}),
                  skip_occupied=False)
    assert scatter.accept_mask(points, ground, off).tolist() == [True] * 5 + [False, False]
    steep = Filters(max_slope=slope - 1, height_min=None, height_max=None, codes=frozenset({1, 0x20}),
                    skip_occupied=False)
    assert scatter.accept_mask(points, ground, steep).tolist() == [False, True, True, True, True, False, False]
    high = Filters(max_slope=0.0, height_min=50.0, height_max=None, codes=frozenset({1, 0x20}), skip_occupied=False)
    assert scatter.accept_mask(points, ground, high).tolist()[:5] == [True, True, False, False, False]
    low = Filters(max_slope=0.0, height_min=None, height_max=50.0, codes=frozenset({1, 0x20}), skip_occupied=False)
    assert scatter.accept_mask(points, ground, low).tolist()[:5] == [False, False, True, True, True]
    clear = Filters(max_slope=0.0, height_min=None, height_max=None, codes=frozenset({1}), skip_occupied=False)
    assert scatter.accept_mask(points, ground, clear).tolist()[:5] == [True, True, False, True, True]
    free = Filters(max_slope=0.0, height_min=None, height_max=None, codes=frozenset({1, 0x20}), skip_occupied=True)
    assert scatter.accept_mask(points, ground, free).tolist()[:5] == [True, True, True, False, True]
    # The slope plane is the readout's slope at every vertex.
    for x, y in ((500.0, 300.0), (120.0, 120.0), (100.0, 160.0)):
        assert ground.slope[round(y / 20), round(x / 20)] == pytest.approx(
            slope_rule.slope_degrees(heights, x, y), abs=1e-4)


def test_space_ground_ignores_terrain_filters():
    ground = Ground(extent=(-500.0, -400.0, 500.0, 400.0))
    every = Filters(max_slope=5.0, height_min=10.0, height_max=20.0, codes=frozenset({1}), skip_occupied=True)
    assert scatter.accept_mask([(0.0, 0.0), (499.0, -399.0), (501.0, 0.0)], ground, every).tolist() == [
        True, True, False]


def test_ground_of_a_document_reads_its_planes(flat_map):
    flat_map.passability[3, 4] = 0x20
    ground = Ground.of(flat_map, blocked={(1, 2), (40, 40)})
    assert ground.extent == (0.0, 0.0, 640.0, 640.0)
    assert ground.passability[3, 4] == 0x20 and ground.passability is not flat_map.passability
    assert ground.occupied[2, 1] and ground.occupied.sum() == 1
    assert ground.world.dtype == np.float32


def objects():
    return [Obj(11, A, (100.0, 100.0, 0.0), (0, 0, 0)), Obj(12, B, (110.0, 100.0, 0.0), (0, 0, 0)),
            Obj(13, C, (105.0, 105.0, 0.0), (0, 0, 0)), Obj(14, A, (300.0, 100.0, 0.0), (0, 0, 0)),
            Obj(15, A, (150.0, 100.0, 0.0), (0, 0, 0))]


def test_erase_only_palette_members_in_disc():
    assert scatter.erase_ids(objects(), ("prop_a", "PROP_B"), (100.0, 100.0), 50.0) == [11, 12, 15]
    assert scatter.erase_ids(objects(), ("PROP_A",), (100.0, 100.0), 49.0) == [11]
    assert scatter.erase_ids(objects(), (), (100.0, 100.0), 500.0) == []


def test_reapply_removes_violators_keeps_older():
    heights = np.zeros((33, 33), dtype=np.int16)
    passability = np.ones((33, 33), dtype=np.uint16)
    passability[5, 15] = 0x20                       # (300, 100) is now water
    ground = flat_ground(heights=heights, passability=passability)
    filters = Filters(max_slope=0.0, height_min=None, height_max=None, codes=frozenset({1}), skip_occupied=True)
    roster = objects() + [Obj(16, A, (95.0, 100.0, 0.0), (0, 0, 0))]
    # 16 is 5 units from 11 (older, kept); 12 is 10 from 11; 14 is on water.
    assert scatter.reapply_ids(roster, ("PROP_A", "PROP_B"), ground, filters, 12.0) == [12, 14, 16]
    # Only the selection can be removed; an unselected violator stays and still spaces the others.
    assert scatter.reapply_ids(roster, ("PROP_A", "PROP_B"), ground, filters, 12.0, among=(16, 14)) == [14, 16]
    assert scatter.reapply_ids(roster, ("PROP_A", "PROP_B"), ground, filters, 12.0, among=(11,)) == []
    # Non-members are never removed, and never count for spacing.
    assert 13 not in scatter.reapply_ids(roster, ("PROP_A",), ground, filters, 100.0)
    # An older member's footprint occupies a newer member's cell.
    footprints = {A: (30.0, 30.0, -15.0, -15.0)}
    near = [Obj(21, A, (200.0, 200.0, 0.0), (0, 0, 0)), Obj(22, A, (205.0, 200.0, 0.0), (0, 0, 0))]
    assert scatter.reapply_ids(near, ("PROP_A",), ground, filters, 0.0, footprint=footprints.get) == [22]
    loose = Filters(max_slope=0.0, height_min=None, height_max=None, codes=frozenset({1}), skip_occupied=False)
    assert scatter.reapply_ids(near, ("PROP_A",), ground, loose, 0.0, footprint=footprints.get) == []
    assert not ground.occupied.any()                 # the ground passed in is not changed
