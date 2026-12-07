"""Capture pairs matched on their roads relax to the road tolerance where too few stand, and
without a trail web only when a trial plan stays balanced; synthetic flat maps, no game data."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_agent_routes_layer import ENDOR_PURPOSE, ENDOR_ROUTES

from tededit.agent.authoring import layout_planner as planner

# A flat open square with the bases on its middle row, mirror images of each other, so every pair matches exactly.
SIDE_CELLS = 241
BASES_WORLD = ((800.0, 2400.0), (4000.0, 2400.0))
LANE_COUNT = 2
CAPTURE_PAIRS = 2
SEED = 0
# A tolerance no pair meets: only the relaxed steps can stand pairs.
UNMEETABLE_TOLERANCE_RATIO = -1.0
# Road pairs one team-1 marker apiece, missing a team-0 marker's roads (1000, 1200) crosswise by these shares.
TEAM_0_ROADS_WORLD = (1000.0, 1200.0)
MISMATCHES_RATIO = (0.08, 0.02, 0.06)
# A trial plan's spread past the balance tolerance.
UNBALANCED_SPREAD_RATIO = 1.0


def make_open_square() -> planner.Terrain:
    heights: np.ndarray = np.zeros((SIDE_CELLS, SIDE_CELLS))
    return planner.Terrain(heights, heights.copy(), np.ones_like(heights, dtype=bool), 0.0)


def place_captures(*, has_web: bool) -> planner.FairMarkerPlan:
    request: planner.LayoutRequest = planner.LayoutRequest(BASES_WORLD, (), LANE_COUNT, 0, SEED)
    if has_web:
        request = replace(request, is_trail_mesh=True, route_profile=ENDOR_ROUTES,
                          purpose_profile=replace(ENDOR_PURPOSE, destination_counts={}, reach_shares={}))
    return planner.place_fair_markers(make_open_square(), request, CAPTURE_PAIRS, 0, np.random.default_rng(SEED))


def make_road_marker(position: tuple[float, float], roads_world: tuple[float, float]) -> planner.FairMarker:
    return planner.FairMarker("", position, planner.MARKER_OPEN_GROUND, roads_world, road_world=roads_world)


def make_road_pair_candidates() -> list[planner.FairMarker]:
    """One team-0 marker and a team-1 marker per mismatch: each team-1 marker's roads mirror the team-0 one's, the
    near road off by its mismatch."""
    near_world, far_world = TEAM_0_ROADS_WORLD
    candidates: list[planner.FairMarker] = [make_road_marker((0.0, 0.0), TEAM_0_ROADS_WORLD)]
    for index, mismatch_ratio in enumerate(MISMATCHES_RATIO, start=1):
        candidates.append(make_road_marker((float(index), 0.0), (far_world, near_world * (1.0 + mismatch_ratio))))
    return candidates


def test_road_predicted_pairs_relax_to_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    filled_strictly: planner.FairMarkerPlan = place_captures(has_web=True)
    with monkeypatch.context() as unrelaxed:
        unrelaxed.setattr(planner, "ROAD_PAIR_TOLERANCE_RATIO", UNMEETABLE_TOLERANCE_RATIO)
        unrelaxed.setattr(planner, "RELAXED_ROAD_PAIR_TOLERANCE_RATIOS", ())
        unrelaxed_markers: tuple[planner.FairMarker, ...] = place_captures(has_web=True).markers
        assert unrelaxed_markers == filled_strictly.markers, "a map filled strictly keeps its markers"
    monkeypatch.setattr(planner, "MARKER_PAIR_TOLERANCE_RATIO", UNMEETABLE_TOLERANCE_RATIO)
    monkeypatch.setattr(planner, "MARKER_PLACE_PAIR_TOLERANCE_RATIO", UNMEETABLE_TOLERANCE_RATIO)
    monkeypatch.setattr(planner, "RELAXED_ROAD_PAIR_TOLERANCE_RATIOS", (planner.ROAD_PAIR_TOLERANCE_RATIO,))
    relaxed: planner.FairMarkerPlan = place_captures(has_web=True)
    assert len(relaxed.markers) == CAPTURE_PAIRS * planner.MARKERS_PER_PAIR, relaxed.warnings
    assert any(marker.is_on_lane for marker in relaxed.markers)
    assert any(marker.road_world is not None for marker in relaxed.markers)
    assert relaxed.capture_road_spread_ratio <= planner.ROAD_PAIR_TOLERANCE_RATIO
    # Without a trail web the branches stray from the predicted roads, so an off-lane pair relaxes only when a trial
    # plan with it stays balanced.
    without_web: planner.FairMarkerPlan = place_captures(has_web=False)
    assert len(without_web.markers) == CAPTURE_PAIRS * planner.MARKERS_PER_PAIR, without_web.warnings
    captures: tuple[tuple[float, float], ...] = tuple(marker.position for marker in without_web.markers)
    plan: planner.LayoutPlan = planner.plan_layout(
        make_open_square(), planner.LayoutRequest(BASES_WORLD, captures, LANE_COUNT, 0, SEED))
    assert plan.checks.balance_spread_ratio <= planner.BALANCE_TOLERANCE_RATIO
    monkeypatch.setattr(planner, "plan_layout", lambda terrain, request: SimpleNamespace(
        checks=SimpleNamespace(balance_spread_ratio=UNBALANCED_SPREAD_RATIO)))
    unbalanced: planner.FairMarkerPlan = place_captures(has_web=False)
    assert [marker.is_on_lane for marker in unbalanced.markers] == [True, True], unbalanced.warnings
    assert "unbalanced in a trial plan" in " ".join(unbalanced.warnings)


def test_relaxed_pairs_taken_best_first() -> None:
    candidates: list[planner.FairMarker] = make_road_pair_candidates()
    rule: planner.MarkerPairRule = planner.CAPTURE_PAIR_RULES[0]
    strict: planner.MatchedPairs = planner._list_matched_pairs(candidates, rule, np.inf, np.random.default_rng(SEED))
    assert len(strict.pairs) == 1
    rng: np.random.Generator = np.random.default_rng(SEED)
    relaxed: planner.MatchedPairs = planner._list_matched_pairs(candidates, rule, np.inf, rng,
                                                                planner.ROAD_PAIR_TOLERANCE_RATIO)
    taken_mismatches_ratio: list[float] = [MISMATCHES_RATIO[int(second.position[0]) - 1]
                                           for _, second in relaxed.pairs]
    assert taken_mismatches_ratio == sorted(MISMATCHES_RATIO)
    assert rng.random() == np.random.default_rng(SEED).random(), "a relaxed step draws nothing from the seed"


def make_capture_plan(marker_count: int) -> planner.FairMarkerPlan:
    markers: tuple[planner.FairMarker, ...] = tuple(
        planner.FairMarker(planner.PLACE_CAPTURE, (float(index), 0.0), planner.MARKER_OPEN_GROUND, (1.0, 1.0))
        for index in range(marker_count))
    return planner.FairMarkerPlan(markers, 0.0)


ALL_PAIRS_MARKER_COUNT = CAPTURE_PAIRS * planner.MARKERS_PER_PAIR


@pytest.mark.parametrize(("refined_marker_count", "expected_marker_count"), [
    (ALL_PAIRS_MARKER_COUNT, ALL_PAIRS_MARKER_COUNT), (planner.MARKERS_PER_PAIR, planner.MARKERS_PER_PAIR)])
def test_short_placement_takes_the_finer_lattice_when_it_stands_more(
        monkeypatch: pytest.MonkeyPatch, refined_marker_count: int, expected_marker_count: int) -> None:
    """the ordinary lattice stood 1 of 2 capture pairs on every seed; the finer one stands both, and it
    replaces the ordinary result only when it stands more."""
    marker_counts: dict[float, int] = {planner.OPEN_GROUND_SPACING_WORLD: planner.MARKERS_PER_PAIR,
                                       planner.REFINED_OPEN_GROUND_SPACING_WORLD: refined_marker_count}
    monkeypatch.setattr(planner, "_place_fair_markers_at_spacing",
                        lambda terrain, request, captures, reinforcements, rng, spacing_world: make_capture_plan(
                            marker_counts[spacing_world]))
    request: planner.LayoutRequest = planner.LayoutRequest(BASES_WORLD, (), LANE_COUNT, 0, SEED)
    placement: planner.FairMarkerPlan = planner.place_fair_markers(make_open_square(), request, CAPTURE_PAIRS, 0,
                                                                   np.random.default_rng(SEED))
    assert len(placement.markers) == expected_marker_count
