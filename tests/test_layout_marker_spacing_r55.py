"""reinforcement points keep the reference's own capture-to-reinforcement spacing (within the
shipped low and MARKER_SPACING_WORLD), and the shortfall warning names the rule that turned matched pairs away."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from tededit.agent.authoring import layout_planner
from tededit.agent.authoring.route_profile import (PLACE_CAPTURE, PLACE_CLEARING, PLACE_REINFORCEMENT, Destination,
                                   measure_capture_reinforcement_spacing_world)
from test_agent_base_exits_r46 import make_exit_request

TATOOINE_SPACING_WORLD = 387.0
UNDER_SHIPPED_LOW_WORLD = 200.0
ENDOR_SPACING_WORLD = 1151.0
# One capture with two reinforcement points 300 and 500 away, and a clearing nearer still that does not count.
CAPTURE_POSITION: tuple[float, float] = (1000.0, 1000.0)
REINFORCEMENT_POSITIONS: tuple[tuple[float, float], ...] = ((1300.0, 1000.0), (1000.0, 1500.0))
CLEARING_POSITION: tuple[float, float] = (1050.0, 1000.0)
NEAREST_REINFORCEMENT_WORLD = 300.0
CROWDED_PAIR_COUNT = 32


def make_destination(kind: str, position: tuple[float, float]) -> Destination:
    return Destination(kind, position, np.zeros((0, 2), dtype=int), 0.0)


def test_capture_reinforcement_spacing_is_the_nearest_pair() -> None:
    destinations: tuple[Destination, ...] = (
        make_destination(PLACE_CAPTURE, CAPTURE_POSITION), make_destination(PLACE_CLEARING, CLEARING_POSITION),
        *(make_destination(PLACE_REINFORCEMENT, position) for position in REINFORCEMENT_POSITIONS))
    assert measure_capture_reinforcement_spacing_world(destinations) == pytest.approx(NEAREST_REINFORCEMENT_WORLD)
    assert measure_capture_reinforcement_spacing_world(destinations[:2]) == 0.0


@pytest.mark.parametrize(("learned_world", "expected_world"), [
    (TATOOINE_SPACING_WORLD, TATOOINE_SPACING_WORLD),
    (UNDER_SHIPPED_LOW_WORLD, layout_planner.REINFORCEMENT_MIN_SPACING_WORLD),
    (ENDOR_SPACING_WORLD, layout_planner.MARKER_SPACING_WORLD),
    (None, layout_planner.MARKER_SPACING_WORLD)])
def test_reinforcement_spacing_follows_the_reference(learned_world: float | None, expected_world: float) -> None:
    request: layout_planner.LayoutRequest = replace(make_exit_request(0), reinforcement_spacing_world=learned_world)
    assert layout_planner.measure_marker_spacing_world(request, PLACE_REINFORCEMENT) == expected_world
    # Captures keep the general spacing, so a learned spacing never moves them.
    assert layout_planner.measure_marker_spacing_world(request, PLACE_CAPTURE) == layout_planner.MARKER_SPACING_WORLD



def test_shortfall_names_the_spacing_that_crowded_matched_pairs_out() -> None:
    crowded: layout_planner.PairRungTally = layout_planner.PairRungTally(
        1, layout_planner.REINFORCEMENT_PAIR_RULE, crowded_pair_count=CROWDED_PAIR_COUNT,
        spacing_world=TATOOINE_SPACING_WORLD)
    advice: str = layout_planner.describe_pair_shortfall([crowded], NEAREST_REINFORCEMENT_WORLD)
    assert f"{CROWDED_PAIR_COUNT} crowded by spacing {TATOOINE_SPACING_WORLD:.0f}" in advice
    assert "open ground" not in advice
    assert "crowded by spacing 387" in crowded.describe()
    empty: layout_planner.PairRungTally = layout_planner.PairRungTally(1, layout_planner.REINFORCEMENT_PAIR_RULE)
    assert "open ground" in layout_planner.describe_pair_shortfall([empty], NEAREST_REINFORCEMENT_WORLD)
