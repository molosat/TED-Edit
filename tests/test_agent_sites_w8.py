"""W8 base plates: capped lobed outlines, natural pad materials, outbuilding pads past the capped reach and the
census skip before any base structure exists. Synthetic maps only; the stock game supplies the catalogue."""
from __future__ import annotations

import random

import numpy as np
import pytest

from tededit.agent.authoring import district, sites
from tededit.document import MapDocument
from tededit.agent import AgentContext, AgentToolError, ToolResult, run_tool
from tededit.agent import census, tools_sites
from test_agent_sites import site_context as site_context, stock_game as stock_game
from test_agent_sites_city import TEST_CENTRE, TEST_SEED, contrast_context as contrast_context

CONCRETE_SLOT = 1
DIRT_SLOT = 2
COMMAND_CENTER_TYPE = "TEAM_00_COMMAND CENTER"
# Far enough out that the padded footprint passes PLATE_MAX_REACH_RATIO x DEFAULT_BASE_RADIUS_WORLD.
FAR_STRUCTURE_OFFSET_WORLD = 420.0
OUTLINE_SEED_COUNT = 60
MAX_RANDOM_STRUCTURES = 6
RANDOM_RADIUS_RANGE_WORLD = (300.0, 700.0)
RANDOM_STRUCTURE_SIZE_RANGE_WORLD = (40.0, 300.0)
# Keeps a random structure's padded corner under the cap: half its diagonal is at most 0.71 of its larger side.
STRUCTURE_HALF_DIAGONAL_RATIO = 0.71
# padded rectangles meeting at right angles.
SQUARE_PLATE: district.Polygon = ((556.0, 2319.0), (573.0, 1329.0), (850.0, 1340.0), (925.0, 2015.0), (1318.0, 2028.0),
                                  (1300.0, 2330.0))


def test_planned_plates_stay_lobed_while_square_unions_are_flagged() -> None:
    rng: random.Random = random.Random(TEST_SEED)
    for seed in range(OUTLINE_SEED_COUNT):
        radius_world: float = rng.uniform(*RANDOM_RADIUS_RANGE_WORLD)
        structures: list[district.Polygon] = []
        for _ in range(rng.randint(0, MAX_RANDOM_STRUCTURES)):
            width_world: float = rng.uniform(*RANDOM_STRUCTURE_SIZE_RANGE_WORLD)
            depth_world: float = rng.uniform(*RANDOM_STRUCTURE_SIZE_RANGE_WORLD)
            reach_world: float = (radius_world * sites.PLATE_MAX_REACH_RATIO - sites.PLATE_MARGIN_WORLD
                                  - max(width_world, depth_world) * STRUCTURE_HALF_DIAGONAL_RATIO)
            position: sites.Point = sites.point_at(TEST_CENTRE, rng.uniform(0.0, sites.FULL_TURN_DEGREES), max(0.0, rng.uniform(0.0, reach_world)))
            structures.append(district.rectangle(position, rng.choice((0.0, 90.0)),
                                                 (width_world, depth_world, -width_world / 2, -depth_world / 2)))
        outline: district.Polygon = sites.plan_base_plate_outline(TEST_CENTRE, tuple(structures), radius_world, seed)
        reach: np.ndarray = np.linalg.norm(np.subtract(outline, TEST_CENTRE), axis=1)
        assert reach.max() <= radius_world * sites.PLATE_MAX_REACH_RATIO * (1 + sites.PLATE_EDGE_WEAR_RATIO)
        assert sites.measure_outline_straight_share_ratio(outline) < sites.PLATE_SQUARE_MIN_STRAIGHT_SHARE_RATIO
    assert sites.measure_outline_straight_share_ratio(SQUARE_PLATE) >= sites.PLATE_SQUARE_MIN_STRAIGHT_SHARE_RATIO


def test_pavement_pad_is_refused_on_a_natural_planet(contrast_context: AgentContext) -> None:
    with pytest.raises(AgentToolError, match=r"pad slot 1 \(W_Concrete00\) is pavement; on a arid base"):
        run_tool(contrast_context, "build_base_site", {"team": 0, "pad_slot": CONCRETE_SLOT, "planet": "Tatooine",
                                                       "dressing_count": 0, "seed": TEST_SEED})


def test_natural_pad_reports_family_and_records_plate_facts(contrast_context: AgentContext) -> None:
    result: ToolResult = run_tool(contrast_context, "build_base_site", {
        "team": 0, "pad_slot": DIRT_SLOT, "planet": "Tatooine", "dressing_count": 0, "seed": TEST_SEED})
    assert result.data["pad_family"] == tools_sites.PAD_FAMILY_NATURAL
    assert result.data["plate_straight_edge_share"] < sites.PLATE_SQUARE_MIN_STRAIGHT_SHARE_RATIO
    facts: tuple[sites.BasePlateFacts, ...] = sites.measure_base_plate_facts(contrast_context.document, contrast_context.provider)
    assert [(fact.team_key, fact.pad_texture, fact.is_foreign_pavement, fact.is_square) for fact in facts] == [
        ("team:00", "W_Dirt00", False, False)]


def test_structures_beyond_the_default_reach_are_held_or_padded(contrast_context: AgentContext) -> None:
    """a structure past the default plate's capped reach is no longer refused. Within the reference's learned
    core radius (Tatooine 636) the plate grows to hold it when that fits, or it gets its own pad."""
    far: list[float] = [TEST_CENTRE[0] + FAR_STRUCTURE_OFFSET_WORLD, TEST_CENTRE[1]]
    placed: ToolResult = run_tool(contrast_context, "place_objects", {"type": COMMAND_CENTER_TYPE, "positions": [far]})
    result: ToolResult = run_tool(contrast_context, "build_base_site", {"team": 0, "pad_slot": DIRT_SLOT, "planet": "Tatooine",
                                                                        "dressing_count": 0, "seed": TEST_SEED})
    outline: district.Polygon = tuple(tuple(point) for point in result.data["clearing_outline"])
    is_padded: bool = [entry["id"] for entry in result.data["outbuildings"]] == placed.data["ids"]
    assert is_padded or district.contains_point(outline, tuple(far))
    assert result.data["radius_fitted"] > tools_sites.DEFAULT_BASE_RADIUS_WORLD or is_padded


def test_census_skips_base_plate_contrast_until_a_structure_exists(site_context: AgentContext) -> None:
    document: MapDocument = site_context.document
    pads: list[int] = [placed.objectid for placed in document.objects if "PAD" in site_context.provider.type_name(placed).upper()]
    run_tool(site_context, "edit_objects", {"changes": [{"id": objectid, "delete": True} for objectid in pads]})
    assert census.measure_base_plate_contrast(document, site_context.provider) is None
    assert sites.measure_base_plate_facts(document, site_context.provider) == ()
    hint: str = census._comparison_hint("base_plate_contrast", "below")
    assert "worn dirt or gravel clearing" in hint and "district pavement" in hint
