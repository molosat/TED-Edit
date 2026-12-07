"""Base ground learned from the planet reference: build_base_site paints the reference's ring mix in
patches, keeps its pavement as patches, gives both teams the same structures and grades the clearing without new edges
over the climb limit. Synthetic maps; the stock game supplies the catalogue and the Tatooine reference."""
from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from editing_helpers import make_editable_map

from tededit import headless, masking, shaping, slope_map, slope_rule
from tededit.agent.authoring import sites
from tededit.agent import AgentContext, AgentToolError, ToolResult, base_layout, run_tool, tools_sites
from tededit.document import MapDocument
from test_agent_sites import (BASE_0, BASE_1, MAP_SIDE_VERTICES, PLANET, _context, _hilly_heights,
                              site_context as site_context, stock_game as stock_game)  # noqa: F401

# Each ring's painted dominant share stays within this of the learned one.
DOMINANT_SHARE_TOLERANCE_RATIO = 0.10
# The learned rings inside every plate outline: lobes never pull the outline under 0.75 of the 350 default radius.
RINGS_INSIDE_PLATE = 2
MIN_PAINTED_TEXTURES_OVER_MIN_SHARE = 4
# The reference's textures go into slots from here; slot 0 stays the map's own ground.
FIRST_REFERENCE_SLOT = 1
PAVEMENT_NAME = "W_Concrete00.TGA"
MIN_PAVEMENT_PLATE_SHARE_RATIO = 0.02
SEED = 5
# A plane tilted this much: gentle everywhere, so any vertex past the climb limit afterwards is a levelling edge.
TILT_DEGREES = 9.0
MOSAIC_GRID_VERTICES = 61
MOSAIC_CENTRE_WORLD = 600.0
MOSAIC_RADIUS_WORLD = 450.0
MOSAIC_RINGS: tuple[sites.RingMix, ...] = (
    sites.RingMix(150.0, ((1, 0.5), (2, 0.3), (3, 0.2))),
    sites.RingMix(250.0, ((2, 0.4), (1, 0.35), (4, 0.25))),
    sites.RingMix(350.0, ((3, 0.35), (1, 0.25), (2, 0.2), (4, 0.2))),
)
# Shares are allotted exactly, up to rounding to whole vertices.
MOSAIC_SHARE_TOLERANCE_RATIO = 0.01


def _reference_texture_names(context: AgentContext) -> list[str]:
    profile: base_layout.BaseGroundProfile | None = base_layout.read_reference_base_ground(context, PLANET)
    assert profile is not None
    return sorted({name for ring in profile.rings for name in ring.texture_shares})


def _make_reference_context(tmp_path: Path, stock_game: headless.Game, names: list[str],  # noqa: F811
                            heights: np.ndarray) -> AgentContext:
    probe: MapDocument = make_editable_map(tmp_path, np.zeros_like(heights))
    slot_names: list[str] = list(probe.layer_names)
    slot_names[FIRST_REFERENCE_SLOT:FIRST_REFERENCE_SLOT + len(names)] = names
    context: AgentContext = _context(make_editable_map(tmp_path, heights, names=slot_names), stock_game)
    for player, position in enumerate((BASE_0, BASE_1)):
        run_tool(context, "place_marker", {"kind": "start", "position": position, "player": player})
    return context


@pytest.fixture
def tatooine_context(tmp_path: Path, stock_game: headless.Game, site_context: AgentContext) -> AgentContext:  # noqa: F811
    """The hilly site map with the Tatooine reference's base textures loaded."""
    probe: MapDocument = make_editable_map(tmp_path, np.zeros((MAP_SIDE_VERTICES, MAP_SIDE_VERTICES), dtype=np.int16))
    return _make_reference_context(tmp_path, stock_game, _reference_texture_names(site_context),
                                   _hilly_heights(probe.height_scale))


def _slot_of(context: AgentContext, name: str) -> int:
    return [slot.casefold() for slot in context.document.layer_names].index(name.casefold())


def test_base_ground_follows_reference_ring_mix() -> None:
    shape: tuple[int, int] = (MOSAIC_GRID_VERTICES, MOSAIC_GRID_VERTICES)
    rows_world: np.ndarray
    columns_world: np.ndarray
    rows_world, columns_world = np.indices(shape, dtype=np.float64) * shaping.CELL
    distances_world: np.ndarray = np.hypot(columns_world - MOSAIC_CENTRE_WORLD, rows_world - MOSAIC_CENTRE_WORLD)
    area: np.ndarray = distances_world <= MOSAIC_RADIUS_WORLD
    slots: np.ndarray = sites.plan_base_ground_mosaic(area, (MOSAIC_CENTRE_WORLD, MOSAIC_CENTRE_WORLD), MOSAIC_RINGS, SEED)
    assert np.all(slots[~area] == -1) and np.all(slots[area] >= 0)
    # The last ring's mix runs on to the plate edge.
    outer_edges_world: list[float] = [ring.outer_world for ring in MOSAIC_RINGS[:-1]] + [math.inf]
    inner_world: float = 0.0
    for ring, outer_world in zip(MOSAIC_RINGS, outer_edges_world):
        in_ring: np.ndarray = area & (distances_world >= inner_world) & (distances_world < outer_world)
        for slot, share_ratio in ring.slot_shares:
            assert abs(float(np.mean(slots[in_ring] == slot)) - share_ratio) <= MOSAIC_SHARE_TOLERANCE_RATIO
        inner_world = outer_world


def test_base_plate_paints_the_reference_ring_mix_without_a_pad_slot(tatooine_context: AgentContext) -> None:
    result: ToolResult = run_tool(tatooine_context, "build_base_site", {
        "team": 0, "planet": PLANET, "dressing_count": 0, "seed": SEED})
    ground: dict[str, object] = result.data["base_ground"]
    assert ground["painted"] and result.data["pad_slot_reason"].startswith("Learned")
    for ring in ground["rings"][:RINGS_INSIDE_PLATE]:
        assert abs(ring["painted_dominant_share"] - ring["learned_dominant_share"]) <= DOMINANT_SHARE_TOLERANCE_RATIO
        assert ring["painted_textures_over_min_share"] >= MIN_PAINTED_TEXTURES_OVER_MIN_SHARE


def test_reference_pavement_is_painted_as_patches(tatooine_context: AgentContext) -> None:
    pavement_slot: int = _slot_of(tatooine_context, PAVEMENT_NAME)
    with pytest.raises(AgentToolError, match="is pavement"):
        run_tool(tatooine_context, "build_base_site", {
            "team": 0, "pad_slot": pavement_slot, "planet": PLANET, "dressing_count": 0, "seed": SEED})
    result: ToolResult = run_tool(tatooine_context, "build_base_site", {
        "team": 0, "planet": PLANET, "dressing_count": 0, "seed": SEED})
    assert result.data["pad_slot_used"] != pavement_slot
    outline: tuple[tuple[float, float], ...] = tuple(tuple(point) for point in result.data["clearing_outline"])
    plate: np.ndarray = masking.polygon_plane(outline, tatooine_context.document.layers.shape)
    assert float(np.mean(tatooine_context.document.layers[plate] == pavement_slot)) >= MIN_PAVEMENT_PLATE_SHARE_RATIO


def _structure_types(context: AgentContext, team: int) -> list[str]:
    return sorted(structure.type_suffix for structure in base_layout.read_team_structures(
        context.document, context.provider, team))


def test_both_teams_get_the_same_structures(tatooine_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    arguments: dict[str, object] = {"planet": PLANET, "dressing_count": 0, "seed": SEED, "structures": True}
    first: ToolResult = run_tool(tatooine_context, "build_base_site", {"team": 0, **arguments})
    held: list[str] = _structure_types(tatooine_context, 0)
    assert held and not first.data["structures_unplaced"]
    # Team 1's ground holds no site for the largest structure team 0 placed: the second search fails too, so both drop it.
    lost: str = max(held, key=lambda suffix: math.hypot(*sites.BASE_STRUCTURE_SIZES_WORLD[suffix]))
    real_try_site: Callable[..., object] = base_layout._try_site
    real_try_core_site: Callable[..., object] = base_layout._try_core_site

    # Both siting searches take the base position as their fifth argument.
    def refuse_lost_at_base_1(suffix: str, *args: object, is_core_type: bool = False) -> object:
        if suffix == lost and args[3] == tuple(BASE_1):
            return None
        return real_try_site(suffix, *args, is_core_type=is_core_type)

    def refuse_lost_core_at_base_1(suffix: str, *args: object) -> object:
        return None if suffix == lost and args[3] == tuple(BASE_1) else real_try_core_site(suffix, *args)

    monkeypatch.setattr(base_layout, "_try_site", refuse_lost_at_base_1)
    monkeypatch.setattr(base_layout, "_try_core_site", refuse_lost_core_at_base_1)
    second: ToolResult = run_tool(tatooine_context, "build_base_site", {"team": 1, **arguments})
    assert second.data["structures_unplaced"] == [lost]
    assert [entry["type"] for entry in second.data["structures_removed_from_other_teams"]] == [lost]
    set_warnings: list[str] = [warning for warning in second.data["warnings"]
                               if "Both teams get the same structures" in warning]
    assert len(set_warnings) == 1
    # The largest base structure is the Heavy Vehicle Factory: losing a factory tells the agent to find new ground.
    assert "Bases never move after relief" in set_warnings[0]
    assert _structure_types(tatooine_context, 0) == _structure_types(tatooine_context, 1)
    assert lost not in _structure_types(tatooine_context, 0)


def test_levelling_leaves_no_edge_over_the_climb_limit(tmp_path: Path, stock_game: headless.Game,  # noqa: F811
                                                       site_context: AgentContext) -> None:  # noqa: F811
    probe: MapDocument = make_editable_map(tmp_path, np.zeros((MAP_SIDE_VERTICES, MAP_SIDE_VERTICES), dtype=np.int16))
    columns_world: np.ndarray = np.indices((MAP_SIDE_VERTICES, MAP_SIDE_VERTICES))[1] * shaping.CELL
    tilted: np.ndarray = np.round(columns_world * math.tan(math.radians(TILT_DEGREES)) / probe.height_scale)
    context: AgentContext = _make_reference_context(tmp_path, stock_game, _reference_texture_names(site_context),
                                                    tilted.astype(np.int16))
    before_degrees: np.ndarray = slope_rule.slope_plane(context.document.heights)
    result: ToolResult = run_tool(context, "build_base_site", {
        "team": 0, "planet": PLANET, "dressing_count": 0, "seed": SEED})
    assert result.data["relief_after_world"] < result.data["relief_before_world"]
    after_degrees: np.ndarray = slope_rule.slope_plane(context.document.heights)
    is_new_edge: np.ndarray = (after_degrees > slope_map.threshold_degrees()) & (after_degrees > before_degrees + tools_sites.CLIMB_LIMIT_TOLERANCE_DEGREES)
    assert not is_new_edge.any()
    assert not any("plateau" in warning for warning in result.data["warnings"])
