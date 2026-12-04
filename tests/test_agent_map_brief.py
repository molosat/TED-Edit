"""Brief validation, campaign defaults and the session-free preview using synthetic census rows."""

from unittest.mock import Mock

import pytest

from tededit import headless
from tededit.agent import AgentContext, AgentToolError, ToolResult, census, map_brief
from tededit.agent.background import GameFolders
from tededit.agent.guidance import WORLD_UNITS_PER_PATCH
from tededit.agent.layer_profiles import ROLE_CAMPAIGN
from tededit.agent.server import call_tool
from tededit.agent.sessions import SessionTable
from test_agent_compare_census import make_row

DESERT_BRIEF: dict[str, object] = {
    "schema_version": 1,
    "map_type": "gc_land",
    "family": "arid",
    "features": [{"kind": "canyon", "where": "off_centre"}],
    "gameplay": {"reinforcement_points": 3},
    "seed": 7,
}
DESERT_MAPS = ("_LAND_PLANET_GEONOSIS_01.TED", "_LAND_PLANET_KESSEL_01.TED", "_LAND_PLANET_TATOOINE_01.TED")
TEMPERATE_MAP = "_LAND_PLANET_NABOO_01.TED"
TEMPERATE_PATH = f"DATA/ART/MAPS/{TEMPERATE_MAP}"
REFERENCE_SIDES_PATCHES = (4, 8, 12)
REINFORCEMENT_COUNTS = (2, 4, 6)
SMALL_SIDE_PATCHES = 6
MEDIUM_SIDE_PATCHES = 8
LARGE_SIDE_PATCHES = 10
OVERRIDE_SIDE_PATCHES = 9
OTHER_SEED = 9
RIM_SEED = 31
GAMEPLAY_SEED = 41
ROUTES_SEED = 43


def test_layer_order_puts_gameplay_after_paint_and_dressing_last_but_look() -> None:
    assert map_brief.LAYER_NAMES == (
        "frame", "relief", "rim", "water", "paint", "gameplay", "routes", "dressing", "look",
    )


def test_layer_seed_keys_accept_gameplay_and_routes(campaign_game: headless.Game) -> None:
    seeds: dict[str, int] = {"gameplay": GAMEPLAY_SEED, "routes": ROUTES_SEED}
    brief: map_brief.MapBrief = map_brief.parse_brief({**DESERT_BRIEF, "layer_seeds": seeds})
    resolved: map_brief.ResolvedBrief = map_brief.resolve_brief(campaign_game, brief)
    assert all(resolved.layer_seeds[layer] == seed for layer, seed in seeds.items())


@pytest.fixture
def campaign_game(monkeypatch: pytest.MonkeyPatch) -> headless.Game:
    game: headless.Game = Mock(spec=headless.Game)
    rows: list[census.CensusRow] = []
    for map_name, side_patches, count in zip(DESERT_MAPS, REFERENCE_SIDES_PATCHES, REINFORCEMENT_COUNTS, strict=True):
        points: list[census.LayoutPoint] = [
            {"family": "marker", "type": "reinforcement_point_empire", "position_ratio": [0.5, 0.5]}
            for _ in range(count)
        ]
        points.extend([
            {"family": "marker", "type": "attacker entry position", "position_ratio": [0.5, 0.5]},
            {"family": "marker", "type": "defending forces position", "position_ratio": [0.5, 0.5]},
        ])
        rows.append(make_row(map=map_name, planet=None, role=ROLE_CAMPAIGN, layout_points=points,
                             size_world_units=[side_patches * WORLD_UNITS_PER_PATCH] * 2))
    rows.append(make_row(map=TEMPERATE_PATH, planet=None, role=ROLE_CAMPAIGN, layout_points=[],
                         size_world_units=[OVERRIDE_SIDE_PATCHES * WORLD_UNITS_PER_PATCH] * 2))

    def read_rows(supplied_game: headless.Game, role: str) -> list[census.CensusRow]:
        assert supplied_game is game
        assert role == ROLE_CAMPAIGN
        return list(reversed(rows))

    monkeypatch.setattr(map_brief, "read_pool_rows", read_rows)
    return game


def test_desert_brief_round_trips() -> None:
    brief: map_brief.MapBrief = map_brief.parse_brief(DESERT_BRIEF)
    document: dict[str, object] = map_brief.brief_to_document(brief)
    assert brief.features == (map_brief.Feature("canyon", "off_centre"),)
    assert brief.gameplay == DESERT_BRIEF["gameplay"]
    assert map_brief.parse_brief(document) == brief
    assert tuple(document) == (
        "schema_version", "map_type", "planet", "family", "size", "features", "gameplay",
        "style_map", "seed", "layer_seeds", "name",
    )


def test_unsupported_feature_is_refused_with_the_vocabulary() -> None:
    with pytest.raises(AgentToolError, match=r"features\[0\]\.kind.*canyon.*river.*lake"):
        map_brief.parse_brief({**DESERT_BRIEF, "features": [{"kind": "plateau"}]})


def test_planet_or_family_is_required() -> None:
    with pytest.raises(AgentToolError, match="planet.*family"):
        map_brief.parse_brief({"map_type": "gc_land"})


def test_unknown_gameplay_key_lists_allowed_keys() -> None:
    with pytest.raises(AgentToolError, match=r"gameplay\.walls.*reinforcement_points.*building_slots.*garrisons"):
        map_brief.parse_brief({**DESERT_BRIEF, "gameplay": {"walls": 1}})


def test_resolution_is_stable_and_seed_dependent(campaign_game: headless.Game) -> None:
    brief: map_brief.MapBrief = map_brief.parse_brief(DESERT_BRIEF)
    resolved: map_brief.ResolvedBrief = map_brief.resolve_brief(campaign_game, brief)
    another: map_brief.MapBrief = map_brief.parse_brief({**DESERT_BRIEF, "seed": OTHER_SEED})
    assert resolved == map_brief.resolve_brief(campaign_game, brief)
    assert resolved.pool_maps == DESERT_MAPS
    assert resolved.style_map == DESERT_MAPS[1]
    assert resolved.planet_tag == "kessel"
    assert resolved.map_name == "Arid 7"
    assert resolved.side_patches == MEDIUM_SIDE_PATCHES
    assert resolved.gameplay["reinforcement_points"] == brief.gameplay["reinforcement_points"]
    assert resolved.layer_seeds["relief"] == map_brief.derive_seed(brief.seed, "relief", 0)
    assert map_brief.resolve_brief(campaign_game, another).style_map == DESERT_MAPS[0]


def test_named_style_map_wins(campaign_game: headless.Game) -> None:
    brief: map_brief.MapBrief = map_brief.parse_brief({
        **DESERT_BRIEF, "style_map": TEMPERATE_MAP.lower(), "size": OVERRIDE_SIDE_PATCHES,
        "layer_seeds": {"rim": RIM_SEED}, "name": "Custom map",
    })
    resolved: map_brief.ResolvedBrief = map_brief.resolve_brief(campaign_game, brief)
    assert resolved.style_map == TEMPERATE_PATH
    assert resolved.planet_tag == "naboo"
    assert resolved.pool_maps == DESERT_MAPS
    assert resolved.side_patches == OVERRIDE_SIDE_PATCHES
    assert resolved.layer_seeds["rim"] == RIM_SEED
    assert resolved.map_name == "Custom map"

    unknown: map_brief.MapBrief = map_brief.parse_brief({**DESERT_BRIEF, "style_map": "_LAND_PLANET_NABOO_99.TED"})
    with pytest.raises(AgentToolError, match=r"brief\.style_map") as error:
        map_brief.resolve_brief(campaign_game, unknown)
    assert all(name in str(error.value) for name in DESERT_MAPS)


def test_planet_without_campaign_map_uses_family_and_says_so(campaign_game: headless.Game) -> None:
    brief: map_brief.MapBrief = map_brief.parse_brief({"map_type": "gc_land", "planet": "Utapau", "size": "small"})
    resolved: map_brief.ResolvedBrief = map_brief.resolve_brief(campaign_game, brief)
    assert resolved.family == "arid"
    assert resolved.planet_tag == "Utapau"
    assert resolved.pool_maps == DESERT_MAPS
    assert resolved.side_patches == SMALL_SIDE_PATCHES
    assert resolved.gameplay["reinforcement_points"] == REINFORCEMENT_COUNTS[1]
    assert any("Utapau has no campaign map" in note and f"arid family pool of {len(DESERT_MAPS)} maps" in note
               for note in resolved.notes)


@pytest.mark.parametrize(("planet", "family", "pool_maps"), [
    ("Geonosis", "frozen", (DESERT_MAPS[0],)),
    ("Unknown", "frozen", (TEMPERATE_PATH, *DESERT_MAPS)),
])
def test_planet_pool_takes_priority_and_unmatched_briefs_use_all_maps(
    campaign_game: headless.Game, planet: str, family: str, pool_maps: tuple[str, ...],
) -> None:
    brief: map_brief.MapBrief = map_brief.parse_brief({"map_type": "gc_land", "planet": planet, "family": family})
    assert map_brief.resolve_brief(campaign_game, brief).pool_maps == pool_maps


def test_family_without_campaign_maps_uses_full_pool_and_says_so(campaign_game: headless.Game) -> None:
    brief: map_brief.MapBrief = map_brief.parse_brief({"map_type": "gc_land", "family": "frozen"})
    resolved: map_brief.ResolvedBrief = map_brief.resolve_brief(campaign_game, brief)
    assert resolved.pool_maps == (TEMPERATE_PATH, *DESERT_MAPS)
    assert resolved.notes == (f"The frozen family has no campaign maps, so the brief uses the full campaign pool "
                              f"of {len(resolved.pool_maps)} maps.",)


def test_derive_seed_values() -> None:
    assert map_brief.derive_seed(7, "relief", 0) == 1300744895
    assert map_brief.derive_seed(7, "relief", 1) == 981531177


def test_preview_brief_reports_resolved_values_without_a_session(campaign_game: headless.Game,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    table: SessionTable = SessionTable(lambda: GameFolders())
    context: AgentContext = Mock(spec=AgentContext, game=campaign_game)
    monkeypatch.setattr(table, "reference_context", lambda: context)
    document: dict[str, object] = {"map_type": "gc_land", "family": "arid", "size": "large",
                                   "features": [{"kind": "lake"}]}

    result: ToolResult = call_tool(table, "preview_brief", {"brief": document})

    assert table.sessions == {}
    resolved: map_brief.MapBrief = map_brief.parse_brief(result.data["brief"])
    assert resolved.size == LARGE_SIDE_PATCHES
    assert resolved.features == (map_brief.Feature("lake"),)
    assert "arid family pool" in result.summary
    assert "lake anywhere" in result.summary
    assert "reinforcement points" in result.summary
    counts: str = ", ".join(
        f"{resolved.gameplay[key]} {key.replace('_', ' ')}" for key in map_brief.GAMEPLAY_LAYOUT_PREFIXES
    )
    assert f"The build places one attacker entry and {counts}." in result.summary
    assert str(LARGE_SIDE_PATCHES) in result.summary
    assert all(f"{layer} {seed}" in result.summary for layer, seed in resolved.layer_seeds.items())
    assert map_brief.resolve_brief(campaign_game, resolved).pool_maps == DESERT_MAPS
