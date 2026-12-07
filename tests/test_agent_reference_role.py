"""Exercise role-based reference selection with synthetic pools instead of a stock census."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, replace
from typing import cast
from unittest.mock import Mock

import pytest
from gameplay_helpers import SPACE_TYPES_XML, catalogue, provider_for

from tededit import headless, shaping
from tededit.agent.authoring import water_profile
from tededit.agent import (AgentContext, census, layer_profiles, reference, tools_frame, tools_objects,
                           tools_paint_reference, tools_reference, tools_relief, tools_review, tools_terrain,
                           tools_woodland)
from tededit.document import MapDocument
from tededit.templates import TemplateChoice, TemplateProvider
from test_agent_compare_census import TEST_SIDE_WORLD_UNITS, make_row

ATTACKER_ENTRY = "Attacker Entry Position"
PLANET = "Endor"
CAMPAIGN_MAP = "DATA/ART/MAPS/_LAND_PLANET_ENDOR_01.TED"
LARGER_CAMPAIGN_MAP = "DATA/ART/MAPS/_LAND_PLANET_ENDOR_02.TED"
SKIRMISH_MAP = "DATA/ART/MAPS/_MP_LAND_ENDOR.TED"
NAMED_MAP = "DATA/ART/MAPS/_LAND_PLANET_DANTOOINE_01.TED"
CAMPAIGN_WATER_SHARE = 0.30
SKIRMISH_WATER_SHARE = 0.02
MAP_PATCHES = "1x1"
LARGER_SIDE_WORLD = 2 * TEST_SIDE_WORLD_UNITS


def make_context(*, is_campaign: bool) -> AgentContext:
    document: MapDocument = MapDocument.new("land", patches=MAP_PATCHES)
    document.set_field("map.planet_name", None, PLANET)
    provider: TemplateProvider = provider_for(document)
    if is_campaign:
        provider.xml = catalogue(SPACE_TYPES_XML)
        document.place_objects(provider, TemplateChoice(ATTACKER_ENTRY, "xml"), [(shaping.CELL, shaping.CELL)])
    game: headless.Game = Mock(spec=headless.Game)
    game.data = Mock(mods=[])
    return AgentContext(document, game, provider)


def make_pool_row(map_path: str, role: str, planet: str | None, water_share: float) -> census.CensusRow:
    water: water_profile.WaterProfile = replace(water_profile.DRY_WATER_PROFILE, pond_bed_share=water_share)
    layers: layer_profiles.LayerProfiles = layer_profiles.LayerProfiles(layer_profiles.RELIEF_CLASS_HEAP, water=water)
    return make_row(map=map_path, role=role, planet=planet,
                    terrain={census.WATER_BED_METRIC: water_share, "slope_bands": [], "height_bands": []},
                    gameplay_layout={"capture_point_count": 0, "objects": []}, layers=asdict(layers))


@pytest.fixture(autouse=True)
def reference_pools(monkeypatch: pytest.MonkeyPatch) -> None:
    campaign: census.CensusRow = make_pool_row(CAMPAIGN_MAP, "other", None, CAMPAIGN_WATER_SHARE)
    skirmish: census.CensusRow = make_pool_row(SKIRMISH_MAP, layer_profiles.ROLE_SKIRMISH, PLANET, SKIRMISH_WATER_SHARE)
    monkeypatch.setattr(layer_profiles, "read_campaign_pool_rows", Mock(return_value=[campaign]))
    monkeypatch.setattr(layer_profiles, "read_shipped_land_rows", Mock(return_value=[skirmish]))
    monkeypatch.setattr(census, "build_census", Mock(return_value=census.CensusBuild([skirmish, campaign])))


def test_campaign_document_reads_campaign_targets() -> None:
    targets: layer_profiles.LayerTargets
    targets, _ = layer_profiles.read_layer_targets(make_context(is_campaign=True))
    assert targets.maps == (CAMPAIGN_MAP,)
    assert targets.reference is not None and targets.reference.water is not None
    assert targets.reference.water.pond_bed_share == pytest.approx(CAMPAIGN_WATER_SHARE)


def test_skirmish_document_is_unchanged() -> None:
    targets: layer_profiles.LayerTargets
    source: str
    targets, source = layer_profiles.read_layer_targets(make_context(is_campaign=False))
    assert targets.maps == (SKIRMISH_MAP,)
    assert source == f"{layer_profiles.SOURCE_PLANET_REFERENCE} {SKIRMISH_MAP}"
    assert targets.reference is not None and targets.reference.water is not None
    assert targets.reference.water.pond_bed_share == pytest.approx(SKIRMISH_WATER_SHARE)


def test_planet_reference_uses_campaign_filename_and_nearest_size(monkeypatch: pytest.MonkeyPatch) -> None:
    context: AgentContext = make_context(is_campaign=True)
    smaller: census.CensusRow = make_pool_row(CAMPAIGN_MAP, "other", None, CAMPAIGN_WATER_SHARE)
    larger: census.CensusRow = make_pool_row(LARGER_CAMPAIGN_MAP, "other", "Wrong planet", CAMPAIGN_WATER_SHARE)
    larger["size_world_units"] = [LARGER_SIDE_WORLD, LARGER_SIDE_WORLD]
    monkeypatch.setattr(layer_profiles, "read_campaign_pool_rows", Mock(return_value=[smaller, larger]))
    monkeypatch.setattr(reference, "stock_context", Mock(return_value=context.game))
    parse_map: Mock = Mock(return_value=context.document)
    monkeypatch.setattr(MapDocument, "from_bytes", parse_map)

    assert context.game is not None
    assert tools_terrain.open_planet_reference(
        context.game, PLANET, layer_profiles.ROLE_CAMPAIGN, side_world=LARGER_SIDE_WORLD
    ) == (LARGER_CAMPAIGN_MAP, context.document)
    context.game.data.read.assert_called_once_with(LARGER_CAMPAIGN_MAP)
    parse_map.assert_called_once()


def test_census_comparison_peers_follow_the_role(monkeypatch: pytest.MonkeyPatch) -> None:
    context: AgentContext = make_context(is_campaign=True)
    current: census.CensusRow = make_pool_row("open.ted", "other", PLANET, CAMPAIGN_WATER_SHARE)
    monkeypatch.setattr(census, "describe_document", Mock(return_value=current))
    result: census.CensusComparison = cast(census.CensusComparison, tools_reference.compare_to_census(context, {}).data)
    assert [row["map"] for row in result["maps"]] == [CAMPAIGN_MAP]
    assert result["gameplay_completeness"]["comparison_maps"] == [CAMPAIGN_MAP]
    water: census.MetricComparison = result["metrics"][census.WATER_BED_METRIC]
    assert water["reference_map"] == CAMPAIGN_MAP
    assert water["reference_value"] == pytest.approx(CAMPAIGN_WATER_SHARE)
    assert water["reference_maximum_allowed"] == pytest.approx(
        CAMPAIGN_WATER_SHARE * census.REFERENCE_DEPARTURE_FACTOR_RATIO)


def test_census_comparison_uses_the_supplied_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    context: AgentContext = make_context(is_campaign=True)
    current: census.CensusRow = make_pool_row("open.ted", "other", PLANET, CAMPAIGN_WATER_SHARE)
    supplied: census.CensusRow = make_pool_row(LARGER_CAMPAIGN_MAP, "other", None, CAMPAIGN_WATER_SHARE)
    monkeypatch.setattr(census, "describe_document", Mock(return_value=current))
    read_pool: Mock = Mock(side_effect=AssertionError("Builder supplied a pool"))
    monkeypatch.setattr(layer_profiles, "read_pool_rows", read_pool)

    result: census.CensusComparison = cast(
        census.CensusComparison, tools_reference.compare_to_census(context, {}, pool=[supplied]).data)
    assert [row["map"] for row in result["maps"]] == [LARGER_CAMPAIGN_MAP]
    assert result["metrics"][census.WATER_BED_METRIC]["reference_map"] == LARGER_CAMPAIGN_MAP
    read_pool.assert_not_called()


class NamedReferenceOpened(Exception):
    """Stops a reader at map selection so the test needs no real assets."""


@pytest.mark.parametrize(("reader", "arguments"), [
    (tools_relief.read_learned_relief, {"family": "arid"}),
    (tools_frame.open_frame_reference, {}),
    (tools_paint_reference.read_learned_paint, {"family": "arid"}),
    (tools_woodland.read_learned_woodland, {}),
])
def test_reference_map_argument_wins(reader: Callable[[AgentContext, dict[str, object]], object],
                                     arguments: dict[str, object], monkeypatch: pytest.MonkeyPatch) -> None:
    context: AgentContext = make_context(is_campaign=True)
    opener: Mock = Mock(side_effect=NamedReferenceOpened)
    monkeypatch.setattr(reader.__module__ + "._open_named_reference", opener)
    monkeypatch.setattr(tools_paint_reference, "_learn_pool", Mock())
    with pytest.raises(NamedReferenceOpened):
        reader(context, {**arguments, "reference_map": NAMED_MAP})
    opener.assert_called_once_with(context.game, NAMED_MAP)


@pytest.mark.parametrize("reader", [tools_objects.learn_prop_contexts, tools_objects.learn_reference_dressing,
                                    tools_review.read_reference_check_counts])
def test_dressing_and_review_open_the_named_reference(
    reader: Callable[[AgentContext, str], object], monkeypatch: pytest.MonkeyPatch
) -> None:
    context: AgentContext = make_context(is_campaign=True)
    opener: Mock = Mock(side_effect=NamedReferenceOpened)
    monkeypatch.setattr(tools_relief, "_open_named_reference", opener)
    with pytest.raises(NamedReferenceOpened):
        reader(context, NAMED_MAP)
    opener.assert_called_once_with(context.game, NAMED_MAP)
