"""Campaign pool membership, planet families and small cohort labels. Synthetic rows bypass the stock census.
Only the coverage check reads the game configured through TEDEDIT_GAME_ROOT.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from unittest.mock import Mock

import pytest

from tededit import headless
from tededit.agent.authoring import landmarks
from tededit.agent import census, layer_profiles
from test_agent_compare_census import TEST_SIDE_WORLD_UNITS, make_row
from test_agent_terrain_w7 import configured_game_root

CAMPAIGN_MAP_COUNT = 54
FROZEN_MAP_COUNT = 2


def test_pool_keeps_ordinary_maps_whatever_their_tag(monkeypatch: pytest.MonkeyPatch) -> None:
    ordinary: census.CensusRow = make_row(map="_LAND_PLANET_DANTOOINE_02.TED", role="other", planet=None, layers=None)
    rows: list[census.CensusRow] = [
        ordinary,
        make_row(map="_LAND_PLANET_DANTOOINE_INTIMIDATION.TED", role="campaign", layers=None),
        make_row(map="_LAND_PLANET_HONOGHR_INTIMIDATE_STORY.TED", role="campaign", layers=None),
        make_row(map="_LAND_PLANET_RYLOTH_DEMO_02.TED", role="campaign", layers=None),
        make_row(map="_MP_LAND_TATOOINE.TED", planet="Tatooine", layers=None),
    ]
    configured_game: headless.Game = Mock(spec=headless.Game)

    def build_stub(game: headless.Game, source: str, *, map_pattern: str) -> census.CensusBuild:
        assert game is configured_game
        assert source == "stock"
        assert map_pattern == "DATA/ART/MAPS/_LAND_PLANET_*.TED"
        return census.CensusBuild(rows)

    monkeypatch.setattr(census, "build_census", build_stub)
    assert layer_profiles.read_campaign_pool_rows(configured_game) == [ordinary]
    assert layer_profiles.read_pool_rows(configured_game, "campaign") == [ordinary]
    assert layer_profiles.pool_planet(ordinary) == "dantooine"
    assert layer_profiles.pool_planet(rows[-1]) == "Tatooine"


def test_planet_comes_from_the_file_name() -> None:
    assert layer_profiles.planet_from_map_name("DATA/ART/MAPS/_LAND_PLANET_MONCALIMARI_01.TED") == "moncalimari"


def test_every_pool_planet_has_a_family() -> None:
    game: headless.Game = headless.load_game(configured_game_root())
    rows: list[Mapping[str, Any]] = layer_profiles.read_campaign_pool_rows(game)
    assert len(rows) == CAMPAIGN_MAP_COUNT
    for row in rows:
        assert landmarks.family_for_planet(layer_profiles.pool_planet(row)) is not None, row["map"]


def test_small_family_pool_reports_its_size() -> None:
    layers: dict[str, str] = {"relief_class": layer_profiles.RELIEF_CLASS_HEAP}
    rows: list[census.CensusRow] = [
        make_row(map="_LAND_PLANET_ALZOCIII_01.TED", role="other", planet=None, layers=layers),
        make_row(map="_LAND_PLANET_ILUM_01.TED", role="campaign", planet=None, layers=layers),
    ]
    selection: tuple[layer_profiles.LayerTargets, str] = layer_profiles.choose_layer_targets(
        rows, "", TEST_SIDE_WORLD_UNITS, family=landmarks.FAMILY_FROZEN)
    targets, label = selection
    assert label == f"family frozen ({FROZEN_MAP_COUNT} maps)"
    assert targets.maps == tuple(row["map"] for row in rows)
