"""Measure synthetic gameplay layouts and shipped-cohort floors without user state."""
from __future__ import annotations

from dataclasses import asdict
from typing import cast

import pytest
from gameplay_helpers import gameplay_map, provider_for, record, space_gameplay_map, space_provider_for

from tededit.agent import census, reference
from tededit.document import MapDocument
from test_agent_compare_census import make_row

BASE_SEPARATION_WORLD_UNITS = 400.0
MIDPOINT_WORLD_UNITS = 200.0
LANE_OFFSET_WORLD_UNITS = 40.0
NEUTRAL_OWNER_INDEX = 2
SHIPPED_COUNTS = (2, 3, 4, 6)
EXPECTED_LOWER_QUARTILE = 2.75
EXPECTED_REQUIRED_COUNT = 2


def test_layout_counts_ownership_families_and_distances() -> None:
    names: tuple[str, ...] = (
        "Reinforcement_Point", "Skirmish_Build_Pad", "Skirmish_Outpost_Pad",
        "N_Ground_Turbolaser_Tower_Build_Pad", "N_Small_Ground_Base_Shield_Build_Pad",
        "Skirmish_Mineral_Processor_Pad", "Team_00_Turbolaser_Structure_Position",
        "Ewok_Spawn_House", "Bunker_Pad",
    )
    records: list[bytes] = [record(1, "Team_00_Base_Position_Marker", (0., 0., 0.)),
        record(2, "Team_01_Base_Position_Marker", (BASE_SEPARATION_WORLD_UNITS, 0., 0.))]
    for index, name in enumerate(names):
        records.append(record(index + 3, name, (MIDPOINT_WORLD_UNITS, LANE_OFFSET_WORLD_UNITS, 0.),
                              owner=0 if name == "Ewok_Spawn_House" else NEUTRAL_OWNER_INDEX))
    records.append(record(len(records) + 1, "Skirmish_Build_Pad", (0., 0., 0.), owner=0))
    records.append(record(len(records) + 1, "Garrison_Bunker_Capturable", (MIDPOINT_WORLD_UNITS, 0., 0.)))
    document: MapDocument = gameplay_map(records)
    layout: reference.GameplayLayout = reference.compute_gameplay_layout(
        document, provider_for(document, names=names), "synthetic")
    objects: dict[str, reference.GameplayObjects] = {item.category: item for item in layout.objects}
    assert objects["neutral_reinforcement_points"].count == 1
    assert objects["neutral_skirmish_build_pads"].count == 1
    assert objects["outpost_pads"].count == 1
    assert objects["turret_build_pads"].count == 2
    assert objects["mineral_processor_pads"].count == 1
    assert objects["team_turret_positions"].count == 1
    assert objects["native_spawn_houses"].count == 1
    assert objects["bunker_pads"].count == 1
    reinforcement: reference.GameplayObjects = objects["neutral_reinforcement_points"]
    assert reinforcement.nearest_capture_distances_world_units == (LANE_OFFSET_WORLD_UNITS,)
    assert reinforcement.lane_distances_world_units == (LANE_OFFSET_WORLD_UNITS,)
    assert reinforcement.nearest_base_distances_world_units == pytest.approx(
        ((MIDPOINT_WORLD_UNITS ** 2 + LANE_OFFSET_WORLD_UNITS ** 2) ** 0.5,))


def test_space_pad_kinds_are_measured_separately() -> None:
    document: MapDocument = space_gameplay_map([
        record(1, "Mineral_Extractor_Pad", (0., 0., 0.), pad=True),
        record(2, "Defense_Satellite_Laser_Pad", (0., 0., 0.), pad=True),
    ])
    layout: reference.GameplayLayout = reference.compute_gameplay_layout(document, space_provider_for(document), "space")
    counts: dict[str, int] = {item.category: item.count for item in layout.objects}
    assert counts["space_pads"] == 1
    assert counts["space_mining_pads"] == 1
    assert counts["space_pads:DEFENSE_SATELLITE_LASER_PAD"] == 1
    assert "neutral_reinforcement_points" not in counts


def gameplay_row(count: int, category: str = "neutral_reinforcement_points") -> census.CensusRow:
    objects: reference.GameplayObjects = reference.GameplayObjects(category, count,
        {"REINFORCEMENT_POINT": count} if count else {}, (MIDPOINT_WORLD_UNITS,) if count else (),
        (LANE_OFFSET_WORLD_UNITS,) if count else ())
    return make_row(gameplay_layout={"capture_point_count": 0, "objects": [asdict(objects)]})


def test_gameplay_floor_is_always_far_and_gives_placement() -> None:
    current: census.CensusRow = gameplay_row(0)
    result: census.CensusComparison = census.compare_rows(current, [gameplay_row(count) for count in SHIPPED_COUNTS], {})
    requirement: census.GameplayRequirement = result["gameplay_completeness"]["requirements"][0]
    assert requirement["p25"] == EXPECTED_LOWER_QUARTILE
    assert requirement["required_count"] == requirement["missing_count"] == EXPECTED_REQUIRED_COUNT
    assert not result["gameplay_completeness"]["is_complete"]
    assert result["far_outside_iqr"][0]["metric"] == "gameplay_neutral_reinforcement_points"
    assert "REINFORCEMENT_POINT" in requirement["hint"]
    assert "nearest base median 200" in requirement["hint"]
    assert "lane median 40" in requirement["hint"]
    assert census.compare_gameplay(gameplay_row(EXPECTED_REQUIRED_COUNT), [gameplay_row(count) for count in SHIPPED_COUNTS])["requirements"][0]["missing_count"] == 0


def test_category_a_peer_lacks_is_not_required_and_natives_optional() -> None:
    majority_counts: tuple[int, ...] = (0, 0, 1, 1, 1)
    result: census.GameplayComparison = census.compare_gameplay(gameplay_row(0), [gameplay_row(count) for count in majority_counts])
    assert result["requirements"][0]["required_count"] == 0
    assert result["is_complete"]
    optional: census.CensusComparison = census.compare_rows(gameplay_row(0, "native_spawn_houses"),
        [gameplay_row(count, "native_spawn_houses") for count in SHIPPED_COUNTS], {})
    assert optional["gameplay_completeness"]["requirements"][0]["optional"]
    assert optional["far_outside_iqr"] == []


@pytest.mark.parametrize("changes", [{"kind": "space"}, {"num_players": 4},
    {"source": "mod"}, {"role": "campaign"}, {"size_world_units": [2000., 2000.]}])
def test_gameplay_requires_same_shipped_player_and_size_cohort(changes: dict[str, object]) -> None:
    unrelated: census.CensusRow = gameplay_row(4)
    unrelated.update(cast(census.CensusRow, changes))
    result: census.GameplayComparison = census.compare_gameplay(gameplay_row(0), [unrelated])
    assert result["requirements"] == []
    assert not result["is_complete"]
    assert result["limitation"] is not None


def test_space_absent_subtype_is_zero_in_the_cohort() -> None:
    category: str = "space_pads:DEFENSE_SATELLITE_LASER_PAD"
    current: census.CensusRow = gameplay_row(0)
    shipped: census.CensusRow = gameplay_row(4, category)
    result: census.GameplayComparison = census.compare_gameplay(current, [shipped for _ in range(census.MIN_COMPARISON_MAPS)])
    assert next(item for item in result["requirements"] if item["category"] == category)["missing_count"] == 4


def test_nonzero_shortfall_and_inclusive_lower_quartile() -> None:
    shipped: list[census.CensusRow] = [gameplay_row(count) for count in SHIPPED_COUNTS]
    assert census.compare_gameplay(gameplay_row(1), shipped)["requirements"][0]["missing_count"] == 1
    assert census.compare_gameplay(gameplay_row(EXPECTED_REQUIRED_COUNT), shipped)["is_complete"]


def test_old_unmeasured_census_rows_do_not_establish_completeness() -> None:
    result: census.GameplayComparison = census.compare_gameplay(gameplay_row(0), [make_row()])
    assert not result["is_complete"]
    assert result["limitation"] is not None
