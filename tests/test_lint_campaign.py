# Exercises campaign lint on synthetic maps without opening the game or the census.
"""Check campaign entry counts, ground reachability and reinforcement caps."""

from typing import cast

import numpy as np
import pytest
from gameplay_helpers import gameplay_map, provider_for, record, space_gameplay_map, space_provider_for

from tededit import gameplay, lint
from tededit.agent import AgentContext, tools_check
from tededit.document import MapDocument
from tededit.slope_rule import CLEAR

CAMPAIGN_RULES = ("C13", "C14", "C15")
ENTRY = "Attacker Entry Position"
CAPPED_POINT = "Reinforcement_Point_Plus2_Cap"
UNCAPPED_POINT = "Reinforcement_Point"
ENTRY_POS_WORLD = (100.0, 100.0, 0.0)
POINT_POS_WORLD = (480.0, 480.0, 0.0)
GRID_SIZE_VERTICES = 33
RING_VERTICES = slice(19, 30)
RING_LOW_VERTEX = RING_VERTICES.start
RING_HIGH_VERTEX = RING_VERTICES.stop - 1
IMPASSABLE_CODE = 0


def _impassable_ring() -> np.ndarray:
    codes: np.ndarray = np.full((GRID_SIZE_VERTICES, GRID_SIZE_VERTICES), CLEAR, dtype=np.uint32)
    codes[[RING_LOW_VERTEX, RING_HIGH_VERTEX], RING_VERTICES] = IMPASSABLE_CODE
    codes[RING_VERTICES, [RING_LOW_VERTEX, RING_HIGH_VERTEX]] = IMPASSABLE_CODE
    return codes


def _campaign_findings(document: MapDocument, *extra_names: str) -> tuple[lint.Finding, ...]:
    return lint.check_map(document, provider_for(document, xml=False, names=extra_names), rules=CAMPAIGN_RULES)


def test_space_defender_marker_is_not_a_land_campaign_map() -> None:
    document: MapDocument = space_gameplay_map([record(1, "Defending Forces Position", POINT_POS_WORLD)])
    assert lint.check_map(document, space_provider_for(document, xml=False), rules=CAMPAIGN_RULES) == ()


def test_one_entry_passes_two_entries_error() -> None:
    defender: bytes = record(1, "Defending Forces Position", POINT_POS_WORLD)
    first_entry: bytes = record(2, ENTRY, ENTRY_POS_WORLD)
    second_entry: bytes = record(3, ENTRY, POINT_POS_WORLD)
    [missing] = _campaign_findings(gameplay_map([defender]))
    assert (missing.rule, missing.severity) == ("C13", "error")
    assert gameplay.ENTRY_NAME in missing.message and "found 0" in missing.message
    assert _campaign_findings(gameplay_map([defender, first_entry])) == ()
    [duplicate] = _campaign_findings(gameplay_map([defender, first_entry, second_entry]))
    assert (duplicate.rule, duplicate.severity, duplicate.objectids) == ("C13", "error", (2, 3))
    assert gameplay.ENTRY_NAME in duplicate.message and "found 2" in duplicate.message


@pytest.mark.parametrize(
    "marker_name",
    [
        CAPPED_POINT, UNCAPPED_POINT, "Defending Forces Position", "Garrison_Bunker_Capturable",
    ],
)
def test_unreachable_reinforcement_is_an_error(marker_name: str) -> None:
    document: MapDocument = gameplay_map(
        [record(1, ENTRY, ENTRY_POS_WORLD), record(2, marker_name, POINT_POS_WORLD)],
        codes=_impassable_ring(),
    )
    [unreachable] = [finding for finding in _campaign_findings(document) if finding.rule == "C14"]
    assert unreachable.severity == "error"
    assert unreachable.objectids == (2,)
    assert unreachable.position == POINT_POS_WORLD[:2]
    assert marker_name in unreachable.message


@pytest.mark.parametrize("marker_name", ["Turbolaser Structure Position", "Skirmish_Build_Pad"])
def test_walled_off_slots_and_pads_are_not_checked(marker_name: str) -> None:
    document: MapDocument = gameplay_map(
        [record(1, ENTRY, ENTRY_POS_WORLD), record(2, marker_name, POINT_POS_WORLD)],
        codes=_impassable_ring(),
    )
    assert _campaign_findings(document) == ()


def test_reachable_campaign_markers_pass() -> None:
    names: tuple[str, ...] = (*gameplay.REINFORCEMENT_CAP_TYPES, *gameplay.GC_MARKER_TYPES.values())
    markers: list[bytes] = [record(1, ENTRY, ENTRY_POS_WORLD)]
    markers.extend(record(objectid, name, POINT_POS_WORLD) for objectid, name in enumerate(names, start=2))
    assert _campaign_findings(gameplay_map(markers)) == ()


def test_uncapped_reinforcement_warns() -> None:
    # A faction cap carries its cap in the name like the generic ones, so it is not a C15 warning.
    custom_point = "Reinforcement_Point_Rebel_Plus2_Cap"
    team_point = "Team_00_Reinforcement_Point_Plus2_Cap"
    document: MapDocument = gameplay_map([
        record(1, ENTRY, ENTRY_POS_WORLD),
        record(2, UNCAPPED_POINT, POINT_POS_WORLD),
        record(3, custom_point, POINT_POS_WORLD),
        record(4, team_point, POINT_POS_WORLD),
    ])
    uncapped: tuple[lint.Finding, ...] = _campaign_findings(document, custom_point, team_point)
    assert [(finding.rule, finding.severity, finding.objectids) for finding in uncapped] == [
        ("C15", "warning", (2,)),
    ]


def test_skirmish_map_has_no_campaign_findings() -> None:
    document: MapDocument = gameplay_map([
        record(1, "Team_00_Base_Position_Marker", ENTRY_POS_WORLD),
        record(2, UNCAPPED_POINT, POINT_POS_WORLD),
    ], codes=_impassable_ring())
    assert _campaign_findings(document) == ()


def test_default_check_map_runs_campaign_rules() -> None:
    document: MapDocument = gameplay_map([
        record(1, ENTRY, ENTRY_POS_WORLD),
        record(2, UNCAPPED_POINT, POINT_POS_WORLD),
    ], codes=_impassable_ring())
    context = AgentContext(document, None, provider_for(document, names=(ENTRY, UNCAPPED_POINT)))
    result = tools_check.check_map(context, {})
    findings = cast(list[dict[str, object]], result.data["findings"])
    campaign_findings = [finding for finding in findings if finding["rule"] in CAMPAIGN_RULES]
    assert [(finding["rule"], finding["title"], finding["severity"]) for finding in campaign_findings] == [
        ("C14", "Unreachable from the entry", "error"),
        ("C15", "Campaign markers", "warning"),
    ]
    [skipped] = [finding for finding in findings if finding["rule"] == "C6"]
    assert str(skipped["message"]).startswith("Skipped")
