# Exercise campaign arrangement measurements with synthetic census rows.
"""Check the game catalogue separately from the census measurements."""

from __future__ import annotations

from collections.abc import Sequence
import math
import os
from pathlib import Path
from statistics import median

import pytest

from tededit import headless
from tededit.agent import AgentContext
from tededit.agent.census import CensusRow, LayoutPoint
from tededit.agent.gc_layout import GcArrangementProfile, GcKindPlacement, measure_gc_arrangement
from tededit.agent.tools_objects import resolve_type
from tededit.document import MapDocument
from tededit.gameplay import GC_MARKER_TYPES, REINFORCEMENT_CAP_TYPES
from tededit.agent.authoring.sites import Point
from test_agent_compare_census import make_row

ENTRY_RATIO: Point = (0.2, 0.5)
BASE_RATIO: Point = (0.8, 0.5)
BASE_RADIUS_RATIO = 0.1
TURBOLASER_BEARING_DEG = 30.0
MIDPOINT_RATIO: Point = (0.5, 0.5)
MIDPOINT_PROGRESS_RATIO = 0.5
LATERAL_OFFSET_RATIO = 0.1
NEAR_ENTRY_RATIO: Point = (0.3, 0.5)
NEAR_BASE_RATIO: Point = (0.7, 0.5)
PLUS2_CAP_NAME = "Reinforcement_Point_Plus2_Cap"
PLUS5_CAP_NAME = "Reinforcement_Point_Plus5_Cap"
PLANET_SCOPE = "Tatooine campaign"
FAMILY_SCOPE = "arid family"
ALL_SCOPE = "full campaign"


def _make_campaign_row(
    markers: Sequence[tuple[str, Point]] = (), *, bearing_deg: float = TURBOLASER_BEARING_DEG,
) -> CensusRow:
    bearing_radians: float = math.radians(bearing_deg)
    horizontal_ratio: float = BASE_RADIUS_RATIO * math.cos(bearing_radians)
    vertical_ratio: float = BASE_RADIUS_RATIO * math.sin(bearing_radians)
    turbolaser_ratio: Point = (BASE_RATIO[0] - horizontal_ratio, BASE_RATIO[1] - vertical_ratio)
    opposite_slot_ratio: Point = (BASE_RATIO[0] + horizontal_ratio, BASE_RATIO[1] + vertical_ratio)
    points: list[LayoutPoint] = [
        {"family": "marker", "type": name.casefold(), "position_ratio": list(position_ratio)}
        for name, position_ratio in (
            ("Attacker Entry Position", ENTRY_RATIO),
            ("Turbolaser Structure Position", turbolaser_ratio),
            ("In Base Special Structure Position", opposite_slot_ratio),
            *markers,
        )
    ]
    return make_row(role="campaign", layout_points=points)


def test_turbolaser_bearings_measured_from_the_entry() -> None:
    rows: list[CensusRow] = [_make_campaign_row(), _make_campaign_row(bearing_deg=-TURBOLASER_BEARING_DEG)]
    profile: GcArrangementProfile = measure_gc_arrangement([(PLANET_SCOPE, rows)])
    turbolasers: GcKindPlacement = profile.kinds["turbolaser"]
    assert turbolasers.counts == (1, 1)
    assert turbolasers.radius_ratios == pytest.approx((1, 1))
    assert sorted(turbolasers.bearing_offsets_deg) == pytest.approx(
        (-TURBOLASER_BEARING_DEG, TURBOLASER_BEARING_DEG),
    )
    assert turbolasers.progress_ratios == turbolasers.offset_ratios == ()


@pytest.mark.parametrize(("kind", "name"), [
    ("bunker", "Garrison_Bunker_Capturable"),
    ("build_pad", "Skirmish_Build_Pad"),
    ("retreat", "Land Defender Retreat Marker"),
    ("bombing_run", "In_Game_Bombing_Run_Marker"),
])
def test_between_sides_kinds_use_progress_along_the_axis(kind: str, name: str) -> None:
    marker_ratio: Point = (MIDPOINT_RATIO[0], MIDPOINT_RATIO[1] + LATERAL_OFFSET_RATIO)
    row: CensusRow = _make_campaign_row([(name, marker_ratio)])
    profile: GcArrangementProfile = measure_gc_arrangement([(PLANET_SCOPE, [row])])
    placement: GcKindPlacement = profile.kinds[kind]
    assert placement.progress_ratios == pytest.approx((MIDPOINT_PROGRESS_RATIO,))
    assert placement.offset_ratios == pytest.approx((LATERAL_OFFSET_RATIO,))
    assert placement.radius_ratios == placement.bearing_offsets_deg == ()


@pytest.mark.parametrize("fallback_scope", [FAMILY_SCOPE, ALL_SCOPE])
def test_kind_missing_from_planet_pool_falls_back_and_is_noted(fallback_scope: str) -> None:
    empty_row: CensusRow = _make_campaign_row()
    garrison_row: CensusRow = _make_campaign_row([("Garrison Position", BASE_RATIO)])
    fallback_rows: list[CensusRow] = [empty_row, garrison_row, empty_row]
    family_rows: list[CensusRow] = fallback_rows if fallback_scope == FAMILY_SCOPE else [empty_row]
    profile: GcArrangementProfile = measure_gc_arrangement([
        (PLANET_SCOPE, [empty_row]), (FAMILY_SCOPE, family_rows), (ALL_SCOPE, fallback_rows),
    ])
    garrison: GcKindPlacement = profile.kinds["garrison"]
    assert profile.pool_label == PLANET_SCOPE
    assert sorted(garrison.counts) == [0, 0, 1]
    assert median(garrison.counts) == 0
    assert garrison.radius_ratios == (0.0,)
    assert any("garrison" in note and fallback_scope in note for note in profile.fallbacks)


def test_kind_absent_everywhere_has_zero_count() -> None:
    row: CensusRow = _make_campaign_row()
    profile: GcArrangementProfile = measure_gc_arrangement([
        (PLANET_SCOPE, [row]), (FAMILY_SCOPE, []), (ALL_SCOPE, [row]),
    ])
    assert profile.kinds["base_shield"] == GcKindPlacement((0,), (), (), (), ())
    assert profile.fallbacks == ()


@pytest.mark.parametrize(("entry_cap", "base_cap"), [
    (PLUS2_CAP_NAME, PLUS5_CAP_NAME),
    (PLUS5_CAP_NAME, PLUS2_CAP_NAME),
])
def test_cap_order_counts_from_the_entry(entry_cap: str, base_cap: str) -> None:
    caps: tuple[tuple[str, Point], ...] = ((base_cap, NEAR_BASE_RATIO), (entry_cap, NEAR_ENTRY_RATIO))
    rows: list[CensusRow] = [_make_campaign_row(caps), _make_campaign_row(caps[::-1])]
    profile: GcArrangementProfile = measure_gc_arrangement([(PLANET_SCOPE, rows)])
    assert profile.cap_order == (entry_cap, base_cap)


def test_marker_names_resolve_in_the_game() -> None:
    configured: str | None = os.environ.get("TEDEDIT_GAME_ROOT")
    if configured is None or not (Path(configured) / "Data").is_dir():
        pytest.skip("Set TEDEDIT_GAME_ROOT to check the campaign marker catalogue")
    game: headless.Game = headless.load_game(configured)
    document: MapDocument = MapDocument.new("land", patches="1x1")
    context: AgentContext = AgentContext(document, game, headless.provider_for(document, game))
    for name in (*GC_MARKER_TYPES.values(), *REINFORCEMENT_CAP_TYPES):
        assert resolve_type(context, name).name.casefold() == name.casefold()
