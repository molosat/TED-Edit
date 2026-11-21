"""Pins the shipped-map self-check's invariant on a small synthetic install: a map opened as an agent session and
measured as compare_to_census measures it reads the same census values as its census row. Also pins that no gate
calls the chosen reference's own value a defect (census anchoring, playability limits, advisory check rules,
find_regular_shapes counts). The 24-map run itself (python -m tededit.agent.shipped_self_check) needs the game and is
not run here."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tededit import headless, kernel
from tededit.agent import (AgentContext, AgentToolError, ToolResult, census, playability, reference, run_tool,
                           shipped_self_check, tools_check, tools_review)
from tededit.agent.background import BackgroundSession
from tededit.document import MapDocument
from tededit.gamedata import GameData
from tededit.scripting import _write_plane
from tededit.templates import XmlCatalogue
from test_agent_compare_census import COHORT_DENSITIES, make_row

MAP_PATH = "DATA/ART/MAPS/_MP_LAND_SELFCHECK.TED"
PLANET = "Urban"
SKIRMISH_PLAYER_COUNT = 2
RIPPLE_AMPLITUDE_RAW = 400
RIPPLE_PERIOD_VERTICES = 9.0
TEXTURE_BAND_VERTICES = 7
SECOND_SLOT_TEXTURE = "W_512TemperateGrass00"
# Session-path asymmetries known and expected, by metric: each entry names the reason.
KNOWN_SESSION_ASYMMETRIES: dict[str, str] = {
    "layout_similarity": "a session copy is the shipped layout, so it matches its own census row (self-match)"}
# A cohort of COHORT_DENSITIES on another planet plus one Urban reference: quartiles 2.5 and 7.5 (IQR 5), so the
# session's density is 1.5 IQR above the pool but 1 unit from the reference's.
REFERENCE_DENSITY = 14.0
SESSION_DENSITY = 15.0
REFERENCE_MAP = "reference-map"
COHORT_PLANET = "Snow"
UNREFERENCED_PLANET = "Nowhere"
OPEN_BASE_SHARE_RATIO = 0.9
UNEVEN_BUILDABLE_HECTARES: dict[int, float] = {0: 100.0, 1: 60.0}
UNEVEN_SPREAD_RATIO = 0.4
# A collapsed pool (four maps at 0) and a reference at 2: the old one-unit tolerance passed 3, the factor band
# (COLLAPSED_IQR_REFERENCE_FACTOR_RATIO around 2) passes 2.5 and not 3.
COLLAPSED_POOL_DENSITY = 0.0
COLLAPSED_REFERENCE_DENSITY = 2.0
INSIDE_FACTOR_DENSITY = 2.5
OUTSIDE_FACTOR_DENSITY = 3.0
OBJECT_ROW_KIND = "object_row"


def write_virtual(root: Path, path: str, contents: bytes) -> None:
    target: Path = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(contents)


def build_rippled_map() -> MapDocument:
    """A one-patch land skirmish map with rippled heights and banded texture slots, so the terrain metrics read
    non-trivial values."""
    document: MapDocument = MapDocument.new("land", patches="1x1", persist_cache=False)
    document.set_field("map.planet_name", None, PLANET)
    document.set_field("map.num_players", None, SKIRMISH_PLAYER_COUNT)
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices(document.heights.shape)
    ripples: np.ndarray = RIPPLE_AMPLITUDE_RAW * (np.sin(2 * np.pi * columns / RIPPLE_PERIOD_VERTICES)
                                                  + np.sin(2 * np.pi * rows / RIPPLE_PERIOD_VERTICES))
    _write_plane(document, "heights", np.rint(ripples).astype(int).tolist())
    document.set_field("terrain.layer_color", {"slot": 1}, SECOND_SLOT_TEXTURE)
    _write_plane(document, "layers", ((columns // TEXTURE_BAND_VERTICES) % 2).tolist())
    return document


@pytest.fixture
def self_check_game(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> headless.Game:
    try:
        kernel.locate_kernel()
    except kernel.KernelNotFound:
        pytest.skip("Format kernel unavailable at configured TEDEDIT_FORMAT_DIR")
    root: Path = tmp_path / "game"
    # Brush planes reach the bytes only at save (MapDocument.preview_bytes), so the map is saved, then installed.
    saved: Path = tmp_path / "rippled.ted"
    build_rippled_map().save_copy(saved, backup=False)
    write_virtual(root, MAP_PATH, saved.read_bytes())
    catalogue: XmlCatalogue = XmlCatalogue({}, [], (), {})
    monkeypatch.setattr(reference, "build_xml_catalogue", lambda root: catalogue)
    monkeypatch.setattr(reference, "_stock_type_names", lambda data: {})
    return headless.Game(GameData(root, cache_root=tmp_path / "cache"), {}, catalogue, None)


def read_census_row(game: headless.Game) -> tuple[census.CensusRow, list[census.CensusRow]]:
    rows: list[census.CensusRow] = census.build_census(game, shipped_self_check.STOCK_SOURCE).rows
    return next(row for row in rows if row["map"] == MAP_PATH), rows


def test_session_path_reads_the_census_row(self_check_game: headless.Game, tmp_path: Path) -> None:
    reference_row: census.CensusRow
    reference_row, _ = read_census_row(self_check_game)
    session: BackgroundSession = shipped_self_check.open_session_copy(self_check_game, MAP_PATH, tmp_path / "copies")
    session_row: census.CensusRow = shipped_self_check.measure_session_row(session.context)
    differing: dict[str, tuple[float | None, float | None]] = shipped_self_check.find_measurement_asymmetries(
        session_row, reference_row)
    assert census.measure_row(reference_row)["texture_transition_share"] > 0, "the synthetic map must not be blank"
    assert {metric: values for metric, values in differing.items() if metric not in KNOWN_SESSION_ASYMMETRIES} == {}


def test_census_gates_agree_on_both_paths(self_check_game: headless.Game, tmp_path: Path) -> None:
    reference_row: census.CensusRow
    rows: list[census.CensusRow]
    reference_row, rows = read_census_row(self_check_game)
    context: AgentContext = shipped_self_check.open_session_copy(self_check_game, MAP_PATH, tmp_path / "copies").context
    session_row: census.CensusRow = shipped_self_check.measure_session_row(context)
    agent_result: ToolResult = run_tool(context, "compare_to_census", {})
    gate_rows: list[shipped_self_check.GateRow] = shipped_self_check.compare_census_runs(
        MAP_PATH, session_row, reference_row, rows, agent_result.data)
    assert {row.run for row in gate_rows} == {shipped_self_check.RUN_OWN_REFERENCE,
                                              shipped_self_check.RUN_AGENT_DEFAULT,
                                              shipped_self_check.RUN_LEAVE_ONE_OUT}
    assert [row.metric for row in gate_rows
            if row.is_asymmetric and row.metric not in KNOWN_SESSION_ASYMMETRIES] == []
    assert shipped_self_check.compare_tool_repeat(MAP_PATH, session_row, agent_result.data) == []


def test_a_differing_reading_is_reported(self_check_game: headless.Game) -> None:
    reference_row: census.CensusRow
    reference_row, _ = read_census_row(self_check_game)
    shifted: census.CensusRow = {**reference_row, "density_per_hectare": reference_row["density_per_hectare"] + 1}
    assert list(shipped_self_check.find_measurement_asymmetries(shifted, reference_row)) == ["density_per_hectare"]
    assert shipped_self_check.is_same_value(float("nan"), float("nan"))
    assert not shipped_self_check.is_same_value(None, 0.0)


def compare_density_departure(current: census.CensusRow, options: census.ComparisonOptions) -> tuple[bool, str | None]:
    """(is a far departure, its reason) of density_per_hectare against the anchoring cohort."""
    rows: list[census.CensusRow] = [make_row(density, planet=COHORT_PLANET) for density in COHORT_DENSITIES]
    rows.append(make_row(REFERENCE_DENSITY, map=REFERENCE_MAP))
    comparison: census.CensusComparison = census.compare_rows(current, rows, options)
    far: list[census.MetricDeparture] = [item for item in comparison["far_outside_iqr"]
                                         if item["metric"] == "density_per_hectare"]
    near: list[census.MetricDeparture] = [item for item in comparison["near_outside_iqr"]
                                          if item["metric"] == "density_per_hectare"]
    [departure] = far + near
    return bool(far), departure.get("reason")


def test_a_value_near_the_planet_reference_is_not_far() -> None:
    session: census.CensusRow = make_row(SESSION_DENSITY, map="session")
    assert compare_density_departure(session, {"reference_map": REFERENCE_MAP}) == (
        False, census.NEAR_REFERENCE_REASON)
    # The default reference is the planet's nearest-size shipped map: here the Urban reference.
    assert compare_density_departure(session, {}) == (False, census.NEAR_REFERENCE_REASON)
    # Without a planet reference, the pool's verdict stands.
    unreferenced: census.CensusRow = make_row(SESSION_DENSITY, map="session", planet=UNREFERENCED_PLANET)
    assert compare_density_departure(unreferenced, {}) == (True, None)


def test_playability_gates_admit_the_reference_own_values() -> None:
    open_base: playability.BaseApproach = playability.BaseApproach(0, 1, OPEN_BASE_SHARE_RATIO)
    measured: playability.PlayabilityMeasurement = playability.PlayabilityMeasurement(
        bases=(open_base,), captures=(), capture_context_distance_world=None,
        buildable_area_hectares=UNEVEN_BUILDABLE_HECTARES, buildable_area_spread_ratio=UNEVEN_SPREAD_RATIO,
        route_max_slope_degrees=None, steepest_route=None, over_limit_route_runs=())
    against_itself: playability.PlayabilityJudgement = playability.judge_playability(measured, measured)
    assert [gate.is_passing for gate in against_itself.gates] == [True, True]
    without_reference: playability.PlayabilityJudgement = playability.judge_playability(measured, None)
    assert [gate.is_passing for gate in without_reference.gates] == [False, False]


def test_a_collapsed_pool_anchors_by_a_factor_of_the_reference() -> None:
    rows: list[census.CensusRow] = [make_row(COLLAPSED_POOL_DENSITY, map=f"pool-{index}", planet=COHORT_PLANET)
                                    for index in range(census.MIN_COMPARISON_MAPS)]
    rows.append(make_row(COLLAPSED_REFERENCE_DENSITY, map=REFERENCE_MAP))
    verdicts: list[bool] = []
    for density in (INSIDE_FACTOR_DENSITY, OUTSIDE_FACTOR_DENSITY):
        comparison: census.CensusComparison = census.compare_rows(make_row(density, map="session"), rows, {})
        verdicts.append(any(item["metric"] == "density_per_hectare" for item in comparison["far_outside_iqr"]))
    assert verdicts == [False, True]


def test_advisory_check_rules_are_not_gates(self_check_game: headless.Game, tmp_path: Path,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    advice: list[dict[str, object]] = [{"rule": rule, "severity": "warning"} for rule in tools_check.ADVISORY_RULES]
    assert tools_review.read_check_gates(advice) == tuple(tools_review.read_check_gates([]))
    # The synthetic map has no markers, which reading it as a planet reference asserts against.
    monkeypatch.setattr(tools_review, "read_reference_check_counts", lambda context: None)
    context: AgentContext = shipped_self_check.open_session_copy(self_check_game, MAP_PATH, tmp_path / "copies").context
    result: ToolResult = run_tool(context, "check_map", {})
    assert {finding["rule"] for finding in result.data["findings"]} & set(tools_check.ADVISORY_RULES), \
        "check_map still reports the advice"
    rows: list[shipped_self_check.GateRow] = shipped_self_check.compare_check_gates(MAP_PATH, context)
    assert not [row for row in rows if row.metric in tools_check.ADVISORY_RULES]


def test_favourable_overview_is_refused_only_above_the_reference_counts(
        self_check_game: headless.Game, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    context: AgentContext = shipped_self_check.open_session_copy(self_check_game, MAP_PATH, tmp_path / "copies").context
    rows: list[dict[str, object]] = [{"kind": OBJECT_ROW_KIND, "layer": "objects", "location": {}}] * 2
    monkeypatch.setattr(tools_review.regularity, "find_regular_shapes",
                        lambda *arguments, **options: {"findings": rows})
    state: tools_review.ReviewState = tools_review.ensure_review_state(context.document)
    with pytest.raises(AgentToolError, match="open findings"):
        tools_review._refuse_favourable_overview(context)    # no reference known: every open finding refuses
    state.reference_checks = tools_review.ReferenceCheckCounts(
        map_path=MAP_PATH, object_count=1, failing_counts={}, playable_perimeter_world=1.0, outside_type_counts=())
    state.reference_finding_counts = {OBJECT_ROW_KIND: len(rows)}
    tools_review._refuse_favourable_overview(context)
    state.reference_finding_counts = {OBJECT_ROW_KIND: len(rows) - 1}
    with pytest.raises(AgentToolError, match="open findings"):
        tools_review._refuse_favourable_overview(context)


def test_regular_shapes_are_judged_against_the_reference_counts(self_check_game: headless.Game,
                                                                tmp_path: Path) -> None:
    reference_row: census.CensusRow
    reference_row, _ = read_census_row(self_check_game)
    context: AgentContext = shipped_self_check.open_session_copy(self_check_game, MAP_PATH, tmp_path / "copies").context
    result: ToolResult = run_tool(context, "find_regular_shapes", {"reference_map": MAP_PATH})
    assert result.data["reference_finding_counts"] == result.data["finding_counts"]
    rows: list[shipped_self_check.GateRow] = shipped_self_check.compare_regularity(MAP_PATH, context, reference_row)
    finding_rows: list[shipped_self_check.GateRow] = [
        row for row in rows if row.metric.startswith(shipped_self_check.FINDING_METRIC_PREFIX)]
    assert all(row.is_session_passing and row.session_value == row.reference_value for row in finding_rows)
