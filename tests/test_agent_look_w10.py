"""W10-look: same light for both compare_views halves, texture tone and relief blob metrics, the shallow-canyon
review gate and natural-ground paint limits. Synthetic maps and census rows only; no game install is read."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from tededit import headless, kernel
from tededit.agent.authoring import paint_profile, sites
from tededit.gamedata import GameData
from tededit.paint_rules import PaintRule
from tededit.agent import (AgentContext, AgentToolError, ToolResult, census, run_tool, tools_paint, tools_terrain,
                           tools_water)
from tededit.agent.background import BackgroundSession, GameFolders
from tededit.agent.sessions import SessionTable
from tededit.agent.tools_environment import read_current_environment_name
from tededit.agent.tools_render import describe_look
from tededit.agent.tools_sessions import ENVIRONMENT_PLACEHOLDER_NOTE, new_land_map
from tededit.agent.views import CarvedCorridorDepth, OverviewMetrics, measure_carved_corridor_depths
from tededit.document import MapDocument
from generator_helpers import generator_map
from test_agent_census_planet import REFERENCE_PATH, planet_row
from test_agent_review import LOW_SCORE, review_rows, session as session

try:
    kernel.locate_kernel()
except kernel.KernelNotFound as error:
    pytest.skip(str(error), allow_module_level=True)

REFERENCE_ENVIRONMENT_NAME = "Noon_Sandstorm"
REFERENCE_ENVIRONMENT_INDEX = 1
TATOOINE_EDGE_CONTRAST = 0.0271
DESERT_SESSION_EDGE_CONTRAST = 0.0118
TATOOINE_BLOB_KURTOSIS = 5.45
DESERT_SESSION_BLOB_KURTOSIS = 9.95
HYPORI_BLOB_KURTOSIS = 10.29
SYNTHETIC_SIDE_VERTICES = 120
BLOB_SIGMA_VERTICES = 6.0
BLOB_PEAK_WORLD = 150.0
RIPPLE_PERIOD_VERTICES = 20.0
RIPPLE_AMPLITUDE_WORLD = 30.0
DARK_LUMINANCE = 0.2
PALE_LUMINANCE = 0.8
SHALLOW_CANYON = ("Canyon 1", 520.0, 43.0)
DEEP_CANYON = ("Canyon 1", 520.0, 118.0)
NARROW_SHALLOW_RIVER = ("River 1", 200.0, 30.0)
# A River declared 700 wide stores a 606 bed about 23 under its bank tops, its water one pond depth deep.
WIDE_WET_RIVER = ("River 1", 606.0, 23.0)
LEARNED_POND_DEPTH_WORLD = 20.2
WET_RIVER_WATER_DEPTH_WORLD = 20.0
SHALLOW_RIVER_WATER_DEPTH_WORLD = 4.0
WIDE_BLEND_WORLD = 100.0
STRONG_MOTTLE_RATIO = 0.6
PAINT_MAP_SIDE_VERTICES = 33


def synthetic_document(heights_world: np.ndarray, layers: np.ndarray | None = None) -> SimpleNamespace:
    return SimpleNamespace(heights=heights_world, height_scale=1.0, playable_bounds=lambda: None,
                           layers=layers, layer_names=("dark", "pale"))


def test_relief_blob_kurtosis_separates_one_blob_from_even_ripples() -> None:
    rows, columns = np.indices((SYNTHETIC_SIDE_VERTICES, SYNTHETIC_SIDE_VERTICES), dtype=np.float64)
    centre: float = SYNTHETIC_SIDE_VERTICES / 2
    blob: np.ndarray = BLOB_PEAK_WORLD * np.exp(-((rows - centre) ** 2 + (columns - centre) ** 2)
                                                / (2 * BLOB_SIGMA_VERTICES ** 2))
    ripples: np.ndarray = RIPPLE_AMPLITUDE_WORLD * np.sin(2 * np.pi * columns / RIPPLE_PERIOD_VERTICES)
    blob_kurtosis: float = census.measure_relief_blob_kurtosis(cast(MapDocument, synthetic_document(blob)))
    ripple_kurtosis: float = census.measure_relief_blob_kurtosis(cast(MapDocument, synthetic_document(ripples)))
    assert blob_kurtosis > census.RELIEF_BLOB_KURTOSIS_MAX > ripple_kurtosis
    flat: np.ndarray = np.zeros_like(blob)
    assert census.measure_relief_blob_kurtosis(cast(MapDocument, synthetic_document(flat))) == 0.0


def test_texture_edge_contrast_is_the_mean_neighbour_luminance_step(monkeypatch: pytest.MonkeyPatch) -> None:
    shape: tuple[int, int] = (SYNTHETIC_SIDE_VERTICES, SYNTHETIC_SIDE_VERTICES)
    grey: np.ndarray = np.array([[DARK_LUMINANCE] * 3, [PALE_LUMINANCE] * 3])
    monkeypatch.setattr(sites, "read_plate_colours", lambda *_: grey)
    # The synthetic document has no field view to read hole flags from, and none of its slots is a hole.
    monkeypatch.setattr(paint_profile, "exclude_terrain_holes", lambda _document, region: region)
    checker: np.ndarray = (np.indices(shape).sum(axis=0) % 2).astype(np.uint8)
    flat: np.ndarray = np.zeros(shape)
    contrast: float | None = census.measure_texture_edge_contrast(
        cast(MapDocument, synthetic_document(flat, checker)), cast(GameData, None))
    assert contrast == pytest.approx(PALE_LUMINANCE - DARK_LUMINANCE)
    uniform: float | None = census.measure_texture_edge_contrast(
        cast(MapDocument, synthetic_document(flat, np.zeros(shape, np.uint8))), cast(GameData, None))
    assert uniform == 0.0
    monkeypatch.setattr(sites, "read_plate_colours", lambda *_: np.full((2, 3), np.nan))
    assert census.measure_texture_edge_contrast(
        cast(MapDocument, synthetic_document(flat, checker)), cast(GameData, None)) is None


def tone_row(edge_contrast: float, blob_kurtosis: float) -> census.CensusRow:
    row: census.CensusRow = planet_row()
    row["terrain"].update(texture_edge_contrast=edge_contrast, relief_blob_kurtosis=blob_kurtosis)
    return row


def far_metrics(result: census.CensusComparison) -> set[str]:
    return {item["metric"] for item in result["far_outside_iqr"]}


def test_round_28_desert_departs_from_tatooine_on_tone_and_blobs() -> None:
    reference: census.CensusRow = tone_row(TATOOINE_EDGE_CONTRAST, TATOOINE_BLOB_KURTOSIS)
    current: census.CensusRow = deepcopy(tone_row(DESERT_SESSION_EDGE_CONTRAST, DESERT_SESSION_BLOB_KURTOSIS))
    current.update(source="document", map="unsaved")
    result: census.CensusComparison = census.compare_rows(current, [reference], {})
    assert {"texture_edge_contrast", "relief_blob_kurtosis"} <= far_metrics(result)
    contrast: census.MetricComparison = result["metrics"]["texture_edge_contrast"]
    assert contrast["reference_map"] == REFERENCE_PATH
    assert contrast["reference_minimum_allowed"] == pytest.approx(
        TATOOINE_EDGE_CONTRAST * census.TEXTURE_EDGE_CONTRAST_MIN_REFERENCE_RATIO)
    hint: str = next(item["hint"] for item in result["far_outside_iqr"] if item["metric"] == "relief_blob_kurtosis")
    assert "shape_landform ridges" in hint


def test_shipped_reference_compared_with_itself_stays_clean() -> None:
    reference: census.CensusRow = tone_row(TATOOINE_EDGE_CONTRAST, TATOOINE_BLOB_KURTOSIS)
    result: census.CensusComparison = census.compare_rows(deepcopy(reference), [reference], {})
    assert not {"texture_edge_contrast", "relief_blob_kurtosis"} & far_metrics(result)
    assert result["metrics"]["relief_blob_kurtosis"]["verdict"] == "within"


def test_without_a_reference_only_the_blob_cap_judges() -> None:
    current: census.CensusRow = tone_row(DESERT_SESSION_EDGE_CONTRAST, HYPORI_BLOB_KURTOSIS)
    current.update(planet="Unknown", source="document")
    result: census.CensusComparison = census.compare_rows(current, [], {})
    assert result["metrics"]["texture_edge_contrast"]["verdict"] == "descriptive"
    assert not far_metrics(result) & {"texture_edge_contrast", "relief_blob_kurtosis"}
    current["terrain"]["relief_blob_kurtosis"] = census.RELIEF_BLOB_KURTOSIS_MAX + 1
    assert "relief_blob_kurtosis" in far_metrics(census.compare_rows(current, [], {}))


def test_copy_environment_selects_the_reference_current_environment(tmp_path: Path) -> None:
    source: MapDocument = MapDocument.new("land")
    source.add_environment()
    source.select_environment(REFERENCE_ENVIRONMENT_INDEX)
    reference_name: str | None = read_current_environment_name(source)
    reference: Path = tmp_path / "reference.ted"
    reference.write_bytes(source.preview_bytes)
    document: MapDocument = MapDocument.new("land")
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    before: bytes = document.preview_bytes
    result: ToolResult = run_tool(context, "copy_environment", {"reference_map": str(reference)})
    assert document.current_environment() == REFERENCE_ENVIRONMENT_INDEX
    assert result.data["current_environment_name"] == reference_name
    assert f"current environment {REFERENCE_ENVIRONMENT_INDEX}" in result.summary
    assert document.history.entries() == (("Agent: Copy environment",), ())
    assert document.undo() and document.preview_bytes == before
    # The same set with a different selection still copies the selection.
    document.load_environment_set(source.export_environment_set())
    assert run_tool(context, "copy_environment", {"reference_map": str(reference)}).data["changed"]
    assert document.current_environment() == REFERENCE_ENVIRONMENT_INDEX


def test_new_land_map_says_its_preset_is_a_placeholder() -> None:
    table: SessionTable = SessionTable(GameFolders)
    result: ToolResult = new_land_map(table, {"mode": "background", "width_patches": 1, "height_patches": 1})
    assert ENVIRONMENT_PLACEHOLDER_NOTE in result.summary
    assert result.data["environment_note"] == ENVIRONMENT_PLACEHOLDER_NOTE
    table.close(str(result.data["session"]))


def test_overview_corridor_depths_come_from_the_terrain_measurement(monkeypatch: pytest.MonkeyPatch) -> None:
    document: MapDocument = MapDocument.new("land", patches="1x1")
    assert measure_carved_corridor_depths(document) == ()
    monkeypatch.setattr(tools_terrain, "measure_carved_corridor_depths",
                        lambda _: [tools_terrain.CorridorDepth(*SHALLOW_CANYON)])
    assert measure_carved_corridor_depths(document) == (CarvedCorridorDepth(*SHALLOW_CANYON),)


def test_look_strip_names_environment_tone_blobs_and_depths() -> None:
    metrics: OverviewMetrics = OverviewMetrics(None, None, None, 0, 0, environment_name=REFERENCE_ENVIRONMENT_NAME,
        texture_edge_contrast=TATOOINE_EDGE_CONTRAST, relief_blob_kurtosis=TATOOINE_BLOB_KURTOSIS,
        carved_corridor_depth_world_units=(CarvedCorridorDepth(*SHALLOW_CANYON),))
    line: str = describe_look(metrics)
    assert REFERENCE_ENVIRONMENT_NAME in line and "0.0271" in line and "5.5" in line
    assert "Canyon 1 43 deep x 520 wide" in line
    uncarved: OverviewMetrics = OverviewMetrics(None, None, None, 0, 0)
    assert describe_look(uncarved).endswith("carved corridor depth none")


@pytest.mark.parametrize(("corridor", "is_refused"), [
    (SHALLOW_CANYON, True), (DEEP_CANYON, False), (NARROW_SHALLOW_RIVER, False)])
def test_overview_cannot_pass_a_shallow_wide_canyon(
    session: BackgroundSession, monkeypatch: pytest.MonkeyPatch, corridor: tuple[str, float, float], is_refused: bool,
) -> None:
    monkeypatch.setattr(tools_terrain, "measure_carved_corridor_depths",
                        lambda _: [tools_terrain.CorridorDepth(*corridor)])
    rows: list[dict[str, object]] = review_rows()
    rows[0]["view_label"] = "whole playable area (top)"
    if not is_refused:
        session.call("record_review", {"rows": rows})
        return
    with pytest.raises(AgentToolError, match="43 deep x 520 wide.*Record the defect: straight canyon segment"):
        session.call("record_review", {"rows": rows})
    honest: list[dict[str, object]] = review_rows(LOW_SCORE, "straight canyon segment")
    honest[0]["view_label"] = "whole playable area (top)"
    session.call("record_review", {"rows": honest})


@pytest.mark.parametrize(("water_depth_world", "is_refused"), [(WET_RIVER_WATER_DEPTH_WORLD, False),
                                                                (SHALLOW_RIVER_WATER_DEPTH_WORLD, True)])
def test_wide_river_not_judged_as_canyon(
    session: BackgroundSession, monkeypatch: pytest.MonkeyPatch, water_depth_world: float, is_refused: bool,
) -> None:
    """a wet River's depth is fixed by its water, so one wider than the canyon rule's 300 is judged
    by its water depth against the learned pond depth, not refused as a shallow canyon."""
    river: tools_terrain.CorridorDepth = tools_terrain.CorridorDepth(
        *WIDE_WET_RIVER, is_wet_river=True, water_depth_world_units=water_depth_world)
    monkeypatch.setattr(tools_terrain, "measure_carved_corridor_depths", lambda _: [river])
    monkeypatch.setattr(tools_water, "read_learned_pond_depth_world", lambda _context: LEARNED_POND_DEPTH_WORLD)
    rows: list[dict[str, object]] = review_rows()
    rows[0]["view_label"] = "whole playable area (top)"
    if not is_refused:
        session.call("record_review", {"rows": rows})
        return
    with pytest.raises(AgentToolError, match="River 1 water 4.0 deep"):
        session.call("record_review", {"rows": rows})


@pytest.fixture
def natural_paint_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AgentContext:
    monkeypatch.setattr(tools_paint, "is_natural_planet", lambda _: True)
    flat: np.ndarray = np.zeros((PAINT_MAP_SIDE_VERTICES, PAINT_MAP_SIDE_VERTICES), np.int16)
    document: MapDocument = generator_map(tmp_path, heights=flat)
    return AgentContext(document, None, headless.provider_for(document, None))


def test_natural_slope_rule_blend_is_clamped_with_a_warning(natural_paint_context: AgentContext) -> None:
    rule: dict[str, object] = {"texture": "rock", "slope_min": 0.0, "blend": WIDE_BLEND_WORLD}
    result: ToolResult = run_tool(natural_paint_context, "auto_paint", {"rules": [rule]})
    assert "NATURAL_RULE_MAX_BLEND_WORLD" in str(result.warning)
    clamped: tuple[tuple[PaintRule, ...], list[str]] = tools_paint.clamp_natural_rule_blends(
        natural_paint_context.document, (tools_paint._rule(rule),))
    assert clamped[0][0].blend == tools_paint.NATURAL_RULE_MAX_BLEND_WORLD
    texture_only: dict[str, object] = {"texture": "rock", "blend": WIDE_BLEND_WORLD}
    assert tools_paint.clamp_natural_rule_blends(natural_paint_context.document, (tools_paint._rule(texture_only),))[1] == []


def test_height_bands_on_gentle_ground_warn_of_contour_lines(natural_paint_context: AgentContext) -> None:
    result: ToolResult = run_tool(natural_paint_context, "auto_paint",
                                  {"rules": [{"texture": "sand", "height_max": 10.0}]})
    assert "contour lines" in str(result.warning)


def test_strong_natural_mottle_warns_once_per_session(natural_paint_context: AgentContext) -> None:
    arguments: dict[str, object] = {"mottle": {"slots": [0, 2], "strength": STRONG_MOTTLE_RATIO}}
    assert "MOTTLE_MAX_NATURAL_STRENGTH_RATIO" in str(run_tool(natural_paint_context, "auto_paint", arguments).warning)
    assert "MOTTLE_MAX_NATURAL_STRENGTH_RATIO" not in str(run_tool(natural_paint_context, "auto_paint", arguments).warning)


def test_unknown_planet_keeps_wide_blends(tmp_path: Path) -> None:
    document: MapDocument = generator_map(tmp_path)
    assert not tools_paint.is_natural_planet(document)
    rule: dict[str, object] = {"texture": "rock", "slope_min": 0.0, "blend": WIDE_BLEND_WORLD}
    assert tools_paint.clamp_natural_rule_blends(document, (tools_paint._rule(rule),))[1] == []
