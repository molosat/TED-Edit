"""Agent-only base plate geometry, wear, paint protection and census regressions.
Fixtures isolate document history, profile caches and game reads from the real editor."""
from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
import pytest

from tededit import gameplay, generators, headless, masking
from tededit.agent.authoring import district, sites
from tededit.agent import AgentContext, ToolResult, run_tool
from tededit.agent import census, playability, reference, regularity, tools_paint, tools_sites
from tededit.document import MapDocument
from test_agent_compare_census import make_row
from test_agent_paint import carve_road, paint_context as paint_context
from test_agent_sites import site_context as site_context, stock_game as stock_game

PROTECTED_POLYGON: list[list[float]] = [[80.0, 80.0], [160.0, 80.0], [160.0, 160.0], [80.0, 160.0]]
PAINT_POLYGON: list[list[float]] = [[0.0, 0.0], [600.0, 0.0], [600.0, 600.0], [0.0, 600.0]]
PLATE_CENTRE: sites.Point = (700.0, 700.0)
SHARE_TOLERANCE_RATIO = 0.09
# A disc measures 1.0; the smoothed W8 plate keeps its lobes and wear above this.
MIN_OUTLINE_IRREGULARITY_RATIO = 1.08
TEST_SEED = 7
# The offset structures below reach about 690 world units; the capped plate needs this radius to hold them.
OFFSET_STRUCTURES_RADIUS_WORLD = 600.0
# Deliberately lift the test clearing above the existing road to exercise its height hold and falloff.
CLEARING_TEST_HEIGHT_WORLD = 50.0
CLEARING_TEST_FALLOFF_WORLD = 100.0


def test_level_site_keeps_graded_road_heights_and_slopes(paint_context: AgentContext) -> None:
    document: MapDocument = paint_context.document
    carve_road(paint_context)
    roads: np.ndarray = census.rasterize_path_corridors(document)
    original: np.ndarray = document.heights.copy()
    slope_before: float | None = playability.measure_route_max_slope_degrees(document)
    outline: district.Polygon = tuple(tuple(point) for point in PAINT_POLYGON)
    with document.agent_step("Level clearing beside road"):
        tools_sites._level_site(paint_context, outline,
                                tools_sites.ClearingLevel(CLEARING_TEST_HEIGHT_WORLD, CLEARING_TEST_FALLOFF_WORLD),
                                TEST_SEED)
    np.testing.assert_array_equal(document.heights[roads], original[roads])
    assert np.any(document.heights[~roads] != original[~roads])
    assert playability.measure_route_max_slope_degrees(document) == slope_before
    assert document.undo()
    np.testing.assert_array_equal(document.heights, original)


def test_plate_follows_offset_structures_and_has_irregular_outline() -> None:
    footprints: tuple[district.Polygon, ...] = (
        district.rectangle(PLATE_CENTRE, 0.0, (180.0, 220.0, -90.0, -110.0)),
        district.rectangle((1050.0, 850.0), 35.0, (300.0, 280.0, -150.0, -140.0)),
        district.rectangle((450.0, 1100.0), 0.0, (40.0, 40.0, -20.0, -20.0)),
    )
    assert sites.measure_structure_overreach_world(PLATE_CENTRE, footprints, tools_sites.DEFAULT_BASE_RADIUS_WORLD) > 0.0
    assert sites.measure_structure_overreach_world(PLATE_CENTRE, footprints, OFFSET_STRUCTURES_RADIUS_WORLD) == 0.0
    outline: district.Polygon = sites.plan_base_plate_outline(PLATE_CENTRE, footprints, OFFSET_STRUCTURES_RADIUS_WORLD, TEST_SEED)
    assert sites.measure_outline_straight_share_ratio(outline) < sites.PLATE_SQUARE_MIN_STRAIGHT_SHARE_RATIO
    assert all(district.contains_point(outline, point) for polygon in footprints for point in polygon)
    points: np.ndarray = np.asarray(outline)
    perimeter_world: float = float(np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1).sum())
    area_world: float = abs(float(np.sum(points[:, 0] * np.roll(points[:, 1], -1) - points[:, 1] * np.roll(points[:, 0], -1)))) * district.HALF_RATIO
    assert perimeter_world / math.sqrt(sites.EQUAL_AREA_CIRCLE_PERIMETER_FACTOR * math.pi * area_world) > MIN_OUTLINE_IRREGULARITY_RATIO
    tracks: tuple[district.Polygon, ...] = sites.plan_wheel_tracks(PLATE_CENTRE, outline, (0.0, 120.0, 240.0))
    assert len(tracks) == sites.EXIT_COUNT
    assert all(any(not district.contains_point(outline, point) for point in track) for track in tracks)


def test_worn_plate_share_warning_and_single_step_undo(site_context: AgentContext,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    document: MapDocument = site_context.document
    before: bytes = document.preview_bytes
    before_sidecar: object = document.sidecar
    before_steps: int = len(document.history.entries()[0])
    colours: np.ndarray = np.zeros((len(document.layer_names), sites.PLATE_RGB_CHANNEL_COUNT))
    colours[1] = 0.5
    colours[2] = 1.0
    def read_colours(names: tuple[str, ...], data: object) -> np.ndarray:
        return colours

    monkeypatch.setattr(sites, "read_plate_colours", read_colours)
    result: ToolResult = run_tool(site_context, "build_base_site", {
        "team": 0, "pad_slot": 0, "fringe_slot": 1, "road_slot": 2,
        "dressing_count": 0, "preserve_pad_slot": True, "planet": "Tatooine", "seed": TEST_SEED})
    assert "below shipped minimum" in result.warning
    assert result.data["pad_slot_used"] == 0
    assert "preserve_pad_slot" in result.data["pad_slot_reason"]
    assert result.data["pad_contrast"] == 0.0
    assert tools_paint.protected_plate_mask(document).any()
    outline: district.Polygon = tuple(tuple(point) for point in result.data["clearing_outline"])
    area: np.ndarray = masking.polygon_plane(outline, document.layers.shape)
    # Existing slot 0 is also the pad here; use fringe's complementary calibrated share.
    assert float(np.mean(document.layers[area] == 1)) <= tools_sites.PLATE_FRINGE_SHARE_RATIO + SHARE_TOLERANCE_RATIO
    assert len(document.history.entries()[0]) == before_steps + 1
    assert document.undo()
    assert document.preview_bytes == before and document.sidecar == before_sidecar
    assert not tools_paint.protected_plate_mask(document).any()
    assert document.redo()
    assert tools_paint.protected_plate_mask(document).any()


def test_distinct_pad_and_fringe_keep_calibrated_worn_shares(site_context: AgentContext) -> None:
    result: ToolResult = run_tool(site_context, "build_base_site", {"team": 0, "pad_slot": 1,
        "fringe_slot": 2, "road_slot": 0, "dressing_count": 0, "planet": "Tatooine", "seed": TEST_SEED})
    outline: district.Polygon = tuple(tuple(point) for point in result.data["clearing_outline"])
    area: np.ndarray = masking.polygon_plane(outline, site_context.document.layers.shape)
    assert np.mean(site_context.document.layers[area] == result.data["pad_slot_used"]) >= sites.PLATE_SOLID_CORE_SHARE_RATIO
    core: np.ndarray = sites.plate_core_mask(outline, area.shape)
    assert np.all(site_context.document.layers[core] == result.data["pad_slot_used"])
    assert np.mean(site_context.document.layers[area] == 2) <= tools_sites.PLATE_FRINGE_SHARE_RATIO + SHARE_TOLERANCE_RATIO


@pytest.mark.parametrize("tool", ["paint_texture", "auto_paint"])
@pytest.mark.parametrize("area_key", [tools_paint.BASE_PLATE_AREAS_KEY, regularity.DISTRICT_ROUTE_AREAS_KEY])
def test_paint_preserves_recorded_areas_and_override_undoes(paint_context: AgentContext,
                                                          tool: str, area_key: str) -> None:
    document: MapDocument = paint_context.document
    with document.agent_step("Record generated plate"):
        document.set_sidecar(replace(document.sidecar, extra=((area_key, json.dumps([PROTECTED_POLYGON])),)),
                             label="Record generated plate")
    protected: np.ndarray = tools_paint.protected_plate_mask(document)
    before: np.ndarray = document.layers.copy()
    arguments: dict[str, object] = {"polygon": PAINT_POLYGON}
    if tool == "paint_texture":
        arguments.update(slot=2, edge_roughness=0.0)
    else:
        arguments.update(rules=[{"texture": "sand"}], band_jitter=0.0)
    result: ToolResult = run_tool(paint_context, tool, arguments)
    assert result.data["protected_vertices_skipped"] == int(protected.sum())
    np.testing.assert_array_equal(document.layers[protected], before[protected])
    assert np.any(document.layers[~protected] != before[~protected])
    after_default: bytes = document.preview_bytes
    steps_before: int = len(document.history.entries()[0])
    result = run_tool(paint_context, tool, {**arguments, "include_protected": True})
    assert result.data["protected_vertices_skipped"] == 0
    assert np.all(document.layers[protected] == 2)
    assert len(document.history.entries()[0]) == steps_before + 1
    assert document.undo() and document.preview_bytes == after_default


def test_compute_auto_paint_keeps_protection_in_worker_preview(paint_context: AgentContext) -> None:
    document: MapDocument = paint_context.document
    with document.agent_step("Record base plate"):
        tools_paint.record_base_plate_area(document, tuple(tuple(point) for point in PROTECTED_POLYGON))
    protected: np.ndarray = tools_paint.protected_plate_mask(document)
    before: np.ndarray = document.layers.copy()
    preview: generators.PaintPreview = tools_paint.compute_auto_paint(paint_context, {"rules": [{"texture": "sand"}]})
    np.testing.assert_array_equal(document.layers, before)
    np.testing.assert_array_equal(preview.layers[protected], before[protected])
    assert preview.protected_vertices_skipped == int(protected.sum())


def test_mottle_only_auto_paint_preserves_plate_and_override_matches_full_preview(paint_context: AgentContext) -> None:
    document: MapDocument = paint_context.document
    with document.agent_step("Record base plate"):
        tools_paint.record_base_plate_area(document, tuple(tuple(point) for point in PROTECTED_POLYGON))
    protected: np.ndarray = tools_paint.protected_plate_mask(document)
    before: np.ndarray = document.layers.copy()
    arguments: dict[str, object] = {"mottle": {"slots": [0, 1, 2], "strength": 0.5}, "seed": TEST_SEED}
    expected: generators.PaintPreview = tools_paint.compute_auto_paint(paint_context, {**arguments, "include_protected": True})
    result: ToolResult = run_tool(paint_context, "auto_paint", arguments)
    assert result.data["protected_vertices_skipped"] == int(protected.sum())
    np.testing.assert_array_equal(document.layers[protected], before[protected])
    run_tool(paint_context, "auto_paint", {**arguments, "include_protected": True})
    np.testing.assert_array_equal(document.layers, expected.layers)


def test_base_plate_area_and_material_survive_save_reopen(site_context: AgentContext, tmp_path: Path) -> None:
    document: MapDocument = site_context.document
    run_tool(site_context, "build_base_site", {"team": 0, "pad_slot": 1, "fringe_slot": 2,
        "planet": "Tatooine", "dressing_count": 0, "seed": TEST_SEED})
    before: np.ndarray = tools_paint.protected_plate_mask(document)
    contrast: float | None = census.measure_base_plate_contrast(document, site_context.provider)
    target: Path = tmp_path / "plate-copy.ted"
    document.save_copy(target)
    reopened: MapDocument = MapDocument.open(target, persist_cache=False)
    assert reopened.sidecar.extra == document.sidecar.extra
    np.testing.assert_array_equal(tools_paint.protected_plate_mask(reopened), before)
    assert census.measure_base_plate_contrast(reopened, headless.provider_for(reopened, site_context.game)) == contrast


def test_base_plate_census_detects_paint_out_and_means_team_bases(site_context: AgentContext,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    run_tool(site_context, "build_base_site", {"team": 0, "pad_slot": 1, "fringe_slot": 2,
        "planet": "Tatooine", "dressing_count": 0, "seed": TEST_SEED})
    contrast: float | None = census.measure_base_plate_contrast(site_context.document, site_context.provider)
    assert contrast is not None and contrast > 0.0
    starts: tuple[gameplay.StartMarkers, ...] = gameplay.start_markers(site_context.document)

    def first_team_markers(document: MapDocument) -> tuple[gameplay.StartMarkers, ...]:
        return starts[:1]

    with monkeypatch.context() as patch:
        patch.setattr(gameplay, "start_markers", first_team_markers)
        single_base_contrast: float | None = census.measure_base_plate_contrast(site_context.document, site_context.provider)
    assert single_base_contrast is not None
    # Team 1 has no structure or build pad yet, so only team 0's plate is measured.
    assert contrast == pytest.approx(single_base_contrast)
    run_tool(site_context, "paint_texture", {"slot": 0, "centre": [1600.0, 1600.0],
        "radius": 5000.0, "include_protected": True})
    assert census.measure_base_plate_contrast(site_context.document, site_context.provider) == 0.0
    run_tool(site_context, "paint_texture", {"slot": 2, "centre": list(PLATE_CENTRE),
        "radius": 120.0, "include_protected": True})
    assert np.any(site_context.document.layers == 2)
    assert census.measure_base_plate_contrast(site_context.document, site_context.provider) == 0.0
    # Peers on another planet leave no planet reference, so the pool alone judges.
    peers: list[census.CensusRow] = [make_row(planet="Snow", base_plate_contrast=contrast)
                                     for _ in range(census.MIN_COMPARISON_MAPS)]
    comparison: census.CensusComparison = census.compare_rows(make_row(base_plate_contrast=0.0), peers, {})
    assert comparison["metrics"]["base_plate_contrast"]["verdict"] == "below"
    assert any(item["metric"] == "base_plate_contrast" for item in comparison["far_outside_iqr"])
    site_context.document.kind = "space"
    assert census.measure_base_plate_contrast(site_context.document, site_context.provider) is None


def test_all_shipped_team_bases_pass_the_plate_census_gate(stock_game: headless.Game) -> None:
    rows: list[census.CensusRow] = []
    for item in reference.list_reference_maps(stock_game.data, kind="land"):
        document: MapDocument = MapDocument.from_bytes(stock_game.data.read(item.map), persist_cache=False)
        contrast: float | None = census.measure_base_plate_contrast(document, headless.provider_for(document, stock_game))
        assert contrast is not None and contrast > 0.0, item.map
        rows.append(make_row(map=item.map, base_plate_contrast=contrast))
    assert rows
    for row in rows:
        comparison: census.CensusComparison = census.compare_rows(row, rows, {})
        assert comparison["metrics"]["base_plate_contrast"]["verdict"] == "within", row["map"]
