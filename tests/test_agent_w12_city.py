"""W12-city contracts: walled districts, reference urban modules, built-planet census rules, base clearings inside a
district and the district review view. Synthetic maps; shipped maps are read only."""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from editing_helpers import make_editable_map
from test_agent_district_calibration import paved_context as paved_context  # noqa: F401
from test_agent_bridge import bridge_context, model_data  # noqa: F401

from tededit import headless
from tededit.agent.authoring import district
from tededit.agent import AgentContext, AgentToolError, ToolResult, run_tool
from tededit.agent import census, compositions, reference, tools_district, tools_reference, tools_render, tools_sites
from tededit.agent.tools_review import ensure_review_state
from tededit.agent.views import CameraSpec
from tededit.document import MapDocument
from tededit.gamedata import find_game_roots

FACADE: district.ObjectType = district.ObjectType("FACADE_A", (90.0, 30.0, -45.0, -15.0), height_world=100.0)
WALL: district.ObjectType = district.ObjectType("WALL_A", (60.0, 10.0, -30.0, -5.0))
AREA: district.Polygon = ((0.0, 0.0), (2400.0, 0.0), (2400.0, 1600.0), (0.0, 1600.0))
SEED = 5
# A Mandalore-size map (311 vertices, 6200 world units) with a west-edge strip like an earlier run district.
MANDALORE_SIDE_VERTICES = 311
MANDALORE_PLAYABLE_WORLD = ((320.0, 320.0), (5900.0, 5900.0))
STRIP_AREA: list[list[float]] = [[320, 1000], [2840, 1000], [2840, 5580], [320, 5580]]
MANDALORE_FENCE_TYPES = ("Prop_Urban_Tunnel_B", "Prop_Urban_HalfWall_B", "Prop_Urban_HalfWall_C",
                         "Prop_Urban_Wall_B", "Prop_Urban_Wall_C")
MANDALORE_MAP = "DATA/ART/MAPS/_MP_LAND_MANDALORE.TED"
MANDALORE_CLASS_COUNTS = {"facade": 19, "halfwall": 136, "tunnel": 158, "wall": 49}
MANDALORE_DENSE_SHARE_RATIO = 0.078
DENSE_SHARE_TOLERANCE_RATIO = 0.001
REFERENCE_DENSITY_PER_HECTARE = 1.0
SMALL_CLEARING_RADIUS_WORLD = 100.0
LARGE_CLEARING_RADIUS_WORLD = 540.0
SIZE_PX = 32
# an earlier run #69 frontage arguments against the walled range near Mandalore's measured row spacing.
FRONTAGE_BLOCK_RANGE_WORLD = [650, 1000]
WALLED_BLOCK_RANGE_WORLD = [550, 900]
MIN_FENCE_PER_FACADE_RATIO = 10
CIRCLE_POINT_COUNT = 16
RGBA_CHANNELS = 4
DISTRICT_TEST_AREA: list[list[float]] = [[100.0, 100.0], [500.0, 100.0], [500.0, 300.0], [100.0, 300.0]]


@pytest.fixture(scope="module")
def stock_game() -> headless.Game:
    roots: list[Path] = find_game_roots()
    if not roots:
        pytest.skip("Stock game data is unavailable")
    return headless.load_game(roots[0])


def _generate(composition: str) -> district.Layout:
    return district.generate(AREA, (FACADE,), district.Settings(seed=SEED, composition=composition),
                             wall_types=(WALL,))


def test_walled_composition_fences_blocks_and_keeps_facades_on_the_spine() -> None:
    frontage: district.Layout = _generate(district.COMPOSITION_FRONTAGE)
    walled: district.Layout = _generate(district.COMPOSITION_WALLED)
    assert district.Settings().composition == district.COMPOSITION_FRONTAGE
    walls_frontage: int = sum(placed.role == "walls" for placed in frontage.placements)
    walls_walled: int = sum(placed.role == "walls" for placed in walled.placements)
    assert walls_walled > walls_frontage
    assert walled.spine_index is not None
    spine: district.Polygon = walled.streets[walled.spine_index]
    reach_world: float = (district.DEFAULT_STREET_WIDTH_WORLD + min(FACADE.footprint[:2])) * district.HALF_RATIO \
        + district.FACADE_SETBACK_WORLD + max(FACADE.footprint[:2])
    facades: list[district.Placement] = [placed for placed in walled.placements if placed.role == "buildings"]
    assert facades
    assert all(min(district.distance(placed.position, start, end) for start, end in zip(spine, spine[1:])) <= reach_world
               for placed in facades)


def test_unknown_composition_refuses() -> None:
    with pytest.raises(ValueError, match="composition must be one of"):
        _generate("terraced")


def test_walled_district_on_a_mandalore_size_map_moves_modules_toward_mandalore(tmp_path: Path,
                                                                               stock_game: headless.Game) -> None:
    counts: dict[str, dict[str, int]] = {}
    for composition, block_range in ((district.COMPOSITION_FRONTAGE, FRONTAGE_BLOCK_RANGE_WORLD),
                                     (district.COMPOSITION_WALLED, WALLED_BLOCK_RANGE_WORLD)):
        (tmp_path / composition).mkdir()
        document: MapDocument = make_editable_map(
            tmp_path / composition, np.zeros((MANDALORE_SIDE_VERTICES, MANDALORE_SIDE_VERTICES), dtype=np.int16),
            bounds=MANDALORE_PLAYABLE_WORLD)
        headless.attach_game(document, stock_game)
        context: AgentContext = AgentContext(document, stock_game, headless.provider_for(document, stock_game))
        result: ToolResult = run_tool(context, "build_district", {
            "area": STRIP_AREA, "composition": composition, "block_size_range": block_range, "seed": SEED,
            "wall_types": [{"type": name} for name in MANDALORE_FENCE_TYPES]})
        assert {"blocks_with_buildings", "buildings_per_hectare"} <= set(result.data["counts"])
        assert "increase block_size_range" not in result.data["hint"]
        assert not any("increase buildable depth" in warning for warning in result.data["warnings"])
        classes: dict[str, int] = {}
        for placed in document.objects:
            label: str | None = reference.classify_urban_module(context.provider.type_name(placed))
            if label is not None:
                classes[label] = classes.get(label, 0) + 1
        counts[composition] = classes
    frontage_total: int = sum(counts[district.COMPOSITION_FRONTAGE].values())
    walled_total: int = sum(counts[district.COMPOSITION_WALLED].values())
    mandalore_total: int = sum(MANDALORE_CLASS_COUNTS.values())
    assert abs(walled_total - mandalore_total) < abs(frontage_total - mandalore_total)
    walled: dict[str, int] = counts[district.COMPOSITION_WALLED]
    # Mandalore's city is fence modules with a handful of facades.
    assert walled.get("tunnel", 0) + walled.get("halfwall", 0) + walled.get("wall", 0) > walled.get("facade", 0) * MIN_FENCE_PER_FACADE_RATIO


def test_reference_profile_measures_mandalore_urban_modules(stock_game: headless.Game) -> None:
    profile: reference.ReferenceProfile = reference.profile_map(stock_game, MANDALORE_MAP)
    assert len(profile.urban_modules) == 1
    urban: reference.UrbanModules = profile.urban_modules[0]
    assert urban.class_counts == MANDALORE_CLASS_COUNTS
    assert urban.dense_cell_share_ratio == pytest.approx(MANDALORE_DENSE_SHARE_RATIO, abs=DENSE_SHARE_TOLERANCE_RATIO)
    assert urban.wall_row_spacing_world
    assert "urban_modules" in tools_reference.FIELD_DESCRIPTIONS


def _row(planet: str, basis: str, density: float | None, patch_contrast: float | None = None) -> dict[str, Any]:
    terrain: dict[str, float] = {} if patch_contrast is None else {"patch_tone_contrast": patch_contrast}
    return {"map": f"DATA/ART/MAPS/_MP_LAND_{planet.upper()}.TED", "planet": planet, "source": "shipped",
            "role": "skirmish", "kind": "land", "size_world_units": [6200.0, 6200.0], "terrain": terrain,
            "urban_modules_per_district_hectare": density, "urban_district_basis": basis}


def _metric(value: float) -> census.MetricComparison:
    return census.MetricComparison(value=value, p25=None, p50=None, p75=None, verdict="descriptive", comparison_count=0)


def test_thin_recorded_district_departs_from_the_reference_city() -> None:
    reference_row: dict[str, Any] = _row("Mandalore", census.URBAN_DISTRICT_BASIS_CITY_EXTENT, REFERENCE_DENSITY_PER_HECTARE)
    thin_value: float = REFERENCE_DENSITY_PER_HECTARE / census.REFERENCE_DEPARTURE_FACTOR_RATIO / 2
    current: dict[str, Any] = {**_row("Mandalore", census.URBAN_DISTRICT_BASIS_RECORDED, thin_value), "source": "document"}
    metrics: dict[str, census.MetricComparison] = {"urban_modules_per_district_hectare": _metric(thin_value)}
    departures: list[census.MetricDeparture] = []
    census._apply_built_planet_rules(current, [reference_row], None, metrics, departures)
    assert [item["metric"] for item in departures] == ["urban_modules_per_district_hectare"]
    assert departures[0]["verdict"] == "below"
    assert "never larger blocks" in departures[0]["hint"]
    # A map without a recorded district is judged by nothing: its own dense cells are its city.
    unrecorded: dict[str, Any] = {**current, "urban_district_basis": census.URBAN_DISTRICT_BASIS_CITY_EXTENT}
    departures.clear()
    census._apply_built_planet_rules(unrecorded, [reference_row], None, {"urban_modules_per_district_hectare": _metric(thin_value)}, departures)
    assert departures == []


def test_patch_tone_floor_applies_to_built_planets_only() -> None:
    blotchy_value: float = census.PATCH_MIN_TONE_STEP / 2
    for planet, expected in (("Mandalore", ["patch_tone_contrast"]), ("Tatooine", [])):
        departures: list[census.MetricDeparture] = []
        census._apply_built_planet_rules(_row(planet, census.URBAN_DISTRICT_BASIS_CITY_EXTENT, None, blotchy_value), [],
                                         None, {"patch_tone_contrast": _metric(blotchy_value)}, departures)
        assert [item["metric"] for item in departures] == expected


def test_base_clearing_inside_a_district_refuses_above_the_block_size(paved_context: AgentContext) -> None:  # noqa: F811
    run_tool(paved_context, "build_district", {
        "area": [list(point) for point in AREA], "building_types": [{"type": "PROP_C"}],
        "wall_types": [], "clutter_types": [], "landmark_types": [], "seed": SEED})
    record: compositions.CompositionRecord = compositions.read_compositions(paved_context.document)[-1]
    assert record["details"][tools_district.DISTRICT_MIN_BLOCK_SIZE_DETAIL] < LARGE_CLEARING_RADIUS_WORLD * tools_sites.DIAMETER_PER_RADIUS
    centre: district.Point = (1200.0, 800.0)
    large: SimpleNamespace = SimpleNamespace(radius_world=LARGE_CLEARING_RADIUS_WORLD,
                                             outline=_circle(centre, LARGE_CLEARING_RADIUS_WORLD))
    with pytest.raises(AgentToolError, match="yard block"):
        tools_sites._refuse_clearing_wider_than_district_block(paved_context.document, large)
    small: SimpleNamespace = SimpleNamespace(radius_world=SMALL_CLEARING_RADIUS_WORLD,
                                             outline=_circle(centre, SMALL_CLEARING_RADIUS_WORLD))
    tools_sites._refuse_clearing_wider_than_district_block(paved_context.document, small)
    removed: list[int] = tools_sites._find_district_objects_in_clearing(paved_context.document, small)
    assert set(removed) <= set(record["object_ids"])
    assert all(district.contains_point(small.outline, paved_context.document.object(object_id).position[:2])
               for object_id in removed)


def _circle(centre: district.Point, radius_world: float) -> district.Polygon:
    angles: np.ndarray = np.linspace(0.0, 2 * np.pi, CIRCLE_POINT_COUNT, endpoint=False)
    return tuple((centre[0] + radius_world * np.cos(angle), centre[1] + radius_world * np.sin(angle)) for angle in angles)


@dataclass
class _Overview:
    environment_name: str = "test"


def test_compare_views_adds_a_required_district_row(bridge_context: AgentContext, tmp_path: Path,  # noqa: F811
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    reference_path: Path = tmp_path / "reference.ted"
    reference_path.write_bytes(bridge_context.document.preview_bytes)
    extra: dict[str, str] = dict(bridge_context.document.sidecar.extra)
    record: dict[str, Any] = {"kind": "district", "owner": "", "area": DISTRICT_TEST_AREA, "object_ids": []}
    extra[compositions.COMPOSITIONS_KEY] = json.dumps([record])
    bridge_context.document.sidecar = replace(bridge_context.document.sidecar, extra=tuple(sorted(extra.items())))
    targets: list[tools_render.ReviewTarget] = [
        tools_render.ReviewTarget(tools_render.WHOLE_PLAYABLE_AREA_LABEL, (300.0, 300.0), "test target")]
    monkeypatch.setattr(tools_render, "default_game_targets", lambda *_: targets)
    monkeypatch.setattr(tools_render, "_capture_comparison_views", lambda *_: {})
    monkeypatch.setattr(tools_render, "measure_overview", lambda *_: _Overview())
    monkeypatch.setattr(tools_render, "_append_overview_strip", lambda image, *_: image)
    monkeypatch.setattr("tededit.agent.tools_reference.read_team_base_positions", lambda *_: None)
    cameras: list[CameraSpec] = []

    def capture(context: AgentContext, camera: CameraSpec, size_px: int, overlays: list[str],
                captured: tools_render.CaptureResult | None = None) -> tuple[np.ndarray, tools_render.RenderMetadata]:
        cameras.append(camera)
        return np.zeros((size_px, size_px, RGBA_CHANNELS), np.uint8), tools_render.RenderMetadata(
            "game-shader", camera.kind, size_px, [])

    monkeypatch.setattr(tools_render, "_render_camera", capture)
    result: ToolResult = tools_render.compare_views(bridge_context, {"reference_map": str(reference_path),
        "views": [{"view": "game", "size": SIZE_PX}]})
    labels: list[str] = [view["label"] for view in result.data["views"]]
    assert tools_render.DISTRICT_VIEW_LABEL in labels
    district_view: dict[str, Any] = result.data["views"][labels.index(tools_render.DISTRICT_VIEW_LABEL)]
    assert district_view["target"] == (300.0, 200.0)
    assert tools_render.DISTRICT_VIEW_LABEL in result.data["required_review_labels"]
    assert tools_render.DISTRICT_VIEW_LABEL in ensure_review_state(bridge_context.document).required_view_labels
