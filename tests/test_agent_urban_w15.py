"""W15-urban contracts: walled-district ramparts, crest facades, learned city share and edge contact, split urban
densities, rampart and water-bed census metrics, the reference district view and reference rock dressing.
Synthetic maps; shipped maps are read only."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from editing_helpers import make_editable_map
from test_agent_bridge import bridge_context, model_data  # noqa: F401

from tededit import headless, masking, shaping
from tededit.agent.authoring import district, ramparts
from tededit.agent import AgentContext, ToolResult, run_tool
from tededit.agent import census, compositions, playability, reference, tools_district, tools_render, tools_shelves
from tededit.agent.views import CameraSpec
from tededit.document import MapDocument
from tededit.gamedata import find_game_roots
from tededit.templates import TemplateChoice

TUNNEL: district.ObjectType = district.ObjectType("PROP_URBAN_TUNNEL_X", (60.0, 20.0, -30.0, -10.0))
HALFWALL: district.ObjectType = district.ObjectType("PROP_URBAN_HALFWALL_X", (60.0, 10.0, -30.0, -5.0))
CREST_FACADE: district.ObjectType = district.ObjectType("PROP_URBAN_BUILDFACADE_X", (95.0, 74.0, -47.5, -37.0))
STREET_FACADE: district.ObjectType = district.ObjectType("PROP_URBAN_BUILDFACADE_Y", (90.0, 30.0, -45.0, -15.0))
SQUARE_HOUSE: district.ObjectType = district.ObjectType("PROP_HOUSE_X", (60.0, 60.0, -30.0, -30.0))
WALL: district.ObjectType = district.ObjectType("PROP_URBAN_WALL_X", (80.0, 20.0, -40.0, -10.0))
GRID_SIDE_VERTICES = 41
# Shipped Dantooine's maple density, roughly, and a small reference count for the budget test.
MAPLES_PER_HECTARE = 0.0024
SHELF_TEST_MAPLES = 7.0
RAMPART_HEIGHT_WORLD = 150.0
RAMPART_WIDTH_WORLD = 200.0
FLOOR_WORLD = 40.0
DASH_HALF_LENGTH_WORLD = 200.0
MAP_SIDE_WORLD = 6200.0
SIZE_PX = 32
RGBA_CHANNELS = 4
REFERENCE_CITY_CENTRE: tuple[float, float] = (1300.0, 4544.0)
DISTRICT_TEST_AREA: list[list[float]] = [[100.0, 100.0], [500.0, 100.0], [500.0, 300.0], [100.0, 300.0]]
# Mandalore-size test map (311 vertices, 6200 world units); the corner district covers about the learned share.
MANDALORE_SIDE_VERTICES = 311
MANDALORE_PLAYABLE_WORLD = ((320.0, 320.0), (5900.0, 5900.0))
CORNER_AREA: list[list[float]] = [[320, 2240], [2900, 2240], [2900, 5900], [320, 5900]]
# A route corner to corner across the walled district, crossing both rampart axes.
CROSSING_ROUTE_POINTS: list[list[float]] = [[420.0, 2340.0], [1600.0, 4100.0], [2800.0, 5800.0]]
GATE_SLOPE_TOLERANCE_DEGREES = 5.0
# 37% of the map against three edges.
STRIP_AREA: list[list[float]] = [[320, 320], [2840, 320], [2840, 5900], [320, 5900]]
MANDALORE_MAP = "DATA/ART/MAPS/_MP_LAND_MANDALORE.TED"
MANDALORE_MODULE_TYPES = ("Prop_Urban_Tunnel_B", "Prop_Urban_HalfWall_B", "Prop_Urban_HalfWall_C",
                          "Prop_Urban_Wall_B", "Prop_Urban_Wall_C")
MANDALORE_CREST_FACADE = "PROP_URBAN_BUILDFACADE_D"
WALLED_BLOCK_RANGE_WORLD = [550, 900]
SEED = 5
# Mandalore measured by the u31 report: ramparts 150 tall and 200 wide, 24.6% of the map in its top-left corner.
MANDALORE_RAMPART_HEIGHT_WORLD = 150.0
MANDALORE_RAMPART_WIDTH_WORLD = 200.0
MANDALORE_DISTRICT_SHARE_RATIO = 0.246
MANDALORE_WATER_BED_SHARE = 0.090
# The arid layer replay's new map before dry references turned water off: its default table flooded low relief.
FLOODED_DESERT_WATER_BED_SHARE = 0.62
MANDALORE_PLAYABLE_DEVIATION_WORLD = 86.5
MANDALORE_FENCE_PER_HECTARE = 0.342
MEASURE_TOLERANCE_RATIO = 0.02
RAMPART_TOLERANCE_WORLD = 25.0


@pytest.fixture(scope="module")
def stock_game() -> headless.Game:
    roots: list[Path] = find_game_roots()
    if not roots:
        pytest.skip("Stock game data is unavailable")
    return headless.load_game(roots[0])


def test_square_buildfacade_is_a_crest_facade() -> None:
    assert district.is_crest_facade(CREST_FACADE)
    assert not district.is_crest_facade(STREET_FACADE)
    assert not district.is_crest_facade(SQUARE_HOUSE)
    assert district.is_tunnel(TUNNEL.name) and not district.is_tunnel(HALFWALL.name)


def _plan_test_city(layout: ramparts.RampartLayout = ramparts.MANDALORE_RAMPART_LAYOUT,
                    seed: int = SEED) -> ramparts.RampartCity:
    polygon: district.Polygon = tuple(tuple(point) for point in CORNER_AREA)
    modules: ramparts.RampartModules = ramparts.RampartModules((HALFWALL,), (WALL,), (CREST_FACADE,), (TUNNEL,))
    return ramparts.plan_rampart_city(polygon, layout, modules, RAMPART_WIDTH_WORLD, (), seed)


def test_rampart_city_runs_one_dashed_line_per_learned_axis() -> None:
    city: ramparts.RampartCity = _plan_test_city()
    directions: set[district.Point] = {dash.direction for dash in city.dashes}
    assert directions == set(ramparts.AXIS_DIRECTIONS)
    lengths_world: list[float] = [dash.half_length_world * 2 for dash in city.dashes]
    lower_world, upper_world = ramparts.MANDALORE_RAMPART_LAYOUT.dash_length_range_world
    # Only a line's last dash may be cut short by the line's end.
    assert sum(length > upper_world for length in lengths_world) == 0
    assert sum(length < lower_world for length in lengths_world) <= len(directions)
    labels: set[str] = {placed.type_name for placed in city.placements}
    assert labels == {HALFWALL.name, WALL.name, CREST_FACADE.name, TUNNEL.name}
    # No tunnel stands on a dash; every crest module does.
    for placed in city.placements:
        centre: np.ndarray = np.mean(np.asarray(placed.footprint), axis=0)
        is_on_dash: bool = ramparts._is_on_dash(centre, list(city.dashes), RAMPART_WIDTH_WORLD)
        assert is_on_dash != district.is_tunnel(placed.type_name)


def test_rampart_city_is_a_new_layout_each_seed() -> None:
    first: ramparts.RampartCity = _plan_test_city(seed=SEED)
    second: ramparts.RampartCity = _plan_test_city(seed=SEED + 1)
    assert [dash.centre for dash in first.dashes] != [dash.centre for dash in second.dashes]
    assert _plan_test_city(seed=SEED) == first


def test_rampart_city_follows_learned_line_counts() -> None:
    layout: ramparts.RampartLayout = replace(ramparts.MANDALORE_RAMPART_LAYOUT, line_counts=(2, 0))
    city: ramparts.RampartCity = _plan_test_city(layout)
    assert {dash.direction for dash in city.dashes} == {ramparts.AXIS_DIRECTIONS[0]}
    assert len({round(dash.centre[1]) for dash in city.dashes}) == 2


def _cell(point: district.Point) -> tuple[int, int]:
    return round(point[1] / shaping.CELL), round(point[0] / shaping.CELL)


def test_rampart_window_raises_dashes_with_crisp_ends_and_keeps_gaps_at_floor() -> None:
    dash: ramparts.RampartDash = ramparts.RampartDash((300.0, 400.0), (1.0, 0.0), DASH_HALF_LENGTH_WORLD)
    city: ramparts.RampartCity = ramparts.RampartCity((dash,), ())
    area_plane: np.ndarray = np.zeros((GRID_SIDE_VERTICES, GRID_SIDE_VERTICES), dtype=bool)
    area_plane[:, :GRID_SIDE_VERTICES - 1] = True
    window: shaping.Window | None = ramparts.plan_rampart_window(
        city, area_plane, FLOOR_WORLD, RAMPART_HEIGHT_WORLD, RAMPART_WIDTH_WORLD)
    assert window is not None
    weight: np.ndarray = np.zeros(area_plane.shape)
    weight[window.rows, window.cols] = window.weight
    assert np.all(window.target == FLOOR_WORLD + RAMPART_HEIGHT_WORLD)
    end_world: float = dash.centre[0] + DASH_HALF_LENGTH_WORLD
    assert weight[_cell(dash.centre)] == 1.0
    assert weight[_cell((end_world - shaping.CELL, dash.centre[1]))] == 1.0
    # One cell past the dash end the ground is back at the floor: the end is a sheer cut, not a slope.
    assert weight[_cell((end_world + shaping.CELL, dash.centre[1]))] == 0.0
    assert not weight[:, GRID_SIDE_VERTICES - 1].any()
    # The crest is RAMPART_WIDTH_WORLD across at half height, measured as the reference measures Mandalore.
    heights: np.ndarray = FLOOR_WORLD + weight * RAMPART_HEIGHT_WORLD
    floor_point: district.Point = (end_world + 2 * shaping.CELL, dash.centre[1])
    measured: tuple[float, float | None] = reference.measure_ramparts(heights, [_cell(dash.centre)], [_cell(floor_point)])
    assert measured[0] == pytest.approx(RAMPART_HEIGHT_WORLD)
    assert measured[1] == pytest.approx(RAMPART_WIDTH_WORLD, abs=shaping.CELL)


def test_rampart_window_is_none_without_dashes_or_height() -> None:
    area_plane: np.ndarray = np.ones((GRID_SIDE_VERTICES, GRID_SIDE_VERTICES), dtype=bool)
    empty: ramparts.RampartCity = ramparts.RampartCity((), ())
    assert ramparts.plan_rampart_window(empty, area_plane, FLOOR_WORLD, RAMPART_HEIGHT_WORLD, RAMPART_WIDTH_WORLD) is None
    dash: ramparts.RampartDash = ramparts.RampartDash((200.0, 200.0), (1.0, 0.0), DASH_HALF_LENGTH_WORLD)
    flat: ramparts.RampartCity = ramparts.RampartCity((dash,), ())
    assert ramparts.plan_rampart_window(flat, area_plane, FLOOR_WORLD, 0.0, RAMPART_WIDTH_WORLD) is None


def test_edge_contact_names_corner_edge_band_and_interior() -> None:
    size: tuple[float, float] = (MAP_SIDE_WORLD, MAP_SIDE_WORLD)
    corner: tuple[str, ...] = reference.find_touched_edges(np.array((17.0, 2248.0)), np.array((2420.0, 6183.0)), size)
    assert corner == ("left", "top")
    assert reference.classify_edge_contact(corner) == reference.URBAN_EDGE_CONTACT_CORNER
    assert reference.classify_edge_contact(("left", "right")) == reference.URBAN_EDGE_CONTACT_EDGE_BAND
    assert reference.classify_edge_contact(("left", "bottom", "top")) == reference.URBAN_EDGE_CONTACT_EDGE_BAND
    assert reference.classify_edge_contact(()) == reference.URBAN_EDGE_CONTACT_INTERIOR


def _metric(value: float) -> census.MetricComparison:
    return census.MetricComparison(value=value, p25=None, p50=None, p75=None, verdict="descriptive", comparison_count=0)


def _city_row(source: str, basis: str, **values: float) -> dict[str, Any]:
    return {"map": MANDALORE_MAP, "planet": "Mandalore", "source": source, "role": "skirmish", "kind": "land",
            "size_world_units": [MAP_SIDE_WORLD, MAP_SIDE_WORLD], "terrain": {}, "urban_district_basis": basis, **values}


def test_walls_only_plate_departs_on_buildings_and_ramparts() -> None:
    reference_values: dict[str, float] = {
        "urban_modules_per_district_hectare": 0.361, "urban_fence_modules_per_district_hectare": 0.342,
        "urban_building_modules_per_district_hectare": 0.019, "rampart_height_world": MANDALORE_RAMPART_HEIGHT_WORLD}
    plate_values: dict[str, float] = {
        "urban_modules_per_district_hectare": 0.34, "urban_fence_modules_per_district_hectare": 0.34,
        "urban_building_modules_per_district_hectare": 0.0, "rampart_height_world": 0.0}
    reference_row: dict[str, Any] = _city_row("shipped", census.URBAN_DISTRICT_BASIS_CITY_EXTENT, **reference_values)
    current: dict[str, Any] = _city_row("document", census.URBAN_DISTRICT_BASIS_RECORDED, **plate_values)
    metrics: dict[str, census.MetricComparison] = {name: _metric(value) for name, value in plate_values.items()}
    departures: list[census.MetricDeparture] = []
    census._apply_built_planet_rules(current, [reference_row], None, metrics, departures)
    assert sorted(item["metric"] for item in departures) == [
        "rampart_height_world", "urban_building_modules_per_district_hectare"]
    assert metrics["urban_modules_per_district_hectare"]["verdict"] == "within"
    assert all(item["verdict"] == "below" for item in departures)
    assert "rampart_height" in next(item["hint"] for item in departures if item["metric"] == "rampart_height_world")


def test_rampart_height_is_not_judged_against_a_flat_reference_city() -> None:
    reference_row: dict[str, Any] = _city_row("shipped", census.URBAN_DISTRICT_BASIS_CITY_EXTENT, rampart_height_world=0.0)
    current: dict[str, Any] = _city_row("document", census.URBAN_DISTRICT_BASIS_CITY_EXTENT, rampart_height_world=0.0)
    departures: list[census.MetricDeparture] = []
    census._apply_built_planet_rules(current, [reference_row], None, {"rampart_height_world": _metric(0.0)}, departures)
    assert departures == []


@pytest.mark.parametrize(("reference_share", "value", "expected"), [
    (MANDALORE_WATER_BED_SHARE, 0.0, ["water_bed_share"]), (0.0, 0.0, []),
    (0.0, FLOODED_DESERT_WATER_BED_SHARE, ["water_bed_share"])])
def test_water_bed_share_is_judged_against_wet_and_dry_references(
        monkeypatch: pytest.MonkeyPatch, reference_share: float, value: float, expected: list[str]) -> None:
    reference_row: dict[str, Any] = _city_row("shipped", census.URBAN_DISTRICT_BASIS_CITY_EXTENT)
    current: dict[str, Any] = _city_row("document", census.URBAN_DISTRICT_BASIS_RECORDED)
    monkeypatch.setattr(census, "measure_row", lambda row: {census.WATER_BED_METRIC: reference_share})
    metrics: dict[str, census.MetricComparison] = {census.WATER_BED_METRIC: _metric(value)}
    departures: list[census.MetricDeparture] = []
    census._apply_planet_reference(current, [reference_row], None, metrics, departures)
    assert [item["metric"] for item in departures] == expected


@pytest.mark.parametrize(("value", "expected"), [(0.0, []), (FLOODED_DESERT_WATER_BED_SHARE, ["water_bed_share"])])
def test_water_bed_share_without_a_planet_reference_follows_the_family_median(
        monkeypatch: pytest.MonkeyPatch, value: float, expected: list[str]) -> None:
    """Utapau has no shipped map here; its arid family's median map is dry, so a flooded session departs."""
    family_shares: dict[str, float] = {"Ryloth": 0.0, "Geonosis": 0.0, "Kessel": MANDALORE_WATER_BED_SHARE}
    rows: list[dict[str, Any]] = [{**_city_row("shipped", census.URBAN_DISTRICT_BASIS_CITY_EXTENT), "map": planet,
                                   "planet": planet} for planet in family_shares]
    current: dict[str, Any] = {**_city_row("document", census.URBAN_DISTRICT_BASIS_RECORDED), "planet": "Utapau"}
    monkeypatch.setattr(census, "measure_row", lambda row: {census.WATER_BED_METRIC: family_shares[row["planet"]]})
    metrics: dict[str, census.MetricComparison] = {census.WATER_BED_METRIC: _metric(value)}
    departures: list[census.MetricDeparture] = []
    census._apply_planet_reference(current, rows, None, metrics, departures)
    assert [item["metric"] for item in departures] == expected
    assert metrics[census.WATER_BED_METRIC]["reference_value"] == 0.0


def test_height_deviation_is_judged_against_the_planet_reference() -> None:
    assert "standard_deviation_world_units" in census.REFERENCE_TERRAIN_METRICS
    assert "playable_standard_deviation_world_units" in census.REFERENCE_TERRAIN_METRICS
    assert census.CACHE_VERSION >= 17


def test_water_bed_share_counts_ground_below_a_rendered_water_table(tmp_path: Path,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    heights: np.ndarray = np.full((GRID_SIDE_VERTICES, GRID_SIDE_VERTICES), 100, dtype=np.int16)
    heights[:, :GRID_SIDE_VERTICES // 2] = -100
    document: MapDocument = make_editable_map(tmp_path, heights)
    # Fixture maps carry no water fields; the reference reads None while water does not render.
    monkeypatch.setattr(reference, "read_water_level_world", lambda _: None)
    assert reference.measure_water_bed_share(document) == 0.0
    monkeypatch.setattr(reference, "read_water_level_world", lambda _: 0.0)
    assert reference.measure_water_bed_share(document) == pytest.approx((GRID_SIDE_VERTICES // 2) / GRID_SIDE_VERTICES)


def _fake_city(**values: Any) -> reference.UrbanModules:
    return reference.UrbanModules(map=MANDALORE_MAP, class_counts={}, module_count=1, dense_cell_share_ratio=0.0,
                                  city_extent_hectares=0.0, city_extent_module_count=0, wall_row_spacing_world=(),
                                  **values)


def test_district_outline_warns_when_it_departs_from_the_reference_city(tmp_path: Path) -> None:
    document: MapDocument = make_editable_map(
        tmp_path, np.zeros((MANDALORE_SIDE_VERTICES, MANDALORE_SIDE_VERTICES), dtype=np.int16),
        bounds=MANDALORE_PLAYABLE_WORLD)
    city: reference.UrbanModules = _fake_city(district_area_share_ratio=MANDALORE_DISTRICT_SHARE_RATIO,
                                              touched_edges=("left", "top"), edge_contact=reference.URBAN_EDGE_CONTACT_CORNER)
    corner: district.Polygon = tuple(tuple(point) for point in CORNER_AREA)
    strip: district.Polygon = tuple(tuple(point) for point in STRIP_AREA)
    assert tools_district._reference_city_warnings(document, corner, city) == []
    warnings: list[str] = tools_district._reference_city_warnings(document, strip, city)
    assert len(warnings) == 2
    assert "district_area_share_ratio" in warnings[0] and "edge_band" in warnings[1]
    assert tools_district._reference_city_warnings(document, strip, None) == []


def test_walled_plan_takes_the_reference_city_layout() -> None:
    layout: ramparts.RampartLayout = replace(ramparts.MANDALORE_RAMPART_LAYOUT, line_counts=(2, 1))
    city: reference.UrbanModules = _fake_city(rampart_height_world=MANDALORE_RAMPART_HEIGHT_WORLD,
                                              rampart_width_world=MANDALORE_RAMPART_WIDTH_WORLD, rampart_layout=layout)
    plan: tools_district.WalledCityPlan = tools_district._plan_walled_city(city, {})
    assert plan.layout == layout
    assert plan.rampart_height_world == MANDALORE_RAMPART_HEIGHT_WORLD
    assert tools_district._plan_walled_city(city, {"rampart_height": 0.0}).rampart_height_world == 0.0
    fallback: tools_district.WalledCityPlan = tools_district._plan_walled_city(None, {})
    assert fallback.rampart_width_world == tools_district.DEFAULT_RAMPART_WIDTH_WORLD
    assert fallback.layout == ramparts.MANDALORE_RAMPART_LAYOUT


@dataclass
class _Overview:
    environment_name: str = "test"


def test_compare_views_aims_the_reference_district_row_at_its_city(bridge_context: AgentContext,  # noqa: F811
                                                                   tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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
    monkeypatch.setattr(tools_render, "measure_urban_modules",
                        lambda *_: _fake_city(module_centroid_world=REFERENCE_CITY_CENTRE))
    rendered: list[tuple[MapDocument, CameraSpec]] = []

    def capture(context: AgentContext, camera: CameraSpec, size_px: int, overlays: list[str],
                captured: tools_render.CaptureResult | None = None) -> tuple[np.ndarray, tools_render.RenderMetadata]:
        rendered.append((context.document, camera))
        return np.zeros((size_px, size_px, RGBA_CHANNELS), np.uint8), tools_render.RenderMetadata(
            "game-shader", camera.kind, size_px, [])

    monkeypatch.setattr(tools_render, "_render_camera", capture)
    result: ToolResult = tools_render.compare_views(bridge_context, {"reference_map": str(reference_path),
        "views": [{"view": "game", "size": SIZE_PX}]})
    labels: list[str] = [view["label"] for view in result.data["views"]]
    district_view: dict[str, Any] = result.data["views"][labels.index(tools_render.DISTRICT_VIEW_LABEL)]
    assert district_view["target"] == (300.0, 200.0)
    assert district_view["reference_target"] == list(REFERENCE_CITY_CENTRE)
    reference_targets: list[tuple[float, float]] = [camera.target for document, camera in rendered
                                                    if document is not bridge_context.document]
    assert REFERENCE_CITY_CENTRE in reference_targets
    whole_view: dict[str, Any] = result.data["views"][labels.index(tools_render.WHOLE_PLAYABLE_AREA_LABEL)]
    assert whole_view["reference_target"] == list(whole_view["target"])


def test_rock_shelf_dressing_falls_back_to_reference_rock_types(monkeypatch: pytest.MonkeyPatch) -> None:
    rock_names: tuple[str, ...] = ("PROP_TEMPROCK_CLUSTER_00", "PROP_TEMPROCK_CLUSTER_03",
                                   "PROP_TEMPROCK_CLUSTER_03_REFLECTION", "PROP_TREE_X")
    choices: list[TemplateChoice] = [TemplateChoice(name, "map", index) for index, name in enumerate(rock_names)]
    populations: list[SimpleNamespace] = [SimpleNamespace(name=name, count=count)
                                          for name, count in zip(rock_names, (91, 94, 94, 200))]
    profile: SimpleNamespace = SimpleNamespace(kind="land", prop_types=populations)
    monkeypatch.setattr(reference, "profile_planet", lambda *_: (profile,))
    # Atlantis has no shipped skirmish map, so reference_dressing learns nothing and its reference maps' rocks rank.
    monkeypatch.setattr(tools_shelves, "learn_reference_dressing", lambda *_: None)
    monkeypatch.setattr(tools_shelves.fields, "read_value", lambda *_: "Atlantis")
    context: SimpleNamespace = SimpleNamespace(document=SimpleNamespace(objects=()), game=SimpleNamespace(mod=None),
                                               provider=SimpleNamespace(choices=lambda: choices))
    dressing: tools_shelves.FootDressing = tools_shelves._read_foot_dressing(context)
    expected: list[str] = ["PROP_TEMPROCK_CLUSTER_03", "PROP_TEMPROCK_CLUSTER_00"]
    assert [choice.name for choice in dressing.anchors] == expected
    assert [choice.name for choice in dressing.cluster] == expected


def test_rock_shelf_dressing_keeps_to_the_planet_reference_types(monkeypatch: pytest.MonkeyPatch) -> None:
    """the temperate anchors took every catalogue tree and the cluster desert boulders; the reference's
    own maple anchors and reference_dressing's own rocks dress the shelves instead."""
    names: tuple[str, ...] = ("PROP_TEMPERATE_MAPLE00", "PROP_FELUCIA_ORBTREE00", "PROP_TREE_PINESNOW00",
                              "UM05_PROP_WOOKTREE", "PROP_ROCK_CLUSTER_03BIG", "PROP_TEMPROCK_CLUSTER_01",
                              "PROP_TEMPROCK_CLUSTER_02", "PROP_GROUNDCOVER_B")
    choices: list[TemplateChoice] = [TemplateChoice(name, "map", index) for index, name in enumerate(names)]
    placed: list[SimpleNamespace] = [SimpleNamespace(name=name, count=count) for name, count in (
        ("PROP_TEMPERATE_MAPLE00", 7), ("PROP_TEMPROCK_CLUSTER_01", 173), ("PROP_TEMPROCK_CLUSTER_02", 200),
        ("PROP_GROUNDCOVER_B", 131))]
    learned: SimpleNamespace = SimpleNamespace(types=tuple(
        SimpleNamespace(type_name=name, reference_per_hectare=per_hectare) for name, per_hectare in (
            ("PROP_TEMPROCK_CLUSTER_01", 0.052), ("PROP_TEMPROCK_CLUSTER_02", 0.061), ("PROP_GROUNDCOVER_B", 0.043))),
        trees_per_hectare={"PROP_TEMPERATE_MAPLE00": MAPLES_PER_HECTARE})
    monkeypatch.setattr(reference, "profile_planet", lambda *_: (SimpleNamespace(kind="land", prop_types=placed),))
    monkeypatch.setattr(tools_shelves, "learn_reference_dressing", lambda *_: learned)
    monkeypatch.setattr(tools_shelves.fields, "read_value", lambda *_: "Dantooine")
    context: SimpleNamespace = SimpleNamespace(document=SimpleNamespace(objects=()), game=SimpleNamespace(mod=None),
                                               provider=SimpleNamespace(choices=lambda: choices))
    dressing: tools_shelves.FootDressing = tools_shelves._read_foot_dressing(context)
    assert [choice.name for choice in dressing.anchors] == ["PROP_TEMPERATE_MAPLE00"]
    assert [choice.name for choice in dressing.cluster] == ["PROP_TEMPROCK_CLUSTER_02", "PROP_TEMPROCK_CLUSTER_01"]
    assert dressing.anchor_trees_per_hectare == {"PROP_TEMPERATE_MAPLE00": MAPLES_PER_HECTARE}


def test_rock_shelf_tree_anchors_stop_at_the_reference_count(tmp_path: Path) -> None:
    """38 shelf maples against the reference's 7. Each tree type may reach the reference's count per
    playable hectare plus its square root; past that a shelf takes a rock anchor."""
    document: MapDocument = make_editable_map(tmp_path, np.zeros((GRID_SIDE_VERTICES, GRID_SIDE_VERTICES), dtype=np.int16))
    maple: TemplateChoice = TemplateChoice("PROP_TEMPERATE_MAPLE00", "map", 1)
    rock: TemplateChoice = TemplateChoice("PROP_TEMPROCK_CLUSTER_02", "map", 2)
    playable_hectares: float = float(np.count_nonzero(census._build_rim_playable_mask(document))) \
        * shaping.CELL ** 2 / tools_shelves.SQUARE_METRES_PER_HECTARE
    expected_count: float = SHELF_TEST_MAPLES
    dressing: tools_shelves.FootDressing = tools_shelves.FootDressing(
        (maple,), (rock,), {maple.name: expected_count / playable_hectares})
    context: SimpleNamespace = SimpleNamespace(document=document, provider=SimpleNamespace(type_name=lambda _: ""))
    budgets: dict[str, int] = tools_shelves.measure_tree_anchor_budgets(context, dressing)
    assert budgets == {maple.name: math.floor(expected_count + math.sqrt(expected_count))}
    assert tools_shelves._list_open_anchors(dressing, budgets) == (maple,)
    assert tools_shelves._list_open_anchors(dressing, {maple.name: 0}) == (rock,)


def test_rock_shelf_family_fallback_drops_other_planets_story_props_and_climates() -> None:
    names: tuple[str, ...] = ("PROP_TEMPERATE_MAPLE01", "PROP_ENDOR_TREE00", "PROP_TREE_PINESNOW00",
                              "UM05_PROP_NABTREES", "PROP_TEMPERATE_MAPLE00_KASHYYKK_OBSTACLE", "PROP_ROCK_CLUSTER_03BIG")
    available: dict[str, TemplateChoice] = {name: TemplateChoice(name, "map", index) for index, name in enumerate(names)}
    categories: dict[str, str] = {"PROP_ROCK_CLUSTER_03BIG": "Prop_Desert"}
    context: SimpleNamespace = SimpleNamespace(provider=SimpleNamespace(
        category=lambda choice: categories.get(choice.name, "Props_Temperate")))
    kept: tuple[TemplateChoice, ...] = tools_shelves.select_planet_types(context, "Dantooine", "temperate", list(names),
                                                                       available)
    assert [choice.name for choice in kept] == ["PROP_TEMPERATE_MAPLE01"]


def test_reference_profile_learns_mandalore_city_numbers(stock_game: headless.Game) -> None:
    urban: reference.UrbanModules = reference.profile_map(stock_game, MANDALORE_MAP).urban_modules[0]
    assert urban.rampart_height_world == pytest.approx(MANDALORE_RAMPART_HEIGHT_WORLD, abs=1.0)
    assert urban.rampart_width_world == MANDALORE_RAMPART_WIDTH_WORLD
    assert urban.district_area_share_ratio == pytest.approx(MANDALORE_DISTRICT_SHARE_RATIO, abs=MEASURE_TOLERANCE_RATIO)
    assert urban.edge_contact == reference.URBAN_EDGE_CONTACT_CORNER
    assert sum(urban.city_extent_class_counts.values()) == urban.city_extent_module_count
    # Two dashed bands crossing the city, one per axis, as the u31 report traced them.
    layout: ramparts.RampartLayout | None = urban.rampart_layout
    assert layout is not None
    assert layout.line_counts == (1, 1)
    assert layout.line_length_ratio > reference.RAMPART_LINE_MIN_SPAN_RATIO
    assert layout.dash_length_range_world[0] > layout.gap_length_world


def test_mandalore_census_row_carries_the_new_metrics(stock_game: headless.Game) -> None:
    row: census.CensusRow = census.describe_map(reference.stock_context(stock_game), MANDALORE_MAP)
    assert row["terrain"][census.WATER_BED_METRIC] == pytest.approx(MANDALORE_WATER_BED_SHARE, abs=MEASURE_TOLERANCE_RATIO)
    assert row["terrain"]["playable_standard_deviation_world_units"] == pytest.approx(
        MANDALORE_PLAYABLE_DEVIATION_WORLD, rel=MEASURE_TOLERANCE_RATIO)
    assert row["rampart_height_world"] == pytest.approx(MANDALORE_RAMPART_HEIGHT_WORLD, abs=1.0)
    assert row["urban_building_modules_per_district_hectare"] > 0


def test_walled_district_leaves_gates_where_stored_routes_cross(tmp_path: Path, stock_game: headless.Game,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """The urban layer replay's walled corner raised a rampart across a trail, steepening it from 35 to 80 degrees."""
    document: MapDocument = make_editable_map(
        tmp_path, np.zeros((MANDALORE_SIDE_VERTICES, MANDALORE_SIDE_VERTICES), dtype=np.int16),
        bounds=MANDALORE_PLAYABLE_WORLD)
    headless.attach_game(document, stock_game)
    context: AgentContext = AgentContext(document, stock_game, headless.provider_for(document, stock_game))
    read_value: Any = tools_district.fields.read_value
    monkeypatch.setattr(tools_district.fields, "read_value", lambda target, name, *rest: (
        "Mandalore" if name == "map.planet_name" else read_value(target, name, *rest)))
    # A road, not a carved trench: paths.is_land_route counts only uncarved corridors as routes.
    run_tool(context, "carve_path", {"recipe": "Dirt road", "texture_slot": 0, "points": CROSSING_ROUTE_POINTS})
    slope_before: float | None = playability.measure_route_max_slope_degrees(document)
    assert slope_before is not None
    run_tool(context, "build_district", {
        "area": CORNER_AREA, "composition": district.COMPOSITION_WALLED, "block_size_range": WALLED_BLOCK_RANGE_WORLD,
        "seed": SEED, "wall_types": [{"type": name} for name in MANDALORE_MODULE_TYPES],
        "building_types": [{"type": MANDALORE_CREST_FACADE}]})
    assert playability.measure_route_max_slope_degrees(document) <= slope_before + GATE_SLOPE_TOLERANCE_DEGREES
    gates: np.ndarray = playability.rasterize_land_route_reach(document, 0.0)
    for placed in document.objects:
        column: int = round(placed.position[0] / shaping.CELL)
        row: int = round(placed.position[1] / shaping.CELL)
        assert not gates[row, column], f"object {placed.objectid} stands in a route gate"


def test_walled_corner_district_raises_ramparts_in_one_undo_step(tmp_path: Path, stock_game: headless.Game,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    document: MapDocument = make_editable_map(
        tmp_path, np.zeros((MANDALORE_SIDE_VERTICES, MANDALORE_SIDE_VERTICES), dtype=np.int16),
        bounds=MANDALORE_PLAYABLE_WORLD)
    headless.attach_game(document, stock_game)
    context: AgentContext = AgentContext(document, stock_game, headless.provider_for(document, stock_game))
    # Fixture maps carry no planet field, so the district reads Mandalore as its planet through this stand-in.
    read_value: Any = tools_district.fields.read_value
    monkeypatch.setattr(tools_district.fields, "read_value", lambda target, name, *rest: (
        "Mandalore" if name == "map.planet_name" else read_value(target, name, *rest)))
    heights_before: np.ndarray = document.heights.copy()
    object_count_before: int = len(document.objects)
    result: ToolResult = run_tool(context, "build_district", {
        "area": CORNER_AREA, "composition": district.COMPOSITION_WALLED, "block_size_range": WALLED_BLOCK_RANGE_WORLD,
        "seed": SEED, "wall_types": [{"type": name} for name in MANDALORE_MODULE_TYPES],
        "building_types": [{"type": MANDALORE_CREST_FACADE}]})
    assert result.data["reference_city"]["map"].upper() == MANDALORE_MAP
    assert result.data["rampart_height_world"] == pytest.approx(MANDALORE_RAMPART_HEIGHT_WORLD, abs=RAMPART_TOLERANCE_WORLD)
    assert not any("district_area_share_ratio" in warning or "edge contact" in warning
                   for warning in result.data["warnings"])
    assert not any("No facade building types" in warning for warning in result.data["warnings"])
    assert any(name.upper() == MANDALORE_CREST_FACADE for name in result.data["per_type_counts"])
    density: census.UrbanDensity = census.measure_urban_density(document, context.provider, None)
    assert density.fence_modules_per_hectare * census.REFERENCE_DEPARTURE_FACTOR_RATIO > MANDALORE_FENCE_PER_HECTARE
    area_plane: np.ndarray = masking.polygon_plane(tuple(tuple(point) for point in CORNER_AREA), document.heights.shape)
    assert not np.array_equal(document.heights[area_plane], heights_before[area_plane])
    assert np.array_equal(document.heights[~area_plane], heights_before[~area_plane])
    assert document.undo()
    assert np.array_equal(document.heights, heights_before)
    assert len(document.objects) == object_count_before
