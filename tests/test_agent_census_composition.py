"""Exercise composition metrics and biome selection without editor or user settings."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from tededit import paths, shaping
from tededit.agent import census, reference
from tededit.document import MapDocument
from tededit.templates import TemplateProvider
from test_agent_compare_census import make_row

SIDE_VERTICES = 101
ROAD_START_ROW = 40
ROAD_END_ROW = 44
ROAD_START_COLUMN = 10
ROAD_END_COLUMN = 90
TEST_RANDOM_SEED = 23
BASE_AREA_HECTARES = np.pi * census.BASE_DRESSING_RADIUS_WORLD_UNITS ** 2 / reference.HECTARE_SQUARE_WORLD_UNITS


def make_document(layers: np.ndarray, objects: tuple[SimpleNamespace, ...] = ()) -> MapDocument:
    return cast(MapDocument, SimpleNamespace(kind="land", layers=layers, objects=objects,
        sidecar=SimpleNamespace(paths=()), placement_bounds=lambda: (0., 2000., 0., 2000.)))


def make_provider() -> TemplateProvider:
    return cast(TemplateProvider, SimpleNamespace(type_name=lambda placed: placed.name,
        category=lambda choice: "Markers" if "MARKER" in choice.name else "Props"))


def test_layout_mirror_uses_typed_positions_and_team_exchange() -> None:
    points: list[census.LayoutPoint] = [
        dict(family="marker", type="team_00_base_position_marker", position_ratio=[0.2, 0.3]),
        dict(family="marker", type="team_01_base_position_marker", position_ratio=[0.8, 0.3]),
        dict(family="structure", type="bridge", position_ratio=[0.3, 0.7]),
        dict(family="structure", type="bridge", position_ratio=[0.7, 0.7]),
    ]
    ratio: float
    axis: str
    ratio, axis = census.measure_layout_mirror(points)
    assert ratio == pytest.approx(1.)
    assert axis == "y_axis"
    points[-1]["type"] = "fortress"
    assert census.measure_layout_mirror(points)[0] < ratio
    assert census.measure_layout_mirror([]) == (0., "none")


@pytest.mark.parametrize("axis", census.REFLECTIONS)
def test_layout_mirror_checks_each_reflection(axis: str) -> None:
    positions: np.ndarray = np.array([[0.17, 0.26], [0.32, 0.61], [0.8, 0.44]])
    reflected: np.ndarray = census.transform_points(positions, axis)
    points: list[census.LayoutPoint] = [dict(family="structure", type=str(index), position_ratio=list(position))
        for index, pair in enumerate(zip(positions, reflected)) for position in pair]
    ratio: float
    best: str
    ratio, best = census.measure_layout_mirror(points)
    assert ratio == pytest.approx(1.)
    assert best == axis


@pytest.mark.parametrize("period_vertices", (2, 3))
def test_texture_repeat_distinguishes_periodic_pox_from_random_and_broad_ground(period_vertices: int) -> None:
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices((SIDE_VERTICES, SIDE_VERTICES))
    periodic: np.ndarray = ((rows % period_vertices == 0) & (columns % period_vertices == 0)).astype(np.uint8)
    broad: np.ndarray = (columns > SIDE_VERTICES // 2).astype(np.uint8)
    random: np.ndarray = np.random.default_rng(TEST_RANDOM_SEED).integers(0, 2, periodic.shape)
    score: float = census.measure_texture_repeat(periodic)
    assert score > census.measure_texture_repeat(broad)
    assert score > census.measure_texture_repeat(random)
    assert census.measure_texture_repeat(np.zeros_like(periodic)) == 0.
    # The second most common slot can carry the repeating accent under a third background.
    third: np.ndarray = periodic.copy()
    third[:SIDE_VERTICES // 2] = 2
    assert census.measure_texture_repeat(third) > census.measure_texture_repeat(broad)


def test_road_layout_measures_width_variation_along_traced_bands() -> None:
    layers: np.ndarray = np.zeros((SIDE_VERTICES, SIDE_VERTICES), dtype=np.uint8)
    layers[ROAD_START_ROW:ROAD_END_ROW, ROAD_START_COLUMN:ROAD_END_COLUMN] = 1
    points: list[census.LayoutPoint]
    uniform: float | None
    points, uniform = census.measure_road_layout(make_document(layers))
    assert points and uniform is not None and uniform < 0.1
    layers[ROAD_END_ROW:ROAD_END_ROW + 3, SIDE_VERTICES // 2:ROAD_END_COLUMN] = 1
    varied_points: list[census.LayoutPoint]
    varied: float | None
    varied_points, varied = census.measure_road_layout(make_document(layers))
    assert varied_points and varied is not None and varied > uniform
    assert census.measure_road_layout(make_document(np.zeros_like(layers))) == ([], None)


def test_base_dressing_reports_worst_base_and_excludes_markers(monkeypatch: pytest.MonkeyPatch) -> None:
    starts: tuple[SimpleNamespace, ...] = (SimpleNamespace(key="team:00", start=SimpleNamespace(x=0., y=0.)),
                     SimpleNamespace(key="team:01", start=SimpleNamespace(x=1000., y=0.)))
    monkeypatch.setattr(census.gameplay, "marker_report", lambda document, provider: SimpleNamespace(factions=()))
    monkeypatch.setattr(census.gameplay, "start_markers", lambda document, factions=(): starts)
    objects: tuple[SimpleNamespace, ...] = tuple(SimpleNamespace(name=name, type_crc=index, position=position)
        for index, (name, position) in enumerate((
            ("TREE", (100., 0., 0.)), ("ROCK", (300., 0., 0.)),
            ("TEAM_00_BASE_POSITION_MARKER", (0., 0., 0.)),
            ("BUILD_PAD", (0., 0., 0.)), ("TREE", (1301., 0., 0.)))))
    densities: dict[str, float] = census.measure_base_dressing(make_document(np.zeros((2, 2)), objects), make_provider())
    assert densities["team:00"] == pytest.approx(2 / BASE_AREA_HECTARES)
    assert min(densities.values()) == 0.


def test_landmarks_connect_large_families_outside_bases(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(census.gameplay, "start_markers", lambda document: (
        SimpleNamespace(start=SimpleNamespace(x=0., y=0.)),))
    objects: tuple[SimpleNamespace, ...] = tuple(SimpleNamespace(name=name, type_crc=index, objectid=index,
                                                                 position=position)
        for index, (name, position) in enumerate((
            ("PROP_RUIN", (500., 500., 0.)), ("PROP_RUIN", (600., 500., 0.)),
            ("PROP_RUIN", (700., 500., 0.)), ("PROP_RUIN", (0., 0., 0.)),
            ("PROP_RUIN", (50., 0., 0.)), ("PROP_RUIN", (150., 0., 0.)),
            ("TREE", (1000., 1000., 0.)), ("TREE", (1100., 1000., 0.)), ("TREE", (1200., 1000., 0.)))))
    assert census.measure_landmarks(make_document(np.zeros((2, 2)), objects), make_provider()) == 1
    assert census.measure_landmarks(make_document(np.zeros((2, 2))), make_provider()) == 0


def _place_props(names_and_positions: tuple[tuple[str, tuple[float, float, float]], ...]) -> tuple[SimpleNamespace, ...]:
    return tuple(SimpleNamespace(name=name, type_crc=index, objectid=index, position=position)
                 for index, (name, position) in enumerate(names_and_positions))


def test_landmarks_count_a_wreck_with_its_debris_but_not_debris_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """place_landmark's crashed ship is one wreck and its debris."""
    monkeypatch.setattr(census.gameplay, "start_markers", lambda document: ())
    wreck_with_debris: tuple[SimpleNamespace, ...] = _place_props((
        ("PROP_LRS_WRECK", (1000., 1000., 0.)), ("PROP_DEBRIS_GEN_00", (1100., 1000., 0.)),
        ("PROP_DEBRIS_GEN_02", (1200., 1000., 0.))))
    debris_only: tuple[SimpleNamespace, ...] = _place_props((
        ("PROP_DEBRIS_GEN_00", (1000., 1000., 0.)), ("PROP_DEBRIS_GEN_02", (1100., 1000., 0.)),
        ("PROP_DEBRIS_GEN_03", (1200., 1000., 0.))))
    assert census.measure_landmarks(make_document(np.zeros((2, 2)), wreck_with_debris), make_provider()) == 1
    assert census.measure_landmarks(make_document(np.zeros((2, 2)), debris_only), make_provider()) == 0


def test_recorded_landmark_counts_once_while_an_object_survives(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(census.gameplay, "start_markers", lambda document: ())
    lone_wreck: tuple[SimpleNamespace, ...] = _place_props((("PROP_LRS_WRECK", (1000., 1000., 0.)),))
    document: SimpleNamespace = cast(SimpleNamespace, make_document(np.zeros((2, 2)), lone_wreck))
    records: list[dict[str, object]] = [{"kind": "crashed_ship", "object_ids": [0, 41], "radius_world_units": 300.0},
                                        {"kind": "ruin_field", "object_ids": [42], "radius_world_units": 300.0}]
    document.sidecar = SimpleNamespace(paths=(), extra=((census.AUTHORED_LANDMARKS_SIDECAR_KEY, json.dumps(records)),))
    assert census.measure_landmarks(cast(MapDocument, document), make_provider()) == 1


def test_biome_cohort_minimum_fallback_and_space() -> None:
    rows: list[census.CensusRow] = [make_row(planet=planet) for planet in ("Endor", "Naboo", "Alderaan", "Yavin", "Tatooine")]
    chosen: list[census.CensusRow]
    label: str
    chosen, label = census.choose_biome_cohort(make_row(planet="Forest"), rows)
    assert label == "temperate" and len(chosen) == census.MIN_COMPARISON_MAPS
    fallback: list[census.CensusRow]
    fallback, label = census.choose_biome_cohort(make_row(planet="Desert"), rows)
    assert fallback == rows and "fallback from arid; 1 biome maps" in label
    assert "unknown" in census.choose_biome_cohort(make_row(planet="Unknown"), rows)[1]
    assert census.choose_biome_cohort(make_row(kind="space"), rows) == ([], "all shipped space")
    comparison: census.CensusComparison = census.compare_rows(make_row(planet="Forest"), rows, {})
    assert comparison["metrics"]["density_per_hectare"]["cohort"] == "temperate"
    assert comparison["metrics"]["density_per_hectare"]["comparison_count"] == census.MIN_COMPARISON_MAPS


def test_new_gates_use_extrema_and_correct_direction() -> None:
    # Peers on another planet leave no planet reference, so the pool alone judges.
    rows: list[census.CensusRow] = [make_row(planet="Snow", layout_mirror_ratio=value, texture_repeat_score=value,
        landmark_count=index, base_dressing_density=value, lane_width_variation_ratio=value, base_plate_contrast=value)
        for index, value in enumerate((0.1, 0.2, 0.3, 0.4), start=1)]
    for row in rows:
        comparison: census.CensusComparison = census.compare_rows(row, rows, {})
        assert all(comparison["metrics"][name]["verdict"] == "within" for name in census.CENSUS_DETAIL_METRICS)
    current: census.CensusRow = make_row(layout_mirror_ratio=1., layout_mirror_axis="y_axis", texture_repeat_score=1.,
        landmark_count=0, base_dressing_density=0., lane_width_variation_ratio=0., base_plate_contrast=0.)
    result: census.CensusComparison = census.compare_rows(current, rows, {})
    far: dict[str, census.MetricDeparture] = {item["metric"]: item for item in result["far_outside_iqr"]}
    assert set(census.CENSUS_DETAIL_METRICS) <= set(far)
    assert "y_axis" in far["layout_mirror_ratio"]["hint"]
    assert result["metrics"]["layout_mirror_ratio"]["minimum_allowed"] == 0.
    assert result["metrics"]["base_dressing_density"]["maximum_allowed"] is None
    rows[0]["lane_width_variation_ratio"] = 0.
    assert census.compare_rows(current, rows, {})["metrics"]["lane_width_variation_ratio"]["verdict"] == "descriptive"
    assert census.compare_rows(current, rows[:2], {})["metrics"]["layout_mirror_ratio"]["verdict"] == "unverified"


def test_texture_repeat_catches_two_vertex_stripes() -> None:
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices((SIDE_VERTICES, SIDE_VERTICES))
    checkerboard: np.ndarray = (rows + columns) % 2
    stripes: np.ndarray = (columns // 2) % 2
    random: np.ndarray = np.random.default_rng(TEST_RANDOM_SEED).integers(0, 2, stripes.shape)
    assert census.measure_texture_repeat(checkerboard) > census.measure_texture_repeat(random)
    assert census.measure_texture_repeat(stripes) > census.measure_texture_repeat(random)


def test_road_layout_prefers_stored_curves_without_inventing_width_samples() -> None:
    document: MapDocument = make_document(np.zeros((SIDE_VERTICES, SIDE_VERTICES), dtype=np.uint8))
    document.sidecar.paths = (paths.StoredPath("road", ((200., 400.), (1000., 800.), (1800., 400.)),
        paths.Recipe(texture=True, texture_slot=1)),)
    points: list[census.LayoutPoint]
    variation: float | None
    points, variation = census.measure_road_layout(document)
    assert points and all(point["type"] == "road" for point in points)
    assert variation is None


def test_layout_points_include_bridge_props() -> None:
    document: MapDocument = make_document(np.zeros((SIDE_VERTICES, SIDE_VERTICES)), (
        SimpleNamespace(name="PROP_BRIDGE", type_crc=1, position=(400., 600., 0.)),))
    profile: reference.ReferenceProfile = cast(reference.ReferenceProfile,
        SimpleNamespace(field_types=(), planet_types=()))
    points: list[census.LayoutPoint] = census.measure_layout_points(document, make_provider(), profile)
    assert points == [dict(family="structure", type="prop_bridge", position_ratio=[0.2, 0.3])]


def test_biome_fallback_requires_four_measured_maps() -> None:
    rows: list[census.CensusRow] = [make_row(planet=planet, base_dressing_density=1.)
        for planet in ("Endor", "Naboo", "Alderaan", "Yavin", "Tatooine", "Ryloth")]
    rows[0]["base_dressing_density"] = None
    current: census.CensusRow = make_row(planet="Forest", base_dressing_density=0.)
    result: census.CensusComparison = census.compare_rows(current, rows, {})
    comparison: census.MetricComparison = result["metrics"]["base_dressing_density"]
    assert "fallback from temperate; 3 biome maps" in comparison["cohort"]
    assert comparison["comparison_count"] == len(rows) - 1
    assert comparison["verdict"] == "below"


def test_cached_row_publish_keeps_a_concurrent_writers_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    published: Path = tmp_path / "row.json"
    published.write_text("{}", encoding="utf-8")

    def refuse_replace(self: Path, target: Path) -> Path:
        raise PermissionError("[WinError 5] Access is denied")

    monkeypatch.setattr(Path, "replace", refuse_replace)
    census._write_cached_row(published, cast(census.CensusRow, {"map": "x"}))
    assert published.read_text(encoding="utf-8") == "{}"
    assert [item.name for item in tmp_path.iterdir()] == ["row.json"]
    published.unlink()
    with pytest.raises(PermissionError):
        census._write_cached_row(published, cast(census.CensusRow, {"map": "x"}))
    assert list(tmp_path.iterdir()) == []


DECK_MAP_SIDE_VERTICES = 129
DECK_RING_LOW_VERTEX = 14
DECK_RING_HIGH_VERTEX = 114
DECK_RING_WIDTH_VERTICES = 4
# A gap wider than clean_trail_web closes, in the middle of the ring's north side, where the deck stands.
DECK_GAP_HALF_VERTICES = 5
DECK_TRAIL_SLOT = 1
DECK_SPAN_WORLD = 300.0
DECK_WIDTH_WORLD = 120.0


def test_route_layer_closes_a_loop_over_a_recorded_deck(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The planner counts a crossing strip in its web; the census must too."""
    from editing_helpers import fx, make_editable_map
    layers: np.ndarray = np.zeros((DECK_MAP_SIDE_VERTICES, DECK_MAP_SIDE_VERTICES), dtype=np.int64)
    low, high, width = DECK_RING_LOW_VERTEX, DECK_RING_HIGH_VERTEX, DECK_RING_WIDTH_VERTICES
    layers[low:high, low:low + width] = layers[low:high, high - width:high] = DECK_TRAIL_SLOT
    layers[low:low + width, low:high] = layers[high - width:high, low:high] = DECK_TRAIL_SLOT
    middle: int = (low + high) // 2
    gap: slice = slice(middle - DECK_GAP_HALF_VERTICES, middle + DECK_GAP_HALF_VERTICES)
    layers[high - width:high, gap] = 0
    document: MapDocument = make_editable_map(tmp_path, np.zeros_like(layers), layers=layers,
                                              names=fx.retail_like_names((DECK_TRAIL_SLOT, "W_SmoothDirt00.tga")))
    assert census.measure_route_layer(document).enclosed_cells_per_km2 == 0
    deck: census.bridge_decks.BridgeDeck = census.bridge_decks.BridgeDeck(
        object_id=1, midpoint=(middle * shaping.CELL, (high - width / 2) * shaping.CELL), direction=(1.0, 0.0),
        span_world=DECK_SPAN_WORLD, usable_span_world=DECK_SPAN_WORLD, width_world=DECK_WIDTH_WORLD,
        surface_world=0.0)
    monkeypatch.setattr(census.bridge_decks, "find_recorded_decks", lambda document: [deck])
    assert census.measure_route_layer(document).enclosed_cells_per_km2 > 0
