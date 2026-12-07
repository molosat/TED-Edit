"""Check frame cohorts, category clustering and a framed map's rolling share on synthetic maps, without editor state."""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from tededit import headless, slope_rule
from tededit.agent.authoring import relief_profile
from tededit.agent import AgentContext, census, run_tool, tools_review
from tededit.document import MapDocument
from tededit.templates import TemplateProvider
from test_agent_compare_census import make_row
from test_agent_look import BORDER_VERTICES, SIDE_VERTICES, rim_document

MOUNTAIN_AREA_SHARE_RATIO = 0.15
MOUNTAIN_WIDTH_VARIATION_RATIO = 0.8
MOUNTAIN_CREST_VARIATION_RATIO = 0.7
PLATEAU_AREA_SHARE_RATIO = 0.4
PLATEAU_WIDTH_VARIATION_RATIO = 0.05
RIM_WIDTH_WORLD_UNITS = 200.0
GRID_SIDE_COUNT = 10
MAP_AREA_SQUARE_WORLD_UNITS = 1.0
NOISE_SEED = 42
TRAY_NOISE_RAW_UNITS = 2
CREST_HEIGHT_FACTOR = 2
SHIPPED_PLAYABLE_RELIEF_WORLD = 6.0
SHIPPED_STANDARD_DEVIATION_WORLD = 60.0
TRAY_PLAYABLE_RELIEF_WORLD = 2.0
TRAY_STANDARD_DEVIATION_WORLD = 12.0
TRAY_RIM_RELIEF_RATIO = 6.0
# a review (probe_endor.py, census_timeline.py): shipped Endor against the saved forest map after its frame.
R48_REFERENCE_PATH = "DATA/ART/MAPS/_MP_LAND_ENDOR.TED"
ENDOR_DEVIATION_WORLD = 44.7
ENDOR_PLAYABLE_DEVIATION_WORLD = 45.4
ENDOR_RIM_RISE_WORLD = 35.6
R48_DEVIATION_WORLD = 70.8
R48_PLAYABLE_DEVIATION_WORLD = 54.0
R48_RIM_RISE_WORLD = 62.3
# whole-map rolling share after the frame 0.303 against the shipped cohort's upper quartile 0.223
# (Endor 0.195). A temperate (Endor-family) relief framed against Endor's benched border stays under this.
MAX_FRAMED_ROLLING_SHARE = 0.25
FRAMED_MAP_PATCHES = "6x6"
# A temperate relief seed whose play area is rugged enough for a mountain frame on this map size.
TEMPERATE_RELIEF_SEED = 0
FRAME_SEED = 0
# Shipped Dantooine's tier spacing, and a rim rise that clears RIM_HIGH_RISE_WORLD_UNITS over its own tier only.
TIER_SPACING_WORLD = 70.0
TIER_RIM_RISE_WORLD = 80.0
# Read locally, the rim beside the sunk half counts too, so the area grows by at least half again.
TIER_RIM_MIN_GAIN_RATIO = 1.5


def frame_row(frame_type: census.FrameType, **changes: object) -> census.CensusRow:
    terrain: dict[str, object] = dict(rim_area_share=MOUNTAIN_AREA_SHARE_RATIO,
        rim_width_variation_ratio=MOUNTAIN_WIDTH_VARIATION_RATIO,
        rim_height_variation_ratio=MOUNTAIN_CREST_VARIATION_RATIO,
        rim_mean_width_world_units=RIM_WIDTH_WORLD_UNITS, rim_relief_ratio=1.0,
        rim_very_steep_share=0.0, slope_bands=[], height_bands=[])
    if frame_type == "none":
        terrain["rim_mean_width_world_units"] = 0.0
    elif frame_type == "plateau":
        terrain.update(rim_area_share=PLATEAU_AREA_SHARE_RATIO,
            rim_width_variation_ratio=PLATEAU_WIDTH_VARIATION_RATIO)
    return make_row(terrain=terrain, **changes)


@pytest.mark.parametrize("frame_type", ["mountain", "plateau", "none"])
def test_frame_classification_and_explicit_override(frame_type: census.FrameType) -> None:
    current: census.CensusRow = frame_row(frame_type)
    assert census.infer_frame_type(current["terrain"]) == frame_type
    rows: list[census.CensusRow] = [frame_row("mountain") for _ in range(census.MIN_COMPARISON_MAPS)]
    result: census.CensusComparison = census.compare_rows(current, rows, {"frame_type": "mountain"})
    assert result["frame_type"] == "mountain"
    assert result["metrics"]["rim_area_share"]["comparison_count"] == census.MIN_COMPARISON_MAPS
    with pytest.raises(ValueError, match="frame_type"):
        census.compare_rows(current, rows, {"frame_type": "invalid"})


def test_none_is_informational_and_plateau_is_unverified() -> None:
    mountain: list[census.CensusRow] = [frame_row("mountain") for _ in range(census.MIN_COMPARISON_MAPS)]
    plateau: list[census.CensusRow] = [frame_row("plateau"), frame_row("plateau")]
    for current, verdict in ((frame_row("none"), "descriptive"), (plateau[0], "unverified")):
        result: census.CensusComparison = census.compare_rows(current, mountain + plateau, {})
        assert all(metric["verdict"] == verdict for name, metric in result["metrics"].items()
            if name.startswith("rim_"))
        assert not any(item["metric"].startswith("rim_") for item in result["far_outside_iqr"])
    assert {item["comparison_count"] for item in result["unverified_metrics"]
        if item["metric"].startswith("rim_")} == {len(plateau)}


def test_frame_cohort_uses_every_shipped_peer_independent_of_filters() -> None:
    rows: list[census.CensusRow] = [frame_row("mountain", planet=f"planet-{index}",
        size_world_units=[RIM_WIDTH_WORLD_UNITS, RIM_WIDTH_WORLD_UNITS])
        for index in range(census.MIN_COMPARISON_MAPS)]
    rows.extend([frame_row("plateau"), frame_row("mountain", source="mod"), frame_row("mountain", role="campaign")])
    result: census.CensusComparison = census.compare_rows(frame_row("mountain"), rows, {"planet": "missing"})
    assert result["comparison_count"] == 0
    assert result["metrics"]["rim_area_share"]["verdict"] == "within"
    assert result["metrics"]["rim_area_share"]["comparison_count"] == census.MIN_COMPARISON_MAPS


def test_crest_variation_resists_uniform_tray_noise_and_measures_edge_heights() -> None:
    document: MapDocument = rim_document()
    assert census.measure_rim_profile(document)["rim_height_variation_ratio"] == 0.0
    generator: np.random.Generator = np.random.default_rng(NOISE_SEED)
    document.heights += generator.integers(0, TRAY_NOISE_RAW_UNITS, document.heights.shape, dtype=np.int16)
    assert census.measure_rim_profile(document)["rim_height_variation_ratio"] < census.RIM_HEIGHT_VARIATION_MARGIN_RATIO
    document = rim_document()
    document.heights[:BORDER_VERTICES] *= CREST_HEIGHT_FACTOR
    # Equal counts from four edges: one edge is twice as high; no width changes.
    expected_crests: np.ndarray = np.array([CREST_HEIGHT_FACTOR, 1, 1, 1], dtype=np.float64)
    profile: census.RimProfile = census.measure_rim_profile(document)
    assert profile["rim_height_variation_ratio"] == pytest.approx(expected_crests.std() / expected_crests.mean())
    assert profile["rim_width_variation_ratio"] == 0.0
    document.heights[:BORDER_VERTICES, SIDE_VERTICES // 2:] = 0
    assert census.measure_rim_profile(document)["rim_height_variation_ratio"] > profile["rim_height_variation_ratio"]


def two_tier_rim_document() -> MapDocument:
    """rim_document with its west play half sunk one tier and every rim vertex TIER_RIM_RISE_WORLD over the play half
    on its side, the case a review found the whole play median misjudging."""
    document: MapDocument = rim_document()
    is_west: np.ndarray = np.indices(document.heights.shape)[1] < SIDE_VERTICES // 2
    play_world: np.ndarray = np.where(is_west, -TIER_SPACING_WORLD, 0.0)
    playable: np.ndarray = document.heights == 0
    world: np.ndarray = np.where(playable, play_world, play_world + TIER_RIM_RISE_WORLD)
    return cast(MapDocument, SimpleNamespace(heights=np.rint(world / document.height_scale),
                                             height_scale=document.height_scale,
                                             playable_bounds=document.playable_bounds))


def test_tier_rim_rise_is_read_over_the_play_ground_beside_it() -> None:
    document: MapDocument = two_tier_rim_document()
    whole: census.RimProfile = census.measure_rim_profile(document)
    local: census.RimProfile = census.measure_rim_profile(document, reads_rim_rise_locally=True)
    # Over the whole play median, on the upper tier, the rim beside the sunk half stands too low to count.
    assert local["rim_area_share"] > whole["rim_area_share"] * TIER_RIM_MIN_GAIN_RATIO
    assert local["rim_perimeter_coverage"] > whole["rim_perimeter_coverage"]
    world: np.ndarray = document.heights * document.height_scale
    datum_world: np.ndarray = census.measure_local_play_median_world(world, census._build_rim_playable_mask(document))
    assert datum_world[SIDE_VERTICES // 2, 0] == -TIER_SPACING_WORLD
    assert datum_world[SIDE_VERTICES // 2, -1] == 0.0


@pytest.mark.parametrize("count", range(census.MIN_COMPARISON_MAPS + 1))
def test_all_metric_families_require_four_maps(count: int) -> None:
    current: census.CensusRow = frame_row("mountain", density=100.0,
        object_clustering_worst_ratio=1.0, object_clustering_ratio=1.0)
    current["terrain"]["rim_height_variation_ratio"] = 0.0
    peers: list[census.CensusRow] = [frame_row("mountain", object_clustering_worst_ratio=0.0,
        object_clustering_ratio=0.0) for _ in range(count)]
    result: census.CensusComparison = census.compare_rows(current, peers, {})
    for name in ("density_per_hectare", "rim_height_variation_ratio", "object_clustering_worst_ratio", "object_clustering_ratio"):
        metric: census.MetricComparison = result["metrics"][name]
        assert metric["comparison_count"] == count
        if count < census.MIN_COMPARISON_MAPS:
            assert metric["verdict"] == "unverified"
            assert {"metric": name, "comparison_count": count} in result["unverified_metrics"]
        else:
            assert metric["verdict"] in ("above", "below")
    if count < census.MIN_COMPARISON_MAPS:
        assert result["far_outside_iqr"] == result["near_outside_iqr"] == []


def test_category_clustering_exposes_uniform_trees_hidden_by_prop_piles() -> None:
    grid: np.ndarray = np.array([(x / GRID_SIDE_COUNT, y / GRID_SIDE_COUNT)
        for x in range(GRID_SIDE_COUNT) for y in range(GRID_SIDE_COUNT)])
    placements: list[SimpleNamespace] = [SimpleNamespace(type_crc=1, position=tuple(point)) for point in grid]
    placements.extend(SimpleNamespace(type_crc=2, position=(0., 0.)) for _ in range(len(grid)))
    placements.extend(SimpleNamespace(type_crc=3, position=(0., 0.)) for _ in range(len(grid)))
    placements.append(SimpleNamespace(type_crc=4, position=(0., 0.)))
    document: MapDocument = cast(MapDocument, SimpleNamespace(objects=placements))
    names: dict[int, str] = {1: "PROP_ENDOR_EVERGREENTREE00", 2: "PROP_ENDRROCK_CLUSTER_00",
        3: "PROP_RUINS", 4: "TREE_MARKER"}
    provider: TemplateProvider = cast(TemplateProvider, SimpleNamespace(type_name=lambda placed: names[placed.type_crc],
        category=lambda choice: "Marker" if choice.type_crc == 4 else "Prop"))
    measured: dict[str, float | None] = census.measure_category_clustering(document, provider, MAP_AREA_SQUARE_WORLD_UNITS)
    assert measured["trees"] > 1
    assert measured["rocks"] == measured["other_props"] == 0.0
    pooled: float = census.reference.compute_clustering_ratio(np.array([placed.position for placed in placements]),
        MAP_AREA_SQUARE_WORLD_UNITS)
    assert pooled < measured["trees"]
    document.objects = placements[:1]
    assert all(value is None for value in census.measure_category_clustering(document, provider, MAP_AREA_SQUARE_WORLD_UNITS).values())


def test_worst_clustering_ignores_categories_too_small_to_judge() -> None:
    """three off-planet pines decided the gate; a category under the minimum count no longer can."""
    clustering: dict[str, float | None] = {"trees": 3.0, "rocks": 1.2, "other_props": 0.8}
    small_trees: dict[str, int] = {"trees": census.MIN_WORST_CLUSTERING_CATEGORY_OBJECTS - 1,
                                   "rocks": census.MIN_WORST_CLUSTERING_CATEGORY_OBJECTS, "other_props": 0}
    assert census.find_worst_clustering_category(clustering, small_trees) == "rocks"
    assert census.find_worst_clustering_category(clustering, dict.fromkeys(clustering, 0)) is None


def test_worst_clustering_departure_names_its_category() -> None:
    current: census.CensusRow = frame_row("mountain", object_clustering_worst_ratio=2.0,
                                          object_clustering_worst_category="trees")
    peers: list[census.CensusRow] = [frame_row("mountain", object_clustering_worst_ratio=1.0)
                                     for _ in range(census.MIN_COMPARISON_MAPS)]
    result: census.CensusComparison = census.compare_rows(current, peers, {})
    assert result["metrics"]["object_clustering_worst_ratio"]["category"] == "trees"
    departures: list[census.MetricDeparture] = [
        departure for departure in result["far_outside_iqr"] + result["near_outside_iqr"]
        if departure["metric"] == "object_clustering_worst_ratio"]
    assert departures and departures[0]["hint"].startswith("The trees category sets this value.")


def test_layout_and_gameplay_small_cohorts_do_not_produce_departures() -> None:
    from test_agent_look import LAYOUT_POINTS
    from test_agent_gameplay_calibration import gameplay_row

    current: census.CensusRow = gameplay_row(0)
    current.update(source="document", layout_points=deepcopy(LAYOUT_POINTS))
    peers: list[census.CensusRow] = [gameplay_row(1)]
    peers[0]["layout_points"] = deepcopy(LAYOUT_POINTS)
    result: census.CensusComparison = census.compare_rows(current, peers, {})
    assert result["metrics"]["layout_similarity"]["verdict"] == "unverified"
    assert not result["gameplay_completeness"]["is_complete"]
    assert result["far_outside_iqr"] == result["near_outside_iqr"] == []


def test_height_deviation_above_hint_names_the_rim() -> None:
    """whole-map deviation 70.8 against Endor's 44.7 with the play area's own within its limits, and the
    rim rising 62.3 against 35.6; the hint said "Add broad hills" and the frame layer passed."""
    reference_row: census.CensusRow = frame_row("mountain", map=R48_REFERENCE_PATH)
    reference_row["terrain"].update(standard_deviation_world_units=ENDOR_DEVIATION_WORLD,
                                    playable_standard_deviation_world_units=ENDOR_PLAYABLE_DEVIATION_WORLD,
                                    rim_rise_world_units=ENDOR_RIM_RISE_WORLD)
    current: census.CensusRow = frame_row("mountain", source="document")
    current["terrain"].update(standard_deviation_world_units=R48_DEVIATION_WORLD,
                              playable_standard_deviation_world_units=R48_PLAYABLE_DEVIATION_WORLD,
                              rim_rise_world_units=R48_RIM_RISE_WORLD)
    result: census.CensusComparison = census.compare_rows(current, [reference_row], {"frame_type": "mountain"})
    hints: dict[str, str] = {item["metric"]: item["hint"]
                             for item in result["far_outside_iqr"] + result["near_outside_iqr"]}
    assert result["metrics"]["standard_deviation_world_units"]["verdict"] == "above"
    assert census.RIM_DEVIATION_HINT in hints["standard_deviation_world_units"]
    assert census.INTERIOR_RELIEF_HINT not in hints["standard_deviation_world_units"]
    assert result["metrics"][census.RIM_RISE_METRIC]["verdict"] == "above"
    assert census.RIM_RISE_HINT in hints[census.RIM_RISE_METRIC]
    assert tools_review.classify_metric_layer(census.RIM_RISE_METRIC) == "frame"


def test_flat_interior_and_tray_rim_are_far_departures_with_shaping_hints() -> None:
    interior: dict[str, float] = dict(playable_neighbour_rms_delta_world_units=SHIPPED_PLAYABLE_RELIEF_WORLD,
                                      standard_deviation_world_units=SHIPPED_STANDARD_DEVIATION_WORLD)
    # Peers on another planet leave no planet reference, so the pool alone judges.
    peers: list[census.CensusRow] = [frame_row("mountain", planet="Snow") for _ in range(census.MIN_COMPARISON_MAPS)]
    for row in peers:
        row["terrain"].update(interior)
    current: census.CensusRow = frame_row("mountain", source="document")
    current["terrain"].update(playable_neighbour_rms_delta_world_units=TRAY_PLAYABLE_RELIEF_WORLD,
                              standard_deviation_world_units=TRAY_STANDARD_DEVIATION_WORLD,
                              rim_relief_ratio=TRAY_RIM_RELIEF_RATIO)
    result: census.CensusComparison = census.compare_rows(current, peers, {"frame_type": "mountain"})
    hints: dict[str, str] = {item["metric"]: item["hint"] for item in result["far_outside_iqr"]}
    for name in census.INTERIOR_RELIEF_METRICS:
        assert census.INTERIOR_RELIEF_HINT in hints[name]
    assert "add interior hills and lower the rim peaks" in hints["rim_relief_ratio"]


def test_whole_map_rolling_share_within_cohort_after_frame() -> None:
    """relief left the forest map 0.117 rolling and the frame took it to 0.303, its rounded hills
    standing at 10-25 degrees over the whole border. A frame benched toward Endor's border keeps the map in the cohort."""
    document: MapDocument = MapDocument.new("land", patches=FRAMED_MAP_PATCHES)
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    run_tool(context, "shape_reference_relief", {"family": "temperate", "seed": TEMPERATE_RELIEF_SEED})
    run_tool(context, "frame_map", {"frame_type": "mountain", "seed": FRAME_SEED})
    rolling_share: float = float(relief_profile.is_rolling_slope(slope_rule.slope_plane(document.heights)).mean())
    assert rolling_share < MAX_FRAMED_ROLLING_SHARE
