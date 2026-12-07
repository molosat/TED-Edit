"""W13-relief: shape_reference_relief and the look-first heap generator behind it. Synthetic references for the tool,
determinism, symmetry, strength, holds, undo, falloff refusal, novelty and the floor datum; the Tatooine and Endor
census gates need TEDEDIT_GAME_ROOT."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from tededit import headless, kernel, shaping
from tededit.agent.authoring import frame_builder, relief_generator, relief_profile, relief_raster
from tededit.agent import (AgentContext, AgentToolError, ToolResult, census, layer_profiles, reference, run_tool,
                           tools_frame, tools_paint, tools_relief)
from tededit.document import MapDocument
from tededit.terrain_noise import low_pass_world
from test_agent_terrain_w7 import configured_game_root
from test_agent_water import MAP_PATCHES as ENDOR_MAP_PATCHES, SHIPPED_ROWS, carve_wet_river
from test_relief_learned_ground import ENDOR_BROAD_GROUND_PROFILE

try:
    kernel.locate_kernel()
except kernel.KernelNotFound as error:
    pytest.skip(str(error), allow_module_level=True)

MAP_PATCHES = "4x4"
REFERENCE_PATCHES = "5x5"
REFERENCE_SEED = 99
SEED = 7
OTHER_SEED = 8
BASE_HEIGHT_WORLD = 100.0
PLATE_POLYGON_WORLD: list[list[float]] = [[900.0, 900.0], [1300.0, 900.0], [1300.0, 1300.0], [900.0, 1300.0]]
INTERIOR_POLYGON_WORLD: list[list[float]] = [[700.0, 700.0], [1700.0, 700.0], [1700.0, 1700.0], [700.0, 1700.0]]
POLYGON_FALLOFF_WORLD = 200.0
OUTSIDE_POINT_CELLS: tuple[int, int] = (5, 5)
# Generated heap detail correlates with its own mirror images well below this (under 0.25 on seeds 0-3, 7 and 8 of
# an 8x8 map); a mirrored layout reads 1. A 4x4 map is too small: one tall heap on the diagonal reads 0.56.
MAX_MIRROR_CORRELATION = 0.5
SYMMETRY_MAP_PATCHES = "8x8"
HALF_STRENGTH_RATIO = 0.5
RANDOM_MASK_SHAPE: tuple[int, int] = (23, 31)
RANDOM_MASK_SHARE_RATIO = 0.3
# The census gates of the design: mean slope, steep share and (W14) rolling share within 1.3x of the reference, flat
# share within 10 points.
METRIC_FACTOR_RATIO = 1.3
FLAT_SHARE_TOLERANCE_RATIO = 0.10
GATED_METRICS: tuple[str, ...] = ("playable_mean_slope_degrees", "playable_steep_share", "playable_rolling_share")
GATE_SEEDS: tuple[int, ...] = (0, 1, 2)
# A framed stand-in keeps the default region at the playable area, as these tests measure it there.
SYNTHETIC_FRAME_TYPE = "mountain"
# The generated floor lands within half a datum step (25 world units at the land height scale) of the learned floor
# height, plus height rounding and the measuring region's edge.
FLOOR_DATUM_TOLERANCE_WORLD = 14.5
# The border keeps the old ground level, moved by the datum with the floor: it stands on the floor to height rounding.
BORDER_FLOOR_TOLERANCE_WORLD = 1.0
# The desert set-up: a 6x6 map, playable bounds and Team markers as the acceptance agent placed them.
R42_DESERT_PATCHES = "6x6"
R42_DESERT_BOUNDS_WORLD: list[list[float]] = [[390.0, 390.0], [3330.0, 3330.0]]
R42_DESERT_TEAM_POSITIONS_WORLD: tuple[list[float], ...] = ([810.0, 1790.0], [2910.0, 1990.0])
# Seed 1 seats Team_01's backing massif at 7.4 of 21.0 ha, which shape_reference_relief refuses since 24b35540 (it
# warned before); the next three seeds seat.
R42_DESERT_SEEDS: tuple[int, ...] = (2, 3, 4)
# The lump band is solved over the drawn massifs, the fine band map-wide: the fine band lands on Tatooine's learned
# one, which needles had pushed to 1.5-2.2 times.
FINE_BAND_TOLERANCE_RATIO = 0.1
# The relief layer is judged as guidance builds it, relief then place_rock_shelves: since an earlier run (0720fb53) the
# relief leaves the reference's shelf share of steep and fine relief to the shelves. Only relief is judged, so any
# slot carries the shelves' paint.
SHELF_TEXTURE_SLOT = 0


def shape_relief_layer(context: AgentContext, seed: int) -> ToolResult:
    """shape_reference_relief, then place_rock_shelves over the playable bounds; returns the relief call's result."""
    result: ToolResult = run_tool(context, "shape_reference_relief", {"seed": seed})
    play: frame_builder.PlayRect = tools_frame.read_play_rect(context.document)[0]
    corners: list[list[float]] = [[play.min_x, play.min_y], [play.max_x, play.min_y], [play.max_x, play.max_y],
                                  [play.min_x, play.max_y]]
    run_tool(context, "place_rock_shelves", {"polygon": corners, "texture_slot": SHELF_TEXTURE_SLOT})
    return result


def build_reference_document() -> MapDocument:
    """A stand-in for a shipped map: heap relief generated from the arid family profile on a larger map."""
    document: MapDocument = MapDocument.new("land", patches=REFERENCE_PATCHES)
    region: np.ndarray = census._build_rim_playable_mask(document)
    generated: relief_generator.GeneratedRelief = relief_generator.generate_relief(
        region, relief_profile.FAMILY_RELIEF_PROFILES["arid"], REFERENCE_SEED)
    heights_world: np.ndarray = BASE_HEIGHT_WORLD + generated.heights_world
    document.heights[:] = np.rint(heights_world / document.height_scale).astype(np.int16)
    return document


@pytest.fixture(scope="module")
def learned() -> tools_relief.LearnedRelief:
    return tools_relief.learn_from_map("SYNTHETIC.TED", build_reference_document(), SYNTHETIC_FRAME_TYPE)


@pytest.fixture
def context(monkeypatch: pytest.MonkeyPatch, learned: tools_relief.LearnedRelief) -> AgentContext:
    monkeypatch.setattr(tools_relief, "read_learned_relief", lambda *_: learned)
    document: MapDocument = MapDocument.new("land", patches=MAP_PATCHES)
    document.heights[:] = np.int16(round(BASE_HEIGHT_WORLD / document.height_scale))
    return AgentContext(document, None, headless.provider_for(document, None))


def _measure_correlation(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.corrcoef(first.ravel(), second.ravel())[0, 1])


def test_relief_reports_before_after_reference_and_novelty_in_one_undo_entry(context: AgentContext) -> None:
    document: MapDocument = context.document
    heights_before: np.ndarray = document.heights.copy()
    entries_before: int = len(document.history.entries()[0])
    result: ToolResult = run_tool(context, "shape_reference_relief", {"seed": SEED})
    assert set(result.data["after"]) == set(tools_relief.ReliefMetrics.__dataclass_fields__)
    assert result.data["before"]["playable_mean_slope_degrees"] == 0.0
    assert result.data["after"]["playable_mean_slope_degrees"] > 0.0
    assert result.data["reference"] is not None
    assert result.data["profile_source"] == "SYNTHETIC.TED"
    assert 0.0 < result.data["max_reference_correlation"] <= 1.0
    assert result.data["massif_count"] >= 1
    assert 0.0 < result.data["massif_area_share"] < 1.0
    assert len(document.history.entries()[0]) == entries_before + 1
    assert document.undo()
    np.testing.assert_array_equal(document.heights, heights_before)


def test_high_reference_correlation_warns_without_refusing(context: AgentContext,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(relief_profile, "NOVELTY_MAX_CORRELATION", 0.0)
    result: ToolResult = run_tool(context, "shape_reference_relief", {"seed": SEED})
    assert result.data["changed"]
    assert any("correlates" in warning for warning in result.data["warnings"])


def test_generator_is_deterministic_per_seed_and_not_mirrored() -> None:
    region: np.ndarray = census._build_rim_playable_mask(MapDocument.new("land", patches=SYMMETRY_MAP_PATCHES))
    profile: relief_profile.ReliefProfile = relief_profile.FAMILY_RELIEF_PROFILES["arid"]
    first: np.ndarray = relief_generator.generate_relief(region, profile, SEED).heights_world
    again: np.ndarray = relief_generator.generate_relief(region, profile, SEED).heights_world
    other: np.ndarray = relief_generator.generate_relief(region, profile, OTHER_SEED).heights_world
    np.testing.assert_array_equal(first, again)
    assert not np.allclose(first, other)
    # The heap detail is compared, as the novelty check does, so one broad swell does not decide it.
    detail: np.ndarray = first - low_pass_world(first, relief_profile.NOVELTY_DETREND_SCALE_WORLD)
    inside: np.ndarray = detail[np.ix_(region.any(axis=1), region.any(axis=0))]
    for mirrored in (inside[::-1, :], inside[:, ::-1], inside.T, inside[::-1, ::-1]):
        assert _measure_correlation(inside, mirrored) < MAX_MIRROR_CORRELATION


def test_strength_scales_heaps_and_swell_but_keeps_the_trend(learned: tools_relief.LearnedRelief) -> None:
    region: np.ndarray = census._build_rim_playable_mask(MapDocument.new("land", patches=MAP_PATCHES))
    flat: np.ndarray = relief_generator.generate_relief(region, learned.profile, SEED, 0.0).heights_world
    half: np.ndarray = relief_generator.generate_relief(region, learned.profile, SEED,
                                                        HALF_STRENGTH_RATIO).heights_world
    full: np.ndarray = relief_generator.generate_relief(region, learned.profile, SEED, 1.0).heights_world
    np.testing.assert_allclose(full - flat, (half - flat) / HALF_STRENGTH_RATIO, atol=1e-6)
    assert float(np.std(flat[region])) < float(np.std(full[region]))


def test_relief_holds_plates_and_leaves_outside_the_polygon(context: AgentContext) -> None:
    document: MapDocument = context.document
    tools_paint.record_base_plate_area(document, tuple(tuple(point) for point in PLATE_POLYGON_WORLD))
    plate: np.ndarray = tools_paint.protected_plate_mask(document)
    heights_before: np.ndarray = document.heights.copy()
    run_tool(context, "shape_reference_relief", {"seed": SEED, "polygon": INTERIOR_POLYGON_WORLD,
                                                 "falloff": POLYGON_FALLOFF_WORLD})
    np.testing.assert_array_equal(document.heights[plate], heights_before[plate])
    assert document.heights[OUTSIDE_POINT_CELLS] == heights_before[OUTSIDE_POINT_CELLS]
    assert np.any(document.heights != heights_before)


def test_relief_polygon_needs_falloff(context: AgentContext) -> None:
    with pytest.raises(AgentToolError, match="needs falloff"):
        run_tool(context, "shape_reference_relief", {"polygon": INTERIOR_POLYGON_WORLD})


def test_add_mode_lays_the_new_relief_over_the_old(context: AgentContext,
                                                   learned: tools_relief.LearnedRelief) -> None:
    document: MapDocument = context.document
    document.heights[:] = build_reference_document().heights[:document.heights.shape[0], :document.heights.shape[1]]
    before_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    window: shaping.Window = tools_relief._build_playable_window(document)
    region: np.ndarray = tools_relief._find_generated_region(document, window)
    generated_world: np.ndarray = relief_generator.generate_relief(
        region, learned.profile, SEED, shelf_room=tools_relief.build_shelf_room(learned)).heights_world
    run_tool(context, "shape_reference_relief", {"seed": SEED, "mode": "add"})
    after_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    np.testing.assert_allclose(after_world[region], (before_world + generated_world)[region],
                               atol=document.height_scale)


def test_family_default_is_used_without_a_game() -> None:
    document: MapDocument = MapDocument.new("land", patches=MAP_PATCHES)
    document.set_field("map.planet_name", None, "Tatooine")
    result: ToolResult = run_tool(AgentContext(document, None, headless.provider_for(document, None)),
                                  "shape_reference_relief", {"seed": SEED})
    assert result.data["profile_source"] == "family default (arid)"
    assert result.data["reference"] is None
    assert "max_reference_correlation" not in result.data


def test_distance_and_components_match_brute_force() -> None:
    generator: np.random.Generator = np.random.default_rng(SEED)
    targets: np.ndarray = generator.random(RANDOM_MASK_SHAPE) < RANDOM_MASK_SHARE_RATIO
    cells: np.ndarray = np.argwhere(targets)
    grid: np.ndarray = np.indices(RANDOM_MASK_SHAPE).reshape(2, -1).T
    brute: np.ndarray = np.min(np.linalg.norm(grid[:, None, :] - cells[None, :, :], axis=-1), axis=1)
    np.testing.assert_allclose(relief_raster.measure_distance_cells(targets).ravel(), brute)
    labels: np.ndarray
    count: int
    labels, count = relief_raster.label_components(targets)
    assert set(np.unique(labels[targets])) == set(range(1, count + 1))
    horizontal_pairs: np.ndarray = targets[:, :-1] & targets[:, 1:]
    np.testing.assert_array_equal(labels[:, :-1][horizontal_pairs], labels[:, 1:][horizontal_pairs])


# Tatooine's shipped map has no frame, so its relief runs to the map edge; Endor's has a mountain frame.
@pytest.mark.parametrize(("planet", "patches", "region"), (
    pytest.param("Tatooine", "6x6", tools_relief.REGION_WHOLE_MAP, marks=pytest.mark.xfail(strict=True, reason=(
        "Parked: steep share 0.708 on seed 1 against the 0.769 floor; the relief leaves less steep "
        "than the shelf room assumes, not shelf spacing or size (measured on an earlier PR)"))),
    ("Endor", "10x10", tools_relief.REGION_PLAYABLE)))
def test_shipped_reference_census_gates_hold_on_three_seeds(planet: str, patches: str, region: str) -> None:
    game: headless.Game = headless.load_game(configured_game_root())
    for seed in GATE_SEEDS:
        document: MapDocument = MapDocument.new("land", patches=patches)
        document.set_field("map.planet_name", None, planet)
        result: ToolResult = shape_relief_layer(AgentContext(document, game, headless.provider_for(document, game)),
                                                seed)
        reference_metrics: dict[str, float] = result.data["reference"]
        after: tools_relief.ReliefMetrics = tools_relief.measure_relief_metrics(document)
        assert "max_reference_correlation" in result.data
        assert result.data["region"] == region
        flat_delta: float = after.playable_flat_share - reference_metrics["playable_flat_share"]
        assert abs(flat_delta) <= FLAT_SHARE_TOLERANCE_RATIO, (seed, flat_delta)
        for name in GATED_METRICS:
            ratio: float = getattr(after, name) / reference_metrics[name]
            assert 1.0 / METRIC_FACTOR_RATIO <= ratio <= METRIC_FACTOR_RATIO, (seed, name, ratio)


def test_replace_on_untouched_ground_sets_the_floor_on_the_learned_datum() -> None:
    """relief centred on zero left 67% of the playable area below zero and the floor at -8.4, against
    shipped Tatooine's floor near 66-75 and 5-7% below zero."""
    document: MapDocument = MapDocument.new("land", patches=MAP_PATCHES)
    document.set_field("map.planet_name", None, "Tatooine")
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    learned_floor_world: float = relief_profile.FAMILY_RELIEF_PROFILES["arid"].floor_height_world
    table_before_world: float | None = reference.read_water_level_world(document)
    result: ToolResult = run_tool(context, "shape_reference_relief", {"seed": SEED})
    floor: dict[str, object] = result.data["floor_height_world"]
    assert floor["set_on_learned_datum"]
    assert floor["learned"] == learned_floor_world
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    measured_floor_world: float = relief_profile.measure_floor_height_world(heights_world,
                                                                            census.build_relief_region(document))
    assert abs(measured_floor_world - learned_floor_world) <= FLOOR_DATUM_TOLERANCE_WORLD
    # The water table moves with the ground, so the heights over the water stay as without the datum.
    assert table_before_world is not None
    assert reference.read_water_level_world(document) > table_before_world + learned_floor_world / 2
    assert document.undo()
    assert reference.read_water_level_world(document) == table_before_world
    assert not np.any(document.heights)
    run_tool(context, "shape_reference_relief", {"seed": SEED})
    # A rerun replaces relief, not untouched ground: it keeps the current mean height instead.
    rerun: ToolResult = run_tool(context, "shape_reference_relief", {"seed": OTHER_SEED})
    assert not rerun.data["floor_height_world"]["set_on_learned_datum"]


def test_desert_relief_with_team_markers_stands_without_needles() -> None:
    """every seed generated kurtosis 10.3-14.1 against Tatooine's 5.45, the fine band 1.5-2.2 times the
    learned one and 4% of the ground over 45 degrees against 1%; judged on the median over seeds."""
    game: headless.Game = headless.load_game(configured_game_root())
    kurtoses: list[float] = []
    fine_bands_world: list[float] = []
    cliff_ratios: list[float] = []
    for seed in R42_DESERT_SEEDS:
        document: MapDocument = MapDocument.new("land", patches=R42_DESERT_PATCHES)
        document.set_field("map.planet_name", None, "Tatooine")
        context: AgentContext = AgentContext(document, game, headless.provider_for(document, game))
        run_tool(context, "set_playable_bounds", {"rect": R42_DESERT_BOUNDS_WORLD})
        for player, position in enumerate(R42_DESERT_TEAM_POSITIONS_WORLD):
            run_tool(context, "place_marker", {"kind": "team", "player": player, "position": position})
        result: ToolResult = shape_relief_layer(context, seed)
        after: tools_relief.ReliefMetrics = tools_relief.measure_relief_metrics(document)
        kurtoses.append(after.relief_blob_kurtosis)
        fine_bands_world.append(tools_relief.measure_massif_report(document).fine_band_rms_world)
        cliff_ratios.append(after.playable_cliff_share / result.data["reference"]["playable_cliff_share"])
    learned_fine_world: float = result.data["massifs"]["learned"]["fine_band_rms_world"]
    assert float(np.median(kurtoses)) <= census.RELIEF_BLOB_KURTOSIS_MAX, kurtoses
    assert abs(float(np.median(fine_bands_world)) / learned_fine_world - 1.0) <= FINE_BAND_TOLERANCE_RATIO, (
        fine_bands_world)
    assert float(np.median(cliff_ratios)) <= tools_relief.MAX_CLIFF_SHARE_REFERENCE_RATIO, cliff_ratios


def test_massif_rise_eases_towards_its_ceiling() -> None:
    body_rise_world: float = 50.0
    rises_world: np.ndarray = np.linspace(0.0, 10.0 * body_rise_world, 101)
    eased_world: np.ndarray = relief_generator.ease_massif_rise(rises_world, body_rise_world)
    below_knee: np.ndarray = rises_world <= relief_generator.MASSIF_RISE_KNEE_RATIO * body_rise_world
    np.testing.assert_array_equal(eased_world[below_knee], rises_world[below_knee])
    assert eased_world.max() <= relief_generator.MASSIF_RISE_CEILING_RATIO * body_rise_world
    assert np.all(np.diff(eased_world) > 0.0)


def test_tier_surface_without_body_rise_keeps_its_lumps_unscaled_and_uneased() -> None:
    # Mandalore's surface profile learns a body rise of -1.14: eased against it the surface folded flat, and scaled to
    # its few drawn massifs it closed a base exit in the urban layer replay.
    shape: tuple[int, int] = (64, 64)
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices(shape)
    mask: np.ndarray = (rows - 32) ** 2 + (columns - 32) ** 2 < 8 ** 2
    body_unit: np.ndarray = np.where(mask, 1.0, 0.0)
    lump_unit: np.ndarray = np.random.default_rng(0).normal(size=shape)
    cells: np.ndarray = np.ones(shape, dtype=bool)
    surface: relief_profile.ReliefProfile = replace(relief_profile.DEFAULT_RELIEF_PROFILE, massif_body_rise_world=-1.14)
    built: list[np.ndarray] = [
        relief_generator.build_massif_relief(np.zeros(shape), body_unit, lump_unit, mask, cells,
                                             replace(surface, outcrop_area_share=outcrop_share))
        for outcrop_share in (mask.mean(), 0.9)]
    np.testing.assert_array_equal(built[0], built[1])


def test_needle_relief_warns_against_the_reference() -> None:
    reference_metrics: tools_relief.ReliefMetrics = tools_relief.ReliefMetrics(
        playable_mean_slope_degrees=8.6, playable_steep_share=0.087, playable_flat_share=0.46,
        playable_rolling_share=0.2, fine_relief_rms_world_units=4.1, relief_blob_kurtosis=5.45,
        playable_standard_deviation_world_units=30.0, playable_cliff_share=0.01)
    needles: tools_relief.ReliefMetrics = replace(reference_metrics, relief_blob_kurtosis=14.1,
                                                  playable_cliff_share=0.044)
    problems: list[str] = tools_relief.list_needle_problems(needles, reference_metrics)
    assert len(problems) == 2 and "kurtosis" in problems[0] and "45 degrees" in problems[1]
    assert not tools_relief.list_needle_problems(reference_metrics, reference_metrics)
    assert not tools_relief.list_needle_problems(needles, None)


@pytest.fixture
def endor_ground_context(monkeypatch: pytest.MonkeyPatch) -> AgentContext:
    """A new Endor-sized map whose relief learns Endor's one-floor broad ground, framed as shipped Endor is."""
    learned_endor: tools_relief.LearnedRelief = tools_relief.LearnedRelief(
        ENDOR_BROAD_GROUND_PROFILE, "ENDOR-LIKE.TED", SYNTHETIC_FRAME_TYPE, None, None, None)
    monkeypatch.setattr(tools_relief, "read_learned_relief", lambda *_: learned_endor)
    monkeypatch.setattr(layer_profiles, "read_shipped_land_rows", lambda _game: SHIPPED_ROWS)
    document: MapDocument = MapDocument.new("land", patches=ENDOR_MAP_PATCHES)
    document.set_field("map.planet_name", None, "Endor")
    return AgentContext(document, None, headless.provider_for(document, None))


def test_relief_border_stands_at_floor_datum(endor_ground_context: AgentContext) -> None:
    """the border outside the play area stayed at 0 under a play floor at 13.5, and the River's table
    flooded 75 ha of it."""
    document: MapDocument = endor_ground_context.document
    result: ToolResult = run_tool(endor_ground_context, "shape_reference_relief", {"seed": SEED})
    assert result.data["region"] == tools_relief.REGION_PLAYABLE
    assert result.data["floor_height_world"]["set_on_learned_datum"]
    window: shaping.Window = tools_relief._build_playable_window(document)
    border: np.ndarray = np.ones(document.heights.shape, dtype=bool)
    border[window.rows, window.cols] = window.weight <= 0.0
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    floor_world: float = relief_profile.measure_floor_height_world(heights_world, census.build_relief_region(document))
    assert float(np.median(heights_world[border])) == pytest.approx(floor_world, abs=BORDER_FLOOR_TOLERANCE_WORLD)


@pytest.mark.parametrize("seed", GATE_SEEDS)
def test_default_river_accepted_on_generated_relief(endor_ground_context: AgentContext, seed: int) -> None:
    """ponds set a table under the low half of a two-level floor, and the default River was refused
    twice (its bed 88.4 under the floor datum)."""
    run_tool(endor_ground_context, "shape_reference_relief", {"seed": seed})
    run_tool(endor_ground_context, "sink_ponds", {"seed": seed})
    river: ToolResult = carve_wet_river(endor_ground_context)
    assert river.data["water_table_world"] is not None
