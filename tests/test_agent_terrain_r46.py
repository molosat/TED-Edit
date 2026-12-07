"""channel course measuring, the straight_channel finding, River's learned bends and bank widening,
and smooth_relief's open-ground average. Synthetic maps only; no game data."""
from __future__ import annotations

import math

import numpy as np

from tededit import headless, paths, shaping, terrain_noise
from tededit.agent.authoring import water_profile
from tededit.agent import AgentContext, ToolResult, regularity, run_tool, tools_terrain
from tededit.document import MapDocument
from tededit.sidecar import Sidecar

MAP_PATCHES = "6x6"
SMALL_MAP_PATCHES = "4x4"
SEED = 7
RIVER_WIDTH_WORLD = 160.0
EDGE_MARGIN_WORLD = 300.0
# A half-sine course swinging 20% of its chord aside: one broad arc, above both natural floors.
SINE_SWING_CHORD_RATIO = 0.2
SINE_CHORD_WORLD = 4000.0
SINE_SAMPLE_COUNT = 81
MEANDER_SWING_WORLD = 80.0
MEANDER_WAVELENGTH_WORLD = 800.0
RATIO_TOLERANCE = 0.02
DEEP_CARVE_WORLD = 300.0
# Three widths of this bed (the bank cap) are under the preset's 80-unit bank, so the bank cannot widen.
NARROW_RIVER_WIDTH_WORLD = 20.0
SHALLOW_RIVER_BANK_WORLD = paths.PRESETS["River"].bank
# carve_path reports the bank rounded to a tenth.
BANK_ROUNDING_WORLD = 0.05
# Flat ground with a tall held plateau beside it: the plain low-pass lifts the open ground next to the plateau.
OPEN_HEIGHT_WORLD = 0.0
HELD_HEIGHT_WORLD = 200.0
FEATURE_SCALE_WORLD = 300.0
GRID_SIDE_VERTICES = 61
MIN_PLAIN_BLEED_WORLD = 1.0
OPEN_BLEED_TOLERANCE_WORLD = 1e-6
FOLD_WAVELENGTH_WORLD = 80.0
FOLD_AMPLITUDE_WORLD = 6.0
HEAP_HEIGHT_WORLD = 150.0
BASE_HEIGHT_WORLD = 50.0


def make_context(planet: str, patches: str = MAP_PATCHES) -> AgentContext:
    document: MapDocument = MapDocument.new("land", patches=patches)
    document.set_field("map.planet_name", None, planet)
    return AgentContext(document, None, headless.provider_for(document, None))


def side_world(document: MapDocument) -> float:
    return (document.width - 1) * shaping.CELL


def straight_river_points(document: MapDocument) -> list[list[float]]:
    middle_world: float = side_world(document) / 2
    return [[EDGE_MARGIN_WORLD, middle_world], [side_world(document) - EDGE_MARGIN_WORLD, middle_world]]


def sine_course_world() -> np.ndarray:
    along_world: np.ndarray = np.linspace(0.0, SINE_CHORD_WORLD, SINE_SAMPLE_COUNT)
    swing_world: np.ndarray = SINE_SWING_CHORD_RATIO * SINE_CHORD_WORLD * np.sin(np.pi * along_world / SINE_CHORD_WORLD)
    return np.column_stack((along_world, swing_world))


def meandering_sine_course_world() -> np.ndarray:
    """sine_course_world with meanders across it: a smooth arc alone holds straight reaches past the shipped ceiling."""
    course: np.ndarray = sine_course_world()
    course[:, 1] += MEANDER_SWING_WORLD * np.sin(2 * np.pi * course[:, 0] / MEANDER_WAVELENGTH_WORLD)
    return course


def stored_course(document: MapDocument) -> water_profile.ChannelCourse:
    return water_profile.measure_channel_course(np.asarray(document.sidecar.paths[-1].points, dtype=np.float64))


def test_channel_course_reads_straight_lines_and_bends() -> None:
    straight: water_profile.ChannelCourse = water_profile.measure_channel_course(
        np.array([[0.0, 0.0], [SINE_CHORD_WORLD, 0.0]]))
    assert straight.sinuosity_ratio == 1.0 and straight.excursion_chord_ratio == 0.0
    bent: water_profile.ChannelCourse = water_profile.measure_channel_course(sine_course_world())
    assert math.isclose(bent.excursion_chord_ratio, SINE_SWING_CHORD_RATIO, abs_tol=RATIO_TOLERANCE)
    assert bent.sinuosity_ratio > regularity.MIN_NATURAL_CHANNEL_SINUOSITY_RATIO
    assert regularity.is_straight_channel_course(straight)
    assert not regularity.is_straight_channel_course(bent)


def test_straight_stored_channels_are_findings_but_roads_bends_and_canals_are_not() -> None:
    document: MapDocument = make_context("Naboo").document
    straight_points: tuple[tuple[float, float], ...] = tuple(map(tuple, straight_river_points(document)))
    bent_points: tuple[tuple[float, float], ...] = tuple(map(tuple, meandering_sine_course_world() + EDGE_MARGIN_WORLD))
    document.set_sidecar(Sidecar(paths=(
        paths.StoredPath("Straight river", straight_points, paths.PRESETS["River"]),
        paths.StoredPath("Straight road", straight_points, paths.PRESETS["Dirt road"]),
        paths.StoredPath("Bent river", bent_points, paths.PRESETS["River"]))), label="Record test channels")
    findings: list[regularity.Finding] = regularity.find_straight_channels(document)
    assert [finding["kind"] for finding in findings] == ["straight_channel"]
    assert findings[0]["location"]["start_world_units"] == list(straight_points[0])
    assert findings[0]["size"]["sinuosity_ratio"] < regularity.MIN_NATURAL_CHANNEL_SINUOSITY_RATIO
    assert "straight_channel" in {finding["kind"] for finding in regularity.find_regular_shapes(document)["findings"]}
    document.set_field("map.planet_name", None, "Mandalore")
    assert regularity.find_straight_channels(document) == []


def test_meander_bends_swing_to_the_asked_excursion_and_keep_their_ends() -> None:
    points: tuple[tuple[float, float], ...] = ((0.0, 0.0), (SINE_CHORD_WORLD, 0.0))
    excursion_world: float = SINE_SWING_CHORD_RATIO * SINE_CHORD_WORLD
    plain: np.ndarray
    plain, _ = terrain_noise.meander_curve(points, RIVER_WIDTH_WORLD, 0.0, SEED)
    bent: np.ndarray
    bent, _ = terrain_noise.meander_curve(points, RIVER_WIDTH_WORLD, 0.0, SEED, bend_excursion_world=excursion_world)
    assert math.isclose(float(np.abs(bent[:, 1]).max()), excursion_world, rel_tol=RATIO_TOLERANCE)
    np.testing.assert_allclose(bent[[0, -1]], plain[[0, -1]], atol=OPEN_BLEED_TOLERANCE_WORLD)
    assert not regularity.is_straight_channel_course(water_profile.measure_channel_course(bent))


def test_straight_river_gets_learned_bends_without_a_straightness_warning() -> None:
    context: AgentContext = make_context("Naboo")
    result: ToolResult = run_tool(context, "carve_path", {
        "recipe": "River", "points": straight_river_points(context.document), "texture_slot": 0,
        "width": RIVER_WIDTH_WORLD, "seed": SEED})
    assert result.data["river_bend_world_units"] > 0
    assert not regularity.is_straight_channel_course(stored_course(context.document))
    assert not any("straight" in warning for warning in result.data.get("warnings", []))
    assert regularity.find_straight_channels(context.document) == []


def test_straight_river_without_meander_warns_with_its_course() -> None:
    context: AgentContext = make_context("Naboo")
    result: ToolResult = run_tool(context, "carve_path", {
        "recipe": "River", "points": straight_river_points(context.document), "texture_slot": 0, "meander": 0})
    assert any("ruler straight" in warning and "sinuosity 1.00" in warning for warning in result.data["warnings"])
    assert "river_bend_world_units" not in result.data


def test_urban_river_stays_a_straight_canal() -> None:
    context: AgentContext = make_context("Mandalore")
    result: ToolResult = run_tool(context, "carve_path", {
        "recipe": "River", "points": straight_river_points(context.document), "texture_slot": 0, "meander": 0})
    assert "river_bend_world_units" not in result.data
    assert regularity.find_straight_channels(context.document) == []


def test_deep_river_widens_its_bank_until_walls_meet_the_cliff_tilt() -> None:
    # A dry canyon: a wet River refuses a 300 carve since an earlier run (tools_water.plan_river_water).
    context: AgentContext = make_context("Tatooine")
    result: ToolResult = run_tool(context, "carve_path", {
        "recipe": "River", "points": straight_river_points(context.document), "texture_slot": 0, "meander": 0,
        "width": RIVER_WIDTH_WORLD, "carve_depth": DEEP_CARVE_WORLD})
    tilt_degrees: float = tools_terrain._read_cliff_tilt_degrees(context.document)
    assert result.data["bank_world_units"] > SHALLOW_RIVER_BANK_WORLD
    assert result.data["wall_slope_degrees"] <= tilt_degrees
    assert math.isclose(context.document.sidecar.paths[-1].recipe.bank, result.data["bank_world_units"],
                        abs_tol=BANK_ROUNDING_WORLD)
    assert not any("River walls" in warning for warning in result.data["warnings"])


def test_narrow_deep_river_warns_with_its_wall_numbers_when_the_bank_cannot_widen() -> None:
    # A dry canyon: a wet River refuses a 300 carve since an earlier run (tools_water.plan_river_water).
    context: AgentContext = make_context("Tatooine")
    result: ToolResult = run_tool(context, "carve_path", {
        "recipe": "River", "points": straight_river_points(context.document), "texture_slot": 0, "meander": 0,
        "width": NARROW_RIVER_WIDTH_WORLD, "carve_depth": DEEP_CARVE_WORLD})
    assert result.data["bank_world_units"] == SHALLOW_RIVER_BANK_WORLD
    assert any(warning.startswith("River walls stand at") and "cliff tilt" in warning
               for warning in result.data["warnings"])


def test_open_ground_low_pass_ignores_held_heights() -> None:
    shape: tuple[int, int] = (GRID_SIDE_VERTICES, GRID_SIDE_VERTICES)
    heights_world: np.ndarray = np.full(shape, OPEN_HEIGHT_WORLD)
    held: np.ndarray = np.zeros(shape, dtype=bool)
    held[:, : shape[1] // 2] = True
    heights_world[held] = HELD_HEIGHT_WORLD
    plain_world: np.ndarray = terrain_noise.low_pass_world(heights_world, FEATURE_SCALE_WORLD)
    open_world: np.ndarray = terrain_noise.low_pass_open_world(heights_world, FEATURE_SCALE_WORLD, held)
    assert plain_world[~held].max() > OPEN_HEIGHT_WORLD + MIN_PLAIN_BLEED_WORLD
    np.testing.assert_allclose(open_world[~held], OPEN_HEIGHT_WORLD, atol=OPEN_BLEED_TOLERANCE_WORLD)


def test_smooth_relief_never_raises_fine_relief_beside_held_heaps() -> None:
    context: AgentContext = make_context("Endor", SMALL_MAP_PATCHES)
    document: MapDocument = context.document
    grid_y: np.ndarray
    grid_x: np.ndarray
    grid_y, grid_x = np.indices(document.heights.shape, dtype=np.float64) * shaping.CELL
    folds_world: np.ndarray = FOLD_AMPLITUDE_WORLD * np.sin(2 * math.pi * (grid_x + grid_y) / FOLD_WAVELENGTH_WORLD)
    heaps: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    heaps[:, : document.width // 3] = True
    heights_world: np.ndarray = BASE_HEIGHT_WORLD + np.where(heaps, HEAP_HEIGHT_WORLD, folds_world)
    document.heights[:] = np.rint(heights_world / document.height_scale).astype(np.int16)
    tools_terrain.GENERATED_HEAP_CELLS[document] = heaps
    before: np.ndarray = document.heights.copy()
    result: ToolResult = run_tool(context, "smooth_relief", {"keep_heaps": True, "blend": 1.0})
    assert result.data["fine_relief_rms_after_world_units"] <= result.data["fine_relief_rms_before_world_units"]
    np.testing.assert_array_equal(document.heights[heaps], before[heaps])
    assert not any("Fine relief rose" in warning for warning in result.data.get("warnings", []))
