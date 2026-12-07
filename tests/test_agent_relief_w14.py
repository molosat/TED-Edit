"""W14/W15-relief: rolling flanks (the generator meets the learned rolling share with rolling ground or heap aprons,
its rolling ground forms no parallel crest families, and its band rolls like the learned band), the whole-map default
region for unframed references, the relief rerun limit and replace guard, and carve_path ends on the map edge running
off the map instead of leaving an uncarved stub. No game install is needed; the shipped-reference gates live in
test_agent_relief_w13."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from tededit import headless, kernel, shaping, slope_rule
from tededit.agent.authoring import relief_generator, relief_profile, relief_raster
from tededit.agent import AgentContext, AgentToolError, ToolResult, census, run_tool, tools_relief
from tededit.document import MapDocument
from test_agent_relief_w13 import build_reference_document

try:
    kernel.locate_kernel()
except kernel.KernelNotFound as error:
    pytest.skip(str(error), allow_module_level=True)

MAP_PATCHES = "4x4"
GENERATOR_MAP_PATCHES = "8x8"
SEED = 7
BASE_HEIGHT_WORLD = 100.0
FRAMED_TYPE = "mountain"
# The census rolling gate of the design: within 1.3x of the target.
ROLLING_FACTOR_RATIO = 1.3
# Parallel crest families: the median, over 1000-unit windows at least 8% rolling open ground (clear of the generated
# heaps), of how much those flanks face one direction. Shipped maps read 0.18-0.39 with outcrops excluded (Tatooine
# 0.27, Hoth 0.18, Yavin 0.22, Dagobah 0.21, Endor 0.39; Saleucami's terraces 0.65). On the arid profile (seeds 0, 1,
# 2, 7) the wave-train dunes of 3f7e4dd0 read 0.77-0.96, the short dunes of 60859d38 0.17-0.33 and the W15 rolling
# ground 0.17-0.22. Excluding the heap mask, not find_outcrops: the band's billows read as outcrop by roughness.
COHERENCE_WINDOW_WORLD = 1000.0
COHERENCE_MIN_FLANK_RATIO = 0.08
COHERENCE_HEAP_CLEARANCE_STEPS = 6
MAX_MEDIAN_CREST_COHERENCE = 0.6
TERRACE_LOW_RATIO = 0.45
TERRACE_HIGH_RATIO = 0.55
TERRACE_HEIGHT_WORLD = 120.0
TERRACE_FALLOFF_WORLD = 60.0
# A strong tilt for the replace deviation warning: a replace recentres it into gentle relief.
TILT_RISE_WORLD = 400.0
# The canyon run that left a raised block: a Cliff from the top map edge, slanted off the vertical, 380 wide.
EDGE_PATH_START_RATIO = 0.45
EDGE_PATH_MIDDLE_RATIO = 0.55
EDGE_PATH_END_RATIO = 0.5
CANYON_WIDTH_WORLD = 380.0
CANYON_CARVE_DEPTH_WORLD = 95.0
CLIFF_HEIGHT_WORLD = 100.0
# Along a slanted path the next row in differs by the cross-slope of the bank only; the stub was a full-height step.
MAX_EDGE_ROW_STEP_RATIO = 0.25
# The carved bed at the edge row reaches at least this share of the carve depth.
MIN_EDGE_CARVE_RATIO = 0.9
# The canyon is as wide on the edge row as a few rows in; the stub left part of the edge row uncarved.
MIN_CARVED_DEPTH_WORLD = 1.0
INTERIOR_ROW = 4
MAX_CARVED_WIDTH_CHANGE_CELLS = 2


def _flat_context(patches: str) -> AgentContext:
    document: MapDocument = MapDocument.new("land", patches=patches)
    document.heights[:] = np.int16(round(BASE_HEIGHT_WORLD / document.height_scale))
    return AgentContext(document, None, headless.provider_for(document, None))


@pytest.fixture(scope="module")
def reference_document() -> MapDocument:
    return build_reference_document()


def _run_with_frame(monkeypatch: pytest.MonkeyPatch, reference_document: MapDocument,
                    frame_type: str) -> tuple[AgentContext, ToolResult]:
    learned: tools_relief.LearnedRelief = tools_relief.learn_from_map("SYNTHETIC.TED", reference_document, frame_type)
    monkeypatch.setattr(tools_relief, "read_learned_relief", lambda *_: learned)
    context: AgentContext = _flat_context(MAP_PATCHES)
    return context, run_tool(context, "shape_reference_relief", {"seed": SEED})


def test_unframed_reference_reshapes_the_whole_map(monkeypatch: pytest.MonkeyPatch,
                                                    reference_document: MapDocument) -> None:
    context: AgentContext
    result: ToolResult
    context, result = _run_with_frame(monkeypatch, reference_document, tools_relief.NO_FRAME_TYPE)
    assert result.data["region"] == tools_relief.REGION_WHOLE_MAP
    assert result.data["reference_frame_type"] == tools_relief.NO_FRAME_TYPE
    beyond_playable: np.ndarray = ~census._build_rim_playable_mask(context.document)
    flat_heights: np.ndarray = _flat_context(MAP_PATCHES).document.heights
    assert np.any(context.document.heights[beyond_playable] != flat_heights[beyond_playable])


def test_framed_reference_keeps_the_playable_default(monkeypatch: pytest.MonkeyPatch,
                                                     reference_document: MapDocument) -> None:
    context: AgentContext
    result: ToolResult
    context, result = _run_with_frame(monkeypatch, reference_document, FRAMED_TYPE)
    assert result.data["region"] == tools_relief.REGION_PLAYABLE
    # The band beyond the window is frame_map's: no relief is generated there, it only moves onto the floor datum.
    window: shaping.Window = tools_relief._build_playable_window(context.document)
    border: np.ndarray = np.ones(context.document.heights.shape, dtype=bool)
    border[window.rows, window.cols] = window.weight <= 0.0
    assert np.all(context.document.heights[border] == context.document.heights[0, 0])
    assert "playable_rolling_share" in result.data["after"]


def test_family_default_without_a_frame_uses_the_whole_map() -> None:
    context: AgentContext = _flat_context(MAP_PATCHES)
    context.document.set_field("map.planet_name", None, "Tatooine")
    result: ToolResult = run_tool(context, "shape_reference_relief", {"seed": SEED})
    assert result.data["region"] == tools_relief.REGION_WHOLE_MAP


@pytest.mark.parametrize("family", tuple(relief_profile.FAMILY_RELIEF_PROFILES))
def test_generator_meets_the_learned_rolling_share(family: str) -> None:
    profile: relief_profile.ReliefProfile = relief_profile.FAMILY_RELIEF_PROFILES[family]
    region: np.ndarray = census._build_rim_playable_mask(MapDocument.new("land", patches=GENERATOR_MAP_PATCHES))
    heights_world: np.ndarray = relief_generator.generate_relief(region, profile, SEED).heights_world
    slopes_degrees: np.ndarray = slope_rule.slope_plane_world(heights_world)[region]
    rolling_share: float = float(np.mean(relief_profile.is_rolling_slope(slopes_degrees)))
    ratio: float = rolling_share / profile.playable_rolling_share
    assert 1.0 / ROLLING_FACTOR_RATIO <= ratio <= ROLLING_FACTOR_RATIO, ratio


def measure_median_crest_coherence(heights_world: np.ndarray, region: np.ndarray, heap_mask: np.ndarray) -> float:
    """Median, over large windows with enough rolling open ground, of how much those flanks face one direction
    (structure tensor coherence: 1 for parallel crests, near 0 for flanks facing every way)."""
    open_ground: np.ndarray = region & ~relief_raster.grow_mask(heap_mask, COHERENCE_HEAP_CLEARANCE_STEPS)
    slopes_degrees: np.ndarray = relief_raster.measure_slope_degrees(heights_world)
    flanks: np.ndarray = open_ground & relief_profile.is_rolling_slope(slopes_degrees)
    gradient_rows: np.ndarray
    gradient_cols: np.ndarray
    gradient_rows, gradient_cols = np.gradient(heights_world, shaping.CELL)
    # Doubled angles, so a slope and its opposite face (both flanks of one crest) count as the same direction.
    strength: np.ndarray = np.square(gradient_cols) + np.square(gradient_rows)
    doubled_cos: np.ndarray = np.square(gradient_cols) - np.square(gradient_rows)
    doubled_sin: np.ndarray = 2.0 * gradient_cols * gradient_rows
    window_cells: int = round(COHERENCE_WINDOW_WORLD / shaping.CELL)
    coherences: list[float] = []
    for row in range(0, region.shape[0] - window_cells + 1, window_cells // 2):
        for col in range(0, region.shape[1] - window_cells + 1, window_cells // 2):
            window: tuple[slice, slice] = (slice(row, row + window_cells), slice(col, col + window_cells))
            cells: np.ndarray = flanks[window]
            if cells.mean() < COHERENCE_MIN_FLANK_RATIO:
                continue
            direction_sum: float = float(np.hypot(doubled_cos[window][cells].sum(), doubled_sin[window][cells].sum()))
            coherences.append(direction_sum / float(strength[window][cells].sum()))
    assert coherences, "no window holds enough rolling open ground to judge"
    return float(np.median(coherences))


@pytest.fixture(scope="module")
def arid_whole_map_relief() -> tuple[relief_generator.GeneratedRelief, np.ndarray]:
    """Arid family relief over a whole unframed map, heaps in the playable area, and that playable mask."""
    profile: relief_profile.ReliefProfile = relief_profile.FAMILY_RELIEF_PROFILES["arid"]
    playable: np.ndarray = census._build_rim_playable_mask(MapDocument.new("land", patches=GENERATOR_MAP_PATCHES))
    whole_map: np.ndarray = np.ones(playable.shape, dtype=bool)
    return relief_generator.generate_relief(whole_map, profile, SEED, heap_region=playable), playable


def test_rolling_ground_forms_no_parallel_crest_families(
        arid_whole_map_relief: tuple[relief_generator.GeneratedRelief, np.ndarray]) -> None:
    generated: relief_generator.GeneratedRelief = arid_whole_map_relief[0]
    whole_map: np.ndarray = np.ones(generated.massif_mask.shape, dtype=bool)
    coherence: float = measure_median_crest_coherence(generated.heights_world, whole_map, generated.massif_mask)
    assert coherence <= MAX_MEDIAN_CREST_COHERENCE


def test_band_rolls_like_the_learned_band(
        arid_whole_map_relief: tuple[relief_generator.GeneratedRelief, np.ndarray]) -> None:
    generated: relief_generator.GeneratedRelief
    playable: np.ndarray
    generated, playable = arid_whole_map_relief
    learned_share: float | None = relief_profile.FAMILY_RELIEF_PROFILES["arid"].band_rolling_share
    assert learned_share is not None
    band_slopes_degrees: np.ndarray = slope_rule.slope_plane_world(generated.heights_world)[~playable]
    ratio: float = float(np.mean(relief_profile.is_rolling_slope(band_slopes_degrees))) / learned_share
    assert 1.0 / ROLLING_FACTOR_RATIO <= ratio <= ROLLING_FACTOR_RATIO, ratio


def test_reference_without_rolling_open_ground_rolls_on_heap_aprons(monkeypatch: pytest.MonkeyPatch) -> None:
    profile: relief_profile.ReliefProfile = replace(relief_profile.FAMILY_RELIEF_PROFILES["temperate"],
                                                    open_rolling_share=0.0)

    def refuse_rolling_ground(*_: object) -> np.ndarray:
        raise AssertionError("a reference without rolling open ground got rolling ground")

    monkeypatch.setattr(relief_generator, "build_rolling", refuse_rolling_ground)
    region: np.ndarray = census._build_rim_playable_mask(MapDocument.new("land", patches=GENERATOR_MAP_PATCHES))
    heights_world: np.ndarray = relief_generator.generate_relief(region, profile, SEED).heights_world
    slopes_degrees: np.ndarray = slope_rule.slope_plane_world(heights_world)[region]
    ratio: float = float(np.mean(relief_profile.is_rolling_slope(slopes_degrees))) / profile.playable_rolling_share
    assert 1.0 / ROLLING_FACTOR_RATIO <= ratio <= ROLLING_FACTOR_RATIO, ratio


def test_relief_reruns_stop_at_the_limit() -> None:
    context: AgentContext = _flat_context(MAP_PATCHES)
    for seed in range(tools_relief.MAX_RELIEF_RERUNS + 1):
        run_tool(context, "shape_reference_relief", {"family": "arid", "seed": seed})
    with pytest.raises(AgentToolError, match="keep the current massifs"):
        run_tool(context, "shape_reference_relief", {"family": "arid", "seed": SEED})


def _terrace_polygon(context: AgentContext) -> list[list[float]]:
    side_world: float = (context.document.heights.shape[0] - 1) * shaping.CELL
    low_world: float = side_world * TERRACE_LOW_RATIO
    high_world: float = side_world * TERRACE_HIGH_RATIO
    return [[low_world, low_world], [high_world, low_world], [high_world, high_world], [low_world, high_world]]


def test_replace_refused_over_plateau_terraces() -> None:
    context: AgentContext = _flat_context(MAP_PATCHES)
    run_tool(context, "plateau", {"polygon": _terrace_polygon(context), "height": TERRACE_HEIGHT_WORLD,
                                  "falloff": TERRACE_FALLOFF_WORLD})
    with pytest.raises(AgentToolError, match="mode add"):
        run_tool(context, "shape_reference_relief", {"family": "arid"})
    result: ToolResult = run_tool(context, "shape_reference_relief", {"family": "arid", "mode": "add"})
    assert result.data["mode"] == "add"


def test_replace_refused_over_carved_corridors() -> None:
    context: AgentContext = _flat_context(MAP_PATCHES)
    side_world: float = (context.document.heights.shape[0] - 1) * shaping.CELL
    run_tool(context, "carve_path", {"points": [[0.0, side_world / 2], [side_world, side_world / 2]],
                                     "texture_slot": 0, "recipe": "Cliff", "width": CANYON_WIDTH_WORLD})
    with pytest.raises(AgentToolError, match="carved corridors"):
        run_tool(context, "shape_reference_relief", {"family": "arid"})


def test_replace_that_flattens_the_map_warns() -> None:
    context: AgentContext = _flat_context(MAP_PATCHES)
    heights: np.ndarray = context.document.heights
    tilt_world: np.ndarray = np.linspace(0.0, TILT_RISE_WORLD, heights.shape[1])[np.newaxis, :]
    heights[:] = np.round((BASE_HEIGHT_WORLD + tilt_world) / context.document.height_scale).astype(np.int16)
    result: ToolResult = run_tool(context, "shape_reference_relief", {"family": "arid"})
    assert any("height deviation" in warning for warning in result.data.get("warnings", []))


def _carve_edge_to_edge(arguments: dict[str, object]) -> tuple[np.ndarray, int]:
    """Heights in world units after carving top edge to bottom edge, and the start column."""
    context: AgentContext = _flat_context(MAP_PATCHES)
    side_world: float = (context.document.heights.shape[0] - 1) * shaping.CELL
    points: list[list[float]] = [[side_world * EDGE_PATH_START_RATIO, 0.0],
                                 [side_world * EDGE_PATH_MIDDLE_RATIO, side_world / 2],
                                 [side_world * EDGE_PATH_END_RATIO, side_world]]
    run_tool(context, "carve_path", {"points": points, "texture_slot": 0, **arguments})
    heights_world: np.ndarray = context.document.heights.astype(np.float64) * context.document.height_scale
    return heights_world, round(points[0][0] / shaping.CELL)


def test_cliff_reaching_the_map_edge_leaves_no_stub() -> None:
    heights_world: np.ndarray
    heights_world, _ = _carve_edge_to_edge({"recipe": "Cliff", "width": CANYON_WIDTH_WORLD})
    max_step_world: float = MAX_EDGE_ROW_STEP_RATIO * CLIFF_HEIGHT_WORLD
    assert np.abs(heights_world[0] - heights_world[1]).max() <= max_step_world
    assert np.abs(heights_world[-1] - heights_world[-2]).max() <= max_step_world


def test_canyon_reaching_the_map_edge_is_carved_on_the_edge_row() -> None:
    heights_world: np.ndarray
    start_col: int
    heights_world, start_col = _carve_edge_to_edge({"recipe": "Path carve", "width": CANYON_WIDTH_WORLD,
                                                    "carve_depth": CANYON_CARVE_DEPTH_WORLD})
    assert heights_world[0, start_col] <= BASE_HEIGHT_WORLD - MIN_EDGE_CARVE_RATIO * CANYON_CARVE_DEPTH_WORLD
    carved: np.ndarray = heights_world < BASE_HEIGHT_WORLD - MIN_CARVED_DEPTH_WORLD
    assert abs(int(carved[0].sum()) - int(carved[INTERIOR_ROW].sum())) <= MAX_CARVED_WIDTH_CHANGE_CELLS
