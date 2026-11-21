"""W12-terrain: base-octave landform relief with zero-mean ridges, the
stranded slope-rock report of smooth_relief and sculpt smooth, the natural slope-rule floor of auto_paint and the
repeated shape_landform outline warning. Synthetic maps only."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from tededit import headless, shaping, terrain_noise
from tededit.agent import AgentContext, AgentToolError, ToolResult, run_tool, tools_paint, tools_terrain
from tededit.document import MapDocument
from generator_helpers import generator_map

MAP_PATCHES = "4x4"
SEED = 151
EDGE_ROUGHNESS_RATIO = 0.3
RELIEF_FEATURE_SCALE_WORLD = 600.0
RELIEF_AMPLITUDE_WORLD = 70.0
RIDGE_DIRECTION_DEGREES = 30.0
RELIEF_GRID_SIDE_VERTICES = 150
RELIEF_SEEDS = range(5)
# Wavelengths under a quarter of the feature scale are the two finest octaves; at the old 0.9 gains they held 36%
# (hills) and 43% (ridges) of the relief, at 0.5 they hold 15% and 20%.
FINE_OCTAVE_CUTOFF_RATIO = 0.25
FINE_OCTAVE_RELIEF_MAX_RATIO = 0.25
# Measured mean lift of a ridges polygon after the RIDGES_MEAN_LIFT_RATIO correction is 2-3% of amplitude.
RIDGES_MEAN_LIFT_MAX_RATIO = 0.1
INTERIOR_POLYGON_WORLD: list[list[float]] = [[300.0, 300.0], [1200.0, 330.0], [1180.0, 1150.0], [320.0, 1200.0]]
SHIFTED_POLYGON_WORLD: list[list[float]] = [[340.0, 320.0], [1240.0, 350.0], [1220.0, 1170.0], [360.0, 1220.0]]
DISJOINT_POLYGON_WORLD: list[list[float]] = [[1400.0, 1400.0], [2200.0, 1420.0], [2180.0, 2200.0], [1420.0, 2180.0]]
STRANDED_MAP_SIDE_VERTICES = 101
FOLD_WAVELENGTH_WORLD = 80.0
FOLD_AMPLITUDE_WORLD = 12.0
FOLD_BASE_HEIGHT_WORLD = 50.0
ROCK_SLOT = 1
SAND_SLOT = 2
PLATE_POLYGON_WORLD: list[list[float]] = [[200.0, 200.0], [600.0, 200.0], [600.0, 600.0], [200.0, 600.0]]
SCULPT_CENTRE_WORLD: list[float] = [1000.0, 1000.0]
SCULPT_RADIUS_WORLD = 400.0
GENTLE_SLOPE_MIN_DEGREES = 12.0
WHOLE_MAP_PASSES = 2


def make_context() -> AgentContext:
    document: MapDocument = MapDocument.new("land", patches=MAP_PATCHES)
    return AgentContext(document, None, headless.provider_for(document, None))


def full_polygon(document: MapDocument) -> list[list[float]]:
    side_world: float = (document.heights.shape[0] - 1) * shaping.CELL
    return [[0.0, 0.0], [side_world, 0.0], [side_world, side_world], [0.0, side_world]]


def landform_arguments(kind: str, polygon: list[list[float]]) -> dict[str, object]:
    return {"kind": kind, "polygon": polygon, "amplitude": RELIEF_AMPLITUDE_WORLD,
            "feature_scale": RELIEF_FEATURE_SCALE_WORLD, "edge_roughness": EDGE_ROUGHNESS_RATIO, "seed": SEED,
            "direction": RIDGE_DIRECTION_DEGREES}


@pytest.mark.parametrize("kind", ("hills", "ridges"))
def test_landform_relief_slope_comes_from_the_base_octave(kind: str) -> None:
    grid_y: np.ndarray
    grid_x: np.ndarray
    grid_y, grid_x = np.mgrid[0:RELIEF_GRID_SIDE_VERTICES, 0:RELIEF_GRID_SIDE_VERTICES] * shaping.CELL
    fine_shares: list[float] = []
    for seed in RELIEF_SEEDS:
        relief: np.ndarray = terrain_noise._landform_relief(grid_x, grid_y, terrain_noise.LandformSpec(
            kind, RELIEF_AMPLITUDE_WORLD, RELIEF_FEATURE_SCALE_WORLD, EDGE_ROUGHNESS_RATIO, seed,
            RIDGE_DIRECTION_DEGREES))
        fine: np.ndarray = relief - terrain_noise.low_pass_world(
            relief, RELIEF_FEATURE_SCALE_WORLD * FINE_OCTAVE_CUTOFF_RATIO)
        fine_shares.append(float(np.sqrt(np.mean(fine ** 2)) / relief.std()))
    assert np.mean(fine_shares) < FINE_OCTAVE_RELIEF_MAX_RATIO


def test_ridges_polygon_has_no_pedestal_and_reports_crest_wavelength() -> None:
    context: AgentContext = make_context()
    result: ToolResult = run_tool(context, "shape_landform", landform_arguments("ridges", INTERIOR_POLYGON_WORLD))
    assert abs(result.data["mean_lift_world_units"]) < RIDGES_MEAN_LIFT_MAX_RATIO * RELIEF_AMPLITUDE_WORLD
    finest_divisor: float = terrain_noise.FREQUENCY_MULTIPLIER ** (terrain_noise.NOISE_OCTAVES - 1)
    assert result.data["crest_wavelength_world_units"] == pytest.approx(RELIEF_FEATURE_SCALE_WORLD / finest_divisor)


def test_repeated_landform_outline_warns_but_disjoint_and_whole_map_passes_stay_quiet() -> None:
    context: AgentContext = make_context()
    first: ToolResult = run_tool(context, "shape_landform", landform_arguments("hills", INTERIOR_POLYGON_WORLD))
    disjoint: ToolResult = run_tool(context, "shape_landform", landform_arguments("hills", DISJOINT_POLYGON_WORLD))
    repeated: ToolResult = run_tool(context, "shape_landform", landform_arguments("ridges", SHIFTED_POLYGON_WORLD))
    assert not any("repeats an earlier" in warning for warning in first.data.get("warnings", []))
    assert not any("repeats an earlier" in warning for warning in disjoint.data.get("warnings", []))
    assert any("repeats an earlier" in warning and "undo_edit and reshape" in warning
               for warning in repeated.data["warnings"])
    whole_map: list[list[float]] = full_polygon(context.document)
    for _ in range(WHOLE_MAP_PASSES):
        passes: ToolResult = run_tool(context, "shape_landform", landform_arguments("hills", whole_map))
        assert not any("repeats an earlier" in warning for warning in passes.data.get("warnings", []))


def folded_rock_context(tmp_path: Path) -> AgentContext:
    """Steep short folds painted with the rock slot everywhere, as a slope rule leaves them."""
    side: int = STRANDED_MAP_SIDE_VERTICES
    document: MapDocument = generator_map(tmp_path, n=side, heights=np.zeros((side, side), dtype=np.int16),
                                          layers=np.full((side, side), ROCK_SLOT, dtype=np.uint8))
    grid_y: np.ndarray
    grid_x: np.ndarray
    grid_y, grid_x = np.indices(document.heights.shape, dtype=np.float64) * shaping.CELL
    folds_world: np.ndarray = FOLD_AMPLITUDE_WORLD * np.sin(2 * math.pi * (grid_x + grid_y) / FOLD_WAVELENGTH_WORLD)
    document.heights[:] = np.rint((folds_world + FOLD_BASE_HEIGHT_WORLD) / document.height_scale).astype(np.int16)
    return AgentContext(document, None, headless.provider_for(document, None))


def test_smooth_relief_reports_stranded_rock_and_warns(tmp_path: Path) -> None:
    context: AgentContext = folded_rock_context(tmp_path)
    result: ToolResult = run_tool(context, "smooth_relief", {})
    assert result.data["stranded_rock_vertices"] > 0
    assert any(f"under {tools_terrain.STRANDED_SLOPE_PAINT_DEGREES:g} degrees" in warning
               for warning in result.data["warnings"])
    assert np.all(context.document.layers == ROCK_SLOT)


def test_smooth_relief_repaints_stranded_rock_in_one_undo_step_and_keeps_plates(tmp_path: Path) -> None:
    context: AgentContext = folded_rock_context(tmp_path)
    document: MapDocument = context.document
    tools_paint.record_base_plate_area(document, tuple(tuple(point) for point in PLATE_POLYGON_WORLD))
    heights_before: np.ndarray = document.heights.copy()
    layers_before: np.ndarray = document.layers.copy()
    entries_before: int = len(document.history.entries()[0])
    result: ToolResult = run_tool(context, "smooth_relief", {"repaint_ground_slot": SAND_SLOT})
    assert 0 < result.data["repainted_rock_vertices"] <= result.data["stranded_rock_vertices"]
    assert np.count_nonzero(document.layers == SAND_SLOT) == result.data["repainted_rock_vertices"]
    plate: np.ndarray = tools_paint.protected_plate_mask(document)
    assert np.all(document.layers[plate] == ROCK_SLOT)
    assert len(document.history.entries()[0]) == entries_before + 1
    assert document.undo()
    np.testing.assert_array_equal(document.heights, heights_before)
    np.testing.assert_array_equal(document.layers, layers_before)


def test_sculpt_smooth_reports_stranded_rock_and_repaint_is_smooth_only(tmp_path: Path) -> None:
    context: AgentContext = folded_rock_context(tmp_path)
    brush: dict[str, object] = {"centre": SCULPT_CENTRE_WORLD, "radius": SCULPT_RADIUS_WORLD, "strength": 1.0}
    with pytest.raises(AgentToolError, match="op smooth only"):
        run_tool(context, "sculpt", {**brush, "op": "raise", "repaint_ground_slot": SAND_SLOT})
    result: ToolResult = run_tool(context, "sculpt", {**brush, "op": "smooth", "repaint_ground_slot": SAND_SLOT})
    assert result.data["repainted_rock_vertices"] > 0
    assert np.count_nonzero(context.document.layers == SAND_SLOT) == result.data["repainted_rock_vertices"]


def test_natural_planet_refuses_gentle_slope_rules_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    context: AgentContext = folded_rock_context(tmp_path)
    gentle: dict[str, object] = {"rules": [{"texture": "sand", "slope_min": GENTLE_SLOPE_MIN_DEGREES}]}
    floor: dict[str, object] = {"rules": [{"texture": "sand", "slope_min": tools_paint.NATURAL_RULE_MIN_SLOPE_DEGREES}]}
    monkeypatch.setattr(tools_paint, "is_natural_planet", lambda _: True)
    with pytest.raises(AgentToolError, match="paint_texture patches, not a slope rule"):
        run_tool(context, "auto_paint", gentle)
    assert run_tool(context, "auto_paint", floor).data["changed"] > 0
    monkeypatch.setattr(tools_paint, "is_natural_planet", lambda _: False)
    assert run_tool(context, "auto_paint", gentle).data["changed"] >= 0
