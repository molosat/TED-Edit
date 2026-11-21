"""W9 busy relief: the low-pass filter, smooth_relief, the census fine-relief metric, the erosion rill warning and
the busy-relief fix tools. Synthetic maps; the shipped calibration check needs TEDEDIT_GAME_ROOT."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from tededit import headless, paths, shaping, terrain_noise
from tededit.agent import (AgentContext, AgentToolError, ToolResult, census, regularity, run_tool, tools_paint,
                           tools_review, tools_terrain, views)
from tededit.agent.registry import TOOLS
from tededit.document import MapDocument
from tededit.gamedata import GameData
from tededit.sidecar import Sidecar
from test_agent_terrain_w7 import configured_game_root

MAP_PATCHES = "4x4"
FOLD_WAVELENGTH_WORLD = 80.0
FOLD_AMPLITUDE_WORLD = 12.0
HILL_WAVELENGTH_WORLD = 1600.0
HILL_AMPLITUDE_WORLD = 60.0
FLAT_HEIGHT_WORLD = 50.0
SHORT_WAVE_KEPT_MAX_RATIO = 0.05
LONG_WAVE_KEPT_MIN_RATIO = 0.8
SMOOTHED_FINE_RELIEF_MAX_RATIO = 0.6
PLATE_POLYGON_WORLD = [[300.0, 300.0], [700.0, 300.0], [700.0, 700.0], [300.0, 700.0]]
POLYGON_WORLD = [[400.0, 400.0], [900.0, 400.0], [900.0, 900.0], [400.0, 900.0]]
FALLOFF_WORLD = 200.0
CORRIDOR_POINTS_WORLD = ((100.0, 1000.0), (1100.0, 1000.0))
EROSION_ITERATIONS = 2
TINY_REFERENCE_WORLD = 0.01
UNERODED_FINE_RELIEF_WORLD = 1.0
ERODED_FINE_RELIEF_WORLD = 2.0
# Pins the W9 calibration in the design notes recorded test results.
TATOOINE_FINE_RELIEF_WORLD = 4.11
CALIBRATION_TOLERANCE_WORLD = 0.01


def make_context() -> AgentContext:
    document: MapDocument = MapDocument.new("land", patches=MAP_PATCHES)
    return AgentContext(document, None, headless.provider_for(document, None))


def wave_world(shape: tuple[int, int], wavelength_world: float, amplitude_world: float) -> np.ndarray:
    grid_y: np.ndarray
    grid_x: np.ndarray
    grid_y, grid_x = np.indices(shape, dtype=np.float64) * shaping.CELL
    phase: np.ndarray = 2 * math.pi * (grid_x + grid_y) / wavelength_world
    return amplitude_world * np.sin(phase)


def set_heights_world(document: MapDocument, heights_world: np.ndarray) -> None:
    document.heights[:] = np.rint((heights_world + FLAT_HEIGHT_WORLD) / document.height_scale).astype(np.int16)


def folded_hills(document: MapDocument) -> np.ndarray:
    shape: tuple[int, int] = document.heights.shape
    return (wave_world(shape, FOLD_WAVELENGTH_WORLD, FOLD_AMPLITUDE_WORLD)
            + wave_world(shape, HILL_WAVELENGTH_WORLD, HILL_AMPLITUDE_WORLD))


def test_low_pass_removes_short_waves_keeps_long_ones_and_flat_ground() -> None:
    shape: tuple[int, int] = (101, 101)
    short_world: np.ndarray = wave_world(shape, FOLD_WAVELENGTH_WORLD, FOLD_AMPLITUDE_WORLD)
    long_world: np.ndarray = wave_world(shape, HILL_WAVELENGTH_WORLD, HILL_AMPLITUDE_WORLD)
    inner: tuple[slice, slice] = (slice(20, -20), slice(20, -20))
    scale_world: float = census.FINE_RELIEF_SCALE_WORLD
    assert np.abs(terrain_noise.low_pass_world(short_world, scale_world)[inner]).max() < (
        FOLD_AMPLITUDE_WORLD * SHORT_WAVE_KEPT_MAX_RATIO)
    assert np.abs(terrain_noise.low_pass_world(long_world, scale_world)[inner]).max() > (
        HILL_AMPLITUDE_WORLD * LONG_WAVE_KEPT_MIN_RATIO)
    np.testing.assert_allclose(terrain_noise.low_pass_world(np.full(shape, FLAT_HEIGHT_WORLD), scale_world),
                               FLAT_HEIGHT_WORLD)


def test_smooth_relief_removes_folds_in_one_undo_entry_and_reports_fine_relief() -> None:
    context: AgentContext = make_context()
    document: MapDocument = context.document
    set_heights_world(document, folded_hills(document))
    before: np.ndarray = document.heights.copy()
    before_world: float = census.measure_fine_relief_rms_world_units(document)
    result: ToolResult = run_tool(context, "smooth_relief", {})
    assert result.data["fine_relief_rms_before_world_units"] == before_world
    assert result.data["fine_relief_rms_after_world_units"] < before_world * SMOOTHED_FINE_RELIEF_MAX_RATIO
    assert document.history.entries() == (("Agent: Smooth relief",), ())
    assert document.undo()
    np.testing.assert_array_equal(document.heights, before)


def test_smooth_relief_polygon_needs_falloff_and_leaves_outside_unchanged() -> None:
    context: AgentContext = make_context()
    document: MapDocument = context.document
    set_heights_world(document, folded_hills(document))
    with pytest.raises(AgentToolError, match=f"falloff of at least {tools_terrain.SCALE_FALLOFF_MIN_WORLD:g}"):
        run_tool(context, "smooth_relief", {"polygon": POLYGON_WORLD})
    before: np.ndarray = document.heights.copy()
    run_tool(context, "smooth_relief", {"polygon": POLYGON_WORLD, "falloff": FALLOFF_WORLD})
    window: shaping.Window | None = shaping.plateau_window(
        shaping.PlateauSpec(tuple(map(tuple, POLYGON_WORLD)), 0.0, FALLOFF_WORLD, "both"), document.heights.shape)
    assert window is not None
    outside: np.ndarray = np.ones(document.heights.shape, dtype=bool)
    outside[window.rows, window.cols] = window.weight == 0
    np.testing.assert_array_equal(document.heights[outside], before[outside])
    assert np.any(document.heights != before)


def test_smooth_relief_keeps_recorded_plates_and_path_corridors() -> None:
    context: AgentContext = make_context()
    document: MapDocument = context.document
    set_heights_world(document, folded_hills(document))
    corridor: paths.StoredPath = paths.StoredPath("River", CORRIDOR_POINTS_WORLD, paths.Recipe())
    plates: tuple[str, str] = (tools_paint.BASE_PLATE_AREAS_KEY, json.dumps([PLATE_POLYGON_WORLD]))
    document.set_sidecar(Sidecar(paths=(corridor,), extra=(plates,)), label="Record test ground")
    kept: np.ndarray = tools_paint.protected_plate_mask(document) | census.rasterize_path_corridors(document)
    assert kept.any()
    before: np.ndarray = document.heights.copy()
    run_tool(context, "smooth_relief", {"blend": 1.0})
    np.testing.assert_array_equal(document.heights[kept], before[kept])
    assert np.any(document.heights[~kept] != before[~kept])


def test_fine_relief_ignores_districts_and_corridors() -> None:
    document: MapDocument = make_context().document
    set_heights_world(document, folded_hills(document))
    folded_world: float = census.measure_fine_relief_rms_world_units(document)
    # A road that follows the terrain uncarved stays open ground, as shipped maps' roads are.
    road: paths.StoredPath = paths.StoredPath("Road", CORRIDOR_POINTS_WORLD, paths.PRESETS["Dirt road"])
    document.set_sidecar(Sidecar(paths=(road,)), label="Record test road")
    assert census.measure_fine_relief_rms_world_units(document) == folded_world
    corridor: paths.StoredPath = paths.StoredPath("River", CORRIDOR_POINTS_WORLD, paths.PRESETS["River"])
    district_area: list[list[float]] = [[0.0, 0.0], [1300.0, 0.0], [1300.0, 900.0], [0.0, 900.0]]
    document.set_sidecar(Sidecar(paths=(corridor,), extra=(
        (regularity.DISTRICT_ROUTE_AREAS_KEY, json.dumps([district_area])),)), label="Record test ground")
    assert census.measure_fine_relief_rms_world_units(document) != folded_world
    assert folded_world > 0
    assert views.measure_overview(document).fine_relief_rms_world_units == pytest.approx(
        census.measure_fine_relief_rms_world_units(document))


def test_fine_relief_is_a_reference_metric_with_a_smooth_relief_hint() -> None:
    assert "fine_relief_rms_world_units" in census.REFERENCE_TERRAIN_METRICS
    assert "smooth_relief" in census._comparison_hint("fine_relief_rms_world_units", "above")


def test_erode_warns_when_rills_exceed_the_planet_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    context: AgentContext = make_context()
    document: MapDocument = context.document
    set_heights_world(document, folded_hills(document))
    monkeypatch.setattr(tools_terrain, "_read_reference_fine_relief_world", lambda *_: TINY_REFERENCE_WORLD)
    # Erosion on a synthetic map need not roughen it; feed a rise so only the warning rule is under test.
    measured_world: list[float] = [ERODED_FINE_RELIEF_WORLD, UNERODED_FINE_RELIEF_WORLD]
    monkeypatch.setattr(census, "measure_fine_relief_rms_world_units", lambda *_: measured_world.pop())
    result: ToolResult = run_tool(context, "erode", {"preset": "light", "iterations": EROSION_ITERATIONS})
    assert any("erosion adds rills" in warning and "smooth_relief" in warning for warning in result.data["warnings"])
    assert document.history.entries() == (("Agent: Erode",), ())
    assert TOOLS["erode"].transaction == "own"


def test_erode_without_reference_has_no_rill_warning() -> None:
    context: AgentContext = make_context()
    set_heights_world(context.document, folded_hills(context.document))
    result: ToolResult = run_tool(context, "erode", {"preset": "light", "iterations": EROSION_ITERATIONS})
    assert not any("rills" in warning for warning in result.data["warnings"])


def test_busy_relief_is_fixed_by_smooth_relief_not_erosion() -> None:
    assert tools_review.REVIEW_DEFECT_FIX_TOOLS["busy relief"] == ("shape_reference_relief", "smooth_relief")
    assert "erode" not in tools_review.REVIEW_DEFECT_FIX_TOOLS["straight terrain band"]


def test_shipped_tatooine_fine_relief_matches_calibration(tmp_path: Path) -> None:
    game: GameData = GameData(configured_game_root(), cache_root=tmp_path / "cache")
    document: MapDocument = MapDocument.from_bytes(game.read("DATA/ART/MAPS/_MP_LAND_TATOOINE.TED"), persist_cache=False)
    assert census.measure_fine_relief_rms_world_units(document) == pytest.approx(
        TATOOINE_FINE_RELIEF_WORLD, abs=CALIBRATION_TOLERANCE_WORLD)
