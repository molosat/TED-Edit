"""Lone heaps (relief_generator's heap over a footprint; shape_landform kind heap): drawn as a massif over the
footprint without drifting off it, no straight side and no flat top; arc heaps
(relief_generator.draw_arc_heap_cells, fit_base_approaches' separators) follow their run of the approach ring end to
end and stay off the base."""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from tededit.agent.authoring import relief_generator, relief_profile, relief_raster
from tededit.agent import AgentContext, AgentToolError, run_tool
from tededit.document import MapDocument
from test_agent_registry import land_context  # noqa: F401

GRID_SIDE = 129
# plan_layout's choke flank: CHOKE_FLANK_WIDTH_WORLD across by CHOKE_FLANK_LENGTH_WORLD along, as cells.
BOX_ROWS = slice(48, 64)
BOX_COLS = slice(56, 66)
CREST_WORLD = 80.0
SEEDS: tuple[int, ...] = (0, 4, 9)
# A bent reference (shipped Hoth reads 123 degrees) draws its massifs with no warp and half the roughness.
BENT_NET_BEND_DEGREES = 123.0
PROFILES: dict[str, relief_profile.ReliefProfile] = {
    "arid": relief_profile.FAMILY_RELIEF_PROFILES["arid"],
    "temperate": relief_profile.FAMILY_RELIEF_PROFILES["temperate"],
    "bent": replace(relief_profile.FAMILY_RELIEF_PROFILES["arid"], massif_net_bend_degrees=BENT_NET_BEND_DEGREES)}
# The heap stays on its footprint: its centre within this many cells of the footprint's.
MAX_CENTRE_DRIFT_CELLS = 2.0
# A straight stretch of outline stays within this many cells of its chord. A box's sides run straight for its whole
# long extent; a rounded outline's long sides for under this share of it (an ellipse about 0.45).
STRAIGHT_TOLERANCE_CELLS = 0.8
# A chord shorter than this has no direction to measure against.
MIN_CHORD_CELLS = 1e-9
MAX_STRAIGHT_EXTENT_RATIO = 0.6
# No flat top: under this share of the heap's cells stands within a tenth of its crest.
TOP_BAND_RATIO = 0.9
MAX_TOP_SHARE_RATIO = 0.05
# Cells raised at least this much count as the heap.
RAISED_MIN_WORLD = 2.0
# fit_base_approaches' separator: 120 either side of the 600-unit approach ring across a 480-unit run (an earlier Hoth test Team
# 0's surplus opening, 401 wide plus 40 at each end), as cells, round a base at the grid's middle.
ARC_SPAN: relief_generator.ArcSpan = relief_generator.ArcSpan(30.0, math.radians(30.0), 240.0 / 600.0, 6.0)
ARC_BASE_CELLS: tuple[float, float] = (64.0, 64.0)
# Roughness reaches over a massif's outline by up to this share of its half-depth (MASK_NOISE_WEIGHT_RATIO and its
# fbm's octaves), and a ring sample may land a cell either side.
ARC_REACH_SLACK_RATIO = 0.5
# A ring cell lies within half a cell of the ring's radius.
RING_HALF_WIDTH_CELLS = 0.5
# shape_landform's hills arguments, which a heap ignores.
IGNORED_FEATURE_SCALE_WORLD = 200.0
IGNORED_EDGE_ROUGHNESS_RATIO = 0.6
SMALL_POLYGON: list[list[float]] = [[200.0, 160.0], [400.0, 160.0], [400.0, 480.0], [200.0, 480.0]]


def build_box_footprint() -> np.ndarray:
    footprint: np.ndarray = np.zeros((GRID_SIDE, GRID_SIDE), dtype=bool)
    footprint[BOX_ROWS, BOX_COLS] = True
    return footprint


def measure_longest_straight_run_cells(mask: np.ndarray) -> float:
    """The longest stretch of mask's outline that stays within STRAIGHT_TOLERANCE_CELLS of its chord."""
    longest_cells: float = 0.0
    for path in relief_raster.trace_boundaries(mask.astype(np.int8)):
        points: np.ndarray = np.asarray(path, dtype=float)
        start: int = 0
        for end in range(2, len(points)):
            while end - start >= 2:
                chord: np.ndarray = points[end] - points[start]
                normal: np.ndarray = np.array((-chord[1], chord[0])) / max(float(np.hypot(*chord)), MIN_CHORD_CELLS)
                if np.abs((points[start:end + 1] - points[start]) @ normal).max() <= STRAIGHT_TOLERANCE_CELLS:
                    break
                start += 1
            longest_cells = max(longest_cells, float(np.hypot(*(points[end] - points[start]))))
    return longest_cells


def measure_long_extent_cells(mask: np.ndarray) -> float:
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(mask)
    return float(max(np.ptp(rows), np.ptp(cols)) + 1)


def build_heap(profile_name: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    footprint: np.ndarray = build_box_footprint()
    profile: relief_profile.ReliefProfile = PROFILES[profile_name]
    cells: np.ndarray = relief_generator.draw_lone_heap_cells(footprint, np.ones(footprint.shape, dtype=bool),
                                                              profile, seed)
    return footprint, relief_generator.build_lone_heap_world(cells, profile, CREST_WORLD, seed)


@pytest.mark.parametrize("profile_name", PROFILES)
@pytest.mark.parametrize("seed", SEEDS)
def test_heap_stays_on_its_footprint(profile_name: str, seed: int) -> None:
    footprint, heap_world = build_heap(profile_name, seed)
    heap_centre: np.ndarray = np.argwhere(heap_world > RAISED_MIN_WORLD).mean(axis=0)
    footprint_centre: np.ndarray = np.argwhere(footprint).mean(axis=0)
    assert float(np.hypot(*(heap_centre - footprint_centre))) <= MAX_CENTRE_DRIFT_CELLS


@pytest.mark.parametrize("profile_name", PROFILES)
@pytest.mark.parametrize("seed", SEEDS)
def test_heap_has_no_straight_side(profile_name: str, seed: int) -> None:
    footprint, heap_world = build_heap(profile_name, seed)
    assert measure_longest_straight_run_cells(footprint) >= measure_long_extent_cells(footprint) - 1.0, (
        "the box itself reads straight")
    raised: np.ndarray = heap_world > RAISED_MIN_WORLD
    longest_cells: float = measure_longest_straight_run_cells(raised)
    assert longest_cells <= MAX_STRAIGHT_EXTENT_RATIO * measure_long_extent_cells(raised)


@pytest.mark.parametrize("profile_name", PROFILES)
@pytest.mark.parametrize("seed", SEEDS)
def test_heap_peaks_in_a_rounded_crest(profile_name: str, seed: int) -> None:
    _, heap_world = build_heap(profile_name, seed)
    raised: np.ndarray = heap_world > RAISED_MIN_WORLD
    assert float(heap_world.max()) == pytest.approx(CREST_WORLD)
    assert float(np.mean(heap_world[raised] >= TOP_BAND_RATIO * CREST_WORLD)) <= MAX_TOP_SHARE_RATIO


def test_shape_landform_heap_raises_and_undoes(land_context: AgentContext) -> None:
    document: MapDocument = land_context.document
    before: bytes = document.preview_bytes
    original: np.ndarray = document.heights.copy()
    run_tool(land_context, "shape_landform", {"kind": "heap", "polygon": SMALL_POLYGON, "amplitude": CREST_WORLD,
                                              "feature_scale": IGNORED_FEATURE_SCALE_WORLD,
                                              "edge_roughness": IGNORED_EDGE_ROUGHNESS_RATIO, "seed": SEEDS[1]})
    rise_world: np.ndarray = (document.heights.astype(np.float64) - original) * document.height_scale
    assert rise_world.max() > RAISED_MIN_WORLD
    assert rise_world.min() >= -document.height_scale
    assert rise_world.max() <= CREST_WORLD + document.height_scale
    assert document.undo()
    assert document.preview_bytes == before


def test_shape_landform_heap_needs_a_polygon(land_context: AgentContext) -> None:
    with pytest.raises(AgentToolError, match="heap needs a polygon"):
        run_tool(land_context, "shape_landform", {"kind": "heap", "points": [[100.0, 100.0], [400.0, 400.0]],
                                                  "width": 100.0, "amplitude": CREST_WORLD,
                                                  "feature_scale": IGNORED_FEATURE_SCALE_WORLD,
                                                  "edge_roughness": IGNORED_EDGE_ROUGHNESS_RATIO, "seed": 0})


def build_arc_heap(profile_name: str, seed: int) -> np.ndarray:
    return relief_generator.draw_arc_heap_cells(np.ones((GRID_SIDE, GRID_SIDE), dtype=bool), ARC_BASE_CELLS, ARC_SPAN,
                                                PROFILES[profile_name], seed)


def measure_base_offsets(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """(distance in cells, bearing off ARC_SPAN's middle in radians) of every cell from ARC_BASE_CELLS."""
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(shape, dtype=np.float64)
    offset_rows: np.ndarray = rows - ARC_BASE_CELLS[0]
    offset_cols: np.ndarray = cols - ARC_BASE_CELLS[1]
    off_bearing: np.ndarray = np.angle(np.exp(1j * (np.arctan2(offset_rows, offset_cols) - ARC_SPAN.bearing_radians)))
    return np.hypot(offset_rows, offset_cols), off_bearing


@pytest.mark.parametrize("profile_name", PROFILES)
@pytest.mark.parametrize("seed", SEEDS)
def test_arc_heap_closes_its_run_of_the_ring(profile_name: str, seed: int) -> None:
    """Every ring cell of the run's middle, out to its ends less the slack, lies under the heap, so the opening it
    was asked to close is closed."""
    cells: np.ndarray = build_arc_heap(profile_name, seed)
    distance_cells, off_bearing = measure_base_offsets(cells.shape)
    on_ring: np.ndarray = np.abs(distance_cells - ARC_SPAN.radius_cells) <= RING_HALF_WIDTH_CELLS
    covered_half_angle: float = ARC_SPAN.half_angle_radians * (1.0 - ARC_REACH_SLACK_RATIO / 2)
    asked: np.ndarray = on_ring & (np.abs(off_bearing) <= covered_half_angle)
    assert cells[asked].all()


@pytest.mark.parametrize("profile_name", PROFILES)
@pytest.mark.parametrize("seed", SEEDS)
def test_arc_heap_follows_the_ring(profile_name: str, seed: int) -> None:
    """No cell stands farther off the ring than its half-depth and the roughness slack: a straight super-ellipse
    spanning the curved run bulged toward the base."""
    cells: np.ndarray = build_arc_heap(profile_name, seed)
    distance_cells, _ = measure_base_offsets(cells.shape)
    reach_cells: float = ARC_SPAN.half_depth_cells * (1.0 + ARC_REACH_SLACK_RATIO)
    assert float(np.abs(distance_cells[cells] - ARC_SPAN.radius_cells).max()) <= reach_cells
