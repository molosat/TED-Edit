"""Census judging by the planet reference: a metric inside the reference's range passes, the
whole-map spread leaves out stored channels, a frameless map's spread hint names its border, and pad holes are not
trail cells. Synthetic rows and maps; no game install."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from test_agent_canyon_footprint import FLAT_TOLERANCE, canyon_context  # noqa: F401 (pytest fixture)
from test_agent_census_frames import frame_row
from test_canyon_generator import make_context

from tededit.agent.authoring import route_profile
from tededit.agent import AgentContext, census

# whole-map spread 40.8 against shipped Endor's 44.7 (allowed 34.4-58.1), while its mountain frame
# cohort's quartiles ran 63-93.
R53_REFERENCE_PATH = "DATA/ART/MAPS/_MP_LAND_ENDOR.TED"
ENDOR_DEVIATION_WORLD = 44.7
ENDOR_PLAYABLE_DEVIATION_WORLD = 45.4
R53_FOREST_DEVIATION_WORLD = 40.8
R53_FOREST_PLAYABLE_DEVIATION_WORLD = 42.6
COHORT_DEVIATIONS_WORLD: tuple[float, ...] = (63.0, 72.0, 84.0, 93.0)
# Under Endor's 44.7 by more than REFERENCE_DEPARTURE_FACTOR_RATIO, so the reference still departs it.
FLAT_DEVIATION_WORLD = 30.0
# a frameless map whose whole-map spread 53.6 passed Tatooine's 49.6 limit while its play area's 36.9
# sat within.
R53_TATOOINE_PATH = "DATA/ART/MAPS/_MP_LAND_TATOOINE.TED"
TATOOINE_DEVIATION_WORLD = 38.2
TATOOINE_PLAYABLE_DEVIATION_WORLD = 35.0
R53_DESERT_DEVIATION_WORLD = 53.6
R53_DESERT_PLAYABLE_DEVIATION_WORLD = 36.9
WHOLE_MAP_DEVIATION_METRIC = "standard_deviation_world_units"
# A 20 x 20 vertex cell, ringed by a 2-vertex trail, in the middle of a 40 x 40 playable grid.
GRID_SIDE_VERTICES = 40
CELL_FIRST_VERTEX = 10
CELL_END_VERTEX = 30
TRAIL_WIDTH_VERTICES = 2


def _relief_rows(current_deviation_world: float) -> tuple[census.CensusRow, list[census.CensusRow]]:
    reference_row: census.CensusRow = frame_row("plateau", map=R53_REFERENCE_PATH)
    reference_row["terrain"].update(standard_deviation_world_units=ENDOR_DEVIATION_WORLD,
                                    playable_standard_deviation_world_units=ENDOR_PLAYABLE_DEVIATION_WORLD)
    cohort: list[census.CensusRow] = [frame_row("mountain", map=f"cohort-{index}") for index in
                                      range(len(COHORT_DEVIATIONS_WORLD))]
    for row, deviation_world in zip(cohort, COHORT_DEVIATIONS_WORLD):
        row["terrain"].update(standard_deviation_world_units=deviation_world)
    current: census.CensusRow = frame_row("mountain", source="document")
    current["terrain"].update(standard_deviation_world_units=current_deviation_world,
                              playable_standard_deviation_world_units=R53_FOREST_PLAYABLE_DEVIATION_WORLD)
    return current, [reference_row, *cohort]


def _departed_metrics(result: census.CensusComparison) -> set[str]:
    return {item["metric"] for item in result["far_outside_iqr"] + result["near_outside_iqr"]}


def test_reference_range_outranks_cohort() -> None:
    current, rows = _relief_rows(R53_FOREST_DEVIATION_WORLD)
    options: dict[str, object] = {"frame_type": "mountain", "reference_map": R53_REFERENCE_PATH}
    result: census.CensusComparison = census.compare_rows(current, rows, options)
    assert result["metrics"][WHOLE_MAP_DEVIATION_METRIC]["verdict"] == "within"
    assert WHOLE_MAP_DEVIATION_METRIC not in _departed_metrics(result)
    flat_current, _ = _relief_rows(FLAT_DEVIATION_WORLD)
    flat_result: census.CensusComparison = census.compare_rows(flat_current, rows, options)
    assert flat_result["metrics"][WHOLE_MAP_DEVIATION_METRIC]["verdict"] == "below"
    assert WHOLE_MAP_DEVIATION_METRIC in {item["metric"] for item in flat_result["far_outside_iqr"]}


def test_frameless_spread_hint_names_border() -> None:
    reference_row: census.CensusRow = frame_row("none", map=R53_TATOOINE_PATH)
    reference_row["terrain"].update(standard_deviation_world_units=TATOOINE_DEVIATION_WORLD,
                                    playable_standard_deviation_world_units=TATOOINE_PLAYABLE_DEVIATION_WORLD)
    current: census.CensusRow = frame_row("none", source="document")
    current["terrain"].update(standard_deviation_world_units=R53_DESERT_DEVIATION_WORLD,
                              playable_standard_deviation_world_units=R53_DESERT_PLAYABLE_DEVIATION_WORLD)
    result: census.CensusComparison = census.compare_rows(
        current, [reference_row], {"frame_type": "none", "reference_map": R53_TATOOINE_PATH})
    hints: dict[str, str] = {item["metric"]: item["hint"]
                             for item in result["far_outside_iqr"] + result["near_outside_iqr"]}
    assert census.BORDER_RELIEF_DEVIATION_HINT in hints[WHOLE_MAP_DEVIATION_METRIC]
    assert "frame_map, which" not in hints[WHOLE_MAP_DEVIATION_METRIC]


def test_whole_map_spread_leaves_out_channels(canyon_context: AgentContext,  # noqa: F811 (pytest fixture)
                                               tmp_path: Path) -> None:
    document = canyon_context.document
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    assert world.std() > FLAT_TOLERANCE
    unchanneled_world: float | None = census.measure_unchanneled_height_deviation_world_units(document)
    assert unchanneled_world is not None and unchanneled_world <= FLAT_TOLERANCE
    # A map storing no channel keeps the reference profile's own whole-map reading.
    parent: AgentContext = make_context(tmp_path / "parent")
    assert census.measure_unchanneled_height_deviation_world_units(parent.document) is None


@pytest.mark.parametrize("plate_share_ratio,is_counted", [(1.0, False), (0.0, True)])
def test_pad_hole_is_not_a_trail_cell(plate_share_ratio: float, is_counted: bool) -> None:
    """three 1.0-1.3 ha holes inside base plates counted as trail cells (15 against 11 planned)."""
    playable: np.ndarray = np.ones((GRID_SIDE_VERTICES, GRID_SIDE_VERTICES), dtype=bool)
    web: np.ndarray = np.zeros_like(playable)
    ring_first: int = CELL_FIRST_VERTEX - TRAIL_WIDTH_VERTICES
    ring_end: int = CELL_END_VERTEX + TRAIL_WIDTH_VERTICES
    web[ring_first:ring_end, ring_first:ring_end] = True
    web[CELL_FIRST_VERTEX:CELL_END_VERTEX, CELL_FIRST_VERTEX:CELL_END_VERTEX] = False
    plates: np.ndarray = web if plate_share_ratio else np.zeros_like(playable)
    water: np.ndarray = np.zeros_like(playable)
    cells: list[float] = route_profile.measure_enclosed_cells_hectares(web, playable, water, plates)
    assert len(cells) == int(is_counted)
    assert len(route_profile.measure_enclosed_cells_hectares(web, playable, water)) == 1
