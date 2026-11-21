"""Census reads a generated canyon by the footprint generate_canyon recorded, and a river by its
recipe reach. Synthetic flat maps in tmp_path; no game install."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from test_canyon_generator import SEED, bent_main_points, make_context

from tededit import paths, shaping
from tededit.agent import AgentContext, census, run_tool, tools_canyon
from tededit.document import MapDocument

RIVER_WIDTH_WORLD = 120.0
RIVER_BANK_WORLD = 40.0
RIVER_ROW_WORLD = 800.0
# A flat parent has no slope or spread of its own, so off the canyon both read as none up to float noise.
FLAT_TOLERANCE = 1e-9


@pytest.fixture
def canyon_context(tmp_path: Path) -> AgentContext:
    context: AgentContext = make_context(tmp_path)
    run_tool(context, "generate_canyon",
             {"landform_class": "stepped_canyon", "points": bent_main_points().tolist(), "seed": SEED})
    return context


def _cut_vertices(context: AgentContext, tmp_path: Path) -> np.ndarray:
    parent: MapDocument = make_context(tmp_path / "parent").document
    return context.document.heights != parent.heights


def _without_footprints(document: MapDocument) -> None:
    extra: dict[str, str] = dict(document.sidecar.extra)
    records: dict[str, dict[str, object]] = json.loads(extra[census.CANYON_RECORDS_SIDECAR_KEY])
    for record in records.values():
        del record[census.CANYON_FOOTPRINT_RUNS_FIELD]
    extra[census.CANYON_RECORDS_SIDECAR_KEY] = json.dumps(records)
    document.set_sidecar(replace(document.sidecar, extra=tuple(extra.items())), label="Drop footprints")


def test_canyon_footprint_is_left_out_of_slope_and_spread(canyon_context: AgentContext, tmp_path: Path) -> None:
    document: MapDocument = canyon_context.document
    cut: np.ndarray = _cut_vertices(canyon_context, tmp_path)
    channels: np.ndarray = census.rasterize_carved_channels(document)
    reach: np.ndarray = census.rasterize_path_reach(document, list(document.sidecar.paths))
    # The walls and benches reach past the recipe's half width plus bank; the footprint holds every cut vertex.
    assert np.any(cut & ~reach)
    assert not np.any(cut & ~channels)
    slope: dict[str, float] = census.measure_playable_slope(document)
    assert slope["playable_steep_share"] <= FLAT_TOLERANCE
    assert census.measure_playable_height_deviation_world_units(document) <= FLAT_TOLERANCE
    _without_footprints(document)
    assert census.measure_playable_slope(document)["playable_steep_share"] > slope["playable_steep_share"]


def test_fine_relief_ignores_canyon_rim(canyon_context: AgentContext) -> None:
    document: MapDocument = canyon_context.document
    with_footprint_world: float = census.measure_fine_relief_rms_world_units(document)
    _without_footprints(document)
    assert with_footprint_world < census.measure_fine_relief_rms_world_units(document)


def test_footprint_runs_round_trip() -> None:
    footprint: np.ndarray = np.zeros((4, 6), dtype=bool)
    footprint[1, 0:2] = footprint[1, 4:6] = footprint[3, 2:5] = True
    runs: list[list[int]] = census.encode_footprint_runs(footprint)
    assert runs == [[1, 0, 2], [1, 4, 6], [3, 2, 5]]
    np.testing.assert_array_equal(census.rasterize_footprint_runs(runs, footprint.shape), footprint)


def test_river_reach_unchanged(canyon_context: AgentContext) -> None:
    document: MapDocument = canyon_context.document
    canyon_channels: np.ndarray = census.rasterize_carved_channels(document)
    side_world: float = (document.heights.shape[1] - 1) * shaping.CELL
    river: paths.StoredPath = paths.StoredPath(
        "River", ((0.0, RIVER_ROW_WORLD), (side_world, RIVER_ROW_WORLD)),
        paths.Recipe(width=RIVER_WIDTH_WORLD, bank=RIVER_BANK_WORLD, track=paths.RIVER_TRACK))
    document.set_sidecar(replace(document.sidecar, paths=(*document.sidecar.paths, river)), label="Store river")
    assert set(tools_canyon.read_canyon_records(document)) == set(census.read_canyon_footprints(document))
    river_reach: np.ndarray = census.rasterize_path_reach(document, [river])
    np.testing.assert_array_equal(census.rasterize_carved_channels(document), canyon_channels | river_reach)
