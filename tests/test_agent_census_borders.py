"""Measure cyclic rim coverage and census departures without writing editor or game state."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from tededit import gamedata, paths, shaping
from tededit.agent import AgentContext, census, tools_frame
from tededit.document import MapDocument
from tededit.templates import TemplateProvider
from test_agent_census_frames import frame_row
from test_agent_frame_layout import land_context

MIN_BORDER_CACHE_VERSION = 11
SYNTHETIC_SHAPE = (21, 31)
PLAY_MIN_CELL = 5
PLAY_MAX_ROW = 15
PLAY_MAX_COL = 25
PERIMETER_CELLS = 60
SOUTH_EDGE_CELLS = 20
CITY_POINT_WORLD = (300., 0., 0.)
INTERIOR_CITY_Y_WORLD = 200.
WATER_LEVEL_WORLD = 10.
TRANSLATED_BASE_WORLD = 100.
COVERED_COLUMN = 10
UNRELATED_PROP_NAME = "PROP_TREE"
CITY_PROP_NAME = "PROP_BUILDFACADE_B"


def rim_document() -> MapDocument:
    bounds: tuple[tuple[float, float], tuple[float, float]] = (
        (PLAY_MIN_CELL * shaping.CELL, PLAY_MIN_CELL * shaping.CELL),
        (PLAY_MAX_COL * shaping.CELL, PLAY_MAX_ROW * shaping.CELL))
    return cast(MapDocument, SimpleNamespace(heights=np.zeros(SYNTHETIC_SHAPE), height_scale=1.,
        passability=np.zeros(SYNTHETIC_SHAPE, np.uint16), objects=(), playable_bounds=lambda: bounds))


@pytest.mark.parametrize("rise_world,expected_coverage", [(0., 0.),
    (census.RIM_COVERAGE_RISE_WORLD_UNITS - 1, 0.), (census.RIM_COVERAGE_RISE_WORLD_UNITS, 1.)])
def test_raised_ray_threshold_and_translated_playable_median(rise_world: float, expected_coverage: float) -> None:
    document: MapDocument = rim_document()
    playable: np.ndarray = census._build_rim_playable_mask(document)
    document.heights[:] = TRANSLATED_BASE_WORLD
    document.heights[~playable] += rise_world
    measured: census.RimCoverage = census.measure_rim_coverage(document)
    assert measured["rim_perimeter_coverage"] == expected_coverage
    expected_run_world: float = PERIMETER_CELLS * shaping.CELL * (1 - expected_coverage)
    assert measured["longest_uncovered_rim_world"] == expected_run_world


def test_partial_edge_and_cyclic_longest_run() -> None:
    document: MapDocument = rim_document()
    document.heights[0, PLAY_MIN_CELL:PLAY_MAX_COL] = census.RIM_COVERAGE_RISE_WORLD_UNITS
    measured: census.RimCoverage = census.measure_rim_coverage(document)
    assert measured["rim_perimeter_coverage"] == SOUTH_EDGE_CELLS / PERIMETER_CELLS
    assert measured["longest_uncovered_rim_world"] == (PERIMETER_CELLS - SOUTH_EDGE_CELLS) * shaping.CELL
    document.heights[:] = 0.
    document.heights[0, COVERED_COLUMN] = census.RIM_COVERAGE_RISE_WORLD_UNITS
    # One covered ray in the middle of the first edge leaves one run wrapping across all four corners.
    measured = census.measure_rim_coverage(document)
    assert measured["rim_perimeter_coverage"] == 1 / PERIMETER_CELLS
    assert measured["longest_uncovered_rim_world"] == (PERIMETER_CELLS - 1) * shaping.CELL


def test_water_passability_and_rendered_water_cover_flat_edges() -> None:
    document: MapDocument = rim_document()
    document.passability[~census._build_rim_playable_mask(document)] = paths.WATER
    assert census.measure_rim_coverage(document)["rim_perimeter_coverage"] == 1.
    document.passability[:] = 0
    document.water_level_world = WATER_LEVEL_WORLD
    assert census.measure_rim_coverage(document)["rim_perimeter_coverage"] == 1.
    document.water_level_world = 0.
    assert census.measure_rim_coverage(document)["rim_perimeter_coverage"] == 0.


@pytest.mark.parametrize("name,has_built_edge", [(CITY_PROP_NAME, True), (UNRELATED_PROP_NAME, False)])
def test_built_city_edge_requires_local_city_scenery(name: str, has_built_edge: bool) -> None:
    document: MapDocument = rim_document()
    document.objects = (SimpleNamespace(type_crc=1, position=CITY_POINT_WORLD),)
    provider: TemplateProvider = cast(TemplateProvider, SimpleNamespace(type_name=lambda placed: name))
    measured: census.RimCoverage = census.measure_rim_coverage(document, provider)
    assert (measured["rim_perimeter_coverage"] > 0.) == has_built_edge
    assert measured["rim_perimeter_coverage"] < 1.
    document.objects = (SimpleNamespace(type_crc=1, position=(CITY_POINT_WORLD[0], INTERIOR_CITY_Y_WORLD, 0.)),)
    assert census.measure_rim_coverage(document, provider)["rim_perimeter_coverage"] == 0.


def test_census_records_land_metrics_and_invalidates_old_cache() -> None:
    context: AgentContext = land_context("6x6")
    row: census.CensusRow = census.describe_document(context.document, context.provider)
    measurements: dict[str, float] = census.measure_row(row)
    assert census.CACHE_VERSION >= MIN_BORDER_CACHE_VERSION
    for name in census.RIM_COVERAGE_METRICS:
        assert name in row["terrain"]
        assert name in measurements
    assert measurements["rim_perimeter_coverage"] == 0.
    assert measurements["longest_uncovered_rim_world"] > 0.


def test_census_flags_handmade_patchy_border_even_with_no_frame_override() -> None:
    # Peers on another planet leave no planet reference, so the pool alone judges.
    peers: list[census.CensusRow] = [frame_row("mountain", planet="Snow") for _ in range(census.MIN_COMPARISON_MAPS)]
    for row in peers:
        row["terrain"].update(rim_perimeter_coverage=tools_frame.SHIPPED_COVERAGE_MINIMUM_RATIO,
                              longest_uncovered_rim_world=tools_frame.SHIPPED_LONGEST_UNCOVERED_MAXIMUM_WORLD)
    current: census.CensusRow = frame_row("none", source="document")
    current["terrain"].update(rim_perimeter_coverage=0.,
        longest_uncovered_rim_world=tools_frame.SHIPPED_LONGEST_UNCOVERED_MAXIMUM_WORLD + shaping.CELL)
    result: census.CensusComparison = census.compare_rows(current, peers, {"frame_type": "none"})
    assert result["metrics"]["rim_perimeter_coverage"]["verdict"] == "below"
    assert result["metrics"]["longest_uncovered_rim_world"]["verdict"] == "above"
    assert set(census.RIM_COVERAGE_METRICS) <= {row["metric"] for row in result["far_outside_iqr"]}


@pytest.mark.parametrize(("reference_frame", "is_compared"), (("none", False), ("mountain", True)))
def test_open_border_is_compared_only_against_a_framed_reference(reference_frame: census.FrameType,
                                                                   is_compared: bool) -> None:
    # an earlier run desert on Tatooine (no frame) was told to raise rim saddles at 0.7% coverage.
    peers: list[census.CensusRow] = [frame_row(reference_frame, map=f"peer-{index}")
                                     for index in range(census.MIN_COMPARISON_MAPS)]
    for row in peers:
        row["terrain"].update(rim_perimeter_coverage=tools_frame.SHIPPED_COVERAGE_MINIMUM_RATIO,
                              longest_uncovered_rim_world=tools_frame.SHIPPED_LONGEST_UNCOVERED_MAXIMUM_WORLD)
    current: census.CensusRow = frame_row("none", source="document")
    current["terrain"].update(rim_perimeter_coverage=0.,
        longest_uncovered_rim_world=tools_frame.SHIPPED_LONGEST_UNCOVERED_MAXIMUM_WORLD + shaping.CELL)
    result: census.CensusComparison = census.compare_rows(current, peers,
                                                          {"frame_type": "none", "reference_map": "peer-0"})
    departed: set[str] = {row["metric"] for row in result["far_outside_iqr"] + result["near_outside_iqr"]}
    for name in census.RIM_COVERAGE_METRICS:
        assert (name in departed) == is_compared, name
        assert (result["metrics"][name]["verdict"] == "descriptive") != is_compared, name


def test_all_shipped_land_borders_pass_census_envelope() -> None:
    roots: list[Path] = gamedata.find_game_roots()
    if not roots:
        pytest.skip("No configured game data is readable for W4 border calibration")
    rows: list[census.CensusRow] = []
    for root in roots:
        game: gamedata.GameData = gamedata.GameData(root)
        names: dict[int, str] = gamedata.type_names(game)
        map_paths: list[str] = game.list("DATA/ART/MAPS/_MP_LAND_*.TED")
        assert map_paths, "Each configured install must supply shipped land skirmish maps"
        for path in map_paths:
            document: MapDocument = MapDocument.from_bytes(game.read(path), persist_cache=False)
            measured: census.RimCoverage = census.measure_rim_coverage(document, TemplateProvider(document, names))
            # A framed reference keeps rim coverage compared; with an unframed one it is only descriptive.
            row: census.CensusRow = frame_row("mountain", map=path)
            row["terrain"].update(measured)
            rows.append(row)
    coverages: list[float] = [row["terrain"]["rim_perimeter_coverage"] for row in rows]
    uncovered_runs: list[float] = [row["terrain"]["longest_uncovered_rim_world"] for row in rows]
    assert min(coverages) == pytest.approx(tools_frame.SHIPPED_COVERAGE_MINIMUM_RATIO)
    assert max(uncovered_runs) == tools_frame.SHIPPED_LONGEST_UNCOVERED_MAXIMUM_WORLD
    for row in rows:
        comparison: census.CensusComparison = census.compare_rows(row, rows, {})
        for name in census.RIM_COVERAGE_METRICS:
            assert comparison["metrics"][name]["verdict"] == "within", (row["map"], name)


def test_frame_mountain_extrema_match_the_shipped_census_cohort() -> None:
    roots: list[Path] = gamedata.find_game_roots()
    if not roots:
        pytest.skip("No configured game data is readable for the frame cohort calibration")
    # FoC installs come first, and the census measures the FoC maps.
    game: gamedata.GameData = gamedata.GameData(roots[0])
    profiles: list[census.RimProfile] = [
        census.measure_rim_profile(MapDocument.from_bytes(game.read(path), persist_cache=False))
        for path in game.list("DATA/ART/MAPS/_MP_LAND_*.TED")]
    # frame_map retains its conservative historical envelope; city exclusion narrows the census cohort.
    mountains: list[census.RimProfile] = [profile for profile in profiles
        if census.infer_frame_type({name: value for name, value in profile.items()
            if name not in ("rim_built_texture_share", "rim_building_object_share")}) == "mountain"]
    natural_mountains: list[census.RimProfile] = [profile for profile in profiles
        if census.infer_frame_type(dict(profile)) == "mountain"]
    assert len(natural_mountains) == len(mountains) - 1
    assert mountains
    for name, (shipped_minimum, shipped_maximum) in tools_frame.SHIPPED_MOUNTAIN_EXTREMA.items():
        values: list[float] = [profile[name] for profile in mountains]
        assert min(values) == pytest.approx(shipped_minimum), name
        assert max(values) == pytest.approx(shipped_maximum), name
    flattest_world: float = min(profile["playable_neighbour_rms_delta_world_units"] for profile in mountains)
    assert flattest_world == pytest.approx(tools_frame.SHIPPED_MOUNTAIN_MIN_PLAYABLE_RELIEF_WORLD)


def test_coverage_samples_walk_the_playable_edge_once() -> None:
    document: MapDocument = rim_document()
    covered: np.ndarray
    positions_world: np.ndarray
    covered, positions_world = census.measure_rim_coverage_samples(document)
    assert len(covered) == len(positions_world) == PERIMETER_CELLS
    assert len({tuple(position) for position in positions_world.tolist()}) == PERIMETER_CELLS
    on_edge: np.ndarray = ((positions_world == PLAY_MIN_CELL * shaping.CELL)
                           | (positions_world[:, :1] == PLAY_MAX_COL * shaping.CELL)
                           | (positions_world[:, 1:] == PLAY_MAX_ROW * shaping.CELL)).any(axis=1)
    assert on_edge.all()
    np.testing.assert_array_equal(positions_world[0], (PLAY_MIN_CELL * shaping.CELL, PLAY_MIN_CELL * shaping.CELL))
