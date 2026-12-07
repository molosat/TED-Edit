"""a landmark plate stays over the water table by the pond freeboard, and standing water no water
tool recorded is warned of by check_map and left out of the census water gate. Synthetic maps; no game data."""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
from test_agent_terrain_w10 import make_context

from tededit import shaping
from tededit.agent.authoring import landmarks
from tededit.agent import AgentContext, AgentToolError, census, tools_check, tools_sites, tools_water
from tededit.document import MapDocument

# A hollow dug under the table: a disc this wide and this deep, at this centre.
HOLLOW_CENTRE_WORLD: tuple[float, float] = (1500.0, 1500.0)
HOLLOW_RADIUS_WORLD = 200.0
HOLLOW_DEPTH_WORLD = 10.0
# A recorded pond far from the hollow, so the map records some water.
POND_CENTRE_WORLD: tuple[float, float] = (400.0, 400.0)
POND_HALF_SIDE_WORLD = 60.0
CRATER_SCALE_RATIO = 1.0
CRATER_SEED = 3
# Ground this high east of the crater site holds the crater's floor over the table.
HIGH_GROUND_WORLD = 60.0
HIGH_GROUND_START_X_WORLD = 2200.0


def _dig_hollow(document: MapDocument) -> None:
    rows, cols = np.indices(document.heights.shape)
    in_hollow: np.ndarray = (np.hypot(cols * shaping.CELL - HOLLOW_CENTRE_WORLD[0],
                                      rows * shaping.CELL - HOLLOW_CENTRE_WORLD[1]) <= HOLLOW_RADIUS_WORLD)
    document.heights[in_hollow] = -round(HOLLOW_DEPTH_WORLD / document.height_scale)
    document.set_field("terrain.water_render_mode", None, "Water")
    document.set_field("terrain.water_table_height", None, 0.0)


def _record_pond_and_dig_it(document: MapDocument) -> None:
    x_world, y_world = POND_CENTRE_WORLD
    outline: list[list[float]] = [[x_world - POND_HALF_SIDE_WORLD, y_world - POND_HALF_SIDE_WORLD],
                                  [x_world + POND_HALF_SIDE_WORLD, y_world - POND_HALF_SIDE_WORLD],
                                  [x_world + POND_HALF_SIDE_WORLD, y_world + POND_HALF_SIDE_WORLD],
                                  [x_world - POND_HALF_SIDE_WORLD, y_world + POND_HALF_SIDE_WORLD]]
    row: int = round(y_world / shaping.CELL)
    col: int = round(x_world / shaping.CELL)
    document.heights[row - 1:row + 2, col - 1:col + 2] = -round(HOLLOW_DEPTH_WORLD / document.height_scale)
    extra: dict[str, str] = dict(document.sidecar.extra)
    extra[tools_water.PONDS_KEY] = json.dumps([{"centre_world": list(POND_CENTRE_WORLD), "outline_world": outline,
                                                "area_hectares": 1.0, "depth_world": HOLLOW_DEPTH_WORLD}])
    document.set_sidecar(replace(document.sidecar, extra=tuple(sorted(extra.items()))), label="Pond records")


def test_unrecorded_hollow_is_warned_of_and_left_out_of_the_water_gate() -> None:
    context: AgentContext = make_context("Naboo")
    document: MapDocument = context.document
    _dig_hollow(document)
    # With no water record the whole wet share is the map's own water: the census judges all of it.
    assert census.measure_unrecorded_water_share(document) == {}
    _record_pond_and_dig_it(document)
    unrecorded: tools_water.UnrecordedWater = tools_water.find_unrecorded_water(document)
    assert len(unrecorded.pieces) == 1
    assert unrecorded.pieces[0].centre_world == pytest.approx(HOLLOW_CENTRE_WORLD, abs=shaping.CELL)
    share: float = census.measure_unrecorded_water_share(document)[census.UNRECORDED_WATER_METRIC]
    assert share == pytest.approx(float(unrecorded.mask.mean()))
    assert not (unrecorded.mask & tools_water.rasterize_pond_keep_off(document)).any()
    rows: list[dict[str, object]] = tools_check.find_unrecorded_water_rows(context)
    assert [row["rule"] for row in rows] == [tools_check.UNRECORDED_WATER_RULE]


def test_crater_under_the_table_is_refused_with_the_nearest_dry_site() -> None:
    context: AgentContext = make_context("Dantooine")
    document: MapDocument = context.document
    cols: np.ndarray = np.indices(document.heights.shape)[1]
    document.heights[cols * shaping.CELL >= HIGH_GROUND_START_X_WORLD] = round(HIGH_GROUND_WORLD / document.height_scale)
    document.set_field("terrain.water_render_mode", None, "Water")
    document.set_field("terrain.water_table_height", None, -tools_water.POND_TABLE_FREEBOARD_WORLD)
    crater: landmarks.LandmarkRecipe = next(recipe for recipe in landmarks.recipes_for_family(landmarks.FAMILY_TEMPERATE)
                                            if recipe.terrain == landmarks.TERRAIN_CRATER)
    before: bytes = document.preview_bytes
    with pytest.raises(AgentToolError, match=r"Place it at \[(\d+), \d+\]") as refusal:
        tools_sites._shape_landmark_ground(context, crater, HOLLOW_CENTRE_WORLD, crater.radius_world,
                                           CRATER_SCALE_RATIO, CRATER_SEED)
    site_x_world: float = float(str(refusal.value).split("Place it at [")[1].split(",")[0])
    assert site_x_world >= HIGH_GROUND_START_X_WORLD
    assert document.preview_bytes == before
