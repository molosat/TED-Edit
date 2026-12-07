"""W5 city paving and skyline caps on synthetic districts; no live editor state."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from tededit import masking
from tededit.agent.authoring import district
from tededit.agent import AgentContext, ToolResult, run_tool
from tededit.agent import tools_district
from test_agent_district_calibration import paved_context as paved_context

FOOTPRINT: district.Footprint = (80.0, 20.0, -40.0, -10.0)
LOW_HEIGHT_WORLD = 100.0
TALL_HEIGHT_WORLD = 200.0
ROW_MODULE_COUNT = 12
ROW_SPACING_WORLD = 82.0
AREA: district.Polygon = ((400.0, 400.0), (1800.0, 400.0), (1800.0, 1800.0), (400.0, 1800.0))
TEST_SEED = 17


def _make_row() -> tuple[district.Placement, ...]:
    return tuple(district.Placement(f"TALL_{index % 2}", (index * ROW_SPACING_WORLD, 0.0), 0.0,
        district.rectangle((index * ROW_SPACING_WORLD, 0.0), 0.0, FOOTPRINT), "buildings")
        for index in range(ROW_MODULE_COUNT))


def test_mixed_tall_types_cannot_evade_shadow_run_or_share_caps() -> None:
    types: tuple[district.ObjectType, ...] = (
        district.ObjectType("TALL_0", FOOTPRINT, height_world=TALL_HEIGHT_WORLD),
        district.ObjectType("TALL_1", FOOTPRINT, height_world=TALL_HEIGHT_WORLD),
        district.ObjectType("LOW", FOOTPRINT, height_world=LOW_HEIGHT_WORLD),
    )
    row: tuple[district.Placement, ...] = _make_row()
    assert district.measure_tall_facades(row, types).longest_run_count == ROW_MODULE_COUNT
    capped: tuple[district.Placement, ...] = district.cap_tall_facades(row, types)
    measured: district.TallFacadeMeasurement = district.measure_tall_facades(capped, types)
    assert len(capped) == ROW_MODULE_COUNT
    assert measured.tall_count > 0
    assert measured.share_ratio <= district.SHIPPED_TALL_FACADE_SHARE_RANGE_RATIO[1]
    assert measured.longest_run_count <= district.SHIPPED_TALL_FACADE_RUN_RANGE_COUNT[1]
    assert any(placed.type_name == "LOW" for placed in capped)
    assert all(placed.footprint == original.footprint for placed, original in zip(capped, row))


def test_tall_only_or_nonfitting_low_palettes_leave_courtyards() -> None:
    tall: district.ObjectType = district.ObjectType("TALL_0", FOOTPRINT, height_world=TALL_HEIGHT_WORLD)
    oversized_low: district.ObjectType = district.ObjectType("LOW", (160.0, 20.0, -80.0, -10.0), height_world=LOW_HEIGHT_WORLD)
    row: tuple[district.Placement, ...] = tuple(replace(placed, type_name=tall.name) for placed in _make_row())
    for types in ((tall,), (tall, oversized_low)):
        capped: tuple[district.Placement, ...] = district.cap_tall_facades(row, types)
        assert len(capped) < len(row)
        assert district.measure_tall_facades(capped, types).share_ratio <= district.SHIPPED_TALL_FACADE_SHARE_RANGE_RATIO[1]


@pytest.mark.parametrize("prepaint", [False, True])
@pytest.mark.parametrize("street_slot", [None, 1])
def test_paving_stays_in_shipped_range_even_over_existing_paving(
    paved_context: AgentContext, prepaint: bool, street_slot: int | None,
) -> None:
    if prepaint:
        run_tool(paved_context, "paint_texture", {"slot": 1, "polygon": [list(point) for point in AREA], "edge_roughness": 0.0})
    arguments: dict[str, object] = {"area": [list(point) for point in AREA], "building_types": [{"type": "PROP_C"}],
        "wall_types": [], "clutter_types": [], "landmark_types": [], "pavement_slot": 1, "seed": TEST_SEED}
    if street_slot is not None:
        arguments["street_slot"] = street_slot
    result: ToolResult = run_tool(paved_context, "build_district", arguments)
    measured: dict[str, object] = result.data["district_measurements"]
    assert tools_district.SHIPPED_PAVED_SHARE_RANGE_RATIO[0] <= measured["paved_share_ratio"] <= tools_district.SHIPPED_PAVED_SHARE_RANGE_RATIO[1]
    interior: np.ndarray = masking.polygon_plane(AREA, paved_context.document.layers.shape)
    assert np.any(paved_context.document.layers[interior] == result.data["courtyard_slot"])
    assert result.data["courtyard_cells"] > 0
    assert measured["tall_facade_height_world"] == district.TALL_FACADE_HEIGHT_WORLD
    assert measured["longest_tall_facade_run_count"] == 0
