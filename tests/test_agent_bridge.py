"""Bridge placement and bank grading contracts over isolated synthetic maps, without UI state."""

from dataclasses import replace
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from editing_helpers import make_editable_map, retype_provider, selected_record

from tededit import alo, kernel, shaping, slope_map, slope_rule
from tededit.agent.authoring import layout_planner
from tededit.agent import TOOLS, AgentContext, AgentToolError, ToolResult, run_tool
from tededit.agent import (blockers, bridge_decks, design_notes, guidance, reference, tools_canyon, tools_layout,
                           tools_terrain, tools_water)
from tededit.agent.tools_terrain import (
    BRIDGE_BEARING_OVERLAP_WORLD,
    BRIDGE_DECK_LIFT_WORLD,
    BRIDGE_DECK_MAX_GAP_WORLD,
    DEFAULT_BRIDGE_APPROACH_LENGTH_WORLD,
)
from tededit.document import MapDocument
from tededit.gamedata import GameData
from tededit.headless import Game
from tededit.scatter import name_crc
from tededit.templates import TemplateChoice, XmlCatalogue
from tededit.terrain import sample_height

SIDE_VERTICES = 65
DECK_SPAN_WORLD = 400.0
DECK_WIDTH_WORLD = 80.0
BANK_HEIGHT_WORLD = 100
# The ground beyond the banks, low enough under them that the default ramp keeps under the climb limit.
OUTER_GROUND_WORLD = 80
CHANNEL_HEIGHT_WORLD = -50
SHOULDER_WORLD = 20.0
START_WORLD: list[float] = [500.0, 600.0]
END_WORLD: list[float] = [700.0, 600.0]
ARGUMENTS: dict[str, Any] = {"type": "PROP_C", "start": START_WORLD, "end": END_WORLD}
HALF_RATIO = 0.5
QUARTER_TURN_DEGREES = 90.0
LONG_APPROACH_WORLD = 240.0
WIDE_SHOULDER_WORLD = 40.0
RAMP_MIDDLE_X_WORLD = 280.0
RAMP_MIDDLE_COLUMN = 14
DECK_START_COLUMN = 20
CORE_ROWS: slice = slice(27, 34)
FALLOFF_ROW = 26
OUTSIDE_FALLOFF_ROW = 25
CHANNEL_COLUMNS: slice = slice(26, 35)
# The deck runs x 400..800 (columns 20..40) along row 30 (y 600), 80 wide (rows 28..32).
DECK_FOOTPRINT_ROWS: slice = slice(28, 33)
DECK_FOOTPRINT_COLUMNS: slice = slice(DECK_START_COLUMN, 41)
DECK_CENTRE_ROW = 30
FAR_FROM_DECK_ROW = 0
# Holds the channel under the deck and its banks' edges.
CHANNEL_PROTECT_POLYGON_WORLD: list[list[float]] = [[540.0, 500.0], [660.0, 500.0], [660.0, 700.0], [540.0, 700.0]]
MODEL_SCALE_RATIO = 2.0
DECK_TOP_WORLD = 12.0
CENTRE_OFFSET_WORLD: tuple[float, float] = (30.0, -20.0)
LONG_DECK_SPAN_WORLD = 800.0
MESH_CHUNK = 0x400
MESH_BOUNDS_CHUNK = 0x402
MATERIAL_CHUNK = 0x10100
SHADER_CHUNK = 0x10101
GEOMETRY_CHUNK = 0x10000
GEOMETRY_COUNTS_CHUNK = 0x10001
VERTEX_FORMAT_CHUNK = 0x10002
VERTICES_CHUNK = 0x10007
INDICES_CHUNK = 0x10004
CONTAINER_BIT = 0x80000000
WATER_CODE = 0x20
RAMP_PAINT_SLOT = 1
# A slot a later edit paints over a ramp, not the ramp's own.
LATER_PAINT_SLOT = 2
# The deck is drawn as a strip of quads along its span: both ends, the middle, and the bearings between.
DECK_STRIP_RATIOS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
# An arch's middle rises this far over its ends (shipped Felucia's rock arch rises about 90).
ARCH_RISE_WORLD = 60.0
# The river map the planner reads (test_planner_crosses_the_river_at_a_placed_bridge): the shape of the forest
# map, 6200 units a side with the playable area 680 in from the edge and the bases either side of a river 80 deep
# down the middle, its walls (53 degrees) over the planner's road slope limit, bridged a third of the way down it by a
# deck the forest agent's Dathomir size.
RIVER_SIDE_VERTICES = 311
RIVER_PLAYABLE_INSET_WORLD = 680.0
RIVER_FLOOR_HALF_WIDTH_WORLD = 50.0
RIVER_BANK_HALF_SPAN_WORLD = 110.0
RIVER_DEPTH_WORLD = 80
RIVER_BRIDGE_ROW_RATIO = 0.34
RIVER_BRIDGE_SPAN_WORLD = 270.0
RIVER_BRIDGE_WIDTH_WORLD = 160.0
RIVER_BASES_WORLD: tuple[tuple[float, float], tuple[float, float]] = ((1240.0, 2960.0), (4980.0, 3230.0))
RIVER_CAPTURE_PAIRS = 2
RIVER_LANE_COUNT = 2
RIVER_SEED = 1511
# World units per stored height count on shipped maps (25/512).
STORED_HEIGHT_SCALE = 25 / 512
# offset_heights raised a road 25 world units through a deck; the agent painted Steep (2) over decks.
RAISE_WORLD = 25.0
STEEP_CODE = 2
# Covers the deck's east end (x 720..800 at y 600); its falloff (the tool's minimum) stops at the pivot, x 600.
DECK_EAST_END_POLYGON_WORLD: list[list[float]] = [[720.0, 540.0], [820.0, 540.0], [820.0, 660.0], [720.0, 660.0]]
OFFSET_FALLOFF_WORLD = 120.0
# Hills over the whole deck and both banks, shaped by shape_landform's own undo step.
HILLS_POLYGON_WORLD: list[list[float]] = [[300.0, 400.0], [900.0, 400.0], [900.0, 800.0], [300.0, 800.0]]
HILLS_AMPLITUDE_WORLD = 60.0
HILLS_FEATURE_SCALE_WORLD = 120.0
TREE_TYPE = "PROP_TEST_TREE"
ON_DECK_WORLD: list[float] = [650.0, 610.0]
OFF_DECK_WORLD: list[float] = [650.0, 300.0]
# Dense enough that an unfiltered scatter would put several trees on the 400 x 80 deck.
SCATTER_POLYGON_WORLD: list[list[float]] = [[400.0, 500.0], [800.0, 500.0], [800.0, 700.0], [400.0, 700.0]]
SCATTER_DENSITY_PER_HECTARE = 400.0
SCATTER_MIN_SPACING_WORLD = 10.0
# canopy trees whose pivots stood just south of the north deck spread their crowns over its south half, and
# sandbag cover (PROP_GOOD_GROUND_AREA) stood over the south deck. Each test model is a flat square this wide at this
# height over its pivot, standing 50 world units south of the deck's edge in the channel (ground -50), so its south
# 30 world units reach over the deck walk surface (101) by 49.
CANOPY_TREE_TYPE = "PROP_TEST_CANOPY_TREE"
SANDBAG_TYPE = "PROP_TEST_SANDBAGS"
CANOPY_WIDTH_WORLD = 160.0
CANOPY_TOP_WORLD = 200.0
BESIDE_DECK_WORLD: list[float] = [600.0, 690.0]
# a wedge of ground poked through the deck off its centre line. This raises the deck's north edge
# vertices (row 32, y 640) under its middle to 30 world units over the walk surface; the centre line (row 30) keeps
# its height.
DECK_NORTH_EDGE_ROW = 32
WEDGE_COLUMNS: slice = slice(28, 31)
WEDGE_HEIGHT_WORLD = 130
# The channel under the deck, as Water passability or below a water table, against trees scattered over both banks.
WATER_TABLE_WORLD = -20.0
WATER_SCATTER_POLYGON_WORLD: list[list[float]] = [[420.0, 100.0], [780.0, 100.0], [780.0, 400.0], [420.0, 400.0]]
CHANNEL_X_RANGE_WORLD: tuple[float, float] = (520.0, 680.0)
# the ground fell 35.6 world units across the west ramp, from -2.6 at x 1540 to -34.4 at the
# caller's bank point. The desert map is built at the stored height scale, which the slope rule assumes.
DESERT_FALL_WORLD = 35.6
DESERT_BANK_WORLD = 0.0
# Both caller's bank points lie in a trench across the banks (x 420..500 and 700..780), as an earlier run lay in Path carve's;
# or the ground falls past the west pad end (x 360) from column 17 (x 340) on.
DESERT_TRENCH_COLUMNS: tuple[slice, ...] = (slice(21, 26), slice(35, 40))
DESERT_FALL_COLUMNS: tuple[slice, ...] = (slice(0, 18),)
# Water across the west ramp (x 300..320), which no grading turns crossable.
WATER_BAND_COLUMNS: slice = slice(15, 17)
# A water table over the fixture's banks (100, deck at 101), and bank lips raised over it from row 40 (y 800) on.
FLOOD_WATER_TABLE_WORLD = 102.0
HIGH_BANK_WORLD = 150
HIGH_BANK_FIRST_ROW = 40
BANK_LIP_COLUMNS: tuple[int, ...] = (25, 35)
# A channel floor x 280..920 round x 600: each one-vertex bank wall's half rise, its lip, lies 330 from the middle,
# 660 apart, past the 400 deck and its two 40 pads (480).
WIDE_CHANNEL_COLUMNS: slice = slice(14, 47)
WIDE_CHANNEL_MIDDLE_WORLD = 600.0
WIDE_CHANNEL_LIP_SPAN_WORLD = 660.0
# bank points 230 apart were refused against a usable span of 229.34 (deck minus bearing
# overlap). These lie 400 apart round x 680, past the 360 usable span, with the channel (x 520..680) under the deck.
WIDE_POINTS_START_WORLD: list[float] = [480.0, 600.0]
WIDE_POINTS_END_WORLD: list[float] = [880.0, 600.0]
# Ground rising this much per vertex (22 degrees at 20 world units a vertex, over the climb limit), under an abutment
# pad window (columns 20..29) and a ramp window beside it (columns 30..39), both levelled to SEAM_LEVEL_WORLD, under
# the ground beside the pad (240 at column 30), so the pad's last column first sees a step.
SEAM_RISE_PER_VERTEX_WORLD = 8
SEAM_ROWS: slice = slice(20, 40)
SEAM_PAD_COLUMNS: slice = slice(20, 30)
SEAM_RAMP_COLUMNS: slice = slice(30, 40)
SEAM_LEVEL_WORLD = 100.0
# A blocked cut across the corridor's centre line (Water, flat) and a steeper blocked cell on its edge (row 28 lies
# 40 off the centre line at y 600) beside a raised vertex, for a corridor this wide.
CUT_COLUMN = 30
CUT_FEET_WORLD: tuple[tuple[float, float], tuple[float, float]] = ((300.0, 600.0), (900.0, 600.0))
CUT_CORRIDOR_WIDTH_WORLD = 120.0
SPIKE_ROW = 28
SPIKE_COLUMN = 20
SPIKE_RAISED_COLUMN = 21
SPIKE_HEIGHT_WORLD = 300
# Square ponds west of the west ramp's foot ([200, 600]): one whose keep-off ring holds the foot (60 world units off),
# one whose planner band holds it (160 off, past the 100 ring and inside the band).
POND_RING_OUTLINE_WORLD: tuple[tuple[float, float], ...] = ((60.0, 560.0), (140.0, 560.0), (140.0, 640.0),
                                                             (60.0, 640.0))
POND_BAND_OUTLINE_WORLD: tuple[tuple[float, float], ...] = ((0.0, 560.0), (40.0, 560.0), (40.0, 640.0),
                                                             (0.0, 640.0))
# A pond hollow (x 80..180, y 520..680) 60 under the outer ground, its east rim wall right past the west foot (x 200).
# The foot's strip spans y 560..640 (rows 28..32); the first stretch whose strip keeps off the rim (rows 36..40) lies
# 160 along the channel.
POND_HOLLOW_ROWS: slice = slice(26, 35)
POND_HOLLOW_COLUMNS: slice = slice(4, 10)
POND_HOLLOW_FLOOR_WORLD = 20
POND_RIM_SLIDE_WORLD = 160


class FakeModelData(GameData):
    def __init__(self) -> None:
        self.models: dict[str, bytes] = {"bridge.alo": make_model_box(),
                                        "long.alo": make_model_box(span_world=LONG_DECK_SPAN_WORLD),
                                        "arch.alo": make_model_box(rise_world=ARCH_RISE_WORLD),
                                        "canopy.alo": make_model_box(span_world=CANOPY_WIDTH_WORLD,
                                                                     width_world=CANOPY_WIDTH_WORLD,
                                                                     top_world=CANOPY_TOP_WORLD)}
        self.reads: list[str] = []

    def read(self, virtual_path: str) -> bytes:
        name: str = virtual_path.rsplit("/", 1)[-1]
        self.reads.append(name)
        if name not in self.models:
            raise FileNotFoundError(name)
        return self.models[name]


def pack_chunk(chunk_id: int, body: bytes, *, is_container: bool = False) -> bytes:
    return struct.pack("<II", chunk_id, len(body) | (CONTAINER_BIT if is_container else 0)) + body


def make_deck_geometry(low: np.ndarray, high: np.ndarray, long_axis: str, rise_model: float,
                       top_world: float = DECK_TOP_WORLD) -> bytes:
    """A material and a strip of quads across the box at its top height, the middle ``rise_model`` over the ends."""
    long_index: int = 0 if long_axis == "x" else 1
    ends_height_model: float = top_world / MODEL_SCALE_RATIO - rise_model
    corners: list[tuple[float, float, float]] = []
    for ratio in DECK_STRIP_RATIOS:
        height_model: float = ends_height_model + rise_model * (1 - abs(2 * ratio - 1))
        for side in (low, high):
            corner: np.ndarray = side.copy()
            corner[long_index] = low[long_index] + ratio * (high[long_index] - low[long_index])
            corners.append((float(corner[0]), float(corner[1]), height_model))
    vertices: np.ndarray = np.zeros(len(corners), dtype=alo.MASTER_VERTEX)
    vertices["position"] = corners
    indices: list[int] = []
    for quad in range(len(DECK_STRIP_RATIOS) - 1):
        first: int = 2 * quad
        indices += [first, first + 1, first + 2, first + 1, first + 3, first + 2]
    material: bytes = pack_chunk(MATERIAL_CHUNK, pack_chunk(SHADER_CHUNK, b"MeshGloss.fx\0"), is_container=True)
    geometry: bytes = pack_chunk(GEOMETRY_CHUNK, b"".join((
        pack_chunk(GEOMETRY_COUNTS_CHUNK, struct.pack("<II", len(vertices), len(indices) // 3)),
        pack_chunk(VERTEX_FORMAT_CHUNK, b"alD3dVertNU2\0"),
        pack_chunk(VERTICES_CHUNK, vertices.tobytes()),
        pack_chunk(INDICES_CHUNK, struct.pack(f"<{len(indices)}H", *indices)))), is_container=True)
    return material + geometry


def make_model_box(
    *, span_world: float = DECK_SPAN_WORLD, width_world: float = DECK_WIDTH_WORLD, long_axis: str = "x",
    centre_world: tuple[float, float] = (0.0, 0.0), rise_world: float = 0.0, top_world: float = DECK_TOP_WORLD,
) -> bytes:
    size: np.ndarray = np.array((span_world, width_world))
    if long_axis == "y":
        size = size[::-1]
    centre: np.ndarray = np.asarray(centre_world)
    low: np.ndarray = (centre - size * HALF_RATIO) / MODEL_SCALE_RATIO
    high: np.ndarray = (centre + size * HALF_RATIO) / MODEL_SCALE_RATIO
    bounds: bytes = struct.pack("<I6fIII", 0, *low, 0.0, *high, top_world / MODEL_SCALE_RATIO, 0, 0, 0)
    mesh: bytes = pack_chunk(MESH_BOUNDS_CHUNK, bounds) + make_deck_geometry(
        low, high, long_axis, rise_world / MODEL_SCALE_RATIO, top_world)
    return pack_chunk(MESH_CHUNK, mesh, is_container=True)


@pytest.fixture
def model_data() -> FakeModelData:
    return FakeModelData()


@pytest.fixture
def bridge_context(tmp_path: Path, model_data: FakeModelData) -> AgentContext:
    heights: np.ndarray = np.full((SIDE_VERTICES, SIDE_VERTICES), OUTER_GROUND_WORLD, dtype=np.int16)
    heights[:, 25] = BANK_HEIGHT_WORLD
    heights[:, 35] = BANK_HEIGHT_WORLD
    heights[:, 26:35] = CHANNEL_HEIGHT_WORLD
    document: MapDocument = make_editable_map(tmp_path, heights)
    document.height_scale = 1.0
    parser: Any = kernel.import_kernel_module("xmlsrc")
    root: Any = parser.parse_bytes(b"""<Types>
        <Prop Name="BASE"><Land_Model_Name>bridge</Land_Model_Name><Scale_Factor>2</Scale_Factor></Prop>
        <Prop Name="PROP_C"><Variant_Of_Existing_Type>BASE</Variant_Of_Existing_Type></Prop>
        <Prop Name="PROP_LONG_BRIDGE"><Land_Model_Name>long.alo</Land_Model_Name><Scale_Factor>2</Scale_Factor></Prop>
        <Prop Name="PROP_SHORT_BRIDGE"><Variant_Of_Existing_Type>BASE</Variant_Of_Existing_Type></Prop>
        <Prop Name="PROP_HUGE"><Variant_Of_Existing_Type>PROP_LONG_BRIDGE</Variant_Of_Existing_Type></Prop>
        <Prop Name="PROP_BROKEN_BRIDGE"><Land_Model_Name>missing</Land_Model_Name></Prop>
        <Prop Name="PROP_ARCH_BRIDGE"><Land_Model_Name>arch</Land_Model_Name><Scale_Factor>2</Scale_Factor></Prop>
        <Prop Name="PROP_TEST_CANOPY_TREE"><Land_Model_Name>canopy</Land_Model_Name><Scale_Factor>2</Scale_Factor></Prop>
        <Prop Name="PROP_TEST_SANDBAGS"><Land_Model_Name>canopy</Land_Model_Name><Scale_Factor>2</Scale_Factor></Prop>
    </Types>""")
    definitions: dict[str, Any] = {node.attrib["Name"]: node for node in root.children}
    catalogue: XmlCatalogue = XmlCatalogue(definitions, [], tuple(definitions), {})
    # Bridges need no LAND_OBSTACLE; inherited visual model and scale determine their size.
    game: Game = Game(model_data, {}, catalogue)
    return AgentContext(document, game, retype_provider(document))


@pytest.mark.parametrize("long_axis", ["x", "y"])
@pytest.mark.parametrize("reverse", [False, True])
def test_midpoint_and_heading_follow_banks(
    bridge_context: AgentContext, model_data: FakeModelData, long_axis: str, reverse: bool,
) -> None:
    model_data.models["bridge.alo"] = make_model_box(long_axis=long_axis, centre_world=CENTRE_OFFSET_WORLD)
    start: list[float] = [500.0, 500.0]
    end: list[float] = [700.0, 700.0]
    if reverse:
        start, end = end, start
    result: ToolResult = run_tool(bridge_context, "place_bridge", {**ARGUMENTS, "start": start, "end": end})
    placed: Any = bridge_context.document.object(result.data["bridge_id"])
    expected_degrees: float = math.degrees(math.atan2(end[1] - start[1], end[0] - start[0]))
    # The renderer lays model x along world y at heading 0, so an x-long deck turns back a quarter.
    if long_axis == "x":
        expected_degrees -= QUARTER_TURN_DEGREES
    angle: float = math.radians(expected_degrees + QUARTER_TURN_DEGREES)
    rotation: np.ndarray = np.array(((math.cos(angle), -math.sin(angle)), (math.sin(angle), math.cos(angle))))
    deck_centre: np.ndarray = np.asarray(placed.position[:2]) + rotation @ np.asarray(CENTRE_OFFSET_WORLD)
    np.testing.assert_allclose(deck_centre, (600.0, 600.0))
    assert placed.rotation[2] == pytest.approx(expected_degrees)
    assert result.data["deck_span"] == DECK_SPAN_WORLD
    assert result.data["deck_width"] == DECK_WIDTH_WORLD


def test_full_width_ramps_pads_and_channel_beside_the_causeway(bridge_context: AgentContext) -> None:
    document: MapDocument = bridge_context.document
    channel_before: np.ndarray = document.heights[:, CHANNEL_COLUMNS].copy()
    result: ToolResult = run_tool(bridge_context, "place_bridge", ARGUMENTS)
    assert result.data["approach_width"] == DECK_WIDTH_WORLD + SHOULDER_WORLD + SHOULDER_WORLD
    assert result.data["abutment_heights"] == [BANK_HEIGHT_WORLD, BANK_HEIGHT_WORLD]
    # The left ramp runs from x=360 to x=200; every sample across its core is equally graded.
    ramp_middle_world: float = (BANK_HEIGHT_WORLD + OUTER_GROUND_WORLD) * HALF_RATIO
    assert result.data["approach_lengths"] == [DEFAULT_BRIDGE_APPROACH_LENGTH_WORLD] * 2
    np.testing.assert_array_equal(document.heights[CORE_ROWS, RAMP_MIDDLE_COLUMN], ramp_middle_world)
    assert OUTER_GROUND_WORLD < document.heights[FALLOFF_ROW, RAMP_MIDDLE_COLUMN] < ramp_middle_world
    assert document.heights[OUTSIDE_FALLOFF_ROW, RAMP_MIDDLE_COLUMN] == OUTER_GROUND_WORLD
    np.testing.assert_array_equal(document.heights[CORE_ROWS, DECK_START_COLUMN], BANK_HEIGHT_WORLD)
    np.testing.assert_array_equal(document.heights[:OUTSIDE_FALLOFF_ROW, CHANNEL_COLUMNS],
                                  channel_before[:OUTSIDE_FALLOFF_ROW])
    deck_surface_world: float = BANK_HEIGHT_WORLD + BRIDGE_DECK_LIFT_WORLD
    assert result.data["deck_surface_height"] == deck_surface_world
    assert document.object(result.data["bridge_id"]).position[2] == deck_surface_world - DECK_TOP_WORLD


def test_ground_under_the_deck_sits_at_its_walk_height(bridge_context: AgentContext) -> None:
    """troopers crossing the Dathomir bridges vanished mid-deck because place_bridge left the channel (and
    later a ford) under the deck, and units walk the terrain, never the prop. Shipped UM06_DARK_ALLY stands its
    Dathomir bridge on a causeway at the deck height, so the whole deck footprint is now ground at the walk height,
    Clear for every class."""
    document: MapDocument = bridge_context.document
    result: ToolResult = run_tool(bridge_context, "place_bridge", ARGUMENTS)
    np.testing.assert_array_equal(document.heights[DECK_FOOTPRINT_ROWS, DECK_FOOTPRINT_COLUMNS], BANK_HEIGHT_WORLD)
    np.testing.assert_array_equal(document.passability[DECK_FOOTPRINT_ROWS, DECK_FOOTPRINT_COLUMNS],
                                  slope_rule.CLEAR)
    placed: Any = document.object(result.data["bridge_id"])
    deck_walk_world: float = placed.position[2] + DECK_TOP_WORLD
    assert 0 <= deck_walk_world - BANK_HEIGHT_WORLD <= BRIDGE_DECK_MAX_GAP_WORLD


def test_water_under_the_deck_becomes_clear(bridge_context: AgentContext) -> None:
    """A river rule paints Water in its bed; ground units cannot cross Water, so the causeway is Clear."""
    document: MapDocument = bridge_context.document
    document._apply_plane("passability", slice(0, SIDE_VERTICES), CHANNEL_COLUMNS,
                          np.full((SIDE_VERTICES, CHANNEL_COLUMNS.stop - CHANNEL_COLUMNS.start), WATER_CODE,
                                  dtype=document.passability.dtype), label="River rule")
    run_tool(bridge_context, "place_bridge", ARGUMENTS)
    np.testing.assert_array_equal(document.passability[DECK_CENTRE_ROW, CHANNEL_COLUMNS], slope_rule.CLEAR)
    np.testing.assert_array_equal(document.passability[FAR_FROM_DECK_ROW, CHANNEL_COLUMNS], WATER_CODE)


def test_arch_is_refused_with_its_rise(bridge_context: AgentContext, model_data: FakeModelData) -> None:
    """Shipped Felucia's rock arch rises about 90 world units mid-span: units would pass beneath it, hidden."""
    listed: dict[str, Any] = {row["type"]: row for row in run_tool(bridge_context, "list_bridges", {}).data["bridges"]}
    assert "an arch" in listed["PROP_ARCH_BRIDGE"]["walk_refusal"]
    assert listed["PROP_LONG_BRIDGE"]["walk_refusal"] is None
    model_data.models["bridge.alo"] = make_model_box(rise_world=ARCH_RISE_WORLD)
    with pytest.raises(AgentToolError, match=r"rises \d+ world units along its span \(an arch.*hidden"):
        run_tool(bridge_context, "place_bridge", ARGUMENTS)
    assert not bridge_context.document.objects


def test_land_obstacle_deck_is_refused(bridge_context: AgentContext) -> None:
    assert bridge_context.game is not None
    parser: Any = kernel.import_kernel_module("xmlsrc")
    bridge_context.game.catalogue.definitions["PROP_C"] = parser.parse_bytes(
        b"<Prop><Land_Model_Name>bridge</Land_Model_Name><Scale_Factor>2</Scale_Factor>"
        b"<LandBehavior>LAND_OBSTACLE</LandBehavior></Prop>")
    with pytest.raises(AgentToolError, match="LAND_OBSTACLE.*blocks ground units"):
        run_tool(bridge_context, "place_bridge", ARGUMENTS)
    assert not bridge_context.document.objects


def test_protected_channel_under_the_deck_is_refused(bridge_context: AgentContext) -> None:
    """A protect region holds the channel, so the causeway cannot rise: place_bridge refuses and rolls back."""
    document: MapDocument = bridge_context.document
    heights_before: np.ndarray = document.heights.copy()
    run_tool(bridge_context, "protect_region", {"polygon": CHANNEL_PROTECT_POLYGON_WORLD, "on": True})
    with pytest.raises(AgentToolError, match="units would walk beneath the deck"):
        run_tool(bridge_context, "place_bridge", ARGUMENTS)
    np.testing.assert_array_equal(document.heights, heights_before)
    assert not document.objects


def test_custom_shoulders_and_approach_length(bridge_context: AgentContext) -> None:
    result: ToolResult = run_tool(bridge_context, "place_bridge", {
        **ARGUMENTS, "shoulder": WIDE_SHOULDER_WORLD, "approach_length": LONG_APPROACH_WORLD})
    width_world: float = DECK_WIDTH_WORLD + WIDE_SHOULDER_WORLD + WIDE_SHOULDER_WORLD
    assert result.data["approach_width"] == width_world
    middle_x_world: float = RAMP_MIDDLE_X_WORLD - (
        LONG_APPROACH_WORLD - DEFAULT_BRIDGE_APPROACH_LENGTH_WORLD) * HALF_RATIO
    ground_world: np.ndarray = bridge_context.document.heights.astype(np.float64)
    samples: list[float] = [sample_height(ground_world, middle_x_world, START_WORLD[1] + offset)
                            for offset in np.arange(-width_world * HALF_RATIO,
                                                    width_world * HALF_RATIO + shaping.CELL, shaping.CELL)]
    np.testing.assert_allclose(samples, (BANK_HEIGHT_WORLD + OUTER_GROUND_WORLD) * HALF_RATIO)


def make_desert_bridge_context(tmp_path: Path, game: Game, low_columns: tuple[slice, ...]) -> AgentContext:
    """The fixture's channel and banks at the stored height scale, with the bank ground flat at DESERT_BANK_WORLD
    except low_columns, DESERT_FALL_WORLD lower."""
    heights_world: np.ndarray = np.full((SIDE_VERTICES, SIDE_VERTICES), DESERT_BANK_WORLD)
    heights_world[:, CHANNEL_COLUMNS] = CHANNEL_HEIGHT_WORLD
    for columns in low_columns:
        heights_world[:, columns] = DESERT_BANK_WORLD - DESERT_FALL_WORLD
    document: MapDocument = make_editable_map(tmp_path, np.rint(heights_world / STORED_HEIGHT_SCALE).astype(np.int16))
    assert document.height_scale == STORED_HEIGHT_SCALE
    return AgentContext(document, game, retype_provider(document))


@pytest.mark.parametrize("low_columns", [DESERT_TRENCH_COLUMNS, DESERT_FALL_COLUMNS],
                         ids=["bank points in a trench", "ground falling past the pad"])
def test_desert_ramp_keeps_under_the_climb_limit(tmp_path: Path, bridge_context: AgentContext,
                                                 low_columns: tuple[slice, ...]) -> None:
    """place_bridge seated the deck at the caller's bank point, down in a Path carve trench
    (abutment -34), and graded a fixed 160-unit s-curve ramp up to bank ground 35.6 higher, which climbed 16.9
    degrees across its whole width and closed the crossing. The deck now sits on the bank's lip outside the channel,
    and a ramp down to lower ground lengthens until its climb keeps under the limit."""
    assert bridge_context.game is not None
    context: AgentContext = make_desert_bridge_context(tmp_path, bridge_context.game, low_columns)
    result: ToolResult = run_tool(context, "place_bridge", ARGUMENTS)
    assert result.data["abutment_heights"] == [round(DESERT_BANK_WORLD)] * 2
    ramp_slopes_degrees: np.ndarray = slope_rule.slope_plane(context.document.heights)[DECK_CENTRE_ROW]
    assert ramp_slopes_degrees.max() <= slope_map.threshold_degrees()


def test_closed_crossing_is_refused_with_its_steepest_cell(bridge_context: AgentContext) -> None:
    """Water across the west ramp, which grading leaves Water, closes the way over the bridge: place_bridge names a
    cell and rolls the grading back."""
    document: MapDocument = bridge_context.document
    document._apply_plane("passability", slice(0, SIDE_VERTICES), WATER_BAND_COLUMNS,
                          np.full((SIDE_VERTICES, WATER_BAND_COLUMNS.stop - WATER_BAND_COLUMNS.start), WATER_CODE,
                                  dtype=document.passability.dtype), label="River rule")
    heights_before: np.ndarray = document.heights.copy()
    with pytest.raises(AgentToolError, match=r"No vehicle way crosses the bridge.*degrees at \[3[02]0, \d+\]"):
        run_tool(bridge_context, "place_bridge", ARGUMENTS)
    np.testing.assert_array_equal(document.heights, heights_before)
    assert not document.objects


def test_deck_under_the_water_table_is_refused_with_the_nearest_dry_stretch(
    bridge_context: AgentContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """two decks sat at -39.5 and -41.8 under a water table at -32, with no warning. Here the bank lips
    rise over the table from y 800 on, where most of the deck's width first stands on them."""
    document: MapDocument = bridge_context.document
    high_banks: np.ndarray = np.full((SIDE_VERTICES - HIGH_BANK_FIRST_ROW, 1), HIGH_BANK_WORLD,
                                     dtype=document.heights.dtype)
    for bank_column in BANK_LIP_COLUMNS:
        document._apply_plane("heights", slice(HIGH_BANK_FIRST_ROW, SIDE_VERTICES),
                              slice(bank_column, bank_column + 1), high_banks, label="Editor raise")
    monkeypatch.setattr(reference, "read_water_level_world", lambda _document: FLOOD_WATER_TABLE_WORLD)
    heights_before: np.ndarray = document.heights.copy()
    with pytest.raises(AgentToolError, match=r"under the water table at 102\.0.*200 world units along the channel: "
                                             r"start \[500, 800\], end \[700, 800\]"):
        run_tool(bridge_context, "place_bridge", ARGUMENTS)
    np.testing.assert_array_equal(document.heights, heights_before)
    assert not document.objects


def widen_channel(document: MapDocument) -> None:
    """The fixture's channel floor widened to WIDE_CHANNEL_COLUMNS, its one-vertex bank walls moved out beside it."""
    heights: np.ndarray = np.full((SIDE_VERTICES, SIDE_VERTICES), OUTER_GROUND_WORLD, dtype=document.heights.dtype)
    heights[:, WIDE_CHANNEL_COLUMNS.start - 1] = BANK_HEIGHT_WORLD
    heights[:, WIDE_CHANNEL_COLUMNS.stop] = BANK_HEIGHT_WORLD
    heights[:, WIDE_CHANNEL_COLUMNS] = CHANNEL_HEIGHT_WORLD
    document._apply_plane("heights", slice(0, SIDE_VERTICES), slice(0, SIDE_VERTICES), heights, label="Editor raise")


@pytest.mark.parametrize("bank_distance_world", [200.0, 500.0])
def test_too_long_refuses_with_lengths_and_alternatives(
    bridge_context: AgentContext, model_data: FakeModelData, monkeypatch: pytest.MonkeyPatch,
    bank_distance_world: float,
) -> None:
    """The channel's lips, not the caller's bank points, decide: a channel wider than the deck and its pads is refused
    however far apart the points are."""
    widen_channel(bridge_context.document)
    long_choice: TemplateChoice = TemplateChoice("PROP_LONG_BRIDGE", "index", name_crc("PROP_LONG_BRIDGE"))
    extra_choices: list[TemplateChoice] = [TemplateChoice(name, "index", name_crc(name)) for name in (
        "PROP_HUGE", "PROP_SHORT_BRIDGE", "PROP_BROKEN_BRIDGE")]
    choices: list[TemplateChoice] = [*bridge_context.provider.choices(), long_choice, long_choice, *extra_choices]
    monkeypatch.setattr(bridge_context.provider, "choices", lambda: choices)
    half_distance_world: float = bank_distance_world * HALF_RATIO
    with pytest.raises(AgentToolError) as refusal:
        run_tool(bridge_context, "place_bridge", {
            **ARGUMENTS, "start": [WIDE_CHANNEL_MIDDLE_WORLD - half_distance_world, START_WORLD[1]],
            "end": [WIDE_CHANNEL_MIDDLE_WORLD + half_distance_world, START_WORLD[1]]})
    message: str = str(refusal.value)
    assert f"The channel is {WIDE_CHANNEL_LIP_SPAN_WORLD:g} world units between its lips" in message
    assert f"reaches {DECK_SPAN_WORLD + 2 * BRIDGE_BEARING_OVERLAP_WORLD:g}" in message
    assert f"{long_choice.name}, reaching {LONG_DECK_SPAN_WORLD + 2 * BRIDGE_BEARING_OVERLAP_WORLD:g}" in message
    assert "river or canyon no wider than" in message and "use a ford" in message
    assert all(choice.name not in message for choice in extra_choices)
    # Once for the bounds, once for the deck surface.
    assert model_data.reads.count("long.alo") == 2
    assert model_data.reads.count("missing.alo") == 1
    assert not bridge_context.document.objects


def test_bank_points_wider_than_the_usable_span_still_place(bridge_context: AgentContext) -> None:
    """refused for 230 > 229.34 between the caller's points, although the deck seats on lips
    measured out to its pads anyway. The points now only set the midpoint and heading."""
    result: ToolResult = run_tool(bridge_context, "place_bridge", {
        **ARGUMENTS, "start": WIDE_POINTS_START_WORLD, "end": WIDE_POINTS_END_WORLD})
    assert result.data["deck_span"] == DECK_SPAN_WORLD
    assert math.dist(WIDE_POINTS_START_WORLD, WIDE_POINTS_END_WORLD) > DECK_SPAN_WORLD - BRIDGE_BEARING_OVERLAP_WORLD


def make_level_window(rows: slice, cols: slice, level_world: float) -> shaping.Window:
    shape: tuple[int, int] = (rows.stop - rows.start, cols.stop - cols.start)
    return shaping.Window(rows, cols, np.ones(shape, dtype=np.float32), np.full(shape, level_world))


def test_height_window_rewrites_slope_codes_one_vertex_past_its_edge(bridge_context: AgentContext) -> None:
    """the abutment pad's codes were set while the ramp ground beside it was still bank slope;
    the ramp window began one vertex farther out and left the pad's last column Steep on flat ground, closing the
    crossing. Each window now rewrites its neighbours' codes too."""
    document: MapDocument = bridge_context.document
    heights: np.ndarray = np.tile(np.arange(SIDE_VERTICES, dtype=document.heights.dtype) * SEAM_RISE_PER_VERTEX_WORLD,
                                  (SIDE_VERTICES, 1))
    whole: tuple[slice, slice] = (slice(0, SIDE_VERTICES), slice(0, SIDE_VERTICES))
    document._apply_plane("heights", *whole, heights, label="Editor raise")
    document._apply_plane("passability", *whole, slope_rule.reset_region(document.passability, heights, *whole),
                          label="Editor reset")
    tools_terrain._apply_window(document, make_level_window(SEAM_ROWS, SEAM_PAD_COLUMNS, SEAM_LEVEL_WORLD), "Pad")
    tools_terrain._apply_window(document, make_level_window(SEAM_ROWS, SEAM_RAMP_COLUMNS, SEAM_LEVEL_WORLD), "Ramp")
    np.testing.assert_array_equal(document.passability,
                                  slope_rule.reset_region(document.passability, document.heights, *whole))


def test_closed_crossing_names_the_cut_on_its_centre_line(bridge_context: AgentContext) -> None:
    """the refusal named the causeway's own side skirt (59.6 degrees) rather than the cut that closed
    the crossing. A cut parting the feet crosses the corridor's centre line, so a cell there is named."""
    document: MapDocument = bridge_context.document
    whole: tuple[slice, slice] = (slice(0, SIDE_VERTICES), slice(0, SIDE_VERTICES))
    heights: np.ndarray = np.full((SIDE_VERTICES, SIDE_VERTICES), OUTER_GROUND_WORLD, dtype=document.heights.dtype)
    heights[SPIKE_ROW, SPIKE_RAISED_COLUMN] = SPIKE_HEIGHT_WORLD
    codes: np.ndarray = np.full(heights.shape, slope_rule.CLEAR, dtype=document.passability.dtype)
    codes[:, CUT_COLUMN] = WATER_CODE
    codes[SPIKE_ROW, SPIKE_COLUMN] = STEEP_CODE
    document._apply_plane("heights", *whole, heights, label="Editor raise")
    document._apply_plane("passability", *whole, codes, label="Editor paint")
    feet: tuple[np.ndarray, np.ndarray] = (np.array(CUT_FEET_WORLD[0]), np.array(CUT_FEET_WORLD[1]))
    with pytest.raises(AgentToolError, match=rf"0\.0 degrees at \[{round(CUT_COLUMN * shaping.CELL)}, \d+\], passability code "
                                             rf"{WATER_CODE}"):
        tools_terrain.refuse_closed_bridge_crossing(document, feet, CUT_CORRIDOR_WIDTH_WORLD)


@pytest.mark.parametrize("outline_world,where", [(POND_RING_OUTLINE_WORLD, "keep-off ring"),
                                                  (POND_BAND_OUTLINE_WORLD, "band")])
def test_ramp_foot_in_a_pond_ring_or_band_warns(bridge_context: AgentContext, monkeypatch: pytest.MonkeyPatch,
                                                outline_world: tuple[tuple[float, float], ...], where: str) -> None:
    """their feet stood in pond keep-off rings, where the planner routes no road, so
    plan_markers found no walk between the bases and nothing said why. the foot stood in the band
    beyond the ring, which only the pond's own spur enters, and place_bridge said nothing."""
    pond: tools_water.RecordedPond = tools_water.RecordedPond(
        centre_world=outline_world[0], outline_world=outline_world, area_hectares=1.0, depth_world=10.0)
    monkeypatch.setattr(tools_water, "read_recorded_ponds", lambda _document: (pond,))
    result: ToolResult = run_tool(bridge_context, "place_bridge", ARGUMENTS)
    assert "ramp foot at [200, 600] stands" in (result.warning or "")
    assert f"from pond 0 (centre {[round(value) for value in outline_world[0]]}), inside its {where}" in (
        result.warning or "")


def test_ramp_foot_on_a_pond_rim_slides_the_crossing_along_the_channel(bridge_context: AgentContext) -> None:
    """the east ramp's foot landed on a pond rim at 31-47 degrees, and the lane ran off the
    crossing onto ground units cannot climb. The crossing now slides along the channel to where both feet land
    walkable: here 160 on, where the west foot's strip (40 on past it, 80 across) clears the hollow's rim."""
    document: MapDocument = bridge_context.document
    document.heights[POND_HOLLOW_ROWS, POND_HOLLOW_COLUMNS] = POND_HOLLOW_FLOOR_WORLD
    result: ToolResult = run_tool(bridge_context, "place_bridge", ARGUMENTS)
    assert result.data["moved_along_channel"] == POND_RIM_SLIDE_WORLD
    placed: Any = document.object(result.data["bridge_id"])
    assert placed.position[1] == pytest.approx(START_WORLD[1] + POND_RIM_SLIDE_WORLD)
    assert document.heights[DECK_CENTRE_ROW, RAMP_MIDDLE_COLUMN] == OUTER_GROUND_WORLD


def test_ramp_foot_on_a_rim_the_whole_channel_long_refuses(bridge_context: AgentContext) -> None:
    document: MapDocument = bridge_context.document
    document.heights[:, POND_HOLLOW_COLUMNS] = POND_HOLLOW_FLOOR_WORLD
    heights_before: np.ndarray = document.heights.copy()
    with pytest.raises(AgentToolError, match=r"ramp foot lands on ground steeper than the climb limit .*: "
                                             r"\d+\.\d degrees at \[\d+, \d+\], and no stretch within 400"):
        run_tool(bridge_context, "place_bridge", ARGUMENTS)
    assert not document.objects
    np.testing.assert_array_equal(document.heights, heights_before)


@pytest.mark.parametrize("model_bytes,reason", [(None, "bridge.alo"), (b"bad", "Truncated"), (b"", "bounds are absent")])
def test_unreadable_model_refuses(
    bridge_context: AgentContext, model_data: FakeModelData, model_bytes: bytes | None, reason: str,
) -> None:
    if model_bytes is None:
        del model_data.models["bridge.alo"]
    else:
        model_data.models["bridge.alo"] = model_bytes
    with pytest.raises(AgentToolError, match=f"cannot measure visual model.*{reason}"):
        run_tool(bridge_context, "place_bridge", ARGUMENTS)
    assert not bridge_context.document.objects


@pytest.mark.parametrize("span_world", [0.0, float("nan"), float("inf")])
def test_invalid_model_bounds_refuse(
    bridge_context: AgentContext, model_data: FakeModelData, span_world: float,
) -> None:
    model_data.models["bridge.alo"] = make_model_box(span_world=span_world)
    with pytest.raises(AgentToolError, match="cannot measure visual model.*bounds"):
        run_tool(bridge_context, "place_bridge", ARGUMENTS)
    assert not bridge_context.document.objects


@pytest.mark.parametrize("definition,reason", [
    (b"<Prop/>", "LAND_MODEL_NAME is absent"),
    (b"<Prop><Variant_Of_Existing_Type>MISSING</Variant_Of_Existing_Type></Prop>", "MISSING"),
    (b"<Prop><Variant_Of_Existing_Type>PROP_C</Variant_Of_Existing_Type></Prop>", "cycle"),
    (b"<Prop><Land_Model_Name>bridge</Land_Model_Name><Scale_Factor>nan</Scale_Factor></Prop>", "SCALE_FACTOR"),
    (b"<Prop><Land_Model_Name>bridge</Land_Model_Name><Scale_Factor>0</Scale_Factor></Prop>", "SCALE_FACTOR"),
])
def test_unreadable_type_definition_refuses(
    bridge_context: AgentContext, definition: bytes, reason: str,
) -> None:
    assert bridge_context.game is not None
    parser: Any = kernel.import_kernel_module("xmlsrc")
    bridge_context.game.catalogue.definitions["PROP_C"] = parser.parse_bytes(definition)
    with pytest.raises(AgentToolError, match=f"cannot measure visual model.*{reason}"):
        run_tool(bridge_context, "place_bridge", ARGUMENTS)
    assert not bridge_context.document.objects


def test_unavailable_game_refuses(bridge_context: AgentContext) -> None:
    bridge_context.game = None
    with pytest.raises(AgentToolError, match="game data is unavailable"):
        run_tool(bridge_context, "place_bridge", ARGUMENTS)


def test_unknown_type_offers_suggestions(bridge_context: AgentContext) -> None:
    with pytest.raises(AgentToolError, match="Unknown object type.*closest types"):
        run_tool(bridge_context, "place_bridge", {**ARGUMENTS, "type": "PROP_CC"})


def test_invalid_texture_rolls_back_grading(bridge_context: AgentContext) -> None:
    before: np.ndarray = bridge_context.document.heights.copy()
    with pytest.raises(AgentToolError, match="texture slot.*out of range"):
        run_tool(bridge_context, "place_bridge", {**ARGUMENTS, "texture_slot": 1000})
    np.testing.assert_array_equal(bridge_context.document.heights, before)
    assert not bridge_context.document.objects
    assert bridge_context.document.history.entries() == ((), ())


def test_one_undo_restores_heights_objects_and_texture(bridge_context: AgentContext) -> None:
    document: MapDocument = bridge_context.document
    choice: TemplateChoice = next(choice for choice in bridge_context.provider.choices() if choice.name == "PROP_C")
    existing_id: int = document.place_objects(bridge_context.provider, choice, [(280.0, 600.0)])[0]
    heights_before: np.ndarray = document.heights.copy()
    layers_before: np.ndarray = document.layers.copy()
    position_before: tuple[float, ...] = tuple(document.object(existing_id).position)
    result: ToolResult = run_tool(bridge_context, "place_bridge", {**ARGUMENTS, "texture_slot": 1})
    assert document.object(existing_id).position[2] > position_before[2]
    assert document.layers[30, 14] == 1
    assert document.history.entries()[0][-1] == "Agent: Place bridge"
    assert document.undo()
    np.testing.assert_array_equal(document.heights, heights_before)
    np.testing.assert_array_equal(document.layers, layers_before)
    assert tuple(document.object(existing_id).position) == position_before
    assert all(placed.objectid != result.data["bridge_id"] for placed in document.objects)


@pytest.mark.parametrize("invalid", [{"shoulder": -1}, {"approach_length": 0}, {"start": [1]}, {"extra": 1}])
def test_schema_rejects_invalid_arguments(bridge_context: AgentContext, invalid: dict[str, object]) -> None:
    with pytest.raises(AgentToolError):
        run_tool(bridge_context, "place_bridge", {**ARGUMENTS, **invalid})


def test_registry_and_crossing_guidance() -> None:
    assert TOOLS["place_bridge"].mutates
    assert TOOLS["place_bridge"].transaction == "agent_step"
    assert TOOLS["place_bridge"].input_schema["required"] == ["start", "end"]
    assert "Cross rivers and canyons with place_bridge" in guidance.LAND_WORKFLOW
    assert "never a bridge object" in guidance.LAND_WORKFLOW
    assert "Bridge approaches are as wide as the deck and blend into the banks" in design_notes.LAND_NOTES


def make_river_bridge_context(tmp_path: Path, model_data: FakeModelData, game: Game) -> AgentContext:
    """Flat ground with a river carved down the middle, too steep-walled to cross, and the forest-sized deck model;
    the map keeps the stored height scale, which the planner's slope plane assumes."""
    side_world: float = (RIVER_SIDE_VERTICES - 1) * shaping.CELL
    centre_distance_world: np.ndarray = np.abs(np.arange(RIVER_SIDE_VERTICES) * shaping.CELL - side_world * HALF_RATIO)
    wall_ratio: np.ndarray = np.clip((RIVER_BANK_HALF_SPAN_WORLD - centre_distance_world)
                                     / (RIVER_BANK_HALF_SPAN_WORLD - RIVER_FLOOR_HALF_WIDTH_WORLD), 0, 1)
    depth_counts: float = RIVER_DEPTH_WORLD / STORED_HEIGHT_SCALE
    heights: np.ndarray = np.tile(np.rint(-depth_counts * wall_ratio).astype(np.int16), (RIVER_SIDE_VERTICES, 1))
    inset_world: float = RIVER_PLAYABLE_INSET_WORLD
    document: MapDocument = make_editable_map(tmp_path, heights, bounds=(
        (inset_world, inset_world), (side_world - inset_world, side_world - inset_world)))
    assert document.height_scale == STORED_HEIGHT_SCALE
    model_data.models["bridge.alo"] = make_model_box(span_world=RIVER_BRIDGE_SPAN_WORLD,
                                                     width_world=RIVER_BRIDGE_WIDTH_WORLD)
    return AgentContext(document, game, retype_provider(document))


def count_capture_pairs(context: AgentContext) -> int:
    request: layout_planner.LayoutRequest = layout_planner.LayoutRequest(
        RIVER_BASES_WORLD, (), lane_count=RIVER_LANE_COUNT, choke_count=0, seed=RIVER_SEED)
    placement: layout_planner.FairMarkerPlan = layout_planner.place_fair_markers(
        tools_layout.read_terrain(context.document, request), request, capture_pair_count=RIVER_CAPTURE_PAIRS,
        reinforcement_pair_count=0, rng=np.random.default_rng(RIVER_SEED))
    return sum(marker.kind == "capture" for marker in placement.markers) // 2


def test_planner_crosses_the_river_at_a_placed_bridge(
    tmp_path: Path, bridge_context: AgentContext, model_data: FakeModelData,
) -> None:
    """plan_markers found 0 of 4 capture pairs after place_bridge, because the channel under the deck
    stayed uncrossable ground, until the agent carved a ford beneath. The causeway is the crossing now."""
    assert bridge_context.game is not None
    context: AgentContext = make_river_bridge_context(tmp_path, model_data, bridge_context.game)
    assert count_capture_pairs(context) == 0
    side_world: float = (RIVER_SIDE_VERTICES - 1) * shaping.CELL
    bridge_y_world: float = side_world * RIVER_BRIDGE_ROW_RATIO
    run_tool(context, "place_bridge", {"type": "PROP_C", "start": [side_world * HALF_RATIO - RIVER_BANK_HALF_SPAN_WORLD,
                                                                    bridge_y_world],
                                       "end": [side_world * HALF_RATIO + RIVER_BANK_HALF_SPAN_WORLD, bridge_y_world]})
    assert count_capture_pairs(context) == RIVER_CAPTURE_PAIRS


# vehicles crossed it onto a strip that ended in a 24-unit step at x 3320, so no lane ever used it.
# Here the river map's floor is Water, and a Steep line down the east bank, between the deck and the east base, seals
# the far bank.
SEAL_X_WORLD = 4000.0


@pytest.mark.parametrize("has_seal", (False, True))
def test_place_bridge_warns_when_far_bank_is_cut_off(
    tmp_path: Path, bridge_context: AgentContext, model_data: FakeModelData, monkeypatch: pytest.MonkeyPatch,
    has_seal: bool,
) -> None:
    assert bridge_context.game is not None
    context: AgentContext = make_river_bridge_context(tmp_path, model_data, bridge_context.game)
    document: MapDocument = context.document
    side_world: float = (RIVER_SIDE_VERTICES - 1) * shaping.CELL
    is_floor: np.ndarray = (np.abs(np.arange(RIVER_SIDE_VERTICES) * shaping.CELL - side_world * HALF_RATIO)
                            <= RIVER_FLOOR_HALF_WIDTH_WORLD)
    document.passability[:, is_floor] = WATER_CODE
    if has_seal:
        document.passability[:, round(SEAL_X_WORLD / shaping.CELL)] = STEEP_CODE
    monkeypatch.setattr(tools_canyon, "read_team_bases", lambda _context: np.asarray(RIVER_BASES_WORLD))
    bridge_y_world: float = side_world * RIVER_BRIDGE_ROW_RATIO
    result: ToolResult = run_tool(context, "place_bridge", {
        "type": "PROP_C", "start": [side_world * HALF_RATIO - RIVER_BANK_HALF_SPAN_WORLD, bridge_y_world],
        "end": [side_world * HALF_RATIO + RIVER_BANK_HALF_SPAN_WORLD, bridge_y_world]})
    cut_off: list[str] = [warning for warning in result.data["warnings"] if "reaches no team base" in warning]
    if not has_seal:
        assert not cut_off
        return
    assert len(cut_off) == 1
    assert f"sealed at [{round(SEAL_X_WORLD)}, " in cut_off[0]
    assert f"passability code {STEEP_CODE}" in cut_off[0]


def add_tree_type(context: AgentContext, names: tuple[str, ...] = (TREE_TYPE,)) -> None:
    crc: Any = kernel.import_kernel_module("crc").eaw_crc32
    module: Any = kernel.import_kernel_module("ted_templates")
    templates: dict[str, Any] = dict(context.provider.index.templates)
    for name in names:
        templates[name] = module.Template(name, "land", module.normalize_record(
            selected_record(1, crc(name), (0, 0, 0), (0, 0, 0), 0)), False)
    context.provider.index = module.TemplateIndex(module.E2_PROVEN_EDITOR_BUILD, templates)


def test_moving_a_bridge_is_refused(bridge_context: AgentContext) -> None:
    """edit_objects move set both Dathomir bridges' pivots on the ground, lifting each deck 36 world units
    over its causeway, and troopers walked under the north deck."""
    document: MapDocument = bridge_context.document
    bridge_id: int = run_tool(bridge_context, "place_bridge", ARGUMENTS).data["bridge_id"]
    position_before: tuple[float, ...] = document.object(bridge_id).position
    with pytest.raises(AgentToolError, match="rolled back.*units walk beneath the deck"):
        run_tool(bridge_context, "edit_objects", {"changes": [{"id": bridge_id, "move": [600.0, 600.0]}]})
    assert document.object(bridge_id).position == position_before


def test_raising_ground_over_part_of_a_deck_is_refused(bridge_context: AgentContext) -> None:
    document: MapDocument = bridge_context.document
    run_tool(bridge_context, "place_bridge", ARGUMENTS)
    heights_before: np.ndarray = document.heights.copy()
    with pytest.raises(AgentToolError, match=r"rises up to \d+ world units over the deck"):
        run_tool(bridge_context, "offset_heights", {"polygon": DECK_EAST_END_POLYGON_WORLD, "delta": RAISE_WORLD,
                                                    "falloff": OFFSET_FALLOFF_WORLD})
    np.testing.assert_array_equal(document.heights, heights_before)


def test_painting_steep_on_a_deck_is_refused(bridge_context: AgentContext) -> None:
    document: MapDocument = bridge_context.document
    run_tool(bridge_context, "place_bridge", ARGUMENTS)
    with pytest.raises(AgentToolError, match="not Clear, so ground units cannot cross it"):
        run_tool(bridge_context, "paint_passability", {"code": STEEP_CODE, "polygon": DECK_EAST_END_POLYGON_WORLD})
    np.testing.assert_array_equal(document.passability[DECK_FOOTPRINT_ROWS, DECK_FOOTPRINT_COLUMNS], slope_rule.CLEAR)


def test_reshaping_under_a_deck_is_refused_and_undone(bridge_context: AgentContext) -> None:
    """shape_landform owns its undo step,
    so the guard undoes the committed edit before refusing."""
    document: MapDocument = bridge_context.document
    run_tool(bridge_context, "place_bridge", ARGUMENTS)
    heights_before: np.ndarray = document.heights.copy()
    labels_before: tuple[str, ...] = document.history.labels
    with pytest.raises(AgentToolError, match="rolled back"):
        run_tool(bridge_context, "shape_landform", {
            "kind": "hills", "polygon": HILLS_POLYGON_WORLD, "amplitude": HILLS_AMPLITUDE_WORLD,
            "feature_scale": HILLS_FEATURE_SCALE_WORLD, "edge_roughness": 0, "seed": 1})
    np.testing.assert_array_equal(document.heights, heights_before)
    assert document.history.labels == labels_before


def test_placing_a_tree_on_a_deck_is_refused(bridge_context: AgentContext) -> None:
    add_tree_type(bridge_context)
    run_tool(bridge_context, "place_bridge", ARGUMENTS)
    with pytest.raises(AgentToolError, match=rf"{TREE_TYPE} \d+ stands on bridge"):
        run_tool(bridge_context, "place_objects", {"type": TREE_TYPE, "positions": [ON_DECK_WORLD]})
    assert run_tool(bridge_context, "place_objects", {"type": TREE_TYPE, "positions": [OFF_DECK_WORLD]}).data["ids"]


def test_place_bridge_clears_dressing_off_its_deck(bridge_context: AgentContext) -> None:
    add_tree_type(bridge_context)
    tree_ids: list[int] = run_tool(bridge_context, "place_objects", {
        "type": TREE_TYPE, "positions": [ON_DECK_WORLD, OFF_DECK_WORLD]}).data["ids"]
    result: ToolResult = run_tool(bridge_context, "place_bridge", ARGUMENTS)
    assert result.data["cleared_dressing_ids"] == tree_ids[:1]
    assert {placed.objectid for placed in bridge_context.document.objects} == {tree_ids[1], result.data["bridge_id"]}


def test_scatter_keeps_trees_off_decks(bridge_context: AgentContext) -> None:
    """forest_stand and forest_floor scatters stood trees through one deck and grass over another."""
    add_tree_type(bridge_context)
    run_tool(bridge_context, "place_bridge", ARGUMENTS)
    deck: bridge_decks.BridgeDeck = bridge_decks.find_recorded_decks(bridge_context.document)[0]
    result: ToolResult = run_tool(bridge_context, "scatter_objects", {
        "types_with_weights": [{"type": TREE_TYPE, "weight": 1}], "polygon": SCATTER_POLYGON_WORLD,
        "density_per_hectare": SCATTER_DENSITY_PER_HECTARE, "min_spacing": SCATTER_MIN_SPACING_WORLD, "seed": 1})
    assert result.data["deck_clipped_count"] > 0
    assert result.data["ids"]
    assert all(bridge_decks.measure_deck_distance_world(deck, bridge_context.document.object(object_id).position[:2]) > 0
               for object_id in result.data["ids"])


def test_check_and_save_flag_a_deck_broken_outside_the_tools(bridge_context: AgentContext) -> None:
    """A deck broken by an editor edit, which no agent guard sees, is a blocker that refuses saving."""
    document: MapDocument = bridge_context.document
    run_tool(bridge_context, "place_bridge", ARGUMENTS)
    lowered: np.ndarray = np.full((DECK_FOOTPRINT_ROWS.stop - DECK_FOOTPRINT_ROWS.start,
                                   DECK_FOOTPRINT_COLUMNS.stop - DECK_FOOTPRINT_COLUMNS.start),
                                  CHANNEL_HEIGHT_WORLD, dtype=document.heights.dtype)
    document._apply_plane("heights", DECK_FOOTPRINT_ROWS, DECK_FOOTPRINT_COLUMNS, lowered, label="Editor lower")
    rules: list[str] = [blocker.rule for blocker in blockers.find_blockers(bridge_context, include_unrecorded_bridges=True)]
    assert rules == [blockers.RULE_DECK_GROUND]
    with pytest.raises(AgentToolError, match="Not saved: 1 defects would stop play"):
        blockers.refuse_saving_over_blockers(bridge_context)


def test_place_bridge_clears_a_tree_whose_crown_reaches_over_its_deck(bridge_context: AgentContext) -> None:
    """trees beside the north deck stood outside it, so a pivot test kept them, and their crowns covered
    its south half."""
    add_tree_type(bridge_context, (CANOPY_TREE_TYPE,))
    tree_id: int = run_tool(bridge_context, "place_objects", {
        "type": CANOPY_TREE_TYPE, "positions": [BESIDE_DECK_WORLD]}).data["ids"][0]
    result: ToolResult = run_tool(bridge_context, "place_bridge", ARGUMENTS)
    assert result.data["cleared_dressing_ids"] == [tree_id]
    assert blockers.find_blockers(bridge_context, include_unrecorded_bridges=True) == []


def test_place_bridge_refuses_cover_whose_model_reaches_over_its_deck(bridge_context: AgentContext) -> None:
    """sandbag cover stood over the south deck; it is gameplay cover, so the agent moves it, not the tool."""
    add_tree_type(bridge_context, (SANDBAG_TYPE,))
    document: MapDocument = bridge_context.document
    run_tool(bridge_context, "place_objects", {"type": SANDBAG_TYPE, "positions": [BESIDE_DECK_WORLD]})
    objects_before: int = len(document.objects)
    heights_before: np.ndarray = document.heights.copy()
    with pytest.raises(AgentToolError, match=rf"{SANDBAG_TYPE} \d+ at \(600, 690\) rises \d+ world units over it"):
        run_tool(bridge_context, "place_bridge", ARGUMENTS)
    assert len(document.objects) == objects_before
    np.testing.assert_array_equal(document.heights, heights_before)


@pytest.mark.parametrize("type_name,rule", [(CANOPY_TREE_TYPE, blockers.RULE_DRESSING_ON_DECK),
                                            (SANDBAG_TYPE, blockers.RULE_OBJECT_ON_DECK)])
def test_placing_a_model_that_reaches_over_a_deck_is_refused(bridge_context: AgentContext, type_name: str,
                                                              rule: str) -> None:
    add_tree_type(bridge_context, (type_name,))
    bridge_id: int = run_tool(bridge_context, "place_bridge", ARGUMENTS).data["bridge_id"]
    with pytest.raises(AgentToolError, match=rf"{type_name} \d+ at .* reaches \d+ world units over bridge {bridge_id}"):
        run_tool(bridge_context, "place_objects", {"type": type_name, "positions": [BESIDE_DECK_WORLD]})
    document: MapDocument = bridge_context.document
    choice: TemplateChoice = next(choice for choice in bridge_context.provider.choices() if choice.name == type_name)
    document.place_objects(bridge_context.provider, choice, [tuple(BESIDE_DECK_WORLD)])
    assert [blocker.rule for blocker in blockers.find_blockers(bridge_context, include_unrecorded_bridges=True)] == [rule]


def test_ground_rising_through_a_deck_off_its_centre_line_is_a_blocker(bridge_context: AgentContext) -> None:
    """a wedge of ground poked through the deck beside its centre line, which was all the ground
    check sampled."""
    document: MapDocument = bridge_context.document
    run_tool(bridge_context, "place_bridge", ARGUMENTS)
    rows: slice = slice(DECK_NORTH_EDGE_ROW, DECK_NORTH_EDGE_ROW + 1)
    raised: np.ndarray = np.full((1, WEDGE_COLUMNS.stop - WEDGE_COLUMNS.start), WEDGE_HEIGHT_WORLD,
                                 dtype=document.heights.dtype)
    document._apply_plane("heights", rows, WEDGE_COLUMNS, raised, label="Editor raise")
    found: list[blockers.Blocker] = blockers.find_blockers(bridge_context, include_unrecorded_bridges=True)
    assert [blocker.rule for blocker in found] == [blockers.RULE_DECK_GROUND]
    assert "rises up to" in found[0].message


@pytest.mark.parametrize("water_source", ["passability", "table"])
def test_scatter_keeps_trees_out_of_water(bridge_context: AgentContext, water_source: str,
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    """forest_stand stood 103 trees in the river; shipped maps stand none there but Dagobah's swamp trees."""
    add_tree_type(bridge_context)
    document: MapDocument = bridge_context.document
    channel_columns: slice = CHANNEL_COLUMNS
    if water_source == "passability":
        water: np.ndarray = np.full((document.passability.shape[0], channel_columns.stop - channel_columns.start),
                                    WATER_CODE, dtype=document.passability.dtype)
        document._apply_plane("passability", slice(0, document.passability.shape[0]), channel_columns, water,
                              label="Editor water")
    else:
        # The synthetic map stores no water fields; this stands in for a rendered water table.
        monkeypatch.setattr(reference, "read_water_level_world", lambda _document: WATER_TABLE_WORLD)
    result: ToolResult = run_tool(bridge_context, "scatter_objects", {
        "types_with_weights": [{"type": TREE_TYPE, "weight": 1}], "polygon": WATER_SCATTER_POLYGON_WORLD,
        "density_per_hectare": SCATTER_DENSITY_PER_HECTARE, "min_spacing": SCATTER_MIN_SPACING_WORLD, "seed": 1})
    assert result.data["water_clipped_count"] > 0
    x_world: list[float] = [document.object(object_id).position[0] for object_id in result.data["ids"]]
    assert x_world and not any(CHANNEL_X_RANGE_WORLD[0] < x < CHANNEL_X_RANGE_WORLD[1] for x in x_world)


def delete_bridge(context: AgentContext, bridge_id: int) -> ToolResult:
    return run_tool(context, "edit_objects", {"changes": [{"id": bridge_id, "delete": True}]})


def test_delete_bridge_restores_approach_ramps(bridge_context: AgentContext) -> None:
    """a deleted bridge left its two 650-unit ramps standing, a terrace whose edges sealed a base's arc;
    deleting the bridge now puts back every vertex place_bridge graded, ramps and pads with the causeway."""
    document: MapDocument = bridge_context.document
    heights_before: np.ndarray = document.heights.copy()
    passability_before: np.ndarray = document.passability.copy()
    bridge_id: int = run_tool(bridge_context, "place_bridge", ARGUMENTS).data["bridge_id"]
    ramp_vertex: tuple[int, int] = (DECK_CENTRE_ROW, RAMP_MIDDLE_COLUMN)
    assert document.heights[ramp_vertex] != heights_before[ramp_vertex]
    delete_bridge(bridge_context, bridge_id)
    np.testing.assert_array_equal(document.heights, heights_before)
    np.testing.assert_array_equal(document.passability, passability_before)


def test_delete_bridge_restores_ramp_paint(bridge_context: AgentContext) -> None:
    document: MapDocument = bridge_context.document
    layers_before: np.ndarray = document.layers.copy()
    bridge_id: int = run_tool(bridge_context, "place_bridge",
                              {**ARGUMENTS, "texture_slot": RAMP_PAINT_SLOT}).data["bridge_id"]
    assert document.layers[DECK_CENTRE_ROW, RAMP_MIDDLE_COLUMN] == RAMP_PAINT_SLOT
    delete_bridge(bridge_context, bridge_id)
    np.testing.assert_array_equal(document.layers, layers_before)


def test_delete_bridge_keeps_later_edits_on_ramps(bridge_context: AgentContext) -> None:
    """A ramp vertex an edit changed after the bridge keeps that edit, plane by plane; the rest of the ramp goes."""
    document: MapDocument = bridge_context.document
    heights_before: np.ndarray = document.heights.copy()
    bridge_id: int = run_tool(bridge_context, "place_bridge",
                              {**ARGUMENTS, "texture_slot": RAMP_PAINT_SLOT}).data["bridge_id"]
    edited: tuple[int, int] = (DECK_CENTRE_ROW, RAMP_MIDDLE_COLUMN)
    vertex: tuple[slice, slice] = (slice(edited[0], edited[0] + 1), slice(edited[1], edited[1] + 1))
    later_height: np.ndarray = np.full((1, 1), BANK_HEIGHT_WORLD, dtype=document.heights.dtype)
    later_slot: np.ndarray = np.full((1, 1), LATER_PAINT_SLOT, dtype=document.layers.dtype)
    document._apply_plane("heights", *vertex, later_height, label="Editor raise")
    document._apply_plane("layers", *vertex, later_slot, label="Editor paint")
    delete_bridge(bridge_context, bridge_id)
    assert document.heights[edited] == BANK_HEIGHT_WORLD
    assert document.layers[edited] == LATER_PAINT_SLOT
    untouched: np.ndarray = np.ones(document.heights.shape, dtype=bool)
    untouched[edited] = False
    np.testing.assert_array_equal(document.heights[untouched], heights_before[untouched])


def test_bed_only_record_still_restores(bridge_context: AgentContext) -> None:
    """A record written before graded ground was kept holds the causeway bed alone: deleting its bridge puts back that
    bed and leaves the ramps, as it did then."""
    document: MapDocument = bridge_context.document
    heights_before: np.ndarray = document.heights.copy()
    bridge_id: int = run_tool(bridge_context, "place_bridge", ARGUMENTS).data["bridge_id"]
    ramp_height: int = int(document.heights[DECK_CENTRE_ROW, RAMP_MIDDLE_COLUMN])
    extra: dict[str, str] = dict(document.sidecar.extra)
    records: dict[str, dict[str, Any]] = json.loads(extra[bridge_decks.BRIDGE_DECKS_KEY])
    del records[str(bridge_id)][bridge_decks.GRADED_GROUND_KEY]
    extra[bridge_decks.BRIDGE_DECKS_KEY] = json.dumps(records)
    document.set_sidecar(replace(document.sidecar, extra=tuple(sorted(extra.items()))), label="Old record")
    result: ToolResult = delete_bridge(bridge_context, bridge_id)
    assert result.data["restored_bridge_bed_ids"] == [bridge_id]
    channel: tuple[slice, slice] = (slice(0, SIDE_VERTICES), CHANNEL_COLUMNS)
    np.testing.assert_array_equal(document.heights[channel], heights_before[channel])
    assert document.heights[DECK_CENTRE_ROW, RAMP_MIDDLE_COLUMN] == ramp_height
