"""Route purpose census (layered map method, Tasks R1 and R2): what each trail end and junction serves, the places the
trails reach, the route tiers and the corridor graph. A synthetic T-shaped web and the profile round trip run without
a game; the shipped Endor, Yavin, Tatooine and Mandalore measurements (a review, against
the design notes recorded test results) and the family pool need TEDEDIT_GAME_ROOT."""
from __future__ import annotations

import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from tededit import headless, kernel, route_profile, shaping
from tededit.agent import AgentContext, census, layer_profiles, reference, regularity
from tededit.agent.layer_profiles import LayerProfiles
from tededit.document import MapDocument
from tededit.route_profile import PurposeProfile
from test_agent_terrain_w7 import configured_game_root

try:
    kernel.locate_kernel()
except kernel.KernelNotFound as error:
    pytest.skip(str(error), allow_module_level=True)

ENDOR_MAP = "DATA/ART/MAPS/_MP_LAND_ENDOR.TED"
YAVIN_MAP = "DATA/ART/MAPS/_MP_LAND_YAVIN.TED"
TATOOINE_MAP = "DATA/ART/MAPS/_MP_LAND_TATOOINE.TED"
MANDALORE_MAP = "DATA/ART/MAPS/_MP_LAND_MANDALORE.TED"
DESCRIBED_SHIPPED_MAPS: tuple[str, ...] = (ENDOR_MAP, YAVIN_MAP, TATOOINE_MAP, MANDALORE_MAP)
# The spec's measured values are matched within this share (plan Task R1).
SPEC_TOLERANCE_RATIO = 0.10
# a review's measurements of shipped Endor and Yavin.
ENDOR_DEAD_ENDS = 31
ENDOR_JUNCTIONS = 40
ENDOR_JUNCTION_OPEN_SHARE = 0.80
ENDOR_TRAIL_LOW_SHARE_GAP = 0.10
ENDOR_TRAIL_HEAP_NEAR_SHARE = 0.10
ENDOR_PLAYABLE_HEAP_NEAR_SHARE = 0.51
ENDOR_PAD_REACH_SHARE = 0.80
ENDOR_CLEARING_REACH_SHARE = 32 / 33
ENDOR_CHOKE_WIDTH_P50_WORLD = 221.0
ENDOR_TIER_WIDTH_WORLD = 89.0
ENDOR_TIER_CORE_SHARES: dict[str, float] = {"main": 0.75, "secondary": 0.61, "pad": 0.70, "minor": 0.58}
YAVIN_DEAD_ENDS = 60
YAVIN_JUNCTIONS = 59
YAVIN_TIER_WIDTHS_WORLD: dict[str, float] = {"main": 89.0, "secondary": 89.0, "pad": 57.0, "minor": 40.0}
YAVIN_TIER_CORE_SHARES: dict[str, float] = {"main": 0.50, "secondary": 0.54, "pad": 0.33, "minor": 0.29}
# The purpose gate's corridor agreement floor.
MIN_CORRIDOR_AGREEMENT = 0.9
# a review's corridor graphs of the maps without painted trails.
TATOOINE_CHOKE_WIDTH_P50_WORLD = 240.0
TATOOINE_CHOKES = 24
TATOOINE_CORRIDOR_KM = 20.5
MANDALORE_CHOKE_WIDTH_P50_WORLD = 237.0
MANDALORE_CHOKES = 48
MANDALORE_CORRIDOR_KM = 51.2
MANDALORE_CORRIDOR_DEAD_ENDS = 16
MANDALORE_RIM_EXITS = 5
# Synthetic T web: a trail along row TRAIL_ROW between two bases, a spur down column SPUR_COL to a capture.
GRID_CELLS = 64
TRAIL_ROW = 20
TRAIL_COLS: tuple[int, int] = (6, 58)
SPUR_COL = 32
SPUR_END_ROW = 50
TRAIL_HALF_WIDTH_CELLS = 2
SYNTHETIC_REACH_WORLD = 100.0
# Synthetic cross: two straight paths through a base; its approach ring fits inside the grid.
CROSS_GRID_CELLS = 80
CROSS_CENTRE_CELL = 40
CROSS_BEARINGS_DEGREES: list[float] = [0.0, 90.0, 180.0, 270.0]
CROSS_BEARING_TOLERANCE_DEGREES = 2.0


def is_near(value: float, expected: float) -> bool:
    return abs(value - expected) <= SPEC_TOLERANCE_RATIO * abs(expected)


@pytest.fixture(scope="module")
def game() -> headless.Game:
    return headless.load_game(configured_game_root())


@pytest.fixture(scope="module")
def described_shipped_rows(game: headless.Game) -> list[census.CensusRow]:
    """Census rows of only the shipped maps these tests read. conftest gives every test an empty cache folder, so the
    full stock census would rebuild inside one test and trip the hang guard."""
    stock: headless.Game = reference.stock_context(game)
    return [census.describe_map(stock, path) for path in DESCRIBED_SHIPPED_MAPS]


def read_purpose(rows: list[census.CensusRow], map_path: str) -> PurposeProfile:
    row: census.CensusRow = next(item for item in rows if item["map"] == map_path)
    # Read back through JSON, as the census cache stores it.
    layers: LayerProfiles | None = layer_profiles.read_row_layers(json.loads(json.dumps(row)))
    assert layers is not None and layers.route_purpose is not None, map_path
    return layers.route_purpose


def make_t_web() -> tuple[np.ndarray, route_profile.DestinationMap, route_profile.CorridorSkeleton]:
    """A painted T: bases at both ends of the bar, a capture at the foot of the stem."""
    painted: np.ndarray = np.zeros((GRID_CELLS, GRID_CELLS), dtype=bool)
    painted[TRAIL_ROW - TRAIL_HALF_WIDTH_CELLS:TRAIL_ROW + TRAIL_HALF_WIDTH_CELLS + 1, TRAIL_COLS[0]:TRAIL_COLS[1]] = True
    painted[TRAIL_ROW:SPUR_END_ROW, SPUR_COL - TRAIL_HALF_WIDTH_CELLS:SPUR_COL + TRAIL_HALF_WIDTH_CELLS + 1] = True
    playable: np.ndarray = np.ones(painted.shape, dtype=bool)
    ends: dict[str, list[tuple[int, int]]] = {
        route_profile.PLACE_BASE: [(TRAIL_ROW, TRAIL_COLS[0]), (TRAIL_ROW, TRAIL_COLS[1] - 1)],
        route_profile.PLACE_CAPTURE: [(SPUR_END_ROW - 1, SPUR_COL)]}
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(painted.shape)
    serves: dict[str, np.ndarray] = {kind: np.zeros(painted.shape, dtype=bool) for kind in route_profile.PLACE_KINDS}
    destinations: list[route_profile.Destination] = []
    for kind, cells in ends.items():
        for row, col in cells:
            serves[kind] |= np.hypot(rows - row, cols - col) * shaping.CELL <= SYNTHETIC_REACH_WORLD
            destinations.append(route_profile.Destination(kind, (col * shaping.CELL, row * shaping.CELL),
                                                          np.array([[row, col]]), SYNTHETIC_REACH_WORLD))
    destination_map = route_profile.DestinationMap(tuple(destinations), serves, playable,
                                                   np.full(painted.shape, np.inf), np.zeros(painted.shape))
    no_cells: tuple[tuple[int, int], ...] = ()
    corridor = route_profile.CorridorSkeleton(painted, regularity.thin_road_mask(painted),
                                              np.zeros(painted.shape), no_cells, no_cells, no_cells)
    return painted, destination_map, corridor


def test_t_web_labels_every_end_and_ranks_tiers() -> None:
    painted: np.ndarray
    painted, destination_map, corridor = make_t_web()
    # The caller gives the network verdict (reference.find_trail_network); this small T stands for a network.
    profile: PurposeProfile = route_profile.measure_purpose_profile(
        painted, painted, regularity.thin_road_mask(painted), np.zeros(painted.shape, dtype=np.int32), {},
        destination_map, corridor, has_network=True)
    assert profile.has_trail_network
    assert profile.dead_end_count == 3 and profile.junction_count == 1
    assert profile.unlabelled_dead_end_count == 0
    assert profile.dead_end_label_shares == pytest.approx({route_profile.PLACE_BASE: 2 / 3,
                                                           route_profile.PLACE_CAPTURE: 1 / 3})
    assert profile.reach_shares == {route_profile.PLACE_BASE: 1.0, route_profile.PLACE_CAPTURE: 1.0}
    # The bar joins the bases (main) and the stem the capture (secondary); nothing is left over.
    assert set(profile.tier_width_p50_world) == {route_profile.TIER_MAIN, route_profile.TIER_SECONDARY}
    assert profile.corridor_agreement == 1.0
    # Each base sees the bar and the stem cross its approach ring.
    assert profile.trail_base_exit_mean == 2.0


def test_exit_bearings_find_each_path_across_the_ring() -> None:
    paths: np.ndarray = np.zeros((CROSS_GRID_CELLS, CROSS_GRID_CELLS), dtype=bool)
    paths[CROSS_CENTRE_CELL, :] = True
    paths[:, CROSS_CENTRE_CELL] = True
    centre_world: tuple[float, float] = (CROSS_CENTRE_CELL * shaping.CELL, CROSS_CENTRE_CELL * shaping.CELL)
    bearings: list[float] = route_profile.measure_exit_bearings_degrees(paths, centre_world)
    assert bearings == pytest.approx(CROSS_BEARINGS_DEGREES, abs=CROSS_BEARING_TOLERANCE_DEGREES)
    assert route_profile.measure_exit_bearings_degrees(np.zeros_like(paths), centre_world) == []


def test_t_web_without_network_measures_only_places() -> None:
    painted: np.ndarray
    painted, destination_map, corridor = make_t_web()
    nothing: np.ndarray = np.zeros_like(painted)
    profile: PurposeProfile = route_profile.measure_purpose_profile(
        nothing, nothing, nothing, np.zeros(painted.shape, dtype=np.int32), {}, destination_map, corridor,
        has_network=False)
    assert not profile.has_trail_network
    assert profile.dead_end_count is None and profile.junction_open_share is None
    assert profile.reach_shares == {} and profile.tier_width_p50_world == {}
    assert profile.destination_counts[route_profile.PLACE_BASE] == 2
    assert profile.corridor_km > 0


def test_purpose_round_trips_and_flattens_tables() -> None:
    painted: np.ndarray
    painted, destination_map, corridor = make_t_web()
    purpose: PurposeProfile = route_profile.measure_purpose_profile(
        painted, painted, regularity.thin_road_mask(painted), np.zeros(painted.shape, dtype=np.int32), {},
        destination_map, corridor, has_network=True)
    layers: LayerProfiles = LayerProfiles(layer_profiles.RELIEF_CLASS_HEAP, route_purpose=purpose)
    stored: dict[str, object] = json.loads(json.dumps({"layers": asdict(layers)}))
    assert layer_profiles.read_row_layers(stored) == layers
    metrics: dict[str, float] = layer_profiles.list_layer_metrics(layers)
    assert metrics["purpose_reach_shares_capture"] == 1.0
    assert metrics["purpose_dead_end_count"] == 3
    assert "purpose_has_trail_network" not in metrics
    unmeasured: dict[str, float] = layer_profiles.list_layer_metrics(
        replace(layers, route_purpose=replace(purpose, junction_open_share=None)))
    assert "purpose_junction_open_share" not in unmeasured


def test_flat_map_row_carries_its_purpose() -> None:
    document: MapDocument = MapDocument.new("land", patches="8x8")
    row: census.CensusRow = census.describe_document(document, headless.provider_for(document, None))
    layers: LayerProfiles | None = layer_profiles.read_row_layers(json.loads(json.dumps(row)))
    assert layers is not None and layers.route_purpose is not None
    assert not layers.route_purpose.has_trail_network


def test_endor_purpose_matches_measurements(described_shipped_rows: list[census.CensusRow]) -> None:
    purpose: PurposeProfile = read_purpose(described_shipped_rows, ENDOR_MAP)
    assert purpose.has_trail_network
    assert purpose.unlabelled_dead_end_count == 0
    assert is_near(purpose.dead_end_count, ENDOR_DEAD_ENDS) and is_near(purpose.junction_count, ENDOR_JUNCTIONS)
    assert is_near(purpose.junction_open_share, ENDOR_JUNCTION_OPEN_SHARE)
    for kind in (route_profile.PLACE_BASE, route_profile.PLACE_CAPTURE, route_profile.PLACE_REINFORCEMENT,
                 route_profile.PLACE_STRUCTURE):
        assert purpose.reach_shares[kind] == 1.0, kind
    assert is_near(purpose.reach_shares[route_profile.PLACE_PAD], ENDOR_PAD_REACH_SHARE)
    assert is_near(purpose.reach_shares[route_profile.PLACE_CLEARING], ENDOR_CLEARING_REACH_SHARE)
    assert is_near(purpose.trail_low_share_gap, ENDOR_TRAIL_LOW_SHARE_GAP)
    assert is_near(purpose.trail_heap_near_share, ENDOR_TRAIL_HEAP_NEAR_SHARE)
    assert is_near(purpose.playable_heap_near_share, ENDOR_PLAYABLE_HEAP_NEAR_SHARE)
    assert purpose.corridor_agreement >= MIN_CORRIDOR_AGREEMENT
    assert is_near(purpose.choke_width_p50_world, ENDOR_CHOKE_WIDTH_P50_WORLD)
    for tier in route_profile.ROUTE_TIERS:
        assert is_near(purpose.tier_width_p50_world[tier], ENDOR_TIER_WIDTH_WORLD), tier
        assert is_near(purpose.tier_core_share[tier], ENDOR_TIER_CORE_SHARES[tier]), tier


def test_yavin_purpose_matches_measurements(described_shipped_rows: list[census.CensusRow]) -> None:
    purpose: PurposeProfile = read_purpose(described_shipped_rows, YAVIN_MAP)
    assert purpose.has_trail_network
    assert purpose.unlabelled_dead_end_count == 0
    assert is_near(purpose.dead_end_count, YAVIN_DEAD_ENDS) and is_near(purpose.junction_count, YAVIN_JUNCTIONS)
    for kind in (route_profile.PLACE_BASE, route_profile.PLACE_CAPTURE, route_profile.PLACE_CLEARING):
        assert purpose.reach_shares[kind] == 1.0, kind
    assert purpose.corridor_agreement >= MIN_CORRIDOR_AGREEMENT
    for tier in route_profile.ROUTE_TIERS:
        assert is_near(purpose.tier_width_p50_world[tier], YAVIN_TIER_WIDTHS_WORLD[tier]), tier
        assert is_near(purpose.tier_core_share[tier], YAVIN_TIER_CORE_SHARES[tier]), tier


@pytest.mark.parametrize(("map_path", "choke_width_world", "chokes", "corridor_km"), (
    (TATOOINE_MAP, TATOOINE_CHOKE_WIDTH_P50_WORLD, TATOOINE_CHOKES, TATOOINE_CORRIDOR_KM),
    (MANDALORE_MAP, MANDALORE_CHOKE_WIDTH_P50_WORLD, MANDALORE_CHOKES, MANDALORE_CORRIDOR_KM)))
def test_corridor_graph_of_maps_without_trails(described_shipped_rows: list[census.CensusRow], map_path: str,
                                               choke_width_world: float, chokes: int, corridor_km: float) -> None:
    purpose: PurposeProfile = read_purpose(described_shipped_rows, map_path)
    assert is_near(purpose.choke_width_p50_world, choke_width_world)
    assert is_near(purpose.choke_count, chokes)
    assert is_near(purpose.corridor_km, corridor_km)


def test_mandalore_canyons_end_at_the_rim(described_shipped_rows: list[census.CensusRow]) -> None:
    purpose: PurposeProfile = read_purpose(described_shipped_rows, MANDALORE_MAP)
    assert purpose.corridor_dead_end_count == MANDALORE_CORRIDOR_DEAD_ENDS
    assert purpose.corridor_rim_exit_count == MANDALORE_RIM_EXITS


def test_no_web_reference_measures_places_and_corridors_only(described_shipped_rows: list[census.CensusRow]) -> None:
    purpose: PurposeProfile = read_purpose(described_shipped_rows, TATOOINE_MAP)
    assert not purpose.has_trail_network
    assert purpose.dead_end_count is None and purpose.junction_open_share is None
    assert purpose.trail_low_share_gap is None and purpose.corridor_agreement is None
    assert purpose.reach_shares == {} and purpose.dead_end_label_shares == {}
    assert purpose.destination_counts[route_profile.PLACE_BASE] == 2
    assert purpose.destination_counts[route_profile.PLACE_CLEARING] > 0
    assert purpose.corridor_km > 0


def test_find_destinations_lists_labelled_places(game: headless.Game) -> None:
    stock: headless.Game = reference.stock_context(game)
    document: MapDocument = MapDocument.from_bytes(stock.data.read(ENDOR_MAP), persist_cache=False)
    destinations: tuple[route_profile.Destination, ...] = reference.find_destinations(
        document, headless.provider_for(document, stock))
    kinds: list[str] = [destination.kind for destination in destinations]
    assert kinds == sorted(kinds, key=route_profile.PLACE_KINDS.index)
    assert kinds.count(route_profile.PLACE_BASE) == 2
    assert {route_profile.PLACE_POND, route_profile.PLACE_CLEARING, route_profile.PLACE_RIM_EXIT} <= set(kinds)


def test_family_pool_carries_purpose(described_shipped_rows: list[census.CensusRow],
                                     monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(layer_profiles, "read_shipped_land_rows", lambda _game: described_shipped_rows)
    document: MapDocument = MapDocument.new("land", patches="8x8")
    # Naboo has no shipped map among the described ones, so its temperate family (Endor and Yavin) is pooled.
    document.set_field("map.planet_name", None, "Naboo")
    targets: layer_profiles.LayerTargets
    source: str
    targets, source = layer_profiles.read_layer_targets(AgentContext(document, None, None))
    assert source.startswith(f"{layer_profiles.SOURCE_FAMILY} temperate")
    assert targets.pool is not None
    endor: PurposeProfile = read_purpose(described_shipped_rows, ENDOR_MAP)
    yavin: PurposeProfile = read_purpose(described_shipped_rows, YAVIN_MAP)
    pooled: layer_profiles.FieldTarget = targets.pool.fields["purpose_junction_open_share"]
    assert pooled.median == pytest.approx((endor.junction_open_share + yavin.junction_open_share) / 2)
    assert targets.pool.fields["purpose_tier_width_p50_world_minor"].p25 <= ENDOR_TIER_WIDTH_WORLD
