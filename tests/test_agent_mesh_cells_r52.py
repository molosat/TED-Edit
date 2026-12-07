"""the mesh pass plans trail cells cell first. It rings an island of rough ground the reference's
cell size with a trail round the island's far side from the web, ponds only up to the reference's share of open
cells; an unserved destination names the wall that blocked it; plan_markers warns when its bases argument is a
what-if. Synthetic maps; the what-if test needs the format kernel."""
from __future__ import annotations

import math

import numpy as np

from tededit import shaping
from tededit.agent.authoring import layout_planner, route_profile
from tededit.agent import AgentContext, run_tool, tools_layout
from test_agent_gameplay import marker_context as marker_context
from test_agent_routes_layer import ENDOR_PURPOSE, ENDOR_ROUTES

SIDE_VERTICES = 257
PLAYABLE_INSET_VERTICES = 8
SIDE_WORLD = (SIDE_VERTICES - 1) * shaping.CELL
LANE_Y_WORLD = SIDE_WORLD / 2
BASES_WORLD: tuple[tuple[float, float], tuple[float, float]] = ((640.0, LANE_Y_WORLD), (4480.0, LANE_Y_WORLD))
SEED = 0
# An island the size of Endor's p50 cell (36.9 ha: radius about 343) standing this far from the lane, inside its ring
# band (Endor's corridor width, 360).
ISLAND_CENTRE_WORLD: tuple[float, float] = (SIDE_WORLD / 2, LANE_Y_WORLD - 540.0)
P50_ISLAND_RADIUS_WORLD = 340.0
# An island over 1.3 times Endor's p90 cell (171.6 ha, so 223 ha): 254 ha.
OVERSIZE_ISLAND_RADIUS_WORLD = 900.0
# A pond (keep-off ring) the ring may close an open cell round, where open cells are allowed.
POND_RADIUS_WORLD = 150.0
POND_CENTRE_WORLD: tuple[float, float] = (SIDE_WORLD / 2, LANE_Y_WORLD - 400.0)
# Endor's learned share of open cells (4 of 10).
ENDOR_OPEN_CELL_SHARE = 0.4
# A share limit the hand-built web never reaches: these tests judge cells, not the share.
OPEN_SHARE_LIMIT_RATIO = 1.0
# A keep-off ring round a destination with open ground inside it, which no trail may cross.
WALLED_RING_INNER_WORLD = 200.0
WALLED_RING_OUTER_WORLD = 320.0
WALLED_CENTRE_WORLD: tuple[float, float] = (SIDE_WORLD / 2, LANE_Y_WORLD - 900.0)
# A destination on open ground the lane's side reaches, which no wall keeps trails from.
OPEN_DESTINATION_WORLD: tuple[float, float] = (SIDE_WORLD / 2, LANE_Y_WORLD + 600.0)
# Two mirrored islands either side of the middle and two captures mirrored on the lane: plan_layout's rings keep
# the plan fair.
MIRRORED_ISLAND_CENTRES_WORLD: tuple[tuple[float, float], ...] = ((2000.0, LANE_Y_WORLD - 600.0),
                                                                  (3120.0, LANE_Y_WORLD + 600.0))
MIRRORED_CAPTURES_WORLD: tuple[tuple[float, float], ...] = ((2200.0, LANE_Y_WORLD), (2920.0, LANE_Y_WORLD))
# plan_markers on the gameplay map (640 world units square): the placed bases, and the argument moved off them.
PLACED_BASES_WORLD: tuple[list[float], list[float]] = ([120.0, 320.0], [520.0, 320.0])
MOVED_BASES_WORLD: list[list[float]] = [[120.0, 200.0], [520.0, 440.0]]


def make_disc(centre_world: tuple[float, float], radius_world: float) -> np.ndarray:
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices((SIDE_VERTICES, SIDE_VERTICES))
    return np.hypot(cols * shaping.CELL - centre_world[0], rows * shaping.CELL - centre_world[1]) <= radius_world


def make_flat_terrain(heap_mask: np.ndarray | None = None,
                      keep_off_mask: np.ndarray | None = None) -> layout_planner.Terrain:
    heights_world: np.ndarray = np.zeros((SIDE_VERTICES, SIDE_VERTICES))
    play_mask: np.ndarray = np.zeros(heights_world.shape, dtype=bool)
    inset: int = PLAYABLE_INSET_VERTICES
    play_mask[inset:-inset, inset:-inset] = True
    empty: np.ndarray = np.zeros(heights_world.shape, dtype=bool)
    return layout_planner.Terrain(heights_world, np.zeros(heights_world.shape), play_mask, 0.0,
                                  keep_off_mask=keep_off_mask, heap_mask=empty if heap_mask is None else heap_mask)


def make_request(open_cell_share: float = 0.0,
                 captures: tuple[tuple[float, float], ...] = ()) -> layout_planner.LayoutRequest:
    return layout_planner.LayoutRequest(BASES_WORLD, captures, 1, 0, SEED, is_trail_mesh=True,
                                        trail_width_world=ENDOR_ROUTES.width_p50_world, route_profile=ENDOR_ROUTES,
                                        purpose_profile=ENDOR_PURPOSE, open_cell_share=open_cell_share)


def make_lane_router(terrain: layout_planner.Terrain,
                     request: layout_planner.LayoutRequest) -> layout_planner._Router:
    """terrain's router with one straight lane between the bases and every keep-off piece's pond band. The flat
    open ground is all clearing, where a ring's junctions keep the learned open-junction share."""
    grid: layout_planner.CoarseGrid = layout_planner.build_coarse_grid(terrain, request, SEED)
    shape: tuple[int, int] = grid.base_cost.shape
    first: tuple[int, int] = layout_planner.to_cell(BASES_WORLD[0], shape)
    last: tuple[int, int] = layout_planner.to_cell(BASES_WORLD[1], shape)
    lane: tuple[tuple[int, int], ...] = tuple((first[0], col) for col in range(first[1], last[1] + 1))
    approach_discs: np.ndarray = layout_planner.find_approach_discs(shape, request)
    junction_ground: np.ndarray = ~grid.blocked
    return layout_planner._Router(grid, request, [lane], approach_discs, junction_ground,
                                  layout_planner._build_pond_bands(grid, (), approach_discs))


def find_cell_holding(router: layout_planner._Router, point_world: tuple[float, float]) -> np.ndarray | None:
    """The counted cell of the planned web holding point_world; None when it lies in none."""
    painted: np.ndarray = layout_planner.rasterize_route_widths(router.list_painted_routes(),
                                                                router.grid.base_cost.shape,
                                                                router.request.trail_width_world)
    point: tuple[int, int] = layout_planner.to_cell(point_world, painted.shape)
    return next((cell for cell in layout_planner._list_counted_cells(router.grid.play_mask, painted) if cell[point]),
                None)


def test_mesh_rings_island_of_reference_size() -> None:
    """no connector rule closed a cell, as each reached the nearest road on the near side of the heap. An island
    the size of the reference's p50 cell beside a lane gets a ring round its far side, which closes a cell round
    it."""
    router: layout_planner._Router = make_lane_router(
        make_flat_terrain(heap_mask=make_disc(ISLAND_CENTRE_WORLD, P50_ISLAND_RADIUS_WORLD)), make_request())
    assert find_cell_holding(router, ISLAND_CENTRE_WORLD) is None
    report: layout_planner.MeshReport | None = layout_planner.plan_mesh_cells(router, OPEN_SHARE_LIMIT_RATIO)
    assert report is not None, "a learned trail web reports its mesh pass"
    first: layout_planner.MeshOutcome = report.outcomes[0]
    assert first.kind == layout_planner.MESH_KIND_ROUGH and first.outcome == layout_planner.MESH_ADDED, report
    ring: layout_planner.PurposeRoute = next(route for route in router.routes
                                             if route.ends_at == layout_planner.ROUTE_END_ROAD)
    assert ring.ends_at == layout_planner.ROUTE_END_ROAD and ring.tier == route_profile.TIER_MINOR
    assert find_cell_holding(router, ISLAND_CENTRE_WORLD) is not None


def test_mesh_skips_island_over_p90() -> None:
    """An island over MESH_ISLAND_MAX_P90_RATIO of the learned p90 cell is no cell of the reference's size: it is
    reported, never ringed, and no disc of open ground takes it in."""
    terrain: layout_planner.Terrain = make_flat_terrain(
        heap_mask=make_disc(ISLAND_CENTRE_WORLD, OVERSIZE_ISLAND_RADIUS_WORLD))
    router: layout_planner._Router = make_lane_router(terrain, make_request())
    islands: list[layout_planner.MeshIsland]
    oversize_hectares: tuple[float, ...]
    islands, oversize_hectares = layout_planner.list_mesh_islands(router, ENDOR_ROUTES)
    max_hectares: float = ENDOR_ROUTES.enclosed_cell_hectares[1] * layout_planner.MESH_ISLAND_MAX_P90_RATIO
    assert len(oversize_hectares) == 1 and oversize_hectares[0] > max_hectares, oversize_hectares
    oversize_island: np.ndarray = layout_planner.build_coarse_grid(terrain, router.request, SEED).heap_mask
    assert all(island.kind == layout_planner.MESH_KIND_GROUND and not (island.ground & oversize_island).any()
               for island in islands), islands


def test_mesh_allows_learned_share_of_open_cells() -> None:
    """Endor holds 4 open cells of 10 (no heap, steep ground or woods in them). On bare ground every ring closes an
    open cell: none is added when the reference has no open cells, and with Endor's share the web keeps open cells
    within it (rounded up); a pond is tried only then."""
    terrain: layout_planner.Terrain = make_flat_terrain(keep_off_mask=make_disc(POND_CENTRE_WORLD, POND_RADIUS_WORLD))
    closed: layout_planner.MeshReport | None = layout_planner.plan_mesh_cells(
        make_lane_router(terrain, make_request()), OPEN_SHARE_LIMIT_RATIO)
    assert closed is not None and closed.added_count == 0, closed
    assert all(item.kind != layout_planner.MESH_KIND_POND for item in closed.outcomes), closed
    router: layout_planner._Router = make_lane_router(terrain, make_request(ENDOR_OPEN_CELL_SHARE))
    report: layout_planner.MeshReport | None = layout_planner.plan_mesh_cells(router, OPEN_SHARE_LIMIT_RATIO)
    assert report is not None and report.added_count >= 1, report
    assert any(item.kind == layout_planner.MESH_KIND_POND for item in report.outcomes), report
    painted: np.ndarray = layout_planner.rasterize_route_widths(router.list_painted_routes(),
                                                                router.grid.base_cost.shape,
                                                                router.request.trail_width_world)
    cells: list[np.ndarray] = layout_planner._list_counted_cells(router.grid.play_mask, painted)
    open_cells: int = layout_planner._count_open_cells(router.grid, painted, cells)
    assert 0 < open_cells <= math.ceil(ENDOR_OPEN_CELL_SHARE * len(cells)), (open_cells, len(cells))


def test_open_cell_share_counts_cells_without_a_hectare_of_rough() -> None:
    """measure_open_cell_share reads a reference's cells as open unless a hectare of the
    cell is rough."""
    play: np.ndarray = np.zeros((SIDE_VERTICES, SIDE_VERTICES), dtype=bool)
    play[PLAYABLE_INSET_VERTICES:-PLAYABLE_INSET_VERTICES, PLAYABLE_INSET_VERTICES:-PLAYABLE_INSET_VERTICES] = True
    web: np.ndarray = np.zeros_like(play)
    middle: int = SIDE_VERTICES // 2
    web[middle, :] = True
    web[:, middle] = True
    rough: np.ndarray = make_disc((SIDE_WORLD / 4, SIDE_WORLD / 4), P50_ISLAND_RADIUS_WORLD)
    # The cross parts the playable square into four cells touching the edge: none is enclosed until a frame closes.
    assert layout_planner.measure_open_cell_share(play, web, rough, shaping.CELL) == 0.0
    framed: np.ndarray = web | (play & ~np.pad(np.ones((SIDE_VERTICES - 2 * PLAYABLE_INSET_VERTICES - 4,) * 2,
                                                       dtype=bool), PLAYABLE_INSET_VERTICES + 2))
    assert math.isclose(layout_planner.measure_open_cell_share(play, framed, rough, shaping.CELL), 0.75)


def test_unserved_destination_names_its_wall() -> None:
    """plan_layout said only that no trail could reach a destination. Each unserved one names the wall: the
    mask its cell lies on, else the thinnest wall round the open ground it stands on, else no wall."""
    ring_wall: np.ndarray = (make_disc(WALLED_CENTRE_WORLD, WALLED_RING_OUTER_WORLD)
                             & ~make_disc(WALLED_CENTRE_WORLD, WALLED_RING_INNER_WORLD))
    router: layout_planner._Router = make_lane_router(make_flat_terrain(keep_off_mask=ring_wall), make_request())
    router.pond_bands = []

    def wall_of(position: tuple[float, float]) -> str:
        return layout_planner.describe_unserved_wall(router, layout_planner.PlannedDestination(
            route_profile.PLACE_POCKET, position, route_profile.MARKER_REACH_WORLD, layout_planner.ROLE_QUOTA))

    ring_middle_world: float = (WALLED_RING_INNER_WORLD + WALLED_RING_OUTER_WORLD) / 2
    ring_cell: tuple[int, int] = layout_planner.to_cell(
        (WALLED_CENTRE_WORLD[0], WALLED_CENTRE_WORLD[1] - ring_middle_world), router.grid.base_cost.shape)
    keep_off_wall: str = layout_planner._describe_blocked_cell(router.grid, ring_cell)
    assert wall_of(WALLED_CENTRE_WORLD) == keep_off_wall
    assert wall_of(BASES_WORLD[0]) == layout_planner.WALL_APPROACH_RING
    assert wall_of(OPEN_DESTINATION_WORLD) == layout_planner.UNSERVED_NO_WALL
    walled: layout_planner.PlannedDestination = layout_planner.PlannedDestination(
        route_profile.PLACE_POCKET, WALLED_CENTRE_WORLD, route_profile.MARKER_REACH_WORLD, layout_planner.ROLE_QUOTA)
    plan: layout_planner.LayoutPlan = layout_planner.LayoutPlan(
        (), (), (), (), (), layout_planner.LayoutChecks(
            has_no_closed_loop=True, loop_problems=(), has_capture_lane=True, has_landform_separators=True,
            is_balanced=True, balance_spread_ratio=0.0, mirror_ratio=0.0, is_mirror_free=True), 1,
        destinations=(walled,), unserved=(walled,), unserved_walls=(wall_of(WALLED_CENTRE_WORLD),))
    assert tools_layout.describe_destinations(plan)[0]["blocked_by"] == keep_off_wall
    assert keep_off_wall in layout_planner._list_unserved_warnings(plan.unserved, plan.unserved_walls)[0]


def test_mesh_keeps_team_spread() -> None:
    """Rings are judged by the balance ratchet: on mirrored islands beside a lane with mirrored captures, both are
    ringed and the team spread stays under the balance tolerance."""
    heaps: np.ndarray = np.logical_or.reduce([make_disc(centre, P50_ISLAND_RADIUS_WORLD)
                                              for centre in MIRRORED_ISLAND_CENTRES_WORLD])
    router: layout_planner._Router = make_lane_router(make_flat_terrain(heap_mask=heaps),
                                                      make_request(captures=MIRRORED_CAPTURES_WORLD))
    report: layout_planner.MeshReport | None = layout_planner.plan_mesh_cells(router, OPEN_SHARE_LIMIT_RATIO)
    assert report is not None, "a learned trail web reports its mesh pass"
    ringed: list[layout_planner.MeshOutcome] = [item for item in report.outcomes
                                                if item.kind == layout_planner.MESH_KIND_ROUGH
                                                and item.outcome == layout_planner.MESH_ADDED]
    assert len(ringed) == len(MIRRORED_ISLAND_CENTRES_WORLD), report
    spread_ratio: float = layout_planner.measure_balance(router.list_network(), router.request,
                                                         router.grid.base_cost.shape)[1]
    assert spread_ratio <= layout_planner.BALANCE_TOLERANCE_RATIO, spread_ratio


def test_plan_markers_what_if_bases_warn(marker_context: AgentContext) -> None:
    """an earlier run (gap 8e): plan_markers' bases argument let the agent move the bases after relief. Bases off the placed
    markers make its result a what-if, and it says the bases stay where the relief backed them."""
    for player, position in enumerate(PLACED_BASES_WORLD):
        run_tool(marker_context, "place_marker", {"kind": "start", "position": position, "player": player})
    assert tools_layout.describe_what_if_bases(marker_context, {"bases": list(PLACED_BASES_WORLD)}) is None
    assert tools_layout.describe_what_if_bases(marker_context, {}) is None
    warning: str | None = tools_layout.describe_what_if_bases(marker_context, {"bases": MOVED_BASES_WORLD})
    assert warning is not None and "what-if" in warning and "relief backed them" in warning, warning
