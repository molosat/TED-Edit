"""a base opening whose straight exit stubs are all blocked still gives one road exit
when a walk from the hub reaches it inside the approach clearance, never more than one; and the exit shortfall
warning names an opening no walk reaches with the mask that closes it. Synthetic flat terrain with planning cells
closed by hand in polar sectors round the first base; no game data."""
from __future__ import annotations

import numpy as np

from tededit.agent.authoring import layout_planner
from test_agent_base_exits_r46 import make_exit_request, make_flat_terrain

DEGREES_PER_TURN = 360.0
HALF_TURN_DEGREES = 180.0
# Radial walls reach past the approach clearance, so the ring's openings part at them.
WALL_RADII_WORLD = (360.0, 1000.0)
# Two baffles: the inner one closes the straight stubs through the middle of an opening, the outer one those through
# the gap the inner one leaves; a walk goes out through the gap and round behind the inner one.
INNER_BAFFLE_RADII_WORLD = (420.0, 520.0)
OUTER_BAFFLE_RADII_WORLD = (600.0, 700.0)
CLOSED_RING_RADII_WORLD = (400.0, 500.0)


def close_sector(grid: layout_planner.CoarseGrid, base: tuple[float, float], radii_world: tuple[float, float],
                 bearings_degrees: tuple[float, float]) -> None:
    """Close the planning cells between the radii and from the first bearing counter-clockwise to the second, as
    ground over the climb limit."""
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(grid.blocked.shape)
    x_world: np.ndarray = cols * layout_planner.COARSE_STEP_WORLD - base[0]
    y_world: np.ndarray = rows * layout_planner.COARSE_STEP_WORLD - base[1]
    radius_world: np.ndarray = np.hypot(x_world, y_world)
    turn_degrees: np.ndarray = (np.degrees(np.arctan2(y_world, x_world)) - bearings_degrees[0]) % DEGREES_PER_TURN
    span_degrees: float = (bearings_degrees[1] - bearings_degrees[0]) % DEGREES_PER_TURN
    sector: np.ndarray = ((radius_world >= radii_world[0]) & (radius_world <= radii_world[1])
                          & (turn_degrees <= span_degrees))
    grid.blocked[sector] = True
    grid.climb_mask[sector] = True


def make_grid() -> tuple[layout_planner.Terrain, layout_planner.LayoutRequest, layout_planner.CoarseGrid]:
    terrain: layout_planner.Terrain = make_flat_terrain()
    request: layout_planner.LayoutRequest = make_exit_request(0)
    return terrain, request, layout_planner.build_coarse_grid(terrain, request, request.seed, noise_ratio=0.0)


def list_first_base_starts(terrain: layout_planner.Terrain, request: layout_planner.LayoutRequest,
                           grid: layout_planner.CoarseGrid) -> tuple[list[layout_planner.TravelStart], list[float], list[int]]:
    return layout_planner._list_exit_starts(terrain, grid, request, request.bases[0], grid.base_cost,
                                            layout_planner._find_open_map(grid, request))


def is_within(bearing_degrees: float, bearings_degrees: tuple[float, float]) -> bool:
    return ((bearing_degrees - bearings_degrees[0]) % DEGREES_PER_TURN
            <= (bearings_degrees[1] - bearings_degrees[0]) % DEGREES_PER_TURN)


def test_exit_walks_round_blocked_stub() -> None:
    terrain, request, grid = make_grid()
    base: tuple[float, float] = request.bases[0]
    close_sector(grid, base, WALL_RADII_WORLD, (120.0, 137.0))
    close_sector(grid, base, WALL_RADII_WORLD, (223.0, 240.0))
    close_sector(grid, base, INNER_BAFFLE_RADII_WORLD, (155.0, 205.0))
    close_sector(grid, base, OUTER_BAFFLE_RADII_WORLD, (135.0, 155.0))
    close_sector(grid, base, OUTER_BAFFLE_RADII_WORLD, (205.0, 225.0))
    starts, bearings, _ = list_first_base_starts(terrain, request, grid)
    west: list[int] = [index for index, bearing in enumerate(bearings) if is_within(bearing, (135.0, 225.0))]
    assert len(west) == 1, bearings
    walked: layout_planner.TravelStart = starts[west[0]]
    stub: list[layout_planner.Cell] = layout_planner._list_straight_stub(
        grid.base_cost.shape, request, base, bearings[west[0]])
    assert walked.cell == stub[-1]
    assert walked.length_world > layout_planner.measure_approach_clearance_world(request)
    # The east opening's straight stubs are untouched: each still leaves by its own bearing.
    assert len(bearings) - len(west) > 1, bearings


def test_exit_count_never_exceeds_openings() -> None:
    terrain, request, grid = make_grid()
    base: tuple[float, float] = request.bases[0]
    close_sector(grid, base, WALL_RADII_WORLD, (85.0, 95.0))
    close_sector(grid, base, WALL_RADII_WORLD, (265.0, 275.0))
    close_sector(grid, base, INNER_BAFFLE_RADII_WORLD, (5.0, 175.0))
    close_sector(grid, base, INNER_BAFFLE_RADII_WORLD, (185.0, 355.0))
    close_sector(grid, base, OUTER_BAFFLE_RADII_WORLD, (160.0, 200.0))
    close_sector(grid, base, OUTER_BAFFLE_RADII_WORLD, (340.0, 20.0))
    openings: list[tuple[float, ...]] = layout_planner.list_exit_openings(
        terrain, grid, request, base, layout_planner._find_open_map(grid, request))
    _, bearings, _ = list_first_base_starts(terrain, request, grid)
    assert len(openings) == 2, openings
    assert len(bearings) == len(openings), bearings
    for opening in openings:
        assert sum(bearing in opening for bearing in bearings) == 1, (opening, bearings)


def test_exit_warning_names_closed_opening_and_mask() -> None:
    terrain, request, grid = make_grid()
    close_sector(grid, request.bases[0], CLOSED_RING_RADII_WORLD, (0.0, HALF_TURN_DEGREES))
    close_sector(grid, request.bases[0], CLOSED_RING_RADII_WORLD, (HALF_TURN_DEGREES, 0.0))
    closed: tuple[tuple[str, ...], ...] = layout_planner.describe_closed_exit_openings(terrain, grid, request)
    assert len(closed[0]) == 1 and layout_planner.EXIT_BLOCKED_BY_CLIMB in closed[0][0], closed
    assert closed[1] == (), closed
    warnings: list[str] = layout_planner.list_exit_shortfall_warnings(request, (), (), closed)
    assert closed[0][0] in warnings[0], warnings


def test_straight_exits_in_two_openings_keep_part_of_the_spacing() -> None:
    """openings 65 degrees apart against a 78-degree learned spacing; closed ground between two
    openings already parts their straight exits, so they need only EXIT_CROSS_OPENING_SPACING_RATIO of it. A walked
    exit (no recorded opening) keeps the whole spacing."""
    learned_degrees: float = 78.0
    first_opening_degrees: float = 0.0
    second_opening_degrees: float = 65.0
    same_opening_degrees: float = 40.0
    spacing: layout_planner.ExitSpacing = layout_planner.ExitSpacing(
        learned_degrees, {first_opening_degrees: 0, same_opening_degrees: 0, second_opening_degrees: 1})
    assert layout_planner._is_apart(second_opening_degrees, [first_opening_degrees], spacing)
    assert not layout_planner._is_apart(same_opening_degrees, [first_opening_degrees], spacing)
    beside_walked: layout_planner.ExitSpacing = layout_planner.ExitSpacing(learned_degrees, {first_opening_degrees: 0})
    assert not layout_planner._is_apart(second_opening_degrees, [first_opening_degrees], beside_walked)
