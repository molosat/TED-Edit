"""Ring yards: the per-team reference yard measure, the shelf,
scarp, rim masses and mouth guard relief builds round a ring team's base, its levelled and raised floor, and the
support structures learned per reference team and planned on flat ground."""
from __future__ import annotations

import math

import numpy as np
import pytest

from tededit import headless, shaping, slope_rule
from tededit.agent.authoring import relief_generator, relief_profile, sites
from tededit.agent import base_backing, base_support, census, playability, reference
from tededit.document import MapDocument
from test_agent_sites import stock_game as stock_game  # noqa: F401
from test_relief_generator_backing import BACK_BEARING_RADIANS, BASE_COORDINATES_CELLS, region as region  # noqa: F401

# Shipped Hoth Team_00's measured yard (base_backing.measure_team_yard) and the opening base_separators.plan_yard_wrap
# plans from its openings.
HOTH_YARD_RADIUS_WORLD = 550.0
HOTH_YARD_SPREAD_WORLD = 74.0
HOTH_EDGE_WOBBLE_WORLD = 43.0
HOTH_SHELF_STEP_WORLD = 47.0
HOTH_ROCK_SHARE_RATIO = 0.28
HOTH_OPENING_WIDTH_WORLD = 817.0
HOTH_PASSAGE_WIDTH_WORLD = 281.0
RING_OUTER_WORLD = playability.BASE_APPROACH_RADIUS_WORLD + playability.APPROACH_RING_PROBE_CELLS * shaping.CELL
RING_SEEDS: tuple[int, ...] = (0, 1, 2)
# The shipped land skirmish bases whose yards are ringed, as reference and
# team-order index; Kamino Team_01 closes 0.93 of its rays but on a platform edge, not rock.
SHIPPED_RING_BASES: frozenset[tuple[str, int]] = frozenset({
    ("HONOGHR", 0), ("HONOGHR", 1), ("HOTH", 0), ("POLUS", 0), ("POLUS", 1), ("RYLOTH", 0), ("RYLOTH", 1),
    ("SHOLA", 0), ("SHOLA", 1), ("SHOLA", 2), ("SHOLA", 3)})
# No generated ring may close more of its rays on a freestanding ridge than this (shipped bases: at most 0.21).
MAX_GENERATED_RIDGE_SHARE_RATIO = 0.25
SUPPORT_SIDE_CELLS = 120
SUPPORT_MARKER_WORLD: sites.Point = (1200.0, 1200.0)
SUPPORT_DISTANCE_WORLD = 500.0


def _hoth_wrap(team_yard: base_backing.TeamYard | None = None) -> relief_generator.YardWrap:
    """Shipped Hoth Team_00's ring, or team_yard's spread, wobble, step and rock share with Hoth's openings."""
    if team_yard is None:
        return relief_generator.YardWrap(
            HOTH_OPENING_WIDTH_WORLD, HOTH_PASSAGE_WIDTH_WORLD, playability.BASE_APPROACH_RADIUS_WORLD,
            RING_OUTER_WORLD, HOTH_YARD_SPREAD_WORLD, HOTH_EDGE_WOBBLE_WORLD, HOTH_SHELF_STEP_WORLD,
            HOTH_ROCK_SHARE_RATIO)
    assert team_yard.yard_radius_spread_world is not None
    return relief_generator.YardWrap(
        HOTH_OPENING_WIDTH_WORLD, HOTH_PASSAGE_WIDTH_WORLD, playability.BASE_APPROACH_RADIUS_WORLD, RING_OUTER_WORLD,
        team_yard.yard_radius_spread_world, team_yard.edge_wobble_world, team_yard.shelf_step_world,
        team_yard.mass_share_ratio + team_yard.ridge_share_ratio)


def _ring_site(coordinates: tuple[float, float], back_bearing_radians: float,
               wrap: relief_generator.YardWrap | None = None,
               yard_radius_world: float = HOTH_YARD_RADIUS_WORLD) -> relief_generator.BaseSite:
    return relief_generator.BaseSite(*coordinates, back_bearing_radians, yard_radius_world, wrap or _hoth_wrap())


def _measure_ray_world(cells: np.ndarray, site: relief_generator.BaseSite, bearing_radians: float,
                       reach_world: float) -> float | None:
    """How far out along bearing_radians the first of cells stands, within reach_world; None when none does."""
    steps_world: np.ndarray = np.arange(shaping.CELL, reach_world, shaping.CELL)
    rows: np.ndarray = np.rint(site.row_cell + steps_world * math.sin(bearing_radians) / shaping.CELL).astype(int)
    cols: np.ndarray = np.rint(site.col_cell + steps_world * math.cos(bearing_radians) / shaping.CELL).astype(int)
    hits: np.ndarray = cells[rows, cols]
    return float(steps_world[np.argmax(hits)]) if hits.any() else None


@pytest.mark.parametrize("seed", RING_SEEDS)
def test_a_ring_yard_has_a_raised_floor_rim_masses_behind_and_an_open_ramp_in_front(region: np.ndarray,
                                                                                    seed: int) -> None:
    site: relief_generator.BaseSite = _ring_site(BASE_COORDINATES_CELLS[0], BACK_BEARING_RADIANS - math.pi)
    layout: relief_generator.MassifLayout = relief_generator.build_massifs(
        region, relief_profile.FAMILY_RELIEF_PROFILES["arid"], seed, (site,))
    [label] = layout.seated_base_labels
    [seat] = layout.seats
    [ring_yard] = layout.ring_yards
    assert label is not None and seat.target_hectares is not None
    back_mass: np.ndarray = layout.labels == label
    assert seat.target_hectares == pytest.approx(float(back_mass.sum()) * shaping.CELL ** 2
                                                 / relief_profile.SQUARE_WORLD_PER_HECTARE)
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(region.shape)
    distance_world: np.ndarray = np.hypot(rows - site.row_cell, cols - site.col_cell) * shaping.CELL
    # The yard stays open: no mass comes within half the yard radius, even warped.
    assert not (layout.mask & (distance_world < HOTH_YARD_RADIUS_WORLD / 2.0)).any()
    # A rim mass stands on the shelf's rim behind the base; the front ray runs down the ramp, clear of rock out past
    # the approach ring's probe.
    assert _measure_ray_world(ring_yard.rim_masses, site, site.back_bearing_radians, relief_generator.RING_MAX_EDGE_WORLD
                              + HOTH_YARD_RADIUS_WORLD) is not None
    assert _measure_ray_world(layout.mask, site, site.back_bearing_radians + math.pi, RING_OUTER_WORLD) is None
    # The floor holds the marker, is raised at full step and holds no mass.
    marker_cell: tuple[int, int] = (round(site.row_cell), round(site.col_cell))
    assert ring_yard.floor[marker_cell] and ring_yard.raise_ratio[marker_cell] == 1.0
    assert not (ring_yard.floor & layout.mask).any()
    assert ring_yard.step_world == HOTH_SHELF_STEP_WORLD


def test_a_ring_yard_reads_as_a_ring_built_mostly_of_scarp(region: np.ndarray) -> None:
    site: relief_generator.BaseSite = _ring_site(BASE_COORDINATES_CELLS[0], BACK_BEARING_RADIANS - math.pi)
    generated: relief_generator.GeneratedRelief = relief_generator.generate_relief(
        region, relief_profile.FAMILY_RELIEF_PROFILES["arid"], RING_SEEDS[0], base_sites=(site,))
    steep: np.ndarray = slope_rule.steep_plane_world(generated.heights_world)
    measured: base_backing.TeamYard = base_backing.measure_team_yard(
        generated.heights_world, steep, region, (site.col_cell * shaping.CELL, site.row_cell * shaping.CELL))
    assert measured.closed_ratio >= base_backing.RING_MIN_CLOSED_RATIO
    assert measured.scarp_share_ratio > measured.mass_share_ratio + measured.ridge_share_ratio
    assert measured.ridge_share_ratio <= MAX_GENERATED_RIDGE_SHARE_RATIO


def test_a_ring_yard_floor_is_levelled_and_raised_and_ground_past_its_scarp_is_untouched(region: np.ndarray) -> None:
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(region.shape)
    heights_world: np.ndarray = (rows + cols).astype(np.float64)
    distance_world: np.ndarray = np.hypot(rows - 100, cols - 100) * shaping.CELL
    floor: np.ndarray = distance_world < HOTH_YARD_RADIUS_WORLD
    scarp_world: float = 5 * shaping.CELL
    raise_ratio: np.ndarray = np.clip(1.0 - (distance_world - HOTH_YARD_RADIUS_WORLD) / scarp_world, 0.0, 1.0)
    # No foot past the scarp, so the plain's level falls back to the floor's median.
    ring_yard: relief_generator.RingYard = relief_generator.RingYard(
        floor, np.zeros_like(floor), raise_ratio, np.zeros(floor.shape), HOTH_SHELF_STEP_WORLD)
    levelled_world: np.ndarray = relief_generator.build_ring_yard_heights(heights_world, region, (ring_yard,))
    fade_world: float = max(math.ceil(relief_generator.YARD_FLOOR_FADE_WORLD / shaping.CELL) * shaping.CELL,
                            scarp_world)
    beyond_scarp: np.ndarray = distance_world > HOTH_YARD_RADIUS_WORLD + fade_world + shaping.CELL
    # The whole floor reads level, raised by the step over its own median.
    assert float(np.ptp(levelled_world[floor & region])) == pytest.approx(0.0)
    assert float(levelled_world[100, 100]) == pytest.approx(float(np.median(heights_world[floor & region]))
                                                            + HOTH_SHELF_STEP_WORLD)
    assert np.array_equal(levelled_world[beyond_scarp], heights_world[beyond_scarp])
    assert np.array_equal(relief_generator.build_ring_yard_heights(heights_world, region, ()), heights_world)


def _measure_shipped_yards(stock_game: headless.Game) -> dict[str, base_backing.ReferenceYard]:  # noqa: F811
    stock: headless.Game = reference.stock_context(stock_game)
    yards: dict[str, base_backing.ReferenceYard] = {}
    for found in reference.list_reference_maps(stock.data, kind="land"):
        if "_MP_" not in found.map.upper():
            continue
        document: MapDocument = MapDocument.from_bytes(stock.data.read(found.map), persist_cache=False)
        yard: base_backing.ReferenceYard | None = base_backing.measure_reference_yard(
            found.map, document, headless.provider_for(document, stock))
        if yard is not None:
            yards[found.map.upper().split("_MP_LAND_")[1].removesuffix(".TED")] = yard
    return yards


def test_only_the_shipped_ring_bases_read_as_rings(stock_game: headless.Game) -> None:  # noqa: F811
    yards: dict[str, base_backing.ReferenceYard] = _measure_shipped_yards(stock_game)
    rings: set[tuple[str, int]] = {(planet, index) for planet, yard in yards.items()
                                   for index, team_yard in enumerate(yard.teams) if team_yard.is_ring}
    assert rings == SHIPPED_RING_BASES
    hoth: base_backing.TeamYard = yards["HOTH"].read_team(0)
    assert hoth.yard_radius_world == HOTH_YARD_RADIUS_WORLD
    assert hoth.shelf_step_world == pytest.approx(HOTH_SHELF_STEP_WORLD, abs=1.0)
    # The planets other than Hoth keep their one backing heap per base.
    assert not any(yards[planet].has_ring for planet in ("TATOOINE", "ENDOR", "DANTOOINE"))


def test_no_generated_ring_closes_on_a_freestanding_ridge(stock_game: headless.Game,  # noqa: F811
                                                          region: np.ndarray) -> None:
    """Every shipped ring team's ring, built with its reference's own profile, closes at most
    MAX_GENERATED_RIDGE_SHARE_RATIO of its rays on a freestanding ridge."""
    stock: headless.Game = reference.stock_context(stock_game)
    for planet in sorted({planet for planet, _ in SHIPPED_RING_BASES}):
        path: str = f"DATA/ART/MAPS/_MP_LAND_{planet}.TED"
        document: MapDocument = MapDocument.from_bytes(stock.data.read(path), persist_cache=False)
        yard: base_backing.ReferenceYard | None = base_backing.measure_reference_yard(
            path, document, headless.provider_for(document, stock))
        assert yard is not None
        # The relief region the agent learns a reference's profile on (tools_relief.learn_from_map).
        profile: relief_profile.ReliefProfile = relief_profile.measure_relief_profile(
            document.heights.astype(np.float64) * document.height_scale, census.build_relief_region(document))
        for team_yard in yard.teams:
            if not team_yard.is_ring:
                continue
            assert team_yard.yard_radius_world is not None
            site: relief_generator.BaseSite = _ring_site(BASE_COORDINATES_CELLS[0], BACK_BEARING_RADIANS - math.pi,
                                                         _hoth_wrap(team_yard), team_yard.yard_radius_world)
            generated: relief_generator.GeneratedRelief = relief_generator.generate_relief(
                region, profile, RING_SEEDS[0], base_sites=(site,))
            measured: base_backing.TeamYard = base_backing.measure_team_yard(
                generated.heights_world, slope_rule.steep_plane_world(generated.heights_world), region,
                (site.col_cell * shaping.CELL, site.row_cell * shaping.CELL))
            assert measured.ridge_share_ratio <= MAX_GENERATED_RIDGE_SHARE_RATIO, (planet, team_yard)


def test_support_profile_keeps_each_reference_team_s_own_supports(stock_game: headless.Game) -> None:  # noqa: F811
    path: str = "DATA/ART/MAPS/_MP_LAND_HOTH.TED"
    document: MapDocument = MapDocument.from_bytes(stock_game.data.read(path), persist_cache=False)
    profile: base_support.SupportProfile | None = base_support.measure_support_profile(
        path, document, headless.provider_for(document, stock_game))
    assert profile is not None
    team_0_types: list[str] = sorted(suffix for suffix, _ in profile.read_team(0))
    team_1_types: list[str] = sorted(suffix for suffix, _ in profile.read_team(1))
    assert team_0_types == ["BASE SHIELD", "POWER_GENERATOR", "POWER_GENERATOR", "RESEARCH_FACILITY",
                            "TURBOLASER_STRUCTURE_POSITION"]
    assert team_1_types == ["BASE_SHIELD_SMALL", "POWER_GENERATOR", "RESEARCH_FACILITY"]
    assert profile.read_team(2) == profile.read_team(0)


def _flat_support_ground(passability: np.ndarray) -> base_support.SupportGround:
    side_world: float = (SUPPORT_SIDE_CELLS - 1) * shaping.CELL
    return base_support.SupportGround(
        SUPPORT_MARKER_WORLD, (), np.zeros((SUPPORT_SIDE_CELLS, SUPPORT_SIDE_CELLS)), passability, None,
        (0.0, 0.0, side_world, side_world), (), (), (), playability.APPROACH_MIN_WIDTH_WORLD,
        np.ones((SUPPORT_SIDE_CELLS, SUPPORT_SIDE_CELLS), dtype=bool),
        np.zeros((SUPPORT_SIDE_CELLS, SUPPORT_SIDE_CELLS), dtype=bool))


def test_supports_stand_at_their_distance_on_flat_clear_ground_only() -> None:
    clear: np.ndarray = np.full((SUPPORT_SIDE_CELLS, SUPPORT_SIDE_CELLS), slope_rule.CLEAR)
    wanted: list[tuple[str, float]] = [("POWER_GENERATOR", SUPPORT_DISTANCE_WORLD),
                                       ("RESEARCH_FACILITY", SUPPORT_DISTANCE_WORLD)]
    plan: base_support.SupportPlan = base_support.plan_supports(wanted, _flat_support_ground(clear))
    assert not plan.unplaced and len(plan.planned) == len(wanted)
    for support in plan.planned:
        assert math.dist(support.position, SUPPORT_MARKER_WORLD) == pytest.approx(SUPPORT_DISTANCE_WORLD)
    first, second = plan.planned
    assert math.dist(first.position, second.position) >= (base_support.SUPPORT_STRUCTURE_RADII_WORLD[first.type_suffix]
                                                          + base_support.SUPPORT_STRUCTURE_RADII_WORLD[second.type_suffix])
    steep: np.ndarray = np.full((SUPPORT_SIDE_CELLS, SUPPORT_SIDE_CELLS), slope_rule.STEEP)
    blocked: base_support.SupportPlan = base_support.plan_supports(wanted, _flat_support_ground(steep))
    assert not blocked.planned and sorted(blocked.unplaced) == sorted(wanted)


def test_a_rebuild_places_only_the_supports_the_team_lacks() -> None:
    wanted: tuple[tuple[str, float], ...] = (("POWER_GENERATOR", 400.0), ("POWER_GENERATOR", 900.0),
                                             ("RESEARCH_FACILITY", 500.0))
    held: list[tuple[str, sites.Point]] = [("POWER_GENERATOR", (SUPPORT_MARKER_WORLD[0] + 880.0, SUPPORT_MARKER_WORLD[1]))]
    assert base_support.list_missing_supports(wanted, held, SUPPORT_MARKER_WORLD) == [
        ("POWER_GENERATOR", 400.0), ("RESEARCH_FACILITY", 500.0)]
