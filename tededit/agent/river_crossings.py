"""Rivers, canyons and their bridges as the route layer reads them on an agent land map: the water mask (Water
passability plus every stored River-track path's ribbon), the channel mask (water plus every stored carved corridor,
dry canyons too), the recorded place_bridge decks and the stored fords across channels as planner crossings, the decks
as ground apply_layout holds, crossing sites plan_layout proposes on a split map (the fairest for the bases first),
and the river-bed edit guard (register_river_bed_guard, called once from tededit.agent). It places no bridge (place_bridge does), plans no road (layout_planner does) and edits nothing."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import cast

import numpy as np

from tededit import paths, shaping, slope_map, slope_rule
from tededit.agent.authoring import layout_planner, relief_raster
from tededit.document import MapDocument
from tededit.terrain import sample_height

from . import bridge_decks, draped_streams, reference
from .registry import AgentContext, AgentToolError, EditGuard, register_edit_guard
from .tools_terrain import (BRIDGE_DECK_LIFT_WORLD, DEFAULT_BRIDGE_APPROACH_LENGTH_WORLD, FORD_RECIPE,
                            RIVER_TRACK_WIDTH_RATIO, BridgeMeasurement, measure_bridge_reach_world,
                            measure_channel_lip_distances_world, measure_lip_search_world)
from . import tools_canyon
from tededit.agent.authoring import canyon_measurements

HALF_RATIO = 0.5
RIVER_BED_GUARD_NAME = "river_bed_above_water_table"
# Positions a river-bed refusal names, so a wide edit's message stays readable.
MAX_NAMED_RIVER_CELLS = 3
# Crossing sites are tried this far apart along each stored channel.
CROSSING_SITE_STEP_WORLD = 80.0
# Banks a deck may join: no more than this apart in height (place_bridge seats the deck on the higher bank and ramps
# the lower one), each standing the deck over the water table.
CROSSING_SITE_MAX_BANK_DIFFERENCE_WORLD = 20.0
# A site's bank points stand this far down the channel's bank falloff from the bed edge: place_bridge reads the bank's
# lip outside them anyway, so points at the falloff's outer edge would only ask for a longer deck.
CROSSING_SITE_BANK_FALLOFF_RATIO = 0.5
# A site's bank must stand this far inside the playable area, so its ramp does too.
CROSSING_SITE_EDGE_CLEARANCE_WORLD = DEFAULT_BRIDGE_APPROACH_LENGTH_WORLD


@dataclass(frozen=True)
class CrossingSite:
    """Where place_bridge could cross a stored channel: its bank points, their heights and the channel's path."""
    start: tuple[float, float]
    end: tuple[float, float]
    bank_heights_world: tuple[float, float]
    path_name: str
    canyon_site: canyon_measurements.CrossingSuggestion | None = None


@dataclass(frozen=True, eq=False)
class RouteHolds:
    """Vertex masks apply_layout keeps: ground no road reshapes (bridge decks, their abutment pads, water) and the
    deck footprints no road paints under."""
    held_ground: np.ndarray
    deck_footprints: np.ndarray


def _is_river_track(path: paths.StoredPath) -> bool:
    """A River whose ribbon is water units cannot cross; a draped stream's ribbon lies on slope-coded dry ground."""
    return (path.recipe.kind == paths.CORRIDOR_KIND and path.recipe.track == paths.RIVER_TRACK
            and not draped_streams.is_draped_stream(path.recipe))


def _is_channel(path: paths.StoredPath) -> bool:
    """A corridor cut below the ground: a river, or a dry canyon (a River recipe on an arid planet keeps its carve
    with no track). A draped stream's shallow swale is no channel: units cross it anywhere, as shipped Dantooine's."""
    return (path.recipe.kind == paths.CORRIDOR_KIND and path.recipe.carve > 0
            and not draped_streams.is_draped_stream(path.recipe))


def _rasterize_path_band(path: paths.StoredPath, shape: tuple[int, int], half_width_world: float) -> np.ndarray:
    band: np.ndarray = np.zeros(shape, dtype=bool)
    curve: np.ndarray
    arc: np.ndarray
    curve, arc = paths.curve_of(path.points)
    field: paths.PathField | None = paths.path_field(curve, arc, shape, half_width_world)
    if field is not None:
        band[field.rows, field.cols] = field.inside
    return band


def rasterize_river_ribbon(document: MapDocument) -> np.ndarray:
    """Vertices under the water ribbon of every stored River-track path (carve_path styles the track
    RIVER_TRACK_WIDTH_RATIO of the bed wide), wherever its Water codes went since."""
    ribbon: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    for path in document.sidecar.paths:
        if _is_river_track(path):
            ribbon |= _rasterize_path_band(path, ribbon.shape, path.recipe.width * RIVER_TRACK_WIDTH_RATIO * HALF_RATIO)
    return ribbon


def rasterize_water(document: MapDocument) -> np.ndarray:
    """Vertices ground units cannot cross: Water passability and every river ribbon."""
    water: np.ndarray = rasterize_river_ribbon(document)
    if document.passability is not None:
        water |= document.passability == paths.WATER
    return water


def rasterize_channel_beds(document: MapDocument) -> np.ndarray:
    """The bed of every stored river or canyon channel."""
    channels: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    for path in document.sidecar.paths:
        if _is_channel(path):
            channels |= _rasterize_path_band(path, channels.shape, path.recipe.width * HALF_RATIO)
    return channels


def _measure_approach_length_world(crossing: bridge_decks.RecordedCrossing) -> float:
    """Pad plus the longer ramp, past a deck end; 0 for a record from before approaches were kept."""
    approaches: bridge_decks.DeckApproaches | None = crossing.approaches
    if approaches is None:
        return 0.0
    return approaches.pad_length_world + max(approaches.ramp_lengths_world)


def _is_ford(path: paths.StoredPath) -> bool:
    """A carve_path Ford: a corridor graded down from shoulder to shoulder with no carve and no track."""
    recipe: paths.Recipe = path.recipe
    return (recipe.kind == paths.CORRIDOR_KIND and recipe.carve == 0 and recipe.grade == FORD_RECIPE.grade
            and recipe.track == FORD_RECIPE.track)


def list_ford_crossings(document: MapDocument) -> list[layout_planner.Crossing]:
    """Every stored Ford's run across a stored channel (bed and banks) as a planner crossing: its first and last curve
    points inside the channel, the ford's width across. plan_layout kept asking for bridges after three
    fords crossed the canyon."""
    shape: tuple[int, int] = document.heights.shape
    channels: np.ndarray = np.zeros(shape, dtype=bool)
    for path in document.sidecar.paths:
        if _is_channel(path):
            channels |= _rasterize_path_band(path, shape, path.recipe.width * HALF_RATIO + path.recipe.bank)
    crossings: list[layout_planner.Crossing] = []
    for path in document.sidecar.paths:
        if not _is_ford(path):
            continue
        curve: np.ndarray = paths.curve_of(path.points)[0]
        cells: np.ndarray = np.clip(np.rint(curve / shaping.CELL).astype(int), 0, np.array(shape[::-1]) - 1)
        is_inside: np.ndarray = channels[cells[:, 1], cells[:, 0]]
        # Each run of curve points inside a channel is one crossing; padding with False closes runs at both ends.
        edges: np.ndarray = np.flatnonzero(np.diff(np.concatenate(([False], is_inside, [False])).astype(int)))
        for first, stop in zip(edges[::2], edges[1::2]):
            if stop - first > 1:
                crossings.append(layout_planner.Crossing(None, tuple(curve[first].tolist()),
                                                         tuple(curve[stop - 1].tolist()), path.recipe.width,
                                                         path.name))
    return crossings


def list_planner_crossings(document: MapDocument) -> tuple[layout_planner.Crossing, ...]:
    """Every recorded bridge as a planner crossing, its centre line run out to the farther ramp foot at both ends
    (the record keeps the ramps' lengths, not which end each belongs to), then every ford across a channel."""
    crossings: list[layout_planner.Crossing] = []
    for crossing in bridge_decks.find_recorded_crossings(document):
        deck: bridge_decks.BridgeDeck = crossing.deck
        half_length_world: float = deck.span_world * HALF_RATIO + _measure_approach_length_world(crossing)
        offset: np.ndarray = np.asarray(deck.direction) * half_length_world
        midpoint: np.ndarray = np.asarray(deck.midpoint)
        crossings.append(layout_planner.Crossing(deck.object_id, tuple((midpoint - offset).tolist()),
                                                 tuple((midpoint + offset).tolist()), deck.width_world))
    return tuple(crossings + list_ford_crossings(document))


def rasterize_route_holds(document: MapDocument) -> RouteHolds:
    """The ground apply_layout must not reshape or paint: each recorded deck with its abutment pads (the approach's
    width), and the water. Roads graded over a deck buried it, and
    a road through a river would raise its bed."""
    shape: tuple[int, int] = document.heights.shape
    pads: np.ndarray = np.zeros(shape, dtype=bool)
    footprints: np.ndarray = np.zeros(shape, dtype=bool)
    for crossing in bridge_decks.find_recorded_crossings(document):
        deck: bridge_decks.BridgeDeck = crossing.deck
        footprints |= bridge_decks.measure_vertex_deck_distances_world(shape, deck) == 0
        approaches: bridge_decks.DeckApproaches | None = crossing.approaches
        if approaches is None:
            continue
        padded: bridge_decks.BridgeDeck = replace(
            deck, span_world=deck.span_world + 2 * approaches.pad_length_world,
            width_world=max(deck.width_world, approaches.width_world))
        pads |= bridge_decks.measure_vertex_deck_distances_world(shape, padded) == 0
    return RouteHolds(footprints | pads | rasterize_water(document), footprints)


def _measure_bank_height_world(ground_world: np.ndarray, bank: np.ndarray, outward: np.ndarray) -> float:
    """The higher of the ground at the bank point and an abutment pad's length outside it."""
    pad_end: np.ndarray = bank + outward * DEFAULT_BRIDGE_APPROACH_LENGTH_WORLD * HALF_RATIO
    return max(sample_height(ground_world, *bank), sample_height(ground_world, *pad_end))


def _is_gentle_approach(slopes_degrees: np.ndarray, bank: np.ndarray, outward: np.ndarray) -> bool:
    """Whether the ground a default ramp would run over, outward from the bank, stays under the climb limit."""
    distances_world: np.ndarray = np.arange(0.0, DEFAULT_BRIDGE_APPROACH_LENGTH_WORLD + shaping.CELL, shaping.CELL)
    points: np.ndarray = bank + distances_world[:, None] * outward
    cells: np.ndarray = np.clip(np.rint(points / shaping.CELL).astype(int), 0, np.array(slopes_degrees.shape[::-1]) - 1)
    return bool(slopes_degrees[cells[:, 1], cells[:, 0]].max() <= slope_map.threshold_degrees())


def _list_channel_sites(document: MapDocument, path: paths.StoredPath, inner_play: np.ndarray,
                        slopes_degrees: np.ndarray, level_world: float | None,
                        bridge: BridgeMeasurement | None) -> list[tuple[float, CrossingSite]]:
    """Each site along the path whose banks stand on ``inner_play`` and qualify, with its bank height difference
    (lower is better). With ``bridge``, only sites whose lips the bridge reaches, the bank points no farther apart
    than its usable span."""
    ground_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    curve: np.ndarray
    arc: np.ndarray
    curve, arc = paths.curve_of(path.points)
    if len(curve) < 2:
        return []
    half_span_world: float = path.recipe.width * HALF_RATIO + path.recipe.bank * CROSSING_SITE_BANK_FALLOFF_RATIO
    if bridge is not None:
        half_span_world = min(half_span_world, cast(float, bridge.usable_span_world_units) * HALF_RATIO)
    # place_bridge seats the deck BRIDGE_DECK_LIFT_WORLD over the higher bank and refuses it under the table.
    lowest_bank_world: float = -math.inf if level_world is None else level_world - BRIDGE_DECK_LIFT_WORLD
    sites: list[tuple[float, CrossingSite]] = []
    for along_world in np.arange(0.0, float(arc[-1]), CROSSING_SITE_STEP_WORLD):
        index: int = min(int(np.searchsorted(arc, along_world)), len(curve) - 2)
        tangent: np.ndarray = curve[index + 1] - curve[index]
        tangent /= float(np.linalg.norm(tangent))
        normal: np.ndarray = np.array((-tangent[1], tangent[0]))
        banks: tuple[np.ndarray, np.ndarray] = (curve[index] - normal * half_span_world,
                                                curve[index] + normal * half_span_world)
        cells: list[tuple[int, int]] = [(round(bank[1] / shaping.CELL), round(bank[0] / shaping.CELL)) for bank in banks]
        if not all(0 <= row < inner_play.shape[0] and 0 <= col < inner_play.shape[1] and inner_play[row, col]
                   for row, col in cells):
            continue
        if bridge is not None and not _can_bridge_reach_lips(ground_world, curve[index], normal, bridge):
            continue
        outwards: tuple[np.ndarray, np.ndarray] = (-normal, normal)
        heights_world: tuple[float, float] = cast(tuple[float, float], tuple(
            _measure_bank_height_world(ground_world, bank, outward) for bank, outward in zip(banks, outwards)))
        difference_world: float = abs(heights_world[0] - heights_world[1])
        is_over_water: bool = min(heights_world) >= lowest_bank_world
        is_gentle: bool = all(_is_gentle_approach(slopes_degrees, bank, outward)
                              for bank, outward in zip(banks, outwards))
        if difference_world <= CROSSING_SITE_MAX_BANK_DIFFERENCE_WORLD and is_over_water and is_gentle:
            site: CrossingSite = CrossingSite(tuple(banks[0].tolist()), tuple(banks[1].tolist()), heights_world,
                                              path.name)
            sites.append((difference_world, site))
    return sites


def _can_bridge_reach_lips(ground_world: np.ndarray, midpoint: np.ndarray, direction: np.ndarray,
                           bridge: BridgeMeasurement) -> bool:
    """Whether place_bridge's lip check (tools_terrain._refuse_channel_wider_than_bridge) passes this bridge here."""
    deck_span_world: float = cast(float, bridge.deck_span_world_units)
    lips_world: tuple[float, float] = measure_channel_lip_distances_world(
        ground_world, midpoint, direction, cast(float, bridge.deck_width_world_units),
        measure_lip_search_world(deck_span_world))
    return sum(lips_world) <= measure_bridge_reach_world(deck_span_world)


def _measure_walk_to_bank_world(walk_world: np.ndarray, bank: tuple[float, float]) -> float:
    """A base's least-cost walk (planning grid) to ground within a default ramp's length of the bank point: the bank
    point itself stands on the channel's falloff, which the walks keep off."""
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(walk_world.shape)
    is_near: np.ndarray = (np.hypot(cols * layout_planner.COARSE_STEP_WORLD - bank[0],
                                    rows * layout_planner.COARSE_STEP_WORLD - bank[1])
                           <= DEFAULT_BRIDGE_APPROACH_LENGTH_WORLD)
    return float(walk_world[is_near].min()) if is_near.any() else math.inf


def measure_fair_travel_world(base_travel: layout_planner.BaseTravel, site: CrossingSite) -> float:
    """The longer of the two bases' walks to the site, each to its nearer bank: lowest where the walks are short and
    near equal, so a lane over it is fair (a lane runs both walks plus the deck)."""
    return max(min(_measure_walk_to_bank_world(walk_world, bank) for bank in (site.start, site.end))
               for walk_world in base_travel.length_world)


def rank_sites_by_fair_travel(candidates: list[tuple[float, CrossingSite]],
                              base_travel: layout_planner.BaseTravel | None) -> list[CrossingSite]:
    """The candidate sites best first: by measure_fair_travel_world, then by their bank height difference; by the
    difference alone without base_travel. ranked by its banks alone, the suggested site stood 2,150 from
    the base axis and its lanes came out 34.9% unfair."""
    def rank_key(candidate: tuple[float, CrossingSite]) -> tuple[float, float]:
        difference_world, site = candidate
        travel_world: float = 0.0 if base_travel is None else measure_fair_travel_world(base_travel, site)
        return travel_world, difference_world

    return [site for _, site in sorted(candidates, key=rank_key)]


def propose_crossing_sites(document: MapDocument, play_mask: np.ndarray, needed_count: int,
                           separation_world: float, bridge: BridgeMeasurement | None,
                           base_travel: layout_planner.BaseTravel | None = None) -> list[CrossingSite]:
    """Up to needed_count place_bridge sites over the stored channels, each separation_world from every other and
    from every recorded deck: banks over the water table (refuse_deck_under_water), little apart in height, with
    gentle ground for the ramps, and within ``bridge``'s reach when one is known; the fairest first when the bases'
    walks are known (rank_sites_by_fair_travel). Learned from nothing: any planet's channel qualifies on its own
    banks."""
    if needed_count <= 0:
        return []
    slopes_degrees: np.ndarray = slope_rule.slope_plane(document.heights)
    level_world: float | None = reference.read_water_level_world(document)
    inner_play: np.ndarray = (relief_raster.measure_distance_cells(~play_mask) * shaping.CELL
                              >= CROSSING_SITE_EDGE_CLEARANCE_WORLD)
    candidates: list[tuple[float, CrossingSite]] = []
    canyon_records: dict[str, tools_canyon.CanyonRecord] = tools_canyon.read_canyon_records(document)
    for path in document.sidecar.paths:
        if path.name in canyon_records:
            candidates.extend(_list_generated_canyon_sites(document, path, inner_play))
        elif _is_channel(path):
            candidates.extend(_list_channel_sites(document, path, inner_play, slopes_degrees, level_world, bridge))
    taken: list[tuple[float, float]] = [deck.midpoint for deck in bridge_decks.find_recorded_decks(document)]
    chosen: list[CrossingSite] = []
    for site in rank_sites_by_fair_travel(candidates, base_travel):
        middle: tuple[float, float] = ((site.start[0] + site.end[0]) * HALF_RATIO,
                                       (site.start[1] + site.end[1]) * HALF_RATIO)
        if any(math.dist(middle, other) < separation_world for other in taken):
            continue
        chosen.append(site)
        taken.append(middle)
        if len(chosen) == needed_count:
            break
    return chosen


def _list_generated_canyon_sites(document: MapDocument, path: paths.StoredPath,
                                 inner_play: np.ndarray) -> list[tuple[float, CrossingSite]]:
    ground_world: np.ndarray = document.heights.astype(float) * document.height_scale
    sites: list[tuple[float, CrossingSite]] = []
    for candidate in canyon_measurements.suggest_crossings(ground_world, tools_canyon.read_canyon_reach(document, path)):
        cells: np.ndarray = np.rint(np.asarray((candidate.start, candidate.end)) / shaping.CELL).astype(int)
        if not np.all(inner_play[cells[:, 1], cells[:, 0]]):
            continue
        site: CrossingSite = CrossingSite(candidate.start, candidate.end, candidate.bank_heights_world, path.name, candidate)
        sites.append((candidate.width_at_deck_world, site))
    return sites


def _capture_river_bed(context: AgentContext) -> tuple[np.ndarray, np.ndarray] | None:
    """The heights and water before a tool runs; None where no water renders, as there is no table to judge by."""
    document: MapDocument = context.document
    if document.kind != "land" or document.heights is None or reference.read_water_level_world(document) is None:
        return None
    water: np.ndarray = rasterize_water(document)
    if not water.any():
        return None
    return document.heights.copy(), water


def _list_causeway_vertices(document: MapDocument) -> np.ndarray:
    """Flat indices of the vertices live recorded bridges graded (causeway, pads and ramps), which place_bridge raises
    over the water on purpose: a ramp can land on a wet River's margin, coded Water since an earlier run."""
    indices: list[int] = []
    for crossing in bridge_decks.find_recorded_crossings(document):
        ground: bridge_decks.CausewayBed | None = crossing.graded_ground or crossing.causeway_bed
        if ground is not None:
            indices.extend(ground["indices"])
    return np.asarray(indices, dtype=np.intp)


def _refuse_raised_river_bed(context: AgentContext, captured: object) -> None:
    """AgentToolError when the tool raised water vertices over the water table, off every bridge causeway. Water
    passability survives the slope reset, so a raised bed kept its Water code on dry ground (plateaus
    over the banks filled 1,900 of the river's 5,200 units, units blocked by ground that looked walkable)."""
    if captured is None:
        return
    heights_before, water = cast(tuple[np.ndarray, np.ndarray], captured)
    document: MapDocument = context.document
    level_world: float | None = reference.read_water_level_world(document)
    # Water turned off leaves no table to judge by; a resize remaps every vertex, so there is no before to compare.
    if level_world is None or document.heights.shape != heights_before.shape:
        return
    raised: np.ndarray = (water & (document.heights > heights_before)
                          & (document.heights.astype(np.float64) * document.height_scale > level_world))
    if not raised.any():
        return
    raised.flat[_list_causeway_vertices(document)] = False
    if not raised.any():
        return
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(raised)
    named: str = ", ".join(f"[{round(col * shaping.CELL)}, {round(row * shaping.CELL)}]"
                           for row, col in zip(rows[:MAX_NAMED_RIVER_CELLS], cols[:MAX_NAMED_RIVER_CELLS]))
    raise AgentToolError(
        f"Refused, the edit was rolled back: it raised {len(rows)} river vertices over the water table at "
        f"{level_world:g} (first at {named}), leaving dry ground marked Water. Keep the edit off the river (pass a "
        "polygon or falloff that stops at its banks), or cross it with place_bridge.")


def register_river_bed_guard() -> None:
    register_edit_guard(EditGuard(RIVER_BED_GUARD_NAME, _capture_river_bed, _refuse_raised_river_bed))
