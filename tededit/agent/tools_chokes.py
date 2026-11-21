"""Agent-only lane diagnostics and space arrival estimates; never edit maps or editor checks."""
from __future__ import annotations

from collections.abc import Iterator
from itertools import combinations
import math
from typing import TYPE_CHECKING, TypedDict, cast

import numpy as np

from tededit import balance, gameplay, paths, placement_tools
from tededit.document import MapDocument
from tededit.model import ObjectInfo
from . import bridge_decks, reference
from .registry import AgentContext, AgentToolError
from .results import ToolResult

if TYPE_CHECKING:
    from .tools_layout import StoredLayoutPlan

LANE_CLASSES = ("ground-infantry", "ground-vehicle")
CHOKE_OBJECTIVE_RADIUS_WORLD_UNITS = 200.0
CHOKE_SECTION_HALF_LENGTH_WORLD_UNITS = 100.0
CHOKE_COVER_MARGIN_WORLD_UNITS = 100.0
CHOKE_ENDPOINT_MARGIN_WORLD_UNITS = 200.0
TANGENT_HALF_WINDOW_VERTICES = 3
HALF_RATIO = 0.5
# Stock bank dressing includes non-obstacle rock clusters, rubble, stumps and ruins. A prop without an obstacle
# footprint is visible cover context, not evidence of engine pathing or projectile obstruction, when its model stands
# this high and this wide on its narrower side; its name is not consulted (stumps, Endor's obstacle trees and
# ruins named no listed part, and flat 3.5-high rock clusters named one).
MIN_VISUAL_COVER_HEIGHT_WORLD = 8.0
MIN_VISUAL_COVER_WIDTH_WORLD = 8.0
# Cover evidence for a model credited only by its height and width (MIN_VISUAL_COVER_*), not by a footprint.
VISUAL_ONLY_EVIDENCE = "visual_model_only"
PLANNED_LANE_SAMPLE_STEP_WORLD = balance.STEP
# Applied road splines and obstacle detours need room around the planner's control
# line; restricting the search to this belt keeps a flank from becoming another lane.
PLANNED_LANE_SEARCH_HALF_WIDTH_WORLD = 100.0
REPAIR_BANK_OFFSET_WORLD = 40.0
# place_objects refuses dressing on or over a bridge deck, so a repair point keeps this far off every deck footprint;
# it slides outward in steps until it is that far off and on dry ground, giving up past the search reach.
REPAIR_DECK_CLEARANCE_WORLD = 40.0
REPAIR_SEARCH_STEP_WORLD = 20.0
REPAIR_SEARCH_REACH_WORLD = 400.0
# A repair names the map's own cover types reaching no farther than the cover margin from their pivot, the commonest
# first: an earlier desert test, a rock form reaching 183 placed at a bank's repair point pinched a 120-wide choke to 20. Each
# type's point stands its reach off the lane edge, so its footprint stays out of the lane.
MAX_REPAIR_COVER_REACH_WORLD = CHOKE_COVER_MARGIN_WORLD_UNITS
MAX_REPAIR_COVER_TYPES = 3
# A choke on a bridge deck has no banks (its sides are the channel); it is dressed at its two deck ends instead.
DECK_END_BANKS = ("deck_start", "deck_end")
# Which way along the deck direction each of DECK_END_BANKS lies from the deck midpoint.
DECK_END_SIGNS = (-1, 1)
# Updated from the all-skirmish measurements in the recorded test results.
SHIPPED_CHOKE_MIN_WORLD_UNITS = 20.0
SHIPPED_CHOKE_MEDIAN_WORLD_UNITS = 220.0
SHIPPED_CHOKE_MAX_WORLD_UNITS = 500.0
SPACE_FIELD_RADIUS_WORLD_UNITS = 200.0
SPACE_HAZARD_DENSITY_WEIGHT_RATIO = 1.0
SPACE_FAIRNESS_TOLERANCE_RATIO = 0.54
SPACE_MODEL_NOTE = (f"Straight XY arrival estimates, not engine paths: each asteroid/nebula/ion field centre "
    f"contributes a {SPACE_FIELD_RADIUS_WORLD_UNITS:g}-world-unit radius disk. Penalty = integrated overlapping disk density along the lane "
    "(one additional world unit per world unit inside each disk). Z and detours are not simulated.")


class ChokeSection(TypedDict):
    width_world_units: float
    position_world_units: list[float]
    direction: list[float]


class CoverObject(TypedDict):
    objectid: int
    type: str
    position_world_units: list[float]
    evidence: str
    bank: str


class RepairCoverType(TypedDict):
    type: str
    evidence: str
    reach_world_units: float
    position_world_units: list[float]


class CoverRepair(TypedDict):
    bank: str
    position_world_units: list[float]
    tool: str
    instruction: str
    types: list[RepairCoverType]


class CoverTypeSize(TypedDict):
    """One cover type standing on the map: how far its footprint or model reaches, its evidence, how many stand."""
    reach_world: float
    evidence: str
    count: int


class SectionReport(ChokeSection):
    objective_nearby: bool
    nearby_objectids: list[int]
    cover_object_count: int
    cover_objects: list[CoverObject]
    physical_cover_object_count: int
    missing_cover_banks: list[str]
    cover_repairs: list[CoverRepair]
    design_flags: list[str]
    outside_shipped_width_range: bool


LaneReport = TypedDict("LaneReport", {
    "class": str, "teams": list[int], "lane_id": str, "source": str, "reachable": bool,
    "width_world_units": float | None, "position_world_units": list[float] | None, "direction": list[float],
    "objective_nearby": bool, "nearby_objectids": list[int], "cover_object_count": int,
    "cover_objects": list[CoverObject], "physical_cover_object_count": int, "missing_cover_banks": list[str],
    "cover_repairs": list[CoverRepair], "design_flags": list[str], "outside_shipped_width_range": bool,
    "instruction": str, "blocked_positions_world_units": list[list[float]],
}, total=False)


def measure_lane_choke(mask: np.ndarray, path: np.ndarray) -> ChokeSection | None:
    if len(path) < 2:
        return None
    arc: np.ndarray = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    candidates: np.ndarray = np.flatnonzero((arc >= CHOKE_ENDPOINT_MARGIN_WORLD_UNITS) &
                                            (arc <= arc[-1] - CHOKE_ENDPOINT_MARGIN_WORLD_UNITS))
    if not len(candidates):
        candidates = np.arange(1, len(path) - 1)
    if not len(candidates):
        return None
    cells_on_path: np.ndarray = np.rint(path[candidates] / balance.STEP).astype(int)
    inside_path: np.ndarray = np.all((cells_on_path >= 0) & (cells_on_path < np.asarray(mask.shape[::-1])), axis=1)
    safe_cells: np.ndarray = np.clip(cells_on_path, 0, np.asarray(mask.shape[::-1]) - 1)
    candidates = candidates[inside_path & mask[safe_cells[:, 1], safe_cells[:, 0]]]
    if not len(candidates):
        return None
    tangents: np.ndarray = (path[np.minimum(len(path) - 1, candidates + TANGENT_HALF_WINDOW_VERTICES)] -
                            path[np.maximum(0, candidates - TANGENT_HALF_WINDOW_VERTICES)])
    lengths: np.ndarray = np.linalg.norm(tangents, axis=1)
    candidates = candidates[lengths > 0]
    tangents = tangents[lengths > 0] / lengths[lengths > 0, None]
    if not len(candidates):
        return None
    normals: np.ndarray = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    # Integer-cell samples avoid ties-to-even at half-cell offsets, which made
    # an identical one-cell lane alternate between widths zero and forty.
    ray_steps: np.ndarray = np.arange(1, int(np.ceil(np.linalg.norm(mask.shape))) + 1)
    widths: np.ndarray = np.full(len(candidates), balance.STEP)
    bounds: np.ndarray = np.asarray(mask.shape[::-1])
    for sign in (-1, 1):
        cells: np.ndarray = np.rint(path[candidates, None, :] / balance.STEP +
                                    sign * normals[:, None, :] * ray_steps[None, :, None]).astype(int)
        inside: np.ndarray = np.all((cells >= 0) & (cells < bounds), axis=-1)
        clipped: np.ndarray = np.clip(cells, 0, bounds - 1)
        open_cells: np.ndarray = inside & mask[clipped[:, :, 1], clipped[:, :, 0]]
        widths += np.argmax(~open_cells, axis=1) * balance.STEP
    best: int = int(np.lexsort((np.abs(arc[candidates] - arc[-1] * HALF_RATIO), widths))[0])
    return {"width_world_units": float(widths[best]), "position_world_units": path[candidates[best]].tolist(),
            "direction": tangents[best].tolist()}


def measure_cover_reach_world(document: MapDocument, placed: ObjectInfo) -> float | None:
    """How far an object's obstacle footprint reaches from its position, or None when it blocks nothing.

    Rounds 31 and 32 counted zero cover beside agent-placed rocks and obstacle trees: their runtime occupancy
    (object_cells) was still resolving. The XML obstacle footprint (Obstacle_Width/Height and offsets, from the
    document's obstacle_footprint hook) answers at once, so either one is evidence of physical cover."""
    footprint: object = document.footprint_state(placed.type_crc)
    has_footprint: bool = footprint is not None and not placement_tools.is_unresolved(footprint)
    if has_footprint:
        width_world, height_world, x_offset_world, y_offset_world = cast(tuple[float, float, float, float], footprint)
        return math.hypot(width_world, height_world) * HALF_RATIO + math.hypot(x_offset_world, y_offset_world)
    return 0.0 if document.object_cells(placed.objectid) else None


def _measure_visual_cover(context: AgentContext, placed: ObjectInfo,
                          extents: dict[int, placement_tools.ModelExtent | None]) -> float | None:
    """How far a prop's model reaches from its position when it is tall and wide enough to be visual cover, else
    None."""
    name: str = context.provider.type_name(placed) or ""
    if context.game is None:
        return None
    if placed.type_crc not in extents:
        try:
            extents[placed.type_crc] = placement_tools.measure_model_extent(context.game.data, context.game.catalogue, name)
        except ValueError:
            # An unreadable model is unknown, not a reason to credit decorative cover.
            extents[placed.type_crc] = None
    extent: placement_tools.ModelExtent | None = extents[placed.type_crc]
    if extent is None:
        return None
    is_cover_sized: bool = (extent.size_z_world >= MIN_VISUAL_COVER_HEIGHT_WORLD
                            and min(extent.size_x_world, extent.size_y_world) >= MIN_VISUAL_COVER_WIDTH_WORLD)
    if not is_cover_sized:
        return None
    return (math.hypot(extent.size_x_world, extent.size_y_world) * HALF_RATIO
            + math.hypot(extent.centre_x_world, extent.centre_y_world))


def _iter_cover_candidates(context: AgentContext, extents: dict[int, placement_tools.ModelExtent | None]
                           ) -> Iterator[tuple[ObjectInfo, float, str]]:
    """Every object that could be cover: (object, reach from its position, evidence)."""
    non_capture_marker_ids: set[int] = {row.objectid for row in gameplay.marker_report(context.document, context.provider).rows
                                        if row.kind is not gameplay.Kind.CAPTURE}
    for placed in context.document.objects:
        # Starts, pads and other markers cannot make an empty bottleneck appear defended, but a capture
        # structure is a real building on the ground, so its footprint or model counts like any obstacle.
        if placed.objectid in non_capture_marker_ids:
            continue
        reach_world: float | None = measure_cover_reach_world(context.document, placed)
        evidence: str = "obstacle_footprint_or_occupancy"
        if reach_world is None:
            reach_world = _measure_visual_cover(context, placed, extents)
            evidence = VISUAL_ONLY_EVIDENCE
        if reach_world is not None:
            yield placed, reach_world, evidence


def _measure_cover_types(context: AgentContext, extents: dict[int, placement_tools.ModelExtent | None]
                         ) -> dict[str, CoverTypeSize]:
    """Every type of cover standing on the map, by name, with its widest reach."""
    sizes: dict[str, CoverTypeSize] = {}
    for placed, reach_world, evidence in _iter_cover_candidates(context, extents):
        name: str = context.provider.type_name(placed) or ""
        size: CoverTypeSize = sizes.setdefault(name, CoverTypeSize(reach_world=reach_world, evidence=evidence, count=0))
        size["reach_world"] = max(size["reach_world"], reach_world)
        size["count"] += 1
    return sizes


def _place_repair_types(document: MapDocument, cover_types: dict[str, CoverTypeSize], edge_point: np.ndarray,
                        outward: np.ndarray, slide: np.ndarray, decks: list[bridge_decks.BridgeDeck]
                        ) -> list[RepairCoverType]:
    """Up to MAX_REPAIR_COVER_TYPES of the map's cover types small enough for a bank, the commonest first, each at a
    point its reach (at least the repair offset) outward of edge_point, slid along slide to dry ground off every deck;
    a type with no such point is left out."""
    fitting: list[tuple[str, CoverTypeSize]] = sorted(
        ((name, size) for name, size in cover_types.items() if size["reach_world"] <= MAX_REPAIR_COVER_REACH_WORLD),
        key=lambda item: (-item[1]["count"], item[0]))
    placed_types: list[RepairCoverType] = []
    for name, size in fitting:
        start: np.ndarray = edge_point + outward * max(REPAIR_BANK_OFFSET_WORLD, size["reach_world"])
        point: np.ndarray | None = _find_repair_point(document, start, slide, decks)
        if point is None:
            continue
        placed_types.append({"type": name, "evidence": size["evidence"], "reach_world_units": round(size["reach_world"]),
                             "position_world_units": point.tolist()})
        if len(placed_types) == MAX_REPAIR_COVER_TYPES:
            break
    return placed_types


def describe_repair_types(placed_types: list[RepairCoverType]) -> str:
    """The repair instruction's sentence on what to place."""
    if not placed_types:
        return (f"No cover type on this map reaches under {MAX_REPAIR_COVER_REACH_WORLD:g} world units from its pivot: "
                "place a rock, rubble, log or wall that small at position_world_units.")
    return ("Place one of types at its own position_world_units: each stands its reach off the lane, so it does not "
            f"narrow the choke; {VISUAL_ONLY_EVIDENCE} types are seen, not obstacles.")


def _list_section_cover(context: AgentContext, section: ChokeSection,
                        extents: dict[int, placement_tools.ModelExtent | None],
                        bank_reach_world: dict[str, float]) -> list[CoverObject]:
    """Cover beside the section, out to each bank's reach from the centre line."""
    centre: np.ndarray = np.asarray(section["position_world_units"])
    tangent: np.ndarray = np.asarray(section["direction"])
    normal: np.ndarray = np.array([-tangent[1], tangent[0]])
    covers: list[CoverObject] = []
    for placed, reach_world, evidence in _iter_cover_candidates(context, extents):
        offset: np.ndarray = np.asarray(placed.position[:2]) - centre
        along_world: float = abs(float(offset @ tangent)) - reach_world
        lateral_world: float = abs(float(offset @ normal)) - reach_world
        bank: str = "left" if float(offset @ normal) >= 0 else "right"
        is_along_section: bool = along_world <= CHOKE_SECTION_HALF_LENGTH_WORLD_UNITS
        if is_along_section and lateral_world <= bank_reach_world[bank]:
            covers.append({"objectid": placed.objectid, "type": context.provider.type_name(placed),
                           "position_world_units": list(placed.position[:2]), "evidence": evidence, "bank": bank})
    return covers


def _list_deck_end_cover(context: AgentContext, deck: bridge_decks.BridgeDeck, end_points: dict[str, np.ndarray],
                         extents: dict[int, placement_tools.ModelExtent | None]) -> list[CoverObject]:
    """Cover off the deck beside each deck end: within the deck's half width plus the cover margin and the
    repair offset of the end's centre."""
    end_reach_world: float = deck.width_world * HALF_RATIO + REPAIR_BANK_OFFSET_WORLD + CHOKE_COVER_MARGIN_WORLD_UNITS
    covers: list[CoverObject] = []
    for placed, reach_world, evidence in _iter_cover_candidates(context, extents):
        position: np.ndarray = np.asarray(placed.position[:2], dtype=float)
        if bridge_decks.measure_deck_distance_world(deck, tuple(position)) == 0:
            continue
        for bank, end_point in end_points.items():
            if float(np.linalg.norm(position - end_point)) - reach_world <= end_reach_world:
                covers.append({"objectid": placed.objectid, "type": context.provider.type_name(placed),
                               "position_world_units": position.tolist(), "evidence": evidence, "bank": bank})
                break
    return covers


def _is_dry_ground_off_decks(document: MapDocument, point: np.ndarray, decks: list[bridge_decks.BridgeDeck]) -> bool:
    cell: np.ndarray = np.rint(point / balance.STEP).astype(int)
    rows: int
    columns: int
    rows, columns = document.passability.shape
    if not (0 <= cell[1] < rows and 0 <= cell[0] < columns):
        return False
    is_dry: bool = int(document.passability[cell[1], cell[0]]) != paths.WATER
    return is_dry and all(bridge_decks.measure_deck_distance_world(deck, tuple(point)) >= REPAIR_DECK_CLEARANCE_WORLD
                          for deck in decks)


def _find_repair_point(document: MapDocument, start: np.ndarray, outward: np.ndarray,
                       decks: list[bridge_decks.BridgeDeck]) -> np.ndarray | None:
    """The first point from start outward that is dry and clear of every deck; None within the search reach."""
    for step_world in np.arange(0.0, REPAIR_SEARCH_REACH_WORLD + REPAIR_SEARCH_STEP_WORLD, REPAIR_SEARCH_STEP_WORLD):
        point: np.ndarray = start + outward * step_world
        if _is_dry_ground_off_decks(document, point, decks):
            return point
    return None


def _find_section_deck(centre: np.ndarray, decks: list[bridge_decks.BridgeDeck]) -> bridge_decks.BridgeDeck | None:
    return next((deck for deck in decks if bridge_decks.measure_deck_distance_world(deck, tuple(centre)) == 0), None)


def _sample_planned_lane(points: tuple[tuple[float, float], ...]) -> np.ndarray:
    vertices: np.ndarray = np.asarray(points, dtype=float)
    arc: np.ndarray = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(vertices, axis=0), axis=1))]
    samples: np.ndarray = np.arange(0.0, arc[-1], PLANNED_LANE_SAMPLE_STEP_WORLD)
    return np.column_stack([np.interp(np.r_[samples, arc[-1]], arc, vertices[:, axis]) for axis in range(2)])


def _list_planned_lanes(document: MapDocument) -> list[tuple[str, np.ndarray]]:
    stored: StoredLayoutPlan | None = cast("StoredLayoutPlan | None", document._agent_layout_plan)
    if stored is None:
        return []
    return [(f"lane:{index}", _sample_planned_lane(route.points))
            for index, route in enumerate(route for route in stored.plan.routes if route.kind == "lane")]


def _describe_section(context: AgentContext, inputs: balance.BalanceInputs, section: ChokeSection,
                      extents: dict[int, placement_tools.ModelExtent | None]) -> SectionReport:
    centre: np.ndarray = np.asarray(section["position_world_units"])
    normal: np.ndarray = np.array([-section["direction"][1], section["direction"][0]])
    nearby: list[int] = [objectid for objectid, _, horizontal, vertical in inputs.targets
                        if np.linalg.norm(centre - [horizontal, vertical]) <= CHOKE_OBJECTIVE_RADIUS_WORLD_UNITS]
    decks: list[bridge_decks.BridgeDeck] = bridge_decks.find_recorded_decks(context.document)
    deck: bridge_decks.BridgeDeck | None = _find_section_deck(centre, decks)
    cover_types: dict[str, CoverTypeSize] = _measure_cover_types(context, extents)
    planned_repairs: list[CoverRepair] = (_plan_bank_repairs(context.document, section, decks, cover_types)
                                          if deck is None
                                          else _plan_deck_end_repairs(context.document, deck, decks, cover_types))
    repair_points: dict[str, np.ndarray] = {row["bank"]: np.asarray(row["position_world_units"])
                                            for row in planned_repairs}
    cover: list[CoverObject]
    if deck is None:
        # A bank counts cover out to its repair point: one slid off a deck stands farther out than the margin.
        bank_reach_world: dict[str, float] = {
            bank: max(section["width_world_units"] * HALF_RATIO + CHOKE_COVER_MARGIN_WORLD_UNITS,
                      float(abs((point - centre) @ normal)))
            for bank, point in repair_points.items()}
        cover = _list_section_cover(context, section, extents, bank_reach_world)
    else:
        cover = _list_deck_end_cover(context, deck, _locate_deck_ends(deck), extents)
    missing_banks: list[str] = [bank for bank in repair_points if not any(row["bank"] == bank for row in cover)]
    flags: list[str] = []
    if section["width_world_units"] >= SHIPPED_CHOKE_MEDIAN_WORLD_UNITS:
        flags.append("no_choke_below_shipped_median")
    if not cover:
        flags.append("choke_without_cover")
    elif missing_banks:
        flags.append("choke_bank_without_cover")
    repair: list[CoverRepair] = [row for row in planned_repairs if row["bank"] in missing_banks]
    return {**section, "objective_nearby": bool(nearby), "nearby_objectids": nearby,
            "cover_object_count": len(cover), "cover_objects": cover,
            "physical_cover_object_count": sum(row["evidence"] != VISUAL_ONLY_EVIDENCE for row in cover),
            "missing_cover_banks": missing_banks, "cover_repairs": repair, "design_flags": flags,
            "outside_shipped_width_range": section["width_world_units"] > SHIPPED_CHOKE_MAX_WORLD_UNITS}


def _plan_bank_repairs(document: MapDocument, section: ChokeSection, decks: list[bridge_decks.BridgeDeck],
                       cover_types: dict[str, CoverTypeSize]) -> list[CoverRepair]:
    """One repair point per bank, outside the section on dry ground off every bridge deck, with the cover types
    that fit there."""
    centre: np.ndarray = np.asarray(section["position_world_units"])
    normal: np.ndarray = np.array([-section["direction"][1], section["direction"][0]])
    repairs: list[CoverRepair] = []
    for bank, sign in (("left", 1), ("right", -1)):
        outward: np.ndarray = normal * sign
        edge_point: np.ndarray = centre + outward * section["width_world_units"] * HALF_RATIO
        start: np.ndarray = edge_point + outward * REPAIR_BANK_OFFSET_WORLD
        point: np.ndarray | None = _find_repair_point(document, start, outward, decks)
        placed_types: list[RepairCoverType] = _place_repair_types(document, cover_types, edge_point, outward,
                                                                   slide=outward, decks=decks)
        instruction: str = f"{describe_repair_types(placed_types)} Rerun choke_report."
        if point is None:
            point = start
            instruction = (f"No dry ground off a bridge deck within {REPAIR_SEARCH_REACH_WORLD:g} world units outward "
                           "of this bank; dress the nearest dry bank by hand. Rerun choke_report.")
        repairs.append({"bank": bank, "position_world_units": point.tolist(), "tool": "place_objects",
                        "instruction": instruction, "types": placed_types})
    return repairs


def _locate_deck_ends(deck: bridge_decks.BridgeDeck) -> dict[str, np.ndarray]:
    midpoint: np.ndarray = np.asarray(deck.midpoint, dtype=float)
    direction: np.ndarray = np.asarray(deck.direction, dtype=float)
    return {bank: midpoint + direction * sign * deck.span_world * HALF_RATIO
            for bank, sign in zip(DECK_END_BANKS, DECK_END_SIGNS)}


def _plan_deck_end_repairs(document: MapDocument, deck: bridge_decks.BridgeDeck, decks: list[bridge_decks.BridgeDeck],
                           cover_types: dict[str, CoverTypeSize]) -> list[CoverRepair]:
    """One repair point beside each deck end, off the approach road's line, slid away from the deck to dry ground,
    with the cover types that fit there."""
    direction: np.ndarray = np.asarray(deck.direction, dtype=float)
    normal: np.ndarray = np.array([-direction[1], direction[0]])
    repairs: list[CoverRepair] = []
    for (bank, end_point), sign in zip(_locate_deck_ends(deck).items(), DECK_END_SIGNS):
        edge_point: np.ndarray = end_point + normal * deck.width_world * HALF_RATIO
        start: np.ndarray = edge_point + normal * REPAIR_BANK_OFFSET_WORLD
        point: np.ndarray | None = _find_repair_point(document, start, direction * sign, decks)
        placed_types: list[RepairCoverType] = _place_repair_types(document, cover_types, edge_point, normal,
                                                                   direction * sign, decks)
        instruction: str = (f"This choke is bridge {deck.object_id}'s deck: its sides are the channel, not banks. "
                            f"{describe_repair_types(placed_types)} Keep it off the deck. Rerun choke_report.")
        if point is None:
            point = start
            instruction = (f"No dry ground off bridge {deck.object_id}'s deck within {REPAIR_SEARCH_REACH_WORLD:g} "
                           "world units of this deck end; dress the nearest dry bank by hand. Rerun choke_report.")
        repairs.append({"bank": bank, "position_world_units": point.tolist(), "tool": "place_objects",
                        "instruction": instruction, "types": placed_types})
    return repairs


def _list_blocked_lane_positions(mask: np.ndarray, path: np.ndarray) -> list[list[float]]:
    cells: np.ndarray = np.rint(path / balance.STEP).astype(int)
    bounds: np.ndarray = np.asarray(mask.shape[::-1])
    inside: np.ndarray = np.all((cells >= 0) & (cells < bounds), axis=1)
    safe: np.ndarray = np.clip(cells, 0, bounds - 1)
    open_samples: np.ndarray = inside & mask[safe[:, 1], safe[:, 0]]
    # Balance forbids cutting a diagonal corner, even when both sampled endpoints are open.
    diagonal: np.ndarray = np.all(np.diff(cells, axis=0) != 0, axis=1)
    open_samples[1:] &= ~diagonal | (mask[safe[:-1, 1], safe[1:, 0]] & mask[safe[1:, 1], safe[:-1, 0]])
    return path[~open_samples].tolist()


def _build_lane_mask(inputs: balance.BalanceInputs, first_id: int, second_id: int) -> np.ndarray:
    blockers: np.ndarray = inputs.block_count.copy()
    for objectid in (first_id, second_id):
        for column, row in inputs.own.get(objectid, ()):
            if 0 <= row < blockers.shape[0] and 0 <= column < blockers.shape[1]:
                blockers[row, column] -= 1
    return balance.crossable(inputs.passability, inputs.cls, blockers > 0)


def _walk_planned_lane(mask: np.ndarray, path: np.ndarray) -> np.ndarray | None:
    arc: np.ndarray = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    belt: paths.PathField | None = paths.path_field(path, arc, mask.shape, PLANNED_LANE_SEARCH_HALF_WIDTH_WORLD)
    if belt is None:
        return None
    corridor: np.ndarray = np.zeros_like(mask)
    corridor[belt.rows, belt.cols] = belt.inside & (belt.distance <= PLANNED_LANE_SEARCH_HALF_WIDTH_WORLD)
    corridor &= mask
    start: tuple[int, int] | None = balance.attach(corridor, *path[0])
    end: tuple[int, int] | None = balance.attach(corridor, *path[-1])
    if start is None or end is None:
        return None
    walked: balance.Search = balance.search(corridor, balance.flat(corridor, start),
                                             targets={0: balance.flat(corridor, end)})
    return walked.path(0)


def _describe_lane(context: AgentContext, inputs: balance.BalanceInputs, lane_mask: np.ndarray,
                   teams: tuple[int, int], lane_id: str, path: np.ndarray | None, is_planned: bool,
                   extents: dict[int, placement_tools.ModelExtent | None]) -> LaneReport:
    walked: np.ndarray | None = _walk_planned_lane(lane_mask, path) if is_planned and path is not None else path
    blocked_positions: list[list[float]] = (_list_blocked_lane_positions(lane_mask, path)
                                            if is_planned and path is not None and walked is None else [])
    measured: np.ndarray | None = path if walked is None else walked
    section: ChokeSection | None = None if measured is None else measure_lane_choke(lane_mask, measured)
    lane: LaneReport = {"class": inputs.cls, "teams": list(teams), "lane_id": lane_id,
        "source": "layout_plan" if is_planned else "shortest_path", "reachable": walked is not None,
        "width_world_units": None, "position_world_units": None}
    if section is not None:
        lane.update(_describe_section(context, inputs, section, extents))
    else:
        lane["design_flags"] = ["no_open_interior_section" if path is not None else "unreachable"]
    if is_planned and walked is None:
        lane["design_flags"].append("planned_lane_blocked")
        lane["instruction"] = "Inspect this planned lane's passability; it is not replaced by another route."
        lane["blocked_positions_world_units"] = blocked_positions
    return lane


def _group_planned_lanes(inputs: balance.BalanceInputs, planned: list[tuple[str, np.ndarray]]
                         ) -> dict[tuple[int, int], list[tuple[str, np.ndarray]]]:
    grouped: dict[tuple[int, int], list[tuple[str, np.ndarray]]] = {}
    positions: np.ndarray = np.asarray([(x_world, y_world) for _, _, x_world, y_world in inputs.starts])
    if not len(positions):
        return grouped
    for lane_id, path in planned:
        nearest: np.ndarray = np.argmin(np.linalg.norm(path[[0, -1], None, :] - positions, axis=-1), axis=1)
        teams: tuple[int, int] = tuple(sorted(inputs.starts[index][0] for index in nearest))
        grouped.setdefault(teams, []).append((lane_id, path))
    return grouped


def choke_report(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    if context.document.kind != "land":
        raise AgentToolError("choke_report requires a land map; use balance_report for space arrivals")
    lanes: list[LaneReport] = []
    extents: dict[int, placement_tools.ModelExtent | None] = {}
    for locomotor in LANE_CLASSES:
        if context.check_cancelled is not None:
            context.check_cancelled()
        inputs: balance.BalanceInputs = balance.prepare(context.document, context.provider, locomotor)
        if inputs.passability is None or inputs.block_count is None:
            raise AgentToolError("This land map has no readable passability grid; repair its terrain/passability before measuring chokes")
        planned_lanes: list[tuple[str, np.ndarray]] = _list_planned_lanes(context.document)
        shortest: dict[tuple[str, int, int], np.ndarray] = {} if planned_lanes else balance.run(inputs).paths
        grouped: dict[tuple[int, int], list[tuple[str, np.ndarray]]] = _group_planned_lanes(inputs, planned_lanes)
        mask: np.ndarray = balance.crossable(inputs.passability, locomotor, inputs.block_count > 0)
        for first, second in combinations(inputs.starts, 2):
            key: tuple[str, int, int] = ("start", first[0], second[0])
            teams: tuple[int, int] = (first[0], second[0])
            measured: list[tuple[str, np.ndarray | None]] = (list(grouped.get(teams, [])) if planned_lanes
                else [(f"shortest:{first[0]}:{second[0]}", shortest.get(key))])
            lane_mask: np.ndarray = _build_lane_mask(inputs, first[1], second[1]) if planned_lanes else mask
            for lane_id, path in measured:
                lanes.append(_describe_lane(context, inputs, lane_mask, teams, lane_id, path, bool(planned_lanes), extents))
    return ToolResult(f"Choke report: {len(lanes)} class-specific base lanes", {"lanes": lanes,
        "shipped_median_world_units": SHIPPED_CHOKE_MEDIAN_WORLD_UNITS,
        "shipped_min_world_units": SHIPPED_CHOKE_MIN_WORLD_UNITS,
        "shipped_max_world_units": SHIPPED_CHOKE_MAX_WORLD_UNITS,
        "objective_radius_world_units": CHOKE_OBJECTIVE_RADIUS_WORLD_UNITS,
        "measurement": f"Perpendicular passable-grid transects, excluding the first/last {CHOKE_ENDPOINT_MARGIN_WORLD_UNITS:g} world units. Every stored layout-plan lane per class, walked within {PLANNED_LANE_SEARCH_HALF_WIDTH_WORLD:g} world units of its control line to admit applied road bends and obstacle detours; shortest base-pair paths only when no plan exists. Cover distinguishes physical obstacle evidence from visible shipped rock/rubble/log/wall model bounds; neither proves engine projectile blocking."})


def measure_space_arrival(start: np.ndarray, end: np.ndarray, fields: np.ndarray) -> tuple[float, float]:
    length: float = float(np.linalg.norm(end - start))
    if not length or not len(fields):
        return length, 0.0
    direction: np.ndarray = (end - start) / length
    offsets: np.ndarray = fields - start
    along: np.ndarray = offsets @ direction
    perpendicular_squared: np.ndarray = np.sum(offsets * offsets, axis=1) - along * along
    half_chords: np.ndarray = np.sqrt(np.maximum(0.0, SPACE_FIELD_RADIUS_WORLD_UNITS ** 2 - perpendicular_squared))
    crossings: np.ndarray = np.maximum(0.0, np.minimum(length, along + half_chords) - np.maximum(0.0, along - half_chords))
    penalty: float = float(crossings.sum()) * SPACE_HAZARD_DENSITY_WEIGHT_RATIO
    return length + penalty, penalty


def space_balance_report(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    marker: gameplay.MarkerReport = gameplay.marker_report(context.document, context.provider)
    by_team_start: dict[int, tuple[int, int, float, float]] = {}
    for row in marker.rows:
        if row.kind is gameplay.Kind.START and row.team is not None:
            by_team_start.setdefault(row.team, (row.team, row.objectid, *row.position[:2]))
    starts: list[tuple[int, int, float, float]] = sorted(by_team_start.values())
    targets: list[tuple[int, gameplay.Kind, float, float]] = [(row.objectid, row.kind, *row.position[:2])
        for row in marker.rows if row.kind in (gameplay.Kind.PAD, gameplay.Kind.CAPTURE, gameplay.Kind.MINING)]
    field_positions: list[tuple[float, float]] = []
    for placed in context.document.objects:
        name: str = context.provider.type_name(placed) or ""
        if context.provider.xml is not None and reference._is_space_field(context.provider.xml, name):
            field_positions.append(placed.position[:2])
    field_centres: np.ndarray = np.asarray(field_positions, dtype=float).reshape(-1, 2)
    lanes: list[dict[str, object]] = []
    by_team: dict[int, list[float]] = {team: [] for team, *_ in starts}
    for team, _, horizontal, vertical in starts:
        for objectid, kind, target_x, target_y in targets:
            cost: float
            penalty: float
            cost, penalty = measure_space_arrival(np.array([horizontal, vertical]), np.array([target_x, target_y]), field_centres)
            by_team[team].append(cost)
            lanes.append({"team": team, "target_objectid": objectid, "kind": kind.value,
                          "straight_distance_world_units": cost - penalty, "hazard_penalty_world_units": penalty,
                          "arrival_cost_world_units": cost})
            if "speed" in arguments:
                lanes[-1]["arrival_seconds"] = cost / float(arguments["speed"])
    nearest: list[float] = [min(costs) for costs in by_team.values() if costs]
    # Per-target distances can be deliberately team-owned; fairness compares
    # each team's nearest objective, as the land balance nearest-pad column does.
    spread: float = (max(nearest) - min(nearest)) / float(np.mean(nearest)) if nearest and np.mean(nearest) else 0.0
    warnings: list[str] = []
    if not starts or not targets:
        warnings.append("No team bases or capture/build-pad targets to measure")
    if spread > SPACE_FAIRNESS_TOLERANCE_RATIO:
        warnings.append("Nearest-objective arrival spread exceeds the shipped space tolerance")
    return ToolResult("Space balance: straight-line arrivals with field-density penalty", {"report": {
        "mode": "space", "lanes": lanes, "field_object_count": len(field_positions),
        "nearest_objective_spread_ratio": spread, "fairness_tolerance_ratio": SPACE_FAIRNESS_TOLERANCE_RATIO,
        "warnings": warnings, "model": SPACE_MODEL_NOTE}})
