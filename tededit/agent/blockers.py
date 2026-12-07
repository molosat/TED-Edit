"""Land-map defects that stop play in game: a Team spawn marker inside or against its team's pre-built structure, or
on ground its squads cannot leave (ai_opening), a Team reinforcement point whose drop ring its own structures crowd, a
Team base without a Team reinforcement point, a contestable pad under a Team structure or beyond infantry ground, a
team whose spawns reach no neutral reinforcement point or free mineral pad, a bridge deck without ground at its walk
height, and any object on a deck or whose model reaches over it (deck_intrusions).
check_map lists them as errors, require_save_review refuses to save over them, and the edit guard that
register_blocker_guard registers (called once from tededit.agent) refuses a mutating tool that introduces one, except
the build-order rules: a base marker comes before its Team point, and neutral points and bridges before the paths that
join them to the spawns, while a map is built.
It edits nothing: the agent decides how to fix the map."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from tededit import balance, gameplay, slope_rule
from tededit.agent.authoring import sites

from . import ai_opening, bridge_decks, deck_intrusions, tools_terrain
from .registry import AgentContext, AgentToolError, EditGuard, register_edit_guard
from .tools_objects import is_deck_dressing

BlockerKey = tuple[str, tuple[int, ...]]
RULE_SPAWN_IN_STRUCTURE = "spawn_inside_structure"
RULE_DECK_GROUND = "bridge_deck_ground"
RULE_DRESSING_ON_DECK = "dressing_on_bridge_deck"
RULE_OBJECT_ON_DECK = "object_on_bridge_deck"
RULE_TEAM_DROP_RING_CROWDED = "team_drop_ring_crowded"
RULE_TEAM_WITHOUT_POINT = "team_without_reinforcement_point"
RULE_SPAWN_OFF_GROUND = "spawn_off_crossable_ground"
RULE_PAD_BLOCKED = "pad_blocked"
RULE_AI_OPENING = "ai_opening_unreachable"
RULE_TITLES: dict[str, str] = {RULE_SPAWN_IN_STRUCTURE: "Spawn marker inside a structure",
                               RULE_DECK_GROUND: "Bridge deck without ground",
                               RULE_DRESSING_ON_DECK: "Dressing on a bridge deck",
                               RULE_OBJECT_ON_DECK: "Object over a bridge deck",
                               RULE_TEAM_DROP_RING_CROWDED: "Reinforcement drop ring crowded by structures",
                               RULE_TEAM_WITHOUT_POINT: "Team base without a reinforcement point",
                               RULE_SPAWN_OFF_GROUND: "Spawn marker off crossable ground",
                               RULE_PAD_BLOCKED: "Contestable pad blocked",
                               RULE_AI_OPENING: "AI opening unreachable"}
BLOCKER_GUARD_NAME = "land_playability_blockers"
BLOCKER_CONFIDENCE = ("OBSERVED in game (starting squads stuck in structure doorways, units walking under a "
                      "desert deck, trees through a forest deck; canopy trees, rock spires and sandbags over "
                      "decks, and bought units that could not be dropped round a Team reinforcement point inside "
                      "the base; a Team base without a Team reinforcement point, unit cap 0/0 and no drop until a "
                      "neutral point was captured; three Team_01 spawn markers on a Steep knoll and its "
                      "mineral pad under its Barracks, and the AI never left its base on Easy or Hard, cause inferred "
                      "from map data and the stock AI scripts)")
DECK_REMEDY = ("Keep terrain and passability edits off the deck footprint, or delete the bridge and place_bridge it "
               "again after the edit; edit_objects move drops a bridge's deck off its causeway.")
SPAWN_REMEDY = (f"Keep each spawn marker at least {sites.MIN_SPAWN_STRUCTURE_CLEARANCE_WORLD:g} world units outside "
                "its team's structure footprints: move the marker or the structure.")
DROP_RING_REMEDY = (f"Move the Team reinforcement point marker out of the structure cluster to open, Clear ground at "
                    f"the base edge facing the field, at least {sites.MIN_TEAM_DROP_STRUCTURE_CLEARANCE_WORLD:g} world "
                    "units from every structure footprint, where shipped maps stand it (their spawn markers stand "
                    "round it).")
SPAWN_GROUND_REMEDY = ("Move the spawn marker to open Clear ground at its base's edge, beside the team's other spawn "
                       "markers, joined to the base and the field by vehicle ground.")
PAD_REMEDY = ("Move the pad (or the structure) so no Team structure footprint covers it, onto ground with Clear or "
              "InfantryOnly passability within reach.")
OPENING_REMEDY = ("The stock skirmish AI sends all its starting infantry to a neutral reinforcement point before it "
                  "builds anything, and needs a free mineral pad next: join the spawns to one of each by ground, a "
                  "bridge or a ramp, or move the markers.")
MISSING_POINT_REMEDY = ("build_base_site places the team's point on open base-edge ground; or place_marker kind "
                        "reinforcement with the team as player, on open Clear ground at the base edge facing the field.")


@dataclass(frozen=True)
class Blocker:
    rule: str
    # Identity across edits, so the guard refuses only blockers a tool introduced: the (spawn, structure) ids, the
    # deck's bridge id, or the (deck, dressing) ids.
    key: BlockerKey
    message: str
    object_ids: tuple[int, ...]
    position: tuple[float, float]


def find_blockers(context: AgentContext, *, include_unrecorded_bridges: bool,
                  require_neutral_points: bool = False) -> list[Blocker]:
    """Every blocker on a land map but the build-order ones (_find_finished_map_blockers adds them). Recorded decks
    come from place_bridge; include_unrecorded_bridges also measures other BRIDGE-named objects from their models
    (slower: one model read per type). require_neutral_points also holds each spawn marker to a neutral point's
    vehicle ground."""
    document: Any = context.document
    if document.kind != "land" or document.heights is None:
        return []
    blockers: list[Blocker] = [_describe_blocked_spawn(blocked)
                               for blocked in sites.find_blocked_spawns(document, context.provider)]
    blockers += [_describe_crowded_drop_ring(ring) for ring in sites.measure_team_drop_rings(document, context.provider)
                 if ring.is_crowded]
    places: ai_opening.OpeningPlaces = ai_opening.read_opening_places(document, context.provider)
    blockers += [_describe_stranded_spawn(stranded) for stranded in ai_opening.find_stranded_spawns(
        document, places, require_neutral_point=require_neutral_points)]
    blockers += [_describe_blocked_pad(pad) for pad in ai_opening.find_blocked_pads(document, context.provider, places)]
    decks: list[bridge_decks.BridgeDeck] = bridge_decks.find_recorded_decks(document)
    if include_unrecorded_bridges:
        decks += _find_unrecorded_decks(context)
    for deck in decks:
        problem: str | None = bridge_decks.describe_deck_ground_problem(bridge_decks.measure_deck_ground(document, deck))
        if problem is not None:
            blockers.append(Blocker(RULE_DECK_GROUND, (RULE_DECK_GROUND, (deck.object_id,)),
                                    f"Bridge {deck.object_id} at ({deck.midpoint[0]:.0f}, {deck.midpoint[1]:.0f}): "
                                    f"{problem}. {DECK_REMEDY}", (deck.object_id,), deck.midpoint))
        blockers += _find_objects_on_deck(context, deck)
    return blockers


def _find_teams_without_point(context: AgentContext) -> list[Blocker]:
    """Each Team base marker whose team has no Team reinforcement point (gameplay.find_team_reinforcement_gaps)."""
    document: Any = context.document
    if document.kind != "land":
        return []
    report: gameplay.MarkerReport = gameplay.marker_report(document, context.provider)
    positions: dict[int, tuple[float, float]] = {row.objectid: (float(row.position[0]), float(row.position[1]))
                                                 for row in report.rows}
    return [Blocker(RULE_TEAM_WITHOUT_POINT, (RULE_TEAM_WITHOUT_POINT, warning.objectids),
                    f"{warning.message}. {MISSING_POINT_REMEDY}", warning.objectids, positions[warning.objectids[0]])
            for warning in gameplay.find_team_reinforcement_gaps(report)]


def _find_cut_openings(context: AgentContext) -> list[Blocker]:
    document: Any = context.document
    if document.kind != "land" or document.heights is None:
        return []
    places: ai_opening.OpeningPlaces = ai_opening.read_opening_places(document, context.provider)
    blocked_pad_ids: frozenset[int] = frozenset(
        pad.pad_id for pad in ai_opening.find_blocked_pads(document, context.provider, places))
    return [_describe_cut_opening(cut)
            for cut in ai_opening.find_cut_openings(document, places, blocked_pad_ids)]


def _find_finished_map_blockers(context: AgentContext) -> list[Blocker]:
    """Every blocker, the build-order rules included: the edit guard leaves those out because a base marker comes
    before its Team point, and neutral points and bridges before the paths that join them to the spawns."""
    return (find_blockers(context, include_unrecorded_bridges=True, require_neutral_points=True)
            + _find_teams_without_point(context) + _find_cut_openings(context))


def _describe_blocked_spawn(blocked: sites.BlockedSpawn) -> Blocker:
    where: str = ("inside" if blocked.clearance_world == 0
                  else f"{blocked.clearance_world:.0f} world units from")
    return Blocker(RULE_SPAWN_IN_STRUCTURE, (RULE_SPAWN_IN_STRUCTURE, (blocked.spawn_id, blocked.structure_id)),
                   f"Team_{blocked.team:02d} spawn marker {blocked.spawn_id} at ({blocked.spawn_position[0]:.0f}, "
                   f"{blocked.spawn_position[1]:.0f}) stands {where} the pre-built {blocked.structure_kind} footprint "
                   f"(object {blocked.structure_id}); its starting squads would stand stuck in the building. "
                   f"{SPAWN_REMEDY}", (blocked.spawn_id, blocked.structure_id), blocked.spawn_position)


def _describe_stranded_spawn(stranded: ai_opening.StrandedSpawn) -> Blocker:
    problems: list[str] = []
    if stranded.ground_code != slope_rule.CLEAR:
        problems.append(f"stands on {ai_opening.describe_ground_code(stranded.ground_code)} ground (not Clear)")
    if stranded.is_cut_from_base:
        problems.append("is not joined to its team's base marker by vehicle ground")
    if stranded.is_cut_from_points:
        problems.append("is not joined to any neutral reinforcement point by vehicle ground")
    return Blocker(RULE_SPAWN_OFF_GROUND, (RULE_SPAWN_OFF_GROUND, (stranded.spawn_id,)),
                   f"Team_{stranded.team:02d} spawn marker {stranded.spawn_id} at ({stranded.position[0]:.0f}, "
                   f"{stranded.position[1]:.0f}) {' and '.join(problems)}; its starting squads could not leave, and "
                   f"the AI's opening order waits for every squad. {SPAWN_GROUND_REMEDY}",
                   (stranded.spawn_id,), stranded.position)


def _describe_blocked_pad(pad: ai_opening.BlockedPad) -> Blocker:
    problems: list[str] = []
    if pad.covering_team is not None:
        problems.append(f"lies under a Team_{pad.covering_team:02d} structure footprint")
    if not pad.has_infantry_ground:
        problems.append(f"has no infantry-crossable ground within {balance.ATTACH_RADIUS:g} world units")
    return Blocker(RULE_PAD_BLOCKED, (RULE_PAD_BLOCKED, (pad.pad_id,)),
                   f"{pad.name} {pad.pad_id} at ({pad.position[0]:.0f}, {pad.position[1]:.0f}) "
                   f"{' and '.join(problems)}; no player can take or build on it. {PAD_REMEDY}",
                   (pad.pad_id,), pad.position)


def _describe_cut_opening(cut: ai_opening.CutOpening) -> Blocker:
    missing: list[str] = []
    if not cut.reaches_neutral_point:
        missing.append("a neutral reinforcement point")
    if not cut.reaches_mineral_pad:
        missing.append(f"a free {ai_opening.MINERAL_PAD_NAME}")
    return Blocker(RULE_AI_OPENING, (RULE_AI_OPENING, cut.spawn_ids),
                   f"Team_{cut.team:02d}'s spawn markers ({', '.join(str(spawn_id) for spawn_id in cut.spawn_ids)}) "
                   f"cannot reach {' or '.join(missing)} on foot. {OPENING_REMEDY}", cut.spawn_ids,
                   cut.position)


def _describe_crowded_drop_ring(ring: sites.TeamDropRing) -> Blocker:
    return Blocker(RULE_TEAM_DROP_RING_CROWDED, (RULE_TEAM_DROP_RING_CROWDED, (ring.point_id,)),
                   f"Team_{ring.team:02d} reinforcement point {ring.point_id} at ({ring.position[0]:.0f}, "
                   f"{ring.position[1]:.0f}) stands {ring.structure_clearance_world:.0f} world units from its team's "
                   f"structures, and only {ring.free_share_ratio:.0%} of its {sites.TEAM_DROP_RADIUS_WORLD:g}-unit drop "
                   f"ring is Clear ground outside them (shipped maps: at least "
                   f"{sites.MIN_TEAM_DROP_FREE_SHARE_RATIO:.0%}); bought units are dropped only inside that ring, so "
                   f"they would wait in the reinforcement palette. {DROP_RING_REMEDY}",
                   (ring.point_id,), ring.position)


def _find_unrecorded_decks(context: AgentContext) -> list[bridge_decks.BridgeDeck]:
    if context.game is None:
        return []
    recorded_ids: frozenset[int] = bridge_decks.list_recorded_bridge_ids(context.document)
    shapes: dict[str, bridge_decks.DeckShape | None] = {}
    decks: list[bridge_decks.BridgeDeck] = []
    for placed in context.document.objects:
        name: str = context.provider.type_name(placed).upper()
        if "BRIDGE" not in name or placed.objectid in recorded_ids:
            continue
        if name not in shapes:
            shapes[name] = _measure_walkable_shape(context, name)
        shape: bridge_decks.DeckShape | None = shapes[name]
        if shape is not None:
            decks.append(bridge_decks.locate_deck(placed.objectid, placed.position, placed.rotation[2], shape))
    return decks


def _measure_walkable_shape(context: AgentContext, name: str) -> bridge_decks.DeckShape | None:
    try:
        return tools_terrain.measure_bridge_deck_shape(context, name)
    except AgentToolError:
        # An arch, an obstacle or an unreadable model has no walkable deck to check; place_bridge refuses those types.
        return None


def _find_objects_on_deck(context: AgentContext, deck: bridge_decks.BridgeDeck) -> list[Blocker]:
    """Dressing standing on the deck (its model unread or not), and every object whose model reaches over it."""
    blockers: list[Blocker] = []
    reported_ids: set[int] = set()
    objects: list[Any] = list(context.document.objects)
    pivots: np.ndarray = np.array([placed.position[:2] for placed in objects], dtype=np.float64).reshape(-1, 2)
    for index in np.flatnonzero(bridge_decks.measure_deck_distances_world(deck, pivots) == 0):
        placed: Any = objects[index]
        name: str = context.provider.type_name(placed)
        if not is_deck_dressing(name):
            continue
        reported_ids.add(placed.objectid)
        blockers.append(Blocker(RULE_DRESSING_ON_DECK, (RULE_DRESSING_ON_DECK, (deck.object_id, placed.objectid)),
                                f"{name} {placed.objectid} stands on bridge {deck.object_id}'s deck at "
                                f"({placed.position[0]:.0f}, {placed.position[1]:.0f}) and shows through it; delete "
                                "it or keep dressing off bridge decks.", (placed.objectid, deck.object_id),
                                (float(placed.position[0]), float(placed.position[1]))))
    for intrusion in deck_intrusions.find_deck_intrusions(context, deck):
        if intrusion.object_id in reported_ids:
            continue
        rule: str = RULE_DRESSING_ON_DECK if is_deck_dressing(intrusion.type_name) else RULE_OBJECT_ON_DECK
        blockers.append(Blocker(rule, (rule, (deck.object_id, intrusion.object_id)),
                                f"{intrusion.type_name} {intrusion.object_id} at ({intrusion.position[0]:.0f}, "
                                f"{intrusion.position[1]:.0f}) reaches {intrusion.height_above_deck_world:.0f} world "
                                f"units over bridge {deck.object_id}'s deck and shows through it; delete or move it "
                                "until its model clears the deck.", (intrusion.object_id, deck.object_id),
                                intrusion.position))
    return blockers


def list_blocker_findings(context: AgentContext) -> list[dict[str, object]]:
    """check_map's error rows for every blocker, unrecorded bridges included."""
    return [{"rule": blocker.rule, "title": RULE_TITLES[blocker.rule], "severity": "error",
             "confidence": BLOCKER_CONFIDENCE, "message": blocker.message, "objectids": list(blocker.object_ids),
             "position": [float(value) for value in blocker.position]}
            for blocker in _find_finished_map_blockers(context)]


def refuse_saving_over_blockers(context: AgentContext) -> None:
    blockers: list[Blocker] = _find_finished_map_blockers(context)
    if blockers:
        raise AgentToolError(f"Not saved: {len(blockers)} defects would stop play in game. "
                             + " ".join(blocker.message for blocker in blockers))


def _capture_blocker_keys(context: AgentContext) -> frozenset[BlockerKey]:
    # Recorded decks only: measuring every bridge model before and after each tool would slow every edit.
    return frozenset(blocker.key for blocker in find_blockers(context, include_unrecorded_bridges=False))


def _refuse_new_blockers(context: AgentContext, captured: object) -> None:
    before: frozenset[BlockerKey] = cast(frozenset[BlockerKey], captured)
    introduced: list[Blocker] = [blocker for blocker in find_blockers(context, include_unrecorded_bridges=False)
                                 if blocker.key not in before]
    if introduced:
        raise AgentToolError("Refused, the edit was rolled back: " + " ".join(blocker.message for blocker in introduced))


def register_blocker_guard() -> None:
    register_edit_guard(EditGuard(BLOCKER_GUARD_NAME, _capture_blocker_keys, _refuse_new_blockers))
