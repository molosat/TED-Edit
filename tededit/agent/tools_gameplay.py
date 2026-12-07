"""Qt-free gameplay, symmetry and playability tools; register_gameplay_tools owns registration. playability_report
opens the reference map and remembers its gates for record_review; the measurements live in playability."""
from __future__ import annotations

from collections import Counter
import json
from dataclasses import asdict, replace
from typing import Any, cast
from weakref import WeakKeyDictionary

import numpy as np

from tededit import (
    balance,
    fields,
    gameplay,
    headless,
    shaping,
    sidecar,
    slope_map,
    slope_rule,
    symmetry,
)
from tededit.document import MapDocument, MirrorResult
from tededit.agent.authoring.structure_facing import is_structure_type, resolve_placement_heading
from tededit.templates import BROWSER_SOURCE_PREFERENCE, TemplateChoice

from .layer_profiles import read_document_role
from . import marker_inset, playability, reference, tools_reference
from .catalogue_match import closest_types
from .registry import AgentContext, AgentToolError, ToolSpec, register
from .results import ToolResult, json_value
from .tools_frame import read_frame_footprint
from .tools_relief import _open_named_reference
from .tools_review import remember_gates
from .tools_terrain import open_planet_reference

POSITION_COORDINATES = 2
MAX_POSITION_COORDINATES = 3
MAX_PLAYER_INDEX = 99
MAX_SEAM_VERTICES = 16
SYMMETRY_SIDECAR_KEY = "symmetry_mode"
# Shipped bounds sit on terrain vertices, so one cell step is the smallest real departure from the reference's inset.
PLAYABLE_INSET_TOLERANCE_WORLD = shaping.CELL
# Opening a shipped map cannot join the tool's single undo entry (document.SCRIPT_REFUSAL), so set_playable_bounds'
# prepare hook reads the reference inset before the undo step opens and the tool pops it here; never serialized.
_PREPARED_REFERENCE_INSETS: WeakKeyDictionary[MapDocument, tuple[str, reference.PlayableInset] | None] = (
    WeakKeyDictionary())
# place_marker's prepare hook reads the planet reference's capture type the same way (None: no game, no planet map, or
# no capture type on it this game defines) and the tool pops it here; never serialized.
_PREPARED_CAPTURE_TYPES: WeakKeyDictionary[MapDocument, str | None] = WeakKeyDictionary()
# plan_markers' reinforcement points are neutral; kind reinforcement places a Team-owned point, which an earlier run agents used
# for neutral sites and then retyped, leaving no team its own point.
NEUTRAL_REINFORCEMENT_KIND = "neutral_reinforcement"
NEUTRAL_REINFORCEMENT_TYPE_NAME = "Reinforcement_Point"
# Land skirmish maps also carry team spawn markers (gameplay.TEAM_SPAWN_TYPE_NAME) round each base;
# an earlier run agents placed them with place_objects because place_marker refused the kind on land.
LAND_SPAWN_KIND: gameplay.Kind = gameplay.Kind.SPAWN


def list_marker_kinds(map_kind: str) -> tuple[gameplay.Kind, ...]:
    """The kinds place_marker places on a map of map_kind: gameplay's kinds, and a team spawn marker on land."""
    kinds: tuple[gameplay.Kind, ...] = gameplay.kinds_for(map_kind)
    return kinds if LAND_SPAWN_KIND in kinds else (*kinds, LAND_SPAWN_KIND)


def refuse_spawn_on_closed_vertex(document: MapDocument, position: list[float]) -> None:
    """AgentToolError when the vertex nearest a land spawn marker is not crossable: starting squads appear on the
    marker itself, and Check map's C6 warns about such a spawn rather than attaching it to open ground nearby."""
    assert document.passability is not None, "an editable land map has a passability plane"
    open_codes: np.ndarray = balance.crossable(document.passability, balance.DEFAULT_CLASS)
    col: int = round(position[0] / balance.STEP)
    row: int = round(position[1] / balance.STEP)
    is_inside: bool = 0 <= row < open_codes.shape[0] and 0 <= col < open_codes.shape[1]
    if is_inside and open_codes[row, col]:
        return
    raise AgentToolError(f"A spawn marker at {position[:POSITION_COORDINATES]} stands on ground its squads cannot "
                         f"cross ({balance.class_label(balance.DEFAULT_CLASS)}); move it onto Clear ground round "
                         "the base")


def place_marker(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    kind: str = cast(str, arguments["kind"])
    player: int = cast(int, arguments.get("player", 0))
    requested_kind: str = kind
    # The agent's team kind is the base position marker (Kind.START); Kind.TEAM is the build pad position marker.
    if kind == "team":
        kind = gameplay.Kind.START.value
    elif kind == "buildpad_position":
        kind = gameplay.Kind.TEAM.value
    is_neutral_reinforcement: bool = kind == NEUTRAL_REINFORCEMENT_KIND
    if is_neutral_reinforcement:
        kind = gameplay.Kind.REINFORCEMENT.value
    valid_kinds: tuple[gameplay.Kind, ...] = list_marker_kinds(context.document.kind)
    if kind not in valid_kinds:
        raise AgentToolError(f"Marker kind {kind!r} is not valid for {context.document.kind} maps; "
                             f"valid kinds: {', '.join(valid.value for valid in valid_kinds)}")
    reference_capture_type: str | None = _PREPARED_CAPTURE_TYPES.pop(context.document, None)
    name: str
    if is_neutral_reinforcement:
        name = NEUTRAL_REINFORCEMENT_TYPE_NAME
    elif kind == gameplay.Kind.CAPTURE and reference_capture_type is not None:
        name = reference_capture_type
    else:
        try:
            name = gameplay.marker_type_name(context.provider, context.document.kind, kind, player)
        except ValueError as error:
            raise AgentToolError(str(error)) from error
    if "type" in arguments:
        name = str(arguments["type"])
        is_matching_team_structure: bool = (requested_kind == "team"
                                            and name.upper().startswith(f"TEAM_{player:02d}_")
                                            and is_structure_type(name))
        if not is_matching_team_structure:
            raise AgentToolError("A structure marker type requires kind=team and a Team_NN structure matching player")
    matches: list[TemplateChoice] = [choice for choice in context.provider.choices()
                                     if choice.name.casefold() == name.casefold()]
    if not matches:
        closest: list[str] = closest_types(context.provider, name)
        suffix: str = "; closest types: " + ", ".join(closest) if closest else "; the catalogue is empty"
        if kind == gameplay.Kind.START:
            raise AgentToolError(
                f"Unknown object type {name!r}{suffix}. FoC land skirmish uses two team bases "
                "(Team_00 and Team_01), including 4, 6 and 8 player maps: players share their team base. "
                f"Place {gameplay.TEAM_SPAWN_TYPE_NAME} objects for extra players with place_marker kind spawn; "
                "read reference_profile gameplay_layout for starts and spawn counts.")
        raise AgentToolError(f"Unknown object type {name!r}{suffix}")
    choice: TemplateChoice = min(matches, key=lambda candidate: BROWSER_SOURCE_PREFERENCE.index(candidate.source))
    position: list[float] = cast(list[float], arguments["position"])
    if kind == LAND_SPAWN_KIND and context.document.kind == "land":
        refuse_spawn_on_closed_vertex(context.document, position)
    object_ids: list[int] = context.document.place_objects(
        context.provider, choice, [tuple(position[:POSITION_COORDINATES])],
        heading=resolve_placement_heading(context.document, context.provider, choice.name, (position[0], position[1]),
                                          explicit_heading=cast(float | None, arguments.get("heading"))),
        z=position[-1] if len(position) == MAX_POSITION_COORDINATES else None)
    result_data: dict[str, object] = {"ids": object_ids, "type": choice.name}
    warnings: list[str] = marker_inset.list_moved_marker_warnings(context, set(object_ids))
    if warnings:
        result_data["warnings"] = warnings
    return ToolResult(f"Placed {requested_kind} marker {choice.name}", result_data)


def gameplay_report(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    report: gameplay.MarkerReport = gameplay.marker_report(context.document, context.provider)
    starts: tuple[gameplay.StartMarkers, ...] = gameplay.start_markers(context.document, report.factions)
    return ToolResult(f"{len(report.rows)} gameplay markers, {len(starts)} starts", {
        "report": json_value(asdict(report)), "starts": [json_value(asdict(start)) for start in starts]})


def set_playable_bounds(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    rect: list[list[float]] = cast(list[list[float]], arguments["rect"])
    changed: bool = context.document.set_playable_bounds(tuple(tuple(corner) for corner in rect))
    result: ToolResult = ToolResult("Updated playable bounds" if changed else "Playable bounds unchanged",
                                    {"changed": changed})
    # Judged even when nothing changed: resending the same off-reference rectangle still leaves it off the reference.
    warnings: list[str] = _list_inset_warnings(context.document,
                                               _PREPARED_REFERENCE_INSETS.pop(context.document, None))
    # Only land maps carry a frame_map frame; a space map has no heights to hold one.
    if changed and context.document.kind == "land" and read_frame_footprint(context.document).any():
        # bounds widened after the frame brought a held scarp just outside the old bound onto the
        # new one, where find_regular_shapes counts it; only a rebuilt frame moves that ground.
        warnings.append("A frame_map frame was built for the previous bounds, and relief tools hold its footprint; "
                        "call frame_map again so the frame and its border fill meet the play ground at the new bounds")
    if not warnings:
        return result
    return replace(result, data={**result.data, "warnings": warnings})


def _read_reference_inset(context: AgentContext,
                          arguments: dict[str, object]) -> tuple[str, reference.PlayableInset] | None:
    """The reference map's path and playable inset: reference_map if named, else the planet's shipped skirmish map
    nearest in size (_open_playability_reference); None with no game, no planet or unset reference bounds."""
    if context.document.kind != "land":
        return None
    found: tuple[str, MapDocument] | None = _open_playability_reference(context, arguments)
    if found is None or context.game is None:
        return None
    stock: headless.Game = reference.stock_context(context.game)
    inset: reference.PlayableInset | None = tools_reference.read_playable_inset_world(stock, *found)
    return (found[0], inset) if inset is not None else None


def read_reference_capture_type(context: AgentContext) -> str | None:
    """The capture type the planet's shipped skirmish map uses most (ties by name) among those this game defines; None
    without one. an earlier Hoth test's captures stood as the catalogue's first CAPTURE_POINT type (a capturable turret) where
    shipped Hoth has a mercenary outfitter."""
    # No reference_map argument: the planet's own skirmish map nearest this map's size.
    found: tuple[str, MapDocument] | None = _open_playability_reference(context, {})
    if found is None:
        return None
    reference_document: MapDocument = found[1]
    defined_names: set[str] = {choice.name.casefold() for choice in context.provider.choices()}
    counts: Counter[str] = Counter(row.name for row in gameplay.marker_report(reference_document, context.provider).rows
                                   if row.kind is gameplay.Kind.CAPTURE and row.name.casefold() in defined_names)
    return min(counts, key=lambda name: (-counts[name], name)) if counts else None


def _prepare_place_marker(context: AgentContext, arguments: dict[str, object]) -> None:
    marker_inset.prepare_marker_inset(context, arguments)
    if arguments.get("kind") == gameplay.Kind.CAPTURE and context.document.kind == "land":
        _PREPARED_CAPTURE_TYPES[context.document] = read_reference_capture_type(context)


def _prepare_set_playable_bounds(context: AgentContext, arguments: dict[str, object]) -> None:
    _PREPARED_REFERENCE_INSETS[context.document] = _read_reference_inset(context, arguments)


def _list_inset_warnings(document: MapDocument, found: tuple[str, reference.PlayableInset] | None) -> list[str]:
    """A warning when any side of the bounds sits more than PLAYABLE_INSET_TOLERANCE_WORLD from the reference's
    playable inset on that side (found: its path and inset), naming the reference rectangle at this map's size."""
    session_inset: reference.PlayableInset | None = reference.measure_playable_inset_world(document)
    if found is None or session_inset is None:
        return []
    reference_path: str
    reference_inset: reference.PlayableInset
    reference_path, reference_inset = found
    reference_sides: dict[str, float] = asdict(reference_inset)
    departures: list[str] = [f"{side} {value:g} vs {reference_sides[side]:g}"
                             for side, value in asdict(session_inset).items()
                             if abs(value - reference_sides[side]) > PLAYABLE_INSET_TOLERANCE_WORLD]
    if not departures:
        return []
    map_min_x: float
    map_max_x: float
    map_min_y: float
    map_max_y: float
    map_min_x, map_max_x, map_min_y, map_max_y = document.placement_bounds()
    matching_rect: list[list[float]] = [[map_min_x + reference_inset.min_x, map_min_y + reference_inset.min_y],
                                        [map_max_x - reference_inset.max_x, map_max_y - reference_inset.max_y]]
    return [f"Playable inset departs from {reference_path}'s playable_inset_world by more than "
            f"{PLAYABLE_INSET_TOLERANCE_WORLD:g} world units: {', '.join(departures)}; "
            f"set_playable_bounds(rect={json.dumps(matching_rect)}) matches the reference inset on every side"]


def generate_ai_zones(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    try:
        results: tuple[Any, ...] = context.document.generate_zones(preserve=cast(bool, arguments.get("preserve", True)))
    except ValueError as error:
        message: str = str(error)
        if "playable box" in message or "cell window" in message:
            message += ("; call set_playable_bounds(rect=[[min_x, min_y], [max_x, max_y]]) "
                        "with a valid rectangle in world units, then retry generate_ai_zones")
        raise AgentToolError(message) from error
    guards: tuple[str, ...] = tuple(dict.fromkeys(guard for result in results for guard in result.guards))
    warnings: list[str] = []
    if guards:
        warnings.append("Petroglyph's editor would crash on this map. "
                        f"Crash guards: {', '.join(guards)}. TED-Edit applied safe fallbacks.")
    count: int = len(context.document.zones or ())
    return ToolResult(f"Generated {count} AI zones", {"zone_count": count, "guards": list(guards), "warnings": warnings})


def mirror_half(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    def reset_seam_slopes_then_check_cancelled() -> None:
        # The target half copies its codes exactly with its heights; only the blended seam band has new heights.
        document: MapDocument = context.document
        band: np.ndarray = symmetry.seam_band(cast(str, arguments["mode"]), cast(str, arguments["source"]),
                                               document.width, document.height, cast(int, arguments.get("seam", 0)))
        if document.passability is not None and band.any():
            band_rows: np.ndarray
            band_cols: np.ndarray
            band_rows, band_cols = np.nonzero(band)
            rows: slice = slice(int(band_rows.min()), int(band_rows.max()) + 1)
            cols: slice = slice(int(band_cols.min()), int(band_cols.max()) + 1)
            reset: np.ndarray = slope_rule.reset_region(document.passability, document.heights, rows, cols)
            codes: np.ndarray = np.where(band[rows, cols], reset, document.passability[rows, cols])
            document._apply_plane("passability", rows, cols, codes, label="Mirror map")
        if context.check_cancelled is not None:
            context.check_cancelled()

    result: MirrorResult = context.document.mirror_half(cast(str, arguments["mode"]), cast(str, arguments["source"]),
                                        cast(int, arguments.get("seam", 0)),
                                        cast(bool, arguments.get("renumber", True)), context.provider,
                                        before_commit=reset_seam_slopes_then_check_cancelled)
    return ToolResult(f"Mirrored map half: {result.copied} objects copied", cast(dict[str, object], json_value(asdict(result))))


def stored_symmetry_mode(context: AgentContext) -> str:
    encoded: str = dict(context.document.sidecar.extra).get(SYMMETRY_SIDECAR_KEY, json.dumps("Off"))
    try:
        mode: object = json.loads(encoded)
    except (TypeError, ValueError) as error:
        raise AgentToolError("The sidecar symmetry mode is unreadable") from error
    if mode not in symmetry.MODES:
        raise AgentToolError(f"Unknown sidecar symmetry mode {mode!r}")
    return cast(str, mode)


def set_symmetry_mode(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    mode: str = cast(str, arguments["mode"])
    available: bool
    reason: str
    available, reason = symmetry.available(mode, context.document.width, context.document.height)
    if not available:
        raise AgentToolError(reason)
    extras: dict[str, str] = dict(context.document.sidecar.extra)
    if mode == "Off":
        extras.pop(SYMMETRY_SIDECAR_KEY, None)
    else:
        extras[SYMMETRY_SIDECAR_KEY] = json.dumps(mode)
    value: sidecar.Sidecar = replace(context.document.sidecar, extra=tuple(sorted(extras.items())))
    changed: bool = context.document.set_sidecar(value, label="Symmetry mode")
    return ToolResult(f"Symmetry mode: {mode}", {"mode": mode, "changed": changed})


def playability_report(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    if context.document.kind != "land":
        raise AgentToolError("playability_report requires a land map")
    reference_measured: playability.PlayabilityMeasurement | None = None
    reference_source: str = playability.SHIPPED_FALLBACK_SOURCE
    found: tuple[str, MapDocument] | None = _open_playability_reference(context, arguments)
    if found is not None:
        reference_path, reference_document = found
        stock: headless.Game = reference.stock_context(cast(headless.Game, context.game))
        headless.attach_game(reference_document, stock)
        reference_measured = playability.measure_playability(reference_document,
                                                             headless.provider_for(reference_document, stock))
        reference_source = f"planet reference {reference_path}"
    # Slivers are judged against the reference's narrowest opening, so the reference is measured first.
    sliver_max_width_world: float = playability.measure_sliver_max_width_world(
        None if reference_measured is None else playability.find_narrowest_opening_world(reference_measured))
    try:
        measured: playability.PlayabilityMeasurement = playability.measure_playability(
            context.document, context.provider, sliver_max_width_world)
    except ValueError as error:
        raise AgentToolError(str(error)) from error
    judgement: playability.PlayabilityJudgement = playability.judge_playability(measured, reference_measured)
    remember_gates(context.document, playability.PLAYABILITY_GATE_SOURCE, judgement.gates)
    failing: int = sum(not gate.is_passing for gate in judgement.gates)
    report: dict[str, object] = cast(dict[str, object], json_value({
        **asdict(measured), "reference_source": reference_source,
        "reference_approach_count_range": judgement.approach_count_range,
        "reference_capture_context_distance_world": judgement.reference_capture_context_distance_world,
        "reference_buildable_area_spread_ratio": (reference_measured.buildable_area_spread_ratio
                                                  if reference_measured is not None else None),
        "climb_limit_degrees": slope_map.threshold_degrees(),
        "gates": [asdict(gate) for gate in judgement.gates], "warnings": judgement.warnings}))
    return ToolResult(f"Playability: {failing} of {len(judgement.gates)} gates failing against the {reference_source}"
                      + "".join(f"\n{warning}" for warning in judgement.warnings), report)


def _open_playability_reference(context: AgentContext,
                                arguments: dict[str, object]) -> tuple[str, MapDocument] | None:
    """The named shipped map, else the planet's nearest-size skirmish map; None without a game or a planet map, when
    the shipped fallback ranges judge."""
    if context.game is None:
        return None
    if "reference_map" in arguments:
        return _open_named_reference(context.game, str(arguments["reference_map"]))
    planet: str = str(fields.read_value(context.document, "map.planet_name") or "")
    side_world: float = (max(context.document.heights.shape) - 1) * shaping.CELL
    return open_planet_reference(
        context.game, planet, read_document_role(context.document), side_world=side_world) if planet else None


def register_gameplay_tools() -> None:
    point: dict[str, object] = {"type": "array", "items": {"type": "number"},
                                "minItems": POSITION_COORDINATES, "maxItems": POSITION_COORDINATES}
    register(ToolSpec("place_marker", "Place marker", f"Place a standard FoC marker. team and start place the Team base-position marker, read by gameplay and plan_layout; buildpad_position places Team_NN_Buildpads_Position on land (Team_NN_Space_Station on space). reinforcement places Team_NN_Reinforcement_Point_Plus2_Cap, owned by that team; neutral_reinforcement places a neutral Reinforcement_Point, for plan_markers' reinforcement sites. spawn places {gameplay.TEAM_SPAWN_TYPE_NAME} (on land too, refused on ground squads cannot cross). Player is a zero-based Team_NN index (default 0); capture on land places the capture type the planet's shipped skirmish map uses most, else the first catalogue type by name classified CAPTURE_POINT. A Team base marker keeps its reference team's distance inside the playable edge (marker_inset): refused nearer on a reference whose yards are walled (Hoth), naming the nearest allowed position toward the map centre, and warned elsewhere.", {
        "type": "object", "additionalProperties": False, "required": ["kind", "position"], "properties": {
            "kind": {"type": "string", "enum": [kind.value for kind in gameplay.Kind] + ["buildpad_position", NEUTRAL_REINFORCEMENT_KIND]},
            "position": {**point, "maxItems": MAX_POSITION_COORDINATES},
            "heading": {"type": "number", "description": "Explicit stored heading in degrees; omitted auto-faces a structure marker."},
            "type": {"type": "string", "description": "Optional Team_NN structure marker for kind=team, matching player; omitted keeps the standard marker."},
            "player": {"type": "integer", "minimum": 0, "maximum": MAX_PLAYER_INDEX}}}, True, place_marker,
        prepare=_prepare_place_marker))
    register(ToolSpec("gameplay_report", "Gameplay report", "Report markers, starts and gameplay warnings for land or space.", {
        "type": "object", "additionalProperties": False}, False, gameplay_report))
    register(ToolSpec("set_playable_bounds", "Set playable bounds", "Set [[min x, min y], [max x, max y]] in world units. On land, warns when a side departs from the reference's playable_inset_world (reference_profile) by more than one cell step.", {
        "type": "object", "additionalProperties": False, "required": ["rect"], "properties": {
            "rect": {"type": "array", "minItems": POSITION_COORDINATES,
                     "maxItems": POSITION_COORDINATES, "items": point},
            "reference_map": {"type": "string", "description": "Shipped land map whose inset to compare; omitted uses the planet's shipped skirmish map nearest in size."}}}, True, set_playable_bounds,
        prepare=_prepare_set_playable_bounds))
    register(ToolSpec("generate_ai_zones", "Generate AI zones", "Generate zones with the existing kernel algorithm, reporting crash guards and safe fallback warnings. Requires valid playable bounds: call set_playable_bounds(rect=[[min_x, min_y], [max_x, max_y]]) in world units first.", {
        "type": "object", "additionalProperties": False, "properties": {"preserve": {"type": "boolean"}}},
        True, generate_ai_zones))
    register(ToolSpec("mirror_half", "Mirror half", "Mirror terrain and objects from the source side. Seam is a smoothing width in vertices; Team_NN copies are renumbered by default.", {
        "type": "object", "additionalProperties": False, "required": ["mode", "source"], "properties": {
            "mode": {"type": "string", "enum": list(symmetry.HALF_SOURCES)},
            "source": {"type": "string", "enum": sorted({source for sources in symmetry.HALF_SOURCES.values() for source in sources})},
            "seam": {"type": "integer", "minimum": 0, "maximum": MAX_SEAM_VERTICES},
            "renumber": {"type": "boolean"}}}, True, mirror_half, transaction="own"))
    register(ToolSpec("playability_report", "Playability report", (
        "Measure land playability gaps against the planet reference (else shipped ranges): approaches into each base "
        f"on a ring at {playability.BASE_APPROACH_RADIUS_WORLD:g} world units, each capture point's distance to the "
        "nearest heap, water or lane choke, buildable area between the teams (spread gated at "
        f"{playability.MAX_BUILDABLE_AREA_SPREAD_RATIO:g}, or the reference's own spread when larger) and the steepest stored route against the climb limit. "
        "Its failing gates can back a record_review row (gate_metric and gate_value)."), {
        "type": "object", "additionalProperties": False, "properties": {
            "reference_map": {"type": "string", "description": "Shipped reference path or filename; defaults to "
                              "the current planet's nearest-size shipped skirmish map."}}},
        False, playability_report))
    register(ToolSpec("set_symmetry_mode", "Set symmetry mode", "Record the desired mirror mode in the map sidecar for check_map C11.", {
        "type": "object", "additionalProperties": False, "required": ["mode"], "properties": {
            "mode": {"type": "string", "enum": list(symmetry.MODES)}}}, True, set_symmetry_mode))
