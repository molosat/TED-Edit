"""Validated plane and bulk object writes, and remove_crossing (a place_bridge crossing taken out with its ground);
register_write_tools owns registration."""
from __future__ import annotations

import json
from typing import Required, TypedDict, cast

import numpy as np

from tededit import object_fields, object_ops
from tededit.model import ObjectInfo
from tededit.scripting import ScriptError, _write_plane
from tededit.agent.authoring.structure_facing import replacement_heading_degrees
from tededit.templates import TemplateChoice

from . import bridge_decks, marker_inset
from .registry import MAX_PLANE_VALUES, AgentContext, AgentToolError, ToolSpec, register
from .results import ToolResult
from .tools_objects import resolve_type

WINDOW_ENDPOINTS = 2
MAX_POSITION_COORDINATES = 3
# Two percent admits local repairs but rejects the 16-row strips used to rewrite a whole map.
MAX_RAW_HEIGHT_WRITE_MAP_AREA_RATIO = 0.02
# Each batch costs ~0.1 s of fixed staging at 5,000 objects plus planning that grows with the square of its size
# (~18 s for 5,000 deletes in one call): batches of 500 delete 5,000 objects in about 3.5 s.
DELETE_BATCH_OBJECTS = 500


class FieldChange(TypedDict):
    key: str
    value: object


class ObjectChange(TypedDict, total=False):
    id: Required[int]
    move: list[float]
    heading: float
    replace_type: str
    delete: bool
    set_field: FieldChange


def write_plane(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    name: str = cast(str, arguments["plane"])
    rows: list[int] = cast(list[int], arguments["rows"])
    cols: list[int] = cast(list[int], arguments["cols"])
    plane: np.ndarray | None = getattr(context.document, name)
    if plane is None:
        raise AgentToolError(f"write_plane: this map has no {name} plane")
    for axis, bounds, size in (("rows", rows, plane.shape[0]), ("cols", cols, plane.shape[1])):
        if not 0 <= bounds[0] < bounds[1] <= size:
            raise AgentToolError(f"{axis} must be a non-empty window inside [0, {size}]")
    if (rows[1] - rows[0]) * (cols[1] - cols[0]) > MAX_PLANE_VALUES:
        raise AgentToolError(f"write_plane windows are limited to {MAX_PLANE_VALUES} values")
    area_ratio: float = (rows[1] - rows[0]) * (cols[1] - cols[0]) / plane.size
    reason: str = cast(str, arguments.get("reason", "")).strip()
    if name == "heights" and area_ratio > MAX_RAW_HEIGHT_WRITE_MAP_AREA_RATIO:
        if arguments.get("repair") is not True or not reason:
            raise AgentToolError(
                f"Raw height writes above {MAX_RAW_HEIGHT_WRITE_MAP_AREA_RATIO:.0%} of the map require "
                "repair=true and a non-empty reason. Use offset_heights, scale_heights, plateau, "
                "shape_landform, sculpt or erode for terrain regions.")
    try:
        changed: int = _write_plane(context.document, name, arguments["values"], slice(*rows), slice(*cols))
    except (ScriptError, ValueError) as error:
        raise AgentToolError(str(error)) from error
    repair_summary: str = f"; repair reason: {reason}" if arguments.get("repair") is True and reason else ""
    return ToolResult(f"Wrote {changed} values to {name}{repair_summary}", {"changed": changed})


def edit_objects(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    changes: list[ObjectChange] = cast(list[ObjectChange], arguments["changes"])
    ids: list[int] = [change["id"] for change in changes]
    if len(set(ids)) != len(ids):
        raise AgentToolError("An object is listed twice")
    for change in changes:
        context.document.object(change["id"])
        if change.get("delete") and set(change) != {"id", "delete"}:
            raise AgentToolError("delete cannot be combined with other object changes")
    editable, spared = object_ops.spare_protected(context.document, ids)
    if spared:
        editable_ids = set(editable)
        changes = [change for change in changes if change["id"] in editable_ids]
    replacements = {change["id"]: resolve_type(context, change["replace_type"])
                    for change in changes if "replace_type" in change}
    # Each document edit restages every object on the map, so one call per kind of change keeps a bulk edit linear
    #. Each object is listed once, so per-object order still holds.
    # Replacements stay one object per call: replace_type refuses a target already of its type only when every
    # target is, and each object must keep that refusal.
    moves: dict[int, tuple[float, ...]] = {change["id"]: tuple(change["move"]) for change in changes if "move" in change}
    if moves:
        context.document.move_objects(moves)
    headings: dict[int, float] = {change["id"]: change["heading"] for change in changes if "heading" in change}
    for object_id, choice in replacements.items():
        if object_id not in headings:
            placed: ObjectInfo = context.document.object(object_id)
            headings[object_id] = replacement_heading_degrees(
                context.provider.type_name(placed), choice.name, float(placed.rotation[2]))
    if headings:
        context.document.rotate_objects(headings)
    _apply_field_changes(context, changes)
    mapping: dict[int, int] = {}
    for object_id, choice in replacements.items():
        mapping.update(context.document.replace_type((object_id,), context.provider, choice).mapping)
    deleted_ids: list[int] = [change["id"] for change in changes if change.get("delete")]
    deleted_bridges: list[bridge_decks.RecordedCrossing] = _find_deleted_bridges(context, set(deleted_ids))
    # The kernel's delete planner compares every pair of deletes in one call; batches bound that square.
    for start in range(0, len(deleted_ids), DELETE_BATCH_OBJECTS):
        context.document.delete_objects(deleted_ids[start:start + DELETE_BATCH_OBJECTS])
    restored_ids: list[int] = bridge_decks.restore_graded_ground(context.document, deleted_bridges)
    result_data: dict[str, object] = {"count": len(changes), "replaced_ids": mapping,
                                      "restored_bridge_bed_ids": restored_ids}
    warnings: list[str] = marker_inset.list_moved_marker_warnings(context, set(moves))
    if warnings:
        result_data["warnings"] = warnings
    protected_note = f", kept {spared} hidden or locked" if spared else ""
    return ToolResult(f"Edited {len(changes)} objects{protected_note}", result_data)


def _find_deleted_bridges(context: AgentContext, deleted_ids: set[int]) -> list[bridge_decks.RecordedCrossing]:
    """The recorded bridges among ``deleted_ids``, read before they go: a record names a bridge only while it stands."""
    if not deleted_ids or context.document.kind != "land":
        return []
    return [crossing for crossing in bridge_decks.find_recorded_crossings(context.document)
            if crossing.deck.object_id in deleted_ids]


def remove_crossing(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    """Take out a recorded place_bridge crossing by the crossing_id its result named: a bridge's object, or a natural
    crossing's flank rocks still standing, and the ground it graded, put back as deleting a bridge does."""
    crossing_id: int = cast(int, arguments["crossing_id"])
    crossing: bridge_decks.RecordedCrossing | None = next(
        (recorded for recorded in bridge_decks.find_recorded_crossings(context.document)
         if recorded.deck.object_id == crossing_id), None)
    if crossing is None:
        raise AgentToolError(f"No recorded crossing {crossing_id}; place_bridge's result names each crossing_id")
    alive_ids: set[int] = {placed.objectid for placed in context.document.objects}
    deleted_ids: list[int] = ([crossing_id] if crossing.kind == bridge_decks.BRIDGE_CROSSING
                              else [object_id for object_id in crossing.dressing_ids if object_id in alive_ids])
    _, spared = object_ops.spare_protected(context.document, deleted_ids)
    if spared:
        raise AgentToolError(f"The crossing has {spared} hidden or locked objects")
    if deleted_ids:
        context.document.delete_objects(deleted_ids)
    bridge_decks.restore_graded_ground(context.document, [crossing])
    return ToolResult(f"Removed {crossing.kind.replace('_', ' ')} {crossing_id} and put back its ground",
                      {"crossing": crossing.kind, "crossing_id": crossing_id, "deleted_ids": deleted_ids})


def _apply_field_changes(context: AgentContext, changes: list[ObjectChange]) -> None:
    """One document edit per distinct field and value, for the same reason edit_objects batches moves."""
    ids_by_field: dict[tuple[str, str], list[int]] = {}
    for change in changes:
        if "set_field" in change:
            field: FieldChange = change["set_field"]
            # Values may be lists; their JSON text groups equal values.
            ids_by_field.setdefault((field["key"], json.dumps(field["value"])), []).append(change["id"])
    for (key, value_json), object_ids in ids_by_field.items():
        try:
            context.document.set_object_fields(tuple(object_ids), key, json.loads(value_json))
        except (TypeError, ValueError) as error:
            raise AgentToolError(f"Invalid {key} value: {error}") from error


def register_write_tools() -> None:
    window: dict[str, object] = {
        "type": "array", "items": {"type": "integer", "minimum": 0},
        "minItems": WINDOW_ENDPOINTS, "maxItems": WINDOW_ENDPOINTS,
        "description": "Half-open [start, stop] indices in terrain vertices, not world units."}
    register(ToolSpec("write_plane", "Write plane", "Write raw integer plane values using the editor write_plane rules.", {
        "type": "object", "additionalProperties": False,
        "required": ["plane", "rows", "cols", "values"], "properties": {
            "plane": {"type": "string", "enum": ["heights", "layers", "passability"]},
            "rows": window, "cols": window,
            "repair": {"type": "boolean", "description": "Explicit repair override for raw height windows above 2% of map vertices."},
            "reason": {"type": "string", "description": "Non-empty repair justification, echoed in the result summary."},
            "values": {"type": "array", "maxItems": MAX_PLANE_VALUES,
                       "description": "Rows of raw stored integers: heights use map height_scale world units per count; layers and passability are codes.",
                       "items": {"type": "array", "maxItems": MAX_PLANE_VALUES, "items": {"type": "number"}}}}},
        True, write_plane))
    register(ToolSpec("edit_objects", "Edit objects", "Apply object changes atomically; land Z follows terrain. Replacement returns new IDs. Deleting a place_bridge bridge puts back the river or canyon bed under its causeway.", {
        "type": "object", "additionalProperties": False, "required": ["changes"], "properties": {
            "changes": {"type": "array", "minItems": 1, "items": {
                "type": "object", "additionalProperties": False, "required": ["id"], "properties": {
                    "id": {"type": "integer", "minimum": 0},
                    "move": {"type": "array", "items": {"type": "number"},
                             "minItems": WINDOW_ENDPOINTS, "maxItems": MAX_POSITION_COORDINATES,
                             "description": "[x, y] in world units; space also accepts [x, y, z] in world units."},
                    "heading": {"type": "number", "description": "Heading in degrees, matching document object rotations."},
                    "replace_type": {"type": "string"}, "delete": {"type": "boolean", "enum": [True]},
                    "set_field": {"type": "object", "additionalProperties": False, "required": ["key", "value"],
                                  "properties": {"key": {"type": "string", "enum": [field.key for field in object_fields.FIELDS]},
                                                 "value": {}}}}}}}}, True, edit_objects,
                      prepare=marker_inset.prepare_marker_inset))
    register(ToolSpec("remove_crossing", "Remove crossing", "Remove a place_bridge crossing (bridge, land bridge or ford) by the crossing_id its result named, with its bridge or flank rocks, putting back the ground it graded and painted.", {
        "type": "object", "additionalProperties": False, "required": ["crossing_id"], "properties": {
            "crossing_id": {"type": "integer", "description": "place_bridge's crossing_id: a bridge's object id, or a natural crossing's negative id."}}},
        True, remove_crossing))
