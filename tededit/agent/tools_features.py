"""Agent decal and track edits through document transactions; no UI or raw writes."""
from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from types import ModuleType
from typing import Required, TypedDict, cast

from tededit import kernel

from .registry import AgentContext, AgentToolError, ToolSpec, register
from .results import ToolResult

PLANAR_COORDINATES = 2
SPATIAL_COORDINATES = 3
MIN_TRACK_POINTS = 3
MAX_DECAL_RENDER_MODE = 13
DEFAULT_POINT_WIDTH_WORLD = 10.0
TRACK_PROPERTY_NAMES = (
    "track_type", "segment_width", "u_scroll", "v_scroll", "opacity",
    "start_opacity", "end_opacity", "edge1_opacity", "edge2_opacity",
    "u_stretch", "z_adjust", "clamp_u", "clamp_v",
)


class DecalChange(TypedDict, total=False):
    index: Required[int]
    position: list[float]
    texture: list[int]
    scale: list[float]
    angle: float
    render_mode: int
    intensity: float
    delete: bool


class TrackChange(TypedDict, total=False):
    action: Required[str]
    point: int
    position: list[float]
    width: float
    texture: str
    property: str
    value: float


def _report_feature_refusals(
    operation: Callable[[AgentContext, dict[str, object]], ToolResult],
) -> Callable[[AgentContext, dict[str, object]], ToolResult]:
    @wraps(operation)
    def run(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
        edit: ModuleType = kernel.import_kernel_module("ted_edit")
        try:
            return operation(context, arguments)
        except edit.TedEditError as error:
            # Feature kernel errors carry actionable messages just like document refusals.
            raise AgentToolError(str(error)) from error
    return run


@_report_feature_refusals
def place_decal(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    index: int = len(context.document.decals or ())
    context.document.add_decal(
        arguments["x"], arguments["y"], picker=tuple(cast(list[int], arguments["texture"])),
        scale=tuple(cast(list[float], arguments["scale"])),
        angle=arguments["angle"], render_mode=arguments["render_mode"],
    )
    return ToolResult("Placed decal", {"index": index})


@_report_feature_refusals
def edit_decals(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    changes: list[DecalChange] = cast(list[DecalChange], arguments["changes"])
    indices: list[int] = [change["index"] for change in changes]
    if len(set(indices)) != len(indices):
        raise AgentToolError("A decal is listed twice")
    for change in changes:
        if change.get("delete") and set(change) != {"index", "delete"}:
            raise AgentToolError("delete cannot be combined with other decal changes")
        index: int = change["index"]
        if not 0 <= index < len(context.document.decals or ()):
            raise AgentToolError(f"Decal {index} is missing")
        fields: dict[str, object] = {key: value for key, value in change.items() if key not in ("index", "delete")}
        if "position" in fields:
            fields["position"] = (*cast(list[float], fields["position"]), 0.0)
        if "texture" in fields:
            fields["picker"] = tuple(cast(list[int], fields.pop("texture")))
        if fields:
            context.document.set_decal_fields(index, **fields)
    # Indices identify the pre-call records, so deletions must not shift later targets.
    for index in sorted((change["index"] for change in changes if change.get("delete")), reverse=True):
        context.document.delete_decal(index)
    return ToolResult(f"Edited {len(changes)} decals", {"count": len(changes)})


@_report_feature_refusals
def create_track(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    index: int = len(context.document.tracks or ())
    context.document.new_track(cast(list[list[float]], arguments["points"]))
    if "texture" in arguments:
        context.document.set_track_texture(index, arguments["texture"])
    return ToolResult("Created track", {"track": index})


@_report_feature_refusals
def edit_track(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    track: int = cast(int, arguments["track"])
    if not 0 <= track < len(context.document.tracks or ()):
        raise AgentToolError(f"Track {track} is missing")
    changes: list[TrackChange] = cast(list[TrackChange], arguments["changes"])
    for change in changes:
        action: str = change["action"]
        required: set[str] = {
            "texture": {"texture"}, "set_track_texture": {"texture"}, "property": {"property", "value"},
            "add_point": {"position"}, "move_point": {"point", "position"},
            "delete_point": {"point"}, "point_width": {"point", "width"}, "delete": set(),
        }[action]
        optional: set[str] = {"width"} if action == "add_point" else set()
        supplied: set[str] = set(change) - {"action"}
        if not required <= supplied or supplied - required - optional:
            raise AgentToolError(f"{action} requires {sorted(required)}; optional {sorted(optional)}")
    if any(change["action"] == "delete" for change in changes) and len(changes) != 1:
        raise AgentToolError("delete cannot be combined with other track changes")
    for change in changes:
        action = change["action"]
        if action in ("texture", "set_track_texture"):
            context.document.set_track_texture(track, change["texture"])
        elif action == "property":
            context.document.set_track_properties(track, **{change["property"]: change["value"]})
        elif action == "add_point":
            context.document.add_control_point(track, *change["position"], width=change.get("width", DEFAULT_POINT_WIDTH_WORLD))
        elif action == "move_point":
            context.document.move_control_point(track, change["point"], *change["position"])
        elif action == "delete_point":
            context.document.delete_control_point(track, change["point"])
        elif action == "point_width":
            context.document.set_control_point_properties(track, change["point"], width=change["width"])
        else:
            context.document.delete_track(track)
    return ToolResult(f"Edited track {track}", {"track": track, "count": len(changes)})


def register_feature_tools() -> None:
    planar: dict[str, object] = {"type": "array", "items": {"type": "number"},
                                 "minItems": PLANAR_COORDINATES, "maxItems": PLANAR_COORDINATES}
    position: dict[str, object] = {**planar, "maxItems": SPATIAL_COORDINATES}
    texture: dict[str, object] = {**planar, "items": {"type": "integer"},
                                "description": "[column, row] in D_MASTER_DECAL; editor clamps each to 0..3."}
    scale: dict[str, object] = {**planar, "items": {"type": "number", "exclusiveMinimum": 0},
                              "description": "Decal width and height in world units."}
    render_mode: dict[str, object] = {"type": "integer", "minimum": 0, "maximum": MAX_DECAL_RENDER_MODE}
    angle: dict[str, object] = {"type": "number", "description": "Angle in radians, matching document decal rotations."}
    index: dict[str, object] = {"type": "integer", "minimum": 0}
    register(ToolSpec("place_decal", "Place decal", "Place a land decal from the game's master decal atlas.", {
        "type": "object", "additionalProperties": False,
        "required": ["x", "y", "texture", "scale", "angle", "render_mode"], "properties": {
            "x": {"type": "number"}, "y": {"type": "number"}, "texture": texture,
            "scale": scale, "angle": angle, "render_mode": render_mode}}, True, place_decal))
    register(ToolSpec("edit_decals", "Edit decals", "Edit or delete decals by pre-call index, atomically.", {
        "type": "object", "additionalProperties": False, "required": ["changes"], "properties": {
            "changes": {"type": "array", "minItems": 1, "items": {
                "type": "object", "additionalProperties": False, "required": ["index"], "properties": {
                    "index": index, "position": planar, "texture": texture, "scale": scale, "angle": angle,
                    "render_mode": render_mode, "intensity": {"type": "number"},
                    "delete": {"type": "boolean", "enum": [True]}}}}}}, True, edit_decals))
    register(ToolSpec("create_track", "Create track", "Create a land track; omitted Z samples terrain. Texture is a filename.", {
        "type": "object", "additionalProperties": False, "required": ["points"], "properties": {
            "points": {"type": "array", "minItems": MIN_TRACK_POINTS, "items": position},
            "texture": {"type": "string"}}}, True, create_track))
    register(ToolSpec("edit_track", "Edit track", "Apply ordered track edits. Point positions use world units; omitted Z is zero.", {
        "type": "object", "additionalProperties": False, "required": ["track", "changes"], "properties": {
            "track": index, "changes": {"type": "array", "minItems": 1, "items": {
                "type": "object", "additionalProperties": False, "required": ["action"], "properties": {
                    "action": {"type": "string", "enum": ["texture", "set_track_texture", "property", "add_point", "move_point", "delete_point", "point_width", "delete"],
                               "description": "set_track_texture (alias texture) replaces the ribbon texture filename, for example W_River_07.tga for a river."},
                    "point": index, "position": position, "width": {"type": "number"},
                    "texture": {"type": "string"}, "property": {"type": "string", "enum": list(TRACK_PROPERTY_NAMES)},
                    "value": {"type": "number"}}}}}}, True, edit_track))
