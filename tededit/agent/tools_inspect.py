"""Read-only map inspection; register_inspect_tools is the sole registration point."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
import math
from typing import Any, cast

import numpy as np

from tededit import fields, gameplay, templates
from tededit.document import MapDocument
from .registry import AgentContext, AgentToolError, MAX_LISTED_OBJECTS, MAX_PLANE_VALUES, ToolSpec, register
from .results import ToolResult
from .tools_environment import environment_target

WINDOW_ENDPOINTS = 2
RECTANGLE_COORDINATES = 4


def map_summary(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    document: MapDocument = context.document
    counts: Counter[str] = Counter()
    for placed in document.objects:
        choice: templates.TemplateChoice = templates.TemplateChoice(
            context.provider.type_name(placed), "map", placed.type_crc)
        counts[context.provider.category(choice)] += 1
    heights: np.ndarray | None = document.heights
    markers: gameplay.MarkerReport = gameplay.marker_report(document, context.provider)
    return ToolResult(f"{document.kind.title()} map, {len(document.objects)} objects", {
        "kind": document.kind, "width": document.width, "height": document.height,
        "path": str(document.path) if document.path is not None else None,
        "dirty": bool(document.dirty),
        "space_extent": document.space_extent,
        "height_range": None if heights is None else [int(heights.min()), int(heights.max())],
        "textures": [name for name in document.layer_names if name],
        "objects_by_category": dict(counts), "object_count": len(document.objects),
        "markers": [{"objectid": row.objectid, "kind": row.kind.value,
                     "position": list(row.position), "team": row.team} for row in markers.rows],
        "zone_count": len(document.zones or ()),
    })


def read_plane(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    """Read half-open rows/cols; follow next and any remaining windows after a capped reply."""
    name: str = str(arguments["plane"])
    plane: np.ndarray | None = getattr(context.document, name)
    if plane is None:
        raise AgentToolError(f"This map has no {name} plane")
    rows: list[int] = cast(list[int], arguments["rows"])
    cols: list[int] = cast(list[int], arguments["cols"])
    for axis, bounds, size in (("rows", rows, plane.shape[0]), ("cols", cols, plane.shape[1])):
        if not 0 <= bounds[0] < bounds[1] <= size:
            raise AgentToolError(f"{axis} must be a non-empty window inside [0, {size}]")
    channels: int = math.prod(plane.shape[WINDOW_ENDPOINTS:])
    cell_budget: int = MAX_PLANE_VALUES // channels
    row_start: int
    row_stop: int
    col_start: int
    col_stop: int
    row_start, row_stop = rows
    col_start, col_stop = cols
    returned_col_stop: int = min(col_stop, col_start + cell_budget)
    returned_row_stop: int = min(row_stop, row_start + cell_budget // (returned_col_stop - col_start))
    pending: list[dict[str, object]] = []
    # Disjoint windows preserve every value even when one row exceeds the cap.
    if returned_col_stop < col_stop:
        pending.append({"plane": name, "rows": [row_start, returned_row_stop],
                        "cols": [returned_col_stop, col_stop]})
    if returned_row_stop < row_stop:
        pending.append({"plane": name, "rows": [returned_row_stop, row_stop], "cols": cols})
    return ToolResult(f"Read {name} rows {row_start}:{returned_row_stop}", {
        "plane": name, "rows": [row_start, returned_row_stop], "cols": [col_start, returned_col_stop],
        "values": plane[row_start:returned_row_stop, col_start:returned_col_stop].tolist(),
        "truncated": bool(pending), "next": pending[0] if pending else None,
        "remaining": pending[1:],
    })


def list_objects(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    """Filter by inclusive [min_x, min_y, max_x, max_y]; next retains filters and advances offset."""
    rectangle: list[float] | None = cast(list[float] | None, arguments.get("rectangle"))
    if rectangle is not None and (rectangle[0] > rectangle[2] or rectangle[1] > rectangle[3]):
        raise AgentToolError("rectangle must be [min_x, min_y, max_x, max_y]")
    offset: int = cast(int, arguments.get("offset", 0))
    objects: list[dict[str, object]] = []
    matched = 0
    for placed in context.document.objects:
        x: float
        y: float
        x, y, _ = placed.position
        if rectangle is not None and not (rectangle[0] <= x <= rectangle[2] and rectangle[1] <= y <= rectangle[3]):
            continue
        name: str = context.provider.type_name(placed)
        category: str = context.provider.category(templates.TemplateChoice(name, "map", placed.type_crc))
        if "category" in arguments and arguments["category"] != category:
            continue
        matched += 1
        if matched <= offset:
            continue
        if len(objects) == MAX_LISTED_OBJECTS:
            next_page: dict[str, object] = dict(arguments, offset=offset + len(objects))
            return ToolResult(f"Listed {len(objects)} objects (more available)", {
                "objects": objects, "truncated": True, "next": next_page})
        objects.append({"objectid": placed.objectid, "name": name, "type_crc": placed.type_crc,
                        "category": category, "position": list(placed.position),
                        "rotation": list(placed.rotation), "owner": placed.owner})
    return ToolResult(f"Listed {len(objects)} objects", {"objects": objects, "truncated": False, "next": None})


def object_catalogue(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    """Filter available types by editor category, inherited Planet_Type tag and name text."""
    choices: list[dict[str, object]] = []
    for choice in context.provider.choices():
        category: str = context.provider.category(choice)
        if "category" in arguments and arguments["category"] != category:
            continue
        if str(arguments.get("text", "")).casefold() not in choice.name.casefold():
            continue
        planet: str = str(arguments.get("planet", "")).upper()
        if planet:
            if context.provider.xml is None:
                continue
            chain: list[Any] | None
            synth: Any
            synth, chain = templates._type_chain(context.provider.xml, choice.name)
            if chain is None:
                continue
            node: Any = synth._nearest(chain, "PLANET_TYPE")
            tags: str = "" if node is None else node.text or ""
            if planet not in {tag.upper() for tag in tags.replace(",", " ").split()}:
                continue
        choices.append({"name": choice.name, "category": category, "source": choice.source,
                        "mod": context.provider.definition_source(choice.name)})
    return ToolResult(f"Found {len(choices)} object types", {"objects": choices})


def texture_slots(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    slots: list[dict[str, object]] = [
        {"slot": index, "name": name} for index, name in enumerate(context.document.layer_names)]
    return ToolResult(f"{len(slots)} texture slots", {"slots": slots})


def environment_fields(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    """Discover environment, map and terrain field names, target selectors, codec types and current values."""
    values: list[dict[str, object]] = []
    for field in fields.list_fields(context.document):
        if not field.name.startswith(("env.", "map.", "terrain.")):
            continue
        for target in field.targets:
            read: Any = fields.read_field(context.document, field.name, target)
            values.append({"name": field.name, "target": target, "value": read.value,
                           "state": read.state, "access": field.access, "type": field.codec_name,
                           "constraints": field.constraints})
    return ToolResult(f"{len(values)} environment, map and terrain fields", {"fields": values,
                      "current": environment_target(context, {}),
                      "count": sum(row["name"] == "env.name" for row in values)})


def list_terrain_textures(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    """List game/mod texture catalogue names (case-insensitive substring filter); assign with set_map_fields."""
    names: set[str] = set(context.document.texture_catalog or ())
    if context.game is not None:
        if context.game.data.texture_catalog is None:
            context.game.data.cache_ui_catalogs()
        names.update(context.game.data.texture_catalog or ())
    text: str = str(arguments.get("filter", "")).casefold()
    textures: list[str] = sorted(name for name in names if text in name.casefold())
    return ToolResult(f"{len(textures)} terrain textures", {"textures": textures})


def register_inspect_tools() -> None:
    window: dict[str, object] = {"type": "array", "items": {"type": "integer", "minimum": 0},
                                 "minItems": WINDOW_ENDPOINTS, "maxItems": WINDOW_ENDPOINTS}
    rectangle: dict[str, object] = {"type": "array", "items": {"type": "number"},
                                    "minItems": RECTANGLE_COORDINATES, "maxItems": RECTANGLE_COORDINATES}
    specifications: tuple[
        tuple[str, str, Callable[[AgentContext, dict[str, object]], ToolResult], dict[str, object], list[str]], ...
    ] = (
        ("map_summary", "Map summary", map_summary, {}, []),
        ("read_plane", "Read plane", read_plane,
         {"plane": {"type": "string", "enum": ["heights", "layers", "passability"]},
          "rows": window, "cols": window}, ["plane", "rows", "cols"]),
        ("list_objects", "List objects", list_objects,
         {"rectangle": rectangle, "category": {"type": "string"}, "offset": {"type": "integer", "minimum": 0}}, []),
        ("object_catalogue", "Object catalogue", object_catalogue,
         {name: {"type": "string"} for name in ("category", "planet", "text")}, []),
        ("texture_slots", "Texture slots", texture_slots, {}, []),
        ("list_terrain_textures", "List terrain textures", list_terrain_textures,
         {"filter": {"type": "string"}}, []),
        ("environment_fields", "Environment fields", environment_fields, {}, []),
    )
    for name, title, run, properties, required in specifications:
        schema: dict[str, object] = {"type": "object", "properties": properties,
                                     "required": required, "additionalProperties": False}
        register(ToolSpec(name, title, run.__doc__ or title, schema, False, run))
