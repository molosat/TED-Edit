"""Qt-free space field previews, backdrop placements and arrival guides; registration is explicit."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import TypedDict, cast
import weakref

import numpy as np

from tededit import gameplay, palettes_builtin, scatter, seeded, space_backdrop, space_props, splines
from tededit.document import MapDocument
from tededit.palette import Palette, WEIGHT_MAX, WEIGHT_MIN
from tededit.templates import TemplateChoice

from .registry import AgentContext, AgentToolError, ToolSpec, register
from .results import ToolResult, json_value
from .tools_environment import set_skydome
from .tools_objects import POINT, POSITIVE_WORLD, WeightedType, resolve_type

XY_DIMENSIONS = 2
DEFAULT_BELT_DENSITY_PER_HECTARE = 0.006
DEFAULT_BELT_GAP_FRACTION = 0.06
DEFAULT_BELT_Z_SPREAD_WORLD = (-80.0, 80.0)
MAX_BELT_ARC_DEGREES = 360.0


class FieldShape(TypedDict, total=False):
    kind: str
    centre: list[float]
    inner: float
    outer: float
    points: list[list[float]]


class PlanetPlacement(TypedDict, total=False):
    type: str
    bearing: float
    distance: float
    offset: float
    heading: float


@dataclass(frozen=True)
class DensityInputs:
    document: weakref.ReferenceType[MapDocument]
    revision: int
    palette: Palette
    choices: tuple[tuple[str, TemplateChoice], ...]
    shape: scatter.Ring | scatter.PolygonShape
    spread: tuple[float, float] | None
    depths: tuple[tuple[str, float], ...]
    existing: tuple[tuple[float, float], ...]
    bounds: tuple[float, float, float, float]
    spacing_world: float
    density: float
    seed: int


@dataclass(frozen=True)
class DensityPreview:
    document: weakref.ReferenceType[MapDocument]
    revision: int
    positions: tuple[tuple[float, float], ...]
    headings: tuple[float, ...]
    choices: tuple[TemplateChoice, ...]
    zs: tuple[float, ...]
    target: int
    existing: int


def require_space(context: AgentContext) -> None:
    if context.document.kind != "space":
        raise AgentToolError("This tool requires a space map")


def capture_density_fill(context: AgentContext, arguments: dict[str, object]) -> DensityInputs:
    require_space(context)
    if ("palette" in arguments) == ("types_with_weights" in arguments):
        raise AgentToolError("Supply either palette or types_with_weights")
    palette: Palette
    if "palette" in arguments:
        builtin: Palette | None = palettes_builtin.get(arguments["palette"])
        if builtin is None:
            raise AgentToolError(f"Unknown built-in palette {arguments['palette']!r}; use list_palettes")
        palette = builtin
    else:
        weighted: list[WeightedType] = cast(list[WeightedType], arguments["types_with_weights"])
        try:
            palette = Palette(tuple((entry["type"], entry["weight"]) for entry in weighted))
        except ValueError as error:
            raise AgentToolError(str(error)) from error
    choices: dict[str, TemplateChoice] = {name.upper(): resolve_type(context, name) for name in palette.names}
    palette, _missing = scatter.field_palette(palette, lambda name: name.upper() in choices)
    shape_values: FieldShape = cast(FieldShape, arguments["shape"])
    shape: scatter.Ring | scatter.PolygonShape
    try:
        if shape_values["kind"] == "ring":
            if set(shape_values) != {"kind", "centre", "inner", "outer"}:
                raise AgentToolError("A ring shape needs only kind, centre, inner and outer")
            shape = scatter.ring_field(tuple(shape_values["centre"]), shape_values["inner"], shape_values["outer"])
        else:
            if set(shape_values) != {"kind", "points"}:
                raise AgentToolError("A polygon shape needs only kind and points")
            shape = scatter.polygon_field(tuple(tuple(point) for point in shape_values["points"]))
    except ValueError as error:
        raise AgentToolError(str(error)) from error
    spread: list[float] | None = cast(list[float] | None, arguments.get("z_spread"))
    depths: dict[str, float] = {}
    if spread is not None:
        if spread[0] > spread[1]:
            raise AgentToolError(scatter.EMPTY_SPREAD)
        for name in palette.names:
            props: space_props.SpaceProps | None = (None if context.provider.xml is None
                                                    else space_props.read(context.provider.xml, name))
            if props is None:
                raise AgentToolError(f"Layer depth needs the game XML for: {name}")
            depths[name.upper()] = props.layer_z_adjust
    document: MapDocument = context.document
    revision: int = document.revision
    spacing_world: float = cast(float, arguments.get("min_spacing", 0.))
    members: set[int] = {scatter.name_crc(name) for name in palette.names}
    return DensityInputs(
        weakref.ref(document), revision, palette, tuple(choices.items()), shape,
        None if spread is None else tuple(spread), tuple(depths.items()),
        tuple(tuple(placed.position[:XY_DIMENSIONS]) for placed in document.objects if placed.type_crc in members),
        tuple(scatter.space_extent(document)), spacing_world, cast(float, arguments["density"]),
        cast(int, arguments["seed"]))


def compute_density_fill(snapshot: object) -> DensityPreview:
    if not isinstance(snapshot, DensityInputs):
        raise AgentToolError("Density compute needs captured inputs")
    existing: scatter.SpacingIndex = scatter.SpacingIndex(snapshot.existing, snapshot.spacing_world)
    rng: np.random.Generator = seeded.rng_for(snapshot.seed, 0)
    try:
        sample: scatter.Sample = scatter.fill_area(
            rng, snapshot.shape, snapshot.density, snapshot.spacing_world, existing,
            scatter.Ground(snapshot.bounds), scatter.Filters(codes=None, skip_occupied=False))
    except scatter.AreaTooLarge as error:
        raise AgentToolError(str(error)) from error
    names: tuple[str, ...] = tuple(snapshot.palette.pick(float(pick[0])).upper() for pick in sample.picks)
    choices: dict[str, TemplateChoice] = dict(snapshot.choices)
    depths: dict[str, float] = dict(snapshot.depths)
    z_rng: np.random.Generator = seeded.rng_for_stream(snapshot.seed, 0, "z")
    zs: tuple[float, ...] = tuple(
        0. if snapshot.spread is None else space_props.field_z(
            depths[name], scatter.z_offset(z_rng, *snapshot.spread)) for name in names)
    return DensityPreview(snapshot.document, snapshot.revision, tuple(tuple(point) for point in sample.points),
                          tuple(float(pick[1]) * splines.FULL_TURN_DEGREES for pick in sample.picks),
                          tuple(choices[name] for name in names), zs, sample.target, sample.existing)


def commit_density_fill(context: AgentContext, preview: object) -> ToolResult:
    if not isinstance(preview, DensityPreview):
        raise AgentToolError("The job returned no density preview")
    document: MapDocument = context.document
    if preview.document() is not document or preview.revision != document.revision:
        raise AgentToolError("The map changed while this ran; try again")
    ids: list[int] = []
    if preview.positions:
        if not document.script_running:
            with document.agent_step("Agent: Density fill"):
                return commit_density_fill(context, preview)
        ids = document.place_objects(context.provider, preview.choices[0], preview.positions,
                                     headings=preview.headings, choices=preview.choices, zs=preview.zs)
    return ToolResult(f"Filled {len(ids)} space objects", {
        "ids": list(ids), "count": len(ids), "target": preview.target, "existing": preview.existing})


def density_fill(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    return commit_density_fill(context, compute_density_fill(capture_density_fill(context, arguments)))


@dataclass(frozen=True)
class BeltInputs:
    density: DensityInputs
    curve: tuple[tuple[float, float], ...]
    width_world: float
    gaps: tuple[tuple[float, float], ...]


def capture_space_belt(context: AgentContext, arguments: dict[str, object]) -> BeltInputs:
    require_space(context)
    if ("curve" in arguments) == ("arc" in arguments):
        raise AgentToolError("Supply either a curve polyline or an arc")
    curve: np.ndarray
    if "arc" in arguments:
        arc: dict[str, object] = cast(dict[str, object], arguments["arc"])
        start_degrees: float = cast(float, arc["start_degrees"])
        end_degrees: float = cast(float, arc["end_degrees"])
        if not 0. < abs(end_degrees - start_degrees) <= MAX_BELT_ARC_DEGREES:
            raise AgentToolError("An arc sweep must be above zero and at most 360 degrees")
        angles: np.ndarray = np.linspace(math.radians(start_degrees), math.radians(end_degrees), scatter.BELT_ARC_SEGMENTS + 1)
        curve = np.asarray(arc["centre"]) + cast(float, arc["radius_world"]) * np.column_stack((np.cos(angles), np.sin(angles)))
    else:
        curve = np.asarray(arguments["curve"], dtype=float)
    width_world: float = cast(float, arguments["width_world"])
    gaps: tuple[tuple[float, float], ...] = tuple(
        (max(0., position - cast(float, arguments.get("gap_width_fraction", DEFAULT_BELT_GAP_FRACTION)) * scatter.HALF_RATIO),
         min(1., position + cast(float, arguments.get("gap_width_fraction", DEFAULT_BELT_GAP_FRACTION)) * scatter.HALF_RATIO))
        for position in cast(list[float], arguments.get("gap_positions", [])))
    xmin, ymin = curve.min(axis=0) - width_world
    xmax, ymax = curve.max(axis=0) + width_world
    # Reuse palette validation and layer-relative Z capture; workers hold no live map inputs.
    density_arguments: dict[str, object] = {
        "shape": {"kind": "polygon", "points": [[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]]},
        "density": arguments.get("density_per_hectare", DEFAULT_BELT_DENSITY_PER_HECTARE),
        "seed": arguments["seed"], "min_spacing": arguments.get("min_spacing", 0.),
        "z_spread": arguments.get("z_spread", list(DEFAULT_BELT_Z_SPREAD_WORLD))}
    for key in ("palette", "types_with_weights"):
        if key in arguments:
            density_arguments[key] = arguments[key]
    snapshot: DensityInputs = capture_density_fill(context, density_arguments)
    if any("ASTEROID" not in name.upper() for name in snapshot.palette.names):
        raise AgentToolError("A space belt palette must contain asteroid types")
    return BeltInputs(snapshot, tuple(tuple(point) for point in curve), width_world, gaps)


def compute_space_belt(snapshot: object) -> DensityPreview:
    if not isinstance(snapshot, BeltInputs):
        raise AgentToolError("Belt compute needs captured inputs")
    retained: DensityInputs = snapshot.density
    ground: scatter.Ground = scatter.Ground(retained.bounds)
    def accept(points: np.ndarray) -> np.ndarray:
        return scatter.accept_mask(points, ground, scatter.Filters(codes=None, skip_occupied=False))
    try:
        sample: scatter.Sample = scatter.sample_and_claim_belt_points(seeded.rng_for(retained.seed, 0), np.asarray(snapshot.curve),
            snapshot.width_world, retained.density, snapshot.gaps,
            scatter.SpacingIndex(retained.existing, retained.spacing_world), accept)
    except (scatter.AreaTooLarge, ValueError) as error:
        raise AgentToolError(str(error)) from error
    names: tuple[str, ...] = tuple(retained.palette.pick(float(pick[0])).upper() for pick in sample.picks)
    choices: dict[str, TemplateChoice] = dict(retained.choices)
    depths: dict[str, float] = dict(retained.depths)
    z_rng: np.random.Generator = seeded.rng_for_stream(retained.seed, 0, "z")
    zs: tuple[float, ...] = tuple(space_props.field_z(depths[name], scatter.z_offset(z_rng, *retained.spread)) for name in names)
    return DensityPreview(retained.document, retained.revision, tuple(tuple(point) for point in sample.points),
        tuple(float(pick[1]) * splines.FULL_TURN_DEGREES for pick in sample.picks),
        tuple(choices[name] for name in names), zs, sample.target, sample.existing)


def commit_space_belt(context: AgentContext, preview: object) -> ToolResult:
    if not context.document.script_running:
        with context.document.agent_step("Agent: Space belt"):
            return commit_density_fill(context, preview)
    return commit_density_fill(context, preview)


def space_belt(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    return commit_space_belt(context, compute_space_belt(capture_space_belt(context, arguments)))


def list_palettes(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    return ToolResult(f"{len(palettes_builtin.BUILTINS)} built-in palettes", {"palettes": [
        {"name": name, "types_with_weights": [{"type": type_name, "weight": weight} for type_name, weight in palette.entries]}
        for name, palette in palettes_builtin.BUILTINS.items()]})


def space_guides(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    require_space(context)
    report: gameplay.MarkerReport = gameplay.marker_report(context.document, context.provider)
    return ToolResult(f"{len(report.guides)} arrival guides", {
        "guides": [json_value(asdict(guide)) for guide in report.guides],
        "hazards": [json_value(asdict(hazard)) for hazard in report.hazards], "unknown": report.hazards_unknown})


def set_backdrop(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    require_space(context)
    planets: list[PlanetPlacement] = cast(list[PlanetPlacement], arguments["planets"])
    placements: list[tuple[TemplateChoice, tuple[float, float, float], float]] = []
    types: tuple[space_backdrop.BackdropType, ...] = (
        () if context.provider.xml is None else space_backdrop.backdrop_types(context.provider.xml)[0])
    for planet in planets:
        backdrop: space_backdrop.BackdropType | None = next(
            (item for item in types if item.name.casefold() == planet["type"].casefold()), None)
        if backdrop is None:
            resolve_type(context, planet["type"])
            raise AgentToolError(f"{planet['type']} is not a known background type; needs the game XML")
        # The backdrop dialog offers background XML types even when Add Object
        # hides them, and always places their XML template rather than a map copy.
        choice: TemplateChoice = TemplateChoice(backdrop.name, "xml")
        defaults: space_backdrop.Defaults = space_backdrop.defaults_for(choice.name)
        try:
            point: tuple[float, float, float] = space_backdrop.placement_for(
                context.document, backdrop, bearing=planet.get("bearing", defaults.bearing),
                distance=planet.get("distance", defaults.distance), offset=planet.get("offset", defaults.offset))
        except space_backdrop.BackdropRefusal as error:
            raise AgentToolError(str(error)) from error
        placements.append((choice, point, planet.get("heading", 0.)))
    changed: bool = cast(bool, set_skydome(context, {"name": arguments["backdrop"]}).data["changed"])
    ids: list[int] = [context.document.place_object(context.provider, choice, *point[:XY_DIMENSIONS],
                                                  z=point[XY_DIMENSIONS], heading=heading)
                      for choice, point, heading in placements]
    return ToolResult(f"Set backdrop and placed {len(ids)} planets", {"changed": changed or bool(ids), "ids": ids})


def list_backdrop_types(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    types: tuple[space_backdrop.BackdropType, ...]
    unknown: int
    types, unknown = ((), 0) if context.provider.xml is None else space_backdrop.backdrop_types(context.provider.xml)
    return ToolResult(f"{len(types)} background types", {
        "types": [{**asdict(backdrop), "defaults": asdict(space_backdrop.defaults_for(backdrop.name))}
                  for backdrop in types], "unknown": unknown})


def register_space_tools() -> None:
    shape: dict[str, object] = {"type": "object", "properties": {
        "kind": {"type": "string", "enum": ["ring", "polygon"]}, "centre": POINT,
        "inner": {"type": "number", "minimum": 0}, "outer": POSITIVE_WORLD,
        "points": {"type": "array", "items": POINT, "minItems": scatter.MIN_FIELD_CORNERS}},
        "required": ["kind"], "additionalProperties": False}
    weighted: dict[str, object] = {"type": "array", "minItems": 1, "items": {
        "type": "object", "properties": {"type": {"type": "string"},
        "weight": {"type": "integer", "minimum": WEIGHT_MIN, "maximum": WEIGHT_MAX}},
        "required": ["type", "weight"], "additionalProperties": False}}
    register(ToolSpec("space_belt", "Space belt",
        "Place a thick clumped asteroid belt in one undo step along a curve polyline or circular arc. "
        "width_world is the full width; density_per_hectare counts objects per 10,000 square world units of strip. "
        f"gap_positions are normalized arc-length fractions, each cleared by gap_width_fraction (default {DEFAULT_BELT_GAP_FRACTION:g}). "
        f"Cross-belt density tapers and along-belt density varies in seeded clumps. Density defaults to {DEFAULT_BELT_DENSITY_PER_HECTARE:g}; "
        f"Z spread defaults to [{DEFAULT_BELT_Z_SPREAD_WORLD[0]:g},{DEFAULT_BELT_Z_SPREAD_WORLD[1]:g}] world units relative to each type layer. "
        "Supply either palette or types_with_weights; clips to playable bounds.",
        {"type": "object", "properties": {
            "curve": {"type": "array", "items": POINT, "minItems": XY_DIMENSIONS},
            "arc": {"type": "object", "properties": {"centre": POINT, "radius_world": POSITIVE_WORLD,
                "start_degrees": {"type": "number"}, "end_degrees": {"type": "number"}},
                "required": ["centre", "radius_world", "start_degrees", "end_degrees"], "additionalProperties": False},
            "width_world": POSITIVE_WORLD, "palette": {"type": "string"}, "types_with_weights": weighted,
            "density_per_hectare": {"type": "number", "minimum": 0},
            "gap_positions": {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1}},
            "gap_width_fraction": {"type": "number", "minimum": 0, "maximum": 1},
            "z_spread": POINT, "min_spacing": {"type": "number", "minimum": 0}, "seed": {"type": "integer"}},
         "required": ["width_world", "seed"], "additionalProperties": False},
        True, space_belt, compute=compute_space_belt, commit=commit_space_belt, capture=capture_space_belt))
    register(ToolSpec("density_fill", "Density fill",
        "Fill a space ring or polygon; density is objects per 10,000 square world units. "
        "Choose a built-in palette or weighted types. Optional Z spread is [min,max] offsets from each type's layer depth; "
        "omitting it places at zero Z. Seed fixes XY, types and headings independently of Z.",
        {"type": "object", "properties": {"shape": shape, "palette": {"type": "string"},
         "types_with_weights": weighted, "density": {"type": "number", "minimum": 0},
         "min_spacing": {"type": "number", "minimum": 0},
         "z_spread": {**POINT, "description": "Minimum and maximum layer-relative offsets in world units"},
         "seed": {"type": "integer"}}, "required": ["shape", "density", "seed"], "additionalProperties": False},
        True, density_fill, compute=compute_density_fill, commit=commit_density_fill, capture=capture_density_fill))
    planet: dict[str, object] = {"type": "object", "properties": {
        "type": {"type": "string"}, "bearing": {"type": "number"}, "distance": {"type": "number", "minimum": 0},
        "offset": {"type": "number"}, "heading": {"type": "number"}}, "required": ["type"], "additionalProperties": False}
    register(ToolSpec("set_backdrop", "Set backdrop",
        "Set the primary space skydome by name and add background planets. Planets use the editor defaults unless "
        "overridden: bearing in degrees (zero is +Y), distance in playable half-extents, offset in world units from layer depth. "
        "Existing planets remain, including for an empty list; use edit_objects with delete=true to remove them. "
        "Use list_backdrop_types to discover background types and defaults.",
        {"type": "object", "properties": {"backdrop": {"type": "string"},
         "planets": {"type": "array", "items": planet}}, "required": ["backdrop", "planets"],
         "additionalProperties": False}, True, set_backdrop))
    register(ToolSpec("list_backdrop_types", "List backdrop types",
                      "List read-only background planet types, groups and editor placement defaults.",
                      {"type": "object", "additionalProperties": False}, False, list_backdrop_types))
    register(ToolSpec("list_palettes", "List palettes", "List read-only built-in space palettes and weights.",
                      {"type": "object", "additionalProperties": False}, False, list_palettes))
    register(ToolSpec("space_guides", "Space guides", "Read standard spawn-to-centre guides and crossed hazards.",
                      {"type": "object", "additionalProperties": False}, False, space_guides))
