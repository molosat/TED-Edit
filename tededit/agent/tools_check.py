"""Read-only lint and balance adapters plus agent-only environment advisories, spawn-inside-prop warnings and in-game blocker rows (from blockers.py); registration is explicit and Qt-free.
The advisories stay out of tededit.lint so the editor Check panel is unchanged for users without an agent.
check_map remembers its rule gates for record_review and the save scorecard (tools_review.remember_gates)."""
from __future__ import annotations

from dataclasses import asdict, replace
import math

from typing import cast

import numpy as np

from tededit.headless import Game
from tededit import balance, cli, fields, gameplay, lint, placement_tools, shaping, symmetry, tactical
from tededit.model import ObjectInfo
from . import blockers, bridge_decks, deck_intrusions, tools_water
from .registry import TOOLS, AgentContext, AgentToolError, ToolSpec, register
from .results import ToolResult, json_value
from .tools_gameplay import stored_symmetry_mode
from .tools_objects import MODULAR_DRESSING_NAME_PARTS, classify_dressing_category
from .tools_chokes import choke_report, space_balance_report
from .tools_review import CHECK_GATE_SOURCE, read_check_gates, remember_gates

# Shipped maps carry several named environments (sunrise, noon, rain or night); 9 of 39 land maps have one,
# so this is advice rather than an error. Low ambient is not checked: stock Noon_Clear records use zero.
SINGLE_ENVIRONMENT_RULE = "single_land_environment"
FOG_DISABLED_RULE = "land_fog_disabled"
ADVISORY_RULES: tuple[str, ...] = (SINGLE_ENVIRONMENT_RULE, FOG_DISABLED_RULE)
ADVISORY_CONFIDENCE = "OBSERVED (stored fields); appearance THEORY"
# a Team_00 spawn marker stood 8 units from a rock form's pivot, inside its model, and check_map was silent
# (spawn_inside_structure reads Team structures only). Units appear at spawn and reinforcement markers.
SPAWN_IN_PROP_RULE = "spawn_inside_prop"
SPAWN_IN_PROP_CONFIDENCE = "OBSERVED (a desert map, by eye in compare_views); in-game effect THEORY"
PROP_NAME_PREFIX = "PROP_"
# Dressing judged as a prop whatever its name prefix (Endor-style tree and rock names lack PROP_).
PROP_DRESSING_CATEGORIES: tuple[str, ...] = ("rocks", "trees")
# Props of these dressing categories are also judged by their drawn model; a tree's model over a marker is its canopy,
# which units stand under, and undergrowth is walked through.
DRAWN_MODEL_CATEGORIES: tuple[str, ...] = ("rocks", "props")
# A marker is inside a drawn model when a ray up from it crosses the model's surfaces an odd number of times (an open-
# bottomed rock: once; an arch or a platform the marker stands under or on: twice or none, as shipped Utapau and
# Bespin stand reinforcement points) and the model rises at least this far above it: lower rubble is walked over
# (choke cover counts visual cover from the same 8 units).
MIN_PROP_SURFACE_HEIGHT_WORLD = 8.0
# The ray starts this far above the marker, so ground-hugging faces under it do not count.
MARKER_RAY_LIFT_WORLD = 2.0
# Coincident faces (double-sided meshes) are one surface at this precision.
SURFACE_ROUND_DIGITS = 1
# Props whose pivot is farther than this from a marker are not measured: the widest shipped dressing model, the Endor
# canopy tree, reaches 224 world units from its pivot.
PROP_SEARCH_WORLD = deck_intrusions.DECK_INTRUSION_SEARCH_WORLD
SPAWN_IN_PROP_REMEDY = "Move the marker clear of the prop, or delete the prop."
# Standing water no water tool recorded (tools_water.find_unrecorded_water): an earlier Dantooine test's wreck crater held 39.3 ha
# of it inside the playable area, counted as river water by the census gate.
UNRECORDED_WATER_RULE = "unrecorded_standing_water"
UNRECORDED_WATER_CONFIDENCE = "OBSERVED (heights under the rendered table, sidecar water records)"


def check_map(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    full: bool = cast(bool, arguments.get("full", False))
    # C14 uses only the stored terrain grid, so campaign lint stays in the default check.
    rules: tuple[str, ...] = lint.RULES if full else tuple(rule for rule in lint.RULES if rule != "C6")
    if context.document.kind == "land" and gameplay.campaign_map(context.document):
        # GC land maps use campaign entry and defender markers instead of skirmish lobby starts.
        rules = tuple(rule for rule in rules if rule != "C5")
    game: Game | None = context.game
    findings: list[lint.Finding] = list(lint.check_map(
        context.document, context.provider, mod_root=None if game is None else game.mod,
        rules=rules, mirror=arguments["mirror"] if "mirror" in arguments else stored_symmetry_mode(context),
        tactical_table=tactical.table(None if game is None else game.data, context.document.kind == "space")))
    if not full:
        findings.append(lint.Finding("C6", "info", lint.CONFIDENCE["C6"], cli.SKIPPED_C6))
    findings.sort(key=lint.sort_key)
    advisories: list[dict[str, object]] = _environment_advisories(context)
    blocker_rows: list[dict[str, object]] = blockers.list_blocker_findings(context)
    prop_rows: list[dict[str, object]] = find_markers_inside_props(context)
    water_rows: list[dict[str, object]] = find_unrecorded_water_rows(context)
    summary: str = (lint.summary(findings) + (f"; {len(advisories)} environment advisories" if advisories else "")
                    + (f"; {len(blocker_rows)} in-game blockers (errors)" if blocker_rows else "")
                    + (f"; {len(prop_rows)} markers inside props" if prop_rows else "")
                    + (f"; {len(water_rows)} unrecorded standing water pieces" if water_rows else ""))
    result: ToolResult = ToolResult(summary, {"findings": [
        {"rule": finding.rule, "title": lint.TITLES[finding.rule], "severity": finding.severity,
         "confidence": finding.confidence, "message": finding.message,
         "objectids": list(finding.objectids),
         "position": None if finding.position is None else [float(value) for value in finding.position]}
        for finding in findings] + blocker_rows + prop_rows + water_rows + advisories})
    incomplete: list[str] = [f"{finding.rule}: {finding.message}" for finding in findings
                             if finding.message.startswith(cli.RULE_FAILED) or finding.unreadable]
    if incomplete:
        raise AgentToolError(f"The map was not fully checked: {'; '.join(incomplete)}. {summary}", result=result)
    remember_gates(context.document, CHECK_GATE_SOURCE,
                   read_check_gates(cast(list[dict[str, object]], result.data["findings"])))
    return result


def _environment_advisories(context: AgentContext) -> list[dict[str, object]]:
    if context.document.kind != "land":
        return []
    names: fields.Field = next(field for field in fields.list_fields(context.document) if field.name == "env.name")
    advisories: list[dict[str, object]] = []
    if len(names.targets) == 1:
        advisories.append(_advisory(SINGLE_ENVIRONMENT_RULE,
            "Land map has a single environment; copy a reference's full set with copy_environment"))
    for target in names.targets:
        if fields.read_value(context.document, "env.fog_enabled", target) == 0:
            name: object = fields.read_value(context.document, "env.name", target)
            advisories.append(_advisory(FOG_DISABLED_RULE,
                f"Environment {target['env']} ({name}): fog is disabled on a land map; every shipped land environment uses fog"))
    return advisories


def find_unrecorded_water_rows(context: AgentContext) -> list[dict[str, object]]:
    """A warning row for every wet piece over tools_water.MIN_UNRECORDED_WATER_HECTARES that no recorded River, pond
    or tier basin covers."""
    if context.document.kind != "land":
        return []
    unrecorded: tools_water.UnrecordedWater = tools_water.find_unrecorded_water(context.document)
    return [{"rule": UNRECORDED_WATER_RULE, "title": UNRECORDED_WATER_RULE.replace("_", " ").capitalize(),
             "severity": "warning", "confidence": UNRECORDED_WATER_CONFIDENCE,
             "message": (f"{piece.area_hectares:.1f} ha of ground stands under the water table at "
                         f"[{piece.centre_world[0]:.0f}, {piece.centre_world[1]:.0f}], in no recorded River, pond or "
                         "tier basin: it shows as standing water and the census water gate does not count it. Raise "
                         "that ground over the table (a crater or hollow cut under it), or sink_ponds there."),
             "objectids": [], "position": list(piece.centre_world)}
            for piece in unrecorded.pieces if piece.area_hectares > tools_water.MIN_UNRECORDED_WATER_HECTARES]


def _is_prop(name: str) -> bool:
    return name.upper().startswith(PROP_NAME_PREFIX) or classify_dressing_category(name) in PROP_DRESSING_CATEGORIES


def _is_solid_model_prop(name: str) -> bool:
    """Whether the drawn model encloses what stands inside it: modular architecture (facades, walls, walkways) draws
    open shells, so the crossing count cannot tell inside from beside it (shipped Bespin: 6 street markers before
    facades); its XML obstacle footprint judges it."""
    is_modular: bool = any(part in name.upper() for part in MODULAR_DRESSING_NAME_PARTS)
    return classify_dressing_category(name) in DRAWN_MODEL_CATEGORIES and not is_modular


def _is_drop_marker(row: gameplay.Row) -> bool:
    """Whether units appear at the marker: a Team spawn marker or any reinforcement point."""
    return row.kind is gameplay.Kind.REINFORCEMENT or bool(gameplay.TEAM_SPAWN_PATTERN.match(row.name))


def find_markers_inside_props(context: AgentContext) -> list[dict[str, object]]:
    """A warning row for every spawn or reinforcement marker inside a prop (is_marker_inside_prop)."""
    if context.document.kind != "land":
        return []
    rows: list[gameplay.Row] = list(gameplay.marker_report(context.document, context.provider).rows)
    marker_ids: set[int] = {row.objectid for row in rows}
    drop_markers: list[gameplay.Row] = [row for row in rows if _is_drop_marker(row)]
    if not drop_markers:
        return []
    drawn_triangles_cache: dict[str, np.ndarray | None] = {}
    findings: list[dict[str, object]] = []
    for placed in context.document.objects:
        name: str = context.provider.type_name(placed)
        if placed.objectid in marker_ids or not _is_prop(name):
            continue
        for marker in drop_markers:
            if is_marker_inside_prop(context, placed, name, marker.position, drawn_triangles_cache):
                findings.append(_describe_marker_inside_prop(marker, placed, name))
    return findings


def is_marker_inside_prop(context: AgentContext, placed: ObjectInfo, name: str, marker_world: tuple[float, ...],
                          drawn_triangles_cache: dict[str, np.ndarray | None]) -> bool:
    """Whether the marker's vertex is one of the prop's occupied cells (balance's object_cells, from its XML obstacle
    footprint), or, for rocks and other solid props, the marker is enclosed by the drawn model (is_enclosed_by_model).
    marker_world is (x, y, z); drawn_triangles_cache memoises each type's drawn triangles (None when it draws none)."""
    if math.dist(placed.position[:2], marker_world[:2]) > PROP_SEARCH_WORLD:
        return False
    marker_cell: tuple[int, int] = (round(marker_world[0] / shaping.CELL), round(marker_world[1] / shaping.CELL))
    if marker_cell in context.document.object_cells(placed.objectid):
        return True
    if context.game is None or not _is_solid_model_prop(name):
        return False
    if name not in drawn_triangles_cache:
        drawn_triangles_cache[name] = _read_drawn_triangles(context, name)
    triangles: np.ndarray | None = drawn_triangles_cache[name]
    if triangles is None:
        return False
    # The model turns by its heading plus a quarter turn, as deck_intrusions places it; scenery stands level.
    angle_radians: float = math.radians(float(placed.rotation[2]) + bridge_decks.QUARTER_TURN_DEGREES)
    offset_x: float = marker_world[0] - placed.position[0]
    offset_y: float = marker_world[1] - placed.position[1]
    local_point: tuple[float, float] = (math.cos(angle_radians) * offset_x + math.sin(angle_radians) * offset_y,
                                        -math.sin(angle_radians) * offset_x + math.cos(angle_radians) * offset_y)
    surfaces_world: np.ndarray = measure_surfaces_over_point(triangles, local_point) + float(placed.position[2])
    return is_enclosed_by_model(surfaces_world, float(marker_world[2]))


def is_enclosed_by_model(surfaces_world: np.ndarray, marker_z_world: float) -> bool:
    """The odd-crossing rule of MIN_PROP_SURFACE_HEIGHT_WORLD on the model surfaces straight over the marker."""
    above_world: np.ndarray = np.unique(np.round(surfaces_world[surfaces_world > marker_z_world + MARKER_RAY_LIFT_WORLD],
                                                 SURFACE_ROUND_DIGITS))
    is_odd_crossing: bool = len(above_world) % 2 == 1
    return is_odd_crossing and float(above_world.max()) >= marker_z_world + MIN_PROP_SURFACE_HEIGHT_WORLD


def measure_surfaces_over_point(triangles: np.ndarray, point: tuple[float, float]) -> np.ndarray:
    """The height of every triangle covering the model-local (x, y) point, as placement_tools.measure_highest_surfaces
    finds the highest (the crossing count needs every surface, which that helper does not return); walls seen edge-on
    cover nothing."""
    first: np.ndarray = triangles[:, 0]
    edge_a: np.ndarray = triangles[:, 1, :2] - first[:, :2]
    edge_b: np.ndarray = triangles[:, 2, :2] - first[:, :2]
    determinant: np.ndarray = edge_a[:, 0] * edge_b[:, 1] - edge_a[:, 1] * edge_b[:, 0]
    has_area: np.ndarray = np.abs(determinant) > placement_tools.DEGENERATE_TRIANGLE_AREA_SQUARE_WORLD
    safe_determinant: np.ndarray = np.where(has_area, determinant, 1.0)
    offset: np.ndarray = np.asarray(point) - first[:, :2]
    weight_a: np.ndarray = (offset[:, 0] * edge_b[:, 1] - offset[:, 1] * edge_b[:, 0]) / safe_determinant
    weight_b: np.ndarray = (edge_a[:, 0] * offset[:, 1] - edge_a[:, 1] * offset[:, 0]) / safe_determinant
    tolerance: float = placement_tools.BARYCENTRIC_TOLERANCE
    is_covering: np.ndarray = (has_area & (weight_a >= -tolerance) & (weight_b >= -tolerance)
                               & (weight_a + weight_b <= 1 + tolerance))
    heights: np.ndarray = (first[:, 2] + weight_a * (triangles[:, 1, 2] - first[:, 2])
                           + weight_b * (triangles[:, 2, 2] - first[:, 2]))
    return heights[is_covering]


def _read_drawn_triangles(context: AgentContext, name: str) -> np.ndarray | None:
    assert context.game is not None, "drawn models need configured game data"
    try:
        triangles: np.ndarray = placement_tools.read_drawn_triangles(context.game.data, context.game.catalogue, name)
    except ValueError:
        # A prop without a readable model (a proxy or marker-like type) draws nothing to stand inside.
        return None
    return triangles if len(triangles) else None


def _describe_marker_inside_prop(marker: gameplay.Row, placed: ObjectInfo, name: str) -> dict[str, object]:
    return {"rule": SPAWN_IN_PROP_RULE, "title": "Spawn marker inside a prop", "severity": "warning",
            "confidence": SPAWN_IN_PROP_CONFIDENCE,
            "message": (f"{marker.name} {marker.objectid} at ({marker.position[0]:.0f}, {marker.position[1]:.0f}) "
                        f"stands inside {name} {placed.objectid}. {SPAWN_IN_PROP_REMEDY}"),
            "objectids": [marker.objectid, placed.objectid],
            "position": [float(marker.position[0]), float(marker.position[1])]}


def _advisory(rule: str, message: str) -> dict[str, object]:
    return {"rule": rule, "title": rule.replace("_", " ").capitalize(), "severity": "warning",
            "confidence": ADVISORY_CONFIDENCE, "message": message, "objectids": [], "position": None}


def balance_report(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    if context.document.kind == "space":
        return space_balance_report(context, arguments)
    report: balance.BalanceReport = balance.report(context.document, context.provider,
                            cls=cast(str, arguments.get("class", balance.DEFAULT_CLASS)),
                            speed=cast(float | None, arguments.get("speed")))
    return ToolResult(f"Balance report: {balance.class_label(report.cls)}", {"report": json_value(asdict(report))})


def register_check_tools() -> None:
    reference_spec: ToolSpec = TOOLS["find_regular_shapes"]
    TOOLS["find_regular_shapes"] = replace(reference_spec, description=reference_spec.description +
        " Also detects closed corridor cycles independent of shape; cycles wholly inside recorded agent-built district areas are exempt.")
    register(ToolSpec("choke_report", "Choke report", "Measure every stored layout-plan lane for infantry and vehicles (shortest base-pair paths without a plan), choke widths, nearby objectives and cover. Returns physical versus visual cover evidence, missing-bank repair coordinates and blocked lane positions.",
                      {"type": "object", "properties": {}, "additionalProperties": False}, False, choke_report))
    register(ToolSpec("check_map", "Check map", f"Run the editor lint rules and the in-game blocker rules (spawn markers inside structures, bridge decks off their ground or under dressing); full includes balance path searches. Also warns (spawn_inside_prop) when a Team spawn marker or a reinforcement point stands inside a prop: on one of its occupied cells (the XML obstacle footprint balance uses), or, for rocks and other solid props, enclosed by its drawn model (an odd number of model surfaces straight above it, the highest {MIN_PROP_SURFACE_HEIGHT_WORLD:g} or more over it; arches and platforms it stands under or on do not count).",
                      {"type": "object", "properties": {"full": {"type": "boolean"},
                       "mirror": {"type": "string", "enum": list(symmetry.MODES)}},
                       "additionalProperties": False}, False, check_map))
    register(ToolSpec("balance_report", "Balance report", "Compare land paths by locomotor class, or space straight-line arrivals with field-density hazard penalties.",
                      {"type": "object", "properties": {
                       "class": {"type": "string", "enum": list(balance.CLASSES)},
                       "speed": {"type": "number", "exclusiveMinimum": 0}},
                       "additionalProperties": False}, False, balance_report))
