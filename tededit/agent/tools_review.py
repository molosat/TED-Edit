"""Scored agent review records, layer gates and guarded saves; editor Save remains independent.
record_review cross-checks rows against measurable facts (open findings, base plate facts, the edits since the
last review) and checks each low score's evidence against the gates compare_to_census, check_map and
playability_report last remembered here. Saves write the per-layer scorecard. Session-tool registration exposes the
review tool and the live save transport. The only measuring here is check_map's lint rules, run once per session on
the planet reference (a check rule passes at the reference's rate; C1 per length of playable edge, the outside-bounds
budget other tools read) and for C9 after the save's bake, and the reference's find_regular_shapes counts per kind,
read once per session when an overview row first claims a favourable score.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field, fields as dataclass_fields, replace
import json
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, cast

from tededit import fields, headless, lint, shaping, tactical
from tededit.agent.authoring import sites
from tededit.document import MapDocument, SaveResult
from tededit.templates import TemplateProvider
from .registry import TOOLS, AgentContext, AgentToolError, ToolSpec, register
from .results import ToolResult, json_value
from . import blockers, layer_profiles, regularity

if TYPE_CHECKING:
    from .views import CarvedCorridorDepth

MIN_REVIEW_SCORE = 1
MAX_REVIEW_SCORE = 5
MIN_SAVE_SCORE = 4
REVIEW_DEFECTS = (
    "tray rim", "stretched cliff texture", "bare base plate", "repeating blotch pattern",
    "confetti scatter", "ring road", "mirrored halves", "straight canyon segment",
    "identical facades", "black shadow slabs", "missing landmark", "straight terrain band",
    "busy relief", "rock-painted hills", "square base plate", "foreign pavement", "hard terrain step",
    "props over the map edge", "bare steep slope", "none",
)
# The tools whose edits can fix each defect. an earlier run repeated "busy relief" after five quadrant scale_heights
# calls and the stop rule ended a map with four unnamed defects, so a repeat must follow one of these edits.
REVIEW_DEFECT_FIX_TOOLS: dict[str, tuple[str, ...]] = {
    "tray rim": ("frame_map", "shape_landform", "sculpt", "offset_heights"),
    # with no facing tool listed, the agent hand-painted polygons on channel walls (projection agreement 0.18).
    "stretched cliff texture": ("paint_cliff_facings", "paint_texture", "auto_paint", "scatter_objects",
                                "place_landmark"),
    "bare base plate": ("build_base_site", "scatter_objects", "place_objects"),
    "repeating blotch pattern": ("paint_texture", "auto_paint"),
    "confetti scatter": ("scatter_objects", "edit_objects"),
    "ring road": ("carve_path", "paint_texture", "apply_layout"),
    "mirrored halves": ("place_landmark", "shape_landform", "sculpt", "paint_texture"),
    "straight canyon segment": ("carve_path", "shape_landform", "sculpt"),
    "identical facades": ("edit_objects", "place_objects"),
    "black shadow slabs": ("edit_objects", "place_objects"),
    "missing landmark": ("place_landmark", "place_objects"),
    # erosion carves dendritic rills and cannot remove a band; wide sculpt smoothing leaves ring edges and
    # round_heights terraces. busy relief is lumps without massifs, which shape_reference_relief's massifs
    # fix; a steep-capped shape_landform cannot, and smooth_relief only for fine folds on open ground.
    "straight terrain band": ("sculpt", "shape_landform", "offset_heights"),
    "busy relief": ("shape_reference_relief", "smooth_relief"),
    "rock-painted hills": ("paint_texture", "auto_paint"),
    "square base plate": ("build_base_site",),
    "foreign pavement": ("build_base_site", "paint_texture"),
    "hard terrain step": ("sculpt", "erode", "offset_heights", "scale_heights", "plateau", "shape_landform"),
    "props over the map edge": ("edit_objects", "scatter_objects"),
    "bare steep slope": ("scatter_objects", "place_objects", "place_landmark", "paint_texture", "sculpt"),
}
# find_regular_shapes kinds that name a review defect directly (W8-terrain adds both kinds).
FINDING_KIND_DEFECTS: dict[str, str] = {"rectangular_patch": "square base plate", "edge_overhang": "props over the map edge"}
# an earlier run 520-wide canyon ended 43 units deep with 14-degree sides and read as a swale.
CANYON_MIN_WIDTH_WORLD = 300.0
CANYON_MIN_READABLE_DEPTH_WORLD = 60.0
BASE_ROW_LABEL = re.compile(r"base (\d+)")
AGENT_EDIT_LABEL_PREFIX = "Agent: "
# The layered method's build order; every review row and gate belongs to one layer.
LAYER_NAMES = ("frame", "relief", "water", "routes", "paint", "dressing", "set_pieces", "gameplay", "look")
# a score below MIN_SAVE_SCORE counts only with a failing gate on its layer or a
# second view showing the same defect. Unverified rows neither block saving nor count toward a repeated defect.
EVIDENCE_GATE = "gate"
EVIDENCE_SECOND_VIEW = "second view"
EVIDENCE_UNVERIFIED = "unverified"
EVIDENCE_NOT_NEEDED = "not needed"
# A cited gate_value matches the remembered gate within this share, so a value copied from the result verifies.
GATE_VALUE_MATCH_TOLERANCE_RATIO = 0.01
# Scorecard statuses, worst first: a verified defect repeated after a fixing edit, a remembered gate failing, every
# remembered gate passing, nothing remembered for the layer.
STATUS_NOT_AT_G4 = "not_at_g4"
STATUS_GATE_FAILING = "gate_failing"
STATUS_PASSED = "passed"
STATUS_UNMEASURED = "unmeasured"
SCORECARD_SUFFIX = ".scorecard.json"
CENSUS_GATE_SOURCE = "compare_to_census"
CHECK_GATE_SOURCE = "check_map"
GAMEPLAY_CATEGORY_METRIC_PREFIX = "gameplay_"
# Census metric names by layer. Layer-profile metrics take their layer from layer_profiles; the rest match by prefix,
# first match wins. Space metrics match none and stay out of the scorecard (space maps are not layered).
PROFILE_LAYERS: dict[str, str] = {"water": "water", "routes": "routes", "paint": "paint", "tiers": "relief",
                                  "route_purpose": "routes", "forest": "dressing", "woodland": "dressing"}
METRIC_PREFIX_LAYERS: tuple[tuple[str, str], ...] = (
    ("rim_", "frame"), ("longest_uncovered_rim", "frame"),
    ("water_", "water"), ("pond_", "water"),
    ("route_", "routes"), ("lane_", "routes"), ("purpose_", "routes"),
    ("paint_", "paint"), ("texture_", "paint"), ("top_", "paint"), ("rock_texture", "paint"), ("patch_tone", "paint"),
    ("steep_non_rock", "paint"), ("base_plate_contrast", "paint"),
    ("tier_", "relief"), ("slope_band_", "relief"), ("height_band_", "relief"), ("playable_", "relief"),
    ("relief_", "relief"), ("fine_relief", "relief"), ("mean_slope", "relief"), ("standard_deviation", "relief"),
    ("neighbour_rms", "relief"), ("straight_", "relief"), ("regular_arc", "relief"),
    ("object_", "dressing"), ("density_per_hectare", "dressing"), ("category_count", "dressing"),
    ("distinct_type_count", "dressing"), ("base_dressing", "dressing"),
    ("urban_", "set_pieces"), ("rampart_", "set_pieces"), ("landmark_", "set_pieces"),
    (GAMEPLAY_CATEGORY_METRIC_PREFIX, "gameplay"), ("layout_mirror", "gameplay"), ("symmetry_score", "gameplay"),
)
# check_map rules (tededit.lint.TITLES) by the layer that fixes them. tools_check.ADVISORY_RULES (environment advice)
# are left out: they are advice, not gates, and never fail a layer (9 shipped maps failed look on
# single_land_environment).
CHECK_RULE_LAYERS: dict[str, str] = {
    "C1": "dressing", "C2": "dressing", "C3": "dressing", "C4": "gameplay", "C5": "gameplay", "C6": "gameplay",
    "C7": "gameplay", "C8": "water", "C9": "look", "C10": "look", "C11": "gameplay", "C12": "look",
    "C13": "gameplay", "C14": "gameplay", "C15": "gameplay",
    blockers.RULE_SPAWN_IN_STRUCTURE: "gameplay", blockers.RULE_DECK_GROUND: "routes",
    blockers.RULE_DRESSING_ON_DECK: "dressing", blockers.RULE_OBJECT_ON_DECK: "routes",
    blockers.RULE_TEAM_DROP_RING_CROWDED: "gameplay", blockers.RULE_TEAM_WITHOUT_POINT: "gameplay",
    blockers.RULE_SPAWN_OFF_GROUND: "gameplay", blockers.RULE_PAD_BLOCKED: "gameplay",
    blockers.RULE_AI_OPENING: "gameplay",
    # tools_check.SPAWN_IN_PROP_RULE, spelled out: tools_check imports this module.
    "spawn_inside_prop": "gameplay",
}
CHECK_FAILING_SEVERITIES = ("error", "warning")
# C1, C2 and C5 kept every map from G4 though the planet reference raises them too, so a check rule
# passes when this map raises it at no higher a count per object than the reference does. The reference is not
# checked for C6 (balance path searches, which check_map skips unless full) or C10 (the mod folder's lobby preview).
REFERENCE_UNCHECKED_RULES = ("C6", "C10")
# Rules raised once per map, not per object (C5 lobby seats, C9 stale lighting): an object count says nothing about
# how often they can fire, so they pass at no higher a raw count than the reference's.
WHOLE_MAP_CHECK_RULES = ("C5", "C9")
# Stale lighting: check_map runs before the save bakes the lighting, so the scorecard reads it again after the save.
LIGHTING_STALE_RULE = "C9"
# objects outside the playable bounds are border scenery, so C1 passes at no more of them per length of
# playable edge than the reference stands. Unlike a rate per object, that limit is known before dressing, and
# frame_map's fills, generate_woodland's outer margin and scatter_objects share it as one budget.
OUTSIDE_BOUNDS_RULE = "C1"


@dataclass(frozen=True)
class GateResult:
    metric: str
    value: float
    layer: str
    source: str            # the tool whose last result holds the gate
    is_passing: bool
    # On a check_map gate judged against the planet reference: the count its rate per object (C1: per length of
    # playable edge) allows on this map.
    reference_limit: float | None = None


@dataclass(frozen=True)
class Scorecard:
    layer: str
    gates: tuple[GateResult, ...]
    status: str


@dataclass(frozen=True)
class ReviewRow:
    view_label: str
    reference_shows: str
    mine_shows: str
    worst_defect: str
    score: int
    layer: str
    gate_metric: str | None = None
    gate_value: float | None = None
    second_view: str | None = None
    # One of the EVIDENCE_ values, judged by record_review.
    evidence: str = EVIDENCE_UNVERIFIED

    @property
    def is_verified_defect(self) -> bool:
        return self.evidence in (EVIDENCE_GATE, EVIDENCE_SECOND_VIEW)


@dataclass(frozen=True)
class ReviewRecord:
    edit_generation: int
    rows: tuple[ReviewRow, ...]
    # Undo entries ever pushed when the record was made; later entries are the edits since this review.
    history_depth: int = 0


@dataclass(frozen=True)
class ReferenceCheckCounts:
    map_path: str
    object_count: int
    failing_counts: dict[str, int]   # by check rule, counted as read_check_gates counts
    playable_perimeter_world: float
    # The reference's objects outside its playable bounds, by type, commonest first.
    outside_type_counts: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class OutsideBoundsBudget:
    """The C1 limit as a count of objects outside the playable bounds, and how many already stand there."""
    limit_count: int
    outside_count: int
    reference_count_per_world: float      # the reference's outside objects per world unit of playable edge
    reference_type_counts: tuple[tuple[str, int], ...]

    @property
    def left_count(self) -> int:
        return max(self.limit_count - self.outside_count, 0)


@dataclass
class ReviewState:
    edit_generation: int = 0
    records: list[ReviewRecord] = field(default_factory=list)
    required_view_labels: tuple[str, ...] = ()
    # The gates of each gate tool's last result, keyed by tool name; a new result replaces its tool's gates.
    gates: dict[str, tuple[GateResult, ...]] = field(default_factory=dict)
    # The reference's check_map counts are cached so each layer can reuse the same review budget.
    reference_checks: ReferenceCheckCounts | None = None
    has_read_reference_checks: bool = False
    reference_check_request: tuple[str, str | None] | None = None
    # That reference's find_regular_shapes count per kind, measured once by read_reference_finding_counts.
    reference_finding_counts: dict[str, int] | None = None

    def _on_document_changed(self, document: MapDocument) -> None:
        # Saved-state and selection notifications do not invalidate a visual review.
        if document.change.content and not getattr(document, "saving", False):
            self.edit_generation += 1


def ensure_review_state(document: MapDocument) -> ReviewState:
    state: ReviewState | None = getattr(document, "_agent_review_state", None)
    if state is None:
        state = ReviewState(edit_generation=document.revision)
        document._agent_review_state = state
        # MapDocument emits changes for both GUI and agent edits, including Undo.
        document.callbacks.append(state._on_document_changed)
    return state


def record_review(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    rows: list[dict[str, object]] = cast(list[dict[str, object]], arguments["rows"])
    reviewed: list[ReviewRow] = []
    for row in rows:
        for name in ("view_label", "reference_shows", "mine_shows"):
            if not str(row[name]).strip():
                raise AgentToolError(f"record_review: {name} must be non-empty")
        reviewed.append(ReviewRow(**row))
    labels: list[str] = [row.view_label for row in reviewed]
    if len(labels) != len(set(labels)):
        raise AgentToolError("record_review: each view_label must be unique")
    state: ReviewState = ensure_review_state(context.document)
    missing: set[str] = set(state.required_view_labels) - set(labels)
    if missing:
        raise AgentToolError("record_review: required comparison rows missing: " + ", ".join(sorted(missing)))
    overviews: list[ReviewRow] = [row for row in reviewed
        if row.view_label.strip().casefold().startswith("whole playable area")]
    if any(row.score >= MIN_SAVE_SCORE or row.worst_defect == "none" for row in overviews):
        _refuse_favourable_overview(context)
        from .views import measure_carved_corridor_depths  # deferred: views loads the renderer stack

        corridors: tuple[CarvedCorridorDepth, ...] = measure_carved_corridor_depths(context.document)
        _refuse_shallow_canyon(corridors)
        _refuse_shallow_river_water(context, corridors)
    _refuse_unearned_base_rows(context, reviewed)
    _refuse_unaddressed_repeats(context.document, state, reviewed)
    judged: list[ReviewRow] = []
    unverified: list[dict[str, str]] = []
    gates: list[GateResult] = list_judged_gates(context.document)
    for row in reviewed:
        evidence, reason = _judge_evidence(state, gates, row, reviewed)
        judged.append(replace(row, evidence=evidence))
        if reason:
            unverified.append({"view_label": row.view_label, "reason": reason})
    record: ReviewRecord = ReviewRecord(state.edit_generation, tuple(judged), _measure_history_depth(context.document))
    state.records.append(record)
    summary: str = "Recorded scored visual review"
    if unverified:
        summary += (f"; {len(unverified)} low rows are unverified (no failing gate on their layer or second view) "
                    "and do not block saving")
    return ToolResult(summary, {**asdict(record), "unverified_rows": unverified,
                                "layers_not_at_g4": find_layers_not_at_g4(state)})


def _judge_evidence(state: ReviewState, gates: list[GateResult], row: ReviewRow,
                    reviewed: list[ReviewRow]) -> tuple[str, str]:
    """(EVIDENCE_ value, why a low row is unverified or "")."""
    if row.score >= MIN_SAVE_SCORE:
        return EVIDENCE_NOT_NEEDED, ""
    if row.gate_metric is not None:
        return _judge_gate_citation(state, gates, row)
    if row.second_view is not None:
        return _judge_second_view(row, reviewed)
    return EVIDENCE_UNVERIFIED, "cites neither gate_metric with gate_value nor second_view"


def _judge_gate_citation(state: ReviewState, gates: list[GateResult], row: ReviewRow) -> tuple[str, str]:
    failing: list[GateResult] = [gate for gate in gates if gate.metric == row.gate_metric and not gate.is_passing]
    if not failing:
        sources: str = ", ".join(sorted(state.gates)) or "no gate tool has run"
        return EVIDENCE_UNVERIFIED, f"{row.gate_metric} is not a failing gate in the last results ({sources})"
    gate: GateResult = failing[0]
    if gate.layer != row.layer:
        return EVIDENCE_UNVERIFIED, f"{gate.metric} belongs to the {gate.layer} layer, not {row.layer}"
    if row.gate_value is None:
        return EVIDENCE_UNVERIFIED, f"cite gate_value {gate.value:g} with {gate.metric}"
    tolerance: float = abs(gate.value) * GATE_VALUE_MATCH_TOLERANCE_RATIO
    if abs(row.gate_value - gate.value) > tolerance:
        return EVIDENCE_UNVERIFIED, f"gate_value {row.gate_value:g} is not {gate.source}'s {gate.metric} {gate.value:g}"
    return EVIDENCE_GATE, ""


def _judge_second_view(row: ReviewRow, reviewed: list[ReviewRow]) -> tuple[str, str]:
    other: ReviewRow | None = next((item for item in reviewed if item.view_label == row.second_view), None)
    if other is None or other.view_label == row.view_label:
        return EVIDENCE_UNVERIFIED, f"second_view {row.second_view!r} is not another row of this review"
    if other.worst_defect != row.worst_defect or row.worst_defect == "none":
        return EVIDENCE_UNVERIFIED, f"second_view {other.view_label!r} does not show {row.worst_defect}"
    return EVIDENCE_SECOND_VIEW, ""


def remember_gates(document: MapDocument, source: str, gates: tuple[GateResult, ...]) -> None:
    """Replace source's remembered gates with its latest result's; record_review and the scorecard read them."""
    ensure_review_state(document).gates[source] = gates


def classify_metric_layer(metric: str) -> str | None:
    """The layer a census metric judges; None for metrics outside the layered land method (space)."""
    for profile, (profile_type, prefix) in layer_profiles.LAYER_TYPES_AND_METRIC_PREFIXES.items():
        if metric in {prefix + item.name for item in dataclass_fields(profile_type)}:
            return PROFILE_LAYERS[profile]
    return next((layer for prefix, layer in METRIC_PREFIX_LAYERS if metric.startswith(prefix)), None)


def read_census_gates(comparison: dict[str, Any]) -> tuple[GateResult, ...]:
    """A compare_to_census result's gates: every layered metric, failing when it is a far departure, plus each
    gameplay category with its placed count."""
    failing: set[str] = {departure["metric"] for departure in comparison["far_outside_iqr"]}
    values: dict[str, float] = {name: float(measured["value"]) for name, measured in comparison["metrics"].items()}
    for requirement in comparison["gameplay_completeness"]["requirements"]:
        values[GAMEPLAY_CATEGORY_METRIC_PREFIX + requirement["category"]] = float(requirement["count"])
    gates: list[GateResult] = []
    for metric, value in values.items():
        layer: str | None = classify_metric_layer(metric)
        if layer is not None:
            gates.append(GateResult(metric, value, layer, CENSUS_GATE_SOURCE, metric not in failing))
    return tuple(gates)


def read_check_gates(findings: list[dict[str, object]]) -> tuple[GateResult, ...]:
    """check_map's gates: one per CHECK_RULE_LAYERS rule (advisories are not gates), valued by its error and warning
    count, failing above zero; list_judged_gates later passes a rule the planet reference raises as often."""
    counts: dict[str, int] = count_failing_check_rules(
        [(cast(str, finding["rule"]), cast(str, finding["severity"])) for finding in findings])
    return tuple(GateResult(rule, float(count), CHECK_RULE_LAYERS[rule], CHECK_GATE_SOURCE, count == 0)
                 for rule, count in counts.items())


def count_failing_check_rules(rule_severities: list[tuple[str, str]]) -> dict[str, int]:
    """Each CHECK_RULE_LAYERS rule's count of errors and warnings among (rule, severity) findings."""
    counts: dict[str, int] = dict.fromkeys(CHECK_RULE_LAYERS, 0)
    for rule, severity in rule_severities:
        if severity in CHECK_FAILING_SEVERITIES and rule in counts:
            counts[rule] += 1
    return counts


def prepare_reference_check_counts(context: AgentContext, arguments: dict[str, object]) -> None:
    """record_review's and save_reviewed_map's prepare hook: reference maps are read before the tool runs."""
    reference_map: str | None = cast(str | None, arguments.get("reference_map"))
    if reference_map is None:
        read_reference_check_counts(context)
    else:
        read_reference_check_counts(context, reference_map)


def read_reference_check_counts(context: AgentContext, reference_map: str | None = None) -> None:
    """Read check_map counts from a named map or the planet reference for the document's role."""
    from .tools_relief import _open_named_reference
    from .tools_terrain import open_planet_reference

    state: ReviewState = ensure_review_state(context.document)
    role: str = layer_profiles.read_document_role(context.document)
    previous: tuple[str, str | None] | None = state.reference_check_request
    request: tuple[str, str | None] = (role, reference_map)
    is_cached_request: bool = previous == request or (previous is None and reference_map is None)
    if state.has_read_reference_checks and is_cached_request:
        return
    planet: str = str(fields.read_value(context.document, "map.planet_name") or "")
    found: tuple[str, MapDocument] | None = None
    if reference_map is not None:
        if context.game is None or context.document.kind != "land":
            raise AgentToolError("reference_map needs a land document and configured game")
        found = _open_named_reference(context.game, reference_map)
    elif context.game is not None and planet and context.document.kind == "land":
        side_world: float = (max(context.document.heights.shape) - 1) * shaping.CELL
        found = open_planet_reference(context.game, planet, role, side_world=side_world)
    counts: ReferenceCheckCounts | None = None
    if found is not None:
        assert context.game is not None, "reference check counts need a configured game"
        counts = measure_reference_check_counts(context.game, *found)
    state.reference_checks = counts
    state.has_read_reference_checks = True
    state.reference_check_request = request
    state.reference_finding_counts = None


def measure_reference_check_counts(game: headless.Game, map_path: str,
                                   reference_document: MapDocument) -> ReferenceCheckCounts:
    rules: tuple[str, ...] = tuple(rule for rule in lint.RULES if rule not in REFERENCE_UNCHECKED_RULES)
    provider: TemplateProvider = headless.provider_for(reference_document, game)
    findings: tuple[lint.Finding, ...] = lint.check_map(
        reference_document, provider, rules=rules, tactical_table=tactical.table(game.data, space=False))
    counts: dict[str, int] = count_failing_check_rules([(finding.rule, finding.severity) for finding in findings])
    outside_types: Counter[str] = Counter(
        provider.type_name(placed).upper() for placed in reference_document.objects
        if not is_inside_playable(reference_document, placed.position[0], placed.position[1]))
    return ReferenceCheckCounts(map_path, len(reference_document.objects), {rule: counts[rule] for rule in rules},
                                measure_playable_perimeter_world(reference_document), tuple(outside_types.most_common()))


def read_playable_rect(document: MapDocument) -> tuple[float, float, float, float]:
    """The playable bounds as (min x, min y, max x, max y); the whole terrain when the map stores none."""
    bounds: tuple[tuple[float, float], tuple[float, float]] | None = document.playable_bounds()
    if bounds is None:
        rows: int
        columns: int
        rows, columns = document.heights.shape
        return 0.0, 0.0, (columns - 1) * shaping.CELL, (rows - 1) * shaping.CELL
    (first_x, first_y), (second_x, second_y) = bounds
    return min(first_x, second_x), min(first_y, second_y), max(first_x, second_x), max(first_y, second_y)


def is_inside_playable(document: MapDocument, x_world: float, y_world: float) -> bool:
    """lint C1's test: a point on the bounds is inside."""
    min_x, min_y, max_x, max_y = read_playable_rect(document)
    return min_x <= x_world <= max_x and min_y <= y_world <= max_y


def measure_playable_perimeter_world(document: MapDocument) -> float:
    min_x, min_y, max_x, max_y = read_playable_rect(document)
    return 2 * ((max_x - min_x) + (max_y - min_y))


def measure_outside_bounds_limit(reference_checks: ReferenceCheckCounts, document: MapDocument) -> float:
    """The C1 count the reference's outside objects per length of playable edge allow on this map's edge."""
    return (reference_checks.failing_counts[OUTSIDE_BOUNDS_RULE] * measure_playable_perimeter_world(document)
            / reference_checks.playable_perimeter_world)


def read_outside_bounds_budget(document: MapDocument) -> OutsideBoundsBudget | None:
    """The C1 budget from the reference counts a prepare hook read (read_reference_check_counts); None without a
    planet reference, where C1 is judged on its own and nothing is budgeted."""
    # Read without ensure_review_state: attaching a state inside a tool's undo step is a refused direct write, and a
    # document without one has no reference counts yet.
    state: ReviewState | None = getattr(document, "_agent_review_state", None)
    reference_checks: ReferenceCheckCounts | None = None if state is None else state.reference_checks
    if reference_checks is None or OUTSIDE_BOUNDS_RULE not in reference_checks.failing_counts:
        return None
    outside_count: int = sum(not is_inside_playable(document, placed.position[0], placed.position[1])
                             for placed in document.objects)
    return OutsideBoundsBudget(
        math.floor(measure_outside_bounds_limit(reference_checks, document)), outside_count,
        reference_checks.failing_counts[OUTSIDE_BOUNDS_RULE] / reference_checks.playable_perimeter_world,
        reference_checks.outside_type_counts)


def judge_check_gate(gate: GateResult, reference_checks: ReferenceCheckCounts, document: MapDocument) -> GateResult:
    """The check_map gate passing when this map raises its rule at no higher a count per object than the reference,
    for a WHOLE_MAP_CHECK_RULES rule at no higher a raw count, and for C1 at no more per length of playable edge."""
    reference_count: int = reference_checks.failing_counts[gate.metric]
    if gate.metric in WHOLE_MAP_CHECK_RULES:
        return replace(gate, is_passing=gate.value <= reference_count, reference_limit=float(reference_count))
    if gate.metric == OUTSIDE_BOUNDS_RULE:
        outside_limit: float = measure_outside_bounds_limit(reference_checks, document)
        return replace(gate, is_passing=gate.value <= outside_limit, reference_limit=outside_limit)
    object_count: int = len(document.objects)
    # Cross-multiplied, so equal rates compare exactly.
    is_passing: bool = gate.value * reference_checks.object_count <= reference_count * object_count
    reference_limit: float = reference_count * object_count / reference_checks.object_count
    return replace(gate, is_passing=is_passing, reference_limit=reference_limit)


def list_judged_gates(document: MapDocument) -> list[GateResult]:
    """Every remembered gate, a check_map rule judged against the planet reference's counts when they were read."""
    state: ReviewState = ensure_review_state(document)
    gates: list[GateResult] = []
    for source, source_gates in state.gates.items():
        for gate in source_gates:
            is_reference_judged: bool = (source == CHECK_GATE_SOURCE and state.reference_checks is not None
                                         and gate.metric in state.reference_checks.failing_counts)
            gates.append(judge_check_gate(gate, state.reference_checks, document)
                         if is_reference_judged else gate)
    return gates


def remember_baked_lighting_gate(context: AgentContext) -> None:
    """Replace the remembered C9 gate with the rule as it reads after the save's bake; without a remembered check_map
    result the gate stays unmeasured, as every check rule does."""
    state: ReviewState = ensure_review_state(context.document)
    if CHECK_GATE_SOURCE not in state.gates:
        return
    findings: tuple[lint.Finding, ...] = lint.check_map(context.document, context.provider,
                                                         rules=(LIGHTING_STALE_RULE,))
    count: int = count_failing_check_rules([(finding.rule, finding.severity) for finding in findings])[
        LIGHTING_STALE_RULE]
    state.gates[CHECK_GATE_SOURCE] = tuple(
        replace(gate, value=float(count), is_passing=count == 0) if gate.metric == LIGHTING_STALE_RULE else gate
        for gate in state.gates[CHECK_GATE_SOURCE])


def find_layers_not_at_g4(state: ReviewState) -> dict[str, str]:
    """Layers whose verified low-score defect appeared again after an edit, with that defect (the
    same defect twice means report the layer, not stop the run)."""
    first_seen: dict[tuple[str, str], int] = {}
    reported: dict[str, str] = {}
    for record in state.records:
        for row in record.rows:
            if not row.is_verified_defect:
                continue
            earlier: int = first_seen.setdefault((row.layer, row.worst_defect), record.edit_generation)
            if earlier < record.edit_generation:
                reported.setdefault(row.layer, row.worst_defect)
    return reported


def read_reference_finding_counts(context: AgentContext) -> dict[str, int] | None:
    """The planet reference's find_regular_shapes count per kind, the reference read_reference_check_counts picked
    (record_review's prepare hook); None without one."""
    from .tools_reference import count_reference_findings

    state: ReviewState = ensure_review_state(context.document)
    if state.reference_checks is None:
        return None
    if state.reference_finding_counts is None:
        counts: dict[str, int]
        _, counts = count_reference_findings(context, state.reference_checks.map_path)
        state.reference_finding_counts = counts
    return state.reference_finding_counts


def _refuse_favourable_overview(context: AgentContext) -> None:
    from .tools_reference import read_team_base_positions

    from .views import find_model_extent_lookup

    findings: list[regularity.Finding] = regularity.find_regular_shapes(
        context.document, context.check_cancelled, team_base_positions=read_team_base_positions(context),
        look_up_model_extent=find_model_extent_lookup(context))["findings"]
    reference_counts: dict[str, int] | None = read_reference_finding_counts(context)
    if reference_counts is not None:
        # A shipped map is acceptable by definition, so a kind open at most as often as on the planet reference is
        # the reference's style, not a defect.
        session_counts: Counter[str] = Counter(item["kind"] for item in findings)
        findings = [item for item in findings if session_counts[item["kind"]] > reference_counts.get(item["kind"], 0)]
    if not findings:
        return
    names: str = "; ".join(f"{item['kind']} ({item['layer']}) at {item['location']}" for item in findings)
    defects: list[str] = sorted({FINDING_KIND_DEFECTS[item["kind"]] for item in findings if item["kind"] in FINDING_KIND_DEFECTS})
    named: str = f" Record the defect: {', '.join(defects)}." if defects else ""
    raise AgentToolError("record_review: overview cannot score 4 or 5 or claim worst_defect none "
                         "while find_regular_shapes has open findings: " + names + named)


def _refuse_shallow_canyon(corridors: tuple[CarvedCorridorDepth, ...]) -> None:
    # A wet River's depth is fixed by its water (bed one pond depth under the table), and carve_path refuses a deeper
    # one, so a wide River could never pass the canyon rule; _refuse_shallow_river_water judges it instead.
    shallow: list[CarvedCorridorDepth] = [item for item in corridors
        if not item.is_wet_river and item.width_world_units > CANYON_MIN_WIDTH_WORLD
        and item.depth_world_units < CANYON_MIN_READABLE_DEPTH_WORLD]
    if not shallow:
        return
    names: str = "; ".join(f"{item.path_name} {item.depth_world_units:.0f} deep x {item.width_world_units:.0f} wide"
                           for item in shallow)
    raise AgentToolError(f"record_review: overview cannot score 4 or 5 or claim worst_defect none while a carved "
                         f"canyon wider than {CANYON_MIN_WIDTH_WORLD:g} is shallower than "
                         f"{CANYON_MIN_READABLE_DEPTH_WORLD:g} world units: {names}. "
                         "Record the defect: straight canyon segment.")


def _refuse_shallow_river_water(context: AgentContext, corridors: tuple[CarvedCorridorDepth, ...]) -> None:
    """Refuse while a wet River's water stands shallower than MIN_RIVER_WATER_POND_DEPTH_RATIO of the learned pond
    depth, the rule carve_path warns by."""
    rivers: list[CarvedCorridorDepth] = [item for item in corridors if item.is_wet_river]
    if not rivers:
        return
    from .tools_terrain import MIN_RIVER_WATER_POND_DEPTH_RATIO
    from .tools_water import read_learned_pond_depth_world  # deferred: tools_water loads the paint and object stack

    min_water_depth_world: float = read_learned_pond_depth_world(context) * MIN_RIVER_WATER_POND_DEPTH_RATIO
    shallow: list[CarvedCorridorDepth] = [item for item in rivers
                                          if cast(float, item.water_depth_world_units) < min_water_depth_world]
    if not shallow:
        return
    names: str = "; ".join(f"{item.path_name} water {cast(float, item.water_depth_world_units):.1f} deep"
                           for item in shallow)
    raise AgentToolError(f"record_review: overview cannot score 4 or 5 or claim worst_defect none while a wet River's "
                         f"water is shallower than {min_water_depth_world:.1f} world units "
                         f"({MIN_RIVER_WATER_POND_DEPTH_RATIO:.0%} of the planet's pond depth): {names}. Undo it and "
                         "carve again without carve_depth: the bed then stands one pond depth under the water table.")


def _refuse_unearned_base_rows(context: AgentContext, reviewed: list[ReviewRow]) -> None:
    favourable: dict[str, ReviewRow] = {}
    for row in reviewed:
        match: re.Match[str] | None = BASE_ROW_LABEL.fullmatch(row.view_label.strip().casefold())
        if match and (row.score >= MIN_SAVE_SCORE or row.worst_defect == "none"):
            favourable[f"team:{int(match.group(1)):02d}"] = row
    if not favourable:
        return
    for facts in sites.measure_base_plate_facts(context.document, context.provider):
        row: ReviewRow | None = favourable.get(facts.team_key)
        if row is None:
            continue
        if facts.is_foreign_pavement:
            raise AgentToolError(
                f"record_review: {row.view_label} cannot score 4 or 5 or claim none: its plate is {facts.pad_texture}, "
                f"pavement on a {facts.family} planet. Record the defect: foreign pavement.")
        if facts.is_square:
            raise AgentToolError(
                f"record_review: {row.view_label} cannot score 4 or 5 or claim none: "
                f"{facts.outline_straight_share_ratio:.2f} of its plate outline runs straight (square from "
                f"{sites.PLATE_SQUARE_MIN_STRAIGHT_SHARE_RATIO:g}). Record the defect: square base plate.")


def _measure_history_depth(document: MapDocument) -> int:
    return document.history.evicted + len(document.history.entries()[0])


def _read_edits_since(document: MapDocument, history_depth: int) -> tuple[str, ...]:
    """Undo labels pushed since ``history_depth``; an undo past it drops those edits from the list."""
    undo_labels: tuple[str, ...] = document.history.entries()[0]
    return undo_labels[max(0, history_depth - document.history.evicted):]


def _refuse_unaddressed_repeats(document: MapDocument, state: ReviewState, reviewed: list[ReviewRow]) -> None:
    # Re-recording without any edit is a correction, not a repeat after a fix attempt.
    if not state.records or state.records[-1].edit_generation == state.edit_generation:
        return
    previous: ReviewRecord = state.records[-1]
    previous_defects: set[str] = {row.worst_defect for row in previous.rows} - {"none"}
    edits: tuple[str, ...] = _read_edits_since(document, previous.history_depth)
    for row in reviewed:
        if row.worst_defect not in previous_defects:
            continue
        fix_tools: tuple[str, ...] = REVIEW_DEFECT_FIX_TOOLS[row.worst_defect]
        fix_labels: set[str] = {AGENT_EDIT_LABEL_PREFIX + TOOLS[name].title for name in fix_tools}
        if fix_labels & set(edits):
            continue
        raise AgentToolError(
            f"record_review: the last edits ({_summarize_edits(edits)}) do not address {row.worst_defect}; "
            f"fix it with {', '.join(fix_tools)}, or name the defect you actually see.")


def _summarize_edits(edits: tuple[str, ...]) -> str:
    if not edits:
        return "none"
    counts: dict[str, int] = {}
    for label in edits:
        name: str = label.removeprefix(AGENT_EDIT_LABEL_PREFIX)
        counts[name] = counts.get(name, 0) + 1
    return ", ".join(f"{name} x{count}" if count > 1 else name for name, count in counts.items())


def require_save_review(context: AgentContext, arguments: dict[str, object]) -> str | None:
    if not str(fields.read_value(context.document, "map.name") or "").strip():
        raise AgentToolError("Set map.name to a non-empty map name before saving")
    # An unreviewed_reason excuses the review, never a defect that stops play in game.
    blockers.refuse_saving_over_blockers(context)
    reason: object = arguments.get("unreviewed_reason")
    if reason is not None:
        if not isinstance(reason, str) or not reason.strip():
            raise AgentToolError("unreviewed_reason must be a non-empty string")
        return reason
    state: ReviewState = ensure_review_state(context.document)
    if not state.records or state.records[-1].edit_generation != state.edit_generation:
        raise AgentToolError("Record a review with record_review after the last edit before saving")
    missing: set[str] = set(state.required_view_labels) - {row.view_label for row in state.records[-1].rows}
    if missing:
        raise AgentToolError("Record a review including required comparison rows before saving: "
                             + ", ".join(sorted(missing)))
    reported: dict[str, str] = find_layers_not_at_g4(state)
    blocking: list[ReviewRow] = [row for row in state.records[-1].rows
                                 if row.score < MIN_SAVE_SCORE and row.is_verified_defect and row.layer not in reported]
    if blocking:
        names: str = ", ".join(f"{row.view_label} ({row.layer}: {row.worst_defect})" for row in blocking)
        raise AgentToolError(f"Verified review score is below {MIN_SAVE_SCORE} for {names}; fix the defect and record "
                             "a new review before saving (a repeat after a fixing edit reports the layer not at G4)")
    return None


def build_scorecard(document: MapDocument) -> tuple[Scorecard, ...]:
    """One Scorecard per LAYER_NAMES layer from the remembered gates and the repeated verified defects."""
    state: ReviewState = ensure_review_state(document)
    reported: dict[str, str] = find_layers_not_at_g4(state)
    gates: list[GateResult] = list_judged_gates(document)
    scorecard: list[Scorecard] = []
    for layer in LAYER_NAMES:
        layer_gates: tuple[GateResult, ...] = tuple(gate for gate in gates if gate.layer == layer)
        status: str = STATUS_PASSED if layer_gates else STATUS_UNMEASURED
        if any(not gate.is_passing for gate in layer_gates):
            status = STATUS_GATE_FAILING
        if layer in reported:
            status = STATUS_NOT_AT_G4
        scorecard.append(Scorecard(layer, layer_gates, status))
    return tuple(scorecard)


def write_scorecard(context: AgentContext, map_path: Path) -> dict[str, object]:
    """Re-read C9 into the remembered gates after the save's bake, write the scorecard beside the just-saved map_path
    (SCORECARD_SUFFIX) and return the save result's scorecard fields."""
    remember_baked_lighting_gate(context)
    scorecard: tuple[Scorecard, ...] = build_scorecard(context.document)
    layers: list[object] = cast(list[object], json_value([asdict(item) for item in scorecard]))
    # G4 means every layer gate passed; a reported or failing layer is honest but not G4.
    is_at_g4: bool = all(item.status in (STATUS_PASSED, STATUS_UNMEASURED) for item in scorecard)
    target: Path = map_path.with_name(map_path.name + SCORECARD_SUFFIX)
    target.write_text(json.dumps({"map": map_path.name, "is_at_g4": is_at_g4, "layers": layers}, indent=1),
                      encoding="utf-8")
    return {"scorecard": layers, "scorecard_path": str(target), "is_at_g4": is_at_g4}


def save_reviewed_map(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    # Live saves validate and write in one GUI-thread tool dispatch, avoiding an edit/preflight race.
    reason: str | None = require_save_review(context, arguments)
    document: MapDocument = context.document
    saved: SaveResult
    if "path" in arguments:
        target: Path = Path(str(arguments["path"]))
        if target.suffix.lower() != ".ted":
            raise AgentToolError("Map paths must end in .ted")
        saved = document.save_copy(target, backup=True,
                                   recompute_lighting=context.save_options.recompute_lighting)
    else:
        if document.path is None:
            raise AgentToolError("This map has no path; use save_map_as")
        saved = document.save(backup=True, bake_when_clean=True,
                              recompute_lighting=context.save_options.recompute_lighting)
    if saved.sidecar_error is not None:
        raise AgentToolError(saved.sidecar_error)
    return ToolResult(f"Saved {saved.path}", {
        "path": str(document.path) if document.path else None, "written": saved.written,
        "backup_path": str(saved.backup_path) if saved.backup_path else None,
        **({"unreviewed_reason": reason} if reason is not None else {}),
        **write_scorecard(context, Path(saved.path)),
    })


def register_review_tools() -> None:
    text: dict[str, object] = {"type": "string"}
    properties: dict[str, object] = {
        "view_label": text, "reference_shows": text, "mine_shows": text,
        "worst_defect": {"type": "string", "enum": list(REVIEW_DEFECTS)},
        "score": {"type": "integer", "minimum": MIN_REVIEW_SCORE, "maximum": MAX_REVIEW_SCORE},
        "layer": {"type": "string", "enum": list(LAYER_NAMES)},
        "gate_metric": {"type": "string", "description": "A failing gate's metric from the last compare_to_census, "
                        "check_map (rule id) or playability_report, on this row's layer."},
        "gate_value": {"type": "number", "description": "That gate's value as its result reported it."},
        "second_view": {"type": "string", "description": "Another row's view_label showing the same worst_defect."},
    }
    evidence: tuple[str, ...] = ("gate_metric", "gate_value", "second_view")
    register(ToolSpec("record_review", "Record review", f"Record evidence and a score for each reviewed view after editing, naming the layer that carries the defect ({', '.join(LAYER_NAMES)}). A score below {MIN_SAVE_SCORE} counts only with evidence: gate_metric and gate_value of a failing gate on that layer, or second_view naming another row showing the same defect; otherwise it is stored unverified and does not block saving. A verified defect repeated after a fixing edit marks its layer not_at_g4 (report it and continue) instead of stopping. Include whole playable area (top) when compare_views produced it. Overview rows cannot score 4 or 5 or claim none with open find_regular_shapes findings or while a carved canyon wider than {CANYON_MIN_WIDTH_WORLD:g} is shallower than {CANYON_MIN_READABLE_DEPTH_WORLD:g} world units; base N rows cannot while that base's plate is pavement on a natural planet or a square plate. Repeating the previous review's worst_defect needs an edit since then with a tool that fixes it.",
        {"type": "object", "properties": {"reference_map": text, "rows": {"type": "array", "minItems": 1,
         "items": {"type": "object", "properties": properties,
                   "required": [name for name in properties if name not in evidence],
                   "additionalProperties": False}}}, "required": ["rows"], "additionalProperties": False},
        False, record_review, prepare=prepare_reference_check_counts))
    register(ToolSpec("save_reviewed_map", "Save reviewed map", "Guarded live save transport; prefer save_map or save_map_as.",
        {"type": "object", "properties": {"path": text, "unreviewed_reason": text, "session": text, "reference_map": text},
         "additionalProperties": False}, False, save_reviewed_map, prepare=prepare_reference_check_counts))
