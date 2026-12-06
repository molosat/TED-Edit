"""Qt-free tool registration, argument validation and document transactions."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from copy import deepcopy
import math
import weakref
from typing import TYPE_CHECKING, Any, Literal

from tededit import kernel
from tededit.document import AgentNotificationFailed, SaveRefused
from tededit.history import History

from .results import (RenderedImage as RenderedImage, ResultSummarizer, ToolResult, summarize_balance_report,
                      summarize_census_comparison, summarize_check_map, summarize_environment_fields,
                      summarize_map_census, summarize_reference_profile)

if TYPE_CHECKING:
    import numpy as np
    from tededit.document import MapDocument
    from tededit.headless import Game
    from tededit.templates import TemplateProvider

MAX_PLANE_VALUES = 65536
MAX_LISTED_OBJECTS = 2000
SCHEMA_KEYWORDS = frozenset((
    "description", "type", "enum", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
    "properties", "required", "additionalProperties", "minItems", "maxItems", "items",
))
SCHEMA_TYPES = frozenset(("object", "array", "string", "boolean", "integer", "number", "null"))


class AgentToolError(Exception):
    """A domain refusal, optionally carrying the partial findings for the caller."""

    def __init__(self, message: str, *, result: ToolResult | None = None) -> None:
        super().__init__(message)
        self.result: ToolResult | None = result


@dataclass
class SaveOptions:
    recompute_lighting: bool = False


@dataclass
class AgentContext:
    document: MapDocument
    game: Game | None
    provider: TemplateProvider
    save_options: SaveOptions = field(default_factory=SaveOptions)
    check_cancelled: Callable[[], None] | None = None
    # Live captures take (camera, size_px) and an optional fog=False keyword for the whole-area overview.
    capture_view: Callable[..., np.ndarray] | None = None
    capture_game_view: Callable[..., np.ndarray] | None = None
    render_diagnostics: list[str] = field(default_factory=list)
    render_deadline_seconds: float | None = None
    # The GC layer runner supplies the brief's pool when the water tool needs a lake fallback.
    campaign_pool: Sequence[Mapping[str, Any]] | None = None


@dataclass(frozen=True)
class ToolSpec:
    name: str
    title: str
    description: str
    input_schema: dict[str, object]
    mutates: bool
    # The arguments are Any: each handler takes its own tool's arguments TypedDict (or dict[str, object]), whose
    # shape the registry checks against input_schema before the call, so no one parameter type fits every handler.
    run: Callable[[AgentContext, Any], ToolResult]
    compute: Callable[[AgentContext, Any], object] | Callable[[object], object] | None = None
    commit: Callable[[AgentContext, object], ToolResult] | None = None
    transaction: Literal["agent_step", "own"] = "agent_step"
    # With capture, the caller retains inputs before the worker runs compute(snapshot).
    capture: Callable[[AgentContext, Any], object] | None = None
    dynamic_properties: Callable[[], dict[str, object]] | None = None
    # Runs before the undo step opens: reading reference maps constructs documents, which a step refuses.
    prepare: Callable[[AgentContext, Any], None] | None = None
    # Live calls can stage an agent_step edit (or a layout plan) on a detached document.
    stage_on_worker: bool = False

    def resolve_schema(self) -> dict[str, Any]:
        schema: dict[str, Any] = deepcopy(self.input_schema)
        if self.dynamic_properties is not None:
            schema["properties"].update(self.dynamic_properties())
        return schema


TOOLS: dict[str, ToolSpec] = {}

# The summary keys a reply over results.REPLY_BUDGET_CHARACTERS carries in place of the whole result
# (server.build_reply_storing_overflow); read_result pages the rest.
# A tool missing here gets results.outline_result, its short top-level values.
RESULT_SUMMARIES: dict[str, ResultSummarizer] = {
    "compare_to_census": summarize_census_comparison,
    "reference_profile": summarize_reference_profile,
    "map_census": summarize_map_census,
    "check_map": summarize_check_map,
    "balance_report": summarize_balance_report,
    "environment_fields": summarize_environment_fields,
}


@dataclass(frozen=True)
class EditGuard:
    """A map rule every mutating tool must keep: capture reads the map before the tool runs; verify raises
    AgentToolError when the tool's edit broke the rule, and _run_spec rolls the edit back."""
    name: str
    capture: Callable[[AgentContext], object]
    verify: Callable[[AgentContext, object], None]


# Registered once each by register_edit_guard (blockers.register_blocker_guard owns the built-in one).
EDIT_GUARDS: list[EditGuard] = []


@dataclass(frozen=True)
class NoStepCall:
    """A mutating tool call that left no undo entry, and how many entries the history held when it ran."""
    title: str
    history_entry_count: int


# Per document, its mutating calls that left no undo entry, oldest first. _run_spec records them; undo_edit counts
# them as calls with nothing to undo (a changed-0 paint left no step, and undo_edit count 2 meant for
# two paints undid an earlier Sculpt).
_NO_STEP_CALLS: weakref.WeakKeyDictionary[MapDocument, list[NoStepCall]] = weakref.WeakKeyDictionary()


def count_history_entries(document: MapDocument) -> int:
    """Every undo entry the document's history has held and still holds; evicted ones keep the count rising."""
    history: History = document.history
    return history.evicted + len(history.labels)


def prune_no_step_calls(document: MapDocument) -> list[NoStepCall]:
    """The document's recorded no-step calls, after dropping those recorded on history entries an undo has since
    removed; the returned list is the stored one, so undo_edit deletes the calls it consumes from it."""
    entry_count: int = count_history_entries(document)
    calls: list[NoStepCall] = [call for call in _NO_STEP_CALLS.get(document, [])
                               if call.history_entry_count <= entry_count]
    _NO_STEP_CALLS[document] = calls
    return calls


def _record_if_no_step(document: MapDocument, spec: ToolSpec, previous_entries: int) -> None:
    if count_history_entries(document) != previous_entries:
        return
    prune_no_step_calls(document).append(NoStepCall(spec.title, previous_entries))


def register_edit_guard(guard: EditGuard) -> None:
    if any(existing.name == guard.name for existing in EDIT_GUARDS):
        raise AgentToolError(f"Edit guard {guard.name!r} is already registered")
    EDIT_GUARDS.append(guard)


def register(spec: ToolSpec) -> ToolSpec:
    if spec.name in TOOLS:
        raise AgentToolError(f"Tool {spec.name!r} is already registered")
    _validate_schema(spec.input_schema, spec.name)
    if spec.transaction not in ("agent_step", "own"):
        raise AgentToolError(f"Unknown transaction {spec.transaction!r}")
    TOOLS[spec.name] = spec
    return spec


def _validate_schema(schema: dict[str, Any], path: str) -> None:
    unsupported: set[str] = set(schema) - SCHEMA_KEYWORDS
    if unsupported:
        raise AgentToolError(f"{path}: unsupported schema keywords {sorted(unsupported)}")
    if "type" in schema and schema["type"] not in SCHEMA_TYPES:
        raise AgentToolError(f"{path}: unsupported schema type {schema['type']!r}")
    if "additionalProperties" in schema and type(schema["additionalProperties"]) is not bool:
        raise AgentToolError(f"{path}: additionalProperties must be boolean")
    for name, child in schema.get("properties", {}).items():
        _validate_schema(child, f"{path}.{name}")
    if "items" in schema:
        _validate_schema(schema["items"], f"{path}[]")


def _validate(value: object, schema: dict[str, Any], path: str) -> None:
    expected: str | None = schema.get("type")
    matches: dict[str, bool] = {
        "object": isinstance(value, dict), "array": isinstance(value, list),
        "string": isinstance(value, str), "boolean": type(value) is bool,
        "integer": type(value) is int, "number": type(value) in (int, float),
        "null": value is None,
    }
    if expected is not None and not matches.get(expected, False):
        raise AgentToolError(f"{path} must be {expected}")
    if "enum" in schema and value not in schema["enum"]:
        raise AgentToolError(f"{path} must be one of {schema['enum']}")
    if type(value) in (int, float):
        if type(value) is float and not math.isfinite(value):
            raise AgentToolError(f"{path} must be finite")
        if "minimum" in schema and value < schema["minimum"]:
            raise AgentToolError(f"{path} must be at least {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise AgentToolError(f"{path} must be at most {schema['maximum']}")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            raise AgentToolError(f"{path} must exceed {schema['exclusiveMinimum']}")
        if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
            raise AgentToolError(f"{path} must be less than {schema['exclusiveMaximum']}")
    if isinstance(value, dict):
        properties: dict[str, Any] = schema.get("properties", {})
        for key, child in value.items():
            if key in properties:
                _validate(child, properties[key], f"{path}.{key}")
            elif schema.get("additionalProperties") is False:
                raise AgentToolError(f"{path}.{key} is not an accepted argument")
        for key in schema.get("required", ()):
            if key not in value:
                raise AgentToolError(f"{path}.{key} is required")
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            raise AgentToolError(f"{path} has too few items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise AgentToolError(f"{path} has too many items")
        if "items" in schema:
            for index, child in enumerate(value):
                _validate(child, schema["items"], f"{path}[{index}]")


def run_tool(context: AgentContext, name: str, arguments: dict[str, object]) -> ToolResult:
    spec: ToolSpec | None = TOOLS.get(name)
    if spec is None:
        raise AgentToolError(f"Unknown tool {name!r}")
    return _run_spec(context, spec, arguments)


def _run_spec(context: AgentContext, spec: ToolSpec, arguments: dict[str, object]) -> ToolResult:
    _validate(arguments, spec.resolve_schema(), spec.name)
    if spec.prepare is not None:
        spec.prepare(context, arguments)
    try:
        if not spec.mutates:
            return spec.run(context, arguments)
        label: str = f"Agent: {spec.title}"
        captures: list[tuple[EditGuard, object]] = [(guard, guard.capture(context)) for guard in EDIT_GUARDS]
        previous_entries: int = count_history_entries(context.document)
        if spec.transaction == "own":
            history: History = context.document.history
            context.document._require_no_stroke()
            result: ToolResult = spec.run(context, arguments)
            _verify_or_undo_own_edit(context, captures, previous_entries)
            current_entries: int = history.evicted + len(history.labels)
            unchanged: bool = result.data.get("changed") is False and current_entries == previous_entries
            if not unchanged:
                history.relabel_newest(label, previous_entries=previous_entries)
            _record_if_no_step(context.document, spec, previous_entries)
            return result
        try:
            with context.document.agent_step(label):
                result = spec.run(context, arguments)
                # Raising inside the step abandons it, so a refused edit leaves the map as it was.
                _verify_edit_guards(context, captures)
        except AgentNotificationFailed as error:
            # The edit already committed; retrying it would repeat the operation.
            return replace(result, warning=str(error))
        _record_if_no_step(context.document, spec, previous_entries)
        return result
    except (kernel.WriteRefusal, SaveRefused) as error:
        raise AgentToolError(str(error)) from error


def _verify_edit_guards(context: AgentContext, captures: list[tuple[EditGuard, object]]) -> None:
    for guard, captured in captures:
        guard.verify(context, captured)


def _verify_or_undo_own_edit(context: AgentContext, captures: list[tuple[EditGuard, object]],
                             previous_entries: int) -> None:
    """Verify an own-transaction tool's edit; its step has already committed, so a refusal undoes the entries it
    added before re-raising."""
    history: History = context.document.history
    try:
        _verify_edit_guards(context, captures)
    except AgentToolError:
        while history.evicted + len(history.labels) > previous_entries and context.document.can_undo:
            context.document.undo()
        assert history.evicted + len(history.labels) == previous_entries, "a refused own-transaction edit was undone"
        raise
