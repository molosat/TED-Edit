"""Stage agent edits on a detached document and apply their existing undo records."""

from __future__ import annotations

from collections.abc import Callable
from copy import copy, deepcopy
from dataclasses import dataclass, replace
from typing import cast

import numpy as np

from tededit import headless
from tededit.changes import NOTHING, Change
from tededit.document import OWNED_PLANES, AgentNotificationFailed, MapDocument
from tededit.history import REVERTED, History, Stroke
from tededit.placement_tools import Unresolved
from tededit.templates import TemplateProvider

from .registry import (
    AgentContext,
    ToolSpec,
    _record_if_no_step,
    _run_spec,
    count_history_entries,
)
from .results import ToolResult
from .tools_layout import StoredLayoutPlan
from .tools_review import ReferenceCheckCounts, ReviewState, ensure_review_state
from .tools_terrain import capture_generated_relief

FootprintDimensions = tuple[float, float, float, float]
Footprint = FootprintDimensions | Unresolved | None
Occupancy = tuple[FootprintDimensions, np.ndarray | None]


def _no_geometry(type_crc: int) -> None:
    return None


@dataclass(frozen=True)
class CachedObjectGeometry:
    footprints: dict[int, Footprint]
    occupancies: dict[int, Occupancy | None]
    revision: object

    def read_revision(self) -> object:
        return self.revision


@dataclass(frozen=True)
class StagedTool:
    result: ToolResult
    entry: Stroke | None
    change: Change
    reverted: bool
    layout_plan: StoredLayoutPlan | None
    clamps: int
    layer_names: tuple[str, ...]
    initial_settings_signature: object
    replay_checkpoint: object
    reference_checks: ReferenceCheckCounts | None
    has_read_reference_checks: bool


def detach_context(
    context: AgentContext,
    geometry: CachedObjectGeometry,
    check_cancelled: Callable[[], None],
) -> AgentContext:
    source: MapDocument = context.document
    document: MapDocument = copy(source)
    # Keep the exact preview, operation ancestry and unsaved planes. History,
    # callbacks and derived caches belong to the live document alone.
    source_fields: dict[str, object] = vars(source)
    for name, value in source_fields.items():
        if type(value) in (dict, list, set):
            setattr(document, name, copy(value))
    document.callbacks = []
    document.recovery_hooks = []
    document._missed = set()
    document._held = 0
    document._held_pending = False
    document._held_change = None
    document._stroke_change = None
    document.change = None
    document._derived_reads = {}
    document._field_view_cache = None
    document.history = History(document)
    document.footprint_revision = geometry.read_revision
    document.layer_z_adjust = _no_geometry
    document.shield_occupation = _no_geometry
    document.obstacle_footprint = geometry.footprints.get
    document.occupancy = geometry.occupancies.get
    if source.kind == "land":
        # The live session's generated masks can differ from the sidecar after Undo.
        document._agent_generated_relief = capture_generated_relief(source)
    review_state: ReviewState | None = getattr(source, "_agent_review_state", None)
    if review_state is not None:
        document._agent_review_state = deepcopy(review_state)
    for name in OWNED_PLANES:
        plane: np.ndarray | None = getattr(source, name)
        if plane is not None:
            document._own(**{name: plane.copy()})

    provider: TemplateProvider = copy(context.provider)
    provider.document = document
    provider.names = dict(provider.names)
    provider.game = dict(provider.game)
    game: headless.Game | None = (
        replace(context.game, names=dict(context.game.names))
        if context.game is not None
        else None
    )
    return AgentContext(
        document,
        game,
        provider,
        replace(context.save_options),
        check_cancelled=check_cancelled,
    )


def stage_tool(
    context: AgentContext,
    spec: ToolSpec,
    arguments: dict[str, object],
    geometry: CachedObjectGeometry,
) -> StagedTool:
    document: MapDocument = context.document
    if context.game is not None:
        headless.attach_game(document, context.game)
        resolve_footprint: Callable[[int], Footprint] = document.obstacle_footprint

        def read_footprint(type_crc: int) -> Footprint:
            if type_crc in geometry.footprints:
                return geometry.footprints[type_crc]
            return resolve_footprint(type_crc)

        document.obstacle_footprint = read_footprint
    # Live occupancy treats pending model reads as empty. A worker must use the same answers.
    document.occupancy = geometry.occupancies.get
    change: Change = NOTHING

    def collect_change(changed_document: MapDocument) -> None:
        nonlocal change
        change = change.merge(changed_document.change)

    document.callbacks.append(collect_change)
    try:
        result: ToolResult = _run_spec(context, spec, arguments)
    finally:
        document.callbacks.remove(collect_change)
    entry: Stroke | None = (
        document.history._undo[-1] if document.history.can_undo else None
    )
    review_state: ReviewState | None = getattr(document, "_agent_review_state", None)
    return StagedTool(
        result=result,
        entry=entry,
        change=change,
        reverted=document._run_verdict == REVERTED,
        layout_plan=cast(StoredLayoutPlan | None, document._agent_layout_plan),
        clamps=document.clamps,
        layer_names=document.layer_names,
        initial_settings_signature=document._initial_settings_signature,
        replay_checkpoint=document._replay_checkpoint,
        reference_checks=review_state.reference_checks if review_state is not None else None,
        has_read_reference_checks=review_state is not None and review_state.has_read_reference_checks,
    )


def _apply_staged_entry(
    document: MapDocument, entry: Stroke, staged: StagedTool
) -> None:
    if entry.objects_after is not None:
        document.history.capture_objects()
        document._restore_objects(entry.objects_after, layer_names=staged.layer_names)
    for name, window in entry.planes.items():
        assert window.after is not None, "The worker returns only closed undo entries"
        document.history.capture(name, window.rows, window.columns)
        document._write_window(name, window.rows, window.columns, window.after)
    document._write("clamps", staged.clamps)
    document._initial_settings_signature = staged.initial_settings_signature
    document._replay_checkpoint = staged.replay_checkpoint


def apply_staged_tool(
    document: MapDocument, spec: ToolSpec, staged: StagedTool
) -> ToolResult:
    result: ToolResult = _apply_staged_result(document, spec, staged)
    if staged.has_read_reference_checks:
        review_state: ReviewState = ensure_review_state(document)
        if not review_state.has_read_reference_checks:
            review_state.reference_checks = staged.reference_checks
            review_state.has_read_reference_checks = True
    return result


def _apply_staged_result(
    document: MapDocument, spec: ToolSpec, staged: StagedTool
) -> ToolResult:
    if not spec.mutates:
        document._agent_layout_plan = staged.layout_plan
        return staged.result
    previous_entries: int = count_history_entries(document)
    try:
        with document.agent_step(f"Agent: {spec.title}"):
            if staged.entry is not None:
                _apply_staged_entry(document, staged.entry, staged)
            elif staged.reverted:
                document.history.capture_objects()
                document._run.touched = True
            if staged.change.content:
                document._notify(staged.change)
    except AgentNotificationFailed as error:
        return replace(staged.result, warning=str(error))
    _record_if_no_step(document, spec, previous_entries)
    return staged.result
