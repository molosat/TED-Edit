"""The undo_edit agent tool: undo the newest agent edit calls of a session's map, never a user's edit.
Map records an agent step writes to the sidecar (paths, pond, deck, trail and frame records) are in the step and undo
with it; a call that left no step (registry.NoStepCall) counts as a call with nothing to undo; per-session memory
held outside the document is reported, not reverted. There is no redo tool.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, cast

from .registry import (TOOLS, AgentContext, AgentToolError, NoStepCall, ToolSpec, count_history_entries,
                       prune_no_step_calls, register)
from .results import ToolResult
from .tools_review import AGENT_EDIT_LABEL_PREFIX

if TYPE_CHECKING:
    from tededit.document import MapDocument

DEFAULT_UNDO_COUNT = 1
# Per-session memory a tool keeps outside the map, so undoing that tool's step leaves it in place. The relief rerun
# count survives on purpose (tools_relief.MAX_RELIEF_RERUNS); the straight-terrain memories stop the same rejected
# shape being retried.
KEPT_SESSION_MEMORY_BY_TOOL: dict[str, str] = {
    "shape_reference_relief": "shape_reference_relief still counts this call towards its rerun limit and keeps its "
                              "massif cells and valley skeleton until the next shape_reference_relief call",
    "ramp": "a long ramp still counts as this session's one long ramp",
    "carve_path": "a warned straight polyline stays refused if tried again",
    "shape_landform": "its polygon or polyline still counts for the repeated-outline and straight-polyline warnings",
}


def count_newest_agent_steps(labels: tuple[str, ...]) -> int:
    """How many entries at the top of the undo stack are agent steps, up to the first one that is not."""
    agent_steps: int = 0
    for label in reversed(labels):
        if not label.startswith(AGENT_EDIT_LABEL_PREFIX):
            break
        agent_steps += 1
    return agent_steps


def _list_kept_session_memory(undone_labels: list[str]) -> list[str]:
    notes: list[str] = []
    for name, note in KEPT_SESSION_MEMORY_BY_TOOL.items():
        label: str = AGENT_EDIT_LABEL_PREFIX + TOOLS[name].title
        if label in undone_labels:
            notes.append(note)
    return notes


def _require_undoable_agent_steps(document: MapDocument, count: int) -> None:
    labels: tuple[str, ...] = document.history.labels
    if not document.can_undo:
        raise AgentToolError("Nothing to undo: the map has no undo history left, or an editor edit is still open")
    available: int = count_newest_agent_steps(labels)
    if available == 0:
        raise AgentToolError(f"The newest edit {labels[-1]!r} is not an agent step; undo_edit undoes only agent "
                             "steps, so undo user edits in the editor")
    if count > available:
        raise AgentToolError(f"Only {available} agent steps can be undone, not {count}; nothing was undone")


def split_newest_calls(calls: list[NoStepCall], entry_count: int, count: int) -> tuple[int, list[str]]:
    """Walking back count edit calls from the newest: how many of them made undo steps, and the titles of those that
    made none, newest first. A no-step call recorded at the history's current entry count is newer than that entry."""
    step_count: int = 0
    no_step_titles: list[str] = []
    call_index: int = len(calls) - 1
    for _ in range(count):
        is_no_step_newest: bool = call_index >= 0 and calls[call_index].history_entry_count == entry_count - step_count
        if is_no_step_newest:
            no_step_titles.append(calls[call_index].title)
            call_index -= 1
        else:
            step_count += 1
    return step_count, no_step_titles


def undo_edit(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    """Undo the newest count agent edit calls: the steps they made, and the no-step calls among them consumed;
    refuses, undoing nothing, unless every step among them is an agent step."""
    document: MapDocument = context.document
    count: int = cast(int, arguments.get("count", DEFAULT_UNDO_COUNT))
    no_step_calls: list[NoStepCall] = prune_no_step_calls(document)
    step_count, no_step_titles = split_newest_calls(no_step_calls, count_history_entries(document), count)
    if step_count:
        _require_undoable_agent_steps(document, step_count)
    # no_step_calls is registry._NO_STEP_CALLS' stored list: consume the calls counted here.
    del no_step_calls[len(no_step_calls) - len(no_step_titles):]
    undone_labels: list[str] = []
    for _ in range(step_count):
        undone_labels.append(document.history.labels[-1])
        document.undo()
    undone_titles: list[str] = [label.removeprefix(AGENT_EDIT_LABEL_PREFIX) for label in undone_labels]
    remaining_labels: tuple[str, ...] = document.history.labels
    data: dict[str, object] = {
        "undone": undone_titles,
        "no_step_calls": no_step_titles,
        "remaining_agent_steps": count_newest_agent_steps(remaining_labels),
        "remaining_undo_entries": len(remaining_labels),
        "session_memory_kept": _list_kept_session_memory(undone_labels),
    }
    summary: str = f"Undid {step_count} agent steps: {', '.join(undone_titles)}"
    if no_step_titles:
        summary += f"; {len(no_step_titles)} of the {count} calls made no step to undo: {', '.join(no_step_titles)}"
    return ToolResult(summary, data)


def register_undo_tools() -> None:
    # mutates=False: undo restores history entries itself, so the registry must not wrap it in a new agent step.
    register(ToolSpec("undo_edit", "Undo edit",
        "Undo the newest count agent edit calls (default 1), each one whole tool call, with the map records it stored. "
        "A call that changed nothing made no step: it counts towards count, has nothing to undo and is listed in "
        "no_step_calls. Refuses and undoes nothing when fewer agent steps than those calls made are on top of the "
        "history (a user edit in live mode, or nothing left). Returns the undone tool titles, newest first, "
        "no_step_calls, remaining_agent_steps and session_memory_kept: per-session tool memory the undo does not "
        "revert (the relief rerun count survives).", {
            "type": "object",
            "properties": {"count": {"type": "integer", "minimum": 1}},
            "additionalProperties": False,
        }, False, undo_edit))
