"""Run GC map builds on private background documents and report their results.
The MCP server dispatches these tools and still owns reviewed saves.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from threading import Lock, Thread
from typing import Any, cast
from uuid import uuid4
from weakref import WeakKeyDictionary

from tededit import headless
from tededit.document import SaveResult
from tededit.lint import CAMPAIGN_RULES

from .background import BackgroundSession
from .bridge_protocol import endpoint_directory
from .gc_skeleton import GcSkeleton, plan_brief_skeleton, place_skeleton_markers
from .layer_profiles import ROLE_CAMPAIGN, read_pool_rows
from .map_brief import LAYER_NAMES, MapBrief, ResolvedBrief, brief_to_document, parse_brief, resolve_brief
from .map_layers import NEAREST_COURSE_NOTE, LayerOutcome, complete_rim_outcome, connect_skeleton_sites, run_layer
from .registry import AgentContext, AgentToolError, run_tool
from .results import REPLY_BUDGET_CHARACTERS, ToolResult, json_value, summarize_check_map
from .sessions import SessionTable
from .tools_render import render_view
from .views import review_bounds

MAX_LAYER_NOTES = 3
MAX_NOTE_CHARACTERS = 180


@dataclass
class Build:
    build_id: str
    session_id: str | None = None
    layer: str = "frame"
    result: ToolResult | None = None


_BUILDS: WeakKeyDictionary[SessionTable, dict[str, Build]] = WeakKeyDictionary()
_BUILD_LOCK: Lock = Lock()


def build_map(table: SessionTable, arguments: dict[str, object]) -> ToolResult:
    with _BUILD_LOCK:
        builds: dict[str, Build] = _BUILDS.setdefault(table, {})
        running: Build | None = next((build for build in builds.values() if build.result is None), None)
        if running is not None:
            raise AgentToolError(f"Build {running.build_id} is still running. Use read_build to check it.")
        build: Build = Build(uuid4().hex)
        builds[build.build_id] = build

    try:
        brief: MapBrief = parse_brief(cast(Mapping[str, object], arguments["brief"]))
        game: headless.Game | None = table.configured_game()
        if game is None:
            raise AgentToolError("Building a map needs a configured game folder")
        resolved: ResolvedBrief = resolve_brief(game, brief)
        session: BackgroundSession = cast(BackgroundSession, table.new_background(
            "land", {"width": resolved.side_patches, "height": resolved.side_patches}))
        with _BUILD_LOCK:
            build.session_id = session.session_id
        reply: ToolResult = ToolResult(f"Started build {build.build_id}", {
            "build_id": build.build_id, "session": session.session_id, "brief": _resolved_document(resolved),
        })
        worker: Thread = Thread(target=_run_build, args=(build, session, resolved), name="GC map build", daemon=True)
        worker.start()
    except Exception:
        if build.session_id is not None:
            table.close(build.session_id)
        with _BUILD_LOCK:
            del builds[build.build_id]
        raise
    return reply


def refuse_build_session(table: SessionTable, session_id: str) -> None:
    with _BUILD_LOCK:
        for build in _BUILDS.get(table, {}).values():
            if build.session_id == session_id and build.result is None:
                raise AgentToolError(f"Session belongs to running build {build.build_id}. Use read_build to check it.")


def read_build(table: SessionTable, arguments: dict[str, object]) -> ToolResult:
    build_id: str = str(arguments["build_id"])
    with _BUILD_LOCK:
        build: Build | None = _BUILDS.get(table, {}).get(build_id)
        if build is None:
            raise AgentToolError(f"Unknown build id {build_id!r}")
        if build.result is not None:
            return build.result
        return ToolResult(f"Build {build_id} is running ({build.layer})", {
            "status": "running", "build_id": build_id, "session": build.session_id, "layer": build.layer,
        })


def _resolved_document(resolved: ResolvedBrief) -> dict[str, object]:
    return {**asdict(resolved), "brief": brief_to_document(resolved.brief)}


def _run_build(build: Build, session: BackgroundSession, resolved: ResolvedBrief) -> None:
    try:
        result: ToolResult = _build_working_map(build, session.context, resolved)
    except Exception as error:
        logging.exception("GC map build %s failed", build.build_id)
        result = ToolResult(f"Build {build.build_id} failed during {build.layer}", {
            "status": "failed", "build_id": build.build_id, "session": build.session_id,
            "layer": build.layer, "error": str(error) or type(error).__name__,
        })
    with _BUILD_LOCK:
        build.result = result


def _build_working_map(build: Build, context: AgentContext, resolved: ResolvedBrief) -> ToolResult:
    rows: list[Mapping[str, Any]] = read_pool_rows(context.game, ROLE_CAMPAIGN)
    run_tool(context, "set_map_fields", {"fields": [
        {"name": "map.name", "target": None, "value": resolved.map_name},
        {"name": "map.planet_name", "target": None, "value": resolved.planet_tag},
    ]})
    pool_paths: set[str] = {*resolved.pool_maps, resolved.style_map}
    pool: list[Mapping[str, Any]] = [row for row in rows if row["map"] in pool_paths]
    outcomes: dict[str, LayerOutcome] = {"frame": run_layer(context, "frame", resolved, None, pool)}
    with _BUILD_LOCK:
        build.layer = "skeleton"
    skeleton: GcSkeleton = plan_brief_skeleton(context.document, resolved, rows)
    place_skeleton_markers(context, skeleton)
    for layer in LAYER_NAMES[1:]:
        with _BUILD_LOCK:
            build.layer = layer
        if layer == "gameplay":
            connect_skeleton_sites(context.document, skeleton)
        outcomes[layer] = run_layer(context, layer, resolved, skeleton, pool)
    outcomes["rim"] = complete_rim_outcome(outcomes["rim"], outcomes["water"].rim_failing)

    with _BUILD_LOCK:
        build.layer = "check_map"
    checked: ToolResult = run_tool(context, "check_map", {})
    findings: list[dict[str, Any]] = checked.data["findings"]
    reported_findings: list[dict[str, Any]] = [
        finding for finding in findings
        if finding["severity"] == "error" or finding["rule"] in CAMPAIGN_RULES
    ]
    with _BUILD_LOCK:
        build.layer = "save"
    working_path: Path = endpoint_directory().resolve() / "maps" / f"build-{build.build_id}.ted"
    working_path.parent.mkdir(parents=True, exist_ok=True)
    saved: SaveResult = context.document.save_copy(working_path, recompute_lighting=context.save_options.recompute_lighting)
    if saved.sidecar_error is not None:
        raise AgentToolError(saved.sidecar_error)

    with _BUILD_LOCK:
        build.layer = "overview"
    bounds: tuple[float, float, float, float] = review_bounds(context.document)
    overview: ToolResult = render_view(context, {
        "view": "top", "whole_playable_area": True, "target": [mean(bounds[:2]), mean(bounds[2:])],
    })
    return _build_result(build, resolved, outcomes, working_path, reported_findings, overview)


def _build_result(build: Build, resolved: ResolvedBrief, outcomes: dict[str, LayerOutcome],
                  working_path: Path, findings: list[dict[str, Any]], overview: ToolResult) -> ToolResult:
    scorecard: list[dict[str, object]] = []
    for outcome in outcomes.values():
        row: dict[str, object] = asdict(outcome)
        del row["rim_failing"]
        notes: tuple[str, ...] = outcome.notes
        # The agent needs every gameplay marker shortfall to decide whether to rerun or accept the map.
        if outcome.layer != "gameplay":
            course_notes: tuple[str, ...] = tuple(note for note in notes if note.endswith(NEAREST_COURSE_NOTE))
            other_notes: tuple[str, ...] = tuple(note for note in notes if not note.endswith(NEAREST_COURSE_NOTE))
            available: int = max(0, MAX_LAYER_NOTES - len(course_notes))
            notes = (*course_notes, *other_notes[:available])
        row["notes"] = [note if len(note) <= MAX_NOTE_CHARACTERS else note[:MAX_NOTE_CHARACTERS - 1] + "…"
                        for note in notes]
        scorecard.append(row)
    summary: str = f"Build {build.build_id} finished"
    reply: dict[str, object] = {
        "status": "finished", "build_id": build.build_id, "session": build.session_id,
        "working_path": str(working_path),
        "brief_as_built": {**_resolved_document(resolved),
                           "seeds_used": {layer: outcome.seeds for layer, outcome in outcomes.items()}},
        "scorecard": scorecard,
        "check_map": {
            "errors": [finding for finding in findings if finding["severity"] == "error"],
            "campaign_findings": [finding for finding in findings if finding["rule"] in CAMPAIGN_RULES],
        },
    }
    reply = cast(dict[str, object], json_value(reply))
    if len(f"{summary}\n{json.dumps(reply)}") >= REPLY_BUDGET_CHARACTERS:
        # A single check rule can report thousands of objects; keep counts and representative findings.
        reply["check_map"] = summarize_check_map({"findings": findings})
    return ToolResult(summary, reply, overview.images)
