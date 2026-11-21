"""Session lifecycle tools, routed by the server outside map-edit transactions. Reviewed saves also write the
per-layer scorecard (tools_review.write_scorecard) beside the map, judging check rules against the planet reference."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Literal, TypedDict, cast

from tededit.document import SaveResult
from tededit import gamedata, kernel, testgame

from .background import BackgroundSession
from .registry import AgentContext, AgentToolError, ToolSpec, register
from .results import ToolResult
from .sessions import Session, SessionTable
from .tools_environment import read_environment_preset
from .tools_review import read_reference_check_counts, register_review_tools, require_save_review, write_scorecard

# the forest run never copied Endor's lights and reviewed under the preset's orange sunrise.
ENVIRONMENT_PLACEHOLDER_NOTE = ("environment_preset is a placeholder; copy_environment from the reference "
                                "before the first compare_views")


def session_result(session: Session) -> ToolResult:
    return ToolResult(
        f"{session.mode.title()} session {session.session_id}",
        {
            "session": session.session_id,
            "mode": session.mode,
            "reference_path": session.reference_path if isinstance(session, BackgroundSession) else None,
            "path": str(session.path) if session.path is not None else None,
        },
    )


def list_sessions(table: SessionTable, arguments: dict[str, object]) -> ToolResult:
    return ToolResult(
        f"{len(table.sessions)} open sessions",
        {
            "sessions": [
                session_result(session).data for session in table.sessions.values()
            ],
        },
    )


def game_folders(table: SessionTable, arguments: dict[str, object]) -> ToolResult:
    return ToolResult(
        "Configured game and mod folders",
        {
            "game": str(table.folders.game) if table.folders.game is not None else None,
            "mod": str(table.folders.mod) if table.folders.mod is not None else None,
        },
    )


def open_map(table: SessionTable, arguments: dict[str, object]) -> ToolResult:
    if arguments["mode"] == "live":
        path: Path | None = Path(str(arguments["path"])) if "path" in arguments else None
        return session_result(table.open_live(path))
    if "path" not in arguments:
        raise AgentToolError("A background session needs a map path")
    path: Path = Path(str(arguments["path"]))
    if path.suffix.lower() != ".ted":
        raise AgentToolError("Map paths must end in .ted")
    return session_result(table.open_background(path))


def new_land_map(table: SessionTable, arguments: dict[str, object]) -> ToolResult:
    result: ToolResult = _create_land_map(table, arguments)
    return replace(result, summary=f"{result.summary}; {ENVIRONMENT_PLACEHOLDER_NOTE}",
                   data={**result.data, "environment_note": ENVIRONMENT_PLACEHOLDER_NOTE})


def _create_land_map(table: SessionTable, arguments: dict[str, object]) -> ToolResult:
    if arguments["mode"] == "live":
        live_arguments: dict[str, object] = dict(arguments)
        if "environment_preset" in live_arguments:
            preset_path: Path = Path(str(live_arguments["environment_preset"])).expanduser()
            if preset_path.is_file():
                live_arguments["environment_preset"] = str(preset_path.resolve())
        return session_result(table.open_live(create="new_land_map", arguments=live_arguments))
    session: Session = table.new_background(
        "land",
        {
            "width": cast(float, arguments["width_patches"]),
            "height": cast(float, arguments["height_patches"]),
        },
    )
    preset: object = arguments.get("environment_preset")
    if preset is not None:
        try:
            context: AgentContext = cast(BackgroundSession, session).context
            context.document.load_environment_set(read_environment_preset(context.game, str(preset)))
        except Exception:
            table.close(session.session_id)
            raise
    return session_result(session)


def new_space_map(table: SessionTable, arguments: dict[str, object]) -> ToolResult:
    if arguments["mode"] == "live":
        return session_result(table.open_live(create="new_space_map", arguments=arguments))
    return session_result(
        table.new_background(
            "space",
            {
                "width": cast(float, arguments["width"]),
                "height": cast(float, arguments["height"]),
            },
        )
    )


def save_map(table: SessionTable, arguments: dict[str, object]) -> ToolResult:
    live_session: Session = table.get(str(arguments["session"]))
    if live_session.mode == "live":
        live_result: ToolResult = live_session.call("save_map", {key: value for key, value in arguments.items() if key == "unreviewed_reason"})
        return replace(live_result, data={**session_result(live_session).data, **live_result.data})
    session: BackgroundSession = cast(
        BackgroundSession, table.get(str(arguments["session"]))
    )
    if session.reference_path is not None and session.path is None:
        raise AgentToolError("This is a read-only game/mod reference; use save_map_as to write a user path")
    if session.path is None:
        raise AgentToolError("This map has no path; use save_map_as")
    reason: str | None = require_save_review(session.context, arguments)
    # Background saves run outside the tool runner, so its prepare hook does not read the reference for them.
    read_reference_check_counts(session.context)
    saved: SaveResult = session.context.document.save(
        backup=True, recompute_lighting=session.context.save_options.recompute_lighting,
        bake_when_clean=True)
    return _saved_result(session, saved, reason)


def save_map_as(table: SessionTable, arguments: dict[str, object]) -> ToolResult:
    live_session: Session = table.get(str(arguments["session"]))
    if live_session.mode == "live":
        live_target: Path = Path(str(arguments["path"])).expanduser().resolve()
        table.require_available(live_target, except_session=live_session.session_id)
        live_result: ToolResult = live_session.call("save_map_as", {"path": str(live_target),
            **{key: value for key, value in arguments.items() if key == "unreviewed_reason"}})
        return replace(live_result, data={**session_result(live_session).data, **live_result.data})
    session: BackgroundSession = cast(
        BackgroundSession, table.get(str(arguments["session"]))
    )
    target: Path = Path(str(arguments["path"])).expanduser().resolve()
    if target.suffix.lower() != ".ted":
        raise AgentToolError("Map paths must end in .ted")
    # A shipped or mod map saved under a new name is a copy of someone else's
    # map, not a new one; the agent must state that the user asked for a variant.
    if session.reference_path is not None and not arguments.get("derived_from_reference", False):
        raise AgentToolError(
            f"This session is the reference map {session.reference_path}. Build new maps from new_land_map or "
            "new_space_map; pass derived_from_reference=true only when the user asked to modify or derive from "
            "this map")
    table.require_available(target, except_session=session.session_id)
    reason: str | None = require_save_review(session.context, arguments)
    read_reference_check_counts(session.context)
    saved: SaveResult = session.context.document.save_copy(
        target, backup=True, recompute_lighting=session.context.save_options.recompute_lighting)
    return _saved_result(session, saved, reason)


def save_reviewed_map(table: SessionTable, arguments: dict[str, object]) -> ToolResult:
    # Direct MCP transport calls retain session writer and reference-copy protections.
    if "session" not in arguments:
        raise AgentToolError("save_reviewed_map requires session; prefer save_map or save_map_as")
    return save_map_as(table, arguments) if "path" in arguments else save_map(table, arguments)


def _saved_result(session: Session, saved: SaveResult, reason: str | None) -> ToolResult:
    if saved.sidecar_error is not None:
        raise AgentToolError(saved.sidecar_error)
    result: ToolResult = session_result(session)
    return ToolResult(
        f"Saved {saved.path}",
        {
            **result.data,
            "written": saved.written,
            **({"unreviewed_reason": reason} if reason is not None else {}),
            "backup_path": str(saved.backup_path)
            if saved.backup_path is not None
            else None,
            **write_scorecard(session.context, saved.path),
        },
    )


def close_map(table: SessionTable, arguments: dict[str, object]) -> ToolResult:
    session_id: str = str(arguments["session"])
    session: Session = table.get(session_id)
    if session.mode == "live":
        session.call("close_map", {})
    table.close(session_id)
    return ToolResult("Closed map", {"session": session_id})


class GameTestSummary(TypedDict):
    path: str | None
    dirty: bool
    kind: Literal["land", "space"]


def test_in_game(table: SessionTable, arguments: dict[str, object]) -> ToolResult:
    session: Session = table.get(str(arguments["session"]))
    state: GameTestSummary = cast(GameTestSummary, session.call("map_summary", {}).data)
    if state["path"] is None or state["dirty"]:
        raise AgentToolError("Save this map before testing in game; unsaved or dirty maps cannot be tested")
    if table.folders.game is None or table.folders.mod is None:
        raise AgentToolError("Configure both game and mod folders in TED-Edit before testing")
    if "slot" in arguments:
        slot: str = str(arguments["slot"])
    else:
        slots: list[str] = testgame.slot_names(gamedata.GameData(table.folders.game), state["kind"])
        if not slots:
            raise AgentToolError("No shipped test slots found for this map kind; supply a listed skirmish slot")
        slot = slots[0]
    if not slot.upper().startswith(f"_MP_{str(state['kind']).upper()}_"):
        raise AgentToolError("The test slot must match the map kind")
    mod: Path = testgame.check_destination(table.folders.game, table.folders.mod, slot)
    installed: Path = mod / "Data/Art/Maps" / f"{slot.upper()}.TED"
    installed.parent.mkdir(parents=True, exist_ok=True)
    # Use Save's installer so a slot collision preserves the previous map before replacement.
    backup_path: Path | None = kernel.install_document(installed, Path(state["path"]).read_bytes(), backup=True)
    testgame.launch(table.folders.game, table.folders.mod, bool(arguments.get("windowed", True)))
    return ToolResult(f"Installed {installed} and launched the game; select the map by its stored name in skirmish",
                      {"installed": str(installed), "slot": slot,
                       "backup_path": str(backup_path) if backup_path is not None else None})


SESSION_HANDLERS: dict[str, Callable[[SessionTable, dict[str, object]], ToolResult]] = {
    "list_sessions": list_sessions,
    "game_folders": game_folders,
    "open_map": open_map,
    "new_land_map": new_land_map,
    "new_space_map": new_space_map,
    "save_map": save_map,
    "save_reviewed_map": save_reviewed_map,
    "save_map_as": save_map_as,
    "close_map": close_map,
    "test_in_game": test_in_game,
}


def _require_server(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    raise AgentToolError("Session tools must be called through the MCP server")


def register_session_tools() -> None:
    register_review_tools()
    mode: dict[str, object] = {"type": "string", "enum": ["live", "background"]}
    path: dict[str, object] = {"type": "string"}
    patches: dict[str, object] = {"type": "integer", "minimum": 1}
    extent: dict[str, object] = {"type": "number", "exclusiveMinimum": 0}
    schemas: dict[str, dict[str, object]] = {
        "list_sessions": {},
        "game_folders": {},
        "open_map": {"path": path, "mode": mode},
        "new_land_map": {
            "width_patches": patches,
            "height_patches": patches,
            "mode": mode,
            "environment_preset": path,
        },
        "new_space_map": {"width": extent, "height": extent, "mode": mode},
        "save_map": {"session": path, "unreviewed_reason": path},
        "save_map_as": {"session": path, "path": path, "unreviewed_reason": path, "derived_from_reference": {
            "type": "boolean",
            "description": "True only when the user asked to modify or derive from the opened reference map."}},
        "close_map": {"session": path},
        "test_in_game": {"session": path, "slot": path, "windowed": {"type": "boolean"}},
    }
    for name, properties in schemas.items():
        required: list[str] = [key for key in properties if key not in ("environment_preset", "derived_from_reference", "unreviewed_reason")]
        if name == "open_map":
            required.remove("path")
        if name == "test_in_game":
            required = ["session"]
        description: str = ("Ask the user first. Install a saved, clean map in a test slot and launch the game."
                            if name == "test_in_game" else
                            f"{name.replace('_', ' ')}. Choose live or background explicitly when opening or creating. "
                            "For complete maps follow the make_land_map or make_space_map prompt.")
        register(
            ToolSpec(
                name,
                name.replace("_", " ").title(),
                description,
                {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                    "additionalProperties": False,
                },
                False,
                _require_server,
            )
        )
