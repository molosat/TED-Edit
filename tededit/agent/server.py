"""Official MCP stdio adapter; tool registration, request wiring and the reply budget live here. A result over the
budget stays whole in the server's ResultStore, which the read_result tool pages.
mcp, anyio and guidance (which imports mcp) are imported inside functions: the MCP SDK is the optional agent extra,
and main checks for it before anything needs it."""

from __future__ import annotations

import base64
import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from functools import partial
from importlib.util import find_spec
from typing import TYPE_CHECKING

from .registry import (RESULT_SUMMARIES, TOOLS, AgentContext, AgentToolError, ToolSpec, _validate, register,
                       run_tool)
from .results import (REPLY_BUDGET_CHARACTERS, SUMMARY_TEXT_MAX_CHARACTERS, ResultStore, ResultSummarizer,
                      ToolResult, measure_key_characters, outline_result, read_result_page)
from .sessions import SessionTable
from .map_brief import BRIEF_INPUT_SCHEMA
from .map_builder import build_map, read_build, refuse_build_session
from .register_clients import (
    RegistrationPlan, apply_registration, installed_server_executable,
    planned_registration, production_roaming_root,
)
from .tools_render import register_render_tools
from .tools_sessions import SESSION_HANDLERS, register_session_tools

if TYPE_CHECKING:
    from mcp.server import Server

MCP_EXTRA_REQUIRED_MESSAGE = "The MCP server needs the agent extra: pip install tededit[agent]."
MCP_EXTRA_MISSING_EXIT_CODE = 1
READ_RESULT_TOOL = "read_result"
READ_BUILD_TOOL = "read_build"
READ_BUILD_WAIT_SECONDS = 60
READ_BUILD_CHECK_INTERVAL_SECONDS = 0.5
TABLE_HANDLERS: dict[str, Callable[[SessionTable, dict[str, object]], ToolResult]] = {
    **SESSION_HANDLERS, "build_map": build_map, READ_BUILD_TOOL: read_build,
}


# _on_mcp_tool_called answers read_result through read_stored_result: only the server holds the ResultStore.
def _require_server_store(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    raise AgentToolError("read_result must be called through the MCP server")


def _require_server_build(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    raise AgentToolError("build_map and read_build must be called through the MCP server")


def register_read_result_tool() -> None:
    register(ToolSpec(
        READ_RESULT_TOOL, "Read result",
        f"Page a result whose reply was over the {REPLY_BUDGET_CHARACTERS}-character budget. Read-only. key_path "
        "selects a value by dot-separated keys and list indices (metrics.relief_blob_kurtosis, maps.3); offset "
        "continues a long value at the next_offset the previous page gave.",
        {"type": "object", "properties": {
            "result_id": {"type": "string"},
            "key_path": {"type": "string", "description": "Default: the whole result."},
            "offset": {"type": "integer", "minimum": 0, "description": "Characters into the value's JSON; default 0."},
        }, "required": ["result_id"], "additionalProperties": False},
        False, _require_server_store))


register_session_tools()
register_render_tools()
register_read_result_tool()
register(ToolSpec(
    "build_map", "Build map",
    ("Start a background Galactic Conquest land map build from a brief. Use read_build to follow it. "
     "Map generation is a Preview: tell the user the result is a first version that may need hand edits."),
    {"type": "object", "properties": {"brief": BRIEF_INPUT_SCHEMA},
     "required": ["brief"], "additionalProperties": False},
    False, _require_server_build,
))
register(ToolSpec(
    READ_BUILD_TOOL, "Read build",
    "Read a map build's current layer or its finished scorecard, working path and overview.",
    {"type": "object", "properties": {"build_id": {"type": "string"}},
     "required": ["build_id"], "additionalProperties": False},
    False, _require_server_build,
))

# These queries read configured game data; the temporary context is never a map session.
SESSION_OPTIONAL_TOOLS = frozenset((
    "list_reference_maps", "reference_profile", "map_census", "list_bridges", "list_terrain_textures",
    "list_palettes", "list_backdrop_types", "object_catalogue", "preview_brief",
))


def tool_schema(name: str) -> dict[str, object]:
    schema: dict[str, object] = TOOLS[name].resolve_schema()
    if name not in TABLE_HANDLERS and name != READ_RESULT_TOOL:
        properties: dict[str, object] = dict(schema.get("properties", {}))
        properties["session"] = {"type": "string"}
        schema["properties"] = properties
        if name not in SESSION_OPTIONAL_TOOLS:
            schema["required"] = [*schema.get("required", []), "session"]
    return schema


def read_stored_result(stored_results: ResultStore, arguments: dict[str, object]) -> ToolResult:
    _validate(arguments, tool_schema(READ_RESULT_TOOL), READ_RESULT_TOOL)
    try:
        return read_result_page(stored_results, arguments)
    except LookupError as error:
        # A dropped id or a wrong key path is the agent's to correct, so it is a refusal naming what exists.
        raise AgentToolError(str(error)) from error


def call_tool(
    table: SessionTable, name: str, arguments: dict[str, object]
) -> ToolResult:
    if name not in TOOLS:
        raise AgentToolError(f"Unknown tool {name!r}")
    _validate(arguments, tool_schema(name), name)
    try:
        if "session" in arguments:
            refuse_build_session(table, str(arguments["session"]))
        if name in TABLE_HANDLERS:
            return TABLE_HANDLERS[name](table, arguments)
        if name in SESSION_OPTIONAL_TOOLS and "session" not in arguments:
            return run_tool(table.reference_context(), name, arguments)
        session_id: str = str(arguments["session"])
        return table.get(session_id).call(
            name, {key: value for key, value in arguments.items() if key != "session"}
        )
    except AgentToolError:
        raise
    except Exception as error:
        raise AgentToolError(str(error)) from error


async def wait_for_build_progress(table: SessionTable, arguments: dict[str, object]) -> ToolResult:
    import anyio

    result: ToolResult = call_tool(table, READ_BUILD_TOOL, arguments)
    initial_layer: object = result.data.get("layer")
    deadline_seconds: float = anyio.current_time() + READ_BUILD_WAIT_SECONDS
    # A layer change is enough progress to return even while the build is running.
    while result.data.get("status") == "running" and result.data.get("layer") == initial_layer:
        remaining_seconds: float = deadline_seconds - anyio.current_time()
        if remaining_seconds <= 0:
            break
        await anyio.sleep(min(READ_BUILD_CHECK_INTERVAL_SECONDS, remaining_seconds))
        result = call_tool(table, READ_BUILD_TOOL, arguments)
    return result


def build_reply_storing_overflow(stored_results: ResultStore, name: str,
                                 result: ToolResult) -> tuple[str, dict[str, object]]:
    """The reply text and structured data. A result over the budget is kept whole in stored_results, and the reply
    carries the tool's summary keys (registry.RESULT_SUMMARIES) plus its result id."""
    reply_data: dict[str, object] = dict(result.data)
    summary: str = result.summary
    if result.warning is not None:
        reply_data["warning"] = result.warning
        summary += "\nWarning: " + result.warning
    text: str = summary + "\n" + json.dumps(reply_data)
    if len(text) <= REPLY_BUDGET_CHARACTERS:
        return text, reply_data
    paging: dict[str, object] = {
        "result_id": stored_results.keep(result.data), "full_result_characters": len(text),
        "full_result_key_characters": measure_key_characters(result.data)}
    if result.warning is not None:
        paging["warning"] = result.warning
    summary_text: str = (summary[:SUMMARY_TEXT_MAX_CHARACTERS]
                         + f"\nOver the {REPLY_BUDGET_CHARACTERS}-character reply budget ({len(text)} characters): "
                         f"this reply holds the summary keys; read the rest with read_result result_id "
                         f"{paging['result_id']}.")
    summarize: ResultSummarizer = RESULT_SUMMARIES.get(name, outline_result)
    reply_data = {**summarize(result.data), **paging}
    text = summary_text + "\n" + json.dumps(reply_data)
    if len(text) > REPLY_BUDGET_CHARACTERS:
        # A declared summary can outgrow the budget on an unusually large result; the outline of short values fits.
        reply_data = {**outline_result(result.data), **paging}
        text = summary_text + "\n" + json.dumps(reply_data)
    assert len(text) <= REPLY_BUDGET_CHARACTERS, f"{name}'s reply outline is {len(text)} characters"
    return text, reply_data


def create_server(table: SessionTable | None = None) -> Server:
    import anyio
    from mcp import types
    from mcp.server import Server, ServerRequestContext
    from . import guidance

    sessions: SessionTable = table if table is not None else SessionTable()
    stored_results: ResultStore = ResultStore()
    tool_call_lock: anyio.Lock = anyio.Lock()

    async def _on_mcp_prompts_requested(
        context: ServerRequestContext, params: types.PaginatedRequestParams | None
    ) -> types.ListPromptsResult:
        return guidance.list_prompts()

    async def _on_mcp_prompt_requested(
        context: ServerRequestContext, params: types.GetPromptRequestParams
    ) -> types.GetPromptResult:
        return guidance.get_prompt(params.name, params.arguments or {})

    async def _on_mcp_tools_requested(
        context: ServerRequestContext, params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        return types.ListToolsResult(
            tools=[
                types.Tool(
                    name=spec.name,
                    title=spec.title,
                    description=spec.description,
                    input_schema=tool_schema(spec.name),
                )
                for spec in TOOLS.values()
            ]
        )

    async def _on_mcp_tool_called(
        context: ServerRequestContext, params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        result: ToolResult
        try:
            if params.name == READ_RESULT_TOOL:
                # Paging only reads the store, which the event loop alone touches, so it needs no worker or lock.
                result = read_stored_result(stored_results, params.arguments or {})
            elif params.name == READ_BUILD_TOOL:
                # Other tools can run while this request waits for the build worker.
                result = await wait_for_build_progress(sessions, params.arguments or {})
            else:
                # Background renders and verification must leave the MCP event loop
                # free to drain replies and handle other requests in the same batch.
                async with tool_call_lock:
                    result = await anyio.to_thread.run_sync(
                        partial(call_tool, sessions, params.name, params.arguments or {})
                    )
        except AgentToolError as error:
            partial_data: dict[str, object] | None = None
            if error.result is not None:
                partial_data = build_reply_storing_overflow(stored_results, params.name, error.result)[1]
            return types.CallToolResult(
                is_error=True,
                content=[types.TextContent(type="text", text=str(error))],
                structured_content=partial_data,
            )
        reply_text, reply_data = build_reply_storing_overflow(stored_results, params.name, result)
        content: list[types.TextContent | types.ImageContent] = [
            types.TextContent(type="text", text=reply_text)
        ]
        content.extend(
            types.ImageContent(
                type="image",
                mime_type=image.mime_type,
                data=base64.b64encode(image.png).decode("ascii"),
            )
            for image in result.images
        )
        return types.CallToolResult(content=content, structured_content=reply_data)

    return Server(
        "tededit",
        on_list_tools=_on_mcp_tools_requested,
        on_call_tool=_on_mcp_tool_called,
        on_list_prompts=_on_mcp_prompts_requested,
        on_get_prompt=_on_mcp_prompt_requested,
    )


async def serve_stdio() -> None:
    from mcp.server.stdio import stdio_server

    server: Server = create_server()
    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


def main(argv: list[str] | None = None) -> int:
    if find_spec("mcp") is None:
        print(MCP_EXTRA_REQUIRED_MESSAGE, file=sys.stderr)
        return MCP_EXTRA_MISSING_EXIT_CODE

    import anyio

    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="TED-Edit local MCP server")
    parser.add_argument("--register", choices=("claude_desktop", "claude_code"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--config-root", type=Path, help="Isolated Windows profile root (overrides production locations)")
    parser.add_argument("--exe", type=Path, help="Installed tededit-mcp executable")
    parser.add_argument("--render-host", action="store_true", help=argparse.SUPPRESS)
    options: argparse.Namespace = parser.parse_args(argv)
    if options.render_host:
        from .render_host import main as render_main

        return render_main()
    if options.register:
        executable: Path = options.exe or installed_server_executable()
        try:
            config_root: Path = options.config_root if options.config_root is not None else Path.home()
            roaming_root: Path | None = (production_roaming_root()
                                        if options.config_root is None and options.register == "claude_desktop"
                                        else None)
            plan: RegistrationPlan = planned_registration(options.register, executable, config_root,
                                                          roaming_root=roaming_root)
            print(plan.describe())
            if not options.dry_run:
                apply_registration(plan)
        except (OSError, ValueError) as error:
            parser.exit(1, f"Registration refused: {error}\n")
        return 0
    if options.dry_run or options.config_root or options.exe:
        parser.error("Registration options require --register")
    anyio.run(serve_stdio)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
