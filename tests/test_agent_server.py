"""MCP contract through the SDK's in-memory transport; no subprocess or profile writes."""
# Pytest resolves imported fixtures through parameters with the same names.
# ruff: noqa: F811

import asyncio
import base64
import struct
from collections.abc import Awaitable, Callable
from dataclasses import replace
from pathlib import Path
from typing import cast

import anyio
import numpy as np
import pytest
from mcp import ClientSession, types
from mcp.server import Server
from mcp.shared.memory import create_client_server_memory_streams
from test_agent_sessions import map_path, table, untouched_profile  # noqa: F401

from tededit.agent import TOOLS, AgentContext, AgentToolError, ToolResult, ToolSpec, map_builder, register, server
from tededit.agent.background import BackgroundSession
from tededit import features
from test_agent_render import decode_png
from tededit.agent.server import create_server
from tededit.agent.sessions import SessionTable

PREVIEW_SIZE_PX = 64
PNG_HEADER_DIMENSIONS_OFFSET = 16
PNG_DIMENSIONS_BYTES = 8
BUILD_LAYER_DELAY_SECONDS = 0.3
BUILD_WAIT_LIMIT_SECONDS = 1.0
BUILD_REPLY_LIMIT_SECONDS = 2.0
IMMEDIATE_REPLY_LIMIT_SECONDS = 0.2


async def run_with_client(
    table: SessionTable, check: Callable[[ClientSession], Awaitable[None]],
) -> None:
    # Keep the SDK transport on one event loop without anyio's pytest shaping hooks.
    server: Server = create_server(table)
    async with (
        create_client_server_memory_streams() as (client_streams, server_streams),
        anyio.create_task_group() as tasks,
    ):
        tasks.start_soon(
            server.run, *server_streams, server.create_initialization_options()
        )
        async with ClientSession(*client_streams) as client:
            await client.initialize()
            await check(client)
        tasks.cancel_scope.cancel()


def text_of(result: types.CallToolResult) -> str:
    return "\n".join(
        block.text for block in result.content if isinstance(block, types.TextContent)
    )


def data_of(result: types.CallToolResult) -> dict[str, object]:
    assert not result.is_error, text_of(result)
    assert result.structured_content is not None
    return result.structured_content


async def open_session(client: ClientSession, path: Path) -> str:
    result: types.CallToolResult = await client.call_tool(
        "open_map", {"path": str(path), "mode": "background"}
    )
    return str(data_of(result)["session"])


@pytest.fixture
def fake_build(table: SessionTable, monkeypatch: pytest.MonkeyPatch) -> map_builder.Build:
    build: map_builder.Build = map_builder.Build("fake-build")
    monkeypatch.setitem(map_builder._BUILDS, table, {build.build_id: build})
    monkeypatch.setattr(server, "READ_BUILD_WAIT_SECONDS", BUILD_WAIT_LIMIT_SECONDS)
    return build


def test_read_build_returns_when_layer_changes(table: SessionTable, fake_build: map_builder.Build) -> None:
    async def advance_layer() -> None:
        await anyio.sleep(BUILD_LAYER_DELAY_SECONDS)
        with map_builder._BUILD_LOCK:
            fake_build.layer = "relief"

    async def check(client: ClientSession) -> None:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(advance_layer)
            with anyio.fail_after(BUILD_REPLY_LIMIT_SECONDS):
                reply: types.CallToolResult = await client.call_tool("read_build", {"build_id": fake_build.build_id})
            assert data_of(reply)["layer"] == "relief"

    asyncio.run(run_with_client(table, check))


def test_read_build_returns_at_once_when_finished(table: SessionTable, fake_build: map_builder.Build) -> None:
    fake_build.result = ToolResult("Build finished", {"status": "finished"})

    async def check(client: ClientSession) -> None:
        started_seconds: float = anyio.current_time()
        reply: types.CallToolResult = await client.call_tool("read_build", {"build_id": fake_build.build_id})
        assert anyio.current_time() - started_seconds < IMMEDIATE_REPLY_LIMIT_SECONDS
        assert data_of(reply)["status"] == "finished"

    asyncio.run(run_with_client(table, check))


def test_read_build_unknown_id_is_immediate_error(table: SessionTable) -> None:
    async def check(client: ClientSession) -> None:
        started_seconds: float = anyio.current_time()
        reply: types.CallToolResult = await client.call_tool("read_build", {"build_id": "missing"})
        assert anyio.current_time() - started_seconds < IMMEDIATE_REPLY_LIMIT_SECONDS
        assert reply.is_error and "Unknown build id 'missing'" in text_of(reply)

    asyncio.run(run_with_client(table, check))


def test_read_build_wait_does_not_hold_tool_lock(
    table: SessionTable, fake_build: map_builder.Build, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def preview_brief(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
        return ToolResult("Preview ready", {"preview": "ready"})

    monkeypatch.setitem(TOOLS, "preview_brief", replace(TOOLS["preview_brief"], run=preview_brief))

    async def check(client: ClientSession) -> None:
        # The build read signals when the test can send its competing preview request.
        build_was_read: anyio.Event = anyio.Event()
        completed_tools: list[str] = []

        def record_build_read(sessions: SessionTable, arguments: dict[str, object]) -> ToolResult:
            build_was_read.set()
            return map_builder.read_build(sessions, arguments)

        async def read_build() -> None:
            started_seconds: float = anyio.current_time()
            reply: types.CallToolResult = await client.call_tool("read_build", {"build_id": fake_build.build_id})
            assert data_of(reply)["status"] == "running"
            assert anyio.current_time() - started_seconds >= BUILD_WAIT_LIMIT_SECONDS
            completed_tools.append("read_build")

        monkeypatch.setitem(server.TABLE_HANDLERS, "read_build", record_build_read)
        with anyio.fail_after(BUILD_REPLY_LIMIT_SECONDS):
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(read_build)
                await build_was_read.wait()
                reply: types.CallToolResult = await client.call_tool(
                    "preview_brief", {"brief": {"map_type": "gc_land", "family": "arid"}}
                )
                assert data_of(reply)["preview"] == "ready"
                completed_tools.append("preview_brief")
        assert completed_tools == ["preview_brief", "read_build"]

    asyncio.run(run_with_client(table, check))


def test_list_tools_exposes_every_registered_tool(
    table: SessionTable,
) -> None:
    async def check(mcp_client: ClientSession) -> None:
        tools: types.ListToolsResult = await mcp_client.list_tools()
        assert {tool.name for tool in tools.tools} == set(TOOLS)
        assert set(TOOLS) >= {
            "open_map",
            "new_land_map",
            "map_summary",
            "check_map",
            "save_map",
            "render_view",
        }
        summary: types.Tool = next(
            tool for tool in tools.tools if tool.name == "map_summary"
        )
        assert "session" in summary.input_schema["required"]
        assert summary.input_schema["properties"]["session"]["type"] == "string"

    asyncio.run(run_with_client(table, check))


def test_background_edit_save_keeps_a_backup(
    table: SessionTable, map_path: Path
) -> None:
    async def check(mcp_client: ClientSession) -> None:
        def raise_vertex(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
            values: np.ndarray = context.document.heights[:1, :1].copy() + 1
            context.document.apply_shape(
                slice(0, 1),
                slice(0, 1),
                values,
                label="Raise",
                offsets=context.document.ground_offsets(),
            )
            return ToolResult("Raised vertex", {})

        name = "test_server_raise"
        register(
            ToolSpec(
                name, "Test raise", "Test only", {"type": "object"}, True, raise_vertex
            )
        )
        try:
            original: bytes = map_path.read_bytes()
            session: str = await open_session(mcp_client, map_path)
            data_of(await mcp_client.call_tool(name, {"session": session}))
            data_of(await mcp_client.call_tool("save_map", {"unreviewed_reason": "Save-path regression test", "session": session}))
            backups: list[Path] = list(map_path.parent.glob(map_path.name + ".*.bak"))
            assert len(backups) == 1
            assert backups[0].read_bytes() == original
            assert map_path.read_bytes() != original
        finally:
            del TOOLS[name]

    asyncio.run(run_with_client(table, check))


def test_second_open_of_same_path_is_refused(
    table: SessionTable, map_path: Path
) -> None:
    async def check(mcp_client: ClientSession) -> None:
        await open_session(mcp_client, map_path)
        result: types.CallToolResult = await mcp_client.call_tool(
            "open_map", {"path": str(map_path), "mode": "background"}
        )
        assert result.is_error
        assert text_of(result) == "This map is already open in background; use that session"

    asyncio.run(run_with_client(table, check))


def test_render_view_returns_png_and_names_renderer(
    table: SessionTable, map_path: Path
) -> None:
    async def check(mcp_client: ClientSession) -> None:
        session: str = await open_session(mcp_client, map_path)
        result: types.CallToolResult = await mcp_client.call_tool(
            "render_view",
            {
                "session": session,
                "size": PREVIEW_SIZE_PX,
                "format": "png",
                "overlay": ["zones", "start_positions", "markers", "grid", "objects"],
            },
        )
        assert data_of(result)["renderer"] == "terrain-only"
        images: list[types.ImageContent] = [
            block for block in result.content if isinstance(block, types.ImageContent)
        ]
        assert len(images) == 1 and images[0].mime_type == "image/png"
        png: bytes = base64.b64decode(images[0].data)
        assert np.any(decode_png(png)[1::8, 1::8, :3] > 0)
        assert png.startswith(b"\x89PNG\r\n\x1a\n")
        start: int = PNG_HEADER_DIMENSIONS_OFFSET
        assert struct.unpack(">II", png[start : start + PNG_DIMENSIONS_BYTES]) == (
            PREVIEW_SIZE_PX,
            PREVIEW_SIZE_PX,
        )

    asyncio.run(run_with_client(table, check))


def test_invalid_arguments_and_unknown_sessions_are_tool_errors(
    table: SessionTable,
) -> None:
    async def check(mcp_client: ClientSession) -> None:
        for name, arguments, message in (
            ("map_summary", {}, "session is required"),
            ("map_summary", {"session": "missing"}, "Unknown session 'missing'"),
            (
                "new_land_map",
                {"width_patches": 0, "height_patches": 1, "mode": "background"},
                "width_patches",
            ),
            ("open_map", {"path": "unused", "mode": "live"}, "Live editing needs TED-Edit"),
        ):
            result: types.CallToolResult = await mcp_client.call_tool(name, arguments)
            assert result.is_error and message in text_of(result)

    asyncio.run(run_with_client(table, check))


def test_create_inspect_save_close_and_game_folders(
    table: SessionTable, tmp_path: Path
) -> None:
    async def check(mcp_client: ClientSession) -> None:
        assert data_of(await mcp_client.call_tool("game_folders", {})) == {
            "game": None,
            "mod": None,
        }
        created: dict[str, object] = data_of(
            await mcp_client.call_tool(
                "new_land_map",
                {"width_patches": 1, "height_patches": 1, "mode": "background"},
            )
        )
        session: str = str(created["session"])
        assert (
            data_of(await mcp_client.call_tool("map_summary", {"session": session}))["kind"]
            == "land"
        )
        assert "findings" in data_of(
            await mcp_client.call_tool("check_map", {"session": session})
        )
        assert (
            len(data_of(await mcp_client.call_tool("list_sessions", {}))["sessions"]) == 1
        )
        data_of(await mcp_client.call_tool("set_map_fields", {"session": session,
            "fields": [{"name": "map.name", "value": "Server save"}]}))
        target: Path = tmp_path / "output.ted"
        data_of(
            await mcp_client.call_tool(
                "save_map_as", {"unreviewed_reason": "Save-path regression test", "session": session, "path": str(target)}
            )
        )
        data_of(await mcp_client.call_tool("close_map", {"session": session}))
        assert data_of(await mcp_client.call_tool("list_sessions", {}))["sessions"] == []
        assert target.exists()

    asyncio.run(run_with_client(table, check))


def test_dirty_save_writes_only_maps_and_internal_caches(
    map_path: Path, tmp_path: Path,
    table: SessionTable, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(mcp_client: ClientSession) -> None:
        monkeypatch.setattr(features, "ZONE_DISK_CACHE_MIN_BYTES", 0)
        before: dict[Path, bytes] = {
            path: path.read_bytes()
            for path in tmp_path.rglob("*")
            if path.is_file() and path.parent != map_path.parent
            and not path.is_relative_to(tmp_path / "local" / "TED-Edit" / "cache")
        }
        session: str = await open_session(mcp_client, map_path)
        data_of(
            await mcp_client.call_tool(
                "render_view", {"session": session, "size": PREVIEW_SIZE_PX}
            )
        )
        background: BackgroundSession = cast(BackgroundSession, table.get(session))
        # An incremental zone decode skips disk until save; a full decode may cache immediately.
        for name in ("First", "Second", "Third"):
            background.context.document.add_zone(name, (0., 0., 0.))
        data_of(await mcp_client.call_tool("save_map", {"unreviewed_reason": "Save-path regression test", "session": session}))
        background.context.document.add_zone("Dirty save cache", (0., 0., 0.))
        assert background.context.document.map_dirty
        zone_payload: bytes = cast(bytes, features._zone_cache[0])
        saved_cache: Path | None = features._zone_disk_cache_path(zone_payload)
        assert saved_cache is not None and not saved_cache.exists()
        target: Path = map_path.parent / "copy.ted"
        data_of(
            await mcp_client.call_tool(
                "save_map_as", {"unreviewed_reason": "Save-path regression test", "session": session, "path": str(target)}
            )
        )
        data_of(await mcp_client.call_tool("save_map", {"unreviewed_reason": "Save-path regression test", "session": session}))
        data_of(await mcp_client.call_tool("close_map", {"session": session}))
        after: dict[Path, bytes] = {
            path: path.read_bytes()
            for path in tmp_path.rglob("*")
            if path.is_file() and path.parent != map_path.parent
            and not path.is_relative_to(tmp_path / "local" / "TED-Edit" / "cache")
        }
        assert after == before
        assert saved_cache.exists()
        assert "Dirty save cache" in saved_cache.read_text(encoding="utf-8")

    asyncio.run(run_with_client(table, check))


def test_save_as_refuses_non_map_destinations(
    table: SessionTable, map_path: Path, tmp_path: Path
) -> None:
    async def check(mcp_client: ClientSession) -> None:
        session: str = await open_session(mcp_client, map_path)
        target: Path = tmp_path / "settings.ini"
        target.write_bytes(b"must survive")
        result: types.CallToolResult = await mcp_client.call_tool(
            "save_map_as", {"unreviewed_reason": "Save-path regression test", "session": session, "path": str(target)}
        )
        assert result.is_error and text_of(result) == "Map paths must end in .ted"
        assert target.read_bytes() == b"must survive"

    asyncio.run(run_with_client(table, check))


@pytest.mark.parametrize("fails", [False, True])
def test_diagnostics_remain_structured(
    table: SessionTable, map_path: Path, fails: bool,
) -> None:
    async def check(mcp_client: ClientSession) -> None:
        warning: str = "Committed; observer notification failed"
        findings: dict[str, object] = {"findings": [{"rule": "C1", "message": "partial"}]}

        def diagnostic(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
            if fails:
                raise AgentToolError("Incomplete lint", result=ToolResult("Partial lint", findings))
            return ToolResult("Committed", {"committed": True}, warning=warning)

        name = "test_transport_diagnostic"
        register(ToolSpec(name, "Diagnostic", "Test only", {"type": "object"}, False, diagnostic))
        try:
            session: str = await open_session(mcp_client, map_path)
            result: types.CallToolResult = await mcp_client.call_tool(name, {"session": session})
            assert bool(result.is_error) == fails
            assert result.structured_content == (findings if fails else {"committed": True, "warning": warning})
            assert ("Incomplete lint" if fails else warning) in text_of(result)
        finally:
            del TOOLS[name]

    asyncio.run(run_with_client(table, check))


LARGE_REVIEW_SIZE_PX = 1024
LARGE_REVIEW_COUNT = 3
REVIEW_CHANNELS = 4
CHANNEL_VALUE_COUNT = 256
COMPARISON_PANEL_COUNT = 2


@pytest.mark.parametrize("image_format", ["jpeg", "png"])
def test_large_comparison_respects_shared_image_budget(
    table: SessionTable, map_path: Path, monkeypatch: pytest.MonkeyPatch, image_format: str,
) -> None:
    from PySide6.QtGui import QImage
    from tededit.agent import tools_render
    from tededit.agent.views import CameraSpec
    from tededit.agent.bridge_protocol import result_from_wire, result_to_wire

    def render_noise(context: AgentContext, camera: CameraSpec, size_px: int,
                     overlays: list[str], captured: object = None
                     ) -> tuple[np.ndarray, tools_render.RenderMetadata]:
        pixels: np.ndarray = np.random.default_rng(0).integers(
            0, CHANNEL_VALUE_COUNT, (size_px, size_px, REVIEW_CHANNELS), dtype=np.uint8)
        return pixels, tools_render.RenderMetadata("game-shader", camera.kind, size_px, overlays)

    monkeypatch.setattr(tools_render, "_render_camera", render_noise)

    async def check(client: ClientSession) -> None:
        session: str = await open_session(client, map_path)
        arguments: dict[str, object] = {
            "session": session, "reference_map": str(map_path),
            "views": [{"view": "top", "size": LARGE_REVIEW_SIZE_PX}] * LARGE_REVIEW_COUNT}
        # Omission must exercise the default JPEG contract through the MCP adapter.
        if image_format == "png":
            arguments["format"] = image_format
        result: types.CallToolResult = await client.call_tool("compare_views", arguments)
        details: dict[str, object] = data_of(result)
        blocks: list[types.ImageContent] = [block for block in result.content
                                          if isinstance(block, types.ImageContent)]
        assert len(blocks) == LARGE_REVIEW_COUNT
        assert sum(len(block.data) for block in blocks) <= tools_render.MAX_RESULT_IMAGE_BYTES
        delivery: dict[str, object] = cast(dict[str, object], details["image_delivery"])
        assert delivery["resized"]
        assert "scaled down" in text_of(result)
        for block, dimensions in zip(blocks, delivery["dimensions_px"], strict=True):
            assert block.mime_type == "image/" + image_format
            decoded: QImage = QImage.fromData(base64.b64decode(block.data))
            assert not decoded.isNull()
            assert [decoded.width(), decoded.height()] == dimensions
            assert decoded.height() < LARGE_REVIEW_SIZE_PX
            assert decoded.width() == decoded.height() * COMPARISON_PANEL_COUNT
        assert details["views"][0]["session"]["size"] == LARGE_REVIEW_SIZE_PX
        reply: ToolResult = table.get(session).call("render_view", {"size": PREVIEW_SIZE_PX})
        assert reply.images[0].mime_type == "image/jpeg"
        assert result_from_wire(result_to_wire(reply)).images == reply.images

    asyncio.run(run_with_client(table, check))
