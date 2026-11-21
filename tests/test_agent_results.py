"""Reply budget: over-budget results reply with summary keys and a result id, read_result pages the rest, and the
compare_to_census summary keeps every far departure. MCP calls run through the SDK's in-memory transport."""
# Pytest resolves imported fixtures through parameters with the same names.
# ruff: noqa: F811

import asyncio
import json
from pathlib import Path

from mcp import ClientSession, types
from test_agent_server import data_of, open_session, run_with_client, text_of
from test_agent_sessions import map_path, table, untouched_profile  # noqa: F401

from tededit.agent import TOOLS, AgentContext, ToolResult, ToolSpec, register
from tededit.agent.results import READ_RESULT_PAGE_CHARACTERS, REPLY_BUDGET_CHARACTERS, ResultStore
from tededit.agent.server import build_reply_storing_overflow
from tededit.agent.sessions import SessionTable

LARGE_ROW_COUNT = 4000
FAR_DEPARTURE_COUNT = 30
COMPARISON_MAP_COUNT = 400
TEST_TOOL = "test_large_result"


def large_result_data() -> dict[str, object]:
    rows: list[dict[str, object]] = [{"index": index, "label": f"row {index:05d}"} for index in range(LARGE_ROW_COUNT)]
    return {"count": LARGE_ROW_COUNT, "rows": rows, "metrics": {"slope": {"value": 1.5, "p50": 2.0}}}


def run_large_result_tool(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    return ToolResult("Large test result", large_result_data())


def test_result_over_budget_returns_summary_and_id(table: SessionTable, map_path: Path) -> None:
    async def check(mcp_client: ClientSession) -> None:
        register(ToolSpec(TEST_TOOL, "Large result", "Test only", {"type": "object"}, False, run_large_result_tool))
        try:
            session: str = await open_session(mcp_client, map_path)
            reply: types.CallToolResult = await mcp_client.call_tool(TEST_TOOL, {"session": session})
            reply_data: dict[str, object] = data_of(reply)
            assert len(text_of(reply)) <= REPLY_BUDGET_CHARACTERS
            assert reply_data["count"] == LARGE_ROW_COUNT
            assert "rows" not in reply_data
            assert str(reply_data["result_id"]) in text_of(reply)
        finally:
            del TOOLS[TEST_TOOL]

    asyncio.run(run_with_client(table, check))


def test_read_result_pages_by_key(table: SessionTable, map_path: Path) -> None:
    async def check(mcp_client: ClientSession) -> None:
        register(ToolSpec(TEST_TOOL, "Large result", "Test only", {"type": "object"}, False, run_large_result_tool))
        try:
            session: str = await open_session(mcp_client, map_path)
            result_id: str = str(data_of(await mcp_client.call_tool(TEST_TOOL, {"session": session}))["result_id"])
            metric_page: dict[str, object] = data_of(await mcp_client.call_tool(
                "read_result", {"result_id": result_id, "key_path": "metrics.slope"}))
            assert json.loads(str(metric_page["text"])) == {"value": 1.5, "p50": 2.0}
            assert metric_page["next_offset"] is None

            pages: list[str] = []
            offset: int | None = 0
            while offset is not None:
                page_reply: types.CallToolResult = await mcp_client.call_tool(
                    "read_result", {"result_id": result_id, "key_path": "rows", "offset": offset})
                assert len(text_of(page_reply)) <= REPLY_BUDGET_CHARACTERS
                page: dict[str, object] = data_of(page_reply)
                assert len(str(page["text"])) <= READ_RESULT_PAGE_CHARACTERS
                pages.append(str(page["text"]))
                offset = page["next_offset"]  # type: ignore[assignment]
            assert len(pages) > 1
            assert json.loads("".join(pages)) == large_result_data()["rows"]

            missing: types.CallToolResult = await mcp_client.call_tool(
                "read_result", {"result_id": result_id, "key_path": "metrics.height"})
            assert missing.is_error and "slope" in text_of(missing)
        finally:
            del TOOLS[TEST_TOOL]

    asyncio.run(run_with_client(table, check))


def comparison_data() -> dict[str, object]:
    metrics: dict[str, dict[str, object]] = {
        f"metric_{index:02d}": {"value": float(index), "p25": 10.0, "p50": 20.0, "p75": 30.0, "verdict": "below",
                                "comparison_count": COMPARISON_MAP_COUNT}
        for index in range(FAR_DEPARTURE_COUNT)}
    far: list[dict[str, object]] = [
        {"metric": name, "verdict": "below", "distance_outside_iqr_ratio": 2.0, "hint": f"Raise {name}."}
        for name in metrics]
    shortfall: dict[str, object] = {
        "category": "capture", "count": 0, "p25": 1.0, "p50": 2.0, "p75": 3.0, "present_share_ratio": 1.0,
        "required_count": 1, "missing_count": 1, "optional": False, "type_names": ["Capture_Point"],
        "hint": "Place a capture point."}
    far.append({"metric": "gameplay_capture", "verdict": "below", "distance_outside_iqr_ratio": 99.0,
                "hint": "Place a capture point."})
    maps: list[dict[str, object]] = [{"map": f"DATA/ART/MAPS/MAP_{index:03d}.TED", "source": "shipped"}
                                     for index in range(COMPARISON_MAP_COUNT)]
    return {"comparison_count": COMPARISON_MAP_COUNT, "maps": maps, "metrics": metrics, "far_outside_iqr": far,
            "near_outside_iqr": [], "frame_type": "mountain", "unverified_metrics": [],
            "gameplay_completeness": {"is_complete": False, "comparison_maps": [], "requirements": [shortfall],
                                      "limitation": None}}


def test_compare_to_census_summary_holds_far_departures() -> None:
    comparison: dict[str, object] = comparison_data()
    text, reply_data = build_reply_storing_overflow(ResultStore(), "compare_to_census",
                                                    ToolResult("Compared", comparison))
    assert len(text) <= REPLY_BUDGET_CHARACTERS
    assert "maps" not in reply_data
    shown: list[dict[str, object]] = reply_data["far_outside_iqr"]  # type: ignore[assignment]
    far_departures: list[dict[str, object]] = comparison["far_outside_iqr"]  # type: ignore[assignment]
    assert [row["metric"] for row in shown] == [row["metric"] for row in far_departures]
    assert shown[0]["value"] == 0.0 and shown[0]["p75"] == 30.0 and shown[0]["hint"] == "Raise metric_00."
    assert shown[-1]["value"] == 0 and shown[-1]["missing_count"] == 1
    assert "gates" in reply_data and "gameplay_completeness" in reply_data
