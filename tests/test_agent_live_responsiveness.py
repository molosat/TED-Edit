"""Exercise detached agent edits, cancellation and commits through the offscreen editor."""

# ruff: noqa: F811 - pytest discovers the imported fixtures by name.
from __future__ import annotations

import gc
import logging
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import pairwise
from threading import Event, Thread, get_ident
from time import monotonic
from types import ModuleType

import numpy as np
import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from test_agent_frame_layout import layout_arguments
from test_agent_water import ENDOR_WATER
from test_ui_agent_bridge import (  # noqa: F401
    WAIT_TIMEOUT_SECONDS,
    app,
    bridge_window,
    client,
    fake_3d,
    finish,
    make_window,
    spin_until,
    worker,
)

from tededit import fields, headless
from tededit.agent.authoring import frame_builder, water_profile
from tededit.agent import (
    AgentContext,
    AgentToolError,
    ToolResult,
    run_tool,
    tools_frame,
    tools_layout,
    tools_review,
    tools_terrain,
    tools_water,
)
from tededit.agent.bridge_protocol import CLOSED_MAP, MAX_FRAME_BYTES, result_from_wire, result_to_wire
from tededit.agent.live import LiveSession
from tededit.agent.registry import TOOLS, ToolSpec
from tededit.agent.staged import CachedObjectGeometry, StagedTool, stage_tool
from tededit.document import MapDocument
from tededit.ui import agent_bridge
from tededit.ui.agent_bridge import MAX_AGENT_GUI_STALL_SECONDS
from tededit.ui.main_window import MainWindow

FRAME_SIZE = "6x6"
FRAME_SEED = 0
HEARTBEAT_INTERVAL_MS = 25
APPLICATION_QUIT_TIMEOUT_MS = 10_000
PENDING_WORKER_GROUP_COUNT = 2
STALL_MARGIN_SECONDS = 0.2
FRAME_ARGUMENTS: dict[str, object] = {"frame_type": "plateau", "seed": FRAME_SEED}
LOW_GROUND_OFFSET_WORLD = -250.0
WATER_LIMIT_WORLD = -200.0
WATER_HEIGHT_FIELD = "terrain.water_table_height"
REFERENCE_PERIMETER_WORLD = 1000.0
SYNTHETIC_REFERENCE_COUNTS: tools_review.ReferenceCheckCounts = tools_review.ReferenceCheckCounts(
    "reference.ted", 1, {}, REFERENCE_PERIMETER_WORLD, ()
)


@dataclass
class StagedPause:
    ready: Event
    released: Event


@pytest.fixture
def pause_after_staging(monkeypatch: pytest.MonkeyPatch) -> Iterator[StagedPause]:
    pause: StagedPause = StagedPause(Event(), Event())

    def hold_first_result(context: AgentContext, spec: ToolSpec, arguments: dict[str, object],
                          geometry: CachedObjectGeometry) -> StagedTool:
        staged: StagedTool = stage_tool(context, spec, arguments, geometry)
        if not pause.ready.is_set():
            pause.ready.set()
            assert pause.released.wait(WAIT_TIMEOUT_SECONDS), "Test did not release the staged result"
        return staged

    monkeypatch.setattr(agent_bridge, "stage_tool", hold_first_result)
    yield pause
    pause.released.set()


@pytest.fixture
def frame_document(bridge_window: MainWindow) -> MapDocument:
    document: MapDocument = MapDocument.new("land", patches=FRAME_SIZE, persist_cache=False)
    bridge_window.show_document(document)
    return document


def test_live_frame_keeps_heartbeat_and_matches_sync(
    app: QApplication,
    bridge_window: MainWindow,
    worker: ThreadPoolExecutor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document: MapDocument = MapDocument.new(
        "land", patches=FRAME_SIZE, persist_cache=False
    )
    sync_document: MapDocument = MapDocument.from_bytes(
        document.preview_bytes, persist_cache=False
    )
    bridge_window.show_document(document)
    document.set_field("map.name", None, "Heartbeat map")
    sync_document.set_field("map.name", None, "Heartbeat map")
    arguments: dict[str, object] = FRAME_ARGUMENTS
    sync_context: AgentContext = AgentContext(
        sync_document, None, headless.provider_for(sync_document, None)
    )
    expected: ToolResult = run_tool(sync_context, "frame_map", arguments)
    before: np.ndarray = document.heights.copy()
    revisions: list[int] = []
    heartbeat: list[float] = []
    compute_threads: list[int] = []
    gui_thread: int = get_ident()
    search_frame: Callable[
        [
            AgentContext,
            np.ndarray,
            frame_builder.FrameRequest,
            frame_builder.PlayRect,
            np.ndarray,
            float,
            float,
            tools_frame.FrameLimits,
        ],
        tuple[tools_frame.FrameTrial, int],
    ] = tools_frame.search_frame

    def search_with_delay(
        context: AgentContext,
        ground: np.ndarray,
        request: frame_builder.FrameRequest,
        play: frame_builder.PlayRect,
        play_mask: np.ndarray,
        area_target_ratio: float,
        hill_height_world: float,
        limits: tools_frame.FrameLimits,
    ) -> tuple[tools_frame.FrameTrial, int]:
        compute_threads.append(get_ident())
        # Keep even the smallest fixture busy beyond the stall limit. A synchronous bridge misses the heartbeat.
        Event().wait(MAX_AGENT_GUI_STALL_SECONDS + STALL_MARGIN_SECONDS)
        return search_frame(
            context,
            ground,
            request,
            play,
            play_mask,
            area_target_ratio,
            hill_height_world,
            limits,
        )

    def record_frame_change(changed_document: MapDocument) -> None:
        assert get_ident() == gui_thread
        revisions.append(changed_document.revision)

    def _on_heartbeat_timeout() -> None:
        heartbeat.append(monotonic())

    monkeypatch.setattr(tools_frame, "search_frame", search_with_delay)
    document.callbacks.append(record_frame_change)
    client: LiveSession = finish(
        app, worker.submit(LiveSession, bridge_window.agent_bridge.directory)
    )
    timer: QTimer = QTimer(bridge_window)
    timer.timeout.connect(_on_heartbeat_timeout)
    _on_heartbeat_timeout()
    timer.start(HEARTBEAT_INTERVAL_MS)
    try:
        actual: ToolResult = finish(
            app, worker.submit(client.call, "frame_map", arguments)
        )
    finally:
        timer.stop()
        _on_heartbeat_timeout()
        client.close()

    longest_gap_seconds: float = max(
        later - earlier for earlier, later in pairwise(heartbeat)
    )
    assert longest_gap_seconds <= MAX_AGENT_GUI_STALL_SECONDS
    assert len(compute_threads) == 1 and compute_threads[0] != gui_thread
    assert actual == result_from_wire(result_to_wire(expected))
    assert revisions == [document.revision]
    assert document.history.entries() == sync_document.history.entries()
    np.testing.assert_array_equal(document.heights, sync_document.heights)
    np.testing.assert_array_equal(document.passability, sync_document.passability)
    np.testing.assert_array_equal(document.layers, sync_document.layers)
    assert document.pending_operations == sync_document.pending_operations
    assert document.preview_bytes == sync_document.preview_bytes
    assert document.sidecar == sync_document.sidecar
    assert document.undo()
    np.testing.assert_array_equal(document.heights, before)


def test_live_plan_publishes_synchronous_plan(
    app: QApplication,
    bridge_window: MainWindow,
    worker: ThreadPoolExecutor,
) -> None:
    document: MapDocument = MapDocument.new(
        "land", patches=FRAME_SIZE, persist_cache=False
    )
    bridge_window.show_document(document)
    revision: int = document.revision
    sync_document: MapDocument = MapDocument.from_bytes(
        document.preview_bytes, persist_cache=False
    )
    sync_document.revision = revision
    sync_context: AgentContext = AgentContext(
        sync_document, None, headless.provider_for(sync_document, None)
    )
    arguments: dict[str, object] = layout_arguments(document)
    expected: ToolResult = run_tool(sync_context, "plan_layout", arguments)
    client: LiveSession = finish(
        app, worker.submit(LiveSession, bridge_window.agent_bridge.directory)
    )
    try:
        actual: ToolResult = finish(
            app, worker.submit(client.call, "plan_layout", arguments)
        )
    finally:
        client.close()

    assert actual == result_from_wire(result_to_wire(expected))
    assert document._agent_layout_plan == sync_document._agent_layout_plan
    assert document.revision == revision
    assert not document.history.can_undo


def test_stop_and_close_resume_collection_on_gui_thread_after_worker_exits(
    app: QApplication,
    bridge_window: MainWindow,
    frame_document: MapDocument,
    client: LiveSession,
    worker: ThreadPoolExecutor,
    pause_after_staging: StagedPause,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def discard_unsaved() -> bool:
        return True

    gui_thread: int = get_ident()
    collection_threads: list[int] = []
    enable_collection: Callable[[], None] = gc.enable

    def record_collection_start(phase: str, _details: dict[str, int]) -> None:
        if phase == "start":
            collection_threads.append(get_ident())

    def enable_and_collect() -> None:
        # Model a collection due at handoff without relying on CPython's allocation counts.
        gc.callbacks.append(record_collection_start)
        try:
            gc.collect()
        finally:
            gc.callbacks.remove(record_collection_start)
        enable_collection()

    monkeypatch.setattr(bridge_window, "_confirm_unsaved", discard_unsaved)
    was_collection_enabled_at_join: bool | None = None
    join_worker: Callable[[float | None], None]

    def release_and_join_worker(timeout: float | None = None) -> None:
        nonlocal was_collection_enabled_at_join
        was_collection_enabled_at_join = gc.isenabled()
        pause_after_staging.released.set()
        join_worker(timeout)

    quit_watchdog: QTimer = QTimer()
    quit_watchdog.setSingleShot(True)
    quit_watchdog.timeout.connect(app.quit)
    future: Future[ToolResult] = worker.submit(client.call, "frame_map", FRAME_ARGUMENTS)
    try:
        spin_until(app, pause_after_staging.ready.is_set)
        worker_thread: Thread
        (worker_thread,) = bridge_window.agent_bridge._workers
        join_worker = worker_thread.join
        # Release the worker when shutdown starts joining, regardless of signal connection order.
        monkeypatch.setattr(worker_thread, "join", release_and_join_worker)
        bridge_window.stop_agent()
        monkeypatch.setattr(gc, "enable", enable_and_collect)
        QTimer.singleShot(0, bridge_window, bridge_window.close)
        quit_watchdog.start(APPLICATION_QUIT_TIMEOUT_MS)
        app.exec()
        assert gc.isenabled(), "Closing the last window left automatic collection disabled"
        assert quit_watchdog.isActive(), "Closing the last window did not quit the application"
        assert was_collection_enabled_at_join is False, "The cancelled worker still held the staged result"
    finally:
        quit_watchdog.stop()
        pause_after_staging.released.set()
    with pytest.raises(AgentToolError, match=CLOSED_MAP):
        future.result(timeout=WAIT_TIMEOUT_SECONDS)
    assert collection_threads == [gui_thread]
    assert not frame_document.history.can_undo


def test_application_quit_shares_deadline_across_cancelled_worker_groups(
    app: QApplication,
    bridge_window: MainWindow,
    caplog: pytest.LogCaptureFixture,
) -> None:
    bridge: agent_bridge.AgentBridge = bridge_window.agent_bridge
    release_workers: Event = Event()
    workers: list[Thread] = []
    try:
        for _ in range(PENDING_WORKER_GROUP_COUNT):
            workers.append(bridge._start_worker(Thread(target=release_workers.wait)))
            bridge.stop()
        assert bridge_window.close()

        QTimer.singleShot(0, app, app.quit)
        started_seconds: float = monotonic()
        app.exec()
        waited_seconds: float = monotonic() - started_seconds

        timeout_seconds: float = agent_bridge.WORKER_SHUTDOWN_TIMEOUT_SECONDS
        assert waited_seconds <= timeout_seconds + STALL_MARGIN_SECONDS, (
            f"Quit waited {waited_seconds:.2f}s across groups with a {timeout_seconds:.2f}s budget"
        )
        assert all(worker.is_alive() for worker in workers)
        assert not gc.isenabled()
        assert any(
            record.name == agent_bridge.__name__ and record.levelno == logging.ERROR
            for record in caplog.records
        )
    finally:
        release_workers.set()
        for worker in workers:
            worker.join(WAIT_TIMEOUT_SECONDS)
        spin_until(app, gc.isenabled)


def test_sink_ponds_recomputes_after_original_limits_change(
    app: QApplication,
    bridge_window: MainWindow,
    frame_document: MapDocument,
    client: LiveSession,
    worker: ThreadPoolExecutor,
    pause_after_staging: StagedPause,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def read_dry_reference(_context: AgentContext, _arguments: dict[str, object]) -> tools_water.LearnedWater:
        return tools_water.LearnedWater(water_profile.DRY_WATER_PROFILE, "dry fixture", None, None, None,
                                        tools_water.WATER_RENDER_MODE)

    monkeypatch.setattr(tools_water, "read_learned_water", read_dry_reference)
    document: MapDocument = frame_document
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    run_tool(context, "offset_heights", {"delta": LOW_GROUND_OFFSET_WORLD})
    document.set_field("terrain.water_render_mode", None, tools_water.WATER_RENDER_MODE)
    sync_document: MapDocument = MapDocument.from_bytes(document.preview_bytes, persist_cache=False)
    sync_document.apply_shape(slice(None), slice(None), document.heights, label="Match unsaved ground")
    sync_document.original_limits = True
    sync_context: AgentContext = AgentContext(sync_document, None, headless.provider_for(sync_document, None))
    expected: ToolResult = run_tool(sync_context, "sink_ponds", {})
    assert fields.read_value(sync_document, WATER_HEIGHT_FIELD) == WATER_LIMIT_WORLD

    revision: int = document.revision
    future: Future[ToolResult] = worker.submit(client.call, "sink_ponds", {})
    try:
        spin_until(app, pause_after_staging.ready.is_set)
        assert bridge_window.controllers.view.set("original_limits", True)
        assert document.original_limits and document.revision == revision
    finally:
        pause_after_staging.released.set()

    assert finish(app, future) == result_from_wire(result_to_wire(expected))
    assert fields.read_value(document, WATER_HEIGHT_FIELD) == WATER_LIMIT_WORLD
    assert document.history.undo_label == f"Agent: {TOOLS['sink_ponds'].title}"


@pytest.mark.parametrize("tool", ["plan_layout", "sink_ponds"])
def test_staged_tool_reads_effective_relief_after_undo(
    app: QApplication,
    frame_document: MapDocument,
    client: LiveSession,
    worker: ThreadPoolExecutor,
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
) -> None:
    document: MapDocument = frame_document
    old_mask: np.ndarray = np.zeros_like(document.heights, dtype=bool)
    heaps: np.ndarray = old_mask.copy()
    valleys: np.ndarray = old_mask.copy()
    heaps[0, 0] = True
    valleys[-1, -1] = True
    tools_terrain.write_generated_relief_record(document, old_mask, old_mask)
    tools_terrain.write_generated_relief_record(document, heaps, valleys)
    tools_terrain.GENERATED_HEAP_CELLS[document] = heaps
    tools_terrain.GENERATED_VALLEY_SKELETONS[document] = valleys
    assert document.undo()
    np.testing.assert_array_equal(tools_terrain.unpack_relief_cells(document, "heaps"), old_mask)
    read_heaps: list[np.ndarray | None] = []
    read_valleys: list[np.ndarray | None] = []

    def record_heaps(snapshot: MapDocument) -> np.ndarray | None:
        mask: np.ndarray | None = tools_terrain.read_generated_heaps(snapshot)
        read_heaps.append(mask)
        return mask

    def record_valleys(snapshot: MapDocument) -> np.ndarray | None:
        mask: np.ndarray | None = tools_terrain.read_generated_valley_skeleton(snapshot)
        read_valleys.append(mask)
        return mask

    def read_pond_reference(_context: AgentContext, _arguments: dict[str, object]) -> tools_water.LearnedWater:
        return tools_water.LearnedWater(ENDOR_WATER, "Endor fixture", None, None, None, None)

    tool_module: ModuleType = tools_layout if tool == "plan_layout" else tools_water
    monkeypatch.setattr(tool_module, "read_generated_heaps", record_heaps)
    monkeypatch.setattr(tool_module, "read_generated_valley_skeleton", record_valleys)
    monkeypatch.setattr(tools_water, "read_learned_water", read_pond_reference)
    arguments: dict[str, object] = layout_arguments(document) if tool == "plan_layout" else {"seed": FRAME_SEED}
    finish(app, worker.submit(client.call, tool, arguments))

    assert read_heaps and read_valleys
    for read_mask in read_heaps:
        np.testing.assert_array_equal(read_mask, heaps)
    for read_mask in read_valleys:
        np.testing.assert_array_equal(read_mask, valleys)


@pytest.mark.parametrize("is_accepted", [True, False])
def test_frame_reference_counts_are_published_only_after_acceptance(
    app: QApplication,
    bridge_window: MainWindow,
    frame_document: MapDocument,
    client: LiveSession,
    worker: ThreadPoolExecutor,
    pause_after_staging: StagedPause,
    monkeypatch: pytest.MonkeyPatch,
    is_accepted: bool,
) -> None:
    def read_reference(context: AgentContext) -> None:
        review: tools_review.ReviewState = tools_review.ensure_review_state(context.document)
        review.has_read_reference_checks = True
        review.reference_checks = SYNTHETIC_REFERENCE_COUNTS

    monkeypatch.setattr(tools_review, "read_reference_check_counts", read_reference)
    state: tools_review.ReviewState = tools_review.ensure_review_state(frame_document)
    future: Future[ToolResult] = worker.submit(client.call, "frame_map", FRAME_ARGUMENTS)
    try:
        spin_until(app, pause_after_staging.ready.is_set)
        assert not state.has_read_reference_checks and state.reference_checks is None
        if not is_accepted:
            bridge_window.stop_agent()
    finally:
        pause_after_staging.released.set()

    if is_accepted:
        finish(app, future)
        assert state.has_read_reference_checks and state.reference_checks == SYNTHETIC_REFERENCE_COUNTS
    else:
        with pytest.raises(AgentToolError, match=CLOSED_MAP):
            finish(app, future)
        assert not state.has_read_reference_checks and state.reference_checks is None


def test_map_replacement_releases_call_while_worker_is_still_running(
    app: QApplication,
    bridge_window: MainWindow,
    frame_document: MapDocument,
    client: LiveSession,
    worker: ThreadPoolExecutor,
    pause_after_staging: StagedPause,
) -> None:
    future: Future[ToolResult] = worker.submit(client.call, "frame_map", FRAME_ARGUMENTS)
    try:
        spin_until(app, pause_after_staging.ready.is_set)
        replacement: MapDocument = MapDocument.new("land", patches=FRAME_SIZE, persist_cache=False)
        bridge_window.show_document(replacement)
        with pytest.raises(AgentToolError, match=CLOSED_MAP):
            finish(app, future)
        assert not pause_after_staging.released.is_set()
        with pytest.raises(AgentToolError, match=CLOSED_MAP):
            finish(app, worker.submit(client.refresh_path))
        assert not replacement.history.can_undo and not frame_document.history.can_undo
    finally:
        pause_after_staging.released.set()


@pytest.mark.filterwarnings(r"ignore:Exception in thread .*\(_compute_staged\):pytest.PytestUnhandledThreadExceptionWarning")
def test_worker_exit_without_outcome_returns_error_and_releases_call(
    app: QApplication,
    bridge_window: MainWindow,
    frame_document: MapDocument,
    client: LiveSession,
    worker: ThreadPoolExecutor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def exit_worker(_context: AgentContext, _spec: ToolSpec, _arguments: dict[str, object],
                    _geometry: CachedObjectGeometry) -> StagedTool:
        raise SystemExit

    monkeypatch.setattr(agent_bridge, "stage_tool", exit_worker)
    future: Future[ToolResult] = worker.submit(client.call, "frame_map", FRAME_ARGUMENTS)
    try:
        with pytest.raises(AgentToolError, match="worker exited without a result"):
            finish(app, future)
        finish(app, worker.submit(client.refresh_path))
        assert not frame_document.history.can_undo
    finally:
        if not future.done():
            bridge_window.stop_agent()


@pytest.mark.parametrize("tool", ["frame_map", "plan_layout"])
def test_oversize_reply_reports_commit_status_without_disconnect(
    app: QApplication,
    frame_document: MapDocument,
    client: LiveSession,
    worker: ThreadPoolExecutor,
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
) -> None:
    spec: ToolSpec = TOOLS[tool]

    def return_oversize_result(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
        result: ToolResult = spec.run(context, arguments)
        return replace(result, data={"large": "x" * MAX_FRAME_BYTES})

    monkeypatch.setitem(TOOLS, tool, replace(spec, run=return_oversize_result))
    arguments: dict[str, object] = FRAME_ARGUMENTS if spec.mutates else layout_arguments(frame_document)
    expected: str = "The edit committed" if spec.mutates else "No map edit committed"
    with pytest.raises(AgentToolError, match=expected):
        finish(app, worker.submit(client.call, tool, arguments))

    finish(app, worker.submit(client.refresh_path))
    assert frame_document.history.can_undo == spec.mutates
