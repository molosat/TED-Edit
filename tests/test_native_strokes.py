"""Native brush-stroke gates: a real-input Raise drag on a maximized blank map in both
renderers (its pace and each move's cost), the same drag in Direct3D 9 with frames made
costlier than the frame period (input still delivered), and the Direct3D 9 stamp on the
real map.
Native only: run without QT_QPA_PLATFORM through tools/run_natives.py on a quiet
machine with an awake display (docs/testing-natives.md). The drag moves the real cursor.

How the drag is timed: tests/journeys/real_input.drag runs on the GUI thread. Each step
calls SetCursorPos, then a nested QEventLoop until a CURSOR_STEP_MS single-shot timer
fires. Windows queues the move for the window exactly as for a hand on the mouse, and
the nested loop delivers it, the stamp and the frames as the main loop would. A step
lasts CURSOR_STEP_MS unless the GUI thread was still busy with the previous move and its
frames, so the drag's length over its plan is the GUI thread's lag behind the input.
A hand would not wait for the editor, so a slow editor lags the cursor instead; the
work per move is the same."""

import json
import statistics
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.native_windows

if sys.platform != "win32":
    pytest.skip("Windows only", allow_module_level=True)

from PySide6.QtCore import QEventLoop, QPoint, QPointF, QTimer  # noqa: E402
from PySide6.QtWidgets import QMainWindow  # noqa: E402

from stroke_timing import MILLISECONDS_PER_SECOND, MoveFrameRecorder, StrokeRun  # noqa: E402
from tededit.document import MapDocument  # noqa: E402
from tededit.terrain import CELL_SIZE  # noqa: E402
from tededit.tools.hotswap_spike import percentile  # noqa: E402
from tededit.ui.main_window import MainWindow  # noqa: E402
from test_native_phase7 import quiet, raise_window, settle_ui  # noqa: E402
from test_native_ui_modern import app, game_root, make_window, wait_for  # noqa: E402,F401  (fixtures)
from tests.journeys import real_input  # noqa: E402

RESULTS: dict[str, object] = {}
# The real-input drag gate (test_real_input_raise_drag_keeps_pace). A drag planned at
# PLANNED_DRAG_MS should take at most STROKE_PACE_LIMIT_RATIO of it, and the median move
# (its handling plus the frames after it) at most MOVE_AND_FRAME_BUDGET_MS, the
# realtime-editing spec's frame target. Before this gate, on 6b11fc43, the OpenGL drag
# took 9.4-12.0 s for 5.0 s (pace 1.9-2.4, move and frame 19.9 ms): its cursor readout
# repainted the status bar on every move. Direct3D 9 took 1.11-1.49 there (moves 7.9-9.6
# ms), and takes 1.07-1.14 (moves 6.2-9.8 ms) since.
PLANNED_DRAG_MS = 5000
WARM_UP_DRAG_MS = 1500
DRAG_RUNS = 3
STROKE_PACE_LIMIT_RATIO = 1.25
MOVE_AND_FRAME_BUDGET_MS = 16.0
# OpenGL gets its own budgets. Qt composes a QOpenGLWidget's window on every 3D frame,
# outside the editor's code: about 14 ms of each 17.5 ms move-and-frame on a maximized
# 2560 x 1369 window, whether the readout refreshes every READOUT_DRAG_INTERVAL_MS or
# not at all during the drag (with show_readout stubbed out entirely, hovers included,
# it read 6.7-11.9 ms, the pace the same). The drag takes 1.23-1.35 of its plan, as the diagnosis measured with the
# readout removed (1.24-1.26); each stamp still rebuilds and uploads the whole mesh.
OPENGL_STROKE_PACE_LIMIT_RATIO = 1.45
OPENGL_MOVE_AND_FRAME_BUDGET_MS = 18.5     # 17.5-17.6 ms in five runs
PACE_LIMIT_RATIOS: dict[str, float] = {"OpenGL": OPENGL_STROKE_PACE_LIMIT_RATIO, "Direct3D9": STROKE_PACE_LIMIT_RATIO}
MOVE_AND_FRAME_BUDGETS_MS: dict[str, float] = {"OpenGL": OPENGL_MOVE_AND_FRAME_BUDGET_MS,
                                               "Direct3D9": MOVE_AND_FRAME_BUDGET_MS}
# The driver's own step with no input, just before the drag. Above this the machine is
# busy and the drag's pace says nothing about the editor (healthy 15.4-15.5 ms).
IDLE_STEP_LIMIT_MS = 16.5
IDLE_STEPS = 100
P90_FRACTION = 0.9
# Every drag gate: at least this share of the cursor steps reaches ViewportInput.move.
# Windows coalesces moves, so not every step arrives as its own move. The steps include
# the drag's approach: real_input.drag first eases the cursor to the press point.
MIN_MOVE_SHARE_RATIO = 0.6
DRAG_CURSOR_STEPS: int = (real_input.CURSOR_MOVE_MS + PLANNED_DRAG_MS) // real_input.CURSOR_STEP_MS
# The costly-frame gate (test_real_input_raise_drag_with_costly_frames_gets_input). The
# showcase's Direct3D 9 frame cost 18-20 ms, over the 16 ms frame period, and a timer
# tick already due as each frame ended kept every mouse move out until the release: 5-6
# moves of 197 cursor steps, 335 frames in a row with no move. With INPUT_GAP_MS after
# such a frame, 141-148 moves and runs of at most 5 frames.
PADDED_FRAME_MS = 20.0
MAX_VIEW_FRAME_RUN_WITHOUT_MOVE = 10
BLANK_MAP_PATCHES = "5x5"
MAP_TASKS_TIMEOUT_MS = 180000
MAXIMIZE_TIMEOUT_MS = 10000
VIEW_TIMEOUT_MS = 60000
# The real-map Direct3D 9 stamp gate (test_real_map_direct3d9_stamp_budget): a Raise
# stamp at radius STAMP_RADIUS world units on TEDEDIT_REAL_MAP (myrkr: 249 x 249
# samples, 1971 objects). It cost 36.8-38.5 ms at the median when every stamp rebuilt
# the whole terrain mesh for the camera radius and every company's member blockers
# from all placed objects; 5.3-6.2 ms since. Stamps that reached new objects cost 20-25
# ms (p90 about 23) while each preflight rebuilt the document's field view; 7.75 ms p90
# since that view lasts the stroke.
STAMP_RADIUS = 100.0
STAMP_STRENGTH = 1.0
STAMPS_PER_STROKE = 20
STAMP_STROKES = 3
STAMP_BUDGET_MS = 12.0
WORLD_UNITS_PER_STAMP = STAMP_RADIUS / 4.0     # the brush stamps every quarter radius
# The first-stroke gate (test_first_drag_after_a_real_map_load_keeps_its_moves). For 20-25
# s after a map load ends, thumbnail fingerprinting runs on a pool thread and held the GIL
# 41 % of the first stroke: that drag got 81-87 % of the mouse moves of the same drag
# repeated once fingerprinting was done, and 95-100 % with fingerprinting paused for the
# stroke (the recorded test results, problem 2).
MIN_FIRST_DRAG_MOVES_RATIO = 0.92
FINGERPRINTS_DONE_TIMEOUT_MS = 180000


@pytest.fixture(scope="module", autouse=True)
def report() -> Iterator[None]:
    yield
    print("\nSTROKE_NATIVE_RESULTS " + json.dumps(RESULTS, indent=2))


def blank_map_window(make_window: Callable[..., MainWindow], renderer: str) -> MainWindow:
    """Modern as make_window starts it (Legacy parked), a blank 5 x 5 patch land
    map, maximized, the 3D workspace from overhead, the Raise tool, the window in the
    foreground for real input."""
    window: MainWindow = make_window(renderer)
    window.show_document(MapDocument.new("land", patches=BLANK_MAP_PATCHES))
    window.showMaximized()
    assert wait_for(window.isMaximized, MAXIMIZE_TIMEOUT_MS)
    window.view_host.show_workspace("3d")
    assert wait_for(lambda: window.terrain_view is not None or window.renderer_failure, VIEW_TIMEOUT_MS)
    assert window.terrain_view is not None, window.renderer_failure
    assert wait_for(lambda: not [key for key in window._tasks if key[0] in ("names", "templates", "xml")],
                    MAP_TASKS_TIMEOUT_MS)
    window.thumbnail_manager.stop()
    # Unattended: the unsaved-changes prompt at teardown answers Discard instead of blocking.
    window.controllers.cinematics.prompts.ask = lambda *args, **kwargs: "Discard"
    real_input.bring_window_to_foreground(window)
    hub = window.controllers
    assert hub.camera.set("mode", "Overhead")
    window.shell.activate_entry("Height")
    window.shell.hint.close_hint()
    assert hub.session_controller.set("tool", "Raise") and hub.tool() == "Raise"
    window.terrain_view.setFocus()
    quiet(window)
    return window


def record_moves_and_frames(monkeypatch: pytest.MonkeyPatch, recorder: MoveFrameRecorder) -> None:
    from tededit.ui.d3d_view import D3DView
    from tededit.ui.viewport_input import ViewportInput
    monkeypatch.setattr(ViewportInput, "move", recorder.wrap_move(ViewportInput.move))
    monkeypatch.setattr(D3DView, "render", recorder.wrap_frame(D3DView.render))
    monkeypatch.setattr(MainWindow, "event", recorder.wrap_window_event(QMainWindow.event))


def zigzag_points(window: MainWindow) -> list[QPoint]:
    """Five screen points zigzagging over the map's middle third, as the diagnosis
    probe drew them (the recorded test results)."""
    view = window.terrain_view
    rows, cols = window.document.heights.shape
    third_x: float = (cols - 1) * CELL_SIZE / 3
    third_y: float = (rows - 1) * CELL_SIZE / 3
    world: list[tuple[float, float]] = [(third_x, third_y), (2 * third_x, 1.25 * third_y), (third_x, 1.5 * third_y),
                                         (2 * third_x, 1.75 * third_y), (third_x, 2 * third_y)]
    surface = view.mouse_capture_target
    points: list[QPoint] = []
    for x, y in world:
        px, py = view.project(np.array([(x, y, view.ground_height_at(x, y))], dtype=float))[0]
        assert 0 <= px < surface.width() and 0 <= py < surface.height(), (x, y, px, py)
        points.append(surface.mapToGlobal(QPointF(float(px), float(py))).toPoint())
    return points


def measure_idle_step_ms() -> float:
    started: float = perf_counter()
    for _ in range(IDLE_STEPS):
        turn = QEventLoop()
        QTimer.singleShot(real_input.CURSOR_STEP_MS, turn.quit)
        turn.exec()
    return (perf_counter() - started) * MILLISECONDS_PER_SECOND / IDLE_STEPS


def timed_drag(window: MainWindow, recorder: MoveFrameRecorder) -> StrokeRun:
    entries: int = len(window.document.history.labels)
    recorder.reset()
    recorder.is_recording = True
    try:
        drag_ms: float = real_input.drag(zigzag_points(window), PLANNED_DRAG_MS)
    finally:
        recorder.is_recording = False
    assert len(window.document.history.labels) == entries + 1, "the drag left no undo entry"
    costs: list[float] = recorder.move_costs_ms
    move_share_ratio: float = len(costs) / DRAG_CURSOR_STEPS
    assert move_share_ratio >= MIN_MOVE_SHARE_RATIO, (
        f"{len(costs)} of {DRAG_CURSOR_STEPS} cursor steps reached the 3D view as mouse moves; "
        f"longest frame run without a move {recorder.longest_view_frame_run_without_move}")
    return StrokeRun(drag_ms=round(drag_ms, 1), pace_ratio=round(drag_ms / PLANNED_DRAG_MS, 3), moves=len(costs),
                     move_share_ratio=round(move_share_ratio, 3),
                     longest_view_frame_run_without_move=recorder.longest_view_frame_run_without_move,
                     move_and_frame_median_ms=round(statistics.median(costs), 2),
                     move_and_frame_p90_ms=round(percentile(costs, P90_FRACTION), 2))


@pytest.mark.native_timing
@pytest.mark.parametrize("renderer", ["OpenGL", "Direct3D9"])
def test_real_input_raise_drag_keeps_pace(make_window: Callable[..., MainWindow], renderer: str,
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    """A real-input Raise zigzag planned at PLANNED_DRAG_MS on a maximized blank map,
    after one untimed warm-up drag: at the median of DRAG_RUNS runs the drag takes at
    most its renderer's pace limit (PACE_LIMIT_RATIOS), and a move with its frames
    costs at most its renderer's budget (MOVE_AND_FRAME_BUDGETS_MS)."""
    recorder = MoveFrameRecorder()
    # Before the window exists: patched after it, the window's event() override never ran.
    record_moves_and_frames(monkeypatch, recorder)
    window: MainWindow = blank_map_window(make_window, renderer)
    real_input.drag(zigzag_points(window), WARM_UP_DRAG_MS)
    quiet(window)
    assert window.terrain_view is not None, f"the 3D view went away: {window.renderer_failure}"
    idle_step_ms: float = measure_idle_step_ms()
    runs: list[StrokeRun] = []
    for _ in range(DRAG_RUNS):
        runs.append(timed_drag(window, recorder))
        quiet(window)
    pace_ratio: float = statistics.median(run["pace_ratio"] for run in runs)
    move_and_frame_ms: float = statistics.median(run["move_and_frame_median_ms"] for run in runs)
    result: dict[str, object] = dict(renderer=renderer, pace_ratio=pace_ratio, move_and_frame_median_ms=move_and_frame_ms,
                                     idle_step_ms=round(idle_step_ms, 2), planned_ms=PLANNED_DRAG_MS, runs=runs,
                                     window=(window.width(), window.height()),
                                     view=(window.terrain_view.width(), window.terrain_view.height()))
    RESULTS[f"real_input_raise_drag[{renderer}]"] = result
    print(f"STROKES real_input_raise_drag {result}", flush=True)
    assert idle_step_ms <= IDLE_STEP_LIMIT_MS, f"the machine is busy, rerun on a quiet one: {result}"
    assert pace_ratio <= PACE_LIMIT_RATIOS[renderer], result
    assert move_and_frame_ms <= MOVE_AND_FRAME_BUDGETS_MS[renderer], result


def pad_view_frames(window: MainWindow, frame_ms: float) -> None:
    """Make each Direct3D 9 frame's scene sync last at least ``frame_ms`` by busy-waiting,
    standing in for a big map's frame without needing one."""
    view = window.terrain_view
    sync_scene: Callable[[object], None] = view.before_render

    def padded_sync_scene(renderer: object) -> None:
        started: float = perf_counter()
        sync_scene(renderer)
        while (perf_counter() - started) * MILLISECONDS_PER_SECOND < frame_ms:
            pass
    view.before_render = padded_sync_scene


@pytest.mark.native_timing
def test_real_input_raise_drag_with_costly_frames_gets_input(make_window: Callable[..., MainWindow],
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    """The real-input Raise zigzag in Direct3D 9 with every frame padded past the frame
    period to PADDED_FRAME_MS: in every run at least MIN_MOVE_SHARE_RATIO of the cursor
    steps reach the view as moves (timed_drag), and at the median of DRAG_RUNS runs no
    more than MAX_VIEW_FRAME_RUN_WITHOUT_MOVE frames run between two moves. The drag's
    pace is not gated: costly frames slow it by design."""
    recorder = MoveFrameRecorder()
    record_moves_and_frames(monkeypatch, recorder)
    window: MainWindow = blank_map_window(make_window, "Direct3D9")
    pad_view_frames(window, PADDED_FRAME_MS)
    real_input.drag(zigzag_points(window), WARM_UP_DRAG_MS)
    quiet(window)
    assert window.terrain_view is not None, f"the 3D view went away: {window.renderer_failure}"
    runs: list[StrokeRun] = []
    for _ in range(DRAG_RUNS):
        runs.append(timed_drag(window, recorder))
        quiet(window)
    longest_run: float = statistics.median(run["longest_view_frame_run_without_move"] for run in runs)
    result: dict[str, object] = dict(padded_frame_ms=PADDED_FRAME_MS, cursor_steps=DRAG_CURSOR_STEPS,
                                     move_share_ratio=statistics.median(run["move_share_ratio"] for run in runs),
                                     longest_view_frame_run_without_move=longest_run, runs=runs)
    RESULTS["real_input_raise_drag_costly_frames"] = result
    print(f"STROKES real_input_raise_drag_costly_frames {result}", flush=True)
    assert longest_run <= MAX_VIEW_FRAME_RUN_WITHOUT_MOVE, result


@pytest.mark.native_timing
def test_real_map_direct3d9_stamp_budget(make_window: Callable[..., MainWindow], game_root: Path,
                                          tmp_path: Path) -> None:
    """Raise stamps across the real map's centre in the Direct3D 9 view, each the
    stroke's move (the plane write, the views' models, the objects and their members)
    timed in wall ms, the frame after it untimed: the median of STAMP_STROKES strokes
    of STAMPS_PER_STROKE stamps, after an untimed warm-up stroke, within
    STAMP_BUDGET_MS. Each stroke is undone."""
    window, view, hub = raise_window(make_window, game_root, tmp_path)
    assert hub.height.set("radius", STAMP_RADIUS) and hub.height.set("strength", STAMP_STRENGTH)
    document = window.document
    rows, cols = document.heights.shape
    centre_x, centre_y = (cols - 1) / 2.0, (rows - 1) / 2.0
    step: float = WORLD_UNITS_PER_STAMP / CELL_SIZE     # grid units per move: one stamp each

    def timed_stroke() -> list[float]:
        stamps_ms: list[float] = []
        entries: int = len(document.history.labels)
        hub.strokes.begin(centre_x, centre_y)
        settle_ui(window, view)
        for index in range(1, STAMPS_PER_STROKE + 1):
            started: float = perf_counter()
            hub.strokes.move(centre_x + index * step, centre_y)
            stamps_ms.append((perf_counter() - started) * MILLISECONDS_PER_SECOND)
            settle_ui(window, view)
        hub.end_stroke()
        assert len(document.history.labels) == entries + 1
        quiet(window)
        window.undo()
        quiet(window)
        return stamps_ms

    timed_stroke()
    stamps_ms: list[float] = [stamp for _ in range(STAMP_STROKES) for stamp in timed_stroke()]
    result: dict[str, object] = dict(median_ms=round(statistics.median(stamps_ms), 2),
                                     p90_ms=round(percentile(stamps_ms, P90_FRACTION), 2), max_ms=round(max(stamps_ms), 2),
                                     stamps=len(stamps_ms), grid=[rows, cols], objects=len(document.objects))
    RESULTS["real_map_direct3d9_stamp"] = result
    print(f"STROKES real_map_direct3d9_stamp {result}", flush=True)
    assert statistics.median(stamps_ms) <= STAMP_BUDGET_MS, result


def install_gesture_and_batch_clock(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A record (perf_counter seconds) of when each press and release reached the 3D
    view, and when each thumbnail fingerprint batch started on its pool thread with how
    many types it fingerprinted. A namespace, not a class: the native runner's source
    check reads module-level functions only."""
    from tededit.thumbnails import manager as manager_module
    from tededit.ui.viewport_input import ViewportInput
    clock = SimpleNamespace(presses=[], releases=[], batch_starts=[], batch_types=[])
    original_batch: Callable[..., tuple[object, list[object]]] = manager_module.fingerprint_batch
    original_press: Callable[..., object] = ViewportInput.press
    original_release: Callable[..., object] = ViewportInput.release

    def timed_batch(*args: object) -> tuple[object, list[object]]:
        clock.batch_starts.append(perf_counter())
        batches, rows = original_batch(*args)
        clock.batch_types.append(len(rows))
        return batches, rows

    def timed_press(viewport_input: ViewportInput, event: object) -> object:
        clock.presses.append(perf_counter())
        return original_press(viewport_input, event)

    def timed_release(viewport_input: ViewportInput, event: object) -> object:
        clock.releases.append(perf_counter())
        return original_release(viewport_input, event)
    monkeypatch.setattr(manager_module, "fingerprint_batch", timed_batch)
    monkeypatch.setattr(ViewportInput, "press", timed_press)
    monkeypatch.setattr(ViewportInput, "release", timed_release)
    return clock


def count_batches_started_in_last_drag(clock: SimpleNamespace) -> tuple[int, int]:
    """(batches started between the last press and release, types they fingerprinted).
    A batch the pool had queued before the press may start during the drag; it must
    return at once without fingerprinting anything."""
    pressed, released = clock.presses[-1], clock.releases[-1]
    in_drag: list[int] = [types for started, types in zip(clock.batch_starts, clock.batch_types)
                          if pressed <= started <= released]
    return len(in_drag), sum(in_drag)


def has_fingerprints_left(window: MainWindow) -> bool:
    manager = window.thumbnail_manager
    return bool(manager._unfingerprinted or manager._fingerprint_requests or manager._held_batches)


def real_map_window_as_its_load_ends(make_window: Callable[..., MainWindow], game_root: Path,
                                      tmp_path: Path) -> MainWindow:
    """The real map in Direct3D 9, maximized from overhead with the Raise tool, returned
    as soon as its load ends: the thumbnails it parked behind the load have just started."""
    from tededit.ui import main_window
    from test_native_objects import real_window
    main_window.QSettings("tededit", "tededit").setValue("gameFolder", str(game_root))
    window, view, _ = real_window(make_window, "Direct3D9", tmp_path)
    window.controllers.cinematics.prompts.ask = lambda *args, **kwargs: "Discard"
    window.shell.browser.set_collapsed(True)
    window.showMaximized()
    assert wait_for(window.isMaximized, MAXIMIZE_TIMEOUT_MS)
    assert wait_for(lambda: not window._map_loading(), MAP_TASKS_TIMEOUT_MS)
    real_input.bring_window_to_foreground(window)
    hub = window.controllers
    assert hub.camera.set("mode", "Overhead")
    window.shell.activate_entry("Height")
    window.shell.hint.close_hint()
    assert hub.session_controller.set("tool", "Raise") and hub.tool() == "Raise"
    view.setFocus()
    quiet(window)
    return window


@pytest.mark.native_timing
def test_first_drag_after_a_real_map_load_keeps_its_moves(make_window: Callable[..., MainWindow], game_root: Path,
                                                          tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The real-input Raise zigzag on the real map in Direct3D 9 as soon as its load ends,
    while thumbnail fingerprinting still has work, then again once fingerprinting is done:
    no fingerprint batch fingerprints a type if it starts between the first drag's press
    and release, and the first drag gets at least MIN_FIRST_DRAG_MOVES_RATIO of the second drag's mouse moves."""
    recorder = MoveFrameRecorder()
    record_moves_and_frames(monkeypatch, recorder)
    clock: SimpleNamespace = install_gesture_and_batch_clock(monkeypatch)
    window: MainWindow = real_map_window_as_its_load_ends(make_window, game_root, tmp_path)
    assert has_fingerprints_left(window), "fingerprinting ended before the first drag: nothing to measure"
    first: StrokeRun = timed_drag(window, recorder)
    batches_during_first_drag, types_during_first_drag = count_batches_started_in_last_drag(clock)
    assert wait_for(lambda: not has_fingerprints_left(window), FINGERPRINTS_DONE_TIMEOUT_MS)
    quiet(window)
    second: StrokeRun = timed_drag(window, recorder)
    moves_ratio: float = first["moves"] / second["moves"]
    result: dict[str, object] = dict(moves_ratio=round(moves_ratio, 3), batches_during_first_drag=batches_during_first_drag,
                                     types_during_first_drag=types_during_first_drag,
                                     batches=len(clock.batch_starts), first=first, second=second)
    RESULTS["first_drag_after_real_map_load"] = result
    print(f"STROKES first_drag_after_real_map_load {result}", flush=True)
    assert types_during_first_drag == 0, result
    assert moves_ratio >= MIN_FIRST_DRAG_MOVES_RATIO, result
