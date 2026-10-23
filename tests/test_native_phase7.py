"""Phase 7 native budgets for the shape tools
on the real map.

Run only native suites, without QT_QPA_PLATFORM, one native file per process
on a quiet machine, with TEDEDIT_REAL_MAP set to the approximately
5 MB land map. Times are GUI-thread CPU (QueryThreadCycleTime). Results
contain numbers only; the lead records them in the M1 execution record.

Per-move budgets are over the plain-hover baseline measured in the same
test: a hover alone pays the window's repaint and the readout (about 10-13
ms natively), which no Phase 7 gesture can remove. The commit budget leaves
out the kernel's object staging (stage_object_operations, a whole-document
pass every object edit and stroke end pays), timed as a span in the same run
and reported.
"""
import json
from time import perf_counter

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtWidgets import QApplication

from tededit.tools.hotswap_spike import percentile
from test_native_ui_modern import app, game_root, make_window, switch, wait_for  # noqa: F401
from test_native_tools import ground_pixel, settled, tools_window

pytestmark = pytest.mark.native_windows
RESULTS = {}
RENDERER = "Direct3D9"           # the OpenGL view is view-only: no shape gestures
COMMIT_BUDGET_MS = 200.0         # a 2000 x 400 ramp, over a plain move of the objects it reseats
MOVE_BUDGET_MS = 4.0             # per handle move over the plain hover, at the median
MOVE_P90_MS = 8.0                # and at the 90th percentile
MOVES = 40
RUNS = 3
L, N = Qt.LeftButton, Qt.NoButton
STAGING = {"tededit.kernel": ("stage_object_operations",)}


@pytest.fixture(scope="module", autouse=True)
def report_phase7():
    yield
    print("\nPHASE7_NATIVE_RESULTS " + json.dumps(RESULTS, indent=2))


def cpu_ms():
    """A thread-CPU clock in ms for the GUI thread."""
    from test_native_objects import _cycles_per_ms, _thread_cycles
    rate = _cycles_per_ms()
    return lambda: _thread_cycles() / rate


def ramp_window(make_window, game_root, tmp_path):
    window, view = tools_window(make_window, RENDERER, game_root, tmp_path)
    hub = window.controllers
    assert hub.session_controller.set("tool", "Ramp") and hub.tool() == "Ramp"
    view.setFocus()
    settled(window)
    return window, view, hub.shape


def settle_ui(window, view, frame=True):
    """The work a UI action causes, without a free-running processEvents
    (whose timer-driven particle frames would land in the window): pending
    layouts, a synchronous repaint of the Qt-painted widgets and, with
    ``frame``, the 3D view's next frame (its overlay sync and present)."""
    QApplication.sendPostedEvents(None, QEvent.LayoutRequest)
    window.repaint()
    if frame:
        view.render()


def series(samples):
    return dict(median=round(percentile(samples, .5), 2), p90=round(percentile(samples, .9), 2),
                max=round(max(samples), 2), per_move=[round(v, 2) for v in samples])


def test_shape_commit_budget_on_real_map(make_window, game_root, tmp_path, monkeypatch):
    """Apply of a 2000 x 400 ramp across the map centre (objects on it
    reseated), with the layouts and the window's repaint: its GUI-thread CPU
    over a plain move of the same reseated objects (the shared object-edit
    path every object move pays: the kernel's staging, the roster and the
    object views), timed the same way in the same run, within 200 ms at the
    median of three, each undone. The staging and the 3D frame are reported
    apart."""
    from test_native_objects import outermost_spans
    window, view, shape = ramp_window(make_window, game_root, tmp_path)
    doc = window.document
    rows, cols = doc.heights.shape
    assert (cols - 1) * 20 > 2400 and (rows - 1) * 20 > 800, (rows, cols)
    cx, cy = (cols - 1) * 10.0, (rows - 1) * 10.0
    low, high = (float(value) for value in doc.height_range())
    for key, value in (("ramp_width", 400.0), ("ramp_side_falloff", 40.0), ("ramp_ends", "Typed"),
                       ("ramp_h0", low), ("ramp_h1", low + 0.5 * (high - low)),
                       ("keep_walkable", "Off"), ("update_passability", True)):
        assert shape.set(key, value), key
    spans = outermost_spans(monkeypatch, STAGING)
    clock = cpu_ms()
    applied, staged, gated, frames, walls, baseline, extra = [], [], [], [], [], [], []
    for _ in range(RUNS):
        before = {o.objectid: o.position for o in doc.objects}
        assert shape.add_point(cx - 1000.0, cy) and shape.add_point(cx + 1000.0, cy)
        settled(window)
        entries = len(doc.history.labels)
        spans.clear()
        started, wall = clock(), perf_counter()
        assert shape.apply()
        settle_ui(window, view, frame=False)   # the views' layout and repaint
        done = clock()
        view.render()                          # the 3D frame: its chunk rebuilds and present
        frames.append(clock() - done)
        walls.append((perf_counter() - wall) * 1000)
        staging = sum(span[3] for span in spans)
        applied.append(done - started)
        staged.append(staging)
        gated.append(done - started - staging)
        assert len(doc.history.labels) == entries + 1 and not shape.pending()
        reseated = [o.objectid for o in doc.objects
                    if o.objectid in before and o.position != before[o.objectid]]
        QApplication.processEvents()
        window.undo()
        settled(window)
        # The same objects moved by one unit through the plain object path.
        assert reseated
        moves = {oid: (before[oid][0] + 1.0, before[oid][1]) for oid in reseated}
        started = clock()
        assert doc.move_objects(moves)
        settle_ui(window, view, frame=False)
        baseline.append(clock() - started)
        extra.append(applied[-1] - baseline[-1])
        QApplication.processEvents()
        window.undo()
        settled(window)
    result = dict(extra_median=round(percentile(extra, .5), 1), extra=[round(v, 1) for v in extra],
                  object_move=[round(v, 1) for v in baseline], reseated=len(reseated),
                  gated_median=round(percentile(gated, .5), 1), apply=[round(v, 1) for v in applied],
                  staging=[round(v, 1) for v in staged], gated=[round(v, 1) for v in gated],
                  frame=[round(v, 1) for v in frames], wall=[round(v, 1) for v in walls], runs=RUNS)
    RESULTS["shape_commit_ms"] = result
    print(f"PHASE7 shape_commit {result}", flush=True)
    assert percentile(extra, .5) <= COMMIT_BUDGET_MS, result


def test_shape_preview_move_budget(make_window, game_root, tmp_path, monkeypatch):
    """Dragging a ramp end through the 3D view against a plain hover over the
    same path (the Ramp tool, no gesture), each move timed as the routed move
    plus the layouts and the window's repaint: the drag within 4 ms of the
    hover at the median and 8 ms at the 90th percentile, with no kernel call
    before the commit. The 3D frames are timed apart and reported."""
    from test_native_objects import KERNEL_WORK, outermost_spans
    from test_native_objects import send as send_view
    window, view, shape = ramp_window(make_window, game_root, tmp_path)
    centre = view.input._ground_xy(QPointF(view.width() / 2, view.height() / 2))
    assert centre is not None
    cx, cy = centre
    for key, value in (("ramp_width", 120.0), ("keep_walkable", "Warn")):
        assert shape.set(key, value), key
    path = [ground_pixel(view, cx + 150.0 - 2.0 * step, cy + 1.5 * step) for step in range(1, MOVES + 1)]
    clock = cpu_ms()

    def timed_moves(buttons):
        moves, frames = [], []
        for point in path:
            started = clock()
            send_view(view, QEvent.MouseMove, point, N, buttons)
            settle_ui(window, view, frame=False)
            moved = clock()
            view.render()
            moves.append(moved - started)
            frames.append(clock() - moved)
            QApplication.processEvents()
        return moves, frames

    # The baseline: a plain hover with the Ramp tool and nothing pending.
    hover, hover_frames = timed_moves(N)
    assert not shape.pending()
    assert shape.add_point(cx - 150.0, cy) and shape.add_point(cx + 150.0, cy)
    settled(window)
    end = ground_pixel(view, cx + 150.0, cy)
    send_view(view, QEvent.MouseMove, end, N, N)
    QApplication.processEvents()
    assert shape.hover_handle == 1
    spans = outermost_spans(monkeypatch, KERNEL_WORK)
    send_view(view, QEvent.MouseButtonPress, end, L, L)
    QApplication.processEvents()
    drag, drag_frames = timed_moves(L)
    assert not spans, spans                 # no kernel call before the commit
    send_view(view, QEvent.MouseButtonRelease, path[-1], L, N)
    QApplication.processEvents()
    assert shape.pending() and shape.dragging is None
    over = dict(median=round(percentile(drag, .5) - percentile(hover, .5), 2),
                p90=round(percentile(drag, .9) - percentile(hover, .9), 2))
    result = dict(drag=series(drag), hover=series(hover), over_hover=over,
                  drag_frame=series(drag_frames), hover_frame=series(hover_frames), moves=MOVES)
    RESULTS["shape_handle_move_ms"] = result
    print(f"PHASE7 shape_handle_move {result}", flush=True)
    assert over["median"] <= MOVE_BUDGET_MS and over["p90"] <= MOVE_P90_MS, result
    shape.cancel(quiet=True)
