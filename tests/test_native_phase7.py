"""Phase 7 native budgets for the shape tools (plan verification criteria), the Spline
mode (plan verification criteria) and symmetry (plan verification criteria), the design notes, on the
real map.

Run only native suites, without QT_QPA_PLATFORM, one native file per process
on a quiet machine, with TEDEDIT_REAL_MAP set to the approximately
5 MB land map. Times are GUI-thread CPU (QueryThreadCycleTime). Results
contain numbers only; the lead records them in the milestone's execution record.

Per-move budgets are over the plain-hover baseline measured in the same
test: a hover alone pays the window's repaint and the readout (about 10-13
ms natively), which no Phase 7 gesture can remove. Commit budgets are over
the plain object edit of the same objects, timed the same way in the same
run (a move of the objects a shape reseats; a place_objects of a spline's
positions): the shared object-edit path, the kernel's staging included, is
every object edit's cost. The staging is timed as a span and reported.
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


# Phase 7 M2 (plan verification criteria): the Objects Spline mode. A spline of four points
# across the map centre in the Direct3D view, Prop_Gnarl_Tree01a every 60 units.
SPLINE_INTERVAL = 60.0


def spline_window(make_window, game_root, tmp_path):
    from test_native_objects import TYPE
    window, view = tools_window(make_window, RENDERER, game_root, tmp_path)
    objects = window.controllers.objects
    choice = next((c for c in objects.provider.choices() if c.name.upper() == TYPE.upper()), None)
    assert choice is not None, f"{TYPE} is not a placement choice"
    assert objects.set("placement_type", choice)
    assert objects.set("mode", "Spline") and window.controllers.tool() == "Place"
    assert objects.set("spline_interval", SPLINE_INTERVAL)
    view.setFocus()
    settled(window)
    return window, view, objects, choice


def spline_points(cx, cy, half):
    return ((cx - half, cy), (cx - half / 3, cy + 80.0), (cx + half / 3, cy - 80.0), (cx + half, cy))


PREVIEW_READS = ("import_kernel_module", "document_kind")


def preview_reads(monkeypatch, doc):
    """Record each kernel call (the KERNEL_WORK targets, module imports and
    header reads) and game-data footprint read as (scope, name): "preview"
    inside SplineTool._preview (preview generation), "idle" inside the idle
    preparation, "prepare" inside a synchronous SplineTool.prepare (within a
    gesture or a setting change) and "other" elsewhere (the command refresh
    reads the header kind, for instance)."""
    from tededit import kernel
    from tededit.controllers import spline_tool
    from test_native_objects import KERNEL_WORK
    reads, stack = [], []

    def scope_now():
        for scope in ("preview", "idle", "prepare"):
            if scope in stack:
                return scope
        return "other"

    def scoped(scope, original):
        def run(*args, **kwargs):
            stack.append(scope)
            try:
                return original(*args, **kwargs)
            finally:
                stack.pop()
        return run

    def recorded(name, original):
        def run(*args, **kwargs):
            reads.append((scope_now(), name))
            return original(*args, **kwargs)
        return run

    for scope, name in (("prepare", "prepare"), ("preview", "_preview"), ("idle", "_idle_prepare")):
        monkeypatch.setattr(spline_tool.SplineTool, name, scoped(scope, getattr(spline_tool.SplineTool, name)))
    for name in (*KERNEL_WORK["tededit.kernel"], *PREVIEW_READS):
        monkeypatch.setattr(kernel, name, recorded(name, getattr(kernel, name)))
    monkeypatch.setattr(doc, "obstacle_footprint", recorded("obstacle_footprint", doc.obstacle_footprint))
    return reads


def unseen_choice(objects, doc, used):
    """A placeable catalogue type the session has not read: not on the map
    and not ``used``."""
    on_map = {o.type_crc for o in doc.objects}
    from tededit.controllers.spline_tool import type_crc
    for choice in objects.provider.choices():
        if (choice.source != "map" and choice.name.upper() != used.upper()
                and type_crc(choice) not in on_map and objects.provider.enabled(choice)):
            return choice
    pytest.fail("no unseen placeable type in the catalogue")


def test_spline_preview_move_budget(make_window, game_root, tmp_path, monkeypatch):
    """Dragging a spline control point through the 3D view (the ghosts and
    the curve follow every move) against a plain hover over the same path
    (the Spline mode, nothing pending), each move timed as the routed move
    plus the layouts and the window's repaint: the drag within 4 ms of the
    hover at the median and 8 ms at the 90th percentile, with no kernel call
    before the commit. The 3D frames (the ghost models included) are timed
    apart and reported.

    Preview generation never reads the kernel or the game data, from the
    first point on: the first point finds its inputs read at idle; a map
    edit and its Undo read nothing; only a type the session has not read (at
    Interval 0, the cold default-interval lookup) is read, by prepare when
    it is chosen, never by the preview."""
    from test_native_objects import KERNEL_WORK, outermost_spans
    from test_native_objects import send as send_view
    window, view, objects, _choice = spline_window(make_window, game_root, tmp_path)
    centre = view.input._ground_xy(QPointF(view.width() / 2, view.height() / 2))
    assert centre is not None
    cx, cy = centre
    points = spline_points(cx, cy, 300.0)
    path = [ground_pixel(view, cx + 300.0 - 2.0 * step, cy + 1.5 * step) for step in range(1, MOVES + 1)]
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

    # The baseline: a plain hover in the Spline mode with nothing pending.
    hover, hover_frames = timed_moves(N)
    assert not objects.spline.pending()
    doc = window.document
    reads = preview_reads(monkeypatch, doc)
    assert objects.spline_add_point(*points[0])
    assert not [r for r in reads if r[0] != "other"], reads   # read at idle
    for point in points[1:]:
        assert objects.spline_add_point(*point)
    settled(window)
    ghosts = len(objects.spline.overlay().ghosts)
    end = ground_pixel(view, *points[-1])
    send_view(view, QEvent.MouseMove, end, N, N)
    QApplication.processEvents()
    assert objects.spline.hover == len(points) - 1
    spans = outermost_spans(monkeypatch, KERNEL_WORK)
    send_view(view, QEvent.MouseButtonPress, end, L, L)
    QApplication.processEvents()
    assert objects.spline.dragging == len(points) - 1
    drag, drag_frames = timed_moves(L)
    assert not spans, spans                 # no kernel call before the commit
    send_view(view, QEvent.MouseButtonRelease, path[-1], L, N)
    QApplication.processEvents()
    assert objects.spline.pending() and objects.spline.dragging is None
    # A map edit and its Undo under the pending spline, then a type the
    # session has not read at Interval 0.
    obj = doc.objects[0]
    seen = len(reads)
    assert doc.move_objects({obj.objectid: (obj.position[0] + 20.0, obj.position[1])})
    settled(window)
    window.undo()
    settled(window)
    assert not [r for r in reads[seen:] if r[0] in ("preview", "prepare")], reads[seen:]
    other = unseen_choice(objects, doc, _choice.name)
    seen = len(reads)
    assert objects.set("spline_interval", 0.0)
    assert objects.set("placement_type", other)
    settled(window)
    assert ("prepare", "obstacle_footprint") in reads[seen:], reads[seen:]
    assert objects.spline.plan().step is not None
    assert not [r for r in reads if r[0] == "preview"], reads
    over = dict(median=round(percentile(drag, .5) - percentile(hover, .5), 2),
                p90=round(percentile(drag, .9) - percentile(hover, .9), 2))
    result = dict(drag=series(drag), hover=series(hover), over_hover=over, ghosts=ghosts,
                  drag_frame=series(drag_frames), hover_frame=series(hover_frames), moves=MOVES)
    RESULTS["spline_point_move_ms"] = result
    print(f"PHASE7 spline_point_move {result}", flush=True)
    assert over["median"] <= MOVE_BUDGET_MS and over["p90"] <= MOVE_P90_MS, result
    objects.spline_cancel()


def test_spline_commit_budget_on_real_map(make_window, game_root, tmp_path, monkeypatch):
    """Enter on a pending spline (about 30 objects, Skip occupied on), with
    the layouts and the window's repaint: its GUI-thread CPU over a plain
    MapDocument.place_objects of the same positions and headings (the shared
    object-edit path: the kernel's staging, the roster and the object views),
    timed the same way in the same run, within 200 ms at the median of three,
    each undone. The staging and the 3D frame are reported apart."""
    from test_native_objects import outermost_spans
    window, view, objects, choice = spline_window(make_window, game_root, tmp_path)
    doc = window.document
    rows, cols = doc.heights.shape
    cx, cy = (cols - 1) * 10.0, (rows - 1) * 10.0
    points = spline_points(cx, cy, 900.0)
    spans = outermost_spans(monkeypatch, STAGING)
    clock = cpu_ms()
    applied, staged, frames, walls, baseline, extra, counts = [], [], [], [], [], [], []
    for _ in range(RUNS):
        for point in points:
            assert objects.spline_add_point(*point)
        settled(window)
        plan = objects.spline.plan()
        positions, headings = plan.positions, plan.headings
        counts.append(len(positions))
        assert len(positions) >= 10, len(positions)
        entries = len(doc.history.labels)
        spans.clear()
        started, wall = clock(), perf_counter()
        assert objects.spline_apply()
        settle_ui(window, view, frame=False)   # the views' layout and repaint
        done = clock()
        view.render()                          # the 3D frame
        frames.append(clock() - done)
        walls.append((perf_counter() - wall) * 1000)
        staged.append(sum(span[3] for span in spans))
        applied.append(done - started)
        assert len(doc.history.labels) == entries + 1 and not objects.spline.pending()
        QApplication.processEvents()
        window.undo()
        settled(window)
        # The same objects through the plain placement path.
        started = clock()
        assert doc.place_objects(objects.provider, choice, positions, headings=headings)
        settle_ui(window, view, frame=False)
        baseline.append(clock() - started)
        extra.append(applied[-1] - baseline[-1])
        QApplication.processEvents()
        window.undo()
        settled(window)
    result = dict(extra_median=round(percentile(extra, .5), 1), extra=[round(v, 1) for v in extra],
                  place_objects=[round(v, 1) for v in baseline], objects=counts,
                  apply=[round(v, 1) for v in applied], staging=[round(v, 1) for v in staged],
                  frame=[round(v, 1) for v in frames], wall=[round(v, 1) for v in walls], runs=RUNS)
    RESULTS["spline_commit_ms"] = result
    print(f"PHASE7 spline_commit {result}", flush=True)
    assert percentile(extra, .5) <= COMMIT_BUDGET_MS, result


# Phase 7 M3 (plan verification criteria): symmetry. A Raise stroke at the map's quarter
# point (off every axis), radius 100, one stamp per move.
MIRROR_RADIUS = 100.0
MIRROR_MOVES = 20
MIRROR_SLACK_MS = 2.0


def raise_window(make_window, game_root, tmp_path):
    window, view = tools_window(make_window, RENDERER, game_root, tmp_path)
    hub = window.controllers
    assert hub.session_controller.set("tool", "Raise") and hub.tool() == "Raise"
    for key, value in (("radius", MIRROR_RADIUS), ("strength", 5.0)):
        assert hub.height.set(key, value), key
    view.setFocus()
    settled(window)
    return window, view, hub


@pytest.mark.parametrize("mode", ["X", "4-way"])
def test_mirrored_stroke_budget(make_window, game_root, tmp_path, mode):
    """A mirrored Raise stroke's stamps against the same stroke unmirrored,
    in the same run, each move timed as the routed stamp plus the layouts
    and the window's repaint: the mirrored median within images x the
    unmirrored median + 2 ms (images counts the stroke's own stamp: 2 for
    X, 4 for 4-way). One plane write per stamp covers the images' union
    window (offscreen: test_mirror_strokes.py::test_mirrored_stamp_budget),
    so a 4-way stroke at the quarter point writes a window across half the
    map in each direction. The 3D frames are timed apart and reported."""
    from tededit import symmetry
    window, view, hub = raise_window(make_window, game_root, tmp_path)
    doc = window.document
    rows, cols = doc.heights.shape
    gx, gy = (cols - 1) / 4.0, (rows - 1) / 4.0
    step = MIRROR_RADIUS / 4.0 / 20.0       # the stamp spacing, in vertices
    clock = cpu_ms()

    def timed_stroke():
        stamps, frames = [], []
        entries = len(doc.history.labels)
        hub.strokes.begin(gx, gy)
        settle_ui(window, view)
        for n in range(1, MIRROR_MOVES + 1):
            started = clock()
            hub.strokes.move(gx + n * step, gy)
            settle_ui(window, view, frame=False)
            done = clock()
            view.render()
            stamps.append(done - started)
            frames.append(clock() - done)
        hub.end_stroke()
        settled(window)
        assert len(doc.history.labels) == entries + 1
        window.undo()
        settled(window)
        return stamps, frames

    plain, plain_frames = timed_stroke()
    assert hub.session_controller.set("mirror", mode)
    settled(window)
    mirrored, mirrored_frames = timed_stroke()
    assert hub.session_controller.set("mirror", "Off")
    images = symmetry.image_count(mode) + 1
    budget = images * percentile(plain, .5) + MIRROR_SLACK_MS
    result = dict(mode=mode, images=images, mirrored=series(mirrored), plain=series(plain),
                  budget_ms=round(budget, 2), mirrored_frame=series(mirrored_frames),
                  plain_frame=series(plain_frames), moves=MIRROR_MOVES)
    RESULTS[f"mirrored_stroke_ms[{mode}]"] = result
    print(f"PHASE7 mirrored_stroke {result}", flush=True)
    assert percentile(mirrored, .5) <= budget, result


def test_mirror_half_real_map(make_window, game_root, tmp_path, monkeypatch):
    """Mirror map half (X, from the left, seam 4, Team_NN renumbering on) on
    the real map, with the layouts and the window's repaint: its GUI-thread
    CPU, wall time, the kernel's staging and the 3D frame after it are
    recorded, not gated (spec: the time is reported). One undo entry; Undo
    restores the heights and the roster."""
    from test_native_objects import outermost_spans
    window, view = tools_window(make_window, RENDERER, game_root, tmp_path)
    doc = window.document
    session = window.controllers.session_controller
    assert window.controllers.registry.state("map.mirror_half").enabled
    heights, objects = doc.heights.copy(), tuple(doc.objects)
    plan = doc.mirror_plan("X", "left")
    spans = outermost_spans(monkeypatch, STAGING)
    clock = cpu_ms()
    entries = len(doc.history.labels)
    started, wall = clock(), perf_counter()
    result = session.mirror_half("X", "left", 4, True)
    settle_ui(window, view, frame=False)
    done = clock()
    view.render()
    frame = clock() - done
    wall = (perf_counter() - wall) * 1000
    assert result is not None, getattr(session, "mirror_message", "")
    assert doc.history.labels[entries:] == ("Mirror map",)
    report = dict(cpu=round(done - started, 1), wall=round(wall, 1), frame=round(frame, 1),
                  staging=round(sum(span[3] for span in spans), 1), deleted=result.deleted,
                  copied=result.copied, renumbered=result.renumbered, kept_types=result.kept_types,
                  warnings=list(result.warnings), planned=(len(plan.deleted), len(plan.copies)),
                  grid=list(doc.heights.shape), objects_before=len(objects), status=session.mirror_message)
    RESULTS["mirror_half_ms"] = report
    print(f"PHASE7 mirror_half {report}", flush=True)
    QApplication.processEvents()
    window.undo()
    settled(window)
    assert (doc.heights == heights).all() and tuple(doc.objects) == objects
