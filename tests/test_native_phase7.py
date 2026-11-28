"""Phase 7 native budgets for the shape tools (plan verification criteria), the Spline
mode (plan verification criteria), symmetry (plan verification criteria), the Scatter mode's Density
fill (plan verification criteria), and the balance report and Check map (plan verification criteria),
the design notes, on the real map.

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
from preview_guard import DENSITY_READS, DENSITY_SCOPES, gesture_reads, preview_reads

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


def quiet(window):
    """Edits gone quiet, as between a user's commits: the background tasks
    done and the window's settle timer fired (collector.settle froze the
    heap). Without it a full collection of the real map's heap (about 0.1-0.3
    s offscreen) lands in whichever timed window follows an edit sooner."""
    settled(window)
    assert wait_for(lambda: not window._settle_timer.isActive(), 10000)
    QApplication.processEvents()


def plain_placement(window, objects, positions, headings, choices):
    """The same objects placed through the shared object-edit path as a
    commit places them: MapDocument.place_objects inside the window's
    shell-refresh scope (its deferred refresh drained when the scope closes)
    and the placed objects selected, as Place, a spline and a scatter
    release all select what they placed."""
    token = window._begin_shell_refresh()
    try:
        ids = window.document.place_objects(objects.provider, choices[0], positions, headings=headings,
                                            choices=choices)
        objects.select(ids)
    finally:
        window._end_shell_refresh(token)
    return ids


def series(samples):
    return dict(median=round(percentile(samples, .5), 2), p90=round(percentile(samples, .9), 2),
                max=round(max(samples), 2), per_move=[round(v, 2) for v in samples])


@pytest.mark.native_timing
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
        quiet(window)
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
        quiet(window)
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


@pytest.mark.native_timing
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
SPLINE_COMMIT_RUNS = 5           # commits; with the warm-up, one noisy run cannot decide the median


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


def unseen_choice(objects, doc, *used):
    """A placeable catalogue type the session has not read: not on the map
    and none of ``used``."""
    on_map = {o.type_crc for o in doc.objects}
    used = {name.upper() for name in used}
    from tededit.controllers.spline_tool import type_crc
    for choice in objects.provider.choices():
        if (choice.source != "map" and choice.name.upper() not in used
                and type_crc(choice) not in on_map and objects.provider.enabled(choice)):
            return choice
    pytest.fail("no unseen placeable type in the catalogue")


@pytest.mark.native_timing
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


@pytest.mark.native_timing
def test_spline_commit_budget_on_real_map(make_window, game_root, tmp_path, monkeypatch):
    """Enter on a pending spline (about 30 objects, Skip occupied on), with
    the layouts and the window's repaint: its GUI-thread CPU over a plain
    MapDocument.place_objects of the same positions and headings (the shared
    object-edit path: the kernel's staging, the roster and the object views),
    timed the same way in the same run, within 200 ms at the median of
    five, each undone. The staging and the 3D frame are reported apart.

    Both sides start from the same state: one untimed round of each first
    (the types resolved, the views' first placement paid), the edits quiet
    before each timed window (``quiet``: no full collection lands in one
    side by chance), and the baseline doing what the commit does around
    place_objects (``plain_placement``: the shell-refresh scope and the
    selection)."""
    from test_native_objects import outermost_spans
    window, view, objects, choice = spline_window(make_window, game_root, tmp_path)
    doc = window.document
    rows, cols = doc.heights.shape
    cx, cy = (cols - 1) * 10.0, (rows - 1) * 10.0
    points = spline_points(cx, cy, 900.0)

    def pending_plan():
        for point in points:
            assert objects.spline_add_point(*point)
        settled(window)
        return objects.spline.plan()

    # The warm-up round, untimed.
    plan = pending_plan()
    assert objects.spline_apply()
    window.undo()
    quiet(window)
    assert plain_placement(window, objects, plan.positions, plan.headings, plan.choices)
    window.undo()
    quiet(window)
    spans = outermost_spans(monkeypatch, STAGING)
    clock = cpu_ms()
    applied, staged, frames, walls, baseline, extra, counts = [], [], [], [], [], [], []
    for _ in range(SPLINE_COMMIT_RUNS):
        plan = pending_plan()
        quiet(window)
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
        quiet(window)
        # The same objects through the plain placement path.
        started = clock()
        assert plain_placement(window, objects, positions, headings, plan.choices)
        settle_ui(window, view, frame=False)
        baseline.append(clock() - started)
        extra.append(applied[-1] - baseline[-1])
        QApplication.processEvents()
        window.undo()
        quiet(window)
    result = dict(extra_median=round(percentile(extra, .5), 1), extra=[round(v, 1) for v in extra],
                  place_objects=[round(v, 1) for v in baseline], objects=counts,
                  apply=[round(v, 1) for v in applied], staging=[round(v, 1) for v in staged],
                  frame=[round(v, 1) for v in frames], wall=[round(v, 1) for v in walls],
                  runs=SPLINE_COMMIT_RUNS, warmup="one untimed round of each; quiet before each window")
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


@pytest.mark.native_timing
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


# Phase 7 M4 (plan verification criteria and 18): the Scatter mode's Density fill. A stroke
# across the map centre in the Direct3D view with a two-type palette.
DENSITY_RADIUS = 40.0            # stamps every 10 units
DENSITY = 10.0                   # objects per 10,000 square units: about 5 per stamp
DENSITY_STEP = 10.5              # world units per move: a stamp on (nearly) every move
DENSITY_RUNS = 7                 # commits; the median of seven, so one noisy run cannot decide it


def density_window(make_window, game_root, tmp_path):
    from tededit.palette import Palette
    from test_native_objects import TYPE
    window, view, objects, choice = spline_window(make_window, game_root, tmp_path)
    other = unseen_choice(objects, window.document, choice.name)
    assert objects.set("mode", "Scatter") and objects.set("scatter_fill", "Density")
    assert objects.set("palette", Palette(((TYPE, 50), (other.name, 50))))
    for key, value in (("scatter_radius", DENSITY_RADIUS), ("scatter_density", DENSITY),
                       ("scatter_spacing", 20.0), ("scatter_max_slope", 35.0)):
        assert objects.set(key, value), key
    view.setFocus()
    settled(window)                  # the idle preparation reads the palette types
    return window, view, objects


@pytest.mark.native_timing
def test_density_scatter_move_budget(make_window, game_root, tmp_path, monkeypatch):
    """A held Density stroke through the 3D view (a stamp and its ghosts on
    every move) against a plain hover over the same path (the Density fill,
    no button), each move timed as the routed move plus the layouts and the
    window's repaint: the stroke within 4 ms of the hover at the median and
    8 ms at the 90th percentile, with no kernel call before the release. The
    3D frames (the ghost models included) are timed apart and reported."""
    from test_native_objects import KERNEL_WORK, outermost_spans
    from test_native_objects import send as send_view
    from tededit.controllers.density_tool import DensityTool
    from tededit.palette import Palette
    window, view, objects = density_window(make_window, game_root, tmp_path)
    doc = window.document
    centre = view.input._ground_xy(QPointF(view.width() / 2, view.height() / 2))
    assert centre is not None
    cx, cy = centre
    start = (cx - DENSITY_STEP * MOVES / 2, cy)
    path = [ground_pixel(view, start[0] + DENSITY_STEP * step, cy) for step in range(1, MOVES + 1)]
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

    hover, hover_frames = timed_moves(N)
    assert objects.density.stroke is None
    first = ground_pixel(view, *start)
    send_view(view, QEvent.MouseMove, first, N, N)
    QApplication.processEvents()
    # The live tool connected its timer before the guard wrapped the callback.
    objects.density._replay_timer.timeout.disconnect(objects.density._on_replay_timer_elapsed)
    reads = preview_reads(monkeypatch, doc, DensityTool, DENSITY_SCOPES, DENSITY_READS)
    objects.density._replay_timer.timeout.connect(objects.density._on_replay_timer_elapsed)
    spans = outermost_spans(monkeypatch, KERNEL_WORK)
    send_view(view, QEvent.MouseButtonPress, first, L, L)
    stroke, stroke_frames = timed_moves(L)
    stroke_ = objects.density.stroke
    assert stroke_ is not None and len(stroke_.centres) >= MOVES
    assert not spans, spans                 # no kernel call before the release
    # Nor a module import, header or capability read, or footprint, from
    # the press (its refusal and preparation included), the stamps or their
    # replays.
    assert not gesture_reads(reads), reads
    ghosts = len(objects.scatter_ghosts)
    entries = len(doc.history.labels)
    send_view(view, QEvent.MouseButtonRelease, path[-1], L, N)
    QApplication.processEvents()
    assert len(doc.history.labels) == entries + 1 and objects.density.stroke is None
    over = dict(median=round(percentile(stroke, .5) - percentile(hover, .5), 2),
                p90=round(percentile(stroke, .9) - percentile(hover, .9), 2))
    result = dict(stroke=series(stroke), hover=series(hover), over_hover=over, ghosts=ghosts,
                  stamps=len(stroke_.centres), stroke_frame=series(stroke_frames),
                  hover_frame=series(hover_frames),
                  moves=MOVES)
    RESULTS["density_stroke_move_ms"] = result
    print(f"PHASE7 density_stroke_move {result}", flush=True)
    assert over["median"] <= MOVE_BUDGET_MS and over["p90"] <= MOVE_P90_MS, result
    window.undo()
    settled(window)
    # A type the session has not read, chosen under a held stroke: read at
    # the next idle turn, never by the change or the replay.
    palette = objects.get("palette")
    fresh = unseen_choice(objects, doc, *palette.names)
    send_view(view, QEvent.MouseButtonPress, first, L, L)
    QApplication.processEvents()
    seen = len(reads)
    assert objects.set("palette", Palette((*palette.entries, (fresh.name, 50))))
    assert not [r for r in reads[seen:] if r[0] != "other"], reads[seen:]
    settled(window)
    assert ("idle", "obstacle_footprint") in reads[seen:], reads[seen:]
    assert not gesture_reads(reads), reads
    send_view(view, QEvent.MouseButtonRelease, first, L, N)
    QApplication.processEvents()
    window.undo()
    settled(window)


@pytest.mark.native_timing
def test_density_scatter_commit_budget_on_real_map(make_window, game_root, tmp_path, monkeypatch):
    """Release of a Density stroke (five stamps, about 20 objects of two
    types), with the layouts and the window's repaint: its GUI-thread CPU
    over a plain MapDocument.place_objects of the same positions, headings
    and types (the shared object-edit path), timed the same way in the same
    run, within 200 ms at the median of seven, each undone. The staging and
    the 3D frame are reported apart.

    Both sides start from the same state: one untimed round of each first
    (both palette types resolved, the views' first placement paid), the
    edits quiet before each timed window (``quiet``: no full collection
    lands in one side by chance) and the baseline doing what the release
    does around place_objects (``plain_placement``: the shell-refresh scope
    and the selection)."""
    from test_native_objects import outermost_spans
    from test_native_objects import send as send_view
    window, view, objects = density_window(make_window, game_root, tmp_path)
    doc = window.document
    centre = view.input._ground_xy(QPointF(view.width() / 2, view.height() / 2))
    assert centre is not None
    cx, cy = centre
    path = [ground_pixel(view, cx - 20.0 + DENSITY_STEP * step, cy) for step in range(5)]

    def held_stroke():
        send_view(view, QEvent.MouseButtonPress, path[0], L, L)
        for point in path[1:]:
            send_view(view, QEvent.MouseMove, point, N, L)
        QApplication.processEvents()
        return list(objects.density.stroke.placements)

    def plain(placements):
        return plain_placement(window, objects, [(x, y) for x, y, _h, _c in placements],
                               [h for _x, _y, h, _c in placements], [c for _x, _y, _h, c in placements])

    # The warm-up round, untimed: the palette's types (about ten of each)
    # placed by each side.
    placements = held_stroke()
    send_view(view, QEvent.MouseButtonRelease, path[-1], L, N)
    QApplication.processEvents()
    window.undo()
    quiet(window)
    assert plain(placements)
    window.undo()
    quiet(window)
    spans = outermost_spans(monkeypatch, STAGING)
    clock = cpu_ms()
    applied, staged, frames, walls, baseline, extra, counts = [], [], [], [], [], [], []
    for _ in range(DENSITY_RUNS):
        placements = held_stroke()
        quiet(window)
        counts.append(len(placements))
        assert len(placements) >= 5, len(placements)   # seeded per gesture: the count varies by run
        entries = len(doc.history.labels)
        spans.clear()
        started, wall = clock(), perf_counter()
        send_view(view, QEvent.MouseButtonRelease, path[-1], L, N)
        settle_ui(window, view, frame=False)   # the views' layout and repaint
        done = clock()
        view.render()                          # the 3D frame
        frames.append(clock() - done)
        walls.append((perf_counter() - wall) * 1000)
        staged.append(sum(span[3] for span in spans))
        applied.append(done - started)
        assert len(doc.history.labels) == entries + 1 and objects.density.stroke is None
        QApplication.processEvents()
        window.undo()
        quiet(window)
        # The same objects through the plain placement path.
        started = clock()
        assert plain(placements)
        settle_ui(window, view, frame=False)
        baseline.append(clock() - started)
        extra.append(applied[-1] - baseline[-1])
        QApplication.processEvents()
        window.undo()
        quiet(window)
    result = dict(extra_median=round(percentile(extra, .5), 1), extra=[round(v, 1) for v in extra],
                  place_objects=[round(v, 1) for v in baseline], objects=counts,
                  apply=[round(v, 1) for v in applied], staging=[round(v, 1) for v in staged],
                  frame=[round(v, 1) for v in frames], wall=[round(v, 1) for v in walls], runs=DENSITY_RUNS,
                  warmup="one untimed round of each; quiet before each window")
    RESULTS["density_commit_ms"] = result
    print(f"PHASE7 density_commit {result}", flush=True)
    assert percentile(extra, .5) <= COMMIT_BUDGET_MS, result


# Phase 7 M5 (plan verification criteria): the balance report and Check map on the real
# map, through the window: the Modern Gameplay and Check tabs shown.
BALANCE_BUDGET_S = 10.0          # command to delivery, the search on a worker
DELIVERY_BUDGET_MS = 4.0         # GUI-thread CPU per delivery, over the window's own repaint
CHECK_BUDGET_S = 2.0             # Check map without C6
BALANCE_RUNS = 5               # timed deliveries, after one untimed warm-up delivery
CHECK_RUNS = 3
WITHOUT_C6 = ("C1", "C2", "C3", "C4", "C5", "C7", "C8", "C9", "C10")


def synthetic_starts(controller):
    """The marker report with at least two starts: a map without two Team
    base markers gets eight, at its first pads and capture points (those
    objects then count as starts, not targets), so the search has work."""
    from dataclasses import replace
    from tededit import gameplay
    marker = controller.marker_report()
    if len({row.team for row in marker.rows if row.kind is gameplay.Kind.START}) >= 2:
        return marker, False
    chosen = [row for row in marker.rows if row.kind in (gameplay.Kind.PAD, gameplay.Kind.CAPTURE)][:8]
    assert len(chosen) >= 2, "the real map needs two pads or capture points for synthetic starts"
    starts = tuple(gameplay.Row(row.objectid, gameplay.Kind.START, f"Team_{i:02d}_Base_Position_Marker", i, i,
                                row.position) for i, row in enumerate(chosen))
    return replace(marker, rows=starts + tuple(row for row in marker.rows if row not in chosen)), True


@pytest.mark.native_timing
def test_balance_report_real_map(make_window, game_root, tmp_path, monkeypatch):
    """The balance report (ground-vehicle) on the real map from the Gameplay
    tab's Run: command to delivery within 10 s (the search runs on a worker),
    and the delivery (the controller, the panel's tables and the overlay
    push) with the window's layout and repaint it causes, timed as one span
    inside the delivery slot, within 4 ms of GUI-thread CPU over the same
    repaint alone, timed the same way in the same run (quiet before each
    window), at the median of five after one untimed run. The panel's
    tables are views over the report, so a delivery is one model reset per
    table. The GUI-thread CPU of the command (the preparation) and the wall
    time are reported."""
    from tededit.controllers.gameplay import GameplayController
    window, view = tools_window(make_window, RENDERER, game_root, tmp_path)
    controller = window.controllers.gameplay
    marker, synthetic = synthetic_starts(controller)
    monkeypatch.setattr(controller, "marker_report", lambda: marker)
    right = window.shell.right_panel
    right.tabs.setCurrentWidget(right.gameplay)
    controller.set("balance_paths", True)
    settled(window)
    clock = cpu_ms()
    delivered = []
    original = GameplayController._balance_delivered

    def timed(self, result):
        # One span: the delivery slot and the synchronous layout and repaint
        # it causes, before the event loop runs anything else (review 7).
        started, wall = clock(), perf_counter()
        value = original(self, result)
        settle_ui(window, view, frame=False)
        delivered.append((clock() - started, wall))
        return value
    monkeypatch.setattr(GameplayController, "_balance_delivered", timed)

    def one_run():
        delivered.clear()
        quiet(window)
        started, wall = clock(), perf_counter()
        right.gameplay.balance_buttons["gameplay.balance"].click()
        command = clock() - started
        assert wait_for(lambda: delivered, int(BALANCE_BUDGET_S * 3000)), controller.balance_message
        deliver, arrived = delivered[0]
        assert controller.balance_state == "done", controller.balance_message
        return command, deliver, arrived - wall

    one_run()                             # untimed: the first search and the panel's first table
    commands, deliveries, repaints, walls = [], [], [], []
    for _ in range(BALANCE_RUNS):
        quiet(window)
        started = clock()
        settle_ui(window, view, frame=False)   # the baseline: the same layout and repaint alone
        repaints.append(clock() - started)
        command, deliver, wall = one_run()
        commands.append(command)
        deliveries.append(deliver)
        walls.append(wall)
    report = controller.balance
    extra = [d - r for d, r in zip(deliveries, repaints)]
    result = dict(wall_s=[round(v, 2) for v in walls], command_ms=[round(v, 1) for v in commands],
                  delivery=series(deliveries), repaint=series(repaints), extra_median=round(percentile(extra, .5), 2),
                  starts=len(report.starts), targets=len(report.kinds), unreachable=len(report.unreachable),
                  synthetic_starts=synthetic, grid=list(window.document.passability.shape), runs=BALANCE_RUNS,
                  warmup="one untimed run; quiet before each window")
    RESULTS["balance_report"] = result
    print(f"PHASE7 balance_report {result}", flush=True)
    assert max(walls) <= BALANCE_BUDGET_S, result
    assert percentile(extra, .5) <= DELIVERY_BUDGET_MS, result


@pytest.mark.native_timing
def test_check_map_real_map(make_window, game_root, tmp_path):
    """Check map on the real map: the rules without C6 within 2 s on the GUI
    thread, cold (the process's first check) and warm (median of three);
    C6 and the whole F7 run (one rule per idle turn, from the command to
    the list) are reported, with the longest single rule, not gated."""
    from tededit import lint
    window, view = tools_window(make_window, RENDERER, game_root, tmp_path)
    controller = window.controllers.gameplay
    doc = window.document
    right = window.shell.right_panel
    right.tabs.setCurrentWidget(right.check)
    settled(window)
    quiet(window)

    def without_c6():
        started = perf_counter()
        findings = lint.check_map(doc, controller.provider, rules=WITHOUT_C6, types=controller.type_table(doc),
                                  marker=controller.marker_report(), mod_root=window.mod_folder())
        return perf_counter() - started, findings
    cold, findings = without_c6()
    warm = []
    for _ in range(CHECK_RUNS):
        quiet(window)
        warm.append(without_c6()[0])
    quiet(window)
    started = perf_counter()
    lint.check_map(doc, controller.provider, rules=("C6",), types=controller.type_table(doc),
                   marker=controller.marker_report())
    c6 = perf_counter() - started
    # The whole command, as F7 runs it, with each rule's GUI-thread time.
    steps = []
    original = lint.run_rule

    def timed(ctx, rule):
        begun = perf_counter()
        out = original(ctx, rule)
        steps.append((rule, round((perf_counter() - begun) * 1000, 1)))
        return out
    lint.run_rule = timed
    try:
        quiet(window)
        started = perf_counter()
        window.command_actions["map.check"].trigger()
        assert wait_for(lambda: controller.check_state == "done", 30000), controller.check_message
        whole = perf_counter() - started
    finally:
        lint.run_rule = original
    result = dict(cold_s=round(cold, 3), warm_s=[round(v, 3) for v in warm], c6_s=round(c6, 3),
                  command_s=round(whole, 3), steps_ms=steps, longest_step_ms=max(ms for _r, ms in steps),
                  findings=len(findings), summary=lint.summary(controller.findings),
                  objects=len(doc.objects), runs=CHECK_RUNS)
    RESULTS["check_map"] = result
    print(f"PHASE7 check_map {result}", flush=True)
    assert cold <= CHECK_BUDGET_S and percentile(warm, .5) <= CHECK_BUDGET_S, result
