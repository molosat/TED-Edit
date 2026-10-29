"""Phase 8 native budgets, the design notes, on the real map. M1 (plan Task
11): a masked or protected brush stamp within the unmasked stamp + 2 ms. M2
(plan verification criteria): the slope heat map computed within 1 s on a worker and
delivered, with the 3D frame that uploads it, within 4 ms over
the same repaint and frame; the "blocked by" readout
within 20% (+0.5 ms) of the plain readout. M3 (plan verification criteria): Replace type,
align, distribute and Drop to terrain on 200 objects within a plain move of
them + 50 ms; the footprints delivered, with the 3D frame that uploads them,
within 4 ms over the same repaint and frame. M4 (plan verification criteria): a 2000-unit
road's Apply within a plain move of the objects it reseats + 300 ms.
M6 (plan verification criteria): the Openness layer computed within 3 s on a worker and
delivered with its 3D frame within 4 ms, the Symmetry differences layer
delivered within 4 ms, ``py -m tededit lint`` within 5 s, the CLI preview
written by GL, the bounds handles' hover within 20% (+0.5 ms) of the plain
hover, the budget segment within 20% or 50 ms of an edit without it, and
budget.REFERENCE equal to the shipped maps' scan.

Run only native suites, without QT_QPA_PLATFORM, one native file per process
on a quiet machine, with TEDEDIT_REAL_MAP set to the approximately
5 MB land map. Times are GUI-thread CPU (QueryThreadCycleTime). Results
contain numbers only; the lead records them in the milestone's execution record.
"""
import json
from time import perf_counter

import numpy as np

import pytest

from tededit.sidecar import ProtectRegion, Sidecar
from tededit.tools.hotswap_spike import percentile
from test_native_ui_modern import app, game_root, make_window, wait_for  # noqa: F401
from test_native_tools import settled, tools_window
from test_native_phase7 import RENDERER, cpu_ms, quiet, raise_window, series, settle_ui

pytestmark = pytest.mark.native_windows
RESULTS = {}
RADIUS = 100.0
MOVES = 20
SLACK_MS = 2.0
SLOPE_BUDGET_S = 1.0             # the computation on the worker, wall time, at the worst run
SLOPE_DELIVERY_MS = 4.0          # the delivery over the repaint alone, GUI CPU at the median
SLOPE_RUNS = 5
READOUTS = 100
READOUT_RATIO = 1.2
READOUT_SLACK_MS = 0.5


@pytest.fixture(scope="module", autouse=True)
def report_phase8():
    yield
    print("\nPHASE8_NATIVE_RESULTS " + json.dumps(RESULTS, indent=2))


def raise_stroke(window, view, hub, gx, gy, step):
    """A Raise stroke of MOVES moves from (gx, gy) along x, each move timed
    as the routed stamp plus the layouts and the window's repaint (GUI CPU),
    the 3D frames timed apart; the vertices written; undone after."""
    doc = window.document
    clock = cpu_ms()
    stamps, frames = [], []
    before = doc.heights.copy()
    hub.strokes.begin(gx, gy)
    settle_ui(window, view)
    for n in range(1, MOVES + 1):
        started = clock()
        hub.strokes.move(gx + n * step, gy)
        settle_ui(window, view, frame=False)
        done = clock()
        view.render()
        stamps.append(done - started)
        frames.append(clock() - done)
    hub.end_stroke()
    settled(window)
    written = int((doc.heights != before).sum())
    while doc.can_undo:
        window.undo()
    settled(window)
    return stamps, frames, written


@pytest.mark.native_timing
@pytest.mark.parametrize("case", ["mask", "mask_wide", "protect"])
def test_masked_and_protected_stamp_budget(make_window, game_root, tmp_path, case):
    """A Raise stroke of 20 moves at the quarter point, timed plain and then
    with the height mask (a height floor, slope at most 30 degrees, Clear
    only), with a wide height mask that admits about 90% of the stroke's
    vertices (a masked stamp that really writes), or with a protect region
    over the stroke's second half; each move
    timed as the routed stamp plus the layouts and the window's repaint,
    the 3D frames timed apart and reported. The masked median within the
    plain median + 2 ms."""
    window, view, hub = raise_window(make_window, game_root, tmp_path)
    doc = window.document
    rows, cols = doc.heights.shape
    gx, gy = (cols - 1) / 4.0, (rows - 1) / 4.0
    step = RADIUS / 4.0 / 20.0       # the stamp spacing, in vertices

    def timed_stroke():
        return raise_stroke(window, view, hub, gx, gy, step)

    plain, plain_frames, plain_written = timed_stroke()
    if case == "mask":
        world = doc.heights * doc.height_scale
        assert hub.height.set("mask_height_min", float(world.min()) + 1.0)
        assert hub.height.set("mask_slope_max", 30.0)
        assert hub.height.set("mask_codes", frozenset({1}))
    elif case == "mask_wide":
        # The stroke's footprint, padded by the radius; a floor at its 10th
        # height percentile admits about 90% of the vertices it writes.
        pad = RADIUS / 20.0
        r0, r1 = int(gy - pad), int(gy + pad) + 1
        c0, c1 = int(gx - pad), int(gx + MOVES * step + pad) + 1
        area = doc.heights[max(r0, 0):r1, max(c0, 0):c1] * doc.height_scale
        assert hub.height.set("mask_height_min", float(np.percentile(area, 10)))
    else:
        x0 = (gx + MOVES * step / 2) * 20.0
        x1 = (gx + MOVES * step) * 20.0 + RADIUS
        y0, y1 = gy * 20.0 - 2 * RADIUS, gy * 20.0 + 2 * RADIUS
        assert doc.set_sidecar(Sidecar((ProtectRegion("bench", ((x0, y0), (x1, y0), (x1, y1), (x0, y1))),)),
                               label="Protect region")
    settled(window)
    masked, masked_frames, masked_written = timed_stroke()
    budget = percentile(plain, .5) + SLACK_MS
    result = dict(case=case, masked=series(masked), plain=series(plain), budget_ms=round(budget, 2),
                  masked_frame=series(masked_frames), plain_frame=series(plain_frames), moves=MOVES,
                  written=masked_written, plain_written=plain_written,
                  written_share=round(masked_written / max(plain_written, 1), 3))
    RESULTS[f"masked_stamp_ms[{case}]"] = result
    print(f"PHASE8 masked_stamp {result}", flush=True)
    if case == "mask_wide":
        assert result["written_share"] >= 0.8, result   # the masked stamp really writes
    assert percentile(masked, .5) <= budget, result


@pytest.mark.native_timing
def test_slope_overlay_budget(make_window, game_root, tmp_path, monkeypatch):
    """The slope heat map on the real map: the computation (slope_map.compute
    on the worker) within 1 s of wall time at the worst of five runs, and
    the delivery (the controller, the 2D image and the 3D overlay push) with
    the window's layout and repaint it causes, timed as one span inside the
    delivery slot, within 4 ms of GUI-thread CPU over the same repaint
    alone, timed the same way in the same run (quiet before each window), at
    the median of five after one untimed run. The 3D view uploads the
    overlay's mesh on its next frame, so the gated span is the delivery plus
    that frame, and the baseline the same repaint plus a frame of the
    unchanged view (review: a delivery alone left the upload out and could
    not fail). The request's GUI-thread CPU (the plane copies), the delivery
    and the frame are also reported apart."""
    from tededit import slope_map
    from tededit.controllers.overlays import OverlayController
    window, view = tools_window(make_window, RENDERER, game_root, tmp_path)
    overlays = window.controllers.overlays
    clock = cpu_ms()
    delivered, computed = [], []
    original_delivered = OverlayController._slope_delivered
    original_compute = slope_map.compute

    def timed_compute(*args, **kwargs):
        started = perf_counter()
        value = original_compute(*args, **kwargs)
        computed.append(perf_counter() - started)
        return value
    monkeypatch.setattr(slope_map, "compute", timed_compute)

    def timed(self, result, request):
        started = clock()
        value = original_delivered(self, result, request)
        settle_ui(window, view, frame=False)
        delivered.append((clock() - started, value))
        return value
    monkeypatch.setattr(OverlayController, "_slope_delivered", timed)

    def one_run(first=False):
        delivered.clear()
        quiet(window)
        # No automatic frame from the request to the timed one: the delivery
        # requests a frame, and a timer frame inside the wait would upload the
        # mesh before the timed frame (review). The view's own suspend flag
        # stops its timer and makes render() a no-op until it is cleared.
        view._suspended = True
        view._timer.stop()
        try:
            started = clock()
            if first:
                assert window.controllers.view.set("slope_visible", True)
            else:
                assert overlays.request_slope()
            request = clock() - started
            assert wait_for(lambda: delivered, int(SLOPE_BUDGET_S * 10000))
        finally:
            view._suspended = False
        deliver, kept = delivered[0]
        slope = overlays.slope()
        assert kept and slope is not None
        assert view._overlays._slope_for is not slope           # not uploaded yet
        started = clock()
        view.render()
        frame = clock() - started
        scene = view._overlays                         # adopted by the timed frame
        assert scene._slope_for is slope and scene._slope is not None, scene._slope_failures
        return request, deliver, frame

    one_run(first=True)                   # untimed: the first computation, image and overlay upload
    requests, deliveries, repaints, frames, baseline_frames = [], [], [], [], []
    computed.clear()
    for _ in range(SLOPE_RUNS):
        quiet(window)
        started = clock()
        settle_ui(window, view, frame=False)   # the baseline: the same layout and repaint,
        repainted = clock()
        view.render()                          # and a frame of the unchanged view
        repaints.append(repainted - started)
        baseline_frames.append(clock() - repainted)
        request, deliver, frame = one_run()
        requests.append(request)
        deliveries.append(deliver)
        frames.append(frame)
    extra = [d + f - r - b for d, f, r, b in zip(deliveries, frames, repaints, baseline_frames)]
    rows, cols = window.document.heights.shape
    result = dict(compute_s=[round(v, 3) for v in computed], request=series(requests), delivery=series(deliveries),
                  repaint=series(repaints), frame=series(frames), baseline_frame=series(baseline_frames),
                  extra_median=round(percentile(extra, .5), 2),
                  grid=[cols, rows], budget_s=SLOPE_BUDGET_S, delivery_budget_ms=SLOPE_DELIVERY_MS)
    RESULTS["slope_overlay"] = result
    print(f"PHASE8 slope_overlay {result}", flush=True)
    assert len(computed) == SLOPE_RUNS, result
    assert max(computed) <= SLOPE_BUDGET_S, result
    assert percentile(extra, .5) <= SLOPE_DELIVERY_MS, result


def dense_vertices(document, count):
    """``count`` vertices in a square around the object with the most other
    objects within 200 world units: the readout's worst neighbourhood."""
    positions = np.array([obj.position[:2] for obj in document.objects], np.float64)
    assert len(positions), "the real map has no objects"
    best, best_count = 0, -1
    for i in range(0, len(positions), max(1, len(positions) // 500)):
        near = int((np.hypot(*(positions - positions[i]).T) <= 200.0).sum())
        if near > best_count:
            best, best_count = i, near
    cx, cy = positions[best] / 20.0
    side = int(np.ceil(np.sqrt(count)))
    rows, cols = document.heights.shape
    cells = [(min(max(int(cx) + dx - side // 2, 0), cols - 1), min(max(int(cy) + dy - side // 2, 0), rows - 1))
             for dy in range(side) for dx in range(side)]
    return cells[:count], best_count


@pytest.mark.native_timing
def test_blocked_readout_hover_cost(make_window, game_root, tmp_path, monkeypatch):
    """The cursor readout with its "blocked by" suffix over the real map's
    densest object area, after the footprints and occupancies have resolved
    and the index has been built at rest,
    against the same readouts with the suffix stubbed out: both warmed up and
    timed in the same scope (100 update_readout calls each, GUI-thread CPU
    per call), the blocked median within the plain median x 1.2 + 0.5 ms."""
    window, view = tools_window(make_window, RENDERER, game_root, tmp_path)
    assert wait_for(window.ensure_occupancy, 120000)
    settled(window)
    doc = window.document
    cells, neighbours = dense_vertices(doc, READOUTS)
    # The index is built once the cursor rests, never on a move: one hover,
    # then the idle build.
    window.update_readout(*map(float, cells[0]))
    assert wait_for(lambda: not window._blocker_timer.isActive(), 5000)
    from tededit import blockers
    assert blockers.current(doc, window._blocker_generation()) is not None
    clock = cpu_ms()
    real = window._readout_blockers

    def timed_readouts():
        times = []
        for ix, iy in cells:
            started = clock()
            window.update_readout(float(ix), float(iy))
            times.append(clock() - started)
        return times

    blocked_cells = sum(1 for ix, iy in cells if real(ix, iy))
    timed_readouts()                       # warm-up: the index, the memos and the names
    quiet(window)
    blocked = timed_readouts()
    monkeypatch.setattr(window, "_readout_blockers", lambda ix, iy: "")
    timed_readouts()                       # warm-up, the same scope
    quiet(window)
    plain = timed_readouts()
    budget = percentile(plain, .5) * READOUT_RATIO + READOUT_SLACK_MS
    result = dict(blocked=series(blocked), plain=series(plain), budget_ms=round(budget, 2), readouts=READOUTS,
                  blocked_cells=blocked_cells, neighbours=neighbours, objects=len(doc.objects))
    RESULTS["blocked_readout"] = result
    print(f"PHASE8 blocked_readout {result}", flush=True)
    assert blocked_cells, result           # the area really names blockers
    assert percentile(blocked, .5) <= budget, result


# Phase 8 M3 (plan verification criteria): the bulk object commands within a plain move of
# the same objects + 50 ms, and the footprints delivered within 4 ms.
BULK_OBJECTS = 200
BULK_SLACK_MS = 50.0
REPLACE_SLACK_MS = 250.0          # three stagings
BULK_RUNS = 5
FOOTPRINT_DELIVERY_MS = 4.0
FOOTPRINT_RUNS = 5
FOOTPRINT_SELECTIONS = 20
FOOTPRINT_SELECTED = 50
# The object-edit path's parts inside a bulk command (outermost GUI-thread calls).
BULK_SPANS = {"tededit.kernel": ("stage_object_operations", "incremental_object_roster"),
              "tededit.document.MapDocument": ("_check_after",)}
SPAN_NAMES = ("kernel.stage_object_operations", "kernel.incremental_object_roster", "MapDocument._check_after")


def bulk_targets(document, count, exclude_crc=None):
    """The ``count`` objects without a team entry nearest the map centre (and
    not of ``exclude_crc``)."""
    rows, cols = document.heights.shape
    cx, cy = (cols - 1) * 10.0, (rows - 1) * 10.0
    found = [o for o in document.objects if not o.has_team_entry and o.type_crc != exclude_crc]
    found.sort(key=lambda o: (o.position[0] - cx) ** 2 + (o.position[1] - cy) ** 2)
    assert len(found) >= count, len(found)
    return tuple(o.objectid for o in found[:count])


def frequent_choice(objects, document):
    """The map's most frequent type among objects without a team entry, as a
    "map" choice the provider accepts."""
    from collections import Counter
    from tededit.controllers.spline_tool import type_crc
    counts = Counter(o.type_crc for o in document.objects if not o.has_team_entry)
    choices = {type_crc(c): c for c in objects.provider.choices() if c.source == "map" and objects.provider.enabled(c)}
    for crc, _ in counts.most_common():
        if crc in choices:
            return choices[crc], crc
    pytest.fail("no map type to replace with")


@pytest.mark.native_timing
@pytest.mark.parametrize("case", ["replace", "align", "distribute", "drop"])
def test_bulk_object_command_budget(make_window, game_root, tmp_path, case, monkeypatch):
    """A bulk object command on the 200 objects without a team entry nearest
    the real map's centre, with the layouts and the window's repaint (GUI
    CPU): its median over a plain move of the same selection by 20 units,
    timed the same way in the same run, within 50 ms, Replace type within
    250 ms. Both
    sides get one untimed round first and a quiet window before each timed
    one; each is undone. Drop is timed after an untimed Raise by 30 (undone
    after). For replace, a plain duplicate plus delete of the same ids is
    reported (not gated): the kernel's share of a replace. The 3D frame is
    reported apart. The kernel's staging, the roster read and the
    read-back check inside the command are reported apart (GUI CPU), so the
    rest is the per-object Python and the views."""
    from test_native_objects import outermost_spans
    window, view = tools_window(make_window, RENDERER, game_root, tmp_path)
    hub = window.controllers
    objects = hub.objects
    doc = window.document
    assert hub.session_controller.set("tool", "Select") and hub.tool() == "Select"
    choice, to_crc = frequent_choice(objects, doc) if case == "replace" else (None, None)
    ids = bulk_targets(doc, BULK_OBJECTS, exclude_crc=to_crc)
    clock = cpu_ms()

    def select():
        objects.select(ids)
        settled(window)
        assert tuple(sorted(objects.selected_ids())) == tuple(sorted(ids))

    def undo_all(entries):
        while len(doc.history.labels) > entries:
            window.undo()
        quiet(window)

    def command():
        if case == "replace":
            return objects.replace_type(from_crc=None, to=choice, scope="Selection")
        return {"align": objects.align, "distribute": objects.distribute, "drop": objects.drop_to_terrain}[case]()

    def timed(run, prepare=None):
        select()
        entries = len(doc.history.labels)
        if prepare is not None:
            assert prepare()
            settled(window)
        quiet(window)
        spans.clear()
        started = clock()
        assert run()
        settle_ui(window, view, frame=False)
        done = clock()
        parts.append({name: round(sum(span[3] for span in spans if span[0] == name), 1) for name in SPAN_NAMES})
        view.render()
        frame = clock() - done
        undo_all(entries)
        return done - started, frame

    def raised():
        assert objects.set("raise_offset", 30.0)
        return objects.raise_by()

    spans, parts = outermost_spans(monkeypatch, BULK_SPANS), []
    prepare = raised if case == "drop" else None
    move = lambda: objects.move_selection_by(20.0, 0.0)   # noqa: E731
    timed(command, prepare)                     # warm-up rounds, untimed
    timed(move)
    commands, moves, frames, move_frames, kernel = [], [], [], [], []
    command_parts, move_parts = [], []
    for _ in range(BULK_RUNS):
        parts.clear()
        spent, frame = timed(command, prepare)
        commands.append(spent)
        frames.append(frame)
        command_parts.append(parts[-1])
        parts.clear()
        spent, frame = timed(move)
        move_parts.append(parts[-1])
        moves.append(spent)
        move_frames.append(frame)
    if case == "replace":
        # The kernel's share: a plain duplicate plus delete of the same ids.
        for _ in range(BULK_RUNS):
            select()
            entries = len(doc.history.labels)
            quiet(window)
            started = clock()
            doc.duplicate_objects(objects.provider, ids)
            doc.delete_objects(ids)
            settle_ui(window, view, frame=False)
            kernel.append(clock() - started)
            undo_all(entries)
    budget = percentile(moves, .5) + (REPLACE_SLACK_MS if case == "replace" else BULK_SLACK_MS)
    result = dict(case=case, command=series(commands), move=series(moves), budget_ms=round(budget, 2),
                  frame=series(frames), move_frame=series(move_frames), objects=len(ids),
                  extra_median=round(percentile(commands, .5) - percentile(moves, .5), 1))
    for side, found in (("command_spans", command_parts), ("move_spans", move_parts)):
        result[side] = {name: round(percentile([p[name] for p in found], .5), 1) for name in SPAN_NAMES}
    if kernel:
        result["duplicate_delete"] = series(kernel)
    RESULTS[f"bulk_ms[{case}]"] = result
    print(f"PHASE8 bulk {result}", flush=True)
    assert percentile(commands, .5) <= budget, result


@pytest.mark.native_timing
def test_footprint_overlay_budget(make_window, game_root, tmp_path, monkeypatch):
    """The Footprints layer on the real map, once every type's footprint has
    resolved: the delivery (the controller, the 2D image, the 3D overlay
    push and the highlight) with the layout and repaint it causes, plus the
    3D frame that uploads its mesh, within 4 ms of GUI-thread CPU over the
    same repaint and a frame of the unchanged view, at the median of five
    after one untimed run (the slope gate's shape). The computation's wall
    time on the worker is reported. Then 20 selection changes of 50 objects
    each (the highlight only, no recompute) are timed and reported."""
    from tededit import footprints
    from tededit.controllers.overlays import OverlayController
    window, view = tools_window(make_window, RENDERER, game_root, tmp_path)
    assert wait_for(window.ensure_occupancy, 120000)
    settled(window)
    overlays = window.controllers.overlays
    clock = cpu_ms()
    delivered, computed = [], []
    original_delivered = OverlayController._footprints_delivered
    original_compute = footprints.compute

    def timed_compute(*args, **kwargs):
        started = perf_counter()
        value = original_compute(*args, **kwargs)
        computed.append(perf_counter() - started)
        return value
    monkeypatch.setattr(footprints, "compute", timed_compute)

    def timed(self, result, request):
        started = clock()
        value = original_delivered(self, result, request)
        settle_ui(window, view, frame=False)
        delivered.append((clock() - started, value))
        return value
    monkeypatch.setattr(OverlayController, "_footprints_delivered", timed)

    def one_run(first=False):
        delivered.clear()
        quiet(window)
        view._suspended = True
        view._timer.stop()
        try:
            started = clock()
            if first:
                assert window.controllers.view.set("footprints_visible", True)
            else:
                assert overlays.request_footprints()
            request = clock() - started
            assert wait_for(lambda: delivered, 10000)
        finally:
            view._suspended = False
        deliver, kept = delivered[0]
        shown = overlays.footprints()
        assert kept and shown is not None and shown.unresolved == 0, shown and shown.summary
        assert view._overlays._footprints_for is not shown          # not uploaded yet
        started = clock()
        view.render()
        frame = clock() - started
        scene = view._overlays
        assert scene._footprints_for is shown and scene._footprints is not None, scene._footprint_failures
        return request, deliver, frame

    one_run(first=True)
    requests, deliveries, repaints, frames, baseline_frames = [], [], [], [], []
    computed.clear()
    for _ in range(FOOTPRINT_RUNS):
        quiet(window)
        started = clock()
        settle_ui(window, view, frame=False)
        repainted = clock()
        view.render()
        repaints.append(repainted - started)
        baseline_frames.append(clock() - repainted)
        request, deliver, frame = one_run()
        requests.append(request)
        deliveries.append(deliver)
        frames.append(frame)
    extra = [d + f - r - b for d, f, r, b in zip(deliveries, frames, repaints, baseline_frames)]
    shown = overlays.footprints()
    # The highlight: selection changes rebuild only the selected cells.
    doc = window.document
    # The real map has few obstacle types: the objects with cells come first
    # in each selection, filled up with others to FOOTPRINT_SELECTED.
    with_cells = [oid for oid in (o.objectid for o in doc.objects) if oid in shown.cells]
    others = [o.objectid for o in doc.objects if o.objectid not in shown.cells]
    assert with_cells, "the real map has no footprints"
    jobs = []
    monkeypatch.setattr(overlays, "request_footprints", lambda: jobs.append(True) or True)
    quiet(window)
    selections = []
    for k in range(FOOTPRINT_SELECTIONS):
        start = (k * FOOTPRINT_SELECTED) % max(1, len(others) - FOOTPRINT_SELECTED)
        ids = (with_cells + others[start:start + FOOTPRINT_SELECTED])[:FOOTPRINT_SELECTED]
        started = clock()
        window.controllers.objects.select(ids)
        settle_ui(window, view, frame=False)
        selections.append(clock() - started)
    assert not jobs and overlays.footprint_selection()
    rows, cols = doc.heights.shape
    result = dict(compute_s=[round(v, 3) for v in computed], request=series(requests), delivery=series(deliveries),
                  repaint=series(repaints), frame=series(frames), baseline_frame=series(baseline_frames),
                  extra_median=round(percentile(extra, .5), 2), objects=shown.objects, types=shown.types,
                  quads=len(shown.indices) // 6, selection=series(selections), grid=[cols, rows],
                  objects_with_cells=len(with_cells),
                  delivery_budget_ms=FOOTPRINT_DELIVERY_MS)
    RESULTS["footprint_overlay"] = result
    print(f"PHASE8 footprint_overlay {result}", flush=True)
    assert len(computed) == FOOTPRINT_RUNS, result
    assert percentile(extra, .5) <= FOOTPRINT_DELIVERY_MS, result


# Phase 8 M4 (plan verification criteria): a 2000-unit road's Apply within a plain move + 300 ms.
PATH_LENGTH = 2000.0
PATH_SLACK_MS = 300.0
PATH_RUNS = 5


def road_row(doc, recipe):
    """(x0, x1, y): a horizontal PATH_LENGTH path across the map's middle
    x-range, at the y whose +-(width/2 + bank) band holds the most objects."""
    rows, cols = doc.heights.shape
    width, height = (cols - 1) * 20.0, (rows - 1) * 20.0
    assert width > PATH_LENGTH + 40, (rows, cols)
    x0 = max(20.0, (width - PATH_LENGTH) / 2)
    x1 = x0 + PATH_LENGTH
    reach = recipe.width / 2 + recipe.bank
    xy = np.array([o.position[:2] for o in doc.objects], dtype=float).reshape(-1, 2)
    along = (xy[:, 0] >= x0) & (xy[:, 0] <= x1)
    candidates = np.arange(reach + 20.0, height - reach - 20.0, 20.0)
    counts = [int(np.count_nonzero(along & (np.abs(xy[:, 1] - y) <= reach))) for y in candidates]
    return x0, x1, float(candidates[int(np.argmax(counts))])


@pytest.mark.native_timing
@pytest.mark.parametrize("case", ["road", "river"])
def test_path_apply_budget(make_window, game_root, tmp_path, case):
    """Apply of a 2000-unit path (three points) on the real map, at the row
    whose band holds the most objects, with the layouts and the window's
    repaint: its GUI-thread CPU against a plain move of the objects its
    apply reseats (keep z, one unit along x), timed the same way in the same
    run. Both are warmed once first (untimed, undone), then PATH_RUNS
    alternating pairs, each after the edits go quiet and each undone. The
    road's median within the move's median + 300 ms; the
    river (a track and the river rule on top) is recorded only."""
    from PySide6.QtWidgets import QApplication
    from tededit.paths import PRESETS
    from tededit.terrain import sample_height
    window, view = tools_window(make_window, RENDERER, game_root, tmp_path)
    hub = window.controllers
    doc = window.document
    assert hub.session_controller.set("tool", "Path") and hub.tool() == "Path"
    view.setFocus()
    settled(window)
    paths = hub.paths
    preset = "Road" if case == "road" else "River"
    assert paths.set("preset", preset)
    slot = next(i for i, name in enumerate(doc.layer_names) if name)
    assert paths.set("texture_slot", slot)
    x0, x1, y = road_row(doc, PRESETS[preset])
    # The river slants: the kernel's river rule marks nothing under an exactly
    # horizontal track.
    rise = 0.0 if case == "road" else 40.0
    points = ((x0, y), ((x0 + x1) / 2, y + rise / 2), (x1, y + rise))
    if case == "river":
        ground = float(sample_height(doc.heights, x0, y)) * doc.height_scale
        assert paths.set("end_height", ground - 20.0)
    paths.prepare()                        # the idle preparation choosing the tool schedules
    clock = cpu_ms()

    def timed_apply():
        for point in points:
            assert paths.add_point(*point)
        quiet(window)
        before = {o.objectid: o.position for o in doc.objects}
        entries = len(doc.history.labels)
        started = clock()
        assert paths.apply()
        settle_ui(window, view, frame=False)
        done = clock()
        view.render()
        frame = clock() - done
        assert len(doc.history.labels) == entries + 1
        record = doc.sidecar.paths[-1].record
        vertices = len(record.index) // 4
        reseated = [o.objectid for o in doc.objects if o.objectid in before and o.position != before[o.objectid]]
        QApplication.processEvents()
        window.undo()
        settled(window)
        return done - started, frame, before, reseated, vertices

    def timed_move(before, reseated):
        quiet(window)
        moves = {oid: (before[oid][0] + 1.0, before[oid][1]) for oid in reseated}
        started = clock()
        assert doc.move_objects(moves, keep_z=True)
        settle_ui(window, view, frame=False)
        elapsed = clock() - started
        QApplication.processEvents()
        window.undo()
        settled(window)
        return elapsed

    _, _, before, reseated, vertices = timed_apply()          # warm-up, both sides
    assert reseated, "the path must reseat objects for the comparison to mean anything"
    timed_move(before, reseated)
    applies, moves, frames = [], [], []
    for _ in range(PATH_RUNS):
        elapsed, frame, before, reseated, vertices = timed_apply()
        applies.append(elapsed)
        frames.append(frame)
        moves.append(timed_move(before, reseated))
    QApplication.processEvents()
    after = clock()
    view.render()
    next_frame = clock() - after
    budget = percentile(moves, .5) + PATH_SLACK_MS
    result = dict(case=case, apply=series(applies), move=series(moves), frame=series(frames),
                  budget_ms=round(budget, 1), extra_median=round(percentile(applies, .5) - percentile(moves, .5), 1),
                  vertices=vertices, reseated=len(reseated), next_frame=round(next_frame, 1), runs=PATH_RUNS)
    RESULTS[f"path_apply[{case}]"] = result
    print(f"PHASE8 path_apply {result}", flush=True)
    if case == "road":
        assert percentile(applies, .5) <= budget, result


# Phase 8 M5 (plan verification criteria): the armed prefab's ghost follows a routed move
# within 4 ms, its first move within a frame; the layer
# filter costs the hover and the 3D frame no more than 20 % (+ slack).
PREFAB_OBJECTS = 50
PREFAB_MOVE_MS = 4.0
PREFAB_FIRST_MOVE_MS = 16.0
PREFAB_MOVES = 60
LAYER_HOVERS = 100
LAYER_FRAMES = 30
LAYER_RATIO = 1.2
LAYER_HOVER_SLACK_MS = 0.5
LAYER_FRAME_SLACK_MS = 50.0


def _send_move(widget, point):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication
    QApplication.sendEvent(widget, QMouseEvent(QEvent.Type.MouseMove, point, point, Qt.NoButton, Qt.NoButton,
                                               Qt.NoModifier))


def _map_centre(doc):
    rows, cols = doc.heights.shape
    return (cols - 1) * 10.0, (rows - 1) * 10.0


def _legacy_2d(window):
    from PySide6.QtWidgets import QApplication
    from test_native_objects import switch
    if window.shell.name != "legacy":
        assert switch(window, "legacy") == (True, "")
    window.tabs.setCurrentIndex(0)
    QApplication.processEvents()
    return window.view


@pytest.mark.native_timing
@pytest.mark.parametrize("case", ["2d", "3d"])
def test_prefab_ghost_move_budget(make_window, game_root, tmp_path, case):
    """Fifty objects nearest the map centre saved as a prefab and armed
    (after the idle warm-up); 60 routed moves across the centre in the 2D
    map or the 3D view: the first timed alone, 10 untimed, then each move
    plus the layouts in GUI-thread CPU after the window went quiet, the
    repaint or frame timed apart. Median within 4 ms, the first within
    16 ms; live mirror X (100 ghosts) reported, not gated."""
    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtWidgets import QApplication
    from tededit import prefabs
    from test_native_tools import ground_pixel
    window, view = tools_window(make_window, RENDERER, game_root, tmp_path)
    settled(window)
    hub, doc = window.controllers, window.document
    library = prefabs.library_dir()
    assert tmp_path.parent in library.parents or tmp_path in library.parents, library
    cx, cy = _map_centre(doc)
    near = sorted((o for o in doc.objects if not o.has_team_entry),
                  key=lambda o: (o.position[0] - cx) ** 2 + (o.position[1] - cy) ** 2)[:PREFAB_OBJECTS]
    assert len(near) == PREFAB_OBJECTS
    hub.objects.select(tuple(o.objectid for o in near))
    assert hub.prefabs.save_selection("native")
    hub.objects.select(())
    two_d = _legacy_2d(window) if case == "2d" else None    # a shell switch disarms: switch first
    hub.prefabs.set("prefab", "native")
    assert hub.registry.run("prefabs.place") and hub.prefabs.armed()
    assert wait_for(lambda: window._warmed_prefab == hub.prefabs.armed_crcs(), 10000)
    settled(window)
    if case == "2d":
        target, overlays_of = two_d.viewport(), two_d

        def pixel(x, y):
            return QPointF(two_d.mapFromScene(QPointF(x / 20, -y / 20)))

        def paint():
            target.repaint()
    else:
        hub.camera.centre_on(cx, cy)
        settle_ui(window, view)
        target, overlays_of = view, view

        def pixel(x, y):
            return ground_pixel(view, x, y)

        def paint():
            view.render()
    span = 300.0
    points = [pixel(cx - span + 2 * span * n / PREFAB_MOVES, cy) for n in range(PREFAB_MOVES + 1)]
    clock = cpu_ms()

    def run(label):
        quiet(window)
        started = clock()
        _send_move(target, points[0])
        QApplication.sendPostedEvents(None, QEvent.LayoutRequest)
        first = clock() - started
        paint()
        for point in points[1:11]:
            _send_move(target, point)
        moves, paints = [], []
        for point in points[11:]:
            quiet(window)
            started = clock()
            _send_move(target, point)
            QApplication.sendPostedEvents(None, QEvent.LayoutRequest)
            done = clock()
            paint()
            moves.append(done - started)
            paints.append(clock() - done)
        ghosts = len(overlays_of._object_overlays.prefab_ghosts)
        return dict(label=label, first=round(first, 2), move=series(moves), paint=series(paints), ghosts=ghosts)

    plain = run("plain")
    assert plain["ghosts"] == PREFAB_OBJECTS, plain
    hub.session_controller.set("mirror", "X")
    mirrored = run("mirror X")
    hub.session_controller.set("mirror", "Off")
    result = dict(case=case, plain=plain, mirror=mirrored, budget_ms=PREFAB_MOVE_MS,
                  first_budget_ms=PREFAB_FIRST_MOVE_MS, objects=PREFAB_OBJECTS, moves=PREFAB_MOVES - 10)
    RESULTS[f"prefab_ghost[{case}]"] = result
    print(f"PHASE8 prefab_ghost {result}", flush=True)
    assert doc.history.labels == ()
    assert plain["move"]["median"] <= PREFAB_MOVE_MS, result
    assert plain["first"] <= PREFAB_FIRST_MOVE_MS, result


@pytest.mark.native_timing
def test_layer_filter_hover_and_frame_cost(make_window, game_root, tmp_path):
    """Select-mode routed hovers (each with the cursor readout) over the
    densest object area, and 3D frames, with no layers against a user layer
    holding every fourth object locked, a hidden layer of one object and,
    with the game XML, Props locked: both sides warmed and timed in the same
    scope and order after the window went quiet. The hover median within
    the plain median x 1.2 + 0.5 ms; the frames fail only past both x 1.2
    and + 50 ms. A quarter of the objects hidden is reported, not gated."""
    from dataclasses import replace
    from PySide6.QtWidgets import QApplication
    from tededit.object_layers import AutoLayer, UserLayer
    from test_native_tools import ground_pixel
    window, view = tools_window(make_window, RENDERER, game_root, tmp_path)
    settled(window)
    hub, doc = window.controllers, window.document
    hub.objects.set("mode", "Select")
    cells, neighbours = dense_vertices(doc, LAYER_HOVERS)
    gx, gy = cells[len(cells) // 2]
    hub.camera.centre_on(gx * 20.0, gy * 20.0)
    settle_ui(window, view)
    pixels = []
    for ix, iy in cells:
        try:
            pixels.append((ix, iy, ground_pixel(view, ix * 20.0, iy * 20.0)))
        except AssertionError:
            continue
    assert len(pixels) >= LAYER_HOVERS // 2, len(pixels)
    clock = cpu_ms()
    ids = [o.objectid for o in doc.objects]

    def use(sidecar):
        assert doc.set_sidecar(sidecar, label="Layers")
        settled(window)
        QApplication.processEvents()

    def hovers():
        times = []
        for ix, iy, point in pixels:
            started = clock()
            _send_move(view, point)
            window.update_readout(float(ix), float(iy))
            times.append(clock() - started)
        return times

    def frames():
        times = []
        for _ in range(LAYER_FRAMES):
            started = clock()
            settle_ui(window, view, frame=True)
            times.append(clock() - started)
        return times

    def measure():
        hovers(); frames()                 # warm-up, the same scope and order
        quiet(window)
        hover = hovers()
        quiet(window)
        return hover, frames()

    base = doc.sidecar
    plain_hover, plain_frame = measure()
    autos = (AutoLayer("Props", locked=True),) if doc.automatic_layers else ()
    use(replace(base, layers=(UserLayer("Every fourth", tuple(ids[::4]), locked=True),
                              UserLayer("One hidden", (ids[1],), hidden=True)), auto_layers=autos))
    locked = len(hub.objects.locked_ids())
    filtered_hover, filtered_frame = measure()
    use(replace(base, layers=(UserLayer("Quarter hidden", tuple(ids[2::4]), hidden=True),), auto_layers=()))
    hidden_hover, hidden_frame = measure()
    hover_budget = percentile(plain_hover, .5) * LAYER_RATIO + LAYER_HOVER_SLACK_MS
    plain_f, filtered_f = percentile(plain_frame, .5), percentile(filtered_frame, .5)
    result = dict(plain_hover=series(plain_hover), filtered_hover=series(filtered_hover),
                  hidden_hover=series(hidden_hover), plain_frame=series(plain_frame),
                  filtered_frame=series(filtered_frame), hidden_frame=series(hidden_frame),
                  hover_budget_ms=round(hover_budget, 2), hovers=len(pixels), frames=LAYER_FRAMES,
                  neighbours=neighbours, objects=len(ids), props_locked=bool(autos), locked=locked)
    RESULTS["layer_filter"] = result
    print(f"PHASE8 layer_filter {result}", flush=True)
    assert locked >= len(ids) // 4, result       # the filtered side really locks
    assert percentile(filtered_hover, .5) <= hover_budget, result
    assert not (filtered_f > plain_f * LAYER_RATIO and filtered_f > plain_f + LAYER_FRAME_SLACK_MS), result


def test_starter_prefab_types_resolve(make_window, game_root, tmp_path):
    """Every type of the starter prefabs resolves through the shipped XML."""
    from tededit import prefabs
    from tededit.templates import TemplateChoice
    window, view = tools_window(make_window, RENDERER, game_root, tmp_path)
    settled(window)
    provider = window.template_provider
    assert provider.xml is not None, "the game XML did not load"
    failures = {}
    for name in dict.fromkeys(t for p in prefabs.STARTERS for t in p.types):
        try:
            provider.resolve(TemplateChoice(name, "xml"))
        except Exception as exc:            # name every type that fails
            failures[name] = str(exc)
    assert not failures, failures


# Phase 8 M6 (plan verification criteria): the Openness and Symmetry differences layers,
# the CLI, the bounds handles' hover cost and the budget segment.
OPENNESS_BUDGET_S = 3.0          # the computation on the worker, wall time, at the worst run
OPENNESS_DELIVERY_MS = 4.0       # the delivery and its 3D frame over the same repaint and frame
SYMMETRY_DELIVERY_MS = 4.0
OVERLAY_RUNS = 5
CLI_LINT_BUDGET_S = 5.0          # the design notes, without game data
CLI_RUNS = 3
BOUNDS_HOVERS = 100
BOUNDS_RATIO = 1.2
BOUNDS_SLACK_MS = 0.5
BOUNDS_COLD_ROUNDS = 7
# The cold gate is paired: each round's handles first hover minus the same
# round's plain first hover, both after a toggle and quiet(window). Their
# median is the added cold cost; observed 0.3-0.8 ms on the real map (11
# runs). A baseline-scaled budget flaked when one run's cold plain median
# came in low (1.87 ms gave 3.31 ms against a 3.39 ms handles median whose
# paired extra was 0.63 ms).
BOUNDS_COLD_EXTRA_MS = 2.0
BOUNDS_FIRST_SLACK_MS = 16.0      # one frame: a first-use cost is tens of ms, jitter is not
BUDGET_EDITS = 20
BUDGET_OBJECTS = 50
BUDGET_RATIO = 1.2
BUDGET_SLACK_MS = 50.0


def _tint_gate(window, view, monkeypatch, key, turn_on, compute_module, compute_name):
    """The slope/footprint gate's shape for an X6 tint: one untimed run,
    then OVERLAY_RUNS of (the delivery, the layout and repaint it causes,
    and the 3D frame that uploads it) against the same repaint and a frame
    of the unchanged view, quiet before each. Returns the result dict
    (``extra_median`` is the gated number)."""
    from tededit.controllers.overlays import OverlayController
    overlays = window.controllers.overlays
    clock = cpu_ms()
    delivered, computed = [], []
    original_compute = getattr(compute_module, compute_name)
    method = "_openness_delivered" if key == "openness" else "_symmetry_delivered"
    original_delivered = getattr(OverlayController, method)
    request = overlays.request_openness if key == "openness" else overlays.request_symmetry
    shown_of = overlays.openness if key == "openness" else overlays.symmetry

    def timed_compute(*args, **kwargs):
        started = perf_counter()
        value = original_compute(*args, **kwargs)
        computed.append(perf_counter() - started)
        return value
    monkeypatch.setattr(compute_module, compute_name, timed_compute)

    def timed(self, result, request):
        started = clock()
        value = original_delivered(self, result, request)
        settle_ui(window, view, frame=False)
        delivered.append((clock() - started, value))
        return value
    monkeypatch.setattr(OverlayController, method, timed)

    def one_run(first=False):
        delivered.clear()
        quiet(window)
        view._suspended = True
        view._timer.stop()
        try:
            if first:
                turn_on()
            else:
                assert request()
            assert wait_for(lambda: delivered, 60000)
        finally:
            view._suspended = False
        deliver, kept = delivered[0]
        shown = shown_of()
        assert kept and shown is not None
        assert view._overlays._tints_for.get(key) is not shown          # not uploaded yet
        started = clock()
        view.render()
        frame = clock() - started
        scene = view._overlays
        assert scene._tints_for.get(key) is shown and scene._tints.get(key) is not None, scene._tint_failures
        return deliver, frame

    one_run(first=True)
    deliveries, repaints, frames, baseline_frames = [], [], [], []
    computed.clear()
    for _ in range(OVERLAY_RUNS):
        quiet(window)
        started = clock()
        settle_ui(window, view, frame=False)
        repainted = clock()
        view.render()
        repaints.append(repainted - started)
        baseline_frames.append(clock() - repainted)
        deliver, frame = one_run()
        deliveries.append(deliver)
        frames.append(frame)
    extra = [d + f - r - b for d, f, r, b in zip(deliveries, frames, repaints, baseline_frames)]
    rows, cols = window.document.heights.shape
    return dict(compute_s=[round(v, 3) for v in computed], delivery=series(deliveries), repaint=series(repaints),
                frame=series(frames), baseline_frame=series(baseline_frames),
                extra_median=round(percentile(extra, .5), 2), grid=[cols, rows], summary=shown_of().summary)


@pytest.mark.native_timing
def test_openness_overlay_budget(make_window, game_root, tmp_path, monkeypatch):
    """The Openness layer on the real map once every footprint resolved:
    computed within 3 s on a worker (worst run) and delivered, with the 3D
    frame that uploads it, within 4 ms over the same repaint and frame (the
    median of five after one untimed run)."""
    from tededit import openness
    window, view = tools_window(make_window, RENDERER, game_root, tmp_path)
    assert wait_for(window.ensure_occupancy, 120000)
    settled(window)

    def turn_on():
        assert window.controllers.view.set("openness_visible", True)
    result = _tint_gate(window, view, monkeypatch, "openness", turn_on, openness, "compute")
    result.update(budget_s=OPENNESS_BUDGET_S, delivery_budget_ms=OPENNESS_DELIVERY_MS)
    RESULTS["openness_overlay"] = result
    print(f"PHASE8 openness_overlay {result}", flush=True)
    assert len(result["compute_s"]) == OVERLAY_RUNS, result
    assert max(result["compute_s"]) <= OPENNESS_BUDGET_S, result
    assert result["extra_median"] <= OPENNESS_DELIVERY_MS, result


@pytest.mark.native_timing
def test_symmetry_overlay_budget(make_window, game_root, tmp_path, monkeypatch):
    """The Symmetry differences layer under mirror X: delivered with its 3D
    frame within 4 ms over the same repaint and frame. The compute's wall
    time and C11's GUI time in one Check map run are recorded."""
    from tededit import lint, symmetry_check
    window, view = tools_window(make_window, RENDERER, game_root, tmp_path)
    settled(window)
    hub = window.controllers
    assert hub.session_controller.set("mirror", "X")

    def turn_on():
        assert hub.view.set("symmetry_visible", True)
    result = _tint_gate(window, view, monkeypatch, "symmetry", turn_on, symmetry_check, "compute")
    clock = cpu_ms()
    ctx = lint.Context(window.document, window.template_provider, mirror="X")
    started = clock()
    findings = lint.run_rule(ctx, "C11")
    result.update(c11_gui_ms=round(clock() - started, 2), c11_findings=len(findings),
                  delivery_budget_ms=SYMMETRY_DELIVERY_MS)
    RESULTS["symmetry_overlay"] = result
    print(f"PHASE8 symmetry_overlay {result}", flush=True)
    assert result["extra_median"] <= SYMMETRY_DELIVERY_MS, result


def _cli(*args):
    import os
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(root))
    started = perf_counter()
    done = subprocess.run([sys.executable, "-m", "tededit", *map(str, args)], capture_output=True, env=env,
                          cwd=root, timeout=600)
    return perf_counter() - started, done


@pytest.mark.native_timing
def test_cli_lint_budget(game_root, tmp_path):
    """``py -m tededit lint REAL_MAP --json`` within 5 s at the worst of
    three after one untimed run (no game data). The --full and --mod forms
    are recorded, not gated."""
    import os
    from shutil import copyfile
    from test_native_objects import real_map
    path = tmp_path / "real.ted"
    copyfile(real_map(), path)
    _cli("lint", path, "--json")                       # the OS file cache
    walls = []
    for _ in range(CLI_RUNS):
        wall, done = _cli("lint", path, "--json")
        assert done.returncode in (0, 1), done.stderr.decode("utf-8", "replace")
        walls.append(wall)
    data = json.loads(done.stdout.decode("utf-8"))
    full, full_done = _cli("lint", path, "--json", "--full")
    result = dict(lint_s=[round(v, 2) for v in walls], summary=data["summary"], full_s=round(full, 2),
                  full_exit=full_done.returncode, budget_s=CLI_LINT_BUDGET_S)
    mod = os.environ.get("TEDEDIT_MOD_FOLDER")
    if mod:
        wall, done = _cli("lint", path, "--json", "--mod", mod, "--game", game_root)
        result.update(mod_s=round(wall, 2), mod_exit=done.returncode)
    RESULTS["cli_lint"] = result
    print(f"PHASE8 cli_lint {result}", flush=True)
    assert max(walls) <= CLI_LINT_BUDGET_S, result


def test_cli_preview_uses_gl(make_window, tmp_path):
    """``py -m tededit preview REAL_MAP out.png --size 512`` on the desktop
    writes the GL image: 512 x 512 and equal to the in-process GL render
    within the golden comparison's tolerance."""
    from shutil import copyfile
    from PySide6.QtGui import QImage
    from tededit import preview
    from tededit.document import MapDocument
    from tededit.tools.golden import compare
    from test_native_objects import real_map
    path, out = tmp_path / "real.ted", tmp_path / "out.png"
    copyfile(real_map(), path)
    _wall, done = _cli("preview", path, out, "--size", 512)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    written = QImage(str(out)).convertToFormat(QImage.Format.Format_RGBA8888)
    assert (written.width(), written.height()) == (512, 512)
    make_window("OpenGL")                              # a GUI application, as the editor's export has
    rgba = np.ascontiguousarray(preview.render_preview(MapDocument.open(path), None, 512, require_gl=True))
    expected = QImage(rgba.data, 512, 512, 4 * 512, QImage.Format.Format_RGBA8888).copy()
    same, fraction = compare(written, expected)
    assert same, fraction


@pytest.mark.native_timing
def test_bounds_handles_hover_cost(make_window, game_root, tmp_path):
    """Select-mode routed hovers along the left playable edge in the 3D
    view, with Drag playable bounds off and then on: both sides warmed and
    measured in the same scope and order after the window went quiet. The
    median with handles within the plain median x 1.2 + 0.5 ms.

    Cold first hovers too: BOUNDS_COLD_ROUNDS rounds, each the
    first hover after the window went quiet with the mode off, then the
    first after turning it on and going quiet (its idle prepare done), the
    first round being the handles' first hover in the process. The cold gate
    is paired per round: the median of (handles - plain) within
    BOUNDS_COLD_EXTRA_MS, so a round's machine state cancels out and the
    budget does not move with one run's baseline. The process's first
    handles hover stays within the slowest cold plain one x 1.2 + 16 ms."""
    from test_native_tools import ground_pixel
    window, view = tools_window(make_window, RENDERER, game_root, tmp_path)
    settled(window)
    hub, doc = window.controllers, window.document
    hub.session_controller.set("tool", "Select")
    hub.objects.set("mode", "Select")
    (x0, y0), (x1, y1) = doc.playable_bounds()
    left, low, high = min(x0, x1), min(y0, y1), max(y0, y1)
    hub.camera.centre_on(left, (low + high) / 2)
    settle_ui(window, view)
    points = []
    for k in range(BOUNDS_HOVERS * 3):
        y = low + (high - low) * (k + .5) / (BOUNDS_HOVERS * 3)
        try:
            points.append(ground_pixel(view, left, y))
        except AssertionError:
            continue
        if len(points) == BOUNDS_HOVERS:
            break
    assert len(points) >= BOUNDS_HOVERS // 2, len(points)
    clock = cpu_ms()

    def hovers():
        times = []
        for point in points:
            started = clock()
            _send_move(view, point)
            times.append(clock() - started)
        return times

    def measure():
        hovers()                           # warm-up, the same scope and order
        quiet(window)
        return hovers()

    def first_hover(point):
        started = clock()
        _send_move(view, point)
        return clock() - started

    cold_plain, cold_handles = [], []
    for k in range(BOUNDS_COLD_ROUNDS):
        quiet(window)
        cold_plain.append(first_hover(points[(2 * k) % len(points)]))
        assert hub.bounds.set("handles", True)
        quiet(window)
        cold_handles.append(first_hover(points[(2 * k + 1) % len(points)]))
        assert hub.bounds.set("handles", False)
    plain = measure()
    assert hub.bounds.set("handles", True)
    settled(window)
    handles = measure()
    hovered = hub.bounds.overlay()
    assert hub.bounds.set("handles", False)
    budget = percentile(plain, .5) * BOUNDS_RATIO + BOUNDS_SLACK_MS
    cold_extra = [h - p for p, h in zip(cold_plain, cold_handles)]
    first_budget = max(cold_plain) * BOUNDS_RATIO + BOUNDS_FIRST_SLACK_MS
    result = dict(plain=series(plain), handles=series(handles), budget_ms=round(budget, 2), hovers=len(points),
                  hovered_edge=getattr(hovered, "hover_edge", None),
                  cold_plain=[round(v, 2) for v in cold_plain], cold_handles=[round(v, 2) for v in cold_handles],
                  cold_extra=[round(v, 2) for v in cold_extra],
                  cold_extra_median=round(percentile(cold_extra, .5), 2), cold_extra_budget_ms=BOUNDS_COLD_EXTRA_MS,
                  first_budget_ms=round(first_budget, 2))
    RESULTS["bounds_hover"] = result
    print(f"PHASE8 bounds_hover {result}", flush=True)
    assert percentile(handles, .5) <= budget, result
    assert percentile(cold_extra, .5) <= BOUNDS_COLD_EXTRA_MS, result
    assert cold_handles[0] <= first_budget, result


@pytest.mark.native_timing
def test_budget_segment_edit_cost(make_window, game_root, tmp_path, monkeypatch):
    """Twenty alternating moves and Undos of 50 objects, each with the idle
    work it schedules, with the budget segment live and with update_budget a
    no-op: both sides warmed. Fails only past both x 1.2 and + 50 ms."""
    from PySide6.QtWidgets import QApplication
    window, view = tools_window(make_window, RENDERER, game_root, tmp_path)
    settled(window)
    hub, doc = window.controllers, window.document
    hub.session_controller.set("tool", "Select")
    hub.objects.set("mode", "Select")
    ids = [o.objectid for o in doc.objects if o.objectid not in hub.objects.locked_ids()][:BUDGET_OBJECTS]
    hub.objects.select(ids)
    QApplication.processEvents()
    clock = cpu_ms()
    # call_later holds a WeakMethod, so the stand-ins are methods of the
    # class (an instance attribute holding a plain function never runs).
    live_update = type(window).update_budget
    updates = []

    def counted(self):
        updates.append(True)
        live_update(self)

    def no_op(self):
        self._budget_scheduled = False

    def edits():
        times = []
        for k in range(BUDGET_EDITS):
            started = clock()
            if k % 2 == 0:
                assert hub.objects.move_selection_by(20.0, 0.0)
            else:
                assert hub.registry.run("edit.undo")
            QApplication.processEvents()
            settle_ui(window, view, frame=False)
            times.append(clock() - started)
        return times

    def measure():
        edits()                            # warm-up, the same scope and order
        quiet(window)
        return edits()

    monkeypatch.setattr(type(window), "update_budget", counted)
    live = measure()
    assert updates, "the budget never updated"
    monkeypatch.setattr(type(window), "update_budget", no_op)
    off = measure()
    live_m, off_m = percentile(live, .5), percentile(off, .5)
    result = dict(live=series(live), off=series(off), objects=len(ids), edits=BUDGET_EDITS,
                  segment=window.budget().text if window.budget() else "")
    RESULTS["budget_segment"] = result
    print(f"PHASE8 budget_segment {result}", flush=True)
    assert not (live_m > off_m * BUDGET_RATIO and live_m > off_m + BUDGET_SLACK_MS), result


def test_budget_reference_matches_shipped_maps(game_root):
    """budget.REFERENCE is the largest count of each kind in a shipped map
    (tools.budget_scan); a failure prints the scan to paste in, dated."""
    from tededit import budget
    from tededit.gamedata import GameData
    from tededit.tools import budget_scan
    scan = budget_scan.scan(GameData(game_root))
    print("PHASE8 budget_scan " + json.dumps(scan, indent=2), flush=True)
    for kind in ("objects", "decals", "zones", "tracks"):
        assert budget.REFERENCE[kind] == scan[kind]["value"], (kind, scan)


# -- M7 (plan verification criteria): import and export ----------------------------------------

HEIGHT_IMPORT_READ_S = 1.0        # read plus plan on the worker, wall time, at the worst run
HEIGHT_IMPORT_SLACK_MS = 50.0
MASK_IMPORT_SLACK_MS = 50.0
TIP_SLACK_MS = 2.0
OBJECT_IMPORT_ROWS = 200
OBJECT_IMPORT_PARSE_S = 0.5
OBJECT_IMPORT_SLACK_MS = 50.0
REGION_SIZE = 64
REGION_READ_S = 3.0
REGION_SLACK_MS = 100.0
EXPORT_GUI_MS = 16.0
TRANSFER_RUNS = 5


def transfer_window(make_window, game_root, tmp_path, monkeypatch):
    """The real map with the window's background jobs recorded instead of
    run: each worker step runs here, its wall timed, and is delivered as
    the pool would deliver it."""
    window, view = tools_window(make_window, RENDERER, game_root, tmp_path)
    jobs = []

    def record(name, operation, deliver):
        jobs.append((name, operation, deliver))
        return name
    monkeypatch.setattr(window, "run_background", record)
    settled(window)
    return window, view, jobs


def take_job(jobs, name):
    index = next(i for i, job in enumerate(jobs) if job[0] == name)
    return jobs.pop(index)


def run_job(job):
    """(the result or exception, the wall in s) of a recorded job's operation."""
    started = perf_counter()
    try:
        result = job[1]()
    except Exception as exc:
        result = exc
    return result, perf_counter() - started


def timed_delivery(window, view, job, result):
    """The delivery's GUI CPU with the layouts and repaint it causes."""
    clock = cpu_ms()
    quiet(window)
    started = clock()
    job[2](result)
    settle_ui(window, view, frame=False)
    return clock() - started


def undo_to(window, entries):
    doc = window.document
    while len(doc.history.labels) > entries:
        window.undo()
    quiet(window)


@pytest.mark.native_timing
def test_height_import_budget(make_window, game_root, tmp_path, monkeypatch):
    """A map-sized 16-bit PNG (the map's own export) imported to a range
    10% taller: the read plus the plan on the worker within 1 s at the worst
    of five runs; the commit (the plan's delivery: the masks, apply_shape and
    the reseat, with the layouts and repaint) within a whole-map Round
    heights (1-unit grid) + 50 ms at the median, timed the same way in the
    same run, both warmed, each undone."""
    from tededit import grey_images, raster_import
    from tededit.raster_import import HeightImportOptions
    window, view, jobs = transfer_window(make_window, game_root, tmp_path, monkeypatch)
    hub, doc = window.controllers, window.document
    samples, low, high = raster_import.export_samples(doc.heights, doc.height_scale)
    png = tmp_path / "heights.png"
    png.write_bytes(grey_images.encode_png16(samples))
    options = HeightImportOptions(low, high + (high - low) * 0.1)
    monkeypatch.setattr(hub.height.prompts, "confirm", lambda *args, **kwargs: True)
    assert hub.height.set("round_step", 1.0)
    clock = cpu_ms()

    def import_round():
        entries = len(doc.history.labels)
        assert hub.transfer.import_heights(str(png), options)
        job = take_job(jobs, "transfer.heights_read")
        result, read_wall = run_job(job)
        job[2](result)                          # no dialog: the options are given
        plan_job = take_job(jobs, "transfer.heights_plan")
        plan, plan_wall = run_job(plan_job)
        before = doc.heights.copy()
        spent = timed_delivery(window, view, plan_job, plan)
        assert doc.history.labels[-1] == raster_import.HEIGHT_LABEL
        changed = int((doc.heights != before).sum())
        undo_to(window, entries)
        return read_wall + plan_wall, spent, changed

    def round_once():
        entries = len(doc.history.labels)
        before = doc.heights.copy()
        quiet(window)
        started = clock()
        assert hub.height.round_heights()
        settle_ui(window, view, frame=False)
        spent = clock() - started
        changed = int((doc.heights != before).sum())
        undo_to(window, entries)
        return spent, changed

    import_round()                           # warm-up, both sides
    round_once()
    walls, imports, rounds = [], [], []
    for _ in range(TRANSFER_RUNS):
        wall, spent, changed = import_round()
        walls.append(wall)
        imports.append(spent)
        spent, round_changed = round_once()
        rounds.append(spent)
    budget = percentile(rounds, .5) + HEIGHT_IMPORT_SLACK_MS
    rows, cols = doc.heights.shape
    result = dict(worker_s=[round(v, 3) for v in walls], commit=series(imports), round=series(rounds),
                  budget_ms=round(budget, 2), changed=changed, round_changed=round_changed, grid=[cols, rows],
                  read_budget_s=HEIGHT_IMPORT_READ_S)
    RESULTS["height_import"] = result
    print(f"PHASE8 height_import {result}", flush=True)
    assert max(walls) <= HEIGHT_IMPORT_READ_S, result
    assert percentile(imports, .5) <= budget, result


@pytest.mark.native_timing
def test_mask_import_budget(make_window, game_root, tmp_path, monkeypatch):
    """A map-sized 8-bit mask (a left-to-right ramp) at 50% into a named,
    unlocked texture slot: the commit (the plan's delivery, through
    fill_window) within a direct whole-grid fill_window of the same cells
    + 50 ms at the median, timed the same way in the same run, both warmed,
    each undone."""
    from PySide6.QtGui import QImage
    from tededit import brushes, masking, raster_import, shaping
    from tededit.raster_import import MaskImportOptions
    window, view, jobs = transfer_window(make_window, game_root, tmp_path, monkeypatch)
    hub, doc = window.controllers, window.document
    rows, cols = doc.heights.shape
    ramp = np.ascontiguousarray(np.tile(np.linspace(0, 255, cols).astype(np.uint8), (rows, 1)))
    image = QImage(ramp.tobytes(), cols, rows, cols, QImage.Format.Format_Grayscale8).copy()
    png = tmp_path / "mask.png"
    assert image.save(str(png))
    slot = next(s for s, name in enumerate(doc.layer_names) if name and not hub.texture.locked(s))
    options = MaskImportOptions("texture", slot, 50.0)
    clock = cpu_ms()

    def import_round():
        entries = len(doc.history.labels)
        assert hub.transfer.import_mask(str(png), options)
        job = take_job(jobs, "transfer.mask_read")
        result, _wall = run_job(job)
        job[2](result)
        plan_job = take_job(jobs, "transfer.mask_plan")
        inside, _wall = run_job(plan_job)
        spent = timed_delivery(window, view, plan_job, inside)
        assert doc.history.labels[-1] == raster_import.TEXTURE_MASK_LABEL
        undo_to(window, entries)
        return spent, inside

    def fill_round(inside):
        entries = len(doc.history.labels)
        whole = slice(0, rows), slice(0, cols)
        cells = shaping.Window(*whole, inside.astype(np.float32), np.zeros(inside.shape))
        cells = masking.apply_to_window(doc, cells, hub.texture.filters())
        quiet(window)
        started = clock()
        assert brushes.fill_window(doc, cells, "layers", slot, label="Fill")
        settle_ui(window, view, frame=False)
        spent = clock() - started
        undo_to(window, entries)
        return spent

    _spent, inside = import_round()          # warm-up, both sides
    fill_round(inside)
    imports, fills = [], []
    for _ in range(TRANSFER_RUNS):
        imports.append(import_round()[0])
        fills.append(fill_round(inside))
    budget = percentile(fills, .5) + MASK_IMPORT_SLACK_MS
    result = dict(commit=series(imports), fill=series(fills), budget_ms=round(budget, 2),
                  cells=int(inside.sum()), grid=[cols, rows])
    RESULTS["mask_import"] = result
    print(f"PHASE8 mask_import {result}", flush=True)
    assert percentile(imports, .5) <= budget, result


@pytest.mark.native_timing
def test_brush_image_stamp_budget(make_window, game_root, tmp_path):
    """As the masked stamp gate: a Raise stroke of 20 moves at the quarter
    point, plain and then with a 128-square brush image (a cone inscribed
    in the square), each side warmed by an untimed stroke: the image
    stamp's median within the plain median + 2 ms, writing at least 80% of
    the plain stroke's vertices."""
    from PySide6.QtGui import QImage
    window, view, hub = raise_window(make_window, game_root, tmp_path)
    doc = window.document
    rows, cols = doc.heights.shape
    gx, gy = (cols - 1) / 4.0, (rows - 1) / 4.0
    step = RADIUS / 4.0 / 20.0
    side = 128
    y, x = np.mgrid[0:side, 0:side]
    distance = np.hypot(x - (side - 1) / 2, y - (side - 1) / 2) / ((side - 1) / 2)
    cone = np.ascontiguousarray((np.clip(1.0 - distance, 0.0, 1.0) * 255).astype(np.uint8))
    image = QImage(cone.tobytes(), side, side, side, QImage.Format.Format_Grayscale8).copy()
    png = tmp_path / "tip.png"
    assert image.save(str(png))
    raise_stroke(window, view, hub, gx, gy, step)          # warm-up, plain
    plain, plain_frames, plain_written = raise_stroke(window, view, hub, gx, gy, step)
    assert hub.height.load_tip(str(png))
    assert wait_for(lambda: hub.height.tip is not None, 10000)
    assert hub.height.tip_active()
    settled(window)
    raise_stroke(window, view, hub, gx, gy, step)          # warm-up, the image
    tipped, tip_frames, tip_written = raise_stroke(window, view, hub, gx, gy, step)
    budget = percentile(plain, .5) + TIP_SLACK_MS
    result = dict(tip=series(tipped), plain=series(plain), budget_ms=round(budget, 2),
                  tip_frame=series(tip_frames), plain_frame=series(plain_frames), moves=MOVES,
                  written=tip_written, plain_written=plain_written,
                  written_share=round(tip_written / max(plain_written, 1), 3))
    RESULTS["brush_image_stamp_ms"] = result
    print(f"PHASE8 brush_image_stamp {result}", flush=True)
    assert result["written_share"] >= 0.8, result
    assert percentile(tipped, .5) <= budget, result


@pytest.mark.native_timing
def test_object_import_budget(make_window, game_root, tmp_path, monkeypatch):
    """200 rows exported from the map's own objects (those nearest the
    centre): read_table within 0.5 s on the worker at the worst of five;
    the commit (the read's delivery: type resolution, the binary32 checks,
    place_prefab, the selection and the views) within a direct place_prefab
    of the same placements, with the selection, + 50 ms at the median,
    timed the same way in the same run, both warmed, each undone."""
    from tededit import object_table
    window, view, jobs = transfer_window(make_window, game_root, tmp_path, monkeypatch)
    hub, doc = window.controllers, window.document
    objects = hub.objects
    assert hub.session_controller.set("tool", "Select")
    ids = bulk_targets(doc, OBJECT_IMPORT_ROWS)
    table = tmp_path / "objects.csv"
    records = object_table.records(doc, ids, objects.provider.type_name)
    table.write_bytes(object_table.to_csv(records).encode("utf-8"))
    rows, problems = object_table.read_table(table, doc.kind)
    assert not problems and len(rows) == OBJECT_IMPORT_ROWS
    placements, bad = hub.transfer._placements(doc, rows, "line")
    assert not bad, bad[:3]
    clock = cpu_ms()

    def import_round():
        entries = len(doc.history.labels)
        hub.transfer.import_objects(str(table))
        job = take_job(jobs, "transfer.objects_read")
        result, wall = run_job(job)
        count = len(doc.objects)
        spent = timed_delivery(window, view, job, result)
        assert len(doc.objects) == count + OBJECT_IMPORT_ROWS
        undo_to(window, entries)
        return wall, spent

    def place_round():
        entries = len(doc.history.labels)
        quiet(window)
        started = clock()
        placed = doc.place_prefab(objects.provider, placements, label="Import objects", absolute_z=True)
        objects.select(placed.ids)
        settle_ui(window, view, frame=False)
        spent = clock() - started
        undo_to(window, entries)
        return spent

    import_round()                           # warm-up, both sides
    place_round()
    walls, imports, places = [], [], []
    for _ in range(TRANSFER_RUNS):
        wall, spent = import_round()
        walls.append(wall)
        imports.append(spent)
        places.append(place_round())
    budget = percentile(places, .5) + OBJECT_IMPORT_SLACK_MS
    result = dict(parse_s=[round(v, 3) for v in walls], commit=series(imports), place=series(places),
                  budget_ms=round(budget, 2), rows=OBJECT_IMPORT_ROWS, parse_budget_s=OBJECT_IMPORT_PARSE_S)
    RESULTS["object_import"] = result
    print(f"PHASE8 object_import {result}", flush=True)
    assert max(walls) <= OBJECT_IMPORT_PARSE_S, result
    assert percentile(imports, .5) <= budget, result


def busiest_square(document, size):
    """(x0, y0, count) of the size-square vertex window holding the most objects."""
    rows, cols = document.heights.shape
    counts = np.zeros((rows, cols), dtype=np.int64)
    for obj in document.objects:
        x, y = obj.position[:2]
        if 0 <= x <= (cols - 1) * 20.0 and 0 <= y <= (rows - 1) * 20.0:
            counts[int(round(y / 20.0)), int(round(x / 20.0))] += 1
    total = np.pad(counts.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    sums = total[size:, size:] - total[:-size, size:] - total[size:, :-size] + total[:-size, :-size]
    y0, x0 = np.unravel_index(int(np.argmax(sums)), sums.shape)
    return int(x0), int(y0), int(sums[y0, x0])


@pytest.mark.native_timing
def test_region_import_budget(make_window, game_root, tmp_path, monkeypatch):
    """A 64-square region of a copy of the real map, the one holding the
    most objects, imported half the map away: the read (open and snapshot)
    within 3 s on the worker at the worst of five; the commit (the plan's
    delivery: slot names, three planes, the reseat and the clones) within
    an apply_shape of the same window plus a Paste of the same objects
    + 100 ms at the median, timed the same way in the same run, both
    warmed, each undone. The object count is recorded."""
    from shutil import copyfile
    from tededit.document import IMPORT_REGION
    from tededit.region_import import RegionOptions
    window, view, jobs = transfer_window(make_window, game_root, tmp_path, monkeypatch)
    hub, doc = window.controllers, window.document
    objects = hub.objects
    source = tmp_path / "source.ted"
    copyfile(doc.path, source)
    rows, cols = doc.heights.shape
    x0, y0, count = busiest_square(doc, REGION_SIZE)
    tx, ty = (x0 + cols // 2) % (cols - REGION_SIZE), (y0 + rows // 2) % (rows - REGION_SIZE)
    options = RegionOptions((x0, y0, REGION_SIZE, REGION_SIZE), (tx, ty))
    monkeypatch.setattr(hub.transfer.prompts, "ask", lambda *args, **kwargs: "Skip")
    clock = cpu_ms()
    target_rows, target_cols = slice(ty, ty + REGION_SIZE), slice(tx, tx + REGION_SIZE)
    inside = [o.objectid for o in doc.objects
              if x0 * 20.0 <= o.position[0] <= (x0 + REGION_SIZE - 1) * 20.0
              and y0 * 20.0 <= o.position[1] <= (y0 + REGION_SIZE - 1) * 20.0]
    found = {}

    def import_round():
        entries = len(doc.history.labels)
        assert hub.transfer.import_region(str(source), options)
        job = take_job(jobs, "transfer.region_read")
        result, read_wall = run_job(job)
        assert not isinstance(result, Exception), result
        job[2](result)
        plan_job = take_job(jobs, "transfer.region_plan")
        plan, _wall = run_job(plan_job)
        assert not isinstance(plan, Exception), plan
        found.update(heights=plan.heights, objects=len(plan.objects), skipped=len(plan.skipped))
        spent = timed_delivery(window, view, plan_job, plan)
        assert doc.history.labels[-1] == IMPORT_REGION
        undo_to(window, entries)
        return read_wall, spent

    def baseline_round():
        entries = len(doc.history.labels)
        clipboard = doc.copy_objects(inside, provider=None)
        cx, cy = (tx + REGION_SIZE / 2) * 20.0, (ty + REGION_SIZE / 2) * 20.0
        quiet(window)
        started = clock()
        doc.apply_shape(target_rows, target_cols, found["heights"], label="Shape", offsets=doc.ground_offsets())
        doc.paste_objects(objects.provider, clipboard, cx, cy)
        settle_ui(window, view, frame=False)
        spent = clock() - started
        undo_to(window, entries)
        return spent

    import_round()                           # warm-up, both sides
    baseline_round()
    walls, imports, baselines = [], [], []
    for _ in range(TRANSFER_RUNS):
        wall, spent = import_round()
        walls.append(wall)
        imports.append(spent)
        baselines.append(baseline_round())
    budget = percentile(baselines, .5) + REGION_SLACK_MS
    result = dict(read_s=[round(v, 3) for v in walls], commit=series(imports), baseline=series(baselines),
                  budget_ms=round(budget, 2), objects=found["objects"], skipped=found["skipped"],
                  in_square=count, rect=[x0, y0, REGION_SIZE], target=[tx, ty], read_budget_s=REGION_READ_S)
    RESULTS["region_import"] = result
    print(f"PHASE8 region_import {result}", flush=True)
    assert max(walls) <= REGION_READ_S, result
    assert percentile(imports, .5) <= budget, result


@pytest.mark.native_timing
def test_export_command_gui_cost(make_window, game_root, tmp_path, monkeypatch):
    """The GUI CPU from the command until its job is queued (the plane copy;
    for objects the records) within 16 ms at the median of five after one
    untimed run, for the 16-bit PNG and for All objects; the worker walls
    recorded."""
    window, view, jobs = transfer_window(make_window, game_root, tmp_path, monkeypatch)
    transfer = window.controllers.transfer
    clock = cpu_ms()
    commands = {"png": (lambda path: transfer.export_heights("png", path), "transfer.export_heights_write", ".png"),
                "objects": (lambda path: transfer.export_objects("all", path), "transfer.export_objects_write",
                            ".csv")}
    result = {}
    for key, (command, job_name, suffix) in commands.items():
        gui, walls = [], []
        for n in range(TRANSFER_RUNS + 1):
            path = str(tmp_path / f"export{n}{suffix}")
            quiet(window)
            started = clock()
            assert command(path)
            spent = clock() - started
            job = take_job(jobs, job_name)
            value, wall = run_job(job)
            assert not isinstance(value, Exception), value
            job[2](value)
            if n:                                  # the first run is the warm-up
                gui.append(spent)
                walls.append(wall)
        result[key] = dict(gui=series(gui), worker_s=[round(v, 3) for v in walls])
    result["budget_ms"] = EXPORT_GUI_MS
    RESULTS["export_gui"] = result
    print(f"PHASE8 export_gui {result}", flush=True)
    for key in commands:
        assert result[key]["gui"]["median"] <= EXPORT_GUI_MS, result
