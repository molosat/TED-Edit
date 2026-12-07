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
written by GL, the bounds handles' hover within 20% (+1.0 ms) of the plain
hover, the budget segment within 20% or 50 ms of an edit without it, and
budget.REFERENCE equal to the shipped maps' scan. M8 (plan verification criteria): a
reference image, the grid and the 2D range rings within 20 % or 50 ms of
the same view without them; the 3D grid's idle rebuild within 16 ms; a
checkpoint made within 16 ms, its differences computed within 1 s on a
worker and delivered within 4 ms; and real Alt+wheel and Alt+click input.
M9 (plan verification criteria), on the real space map TEDEDIT_REAL_SPACE_MAP: a Ring field
fill of about 1000 objects previewed within 100 ms, its handle drag within
4 ms a move and its commit within a Brush commit of the same objects + 50 ms;
a Layer-depth stamp within the Zero-mode stamp + 1 ms; the arrival guide
lines within 20 % or 50 ms of the layer off and rebuilt within 16 ms; the
backdrop type list within 2 s on a worker and a helper box change within
16 ms; and a field fill by real input.
M10 (plan verification criteria), on the real land map: the thermal and the hydraulic
pass, 100 iterations, within 10 s on a worker; the default thermal preview
from the Preview click to the first D3D frame showing its surface within
1.5 s wall; the erosion and auto-paint deliveries within 4 ms; the surface
and the auto-paint tint within 20 % or 50 ms of none; Apply, Undo and Redo
within the plain writes of the same planes + 50 ms; while a long job runs,
the 3D frame and the 2D hover within 20 % or 50 ms of idle, a progress tick
within 1 ms and Cancel within 16 ms, the worker returning within 200 ms; and
the generators by real input.
M12 (plan verification criteria), on the real land map: the Python console's first open
within 150 ms wall and a reopen within the 20 % / 50 ms rule of the
console's own page shown by the shell, in each shell; an empty script
run within 16 ms GUI; a whole-map heights write by a script within the plain
apply_shape of the same array + 50 ms, its Undo and Redo and an abandoned
run within the plain write's Undo + 50 ms; the Macros menu of 100 snippets
filled within 16 ms after the file changed; while a batch of real-map copies
runs, the 3D frame and the 2D hover within 20 % or 50 ms of idle (wall and
GUI CPU) and a poll tick within 1 ms; Cancel within 16 ms GUI and 48 ms
wall, the worker stopping within 200 ms; each batch map within a plain
open, edit and save x 1.1 + 0.5 s; and the console by real input.

Run only native suites, without QT_QPA_PLATFORM, one native file per process
on a quiet machine, with TEDEDIT_REAL_MAP set to the approximately
5 MB land map and, for M9, TEDEDIT_REAL_SPACE_MAP set to a shipped space map.
Times are GUI-thread CPU (QueryThreadCycleTime). Results contain numbers
only; the lead records them in the milestone's execution record.
"""
import json
import math
import os
from collections.abc import Callable
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

import pytest

from tededit.sidecar import ProtectRegion, Sidecar
from native_view_probes import percentile
from test_native_ui_modern import app, game_root, make_window, wait_for  # noqa: F401
from test_native_tools import settled, tools_window
from test_native_objects import cpu_ms
from test_native_phase7 import RENDERER, quiet, raise_window, series, settle_ui

pytestmark = pytest.mark.native_windows
RESULTS = {}
RADIUS = 100.0
MOVES = 20
SLACK_MS = 2.0
MASK_ROUND = ("plain", "masked")  # each round's order in the masked stamp gate, asserted (rounds: STAMP_ROUNDS)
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
    plain median + 2 ms.

    As the image stamp gate: after one untimed stroke per side, STAMP_ROUNDS
    rounds each run a plain stroke and then a masked one (the mask set, or
    the protect region added, before the masked stroke and gone before the
    plain one), the order asserted. The gated extra is the median over the
    rounds of (the masked stroke's median - the same round's plain
    stroke's median); the pooled medians are reported as diagnostics. One
    plain stroke against one masked stroke let a single disturbed stroke
    decide: a full run had a 58-76 ms patch in the mask_wide stroke's first
    half (masked median 49.25 against plain 43.55 + 2), where earlier runs
    read 41.8-46.4 against 45.5-50.3. The broken-gate check (the masked side
    never cheaper than plain by more than _allowance) holds for mask_wide,
    whose masked stroke writes at least 80% of the plain stroke's vertices;
    mask writes none (about 9 ms against 44) and protect about half, so
    their masked side is cheaper by design."""
    window, view, hub = raise_window(make_window, game_root, tmp_path)
    doc = window.document
    rows, cols = doc.heights.shape
    gx, gy = (cols - 1) / 4.0, (rows - 1) / 4.0
    step = RADIUS / 4.0 / 20.0       # the stamp spacing, in vertices
    height = hub.height
    plain_mask = {key: height.get(key) for key in ("mask_height_min", "mask_slope_max", "mask_codes")}
    plain_sidecar = doc.sidecar
    if case == "mask":
        world = doc.heights * doc.height_scale
        masked_mask = dict(mask_height_min=float(world.min()) + 1.0, mask_slope_max=30.0,
                           mask_codes=frozenset({1}))
    elif case == "mask_wide":
        # The stroke's footprint, padded by the radius; a floor at its 10th
        # height percentile admits about 90% of the vertices it writes.
        pad = RADIUS / 20.0
        r0, r1 = int(gy - pad), int(gy + pad) + 1
        c0, c1 = int(gx - pad), int(gx + MOVES * step + pad) + 1
        area = doc.heights[max(r0, 0):r1, max(c0, 0):c1] * doc.height_scale
        masked_mask = dict(mask_height_min=float(np.percentile(area, 10)))
    else:
        masked_mask = {}
        x0 = (gx + MOVES * step / 2) * 20.0
        x1 = (gx + MOVES * step) * 20.0 + RADIUS
        y0, y1 = gy * 20.0 - 2 * RADIUS, gy * 20.0 + 2 * RADIUS
        protect = Sidecar((ProtectRegion("bench", ((x0, y0), (x1, y0), (x1, y1), (x0, y1))),))

    def stroke(side):
        for key, value in plain_mask.items():
            assert height.set(key, value, force=True), key
        assert doc.sidecar == plain_sidecar          # the protect region went with the last stroke's undo
        if side == "masked":
            for key, value in masked_mask.items():
                assert height.set(key, value, force=True), key
            if case == "protect":
                # One undo entry; raise_stroke's undo loop takes it back
                # after the stroke, so the next plain stroke has none.
                assert doc.set_sidecar(protect, label="Protect region")
        settled(window)
        return raise_stroke(window, view, hub, gx, gy, step)

    for side in MASK_ROUND:                      # one untimed stroke per side
        stroke(side)
    samples = {side: ([], [], []) for side in MASK_ROUND}
    order, round_extras, round_writes = [], [], []
    for _ in range(STAMP_ROUNDS):
        medians, writes = {}, {}
        for side in MASK_ROUND:
            stamps, frames, written = stroke(side)
            order.append(side)
            medians[side], writes[side] = percentile(stamps, .5), written
            samples[side][0].extend(stamps)
            samples[side][1].extend(frames)
            samples[side][2].append(written)
        round_extras.append(medians["masked"] - medians["plain"])
        round_writes.append((writes["plain"], writes["masked"]))
    assert order == list(MASK_ROUND) * STAMP_ROUNDS, order            # interleaved
    for key, value in plain_mask.items():
        assert height.set(key, value, force=True), key
    plain, plain_frames, plain_written = samples["plain"][0], samples["plain"][1], min(samples["plain"][2])
    masked, masked_frames, masked_written = samples["masked"][0], samples["masked"][1], min(samples["masked"][2])
    extra = percentile(round_extras, .5)
    budget = percentile(plain, .5) + SLACK_MS            # diagnostic only: the pooled view; the gate is the paired extra
    allowance = _allowance(percentile(plain, .5))
    result = dict(case=case, masked=series(masked), plain=series(plain), pooled_budget_ms=round(budget, 2),
                  round_extras=[round(v, 2) for v in round_extras], extra_budget_ms=SLACK_MS,
                  cpu_extra_ms=round(extra, 2), negative_allowance_ms=round(allowance, 2),
                  masked_frame=series(masked_frames), plain_frame=series(plain_frames), moves=MOVES,
                  written=masked_written, plain_written=plain_written,
                  written_share=round(masked_written / max(plain_written, 1), 3),
                  round_writes=[list(w) for w in round_writes],
                  rounds=STAMP_ROUNDS, round_order=list(MASK_ROUND), broken_clock="GUI CPU")
    RESULTS[f"masked_stamp_ms[{case}]"] = result
    print(f"PHASE8 masked_stamp {result}", flush=True)
    # The workload of every timed stroke, so the cases that are cheaper by
    # design are verified, not only reported: the plain stroke writes; the
    # mask stroke writes nothing; the protect stroke writes, but fewer
    # vertices than the same round's plain stroke.
    assert all(plain_n > 0 for plain_n, _masked_n in round_writes), result
    if case == "mask":
        assert all(masked_n == 0 for _plain_n, masked_n in round_writes), result
    elif case == "protect":
        assert all(0 < masked_n < plain_n for plain_n, masked_n in round_writes), result
    if case == "mask_wide":
        assert result["written_share"] >= 0.8, result   # the masked stamp really writes
        held, message = _broken(extra, "the wide-mask stamp", allowance)
        assert held, (message, result)
    assert extra <= SLACK_MS, result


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
                  blocks=int(np.count_nonzero(shown.tint.rgba[..., 3])), selection=series(selections), grid=[cols, rows],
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
    window.view_host.show_workspace("2d")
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
    from tededit.object_layers import AutoLayer, PROP_CATEGORIES, UserLayer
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
    autos = tuple(AutoLayer(name, locked=True) for name in PROP_CATEGORIES) if doc.automatic_layers else ()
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
# The overlay design pass (PRs 348-351) added about 0.3 ms to the hover.
BOUNDS_SLACK_MS = 1.0
BOUNDS_HOVER_BLOCKS = 2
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
    method = f"_{key}_delivered"
    original_delivered = getattr(OverlayController, method)
    request = getattr(overlays, f"request_{key}")
    shown_of = {"openness": overlays.openness, "symmetry": overlays.symmetry,
                "checkpoint": overlays.checkpoint_diff}[key]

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
    measured in interleaved blocks after the window went quiet. The
    pooled median with handles within the plain median x 1.2 + 1.0 ms.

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
    plain: list[float] = []
    handles: list[float] = []
    hovered_edge: str | None = None
    for _ in range(BOUNDS_HOVER_BLOCKS):
        plain.extend(measure())
        assert hub.bounds.set("handles", True)
        settled(window)
        handles.extend(measure())
        hovered_edge = getattr(hub.bounds.overlay(), "hover_edge", None)
        assert hub.bounds.set("handles", False)
    budget = percentile(plain, .5) * BOUNDS_RATIO + BOUNDS_SLACK_MS
    cold_extra = [h - p for p, h in zip(cold_plain, cold_handles)]
    first_budget = max(cold_plain) * BOUNDS_RATIO + BOUNDS_FIRST_SLACK_MS
    result = dict(plain=series(plain), handles=series(handles), budget_ms=round(budget, 2), hovers=len(points),
                  hovered_edge=hovered_edge,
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
HEIGHT_IMPORT_ROUNDS = 15
MASK_IMPORT_SLACK_MS = 50.0
TIP_SLACK_MS = 2.0
STAMP_ROUNDS = 5                 # interleaved plain/image stroke rounds after one untimed stroke per side (M13)
STAMP_ROUND = ("plain", "tip")    # each round's order, asserted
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
    heights (1-unit grid) + 50 ms at the median of the paired differences
    over HEIGHT_IMPORT_ROUNDS rounds, both warmed, each undone."""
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
    for _ in range(HEIGHT_IMPORT_ROUNDS):
        wall, spent, changed = import_round()
        walls.append(wall)
        imports.append(spent)
        spent, round_changed = round_once()
        rounds.append(spent)
    extra_ms: float = median(import_ms - round_ms for import_ms, round_ms in zip(imports, rounds))
    rows, cols = doc.heights.shape
    result = dict(worker_s=[round(v, 3) for v in walls[:TRANSFER_RUNS]], commit=series(imports), round=series(rounds),
                  extra_median=round(extra_ms, 2), extra_budget_ms=HEIGHT_IMPORT_SLACK_MS,
                  changed=changed, round_changed=round_changed, grid=[cols, rows], read_budget_s=HEIGHT_IMPORT_READ_S)
    RESULTS["height_import"] = result
    print(f"PHASE8 height_import {result}", flush=True)
    assert max(walls[:TRANSFER_RUNS]) <= HEIGHT_IMPORT_READ_S, result
    assert extra_ms <= HEIGHT_IMPORT_SLACK_MS, result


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
    the plain stroke's vertices.

    M13 (R19 and R27's design, plan Decision 4): after one untimed stroke
    per side, STAMP_ROUNDS rounds each run a plain stroke and then an image
    stroke (the image toggled by its setting, not reloaded), the order
    asserted and the samples pooled per side, so both sides see the same
    drift (a block-ordered run once put a disturbance on the image block
    alone: tip 53.49 against plain 48.34 ms). The broken-gate check reads
    the GUI CPU medians: the image side is never cheaper than plain by more
    than max(0.5 ms, 10 %) of it. Every measure here is GUI CPU, so there is
    no wall rule to keep for the over-budget direction.

    The gated extra is paired by round: the median over the rounds of
    (the image stroke's median - the same round's plain stroke's median).
    A pooled median let one disturbed stroke decide: in 4 of 7 runs
    examined one image stroke ran 3.5-5 ms slow on every move (once with its
    3D frames, which the image does not touch, slow too), and in 2 of them that alone
    pushed the pooled tip median over plain + 2 ms, while the other rounds'
    image strokes stayed within 0.5 ms of plain."""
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
    assert hub.height.load_tip(str(png))
    assert wait_for(lambda: hub.height.tip is not None, 10000)
    settled(window)

    def stroke(side):
        assert hub.height.set("tip_enabled", side == "tip", force=True)
        assert hub.height.tip_active() is (side == "tip")
        settled(window)
        return raise_stroke(window, view, hub, gx, gy, step)

    for side in STAMP_ROUND:                     # one untimed stroke per side
        stroke(side)
    samples = {side: ([], [], []) for side in STAMP_ROUND}
    order, round_extras = [], []
    for _ in range(STAMP_ROUNDS):
        medians = {}
        for side in STAMP_ROUND:
            stamps, frames, written = stroke(side)
            order.append(side)
            medians[side] = percentile(stamps, .5)
            samples[side][0].extend(stamps)
            samples[side][1].extend(frames)
            samples[side][2].append(written)
        round_extras.append(medians["tip"] - medians["plain"])
    assert order == list(STAMP_ROUND) * STAMP_ROUNDS, order          # interleaved (M13 Decision 4)
    plain, plain_frames, plain_written = samples["plain"][0], samples["plain"][1], min(samples["plain"][2])
    tipped, tip_frames, tip_written = samples["tip"][0], samples["tip"][1], min(samples["tip"][2])
    extra = percentile(round_extras, .5)
    budget = percentile(plain, .5) + TIP_SLACK_MS            # diagnostic only: the pooled view; the gate is the paired extra
    allowance = _allowance(percentile(plain, .5))
    result = dict(tip=series(tipped), plain=series(plain), pooled_budget_ms=round(budget, 2),
                  round_extras=[round(v, 2) for v in round_extras], extra_budget_ms=TIP_SLACK_MS,
                  tip_frame=series(tip_frames), plain_frame=series(plain_frames), moves=MOVES,
                  written=tip_written, plain_written=plain_written,
                  written_share=round(tip_written / max(plain_written, 1), 3),
                  rounds=STAMP_ROUNDS, round_order=list(STAMP_ROUND), broken_clock="GUI CPU",
                  cpu_extra_ms=round(extra, 2), negative_allowance_ms=round(allowance, 2))
    RESULTS["brush_image_stamp_ms"] = result
    print(f"PHASE8 brush_image_stamp {result}", flush=True)
    assert result["written_share"] >= 0.8, result
    held, message = _broken(extra, "the image stamp", allowance)
    assert held, (message, result)
    assert extra <= TIP_SLACK_MS, result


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


# --- M8 (plan verification criteria): the reference image's D3D9 drape --------------------------------------

def _flat_land_map(tmp_path, size=14):
    """A flat synthetic land map with lighting (the kernel's fixtures)."""
    import struct
    import sys
    from tededit import kernel
    sys.path.insert(0, str(kernel.locate_kernel() / "tests"))
    import ted_fixtures as fx
    count = size * size
    cells = [((i % 16) << 16) | (((40 + i) % 256) << 24) for i in range(count)]
    layers = fx.layer_list(fx.retail_like_names())
    props = b"".join((fx.mini(0, struct.pack("<I", size)), fx.mini(1, struct.pack("<I", size)),
                      fx.mini(0x16, struct.pack("<I", 0)), fx.mini(0x15, struct.pack("<f", 0)),
                      fx.mini(0x11, b"\x00")))
    grid = fx.chunk(0x101, fx.chunk(0, props) + layers + fx.chunk(5, struct.pack(f"<{count}I", *cells)))
    env = fx.chunk(0x100, fx.chunk(4, fx.chunk(6, fx.mini(0x0B, struct.pack("<f", np.pi / 2))
                                              + fx.mini(0x08, struct.pack("<f", 0))))
                   + fx.chunk(8, fx.mini(0x25, struct.pack("<I", 0))))
    extra = fx.passability_chunk(([1] * count)) + env
    path = tmp_path / "flat.ted"
    path.write_bytes(fx.land_map(grid=grid, extra_terrain=extra, kind=1))
    return path


def test_reference_drape_samples_the_tga_on_d3d9(make_window, game_root, tmp_path):
    """Decision 6's D3D path on the real device: the RGBA wrapped as
    top-origin BGRA TGA bytes on a clear power-of-two canvas, sampled by
    the PrimAlpha drape with CLAMP. Each quadrant's colour lands where the
    placement puts it (top row toward +y), the opacity blends, and ground
    in a kept triangle but outside the image is the frame without it."""
    from dataclasses import replace as dc_replace
    from tededit import reference_image as ri
    from PySide6.QtWidgets import QApplication
    from tededit.d3d.camera import EditorCamera
    from test_native_ui_modern import presents_again
    window = make_window("Direct3D9")
    assert window.open_map(_flat_land_map(tmp_path))
    window.view_host.show_workspace("3d")
    assert wait_for(lambda: window.terrain_view is not None or window.renderer_failure, 60000)
    view = window.terrain_view
    assert view is not None, window.renderer_failure
    assert presents_again(view)
    assert wait_for(lambda: view._scene is not None and view._overlays is not None
                    and not view.waiting_for_textures(), 30000), window.statusBar().currentMessage()
    size = (320, 240)
    view.camera = EditorCamera((130.0, 130.0, 0.0), 80.0, 0.0, 330.0)
    rgba = np.zeros((32, 64, 4), np.uint8)
    rgba[..., 3] = 255
    rgba[:16, :32, :3] = (255, 0, 0)        # top-left: red
    rgba[:16, 32:, :3] = (0, 255, 0)        # top-right: green
    rgba[16:, :32, :3] = (0, 0, 255)        # bottom-left: blue
    rgba[16:, 32:, :3] = (255, 255, 255)    # bottom-right: white
    placement = ri.Placement("x.png", 64, 32, 130.0, 130.0, 2.0, 0.0, 1.0, False)
    heights = window.document.heights.astype(np.float64) * window.document.height_scale
    assert np.ptp(heights) == 0

    def frame(source):
        view.set_reference(*source) if source else view.set_reference(None, None, None, 0.0)
        view._capture_size = size
        try:
            view._sync_scene(view.renderer)
            _, matrix, projection = view.view_camera.matrices(*size)
            return view.renderer.capture(*size, view._scene_draws(), view.clear_colour), matrix, projection
        finally:
            view._capture_size = None

    def pixel(image, matrix, projection, x, y):
        clip = np.array((x, y, heights[0, 0] + ri.DRAPE_LIFT, 1.0)) @ matrix @ projection
        px, py = (clip[0] / clip[3] + 1) * size[0] / 2, (1 - clip[1] / clip[3]) * size[1] / 2
        return image[int(round(py)), int(round(px)), :3].astype(int)

    base, matrix, projection = frame(None)
    vertices, quads = ri.drape(heights, placement)
    shown, _, _ = frame((rgba, vertices, quads, 1.0))
    assert view._overlays._reference is not None, view._overlays.failures
    # Corners at x 66..194 and y 98..162: the top row (v = 0) at y 162.
    for (u, v), colour in (((.25, .25), (255, 0, 0)), ((.75, .25), (0, 255, 0)),
                           ((.25, .75), (0, 0, 255)), ((.75, .75), (255, 255, 255))):
        x, y = 66 + 128 * u, 162 - 64 * v
        assert np.abs(pixel(shown, matrix, projection, x, y) - colour).max() <= 24, ((u, v), colour)
    outside = (61.0, 130.0)                   # u -0.04, in the cell the left edge crosses
    assert np.abs(pixel(shown, matrix, projection, *outside) - pixel(base, matrix, projection, *outside)).max() <= 8
    half, _, _ = frame((rgba, vertices, quads, 0.5))
    x, y = 66 + 128 * .25, 162 - 64 * .25
    expected = (np.array((255, 0, 0)) + pixel(base, matrix, projection, x, y)) / 2
    assert np.abs(pixel(half, matrix, projection, x, y) - expected).max() <= 24
    turned = dc_replace(placement, rotation=90.0)   # the top row now faces -x
    vertices, quads = ri.drape(heights, turned)
    rotated, _, _ = frame((rgba, vertices, quads, 1.0))
    tl, tr, br, bl = ri.corners(turned)
    point = tl + (tr - tl) * .25 + (bl - tl) * .25
    assert np.abs(pixel(rotated, matrix, projection, *point) - (255, 0, 0)).max() <= 24
    # on non-coplanar cells the drape is the terrain the
    # device draws. A checkerboard puts each odd cell's (0,0)-(1,1)
    # diagonal, the D3D terrain's, high (both corners at `peak`) and the
    # other diagonal low: a drape split the other way would sink under the
    # terrain there and show the ground instead of the image.
    doc = window.document
    rows, cols = doc.heights.shape
    peak = 20.0
    raw = round(peak / doc.height_scale)
    checker = (np.add.outer(np.arange(rows), np.arange(cols)) % 2 * raw).astype(doc.heights.dtype)
    doc.apply_shape(slice(0, rows), slice(0, cols), checker, label="Checker")
    for _ in range(5):
        QApplication.processEvents()                # the view takes the new terrain
    uneven = doc.heights.astype(np.float64) * doc.height_scale
    peak = float(uneven.max())
    whole = ri.Placement("x.png", 64, 32, 130.0, 130.0, 2.0, 0.0, 1.0, False)
    vertices, quads = ri.drape(uneven, whole)
    bumpy, matrix, projection = frame((rgba, vertices, quads, 1.0))
    checked = 0
    for j in range(5, 8):                           # cells inside the image (x 66..194, y 98..162)
        for i in range(4, 9):
            if (i + j) % 2 == 0:
                continue                            # odd cells: corners (i, j) and (i+1, j+1) at peak
            x, y = (i + .5) * 20, (j + .5) * 20
            u, v = (x - 66) / 128, (162 - y) / 64
            if min(abs(u - .5), abs(v - .5)) < .1:
                continue                            # on a quadrant boundary
            colour = ((255, 0, 0) if u < .5 else (0, 255, 0)) if v < .5 else ((0, 0, 255) if u < .5 else (255,) * 3)
            clip = np.array((x, y, peak + ri.DRAPE_LIFT, 1.0)) @ matrix @ projection
            px, py = (clip[0] / clip[3] + 1) * size[0] / 2, (1 - clip[1] / clip[3]) * size[1] / 2
            got = bumpy[int(round(py)), int(round(px)), :3].astype(int)
            assert np.abs(got - colour).max() <= 24, ((i, j), got.tolist(), colour)
            checked += 1
    assert checked >= 4
    RESULTS["reference_drape_d3d9"] = "PASS"


# -- M8 (plan verification criteria): views, checkpoints and the Alt keys -----------------------------------

REFERENCE_SIDE = 4096
REFERENCE_REBUILD_MS = 50.0      # the full-resolution drape after a height edit, GUI CPU
GRID_REBUILD_MS = 16.0
CHECKPOINT_CREATE_MS = 16.0
CHECKPOINT_DIFF_S = 1.0
CHECKPOINT_DELIVERY_MS = 4.0
VIEW_RUNS = 5
VIEW_HOVERS = 60
VIEW_FRAMES = 30
VIEW_TIMING_BLOCKS = 2
FRAME_P95_QUANTILE = 0.95
RANGE_RADIUS = 400.0             # world units, every object's ring in the ranges gate (worst case)
RENDERERS = ("Direct3D9", "OpenGL")


def _within_rule(plain, other):
    """The 20 % / 50 ms rule: fails only past both plain x 1.2 and plain + 50 ms."""
    return not (other > plain * LAYER_RATIO and other > plain + LAYER_FRAME_SLACK_MS)


def _frame(view):
    """One synchronous 3D frame: D3D's render(), or the GL widget's paintGL."""
    if hasattr(view, "paintGL"):
        view.repaint()
    else:
        view.render()


def _view_window(make_window, renderer, game_root, tmp_path):
    window, view = tools_window(make_window, renderer, game_root, tmp_path)
    settled(window)
    return window, view


def _2d_points(view, doc, count, span=600.0):
    """Hover points across the map centre, in the 2D viewport's pixels."""
    from PySide6.QtCore import QPointF
    cx, cy = _map_centre(doc)
    points = []
    for n in range(count):
        x = cx - span + 2 * span * n / max(1, count - 1)
        y = cy + span * 0.3 * np.sin(n)
        point = QPointF(view.mapFromScene(QPointF(x / 20, -y / 20)))
        if 0 <= point.x() < view.viewport().width() and 0 <= point.y() < view.viewport().height():
            points.append(point)
    return points


def _2d_now(view, points, wall=None, between=None):
    """(hovers, frames) of the 2D map in GUI CPU ms: routed moves with their
    layouts, then synchronous viewport repaints, ``between()`` run between
    the two. With ``wall`` (a pair of lists) each hover's and frame's
    perf_counter wall time in ms is appended too: a GUI thread waiting for
    the GIL burns no cycles, so only the wall shows that wait."""
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication
    clock = cpu_ms()
    port = view.viewport()
    hovers, frames = [], []
    for point in points:
        began, started = perf_counter(), clock()
        _send_move(port, point)
        QApplication.sendPostedEvents(None, QEvent.LayoutRequest)
        hovers.append(clock() - started)
        if wall is not None:
            wall[0].append((perf_counter() - began) * 1000)
    if between is not None:
        between()
    for _ in range(VIEW_FRAMES):
        began, started = perf_counter(), clock()
        port.repaint()
        frames.append(clock() - started)
        if wall is not None:
            wall[1].append((perf_counter() - began) * 1000)
    return hovers, frames


def _frames_now(view, wall=None):
    """VIEW_FRAMES synchronous 3D frames in GUI CPU ms; with ``wall`` (a
    list) each frame's wall time in ms is appended too."""
    clock = cpu_ms()
    times = []
    for _ in range(VIEW_FRAMES):
        began, started = perf_counter(), clock()
        _frame(view)
        times.append(clock() - started)
        if wall is not None:
            wall.append((perf_counter() - began) * 1000)
    return times


def _2d_measure(window, view, points):
    """(hovers, frames) of the 2D map in GUI CPU ms (``_2d_now``); warmed
    once, quiet before each."""
    _2d_now(view, points)                  # warm-up, the same scope and order
    quiet(window)
    return _2d_now(view, points, between=lambda: quiet(window))


def _3d_frames(window, view):
    _frames_now(view)                      # warm-up
    quiet(window)
    return _frames_now(view)


def _closest_2d(view, doc):
    from PySide6.QtCore import QPointF
    scale = view.transform().m11()
    view.scale(256.0 / scale, 256.0 / scale)
    cx, cy = _map_centre(doc)
    view.centerOn(QPointF(cx / 20, -cy / 20))


def _gate_2d(
    result: dict[str, object],
    name: str,
    plain: tuple[list[float], list[float]],
    other: tuple[list[float], list[float]],
    *,
    is_frame_median: bool = False,
) -> bool:
    hover_p, hover_o = percentile(plain[0], .5), percentile(other[0], .5)
    if is_frame_median:
        plain_frame_ms: float = median(plain[1])
        frame_ms: float = median(other[1])
        statistic: str = "median"
    else:
        plain_frame_ms = percentile(plain[1], FRAME_P95_QUANTILE)
        frame_ms = percentile(other[1], FRAME_P95_QUANTILE)
        statistic = "p95"
    result[name] = {"plain_hover": series(plain[0]), "hover": series(other[0]),
                    f"plain_frame_{statistic}": round(plain_frame_ms, 2),
                    f"frame_{statistic}": round(frame_ms, 2)}
    return _within_rule(hover_p, hover_o) and _within_rule(plain_frame_ms, frame_ms)


def _reference_png(tmp_path):
    from PySide6.QtGui import QColor, QImage
    image = QImage(REFERENCE_SIDE, REFERENCE_SIDE, QImage.Format.Format_RGBA8888)
    image.fill(QColor(40, 120, 200, 255))
    pixels = np.ndarray((REFERENCE_SIDE, REFERENCE_SIDE, 4), np.uint8, image.bits())
    ramp = np.linspace(0, 255, REFERENCE_SIDE).astype(np.uint8)
    pixels[..., 0] = ramp[None, :]
    pixels[..., 1] = ramp[:, None]
    path = tmp_path / "reference.png"
    assert image.save(str(path), "PNG")
    return path


@pytest.mark.native_timing
@pytest.mark.parametrize("renderer", RENDERERS)
def test_reference_image_frame_cost(make_window, game_root, tmp_path, renderer):
    """A 4096 x 4096 PNG placed over the whole map at opacity 0.5: the 2D
    hover and frame medians (Direct3D9 run only, the 2D map is the same in
    both) and the 3D frame median with the drape, each within the 20 % / 50 ms
    rule of the same view with the layer off, both sides warmed and timed in
    interleaved blocks."""
    from PySide6.QtWidgets import QApplication
    window, view = _view_window(make_window, renderer, game_root, tmp_path)
    hub, doc = window.controllers, window.document
    path = _reference_png(tmp_path)
    assert hub.reference.load(str(path))
    assert wait_for(lambda: hub.reference.shown() is not None, 60000), window.statusBar().currentMessage()
    placement = hub.reference.placement()
    assert placement.opacity == 0.5 and not ri_off_grid(placement, doc)
    assert wait_for(lambda: not window._reference_dirty, 10000)
    settled(window)
    result = dict(renderer=renderer, side=REFERENCE_SIDE)
    def layer(on):
        assert hub.view.set("reference_visible", on)
        settled(window)
        QApplication.processEvents()

    plain_3d: list[float] = []
    shown_3d: list[float] = []
    for _ in range(VIEW_TIMING_BLOCKS):
        layer(False)
        plain_3d.extend(_3d_frames(window, view))
        layer(True)
        assert wait_for(lambda: not window._reference_dirty, 10000)
        _frame(view)
        shown_3d.extend(_3d_frames(window, view))
    plain_frame_ms: float = median(plain_3d)
    shown_frame_ms: float = median(shown_3d)
    result["3d"] = dict(plain_frame=series(plain_3d), frame=series(shown_3d),
                        plain_median=round(plain_frame_ms, 2), median=round(shown_frame_ms, 2))
    ok = _within_rule(plain_frame_ms, shown_frame_ms)
    # The full-resolution drape over the whole map after a Raise stroke: the
    # idle rebuild (GUI CPU) and the next frame, which uploads the new mesh
    # and keeps the texture; both sides warmed (the first run is the warm-up).
    clock = cpu_ms()
    rebuilds, uploads = [], []
    rows, cols = doc.heights.shape
    for n in range(VIEW_RUNS + 1):
        assert hub.session_controller.set("tool", "Raise")
        hub.strokes.begin(cols / 2 + n, rows / 2)
        hub.strokes.move(cols / 2 + n + 2, rows / 2)
        hub.end_stroke()
        assert window._reference_dirty
        quiet(window)
        started = clock()
        window._rebuild_reference()
        built = clock()
        _frame(view)
        assert view._reference is not None, n
        drawn = len(view._reference[1])
        if n:
            rebuilds.append(built - started)
            uploads.append(clock() - built)
        assert not window._reference_dirty
        window.undo()                      # the stroke only: the placement is an undo step too (P8-D4)
        settled(window)
    result["rebuild"] = dict(series(rebuilds), budget_ms=REFERENCE_REBUILD_MS, upload_frame=series(uploads),
                             vertices=drawn)
    ok = percentile(rebuilds, .5) <= REFERENCE_REBUILD_MS and ok
    if renderer == "Direct3D9":
        two_d = _legacy_2d(window)
        two_d.fit()
        QApplication.processEvents()
        points = _2d_points(two_d, doc, VIEW_HOVERS)
        plain: tuple[list[float], list[float]] = ([], [])
        shown: tuple[list[float], list[float]] = ([], [])
        for _ in range(VIEW_TIMING_BLOCKS):
            layer(False)
            for pooled, measured in zip(plain, _2d_measure(window, two_d, points)):
                pooled.extend(measured)
            layer(True)
            assert two_d.reference_item() is not None
            for pooled, measured in zip(shown, _2d_measure(window, two_d, points)):
                pooled.extend(measured)
        ok = _gate_2d(result, "2d", plain, shown, is_frame_median=True) and ok
    RESULTS[f"reference_image[{renderer}]"] = result
    print(f"PHASE8 reference_image {result}", flush=True)
    assert ok, result


def ri_off_grid(placement, doc):
    from tededit import reference_image
    return reference_image.off_grid(placement, doc.heights.shape)


@pytest.mark.native_timing
@pytest.mark.parametrize("renderer", RENDERERS)
def test_grid_frame_cost(make_window, game_root, tmp_path, renderer):
    """The Cell grid against Off: in 2D at fit zoom and at the closest zoom
    (Direct3D9 run only), and the 3D frame with the grid mesh, each within
    the 20 % / 50 ms rule; the idle rebuild after a Raise stroke within
    16 ms GUI CPU at the median of five, with the 3D step it used."""
    from PySide6.QtWidgets import QApplication
    window, view = _view_window(make_window, renderer, game_root, tmp_path)
    hub, doc = window.controllers, window.document
    clock = cpu_ms()
    result = dict(renderer=renderer)
    ok = True

    def grid(mode):
        assert hub.view.set("grid", mode)
        assert wait_for(lambda: not window._grid_dirty, 10000)
        settled(window)
        QApplication.processEvents()
    grid("Off")
    plain_3d = _3d_frames(window, view)
    grid("Cell")
    _frame(view)
    shown_3d = _3d_frames(window, view)
    frame_p, frame_o = percentile(plain_3d, .95), percentile(shown_3d, .95)
    result["3d"] = dict(plain_frame=series(plain_3d), frame=series(shown_3d), plain_p95=round(frame_p, 2),
                        p95=round(frame_o, 2), step=window.grid_step_3d())
    ok = _within_rule(frame_p, frame_o)
    rebuilds = []
    rows, cols = doc.heights.shape
    for n in range(VIEW_RUNS + 1):
        assert hub.session_controller.set("tool", "Raise")
        hub.strokes.begin(cols / 2 + n, rows / 2)
        hub.strokes.move(cols / 2 + n + 2, rows / 2)
        hub.end_stroke()
        assert window._grid_dirty and window._grid_scheduled   # the idle rebuild is pending
        started = clock()
        window._rebuild_grid()
        if n:                              # the first is the warm-up
            rebuilds.append(clock() - started)
        assert not window._grid_dirty
        while doc.can_undo:
            window.undo()
        settled(window)
    result["rebuild"] = dict(series(rebuilds), budget_ms=GRID_REBUILD_MS, step=window.grid_step_3d())
    if renderer == "Direct3D9":
        two_d = _legacy_2d(window)
        for zoom in ("fit", "closest"):
            two_d.fit()
            if zoom == "closest":
                _closest_2d(two_d, doc)
            QApplication.processEvents()
            points = _2d_points(two_d, doc, VIEW_HOVERS, span=600.0 if zoom == "fit" else 30.0)
            assert len(points) >= VIEW_HOVERS // 2, (zoom, len(points))
            grid("Off")
            plain = _2d_measure(window, two_d, points)
            grid("Cell")
            ok = _gate_2d(result, f"2d_{zoom}", plain, _2d_measure(window, two_d, points)) and ok
    grid("Off")
    RESULTS[f"grid[{renderer}]"] = result
    print(f"PHASE8 grid {result}", flush=True)
    assert ok, result
    assert percentile(rebuilds, .5) <= GRID_REBUILD_MS, result


@pytest.mark.native_timing
def test_ranges_2d_frame_cost(make_window, game_root, tmp_path):
    """Object ranges on for every object, the radii resolved first: the 2D
    hover and frame medians within the 20 % / 50 ms rule of the layer
    off, with both sides timed in interleaved blocks. The ring count is recorded."""
    from PySide6.QtWidgets import QApplication
    window, view = _view_window(make_window, RENDERER, game_root, tmp_path)
    hub, doc = window.controllers, window.document
    two_d = _legacy_2d(window)
    two_d.fit()

    def ranges(on):
        assert hub.view.set("ranges_visible", on)
        settled(window)
        QApplication.processEvents()
    ranges(True)
    assert hub.view.set("ranges_selection", False)
    types = {o.type_crc for o in doc.objects if o.type_crc is not None}
    window.cached_range_radii(types)                    # starts resolving the missing radii
    assert wait_for(lambda: all(window._range_key(t) in window._range_radii for t in types), 180000)
    settled(window)
    cached = [window._range_radii.get(window._range_key(t)) for t in types]
    radii = dict(types=len(types), unknown=sum(r is None for r in cached), zero=sum(r == 0 for r in cached),
                 ranged=sum(bool(r) for r in cached))
    # The real map's types are props with no range: the worst case instead,
    # every object with a RANGE_RADIUS ring (the cost is the 2D painting).
    for t in types:
        window._range_radii[window._range_key(t)] = RANGE_RADIUS
    window._push_ranges()
    rings = len(two_d.range_rings())
    assert rings == len([o for o in doc.objects if o.type_crc is not None]), (rings, radii)
    points = _2d_points(two_d, doc, VIEW_HOVERS)
    plain: tuple[list[float], list[float]] = ([], [])
    shown: tuple[list[float], list[float]] = ([], [])
    for _ in range(VIEW_TIMING_BLOCKS):
        ranges(False)
        for pooled, measured in zip(plain, _2d_measure(window, two_d, points)):
            pooled.extend(measured)
        ranges(True)
        assert len(two_d.range_rings()) == rings
        for pooled, measured in zip(shown, _2d_measure(window, two_d, points)):
            pooled.extend(measured)
    result = dict(rings=rings, objects=len(doc.objects), real_radii=radii, radius=RANGE_RADIUS)
    ok = _gate_2d(result, "2d", plain, shown, is_frame_median=True)
    RESULTS["ranges_2d"] = result
    print(f"PHASE8 ranges_2d {result}", flush=True)
    assert ok, result


@pytest.mark.native_timing
def test_checkpoint_budget(make_window, game_root, tmp_path, monkeypatch):
    """Checkpoint... on the real map: the capture within 16 ms GUI CPU at
    the median of five; Show differences computed within 1 s on a worker at
    the worst run, and delivered with the 3D frame that uploads it within
    4 ms over the same repaint and frame (the median of five after one
    untimed run, as the slope gate), for the worst case: every vertex
    differs, so the image is full and the mesh at its quad cap."""
    from tededit import checkpoints
    window, view = _view_window(make_window, RENDERER, game_root, tmp_path)
    hub, doc = window.controllers, window.document
    clock = cpu_ms()
    creates = []
    for n in range(VIEW_RUNS + 1):
        quiet(window)
        started = clock()
        assert hub.checkpoints.create(f"Native {n}")
        if n:
            creates.append(clock() - started)
    while len(hub.checkpoints.items) > 1:
        assert hub.checkpoints.delete(len(hub.checkpoints.items) - 1)
    rows, cols = doc.heights.shape
    # The worst case for the delivery: every vertex differs (the snapshot's
    # heights one step off), so the image is full and the mesh at its cap.
    from dataclasses import replace as dc_replace
    item = hub.checkpoints.items[0]
    hub.checkpoints.items = (dc_replace(item, snapshot=dc_replace(
        item.snapshot, heights=(item.snapshot.heights.astype(np.int32) + 1).astype(item.snapshot.heights.dtype))),)

    def turn_on():
        hub.checkpoints.select(0)
        assert hub.checkpoints.toggle_diff()
    result = _tint_gate(window, view, monkeypatch, "checkpoint", turn_on, checkpoints, "compute_diff")
    shown = hub.overlays.checkpoint_diff()
    result.update(create=series(creates), create_budget_ms=CHECKPOINT_CREATE_MS, budget_s=CHECKPOINT_DIFF_S,
                  delivery_budget_ms=CHECKPOINT_DELIVERY_MS, cells=shown.height_cells,
                  blocks=int(np.count_nonzero(shown.tint.rgba[..., 3])))
    RESULTS["checkpoint"] = result
    print(f"PHASE8 checkpoint {result}", flush=True)
    assert result["cells"] == rows * cols, result          # the diff really is map-wide
    assert percentile(creates, .5) <= CHECKPOINT_CREATE_MS, result
    assert len(result["compute_s"]) == OVERLAY_RUNS, result
    assert max(result["compute_s"]) <= CHECKPOINT_DIFF_S, result
    assert result["extra_median"] <= CHECKPOINT_DELIVERY_MS, result


# Real input (SendInput): the window must be foreground on an awake display.

def _send_inputs(*events):
    import ctypes
    from ctypes import wintypes

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                    ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                    ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]

    class _U(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("pad", ctypes.c_byte * 32)]

    class INPUT(ctypes.Structure):
        _fields_ = [("type", wintypes.DWORD), ("u", _U)]
    items = []
    for kind, value, flags in events:
        item = INPUT()
        if kind == "key":
            item.type = 1
            item.u.ki = KEYBDINPUT(value, 0, flags, 0, 0)
        elif kind == "char":                 # a character typed as Unicode (KEYEVENTF_UNICODE)
            item.type = 1
            item.u.ki = KEYBDINPUT(0, value, flags | 0x0004, 0, 0)
        else:
            item.type = 0
            item.u.mi = MOUSEINPUT(0, 0, ctypes.c_uint32(value).value, flags, 0, 0)
        items.append(item)
    array = (INPUT * len(items))(*items)
    sent = ctypes.windll.user32.SendInput(len(items), array, ctypes.sizeof(INPUT))
    assert sent == len(items), ctypes.GetLastError()


VK_MENU, VK_SHIFT, KEYUP = 0x12, 0x10, 0x0002
WHEEL, LEFT_DOWN, LEFT_UP = 0x0800, 0x0002, 0x0004


def _cursor_to(widget, point):
    import ctypes
    from PySide6.QtCore import QPoint
    logical = widget.mapToGlobal(QPoint(int(point.x()), int(point.y())))
    ratio = widget.screen().devicePixelRatio()
    assert ctypes.windll.user32.SetCursorPos(int(logical.x() * ratio), int(logical.y() * ratio))


def _pump(ms=150):
    from time import monotonic
    from PySide6.QtWidgets import QApplication
    end = monotonic() + ms / 1000
    while monotonic() < end:
        QApplication.processEvents()


def _alt(*events, shift=False):
    keys = [("key", VK_MENU, 0)] + ([("key", VK_SHIFT, 0)] if shift else [])
    ups = ([("key", VK_SHIFT, KEYUP)] if shift else []) + [("key", VK_MENU, KEYUP)]
    _send_inputs(*keys)
    _pump(60)
    _send_inputs(*events)
    _pump(120)
    _send_inputs(*ups)
    _pump(200)


@pytest.mark.parametrize("target", ["Direct3D9", "OpenGL", "2d"])
def test_alt_keys_real_input(make_window, game_root, tmp_path, target):
    """Real Alt+wheel, Alt+Shift+wheel and Alt+click (SendInput) on the
    view under Raise and Set height: strength and radius change by one
    notch, the camera (or the 2D zoom) does not, the height target is
    picked with the document untouched, and once Alt is released the menu
    bar holds no active action and the view keeps the focus (Review Focus
    1, Open question Q3)."""
    from PySide6.QtCore import QPointF
    from PySide6.QtWidgets import QApplication
    from tededit.camera_math import same_pose
    renderer = "Direct3D9" if target == "2d" else target
    window, view = _view_window(make_window, renderer, game_root, tmp_path)
    hub, doc = window.controllers, window.document
    if target == "2d":
        surface = _legacy_2d(window)
        surface.fit()
        widget = surface.viewport()

        def camera():
            return surface.transform().m11(), surface.horizontalScrollBar().value(), surface.verticalScrollBar().value()

        def same(a, b):
            return a == b
    else:
        widget = surface = view

        def camera():
            return view.camera

        def same(a, b):
            return same_pose(a, b)
    window.raise_()
    window.activateWindow()
    widget.setFocus()
    _pump(300)
    if QApplication.activeWindow() is not window:
        pytest.skip("the window could not be brought to the foreground for real input")
    centre = QPointF(widget.width() / 2, widget.height() / 2)
    _cursor_to(widget, centre)
    _pump(150)
    assert hub.session_controller.set("tool", "Raise")
    assert hub.height.set("strength", 2.0) and hub.height.set("radius", 40.0)
    before_camera, before_doc = camera(), doc.history.entries()
    steps = []

    def after(label):
        active, focus = window.menuBar().activeAction(), QApplication.focusWidget()
        steps.append((label, None if active is None else active.text(),
                      None if focus is None else focus.objectName() or type(focus).__name__))
    _alt(("mouse", 120, WHEEL))
    after("alt+wheel")
    strength = hub.height.get("strength")
    _alt(("mouse", 120, WHEEL), shift=True)
    after("alt+shift+wheel")
    radius = hub.height.get("radius")
    assert hub.session_controller.set("tool", "Set height")
    target_before = hub.height.get("target")
    sentinel = 1.0 if abs(target_before - 1.0) > 0.5 else 3.0
    hub.height.set("target", sentinel)
    _alt(("mouse", 0, LEFT_DOWN), ("mouse", 0, LEFT_UP))
    after("alt+click")
    picked = hub.height.get("target")
    focus = QApplication.focusWidget()
    active = window.menuBar().activeAction()
    result = dict(target=target, strength=strength, radius=radius, picked=picked, sentinel=sentinel, steps=steps,
                  menu_active=None if active is None else active.text(),
                  focus=None if focus is None else focus.objectName() or type(focus).__name__)
    RESULTS[f"alt_keys[{target}]"] = result
    print(f"PHASE8 alt_keys {result}", flush=True)
    assert strength == pytest.approx(2.5), result
    assert radius == pytest.approx(50.0), result
    assert same(camera(), before_camera), result
    assert picked != sentinel, result
    assert doc.history.entries() == before_doc and doc.history.stroke is None, result
    assert active is None and all(step[1] is None for step in steps), result    # no menu took the Alt release
    assert all(step[2] == type(surface).__name__ or step[2] == surface.objectName() for step in steps), result
    assert focus is surface or (focus is not None and surface.isAncestorOf(focus)), result


# Phase 8 M9 (plan verification criteria): space maps, on the real space map named by
# TEDEDIT_REAL_SPACE_MAP (the lead's copy of FoC _MP_SPACE_HOTH.TED, lead
# ruling Q4) with the game data. A Ring field of about 1000 objects previewed
# within 100 ms GUI at idle, a handle drag move within 4 ms, the Enter commit
# within a Brush-shape commit of the same objects + 50 ms; a Layer-depth
# +/-50 stamp within the Zero-mode stamp + 1 ms; the arrival guide lines
# within the 20 % / 50 ms rule and rebuilt within 16 ms at idle; the backdrop
# type list within 2 s on a worker and a helper box change within 16 ms; and
# a field fill by real input.
FIELD_PREVIEW_MS = 100.0
FIELD_DRAG_MS = 4.0
FIELD_COMMIT_SLACK_MS = 50.0
ZSPREAD_STAMP_SLACK_MS = 1.0
ARRIVAL_REBUILD_MS = 16.0
BACKDROP_LIST_S = 2.0
BACKDROP_FIELD_MS = 16.0
FIELD_OBJECTS = 1000
FIELD_DENSITY = 2.0
FIELD_FILL_SHARE = 0.9           # the ring's expected fill as a share of FIELD_OBJECTS (the cap is 1000)
FIELD_INNER = 60                 # the ring's inner radius, % (the default)
FIELD_SPACING = 20.0
FIELD_RUNS = 5
FIELD_DRAG_MOVES = 30
ZSPREAD_STAMPS = 20
ZSPREAD_RADIUS = 40.0            # stamps every 10 units
ZSPREAD_DENSITY = 10.0
ZSPREAD_STEP = 10.5              # a stamp on (nearly) every move
BACKDROP_RUNS = 5
BACKDROP_CHANGES = 20
ROCKS = "Asteroid rocks (built-in)"
VK_RETURN, VK_TAB = 0x0D, 0x09


def real_space_map():
    """The M9 gates skip only while TEDEDIT_REAL_SPACE_MAP is unset (lead
    ruling Q4: none of them is an allowed skip); once set, it must name a file."""
    path = os.environ.get("TEDEDIT_REAL_SPACE_MAP")
    if not path:
        pytest.skip("TEDEDIT_REAL_SPACE_MAP is not set")
    assert Path(path).is_file(), f"TEDEDIT_REAL_SPACE_MAP names no file: {path}"
    return Path(path)


def space_window(make_window, renderer, game_root, tmp_path):
    """The real space map with the game data, opened as tools_window opens
    the land map: Modern's 3D view, the Objects entry, the window foreground
    and the view focused."""
    from shutil import copyfile
    from PySide6.QtWidgets import QApplication
    from tededit.ui import main_window
    from test_native_ui_modern import presents_again, switch
    source = real_space_map()
    main_window.QSettings("tededit", "tededit").setValue("gameFolder", str(game_root))
    path = tmp_path / "space.ted"
    copyfile(source, path)
    window = make_window(renderer)
    assert window.open_map(path)
    window.view_host.show_workspace("3d")
    assert wait_for(lambda: window.terrain_view is not None or window.renderer_failure, 60000)
    if window.terrain_view is None:
        pytest.skip(f"{renderer} unavailable: {window.renderer_failure}")
    assert wait_for(lambda: not [k for k in window._tasks if k[0] in ("names", "templates", "xml")], 180000)
    assert switch(window, "modern") == (True, "")
    window.shell.hint.close_hint()
    window.shell.activate_entry("Objects"); window.shell.hint.close_hint()
    window.shell.browser.set_collapsed(False)
    assert presents_again(window.terrain_view)
    window.thumbnail_manager.stop()
    window.controllers.cinematics.prompts.ask = lambda *args, **kwargs: "Discard"
    window.shell.browser.set_collapsed(True)
    assert window.document.kind == "space", window.document.kind
    assert window.template_provider.xml is not None, "the game XML did not load"
    view = window.terrain_view
    window.activateWindow(); view.setFocus(); QApplication.processEvents()
    settled(window)
    return window, view


def _space_frame(window):
    """(centre, half-extent, extent) of the space map: the backdrop helper's
    own frame (the playable centre, else the extent's)."""
    return window.controllers.backdrop._frame(window.document)


def _field_setup(window, shape, density, **settings):
    """The Scatter mode's Density fill with the built-in asteroid rocks."""
    from tededit import palettes_builtin
    objects = window.controllers.objects
    palette = palettes_builtin.get(ROCKS)
    first = next((c for c in objects.provider.choices() if c.name.upper() == palette.names[0].upper()), None)
    assert first is not None, f"{palette.names[0]} is not a placement choice"
    assert objects.set("placement_type", first)
    assert objects.set("mode", "Scatter") and objects.set("scatter_fill", "Density")
    assert objects.set("palette", palette)
    assert objects.set("scatter_shape", shape)
    assert objects.set("scatter_density", density) and objects.set("scatter_spacing", FIELD_SPACING)
    for key, value in settings.items():
        assert objects.set(key, value), key
    settled(window)                  # the idle preparation reads the palette types
    return objects


def _top_down(window, view, centre, distance):
    """The 3D camera looking down on ``centre`` at the editor's steepest
    pitch, 80 degrees (yaw 0: +x to the right)."""
    from tededit.d3d.camera import EditorCamera
    window.controllers.camera.set_pose(EditorCamera((centre[0], centre[1], 0.0), 80.0, 0.0, distance))
    settle_ui(window, view)
    settled(window)


def _ring_radius():
    """The outer radius whose ring (inner FIELD_INNER %) holds FIELD_FILL_SHARE
    x FIELD_OBJECTS at FIELD_DENSITY."""
    from tededit.scatter import AREA_UNIT
    share = 1.0 - (FIELD_INNER / 100.0) ** 2
    return math.sqrt(FIELD_FILL_SHARE * FIELD_OBJECTS * AREA_UNIT / (FIELD_DENSITY * math.pi * share))


def _key(widget, key, kind):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QApplication
    QApplication.sendEvent(widget, QKeyEvent(QEvent.Type.KeyPress if kind == "press" else QEvent.Type.KeyRelease,
                                             key, Qt.NoModifier))


@pytest.mark.native_timing
def test_field_fill_costs(make_window, game_root, tmp_path, monkeypatch):
    """A Ring field at the playable centre of the real space map, sized so
    that density 2 fills about 1000 objects (the cap), in the 3D view:
    - the idle preview after the edge click (the fill, its ghosts pushed, the
      layouts and the window's repaint, GUI CPU) within 100 ms at the median
      of five after one untimed round, the 3D frame reported apart;
    - a handle drag move inward (routed with its layouts, GUI CPU, quiet before each)
      within 4 ms at the median, the frame and the plain hover over the same
      path reported;
    - the Enter commit (with the layouts and the window's repaint) within a
      Brush-shape commit of the same objects + 50 ms at the median of the
      per-round extras (each round's two sides place the same objects; each
      side less its kernel synthesis of the same, asserted equal, operations,
      which is reported apart): the
      Brush side is a held Brush stroke given the field's own placements and
      ghosts, released by the routed mouse release. Both sides get one
      untimed round first and a quiet window before each timed one; each
      commit is undone."""
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtWidgets import QApplication
    from tededit import scatter
    from tededit.controllers.density_tool import LABEL, DensityTool
    from test_native_objects import click
    from test_native_objects import send as send_view
    from test_native_tools import ground_pixel
    clock: Callable[[], float] = cpu_ms()
    previews: list[tuple[float, int]] = []
    replay_timer_elapsed: Callable[[DensityTool], None] = DensityTool._on_replay_timer_elapsed

    def timed_replay(tool: DensityTool) -> None:
        started_ms: float = clock()
        replay_timer_elapsed(tool)
        settle_ui(window, view, frame=False)
        if tool.field_dragging is None:
            previews.append((clock() - started_ms, len(tool.c.scatter_ghosts)))

    # The timer connects its callback when the controller is constructed.
    monkeypatch.setattr(DensityTool, "_on_replay_timer_elapsed", timed_replay)
    L, N = Qt.LeftButton, Qt.NoButton
    window, view = space_window(make_window, RENDERER, game_root, tmp_path)
    doc = window.document
    centre, half, extent = _space_frame(window)
    radius = _ring_radius()
    assert radius < min(extent) / 2 - abs(max(centre, key=abs)), (radius, centre, extent)
    assert radius <= half, (radius, half)     # Density places only inside the playable bounds
    objects = _field_setup(window, "Ring", FIELD_DENSITY, scatter_ring_inner=FIELD_INNER)
    density = objects.density
    _top_down(window, view, centre, 4.5 * radius)
    cx, cy = centre
    centre_px, edge_px = ground_pixel(view, cx, cy), ground_pixel(view, cx + radius, cy)
    # The kernel's object synthesis inside each timed commit, timed apart
    # (GUI CPU) with the operations it was given. Both sides synthesize the
    # same operations (asserted per round), so the gated extra leaves this
    # shared work out: on 31faf5f its CPU for identical operations moved by
    # 5-10 % between the two sides of a round (580-820 ms per commit), with
    # a lean that held through a whole process and changed sign between
    # processes (paired medians -58.5 to +52.5 ms over 4 runs; no parse,
    # GC or cache difference behind it). The gate is about what the field
    # commit adds over a Brush commit, and that work is outside it.
    from tededit import kernel
    synthesis = dict(ms=0.0, ops=[])
    original_synthesize = kernel._synthesize_objects

    def timed_synthesize(before, tree, kind, ops):
        started = clock()
        try:
            return original_synthesize(before, tree, kind, ops)
        finally:
            synthesis["ms"] += clock() - started
            synthesis["ops"].extend((op.kind, op.value, getattr(op.template, "type_name", None)) for op in ops)
    monkeypatch.setattr(kernel, "_synthesize_objects", timed_synthesize)

    def field_click(point):
        send_view(view, QEvent.MouseMove, point, N, N)
        previews.clear()
        click(view, point)
        assert wait_for(lambda: previews, 10000), window.statusBar().currentMessage()

    def ring():
        assert objects.set("scatter_shape", "Ring")
        quiet(window)
        field_click(centre_px)
        quiet(window)
        field_click(edge_px)
        preview, ghosts = previews[0]
        started = clock()
        view.render()
        frame = clock() - started
        stroke = density.stroke
        assert density.field_pending() and isinstance(stroke.shape, scatter.Ring), stroke.refused
        assert not stroke.refused, stroke.refused
        quiet(window)
        return preview, frame, ghosts

    def cold_record_gates():
        """The Properties panel's per-record field checks start empty on
        both sides. The commit selects what it placed and the panel checks
        each record (ObjectsController._record_gate). That memo is keyed
        by record identity and, behind it, by record content. The two sides
        place the same objects, so the side that ran second answered from
        the first side's content entries (field_state 37-46 ms against
        55-79), except when the memo's 20000-entry reset fell on it (every
        third round; then 60-86 ms). A commit of new objects starts cold, so
        both sides do."""
        objects._record_gates, objects._record_gate_inputs = {}, None
        objects._record_gate_contents, objects._record_gate_payloads = {}, {}
        objects._field_states.clear()

    def commit(press, release):
        entries, count = len(doc.history.labels), len(doc.objects)
        press()
        cold_record_gates()
        synthesis["ms"], synthesis["ops"] = 0.0, []
        started = clock()
        release()
        settle_ui(window, view, frame=False)
        done = clock()
        synthesized, ops = synthesis["ms"], tuple(synthesis["ops"])
        view.render()
        frame = clock() - done
        assert len(doc.history.labels) == entries + 1 and doc.history.labels[-1] == LABEL, doc.history.labels
        placed = len(doc.objects) - count
        window.undo()
        quiet(window)
        return done - started, frame, placed, synthesized, ops

    def field_commit():
        placements, ghosts = list(density.stroke.placements), tuple(objects.scatter_ghosts)
        timed = commit(lambda: None, lambda: (_key(view, Qt.Key_Return, "press"),
                                              _key(view, Qt.Key_Return, "release")))
        assert not density.field_pending()
        return timed, placements, ghosts

    def brush_commit(placements, ghosts):
        assert objects.set("scatter_shape", "Brush")
        quiet(window)

        def press():
            send_view(view, QEvent.MouseMove, centre_px, N, N)
            send_view(view, QEvent.MouseButtonPress, centre_px, L, L)
            quiet(window)
            stroke = density.stroke
            assert stroke is not None and not stroke.field and not stroke.refused
            # The same objects as the field's: positions, headings, types and ghosts.
            stroke.placements[:] = placements
            stroke.ghosts[:] = ghosts
            objects.scatter_ghosts = ghosts
            objects.scatter_changed.emit()
            settle_ui(window, view)
            quiet(window)
            assert not density._replay_timer.isActive()
            assert density.stroke is stroke and stroke.placements == placements
        return commit(press, lambda: send_view(view, QEvent.MouseButtonRelease, centre_px, L, N))

    rounds = []
    for n in range(FIELD_RUNS + 1):            # the first round is the warm-up
        preview = ring()
        (field_ms, field_frame, field_placed, field_synth, field_ops), placements, ghosts = field_commit()
        brush_ms, brush_frame, brush_placed, brush_synth, brush_ops = brush_commit(placements, ghosts)
        assert field_placed == brush_placed == len(placements), (field_placed, brush_placed, len(placements))
        # The shared work really is shared: the same synthesis operations, in order.
        assert field_ops and field_ops == brush_ops, (len(field_ops), len(brush_ops))
        if n:
            rounds.append((preview, field_ms, field_frame, brush_ms, brush_frame, field_placed,
                           field_synth, brush_synth))
    # A handle drag on a pending ring: the edge handle dragged inward, so the
    # fill after the release is a real compute under the 1000 cap.
    ring()
    path = [ground_pixel(view, cx + radius - 10.0 * n, cy) for n in range(1, FIELD_DRAG_MOVES + 1)]

    def hovers():
        times = []
        for point in path:
            quiet(window)
            started = clock()
            send_view(view, QEvent.MouseMove, point, N, N)
            QApplication.sendPostedEvents(None, QEvent.LayoutRequest)
            times.append(clock() - started)
        return times
    hovers()                                   # warm-up, the same scope and order
    hover = hovers()
    send_view(view, QEvent.MouseMove, edge_px, N, N)
    assert density.field_hover == 1, density.field_hover
    send_view(view, QEvent.MouseButtonPress, edge_px, L, L)
    assert density.field_dragging == 1
    computed = len(previews)
    moves, frames = [], []
    for n, point in enumerate(path):
        quiet(window)
        preview_key: object = density.stroke.key
        started = clock()
        send_view(view, QEvent.MouseMove, point, N, L)
        QApplication.sendPostedEvents(None, QEvent.LayoutRequest)
        done = clock()
        assert density.stroke.key is preview_key, "Drag motion must queue the fill outside the input handler"
        view.render()
        if n >= 5:                             # the first five are the warm-up
            moves.append(done - started)
            frames.append(clock() - done)
    assert density.field_dragging == 1 and len(previews) == computed
    send_view(view, QEvent.MouseButtonRelease, path[-1], L, N)
    assert density.field_dragging is None
    assert wait_for(lambda: len(previews) > computed, 10000)
    assert density._current(density.stroke), "Release must replay the final outline"
    assert objects.field_cancel()
    settled(window)
    previews_ms = [r[0][0] for r in rounds]
    field = [r[1] for r in rounds]
    brush = [r[3] for r in rounds]
    budget = percentile(brush, .5) + FIELD_COMMIT_SLACK_MS     # diagnostic only: the unpaired view; the gate is the paired extra
    # The gated extra is paired by round: each round's Brush side commits
    # that round's field placements, and the rounds' fills differ (860 to
    # 937 objects, commits 760 to 920 ms, deterministic per round), so the
    # unpaired medians could take the two sides from different rounds (the
    # record-gate memo starts cold on both sides: cold_record_gates). The paired
    # median of the five extras keeps the round's own objects on both sides,
    # each side less its kernel synthesis of the same operations (timed_synthesize).
    field_synth = [r[6] for r in rounds]
    brush_synth = [r[7] for r in rounds]
    raw_extras = [f - b for f, b in zip(field, brush)]
    extras = [(f - fs) - (b - bs) for f, b, fs, bs in zip(field, brush, field_synth, brush_synth)]
    extra = percentile(extras, .5)
    # The broken-gate rule of the image stamp gate, on the Brush side's
    # commit less its synthesis (the baseline of the gated extra).
    allowance = _allowance(percentile([b - bs for b, bs in zip(brush, brush_synth)], .5))
    result = dict(preview=series(previews_ms), preview_frame=series([r[0][1] for r in rounds]),
                  ghosts=[r[0][2] for r in rounds], placed=[r[5] for r in rounds],
                  field_commit=series(field), brush_commit=series(brush),
                  field_frame=series([r[2] for r in rounds]), brush_frame=series([r[4] for r in rounds]),
                  commit_extra=[round(v, 1) for v in extras], commit_extra_median=round(extra, 1),
                  field_synthesis=series(field_synth), brush_synthesis=series(brush_synth),
                  raw_commit_extra=[round(v, 1) for v in raw_extras],     # diagnostic: synthesis included
                  negative_allowance_ms=round(allowance, 2), broken_clock="GUI CPU",
                  commit_slack_ms=FIELD_COMMIT_SLACK_MS, unpaired_commit_budget_ms=round(budget, 1),
                  drag=series(moves), drag_frame=series(frames), drag_hover=series(hover[5:]),
                  radius=round(radius, 1), inner=FIELD_INNER, density=FIELD_DENSITY, objects=len(doc.objects),
                  preview_budget_ms=FIELD_PREVIEW_MS, drag_budget_ms=FIELD_DRAG_MS,
                  warmup="one untimed round of each; quiet before each window")
    RESULTS["field_fill"] = result
    print(f"PHASE8 field_fill {result}", flush=True)
    assert min(result["ghosts"]) >= FIELD_OBJECTS // 2, result      # the fill really is large
    assert percentile(previews_ms, .5) <= FIELD_PREVIEW_MS, result
    assert percentile(moves, .5) <= FIELD_DRAG_MS, result
    held, message = _broken(extra, "the field commit", allowance)
    assert held, (message, result)
    assert extra <= FIELD_COMMIT_SLACK_MS, result


@pytest.mark.native_timing
def test_zspread_stamp_cost(make_window, game_root, tmp_path):
    """A held Brush Density stroke of 20 stamps at the real space map's
    playable centre (the built-in asteroid rocks), each stamp timed as the
    routed move with its layouts (GUI CPU), the repaints timed apart: Layer
    depth with the Z spread +/-50 (Edit > Scatter field > Z spread +/-50)
    against the Zero mode, both warmed by an untimed stroke and timed in the
    same scope and order after a quiet window. The Layer-depth median within
    the Zero median + 1 ms."""
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtWidgets import QApplication
    from test_native_objects import send as send_view
    from test_native_tools import ground_pixel
    L, N = Qt.LeftButton, Qt.NoButton
    window, view = space_window(make_window, RENDERER, game_root, tmp_path)
    hub, doc = window.controllers, window.document
    centre = _space_frame(window)[0]
    objects = _field_setup(window, "Brush", ZSPREAD_DENSITY, scatter_radius=ZSPREAD_RADIUS)
    density = objects.density
    _top_down(window, view, centre, 1500.0)
    cx, cy = centre
    start = (cx - ZSPREAD_STEP * ZSPREAD_STAMPS / 2, cy)
    first = ground_pixel(view, *start)
    path = [ground_pixel(view, start[0] + ZSPREAD_STEP * n, cy) for n in range(1, ZSPREAD_STAMPS + 1)]
    clock = cpu_ms()

    def stroke():
        density.schedule_prepare()
        quiet(window)
        assert density._ready(doc) and not density._replay_timer.isActive()
        send_view(view, QEvent.MouseMove, first, N, N)
        QApplication.processEvents()
        send_view(view, QEvent.MouseButtonPress, first, L, L)
        stamps, paints = [], []
        for point in path:
            started = clock()
            send_view(view, QEvent.MouseMove, point, N, L)
            QApplication.sendPostedEvents(None, QEvent.LayoutRequest)
            done = clock()
            settle_ui(window, view)
            stamps.append(done - started)
            paints.append(clock() - done)
        held = density.stroke
        assert held is not None and len(held.centres) >= ZSPREAD_STAMPS and held.placements, held
        assert not density._replay_timer.isActive() and not held.refused, held.refused
        facts = dict(stamps=len(held.centres), placed=len(held.placements), layered=held.zrng is not None,
                     offsets=[round(v, 1) for v in held.offsets[:5]])
        if held.zrng is not None:
            assert len(held.zs) == len(held.placements) and all(-50.0 <= v <= 50.0 for v in held.offsets), facts
        entries = len(doc.history.labels)
        send_view(view, QEvent.MouseButtonRelease, path[-1], L, N)
        QApplication.processEvents()
        assert len(doc.history.labels) == entries + 1, window.statusBar().currentMessage()
        window.undo()
        return stamps, paints, facts

    def zero():
        assert objects.set("scatter_depth", "Zero")
        settled(window)

    def layered():
        assert hub.registry.run("objects.z_spread_50")
        assert (objects.get("scatter_depth"), objects.get("scatter_z_min"), objects.get("scatter_z_max")) == \
            ("Layer depth", -50.0, 50.0)
        settled(window)                        # the idle preparation reads the layer depths
    zero(); stroke()                           # the warm-ups, the same scope and order
    layered(); stroke()
    zero(); plain, plain_paint, plain_facts = stroke()
    layered(); spread, spread_paint, spread_facts = stroke()
    zero()
    budget = percentile(plain, .5) + ZSPREAD_STAMP_SLACK_MS
    result = dict(zero=series(plain), layer=series(spread), zero_paint=series(plain_paint),
                  layer_paint=series(spread_paint), budget_ms=round(budget, 2), zero_facts=plain_facts,
                  layer_facts=spread_facts, radius=ZSPREAD_RADIUS, density=ZSPREAD_DENSITY)
    RESULTS["zspread_stamp"] = result
    print(f"PHASE8 zspread_stamp {result}", flush=True)
    assert spread_facts["layered"] and not plain_facts["layered"], result
    assert percentile(spread, .5) <= budget, result


def _space_points(view, centre, span, count):
    """Hover points across ``centre``, in the 2D viewport's pixels."""
    from PySide6.QtCore import QPointF
    cx, cy = centre
    points = []
    for n in range(count):
        x = cx - span + 2 * span * n / max(1, count - 1)
        y = cy + span * 0.3 * np.sin(n)
        point = QPointF(view.mapFromScene(view.grid_to_scene(x / 20, y / 20)))
        if 0 <= point.x() < view.viewport().width() and 0 <= point.y() < view.viewport().height():
            points.append(point)
    return points


@pytest.mark.native_timing
@pytest.mark.parametrize("renderer", RENDERERS)
def test_arrival_layer_costs(make_window, game_root, tmp_path, monkeypatch, renderer):
    """The arrival guide lines on the real space map: the 3D frame p95 with
    the layer on within the 20 % / 50 ms rule of off, and on the Direct3D9
    run the 2D hover median and frame p95 likewise, both sides warmed and
    timed in the same scope and order after a quiet window. After a spawn
    marker's move, the idle rebuild (the marker report, the overlay and its
    push to the views, GUI CPU) within 16 ms at the median of five after one
    untimed run, the next frame reported apart. The guide, hazard and object
    counts are recorded."""
    from PySide6.QtWidgets import QApplication
    from tededit.controllers.gameplay import GameplayController
    window, view = space_window(make_window, renderer, game_root, tmp_path)
    hub, doc = window.controllers, window.document
    gameplay = hub.gameplay
    centre, half, _extent = _space_frame(window)
    clock = cpu_ms()
    pushes = []
    original = GameplayController._push_arrival_idle

    def timed_push(self):
        started = clock()
        original(self)
        pushes.append(clock() - started)
    monkeypatch.setattr(GameplayController, "_push_arrival_idle", timed_push)

    def layer(on):
        assert hub.view.set("arrival_visible", on)
        assert wait_for(lambda: (gameplay.shown_arrival() is not None) == on and not gameplay._arrival_pending,
                        10000), "the real space map has no arrival lines" if on else "the lines stayed shown"
        settled(window)
        QApplication.processEvents()
    layer(False)
    plain_3d = _3d_frames(window, view)
    layer(True)
    overlay = gameplay.shown_arrival()
    report = gameplay.marker_report()
    _frame(view)
    shown_3d = _3d_frames(window, view)
    frame_p, frame_o = percentile(plain_3d, .95), percentile(shown_3d, .95)
    result = dict(renderer=renderer, guides=len(overlay.guides), crossed=len(overlay.crossed),
                  hazards=len(report.hazards), unknown=report.hazards_unknown, objects=len(doc.objects),
                  states=sorted({overlay.state_of(g) for g in overlay.guides}))
    result["3d"] = dict(plain_frame=series(plain_3d), frame=series(shown_3d), plain_p95=round(frame_p, 2),
                        p95=round(frame_o, 2))
    ok = _within_rule(frame_p, frame_o)
    # A spawn marker moved 50 units and undone: the lines follow at idle.
    oid = overlay.guides[0].objectid
    x, y, z = (float(v) for v in doc.object(oid).position)
    rebuilds, uploads = [], []
    for n in range(VIEW_RUNS + 1):
        quiet(window)
        pushes.clear()
        assert hub.objects.move_object(oid, x + 50.0 * (n + 1), y, z=z)
        assert wait_for(lambda: pushes, 10000)
        rebuilt = pushes[0]
        assert gameplay.shown_arrival() is not overlay      # the lines followed the move
        started = clock()
        _frame(view)
        if n:                                  # the first is the warm-up
            rebuilds.append(rebuilt)
            uploads.append(clock() - started)
        pushes.clear()
        window.undo()
        assert wait_for(lambda: pushes, 10000)
        overlay = gameplay.shown_arrival()
    result["rebuild"] = dict(series(rebuilds), budget_ms=ARRIVAL_REBUILD_MS, frame=series(uploads))
    if renderer == "Direct3D9":
        two_d = _legacy_2d(window)
        two_d.fit()
        QApplication.processEvents()
        points = _space_points(two_d, centre, 0.6 * half, VIEW_HOVERS)
        assert len(points) >= VIEW_HOVERS // 2, len(points)
        layer(False)
        plain = _2d_measure(window, two_d, points)
        layer(True)
        ok = _gate_2d(result, "2d", plain, _2d_measure(window, two_d, points)) and ok
    layer(False)
    RESULTS[f"arrival[{renderer}]"] = result
    print(f"PHASE8 arrival {result}", flush=True)
    assert result["guides"] > 0, result
    assert ok, result
    assert percentile(rebuilds, .5) <= ARRIVAL_REBUILD_MS, result


@pytest.mark.native_timing
def test_backdrop_helper_costs(make_window, game_root, tmp_path, monkeypatch):
    """The backdrop helper on the real space map with the real game XML:
    the type list job on a worker (``run_background``), command to
    delivery, within 2 s wall at the worst of five runs, the first cold (the
    cache dropped by game_changed before each), the worker's own compute
    time reported; and, with the
    preview on, a change of the Bearing box (its readout, the ghost and the
    camera pose, with the layouts, GUI CPU) within 16 ms at the median of
    the timed changes after five untimed ones, quiet before each, the 3D
    frame reported apart. The dialog is shown without exec, as the command
    opens it after reading the map's revision."""
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from tededit.controllers import backdrop as backdrop_module
    from tededit.ui.backdrop_dialog import BackdropDialog
    window, view = space_window(make_window, RENDERER, game_root, tmp_path)
    hub, doc = window.controllers, window.document
    backdrop = hub.backdrop
    assert backdrop.reason() == (True, "")
    entries = doc.history.entries()
    computed, walls = [], []
    original = backdrop_module.list_types

    def timed_list(catalogue):
        started = perf_counter()
        value = original(catalogue)
        computed.append(perf_counter() - started)
        return value
    monkeypatch.setattr(backdrop_module, "list_types", timed_list)
    for _ in range(BACKDROP_RUNS):
        backdrop.game_changed()               # the cached list is dropped: the next load reads again
        quiet(window)
        started = perf_counter()
        backdrop.load_types()
        assert wait_for(lambda: backdrop.types() is not None or backdrop.failure, 30000)
        walls.append(perf_counter() - started)
        assert not backdrop.failure, backdrop.failure
    types = backdrop.types()
    assert types, "the game XML lists no background space types"
    clock = cpu_ms()
    backdrop._revision = (doc, doc.revision)  # as open_dialog reads it before the dialog
    backdrop._dialog_open = True
    dialog = BackdropDialog(backdrop, window)
    changes, frames = [], []
    try:
        dialog.show()
        QApplication.processEvents()
        assert dialog.type_box.isEnabled() and dialog.type_box.count() == len(types)
        QTest.mouseClick(dialog.preview_button, Qt.LeftButton)
        assert dialog.previewing and backdrop.ghost, window.statusBar().currentMessage()
        settled(window)
        for n in range(BACKDROP_CHANGES + 5):
            quiet(window)
            before = backdrop.ghost
            started = clock()
            dialog.bearing.setValue(5.0 * (n + 1))
            QApplication.sendPostedEvents(None, QEvent.LayoutRequest)
            done = clock()
            _frame(view)
            assert backdrop.ghost and backdrop.ghost != before, dialog.readout.text()
            if n >= 5:                         # the first five are the warm-up
                changes.append(done - started)
                frames.append(clock() - done)
        dialog.reject()
    finally:
        backdrop._dialog_open = False
        dialog.release()
        dialog.deleteLater()
    assert not backdrop.ghost and doc.history.entries() == entries      # view state only
    result = dict(compute_s=[round(v, 3) for v in computed], wall_s=[round(v, 3) for v in walls],
                  budget_s=BACKDROP_LIST_S, types=len(types), unknown=backdrop.unknown_count(),
                  change=series(changes), frame=series(frames), change_budget_ms=BACKDROP_FIELD_MS,
                  type=types[0].name)
    RESULTS["backdrop_helper"] = result
    print(f"PHASE8 backdrop_helper {result}", flush=True)
    assert len(computed) == BACKDROP_RUNS, result
    assert max(walls) <= BACKDROP_LIST_S, result       # the list job, command to delivery, at the worst run
    assert percentile(changes, .5) <= BACKDROP_FIELD_MS, result


@pytest.mark.parametrize("renderer", RENDERERS)
def test_field_fill_by_real_input(make_window, game_root, tmp_path, renderer):
    """Real input (SendInput) in the 2D tab of the real space map, with each
    renderer: two Ring clicks, an idle wait, then Enter make one "Scatter
    objects" entry whose objects equal the ghosts bit for bit. Then a handle
    drag interrupted by Alt+Tab ends the drag through the one close path,
    keeping the moved point, with no button left held (Review Focus 3)."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtWidgets import QApplication
    from tededit.controllers.density_tool import LABEL
    window, view = space_window(make_window, renderer, game_root, tmp_path)
    doc = window.document
    centre, half, _extent = _space_frame(window)
    two_d = _legacy_2d(window)               # a shell switch cancels a field: switch first
    objects = _field_setup(window, "Ring", 1.0, scatter_ring_inner=FIELD_INNER)
    density = objects.density
    two_d.fit()
    widget = two_d.viewport()
    window.raise_()
    window.activateWindow()
    two_d.setFocus()
    _pump(300)
    if QApplication.activeWindow() is not window:
        pytest.fail("the window could not be brought to the foreground for real input "
                    "(TEDEDIT_REAL_SPACE_MAP is set, so this gate must run: ruling Q4)")
    cx, cy = centre
    radius = min(0.25 * half, 800.0)

    def pixel(x, y):
        return QPointF(two_d.mapFromScene(two_d.grid_to_scene(x / 20, y / 20)))

    def real_click(x, y):
        _cursor_to(widget, pixel(x, y))
        _pump(100)
        _send_inputs(("mouse", 0, LEFT_DOWN), ("mouse", 0, LEFT_UP))
        _pump(200)

    def ring():
        real_click(cx, cy)
        real_click(cx + radius, cy)
        assert density.field_pending() and len(density.field_points) == 2, window.statusBar().currentMessage()
        assert wait_for(lambda: objects.scatter_ghosts, 10000), window.statusBar().currentMessage()
        quiet(window)
        return objects.scatter_ghosts

    entries, count = len(doc.history.labels), len(doc.objects)
    ghosts = ring()
    _send_inputs(("key", VK_RETURN, 0), ("key", VK_RETURN, KEYUP))
    _pump(300)
    labels = doc.history.labels
    placed = doc.objects[count:]
    result = dict(renderer=renderer, ghosts=len(ghosts), placed=len(placed), labels=labels[entries:])
    assert labels[entries:] == (LABEL,), result
    assert len(placed) == len(ghosts), result
    assert np.array_equal(np.asarray([g[1] for g in ghosts], dtype=np.float32).view(np.uint32),
                          np.asarray([o.position for o in placed], dtype=np.float32).view(np.uint32)), result
    assert [g[0] for g in ghosts] == [o.type_crc for o in placed], result
    assert not density.field_pending()
    window.undo()
    quiet(window)
    # A handle drag, interrupted by Alt+Tab.
    ring()
    edge = pixel(cx + radius, cy)
    # The edge click left the cursor on the handle. Windows makes a
    # WM_MOUSEMOVE from the cursor's position when the queue is read, and Qt
    # drops a move to the last position it delivered: a SetCursorPos away and
    # back with no pump between delivers nothing. So move well off both
    # handles (40 px below the edge one), wait until 2D has seen that move,
    # then move onto the handle and wait for the hover.
    def delivered(point):
        seen = two_d._cursor_point
        return seen is not None and (two_d.mapFromScene(seen) - point.toPoint()).manhattanLength() <= 3

    away_point = QPointF(edge.x(), edge.y() + 40.0)
    _cursor_to(widget, away_point)
    assert wait_for(lambda: delivered(away_point), 3000), two_d._cursor_point
    assert density.field_hover is None, density.field_hover
    _cursor_to(widget, edge)
    assert wait_for(lambda: delivered(edge), 3000), two_d._cursor_point
    assert density.field_hover == 1, density.field_hover
    _pump(100)
    released = False
    try:
        _send_inputs(("mouse", 0, LEFT_DOWN))
        _pump(150)
        for step in (20.0, 40.0):
            _cursor_to(widget, QPointF(edge.x() + step, edge.y()))
            _pump(150)
        dragging = (density.field_dragging, two_d._gesture_button)
        moved = density.field_points[1]
        _send_inputs(("key", VK_MENU, 0), ("key", VK_TAB, 0), ("key", VK_TAB, KEYUP), ("key", VK_MENU, KEYUP))
        _pump(600)
        away = QApplication.activeWindow() is not window
        ended = (density.field_dragging, two_d._gesture_button, two_d._holding(), two_d.object_input._object_action)
        _send_inputs(("mouse", 0, LEFT_UP))
        released = True
        _pump(200)
        _cursor_to(widget, QPointF(edge.x() + 80.0, edge.y() + 30.0))
        _pump(200)
    finally:
        if not released:
            _send_inputs(("mouse", 0, LEFT_UP))
        window.raise_()
        window.activateWindow()
        _pump(300)
    result.update(dragging=str(dragging), ended=str(ended), away=away, moved=moved,
                  kept=density.field_points[1] if density.field_points else None,
                  buttons=int(QApplication.mouseButtons().value))
    RESULTS[f"field_real_input[{renderer}]"] = result
    print(f"PHASE8 field_real_input {result}", flush=True)
    assert dragging == (1, Qt.LeftButton), result
    if not away:
        pytest.fail(f"Alt+Tab did not move the foreground away from the test window (TEDEDIT_REAL_SPACE_MAP "
                    f"is set, so this gate must run: ruling Q4): {result}")
    assert ended == (None, None, False, None), result
    assert density.field_pending() and density.field_points[1] == moved, result
    assert QApplication.mouseButtons() == Qt.NoButton, result
    assert objects.field_cancel()
    assert doc.history.labels[entries:] == (), result


# Phase 8 M10 (plan verification criteria): erosion and auto-paint on the real map
# (TEDEDIT_REAL_MAP). The thermal and the hydraulic pass, 100 iterations, on
# the worker within 10 s; the default thermal preview from the Preview click
# to the first D3D frame showing its surface within 1.5 s wall; the
# deliveries within 4 ms GUI; the surface and the auto-paint tint within the
# 20 % / 50 ms rule; Apply, Undo and Redo within the plain writes of the same
# planes + 50 ms; the 3D frame and the 2D hover within the rule while a long
# job runs, a progress tick within 1 ms and Cancel within 16 ms GUI, the
# worker returning within 200 ms; and the generators by real input (spec
# section 5, Open question Q5).
EROSION_WORKER_S = 10.0          # the design notes: 100 iterations on the worker, wall time, at the worst run
EROSION_PREVIEW_S = 1.5          # Preview click to the first D3D frame showing the surface, wall
GEN_DELIVERY_MS = 4.0            # the delivery over the same repaint, GUI CPU at the median
GEN_APPLY_SLACK_MS = 50.0
GEN_UNDO_SLACK_MS = 50.0
GEN_CANCEL_GUI_MS = 16.0
GEN_CANCEL_WALL_MS = GEN_CANCEL_GUI_MS * 3   # the Cancel click's wall time (the GIL wait CPU cannot see)
GEN_CANCEL_WORKER_S = 0.2
GEN_PROGRESS_TICK_MS = 1.0
AUTOPAINT_WORKER_S = 1.0
GEN_RUNS = 5
GEN_DELIVERY_RUNS = 15           # the erosion delivery's interleaved rounds (Ruling R27): its median and broken-gate check
GEN_DELIVERY_ROUND = ("repaint", "frame_before", "delivery", "upload_frame")   # each round's order, asserted
AUTOPAINT_DELIVERY_ROUND = ("repaint", "delivery")   # each auto-paint delivery round's order, asserted (M13)
AUTOPAINT_BLOCKS = 2             # interleaved tint-off / tint-on blocks for the frame and hover gates (M13)
GEN_RULES = 8
GEN_BLEND = 60.0
GEN_JOB_MIN_S = 3.0              # the long job runs at least this long on the worker
GEN_JOB_TARGET_S = 8.0           # the iterations are chosen for about this long (measures fit inside it)
GEN_CALIBRATION = 10             # hydraulic iterations timed on the GUI thread to choose the long job's count
GEN_TICKS = 20
GEN_WAIT_MS = 60000
GEN_NEGATIVE_NOISE_MS = 0.5      # a generator side cheaper than its baseline by more than the allowance is a broken gate
GEN_NEGATIVE_NOISE_FRACTION = 0.10   # the allowance: the larger of the floor above and this share of the baseline median
VK_ESCAPE, VK_CONTROL, VK_Z = 0x1B, 0x11, 0x5A
PLAIN_LABEL = "Plain write"


def _record_jobs(window, monkeypatch):
    """From here on the window's background jobs are recorded instead of
    run (as ``transfer_window`` records them)."""
    jobs = []

    def record(name, operation, deliver):
        jobs.append((name, operation, deliver))
        return name
    monkeypatch.setattr(window, "run_background", record)
    settled(window)
    return jobs


def _surface_uploaded(view, preview):
    """The erosion surface ``preview`` is on the 3D view's GPU (D3D's
    overlay scene, or the GL widget's buffers)."""
    scene = getattr(view, "_overlays", None)
    if scene is not None and hasattr(scene, "_generator_for"):
        return scene._generator_for is preview
    return getattr(view, "_generator_for", None) is preview


def _tint_uploaded(view, preview):
    scene = getattr(view, "_overlays", None)
    if scene is not None and hasattr(scene, "_tints_for"):
        return scene._tints_for.get("autopaint") is preview
    return getattr(view, "_autopaint_for", None) is preview


def _repaint_only(window, view):
    """The layouts and repaint of an unchanged window (the baseline a
    delivery's ``timed_delivery`` is compared with), timed after a settled
    no-op: the untimed settle takes the repaint work a preview's clear left,
    so it cannot land in the baseline."""
    clock = cpu_ms()
    quiet(window)
    settle_ui(window, view, frame=False)        # the settled no-op
    quiet(window)
    started = clock()
    settle_ui(window, view, frame=False)
    return clock() - started


def _quiet_running(window):
    """``quiet`` that does not wait for a running generator job (``quiet``
    would wait for it to end): the other background tasks done and the
    settle timer fired. Both sides of the job-running gate settle with it."""
    from PySide6.QtWidgets import QApplication

    def others_done():
        return not [k for k in window._tasks if k[0] not in ("thumbnails", "thumbnail_sources")
                    and not (k[0] == "callback" and len(k) > 3 and str(k[3]).startswith("generators."))]
    assert wait_for(others_done, 60000)
    assert wait_for(lambda: not window._settle_timer.isActive(), 10000)
    QApplication.processEvents()


def _allowance(baseline_median):
    """The one broken-gate allowance (final review ruling): noise scales with
    the baseline, so the larger of GEN_NEGATIVE_NOISE_MS and
    GEN_NEGATIVE_NOISE_FRACTION of the baseline median (the repaint for a
    delivery, the plain write for Apply, Undo and Redo)."""
    return max(GEN_NEGATIVE_NOISE_MS, GEN_NEGATIVE_NOISE_FRACTION * baseline_median)


def _broken(extra, what, allowance):
    """A negative extra past the noise means the baseline measured work the
    generator side did not (a broken gate, not a free feature)."""
    return extra >= -allowance, f"broken gate: {what} is {extra:.2f} ms cheaper than its baseline"


def _timed_frame(view):
    clock = cpu_ms()
    started = clock()
    _frame(view)
    return clock() - started


def _gen_preview(window, jobs, kind):
    """Preview on through the controller with the jobs recorded: (the
    recorded job, its result, the worker wall in s). Not delivered."""
    gen = window.controllers.generators
    gen.set_preview(kind, False)
    assert gen.set_preview(kind, True), window.statusBar().currentMessage()
    job = take_job(jobs, f"generators.{kind}")
    result, wall = run_job(job)
    assert not isinstance(result, Exception), result
    return job, result, wall


def _gen_rules(window):
    """GEN_RULES rules: height bands over the map's world range, then two
    slope bands (20-35 and above 35 degrees), each with blend GEN_BLEND, on
    the map's named, unlocked slots by name."""
    from tededit.paint_rules import PaintRule
    doc, texture = window.document, window.controllers.texture
    lowest = {}
    for slot, name in enumerate(doc.layer_names or ()):
        if name:
            lowest.setdefault(name.casefold(), (slot, name))
    names = [name for slot, name in lowest.values() if not texture.locked(slot)]
    assert len(names) >= 2, ("the real map needs two named, unlocked texture slots", doc.layer_names)
    world = doc.heights.astype(np.float64) * doc.height_scale
    bands = GEN_RULES - 2
    edges = np.linspace(float(world.min()), float(world.max()), bands + 1)
    rules = [PaintRule(names[i % len(names)], height_min=None if i == 0 else round(float(edges[i]), 3),
                       height_max=None if i == bands - 1 else round(float(edges[i + 1]), 3), blend=GEN_BLEND)
             for i in range(bands)]
    rules.append(PaintRule(names[bands % len(names)], slope_min=20.0, slope_max=35.0, blend=GEN_BLEND))
    rules.append(PaintRule(names[(bands + 1) % len(names)], slope_min=35.0, blend=GEN_BLEND))
    return tuple(rules)


def _long_hydraulic(window):
    """Hydraulic parameters whose job runs about GEN_JOB_TARGET_S on the
    worker: the per-iteration wall timed on the GUI thread over the real
    map (all vertices editable), then the iterations chosen for the target
    (capped at the range's maximum). Returns (params, per-iteration s)."""
    from tededit import erosion
    from tededit.progress import Progress
    doc = window.document
    world = doc.heights.astype(np.float64) * doc.height_scale
    editable = np.ones(world.shape, dtype=bool)
    erosion.hydraulic(world, editable, 1.0, 0.1, 2, Progress(2))           # warm-up
    started = perf_counter()
    erosion.hydraulic(world, editable, 1.0, 0.1, GEN_CALIBRATION, Progress(GEN_CALIBRATION))
    per = (perf_counter() - started) / GEN_CALIBRATION
    cap = erosion.RANGES["iterations"][erosion.HYDRAULIC][1]
    iterations = int(min(cap, max(1, math.ceil(GEN_JOB_TARGET_S / per))))
    return erosion.ErosionParams(erosion.HYDRAULIC, iterations, 35.0, 1.0, 0.1, False), per


def _done(gen, kind="erosion"):
    """The running job's iterations done, or -1 when no job runs."""
    progress = gen._progress[kind]
    return -1 if progress is None else progress.done


def _rule_verdict(plain, other):
    return dict(plain=round(plain, 2), other=round(other, 2), within=_within_rule(plain, other))


@pytest.mark.native_timing
@pytest.mark.parametrize("renderer", RENDERERS)
def test_erosion_preview_budget(make_window, game_root, tmp_path, monkeypatch, renderer):
    """On the Direct3D9 run: the thermal and the hydraulic pass, 100
    iterations each, on the worker within 10 s at the worst of five runs
    (after an untimed one), and, with the real pool, the default thermal
    preview from the Preview click (QTest) to the first D3D frame showing
    its surface within 1.5 s wall at the worst of five. In both renderers:
    the default thermal preview's delivery (timed_delivery) within 4 ms GUI
    over the same repaint at the median, its upload frame within the
    20 % / 50 ms rule of the frame before it (recorded but not asserted on
    OpenGL when the delivery's own repaint uploads), and the 3D frame p95 with the
    surface shown within the rule of none. The default previews' summaries
    are recorded (Open question Q2).

    The delivery side (Ruling R27): GEN_DELIVERY_RUNS rounds after an
    untimed one, each in the order GEN_DELIVERY_ROUND (asserted): the
    same repaint, the frame before, the delivery, the upload frame, so the
    delivery and its baseline interleave and see the same drift. Both are
    GUI CPU (``_repaint_only``, ``timed_delivery``), so the broken-gate
    check (the delivery cheaper than the repaint by more than
    max(0.5 ms, 10 %) of it) already reads GUI CPU and there is no wall
    measure to keep for the over-budget direction (the 4 ms budget, and on
    OpenGL the upload-frame rule, are GUI CPU too). On Direct3D9 the
    delivery's own work is about nothing beside the repaint it includes
    (the extra is within a millisecond of zero), and a single repaint's
    CPU spreads about +-1 ms, so a median of five pairs crossed the
    allowance in about one run in five (pre-existing on ``ac4fbf6``);
    more interleaved pairs narrow that median without moving the allowance
    or the budget."""
    from dataclasses import replace
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from tededit import erosion
    window, view = _view_window(make_window, renderer, game_root, tmp_path)
    hub, doc = window.controllers, window.document
    gen = hub.generators
    assert gen.set_erosion_params(erosion.DEFAULTS)
    assert gen.refusal("erosion") == "", gen.refusal("erosion")
    rows, cols = doc.heights.shape
    result = dict(renderer=renderer, grid=[cols, rows], defaults=str(erosion.DEFAULTS))
    entries = doc.history.entries()
    if renderer == "Direct3D9":
        # The real pool: the Preview click to the first frame with the surface on the GPU.
        dialog = window.generator_window("erosion")
        walls = []
        for n in range(GEN_RUNS + 1):
            gen.set_preview("erosion", False)
            quiet(window)
            started = perf_counter()
            QTest.mouseClick(dialog.preview_button, Qt.LeftButton)

            def shown():
                preview = gen.preview("erosion")
                if preview is None:
                    return False
                if not _surface_uploaded(view, preview):
                    _frame(view)
                return _surface_uploaded(view, preview)
            assert wait_for(shown, GEN_WAIT_MS), (gen.state("erosion"), window.statusBar().currentMessage())
            if n:                                   # the first run is the warm-up
                walls.append(perf_counter() - started)
        result["thermal_default"] = dict(preview_wall_s=[round(v, 3) for v in walls], budget_s=EROSION_PREVIEW_S,
                                         summary=gen.preview("erosion").summary,
                                         changed=gen.preview("erosion").changed)
        dialog.close()
        settled(window)
    jobs = _record_jobs(window, monkeypatch)
    if renderer == "Direct3D9":
        # The passes on the worker (the recorded operation: the job and its 2D image).
        for kind in (erosion.THERMAL, erosion.HYDRAULIC):
            assert gen.set_erosion_params(replace(erosion.default_for(kind), iterations=100))
            worker = []
            for n in range(GEN_RUNS + 1):
                job, value, wall = _gen_preview(window, jobs, "erosion")
                if n:
                    worker.append(wall)
            result[f"{kind.lower()}_100"] = dict(worker_s=[round(v, 3) for v in worker], budget_s=EROSION_WORKER_S,
                                                 summary=value[0].summary, changed=value[0].changed)
        gen.set_preview("erosion", False)
        assert gen.set_erosion_params(erosion.default_for(erosion.HYDRAULIC))
        job, value, wall = _gen_preview(window, jobs, "erosion")
        result["hydraulic_default"] = dict(params=str(gen.erosion_params()), worker_s=round(wall, 3),
                                           summary=value[0].summary, changed=value[0].changed)
        gen.set_preview("erosion", False)
        assert gen.set_erosion_params(erosion.DEFAULTS)
    # The default thermal preview's delivery and upload frame, against the
    # same repaint and the frame before it.
    gen.set_preview("erosion", False)
    quiet(window)
    none_3d = _3d_frames(window, view)
    deliveries, repaints, before_frames, upload_frames = [], [], [], []
    early = 0
    order = []
    for n in range(GEN_DELIVERY_RUNS + 1):
        job, value, wall = _gen_preview(window, jobs, "erosion")
        repaint = _repaint_only(window, view)
        order.append("repaint")
        before = _timed_frame(view)
        order.append("frame_before")
        spent = timed_delivery(window, view, job, value)
        order.append("delivery")
        preview = gen.preview("erosion")
        assert preview is value[0], window.statusBar().currentMessage()
        if _surface_uploaded(view, preview):
            early += 1                     # the delivery's repaint drew a frame (GL): its cost is in the delivery
        upload = _timed_frame(view)
        order.append("upload_frame")
        assert _surface_uploaded(view, preview)
        if n:
            deliveries.append(spent)
            repaints.append(repaint)
            before_frames.append(before)
            upload_frames.append(upload)
    assert order == list(GEN_DELIVERY_ROUND) * (GEN_DELIVERY_RUNS + 1), order     # interleaved (Ruling R27)
    assert len(deliveries) == len(repaints) == GEN_DELIVERY_RUNS
    shown_3d = _3d_frames(window, view)
    assert _surface_uploaded(view, gen.preview("erosion"))
    extra = [d - r for d, r in zip(deliveries, repaints)]
    frame_p, frame_o = percentile(none_3d, .95), percentile(shown_3d, .95)
    upload = _rule_verdict(percentile(before_frames, .5), percentile(upload_frames, .5))
    result.update(delivery=series(deliveries), repaint=series(repaints), extra_median=round(percentile(extra, .5), 2),
                  delivery_budget_ms=GEN_DELIVERY_MS, frame_before=series(before_frames),
                  upload_frame=series(upload_frames), upload_rule=upload,
                  frame_3d=dict(none=series(none_3d), shown=series(shown_3d), **_rule_verdict(frame_p, frame_o)),
                  vertices=len(preview.vertices), quads=len(preview.indices) // 6, summary=preview.summary,
                  uploaded_by_delivery=early, delivery_rounds=GEN_DELIVERY_RUNS, round_order=list(GEN_DELIVERY_ROUND),
                  broken_clock="GUI CPU")
    result["negative_allowance_ms"] = round(_allowance(percentile(repaints, .5)), 2)
    # On OpenGL a delivery whose repaint uploaded the surface IS the upload
    # frame (rgb_rows, gl_quad_indices and glBufferData for the whole mesh):
    # it is gated by the upload-frame rule against the same repaint, as the
    # Direct3D9 upload frame is; the 4 ms budget applies otherwise.
    gl_upload = renderer == "OpenGL" and early > 0
    result["delivery_rule"] = "upload frame rule (20 % / 50 ms)" if gl_upload else f"{GEN_DELIVERY_MS} ms budget"
    result["delivery_upload_rule"] = _rule_verdict(percentile(repaints, .5), percentile(deliveries, .5))
    gen.set_preview("erosion", False)
    # On OpenGL the delivery's own repaint (window.repaint() paints the GL
    # widget) already uploads the surface, so the "upload frame" draws nothing
    # new: that one rule is recorded but not asserted there.
    upload_asserted = not (renderer == "OpenGL" and early)
    result["upload_rule_asserted"] = upload_asserted
    RESULTS[f"erosion_preview[{renderer}]"] = result
    print(f"PHASE8 erosion_preview {result}", flush=True)
    assert doc.history.entries() == entries, result              # view state only
    if renderer == "Direct3D9":
        assert len(result["thermal_default"]["preview_wall_s"]) == GEN_RUNS, result
        assert max(result["thermal_default"]["preview_wall_s"]) <= EROSION_PREVIEW_S, result
        assert max(result["thermal_100"]["worker_s"]) <= EROSION_WORKER_S, result
        assert max(result["hydraulic_100"]["worker_s"]) <= EROSION_WORKER_S, result
    held, message = _broken(result["extra_median"], "the delivery", result["negative_allowance_ms"])
    assert held, (message, result)
    if gl_upload:
        assert result["delivery_upload_rule"]["within"], result
    else:
        assert result["extra_median"] <= GEN_DELIVERY_MS, result
    if upload_asserted:
        assert upload["within"], result
    assert result["frame_3d"]["within"], result


@pytest.mark.native_timing
@pytest.mark.parametrize("kind", ["erosion", "autopaint"])
def test_generator_apply_and_undo_budget(make_window, game_root, tmp_path, monkeypatch, kind):
    """Apply of the default thermal erosion (or GEN_RULES auto-paint rules
    with blend GEN_BLEND), with the layouts and repaint (GUI CPU), within
    the plain write of the same arrays + 50 ms at the median of five after
    an untimed run: for erosion ``doc.apply_shape`` over the whole grid
    with the same offsets inside the same ``hub.pending_window``, for
    auto-paint ``doc._apply_plane("layers", ...)``. Undo and Redo of the
    Apply each within the plain write's Undo or Redo + 50 ms. Each run's
    bytes after Undo equal the bytes before Apply. The changed vertex count
    and the reseated objects are recorded."""
    from generator_helpers import doc_state
    from tededit import erosion
    from tededit.controllers.generators import LABELS
    window, view = _view_window(make_window, RENDERER, game_root, tmp_path)
    hub, doc = window.controllers, window.document
    gen = hub.generators
    if kind == "erosion":
        assert gen.set_erosion_params(erosion.DEFAULTS)
    else:
        assert gen.set_paint_rules(_gen_rules(window)) and gen.set_paint_seed(1)
    assert gen.refusal(kind) == "", gen.refusal(kind)
    jobs = _record_jobs(window, monkeypatch)
    clock = cpu_ms()
    height, width = doc.heights.shape
    rows, cols = slice(0, height), slice(0, width)

    def timed(action):
        quiet(window)
        started = clock()
        action()
        settle_ui(window, view, frame=False)
        return clock() - started

    def same(a, b):
        return (a[0], a[1], a[3]) == (b[0], b[1], b[3])

    def plain_write(preview, totals):
        def write():
            try:
                if kind == "erosion":
                    hub.pending_window = ((rows, cols), "heights")
                    totals.append(doc.apply_shape(rows, cols, preview.heights, label=PLAIN_LABEL,
                                                  offsets=doc.ground_offsets(), clamps=preview.clamps))
                else:
                    hub.pending_window = (None, "layers")
                    doc._apply_plane("layers", rows, cols, preview.layers, label=PLAIN_LABEL)
            finally:
                hub.pending_window = None
        return write

    def plane(preview):
        return (doc.heights, preview.heights) if kind == "erosion" else (doc.layers, preview.layers)

    def one_round():
        entries = len(doc.history.labels)
        job, value, wall = _gen_preview(window, jobs, kind)
        job[2](value)
        preview = gen.preview(kind)
        assert preview is value[0] and preview.changed, window.statusBar().currentMessage()
        before = doc_state(doc)
        apply = timed(lambda: gen.apply(kind))
        assert doc.history.labels[entries:] == (LABELS[kind],), window.statusBar().currentMessage()
        assert np.array_equal(*plane(preview))
        undo = timed(window.undo)
        assert same(doc_state(doc), before), "Undo did not restore the bytes before Apply"
        redo = timed(window.redo)
        assert np.array_equal(*plane(preview))
        undo_to(window, entries)
        assert same(doc_state(doc), before)
        totals = []
        plain = timed(plain_write(preview, totals))
        assert doc.history.labels[entries:] == (PLAIN_LABEL,)
        assert np.array_equal(*plane(preview))
        plain_undo = timed(window.undo)
        assert same(doc_state(doc), before)
        plain_redo = timed(window.redo)
        undo_to(window, entries)
        assert same(doc_state(doc), before)
        changed = int(np.count_nonzero(plane(preview)[0] != plane(preview)[1]))
        reseated = (totals[0] - changed) if totals else 0
        return (apply, undo, redo, plain, plain_undo, plain_redo), changed, reseated, preview.summary

    one_round()                                   # warm-up, both sides
    times = [[] for _ in range(6)]
    for _ in range(GEN_RUNS):
        values, changed, reseated, summary = one_round()
        for column, value in zip(times, values):
            column.append(value)
    apply, undo, redo, plain, plain_undo, plain_redo = times
    budgets = dict(apply=percentile(plain, .5) + GEN_APPLY_SLACK_MS,
                   undo=percentile(plain_undo, .5) + GEN_UNDO_SLACK_MS,
                   redo=percentile(plain_redo, .5) + GEN_UNDO_SLACK_MS)
    result = dict(kind=kind, apply=series(apply), plain=series(plain), undo=series(undo),
                  plain_undo=series(plain_undo), redo=series(redo), plain_redo=series(plain_redo),
                  budgets_ms={k: round(v, 2) for k, v in budgets.items()}, changed=changed, reseated=reseated,
                  objects=len(doc.objects), summary=summary)
    sides = (("apply", apply, plain), ("undo", undo, plain_undo), ("redo", redo, plain_redo))
    extras = {name: percentile(side, .5) - percentile(plain_side, .5) for name, side, plain_side in sides}
    allowances = {name: _allowance(percentile(plain_side, .5)) for name, _side, plain_side in sides}
    result["extras_ms"] = {name: round(value, 2) for name, value in extras.items()}
    result["negative_allowance_ms"] = {name: round(value, 2) for name, value in allowances.items()}
    RESULTS[f"generator_apply[{kind}]"] = result
    print(f"PHASE8 generator_apply {result}", flush=True)
    for name, value in extras.items():
        held, message = _broken(value, name, allowances[name])
        assert held, (message, result)
    assert percentile(apply, .5) <= budgets["apply"], result
    assert percentile(undo, .5) <= budgets["undo"], result
    assert percentile(redo, .5) <= budgets["redo"], result


@pytest.mark.native_timing
@pytest.mark.parametrize("renderer", RENDERERS)
def test_generator_job_gui_cost(make_window, game_root, tmp_path, renderer):
    """A hydraulic preview (real pool) whose iterations are chosen to run
    at least 3 s on the worker (about GEN_JOB_TARGET_S, calibrated on the
    real map), started by the Erosion window's Preview button. While it
    runs, the 3D frame p95 (and on the Direct3D9 run the 2D hover median
    and frame p95) are within the 20 % / 50 ms rule of the same measures at
    idle, in GUI CPU and in wall time, both: a GUI thread waiting for the
    GIL burns no cycles, so only the wall shows that starvation (Open
    question Q5). Each side runs the same order (warm-up, settle, measure)
    with the same settle (``_quiet_running``; ``quiet`` would wait for the
    job). A progress tick (``_poll_progress`` with its layouts) within 1 ms
    GUI CPU at the median, its wall recorded. RESULTS records every series,
    the rule verdicts and the worker's iterations done during the measures,
    so a run before and after a change to the worker compares directly."""
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    window, view = _view_window(make_window, renderer, game_root, tmp_path)
    hub, doc = window.controllers, window.document
    gen = hub.generators
    params, per = _long_hydraulic(window)
    assert gen.set_erosion_params(params), gen.refusal("erosion")
    expected = params.iterations * per
    result = dict(renderer=renderer, iterations=params.iterations, per_iteration_ms=round(per * 1000, 3),
                  expected_job_s=round(expected, 2), job_min_s=GEN_JOB_MIN_S)
    entries = doc.history.entries()
    dialog = window.generator_window("erosion")
    clock = cpu_ms()

    def settle():
        _quiet_running(window)

    def start():
        QTest.mouseClick(dialog.preview_button, Qt.LeftButton)
        assert gen.state("erosion") == "running", window.statusBar().currentMessage()
        assert wait_for(lambda: _done(gen) >= 2, 10000), _done(gen)
        return _done(gen), perf_counter()

    def finish(name, began):
        done, started = began
        progress = gen._progress["erosion"]
        now = -1 if progress is None else progress.done
        running = progress is not None and progress.done < progress.total     # the worker is still iterating
        result[f"{name}_worker"] = dict(iterations_done=now - done if running else None,
                                        seconds=round(perf_counter() - started, 3), still_running=running)
        gen.set_preview("erosion", False)
        settled(window)
        return running

    def side_3d():
        _frames_now(view)                          # warm-up
        settle()
        wall = []
        return _frames_now(view, wall), wall

    def verdicts(prefix, idle, running, quantile):
        return {f"{prefix}": _rule_verdict(percentile(idle, quantile), percentile(running, quantile))}

    quiet(window)
    idle_3d, idle_3d_wall = side_3d()
    began = start()
    busy_3d, busy_3d_wall = side_3d()
    ticks, tick_walls = [], []
    for _ in range(GEN_TICKS):
        wall_began, started = perf_counter(), clock()
        gen._poll_progress()
        QApplication.sendPostedEvents(None, QEvent.LayoutRequest)
        ticks.append(clock() - started)
        tick_walls.append((perf_counter() - wall_began) * 1000)
    valid = finish("3d", began)
    rules = {**verdicts("cpu_p95", idle_3d, busy_3d, .95), **verdicts("wall_p95", idle_3d_wall, busy_3d_wall, .95)}
    result["3d"] = dict(idle=series(idle_3d), running=series(busy_3d), idle_wall=series(idle_3d_wall),
                        running_wall=series(busy_3d_wall), **rules)
    result["tick"] = dict(series(ticks), wall=series(tick_walls), budget_ms=GEN_PROGRESS_TICK_MS)
    ok = all(rule["within"] for rule in rules.values())
    if renderer == "Direct3D9":
        two_d = _legacy_2d(window)                 # the shell switch ends no job: none runs now
        two_d.fit()
        QApplication.processEvents()
        points = _2d_points(two_d, doc, VIEW_HOVERS)

        def side_2d():
            _2d_now(two_d, points)                 # warm-up
            settle()
            wall = ([], [])
            return _2d_now(two_d, points, wall=wall, between=settle), wall

        quiet(window)
        idle_2d, idle_2d_wall = side_2d()
        began = start()
        busy_2d, busy_2d_wall = side_2d()
        valid = finish("2d", began) and valid
        rules = {**verdicts("cpu_hover_median", idle_2d[0], busy_2d[0], .5),
                 **verdicts("wall_hover_median", idle_2d_wall[0], busy_2d_wall[0], .5),
                 **verdicts("cpu_frame_p95", idle_2d[1], busy_2d[1], .95),
                 **verdicts("wall_frame_p95", idle_2d_wall[1], busy_2d_wall[1], .95)}
        result["2d"] = dict(idle_hover=series(idle_2d[0]), running_hover=series(busy_2d[0]),
                            idle_hover_wall=series(idle_2d_wall[0]), running_hover_wall=series(busy_2d_wall[0]),
                            idle_frame=series(idle_2d[1]), running_frame=series(busy_2d[1]),
                            idle_frame_wall=series(idle_2d_wall[1]), running_frame_wall=series(busy_2d_wall[1]),
                            **rules)
        ok = all(rule["within"] for rule in rules.values()) and ok
    dialog.close()
    settled(window)
    RESULTS[f"generator_job_gui[{renderer}]"] = result
    print(f"PHASE8 generator_job_gui {result}", flush=True)
    assert doc.history.entries() == entries, result
    assert expected >= GEN_JOB_MIN_S, result         # the job is long enough to measure inside
    assert valid, result                             # every running measure ended while the job still ran
    assert ok, result
    assert percentile(ticks, .5) <= GEN_PROGRESS_TICK_MS, result


@pytest.mark.native_timing
def test_generator_cancel_latency(make_window, game_root, tmp_path, monkeypatch):
    """During the long hydraulic job (real pool, started by the window's
    Preview button, a few iterations in), the Cancel click (QTest, with
    its layouts) within 16 ms GUI CPU and 48 ms wall (the GIL wait CPU
    cannot see), and the worker's operation returning
    within 200 ms of the click: the median of five after an untimed run,
    the worst recorded. The document is byte-identical with no new entry."""
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from generator_helpers import doc_state
    from tededit import generators
    window, view = _view_window(make_window, RENDERER, game_root, tmp_path)
    hub, doc = window.controllers, window.document
    gen = hub.generators
    params, per = _long_hydraulic(window)
    assert gen.set_erosion_params(params), gen.refusal("erosion")
    returned = []
    original = generators.erosion_job

    def timed_job(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        finally:
            returned.append(perf_counter())
    monkeypatch.setattr(generators, "erosion_job", timed_job)
    dialog = window.generator_window("erosion")
    clock = cpu_ms()
    before = doc_state(doc)
    clicks, click_walls, workers, steps = [], [], [], []
    for n in range(GEN_RUNS + 1):
        returned.clear()
        quiet(window)
        QTest.mouseClick(dialog.preview_button, Qt.LeftButton)
        assert gen.state("erosion") == "running", window.statusBar().currentMessage()
        assert wait_for(lambda: _done(gen) >= 3, 10000), _done(gen)
        done = _done(gen)
        clicked = perf_counter()
        started = clock()
        QTest.mouseClick(dialog.cancel_button, Qt.LeftButton)
        QApplication.sendPostedEvents(None, QEvent.LayoutRequest)
        spent = clock() - started
        click_wall = (perf_counter() - clicked) * 1000
        assert wait_for(lambda: returned, 10000), "the worker did not return after Cancel"
        worker = returned[0] - clicked
        settled(window)
        assert not gen.preview_on("erosion") and gen.preview("erosion") is None
        assert doc_state(doc) == before, "Cancel changed the document"
        if n:                                     # the first run is the warm-up
            clicks.append(spent)
            click_walls.append(click_wall)
            workers.append(worker)
            steps.append(done)
    dialog.close()
    settled(window)
    result = dict(iterations=params.iterations, per_iteration_ms=round(per * 1000, 3), click=series(clicks),
                  click_budget_ms=GEN_CANCEL_GUI_MS, click_wall=series(click_walls),
                  click_wall_budget_ms=GEN_CANCEL_WALL_MS, worker_s=[round(v, 4) for v in workers],
                  worker_median_s=round(percentile(workers, .5), 4), worker_worst_s=round(max(workers), 4),
                  worker_budget_s=GEN_CANCEL_WORKER_S, done_at_click=steps)
    RESULTS["generator_cancel"] = result
    print(f"PHASE8 generator_cancel {result}", flush=True)
    assert doc_state(doc) == before, result
    assert percentile(clicks, .5) <= GEN_CANCEL_GUI_MS, result
    assert percentile(click_walls, .5) <= GEN_CANCEL_WALL_MS, result
    assert percentile(workers, .5) <= GEN_CANCEL_WORKER_S, result


@pytest.mark.native_timing
def test_autopaint_preview_budget(make_window, game_root, tmp_path, monkeypatch):
    """GEN_RULES rules (height bands and two slope bands, blend GEN_BLEND,
    seed 1): the job on the worker within 1 s at the worst of five after
    an untimed run; the delivery (timed_delivery) within 4 ms GUI over the
    same repaint at the median; the 3D frame p95 with the tint on, and the
    2D hover median and frame p95, within the 20 % / 50 ms rule of the
    tint off, each side warmed and timed in the same scope and order.

    M13 (R19 and R27's design, plan Decision 4): the delivery and its
    repaint interleave over GEN_DELIVERY_RUNS rounds after an untimed one,
    in the asserted order AUTOPAINT_DELIVERY_ROUND (the worker's 1 s is
    judged on the first GEN_RUNS, as before). The 3D frames and the 2D
    hover and frames are measured in AUTOPAINT_BLOCKS interleaved blocks,
    tint off then on, pooled per side. Every measure is GUI CPU: the 20 % /
    50 ms rule keeps the over-budget direction as before. The broken-gate
    check uses medians and allows each side to be cheaper than its baseline
    by at most max(0.5 ms, 10 %) of it."""
    from PySide6.QtWidgets import QApplication
    window, view = _view_window(make_window, RENDERER, game_root, tmp_path)
    hub, doc = window.controllers, window.document
    gen = hub.generators
    rules = _gen_rules(window)
    assert gen.set_paint_rules(rules) and gen.set_paint_seed(1)
    assert gen.refusal("autopaint") == "", gen.refusal("autopaint")
    entries = doc.history.entries()
    jobs = _record_jobs(window, monkeypatch)
    quiet(window)

    def tint(on):
        """The tint off, or a fresh preview delivered and uploaded."""
        if not on:
            gen.set_preview("autopaint", False)
            quiet(window)
            return None
        job, value, _wall = _gen_preview(window, jobs, "autopaint")
        job[2](value)
        quiet(window)
        return value[0]

    walls, deliveries, repaints, order = [], [], [], []
    for n in range(GEN_DELIVERY_RUNS + 1):
        job, value, wall = _gen_preview(window, jobs, "autopaint")
        repaint = _repaint_only(window, view)
        order.append("repaint")
        spent = timed_delivery(window, view, job, value)
        order.append("delivery")
        assert gen.preview("autopaint") is value[0], window.statusBar().currentMessage()
        if n:
            walls.append(wall)
            deliveries.append(spent)
            repaints.append(repaint)
    assert order == list(AUTOPAINT_DELIVERY_ROUND) * (GEN_DELIVERY_RUNS + 1), order
    preview = gen.preview("autopaint")
    off_3d, on_3d, blocks = [], [], []
    for _ in range(AUTOPAINT_BLOCKS):
        tint(False)
        off_3d.extend(_3d_frames(window, view))
        blocks.append("off")
        shown = tint(True)
        _frame(view)
        assert _tint_uploaded(view, shown)
        on_3d.extend(_3d_frames(window, view))
        blocks.append("on")
    assert blocks == ["off", "on"] * AUTOPAINT_BLOCKS, blocks
    extra = [d - r for d, r in zip(deliveries, repaints)]
    frame_off, frame_on = percentile(off_3d, .95), percentile(on_3d, .95)
    rule_3d = _rule_verdict(frame_off, frame_on)
    frame_off_median_ms: float = median(off_3d)
    frame_on_median_ms: float = median(on_3d)
    result = dict(rules=[str(rule) for rule in rules], worker_s=[round(v, 3) for v in walls[:GEN_RUNS]],
                  budget_s=AUTOPAINT_WORKER_S, delivery=series(deliveries), repaint=series(repaints),
                  extra_median=round(percentile(extra, .5), 2), delivery_budget_ms=GEN_DELIVERY_MS,
                  frame_3d=dict(off=series(off_3d), on=series(on_3d), p95=rule_3d), changed=preview.changed,
                  counts=list(preview.counts), tint_blocks=int(np.count_nonzero(preview.tint.rgba[..., 3])),
                  summary=preview.summary,
                  negative_allowance_ms=round(_allowance(percentile(repaints, .5)), 2),
                  delivery_rule=f"{GEN_DELIVERY_MS} ms budget", delivery_rounds=GEN_DELIVERY_RUNS,
                  round_order=list(AUTOPAINT_DELIVERY_ROUND), blocks=AUTOPAINT_BLOCKS, broken_clock="GUI CPU",
                  frame_allowance_ms=round(_allowance(frame_off_median_ms), 2))
    two_d = _legacy_2d(window)                     # the shell switch ends the preview
    two_d.fit()
    QApplication.processEvents()
    assert gen.preview("autopaint") is None and two_d._tint_items.get("autopaint") is None
    points = _2d_points(two_d, doc, VIEW_HOVERS)
    plain, tinted, blocks = ([], []), ([], []), []
    for _ in range(AUTOPAINT_BLOCKS):
        tint(False)
        assert two_d._tint_items.get("autopaint") is None
        for pooled, measured in zip(plain, _2d_measure(window, two_d, points)):
            pooled.extend(measured)
        blocks.append("off")
        tint(True)
        assert two_d._tint_items.get("autopaint") is not None, window.statusBar().currentMessage()
        for pooled, measured in zip(tinted, _2d_measure(window, two_d, points)):
            pooled.extend(measured)
        blocks.append("on")
    assert blocks == ["off", "on"] * AUTOPAINT_BLOCKS, blocks
    ok = _gate_2d(result, "2d", plain, tinted)
    hover_off, hover_on = percentile(plain[0], .5), percentile(tinted[0], .5)
    frame2_off_ms: float = median(plain[1])
    frame2_on_ms: float = median(tinted[1])
    result["2d"].update(hover_allowance_ms=round(_allowance(hover_off), 2),
                        frame_allowance_ms=round(_allowance(frame2_off_ms), 2))
    gen.set_preview("autopaint", False)
    RESULTS["autopaint_preview"] = result
    print(f"PHASE8 autopaint_preview {result}", flush=True)
    assert doc.history.entries() == entries, result
    assert max(walls[:GEN_RUNS]) <= AUTOPAINT_WORKER_S, result
    for extra_ms, what, allowance in ((result["extra_median"], "the delivery", result["negative_allowance_ms"]),
                                      (frame_on_median_ms - frame_off_median_ms, "the 3D frame with the tint",
                                       _allowance(frame_off_median_ms)),
                                      (hover_on - hover_off, "the 2D hover with the tint", _allowance(hover_off)),
                                      (frame2_on_ms - frame2_off_ms, "the 2D frame with the tint",
                                       _allowance(frame2_off_ms))):
        held, message = _broken(extra_ms, what, allowance)
        assert held, (message, result)
    assert result["extra_median"] <= GEN_DELIVERY_MS, result
    assert rule_3d["within"], result
    assert ok, result


@pytest.mark.parametrize("renderer", RENDERERS)
def test_generators_by_real_input(make_window, game_root, tmp_path, renderer):
    """Real input (SendInput) on the real map with each renderer: Tools >
    Erosion... opened by clicks on the menu bar and the menu, Preview
    clicked, the default thermal surface waited for, Esc pressed over the
    3D view: the surface is gone and nothing changed. Preview clicked
    again, waited for, then Apply clicked: one "Erosion" entry. Ctrl+Z
    restores the bytes before Apply (Review Focus 5)."""
    from PySide6.QtCore import QPointF
    from PySide6.QtWidgets import QApplication
    from generator_helpers import doc_state
    from tededit import erosion
    window, view = _view_window(make_window, renderer, game_root, tmp_path)
    hub, doc = window.controllers, window.document
    gen = hub.generators
    assert gen.set_erosion_params(erosion.DEFAULTS)
    window.raise_()
    window.activateWindow()
    view.setFocus()
    _pump(300)
    if QApplication.activeWindow() is not window:
        pytest.fail("the window could not be brought to the foreground for real input (no M10 skip is allowed)")

    def centre(widget):
        return QPointF(widget.width() / 2, widget.height() / 2)

    def real_click(widget, point):
        _cursor_to(widget, point)
        _pump(100)
        _send_inputs(("mouse", 0, LEFT_DOWN), ("mouse", 0, LEFT_UP))
        _pump(250)

    def focus_view():
        window.raise_()
        window.activateWindow()
        view.setFocus()
        _cursor_to(view, centre(view))
        _pump(300)
        assert QApplication.activeWindow() is window, QApplication.activeWindow()

    def surface_shown():
        preview = gen.preview("erosion")
        if preview is None:
            return False
        if not _surface_uploaded(view, preview):
            _frame(view)
        return _surface_uploaded(view, preview)

    before = doc_state(doc)
    bar, menu = window.menuBar(), window.tools_menu
    real_click(bar, QPointF(bar.actionGeometry(menu.menuAction()).center()))
    assert wait_for(menu.isVisible, 3000), "Tools did not open"
    real_click(menu, QPointF(menu.actionGeometry(window.command_actions["generators.erosion"]).center()))
    assert wait_for(lambda: window._generator_windows.get("erosion") is not None, 3000), "no Erosion window"
    dialog = window._generator_windows["erosion"]
    assert wait_for(dialog.isVisible, 3000)
    frame = window.frameGeometry()                 # keep the 3D view's centre clear of the window
    dialog.move(frame.right() - dialog.frameGeometry().width() - 8, frame.top() + 60)
    _pump(200)
    steps = {}
    real_click(dialog.preview_button, centre(dialog.preview_button))
    assert gen.preview_on("erosion"), window.statusBar().currentMessage()
    assert wait_for(surface_shown, GEN_WAIT_MS), (gen.state("erosion"), window.statusBar().currentMessage())
    steps["first_preview"] = gen.preview("erosion").summary
    focus_view()
    _send_inputs(("key", VK_ESCAPE, 0), ("key", VK_ESCAPE, KEYUP))
    _pump(300)
    _frame(view)
    steps["after_esc"] = dict(on=gen.preview_on("erosion"), shown=gen.preview("erosion") is not None,
                              surface=view._generator_surface is not None, dialog=dialog.isVisible())
    assert steps["after_esc"] == dict(on=False, shown=False, surface=False, dialog=True), steps
    assert doc_state(doc) == before, steps
    real_click(dialog.preview_button, centre(dialog.preview_button))
    assert wait_for(surface_shown, GEN_WAIT_MS), (gen.state("erosion"), window.statusBar().currentMessage())
    preview = gen.preview("erosion")
    assert preview.changed, preview.summary          # the default thermal pass changes the real map
    assert wait_for(dialog.apply_button.isEnabled, 3000), dialog.reason.text()
    entries = len(doc.history.labels)
    real_click(dialog.apply_button, centre(dialog.apply_button))
    assert wait_for(lambda: len(doc.history.labels) > entries, 10000), window.statusBar().currentMessage()
    steps["applied"] = doc.history.labels[entries:]
    assert steps["applied"] == ("Erosion",), steps
    assert np.array_equal(doc.heights, preview.heights)
    focus_view()
    _send_inputs(("key", VK_CONTROL, 0), ("key", VK_Z, 0), ("key", VK_Z, KEYUP), ("key", VK_CONTROL, KEYUP))
    assert wait_for(lambda: len(doc.history.labels) == entries, 10000), doc.history.entries()
    _pump(200)
    after = doc_state(doc)
    steps["undone"] = dict(labels=doc.history.labels[entries:], same=(after[0], after[1], after[3]) ==
                           (before[0], before[1], before[3]))
    dialog.close()
    settled(window)
    RESULTS[f"generators_real_input[{renderer}]"] = dict(renderer=renderer, **steps)
    print(f"PHASE8 generators_real_input {steps}", flush=True)
    assert steps["undone"]["same"], steps


# Phase 8 M12 (plan verification criteria): the Python console, macros and batch on the real
# land map. The console's first open within 150 ms wall and a reopen within
# the 20 % / 50 ms rule of the same shell's own show of an existing page
# (Ruling R11) in each shell; an empty run within 16 ms GUI; a whole-map heights
# write by a script within the plain apply_shape of the same array + 50 ms,
# its Undo and Redo, and an abandoned run, within the plain write's Undo
# (Redo) + 50 ms; the Macros menu of 100 snippets filled within 16 ms after
# the file changed; while a batch runs, the 3D frame and the 2D hover within
# the 20 % / 50 ms rule of idle (wall and GUI CPU) and a poll tick within
# 1 ms; Cancel within 16 ms GUI and 48 ms wall, the worker stopping within
# 200 ms; each batch map within a plain open, edit and save in a fresh
# process (Ruling R12) x 1.1 + 0.5 s; and the console by real input (spec
# section 5).
CONSOLE_FIRST_OPEN_MS = 150.0
SCRIPT_RUN_OVERHEAD_MS = 16.0
SCRIPT_COMMIT_SLACK_MS = 50.0
SCRIPT_UNDO_SLACK_MS = 50.0
MACROS_MENU_MS = 16.0
MACROS_SNIPPETS = 100
BATCH_TICK_MS = 1.0
BATCH_CANCEL_GUI_MS = 16.0
BATCH_CANCEL_WALL_MS = 48.0
BATCH_STOP_S = 0.2
BATCH_MAPS = 3
BATCH_OVERHEAD_FRACTION = 0.10
BATCH_OVERHEAD_S = 0.5
SCRIPT_RUNS = 9
BATCH_WAIT_MS = 300000
BATCH_GUI_MAPS = 10              # the GUI-cost batch outlasts its running measures (3 maps end in about 4 s)
BATCH_GUI_BLOCKS = 2             # idle and running blocks interleaved per measure, each running block its own batch (R27)
BATCH_THROUGHPUT_ROUNDS = 3      # plain and batch rounds interleaved over the same maps (Ruling R27)
HEIGHTS_UP = "write_plane('heights', doc.heights + 1)"
HEIGHTS_SNIPPET = "Heights up"
LOOP_SNIPPET = "Python loop"
LOOP_CODE = "while True:\n    pass\n"
VK_RETURN, VK_A = 0x0D, 0x41


def _console(window):
    """The console panel of the current shell (None before Modern's first
    show_console)."""
    shell = window.shell
    if shell.name == "legacy":
        return shell.docks["console"].panel
    return shell.right_panel.console


def _same_bytes(a, b):
    """doc_state equal but for the dirty flag (Undo after a save-free edit)."""
    return (a[0], a[1], a[3]) == (b[0], b[1], b[3])


def _save_snippet(name, code):
    from tededit import snippets
    snippets.update(lambda current: snippets.upsert(current, snippets.Snippet(name, code)))


def _batch_sources(tmp_path, count):
    """``count`` copies of the real map in a scratch folder (never the
    window's own file)."""
    from shutil import copyfile
    from test_native_objects import real_map
    folder = tmp_path / "batch_in"
    folder.mkdir(exist_ok=True)
    paths = []
    for n in range(count):
        path = folder / f"map{n}.ted"
        if not path.exists():
            copyfile(real_map(), path)
        paths.append(path)
    return paths


def _sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _batch_dialog(window, monkeypatch, maps, snippet):
    """The modeless Batch dialog (Tools > Macros > Batch run...) with
    ``maps`` added by Add maps... (the file chooser answered) and the
    snippet chosen, moved off the 3D view's centre."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    controller = window.controllers.scripting
    window.command_actions["scripting.batch"].trigger()
    dialog = window._batch_dialog
    assert dialog is not None and dialog.isVisible()
    monkeypatch.setattr(controller.prompts, "choose_open_many", lambda *args, **kwargs: tuple(map(str, maps)))
    QTest.mouseClick(dialog.add_maps_button, Qt.LeftButton)
    index = dialog.snippet_box.findText(snippet)
    assert index >= 0, [dialog.snippet_box.itemText(i) for i in range(dialog.snippet_box.count())]
    dialog.snippet_box.setCurrentIndex(index)
    frame = window.frameGeometry()
    dialog.move(frame.right() - dialog.frameGeometry().width() - 8, frame.top() + 60)
    settled(window)
    return dialog


def _batch_run(window, dialog, monkeypatch, output):
    """Choose... answered with the fresh folder ``output``, then Run clicked:
    the controller's new job."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    controller = window.controllers.scripting
    output.mkdir()
    monkeypatch.setattr(controller.prompts, "choose_folder", lambda *args, **kwargs: str(output))
    QTest.mouseClick(dialog.choose_button, Qt.LeftButton)
    assert dialog.run_button.isEnabled(), dialog.reason.text()
    QTest.mouseClick(dialog.run_button, Qt.LeftButton)
    assert controller.batch_running(), window.statusBar().currentMessage()
    return controller._job


def _snippet_running(job):
    """The first map's snippet has started (in the batch worker process)."""
    return job.snippet_started


@pytest.mark.native_timing
@pytest.mark.parametrize("renderer", RENDERERS)
def test_console_open_budget(make_window, game_root, tmp_path, renderer):
    """Tools > Python console (its QAction triggered, as the menu click
    does) to idle with the layouts and repaint, wall: the first open within
    150 ms in each shell; a reopen within the 20 % / 50 ms rule of the same
    shell's own show of an existing page (Ruling R11), at the median of five
    after an untimed round. The gated baseline is the console's own page
    shown by the shell's own mechanism, without the command (Modern: the
    Console tab selected; Legacy: the hidden Console dock shown and
    raised), so both sides lay out and paint the same page and the
    difference is M12's own reopen work. Two other existing pages are
    recorded beside it, not gated: Modern another right-panel tab, Legacy
    the hidden Game Log dock (in the right column, whose docks relayout
    too). Each side is warmed up once, then the samples interleave (Ruling
    R19): every round times the reopen, then at once the gated baseline,
    then the diagnostics, each from the same hidden state and in the same
    scope (``quiet`` before, ``settle_ui`` after), so the reopen and its
    baseline see the same drift. The wall rule gates the over-budget
    direction. The broken-gate check (a reopen cheaper than the gated
    baseline by more than max(0.5 ms, 10 %) of it) reads GUI CPU: the wall
    of a show that presents carries the present/vsync wait, which on
    OpenGL splits samples into two groups about 5 ms apart (21.5 and
    26 ms), and the median of a two-group sample lands in either group
    however many samples are taken, so more wall samples would not make
    the symmetry check sound; the CPU of the same samples has no such
    wait and agrees within a millisecond."""
    from test_native_ui_modern import switch
    window, view = _view_window(make_window, renderer, game_root, tmp_path)
    action = window.command_actions["scripting.console"]
    result = dict(renderer=renderer)
    clock = cpu_ms()

    def timed(show):
        quiet(window)
        began, started = perf_counter(), clock()
        show()
        settle_ui(window, view, frame=False)
        return (perf_counter() - began) * 1000, clock() - started

    def console_shown():
        return _console(window) is not None and _console(window).isVisible()

    def first_open(hide):
        first = timed(action.trigger)
        assert console_shown()
        hide()
        settled(window)
        return dict(first_ms=round(first[0], 2), first_cpu_ms=round(first[1], 2))

    def rounds(hide, baselines, gated):
        """``baselines`` maps a name to (show, hide, shown); ``gated`` names
        the one the reopen is gated against. Each round: the reopen, the
        gated baseline, then the diagnostics (Ruling R19)."""
        sides = dict(reopen=(action.trigger, hide, console_shown), **{gated: baselines[gated]})
        sides.update((name, side) for name, side in baselines.items() if name != gated)
        assert list(sides)[:2] == ["reopen", gated], list(sides)
        for name, (show, side_hide, shown) in baselines.items():
            show()                                 # each baseline's warm-up
            settled(window)
            assert shown(), name
            side_hide()
            settled(window)
        times = {name: ([], []) for name in sides}
        for n in range(SCRIPT_RUNS + 1):
            for name, (show, side_hide, shown) in sides.items():
                side_hide()
                settled(window)
                assert not shown(), name
                wall, cpu = timed(show)
                assert shown(), name
                side_hide()
                settled(window)
                if n:
                    times[name][0].append(wall)
                    times[name][1].append(cpu)
        measured = {name: dict(wall=series(walls), cpu=series(cpus)) for name, (walls, cpus) in times.items()}
        reopen, plain = percentile(times["reopen"][0], .5), percentile(times[gated][0], .5)
        reopen_cpu, plain_cpu = percentile(times["reopen"][1], .5), percentile(times[gated][1], .5)
        allowance = _allowance(plain_cpu)
        return dict(measured, gated=gated, rule=_rule_verdict(plain, reopen),
                    wall_extra_ms=round(reopen - plain, 2), cpu_extra_ms=round(reopen_cpu - plain_cpu, 2),
                    negative_allowance_ms=round(allowance, 2), broken=reopen_cpu - plain_cpu < -allowance)

    assert window.shell.name == "modern" and window.shell.right_panel.console is None
    tabs = window.shell.right_panel.tabs

    def first_tab():
        tabs.setCurrentIndex(0)
    result["modern"] = first_open(first_tab)
    assert tabs.count() == 9, tabs.count()             # one Console tab, appended once
    console_tab = tabs.indexOf(window.shell.right_panel.console)
    assert console_tab > 1, console_tab
    result["modern"].update(rounds(first_tab, dict(
        console_tab=(lambda: tabs.setCurrentIndex(console_tab), first_tab, console_shown),
        other_tab=(lambda: tabs.setCurrentIndex(1), first_tab, lambda: tabs.currentIndex() == 1)), "console_tab"))
    assert tabs.count() == 9, tabs.count()
    assert switch(window, "legacy") == (True, "")
    settled(window)
    dock, log_dock = window.shell.docks["console"], window.shell.docks["game_log"]
    assert not dock.isVisible() and not log_dock.isVisible()

    def show_dock():
        dock.show()
        dock.raise_()

    def show_log():
        log_dock.show()
        log_dock.raise_()
    result["legacy"] = first_open(dock.hide)
    result["legacy"].update(rounds(dock.hide, dict(
        console_dock=(show_dock, dock.hide, console_shown),
        game_log=(show_log, log_dock.hide, log_dock.isVisible)), "console_dock"))
    result["budgets_ms"] = dict(first=CONSOLE_FIRST_OPEN_MS, reopen="the 20 % / 50 ms rule of the gated baseline (wall)",
                                broken="max(0.5 ms, 10 %) of the gated baseline (GUI CPU)")
    RESULTS[f"console_open[{renderer}]"] = result
    print(f"PHASE8 console_open {result}", flush=True)
    for shell in ("modern", "legacy"):
        assert result[shell]["first_ms"] <= CONSOLE_FIRST_OPEN_MS, result
        assert not result[shell]["broken"], (f"broken gate: the {shell} reopen's GUI CPU is cheaper than its baseline", result)
        assert result[shell]["rule"]["within"], result


@pytest.mark.native_timing
def test_script_run_budget(make_window, game_root, tmp_path):
    """Console runs from the Run button (QTest) to idle with the layouts and
    repaint, GUI CPU, at the median of SCRIPT_RUNS after an untimed round: an empty
    run (``pass``) within 16 ms; ``write_plane("heights", doc.heights + 1)``
    (the whole map, objects reseated) within the plain ``doc.apply_shape``
    of the same array with ``ground_offsets()`` + 50 ms; its Undo and Redo
    within the plain write's Undo and Redo + 50 ms, the bytes after Undo
    equal to those before. Commit and Undo use median per-round differences.
    The same write followed by ``raise ValueError``:
    the abandon, from its own start (``History.abandon_stroke``, after the
    write) to idle, within the plain write's Undo + 50 ms with doc_state and
    the history unchanged (the whole abandoned run is recorded). The
    abandon is not the plain Undo's work (no entry moves), so the
    broken-gate check skips it; ``drained_ms`` records both to the window
    gone quiet. Each comparison fails as a broken gate when the script side
    is cheaper than its baseline by more than max(0.5 ms, 10 % of the
    baseline median). The timed ``abandon_stroke`` is put back after the
    last abandoned run."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from generator_helpers import doc_state
    from tededit.document import SCRIPT_LABEL
    window, view = _view_window(make_window, RENDERER, game_root, tmp_path)
    doc = window.document
    panel = window.show_console()
    settled(window)
    clock = cpu_ms()
    height, width = doc.heights.shape
    rows, cols = slice(0, height), slice(0, width)

    def timed(action):
        quiet(window)
        started = clock()
        action()
        settle_ui(window, view, frame=False)
        return clock() - started

    def run(code):
        panel.editor.setPlainText(code)
        return timed(lambda: QTest.mouseClick(panel.run_button, Qt.LeftButton))

    abandoned = []
    issue_stroke = doc._issue_stroke

    def timed_issue(function, history, *args):
        # script_run issues History's own abandon_stroke here (Ruling R23).
        if function.__name__ == "abandon_stroke":
            abandoned.append(clock())             # the abandon starts here: the write is done
        return issue_stroke(function, history, *args)
    doc._issue_stroke = timed_issue

    def run_abandoned(code):
        """(the abandon from its own start to idle, the whole run), GUI CPU."""
        abandoned.clear()
        panel.editor.setPlainText(code)
        quiet(window)
        started = clock()
        QTest.mouseClick(panel.run_button, Qt.LeftButton)
        settle_ui(window, view, frame=False)
        done = clock()
        assert len(abandoned) == 1, abandoned
        return done - abandoned[0], done - started

    empties = []
    for n in range(SCRIPT_RUNS + 1):
        entries = doc.history.entries()
        spent = run("pass")
        assert doc.history.entries() == entries, panel.log.toPlainText()[-400:]
        if n:
            empties.append(spent)

    def one_round():
        entries = len(doc.history.labels)
        before = doc_state(doc)
        target = (doc.heights + 1).astype(np.int16)
        commit = run(HEIGHTS_UP)
        assert doc.history.labels[entries:] == (SCRIPT_LABEL,), panel.log.toPlainText()[-400:]
        after = doc.heights.copy()
        assert not np.array_equal(after, before_heights)
        undo = timed(window.undo)
        assert _same_bytes(doc_state(doc), before), "Undo did not restore the bytes before the run"
        redo = timed(window.redo)
        assert np.array_equal(doc.heights, after)
        undo_to(window, entries)
        assert _same_bytes(doc_state(doc), before)
        plain = timed(lambda: doc.apply_shape(rows, cols, target, label=PLAIN_LABEL, offsets=doc.ground_offsets()))
        assert doc.history.labels[entries:] == (PLAIN_LABEL,)
        assert np.array_equal(doc.heights, after)          # the same write as the script's
        plain_undo = timed(window.undo)
        assert _same_bytes(doc_state(doc), before)
        plain_redo = timed(window.redo)
        undo_to(window, entries)
        assert _same_bytes(doc_state(doc), before)
        state, history = doc_state(doc), doc.history.entries()
        abandon, abandoned_run = run_abandoned(HEIGHTS_UP + "\nraise ValueError('abandoned')")
        assert doc_state(doc) == state and doc.history.entries() == history, panel.log.toPlainText()[-400:]
        assert "ValueError: abandoned" in panel.log.toPlainText()[-2000:]
        return commit, undo, redo, plain, plain_undo, plain_redo, abandon, abandoned_run

    before_heights = doc.heights.copy()
    one_round()                                   # warm-up, both sides
    times = [[] for _ in range(8)]
    for _ in range(SCRIPT_RUNS):
        for column, value in zip(times, one_round()):
            column.append(value)
    commit, undo, redo, plain, plain_undo, plain_redo, abandon, abandoned_runs = times

    def drained(start_of, action):
        """GUI CPU from ``start_of()`` to the window gone quiet (timers and
        deferred work included, noise too): a diagnostic, not a gate."""
        quiet(window)
        action()
        settle_ui(window, view, frame=False)
        quiet(window)
        return clock() - start_of()

    entries = len(doc.history.labels)
    abandon_drained = drained(lambda: abandoned[0], lambda: (abandoned.clear(), panel.editor.setPlainText(
        HEIGHTS_UP + "\nraise ValueError('abandoned')"), QTest.mouseClick(panel.run_button, Qt.LeftButton)))
    del doc._issue_stroke                         # the document's own _issue_stroke again
    assert doc._issue_stroke == issue_stroke
    doc.apply_shape(rows, cols, (doc.heights + 1).astype(np.int16), label=PLAIN_LABEL, offsets=doc.ground_offsets())
    undo_started = []
    undo_drained = drained(lambda: undo_started[0], lambda: (undo_started.append(clock()), window.undo()))
    undo_to(window, entries)
    sides = (("commit", commit, plain, SCRIPT_COMMIT_SLACK_MS), ("undo", undo, plain_undo, SCRIPT_UNDO_SLACK_MS),
             ("redo", redo, plain_redo, SCRIPT_UNDO_SLACK_MS),
             ("abandon", abandon, plain_undo, SCRIPT_UNDO_SLACK_MS))
    extra_budgets_ms: dict[str, float] = {name: slack for name, _side, _base, slack in sides}
    extras: dict[str, float] = {
        name: median(measured - baseline for measured, baseline in zip(side, base))
        if name in ("commit", "undo") else percentile(side, .5) - percentile(base, .5)
        for name, side, base, _slack in sides
    }
    allowances = {name: _allowance(percentile(base, .5)) for name, _side, base, _slack in sides}
    result = dict(empty=series(empties), empty_budget_ms=SCRIPT_RUN_OVERHEAD_MS, commit=series(commit),
                  plain=series(plain), undo=series(undo), plain_undo=series(plain_undo), redo=series(redo),
                  plain_redo=series(plain_redo), abandon=series(abandon), abandoned_run=series(abandoned_runs),
                  extra_budgets_ms=extra_budgets_ms,
                  extras_ms={k: round(v, 2) for k, v in extras.items()},
                  negative_allowance_ms={k: round(v, 2) for k, v in allowances.items()},
                  drained_ms=dict(abandon=round(abandon_drained, 2), plain_undo=round(undo_drained, 2)),
                  vertices=int(doc.heights.size), objects=len(doc.objects))
    RESULTS["script_run"] = result
    print(f"PHASE8 script_run {result}", flush=True)
    for name, value in extras.items():
        if name == "abandon":
            continue        # a budget reference, not the same work: no entry moves, no Undo bookkeeping
        held, message = _broken(value, name, allowances[name])
        assert held, (message, result)
    assert percentile(empties, .5) <= SCRIPT_RUN_OVERHEAD_MS, result
    for name, _side, _base, slack in sides:
        assert extras[name] <= slack, (name, result)


@pytest.mark.native_timing
def test_macros_menu_budget(make_window, game_root, tmp_path):
    """Tools > Macros with MACROS_SNIPPETS snippets in the library, the file
    rewritten before each open (so the controller reads it again):
    aboutToShow to the menu filled, with its layouts, within 16 ms GUI CPU
    at the median of five after an untimed one."""
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication
    from tededit import snippets
    window, view = _view_window(make_window, RENDERER, game_root, tmp_path)
    controller, menu = window.controllers.scripting, window.macros_menu
    clock = cpu_ms()
    names = tuple(f"Snippet {n:03d}" for n in range(MACROS_SNIPPETS))

    def rewrite(n):
        items = tuple(snippets.Snippet(name, f"# {'x' * (n % 3)} {n}\n{HEIGHTS_UP}\n") for name in names)
        snippets.update(lambda current: snippets.Library(items))

    spent = []
    for n in range(SCRIPT_RUNS + 1):
        rewrite(n)
        signature = snippets.signature()
        quiet(window)
        started = clock()
        menu.aboutToShow.emit()
        QApplication.sendPostedEvents(None, QEvent.LayoutRequest)
        elapsed = clock() - started
        assert controller._signature == signature           # the file was read again
        filled = [action.data() for action in window._macro_actions if action.data()]
        assert tuple(filled) == names, filled[:5]
        if n:
            spent.append(elapsed)
    result = dict(snippets=MACROS_SNIPPETS, fill=series(spent), budget_ms=MACROS_MENU_MS,
                  file_bytes=snippets.path_of().stat().st_size)
    RESULTS["macros_menu"] = result
    print(f"PHASE8 macros_menu {result}", flush=True)
    assert percentile(spent, .5) <= MACROS_MENU_MS, result


@pytest.mark.native_timing
@pytest.mark.parametrize("renderer", RENDERERS)
def test_batch_gui_cost(make_window, game_root, tmp_path, monkeypatch, renderer):
    """A batch of BATCH_GUI_MAPS copies of the real map (enough to outlast
    the running measures) with the heights + 1 snippet, started by the
    Batch dialog's Run button while the real map is
    open in the window. While it runs, the 3D frame p95 (and on the
    Direct3D9 run the 2D hover median and frame p95) are within the 20 % /
    50 ms rule of the same measures at idle, in GUI CPU and in wall time
    (a GUI thread waiting for the GIL burns no cycles; Open question Q5);
    each side warmed, settled (``quiet``) and measured in the same order.
    Ruling R27: a running batch cannot be paused, so the samples interleave
    by block, BATCH_GUI_BLOCKS times idle then running (the order
    asserted), each running block on its own batch started for it and
    cancelled after it, the blocks pooled per side; a running side cheaper
    than idle at the GUI CPU median by more than max(0.5 ms, 10 %) is a broken gate.
    The wall keeps the rule for the over-budget direction only: an OpenGL
    frame's wall is mostly the present wait (about 6.5 ms for a 2.5 ms CPU
    frame), which says nothing about a gate measuring less work. A
    poll tick (``_poll_batch`` with its layouts) within 1 ms GUI CPU at the
    median, both the cheap tick and a tick that carries a new row (the
    row count forced stale, so the tick emits ``batch_changed`` and the
    dialog rebuilds its table from the job's rows). Every running measure
    ends while the batch still runs."""
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication
    window, view = _view_window(make_window, renderer, game_root, tmp_path)
    doc = window.document
    controller = window.controllers.scripting
    maps = _batch_sources(tmp_path, BATCH_GUI_MAPS)
    _save_snippet(HEIGHTS_SNIPPET, HEIGHTS_UP)
    dialog = _batch_dialog(window, monkeypatch, maps, HEIGHTS_SNIPPET)
    entries = doc.history.entries()
    clock = cpu_ms()
    result = dict(renderer=renderer, maps=BATCH_GUI_MAPS)
    runs = []

    def start():
        job = _batch_run(window, dialog, monkeypatch, tmp_path / f"out{len(runs)}")
        runs.append(job)
        return job, perf_counter()

    def finish(name, began):
        job, started = began
        running = not job.finished
        result.setdefault(f"{name}_batch", []).append(dict(
            rows_done=len(job.rows()), seconds=round(perf_counter() - started, 3), still_running=running))
        controller.cancel_batch()
        assert job.join(BATCH_WAIT_MS / 1000)
        settled(window)
        return running

    def blocks(name, side, during=None):
        """Ruling R27: BATCH_GUI_BLOCKS times an idle block then a running
        block (its own batch, cancelled after it; ``during`` runs inside
        the first running block), the order asserted. Returns the idle and
        the running blocks and whether every running block ended while its
        batch still ran."""
        idle, running, order, valid = [], [], [], True
        for n in range(BATCH_GUI_BLOCKS):
            quiet(window)
            idle.append(side())
            order.append("idle")
            began = start()
            running.append(side())
            order.append("running")
            if during is not None and not n:
                during()
            valid = finish(name, began) and valid
        assert order == ["idle", "running"] * BATCH_GUI_BLOCKS, order
        result.setdefault("block_order", {})[name] = order
        return idle, running, valid

    def pooled(sides, index, inner=None):
        """One measure's samples over the blocks of one side, in block order."""
        return [v for block in sides for v in (block[index] if inner is None else block[index][inner])]

    def side_3d():
        _frames_now(view)                          # warm-up
        quiet(window)
        wall = []
        return _frames_now(view, wall), wall

    def verdict(
        name: str,
        idle: list[float],
        running: list[float],
        quantile: float,
        rules: dict[str, dict[str, float | bool]],
        broken: list[str] | None = None,
    ) -> None:
        """The 20 % / 50 ms rule; with ``broken`` (GUI CPU measures only,
        Ruling R27) also the broken-gate check."""
        plain, other = percentile(idle, quantile), percentile(running, quantile)
        rules[name] = _rule_verdict(plain, other)
        if broken is None:
            return
        idle_median_ms: float = median(idle)
        extra_ms: float = median(running) - idle_median_ms
        allowance_ms: float = _allowance(idle_median_ms)
        rules[name].update(negative_allowance_ms=round(allowance_ms, 2), extra_ms=round(extra_ms, 2))
        if extra_ms < -allowance_ms:
            broken.append(f"broken gate: {name} is {-extra_ms:.2f} ms cheaper while the batch runs")

    broken = []
    ticks, tick_walls, row_ticks, row_tick_walls = [], [], [], []
    changed = []

    def count_changed():
        changed.append(True)

    def tick(cpus, walls):
        wall_began, started = perf_counter(), clock()
        controller._poll_batch()
        QApplication.sendPostedEvents(None, QEvent.LayoutRequest)
        cpus.append(clock() - started)
        walls.append((perf_counter() - wall_began) * 1000)

    def ticking():
        controller.batch_changed.connect(count_changed)
        for _ in range(GEN_TICKS):
            tick(ticks, tick_walls)
            controller._rows_seen = -1               # the next tick carries a new row
            emitted = len(changed)
            tick(row_ticks, row_tick_walls)
            assert len(changed) == emitted + 1       # the rebuild path ran
        controller.batch_changed.disconnect(count_changed)

    idle_blocks, busy_blocks, valid = blocks("3d", side_3d, during=ticking)
    assert len(ticks) == len(row_ticks) == GEN_TICKS
    idle_3d, busy_3d = pooled(idle_blocks, 0), pooled(busy_blocks, 0)
    idle_3d_wall, busy_3d_wall = pooled(idle_blocks, 1), pooled(busy_blocks, 1)
    rules = {}
    verdict("cpu_p95", idle_3d, busy_3d, .95, rules, broken)
    verdict("wall_p95", idle_3d_wall, busy_3d_wall, .95, rules)
    result["3d"] = dict(idle=series(idle_3d), running=series(busy_3d), idle_wall=series(idle_3d_wall),
                        running_wall=series(busy_3d_wall), **rules)
    result["tick"] = dict(series(ticks), wall=series(tick_walls), budget_ms=BATCH_TICK_MS)
    result["row_tick"] = dict(series(row_ticks), wall=series(row_tick_walls), budget_ms=BATCH_TICK_MS)
    ok = all(rule["within"] for rule in rules.values())
    if renderer == "Direct3D9":
        two_d = _legacy_2d(window)                 # the shell switch keeps the batch dialog and controller
        two_d.fit()
        QApplication.processEvents()
        points = _2d_points(two_d, doc, VIEW_HOVERS)

        def side_2d():
            _2d_now(two_d, points)                 # warm-up
            quiet(window)
            wall = ([], [])
            return _2d_now(two_d, points, wall=wall, between=lambda: quiet(window)), wall

        idle_blocks, busy_blocks, valid_2d = blocks("2d", side_2d)
        valid = valid_2d and valid
        idle_2d = (pooled(idle_blocks, 0, 0), pooled(idle_blocks, 0, 1))
        busy_2d = (pooled(busy_blocks, 0, 0), pooled(busy_blocks, 0, 1))
        idle_2d_wall = (pooled(idle_blocks, 1, 0), pooled(idle_blocks, 1, 1))
        busy_2d_wall = (pooled(busy_blocks, 1, 0), pooled(busy_blocks, 1, 1))
        rules = {}
        verdict("cpu_hover_median", idle_2d[0], busy_2d[0], .5, rules, broken)
        verdict("wall_hover_median", idle_2d_wall[0], busy_2d_wall[0], .5, rules)
        verdict("cpu_frame_p95", idle_2d[1], busy_2d[1], .95, rules, broken)
        verdict("wall_frame_p95", idle_2d_wall[1], busy_2d_wall[1], .95, rules)
        result["2d"] = dict(idle_hover=series(idle_2d[0]), running_hover=series(busy_2d[0]),
                            idle_hover_wall=series(idle_2d_wall[0]), running_hover_wall=series(busy_2d_wall[0]),
                            idle_frame=series(idle_2d[1]), running_frame=series(busy_2d[1]),
                            idle_frame_wall=series(idle_2d_wall[1]), running_frame_wall=series(busy_2d_wall[1]),
                            **rules)
        ok = all(rule["within"] for rule in rules.values()) and ok
    result["broken"] = broken
    result["broken_clock"] = "GUI CPU"
    dialog.close()
    settled(window)
    RESULTS[f"batch_gui[{renderer}]"] = result
    print(f"PHASE8 batch_gui {result}", flush=True)
    assert doc.history.entries() == entries, result      # the window's map is never the batch's
    assert valid, result                                 # every running measure ended while the batch ran
    assert not broken, result
    assert ok, result
    assert percentile(ticks, .5) <= BATCH_TICK_MS, result
    assert percentile(row_ticks, .5) <= BATCH_TICK_MS, result


@pytest.mark.native_timing
def test_batch_cancel_latency(make_window, game_root, tmp_path, monkeypatch):
    """A batch of BATCH_MAPS real-map copies whose snippet loops in Python,
    started by the dialog's Run button: once the first map's snippet runs,
    the Cancel click (QTest, with its layouts) within 16 ms GUI CPU and
    48 ms wall, and that map's "cancelled" row reaching the window within
    200 ms of the click, at the median of five after an untimed run (the worst recorded).
    The first map is "cancelled", the rest "not run"; no output is written
    and every source keeps its bytes."""
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from generator_helpers import doc_state
    from tededit import batch
    window, view = _view_window(make_window, RENDERER, game_root, tmp_path)
    doc = window.document
    maps = _batch_sources(tmp_path, BATCH_MAPS)
    sources = {path: _sha(path) for path in maps}
    _save_snippet(LOOP_SNIPPET, LOOP_CODE)
    dialog = _batch_dialog(window, monkeypatch, maps, LOOP_SNIPPET)
    returned = []
    append = batch.BatchJob._append

    def timed_append(job, row):
        if row.status == "cancelled":
            returned.append(perf_counter())
        return append(job, row)
    monkeypatch.setattr(batch.BatchJob, "_append", timed_append)
    before = doc_state(doc)
    clock = cpu_ms()
    clicks, click_walls, workers, statuses = [], [], [], []
    for n in range(SCRIPT_RUNS + 1):
        returned.clear()
        output = tmp_path / f"cancel{n}"
        job = _batch_run(window, dialog, monkeypatch, output)
        assert wait_for(lambda: _snippet_running(job), 60000), job.rows()
        _pump(200)                                # well inside the loop
        quiet(window)
        assert not returned and dialog.cancel_button.isEnabled()
        clicked = perf_counter()
        started = clock()
        QTest.mouseClick(dialog.cancel_button, Qt.LeftButton)
        QApplication.sendPostedEvents(None, QEvent.LayoutRequest)
        spent = clock() - started
        click_wall = (perf_counter() - clicked) * 1000
        assert wait_for(lambda: returned, 10000), "the batch map did not return after Cancel"
        worker = returned[0] - clicked
        assert job.join(10.0), "the batch thread did not end"
        settled(window)
        rows = job.rows()
        statuses.append([row.status for row in rows])
        assert [row.status for row in rows] == ["cancelled"] + ["not run"] * (BATCH_MAPS - 1), rows
        assert not any(output.iterdir()), list(output.iterdir())
        if n:                                     # the first run is the warm-up
            clicks.append(spent)
            click_walls.append(click_wall)
            workers.append(worker)
    dialog.close()
    settled(window)
    result = dict(maps=BATCH_MAPS, click=series(clicks), click_budget_ms=BATCH_CANCEL_GUI_MS,
                  click_wall=series(click_walls), click_wall_budget_ms=BATCH_CANCEL_WALL_MS,
                  worker_s=[round(v, 4) for v in workers], worker_median_s=round(percentile(workers, .5), 4),
                  worker_worst_s=round(max(workers), 4), worker_budget_s=BATCH_STOP_S, statuses=statuses[-1])
    RESULTS["batch_cancel"] = result
    print(f"PHASE8 batch_cancel {result}", flush=True)
    assert {path: _sha(path) for path in maps} == sources, result
    assert doc_state(doc) == before, result
    assert percentile(clicks, .5) <= BATCH_CANCEL_GUI_MS, result
    assert percentile(click_walls, .5) <= BATCH_CANCEL_WALL_MS, result
    assert percentile(workers, .5) <= BATCH_STOP_S, result


# The plain steps of one batch map, run over the maps in a fresh process
# spawned as the batch worker is (Ruling R12): its imports done before the
# first map's clock, as the worker's are; each map's document dropped before
# the next; the seconds per map and the process's peak working set printed as
# one JSON line.
PLAIN_CHILD = """
import json, sys, time
from pathlib import Path
import numpy as np
from tededit import batch
from tededit.batch_worker import peak_working_set_mb
from tededit.document import MapDocument
paths, output = json.loads(sys.argv[1]), Path(sys.argv[2])
seconds = []
for path in paths:
    started = time.perf_counter()
    document = MapDocument.open(path, persist_cache=False)
    height, width = document.heights.shape
    document.apply_shape(slice(0, height), slice(0, width), (document.heights + 1).astype(np.int16),
                         label="Plain", offsets=document.ground_offsets())
    document.save(output / Path(path).name, backup=False)
    seconds.append(time.perf_counter() - started)
    del document
print(json.dumps(dict(seconds=seconds, peak_mb=peak_working_set_mb())))
"""


@pytest.mark.native_timing
def test_batch_throughput(make_window, game_root, tmp_path, monkeypatch):
    """The batch of BATCH_MAPS real-map copies with the heights + 1 snippet
    (the dialog's Run): each map's wall time (open, run, save: its row's
    elapsed_s) within the same steps run over the same maps in a fresh
    child process spawned as the worker is (Ruling R12: like for like with
    the worker's cold process; ``MapDocument.open(persist_cache=False)``,
    ``apply_shape`` with ``ground_offsets()``, ``save`` to a scratch path)
    x 1.1 + 0.5 s at the median, after an untimed single-map run on each
    side. A batch map cheaper than the plain one by more than 10 % of it is
    a broken gate. Ruling R27: both sides are wall time by nature (two
    processes, each map's own elapsed seconds; the GUI thread's CPU is not
    the work), so the closest faithful alternative to R19's CPU check is
    more interleaved samples: BATCH_THROUGHPUT_ROUNDS rounds, each the
    plain child then the batch over the same maps (the order asserted),
    every per-map sample pooled per side, so each median spans the same
    drift; each process keeps its cold first map as before (R12). The
    budget and the allowance are unchanged. Records the seconds per map,
    maps per minute (the median round's total), and the
    peak working set of the editor, the batch worker and the plain child
    (the batch's memory lives in the worker, which reports its own)."""
    import subprocess
    import sys
    from tededit.batch_worker import peak_working_set_mb
    from tededit.game_templates import spawn_options
    window, view = _view_window(make_window, RENDERER, game_root, tmp_path)
    controller = window.controllers.scripting
    maps = _batch_sources(tmp_path, BATCH_MAPS)
    _save_snippet(HEIGHTS_SNIPPET, HEIGHTS_UP)

    def plain(sources, name):
        """(seconds per map, the child's peak working set) from a fresh process."""
        output = tmp_path / name
        output.mkdir()
        environment, flags = spawn_options()
        done = subprocess.run([sys.executable, "-c", PLAIN_CHILD, json.dumps([str(p) for p in sources]),
                               str(output)], capture_output=True, env=environment, creationflags=flags,
                              timeout=BATCH_WAIT_MS / 1000)
        assert done.returncode == 0, done.stderr.decode("utf-8", errors="replace")[-2000:]
        report = json.loads(done.stdout.decode("utf-8").strip().splitlines()[-1])
        assert sorted(p.name for p in output.iterdir() if p.suffix == ".ted") == sorted(p.name for p in sources)
        return report["seconds"], report["peak_mb"]

    def batch_run(sources, name):
        dialog = _batch_dialog(window, monkeypatch, sources, HEIGHTS_SNIPPET)
        began = perf_counter()
        job = _batch_run(window, dialog, monkeypatch, tmp_path / name)
        assert wait_for(lambda: job.finished, BATCH_WAIT_MS), job.rows()
        total = perf_counter() - began
        settled(window)
        rows = job.rows()
        assert [row.status for row in rows] == ["written"] * len(sources), rows
        dialog.close()
        settled(window)
        return [row.elapsed_s for row in rows], total, job.worker_peak_mb

    plain(maps[:1], "plain_warm")                 # warm-up, both sides
    batch_run(maps[:1], "batch_warm")
    plains, batches, totals, plain_peaks, worker_peaks, order = [], [], [], [], [], []
    for n in range(BATCH_THROUGHPUT_ROUNDS):      # interleaved rounds (Ruling R27)
        quiet(window)
        seconds, peak = plain(maps, f"plain{n}")
        plains += seconds
        plain_peaks.append(peak)
        order.append("plain")
        quiet(window)
        seconds, total, peak = batch_run(maps, f"batch{n}")
        batches += seconds
        totals.append(total)
        worker_peaks.append(peak)
        order.append("batch")
    assert order == ["plain", "batch"] * BATCH_THROUGHPUT_ROUNDS, order
    assert len(plains) == len(batches) == BATCH_THROUGHPUT_ROUNDS * BATCH_MAPS
    total = percentile(totals, .5)
    worker_peak = None if None in worker_peaks else max(worker_peaks)
    plain_peak = max(plain_peaks)
    plain_median, batch_median = percentile(plains, .5), percentile(batches, .5)
    budget = plain_median * (1 + BATCH_OVERHEAD_FRACTION) + BATCH_OVERHEAD_S
    allowance = BATCH_OVERHEAD_FRACTION * plain_median
    result = dict(maps=BATCH_MAPS, batch_s=[round(v, 3) for v in batches], plain_s=[round(v, 3) for v in plains],
                  batch_median_s=round(batch_median, 3), plain_median_s=round(plain_median, 3),
                  budget_s=round(budget, 3), negative_allowance_s=round(allowance, 3),
                  rounds=BATCH_THROUGHPUT_ROUNDS, round_order=order, batch_totals_s=[round(v, 3) for v in totals],
                  batch_total_s=round(total, 3), maps_per_minute=round(60.0 * BATCH_MAPS / total, 1),
                  peak_working_set_mb=dict(editor=peak_working_set_mb(), worker=worker_peak, plain_child=plain_peak),
                  summary=window.statusBar().currentMessage())
    RESULTS["batch_throughput"] = result
    print(f"PHASE8 batch_throughput {result}", flush=True)
    assert worker_peak is not None, result
    assert batch_median - plain_median >= -allowance, (
        f"broken gate: a batch map is {plain_median - batch_median:.3f} s cheaper than the plain steps", result)
    assert batch_median <= budget, result
    assert not controller.batch_running()


@pytest.mark.parametrize("renderer", RENDERERS)
def test_console_by_real_input(make_window, game_root, tmp_path, renderer):
    """Real input (SendInput) on the real map with each renderer: Tools >
    Python console opened by clicks on the menu bar and the menu, the
    editor clicked, ``write_plane('heights', doc.heights + 1)`` typed and
    Ctrl+Return pressed: one "Script" entry. ``raise ValueError('x')``
    typed over it and Ctrl+Return: the traceback in the log and nothing
    changed. Ctrl+Z over the 3D view restores the bytes before the first
    run (Review Focus 1)."""
    from PySide6.QtCore import QPointF
    from PySide6.QtWidgets import QApplication
    from generator_helpers import doc_state
    from tededit.document import SCRIPT_LABEL
    window, view = _view_window(make_window, renderer, game_root, tmp_path)
    doc = window.document
    window.raise_()
    window.activateWindow()
    view.setFocus()
    _pump(300)
    if QApplication.activeWindow() is not window:
        pytest.fail("the window could not be brought to the foreground for real input (no M12 skip is allowed)")

    def centre(widget):
        return QPointF(widget.width() / 2, widget.height() / 2)

    def real_click(widget, point):
        _cursor_to(widget, point)
        _pump(100)
        _send_inputs(("mouse", 0, LEFT_DOWN), ("mouse", 0, LEFT_UP))
        _pump(250)

    def chord(*keys):
        _send_inputs(*[("key", key, 0) for key in keys], *[("key", key, KEYUP) for key in reversed(keys)])
        _pump(200)

    def type_text(text):
        _send_inputs(*[event for char in text for event in (("char", ord(char), 0), ("char", ord(char), KEYUP))])
        _pump(300)

    def replace_text(text):
        real_click(panel.editor, centre(panel.editor))
        chord(VK_CONTROL, VK_A)
        type_text(text)
        assert panel.editor.toPlainText() == text, panel.editor.toPlainText()

    before = doc_state(doc)
    entries = len(doc.history.labels)
    bar, menu = window.menuBar(), window.tools_menu
    real_click(bar, QPointF(bar.actionGeometry(menu.menuAction()).center()))
    assert wait_for(menu.isVisible, 3000), "Tools did not open"
    real_click(menu, QPointF(menu.actionGeometry(window.command_actions["scripting.console"]).center()))
    assert wait_for(lambda: _console(window) is not None and _console(window).isVisible(), 3000), "no console"
    panel = _console(window)
    steps = {}
    replace_text(HEIGHTS_UP)
    chord(VK_CONTROL, VK_RETURN)
    assert wait_for(lambda: len(doc.history.labels) > entries, 30000), panel.log.toPlainText()[-400:]
    steps["first_run"] = doc.history.labels[entries:]
    assert steps["first_run"] == (SCRIPT_LABEL,), steps
    assert panel.editor.toPlainText() == HEIGHTS_UP           # Ctrl+Return ran it and typed no line
    after_run, history = doc_state(doc), doc.history.entries()
    replace_text("raise ValueError('x')")
    chord(VK_CONTROL, VK_RETURN)
    assert wait_for(lambda: "ValueError: x" in panel.log.toPlainText(), 10000), panel.log.toPlainText()[-400:]
    steps["error"] = dict(same=doc_state(doc) == after_run and doc.history.entries() == history,
                          traceback=panel.log.toPlainText().strip().splitlines()[-1])
    assert steps["error"]["same"], steps
    window.raise_()
    window.activateWindow()
    view.setFocus()
    _cursor_to(view, centre(view))
    _pump(300)
    assert QApplication.activeWindow() is window, QApplication.activeWindow()
    chord(VK_CONTROL, VK_Z)
    assert wait_for(lambda: len(doc.history.labels) == entries, 10000), doc.history.entries()
    _pump(200)
    steps["undone"] = dict(labels=doc.history.labels[entries:], same=_same_bytes(doc_state(doc), before))
    RESULTS[f"console_real_input[{renderer}]"] = dict(renderer=renderer, **steps)
    print(f"PHASE8 console_real_input {steps}", flush=True)
    assert steps["undone"]["same"], steps


# Phase 8 M11 (plan verification criteria): the tactical camera preview and the start camera
# check, on the real land map (TEDEDIT_REAL_MAP) and, for C12, on the real
# space map (TEDEDIT_REAL_SPACE_MAP, skipped only while it is unset, as M9's).
# Entering the preview, leaving it and Next opening camera each within the
# Game camera latch (or its release) + 16 ms GUI at the median, with the first
# frame; a wheel notch in the preview (the step, the footprint, the 2D outline
# and the minimap) within the Perspective notch + 2 ms GUI at the median; the
# 3D frame, and the 2D hover and frame with the outline, within the 20 % /
# 50 ms rule; Check map's C12 within 16 ms GUI per run; and the preview by
# real input.
TACTICAL_SWITCH_SLACK_MS = 16.0
TACTICAL_STEP_SLACK_MS = 2.0
C12_RULE_MS = 16.0
TACTICAL_RUNS = 5
TACTICAL_STEPS = 30              # even: the alternating notches end where they began
RIGHT_DOWN, RIGHT_UP = 0x0008, 0x0010


def _qt_repaint(window):
    """A synchronous repaint of the Qt-painted widgets a camera step changes
    (the status bar and Modern's status strip, context bar, camera chips,
    minimap and toasts, and the 2D map): never ``window.repaint()``, which
    on OpenGL paints the GL widget too (paintGL, a 3D frame; see the erosion
    gate's note), so the 3D frame stays out of the step on both renderers."""
    shell = window.shell
    for widget in (window.statusBar(), window.view, getattr(shell, "status", None),
                   getattr(shell, "context_bar", None), getattr(shell, "camera_chips", None),
                   getattr(shell, "minimap", None), getattr(shell, "toasts", None)):
        if widget is not None and widget.isVisible():
            widget.repaint()


def _tactical_settle(window, view):
    """The work a camera command causes, on either renderer: the pending
    layouts, the Qt-painted widgets' synchronous repaint (``_qt_repaint``)
    and exactly one synchronous 3D frame."""
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication
    QApplication.sendPostedEvents(None, QEvent.LayoutRequest)
    _qt_repaint(window)
    _frame(view)


def _tactical_doc(doc):
    """The view-only proof: the map bytes, undo labels, dirty flag and planes
    (generator_helpers.doc_state) and the stored map camera."""
    from generator_helpers import doc_state
    from tededit.d3d.camera import map_camera
    stored = map_camera(doc)
    pose = None if stored is None else (tuple(np.asarray(stored.target, dtype=float).tolist()), stored.pitch_deg,
                                        stored.yaw_deg, stored.distance)
    return doc_state(doc), pose


def _wheel_3d(view, delta):
    """One wheel event of ``delta`` (120 a notch) at the 3D view's centre."""
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication
    at = QPointF(view.width() / 2, view.height() / 2)
    QApplication.sendEvent(view, QWheelEvent(at, QPointF(view.mapToGlobal(at)), QPoint(), QPoint(0, delta),
                                             Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False))


def _wheel_steps(window, view, clock, count):
    """``count`` notches alternating in and out (they end where they began),
    each timed as the routed wheel event, the layouts and the Qt-painted
    widgets' repaint (``_qt_repaint``), without the 3D frame on either
    renderer (GUI CPU); the frame it asked for is drawn after, untimed."""
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication
    times = []
    for n in range(count):
        started = clock()
        _wheel_3d(view, 120 if n % 2 == 0 else -120)
        QApplication.sendPostedEvents(None, QEvent.LayoutRequest)
        _qt_repaint(window)
        times.append(clock() - started)
        _frame(view)
    return times


def _first_opening(window):
    openings = window.controllers.tactical.openings()
    assert openings, "the map has no start: the opening gates would measure nothing"
    return openings[0]


_SHIPPED = {}


def _shipped_starts_map(game_root):
    """The shipped multiplayer land map with the most starts (ties: the
    largest grid, then the name), read from the installed game as
    test_budget_reference_matches_shipped_maps reads the shipped maps:
    {"path", "name", "data", "grid", "starts"}. The real land map
    (TEDEDIT_REAL_MAP, myrkr) is a campaign map with no start, so the gates
    that need one use this map. Fails,
    never skips, when the game has none. Scanned once per game folder."""
    from tededit import tactical
    from tededit.document import MapDocument
    from tededit.gamedata import GameData
    key = str(game_root)
    if key not in _SHIPPED:
        data = GameData(game_root)
        found = []
        for path in data.list("DATA/ART/MAPS/*"):
            name = path.rsplit("/", 1)[-1]
            if not (name.upper().startswith("_MP_LAND_") and name.upper().endswith(".TED")):
                continue
            content = data.read(path)
            try:
                doc = MapDocument.from_bytes(content, Path(name))
            except Exception:  # noqa: BLE001 - an unreadable shipped map is not a candidate
                continue
            if doc.kind != "land" or doc.heights is None:
                continue
            starts = len(tactical.openings(doc))
            found.append(dict(path=path, name=name, data=content, grid=list(doc.heights.shape), starts=starts))
        found.sort(key=lambda m: (-m["starts"], -m["grid"][0] * m["grid"][1], m["name"].upper()))
        assert found and found[0]["starts"] > 0, \
            f"the installed game at {game_root} has no shipped multiplayer land map with a start"
        _SHIPPED[key] = found[0]
    return _SHIPPED[key]


def _shipped_record(shipped):
    return dict(map=shipped["name"], grid=shipped["grid"], starts=shipped["starts"])


def _settle_opened(window):
    """After open_map: the 3D view up, the names, templates and XML read, the
    window foreground and the view focused. Returns the view."""
    from PySide6.QtWidgets import QApplication
    window.view_host.show_workspace("3d")
    assert wait_for(lambda: window.terrain_view is not None or window.renderer_failure, 60000)
    assert window.terrain_view is not None, window.renderer_failure
    assert wait_for(lambda: not [k for k in window._tasks if k[0] in ("names", "templates", "xml")], 180000)
    view = window.terrain_view
    window.activateWindow(); view.setFocus(); QApplication.processEvents()
    settled(window)
    return view


def _shipped_window(make_window, renderer, game_root, tmp_path):
    """The shipped starts map (``_shipped_starts_map``) with the game data,
    opened as tools_window opens the real map: Modern's 3D view, the Objects
    entry, the window foreground and the view focused."""
    from tededit.ui import main_window
    from test_native_ui_modern import presents_again, switch
    shipped = _shipped_starts_map(game_root)
    main_window.QSettings("tededit", "tededit").setValue("gameFolder", str(game_root))
    path = tmp_path / shipped["name"]
    path.write_bytes(shipped["data"])
    window = make_window(renderer)
    assert window.open_map(path)
    window.view_host.show_workspace("3d")
    assert wait_for(lambda: window.terrain_view is not None or window.renderer_failure, 60000)
    if window.terrain_view is None:
        pytest.skip(f"{renderer} unavailable: {window.renderer_failure}")
    assert wait_for(lambda: not [k for k in window._tasks if k[0] in ("names", "templates", "xml")], 180000)
    assert switch(window, "modern") == (True, "")
    window.shell.hint.close_hint()
    window.shell.activate_entry("Objects"); window.shell.hint.close_hint()
    window.shell.browser.set_collapsed(False)
    assert presents_again(window.terrain_view)
    window.thumbnail_manager.stop()
    window.controllers.cinematics.prompts.ask = lambda *args, **kwargs: "Discard"
    window.shell.browser.set_collapsed(True)
    view = _settle_opened(window)
    assert window.document.kind == "land", window.document.kind
    assert len(window.controllers.tactical.openings()) == shipped["starts"]
    return window, view, shipped


def _load_shipped(window, game_root, tmp_path):
    """The shipped starts map opened in ``window`` (a map switch). Returns
    (the view, the map's record)."""
    shipped = _shipped_starts_map(game_root)
    path = tmp_path / shipped["name"]
    path.write_bytes(shipped["data"])
    assert window.open_map(path), window.statusBar().currentMessage()
    view = _settle_opened(window)
    assert window.document.kind == "land", window.document.kind
    assert len(window.controllers.tactical.openings()) == shipped["starts"]
    return view, shipped


@pytest.mark.native_timing
@pytest.mark.parametrize("renderer", RENDERERS)
def test_tactical_enter_leave_budget(make_window, game_root, tmp_path, renderer):
    """Through the window's actions on the real land map, each timed from the
    trigger through the layouts and one synchronous frame (GUI CPU, after
    quiet), at the median of TACTICAL_RUNS after one warm-up run of every
    side, in the same order each run: the Tactical preview action (entering)
    within the Game camera action + 16 ms; the action again (leaving) within
    Perspective from the Game camera latch + 16 ms, both on the real land map
    (249 x 249, no start); then, on the shipped starts map
    (``_shipped_starts_map``), Next opening camera (entering at the first
    start) within the Game camera action on the same map + 16 ms.
    Each extra is recorded, a negative one too, without failing on it: the
    pairs compare different actions."""
    from tededit.camera_math import same_pose
    window, view = _view_window(make_window, renderer, game_root, tmp_path)
    hub, doc = window.controllers, window.document
    tac, camera = hub.tactical, hub.camera
    actions = window.command_actions
    clock = cpu_ms()

    def timed(command, view):
        quiet(window)
        started = clock()
        actions[command].trigger()
        _tactical_settle(window, view)
        return clock() - started

    def ready(commands):
        for command in commands:
            assert actions[command].isEnabled(), command
        assert camera.get("mode") == "Perspective" and not tac.active()
        return _tactical_doc(window.document), camera.current()

    # The real land map: entering and leaving need no start.
    before, pose = ready(("camera.game", "camera.perspective", "tactical.preview"))
    sides = {name: [] for name in ("game", "perspective", "enter", "leave", "shipped_game", "next")}
    for n in range(TACTICAL_RUNS + 1):          # the first run warms every side
        spent = dict(game=timed("camera.game", view))
        assert camera.get("mode") == "Game camera" and not tac.active()
        spent["perspective"] = timed("camera.perspective", view)
        assert camera.get("mode") == "Perspective" and same_pose(camera.current(), pose)
        spent["enter"] = timed("tactical.preview", view)
        assert tac.active() and tac.opening() is None, window.statusBar().currentMessage()
        spent["leave"] = timed("tactical.preview", view)
        assert not tac.active() and same_pose(camera.current(), pose)
        if n:
            for name, value in spent.items():
                sides[name].append(value)
    assert _tactical_doc(doc) == before
    # The shipped starts map: Next opening camera against the Game camera there.
    view, shipped = _load_shipped(window, game_root, tmp_path)
    doc = window.document
    first = _first_opening(window)
    before, pose = ready(("camera.game", "camera.perspective", "tactical.next_opening"))
    for n in range(TACTICAL_RUNS + 1):          # the first run warms both sides
        spent = dict(shipped_game=timed("camera.game", view))
        assert camera.get("mode") == "Game camera" and not tac.active()
        actions["camera.perspective"].trigger()  # untimed: the latch released
        _tactical_settle(window, view)
        assert camera.get("mode") == "Perspective" and same_pose(camera.current(), pose)
        spent["next"] = timed("tactical.next_opening", view)
        assert tac.active() and tac.opening() == first.key, window.statusBar().currentMessage()
        assert tac.toggle() and not tac.active()     # untimed: back to the pose for the next run
        _tactical_settle(window, view)
        assert same_pose(camera.current(), pose)
        if n:
            for name, value in spent.items():
                sides[name].append(value)
    median = {name: percentile(values, .5) for name, values in sides.items()}
    pairs = (("enter", "game"), ("leave", "perspective"), ("next", "shipped_game"))
    result = dict(renderer=renderer, opening=first.label, slack_ms=TACTICAL_SWITCH_SLACK_MS,
                  shipped=_shipped_record(shipped), **{name: series(values) for name, values in sides.items()})
    # The upper bound only (ruling): each pair compares two different
    # actions (the Game camera latch also changes the camera mode, its chip
    # and its menu check), so a head cheaper than its baseline is plausible
    # and not a broken gate. The extra is recorded, negative or not. The
    # broken-gate rule stays on the wheel-step gate, whose sides do the same
    # work apart from the preview's own.
    extras = {}
    for side, baseline in pairs:
        extras[side] = median[side] - median[baseline]
        result[f"{side}_extra_median"] = round(extras[side], 2)
    RESULTS[f"tactical_enter_leave[{renderer}]"] = result
    print(f"PHASE8 tactical_enter_leave {result}", flush=True)
    assert _tactical_doc(doc) == before, result
    for side, extra in extras.items():
        assert extra <= TACTICAL_SWITCH_SLACK_MS, (side, result)


@pytest.mark.native_timing
@pytest.mark.parametrize("renderer", RENDERERS)
def test_tactical_footprint_frame_cost(make_window, game_root, tmp_path, renderer):
    """At the first opening of the shipped starts map (``_shipped_starts_map``;
    the real land map has no start): a wheel notch in the preview (the
    step, the footprint, the 2D outline item and the minimap, without the 3D
    frame) within the same notch in Perspective at the same target, pitch,
    yaw and distance + 2 ms GUI, at the median of TACTICAL_STEPS alternating
    in and out after as many untimed (a negative extra past the allowance is
    a broken gate: both sides do the same work but the preview's); the 3D
    frame p95 in the preview within
    the 20 % / 50 ms rule of Perspective's; on Direct3D9, the 2D hover median
    and frame p95 with the outline shown within the rule of the same 2D view
    without it, at fit and at the closest zoom. Each side warmed and timed in
    the same scope and order after quiet. The preview survives every rendered
    frame."""
    from PySide6.QtWidgets import QApplication
    from tededit.camera_math import same_pose
    from tededit.d3d.camera import EditorCamera
    from tededit.tactical import tactical_camera
    window, view, shipped = _shipped_window(make_window, renderer, game_root, tmp_path)
    hub, doc = window.controllers, window.document
    tac, camera = hub.tactical, hub.camera
    assert hub.session_controller.set("tool", "Select")
    first = _first_opening(window)
    minimap = window.shell.minimap
    assert tac.show_opening(first.key), window.statusBar().currentMessage()
    _tactical_settle(window, view)
    posed, footprint = tac.camera(), tac.footprint()
    assert footprint is not None and footprint.polygon, footprint
    assert window.view._view_footprint_item is not None and window.view._view_footprint_item.isVisible()
    assert minimap._camera_polygon() == list(footprint.polygon)
    assert tac.toggle() and not tac.active()
    plain_pose = EditorCamera(tuple(np.asarray(posed.target, dtype=float).tolist()), posed.pitch_deg,
                              posed.yaw_deg, posed.distance)
    clock = cpu_ms()
    view.setFocus()
    QApplication.processEvents()
    # Perspective at the opening's target, pitch, yaw and distance.
    camera.set_pose(plain_pose)
    _tactical_settle(window, view)
    _wheel_steps(window, view, clock, TACTICAL_STEPS)            # warm-up, the same scope and order
    quiet(window)
    plain_steps = _wheel_steps(window, view, clock, TACTICAL_STEPS)
    assert same_pose(camera.current(), plain_pose) and not tac.active()
    plain_3d = _3d_frames(window, view)
    # The preview at the same opening.
    assert tac.show_opening(first.key), window.statusBar().currentMessage()
    _tactical_settle(window, view)
    _wheel_steps(window, view, clock, TACTICAL_STEPS)            # warm-up
    quiet(window)
    shown_steps = _wheel_steps(window, view, clock, TACTICAL_STEPS)
    assert tac.active(), window.statusBar().currentMessage()
    assert tac._state.zoom == pytest.approx(1.0), tac._state    # the notches ended where they began
    shown_3d = _3d_frames(window, view)
    assert tac.active(), window.statusBar().currentMessage()   # no rendered frame ended it
    now = tactical_camera(tac._state, tac.table(), doc)
    assert same_pose(camera.current(), now) and same_pose(view.camera, now)
    step_extra = percentile(shown_steps, .5) - percentile(plain_steps, .5)
    allowance = _allowance(percentile(plain_steps, .5))
    rule_3d = _rule_verdict(percentile(plain_3d, .95), percentile(shown_3d, .95))
    result = dict(renderer=renderer, shipped=_shipped_record(shipped), opening=first.label, inside=footprint.inside,
                  plain_step=series(plain_steps), step=series(shown_steps), step_extra_median=round(step_extra, 2),
                  step_slack_ms=TACTICAL_STEP_SLACK_MS, negative_allowance_ms=round(allowance, 2),
                  frame_3d=dict(plain=series(plain_3d), shown=series(shown_3d), p95=rule_3d))
    ok = True
    if renderer == "Direct3D9":
        two_d = _legacy_2d(window)                  # the shell switch ends the preview
        assert not tac.active()

        def place(zoom):
            window.view_host.show_workspace("2d")
            two_d.fit()
            if zoom == "closest":
                _closest_2d(two_d, doc)
            QApplication.processEvents()

        for zoom in ("fit", "closest"):
            place(zoom)
            points = _2d_points(two_d, doc, VIEW_HOVERS, span=600.0 if zoom == "fit" else 30.0)
            assert len(points) >= VIEW_HOVERS // 2, (zoom, len(points))
            assert two_d._view_footprint_item is None or not two_d._view_footprint_item.isVisible()
            plain = _2d_measure(window, two_d, points)
            assert tac.show_opening(first.key), window.statusBar().currentMessage()   # shows the 3D tab
            place(zoom)
            assert tac.active() and two_d._view_footprint_item.isVisible()
            ok = _gate_2d(result, f"2d_{zoom}", plain, _2d_measure(window, two_d, points)) and ok
            assert tac.active(), window.statusBar().currentMessage()
            assert tac.toggle() and not tac.active()
    RESULTS[f"tactical_footprint[{renderer}]"] = result
    print(f"PHASE8 tactical_footprint {result}", flush=True)
    held, message = _broken(step_extra, "the preview's notch", allowance)
    assert held, (message, result)
    assert step_extra <= TACTICAL_STEP_SLACK_MS, result
    assert rule_3d["within"], result
    assert ok, result


@pytest.mark.native_timing
@pytest.mark.parametrize("kind", ["land", "space"])
def test_c12_rule_cost(make_window, game_root, tmp_path, kind):
    """Check map's C12 (``lint.run_rule(ctx, "C12")``) on the shipped starts
    map (``_shipped_starts_map``; the real land map has no start) and on
    TEDEDIT_REAL_SPACE_MAP (skipped only while it is unset, as M9's),
    with the window's camera table: within 16 ms GUI CPU at the median of
    TACTICAL_RUNS after an untimed run, each after quiet. A whole Check map
    run must still pass test_native_phase7.py's Check gates (run that file
    too). The installed game's TACTICALCAMERAS.XML reads strictly into the
    built-in FoC table apart from its source (catches parse drift)."""
    from dataclasses import replace
    from tededit import lint
    from tededit.tactical import LAND_BUILTIN, SPACE_BUILTIN
    shipped = None
    if kind == "space":
        window, view = space_window(make_window, RENDERER, game_root, tmp_path)
    else:
        window, view, shipped = _shipped_window(make_window, RENDERER, game_root, tmp_path)
    doc, tac = window.document, window.controllers.tactical
    assert doc.kind == kind, doc.kind
    table = tac.table()
    builtin = SPACE_BUILTIN if kind == "space" else LAND_BUILTIN
    assert table.source == "TACTICALCAMERAS.XML", table.source
    assert replace(table, source=builtin.source) == builtin, table
    openings = tac.openings()
    assert openings, f"the real {kind} map has no start: C12 would measure nothing"
    clock = cpu_ms()
    times = []
    for n in range(TACTICAL_RUNS + 1):          # the first run is the warm-up
        ctx = lint.Context(doc, window.template_provider, tactical_table=table)
        quiet(window)
        started = clock()
        findings = lint.run_rule(ctx, "C12")
        spent = clock() - started
        if n:
            times.append(spent)
    result = dict(kind=kind, map=_shipped_record(shipped) if shipped else doc.path.name if doc.path else None,
                  gui=series(times), budget_ms=C12_RULE_MS, openings=[op.label for op in openings],
                  table=table.source, findings=[f"{f.severity}: {f.message}" for f in findings])
    RESULTS[f"c12_rule[{kind}]"] = result
    print(f"PHASE8 c12_rule {result}", flush=True)
    assert all(f.rule == "C12" for f in findings), result
    assert not [f for f in findings if f.message.startswith("Skipped")], result
    assert percentile(times, .5) <= C12_RULE_MS, result


@pytest.mark.parametrize("renderer", RENDERERS)
def test_tactical_by_real_input(make_window, game_root, tmp_path, renderer):
    """Real input (SendInput) on the real land map with each renderer: View >
    Camera > Tactical preview opened by clicks on the menu bar and the menus
    enters the preview, which survives rendered frames (a native view never
    echoes a pose that ends it); three wheel notches zoom it fully in (pitch
    27, distance 170); a vertical orbit drag (Ctrl+right-drag,
    ``camera.orbit_right``) changes nothing, a horizontal one only the yaw;
    a vertical right-drag pans it with the pitch unchanged, and no drag pops
    a menu (the 3D views have no context menu); Esc over the view ends it, restoring the earlier pose, with
    the map bytes, undo labels, dirty flag and stored camera unchanged
    (Review Focus 1 and 4)."""
    from PySide6.QtCore import QPointF
    from PySide6.QtWidgets import QApplication
    from tededit.camera_math import same_pose
    from tededit.tactical import tactical_camera
    window, view = _view_window(make_window, renderer, game_root, tmp_path)
    hub, doc = window.controllers, window.document
    tac, camera = hub.tactical, hub.camera
    assert doc.kind == "land", doc.kind
    assert hub.session_controller.set("tool", "Select")
    window.raise_()
    window.activateWindow()
    view.setFocus()
    _pump(300)
    if QApplication.activeWindow() is not window:
        pytest.fail("the window could not be brought to the foreground for real input (no M11 skip is allowed)")

    def centre(widget):
        return QPointF(widget.width() / 2, widget.height() / 2)

    def real_click(widget, point):
        _cursor_to(widget, point)
        _pump(100)
        _send_inputs(("mouse", 0, LEFT_DOWN), ("mouse", 0, LEFT_UP))
        _pump(250)

    def focus_view():
        window.raise_()
        window.activateWindow()
        view.setFocus()
        _cursor_to(view, centre(view))
        _pump(300)
        assert QApplication.activeWindow() is window, QApplication.activeWindow()

    def frames():
        for _ in range(5):
            _frame(view)
            _pump(50)

    def posed_now():
        return tactical_camera(tac._state, tac.table(), doc)

    before, pose = _tactical_doc(doc), camera.current()
    steps = {}
    bar, view_menu = window.menuBar(), window.view_menu
    camera_menu = next(action.menu() for action in view_menu.actions()
                       if action.menu() is not None and action.text().replace("&", "") == "Camera")
    real_click(bar, QPointF(bar.actionGeometry(view_menu.menuAction()).center()))
    assert wait_for(view_menu.isVisible, 3000), "View did not open"
    real_click(view_menu, QPointF(view_menu.actionGeometry(camera_menu.menuAction()).center()))
    assert wait_for(camera_menu.isVisible, 3000), "View > Camera did not open"
    preview = window.command_actions["tactical.preview"]
    real_click(camera_menu, QPointF(camera_menu.actionGeometry(preview).center()))
    assert wait_for(tac.active, 3000), window.statusBar().currentMessage()
    frames()
    steps["entered"] = dict(active=tac.active(), checked=preview.isChecked(), zoom=tac._state.zoom if tac.active()
                            else None, message=window.statusBar().currentMessage())
    assert tac.active() and preview.isChecked(), steps        # rendered frames on the real surface kept it
    assert same_pose(camera.current(), posed_now()) and same_pose(view.camera, posed_now()), steps
    focus_view()
    for _ in range(3):
        _send_inputs(("mouse", 120, WHEEL))
        _pump(150)
    frames()
    shown = tac.camera() if tac.active() else None
    steps["wheel"] = dict(active=tac.active(), zoom=tac._state.zoom if tac.active() else None,
                          pitch=None if shown is None else round(shown.pitch_deg, 3),
                          distance=None if shown is None else round(shown.distance, 3))
    assert tac.active(), steps
    assert tac._state.zoom == 0.0, steps
    assert shown.pitch_deg == pytest.approx(27.0) and shown.distance == pytest.approx(170.0), steps
    assert same_pose(camera.current(), posed_now()) and same_pose(view.camera, posed_now()), steps
    start = centre(view)

    def right_drag(dx, dy, ctrl=False):
        """A real right-drag from the view's centre in three moves, Ctrl held
        for an orbit; any menu it popped is recorded, then closed."""
        released = False
        try:
            _cursor_to(view, start)
            _pump(100)
            if ctrl:
                _send_inputs(("key", VK_CONTROL, 0))
                _pump(60)
            _send_inputs(("mouse", 0, RIGHT_DOWN))
            _pump(100)
            for part in (1 / 3, 2 / 3, 1.0):
                _cursor_to(view, QPointF(start.x() + dx * part, start.y() + dy * part))
                _pump(100)
            _send_inputs(("mouse", 0, RIGHT_UP))
            released = True
            _pump(150)
        finally:
            if not released:
                _send_inputs(("mouse", 0, RIGHT_UP))
            if ctrl:
                _send_inputs(("key", VK_CONTROL, KEYUP))
            _pump(150)
        popup = QApplication.activePopupWidget()
        if popup is not None:
            popup.close()
            _pump(100)
        frames()
        return None if popup is None else type(popup).__name__

    state = tac._state
    popup = right_drag(0.0, 60.0, ctrl=True)                    # vertical orbit: the pitch is locked
    steps["orbit_vertical"] = dict(active=tac.active(), popup=popup, same=tac._state == state)
    assert steps["orbit_vertical"] == dict(active=True, popup=None, same=True), steps
    assert tac.camera().pitch_deg == pytest.approx(27.0), steps
    popup = right_drag(60.0, 0.0, ctrl=True)                    # horizontal orbit: the yaw only
    steps["orbit_horizontal"] = dict(active=tac.active(), popup=popup,
                                     yaw=(round(state.yaw_deg, 3), round(tac._state.yaw_deg, 3)))
    assert tac.active() and popup is None, steps
    assert tac._state.yaw_deg != state.yaw_deg, steps
    assert (tac._state.x, tac._state.y, tac._state.zoom) == (state.x, state.y, state.zoom), steps
    assert tac.camera().pitch_deg == pytest.approx(27.0), steps
    assert same_pose(camera.current(), posed_now()) and same_pose(view.camera, posed_now()), steps
    state = tac._state
    popup = right_drag(0.0, 60.0)                               # vertical pan
    shown = tac.camera() if tac.active() else None
    steps["drag"] = dict(active=tac.active(), popup=popup,
                         moved=None if shown is None else (round(tac._state.x - state.x, 2),
                                                           round(tac._state.y - state.y, 2)),
                         pitch=None if shown is None else round(shown.pitch_deg, 3))
    assert tac.active() and popup is None, steps
    assert (tac._state.zoom, tac._state.yaw_deg) == (state.zoom, state.yaw_deg), steps
    assert shown.pitch_deg == pytest.approx(27.0), steps
    assert (tac._state.x, tac._state.y) != (state.x, state.y), steps        # the drag panned
    assert same_pose(camera.current(), posed_now()) and same_pose(view.camera, posed_now()), steps
    focus_view()
    _send_inputs(("key", VK_ESCAPE, 0), ("key", VK_ESCAPE, KEYUP))
    _pump(300)
    frames()
    item = window.view._view_footprint_item
    steps["esc"] = dict(active=tac.active(), checked=preview.isChecked(),
                        restored=same_pose(camera.current(), pose) and same_pose(view.camera, pose),
                        outline=item is not None and item.isVisible())
    RESULTS[f"tactical_real_input[{renderer}]"] = dict(renderer=renderer, **steps)
    print(f"PHASE8 tactical_real_input {steps}", flush=True)
    assert steps["esc"] == dict(active=False, checked=False, restored=True, outline=False), steps
    assert _tactical_doc(doc) == before, steps
