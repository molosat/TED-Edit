"""Phase 4 real-window timings for the remaining tools (Decision 12).

Run only native suites, without QT_QPA_PLATFORM, one native file per process
on a quiet machine. Set TEDEDIT_REAL_MAP to the approximately 5 MB
land map. test_phase4_baselines uses only Legacy 2D and interfaces that exist
on master the reference revision, so the lead copies this file into a scratch worktree of
that commit to record the baselines. Results contain numbers only; the lead
records them in the spike document ("Phase 4 baselines").
"""
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from tededit.tools.hotswap_spike import percentile
from test_native_ui_modern import app, game_root, make_window, switch, wait_for  # noqa: F401

pytestmark = pytest.mark.native_windows
RESULTS = {}
RUNS = 5
L, N = Qt.LeftButton, Qt.NoButton


@pytest.fixture(scope="module", autouse=True)
def report_tools():
    yield
    print("\nPHASE4_NATIVE_RESULTS " + json.dumps(RESULTS, indent=2))


def real_map():
    path = os.environ.get("TEDEDIT_REAL_MAP")
    if not path or not Path(path).is_file():
        pytest.skip("Set TEDEDIT_REAL_MAP to the real approximately 5 MB land map for this gate")
    return Path(path)


def send(widget, kind, point, button, buttons, modifiers=Qt.NoModifier):
    event = QMouseEvent(kind, point, widget.mapToGlobal(point), button, buttons, modifiers)
    QApplication.sendEvent(widget, event)


def summary(samples):
    return dict(median=round(percentile(samples, .5)), p95=round(percentile(samples, .95)),
                runs=len(samples))


def legacy_window(make_window, tmp_path):
    from shutil import copyfile
    path = tmp_path/"real.ted"
    copyfile(real_map(), path)
    window = make_window("OpenGL")   # the 3D tab is never opened: Legacy 2D only
    if window.shell.name != "legacy":
        assert switch(window, "legacy") == (True, "")
    assert window.open_map(path)
    window.tabs.setCurrentIndex(0)
    assert wait_for(lambda: not [k for k in window._tasks if k[0] in ("names", "templates", "xml")], 180000)
    window.thumbnail_manager.stop()
    # Unattended: an unsaved-changes prompt answers Discard instead of blocking.
    window.controllers.cinematics.prompts.ask = lambda *args, **kwargs: "Discard"
    QApplication.processEvents()
    return window


def test_phase4_baselines(make_window, tmp_path):
    """Decision 12 baselines in Legacy 2D: medians of five runs per operation."""
    window = legacy_window(make_window, tmp_path)
    doc, hub, two_d = window.document, window.controllers, window.view
    viewport = two_d.viewport()
    results = RESULTS.setdefault("legacy_2d", {})

    def settle():
        assert wait_for(lambda: not [k for k in window._tasks if k[0] not in ("thumbnails", "thumbnail_sources")],
                        60000)
        QApplication.processEvents()

    def timed(action, history=None):
        history = history or (lambda: len(doc.history.labels))
        samples = []
        for i in range(RUNS):
            before = history()
            started = perf_counter(); action(i); QApplication.processEvents()
            samples.append((perf_counter()-started)*1000)
            assert history() == before+1, "each operation is one history entry"
            settle()
        print(f"PHASE4 {action.__name__} {summary(samples)}", flush=True)
        return summary(samples)

    def screen(gx, gy):
        return QPointF(two_d.mapFromScene(QPointF(gx, -gy)))

    def tool(name, layer):
        hub.session_controller.set("tool", name, force=True)
        hub.view.show_layer(layer)
        QApplication.processEvents()

    # Zone paint stroke: a 20-cell drag over unowned cells, one row per run.
    tool("AI Zones", "zones")
    owned = {(int(c[0]), int(c[1])) for zone in doc.zones for c in (zone.cells or ())}
    width, height = doc.to_model().width, doc.to_model().height
    rows = []
    for gy in range(height//2, height-2):
        for gx in range(2, width-22):
            if all((x, gy) not in owned for x in range(gx-2, gx+22)):
                rows.append((gx, gy)); break
        if len(rows) == RUNS:
            break
    assert len(rows) == RUNS, "the real map has room for five 20-cell strokes"
    window.select_feature_record("zones", 0, True)
    hub.zones.set("brush", "Square"); hub.zones.set("cell_radius", 0)
    hub.zones.set("zone_mode", "paint_cells")
    QApplication.processEvents()

    def zone_stroke(i):
        gx, gy = rows[i]
        send(viewport, QEvent.MouseButtonPress, screen(gx+.5, gy+.5), L, L)
        for step in range(1, 20):
            send(viewport, QEvent.MouseMove, screen(gx+step+.5, gy+.5), N, L)
        send(viewport, QEvent.MouseButtonRelease, screen(gx+19.5, gy+.5), L, N)
    results["zone_stroke_ms"] = timed(zone_stroke)
    hub.zones.set("zone_mode", "")

    # Decal drag: the real map has no decal, so add one through the controller.
    tool("Decals", "decals")
    centre = (width/2, height/2)
    if not doc.decals:
        assert hub.decals.place_at(*centre)
        settle()
    index = len(doc.decals)-1

    def decal_drag(i):
        x, y = doc.decals[index].position[:2]
        start = screen(x/20, y/20)
        sign = 1 if i % 2 == 0 else -1
        send(viewport, QEvent.MouseButtonPress, start, L, L)
        send(viewport, QEvent.MouseMove, start+QPointF(3*sign, 2*sign), N, L)
        send(viewport, QEvent.MouseButtonRelease, start+QPointF(12*sign, 8*sign), L, N)
    results["decal_drag_ms"] = timed(decal_drag)

    # Track point: Legacy 2D has no point drag, so the baseline is one kernel
    # point move, the edit a drag commits on release.
    tool("Tracks", "tracks")
    origin = tuple(float(v) for v in doc.tracks[0].points[1])

    def point_move(i):
        offset = 20. if i % 2 == 0 else 0.
        assert doc.move_control_point(0, 1, origin[0]+offset, origin[1]+offset, origin[2])
    results["track_point_move_ms"] = timed(point_move)

    # One cinematic key field edit (the cinematic's own history).
    cinematics = window.cinematics_dock
    if window.session.cinematic_document is None:
        cinematics.new_cinematic()
    cinematics.add_key(); settle()
    column = cinematics.columns.index(("position", 0))
    cinematic = lambda: len(window.session.cinematic_document._undo)  # noqa: E731  (its own undo stack)

    def key_edit(i):
        field = cinematics.table.cellWidget(0, column)
        field.setValue(40. + i)
        field.editingFinished.emit()
    results["cinematic_key_edit_ms"] = timed(key_edit, cinematic)

    # One environment field edit through the Settings dock.
    editor = window.settings_dock.editors["env.sun_intensity"]

    def environment_edit(i):
        editor.spins[0].setValue(round(editor.spins[0].value() + (.1 if i % 2 == 0 else -.1), 3))
        editor.commit()
    results["environment_edit_ms"] = timed(environment_edit)

    # Save after one edit: a clean document returns from save at once. The
    # first save also carries every edit above, so it is left out.
    doc.save(tmp_path/"timed-all.ted")
    samples = []
    for i in range(RUNS):
        point_move(i+1); settle()
        started = perf_counter(); result = doc.save(tmp_path/f"timed-{i}.ted")
        samples.append((perf_counter()-started)*1000)
        assert result.written and not doc.dirty
    results["save_after_edit_ms"] = summary(samples)
    print(f"PHASE4 save_after_edit {summary(samples)}", flush=True)


# --- M2 exit: the feature tools in the 3D view on both renderers -------------

RENDERERS = (os.environ["TEDEDIT_NATIVE_RENDERER"],) if os.environ.get("TEDEDIT_NATIVE_RENDERER") else (
    "Direct3D9", "OpenGL")
# Decision 12 budgets against the the reference revision Legacy 2D baselines (spike record,
# "Phase 4 baselines"): each 3D gesture's press-to-release within baseline + 50 ms.
BUDGETS = {"zone_stroke_ms": 3480 + 50, "decal_drag_ms": 1286 + 50, "point_drag_ms": 1647 + 50}
ZONE_MOVE_CPU_MS = 4.0


@pytest.fixture(params=RENDERERS)
def renderer(request):
    return request.param


def test_phase4_viewport_edits(make_window, renderer, game_root, tmp_path, monkeypatch):
    """One zone stroke, a decal place, drag and delete, and a track start,
    extend, finish and point drag in the Modern 3D view, each undone; the
    gestures meet the Decision 12 budgets."""
    from tededit.ui import main_window
    from test_native_objects import KERNEL_WORK, outermost_spans, real_window, send as send_view
    kernel_spans = outermost_spans(monkeypatch, KERNEL_WORK)
    move_spans = outermost_spans(monkeypatch, {"tededit.ui.viewport_input.ViewportInput": ("_feature_move",)})
    main_window.QSettings("tededit", "tededit").setValue("gameFolder", str(game_root))
    window, view, _ = real_window(make_window, renderer, tmp_path)
    window.thumbnail_manager.stop()
    window.controllers.cinematics.prompts.ask = lambda *args, **kwargs: "Discard"
    doc, hub = window.document, window.controllers
    results = RESULTS.setdefault(renderer, {})
    S, CS = Qt.ShiftModifier, Qt.ControlModifier | Qt.ShiftModifier

    def settle():
        assert wait_for(lambda: not [k for k in window._tasks if k[0] not in ("thumbnails", "thumbnail_sources")],
                        60000)
        QApplication.processEvents()

    def activate(tool):
        # Modern's rail entries for these tools arrive in M3; the session
        # controller sets the same tool.
        assert hub.session_controller.set("tool", tool, force=True)
        QApplication.processEvents()
        assert view.input.effective_tool == tool

    def look_at(x, y):
        assert hub.camera.centre_on(x, y)
        QApplication.processEvents()

    def pixel(x, y, z=None):
        z = view.ground_height_at(x, y) if z is None else z
        px, py = view.project(np.array([(x, y, z)], dtype=float))[0]
        assert px == px and 40 < px < view.width()-40 and 40 < py < view.height()-40, (x, y)
        return QPointF(float(px), float(py))

    def gesture(points, modifiers=Qt.NoModifier):
        send_view(view, QEvent.MouseButtonPress, points[0], L, L, modifiers)
        for point in points[1:-1]:
            send_view(view, QEvent.MouseMove, point, N, L, modifiers)
        send_view(view, QEvent.MouseButtonRelease, points[-1], L, N, modifiers)

    def timed(action, runs=RUNS):
        samples = []
        for i in range(runs):
            before = len(doc.history.labels)
            started = perf_counter(); action(i); QApplication.processEvents()
            samples.append((perf_counter()-started)*1000)
            assert len(doc.history.labels) == before+1, "each gesture is one history entry"
            settle()
        return summary(samples)

    def undo(count):
        for _ in range(count):
            assert doc.undo()
        settle()

    # AI zone stroke: Shift+drag over 20 unowned cells, one row per run.
    activate("AI Zones")
    hub.zones.select_record(0)
    hub.zones.set("brush", "Square"); hub.zones.set("cell_radius", 0)
    owned = {(int(c[0]), int(c[1])) for zone in doc.zones for c in (zone.cells or ())}
    width, height = doc.to_model().width, doc.to_model().height
    rows = []
    for gy in range(height//2, height-2):
        start = next((gx for gx in range(2, width-22)
                      if all((x, gy) not in owned for x in range(gx-2, gx+22))), None)
        if start is not None:
            rows.append((start, gy))
        if len(rows) == RUNS:
            break
    look_at((rows[0][0]+10)*20, rows[0][1]*20)
    zone_cells, move_cpu, early_kernel = [], [], []

    def zone_stroke(i):
        gx, gy = rows[i]
        points = [pixel((gx+step+.5)*20, (gy+.5)*20) for step in range(20)]
        send_view(view, QEvent.MouseButtonPress, points[0], L, L, S)
        kernel_mark, move_mark = len(kernel_spans), len(move_spans)
        for point in points[1:]:
            send_view(view, QEvent.MouseMove, point, N, L, S)
        early_kernel.append(len(kernel_spans) - kernel_mark)
        move_cpu.extend(span[3] for span in move_spans[move_mark:])
        send_view(view, QEvent.MouseButtonRelease, points[-1], L, N, S)
        zone_cells.append(len(doc.zones[0].cells))
    results["zone_stroke_ms"] = timed(zone_stroke)
    results["zone_move_cpu_ms_max"] = round(max(move_cpu), 2)
    assert early_kernel == [0]*RUNS, "no kernel call before release"
    assert zone_cells == sorted(zone_cells) and zone_cells[0] > 0
    undo(RUNS)

    # Decal: Shift+click places, drag the selection, Delete removes; then undo all.
    activate("Decals")
    centre = (width*10., height*10.)
    look_at(*centre)
    count = len(doc.decals)
    gesture([pixel(*centre)], S)
    assert len(doc.decals) == count+1 and hub.decals.selection == (count,)
    settle()

    def decal_drag(i):
        x, y = doc.decals[count].position[:2]
        start, sign = pixel(x, y), (1 if i % 2 == 0 else -1)
        gesture([start, start+QPointF(4*sign, 3*sign), start+QPointF(12*sign, 8*sign)])
    results["decal_drag_ms"] = timed(decal_drag)
    assert hub.registry.run("decals.delete")
    assert len(doc.decals) == count
    undo(RUNS+2)
    assert len(doc.decals) == count

    # Track: Ctrl+Shift starts, Shift extends, Finish creates; then a point drag.
    activate("Tracks")
    tracks = len(doc.tracks)
    look_at(*centre)
    gesture([pixel(*centre)], CS)
    for dx in (60., 120.):
        gesture([pixel(centre[0]+dx, centre[1]+dx/2)], S)
    assert len(hub.tracks.pending.points) == 3
    assert hub.registry.run("tracks.finish_track")
    assert len(doc.tracks) == tracks+1 and not hub.tracks.pending.points
    undo(1)
    assert len(doc.tracks) == tracks
    x, y = doc.tracks[0].points[1][:2]
    look_at(x, y)

    def point_drag(i):
        px, py = doc.tracks[0].points[1][:2]
        start, sign = pixel(px, py), (1 if i % 2 == 0 else -1)
        gesture([start, start+QPointF(4*sign, 2*sign), start+QPointF(10*sign, 6*sign)])
    results["point_drag_ms"] = timed(point_drag)
    undo(RUNS)
    assert tuple(doc.tracks[0].points[1][:2]) == pytest.approx((x, y))

    results["gates"] = gates = {key: results[key]["median"] <= budget for key, budget in BUDGETS.items()}
    gates["zone_move_cpu"] = results["zone_move_cpu_ms_max"] <= ZONE_MOVE_CPU_MS
    print(f"PHASE4 viewport {renderer} {results}", flush=True)
    assert all(gates.values()), results


DETAILS_FIRST_MS, DETAILS_LATER_MS = 150, 30


def test_phase4_m3_details_swaps_and_smoke(make_window, renderer, game_root, tmp_path):
    """M3 exit: the Tool Details open budget for Cinematics, Events and
    Environment, the swap p95 with the Cinematics page pinned, and the
    real-map smoke (open, a zone stroke through the Modern rail, hover)."""
    from tededit.ui import main_window
    from test_native_objects import real_window, send as send_view
    from test_native_ui_modern import TARGET_MS, summarize
    main_window.QSettings("tededit", "tededit").setValue("gameFolder", str(game_root))
    window, view, opened = real_window(make_window, renderer, tmp_path)
    window.thumbnail_manager.stop()
    window.controllers.cinematics.prompts.ask = lambda *args, **kwargs: "Discard"
    doc, hub, shell = window.document, window.controllers, window.shell
    results = RESULTS.setdefault(f"m3_{renderer}", {"open_ms": round(opened)})

    def settle():
        assert wait_for(lambda: not [k for k in window._tasks if k[0] not in ("thumbnails", "thumbnail_sources")],
                        60000)
        QApplication.processEvents()

    # Tool Details pages: first open and a later open after another page.
    # Timed: the swap, its layout and the panel's paint. A free-running
    # processEvents also runs the viewport's particle frames (D3D9: 20-30 ms)
    # whenever their timer is due, which the page swap does not cause.
    panel = shell.right_panel
    from tededit.ui.shells.right_panel import PREBUILT
    settle()   # the idle prebuild finishes here, as it does after a real open
    assert wait_for(lambda: all(cid in panel.pages and not any(getattr(c, "_deferred", False)
                                                                for c in panel.pages[cid][1].values())
                                for cid in PREBUILT), 10000)

    def open_details(page):
        started = perf_counter()
        panel.focus_details(page)
        QApplication.sendPostedEvents(None, QEvent.LayoutRequest)
        panel.repaint()
        elapsed = (perf_counter()-started)*1000
        QApplication.processEvents()
        return round(elapsed)
    details = {}
    for page in ("cinematics", "events", "environment"):
        first = open_details(page)
        open_details("objects")
        details[page] = (first, open_details(page))
    results["details_open_ms"] = details

    # Swaps with the Cinematics page pinned while another tool is active.
    assert shell.activate_entry("Cinematics")
    panel.focus_details("cinematics")
    panel.pin(True)
    assert shell.activate_entry("Objects")
    shell.hint.close_hint()
    window.interface_switcher.timings.clear()
    for _ in range(10):
        assert switch(window, "legacy") == (True, "")
        assert switch(window, "modern") == (True, "")
    swaps = summarize(window.interface_switcher.timings)
    results["pinned_swaps"] = {k: swaps[k] for k in ("swaps", "median_ms", "p95_ms", "max_ms")}
    shell = window.shell
    assert shell.right_panel.pinned and shell.right_panel.controller_id == "cinematics"
    shell.right_panel.pin(False)

    # Real-map smoke: a zone stroke from the Modern rail, then hover.
    assert shell.activate_entry("AI Zones")
    shell.hint.close_hint()
    hub.zones.select_record(0)
    hub.zones.set("brush", "Square"); hub.zones.set("cell_radius", 0)
    owned = {(int(c[0]), int(c[1])) for zone in doc.zones for c in (zone.cells or ())}
    model = doc.to_model()
    gx, gy = next((x, y) for y in range(model.height//2, model.height-2) for x in range(2, model.width-22)
                  if all((c, y) not in owned for c in range(x-2, x+22)))
    assert hub.camera.centre_on((gx+10)*20, gy*20)
    QApplication.processEvents()

    def pixel(x, y):
        px, py = view.project(np.array([(x, y, view.ground_height_at(x, y))], dtype=float))[0]
        return QPointF(float(px), float(py))
    points = [pixel((gx+step+.5)*20, (gy+.5)*20) for step in range(20)]
    S = Qt.ShiftModifier
    before = len(doc.history.labels)
    send_view(view, QEvent.MouseButtonPress, points[0], L, L, S)
    for point in points[1:]:
        send_view(view, QEvent.MouseMove, point, N, L, S)
    started = perf_counter()
    send_view(view, QEvent.MouseButtonRelease, points[-1], L, N, S)
    QApplication.processEvents()
    results["zone_stroke_release_ms"] = round((perf_counter()-started)*1000)
    assert len(doc.history.labels) == before+1
    settle()
    hovers = []
    for point in points[::2]:
        started = perf_counter()
        send_view(view, QEvent.MouseMove, point, N, N)
        QApplication.processEvents()
        hovers.append((perf_counter()-started)*1000)
    results["hover_ms"] = summary(hovers)
    assert doc.undo()
    settle()

    assert all(first <= DETAILS_FIRST_MS and later <= DETAILS_LATER_MS for first, later in details.values()), details
    assert swaps["p95_ms"] < TARGET_MS, swaps
    assert results["zone_stroke_release_ms"] <= 3530, results
