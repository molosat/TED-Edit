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
from collections.abc import Callable
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from tededit import drop_zones, space_guides
from tededit.model import MapModel
from tededit.overlay_style import HALF_RATIO
from tededit.terrain import CELL_SIZE
from native_view_probes import percentile
from tededit.ui.main_window import MainWindow
from tededit.ui.viewport_input import FeatureOverlays
from test_native_ui_modern import app, game_root, make_window, switch, wait_for  # noqa: F401

pytestmark = pytest.mark.native_windows
RESULTS = {}
RUNS = 5
CLASSIC_FIRST_VISIT_LIMIT_MS = 150.0
CLASSIC_COLD_ROUNDS = 3
CLASSIC_LATER_VISIT_LIMIT_MS = 30.0
MILLISECONDS_PER_SECOND = 1000.0
CLASSIC_SETTLE_TIMEOUT_MS = 60000
DECAL_PROBE_RADIUS_PX = 3
TRACK_HANDLE_PROBE_RADIUS_PX = 4
GAMEPLAY_PROBE_RADIUS_PX = 5
ARRIVAL_HALF_LENGTH_WORLD = 160.0
GAMEPLAY_RADIUS_WORLD = 50.0
GAMEPLAY_LAYER_OFFSET_WORLD = 150.0
GAMEPLAY_RGB_TOLERANCE = 12
RGB_CHANNELS = 3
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
    window: MainWindow = make_window("OpenGL", stay_in_legacy=True)   # the 3D tab is never opened: Legacy 2D only
    assert window.open_map(path)
    window.view_host.show_workspace("2d")
    assert wait_for(lambda: not [k for k in window._tasks if k[0] in ("names", "templates", "xml")], 180000)
    window.thumbnail_manager.stop()
    # Unattended: an unsaved-changes prompt answers Discard instead of blocking.
    window.controllers.cinematics.prompts.ask = lambda *args, **kwargs: "Discard"
    QApplication.processEvents()
    return window


@pytest.mark.native_timing
def test_classic_page_build_and_switch_cost_on_the_real_map(
    make_window: Callable[[str], MainWindow], tmp_path: Path,
) -> None:
    from tededit.ui.classic.pages import PAGES
    from tededit.ui.classic.pane import ToolPane

    window: MainWindow = legacy_window(make_window, tmp_path)
    pane: ToolPane = window.shell.tool_pane
    # Settle background tasks before timing, as in the Tool Details gate.
    assert wait_for(lambda: not [key for key in window._tasks
                                if key[0] not in ("thumbnails", "thumbnail_sources")], CLASSIC_SETTLE_TIMEOUT_MS)
    QApplication.processEvents()
    page_ids: tuple[str, ...] = tuple(page.id for page in PAGES)
    first_ms: dict[str, list[float]] = {page_id: [] for page_id in page_ids}
    later_ms: dict[str, list[float]] = {page_id: [] for page_id in page_ids}

    def time_visit_ms(page_id: str) -> float:
        # Viewport frame timers are unrelated to page selection.
        started_seconds: float = perf_counter()
        assert pane.select_page(page_id)
        QApplication.sendPostedEvents(None, QEvent.Type.LayoutRequest)
        pane.repaint()
        elapsed_ms: float = (perf_counter() - started_seconds) * MILLISECONDS_PER_SECOND
        QApplication.processEvents()
        return elapsed_ms

    for _ in range(CLASSIC_COLD_ROUNDS):
        # Discard page widgets before each round so each visit builds against the real map.
        for page_id, page in tuple(pane.pages.items()):
            index: int = pane.stack.indexOf(page)
            page.release()
            pane.stack.removeWidget(page)
            pane.stack.insertWidget(index, pane.placeholders[page_id])
            page.deleteLater()
        pane.pages.clear()
        pane.current_page_id = ""
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        QApplication.processEvents()
        for page_id in page_ids:
            assert page_id not in pane.pages, page_id
            first_ms[page_id].append(time_visit_ms(page_id))
    for _ in range(RUNS):
        for page_id in page_ids:
            later_ms[page_id].append(time_visit_ms(page_id))
    RESULTS["classic_page_first_visit_ms"] = first_ms
    RESULTS["classic_page_later_visits_ms"] = later_ms
    assert all(median(samples_ms) < CLASSIC_FIRST_VISIT_LIMIT_MS for samples_ms in first_ms.values()), first_ms
    assert all(median(samples_ms) < CLASSIC_LATER_VISIT_LIMIT_MS for samples_ms in later_ms.values()), later_ms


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


@pytest.mark.native_timing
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
        # Modern draws (and picks) a track handle at the ribbon's height, which on a
        # water-clamped or raised track sits above the ground under the point.
        handle_x, handle_y = view.input._project_track_handles(hub.tracks.records()[0])[1]
        start, sign = QPointF(float(handle_x), float(handle_y)), (1 if i % 2 == 0 else -1)
        gesture([start, start+QPointF(4*sign, 2*sign), start+QPointF(10*sign, 6*sign)])
    results["point_drag_ms"] = timed(point_drag)
    undo(RUNS)
    assert tuple(doc.tracks[0].points[1][:2]) == pytest.approx((x, y))

    results["gates"] = gates = {key: results[key]["median"] <= budget for key, budget in BUDGETS.items()}
    gates["zone_move_cpu"] = results["zone_move_cpu_ms_max"] <= ZONE_MOVE_CPU_MS
    print(f"PHASE4 viewport {renderer} {results}", flush=True)
    assert all(gates.values()), results


DETAILS_FIRST_MS, DETAILS_LATER_MS = 150, 40
# The later open is gated on the median of several, so one stray slow frame cannot fail it;
# 40 ms leaves headroom over the 7-28 ms medians measured on 2026-12-06 (single samples reached 35 ms).
DETAILS_LATER_OPENS = 5


@pytest.mark.native_timing
def test_phase4_m3_details_swaps_and_smoke(make_window, renderer, game_root, tmp_path):
    """M3 exit: the Tool Details open budget for Cinematics, Events and
    Environment, the swap gate with the Cinematics page pinned, and the
    real-map smoke (open, a zone stroke through the Modern rail, hover)."""
    from tededit.ui import main_window
    from test_native_objects import real_window, send as send_view
    from test_native_ui_modern import assert_swap_gate, summarize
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

    # Tool Details pages: first open, then the median of later opens after another page.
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
        later_opens_ms: list[int] = []
        for _ in range(DETAILS_LATER_OPENS):
            open_details("objects")
            later_opens_ms.append(open_details(page))
        details[page] = (first, median(later_opens_ms))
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
    results["pinned_swaps"] = {k: swaps[k] for k in ("swaps", "median_ms", "p95_ms", "max_ms", "destination_median_ms")}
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
    assert_swap_gate(swaps)
    assert results["zone_stroke_release_ms"] <= 3530, results


# --- M4: gestures with save/reopen, and the overlay pixels -------------------
# The Decision 12 timings stay in test_phase4_viewport_edits (the plan's
# test_native_tool_timings; the M2 records cite it by that name).

def tools_window(make_window, renderer, game_root, tmp_path):
    """The real map in Modern's 3D view, the window foreground and the view
    focused, so Delete reaches it as it does for a user."""
    from tededit.ui import main_window
    from test_native_objects import real_window
    main_window.QSettings("tededit", "tededit").setValue("gameFolder", str(game_root))
    window, view, _ = real_window(make_window, renderer, tmp_path)
    window.thumbnail_manager.stop()
    window.controllers.cinematics.prompts.ask = lambda *args, **kwargs: "Discard"
    window.shell.browser.set_collapsed(True)
    window.activateWindow(); view.setFocus(); QApplication.processEvents()
    return window, view


def settled(window):
    assert wait_for(lambda: not [k for k in window._tasks if k[0] not in ("thumbnails", "thumbnail_sources")], 60000)
    QApplication.processEvents()


def ground_pixel(view, x, y):
    px, py = view.project(np.array([(x, y, view.ground_height_at(x, y))], dtype=float))[0]
    assert px == px and 40 < px < view.width()-40 and 40 < py < view.height()-40, (x, y)
    return QPointF(float(px), float(py))


def press_release(view, points, button=L, modifiers=Qt.NoModifier):
    from test_native_objects import send as send_view
    send_view(view, QEvent.MouseButtonPress, points[0], button, button, modifiers)
    for point in points[1:]:
        send_view(view, QEvent.MouseMove, point, N, button, modifiers)
        QApplication.processEvents()
    send_view(view, QEvent.MouseButtonRelease, points[-1], button, N, modifiers)
    QApplication.processEvents()


def use_tool(window, entry):
    assert window.shell.activate_entry(entry)
    window.shell.hint.close_hint()
    window.terrain_view.setFocus()
    QApplication.processEvents()


def cells(zone):
    return {(int(c[0]), int(c[1])) for c in (zone.cells or ())}


def free_row(doc, length, below=0):
    """A grid row with `length` unowned cells and two spare either side."""
    owned = set().union(*(cells(zone) for zone in doc.zones))
    model = doc.to_model()
    return next((x, y) for y in range(model.height//2 + below, model.height-2)
                for x in range(2, model.width-length-2)
                if all((c, y) not in owned for c in range(x-2, x+length+2)))


def test_native_tool_gestures_and_save_reopen(make_window, renderer, game_root, tmp_path):
    """Section 8.4 on each renderer: every H4/H5/H8/H14-H16 gesture in the
    Modern 3D view is one history entry, the result survives save and
    reopen, and undo returns the map's bytes."""
    from PySide6.QtTest import QTest
    from tededit.document import MapDocument
    from test_native_editing import map_bytes
    window, view = tools_window(make_window, renderer, game_root, tmp_path)
    doc, hub = window.document, window.controllers
    original, labels = map_bytes(doc), doc.history.labels
    S, C, CS = Qt.ShiftModifier, Qt.ControlModifier, Qt.ControlModifier | Qt.ShiftModifier

    def one_entry(action):
        before = len(doc.history.labels)
        action()
        settled(window)
        assert len(doc.history.labels) == before+1, doc.history.labels[before:]

    def at(x, y):
        return ground_pixel(view, (x+.5)*20, (y+.5)*20)

    # AI zones: Shift-drag paints, Shift+MMB erases, Ctrl-click inside the
    # selected zone moves its centre, Ctrl-click on free ground creates one.
    use_tool(window, "AI Zones")
    index = next(i for i, zone in enumerate(doc.zones) if zone.cells)
    hub.zones.select_record(index)
    hub.zones.set("brush", "Square"); hub.zones.set("cell_radius", 0)
    gx, gy = free_row(doc, 6)
    assert hub.camera.centre_on((gx+3)*20, gy*20); QApplication.processEvents()
    painted = {(gx+i, gy) for i in range(6)}
    one_entry(lambda: press_release(view, [at(x, y) for x, y in sorted(painted)], L, S))
    assert painted <= cells(doc.zones[index])
    erased = (gx+5, gy)
    one_entry(lambda: press_release(view, [at(*erased)], Qt.MiddleButton, S))
    assert erased not in cells(doc.zones[index])
    centre = ((gx+1.5)*20, (gy+.5)*20)
    one_entry(lambda: press_release(view, [ground_pixel(view, *centre)], L, C))
    assert tuple(doc.zones[index].centre[:2]) == pytest.approx(centre, abs=6)
    zones = len(doc.zones)
    hx, hy = free_row(doc, 4, below=4)
    assert hub.camera.centre_on((hx+2)*20, hy*20); QApplication.processEvents()
    one_entry(lambda: press_release(view, [at(hx+2, hy)], L, C))
    assert len(doc.zones) == zones+1 and not doc.zones[-1].cells and hub.zones.record == zones

    # Decals: Shift places two, a click on free ground clears, a click selects
    # one, a drag moves it, and Delete removes the other.
    use_tool(window, "Decals")
    model = doc.to_model()
    middle = (model.width*10., model.height*10.)
    assert hub.camera.centre_on(*middle); QApplication.processEvents()
    count = len(doc.decals)
    a, b = (middle[0]-60, middle[1]), (middle[0]+60, middle[1])
    one_entry(lambda: press_release(view, [ground_pixel(view, *a)], L, S))
    one_entry(lambda: press_release(view, [ground_pixel(view, *b)], L, S))
    assert len(doc.decals) == count+2 and hub.decals.selection == (count+1,)
    press_release(view, [ground_pixel(view, middle[0], middle[1]-150)])
    assert hub.decals.selection == ()
    press_release(view, [ground_pixel(view, *a)])
    assert hub.decals.selection == (count,)
    start = ground_pixel(view, *a)
    one_entry(lambda: press_release(view, [start, start+QPointF(6, 4), start+QPointF(24, 12)]))
    moved = tuple(doc.decals[count].position[:2])
    assert moved != pytest.approx(a, abs=2)
    press_release(view, [ground_pixel(view, *b)])
    assert hub.decals.selection == (count+1,)
    view.setFocus(); QApplication.processEvents()
    one_entry(lambda: QTest.keyClick(view, Qt.Key_Delete))
    assert len(doc.decals) == count+1

    # Tracks: Ctrl+Shift starts, Shift extends twice, Finish creates, and a
    # drag moves the new track's middle point.
    use_tool(window, "Tracks")
    tracks = len(doc.tracks)
    t0 = (middle[0]-80, middle[1]+120)
    press_release(view, [ground_pixel(view, *t0)], L, CS)
    for dx in (60., 120.):
        press_release(view, [ground_pixel(view, t0[0]+dx, t0[1]+dx/3)], L, S)
    assert len(hub.tracks.pending.points) == 3
    one_entry(lambda: window.command_dispatcher.dispatch("tracks.finish_track"))
    assert len(doc.tracks) == tracks+1 and not hub.tracks.pending.points
    px, py = doc.tracks[-1].points[1][:2]
    start = ground_pixel(view, px, py)
    one_entry(lambda: press_release(view, [start, start+QPointF(5, 3), start+QPointF(14, 8)]))
    dragged = tuple(doc.tracks[-1].points[1][:2])
    assert dragged != pytest.approx((px, py), abs=2)

    # Save a copy and reopen it.
    target = tmp_path/"tools-saved.ted"
    doc.save_copy(target)
    reopened = MapDocument.from_bytes(target.read_bytes(), target)
    assert len(reopened.zones) == zones+1
    assert (painted - {erased}) <= cells(reopened.zones[index]) and erased not in cells(reopened.zones[index])
    assert tuple(reopened.zones[index].centre[:2]) == pytest.approx(centre, abs=6)
    assert len(reopened.decals) == count+1
    assert tuple(reopened.decals[count].position[:2]) == pytest.approx(moved, abs=.01)
    assert len(reopened.tracks) == tracks+1
    assert tuple(reopened.tracks[-1].points[1][:2]) == pytest.approx(dragged, abs=.01)

    # Undo every entry: the map's bytes return.
    while len(doc.history.labels) > len(labels):
        assert doc.undo()
    settled(window)
    assert map_bytes(doc) == original
    RESULTS.setdefault(f"m4_{renderer}", {})["gestures_saved_reopened"] = True


def white(p):
    return (p[..., 0] > 225) & (p[..., 1] > 225) & (p[..., 2] > 225)


def test_native_feature_overlay_pixels(
    make_window: Callable[..., MainWindow], renderer: str, game_root: Path, tmp_path: Path,
) -> None:
    """H21 on each renderer, by pixel predicates as Phase 3 does: the selected
    zone's magenta tint, the white brush footprint, a selected decal's amber
    outline and the pending track's white handles each appear in the frame
    only once their state is set."""
    from test_native_objects import _is_amber, frame_image, near, send as send_view
    window, view = tools_window(make_window, renderer, game_root, tmp_path)
    doc, hub = window.document, window.controllers
    results = RESULTS.setdefault(f"m4_{renderer}", {})

    def overlays():
        return view.input._feature_overlays

    # Zone tint: an interior cell of a zone, with the Height tool (no tint)
    # and with AI Zones (the selected zone draws magenta at 35 percent).
    index, (cx, cy) = next((i, c) for i, zone in enumerate(doc.zones) for c in sorted(cells(zone))
                           if all((c[0]+dx, c[1]+dy) in cells(zone) for dx in (-1, 0, 1) for dy in (-1, 0, 1)))
    hub.zones.select_record(index)
    use_tool(window, "Height")
    assert hub.camera.centre_on((cx+.5)*20, (cy+.5)*20); QApplication.processEvents()
    point = ground_pixel(view, (cx+.5)*20, (cy+.5)*20)
    plain, ratio = frame_image(window, view)
    use_tool(window, "AI Zones")
    tinted, _ = frame_image(window, view)

    def patch(pixels):
        x, y, r = round(point.x()*ratio), round(point.y()*ratio), round(3*ratio)
        return pixels[y-r:y+r+1, x-r:x+r+1].reshape(-1, 3).mean(axis=0)
    shift = patch(tinted) - patch(plain)
    results["zone_tint_rgb_shift"] = [round(float(v), 1) for v in shift]
    assert (shift[0]+shift[2])/2 - shift[1] > 15, results

    # Brush footprint: hover a free cell with Shift held and a 3x3 brush;
    # the outline's top edge turns white.
    hub.zones.set("brush", "Square"); hub.zones.set("cell_radius", 1)
    fx_, fy_ = free_row(doc, 5)
    assert hub.camera.centre_on((fx_+2.5)*20, (fy_+.5)*20); QApplication.processEvents()
    hover_at = ground_pixel(view, (fx_+2.5)*20, (fy_+.5)*20)
    edge = ground_pixel(view, (fx_+2.5)*20, (fy_-1)*20)
    before, _ = frame_image(window, view)
    send_view(view, QEvent.MouseMove, hover_at, N, N, Qt.ShiftModifier); QApplication.processEvents()
    assert wait_for(lambda: bool(overlays().zone_footprint), 2000)
    after, _ = frame_image(window, view)
    results["footprint_white"] = (near(before, ratio, edge, 3, white), near(after, ratio, edge, 3, white))
    assert results["footprint_white"][1] > results["footprint_white"][0], results

    # Shift-place a decal to distinguish its selection outline from the placement guide.
    use_tool(window, "Decals")
    model = doc.to_model()
    middle = (model.width*10., model.height*10.)
    assert hub.camera.centre_on(*middle); QApplication.processEvents()
    before, _ = frame_image(window, view)
    press_release(view, [ground_pixel(view, *middle)], L, Qt.ShiftModifier)
    settled(window)
    corners = overlays().decal_selection[0]
    edge = ground_pixel(view, (corners[0][0]+corners[1][0])/2, (corners[0][1]+corners[1][1])/2)
    after, _ = frame_image(window, view)
    results["decal_outline_amber"] = (near(before, ratio, edge, DECAL_PROBE_RADIUS_PX, _is_amber),
                                      near(after, ratio, edge, DECAL_PROBE_RADIUS_PX, _is_amber))
    assert results["decal_outline_amber"][1] > 0 == results["decal_outline_amber"][0], results
    assert doc.undo(); settled(window)

    # A pending track's first handle uses the neutral core.
    use_tool(window, "Tracks")
    marker = (middle[0]-60, middle[1]+60)
    before, _ = frame_image(window, view)
    press_release(view, [ground_pixel(view, *marker)], L, Qt.ControlModifier | Qt.ShiftModifier)
    press_release(view, [ground_pixel(view, marker[0]+80, marker[1])], L, Qt.ShiftModifier)
    assert len(overlays().pending_track) == 2
    after, _ = frame_image(window, view)
    spot = ground_pixel(view, *marker)
    track_before: int = near(before, ratio, spot, TRACK_HANDLE_PROBE_RADIUS_PX, white)
    track_after: int = near(after, ratio, spot, TRACK_HANDLE_PROBE_RADIUS_PX, white)
    results["track_handle_white"] = (track_before, track_after)
    assert track_after > track_before, results
    window.command_dispatcher.dispatch("tracks.cancel_track")
    assert not hub.tracks.pending.points


def test_native_arrival_and_drop_zone_colours(
    make_window: Callable[..., MainWindow], renderer: str, game_root: Path, tmp_path: Path,
) -> None:
    from PySide6.QtGui import QColor
    from test_native_objects import frame_image, near

    window, view = tools_window(make_window, renderer, game_root, tmp_path)
    model: MapModel = window.model
    middle_x, middle_y = model.width * CELL_SIZE * HALF_RATIO, model.height * CELL_SIZE * HALF_RATIO
    assert window.controllers.camera.centre_on(middle_x, middle_y)
    settled(window)
    start: tuple[float, float] = (middle_x - ARRIVAL_HALF_LENGTH_WORLD, middle_y)
    end: tuple[float, float] = (middle_x + ARRIVAL_HALF_LENGTH_WORLD, middle_y)
    hazard = space_guides.Hazard(1, "Asteroids", middle_x, middle_y, GAMEPLAY_RADIUS_WORLD, space_guides.BLOCKING)
    guide = space_guides.Guide(1, start, end, blocking=(hazard.objectid,))
    zone = drop_zones.Zone(
        1, "Drop point", middle_x, middle_y + GAMEPLAY_LAYER_OFFSET_WORLD, GAMEPLAY_RADIUS_WORLD, drop_zones.DROP,
    )
    plain, ratio = frame_image(window, view)
    view.set_feature_overlays(FeatureOverlays(
        arrival=space_guides.ArrivalOverlay((guide,), (hazard,)),
        drop_zones=drop_zones.ZoneOverlay((zone,)),
    ))
    marked, _ratio = frame_image(window, view)
    for probe, colour in (
        ((middle_x - HALF_RATIO * ARRIVAL_HALF_LENGTH_WORLD, middle_y), space_guides.COLOURS[guide.state]),
        ((hazard.x, hazard.y + hazard.radius), space_guides.COLOURS[hazard.kind]),
        ((zone.x + zone.radius, zone.y), drop_zones.COLOURS[zone.kind]),
    ):
        point: QPointF = ground_pixel(view, *probe)
        rgb: np.ndarray = np.asarray(QColor(colour).getRgb()[:RGB_CHANNELS])

        def matches(pixels: np.ndarray) -> np.ndarray:
            return (np.abs(pixels - rgb) <= GAMEPLAY_RGB_TOLERANCE).all(axis=-1)

        assert near(marked, ratio, point, GAMEPLAY_PROBE_RADIUS_PX, matches) > near(
            plain, ratio, point, GAMEPLAY_PROBE_RADIUS_PX, matches,
        )
