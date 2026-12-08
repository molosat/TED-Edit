"""Phase 2 real-window editing, overlays and measured minimap acceptance.

Run only native suites, without QT_QPA_PLATFORM. Set TEDEDIT_REAL_MAP to the
approximately 5 MB land map for the performance gate. Results contain
numbers and renderer names only; the lead records them in the spike document.
"""
import ctypes
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from threading import Event
from time import perf_counter

import numpy as np
import pytest
import shiboken6
from PySide6.QtCore import QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

from tededit.document import MapDocument
from tededit.ui.view_host import BOTTOM_OVERLAY_GAP_PX
from tededit.d3d.camera import EditorCamera
from native_view_probes import TARGET_MS, percentile
from test_document_save import fx
from test_native_d3d_lifecycle import make_map  # noqa: F401
from layer_menu_pick import LayerMenuPick
from test_native_ui_modern import (app, game_root, make_window, wait_for, switch,
    presents_again, qualify_d3d_scene, summarize, assert_swap_gate)  # noqa: F401

pytestmark = pytest.mark.native_windows
RENDERERS = (os.environ["TEDEDIT_NATIVE_RENDERER"],) if os.environ.get("TEDEDIT_NATIVE_RENDERER") else (
    "Direct3D9", "OpenGL")
RESULTS = {}


@pytest.fixture(scope="module", autouse=True)
def report_editing():
    yield
    print("\nPHASE2_NATIVE_RESULTS " + json.dumps(RESULTS, indent=2))


@pytest.fixture(params=RENDERERS)
def renderer(request):
    return request.param


@pytest.fixture
def native_map(tmp_path):
    def make(*, bumpy=False, size=33):
        heights = np.zeros((size, size), np.int16)
        if bumpy:
            heights[size//2, size//2:size//2+2] = (4096, 2048)
        cells = (heights.astype(np.int64) & 0xffff).ravel().tolist()
        raw = fx.land_map(grid=fx.height_grid(size, size, cells=cells,
            layers=fx.layer_list(fx.retail_like_names())),
            extra_terrain=fx.passability_chunk([1]*(size*size)))
        return MapDocument.from_bytes(raw, tmp_path/"native-editing.ted")
    return make


@pytest.fixture
def native_window(make_window, renderer):
    window = make_window(renderer)
    def load(doc):
        window.show_document(doc)
        window.view_host.show_workspace("3d")
        assert wait_for(lambda: window.terrain_view is not None or window.renderer_failure)
        view = window.terrain_view
        if view is None:
            pytest.skip(f"{renderer} unavailable: {window.renderer_failure}")
        if renderer == "Direct3D9":
            from tededit.ui.d3d_view import D3DTerrainView
            if not isinstance(view, D3DTerrainView):
                pytest.skip("Direct3D9 unavailable: application selected OpenGL fallback")
            qualify_d3d_scene(window)
        else:
            if not hasattr(view, "context") or not wait_for(lambda: view.context() is not None, 3000):
                pytest.skip(f"OpenGL 3.3 context unavailable: {window.renderer_failure}")
            if not view.context().isValid():
                pytest.skip("OpenGL 3.3 context is invalid")
        assert presents_again(view), f"{renderer}: view did not present"
        assert switch(window, "modern") == (True, "")
        window.shell.hint.close_hint()
        view.camera = EditorCamera((320, 320, 0), 80, 0, 900)
        window.activateWindow(); view.setFocus(); QApplication.processEvents()
        return window, view
    return load


def pixel_for(view, world):
    _, matrix, projection = view.effective_camera.matrices(*view.view_size())
    clip = np.array((*world, 1.)) @ matrix @ projection
    ndc = clip[:3]/clip[3]
    width, height = view.view_size()
    point = QPoint(round((ndc[0]+1)*width/2), round((1-ndc[1])*height/2))
    assert view.rect().contains(point)
    return point


def gesture(window, view, tool, button=Qt.LeftButton, modifiers=Qt.NoModifier, hold=0, point=None):
    window.controllers.session_controller.set("tool", tool, force=True)
    window.shell.hint.close_hint()
    point = point or view.rect().center()
    picked = view.pick_terrain(QPointF(point))
    assert picked is not None, "known viewport pixel must intersect terrain"
    window.activateWindow(); view.setFocus(); QApplication.processEvents()
    QTest.mousePress(view, button, modifiers, point)
    if hold:
        QTest.qWait(hold)
    QTest.mouseRelease(view, button, modifiers, point)
    assert window.document.history.stroke is None and not window.controllers.strokes.active
    return tuple(round(v) for v in picked)


def map_bytes(doc):
    # preview_bytes deliberately excludes brush planes. Use the real staging
    # path without saving or resetting the history under test.
    return doc.autosave_job()()


def assert_one_edit_and_undo(doc, before, labels):
    assert doc.dirty and len(doc.history.labels) == len(labels)+1
    assert map_bytes(doc) != before
    assert doc.undo() and map_bytes(doc) == before
    assert doc.history.labels == labels and doc.can_redo


@pytest.mark.parametrize("modifiers,direction", ((Qt.NoModifier, 1), (Qt.ControlModifier, -1)))
def test_lmb_raise_and_ctrl_lower(native_window, native_map, modifiers, direction):
    doc = native_map(); window, view = native_window(doc)
    before, labels, heights = map_bytes(doc), doc.history.labels, doc.heights.copy()
    x, y = gesture(window, view, "Raise", modifiers=modifiers)
    assert (int(doc.heights[y, x])-int(heights[y, x]))*direction > 0
    assert_one_edit_and_undo(doc, before, labels)
    np.testing.assert_array_equal(doc.heights, heights)


def test_mmb_hold_smooths_as_one_entry(native_window, native_map):
    doc = native_map(bumpy=True); window, view = native_window(doc)
    before, labels = map_bytes(doc), doc.history.labels
    rough = lambda: sum(float(np.sum(np.diff(doc.heights.astype(float), axis=i)**2)) for i in (0, 1))
    original = rough()
    point = pixel_for(view, (320, 320, 200))
    gesture(window, view, "Raise", Qt.MiddleButton, hold=350, point=point)
    assert rough() < original
    assert_one_edit_and_undo(doc, before, labels)


def test_texture_paints_dominant_layer(native_window, native_map):
    doc = native_map(); window, view = native_window(doc)
    window.controllers.texture.set("slot", 2)
    before, labels = map_bytes(doc), doc.history.labels
    x, y = gesture(window, view, "Paint texture")
    assert doc.layers[y, x] == 2
    assert_one_edit_and_undo(doc, before, labels)


@pytest.mark.parametrize("button", (Qt.LeftButton, Qt.MiddleButton))
def test_passability_lmb_and_mmb(native_window, native_map, button):
    doc = native_map(); window, view = native_window(doc)
    window.controllers.passability.set("code", 0x100)
    window.controllers.view.set("passability_visible", False)
    before, labels = map_bytes(doc), doc.history.labels
    x, y = gesture(window, view, "Paint passability", button)
    assert doc.passability[y, x] == 0x100
    assert view.terrain_overlay_active
    assert window.controllers.view.get("passability_visible") is False
    assert_one_edit_and_undo(doc, before, labels)


def test_overhead_picks_map_centre(native_window, native_map):
    doc = native_map(size=219); window, view = native_window(doc)
    before = map_bytes(doc), doc.history.labels
    QTest.keyClick(view, Qt.Key_D, Qt.ControlModifier)
    assert window.controllers.camera.get("mode") == "Overhead"
    assert (view.camera.pitch_deg, view.camera.yaw_deg) == (80, 0)
    assert view.camera.distance == pytest.approx(4187.7, abs=.5)
    point = view.pick_terrain(QPointF(view.width()/2, view.height()/2))
    assert point == pytest.approx((109, 109), abs=1)
    assert (map_bytes(doc), doc.history.labels) == before


def test_read_only_refuses_with_status(native_window, make_map):
    doc, _ = make_map(33, 33, kind=2)
    window, view = native_window(doc)
    reports = []
    for controller in window.controllers.all():
        controller.status.connect(lambda level, text: reports.append((level, text)))
    before = doc.preview_bytes, doc.history.labels, doc.heights.copy()
    gesture(window, view, "Raise")
    assert reports and reports[-1][0] in ("warning", "error") and reports[-1][1]
    assert (doc.preview_bytes, doc.history.labels) == before[:2]
    np.testing.assert_array_equal(doc.heights, before[2])


def test_missing_editing_capability_recovers_and_retries(native_window, native_map, monkeypatch, request):
    from tededit.cinematic import CinematicDocument
    from tededit.replay import ReplayDocument
    doc = native_map(); window, view = native_window(doc)
    original = map_bytes(doc), doc.history.labels
    gesture(window, view, "Raise")
    before = map_bytes(doc), doc.history.labels
    session = window.session
    request.addfinalizer(lambda: [session.set_document(kind, None) for kind in ("cinematic", "replay")])
    cinematic = CinematicDocument.new(); cinematic.add_key(0, 10)
    replay = ReplayDocument.new(str(doc.path)); replay.add_entry("Move", 5, 0, [])
    session.set_document("cinematic", cinematic); session.set_document("replay", replay)
    def encode(sidecar):
        return sidecar.tec.to_bytes() if hasattr(sidecar, "tec") else sidecar.to_bytes()
    sidecars = [(kind, sidecar, encode(sidecar), len(sidecar._undo), len(sidecar._redo))
                for kind, sidecar in (("cinematic", cinematic), ("replay", replay))]
    window.settings.setValue("interface", "modern")
    with monkeypatch.context() as limited:
        limited.setattr(view, "editing_capabilities", lambda: frozenset({"pick_terrain"}))
        view.failed.emit("injected missing editing capability")
        assert wait_for(lambda: window.shell.name == "legacy" and window.view_host.current_workspace() == "2d")
        assert window.retry_3d()
        # Retry creates a new real adapter: inject the capability fault at its
        # class, before its queued initialization/presentation callback.
        replacement = window.terrain_view
        limited.setattr(type(replacement), "editing_capabilities", lambda self: frozenset({"pick_terrain"}))
        assert wait_for(lambda: not window.renderer_recovery.retry_pending
                        and not window.renderer_recovery.recovery_pending
                        and window.shell.name == "legacy" and window.view_host.current_workspace() == "2d")
        assert window.shell.name == "legacy" and window.view_host.current_workspace() == "2d"
        assert "stroke" in window.renderer_failure and "brush_ring" in window.renderer_failure
    assert window.session is session and window.document is doc
    assert (map_bytes(doc), doc.history.labels) == before
    assert window.settings.value("interface") == "modern"
    assert window.retry_3d()
    assert wait_for(lambda: not window.renderer_recovery.retry_pending)
    assert not window.renderer_failure and presents_again(window.terrain_view)
    assert (map_bytes(doc), doc.history.labels) == before
    for kind, sidecar, encoded, undo_count, redo_count in sidecars:
        assert session.document(kind) is sidecar and encode(sidecar) == encoded
        assert (len(sidecar._undo), len(sidecar._redo)) == (undo_count, redo_count)
    assert doc.undo() and (map_bytes(doc), doc.history.labels) == original


def screen_image(widget):
    origin = widget.mapToGlobal(QPoint())
    screen = widget.screen()
    bounds = screen.geometry()
    if not bounds.contains(origin) or not bounds.contains(widget.mapToGlobal(widget.rect().bottomRight())):
        pytest.skip(f"Display is too small for a complete native overlay screen capture at this scaling: "
                    f"{widget.objectName()} at {origin.toTuple()} size {widget.size().toTuple()}, screen {bounds.getRect()}, "
                    f"window {widget.window().frameGeometry().getRect()}")
    image = screen.grabWindow(0, origin.x(), origin.y(), widget.width(), widget.height()).toImage()
    if not ctypes.windll.user32.GetForegroundWindow():
        desktop = screen.grabWindow(0).toImage().convertToFormat(QImage.Format_RGBA8888)
        if desktop.isNull() or not np.any(np.frombuffer(desktop.constBits(), np.uint8).reshape(-1, 4)[:, :3]):
            pytest.skip("No interactive desktop: Windows reports no foreground window and screen capture is all black")
    return image


def assert_overlay_pixels(window, view):
    from tededit.tools.golden import overlay_compare
    from tededit.ui.theme import unthemed_widgets
    shell = window.shell
    user32 = ctypes.windll.user32
    user32.GetParent.argtypes = [ctypes.c_void_p]; user32.GetParent.restype = ctypes.c_void_p
    user32.IsWindowVisible.argtypes = [ctypes.c_void_p]
    stack = int(window.view_host._viewport_stack.winId())
    page = int(window.view_host.shortcut_owner().winId())
    assert user32.GetParent(page) == stack
    if not hasattr(window, "command_palette"):
        window.open_palette()
        window.command_palette.hide()
    assert presents_again(view)
    for root in (*shell.theme_roots(), window.command_palette):
        assert not unthemed_widgets(root, window.view_host.view_widgets())
        assert not root.grab().isNull()
    for group in shown_overlay_groups(shell):
        assert group.isVisible() and group.isEnabled()
        assert user32.GetParent(int(group.winId())) == stack
        assert user32.IsWindowVisible(int(group.winId()))
    def stable_compare(widget):
        # A group can repaint between the screen grab and its own render (the
        # minimap frustum while a retried view settles). Require two
        # consecutive matching captures, so a transient match cannot hide an
        # intermittently covered or stale group.
        passes, detail = 0, None
        for _ in range(6):
            expected = widget.grab().toImage()
            actual = screen_image(widget)
            ok, line = overlay_compare(actual, expected)
            detail = (widget.objectName(), line, actual.size(), expected.size(),
                      actual.pixelColor(2, 2).name(), expected.pixelColor(2, 2).name())
            passes = passes+1 if ok else 0
            if passes == 2:
                return True, detail
            wait_for(lambda: False, 50 if ok else 100)
        return False, detail
    assert_overlay_placement(window, shell)
    for group in shown_overlay_groups(shell):
        ok, detail = stable_compare(group)
        assert ok, detail
    assert len(shell.toasts._labels) == 3
    for label in shell.toasts._labels:
        ok, detail = stable_compare(label)
        assert ok, detail


# Where each native overlay group belongs (verification criteria), stated here rather than
# read back from the shell's own registration.
OVERLAY_ANCHORS = {"cameraChips": "top-right", "keyHintStrip": "bottom-left",
                   "minimap": "bottom-right", "toastHost": "top-center", "hintPill": "bottom-center"}


def shown_overlay_groups(shell) -> list[QWidget]:
    # The hint pill hides by design while Select is active and no tool wants anything.
    return [group for group in shell.overlay_groups if group is not shell.hint_pill or not group.isHidden()]


def assert_overlay_placement(window, shell):
    """Each group's real window rectangle sits at its anchor inside the
    viewport page's window rectangle (8 logical pixels in), read from Win32
    rather than from the layout code under test."""
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    user32.GetWindowRect.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.RECT)]
    def rect(widget):
        r = wintypes.RECT()
        assert user32.GetWindowRect(int(widget.winId()), ctypes.byref(r))
        return r
    page = rect(window.view_host.shortcut_owner())
    assert sorted(g.objectName() for g in shell.overlay_groups) == sorted(OVERLAY_ANCHORS)
    tops = []
    corner_tops = [rect(o).top for o in shown_overlay_groups(shell)
                   if OVERLAY_ANCHORS[o.objectName()] in ("bottom-left", "bottom-right")]
    for group in shown_overlay_groups(shell):
        anchor, g = OVERLAY_ANCHORS[group.objectName()], rect(group)
        dpr = group.devicePixelRatioF()
        # Groups snap inward to whole device pixels by up to step-1 logical
        # pixels (3 at 125%, 1 at 150%); the slack allows that move.
        from tededit.ui.view_host import ViewportOverlays
        inset, slack = 8*dpr, 2+dpr*ViewportOverlays._device_step(dpr)
        where = (group.objectName(), anchor, (g.left, g.top, g.right, g.bottom),
                 (page.left, page.top, page.right, page.bottom))
        assert g.right > g.left and g.bottom > g.top, where
        assert (g.left >= page.left+inset-slack and g.right <= page.right-inset+slack and
                g.top >= page.top+inset-slack and g.bottom <= page.bottom-inset+slack), where
        if anchor.startswith("bottom"):
            # At narrow widths the bottom-centre pill sits a gap above the bottom corner group it would overlap.
            gap = BOTTOM_OVERLAY_GAP_PX*dpr
            is_lifted = anchor == "bottom-center" and any(abs(g.bottom-(top-gap)) <= slack for top in corner_tops)
            assert abs(g.bottom-(page.bottom-inset)) <= slack or is_lifted, where
        else:
            tops.append((g, where, dpr, inset, slack))
        if anchor.endswith("right"):
            assert abs(g.right-(page.right-inset)) <= slack, where
        elif anchor.endswith("left"):
            assert abs(g.left-(page.left+inset)) <= slack, where
        else:
            assert abs((g.left+g.right)-(page.left+page.right))/2 <= slack, where
    # A top group starts at the inset. At narrow widths it may instead sit
    # 5 logical pixels below a top group it would overlap at the inset (it
    # collides horizontally within 4 pixels). Top groups never overlap.
    for g, where, dpr, inset, slack in tops:
        others = [o for o, *_ in tops if o is not g]
        stacked = [o for o in others if abs(g.top-(o.bottom+4*dpr)) <= slack
                   and g.left < o.right+4*dpr and o.left < g.right+4*dpr]
        assert abs(g.top-(page.top+inset)) <= slack or stacked, where
        for o in others:
            assert (g.right <= o.left or o.right <= g.left or g.bottom <= o.top or o.bottom <= g.top), where


def overlay_round_trip(window, view):
    doc = window.document; shell = window.shell
    before = map_bytes(doc), doc.history.labels
    shell.activate_entry("Height"); shell.hint.close_hint()
    assert wait_for(lambda: shell.minimap.image is not None)
    def toasts():
        for index in range(3):
            window.controllers.height.report("warning", f"Native warning {index+1}")
        # Hold them: at DPR 2 the pixel checks can outlast the 4 s lifetime,
        # and an expiry mid-check compared an emptied host with the screen.
        window.shell.toasts.expiry.stop()
        QApplication.processEvents()
    toasts(); assert_overlay_pixels(window, view)
    # A physical hit-test proves the native viewport is below each clickable
    # group; QTest then delivers the same Qt input and verifies its outcome.
    class POINT(ctypes.Structure):
        _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]
    user32 = ctypes.windll.user32
    user32.WindowFromPoint.argtypes = [POINT]; user32.WindowFromPoint.restype = ctypes.c_void_p
    user32.IsChild.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    for group, target in ((shell.camera_chips, shell.camera_chips.buttons["Overhead"]),
                          (shell.minimap, shell.minimap)):
        point = target.mapToGlobal(target.rect().center())
        ratio = target.devicePixelRatioF()
        hit = user32.WindowFromPoint(POINT(round(point.x()*ratio), round(point.y()*ratio)))
        assert hit == int(group.winId()) or user32.IsChild(int(group.winId()), hit)
        QTest.mouseClick(target, Qt.LeftButton)
    assert window.controllers.camera.get("mode") == "Overhead"
    # The layers are a menu on the camera chips' Layers button (no chip grid).
    button = shell.camera_chips.layers_button
    point = button.mapToGlobal(button.rect().center())
    hit = user32.WindowFromPoint(POINT(round(point.x()*button.devicePixelRatioF()),
                                       round(point.y()*button.devicePixelRatioF())))
    assert hit == int(shell.camera_chips.winId()) or user32.IsChild(int(shell.camera_chips.winId()), hit)
    LayerMenuPick(shell, "objects").run()
    assert window.controllers.view.get("objects_visible") is False
    assert tuple(view.camera.target[:2]) == pytest.approx((320, 320), abs=5)
    assert (map_bytes(doc), doc.history.labels) == before
    for widget in (shell.key_hint_strip, *shell.toasts._labels):
        QTest.mouseClick(widget, Qt.LeftButton)
    assert (map_bytes(doc), doc.history.labels) == before
    # Pick uncovered terrain, proving the overlays do not eat the whole pane.
    point = view.rect().center()
    for group in shell.overlay_groups:
        assert not group.geometry().contains(view.mapTo(group.parentWidget(), point))
    gesture(window, view, "Raise", point=point)
    assert_one_edit_and_undo(doc, *before)
    assert switch(window, "legacy") == (True, "")
    for group in shell.overlay_groups:
        assert group.isHidden() and not group.isEnabled()
        assert not user32.IsWindowVisible(int(group.winId()))
    assert switch(window, "modern") == (True, "")
    assert window.shell is shell
    toasts(); assert_overlay_pixels(window, view)
    LayerMenuPick(shell, "objects").run()          # the menu still opens and acts after a shell swap
    assert window.controllers.view.get("objects_visible") is True
    assert switch(window, "legacy") == (True, "")
    window.interface_switcher.faults["layout"] = "native overlay rollback"
    ok, message = switch(window, "modern")
    assert not ok and "native overlay rollback" in message
    assert all(not shiboken6.isValid(g) or (g.isHidden() and not g.isEnabled()) for g in shell.overlay_groups)
    window.interface_switcher.faults.clear()
    assert switch(window, "modern") == (True, "")
    toasts(); assert_overlay_pixels(window, view)
    view.failed.emit("native overlay recovery")
    assert wait_for(lambda: window.shell.name == "legacy" and window.view_host.current_workspace() == "2d")
    assert all(not shiboken6.isValid(g) or (g.isHidden() and not g.isEnabled()) for g in shell.overlay_groups)
    assert window.retry_3d() and wait_for(lambda: not window.renderer_recovery.retry_pending)
    assert switch(window, "modern") == (True, "")
    toasts(); assert_overlay_pixels(window, window.terrain_view)
    assert map_bytes(doc) == before[0] and doc.history.labels == before[1]


@pytest.mark.parametrize("scale", ("1", "1.25", "1.5", "2"))
def test_overlay_visibility_and_stacking_at_every_scaling(renderer, scale, tmp_path):
    # QT_SCALE_FACTOR multiplies the monitor's native DPI. Disable that
    # automatic component so these cases exercise the four stated DPRs, and
    # pin the logical font DPI at 96 as on a real display of that scale
    # (otherwise fonts keep the monitor's 144 DPI: 24 px text at every DPR).
    env = dict(os.environ, QT_SCALE_FACTOR=scale, QT_ENABLE_HIGHDPI_SCALING="0", QT_FONT_DPI="96",
               TEDEDIT_NATIVE_CHILD="1", TEDEDIT_NATIVE_RENDERER=renderer,
               PYTHONIOENCODING="utf-8")
    bootstrap = ("import os,pytest,sys; original=os.mkdir; "
                 "os.mkdir=lambda path,mode=511,**kw: original(path,511,**kw); "
                 "raise SystemExit(pytest.main(sys.argv[1:]))")
    # The mcp dependency brings anyio, whose plugin can shape collection and calls.
    result = subprocess.run([sys.executable, "-c", bootstrap, "-q", "-rs", "-p", "no:cacheprovider",
                             "-p", "no:anyio",
        __file__+"::test_overlay_groups_child", "--basetemp", str(tmp_path/"native-dpi")],
        env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240)
    assert result.returncode == 0, result.stdout+result.stderr
    if "1 skipped" in result.stdout:
        pytest.skip(f"{renderer} at {scale}: {result.stdout.strip()}")
    assert "1 passed" in result.stdout, result.stdout


@pytest.mark.skipif(os.environ.get("TEDEDIT_NATIVE_CHILD") != "1", reason="fresh native DPI subprocess only")
def test_overlay_groups_child(native_window, native_map):
    window, view = native_window(native_map())
    assert view.devicePixelRatioF() == pytest.approx(float(os.environ["QT_SCALE_FACTOR"]))
    overlay_round_trip(window, view)


@pytest.mark.native_timing
def test_real_map_minimap_metrics(make_window, renderer, monkeypatch):
    path = os.environ.get("TEDEDIT_REAL_MAP")
    if not path or not Path(path).is_file():
        pytest.skip("Set TEDEDIT_REAL_MAP to the real approximately 5 MB land map for minimap/timing acceptance")
    from tededit.ui import minimap
    capture_ms, dispatch_ms, worker_ms, install_ms, gaps, ready_ms = [], [], [], [], [], []
    paused, released = Event(), Event()
    pause_next = [False]
    cancelled_workers = []
    original_capture, original_run = minimap.capture_minimap, minimap._Worker.run
    def capture(*args):
        start = perf_counter()
        try:
            snapshot = original_capture(*args)
            assert snapshot.heights is None or max(snapshot.heights.shape) <= 257
            return snapshot
        finally:
            capture_ms.append((perf_counter()-start)*1000)
    def run(worker):
        if pause_next[0]:
            pause_next[0] = False
            paused.set()
            assert released.wait(10), "cancellation probe did not release its worker"
        start = perf_counter()
        try:
            return original_run(worker)
        finally:
            worker_ms.append((perf_counter()-start)*1000)
            cancelled_workers.append(worker.cancelled.is_set())
            spans.append(("worker", start, perf_counter()))
    # The plan gates the minimap-attributable heartbeat gap: the minimap's own
    # main-thread work plus its worker's overlap (counted as if it held the
    # GIL throughout). Renderer frames and the rest of the shell's repaint are
    # reported, not gated. The worker term is wall time, so it also counts the
    # worker's waits for a GIL the GUI thread holds: Python in the renderer's
    # frames stretches it (2026-10-22: worst 8.5-8.9 ms in a full-file D3D9
    # run after an earlier change cut the per-frame Python; 16.01 ms before it). Virtual overrides are patched before the window
    # exists so the C++ callers see the timed methods.
    spans = []
    def timed(kind, method):
        def wrapper(*args):
            start = perf_counter()
            try:
                return method(*args)
            finally:
                spans.append((kind, start, perf_counter()))
        return wrapper
    from tededit.ui.d3d_view import D3DTerrainView
    from tededit.ui.terrain3d import Terrain3DView
    monkeypatch.setattr(minimap, "capture_minimap", capture)
    monkeypatch.setattr(minimap._Worker, "run", run)
    painted, timed_paint = [], timed("minimap", minimap.Minimap.paintEvent)
    def paint(*args):
        timed_paint(*args); painted.append(perf_counter())
    monkeypatch.setattr(minimap.Minimap, "paintEvent", paint)
    monkeypatch.setattr(D3DTerrainView, "render", timed("frame", D3DTerrainView.render))
    monkeypatch.setattr(Terrain3DView, "paintGL", timed("frame", Terrain3DView.paintGL))
    # Phase 2 measured the minimap without thumbnail work (Phase 3 measures it
    # separately). Stopping the manager cannot interrupt a batch already
    # building the archive index or the object definitions, minutes of Python
    # on the cold test cache whose GIL hold stretched the OpenGL captures and
    # workers past their gates, so thumbnails never start here.
    from tededit.ui.main_window import MainWindow
    monkeypatch.setattr(MainWindow, "_start_thumbnails", lambda self, catalogue: None)
    window = make_window(renderer)
    start = perf_counter(); assert window.open_map(path)
    opened_ms = (perf_counter()-start)*1000
    assert window.document.editable and window.document.heights is not None
    window.view_host.show_workspace("3d")
    if renderer == "Direct3D9":
        qualify_d3d_scene(window)
    elif window.terrain_view is None or not hasattr(window.terrain_view, "context"):
        pytest.skip("OpenGL unavailable for real-map minimap acceptance")
    assert wait_for(lambda: not window._tasks, 60000), sorted(window._tasks)
    start = perf_counter(); assert switch(window, "modern") == (True, "")
    mini = window.shell.minimap
    original_install, original_dispatch = mini._install, mini._dispatch
    dispatched, installed_at = [perf_counter()], []
    def install(*args):
        start = perf_counter()
        original_install(*args)
        install_ms.append((perf_counter()-start)*1000)
        spans.append(("minimap", start, perf_counter())); installed_at.append(perf_counter())
        if mini.image is not None:
            ready_ms.append((perf_counter()-dispatched[0])*1000)
    def dispatch():
        dispatched[0] = perf_counter(); start = perf_counter()
        original_dispatch()
        dispatch_ms.append((perf_counter()-start)*1000)
        spans.append(("minimap", start, perf_counter()))
    mini._result.ready.disconnect(mini._install); mini._result.ready.connect(install)
    mini.debounce.timeout.disconnect(mini._dispatch); mini.debounce.timeout.connect(dispatch)
    last, beats = [perf_counter()], []
    heartbeat = QTimer(window); heartbeat.setInterval(5)
    def beat():
        now = perf_counter(); gaps.append((now-last[0])*1000); beats.append((last[0], now)); last[0] = now
    heartbeat.timeout.connect(beat); heartbeat.start()
    doc = window.document; before = map_bytes(doc), doc.history.labels
    try:
        assert wait_for(lambda: mini.image is not None)
        cold_ms = (perf_counter()-start)*1000
        cold_capture_count = len(capture_ms)
        mini.refresh(); unchanged_workers = len(worker_ms)
        window.interface_switcher.timings.clear()
        resume_capture_ms = []
        for _ in range(10):
            assert switch(window, "legacy") == (True, "")
            started = perf_counter(); assert switch(window, "modern") == (True, "")
            resume_capture_ms.append((perf_counter()-started)*1000)
        assert len(worker_ms) == unchanged_workers
        assert len(capture_ms) == cold_capture_count
        edit_workers = len(worker_ms)
        edit_beats = []
        view = window.terrain_view
        window.controllers.camera.overhead()
        for _ in range(10):
            count = len(install_ms)
            gesture(window, view, "Raise")
            # Start the heartbeat interval after the brush's synchronous
            # kernel work. These gaps cover settled minimap work, not renderer
            # frames, brush encoding, switches or the byte verification below.
            gap_start = len(gaps); last[0] = perf_counter()
            assert wait_for(lambda: len(install_ms) > count and mini._running is None)
            # Close the window only after the installed image has painted and
            # a heartbeat has ended the interval holding that paint.
            installed = installed_at[-1]
            assert wait_for(lambda: painted and painted[-1] > installed and beats and beats[-1][1] > painted[-1])
            assert len(beats) > gap_start, "the edit contributed no heartbeat samples"
            edit_beats.extend(beats[gap_start:])
        assert len(worker_ms)-edit_workers == 10
        assert len(doc.history.labels) == len(before[1])+10
        heartbeat.stop()
        after = map_bytes(doc)
        assert after != before[0]
        for _ in range(10):
            assert doc.undo()
        assert map_bytes(doc) == before[0] and doc.history.labels == before[1]
        assert wait_for(lambda: mini._running is None and not mini.debounce.isActive())
        # Park an in-flight real worker. Its stale result must not install;
        # resuming the changed revision must produce exactly one new job.
        cached = mini.image
        pause_next[0] = True
        gesture(window, view, "Raise")
        mini._dispatch()
        assert wait_for(paused.is_set)
        assert switch(window, "legacy") == (True, "")
        released.set()
        assert wait_for(lambda: mini._running is None)
        assert mini.image is cached and cancelled_workers[-1]
        count = len(worker_ms)
        assert switch(window, "modern") == (True, "")
        assert wait_for(lambda: mini._running is None and not mini.debounce.isActive())
        assert len(worker_ms) == count+1 and mini.image is not cached
        assert doc.undo() and map_bytes(doc) == before[0] and doc.history.labels == before[1]
        assert wait_for(lambda: mini._running is None and not mini.debounce.isActive())
        def overlap(kind, start, end):
            return sum(max(0., min(e, end)-max(s, start)) for k, s, e in spans if k == kind)*1000
        attributed = [(overlap("minimap", *b)+overlap("worker", *b), (b[1]-b[0])*1000, overlap("frame", *b))
                      for b in edit_beats]
        edit_gap = max((a for a, _, _ in attributed), default=0)
        switch_ms = [record["ms"] for record in window.interface_switcher.timings]
        switches: dict = summarize(window.interface_switcher.timings)
        stats = {"open_ms": opened_ms, "cold_ready_ms": cold_ms,
            "capture_ms": capture_ms, "capture_enqueue_ms": dispatch_ms,
            "worker_ms": worker_ms, "install_ms": install_ms, "image_ready_ms": ready_ms,
            "worker_count": len(worker_ms), "unchanged_resume_workers": 0,
            "cancelled_workers": sum(cancelled_workers), "stale_installations": 0,
            "settled_edit_workers": 10, "cold_capture_count": cold_capture_count,
            "resume_ms": resume_capture_ms, "switch_p95_ms": percentile(switch_ms, .95),
            "switch_median_ms": percentile(switch_ms, .5),
            "switch_destination_median_ms": switches["destination_median_ms"], "switch_max_ms": switches["max_ms"],
            "capture_enqueue_p95_ms": percentile(dispatch_ms, .95),
            "capture_enqueue_median_ms": percentile(dispatch_ms, .5),
            "worker_median_ms": percentile(worker_ms, .5), "worker_p95_ms": percentile(worker_ms, .95),
            "install_median_ms": percentile(install_ms, .5), "install_p95_ms": percentile(install_ms, .95),
            "heartbeat_max_ms": max(gaps, default=0), "editing_minimap_heartbeat_max_ms": edit_gap,
            "editing_heartbeat_max_ms": max((g for _, g, _ in attributed), default=0),
            "editing_frame_max_ms": max((f for _, _, f in attributed), default=0),
            "editing_other_max_ms": max((g-f-a for a, g, f in attributed), default=0)}
        RESULTS[renderer] = stats
        assert opened_ms <= 3000
        # A burst during one swap can dominate the p95 of this short series.
        if renderer == "OpenGL":
            assert_swap_gate(switches)
        else:
            assert median(switch_ms) < TARGET_MS
        assert percentile(dispatch_ms, .95) <= 8
        assert percentile(install_ms, .95) <= 4
        worst = sorted(zip(attributed, edit_beats), key=lambda pair: pair[0][0], reverse=True)[:3]
        assert edit_gap <= 16, "worst beats (attributed, beat, frame, minimap, worker ms): " + repr(
            [(round(a, 2), round(g, 2), round(f, 2), round(overlap("minimap", *b), 2), round(overlap("worker", *b), 2))
             for (a, g, f), b in worst])
        assert ready_ms and ready_ms[0] <= 500
    finally:
        released.set()
        heartbeat.stop()
