"""Phase 1 hot-swap spike (the design notes recorded test results and §9).

Moves the D3D9 view's native window between two shell parents on Qt's
windows platform and records, per round, whether winId changes, whether
the renderer and its device survive, the native surface events Qt sends,
and the time from the request to the first successful present. It also
measures the stable-host alternative (the view never changes parent), a
forced native-window replacement with the renderer recreated, and a device
reset. Every swap renders once immediately (the 16 ms frame timer keeps
running), so the first present does not wait for the timer's phase.

Every scenario presents once before timing starts (warm-up), so no sample
includes the view's first frame.

The gated swaps keep the view's size constant (the destination slot matches
the source), so no device reset happens; reparent_resize and
stable_host_resize repeat the same swaps with a size change and, like
device_reset, are reported but do not gate. A gated swap must keep the
viewport visible and presenting throughout (no Hide event, no failed
present before the first one after the swap). decide() needs the clear scene
and the terrain scene (--map). The gate is a design decision recorded in
the design notes that may be revisited.

PowerShell, repository root, QT_QPA_PLATFORM unset:

    py -3.12 -m tededit.tools.hotswap_spike --rounds 10
    py -3.12 -m tededit.tools.hotswap_spike --rounds 10 --map <local .ted> --out <scratch>\\spike.json

Without --map only the clear scene is measured and decide() cannot qualify
a strategy. The JSON holds numbers and event names only: no paths, no user
names.
"""

import argparse
import ctypes
import json
import math
import os
import statistics
import sys
from time import perf_counter

FRAME_MS = 1000.0 / 60.0
TIMEOUT_MS = 3000
TARGET_MS = 200.0
SCENES = ("clear", "terrain")
SWAP_SCENARIOS = ("reparent_same_window", "stable_host", "reparent_resize",
                  "stable_host_resize", "reparent_other_window")
SCENARIOS = SWAP_SCENARIOS + ("forced_replacement", "device_reset")
# Constant-size swaps judged by decide(), by strategy (reparenting preferred).
GATED = {"reparenting": "reparent_same_window", "stable-host": "stable_host"}
RESIZE_SCENARIOS = ("reparent_resize", "stable_host_resize")
REPLACEMENT_METHODS = ("qwindow_destroy_create", "reparent_top_level")
SAMPLES_PER_ROUND = {name: (2 if name in SWAP_SCENARIOS else 1) for name in SCENARIOS}


def interruption_frames(ms):
    return ms / FRAME_MS


def continuity_errors(samples):
    """The shared swap rule (verification criteria and 17; design decision):
    the viewport stays visible and presenting throughout every swap.
    Samples come from swap_record(); [] when they pass."""
    if not samples:
        return ["no swap samples"]
    errors = []
    if any(not (s["visible_before"] and s["visible_after"]) for s in samples):
        errors.append("the viewport was not visible before and after every swap")
    if any(s["hidden_during"] for s in samples):
        errors.append("the viewport was hidden during a swap")
    if any(s["skipped_before_present"] for s in samples):
        errors.append("a present failed during a swap")
    return errors


def application():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([sys.argv[0]])


def keep_display_awake():
    """An asleep display makes every PresentEx return S_PRESENT_OCCLUDED."""
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)


def native_window_alive(hwnd):
    return bool(hwnd) and bool(ctypes.windll.user32.IsWindow(ctypes.c_void_p(hwnd)))


def wait_for(condition, timeout_ms=TIMEOUT_MS):
    """Spin a real event loop until condition() holds (no QTest.qWait polling)."""
    from PySide6.QtCore import QEventLoop, QTimer
    if condition():
        return True
    loop, poll, deadline = QEventLoop(), QTimer(), QTimer()
    poll.timeout.connect(lambda: condition() and loop.quit())
    deadline.setSingleShot(True)
    deadline.timeout.connect(loop.quit)
    poll.start(1)
    deadline.start(timeout_ms)
    loop.exec()
    poll.stop()
    deadline.stop()
    # PySide keeps a connected lambda after its timer is gone; this one
    # captures the caller's condition, and with it whole windows.
    poll.timeout.disconnect()
    deadline.timeout.disconnect()
    return condition()


_FILTER_TYPE = None


def _surface_filter_type():
    """One filter class for every probe. Shiboken keeps each QObject subclass
    it sees for the life of the process, so a class defined per probe, closing
    over its view, kept every probed window (and its game data) alive."""
    global _FILTER_TYPE
    if _FILTER_TYPE is None:
        from PySide6.QtCore import QEvent, QObject
        from PySide6.QtGui import QPlatformSurfaceEvent

        class SurfaceFilter(QObject):
            def __init__(self, probe):
                super().__init__()
                self.probe = probe

            def eventFilter(self, obj, event):
                kind, events = event.type(), self.probe.events
                if obj is self.probe.view and kind in (QEvent.Type.Hide, QEvent.Type.Show):
                    events.append("Hide" if kind == QEvent.Type.Hide else "Show")
                elif kind == QEvent.Type.WinIdChange:
                    events.append("WinIdChange")
                elif kind == QEvent.Type.PlatformSurface:
                    created = (event.surfaceEventType()
                               == QPlatformSurfaceEvent.SurfaceEventType.SurfaceCreated)
                    events.append("SurfaceCreated" if created else "SurfaceAboutToBeDestroyed")
                return False

        _FILTER_TYPE = SurfaceFilter
    return _FILTER_TYPE


class Probe:
    """One D3D view plus the surface events and presents it reports."""

    def __init__(self, view):
        self.view = view
        self.events = []
        self.presents = []
        self.skips = []
        view.frame_status.connect(self._status)
        self._filter = _surface_filter_type()(self)
        view.installEventFilter(self._filter)
        self._handle = None
        self.watch_handle()

    def watch_handle(self):
        handle = self.view.windowHandle()
        if handle is not None and handle is not self._handle:
            handle.installEventFilter(self._filter)
            self._handle = handle

    def _status(self, text):
        (self.presents if text == "Presented" else self.skips).append(perf_counter())

    def presented_after(self, moment):
        return next((t for t in self.presents if t >= moment), None)


def swap_record(probe, start, visible_before, size_before):
    """Viewport continuity for one swap that began at start (verification criteria and 17).
    Clear probe.events before the swap; call after its first present."""
    view = probe.view
    first = probe.presented_after(start)
    return {
        "visible_before": visible_before,
        "visible_after": view.isVisible(),
        "hidden_during": "Hide" in probe.events,
        "skipped_before_present": sum(1 for t in probe.skips if t >= start and (first is None or t <= first)),
        "resized": view.size() != size_before,
    }


def warm_up(probe):
    """Present once before timing starts, so no sample includes the first frame."""
    render_now(probe.view)
    return wait_for(lambda: bool(probe.presents))


def render_now(view):
    """Draw one frame now instead of waiting for the frame timer's next tick."""
    if view.renderer is not None and view.isVisible() and not view._failed:
        view.render()


def measure(probe, move, *, recreate_on_change=True):
    """Run move() (returns the perf_counter() when the destination became
    visible) and time the first present after it."""
    view = probe.view
    hwnd = int(view.winId())
    renderer = view.renderer
    size = view.size()
    visible = view.isVisible()
    probe.events.clear()
    start = perf_counter()
    shown, method = move()
    probe.watch_handle()
    after = int(view.winId())
    changed = after != hwnd
    recreated = False
    if changed and recreate_on_change:
        # The planned replacement path (verification criteria): release the one device,
        # recreate it on the new HWND and rebuild the scene.
        view.cleanup()
        view._failed = False
        view._start_renderer()
        recreated = True
    render_now(view)
    presented = wait_for(lambda: probe.presented_after(shown) is not None)
    first = probe.presented_after(shown)
    return {
        **swap_record(probe, start, visible, size),
        "method": method,
        "hwnd_changed": changed,
        "old_hwnd_alive": native_window_alive(hwnd) if changed else True,
        "renderer_kept": view.renderer is renderer and not recreated,
        "recreated": recreated,
        "failed": bool(view._failed),
        "events": list(probe.events),
        "request_to_present_ms": (first - start) * 1000 if first else None,
        "shown_to_present_ms": (first - shown) * 1000 if first else None,
        "skipped_frames": sum(1 for t in probe.skips if t >= start),
        "presented": presented,
    }


def _scene_factories(map_path):
    """The clear scene (a bare D3DView), plus a terrain view of a local map
    when --map is given, so that swaps and HWND replacement are also timed
    with a real scene."""
    from ..ui.d3d_view import D3DTerrainView, D3DView
    if not map_path:
        return [("clear", D3DView)]
    from ..document import MapDocument
    from ..gamedata import GameData, find_game_roots
    root = os.environ.get("TEDEDIT_GAME") or next(iter(find_game_roots()), None)
    if root is None:
        raise RuntimeError("--map needs the game: set TEDEDIT_GAME or install the game")
    document = MapDocument.open(map_path)
    data = GameData(root)

    def terrain():
        view = D3DTerrainView()
        view.set_game_data(data)
        view.set_document(document)
        view.set_model(document.to_model())
        return view
    return [("clear", D3DView), ("terrain", terrain)]


def _settle(app):
    for _ in range(3):
        app.processEvents()


def _teardown(window, view, *others):
    view.cleanup()
    for widget in (window, *others):
        widget.close()
        widget.deleteLater()
    _settle(application())


def _legacy_modern(view_factory):
    """A main window with a Legacy tab widget and a parked Modern widget, both
    children of the same top-level window (the order Variant R must use)."""
    from PySide6.QtWidgets import QLabel, QMainWindow, QTabWidget, QVBoxLayout, QWidget
    window = QMainWindow()
    window.resize(1280, 800)
    parking = QWidget(window)
    parking.hide()
    tabs = QTabWidget()
    tabs.addTab(QLabel("2D"), "2D Map")
    view = view_factory()
    tabs.addTab(view, "3D View")
    window.setCentralWidget(tabs)
    modern = QWidget(parking)
    layout = QVBoxLayout(modern)
    layout.setContentsMargins(56, 44, 0, 24)
    window.show()
    tabs.setCurrentIndex(1)
    return window, parking, tabs, modern, layout, view


def _match_slot(tabs, view, layout):
    """Give the Modern slot exactly the Legacy tab page's geometry (no resize)."""
    from PySide6.QtCore import QPoint
    origin = view.mapTo(tabs, QPoint(0, 0))
    layout.setContentsMargins(origin.x(), origin.y(),
                              tabs.width() - origin.x() - view.width(),
                              tabs.height() - origin.y() - view.height())


def _reparent(view_factory, rounds, constant):
    app = application()
    window, parking, tabs, modern, layout, view = _legacy_modern(view_factory)
    wait_for(lambda: view.renderer is not None)
    if constant:
        _match_slot(tabs, view, layout)
    probe = Probe(view)
    warm_up(probe)

    def to_modern():
        modern.setParent(window)          # same top-level before the view moves
        tabs.removeTab(1)
        layout.addWidget(view)
        window.takeCentralWidget()
        tabs.setParent(parking)
        window.setCentralWidget(modern)
        shown = perf_counter()
        view.show()
        _settle(app)
        return shown, "reparent"

    def to_legacy():
        tabs.setParent(window)
        layout.removeWidget(view)
        tabs.insertTab(1, view, "3D View")
        window.takeCentralWidget()
        modern.setParent(parking)
        window.setCentralWidget(tabs)
        tabs.setCurrentIndex(1)
        shown = perf_counter()
        view.show()
        _settle(app)
        return shown, "reparent"

    samples = []
    for _ in range(rounds):
        samples.append(measure(probe, to_modern))
        samples.append(measure(probe, to_legacy))
    _teardown(window, view)
    return samples


def scenario_reparent_same_window(view_factory, rounds):
    """Gated: the Modern slot matches the Legacy page size exactly."""
    return _reparent(view_factory, rounds, constant=True)


def scenario_reparent_resize(view_factory, rounds):
    """Reported only: the Modern slot is smaller (rail, context bar, status)."""
    return _reparent(view_factory, rounds, constant=False)


def scenario_reparent_other_window(view_factory, rounds):
    from PySide6.QtWidgets import QVBoxLayout, QWidget
    app = application()
    window, parking, tabs, modern, layout, view = _legacy_modern(view_factory)
    other = QWidget()
    other.resize(800, 600)
    other_layout = QVBoxLayout(other)
    other.show()
    wait_for(lambda: view.renderer is not None)
    probe = Probe(view)
    warm_up(probe)

    def away():
        tabs.removeTab(1)
        other_layout.addWidget(view)
        shown = perf_counter()
        view.show()
        _settle(app)
        return shown, "reparent_top_level"

    def back():
        other_layout.removeWidget(view)
        tabs.insertTab(1, view, "3D View")
        tabs.setCurrentIndex(1)
        shown = perf_counter()
        view.show()
        _settle(app)
        return shown, "reparent_top_level"

    samples = []
    for _ in range(rounds):
        samples.append(measure(probe, away))
        samples.append(measure(probe, back))
    _teardown(window, view, other)
    return samples


def _stable_host(view_factory, rounds, constant):
    """The view stays in tabs page 1; only the surrounding chrome changes.
    Constant size reserves the chrome's space while it is hidden and keeps
    the tab bar, so the view never resizes."""
    from PySide6.QtWidgets import QFrame, QGridLayout, QLabel, QMainWindow, QTabWidget, QWidget
    app = application()
    window = QMainWindow()
    window.resize(1280, 800)
    frame = QWidget()
    grid = QGridLayout(frame)
    grid.setContentsMargins(0, 0, 0, 0)
    grid.setSpacing(0)
    top, left, bottom = QFrame(), QFrame(), QFrame()
    top.setFixedHeight(44)
    left.setFixedWidth(56)
    bottom.setFixedHeight(24)
    tabs = QTabWidget()
    tabs.addTab(QLabel("2D"), "2D Map")
    view = view_factory()
    tabs.addTab(view, "3D View")
    grid.addWidget(top, 0, 0, 1, 2)
    grid.addWidget(left, 1, 0)
    grid.addWidget(tabs, 1, 1)
    grid.addWidget(bottom, 2, 0, 1, 2)
    window.setCentralWidget(frame)
    for chrome in (top, left, bottom):
        if constant:
            policy = chrome.sizePolicy()
            policy.setRetainSizeWhenHidden(True)
            chrome.setSizePolicy(policy)
        chrome.hide()
    window.show()
    tabs.setCurrentIndex(1)
    wait_for(lambda: view.renderer is not None)
    probe = Probe(view)
    warm_up(probe)

    def chrome(modern):
        def move():
            frame.setUpdatesEnabled(False)
            for widget in (top, left, bottom):
                widget.setVisible(modern)
            if not constant:
                tabs.tabBar().setVisible(not modern)
            shown = perf_counter()
            frame.setUpdatesEnabled(True)
            _settle(app)
            return shown, "stable_host"
        return move

    samples = []
    for _ in range(rounds):
        samples.append(measure(probe, chrome(True)))
        samples.append(measure(probe, chrome(False)))
    _teardown(window, view)
    return samples


def scenario_stable_host(view_factory, rounds):
    """Gated: chrome swaps around a view whose size never changes."""
    return _stable_host(view_factory, rounds, constant=True)


def scenario_stable_host_resize(view_factory, rounds):
    """Reported only: Modern chrome and the hidden tab bar resize the view."""
    return _stable_host(view_factory, rounds, constant=False)


def force_new_native_window(widget):
    """Replace a native child's HWND. Returns the method that changed winId(),
    or None. verification criteria reuses this to exercise HWND replacement."""
    from PySide6.QtWidgets import QVBoxLayout, QWidget
    app = application()
    before = int(widget.winId())
    handle = widget.windowHandle()
    if handle is not None:
        widget.hide()
        handle.destroy()
        handle.create()
        widget.show()
        _settle(app)
        if int(widget.winId()) != before:
            return "qwindow_destroy_create"
    parent, layout = widget.parentWidget(), widget.parentWidget().layout() if widget.parentWidget() else None
    holder = QWidget()
    QVBoxLayout(holder).addWidget(widget)
    holder.show()
    _settle(app)
    if layout is not None:
        layout.addWidget(widget)
    elif parent is not None:
        widget.setParent(parent)
    widget.show()
    holder.deleteLater()
    _settle(app)
    return "reparent_top_level" if int(widget.winId()) != before else None


def scenario_forced_replacement(view_factory, rounds):
    from PySide6.QtWidgets import QMainWindow, QVBoxLayout, QWidget
    window = QMainWindow()
    window.resize(1024, 768)
    body = QWidget()
    QVBoxLayout(body)
    view = view_factory()
    body.layout().addWidget(view)
    window.setCentralWidget(body)
    window.show()
    wait_for(lambda: view.renderer is not None)
    probe = Probe(view)
    warm_up(probe)

    def replace():
        shown = perf_counter()  # helper can process events while replacing the window
        method = force_new_native_window(view)
        return shown, method

    samples = [measure(probe, replace) for _ in range(rounds)]
    _teardown(window, view)
    return samples


def scenario_device_reset(view_factory, rounds):
    from PySide6.QtWidgets import QMainWindow
    window = QMainWindow()
    window.resize(1024, 768)
    view = view_factory()
    window.setCentralWidget(view)
    window.show()
    wait_for(lambda: view.renderer is not None)
    probe = Probe(view)
    warm_up(probe)

    def reset():
        shown = perf_counter()
        width, height = view._pixel_size()
        buffer_width, _ = view.renderer.back_buffer_size
        view.renderer.resize(buffer_width + 2, height)  # grow the allocation to force ResetEx
        view.renderer.resize(width, height)
        return shown, "resize_reset"

    samples = [measure(probe, reset, recreate_on_change=False) for _ in range(rounds)]
    _teardown(window, view)
    return samples


SCENARIO_FUNCTIONS = {
    "reparent_same_window": scenario_reparent_same_window,
    "stable_host": scenario_stable_host,
    "reparent_resize": scenario_reparent_resize,
    "stable_host_resize": scenario_stable_host_resize,
    "reparent_other_window": scenario_reparent_other_window,
    "forced_replacement": scenario_forced_replacement,
    "device_reset": scenario_device_reset,
}


def percentile(values, fraction):
    """Nearest-rank percentile (verification criteria and 17)."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)] if ordered else None


def summarize(samples):
    present = [s["request_to_present_ms"] for s in samples if s["request_to_present_ms"] is not None]
    shown = [s["shown_to_present_ms"] for s in samples if s["shown_to_present_ms"] is not None]
    frames = [interruption_frames(ms) for ms in shown]
    events = sorted({event for s in samples for event in s["events"]})
    return {
        "samples": len(samples),
        "hwnd_changed": sum(1 for s in samples if s["hwnd_changed"]),
        "resized": sum(1 for s in samples if s.get("resized")),
        "hidden_during": sum(1 for s in samples if s.get("hidden_during")),
        "skipped_before_present": sum(s.get("skipped_before_present", 0) for s in samples),
        "failures": sum(1 for s in samples if s["failed"] or not s["presented"]),
        "median_request_to_present_ms": round(statistics.median(present), 2) if present else None,
        "p95_request_to_present_ms": percentile(present, 0.95),
        "max_request_to_present_ms": max(present) if present else None,
        "max_shown_to_present_frames": max(frames) if frames else None,
        "within_one_frame_share": (sum(1 for f in frames if f <= 1) / len(frames)) if frames else None,
        "events": events,
    }


def _scenario_errors(results, scene, name):
    scenario = results["scenes"].get(scene, {}).get("scenarios", {}).get(name)
    if scene not in results["scenes"]:
        return [f"{scene} scene not measured" + (" (run with --map)" if scene == "terrain" else "")]
    if scenario is None or not scenario["samples"]:
        return [f"{scene}: not measured"]
    samples, summary = scenario["samples"], scenario["summary"]
    errors = []
    expected = results["rounds"] * SAMPLES_PER_ROUND[name]
    if len(samples) != expected:
        errors.append(f"expected {expected} samples, got {len(samples)}")
    if any(s.get("resized") for s in samples):
        errors.append("a swap resized the view; the gate judges constant-size swaps")
    if any(s["failed"] or not s["presented"] for s in samples):
        errors.append("a sample failed or never presented")
    if any(s["hwnd_changed"] and not s.get("recreated") for s in samples):
        errors.append("the HWND changed and the renderer was not recreated on it")
    if any(not (s.get("renderer_kept") or s.get("recreated")) for s in samples):
        errors.append("the device was neither kept nor recreated")
    errors.extend(continuity_errors(samples))
    p95 = summary["p95_request_to_present_ms"]
    if p95 is None or p95 >= TARGET_MS:
        errors.append(f"p95 request-to-present {p95} ms must be below {TARGET_MS} ms")
    return [f"{scene}: {error}" for error in errors]


def decide(results):
    """Qualify R and S on constant-size swaps in the clear and terrain scenes;
    prefer reparenting. None stops M1."""
    reasons = []
    qualified = []
    for strategy, name in GATED.items():
        errors = [error for scene in SCENES for error in _scenario_errors(results, scene, name)]
        reasons.extend(f"{strategy}: {error}" for error in errors)
        if not errors:
            qualified.append(strategy)
    strategy = qualified[0] if qualified else None
    return {"strategy": strategy,
            "reasons": reasons + ([f"{strategy}: all criteria met"] if strategy else ["STOP M1: neither strategy qualifies"])}


def run(rounds=10, scenarios=SCENARIOS, map_path=None):
    from PySide6.QtCore import qVersion
    from ..d3d.renderer import load_dll
    load_dll()
    app = application()
    if app.platformName().lower() != "windows":
        raise RuntimeError(f"Qt's windows platform is required (current: {app.platformName()})")
    keep_display_awake()
    results = {"qt": qVersion(), "rounds": rounds, "scenes": {}}
    for scene, factory in _scene_factories(map_path):
        measured = {}
        for name in scenarios:
            samples = SCENARIO_FUNCTIONS[name](factory, rounds)
            measured[name] = {"samples": samples, "summary": summarize(samples)}
        results["scenes"][scene] = {"scenarios": measured}
    results["decision"] = decide(results)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--map", help="a local .ted map: measure HWND replacement with a scene rebuild")
    parser.add_argument("--out", help="also write the JSON here")
    args = parser.parse_args(argv)
    results = run(args.rounds, map_path=args.map)
    text = json.dumps(results, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(text)
    return 0 if results["decision"]["strategy"] is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
