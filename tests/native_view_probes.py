"""Shared helpers for the native D3D view tests: the Qt application, a real
event-loop wait, display wake, native-window checks, the swap continuity probe
and the nearest-rank percentile. Moved from the retired Phase 1 hot-swap spike
(the design notes); runs no test itself."""

import ctypes
import math
import sys
from time import perf_counter

FRAME_MS = 1000.0 / 60.0
TIMEOUT_MS = 3000
TARGET_MS = 200.0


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


def _settle(app):
    for _ in range(3):
        app.processEvents()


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


def percentile(values, fraction):
    """Nearest-rank percentile (verification criteria and 17)."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)] if ordered else None
