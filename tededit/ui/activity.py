"""Whether the user moved, clicked, scrolled or typed anywhere in the
application during a wait, for work that must wait for a real idle
(collector.idle_sweep).

An application-level event filter sees every event the GUI thread
delivers, and each one crosses into Python: installed for good, it doubled
a brush hover on the real map (1.0 -> 2.1 ms) and added about 11 ms to a
track edit's view refresh (2026-10-23). So the filter is installed only
while a wait is watched and removes itself at the first pointer, wheel or
key event: a completed click or a pointer that moved away and back still
counts, and a busy user pays for one event per wait.

``milliseconds_since_input`` answers "how long since the last input"
without any filter, from the system's own record."""
import sys

from PySide6.QtCore import QEvent, QObject
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication

_T = QEvent.Type
INPUT_EVENTS = frozenset((
    _T.MouseMove, _T.MouseButtonPress, _T.MouseButtonRelease, _T.MouseButtonDblClick,
    _T.Wheel, _T.KeyPress, _T.KeyRelease, _T.TabletMove, _T.TabletPress,
    _T.TabletRelease, _T.TouchBegin, _T.TouchUpdate, _T.TouchEnd))


class InputWatch(QObject):
    """Records whether any input event arrived since ``watch()``."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.seen = False
        self._installed = False

    @property
    def installed(self):
        return self._installed

    def watch(self):
        """Start (or restart) a wait: no input seen yet."""
        self.seen = False
        if not self._installed:
            QApplication.instance().installEventFilter(self)
            self._installed = True

    def stop(self):
        if self._installed:
            QApplication.instance().removeEventFilter(self)
            self._installed = False

    def eventFilter(self, watched, event):
        if event.type() in INPUT_EVENTS:
            self.seen = True
            self.stop()          # removing a filter from its own eventFilter is safe
        return False


def milliseconds_since_input() -> int | None:
    """How long ago the user last moved, clicked or typed anywhere on the
    desktop (Windows GetLastInputInfo), or None where unknown. Asking costs
    nothing per event, unlike an InputWatch kept installed. Input to other
    applications counts too, which only makes a waiting job wait longer."""
    # The offscreen test platform has no user: the desktop's real input must
    # not steer it.
    if sys.platform != "win32" or QGuiApplication.platformName() == "offscreen":
        return None
    import ctypes
    from ctypes import wintypes

    class LastInputInfo(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]

    info: LastInputInfo = LastInputInfo(ctypes.sizeof(LastInputInfo), 0)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
        return None
    # Both clocks are 32-bit millisecond tick counts that wrap together.
    tick_mask: int = 0xFFFFFFFF
    return (ctypes.windll.kernel32.GetTickCount() - info.dwTime) & tick_mask
