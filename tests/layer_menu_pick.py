"""Real input through the Modern camera chips' Layers menu, for the native
tests (a helper module: the native files define no classes of their own).
Imported by tests/test_native_editing.py; Windows only."""
import ctypes
from time import perf_counter

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

LAYER_MENU_OPEN_MS = 400   # the Layers menu is open (QMenu.exec) well before this
LAYER_MENU_TIMEOUT_S = 5.0


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


def _window_at(x: int, y: int) -> int:
    """The native window under a physical screen point. A private prototype:
    other native helpers set user32.WindowFromPoint.argtypes to their own
    POINT structure."""
    window_from_point = ctypes.WINFUNCTYPE(ctypes.c_void_p, _POINT)(("WindowFromPoint", ctypes.windll.user32))
    return window_from_point(_POINT(x, y)) or 0


def _is_child(parent: int, child: int) -> bool:
    is_child = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)(("IsChild", ctypes.windll.user32))
    return bool(is_child(parent, child))


class LayerMenuPick:
    """A click on the Layers button opens the popup (QPushButton runs
    QMenu.exec, so the pick waits on a timer inside it); the pick hit-tests
    the open popup natively, then clicks the item. It never asserts inside
    the nested loop: a failure leaves the popup closed and the outcome
    recorded for run() to report."""

    def __init__(self, shell: object, key: str) -> None:
        self.button, self.menu = shell.camera_chips.layers_button, shell.layer_menu
        self.action = self.menu.items[key]
        self.opened = self.on_top = self.chosen = False

    def run(self) -> None:
        from tededit.ui.timers import call_later
        call_later(LAYER_MENU_OPEN_MS, self.menu, self.choose)
        QTest.mouseClick(self.button, Qt.LeftButton)   # the popup may open from a queued call
        deadline = perf_counter() + LAYER_MENU_TIMEOUT_S
        while not self.chosen and perf_counter() < deadline:
            QApplication.processEvents()
        assert self.opened, "the Layers button did not open its menu"
        assert self.on_top, "the Layers menu item is not the window under the cursor"
        assert not self.menu.isVisible()

    def choose(self) -> None:
        menu = self.menu
        self.opened = menu.isVisible()
        if self.opened:
            centre = menu.actionGeometry(self.action).center()
            point, ratio = menu.mapToGlobal(centre), menu.devicePixelRatioF()
            hit = _window_at(round(point.x()*ratio), round(point.y()*ratio))
            popup = int(menu.winId())
            self.on_top = hit == popup or _is_child(popup, hit)
            QTest.mouseClick(menu, Qt.LeftButton, pos=centre)
        if menu.isVisible():
            menu.close()
        self.chosen = True
