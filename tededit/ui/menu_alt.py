"""Qt's menu-bar Alt navigation around the views' Alt gestures (Phase 8 X8,
Open question Q3).

QMenuBar arms its Alt navigation from an application event filter when Alt
is pressed, and turns it on when Alt is released unless a mouse press, a
focus or activation change or a shortcut came in between. A wheel is not
among them, so the Alt release that ends an Alt+wheel in a view opened the
first menu and took the focus from the view (seen natively: the next
Alt+wheel in 3D was dropped). The filter sees the release before the view
can, so a view ends the navigation when it uses Alt+wheel instead: an
activation-change event to an inert object reaches the menu bar's filter,
which disarms, and nothing else (a bare Alt press and release still opens
the menus)."""

from PySide6.QtCore import QEvent, QObject
from PySide6.QtWidgets import QApplication

_sink = None


def end_alt_navigation():
    """Disarm the menu bar's pending Alt navigation (an Alt gesture used Alt)."""
    global _sink
    app = QApplication.instance()
    if app is None:
        return
    import shiboken6
    if _sink is None or not shiboken6.isValid(_sink):
        _sink = QObject(app)
        _sink.setObjectName("menuAltSink")
    QApplication.sendEvent(_sink, QEvent(QEvent.Type.ActivationChange))
