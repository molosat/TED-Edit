"""Legacy Classic M1: the eleven-pane status bar and the readout route
(the recorded test results, LC-D6)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel

from tededit.raster import grid_to_world
from tededit.ui.classic import status as classic_status
from tededit.ui.classic.status import MESSAGE_HOLD_MS, PANES
from tededit.ui.main_window import MainWindow
from editing_helpers import object_map
from test_ui_interface_switch import switch
from test_ui_shells import app, fake_3d, make_window, make_map, map_window  # noqa: F401

NAMES = [name for name, _chars in PANES]


def pane(window, name):
    return window.statusBar().findChild(QLabel, name)


def shown_labels(window):
    """The status bar's visible labels, left to right."""
    bar = window.statusBar()
    labels = [label for label in bar.findChildren(QLabel) if label.isVisible()]
    return sorted(labels, key=lambda label: label.mapTo(bar, label.rect().topLeft()).x())


def move(widget, x, y):
    point = QPointF(x, y)
    QApplication.sendEvent(widget, QMouseEvent(QEvent.Type.MouseMove, point, widget.mapToGlobal(point),
                                               Qt.MouseButton.NoButton, Qt.MouseButton.NoButton,
                                               Qt.KeyboardModifier.NoModifier))


def test_eleven_panes_in_order(make_window, app):
    window = make_window()
    app.processEvents()
    shown = shown_labels(window)
    assert [label.objectName() for label in shown][:11] == NAMES
    window.autosave_warning.setText("Autosave is deferred")
    window.autosave_warning.show()
    app.processEvents()
    after = [label.objectName() for label in shown_labels(window)]
    assert after.index("autosaveWarning") > after.index("classicScrollPane")
    for name in ("objectStatus", "budgetStatus", "renderStatus", "modifierStatus"):
        assert name not in after, name


def test_stats_pane_folds_counts_and_objects_once(make_window, app):
    window = make_window()
    window.show_document(object_map())
    window.update_budget()
    app.processEvents()
    window.statusBar().clearMessage()          # a status message holds the pane (tested below)
    budget = window.budget()
    stats = pane(window, "classicStatsPane")
    assert "objects" not in stats.text()
    assert stats.toolTip() == budget.tooltip
    assert pane(window, "classicObjectsPane").text() == "6 Objects"
    texts = [label.text() for label in shown_labels(window)]
    assert sum("Objects" in text or " objects" in text for text in texts) == 1
    window._show_render_stats("120 draws · 8.5 ms")
    assert stats.text() == "Verts —, DrawCalls: 120 (— after combining)"


def test_message_holds_then_stats_return(make_window, app):
    window = make_window()
    status = window.shell.status
    window._show_render_stats("12 draws · 1.0 ms")
    stats = pane(window, "classicStatsPane")
    window.statusBar().showMessage("Saved the map")
    assert stats.text() == "Saved the map" and stats.toolTip() == "Saved the map"
    assert status._message_timer.isActive() and status._message_timer.interval() == MESSAGE_HOLD_MS
    window.statusBar().showMessage("A newer message")
    assert stats.text() == "A newer message"
    status._message_timer.timeout.emit()
    assert stats.text() == "Verts —, DrawCalls: 12 (— after combining)"
    window.statusBar().showMessage("Cleared early")
    window.statusBar().clearMessage()
    assert stats.text() == "Verts —, DrawCalls: 12 (— after combining)" and not status._message_timer.isActive()


TEST_HOLD_MS = 30           # a real, short hold for the expiry test
EXPIRY_WAIT_MS = 300


def test_repeated_message_shows_again_after_a_real_expiry(make_window, app):
    window = make_window()
    status = window.shell.status
    status._message_timer.setInterval(TEST_HOLD_MS)
    window._show_render_stats("12 draws · 1.0 ms")
    stats = pane(window, "classicStatsPane")
    for _ in range(2):
        window.statusBar().showMessage("Same message")           # no timeout: Qt keeps the text
        assert stats.text() == "Same message"
        QTest.qWait(EXPIRY_WAIT_MS)
        assert not status._message_timer.isActive()
        assert stats.text() == "Verts —, DrawCalls: 12 (— after combining)"
        assert window.statusBar().currentMessage() == ""        # the bar's message ended with the hold


def test_hit_pane_clears_on_leave_and_when_the_view_goes(map_window, app):
    window = map_window
    window.view_host.show_workspace("3d")
    app.processEvents()
    hit = pane(window, "classicHitPane")
    move(window.terrain_view, 120, 80)                           # a readout follows a pointer over the view
    window.update_readout(5.0, 6.0)
    assert hit.text().startswith("3D Hit X: ")
    QApplication.sendEvent(window.terrain_view, QEvent(QEvent.Type.Leave))
    assert hit.text() == "" and pane(window, "classicMousePane").text() == ""
    window.update_readout(5.0, 6.0)
    assert hit.text() == ""                                      # no pointer over a view: no pick
    move(window.terrain_view, 120, 80)
    window.update_readout(5.0, 6.0)
    assert hit.text().startswith("3D Hit X: ")
    window.view_host.show_workspace("2d")                        # the 3D view is hidden
    app.processEvents()
    assert hit.text() == ""


def test_parked_round_trip_shows_no_stale_hit(map_window, app):
    window = map_window
    window.view_host.show_workspace("3d")
    app.processEvents()
    hit, mouse = pane(window, "classicHitPane"), pane(window, "classicMousePane")
    move(window.terrain_view, 120, 80)
    window.update_readout(5.0, 6.0)
    assert hit.text().startswith("3D Hit X: ") and mouse.text()
    assert switch(window, app, "modern") == (True, "")
    window.update_readout(2.4, 9.7)                              # the pick changes while Legacy is parked
    assert switch(window, app, "legacy", workspace="3d") == (True, "")
    assert hit.text() == "" and mouse.text() == ""
    window.update_readout(2.4, 9.7)                              # still no pointer seen over a view
    assert hit.text() == ""
    move(window.terrain_view, 60, 40)
    window.update_readout(2.4, 9.7)
    assert hit.text().startswith("3D Hit X: ")


def test_context_pane_re_elides_when_resized(map_window, app):
    window = map_window
    context = pane(window, "classicContextPane")
    window.update_readout(5.0, 6.0)
    full = context.toolTip()
    assert full
    context.resize(40, context.height())
    assert context.text() != full and context.text().endswith("…")
    context.resize(context.fontMetrics().horizontalAdvance(full) + 40, context.height())
    assert context.text() == full


def test_mouse_and_hit_panes_follow_the_cursor(map_window, app):
    window = map_window
    window.view_host.show_workspace("2d")
    app.processEvents()
    viewport = window.view.viewport()
    move(viewport, 37, 52)
    assert pane(window, "classicMousePane").text() == "Mouse X: 37 Y: 52"
    QApplication.sendEvent(viewport, QEvent(QEvent.Type.Leave))
    assert pane(window, "classicMousePane").text() == ""
    window.view_host.show_workspace("3d")
    app.processEvents()
    move(window.terrain_view, 120, 80)
    assert pane(window, "classicMousePane").text() == "Mouse X: 120 Y: 80"
    window.update_readout(5.0, 6.0)
    x, y = grid_to_world(5.0, 6.0)
    hit = pane(window, "classicHitPane").text()
    assert hit.startswith(f"3D Hit X: {x:.2f} Y: {y:.2f} Z: ")
    window.update_readout(-40.0, -40.0)
    assert pane(window, "classicHitPane").text() == ""


def test_readout_wording_unchanged_in_context_pane(map_window: MainWindow, app: QApplication) -> None:
    window = map_window
    points = ((5.0, 6.0), (2.4, 9.7), (-3.0, 4.0))
    legacy = []
    for gx, gy in points:
        window.update_readout(gx, gy)
        legacy.append(pane(window, "classicContextPane").toolTip())
    assert window.statusBar().currentMessage() not in legacy       # no longer a status message
    assert switch(window, app, "modern") == (True, "")
    for (gx, gy), text in zip(points, legacy):
        window.update_readout(gx, gy)
        assert window.shell.status.segment("cursor_details") == text


def test_lock_key_panes(make_window, app, monkeypatch):
    window = make_window()
    held = set()
    monkeypatch.setattr(classic_status, "lock_key_on", lambda key: key in held)
    poll = window.shell.status._lock_timer.timeout.emit          # the panes poll the key state
    assert window.shell.status._lock_timer.isActive()
    held.add(0x14)
    poll()
    assert [pane(window, name).text() for name in ("classicCapsPane", "classicNumPane", "classicScrollPane")] == \
        ["CAP", "", ""]
    held.update((0x90, 0x91))
    poll()
    assert [pane(window, name).text() for name in ("classicCapsPane", "classicNumPane", "classicScrollPane")] == \
        ["CAP", "NUM", "SCRL"]
    window.controllers.session_controller.set("modifiers", "SHIFT CTRL")
    assert (pane(window, "classicShiftPane").text(), pane(window, "classicCtrlPane").text()) == ("SHIFT", "CNTRL")
    window.controllers.session_controller.set("modifiers", "")
    assert (pane(window, "classicShiftPane").text(), pane(window, "classicCtrlPane").text()) == ("", "")


def test_modern_status_strip_unchanged(make_window, app):
    window = make_window()
    assert switch(window, app, "modern") == (True, "")
    bar = window.statusBar()
    assert bar.isHidden()
    for name in NAMES:
        assert pane(window, name).isHidden(), name
    for label in (window.object_status, window.budget_status, window.render_status, window.modifier_status):
        assert not label.isHidden(), label.objectName()
    bar.showMessage("Strip message")
    assert window.shell.status.segment("message") == "Strip message"
    assert switch(window, app, "legacy") == (True, "")
    assert all(not pane(window, name).isHidden() for name in NAMES)
    assert window.object_status.isHidden()
