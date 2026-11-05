"""Tooltips on every control, status tips on every menu action, and the
render and modifier status readouts (A15, A21, D11, D16; Phase 5 M3 Task
11b, Decision 12)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (QAbstractButton, QAbstractSpinBox, QCheckBox, QComboBox, QLineEdit,
                               QSlider, QWidget)

from editing_helpers import app, fake_3d, make_window, object_map, settings_map  # noqa: F401
from test_ui_interface_switch import switch
from test_viewport_cinematics import make

CONTROL_TYPES = (QAbstractButton, QAbstractSpinBox, QComboBox, QLineEdit, QSlider, QCheckBox)


QT_HELPERS = ("qt_", "ScrollLeftButton", "ScrollRightButton")   # Qt's own sub-controls (tab scrollers)


def has_tooltip(widget, root):
    """Qt shows the nearest ancestor's tooltip over a child without one, so a
    composite control's tooltip covers its parts."""
    while widget is not None and widget is not root:
        if widget.toolTip():
            return True
        widget = widget.parentWidget()
    return False


def missing_tooltips(root, where):
    """(where, class, objectName, text) of every control under root without a tooltip."""
    found = []
    for widget in root.findChildren(QWidget):
        if not isinstance(widget, CONTROL_TYPES) or widget.objectName().startswith(QT_HELPERS):
            continue
        if not has_tooltip(widget, root):
            text = getattr(widget, "text", lambda: "")() or getattr(widget, "placeholderText", lambda: "")()
            found.append((where, type(widget).__name__, widget.objectName(), text))
    return found


def test_every_dock_and_page_control_has_a_tooltip(make_window, app, settings_map):
    window = make_window()
    doc, _raw = settings_map
    window.show_document(doc)
    window.controllers.cinematics.new()
    window.controllers.events.new()
    app.processEvents()
    missing = []
    for name in ("tools", "settings", "features", "cinematics", "events"):
        dock = getattr(window, f"{name}_dock")
        dock.show()
        app.processEvents()
        missing += missing_tooltips(dock, f"legacy {name} dock")
    assert switch(window, app, "modern") == (True, "")
    shell = window.shell
    bar, panel = shell.context_bar, shell.right_panel
    registry = window.controllers.registry
    pages = sorted({controller.id for _key, (controller, _setting) in registry.settings()})
    for controller_id in pages:
        bar.show_controller(controller_id)
        panel.show_controller(controller_id, force=True)
        app.processEvents()
        missing += missing_tooltips(bar.pages[controller_id][0], f"modern bar {controller_id}")
        missing += missing_tooltips(panel.pages[controller_id][0], f"modern details {controller_id}")
    assert not missing, "\n".join(map(str, missing))


def menu_actions(menu):
    for action in menu.actions():
        if action.isSeparator():
            continue
        if action.menu() is not None:
            yield from menu_actions(action.menu())
        else:
            yield action


def test_menu_actions_have_status_tips(make_window, app):
    window = make_window()
    window.show_document(object_map())
    window._remember(window.document.path)   # a Recent files entry
    actions = list(menu_actions(window.menuBar()))
    assert len(actions) > 40
    missing = [action.text() for action in actions if not action.statusTip()]
    assert not missing, missing
    assert window.command_actions["file.save"].statusTip()
    assert window.command_actions["map.compute_shadows"].statusTip() == "Compute Terrain Shadows"


def test_render_stats_segment(make_window, app):
    window = make_window()
    window.show_document(object_map())
    window.view_host.show_workspace("3d")                         # the Legacy 3D tab creates the substitute view
    app.processEvents()
    view = window.terrain_view
    view.frame_stats = lambda: (120, 8.5)
    assert window.render_stats_timer.isActive()
    window._poll_render_stats()
    assert window.render_status.text() == "120 draws · 8.5 ms"
    window.view_host.show_workspace("2d")
    app.processEvents()
    assert not window.render_stats_timer.isActive() and window.render_status.text() == ""
    assert switch(window, app, "modern") == (True, "")
    window.terrain_view.frame_stats = lambda: (120, 8.5)
    assert window.render_stats_timer.isActive()
    window._poll_render_stats()
    assert window.shell.status.segment("render") == "120 draws · 8.5 ms"
    assert window.render_stats_timer.interval() == 250


def test_modifier_segment(make_window, app):
    hub, surface, router = make(object_map())
    session = hub.session_controller
    assert session.get("modifiers") == ""

    def key(kind, code, modifiers=Qt.NoModifier):
        return router.key_press(QKeyEvent(QEvent.Type.KeyPress, code, modifiers)) if kind == "press" \
            else router.key_release(QKeyEvent(QEvent.Type.KeyRelease, code, modifiers))

    key("press", Qt.Key_Shift, Qt.ShiftModifier)
    assert session.get("modifiers") == "SHIFT"
    key("press", Qt.Key_Control, Qt.ShiftModifier | Qt.ControlModifier)
    assert session.get("modifiers") == "SHIFT CTRL"
    key("release", Qt.Key_Shift, Qt.ControlModifier)
    assert session.get("modifiers") == "CTRL"
    key("release", Qt.Key_Control)
    assert session.get("modifiers") == ""
    key("press", Qt.Key_Control, Qt.ControlModifier)
    router.focus_out()                                     # losing the viewport clears the readout
    assert session.get("modifiers") == ""
    surface.hasFocus = lambda: False                       # a field has focus: the view sees nothing
    key("press", Qt.Key_Shift, Qt.ShiftModifier)
    assert session.get("modifiers") == ""
    # The Modern status strip shows the segment.
    window = make_window()
    window.show_document(object_map())
    assert switch(window, app, "modern") == (True, "")
    window.controllers.session_controller.set("modifiers", "CTRL")
    assert window.shell.status.segment("modifiers") == "CTRL"
    window.controllers.session_controller.set("modifiers", "")
    assert window.shell.status.segment("modifiers") == ""
