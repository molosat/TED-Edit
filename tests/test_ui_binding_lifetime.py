"""Binding ownership survives actual Qt deletion and dock reconstruction."""

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QCheckBox, QMainWindow, QPushButton, QSpinBox
from shiboken6 import isValid

from tededit.cinematic import CinematicDocument, codec
from tededit.controllers.schema import Setting
from tededit.replay import ReplayDocument
from tededit.ui.cinematics import CinematicsDock
from tededit.ui.docks import LayersDock, ToolsDock
from tededit.ui.events_dock import EventsDock
from test_ui_bindings import app, bound  # noqa: F401


def delete(widget):
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert not isValid(widget)


@pytest.mark.parametrize("dock_type, key, attribute, value", [
    (EventsDock, "events.total_frames", "total_frames", 700),
    (CinematicsDock, "cinematics.look_through", "look_through", True),
    (LayersDock, "view.elevation", "elevation", True),
    (ToolsDock, "session.recompute_lighting", "recompute_lighting", False),
])
def test_dock_release_delete_and_rebuild_preserves_sibling(app, monkeypatch, dock_type,
                                                          key, attribute, value):
    parent = QMainWindow()
    dock = dock_type(parent)
    hub, binder = parent.controllers, parent.binder
    if dock_type is EventsDock:
        dock.set_document(ReplayDocument.new("synthetic.ted"))
    elif dock_type is CinematicsDock:
        dock.set_document(CinematicDocument(codec().new_tec()))
    sibling = QSpinBox(parent) if type(value) is int else QCheckBox(parent)
    binder.bind(sibling, key)
    sibling_command = QPushButton(parent)
    binder.bind_command(sibling_command, "replay.new")
    calls = []
    monkeypatch.setattr(hub.registry, "run", lambda command: calls.append(command))
    old_widget = getattr(dock, attribute)
    try:
        dock.release()
        dock.binder.release()  # scopes can also be released again independently
        assert old_widget not in binder.widgets[key]
        assert all(trigger is sibling_command for triggers in binder.triggers.values()
                   for trigger in triggers)
        assert all(dock not in editors for editors in binder.editors.values())
        delete(dock)
        dock = dock_type(parent)
        controller, setting = hub.registry.setting(key)
        assert controller.set(setting.name, value)
        replacement = getattr(dock, attribute)
        read = (lambda widget: widget.value()) if type(value) is int else (lambda widget: widget.isChecked())
        assert controller.get(setting.name) == read(replacement) == read(sibling) == value
        controller.refresh()  # includes command availability and every surviving binding
        sibling_command.click()
        assert calls == ["replay.new"]
        # Removing a sibling never disconnects the replacement's widget signal.
        if type(value) is int:
            replacement.setValue(800)
            assert controller.get(setting.name) == sibling.value() == 800
        else:
            replacement.setChecked(not value)
            assert controller.get(setting.name) == sibling.isChecked() == (not value)
    finally:
        dock.release()
        binder.release()
        delete(parent)


def test_destroyed_widget_drops_binding_filter_and_editor_only(app):
    widget, sibling = QSpinBox(), QSpinBox()
    controller, binder = bound(Setting("value", int, 10, "Value", "Test", 0,
                                      value_state=lambda c: c.state), widget)
    binder.bind(widget, "sample.value")
    binder.register_editor("sample.value", widget, prepare=lambda: None)
    binder.bind(sibling, "sample.value")
    try:
        delete(widget)
        assert binder.widgets == {"sample.value": [sibling]}
        assert not binder.editors and not binder._editor_preparers
        assert len(binder._spin_filters) == 1
        assert controller.set("value", 20)
        assert sibling.value() == 20
    finally:
        binder.release()
        delete(sibling)


def test_destroyed_command_drops_only_its_registration(app, monkeypatch):
    parent = QMainWindow()
    dock = EventsDock(parent)
    binder = parent.binder
    button = QPushButton(parent)
    binder.bind_command(button, "replay.new")
    try:
        delete(button)
        parent.controllers.events.refresh()
        assert button not in binder.triggers["replay.new"]
        calls = []
        monkeypatch.setattr(parent.controllers.registry, "run", lambda command: calls.append(command))
        binder.triggers["replay.new"][0].click()
        assert calls == ["replay.new"]
    finally:
        dock.release()
        binder.release()
        delete(parent)
