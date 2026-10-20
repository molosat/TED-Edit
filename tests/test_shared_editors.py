"""Sequence and environment editors shared by the Legacy docks and Modern
Tool Details (Phase 4 verification criteria, the recorded test results)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QWidget

from tededit.controllers import Controllers
from tededit.controllers.base import Prompts
from tededit.session import Session
from tededit.ui.bindings import Binder
from tededit.ui.cinematics import CinematicsDock, CinematicsEditor
from tededit.ui.controls import PAGE_PARTS, build_control
from tededit.ui.events_dock import EventsDock, EventsEditor
from tededit.ui.settings_dock import EnvironmentEditor, SettingsDock
from test_ui_editor import app  # noqa: F401

PAGES = {"cinematic_keys": CinematicsEditor, "replay_events": EventsEditor, "map_fields": EnvironmentEditor}


@pytest.fixture
def host(app):
    hub = Controllers(Session(), prompts=Prompts())
    binder = Binder(hub.registry)
    widget = QWidget()
    widget.controllers, widget.binder = hub, binder
    yield hub, binder, widget
    widget.deleteLater()
    app.processEvents()


def test_build_control_builds_every_sequence_and_environment_editor(host):
    hub, binder, widget = host
    scope = binder.scope(widget)
    built = {}
    for key, (controller, setting) in hub.registry.settings():
        if controller.id not in ("cinematics", "events", "environment"):
            continue
        control = build_control(scope, key, setting, widget)   # never "Unsupported editor"
        if setting.editor_id in PAGE_PARTS:
            assert control is None, key
        elif setting.editor_id in PAGES:
            assert isinstance(control, PAGES[setting.editor_id]), key
            built[setting.editor_id] = control
        else:
            assert control is not None, key
    assert set(built) == set(PAGES)
    for control in built.values():
        control.release()


def test_two_instances_share_controller_state(host, app):
    hub, binder, widget = host
    scope = binder.scope(widget)
    key, (_controller, setting) = next((k, v) for k, v in hub.registry.settings() if k == "cinematics.keys")
    first = build_control(scope, key, setting, widget)
    second = build_control(scope, key, setting, widget)
    first.new_cinematic()
    doc = hub.session.document("cinematic")
    assert doc is not None and second.document is doc
    before = len(doc.callbacks)
    first.add_key()
    assert first.table.rowCount() == second.table.rowCount() == 1
    second.timeline.setValue(100)
    second.add_key()
    assert first.table.rowCount() == second.table.rowCount() == 2
    second.setParent(None)
    second.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert len(doc.callbacks) == before - 1   # the dead editor left no document hook
    first.timeline.setValue(200)
    first.add_key()
    assert first.table.rowCount() == 3


@pytest.mark.parametrize("dock_type, editor_type", [(CinematicsDock, CinematicsEditor), (EventsDock, EventsEditor),
                                                    (SettingsDock, EnvironmentEditor)])
def test_legacy_dock_forwards_to_its_editor(app, dock_type, editor_type):
    dock = dock_type()
    assert isinstance(dock.editor, editor_type) and dock.widget().widget() is dock.editor
    assert dock.controller is dock.editor.controller   # missing dock attributes come from the editor
    with pytest.raises(AttributeError):
        dock.no_such_attribute
    dock.release()
    dock.deleteLater()
    app.processEvents()
