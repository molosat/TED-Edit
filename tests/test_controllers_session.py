"""Session and View controllers: map-wide commands, view state, generated menus."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from tededit import brushes
from tededit.brushes import Brush
from tededit.controllers import Controllers
from tededit.controllers.base import Prompts
from tededit.session import Session
from test_document_save import make_map  # noqa: F401
from test_map_transform import transform_map  # noqa: F401
from test_ui_editor import app, window  # noqa: F401


class Host:
    def __init__(self, settings=None):
        self.model = None
        self.settings = settings
        self.calls = []
        self.view = SimpleNamespace(fit=lambda: self.calls.append("fit"))

    def __getattr__(self, name):
        if name.startswith("_") and name not in ("_reset_map_camera",):
            raise AttributeError(name)
        return lambda *args, **kwargs: self.calls.append(name)


@pytest.fixture
def hub(app, tmp_path):
    settings = QSettings(str(tmp_path / "hub.ini"), QSettings.Format.IniFormat)
    return Controllers(Session(), host=Host(settings), prompts=Prompts())


def test_map_commands_follow_the_document(hub, make_map):
    registry = hub.registry
    assert not registry.state("file.save").enabled and not registry.state("edit.undo").enabled
    assert registry.state("file.save").reason
    doc, _ = make_map(14, 14, lighting=True)
    hub.session.set_document("map", doc)
    assert registry.state("file.save").enabled and registry.state("map.shift").enabled
    assert not registry.state("edit.undo").enabled and hub.session_controller.undo_text() == "Undo"
    brushes.raise_height(doc, Brush(radius=55, strength=25), (60, 40))
    assert registry.state("edit.undo").enabled
    assert hub.session_controller.undo_text().startswith("Undo ")
    assert registry.run("edit.undo") and not doc.dirty
    registry.run("file.open")
    registry.run("view.fit")
    assert hub.host.calls == ["choose_map", "fit"]


def test_map_transform_runs_in_the_controller(hub, transform_map):
    doc, _ = transform_map
    hub.session.set_document("map", doc)
    messages = []
    hub.session_controller.status.connect(lambda level, text: messages.append(text))
    assert hub.registry.run("map.shift", dx=3, dy=-2)
    assert messages[-1] == "Map shifted" and doc.dirty
    assert hub.registry.run("map.shift", dx=17, dy=0) is False
    assert "shift-refused" in messages[-1]


def test_view_state_is_available_per_model_and_persisted(hub, make_map, tmp_path):
    view = hub.view
    assert view.state("height") == (False, 1.0)
    doc, _ = make_map(14, 14, lighting=True)
    view.configure_model(doc.to_model())
    assert view.state("height") == (True, 1.0) and view.state("passability")[0] is False
    view.show_layer("passability")
    view.set("passability_opacity", 60)
    assert view.state("passability") == (True, 0.6)
    again = Controllers(Session(), host=Host(hub.host.settings))
    assert again.view.get("passability_visible") is True and again.view.get("passability_opacity") == 60
    space = doc.to_model()
    from dataclasses import replace
    view.configure_model(replace(space, kind="space"))
    assert view.notice.startswith("Space map") and not view.layer_available("water")


def test_window_menus_come_from_the_registry(window, make_map):
    assert set(window.command_actions) >= {"file.save", "edit.undo", "map.shift", "view.fit", "help.about"}
    assert not window.save_action.isEnabled()
    doc, _ = make_map(14, 14, lighting=True)
    assert window.open_map(doc.path)
    assert window.save_action.isEnabled() and not window.undo_action.isEnabled()
    brushes.raise_height(window.document, Brush(radius=55, strength=25), (60, 40))
    window.flush_chrome()
    assert window.undo_action.isEnabled() and window.undo_action.text().startswith("Undo ")
    window.undo_action.trigger()
    assert not window.document.dirty
    updates = []
    window.controllers.view.changed.connect(updates.append)
    window.layers_dock.checkboxes["passability"].setChecked(True)
    assert window.controllers.view.get("passability_visible") and updates == ["passability_visible"]
    assert window.layers_dock.state("passability") == window.controllers.view.state("passability")
