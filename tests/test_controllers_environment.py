"""Environment controller: current environment, environment and material sets."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from tededit import kernel
from tededit.controllers import Controllers
from tededit.controllers.base import Prompts
from tededit.session import Session
from tededit.ui.settings_dock import EnvironmentEditor, SettingsDock
from tededit.controllers.environment import EnvironmentController
from test_environments import environment_map, settings_map  # noqa: F401
from test_materialsets import material_map  # noqa: F401


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def hub_for(doc):
    hub = Controllers(Session(), prompts=Prompts())
    hub.environment.configure(doc)
    return hub


def test_released_settings_dock_does_not_receive_document_edits(app, environment_map):
    from PySide6.QtCore import QCoreApplication, QEvent

    doc, _ = environment_map
    hub = hub_for(doc)
    dock = SettingsDock(controllers=hub)
    statuses = []
    hub.environment.status.connect(lambda level, text: statuses.append((level, text)))
    dock.release()
    dock.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert hub.registry.run("environment.add"), statuses
    assert hub.environment.environment_count() == (3, "")


def test_current_environment_is_a_record_setting(app, environment_map, monkeypatch):
    doc, _ = environment_map
    hub = hub_for(doc)
    env, statuses = hub.environment, []
    env.status.connect(lambda level, text: statuses.append((level, text)))
    assert env.environment_count() == (2, "")
    assert [choice.value for choice in env.choices("environment")] == [0, 1]
    assert env.choices("environment")[1].label == "Synthetic 1"
    assert env.get("environment") == 0
    assert env.set("environment", 1) and doc.current_environment() == 1 and statuses[-1] == ("ok", "")
    assert doc.history.labels == ("Select environment",)

    def refuse(index):
        raise kernel.WriteRefusal("environment-refused", "selection rejection")
    monkeypatch.setattr(doc, "select_environment", refuse)
    assert not env.set("environment", 0) and env.get("environment") == 1
    assert statuses[-1][0] == "notice" and "selection rejection" in statuses[-1][1]


def test_environment_commands_follow_the_count(app, environment_map):
    doc, _ = environment_map
    hub = hub_for(doc)
    assert hub.registry.state("environment.remove").enabled
    hub.registry.run("environment.remove")
    assert hub.environment.environment_count() == (1, "")
    assert not hub.registry.state("environment.remove").enabled
    assert hub.registry.state("environment.add").enabled
    hub.registry.run("environment.add")
    assert hub.environment.environment_count() == (2, "")


def test_material_set_save_adds_the_suffix(app, material_map, tmp_path):
    doc, _ = material_map
    hub = hub_for(doc)
    assert hub.registry.run("materials.save", path=str(tmp_path / "export"))
    assert (tmp_path / "export.tem").read_bytes() == doc.export_material_set()
    assert not hub.registry.run("materials.load", path=str(tmp_path / "missing.tem"))


def test_configuration_resets_state_without_importing_files(app, environment_map, monkeypatch):
    from tededit.document import MapDocument

    doc, _ = environment_map
    replacement = MapDocument.from_bytes(doc.preview_bytes)
    hub = Controllers(Session(), prompts=Prompts())
    env, statuses, imports = hub.environment, [], []
    env.status.connect(lambda level, text: statuses.append((level, text)))

    def wrong_load(path):
        imports.append(path)
        raise AssertionError("configure must use ToolController.load, not file import")

    monkeypatch.setattr(env, "load", wrong_load)
    for document in (None, doc):  # initial disabled state, then first document
        env.configure(document)
        assert env.map_document is document
        assert not imports and not statuses
    defaults = dict(env.get("targets"))
    assert defaults["Environment/Lighting"] == {"env": 0}
    chosen = dict(defaults, **{"Environment/Lighting": {"env": 1}})
    assert env.set("targets", chosen)
    env.configure(doc)
    assert env.get("targets") == chosen  # same-document reconstruction preserves targets
    env.configure(replacement)
    assert env.get("targets") == defaults and env.map_document is replacement
    env.configure(None)
    assert env.get("targets") == {} and env.map_document is None
    assert not imports and not statuses


def test_settings_notice_exists_before_controller_configuration(app, environment_map, monkeypatch):
    doc, _ = environment_map
    original_configure = EnvironmentController.configure
    original_status = EnvironmentEditor._status  # the shared editor owns the page
    calls = []

    def configure(controller, document):
        original_configure(controller, document)
        controller.report("ok", "")  # force the constructor's status callback too

    def status(dock, level, text):
        assert dock.notice is not None and dock.notice.parent() is dock.body  # the shared editor page
        calls.append((level, text))
        original_status(dock, level, text)

    monkeypatch.setattr(EnvironmentController, "configure", configure)
    monkeypatch.setattr(EnvironmentEditor, "_status", status)
    dock = SettingsDock()
    try:
        assert calls == [("ok", "")] and dock.notice.text() == ""
        dock.configure(doc)
        assert calls == [("ok", ""), ("ok", "")] and dock.notice.text() == ""
        dock.configure(None)
        assert calls == [("ok", "")] * 3 and dock.notice.text() == ""
    finally:
        dock.release()
        dock.deleteLater()


def test_rebuilt_settings_page_releases_its_bindings(app, environment_map):
    doc, _ = environment_map
    dock = SettingsDock()
    dock.configure(doc)
    dock.environment_current.setCurrentIndex(1)
    assert dock.controller.get("environment") == 1 == doc.current_environment()
    dock.configure(doc)  # the previous page's widgets are deleted
    QApplication.processEvents()
    assert dock.controller.set("environment", 0)
    assert dock.environment_current.currentData() == 0
    dock.configure(None)
    dock.deleteLater()


def test_field_targets_survive_page_and_dock_reconstruction(app, environment_map):
    doc, _ = environment_map
    hub = hub_for(doc)
    first = SettingsDock(controllers=hub)
    first.configure(doc)
    first.selectors["Environment/Lighting"].setCurrentIndex(1)
    first.selectors["Layer materials"].setCurrentIndex(7)
    expected = dict(hub.environment.get("targets"))
    assert expected["Environment/Lighting"] == {"env": 1}
    assert expected["Layer materials"] == {"slot": 7}
    second = SettingsDock(controllers=hub)
    try:
        second.configure(doc)
        first.configure(doc)
        assert hub.environment.get("targets") == expected
        for dock in (first, second):
            dock.refresh()
            assert {group: selector.currentData() for group, selector in dock.selectors.items()} == expected
        second.configure(None)
        assert hub.environment.get("targets") == {} and hub.environment.map_document is None
    finally:
        for dock in (first, second):
            dock.release()
            dock.deleteLater()
