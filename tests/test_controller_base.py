"""Controller base, hub, prompts and the binder."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QLineEdit,
                               QMessageBox, QPushButton)

from tededit import controllers as hub_module
from tededit.controllers import Controllers
from tededit.controllers.base import Prompts, ToolController
from tededit.controllers.schema import Applicability, Command, Setting, StateSource
from tededit.session import Session
from tededit.ui.bindings import Binder, dock_context
from tededit.ui.prompts import QtPrompts


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


class Brushy(ToolController):
    id = "brushy"
    attribute = "brushy"
    legacy_tools = ("Raise",)
    SETTINGS = (
        Setting("radius", float, 100.0, "Radius", "Brush", 1, range=(1.0, 1000.0), decimals=2),
        Setting("shape", str, "circle", "Shape", "Brush", 0, choices=(("circle", "Circle"), ("square", "Square"))),
        Setting("snap", bool, False, "Snap", "Brush", 2,
                applicability=lambda c: Applicability.when(c.open, "Open a map", tooltip="why: closed" if not c.open else "")),
        Setting("name", str, "", "Name", "Record", 3),
        Setting("height", float, None, "Height", "Record", 4, state_source=StateSource.RECORDS),
    )
    COMMANDS = (Command("brushy.apply", "Apply", "apply",
                        availability=lambda c: Applicability.when(c.open, "Open a map", tooltip="")),)

    def __init__(self, hub):
        super().__init__(hub)
        self.open = True
        self.applied = 0
        self.stored = 7.0

    def apply(self):
        self.applied += 1
        return self.applied

    def record_value(self, name):
        return self.stored

    def commit_record(self, name, value):
        self.stored = value
        self.changed.emit(name)
        return True


@pytest.fixture
def hub(app, monkeypatch):
    monkeypatch.setattr(hub_module, "CONTROLLER_CLASSES", [Brushy])
    return Controllers(Session(), host=None, prompts=Prompts())


def test_settings_change_validate_load_and_preview(hub):
    brush = hub.brushy
    changes = []
    brush.changed.connect(changes.append)
    assert brush.set("radius", 45.678) and brush.get("radius") == 45.68
    assert not brush.set("radius", 0.0) and brush.get("radius") == 45.68
    statuses = []
    brush.status.connect(lambda level, text: statuses.append(level))
    assert not brush.set("radius", -1)
    assert statuses == ["warning"]
    assert brush.set("radius", 45.68) and changes == ["radius"]
    assert brush.set("radius", 45.68, force=True) and changes == ["radius", "radius"]
    brush.load({"shape": "square", "radius": 45.68})
    assert changes[-1] == "shape" and changes.count("radius") == 2
    brush.preview("radius", 80.0)
    brush.cancel_preview("radius")
    assert brush.get("radius") == 45.68
    brush.preview("radius", 80.0)
    brush.commit_preview("radius")
    brush.close_transients()
    assert brush.get("radius") == 80.0
    assert brush.get("height") == 7.0 and brush.set("height", 9.5) and brush.stored == 9.5


def test_hub_builds_registry_and_finds_controllers(hub):
    assert hub.registry.setting("brushy.radius")[0] is hub.brushy
    assert hub.for_tool("Raise") is hub.brushy and hub.for_tool("Select") is None
    assert hub.registry.run("brushy.apply") == 1
    reports = []
    hub.brushy.status.connect(lambda level, text: reports.append(text))
    assert hub.brushy.guarded("Brush refused", lambda: 1 / 0) is None
    assert reports and reports[0].startswith("Brush refused: ")


def test_explicit_none_configuration_does_not_follow_the_session(hub):
    document = object()
    hub.session.documents["map"] = document
    assert hub.brushy.map_document is document  # never configured
    hub.brushy.configure(None)
    assert hub.brushy.map_document is None and hub.session.map_document is document
    hub.brushy.configure(document)
    assert hub.brushy.map_document is document


def test_binder_two_way_choices_applicability_and_release(hub, app):
    brush = hub.brushy
    binder = Binder(hub.registry)
    spin, combo, check, line = QDoubleSpinBox(), QComboBox(), QCheckBox(), QLineEdit()
    spin.setRange(0, 5000)
    for widget, key in ((spin, "brushy.radius"), (combo, "brushy.shape"),
                        (check, "brushy.snap"), (line, "brushy.name")):
        binder.bind(widget, key)
    assert spin.value() == 100.0 and spin.minimum() == 1.0
    assert [combo.itemData(i) for i in range(combo.count())] == ["circle", "square"]
    spin.setValue(250.0)
    combo.setCurrentIndex(1)
    check.setChecked(True)
    line.setText("Ridge")
    assert (brush.get("radius"), brush.get("shape"), brush.get("snap"), brush.get("name")) == \
        (250.0, "square", True, "Ridge")
    brush.set("radius", 12.0)
    assert spin.value() == 12.0
    brush.open = False
    brush.refresh()
    assert not check.isEnabled() and check.toolTip() == "why: closed" and spin.isEnabled()
    button = binder.bind_command(QPushButton("Apply"), "brushy.apply")
    assert not button.isEnabled()
    brush.open = True
    brush.refresh()
    assert button.isEnabled() and check.isEnabled()
    button.click()
    assert brush.applied == 1
    binder.register_editor("brushy.height", line)
    assert binder.editors["brushy.height"] == [line]
    binder.release()
    brush.set("radius", 99.0)
    assert spin.value() == 12.0
    spin.setValue(300.0)
    assert brush.get("radius") == 99.0
    button.click()
    assert brush.applied == 1


def test_dock_context_shares_one_hub_per_parent(app):
    from PySide6.QtWidgets import QMainWindow
    parent = QMainWindow()
    first = dock_context(parent)
    second = dock_context(parent)
    assert first[0] is second[0] and first[1] is second[1]
    parent.deleteLater()


def test_qt_prompts_map_buttons(app, monkeypatch):
    calls = []

    def question(*args):
        calls.append(args)
        return QMessageBox.StandardButton.Discard
    monkeypatch.setattr(QMessageBox, "question", question)
    prompts = QtPrompts(None)
    assert prompts.ask("Unsaved", "Save?") == "Discard"
    assert calls[0][1:3] == ("Unsaved", "Save?")
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    assert prompts.confirm("Reset", "Sure?")
    headless = Prompts()
    headless.answers.append("Save")
    assert headless.ask("t", "x") == "Save" and headless.ask("t", "x") == "Cancel"
    assert not headless.confirm("t", "x")
    headless.paths.append("chosen.tec")
    assert headless.choose_save("Save", "", "*.tec") == "chosen.tec" and headless.choose_open("Open", "", "*") == ""
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: ("picked.rec", ""))
    assert prompts.choose_save("Save replay", "", "Game Recordings (*.rec)") == "picked.rec"
