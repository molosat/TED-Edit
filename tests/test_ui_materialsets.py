"""Offscreen material-set dialogs and picker refresh."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow

from tededit import kernel
from tededit.document import MapDocument
from tededit.ui.docks import ToolsDock
from tededit.ui.settings_dock import SettingsDock
from test_materialsets import material_map, settings_map, fx, incoming_tem, state


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def dock(app, material_map):
    parent = QMainWindow()
    parent.tools_dock = ToolsDock(parent)
    parent.tools_dock.configure(material_map[0], kernel.known_passability_codes())
    widget = SettingsDock(parent)
    widget.configure(material_map[0])
    yield widget
    widget.configure(None)
    parent.close()
    parent.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def test_enabled_land_read_only_space_and_empty(dock, material_map, monkeypatch):
    doc, raw = material_map
    assert all(b.isEnabled() for b in dock.material_set_buttons.values())
    monkeypatch.setattr(MapDocument, "editable", property(lambda self: False))
    dock.refresh()
    assert all(not b.isEnabled() for b in dock.material_set_buttons.values())
    before = state(doc)
    for button in dock.material_set_buttons.values():
        button.click()
    assert state(doc) == before
    dock.configure(MapDocument.from_bytes(fx.space_map()))
    assert all(not b.isEnabled() for b in dock.material_set_buttons.values())
    dock.configure(None)
    assert not dock.body.isEnabled()  # the shared editor page


def test_save_dialog_exports_preview_and_suffix(dock, material_map, monkeypatch, tmp_path):
    doc, raw = material_map
    doc.load_material_set(incoming_tem(raw))
    path = tmp_path / "export"
    calls = []
    def dialog(*args):
        calls.append(args)
        return str(path), ""
    monkeypatch.setattr(QFileDialog, "getSaveFileName", dialog)
    before = state(doc)
    dock.material_set_buttons["save"].click()
    assert path.with_suffix(".tem").read_bytes() == doc.export_material_set()
    assert state(doc) == before and not dock.notice.text()
    assert calls[0][-1] == "Material Files (*.tem)"


def test_load_dialog_refreshes_settings_and_brush_picker_on_undo_redo(dock, material_map, monkeypatch, tmp_path):
    doc, raw = material_map
    tem = incoming_tem(raw)
    path = tmp_path / "incoming.tem"
    path.write_bytes(tem)
    calls = []
    def dialog(*args):
        calls.append(args)
        return str(path), ""
    monkeypatch.setattr(QFileDialog, "getOpenFileName", dialog)
    picker = dock.parent().tools_dock.texture
    dock.material_set_buttons["load"].click()
    assert doc.preview_bytes == kernel.import_kernel_module("ted_materialsets").load_tem(raw, tem)
    assert calls[0][-1] == "Material Files (*.tem)" and not dock.notice.text()
    assert [picker.itemText(i) for i in range(picker.count())] == ["0: IMPORTED_0", "7: IMPORTED_7", "63: IMPORTED_63"]
    selector = dock.selectors["Layer materials"]
    assert selector.itemText(7) == "7: IMPORTED_7"
    assert selector.itemText(1) == "1: (unset)"
    assert doc.undo() and doc.preview_bytes == raw
    assert picker.count() == 64 and selector.itemText(7) == "7: FIXTURE"
    assert doc.redo() and picker.count() == 3 and selector.itemText(7) == "7: IMPORTED_7"


@pytest.mark.parametrize("action", ["save", "load"])
def test_cancel_preserves_redo(dock, material_map, monkeypatch, action):
    doc, raw = material_map
    doc.load_material_set(incoming_tem(raw))
    doc.undo()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: ("", ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: ("", ""))
    before = state(doc)
    dock.material_set_buttons[action].click()
    assert state(doc) == before and doc.can_redo


@pytest.mark.parametrize("failure", ["invalid", "missing"])
def test_load_errors_are_reported_and_atomic(dock, material_map, monkeypatch, tmp_path, failure):
    doc, raw = material_map
    doc.load_material_set(incoming_tem(raw))
    doc.undo()
    path = tmp_path / "invalid.tem"
    if failure == "invalid":
        path.write_bytes(b"bad")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    before = state(doc)
    dock.material_set_buttons["load"].click()
    assert state(doc) == before and doc.can_redo
    assert ("material-set-refused" if failure == "invalid" else "FileNotFoundError") in dock.notice.text()
