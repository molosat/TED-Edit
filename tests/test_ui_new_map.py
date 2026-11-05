"""File New dialogs, replacement prompts, and untitled Save offscreen."""

import pytest

pytest.importorskip("PySide6")
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFileDialog, QMessageBox

from tededit import kernel
from tededit.document import MapDocument
from tededit.ui import main_window
from tededit.ui.new_map_dialog import NewMapDialog
from test_ui_editor import app, window


def test_dialog_defaults_dimensions_and_space_validation(app):
    land = NewMapDialog("land")
    for spin in (land.width_patches, land.height_patches):
        assert (spin.minimum(), spin.maximum(), spin.value()) == (1, 12, 5)
    assert "156 × 156 vertices" in land.result_size.text()
    assert "3100 × 3100 world units" in land.result_size.text()
    land.width_patches.setValue(8)
    land.height_patches.setValue(6)
    assert land.options() == {"patches": "8x6"}
    assert "249 × 187 vertices" in land.result_size.text()
    assert "4960 × 3720 world units" in land.result_size.text()
    space = NewMapDialog("space")
    assert space.options() == {"extent": "10000x10000"}
    ok = space.buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert ok.isEnabled()
    space.width_units.setText("bad")
    assert not ok.isEnabled() and "extent-invalid" in space.refusal.text()
    space.accept()
    assert space.result() != QDialog.DialogCode.Accepted
    space.width_units.setText("0.1")
    assert not ok.isEnabled() and "binary32" in space.refusal.text()
    space.width_units.setText("12000")
    assert ok.isEnabled() and not space.refusal.text()
    space.accept()
    assert space.result() == QDialog.DialogCode.Accepted


@pytest.mark.parametrize("kind,shortcut", [("land", "Ctrl+L"), ("space", "")])
def test_menu_creates_untitled_document(window, monkeypatch, kind, shortcut):
    file_menu = window.menuBar().actions()[0].menu()
    assert file_menu.actions()[:2] == [window.new_land_action, window.new_space_action]
    assert "Open" in file_menu.actions()[2].text()
    action = getattr(window, "new_" + kind + "_action")
    assert action.shortcut().toString() == shortcut
    monkeypatch.setattr(NewMapDialog, "exec", lambda dialog: QDialog.DialogCode.Accepted)
    action.trigger()
    doc = window.document
    assert doc.kind == kind and doc.path is None and not doc.dirty
    assert doc.original_bytes == kernel.new_map_bytes(kind)
    assert window.model.kind == kind and window.model.objects == doc.objects
    assert window.windowTitle() == "Untitled - TED-Edit"           # Legacy's plain hyphen (LC-D9)
    assert window.save_action.isEnabled() and window.save_as_action.isEnabled()
    assert not window.undo_action.isEnabled()
    assert "unlit" in window.statusBar().currentMessage()
    if kind == "land":
        assert window.view._raster.pixmap().size().toTuple() == (156, 156)
        assert "Recompute lighting on save" in window.statusBar().currentMessage()
        assert not window.lighting_action.isChecked()
    assert window.settings.value("recentFiles", []) == []


def test_land_custom_size_and_dialog_cancel(window, monkeypatch):
    original = MapDocument.new("space")
    window.show_document(original)
    monkeypatch.setattr(NewMapDialog, "exec", lambda dialog: QDialog.DialogCode.Rejected)
    assert not window.new_land() and window.document is original
    def accept(dialog):
        dialog.width_patches.setValue(8)
        dialog.height_patches.setValue(6)
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(NewMapDialog, "exec", accept)
    assert window.new_land()
    assert window.document.original_bytes == kernel.new_map_bytes("land", patches="8x6")
    assert window.model.heights.shape == (187, 249)


@pytest.mark.parametrize("kind,options", [("land", {"patches": "13x5"}),
                                           ("space", {"extent": "badx10000"})])
def test_refusal_keeps_current_document(window, monkeypatch, kind, options):
    doc = MapDocument.new("land")
    window.show_document(doc)
    doc.heights[10, 10] += 1
    model = window.model
    monkeypatch.setattr(NewMapDialog, "exec", lambda dialog: QDialog.DialogCode.Accepted)
    monkeypatch.setattr(NewMapDialog, "options", lambda dialog: options)
    assert not window.new_map(kind)
    assert window.document is doc and window.model is model
    assert doc.dirty and doc.heights[10, 10] == 1
    assert "new-map-refused" in window.statusBar().currentMessage()


def test_unsaved_cancel_discard_and_close_prompt(window, monkeypatch):
    doc = MapDocument.new("land")
    window.show_document(doc)
    doc.heights[10, 10] += 1
    calls = []
    def cancel(*args):
        calls.append(args)
        return QMessageBox.StandardButton.Cancel
    monkeypatch.setattr(QMessageBox, "question", cancel)
    monkeypatch.setattr(NewMapDialog, "exec", lambda dialog: QDialog.DialogCode.Accepted)
    assert not window.new_space() and window.document is doc
    event = QCloseEvent()
    window.closeEvent(event)
    assert not event.isAccepted() and window.document is doc and len(calls) == 2
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Discard)
    assert window.new_space() and window.document is not doc


@pytest.mark.parametrize("kind", ["land", "space"])
def test_save_action_asks_for_path_and_writes_clean_untitled(window, monkeypatch, tmp_path, kind):
    doc = MapDocument.new(kind)
    raw = doc.original_bytes
    window.show_document(doc)
    path = tmp_path / "new.ted"
    calls = []
    def choose(*args):
        calls.append(args)
        return str(path), "TED maps (*.ted)"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", choose)
    window.save_action.trigger()
    assert len(calls) == 1 and calls[0][2] == ""
    assert path.read_bytes() == raw and doc.path == path
    assert window.windowTitle() == "new.ted - TED-Edit"             # Legacy's plain hyphen (LC-D9)
    assert window.events_dock.map_document is doc
    assert window.cinematics_dock.map_document is doc


def test_unsaved_save_cancel_then_save_and_replace(window, monkeypatch, tmp_path):
    doc = MapDocument.new("land")
    window.show_document(doc)
    doc.heights[10, 10] += 1
    monkeypatch.setattr(NewMapDialog, "exec", lambda dialog: QDialog.DialogCode.Accepted)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Save)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: ("", ""))
    assert not window.new_space() and window.document is doc and doc.path is None
    path = tmp_path / "previous.ted"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(path), ""))
    assert window.new_space() and window.document.kind == "space"
    assert doc.path == path and MapDocument.open(path).heights[10, 10] == 1
