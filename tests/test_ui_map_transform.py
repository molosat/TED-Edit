"""Transform menu gates, dialog values and document callbacks offscreen."""

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QDialog, QLabel

from tededit import kernel
from tededit.document import MapDocument
from tededit.ui import main_window
from tededit.ui.transform_dialogs import RotateMapDialog, ShiftMapDialog
from test_ui_editor import app, window
from test_map_transform import transform_map, make_map, fx


def test_menu_enabled_only_on_editable_land(window, transform_map):
    actions = (window.shift_map_action, window.rotate_map_action)
    assert all(not action.isEnabled() for action in actions)
    tools = next(action.menu() for action in window.menuBar().actions() if action.text() == "&Tools")
    assert [action.text() for action in tools.actions()] == ["Shift Map...", "Rotate Map..."]
    doc, _ = transform_map
    window.show_document(doc)
    assert all(action.isEnabled() for action in actions)
    window.show_model(doc.to_model())
    assert all(not action.isEnabled() for action in actions)
    window.show_document(MapDocument.from_bytes(fx.space_map(), "space.ted"))
    assert all(not action.isEnabled() for action in actions)
    doc.heights = None
    window.show_document(doc)
    assert all(not action.isEnabled() for action in actions)


def test_dialog_ranges_defaults_and_caveats(app):
    shift = ShiftMapDialog(16)
    assert (shift.dx.minimum(), shift.dx.maximum(), shift.dy.minimum(), shift.dy.maximum()) == (-16, 16, -16, 16)
    assert not shift.move_tracks.isChecked() and not shift.move_decals.isChecked()
    assert "Petroglyph" in " ".join(label.text() for label in shift.findChildren(QLabel))
    rotate = RotateMapDialog()
    assert 0 < rotate.angle.minimum() < rotate.angle.maximum() < 360
    assert rotate.angle.singleStep() == .5
    warning = " ".join(label.text() for label in rotate.findChildren(QLabel))
    for word in ("lossy", "resampled", "passability", "deleted", "re-baked", "Undo"):
        assert word in warning


def test_shift_dialog_calls_document_and_refreshes(window, transform_map, monkeypatch):
    doc, _ = transform_map
    window.show_document(doc)
    calls = []
    original = doc.shift_map
    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)
    def accept(dialog):
        dialog.dx.setValue(3)
        dialog.dy.setValue(-2)
        dialog.move_tracks.setChecked(True)
        dialog.move_decals.setChecked(True)
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(doc, "shift_map", spy)
    monkeypatch.setattr(main_window.ShiftMapDialog, "exec", accept)
    window.shift_map_action.trigger()
    assert calls == [((3, -2), {"move_tracks": True, "move_decals": True})]
    assert window.model.objects == doc.objects and window.model.tracks == doc.tracks
    assert window.undo_action.isEnabled() and window.statusBar().currentMessage() == "Map shifted"


def test_rotate_dialog_calls_document_and_reports_deletions(window, transform_map, monkeypatch):
    doc, _ = transform_map
    window.show_document(doc)
    calls = []
    original = doc.rotate_map
    def spy(angle):
        calls.append(angle)
        return original(angle)
    monkeypatch.setattr(doc, "rotate_map", spy)
    monkeypatch.setattr(main_window.RotateMapDialog, "exec", lambda dialog: QDialog.DialogCode.Accepted)
    window.rotate_map_action.trigger()
    assert calls == [90.]
    assert "1 object deleted" in window.statusBar().currentMessage()
    assert window.model.objects == doc.objects
    assert window.undo_action.isEnabled()


@pytest.mark.parametrize("kind", ["shift", "rotate"])
def test_cancel_and_refusal_change_nothing(window, transform_map, monkeypatch, kind):
    doc, raw = transform_map
    window.show_document(doc)
    dialog = main_window.ShiftMapDialog if kind == "shift" else main_window.RotateMapDialog
    action = window.shift_map_action if kind == "shift" else window.rotate_map_action
    monkeypatch.setattr(dialog, "exec", lambda dialog: QDialog.DialogCode.Rejected)
    action.trigger()
    assert doc.preview_bytes == raw and not doc.can_undo
    monkeypatch.setattr(dialog, "exec", lambda dialog: QDialog.DialogCode.Accepted)
    def refuse(*args, **kwargs):
        raise kernel.WriteRefusal(kind + "-refused", "Synthetic refusal")
    monkeypatch.setattr(doc, kind + "_map", refuse)
    action.trigger()
    assert kind + "-refused" in window.statusBar().currentMessage()
    assert doc.preview_bytes == raw and not doc.can_undo and not doc.dirty
