"""Offscreen File/Settings actions and reviewed-image export/cancel behavior."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFileDialog, QMessageBox

from tededit.dds import decode_dds
from tededit.ui import main_window
from tededit.ui.main_window import MainWindow
from tededit.ui.preview_dialog import PreviewDialog
from test_ui_smoke import app, isolated_settings, synthetic_model


def test_export_action_wiring_and_remembered_mod_folder(app, monkeypatch, tmp_path):
    root = tmp_path / "mod"
    calls = []
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: calls.append(args) or str(root))
    reviewed = np.full((512, 512, 4), [255, 0, 0, 255], np.uint8)
    monkeypatch.setattr(main_window, "render_preview", lambda *args: reviewed)
    dialogs = []
    def dialog(image, path, parent):
        dialogs.append((image, path, parent))
        return SimpleNamespace(exec=lambda: QDialog.DialogCode.Accepted, overwrite=False)
    monkeypatch.setattr(main_window, "PreviewDialog", dialog)
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: pytest.fail(str(args)))
    window = MainWindow()
    assert not window.export_preview_action.isEnabled()
    window.mod_folder_action.trigger()
    assert window.settings.value("modFolder") == str(root)
    window.show_model(synthetic_model())
    assert window.export_preview_action.isEnabled()
    window.export_preview_action.trigger()
    expected = root / "Data/Art/Textures/synthetic.DDS"
    assert dialogs == [(reviewed, expected, window)]
    assert calls[-1][2] == str(root)
    np.testing.assert_array_equal(decode_dds(expected.read_bytes()), reviewed)
    assert str(expected) in window.statusBar().currentMessage()
    assert "Lobby preview written" in window.statusBar().currentMessage()
    window.show_model(replace(synthetic_model(), heights=None))
    assert not window.export_preview_action.isEnabled()
    window.close()


@pytest.mark.parametrize("cancel_folder", [False, True])
def test_cancel_does_not_write(app, monkeypatch, tmp_path, cancel_folder):
    root = tmp_path / "mod"
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: "" if cancel_folder else str(root))
    monkeypatch.setattr(main_window, "render_preview", lambda *args: np.zeros((512, 512, 4), np.uint8))
    monkeypatch.setattr(main_window, "PreviewDialog", lambda *args:
                        SimpleNamespace(exec=lambda: QDialog.DialogCode.Rejected, overwrite=False))
    window = MainWindow()
    window.show_model(synthetic_model())
    assert not window.export_lobby_preview()
    assert not root.exists()
    window.close()


def test_export_keeps_loaded_data_while_mod_picker_reindexes(app, monkeypatch, tmp_path):
    window = MainWindow()
    window.show_model(synthetic_model())
    loaded = object()
    window.game_data = loaded
    def choose():
        window.game_data = None  # The background index has not delivered yet.
        return str(tmp_path / "mod")
    monkeypatch.setattr(window, "choose_mod_folder", choose)
    inputs = []
    monkeypatch.setattr(main_window, "render_preview", lambda source, data:
                        inputs.append(data) or np.zeros((512, 512, 4), np.uint8))
    monkeypatch.setattr(main_window, "PreviewDialog", lambda *args:
                        SimpleNamespace(exec=lambda: QDialog.DialogCode.Rejected))
    assert not window.export_lobby_preview()
    assert inputs == [loaded]
    window.close()


def test_dialog_requires_explicit_replace_for_existing_file(app, tmp_path):
    path = tmp_path / "preview.DDS"
    image = np.full((512, 512, 4), [255, 0, 0, 255], np.uint8)
    dialog = PreviewDialog(image, path)
    buttons = dialog.findChild(QDialogButtonBox)
    assert buttons.button(QDialogButtonBox.StandardButton.Save).text() == "Export"
    assert buttons.button(QDialogButtonBox.StandardButton.Save).isEnabled()
    dialog.close()
    path.write_bytes(b"previous")
    dialog = PreviewDialog(image, path)
    button = dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Save)
    assert not button.isEnabled() and not dialog.overwrite
    dialog.replace.setChecked(True)
    assert button.isEnabled() and dialog.overwrite
    dialog.close()
