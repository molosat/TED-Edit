"""Test-in-game UI flow with synthetic maps and a fake launcher."""

import pytest

from test_ui_editor import app, window, make_map, open_land, drag
from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox
from tededit.document import SaveRefused
from tededit.ui import test_game


@pytest.fixture
def launcher(monkeypatch, tmp_path):
    root = tmp_path / "game"
    (root / "Data/Art/Maps").mkdir(parents=True)
    (root / "swfoc.exe").write_bytes(b"dummy")
    (root / "Data/Art/Maps/_MP_LAND_UTAPAU.TED").write_bytes(b"slot")
    monkeypatch.setattr(test_game.gamedata, "find_game_roots", lambda: [root])
    calls = []
    monkeypatch.setattr(test_game.subprocess, "Popen", lambda *args, **kwargs: calls.append((args, kwargs)))
    def execute(dialog):
        dialog.mod_folder.setText(str(root / "Mods/Test"))
        dialog.slot.setCurrentText("_mp_land_utapau")
        dialog.accept()
        return dialog.result()
    monkeypatch.setattr(test_game.TestGameDialog, "exec", execute)
    return root, calls


def test_dirty_save_then_launch(window, app, make_map, monkeypatch, launcher):
    root, calls = launcher
    doc, raw = open_land(window, make_map)
    drag(window, app)
    questions = []
    def question(*args):
        questions.append(args)
        return QMessageBox.StandardButton.Save
    monkeypatch.setattr(QMessageBox, "question", question)
    assert window.test_in_game()
    assert questions[0][1:3] == ("Map Has Been Modified", "You must save before testing in game. Save?")
    assert questions[0][3] == QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Cancel
    assert not doc.dirty and doc.path.read_bytes() != raw
    installed = root / "Mods/Test/Data/Art/Maps/_MP_LAND_UTAPAU.TED"
    assert installed.read_bytes() == doc.path.read_bytes()
    assert calls[0][0][0] == [str(root / "swfoc.exe"), "MODPATH=Mods\\Test", "WINDOWED"]
    assert calls[0][1]["cwd"] == root
    assert window.settings.value("testGameSlot") == "_MP_LAND_UTAPAU"
    assert window.settings.value("testGameWindowed", type=bool)
    assert window.statusBar().currentMessage() == f"Installed {installed}; launched swfoc.exe"


def test_cancel_aborts(window, app, make_map, launcher):
    root, calls = launcher
    doc, raw = open_land(window, make_map)
    drag(window, app)
    assert not window.test_in_game()
    assert doc.dirty and doc.path.read_bytes() == raw
    assert calls == [] and not (root / "Mods").exists()


def test_save_failure_aborts(window, app, make_map, monkeypatch, launcher):
    root, calls = launcher
    doc, _ = open_land(window, make_map)
    drag(window, app)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Save)
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: None)
    def refuse(**kwargs):
        raise SaveRefused("synthetic", "refused")
    monkeypatch.setattr(doc, "save", refuse)
    assert not window.test_in_game()
    assert calls == [] and not (root / "Mods").exists()


def test_action_shortcut_and_clean_launch(window, make_map, launcher):
    assert window.test_game_action.shortcut().toString() == "Ctrl+G"
    assert not window.test_game_action.isEnabled()
    open_land(window, make_map)
    assert window.test_game_action.isEnabled()
    window.test_game_action.trigger()
    assert len(launcher[1]) == 1


def test_dialog_error_stays_rejected(window, make_map, monkeypatch, launcher):
    doc, _ = open_land(window, make_map)
    dialog = test_game.TestGameDialog(doc, window.settings, parent=window)
    dialog.mod_folder.setText(str(launcher[0] / "Data"))
    messages = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: messages.append(args))
    dialog.accept()
    assert dialog.result() == QDialog.DialogCode.Rejected
    assert messages[0][1] == "Test in game failed"
    assert launcher[1] == []


def test_pathless_save_as_then_launch(window, make_map, monkeypatch, launcher, tmp_path):
    doc, _ = open_land(window, make_map)
    doc.path = None
    destination = tmp_path / "new.ted"
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Save)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(destination), ""))
    assert window.test_in_game()
    assert doc.path == destination and destination.exists()
    assert len(launcher[1]) == 1


def test_ends_active_stroke_before_prompt(window, make_map, monkeypatch, launcher):
    doc, _ = open_land(window, make_map)
    window._begin_stroke(5, 5)
    assert doc.history.stroke is not None
    def cancel(*args):
        assert doc.history.stroke is None
        return QMessageBox.StandardButton.Cancel
    monkeypatch.setattr(QMessageBox, "question", cancel)
    assert not window.test_in_game()
    assert launcher[1] == []


def test_dialog_launch_error_and_settings(window, make_map, monkeypatch, launcher, tmp_path):
    root, calls = launcher
    doc, _ = open_land(window, make_map)
    invalid_root = tmp_path / "base game"
    invalid_root.mkdir()
    monkeypatch.setattr(test_game.gamedata, "find_game_roots", lambda: [invalid_root, root])
    window.settings.setValue("modFolder", str(root / "Mods/Remembered"))
    window.settings.setValue("testGameSlot", "_MP_LAND_UTAPAU")
    window.settings.setValue("testGameWindowed", False)
    dialog = test_game.TestGameDialog(doc, window.settings, parent=window)
    assert dialog.game_folder.count() == 1
    assert dialog.mod_folder.text() == str(root / "Mods/Remembered")
    assert dialog.slot.currentText() == "_MP_LAND_UTAPAU"
    assert not dialog.windowed.isChecked()
    def fail(*args, **kwargs):
        raise OSError("launcher failed")
    monkeypatch.setattr(test_game.subprocess, "Popen", fail)
    messages = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: messages.append(args))
    dialog.accept()
    assert dialog.result() == QDialog.DialogCode.Rejected
    assert messages[0][1] == "Test in game failed" and "launcher failed" in messages[0][2]
    assert calls == []
