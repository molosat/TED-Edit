"""Test-in-game (Ctrl+G) UI flow with synthetic maps and test_ui_test_again's
fake game processes: nothing real is listed, closed or launched here."""

from pathlib import Path

import pytest

from test_ui_editor import app, window, make_map, open_land, drag
from test_ui_test_again import FakeSystem, run_until, system  # noqa: F401
from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox
from tededit.document import SaveRefused
from tededit.ui import test_game
from tededit.ui.game_log import TestLoop


@pytest.fixture
def launcher(monkeypatch: pytest.MonkeyPatch, system: FakeSystem) -> tuple[Path, list[tuple]]:
    """The fake game folder and the launches made in it."""
    root = system.root
    def execute(dialog):
        dialog.mod_folder.setText(str(root / "Mods/Test"))
        dialog.slot.setCurrentText("_mp_land_utapau")
        dialog.accept()
        return dialog.result()
    monkeypatch.setattr(test_game.TestGameDialog, "exec", execute)
    return root, system.launches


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
    assert calls[0][0] == [str(root / "swfoc.exe"), "MODPATH=Mods\\Test", "WINDOWED"]
    assert calls[0][1]["cwd"] == root
    assert window.settings.value("testGameSlot") == "_MP_LAND_UTAPAU"
    assert window.settings.value("testGameWindowed", type=bool)
    assert "Launched swfoc.exe" in window.statusBar().currentMessage()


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


def test_dialog_remembers_settings_and_launches_nothing(window, make_map, monkeypatch, launcher, tmp_path):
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
    dialog.accept()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert window.settings.value("modFolder") == str(root / "Mods/Remembered")
    assert calls == []


RUNNING_GAME_PID = 77
RELAUNCH_WAIT_TOLERANCE_RATIO = 0.9     # timer slack: the launch may come a little before the full delay


@pytest.fixture
def running_game(system: FakeSystem, tmp_path: Path) -> None:
    """A game under the test game folder, and one under another folder that is never offered."""
    system.run_game(RUNNING_GAME_PID)
    system.run_game(RUNNING_GAME_PID + 1)
    system.paths[RUNNING_GAME_PID + 1] = str(tmp_path / "other/swfoc.exe")


def test_no_running_game_launches_without_asking(window, make_map, monkeypatch, launcher, system):
    open_land(window, make_map)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: pytest.fail("asked with no game running"))
    assert window.test_in_game()
    assert len(system.launches) == 1 and not [e for e in system.events if e[0] == "close"]


def test_running_game_closed_on_yes_then_launched_after_the_wait(window, make_map, monkeypatch, launcher,
                                                                  system, running_game):
    open_land(window, make_map)
    questions: list[tuple] = []
    def answer(*args: object) -> QMessageBox.StandardButton:
        questions.append(args)
        return QMessageBox.StandardButton.Yes
    monkeypatch.setattr(QMessageBox, "question", answer)
    assert window.test_in_game()
    assert questions[0][1] == "Close the running game?"
    assert system.launches == []                                # closing and waiting run from timers
    run_until(lambda: window.test_loop.state == "running")
    closes = [e for e in system.events if e[0] in ("close", "exited", "launch")]
    assert [e[:2] for e in closes[:2]] == [("close", RUNNING_GAME_PID), ("exited", RUNNING_GAME_PID)]
    waited_seconds: float = closes[2][1] - closes[1][2]
    assert closes[2][0] == "launch"
    assert waited_seconds >= TestLoop.RELAUNCH_DELAY_MS / 1000 * RELAUNCH_WAIT_TOLERANCE_RATIO
    assert RUNNING_GAME_PID + 1 in system.alive and len(system.launches) == 1


def test_running_game_kept_on_no_and_nothing_launched(window, make_map, monkeypatch, launcher, system,
                                                      running_game):
    open_land(window, make_map)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.No)
    window.test_in_game()
    assert system.launches == [] and RUNNING_GAME_PID in system.alive
    assert not [e for e in system.events if e[0] in ("close", "terminate")]
    assert "left open" in window.statusBar().currentMessage()


def test_close_failure_is_reported_and_nothing_launched(window, make_map, monkeypatch, launcher, system,
                                                        running_game):
    open_land(window, make_map)
    system.polite = system.dies_on_terminate = False             # survives both the close and the terminate
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    window.test_in_game()
    run_until(lambda: window.test_loop.state == "failed")
    assert system.launches == [] and RUNNING_GAME_PID in system.alive
    assert "nothing was launched" in window.statusBar().currentMessage()
