"""Test again (F5), the dialog's two options and the Game Log (Phase 7 W7,
verification criteria), in both shells. The game's processes, the launch and the closing
are fakes: nothing real is listed for closing, launched or killed here."""
import os
import time

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QEventLoop, QTimer, Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

from tededit import testgame
from tededit.dds import decode_dds
from tededit.ui import game_log, test_game
from tededit.ui.game_log import GameLogDock, GameLogPanel, TestLoop
from editing_helpers import app, fake_3d, make_map, make_window, settings_map  # noqa: F401
from test_ui_interface_switch import switch

SLOT = "_MP_LAND_UTAPAU"


@pytest.fixture(params=["legacy", "modern"])
def shell(request):
    return request.param


def run_until(condition, timeout=5000):
    loop, timer, deadline = QEventLoop(), QTimer(), QTimer()
    timer.timeout.connect(lambda: condition() and loop.quit())
    deadline.setSingleShot(True)
    deadline.timeout.connect(loop.quit)
    timer.start(2)
    deadline.start(timeout)
    loop.exec()
    timer.stop()
    deadline.stop()
    assert condition(), "timed out"


class Launched:
    """The Popen a fake launch returns. Its process runs while ``code`` is
    None, as on Windows: setting ``code`` ends the process, and a process
    that exits sets ``code``."""

    def __init__(self, system, argv, pid):
        self.system, self.argv, self._code, self.pid = system, argv, None, pid

    @property
    def code(self):
        return self._code

    @code.setter
    def code(self, value):
        self._code = value
        if value is not None and self.pid in self.system.alive:
            self.system.exit(self.pid)

    def poll(self):
        return self._code


class Handle:
    """A held handle on one process object: an id reused by another process
    after this one exited is a different object (``generation``)."""

    def __init__(self, system, pid):
        self.system, self.pid, self.released = system, pid, False
        self.generation = system.generation[pid]
        system.handles.append(self)

    def _same(self):
        assert not self.released, "a released handle was used"
        return self.pid in self.system.alive and self.system.generation[self.pid] == self.generation

    def image_path(self):
        assert not self.released, "a released handle was used"
        return self.system.paths.get(self.pid) if self.system.generation[self.pid] == self.generation else None

    def alive(self):
        return self._same()

    def request_close(self):
        assert self._same(), "asked a process that is not the one held"
        self.system.events.append(("close", self.pid))
        if self.system.polite:
            self.system.exit(self.pid)
        return 1

    def terminate(self):
        assert self._same(), "terminated a process that is not the one held"
        self.system.events.append(("terminate", self.pid))
        if self.system.dies_on_terminate:
            self.system.exit(self.pid)
        return True

    def release(self):
        self.released = True


class FakeSystem:
    """Running games, their handles and the launches, all recorded."""

    def __init__(self, root):
        self.root, self.paths, self.alive, self.events, self.launches = root, {}, set(), [], []
        self.generation, self.handles, self.hidden = {}, [], set()
        self.polite, self.dies_on_terminate, self.on_launch = True, True, None
        self.list_launches, self.next_pid, self.failing_listings = False, 1000, 0
        self.denied = set()
        self.clock = time.monotonic

    def run_game(self, pid, name="StarWarsG.exe"):
        self.paths[pid] = str(self.root / name)
        self.alive.add(pid)
        self.generation[pid] = self.generation.get(pid, 0) + 1

    def exit(self, pid):
        self.alive.discard(pid)
        self.events.append(("exited", pid, self.clock()))
        for _argv, _options, process in self.launches:
            if process.pid == pid and process.code is None:
                process._code = 0

    def names(self):
        self.events.append(("list",))
        if self.failing_listings:
            self.failing_listings -= 1
            raise OSError("synthetic listing failure")
        return [(pid, os.path.basename(self.paths[pid])) for pid in sorted(self.alive - self.hidden)]

    def open(self, pid):
        if pid in self.denied:
            raise PermissionError(f"Windows refused access to process {pid}")
        return Handle(self, pid) if pid in self.alive else None

    def popen(self, argv, **options):
        self.events.append(("launch", self.clock()))
        self.next_pid += 1
        process = Launched(self, argv, self.next_pid)
        self.run_game(process.pid, os.path.basename(argv[0]))      # the launcher runs
        if not self.list_launches:
            self.hidden.add(process.pid)                            # and no listing shows it yet
        self.launches.append((argv, options, process))
        if self.on_launch is not None:
            self.on_launch(process)
        return process

    def held(self):
        return [handle for handle in self.handles if not handle.released]


@pytest.fixture
def system(tmp_path, monkeypatch):
    root = tmp_path / "game"
    (root / "Data/Art/Maps").mkdir(parents=True)
    (root / "swfoc.exe").write_bytes(b"dummy")
    (root / "Data/Art/Maps" / f"{SLOT}.TED").write_bytes(b"slot")
    (root / "log").mkdir()
    (root / "log/CrashLog.txt").write_text("an old crash\n", encoding="utf-8")
    monkeypatch.setattr(test_game.gamedata, "find_game_roots", lambda: [root])
    fake = FakeSystem(root)
    monkeypatch.setattr(testgame, "process_names", fake.names)
    monkeypatch.setattr(testgame.GameProcess, "open", classmethod(lambda cls, pid: fake.open(pid)))
    monkeypatch.setattr(testgame.GameProcess, "watch", classmethod(lambda cls, pid: fake.open(pid)))
    monkeypatch.setattr(test_game.subprocess, "Popen", fake.popen)
    monkeypatch.setattr(TestLoop, "CLOSE_TICK_MS", 1)
    monkeypatch.setattr(TestLoop, "RELAUNCH_DELAY_MS", 30)
    monkeypatch.setattr(TestLoop, "POLL_MS", 1)
    monkeypatch.setattr(TestLoop, "close_timeout", 0.05)
    monkeypatch.setattr(TestLoop, "terminate_grace", 0.05)
    monkeypatch.setattr(TestLoop, "handover", 0.2)
    return fake


def remember(window, root, *, slot=SLOT, close="Ask", preview=True):
    settings = window.settings
    settings.setValue("gameFolder", str(root))
    settings.setValue("modFolder", str(root / "Mods/Test"))
    settings.setValue("testGameSlot", slot)
    settings.setValue("testGameWindowed", True)
    settings.setValue("testGame/closeRunning", close)
    settings.setValue("testGame/exportPreview", preview)


@pytest.fixture
def loop_window(make_window, make_map, app, shell, system):
    window = make_window()
    doc, _ = make_map(14, 14, lighting=True)
    assert window.open_map(doc.path)
    if shell == "modern":
        assert switch(window, app, "modern")[0]
    return window


def press_f5(window):
    window.command_actions["file.test_again"].trigger()


def installed(root):
    return root / "Mods/Test/Data/Art/Maps" / f"{SLOT}.TED"


def preview_file(root):
    return root / "Mods/Test/Data/Art/Textures" / f"{SLOT}.DDS"


def game_log_panel(window):
    if window.shell.name == "modern":
        return window.shell.right_panel.game_log
    return window.game_log_dock.panel


def show_game_log(window, app):
    if window.shell.name == "modern":
        right = window.shell.right_panel
        right.tabs.setCurrentWidget(right.game_log)
    else:
        window.game_log_dock.show()
    app.processEvents()
    return game_log_panel(window)


def test_f5_binding_menu_and_panels(loop_window, app):
    window = loop_window
    hub = window.controllers
    assert ("file.test_again", "global") in hub.registry.bindings()["F5"]
    assert len(hub.registry.bindings()["F5"]) == 1 and hub.registry.conflicts() == []
    assert QKeySequence("F5") in window.command_actions["file.test_again"].shortcuts()
    file_menu = next(a.menu() for a in window.menuBar().actions() if a.text() == "&File")
    # Legacy lists Test again in Tools beside Test in game (the recorded test results, B24).
    menu = window.shell.classic_menus.ted_edit_menus["tools"] if window.shell.name == "legacy" else file_menu
    assert window.command_actions["file.test_again"] in menu.actions()
    assert "file.test_again" in window.shell.reachable()
    panel = game_log_panel(window)
    assert isinstance(panel, GameLogPanel) and panel.objectName() == "gameLogPanel"
    if window.shell.name == "legacy":
        dock = window.game_log_dock
        assert isinstance(dock.ensure_built(), GameLogDock) and dock.objectName() == "gameLogDock"
        assert not dock.isVisible()                                     # hidden at first
        assert dock.toggleViewAction() in window.shell.classic_menus.panels_menu.actions()
    else:
        right = window.shell.right_panel
        assert right.tabs.tabText(right.tabs.indexOf(panel)) == "Game Log"
    assert "crash and collector logs" in panel.note.text()


def test_f5_without_settings_opens_dialog(loop_window, system, monkeypatch, app):
    window = loop_window
    opened = []

    def cancel(dialog):
        opened.append((dialog.windowTitle(), dialog.launch_on_accept))
        return QDialog.DialogCode.Rejected
    monkeypatch.setattr(test_game.TestGameDialog, "exec", cancel)
    assert not window.test_again()
    assert opened == [("Test again", False)]
    assert not installed(system.root).exists() and system.launches == []
    assert "Test again" in window.statusBar().currentMessage()
    # A remembered slot of the other kind is not used for this map.
    remember(window, system.root, slot="_MP_SPACE_X")
    assert not window.test_again() and len(opened) == 2
    # Accepting the dialog stores the settings and then runs the whole loop.
    window.settings.remove("testGameSlot")

    def accept(dialog):
        dialog.mod_folder.setText(str(system.root / "Mods/Test"))
        dialog.slot.setCurrentText(SLOT.lower())
        dialog.close_running.setCurrentText("Always")
        dialog.accept()
        return dialog.result()
    monkeypatch.setattr(test_game.TestGameDialog, "exec", accept)
    assert window.test_again()
    run_until(lambda: window.test_loop.state == "running")
    assert installed(system.root).read_bytes() == window.document.path.read_bytes()
    assert preview_file(system.root).is_file() and len(system.launches) == 1
    assert window.settings.value("testGameSlot") == SLOT
    assert window.settings.value("testGame/closeRunning") == "Always"


def test_f5_with_settings_runs_sequence_in_order(loop_window, system, monkeypatch, app):
    window = loop_window
    remember(window, system.root, close="Always")
    system.run_game(77)
    order = []
    for name in ("install_test_map", "write_slot_preview", "open_games", "log_snapshot"):
        original = getattr(testgame, name)

        def wrapped(*args, _original=original, _name=name, **kwargs):
            order.append(_name)
            return _original(*args, **kwargs)
        monkeypatch.setattr(testgame, name, wrapped)
    save = window.save_map
    monkeypatch.setattr(window, "save_map", lambda *a, **k: order.append("save") or save(*a, **k))
    doc = window.document
    doc._apply_plane("heights", slice(2, 4), slice(2, 4), doc.heights[2:4, 2:4] + 50, label="Raise")
    assert window.document.dirty
    press_f5(window)
    assert window.test_loop.state == "closing"                       # the rest runs from timers
    run_until(lambda: window.test_loop.state == "running")
    assert order[:4] == ["save", "install_test_map", "write_slot_preview", "open_games"]
    assert order[4:].count("log_snapshot") == 1
    closes = [e for e in system.events if e[0] in ("close", "exited", "launch")]
    assert [e[0] for e in closes] == ["close", "exited", "launch"]
    (_, _, exited_at), (_, launched_at) = closes[1], closes[2]
    assert launched_at - exited_at >= TestLoop.RELAUNCH_DELAY_MS / 1000 * 0.9   # waited after the exit
    argv, options, _process = system.launches[0]
    assert argv == [str(system.root / "swfoc.exe"), "MODPATH=Mods\\Test", "WINDOWED"]
    assert options["cwd"] == system.root
    assert not window.document.dirty and installed(system.root).read_bytes() == window.document.path.read_bytes()


def test_relaunch_wait_and_close_timeout_defaults():
    assert game_log.TestLoop.RELAUNCH_DELAY_MS == 5000 and game_log.TestLoop.POLL_MS == 2000
    assert testgame.CLOSE_TIMEOUT == 10.0


def test_ask_close_dialog_and_never_kill_when_declined(loop_window, system, monkeypatch, app):
    window = loop_window
    remember(window, system.root, close="Ask")
    system.run_game(50)
    questions = []

    def decline(*args):
        questions.append(args[1:3])
        return QMessageBox.StandardButton.No
    monkeypatch.setattr(QMessageBox, "question", decline)
    assert window.test_again()
    assert questions and questions[0][0] == "Close the running game?"
    app.processEvents()
    assert not [e for e in system.events if e[0] in ("close", "terminate")]
    assert system.launches == [] and 50 in system.alive
    assert window.test_loop.state == "left"
    assert "left open" in window.statusBar().currentMessage()
    assert installed(system.root).exists()                           # the slot is still installed
    # Never: nothing is asked, closed or launched.
    remember(window, system.root, close="Never")
    questions.clear()
    assert window.test_again()
    assert questions == [] and system.launches == [] and 50 in system.alive
    assert "left open" in window.test_loop.message
    # Ask, accepted: closed (asked first), then launched.
    remember(window, system.root, close="Ask")
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    assert window.test_again()
    run_until(lambda: window.test_loop.state == "running")
    assert [e[0] for e in system.events if e[0] in ("close", "terminate")] == ["close"]
    assert len(system.launches) == 1


def test_only_games_under_the_game_folder_are_closed(loop_window, system, tmp_path, app):
    window = loop_window
    remember(window, system.root, close="Always")
    system.run_game(90)
    system.paths[90] = str(tmp_path / "another install/swfoc.exe")      # another install's game
    system.run_game(91, "notepad.exe")                                   # not the game
    assert window.test_again()
    run_until(lambda: window.test_loop.state == "running")
    assert not [e for e in system.events if e[0] in ("close", "terminate")]
    assert {90, 91} <= system.alive


def test_stubborn_game_is_terminated_after_the_timeout(loop_window, system, app):
    window = loop_window
    remember(window, system.root, close="Always")
    system.polite = False
    system.run_game(60)
    started = time.monotonic()
    assert window.test_again()
    run_until(lambda: window.test_loop.state == "running")
    kinds = [e for e in system.events if e[0] in ("close", "terminate")]
    assert [k[0] for k in kinds] == ["close", "terminate"]
    assert time.monotonic() - started >= TestLoop.close_timeout


def test_preview_exported_under_slot_name(loop_window, system, monkeypatch, app):
    window = loop_window
    remember(window, system.root, close="Always")
    path = preview_file(system.root)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"the mapper's own preview")
    assert window.test_again()
    image = decode_dds(path.read_bytes())
    assert image.shape == (512, 512, 4)
    assert window.settings.value(f"testGame/previewHash/{SLOT}") == testgame.file_hash(path)
    backup = path.with_name(f"{SLOT}.DDS.bak")
    assert backup.read_bytes() == b"the mapper's own preview"
    assert backup.name in window.statusBar().currentMessage()
    run_until(lambda: window.test_loop.state == "running")
    # The next run rewrites its own preview without another backup.
    system.launches[-1][2].code = 0
    run_until(lambda: window.test_loop.state == "exited")
    assert window.test_again()
    assert sorted(p.name for p in path.parent.iterdir()) == [f"{SLOT}.DDS", f"{SLOT}.DDS.bak"]
    assert "kept as" not in window.statusBar().currentMessage()
    run_until(lambda: window.test_loop.state == "running")
    system.launches[-1][2].code = 0
    run_until(lambda: window.test_loop.state == "exited")
    # A failed write keeps the old preview, says so, and the test still runs.
    before = path.read_bytes()

    def fail(*args):
        raise OSError("disk full")
    monkeypatch.setattr(testgame, "write_slot_preview", fail)
    assert window.test_again()
    assert path.read_bytes() == before
    assert "lobby preview was not written" in window.statusBar().currentMessage()
    run_until(lambda: window.test_loop.state == "running")
    assert len(system.launches) == 3


def test_preview_option_off_writes_nothing(loop_window, system, app):
    window = loop_window
    remember(window, system.root, preview=False)
    assert window.test_again()
    assert not preview_file(system.root).exists()
    run_until(lambda: window.test_loop.state == "running")


def test_game_log_lists_changes_after_exit(loop_window, system, app):
    window = loop_window
    remember(window, system.root)
    panel = show_game_log(window, app)
    assert "No test run" in panel.status.text()
    assert window.test_again()
    run_until(lambda: window.test_loop.state == "running")
    process = system.launches[0][2]
    (system.root / "log/CrashLog.txt").write_text("a new crash during the test\n", encoding="utf-8")
    (system.root / "log/PGCrashCollector.txt").write_text("collector\n", encoding="utf-8")
    assert panel.files.count() == 0                                   # listed at the exit, not before
    process.code = 0
    run_until(lambda: window.test_loop.state == "exited")
    app.processEvents()
    assert [panel.files.item(i).text() for i in range(panel.files.count())] == [
        "CrashLog.txt", "PGCrashCollector.txt"]
    panel.files.setCurrentRow(0)
    assert "a new crash during the test" in panel.text.toPlainText()
    assert "2 log files" in window.statusBar().currentMessage()
    # Refresh lists what changed since the launch, now.
    (system.root / "log/Later.txt").write_text("later\n", encoding="utf-8")
    panel.refresh_button.click()
    assert panel.files.count() == 3


def test_game_log_follows_outside_changes_on_activation(loop_window, system, app):
    window = loop_window
    remember(window, system.root)
    panel = show_game_log(window, app)
    assert window.test_again()
    run_until(lambda: window.test_loop.state == "running")
    system.launches[0][2].code = 0
    run_until(lambda: window.test_loop.state == "exited")
    assert panel.files.count() == 0
    (system.root / "log/CrashLog.txt").write_text("written after the exit\n", encoding="utf-8")
    QApplication.sendEvent(window, QEvent(QEvent.Type.ActivationChange))
    app.processEvents()
    assert panel.files.count() == 1


def test_hidden_panel_catches_up_when_shown(loop_window, system, app):
    window = loop_window
    remember(window, system.root)
    panel = game_log_panel(window)
    assert window.test_again()
    run_until(lambda: window.test_loop.state == "running")
    (system.root / "log/CrashLog.txt").write_text("crash\n", encoding="utf-8")
    system.launches[0][2].code = 0
    run_until(lambda: window.test_loop.state == "exited")
    rebuilds = panel.rebuilds
    app.processEvents()
    assert panel.rebuilds == rebuilds                  # hidden: nothing rebuilt
    show_game_log(window, app)
    assert panel.files.count() == 1 and panel.rebuilds == rebuilds + 1


def test_state_machine_always_resolves(loop_window, system, monkeypatch, app):
    window = loop_window
    remember(window, system.root, close="Always")
    # A game that survives its termination: failed, nothing launched.
    system.polite = False
    system.run_game(61)
    system.dies_on_terminate = False
    assert window.test_again()
    run_until(lambda: window.test_loop.state == "failed")
    assert system.launches == [] and "did not exit" in window.test_loop.message
    assert "did not exit" in window.statusBar().currentMessage()
    system.alive.clear()
    # A launch that raises: failed with the reason.

    def broken(*args, **kwargs):
        raise OSError("launcher missing")
    monkeypatch.setattr(test_game.subprocess, "Popen", broken)
    assert window.test_again()
    run_until(lambda: window.test_loop.state == "failed")
    assert "launcher missing" in window.test_loop.message
    monkeypatch.setattr(test_game.subprocess, "Popen", system.popen)
    # A listing that keeps failing while watching: failed after its bound.
    assert window.test_again()
    run_until(lambda: window.test_loop.state == "running")

    def no_listing():
        raise OSError("snapshot failed")
    monkeypatch.setattr(testgame, "process_names", no_listing)
    system.launches[-1][2].code = 0
    run_until(lambda: window.test_loop.state == "failed")
    assert "snapshot failed" in window.test_loop.message


def test_f5_while_closing_is_refused_and_while_running_closes_again(loop_window, system, monkeypatch, app):
    window = loop_window
    remember(window, system.root, close="Always")
    system.polite = False
    system.run_game(62)
    monkeypatch.setattr(TestLoop, "close_timeout", 5.0)
    assert window.test_again()
    assert window.test_loop.state == "closing"
    assert not window.test_again()
    assert "already" in window.statusBar().currentMessage()
    window.test_loop.stop()
    system.alive.clear()
    monkeypatch.setattr(TestLoop, "close_timeout", 0.05)
    system.polite = True
    assert window.test_again()
    run_until(lambda: window.test_loop.state == "running")
    # F5 again while the launched game runs: the loop closes it and relaunches.
    system.run_game(63)
    assert window.test_again()
    run_until(lambda: window.test_loop.state == "running" and len(system.launches) == 2)
    assert ("close", 63) in system.events


CLOCK_READS = 20                    # clock reads test_again may make while the loop's clock stands still
WAIT_TIMEOUT_S = 10.0               # the close timeout while test_again runs: a blocking wait would take it
WAIT_BOUND_S = 5.0                  # test_again's wall time, far above its own work, far below that timeout


def test_no_blocking_wait_on_gui_thread(loop_window, system, monkeypatch, app):
    window = loop_window
    remember(window, system.root, close="Always")
    system.polite = False
    system.run_game(64)
    monkeypatch.setattr(TestLoop, "close_timeout", WAIT_TIMEOUT_S)

    def no_sleep(seconds):
        raise AssertionError("time.sleep on the GUI thread")
    monkeypatch.setattr(time, "sleep", no_sleep)
    monkeypatch.setattr(testgame.time, "sleep", no_sleep)
    # The loop's clock stands still while test_again runs (M13 verification criteria): a
    # wait for the close timeout on the GUI thread, sleeping or polling,
    # can then never end in time and is caught by the read cap; test_again's
    # own work (the save gate, the log snapshot) costs no clock time. The
    # old wall-clock bound (0.3 s) measured that work too, and failed on a
    # loaded machine (0.35-0.55 s) though nothing waited. A blocking OS wait
    # (process.wait, WaitForSingleObject) does not read the clock, so the
    # close timeout is long and test_again's wall time is bounded well under
    # it: no load reaches the bound, a wait for the timeout always does.
    reads, frozen = [], [True]
    base = time.monotonic()

    def clock():
        if not frozen[0]:
            return time.monotonic() + WAIT_TIMEOUT_S
        reads.append(1)
        assert len(reads) <= CLOCK_READS, "a wait on the GUI thread polls the close timeout"
        return base
    window.test_loop.clock = clock
    started = time.perf_counter()
    assert window.test_again()
    assert time.perf_counter() - started < WAIT_BOUND_S, "a blocking wait on the GUI thread"
    frozen[0] = False                                  # from here the closer's time runs, past its timeout
    assert window.test_loop.state == "closing" and system.launches == []
    assert [e[0] for e in system.events if e[0] in ("close", "terminate")] == ["close"]
    run_until(lambda: window.test_loop.state == "running")
    assert [e[0] for e in system.events if e[0] in ("close", "terminate")] == ["close", "terminate"]


def test_window_closing_mid_sequence_stops_without_acting(make_window, make_map, system, app):
    window = make_window()
    doc, _ = make_map(14, 14, lighting=True)
    assert window.open_map(doc.path)
    remember(window, system.root, close="Always")
    system.polite = False
    system.run_game(65)
    assert window.test_again() and window.test_loop.state == "closing"
    assert window.close() and window._closed
    events = list(system.events)
    for _ in range(20):
        app.processEvents()
        QTest.qWait(5)
    assert system.events == events and system.launches == []   # no terminate and no launch after stop


def test_ctrl_g_unchanged(loop_window, system, monkeypatch, app):
    """Ctrl+G installs and launches as before: no preview, no running-game
    check, no log watch; its dialog carries the two Test again options."""
    window = loop_window
    remember(window, system.root, close="Always")
    system.run_game(66)
    seen = []

    def execute(dialog):
        seen.append((dialog.windowTitle(), dialog.launch_on_accept, dialog.export_preview.isChecked(),
                     dialog.close_running.currentText()))
        dialog.accept()
        return dialog.result()
    monkeypatch.setattr(test_game.TestGameDialog, "exec", execute)
    assert window.test_in_game()
    assert seen == [("Test in game", True, True, "Always")]
    assert installed(system.root).exists() and len(system.launches) == 1
    assert not preview_file(system.root).exists()
    assert not [e for e in system.events if e[0] in ("list", "close", "terminate")]
    assert window.test_loop.state == "idle"
    assert window.statusBar().currentMessage() == (
        f"Installed {installed(system.root).resolve()}; launched swfoc.exe")


def test_dialog_options_default_and_persist(loop_window, system, app):
    window = loop_window
    for key in ("testGame/closeRunning", "testGame/exportPreview"):
        window.settings.remove(key)
    dialog = test_game.TestGameDialog(window.document, window.settings, parent=window, launch=False)
    assert dialog.export_preview.isChecked() and dialog.close_running.currentText() == "Ask"
    assert [dialog.close_running.itemText(i) for i in range(dialog.close_running.count())] == [
        "Ask", "Always", "Never"]
    dialog.mod_folder.setText(str(system.root / "Mods/Test"))
    dialog.slot.setCurrentText(SLOT)
    dialog.export_preview.setChecked(False)
    dialog.close_running.setCurrentText("Never")
    dialog.accept()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert not installed(system.root).exists() and system.launches == []     # settings only
    assert window.settings.value("testGame/exportPreview", type=bool) is False
    assert window.settings.value("testGame/closeRunning") == "Never"
    dialog.deleteLater()


# -- a review of d071b29..66871a2 ------------------------------------------------

def test_the_process_asked_about_is_the_process_closed(loop_window, system, monkeypatch, app):
    """Review 2: detection holds a handle per game through the Ask. A game
    that exits while the user is asked, its id then taken by another
    process, is reported closed: the other process is never asked, closed
    or terminated, and no handle is left open. That other process is a game
    under the game folder, so the launch gate launches nothing
    beside it."""
    window = loop_window
    remember(window, system.root, close="Ask")
    system.run_game(50)

    def answer(*args):
        system.exit(50)
        system.run_game(50, "StarWarsG.exe")            # the same id, another process object
        return QMessageBox.StandardButton.Yes
    monkeypatch.setattr(QMessageBox, "question", answer)
    assert window.test_again()
    run_until(lambda: window.test_loop.state in ("running", "failed"))
    assert not [e for e in system.events if e[0] in ("close", "terminate")]
    assert window.test_loop.state == "failed" and "a game is running under the game folder (process 50)" \
        in window.test_loop.message
    assert 50 in system.alive and system.launches == []
    window.test_loop.stop()
    assert system.held() == []


def test_declined_ask_releases_every_handle(loop_window, system, monkeypatch, app):
    window = loop_window
    remember(window, system.root, close="Ask")
    system.run_game(51)
    system.run_game(52, "swfoc.exe")
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.No)
    assert window.test_again()
    assert len(system.handles) == 2 and system.held() == []


def test_handles_released_on_stop_supersede_detach_and_close(loop_window, system, monkeypatch, make_map, app):
    """Reviews 5 and 6: stopping, superseding or detaching a run (a map
    replaced) cancels it: its handles are released, and nothing is closed,
    terminated or launched afterwards."""
    window = loop_window
    remember(window, system.root, close="Always")
    monkeypatch.setattr(TestLoop, "close_timeout", 0.3)
    system.polite = False

    def settle(ms=60):
        for _ in range(ms // 5):
            app.processEvents()
            QTest.qWait(5)

    # Stop while closing.
    system.run_game(60)
    assert window.test_again() and window.test_loop.state == "closing"
    window.test_loop.stop()
    settle()
    assert system.held() == [] and not [e for e in system.events if e[0] == "terminate"]
    assert system.launches == []
    # Detach (another map opened) while closing.
    assert window.test_again() and window.test_loop.state == "closing"
    other, _ = make_map(14, 14, lighting=True)
    other_path = other.path.with_name("other.ted")
    other.path.rename(other_path)
    assert window.open_map(other_path)
    assert window.test_loop.state == "idle" and "map was replaced" in window.test_loop.message
    settle(400)
    assert system.held() == [] and not [e for e in system.events if e[0] == "terminate"]
    assert system.launches == [] and 60 in system.alive
    # Detach while waiting to relaunch: the relaunch never comes.
    system.polite = True
    monkeypatch.setattr(TestLoop, "RELAUNCH_DELAY_MS", 200)
    remember(window, system.root, close="Always")
    assert window.test_again()
    run_until(lambda: window.test_loop.state == "waiting")
    assert window.open_map(other_path)
    settle(300)
    assert system.launches == [] and system.held() == []
    # Supersede a running watch: the old run is followed until its game is
    # gone, and then its handles are released.
    monkeypatch.setattr(TestLoop, "RELAUNCH_DELAY_MS", 1)
    system.on_launch = lambda process: system.run_game(70)
    assert window.test_again()
    run_until(lambda: window.test_loop.state == "running" and window.test_loop.pids == [70])
    watched = [h for h in system.held() if h.pid == 70]
    assert watched
    system.on_launch = None
    system.launches[-1][2].code = 0
    assert window.test_again()                                    # closes 70, relaunches
    run_until(lambda: window.test_loop.state == "running" and len(system.launches) == 2)
    assert all(h.released for h in watched)
    assert ("close", 70) in system.events
    # A running watch survives a map replacement (it only reads) and is
    # released when the window closes.
    system.run_game(71)
    run_until(lambda: 71 in window.test_loop.pids)
    assert window.open_map(other_path)
    assert window.test_loop.state == "running"
    assert window.close()
    assert system.held() == []


def test_two_f5_in_a_row_with_discovery_returning_nothing(loop_window, system, monkeypatch, app):
    """Review 7: the launcher of the run just started counts as running
    though no listing shows it yet; the second F5 never launches a second
    copy beside it."""
    window = loop_window
    # The launcher runs and the listing shows nothing (the fake's default).
    remember(window, system.root, close="Never")
    assert window.test_again()
    run_until(lambda: window.test_loop.state == "running")
    assert window.test_again()
    assert window.test_loop.state == "left" and len(system.launches) == 1
    assert "left open" in window.statusBar().currentMessage()
    # Always: the first launcher is closed before the second launch.
    remember(window, system.root, close="Always")
    first = system.launches[0][2]
    assert window.test_again()
    run_until(lambda: window.test_loop.state == "running" and len(system.launches) == 2)
    closes = [e for e in system.events if e[0] in ("close", "launch")]
    assert closes[-2:][0] == ("close", first.pid) and closes[-1][0] == "launch"
    assert first.pid not in system.alive
    assert len([h for h in system.held() if h.pid == system.launches[1][2].pid]) <= 1


def test_f5_during_the_launcher_handover_is_refused_and_bounded(loop_window, system, monkeypatch, app):
    """The launcher exited and its game has not appeared: F5 is refused with
    the reason; the hand-over ends within its bound and F5 runs again."""
    window = loop_window
    remember(window, system.root, close="Always")
    monkeypatch.setattr(TestLoop, "handover", 0.5)
    assert window.test_again()
    run_until(lambda: window.test_loop.state == "running")
    system.launches[0][2].code = 0
    run_until(lambda: window.test_loop.busy)
    assert not window.test_again()
    assert "still starting" in window.statusBar().currentMessage() and len(system.launches) == 1
    run_until(lambda: window.test_loop.state == "exited")
    assert "no game process appeared" in window.test_loop.message
    assert window.test_again()
    run_until(lambda: len(system.launches) == 2)



def test_f5_right_after_the_launcher_exits_is_refused_before_any_poll(loop_window, system, monkeypatch, app):
    """the launcher exits between polls and F5 comes at
    once. Test again steps the watch before deciding busy, so the run is in
    the hand-over and F5 is refused; nothing launches a second copy."""
    window = loop_window
    remember(window, system.root, close="Always")
    monkeypatch.setattr(TestLoop, "POLL_MS", 60_000)          # no poll runs in this test
    monkeypatch.setattr(TestLoop, "handover", 30.0)
    assert window.test_again()
    run_until(lambda: window.test_loop.state == "running")
    assert window.test_loop._run.watch.phase == "starting"
    system.launches[0][2].code = 0                             # exits; no poll has seen it
    assert not window.test_again()
    assert "still starting" in window.statusBar().currentMessage()
    assert len(system.launches) == 1 and window.test_loop.busy


class StepClock:
    """The loop's clock, moved by hand (the hand-over bound at the gate)."""

    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def launch_first(window, system, monkeypatch, close="Always"):
    remember(window, system.root, close=close)
    monkeypatch.setattr(TestLoop, "POLL_MS", 60_000)          # only F5 and the gate step the watch
    monkeypatch.setattr(TestLoop, "handover", 10.0)
    clock = window.test_loop.clock = StepClock()
    assert window.test_again()
    run_until(lambda: window.test_loop.state == "running")
    return clock, system.launches[0][2]


def test_launcher_exit_during_f5_save_install_and_preview_is_caught_at_the_gate(
        loop_window, system, monkeypatch, app):
    """an earlier run (the launch gate): the launcher exits while F5 saves,
    installs and exports the preview, after its first step and before the
    launch. Detection moves that run into the hand-over; the gate refuses."""
    window = loop_window
    clock, first = launch_first(window, system, monkeypatch)
    export = window._export_slot_preview

    def exits_meanwhile(*args):
        first.code = 0
        return export(*args)
    monkeypatch.setattr(window, "_export_slot_preview", exits_meanwhile)
    window.test_again()
    assert len(system.launches) == 1
    assert window.test_loop.state == "failed" and "still starting" in window.test_loop.message
    assert "nothing was launched" in window.statusBar().currentMessage()
    monkeypatch.setattr(window, "_export_slot_preview", export)
    clock.now += 10.5                                          # the hand-over bound passes
    assert window.test_again()
    run_until(lambda: len(system.launches) == 2)


def test_launcher_exit_during_the_ask_is_caught_at_the_gate(loop_window, system, monkeypatch, app):
    """The launcher is detected running, then exits while the Ask is open:
    the close finds it gone without asking it, so its exit is a hand-over,
    and the gate refuses."""
    window = loop_window
    clock, first = launch_first(window, system, monkeypatch, close="Ask")

    def answer(*args):
        first.code = 0
        return QMessageBox.StandardButton.Yes
    monkeypatch.setattr(QMessageBox, "question", answer)
    assert window.test_again()
    run_until(lambda: window.test_loop.state == "failed" or len(system.launches) == 2)
    assert window.test_loop.state == "failed" and "still starting" in window.test_loop.message
    assert len(system.launches) == 1 and ("close", first.pid) not in system.events


@pytest.mark.parametrize("expired", [False, True], ids=["running", "expired"])
def test_launch_gate_with_a_handover_still_running_or_expired(loop_window, system, monkeypatch, app, expired):
    """The launcher exits during F5; detection sees it, so its run is in the
    hand-over. The gate steps that run again right before the launch: a
    hand-over still running refuses it; one that expired after detection
    lets it through."""
    window = loop_window
    clock, first = launch_first(window, system, monkeypatch)
    detect = window.test_loop.detect

    def exits_and_detects(root, **options):
        first.code = 0
        held = detect(root, **options)
        assert window.test_loop._followed and window.test_loop._followed[0].watch.phase == "handover"
        if expired:
            clock.now += 10.5                                  # the bound passes before the gate
        return held
    monkeypatch.setattr(window.test_loop, "detect", exits_and_detects)
    window.test_again()
    if expired:
        assert window.test_loop.state == "running" and len(system.launches) == 2
        assert "no game process appeared" not in window.test_loop.message
    else:
        assert window.test_loop.state == "failed" and "still starting" in window.test_loop.message
        assert "nothing was launched" in window.test_loop.message and len(system.launches) == 1


def test_launch_gate_fails_closed_on_a_listing_error(loop_window, system, monkeypatch, app):
    """One failed listing at the gate refuses the launch with the reason
    (it never reads as no game); the next F5, listing fine, launches."""
    window = loop_window
    remember(window, system.root, close="Always")
    monkeypatch.setattr(TestLoop, "RELAUNCH_DELAY_MS", 200)
    system.run_game(62)
    assert window.test_again()
    run_until(lambda: window.test_loop.state == "waiting")
    system.failing_listings = 1                                # the gate's listing fails
    run_until(lambda: window.test_loop.state in ("failed", "running"))
    assert window.test_loop.state == "failed" and system.launches == []
    assert "synthetic listing failure" in window.test_loop.message
    assert "nothing was launched" in window.test_loop.message
    assert window.test_again()                                 # an empty listing now
    run_until(lambda: len(system.launches) == 1)


def test_failed_watch_with_a_running_launcher_blocks_the_gate(loop_window, system, monkeypatch, app):
    """the launcher's poll fails, so the watch fails while the
    launcher may still run, unlisted. F5's own step and the gate keep that
    run: the launch is refused until the launcher reports its exit, and then
    for the hand-over its game may still appear in (the loop's clock is moved
    by hand: a real-time bound made this pass only when F5 itself was slow)."""
    window = loop_window
    remember(window, system.root, close="Never")
    monkeypatch.setattr(TestLoop, "handover", 10.0)
    clock = window.test_loop.clock = StepClock()
    assert window.test_again()
    run_until(lambda: window.test_loop.state == "running")
    first = system.launches[0][2]
    first.poll = lambda: (_ for _ in ()).throw(OSError("poll failed"))
    run_until(lambda: window.test_loop.state == "failed")
    system.exit(first.pid)                                     # gone, but its poll cannot say so
    window.test_again()
    assert len(system.launches) == 1
    assert "the previous launch could not be tracked" in window.test_loop.message
    assert "nothing was launched" in window.statusBar().currentMessage()
    del first.poll                                             # it reports its exit now
    window.test_again()                                        # its game may still appear: the hand-over
    assert len(system.launches) == 1
    assert "nothing was launched" in window.statusBar().currentMessage()
    clock.now += 10.5                                          # the hand-over bound passes
    assert window.test_again()
    run_until(lambda: len(system.launches) == 2)


def test_gate_runs_after_the_log_snapshot_and_publishes_it_on_launch(loop_window, system, monkeypatch, app):
    """a game that starts while the log folder is read is seen by
    the gate, which now runs after the snapshot; a refused launch leaves the
    Game Log's snapshot as it was."""
    window = loop_window
    remember(window, system.root, close="Never")
    snapshot = testgame.log_snapshot

    def game_starts_meanwhile(folder):
        system.run_game(77)
        return snapshot(folder)
    monkeypatch.setattr(testgame, "log_snapshot", game_starts_meanwhile)
    window.test_again()
    assert system.launches == [] and window.test_loop.state == "failed"
    assert "a game is running under the game folder (process 77)" in window.test_loop.message
    assert window.test_loop.snapshot is None and window.test_loop.log_folder is None
    monkeypatch.setattr(testgame, "log_snapshot", snapshot)
    system.exit(77)
    assert window.test_again()
    run_until(lambda: len(system.launches) == 1)
    assert window.test_loop.snapshot is not None and window.test_loop.log_folder is not None


def test_gate_refuses_a_game_process_it_cannot_classify(loop_window, system, monkeypatch, app):
    """the Ask's detection skips a game-named process Windows will
    not open (it never touches it), but the gate cannot tell it is not a
    running game, so it refuses with the reason."""
    window = loop_window
    remember(window, system.root, close="Always")
    system.run_game(66)
    system.denied.add(66)
    window.test_again()
    assert system.launches == [] and window.test_loop.state == "failed"
    assert "Windows refused access to process 66" in window.test_loop.message
    assert not [e for e in system.events if e[0] in ("close", "terminate")]
    system.denied.clear()
    system.exit(66)
    assert window.test_again()
    run_until(lambda: len(system.launches) == 1)

def test_f5_runs_the_save_gate_on_a_clean_map_with_a_pending_draft(make_window, settings_map, system, app):
    """Review 8: a panel draft on a clean map is committed and saved before
    the install, as Save does; an invalid draft stops F5 with the reason."""
    from tededit import fields
    from tededit.document import MapDocument
    from test_ui_shells import type_pending
    window = make_window()
    assert window.open_map(settings_map[0].path)
    doc = window.document
    remember(window, system.root, close="Never")
    spin = window.settings_dock.editors["camera.pitch"].spins[0]
    type_pending(spin, "75")
    assert not doc.dirty
    assert window.test_again()
    assert not doc.dirty and fields.read_value(doc, "camera.pitch") == pytest.approx(75)
    reopened = MapDocument(installed(system.root))
    assert fields.read_value(reopened, "camera.pitch") == pytest.approx(75)
    run_until(lambda: window.test_loop.state == "running")
    system.launches[0][2].code = 0
    run_until(lambda: window.test_loop.state == "exited")
    # An invalid draft: refused, focused, nothing installed or launched.
    installed(system.root).unlink()
    bad = window.settings_dock.editors["env.cloud_texture"].line
    type_pending(bad, "bad☃")
    assert not window.test_again()
    assert "Test again stopped" in window.statusBar().currentMessage()
    assert not installed(system.root).exists() and len(system.launches) == 1


def test_f5_untitled_read_only_and_failed_saves(loop_window, system, monkeypatch, tmp_path, app):
    """F5 itself: an untitled map asks for a name and is saved; a read-only
    file or a refused save stops it before anything is installed."""
    import stat
    from PySide6.QtWidgets import QFileDialog
    from tededit.document import SaveRefused
    window = loop_window
    remember(window, system.root, close="Never")
    doc = window.document
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(args[1:3]))
    # A refused save.
    doc._apply_plane("heights", slice(2, 4), slice(2, 4), doc.heights[2:4, 2:4] + 50, label="Raise")

    def refuse(**kwargs):
        raise SaveRefused("synthetic", "refused")
    with pytest.MonkeyPatch.context() as only_save:      # never undo the fixture's fakes
        only_save.setattr(doc, "save", refuse)
        assert not window.test_again()
    assert errors and errors[-1][0] == "Save refused"
    assert "not saved" in window.statusBar().currentMessage()
    assert not installed(system.root).exists() and system.launches == []
    # A read-only map file.
    errors.clear()
    os.chmod(doc.path, stat.S_IREAD)
    try:
        assert not window.test_again()
        assert errors and doc.dirty
        assert not installed(system.root).exists() and system.launches == []
    finally:
        os.chmod(doc.path, stat.S_IREAD | stat.S_IWRITE)
    # An untitled map: Save As names it, then the test runs.
    destination = tmp_path / "named.ted"
    doc.path = None
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(destination), ""))
    assert window.test_again()
    assert doc.path == destination and not doc.dirty
    assert installed(system.root).read_bytes() == destination.read_bytes()


def test_poll_errors_end_in_a_reported_state(loop_window, system, monkeypatch, app):
    """Review 9: an error from the launcher's poll or a held handle ends the
    run, reported, with the handles released; nothing is left scheduled."""
    window = loop_window
    remember(window, system.root, close="Never")
    system.on_launch = lambda process: system.run_game(80)
    assert window.test_again()
    run_until(lambda: window.test_loop.state == "running" and window.test_loop.pids == [80])
    held = [h for h in system.held() if h.pid == 80][0]

    def broken():
        raise OSError("poll failed")
    system.launches[0][2].poll = broken
    run_until(lambda: window.test_loop.state == "failed")
    assert "poll failed" in window.test_loop.message and "poll failed" in window.statusBar().currentMessage()
    assert held.released and system.held() == []
    # Its launcher's poll still fails: that launch is unresolved, so the next
    # F5 launches nothing; once the launcher reports its exit it does.
    system.exit(80)
    system.exit(system.launches[0][2].pid)                 # gone, but its poll cannot say so
    system.on_launch = lambda process: system.run_game(81)
    window.test_again()
    assert len(system.launches) == 1 and "could not be tracked" in window.test_loop.message
    del system.launches[0][2].poll
    system.launches[0][2].code = 0
    # A held handle whose wait raises does the same.
    system.on_launch = lambda process: system.run_game(81)
    assert window.test_again()
    run_until(lambda: window.test_loop.pids == [81])
    held = [h for h in system.held() if h.pid == 81][0]
    held.alive = lambda: (_ for _ in ()).throw(OSError("wait failed"))
    run_until(lambda: window.test_loop.state == "failed")
    assert "wait failed" in window.test_loop.message and system.held() == []


def test_log_folder_failures_are_reported_not_empty(loop_window, system, monkeypatch, app):
    """Review 10: a log folder that cannot be read is reported at the launch,
    the exit and Refresh; a missing one is simply empty."""
    window = loop_window
    remember(window, system.root, close="Never")
    panel = show_game_log(window, app)
    real = testgame.log_snapshot

    def refused(folder):
        raise PermissionError("log folder refused")
    monkeypatch.setattr(testgame, "log_snapshot", refused)
    assert window.test_again()
    run_until(lambda: window.test_loop.state == "running")
    assert "could not be read" in window.test_loop.message
    system.launches[-1][2].code = 0
    run_until(lambda: window.test_loop.state == "exited")
    assert "could not be read" in window.test_loop.message
    app.processEvents()
    assert "could not be read" in panel.status.text()
    # A good snapshot, then a failing read at the exit and on Refresh.
    monkeypatch.setattr(testgame, "log_snapshot", real)
    assert window.test_again()
    run_until(lambda: window.test_loop.state == "running")
    with pytest.MonkeyPatch.context() as failing:        # never undo the fixture's fakes
        failing.setattr(testgame, "log_changes", lambda before, folder: refused(folder))
        system.launches[-1][2].code = 0
        run_until(lambda: window.test_loop.state == "exited")
        assert "log folder refused" in window.test_loop.message
        panel.refresh_button.click()
        assert "log folder refused" in panel.status.text()
    # A missing folder is an empty one.
    import shutil
    shutil.rmtree(system.root / "log")
    assert testgame.log_snapshot(system.root / "log") == {}


# The existing Test in Game tests, re-run here unchanged (Ctrl+G).
from test_ui_testgame import (launcher, test_action_shortcut_and_clean_launch, test_cancel_aborts,  # noqa: E402,F401
                              test_dialog_error_stays_rejected, test_dialog_launch_error_and_settings,
                              test_dirty_save_then_launch, test_ends_active_stroke_before_prompt,
                              test_pathless_save_as_then_launch, test_save_failure_aborts)
from test_ui_editor import window  # noqa: E402,F401
