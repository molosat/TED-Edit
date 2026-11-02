"""RT3: the window's idle verifier (tededit.ui.idle_verify) and the writes
that must wait for a verified map.

Real timers drive these (a QEventLoop, not QTest.qWait polling). The
verifier runs a locally staged pair's whole-file check on a worker after
the settle and a quiet spell, never inside a stroke, with a mouse button
held or with a modal dialog open; input restarts its wait; an edit during a
run leaves that run's outcome with its pair and the newer pair is checked
next. A failure is shown and reported once, refuses Save, Test again and
autosave, and Save offers the replay. Quitting runs a pending check before
the unsaved-changes prompt. A fake ``kernel.verify_full`` fails on demand."""
import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import threading
import time

import pytest

pytest.importorskip("PySide6", reason="Offscreen UI tests require PySide6")
from PySide6.QtCore import QEvent, QEventLoop, QThreadPool, QTimer, Qt
from PySide6.QtWidgets import QAbstractButton, QApplication, QDialog, QLabel, QMessageBox

from tededit import collector, kernel, testgame, verify
from tededit.ui import idle_verify, main_window
from test_realtime_verify import Verifications
from test_ui_idle_sweep import key, open_objects, run_for
from test_ui_shells import app, fake_3d, make_window, object_map  # noqa: F401
from test_ui_test_again import SLOT, FakeSystem, installed, remember, system  # noqa: F401

IDLE = 150


@pytest.fixture
def checks(monkeypatch):
    """Short waits and the recording fake; the thread pool drained after."""
    monkeypatch.setattr(collector, "SWEEP_MS", 50)
    monkeypatch.setattr(collector, "SETTLE_MS", 50)
    monkeypatch.setattr(idle_verify.IdleVerifier, "IDLE_MS", IDLE)
    fake = Verifications(kernel.verify_full)
    monkeypatch.setattr(kernel, "verify_full", fake)
    yield fake
    QThreadPool.globalInstance().waitForDone(5000)


def run_until(condition, timeout=5000):
    loop, timer, deadline = QEventLoop(), QTimer(), QTimer()
    timer.timeout.connect(lambda: condition() and loop.quit())
    deadline.setSingleShot(True)
    deadline.timeout.connect(loop.quit)
    timer.start(5)
    deadline.start(timeout)
    loop.exec()
    timer.stop()
    return condition()


def edited_window(make_window, app, object_map):
    window = make_window()
    doc = open_objects(window, app, object_map)
    run_for(200)                                     # the opening settle
    window.edited_at = time.monotonic()
    doc.move_object(11, 30, 20)
    assert doc.verification == verify.PENDING
    return window, doc


def test_the_check_runs_on_a_worker_after_the_settle_and_a_quiet_spell(make_window, app, object_map, checks):
    window, doc = edited_window(make_window, app, object_map)
    edited = window.edited_at
    check = doc.verification_check
    assert run_until(lambda: window.idle_verifier.runs == 1)
    assert doc.verification == verify.VERIFIED and check.state == verify.VERIFIED
    assert checks.calls == [(check.data, checks.calls[0][1])]
    assert checks.threads[0] is not threading.main_thread()
    assert time.monotonic() - edited >= (collector.SETTLE_MS + IDLE) / 1000
    run_for(2 * IDLE)
    assert window.idle_verifier.runs == 1 and not window.idle_verifier.waiting   # nothing owed


def _held_off(window, doc, checks, hold, release):
    """``hold`` keeps the user busy across several idle waits: no check
    starts; after ``release`` it runs within a wait."""
    hold()
    run_for(collector.SETTLE_MS + 4 * IDLE)
    assert not checks.calls and doc.verification == verify.PENDING
    released = time.monotonic()
    release()
    assert run_until(lambda: window.idle_verifier.runs == 1)
    assert doc.verification == verify.VERIFIED
    return time.monotonic() - released


def test_no_check_starts_inside_a_stroke(make_window, app, object_map, checks):
    window, doc = edited_window(make_window, app, object_map)
    _held_off(window, doc, checks, lambda: doc.begin_stroke("Held"), doc.end_stroke)


def test_no_check_starts_with_a_mouse_button_held(make_window, app, object_map, checks, monkeypatch):
    """A drag in either view holds a button for its whole length."""
    window, doc = edited_window(make_window, app, object_map)
    held = {"buttons": Qt.MouseButton.LeftButton}
    monkeypatch.setattr(QApplication, "mouseButtons", staticmethod(lambda: held["buttons"]))
    _held_off(window, doc, checks, lambda: None,
              lambda: held.update(buttons=Qt.MouseButton.NoButton))


def test_no_check_starts_with_a_modal_dialog_open(make_window, app, object_map, checks):
    window, doc = edited_window(make_window, app, object_map)
    dialog = QDialog(window)
    dialog.setModal(True)
    _held_off(window, doc, checks, dialog.show, dialog.close)
    dialog.deleteLater()


def test_no_check_starts_inside_a_dialog_exec(make_window, app, object_map, checks):
    """QDialog.exec's nested loop runs the window's timers."""
    window, doc = edited_window(make_window, app, object_map)
    dialog = QDialog(window)
    QTimer.singleShot(collector.SETTLE_MS + 4 * IDLE, dialog.accept)
    dialog.exec()
    assert not checks.calls
    assert run_until(lambda: window.idle_verifier.runs == 1)
    dialog.deleteLater()


def test_input_restarts_the_wait(make_window, app, object_map, checks):
    window, doc = edited_window(make_window, app, object_map)
    typing = QTimer()
    typing.timeout.connect(lambda: QApplication.sendEvent(window, key(Qt.Key.Key_Shift)))
    typing.start(IDLE // 3)
    run_for(collector.SETTLE_MS + 5 * IDLE)
    typing.stop()
    assert not checks.calls
    assert run_until(lambda: window.idle_verifier.runs == 1)


def test_an_edit_during_a_run_leaves_its_outcome_with_its_pair(make_window, app, object_map, checks, monkeypatch):
    window, doc = edited_window(make_window, app, object_map)
    first = doc.verification_check
    gate, entered = threading.Event(), threading.Event()
    real = checks.real

    def slow(after, tree, **kwargs):
        entered.set()
        gate.wait(5)
        return real(after, tree, **kwargs)
    checks.real = slow
    assert run_until(entered.is_set)
    assert window.idle_verifier.running
    doc.move_object(11, 40, 20)                      # while the worker checks the first pair
    second = doc.verification_check
    assert second is not first and second.state == verify.PENDING
    run_for(collector.SETTLE_MS + 2 * IDLE)          # its settle passes while the first run holds
    assert len(checks.calls) == 1 and window.idle_verifier.running
    checks.real = real
    gate.set()
    assert run_until(lambda: window.idle_verifier.runs == 2, timeout=4 * IDLE)   # re-armed by the run's end
    assert first.state == second.state == verify.VERIFIED
    assert [call[0] for call in checks.calls] == [first.data, second.data]
    assert doc.undo() and doc.verification == verify.VERIFIED


def test_a_failure_is_shown_and_reported_once(make_window, app, object_map, checks):
    window, doc = edited_window(make_window, app, object_map)
    reports = []
    window.controllers.session_controller.status.connect(lambda level, text: reports.append((level, text)))
    checks.fail_all = True
    assert run_until(lambda: window.idle_verifier.runs == 1)
    assert doc.verification == verify.FAILED
    assert window.verification_status.isVisible()
    assert [level for level, _ in reports] == ["error"] and "Map check failed" in reports[0][1]
    assert "Map check failed" in window.statusBar().currentMessage()
    window.document.move_object(12, 70, 70)          # still failed: no new report
    run_for(collector.SETTLE_MS + 3 * IDLE)
    assert len(reports) == 1 and doc.verification == verify.FAILED
    assert doc.undo() and doc.undo() and doc.verification == verify.VERIFIED
    window.flush_chrome()                            # the indicator follows at the chrome turn
    assert not window.verification_status.isVisible()


def test_an_error_escaping_the_check_fails_closed_and_is_not_retried(make_window, app, object_map, checks,
                                                                     monkeypatch):
    window, doc = edited_window(make_window, app, object_map)
    reports = []
    window.controllers.session_controller.status.connect(lambda level, text: reports.append((level, text)))
    calls = []

    def broken(check, **kwargs):
        calls.append(check)
        raise RuntimeError("worker crashed")
    monkeypatch.setattr(verify.PreviewCheck, "ensure", broken)
    assert run_until(lambda: window.idle_verifier.runs == 1)
    check = doc.verification_check
    assert check.state == verify.FAILED and "worker crashed" in check.error and not check.verified
    assert window.verification_status.isVisible()
    assert [level for level, _ in reports] == ["error"]
    run_for(collector.SETTLE_MS + 4 * IDLE)          # failed is final: no retry loop
    assert len(calls) == 1 and window.idle_verifier.runs == 1 and not window.idle_verifier.waiting


def _indicator(window):
    """The visible "Unverified" indicator of the window, or None."""
    shown = [widget for kind in (QLabel, QAbstractButton) for widget in window.findChildren(kind)
             if widget.text().startswith("Unverified") and widget.isVisible()]
    assert len(shown) <= 1
    return shown[0] if shown else None


@pytest.mark.parametrize("shell", ["legacy", "modern"])
def test_the_unverified_indicator_stays_visible_and_offers_the_replay(make_window, app, object_map, checks,
                                                                      monkeypatch, shell):
    """Persistent in both shells: Modern hides the status bar that carries
    Legacy's, so it shows its own in the context bar. Status messages and
    toasts do not hide it; a switch of shell keeps it; it offers the replay."""
    window, doc = edited_window(make_window, app, object_map)
    if shell == "modern":
        window._replace_shell("modern")
    checks.fail_all = True
    assert run_until(lambda: window.idle_verifier.runs == 1)
    app.processEvents()
    assert doc.verification == verify.FAILED and _indicator(window) is not None
    window.statusBar().showMessage("Something else", 50)
    window.controllers.session_controller.report("info", "Another toast")
    run_for(300)
    assert _indicator(window) is not None
    other = "legacy" if shell == "modern" else "modern"
    window._replace_shell(other)
    app.processEvents()
    assert _indicator(window) is not None
    window._replace_shell(shell)
    app.processEvents()
    assert _indicator(window) is not None
    asked = []

    def question(parent, title, text, *args):
        asked.append(text)
        return QMessageBox.StandardButton.Yes
    monkeypatch.setattr(QMessageBox, "question", question)
    checks.fail_all = False
    indicator = _indicator(window)
    assert isinstance(indicator, QAbstractButton), "the replay is reachable from the indicator"
    indicator.click()
    assert len(asked) == 1 and "replay" in asked[0].lower()
    app.processEvents()
    assert doc.verification == verify.VERIFIED and _indicator(window) is None


@pytest.mark.parametrize("answer", ["replay", "cancel"])
def test_save_refuses_a_failed_map_and_offers_the_replay(make_window, app, object_map, checks, monkeypatch, answer):
    window, doc = edited_window(make_window, app, object_map)
    before = doc.path.read_bytes()
    checks.fail_all = True
    asked = []

    def question(parent, title, text, *args):
        asked.append(text)
        return QMessageBox.StandardButton.Yes if answer == "replay" else QMessageBox.StandardButton.Cancel
    monkeypatch.setattr(QMessageBox, "question", question)
    assert window.save_map() is False                # the check runs here, synchronously
    assert len(asked) == 1 and "replay" in asked[0].lower()
    assert doc.path.read_bytes() == before
    checks.fail_all = False
    if answer == "cancel":
        assert doc.verification == verify.FAILED and window.verification_status.isVisible()
        return
    assert doc.verification == verify.VERIFIED and not window.verification_status.isVisible()
    assert window.save_map()
    with kernel.full_verification():
        expected = kernel.stage_operations(before, doc.pending_operations)
    assert doc.path.read_bytes() == expected


def test_test_again_installs_nothing_from_a_failed_map(make_window, app, object_map, checks, system, monkeypatch):
    window, doc = edited_window(make_window, app, object_map)
    remember(window, system.root, slot=SLOT)
    monkeypatch.setattr(window, "_test_again_settings",
                        lambda _doc: ((system.root, system.root / "Mods/Test", SLOT, True), ""))
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Cancel)
    installs = []
    monkeypatch.setattr(testgame, "install_test_map", lambda *a: installs.append(a))
    checks.fail_all = True
    assert not window.test_again()
    assert not installs and doc.verification == verify.FAILED
    assert "not saved" in window.statusBar().currentMessage()


def test_autosave_refuses_a_failed_map(make_window, app, object_map, checks):
    window, doc = edited_window(make_window, app, object_map)
    checks.fail_all = True
    window.idle_verifier.stop_wait()
    assert window.autosave_now()                     # the check runs on the autosave worker
    assert run_until(lambda: window._autosave_task is None)
    assert not window.autosave.exists()
    assert doc.verification == verify.FAILED and window.verification_status.isVisible()
    assert "unverified-edit" in window.statusBar().currentMessage()


@pytest.mark.parametrize("fails", [False, True])
def test_quit_checks_a_pending_map_before_the_unsaved_prompt(make_window, app, object_map, checks, monkeypatch, fails):
    window, doc = edited_window(make_window, app, object_map)
    window.idle_verifier.stop_wait()
    before = doc.path.read_bytes()
    checks.fail_all = fails
    prompts = []

    def question(parent, title, text, *args):
        prompts.append((title, doc.verification))
        if title == "Unsaved map changes":
            return QMessageBox.StandardButton.Save
        return QMessageBox.StandardButton.Cancel     # the replay offer
    monkeypatch.setattr(QMessageBox, "question", question)
    window.close()
    expected = verify.FAILED if fails else verify.VERIFIED
    assert prompts[0] == ("Unsaved map changes", expected)
    if fails:
        assert window.isVisible() and doc.path.read_bytes() == before      # nothing saved, still open
        assert prompts[1][0] == "Map check failed"
    else:
        assert not window.isVisible() and doc.path.read_bytes() != before


def test_a_window_torn_down_mid_check_restores_the_switch_interval(make_window, app, object_map, checks):
    """The test ends with a run watched: make_window's teardown releases it
    as a close does (idle_verifier.detach), or the conftest's
    no_watched_run_outlives_its_test fails this test."""
    window, doc = edited_window(make_window, app, object_map)
    entered, real = threading.Event(), checks.real

    def slow(after, tree, **kwargs):
        entered.set()
        time.sleep(0.3)                              # still running when the test returns
        return real(after, tree, **kwargs)
    checks.real = slow
    assert run_until(entered.is_set)
    assert window.idle_verifier.running and idle_verify._switch[0] == 1
