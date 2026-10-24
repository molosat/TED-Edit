"""RT5 in the window: a length-changing edit (object delete, placement or
duplicate, zone paint or erase, track point add or delete) staged locally
owes its whole-file check like a move does. The idle verifier runs it; a
failure refuses Save (which offers the replay), autosave, Test again and
the save at quit. Skipped on a kernel that stages these edits on its full
path (they are verified at staging there; tests/test_realtime_length_changes.py
covers that kernel)."""
import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import time

import pytest

pytest.importorskip("PySide6", reason="Offscreen UI tests require PySide6")
from PySide6.QtWidgets import QMessageBox

from tededit import kernel, testgame, verify
from test_realtime_length_changes import EDITS, needs_rt5, zone_map  # noqa: F401  (fixture)
from test_settings import settings_map  # noqa: F401  (fixture)
from test_ui_idle_sweep import open_objects, run_for
from test_ui_realtime_verify import checks, run_until  # noqa: F401  (fixture)
from test_ui_shells import app, fake_3d, make_window, object_map  # noqa: F401
from test_ui_test_again import SLOT, FakeSystem, installed, remember, system  # noqa: F401

pytestmark = needs_rt5


@pytest.fixture(params=sorted(EDITS))
def edited(request, make_window, app, checks):
    """A window showing a saved map with one length-changing edit, pending."""
    fixture, apply = EDITS[request.param]
    window = make_window()
    if fixture == "object_map":
        doc = open_objects(window, app, request.getfixturevalue("object_map"))
    else:
        assert window.open_map(request.getfixturevalue(fixture)[0].path)
        app.processEvents()
        doc = window.document
    run_for(200)                                     # the opening settle
    window.edited_at = time.monotonic()
    apply(doc)
    assert doc.verification == verify.PENDING and doc.verification_check.tree is not None, request.param
    return window, doc


def test_the_idle_verifier_checks_a_length_change(edited, checks):
    window, doc = edited
    check = doc.verification_check
    assert run_until(lambda: window.idle_verifier.runs == 1)
    assert doc.verification == verify.VERIFIED and [after for after, _ in checks.calls] == [check.data]


@pytest.mark.parametrize("answer", ["replay", "cancel"])
def test_save_refuses_a_failed_length_change_and_offers_the_replay(edited, checks, monkeypatch, answer):
    window, doc = edited
    before = doc.path.read_bytes()
    window.idle_verifier.stop_wait()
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


def test_autosave_refuses_a_failed_length_change(edited, checks):
    window, doc = edited
    checks.fail_all = True
    window.idle_verifier.stop_wait()
    assert window.autosave_now()                     # the check runs on the autosave worker
    assert run_until(lambda: window._autosave_task is None)
    assert not window.autosave.exists()
    assert doc.verification == verify.FAILED and window.verification_status.isVisible()


def test_test_again_installs_nothing_from_a_failed_length_change(edited, checks, system, monkeypatch):
    window, doc = edited
    window.idle_verifier.stop_wait()
    remember(window, system.root, slot=SLOT)
    monkeypatch.setattr(window, "_test_again_settings",
                        lambda _doc: ((system.root, system.root / "Mods/Test", SLOT, True), ""))
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Cancel)
    installs = []
    monkeypatch.setattr(testgame, "install_test_map", lambda *a: installs.append(a))
    checks.fail_all = True
    assert not window.test_again()
    assert not installs and doc.verification == verify.FAILED


def test_quit_saves_nothing_from_a_failed_length_change(edited, checks, monkeypatch):
    window, doc = edited
    window.idle_verifier.stop_wait()
    before = doc.path.read_bytes()
    checks.fail_all = True
    prompts = []

    def question(parent, title, text, *args):
        prompts.append((title, doc.verification))
        if title == "Unsaved map changes":
            return QMessageBox.StandardButton.Save
        return QMessageBox.StandardButton.Cancel     # the replay offer
    monkeypatch.setattr(QMessageBox, "question", question)
    window.close()
    assert prompts[0] == ("Unsaved map changes", verify.FAILED)
    assert window.isVisible() and doc.path.read_bytes() == before      # nothing saved, still open
    assert prompts[1][0] == "Map check failed"
