"""The script controller (Phase 8 X12, M12 Decision 7) in both shells: console
and macro runs as one "Script" entry or nothing, the output log, the
selection and view a run sees, the refusals, the snippet commands, the time
limit, and the batch job's lifecycle (rows from the current job only, the
inputs taken before the Overwrite confirmation, the close that cancels and
joins and kills). Batch tests run the job inline or on a thread through the
controller's explicit ``batch_run`` seam, except the close and replacement
tests, which run real worker processes; the poll slot is called directly,
never through QTest.qWait."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import json
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QMenu, QPushButton

from tededit import batch, scripting, snippets
from tededit.controllers import scripting as sc
from tededit.controllers.base import Prompts
from tededit.object_layers import UserLayer
from tededit.ui.shells.right_panel import tool_commands
from editing_helpers import app, fake_3d, make_window  # noqa: F401
from generator_helpers import doc_state
from script_helpers import HIDDEN_ID, LOCKED_ID, batch_maps, script_map, sha
from test_ui_interface_switch import switch
from test_ui_objects_2d import event
from test_ui_shaping import shell  # noqa: F401

LIFT = "write_plane('heights', doc.heights + 1)"
FREE_ID = 11


def open_rig(make_window, app, shell, doc):
    window = make_window()
    window.controllers.prompts = Prompts()
    window.show_document(doc)
    window.view_host.show_workspace("2d")
    app.processEvents()
    if shell == "modern":
        assert switch(window, app, "modern") == (True, "")
    window.view.fit()
    app.processEvents()
    hub = window.controllers
    statuses = []
    for controller in hub.all():
        controller.status.connect(lambda level, text: statuses.append((level, text)))
    assert hub.session_controller.set("tool", "Select")
    return SimpleNamespace(window=window, doc=doc, hub=hub, ctrl=hub.scripting, statuses=statuses, app=app,
                           shell=shell, prompts=hub.prompts)


@pytest.fixture
def rig(make_window, app, shell, tmp_path):
    rig = open_rig(make_window, app, shell, script_map(folder(tmp_path / "map")))
    rig.tmp_path = tmp_path
    return rig


def folder(path):
    path.mkdir(parents=True, exist_ok=True)
    return path


def raster(rig):
    return rig.window.view._raster.pixmap().toImage()


def save_library(*items):
    """Write the user library's snippets.json directly (as another process would)."""
    path = snippets.path_of()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"format": 1, "snippets": [{"name": name, "code": code} for name, code in items]}
    path.write_text(json.dumps(data), encoding="utf-8", newline="\n")
    return path


def spy(signal):
    found = []
    signal.connect(lambda *args: found.append(args))
    return found


# -- console runs ----------------------------------------------------------------------------

def test_console_run_is_one_entry(rig):
    doc, ctrl, window = rig.doc, rig.ctrl, rig.window
    before = doc_state(doc)
    image = raster(rig)
    result = ctrl.run_console(LIFT)
    assert result.ok and result.changed
    assert doc.history.labels == ("Script",)
    rig.app.processEvents()
    after = raster(rig)
    assert after != image
    assert any(after.pixelColor(x, y) != image.pixelColor(x, y)
               for x in range(after.width()) for y in range(after.height()))
    assert ("info", "Script done: one undo entry") in rig.statuses
    assert ">>> <console> (" in ctrl.output_text()
    window._update_actions()
    undo = window.command_actions["edit.undo"]
    assert undo.isEnabled()
    undo.trigger()
    rig.app.processEvents()
    assert doc_state(doc) == before



@pytest.mark.parametrize("code", [LIFT, LIFT + "\nraise ValueError('broken')"], ids=["commits", "raises"])
def test_history_consumers_hear_of_a_run_after_it(rig, code):
    """Ruling R23: history notifications are held for the whole run and
    sent once after it, after a commit and after an abandon, so the
    history consumers (checkpoints, generators, the window's Undo/Redo,
    the history tab) see the stacks as the run left them, never mid-run."""
    doc, session = rig.doc, rig.hub.session
    heard = []
    session.history_changed.connect(
        lambda kind, changed: heard.append((kind, changed is doc, doc.script_running, doc.history.labels)))
    result = rig.ctrl.run_console(code)
    assert result.ok == (code == LIFT)
    labels = ("Script",) if result.ok else ()
    assert heard == [("map", True, False, labels)]
    rig.app.processEvents()
    assert rig.window.undo_action.text() == rig.hub.session_controller.undo_text()
    assert ("Script" in rig.window.undo_action.text()) == result.ok

def test_console_error_changes_nothing(rig):
    """Review Focus 1: a script that moves an object, then raises, leaves the
    document and its history as they were; the log holds the traceback."""
    doc, ctrl = rig.doc, rig.ctrl
    before, entries = doc_state(doc), doc.history.entries()
    position = doc.object(FREE_ID).position
    code = "doc.move_objects({11: (80.0, 80.0)})\nraise ValueError('broken')\n"
    result = ctrl.run_console(code)
    assert not result.ok
    assert doc_state(doc) == before and doc.history.entries() == entries
    assert doc.object(FREE_ID).position == position and not doc.script_running
    log = ctrl.output_text()
    assert "Traceback" in log and 'File "<console>", line 2' in log and "ValueError: broken" in log
    assert ("error", "Script failed: ValueError: broken; nothing changed") in rig.statuses


def test_selection_and_view_in_scope(rig):
    doc, ctrl, hub = rig.doc, rig.ctrl, rig.hub
    # Show the hidden layer, so two objects can be selected.
    shown = (UserLayer("Locked", (LOCKED_ID,), locked=True), UserLayer("Hidden", (HIDDEN_ID,), hidden=False))
    doc.set_sidecar(replace(doc.sidecar, layers=shown), label="Show")
    rig.app.processEvents()
    hub.objects.select([FREE_ID, HIDDEN_ID])
    assert hub.objects.selected_ids() == (FREE_ID, HIDDEN_ID)
    result = ctrl.run_console("print(selection, view.tool)")
    assert result.ok and result.output == f"({FREE_ID}, {HIDDEN_ID}) Select\n"
    assert f"({FREE_ID}, {HIDDEN_ID}) Select" in ctrl.output_text()
    hidden = (UserLayer("Locked", (LOCKED_ID,), locked=True), UserLayer("Hidden", (HIDDEN_ID,), hidden=True))
    doc.set_sidecar(replace(doc.sidecar, layers=hidden), label="Hide")
    rig.app.processEvents()
    rig.statuses.clear()
    labels = doc.history.labels
    result = ctrl.run_console(f"select([{FREE_ID}, {LOCKED_ID}, {HIDDEN_ID}])")
    assert result.ok and not result.changed and doc.history.labels == labels
    assert hub.objects.selected_ids() == (FREE_ID,)
    assert ("warning", "2 objects not selected (locked, hidden or missing)") in rig.statuses
    rig.statuses.clear()
    result = ctrl.run_console(f"select([{FREE_ID}, {LOCKED_ID}])")
    assert result.ok and ("warning", "1 object not selected (locked, hidden or missing)") in rig.statuses



@pytest.mark.parametrize("error", [AttributeError, RuntimeError, TypeError, ValueError, IndexError])
def test_a_view_that_cannot_answer_is_none(rig, monkeypatch, error):
    """M12 deferred minor: the view centre is None when the host's view
    cannot answer (none yet, already deleted, a malformed point)."""
    def broken():
        raise error("no view")
    monkeypatch.setattr(rig.window, "view_centre_world", broken)
    result = rig.ctrl.run_console("print(view.centre)")
    assert result.ok and result.output == "None\n"


def test_a_bug_in_the_view_centre_is_not_swallowed(rig, monkeypatch):
    """M12 deferred minor: ``_view`` catches only the errors of a view that
    cannot answer; any other error is a bug and is raised, before the run
    starts (no history entry)."""
    def broken():
        raise ZeroDivisionError("bug")
    monkeypatch.setattr(rig.window, "view_centre_world", broken)
    with pytest.raises(ZeroDivisionError):
        rig.ctrl.run_console(LIFT)
    assert rig.doc.history.labels == ()

def stroke_open(rig):
    """A Raise press through the 2D view, not released."""
    assert rig.hub.session_controller.set("tool", "Raise")
    rig.hub.height.set("strength", 5.0)
    event((rig.window, rig.doc, rig.hub, rig.window.view), QMouseEvent.Type.MouseButtonPress, 100.0, 100.0)
    rig.app.processEvents()
    assert rig.doc.history.stroke is not None
    return "Finish the stroke first"


def reentrant(rig, monkeypatch):
    """run_console made from inside a run in progress."""
    real = scripting.run
    inner = []

    def nested(*args, **kw):
        inner.append(rig.ctrl.run_console("print('inner')"))
        return real(*args, **kw)
    monkeypatch.setattr(scripting, "run", nested)
    rig.inner = inner
    return "A script is already running"


@pytest.mark.parametrize("case", ["stroke", "reentrant"])
def test_refusals(rig, monkeypatch, case):
    ctrl = rig.ctrl
    if case == "stroke":
        expected = stroke_open(rig)
    else:
        expected = reentrant(rig, monkeypatch)
    calls = []
    current = scripting.run

    def counted(*args, **kw):
        calls.append(kw.get("filename"))
        return current(*args, **kw)
    monkeypatch.setattr(scripting, "run", counted)
    before = doc_state(rig.doc)
    rig.statuses.clear()
    result = ctrl.run_console(LIFT)
    if case == "stroke":
        assert result is None and calls == []
        assert doc_state(rig.doc) == before and rig.doc.history.stroke is not None
        assert ("warning", expected) in rig.statuses
        assert "Script" not in rig.doc.history.labels
    else:
        # The outer run ran once; the inner call ran nothing.
        assert calls == ["<console>"] and rig.inner == [None]
        assert ("warning", expected) in rig.statuses
        assert result.ok and rig.doc.history.labels == ("Script",)
        assert "inner" not in ctrl.output_text()


# -- macros and snippets ------------------------------------------------------------------------

def test_macro_run_and_failure_opens_the_console(rig, monkeypatch):
    ctrl, doc = rig.ctrl, rig.doc
    save_library(("Lift", LIFT), ("Boom", "x = 1\nraise ValueError('boom')\n"))
    opened = []
    monkeypatch.setattr(rig.window, "show_console", lambda: opened.append(True))
    result = ctrl.run_snippet("Lift")
    assert result.ok and doc.history.labels == ("Script",) and opened == []
    assert ">>> <snippet Lift>" in ctrl.output_text()
    before = doc_state(doc)
    result = ctrl.run_snippet("Boom")
    assert not result.ok and opened == [True]
    assert doc_state(doc) == before
    log = ctrl.output_text()
    assert 'File "<snippet Boom>", line 2' in log and "ValueError: boom" in log


def test_snippet_commands(rig):
    """Review Focus 4: save, replace, load and delete through prompts; an
    unreadable library reports its reason, changes nothing and blocks no
    console run; another process's write is seen by the next read."""
    ctrl, prompts = rig.ctrl, rig.prompts
    changed = spy(ctrl.library_changed)
    path = snippets.path_of()
    prompts.answers[:] = ["  Lift  "]
    assert ctrl.save_snippet(LIFT)
    assert ctrl.snippets().names() == ("Lift",) and len(changed) == 1
    assert ("text", "Save snippet", "Snippet name") in prompts.asked
    prompts.answers[:] = ["lift", "Replace"]
    assert ctrl.save_snippet("print(2)")
    # One snippet, under the name as typed (names compare ignoring case).
    assert ctrl.snippets().names() == ("lift",) and ctrl.snippets().get("Lift").code == "print(2)"
    assert ("ask", "Save snippet", "Replace the snippet Lift?") in prompts.asked
    prompts.answers[:] = ["Lift", "Cancel"]
    assert not ctrl.save_snippet("print(3)")
    assert ctrl.snippet_code("LIFT") == "print(2)"
    prompts.answers[:] = [""]
    assert not ctrl.save_snippet("print(4)")
    assert ("warning", sc.NO_NAME) in rig.statuses
    prompts.answers[:] = ["Delete"]
    assert ctrl.delete_snippet("Lift")
    assert ctrl.snippets().names() == () and json.loads(path.read_text("utf-8"))["snippets"] == []
    # An unreadable library.
    path.write_bytes(b"{not json")
    rig.statuses.clear()
    library = ctrl.snippets()
    assert not library.writable and library.reason
    assert ("warning", library.reason) in rig.statuses
    prompts.answers[:] = ["Other"]
    assert not ctrl.save_snippet("print(5)")
    prompts.answers[:] = []
    assert path.read_bytes() == b"{not json"
    result = ctrl.run_console(LIFT)
    assert result.ok and rig.doc.history.labels == ("Script",)
    # Another process's write.
    save_library(("Other", "print('other')"))
    assert ctrl.snippets().names() == ("Other",) and ctrl.snippets().writable


def test_snippet_signature_error_is_a_read_error(rig, monkeypatch):
    """A stat that fails with anything but "missing" is held as a read error."""
    ctrl = rig.ctrl
    save_library(("Lift", LIFT))
    assert ctrl.snippets().names() == ("Lift",)

    def denied(path=None):
        raise PermissionError("denied")
    monkeypatch.setattr(snippets, "signature", denied)
    library = ctrl.snippets()
    assert not library.writable and library.reason and library.names() == ()
    rig.prompts.answers[:] = ["New"]
    assert not ctrl.save_snippet("print(1)")
    assert json.loads(snippets.path_of().read_text("utf-8"))["snippets"] == [{"name": "Lift", "code": LIFT}]


# -- the time limit --------------------------------------------------------------------------------

def test_time_limit_persists_strictly(make_window, app, monkeypatch):
    reports = []
    real = sc.ScriptController.report

    def report(self, level, text):
        reports.append((level, text))
        return real(self, level, text)
    monkeypatch.setattr(sc.ScriptController, "report", report)
    window = make_window()
    ctrl = window.controllers.scripting
    limits = spy(ctrl.limit_changed)
    assert ctrl.time_limit() == scripting.DEFAULT_LIMIT_S
    assert ctrl.set_time_limit(12) and ctrl.time_limit() == 12 and limits == [(12,)]
    assert str(window.settings.value(sc.SETTINGS_KEY)) == "12"
    assert make_window().controllers.scripting.time_limit() == 12
    app.processEvents()
    assert reports == []
    for bad in (0, 3601, 2.5, True, "12"):
        assert not ctrl.set_time_limit(bad)
    assert ctrl.time_limit() == 12 and str(window.settings.value(sc.SETTINGS_KEY)) == "12"
    for text in ("abc", "0", "3601", "1.5", "-4", ""):
        window.settings.setValue(sc.SETTINGS_KEY, text)
        reports.clear()
        fresh = make_window()
        app.processEvents()
        assert fresh.controllers.scripting.time_limit() == scripting.DEFAULT_LIMIT_S, text
        assert reports == [("warning", sc.UNREADABLE_LIMIT.format(default=scripting.DEFAULT_LIMIT_S))], text


# -- batch -------------------------------------------------------------------------------------------

def held_start(monkeypatch):
    """BatchJob.start does nothing: the test runs the job inline itself."""
    monkeypatch.setattr(batch.BatchJob, "start", lambda self: None)


def test_batch_lifecycle(rig, monkeypatch, make_window):
    """Review Focus 5: the batch keeps running across a map switch, a shell
    switch and a theme switch; its rows stay; the window's map is untouched."""
    ctrl, window, app = rig.ctrl, rig.window, rig.app
    maps = batch_maps(rig.tmp_path, 4)
    sources = {path: sha(path) for path in maps}
    out = rig.tmp_path / "out"
    out.mkdir()
    save_library(("Lift", LIFT))
    before = doc_state(rig.doc)
    other = script_map(folder(rig.tmp_path / "other"))
    progress, changed = spy(ctrl.batch_progress), spy(ctrl.batch_changed)
    seen = []

    def map_switch():
        window.show_document(other)
        app.processEvents()

    def shell_switch():
        assert switch(window, app, "legacy" if rig.shell == "modern" else "modern") == (True, "")

    def theme_switch():
        assert rig.hub.session_controller.set("theme", "light")
        app.processEvents()

    actions = [map_switch, shell_switch, theme_switch, lambda: None]
    real = batch.run_map

    def stepped(target, inputs, job):
        row = real(target, inputs, job)
        ctrl._poll_batch()
        seen.append((len(ctrl.batch_rows()), ctrl.batch_running()))
        actions[target.index]()
        assert ctrl._job is job and ctrl.batch_running()
        return row
    monkeypatch.setattr(ctrl, "batch_run", stepped)
    held_start(monkeypatch)
    assert ctrl.start_batch(list(maps), batch.snippet_source("Lift"), str(out), False)
    job = ctrl._job
    assert progress[-1] == (0, 4) and ctrl._poll_timer.isActive() and ctrl.batch_running()
    job.run_inline()
    assert seen == [(0, True), (1, True), (2, True), (3, True)]
    ctrl._poll_batch()
    assert not ctrl._poll_timer.isActive() and not ctrl.batch_running()
    assert [row.status for row in ctrl.batch_rows()] == ["written"] * 4
    assert [row.index for row in ctrl.batch_rows()] == [0, 1, 2, 3]
    assert progress[-1] == (4, 4)
    counts = [args for args in progress if args != (0, 4)]
    assert sorted(set(counts)) == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert len(changed) >= 5        # the new job, then each row count
    assert ("info", "Batch done: 4 written, 0 unchanged, 0 failed") in rig.statuses
    assert doc_state(rig.doc) == before
    assert all(sha(path) == digest for path, digest in sources.items())
    assert sorted(p.name for p in out.iterdir() if p.suffix == ".ted") == ["m0.ted", "m1.ted", "m2.ted", "m3.ted"]


def test_a_new_batch_drops_the_old_rows(rig, monkeypatch):
    """Stale results: a replaced job's late rows never reach batch_rows()."""
    ctrl = rig.ctrl
    first_maps, second_maps = batch_maps(rig.tmp_path / "a", 2), batch_maps(rig.tmp_path / "b", 3)
    first_dir, second_dir = first_maps[0].parent, second_maps[0].parent
    out1, out2 = rig.tmp_path / "out1", rig.tmp_path / "out2"
    out1.mkdir()
    out2.mkdir()
    release = threading.Event()
    real = batch.run_map

    def held(target, inputs, job):
        if inputs.code.startswith("# first"):
            assert release.wait(10)
        return real(target, inputs, job)
    monkeypatch.setattr(ctrl, "batch_run", held)
    shown = []
    ctrl.batch_changed.connect(lambda: shown.append(ctrl.batch_rows()))
    ctrl.console_text = "# first\n" + LIFT
    assert ctrl.start_batch(first_maps, batch.CONSOLE_SOURCE, out1, False)
    first = ctrl._job
    ctrl.console_text = "# second\n" + LIFT
    assert ctrl.start_batch(second_maps, batch.CONSOLE_SOURCE, out2, False)
    second = ctrl._job
    assert second is not first and ctrl.batch_rows() == ()
    ctrl._poll_batch()
    assert ctrl.batch_rows() == ()
    release.set()                   # R10 (b): the new worker waits for the old one
    assert second.join(20) and second.finished
    assert first.join(20) and first.finished
    assert first.rows()             # the late rows exist ...
    ctrl._poll_batch()
    rows = ctrl.batch_rows()        # ... and are never shown
    assert [row.source.parent for row in rows] == [second_dir] * 3
    assert all(row.source.parent != first_dir for shown_rows in shown for row in shown_rows)
    assert [row.status for row in rows] == ["written"] * 3
    assert not ctrl._poll_timer.isActive()


def test_overwrite_confirms_with_inputs_taken_first(rig, monkeypatch):
    ctrl, prompts = rig.ctrl, rig.prompts
    maps = list(batch_maps(rig.tmp_path, 3))
    originals = tuple(path.resolve() for path in maps)
    ctrl.console_text = LIFT
    held_start(monkeypatch)
    prompts.answers[:] = ["No"]
    assert not ctrl.start_batch(maps, batch.CONSOLE_SOURCE, None, True)
    assert ctrl._job is None and not ctrl.batch_running()
    assert ("ask", "Batch run", "Save over 3 original maps? Each gets a backup.") in prompts.asked
    asked = []

    def confirm(title, text, **kw):
        asked.append(text)
        maps.clear()                        # the dialog's list and the console text change
        maps.append(rig.tmp_path / "nothing.ted")
        ctrl.console_text = "raise ValueError('later')"
        return True
    monkeypatch.setattr(prompts, "confirm", confirm)
    assert ctrl.start_batch(maps, batch.CONSOLE_SOURCE, None, True)
    assert asked == ["Save over 3 original maps? Each gets a backup."]
    job = ctrl._job
    assert job.inputs.maps == originals and job.inputs.code == LIFT and job.inputs.overwrite
    assert job.inputs.open_map == rig.doc.path.resolve()
    before = doc_state(rig.doc)
    job.run_inline()
    ctrl._poll_batch()
    assert [row.status for row in ctrl.batch_rows()] == ["overwritten"] * 3
    assert doc_state(rig.doc) == before


def test_close_cancels_and_joins(rig, monkeypatch):
    """Review Focus 5: closing the window cancels a looping snippet on the
    real thread and joins it within CLOSE_WAIT_S."""
    ctrl, window = rig.ctrl, rig.window
    joined = []
    real_stop = ctrl.stop_runs

    def stop_runs():
        real_stop()
        joined.append(job._thread.is_alive())       # the thread is gone when stop_runs returns
    monkeypatch.setattr(ctrl, "stop_runs", stop_runs)
    maps = batch_maps(rig.tmp_path, 2)
    out = rig.tmp_path / "out"
    out.mkdir()
    ctrl.console_text = "while True:\n    pass\n"
    assert ctrl.start_batch(maps, batch.CONSOLE_SOURCE, out, False)
    job = ctrl._job
    deadline = time.monotonic() + 30
    while not job.snippet_started and time.monotonic() < deadline:
        time.sleep(0.01)
    assert job.snippet_started and job._thread.is_alive()
    started = time.monotonic()
    window.close()
    assert time.monotonic() - started < sc.CLOSE_WAIT_S + 1
    assert joined == [False]
    assert not job._thread.is_alive() and job.finished
    assert [row.status for row in job.rows()] == ["cancelled", "not run"]
    assert not ctrl._poll_timer.isActive()


def stuck(marker):
    """A snippet that waits inside C (``time.sleep(1000)``), where no cancel
    reaches, after it touched ``marker``."""
    return f"open({str(marker)!r}, 'w').close()\nimport time\ntime.sleep(1000)\n"


def wait_stuck(job, marker, limit=30.0):
    """The snippet is inside its sleep (an interrupt that lands before the
    sleep starts would still stop it)."""
    deadline = time.monotonic() + limit
    while not marker.exists():
        assert time.monotonic() < deadline and not job.finished, job.rows()
        time.sleep(0.01)
    time.sleep(0.3)


def held_reaper(monkeypatch):
    """Hold the Cancel reaper's timer (Ruling R13): each call_later of
    ``_reap_cancelled`` is recorded as (delay, job) and not scheduled; the
    test fires it explicitly. Every other call_later runs as usual."""
    from tededit.ui import timers
    real = timers.call_later
    held = []

    def call_later(delay_ms, context, method, *targets):
        if getattr(method, "__func__", None) is sc.ScriptController._reap_cancelled:
            held.append((delay_ms, *targets))
            return
        real(delay_ms, context, method, *targets)
    monkeypatch.setattr(timers, "call_later", call_later)
    return held


def saving_worker(release):
    """A stand-in worker process (Ruling R16's protocol): it reads the
    inputs, asks to save and waits for the editor's answer; admitted, it
    holds the save until ``release`` exists, reports a failed save's end,
    then waits inside C."""
    return ("import json, os, sys, time\n"
            "sys.stdin.readline()\n"
            "print(json.dumps({'save': True}), flush=True)\n"
            "answer = ''\n"
            "while answer not in ('save ok', 'save no'):\n"
            "    answer = sys.stdin.readline().strip()\n"
            "if answer == 'save ok':\n"
            f"    while not os.path.exists({str(release)!r}):\n"
            "        time.sleep(0.02)\n"
            "    print(json.dumps({'saving': False}), flush=True)\n"
            "time.sleep(1000)\n")


def test_a_reap_during_a_save_waits_for_it(rig, monkeypatch):
    """Ruling R13: while the worker reports a save, the reaper does not
    kill it and runs again after POLL_MS; once the save has ended, the next
    reap kills it and the job ends, its maps not run."""
    import sys
    ctrl = rig.ctrl
    maps = batch_maps(rig.tmp_path, 2)
    out = folder(rig.tmp_path / "out")
    release = rig.tmp_path / "saved"
    monkeypatch.setattr(batch, "worker_command", lambda: [sys.executable, "-c", saving_worker(release)])
    reaps = held_reaper(monkeypatch)
    ctrl.console_text = LIFT
    assert ctrl.start_batch(maps, batch.CONSOLE_SOURCE, out, False)
    job = ctrl._job
    try:
        deadline = time.monotonic() + 30
        while not job.saving:
            assert time.monotonic() < deadline and not job.finished, job.rows()
            time.sleep(0.01)
        assert ctrl.cancel_batch()
        assert not ctrl.cancel_batch()              # a second Cancel arms no second reaper
        assert reaps == [(int(batch.STOP_GRACE_S * 1000), job)]
        ctrl._reap_cancelled(job)
        assert reaps[1:] == [(sc.POLL_MS, job)]     # again later: the save goes on
        time.sleep(0.3)
        assert job.worker.poll() is None and not job.finished and ctrl.batch_running()
        release.touch()
        deadline = time.monotonic() + 30
        while job.saving:
            assert time.monotonic() < deadline, job.rows()
            time.sleep(0.01)
        ctrl._reap_cancelled(job)
        assert len(reaps) == 2                      # killed: not armed again
        assert job.join(batch.KILL_WAIT_S + 5), job.rows()
        assert job.worker.poll() is not None and not job.alive()
        ctrl._poll_batch()
        assert [row.status for row in ctrl.batch_rows()] == ["not run", "not run"]
        assert not ctrl.batch_running() and not ctrl._poll_timer.isActive()
    finally:
        if job.worker is not None and job.worker.poll() is None:
            job.worker.kill()
            job.worker.wait()


def test_a_reap_leaves_an_ended_or_replaced_job_alone(rig, monkeypatch):
    """The reaper acts only on a job still alive and still the controller's
    (current or retired): a finished job, or one the controller no longer
    holds, is not killed and the reaper is not armed again."""
    ctrl = rig.ctrl
    reaps = held_reaper(monkeypatch)
    killed = []
    finished = SimpleNamespace(alive=lambda: False, kill=lambda **kw: killed.append("finished") or True)
    foreign = SimpleNamespace(alive=lambda: True, kill=lambda **kw: killed.append("foreign") or True)
    monkeypatch.setattr(ctrl, "_retired", [finished])     # still held, but ended
    ctrl._reap_cancelled(finished)
    ctrl._reap_cancelled(foreign)
    assert killed == [] and reaps == []


def test_close_kills_stuck_workers(rig):
    """No worker outlives the window: the current job's snippet waits inside
    C (``time.sleep(1000)``, where no cancel reaches) and the job it
    replaced is stuck the same way; window.close() returns within
    CLOSE_WAIT_S + 1 s and neither worker process is alive afterwards (the
    controller kept the replaced job until it was reaped)."""
    ctrl, window = rig.ctrl, rig.window
    maps = batch_maps(rig.tmp_path, 2)
    out1, out2 = folder(rig.tmp_path / "out1"), folder(rig.tmp_path / "out2")
    marker = rig.tmp_path / "sleeping"
    ctrl.console_text = stuck(marker)
    assert ctrl.start_batch(maps, batch.CONSOLE_SOURCE, out1, False)
    first = ctrl._job
    wait_stuck(first, marker)
    assert ctrl.start_batch(maps, batch.CONSOLE_SOURCE, out2, False)
    second = ctrl._job
    time.sleep(0.2)
    assert first.worker.poll() is None, first.rows()  # still stuck: the replacing job waits out its grace
    started = time.monotonic()
    window.close()
    assert time.monotonic() - started < sc.CLOSE_WAIT_S + 1
    assert first.worker.poll() is not None
    assert second.worker is None or second.worker.poll() is not None
    assert not first.alive() and not second.alive() and first.finished and second.finished
    assert [row.status for row in first.rows()] == ["not run", "not run"]
    assert not any(out1.iterdir()) and not any(out2.iterdir())
    assert ctrl._retired == []


def test_close_kills_a_replaced_job_on_its_own(rig, monkeypatch):
    """stop_runs stops every replaced job the controller holds, not only
    through the replacing job: here the replacing job never started its
    loop, and the stuck replaced worker is still killed by window.close()."""
    ctrl, window = rig.ctrl, rig.window
    maps = batch_maps(rig.tmp_path, 1)
    out1, out2 = folder(rig.tmp_path / "out1"), folder(rig.tmp_path / "out2")
    marker = rig.tmp_path / "sleeping"
    ctrl.console_text = stuck(marker)
    assert ctrl.start_batch(maps, batch.CONSOLE_SOURCE, out1, False)
    first = ctrl._job
    wait_stuck(first, marker)
    try:
        held_start(monkeypatch)                     # the replacing job's loop never runs
        assert ctrl.start_batch(maps, batch.CONSOLE_SOURCE, out2, False)
        assert ctrl._retired == [first]
        started = time.monotonic()
        window.close()
        assert time.monotonic() - started < sc.CLOSE_WAIT_S + 1
        assert first.worker.poll() is not None and not first.alive() and first.finished
    finally:
        if first.worker.poll() is None:
            first.worker.kill()
            first.worker.wait()


def test_a_replacing_run_kills_a_stuck_old_worker(rig, monkeypatch):
    """R10 (b), bounded, through worker processes: the old job's snippet is
    stuck inside C; a new Run replaces it at once, and the new worker is
    spawned only after the old one was killed and reaped (after the grace
    period), so two workers never save at the same time and the wait ends."""
    ctrl = rig.ctrl
    first_maps, second_maps = batch_maps(rig.tmp_path / "a", 2), batch_maps(rig.tmp_path / "b", 2)
    out1, out2 = folder(rig.tmp_path / "out1"), folder(rig.tmp_path / "out2")
    marker = rig.tmp_path / "sleeping"
    ctrl.console_text = stuck(marker)
    assert ctrl.start_batch(first_maps, batch.CONSOLE_SOURCE, out1, False)
    first = ctrl._job
    wait_stuck(first, marker)
    real_spawn = batch.spawn_worker
    old_alive_at_spawn = []

    def spawn():
        old_alive_at_spawn.append(first.worker.poll() is None)
        return real_spawn()
    monkeypatch.setattr(batch, "spawn_worker", spawn)
    ctrl.console_text = LIFT
    asked = time.monotonic()
    assert ctrl.start_batch(second_maps, batch.CONSOLE_SOURCE, out2, False)
    second = ctrl._job
    assert second is not first and ctrl.batch_rows() == ()
    assert second.join(batch.STOP_GRACE_S + 60), second.rows()
    assert old_alive_at_spawn == [False]
    assert time.monotonic() - asked >= batch.STOP_GRACE_S * 0.9     # the grace was given first
    assert first.finished and first.worker.poll() is not None and not first.alive()
    assert [row.status for row in first.rows()] == ["not run", "not run"]
    assert second.worker is not None and second.worker.poll() is not None
    ctrl._poll_batch()
    assert [row.status for row in ctrl.batch_rows()] == ["written", "written"]
    assert not any(out1.iterdir())


# -- commands ------------------------------------------------------------------------------------------

def test_commands_in_both_shells(rig: SimpleNamespace) -> None:
    window, hub = rig.window, rig.hub
    menu: QMenu = (window.shell.classic_menus.ted_edit_menus["tools"]
            if window.shell.name == "legacy" else window.tools_menu)
    actions = menu.actions()
    console = window.command_actions["scripting.console"]
    batch_action = window.command_actions["scripting.batch"]
    console_index: int = actions.index(console)
    if window.shell.name == "legacy":
        assert actions[console_index - 1].data() == "palette.open"
        presets_index: int = actions.index(window.brush_presets_menu.menuAction())
        assert actions[presets_index - 1].data() == "generators.autopaint"
        assert actions[presets_index + 1].data() == "generators.erosion"
    else:
        assert actions[console_index - 1] is window.brush_presets_menu.menuAction()
    assert console.text() == "Python console"
    assert actions[console_index + 1] is window.macros_menu.menuAction()
    assert window.macros_menu.title() == "Macros"
    assert window.macros_menu.actions()[-1] is batch_action and batch_action.text() == "Batch run..."
    if window.shell.name == "modern":
        assert actions[-3:] == [window.reset_slopes_action, window.reset_passability_action,
                                window.convert_water_action]
    else:
        # Legacy lists the passability items in Edit, where the original has them (the recorded test results).
        assert window.reset_slopes_action in window.shell.classic_menus.ted_edit_menus["edit"].actions()
        assert {window.reset_passability_action, window.convert_water_action} <= set(window.edit_menu.actions())
    assert {"scripting.console", "scripting.batch"} <= window.shell.reachable()
    assert tool_commands(hub.registry, "scripting") == ()
    assert not [b for b in window.findChildren(QPushButton) if b.text() in ("Python console", "Batch run...")]
    window._update_actions()
    assert console.isEnabled() and batch_action.isEnabled()
    # verification criteria: show_console() and batch_dialog() are pinned in tests/test_ui_console.py.


# -- Ruling R10: the controller follow-ups ----------------------------------------------------------

def test_missing_snippet_refusal_comes_from_the_captured_inputs(rig, monkeypatch):
    """R10 (a): the snippet named at Run is missing when the inputs are
    captured; a library write after the capture does not change the refusal
    (no second library read decides it)."""
    ctrl = rig.ctrl
    maps = batch_maps(rig.tmp_path, 2)
    out = rig.tmp_path / "out"
    out.mkdir()
    save_library(("Lift", LIFT))
    real = ctrl.batch_inputs

    def captured_then_saved(*args):
        inputs = real(*args)
        save_library(("Lift", LIFT), ("Gone", "  "))      # appears right after the capture
        return inputs
    monkeypatch.setattr(ctrl, "batch_inputs", captured_then_saved)
    gone = batch.snippet_source("Gone")
    assert ctrl.batch_refusal(maps, gone, out, False) == sc.NO_SNIPPET.format(name="Gone")
    save_library(("Lift", LIFT))
    rig.statuses.clear()
    assert not ctrl.start_batch(maps, batch.snippet_source("Gone"), out, False)
    assert ("warning", sc.NO_SNIPPET.format(name="Gone")) in rig.statuses and ctrl._job is None


def test_a_replacing_batch_waits_for_the_old_worker(rig, monkeypatch):
    """R10 (b): a new Run replaces the job and clears the rows at once, but
    its worker starts its first map only after the old job's thread ended,
    so two workers never save at the same time."""
    ctrl = rig.ctrl
    first_maps, second_maps = batch_maps(rig.tmp_path / "a", 2), batch_maps(rig.tmp_path / "b", 2)
    out1, out2 = rig.tmp_path / "out1", rig.tmp_path / "out2"
    out1.mkdir()
    out2.mkdir()
    entered, release = threading.Event(), threading.Event()
    events = []
    real = batch.run_map

    def held(target, inputs, job):
        first = inputs.code.startswith("# first")
        events.append(("start", "first" if first else "second", target.index))
        if first:
            entered.set()
            assert release.wait(10)
        row = real(target, inputs, job)
        events.append(("end", "first" if first else "second", target.index))
        return row
    monkeypatch.setattr(ctrl, "batch_run", held)
    ctrl.console_text = "# first\n" + LIFT
    assert ctrl.start_batch(first_maps, batch.CONSOLE_SOURCE, out1, False)
    first = ctrl._job
    assert entered.wait(10)
    ctrl.console_text = "# second\n" + LIFT
    assert ctrl.start_batch(second_maps, batch.CONSOLE_SOURCE, out2, False)
    second = ctrl._job
    assert second is not first and ctrl.batch_rows() == ()
    time.sleep(0.3)
    assert [e for e in events if e[1] == "second"] == []       # held behind the old worker
    release.set()
    assert second.join(20) and second.finished and first.finished
    assert not first._thread.is_alive()
    first_end = max(i for i, e in enumerate(events) if e[1] == "first")
    second_start = min(i for i, e in enumerate(events) if e[1] == "second")
    assert first_end < second_start
    ctrl._poll_batch()
    assert [row.status for row in ctrl.batch_rows()] == ["written", "written"]


def test_batch_summary_counts_not_run_and_reports_once(rig, monkeypatch):
    """R10 (c): cancelled and not-run maps are counted apart from failures,
    and the summary is reported once, on the finishing transition."""
    ctrl = rig.ctrl
    maps = batch_maps(rig.tmp_path, 3)
    out = rig.tmp_path / "out"
    out.mkdir()
    real = batch.run_map

    def cancelling(target, inputs, job):
        row = real(target, inputs, job)
        if target.index == 0:
            job.cancel()
        return row
    monkeypatch.setattr(ctrl, "batch_run", cancelling)
    held_start(monkeypatch)
    ctrl.console_text = LIFT
    assert ctrl.start_batch(maps, batch.CONSOLE_SOURCE, out, False)
    ctrl._job.run_inline()
    rig.statuses.clear()
    for _ in range(3):
        ctrl._poll_batch()
    assert [row.status for row in ctrl.batch_rows()] == ["written", "not run", "not run"]
    done = [s for s in rig.statuses if s[1].startswith("Batch done")]
    assert done == [("info", "Batch done: 1 written, 0 unchanged, 0 failed, 2 not run")]
    # A run with nothing cancelled has no "not run" part.
    monkeypatch.setattr(ctrl, "batch_run", None)
    out2 = rig.tmp_path / "out2"
    out2.mkdir()
    assert ctrl.start_batch(maps[:1], batch.CONSOLE_SOURCE, out2, False)
    ctrl._job.run_inline()
    rig.statuses.clear()
    ctrl._poll_batch()
    ctrl._poll_batch()
    assert [s for s in rig.statuses if s[1].startswith("Batch done")] == [
        ("info", "Batch done: 1 written, 0 unchanged, 0 failed")]
