"""Autosave, crash recovery and the saved window layout (UI parity Phase 1)."""

import os
import subprocess
import sys
import textwrap

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6", reason="PySide6 is unavailable; offscreen UI tests require Qt")
from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QTimer, Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from tededit import brushes
from tededit.autosave import AutosaveStore, default_directory
from tededit.brushes import Brush
from tededit.document import MapDocument
from tededit.ui import main_window
from tededit.ui.main_window import MainWindow

from test_document_save import make_map  # noqa: F401  (fixture)


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def make_window(app, monkeypatch):
    monkeypatch.setattr(main_window, "find_game_roots", lambda: [])
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: pytest.fail(f"Unexpected dialog: {args[2]}"))
    windows = []

    def make():
        window = MainWindow()
        window.show()
        app.processEvents()
        windows.append(window)
        return window
    yield make
    for window in windows:
        window.idle_verifier.detach()   # as a close does: a running check stops yielding
        window._detach_document()
        window.autosave.close()
        window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def edited(window, make_map):
    doc, raw = make_map(14, 14, lighting=True)
    assert window.open_map(doc.path)
    brushes.raise_height(window.document, Brush(radius=55, strength=25), (60, 40))
    assert window.document.dirty
    return window.document, raw


def run_until(app, condition, timeout=20000):
    """Spin a real event loop (worker results arrive as queued signals)."""
    loop, timer, deadline = QEventLoop(), QTimer(), QTimer()
    timer.timeout.connect(lambda: condition() and loop.quit())
    deadline.setSingleShot(True)
    deadline.timeout.connect(loop.quit)
    timer.start(20)
    deadline.start(timeout)
    loop.exec()
    timer.stop()
    deadline.stop()
    assert condition(), "timed out"


def autosave(window, app):
    assert window.autosave_now()
    run_until(app, lambda: window._autosave_task is None)


def crash(window):
    """Leave the copy behind as a dead session would: no clear, no unlock."""
    window.autosave._lock.unlock()
    window.autosave._lock = None
    window.autosave_timer.stop()


def answer_recovery(app, choice):
    seen = []

    def click():
        box = QApplication.activeModalWidget()
        if isinstance(box, QMessageBox):
            seen.append(box.text())
            next(button for button in box.buttons() if button.text() == choice).click()
    timer = QTimer()
    timer.timeout.connect(click)
    timer.start(10)
    return timer, seen


def test_autosave_job_leaves_document_alone(make_map):
    doc, raw = make_map(14, 14, lighting=True)
    brushes.raise_height(doc, Brush(radius=55, strength=25), (60, 40))
    labels, heights = doc.history.labels, doc.heights.copy()
    staged = doc.autosave_job()()
    assert doc.path.read_bytes() == raw
    assert doc.dirty and doc.history.labels == labels and doc.can_undo
    assert np.array_equal(doc.heights, heights)
    reopened = MapDocument.from_bytes(staged)
    assert np.array_equal(reopened.heights, heights)


def test_recovered_document_keeps_path_and_saves_through_kernel(make_map):
    doc, raw = make_map(14, 14, lighting=True)
    brushes.raise_height(doc, Brush(radius=55, strength=25), (60, 40))
    staged = doc.autosave_job()()
    recovered = MapDocument.recover(staged, doc.path)
    assert recovered.path == doc.path and recovered.dirty
    assert np.array_equal(recovered.heights, doc.heights)
    result = recovered.save()
    assert result.written and not recovered.dirty
    assert np.array_equal(MapDocument.open(doc.path).heights, doc.heights)


def test_recovered_document_without_its_file(make_map, tmp_path):
    doc, raw = make_map(14, 14, lighting=True)
    brushes.raise_height(doc, Brush(radius=55, strength=25), (60, 40))
    staged = doc.autosave_job()()
    gone = MapDocument.recover(staged, tmp_path / "deleted.ted")
    assert gone.dirty
    assert gone.save().written and not gone.dirty
    assert (tmp_path / "deleted.ted").exists()
    untitled = MapDocument.recover(staged, None)
    assert untitled.path is None and untitled.dirty


def test_recovered_document_refuses_a_changed_disk(make_map):
    doc, raw = make_map(14, 14, lighting=True)
    brushes.raise_height(doc, Brush(radius=55, strength=25), (60, 40))
    recovered = MapDocument.recover(doc.autosave_job()(), doc.path)
    other, _ = make_map(7, 5)  # rewrites the same path
    from tededit.document import SaveRefused
    with pytest.raises(SaveRefused, match="source-changed"):
        recovered.save()


def test_timed_autosave_writes_sidecar_without_touching_map(make_window, make_map, app):
    window = make_window()
    doc, raw = edited(window, make_map)
    labels = doc.history.labels
    autosave(window, app)
    assert window.autosave.data_path.exists()
    assert window.autosave.data_path.parent == default_directory()
    assert doc.path.read_bytes() == raw
    assert window.document is doc and doc.dirty and doc.history.labels == labels and doc.can_undo
    assert np.array_equal(MapDocument.from_bytes(window.autosave.data_path.read_bytes()).heights, doc.heights)
    # Nothing changed since: the next tick writes nothing.
    assert not window.autosave_now()


def test_autosave_timer_and_interval_setting(make_window, app):
    window = make_window()
    assert window.autosave_timer.isActive()
    assert window.autosave_timer.interval() == 10 * 60_000
    window.autosave_actions[2].trigger()
    assert window.autosave_timer.interval() == 2 * 60_000
    window.autosave_actions[0].trigger()
    assert not window.autosave_timer.isActive()
    again = make_window()
    assert again.autosave_actions[0].isChecked() and not again.autosave_timer.isActive()


def test_save_and_clean_state_remove_sidecar(make_window, make_map, app):
    window = make_window()
    doc, raw = edited(window, make_map)
    autosave(window, app)
    assert window.save_map()
    assert not window.autosave.exists()
    brushes.raise_height(doc, Brush(radius=55, strength=25), (60, 40))
    autosave(window, app)
    assert window.autosave.exists()
    doc.undo()
    assert not doc.dirty
    assert not window.autosave_now()
    assert not window.autosave.exists()


def test_failed_sidecar_write_keeps_the_recovery_copy(make_window, make_map, app, monkeypatch):
    from tededit import sidecar as sidecars
    from tededit.sidecar import ProtectRegion
    from dataclasses import replace
    window = make_window()
    doc, raw = edited(window, make_map)
    doc.set_sidecar(replace(doc.sidecar, protect=(ProtectRegion("R", ((0.0, 0.0), (60.0, 0.0), (60.0, 60.0))),)),
                    label="Protect region")
    autosave(window, app)
    assert window.autosave.exists()
    monkeypatch.setattr(sidecars, "write", lambda path, value: (_ for _ in ()).throw(OSError("disk full")))
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: QMessageBox.Ok)
    assert not window.save_map()
    assert doc.dirty and window.autosave.exists()
    window.autosave_now()
    run_until(app, lambda: window._autosave_task is None)
    assert window.autosave.exists()
    monkeypatch.undo()
    assert window.save_map() and not doc.dirty and not window.autosave.exists()


def test_discard_removes_sidecar(make_window, make_map, app, monkeypatch):
    window = make_window()
    edited(window, make_map)
    autosave(window, app)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Discard)
    other, _ = make_map(7, 5)
    assert window.open_map(other.path)
    assert not window.autosave.exists()


def test_clean_exit_after_save_removes_sidecar_and_lock(make_window, make_map, app, monkeypatch):
    window = make_window()
    edited(window, make_map)
    autosave(window, app)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Save)
    assert window.close()
    assert not any(window.autosave.directory.iterdir())


def test_cancelled_exit_keeps_sidecar(make_window, make_map, app, monkeypatch):
    window = make_window()
    edited(window, make_map)
    autosave(window, app)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Cancel)
    assert not window.close()
    assert window.autosave.exists()


def test_crash_then_recover(make_window, make_map, app, monkeypatch):
    window = make_window()
    doc, raw = edited(window, make_map)
    autosave(window, app)
    heights = doc.heights.copy()
    crash(window)
    fresh = make_window()
    timer, seen = answer_recovery(app, "Recover")
    try:
        assert fresh.offer_recovery()
    finally:
        timer.stop()
    assert "map.ted" in seen[0]
    recovered = fresh.document
    assert recovered.path == doc.path and recovered.dirty
    assert np.array_equal(recovered.heights, heights)
    assert doc.path.read_bytes() == raw
    # The fresh session took the copy over before deleting the orphan.
    assert fresh.autosave.exists() and not window.autosave.exists()
    assert fresh.autosave.orphans() == []
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    assert fresh.revert_map()
    assert not fresh.document.dirty
    assert np.array_equal(fresh.document.heights, MapDocument.open(doc.path).heights)
    assert not fresh.autosave.exists()


@pytest.mark.parametrize("choice", ["Discard", "Later"])
def test_crash_then_discard_or_later(make_window, make_map, app, choice):
    window = make_window()
    edited(window, make_map)
    autosave(window, app)
    crash(window)
    fresh = make_window()
    timer, seen = answer_recovery(app, choice)
    try:
        assert not fresh.offer_recovery()
    finally:
        timer.stop()
    assert seen and fresh.document is None
    assert window.autosave.data_path.exists() == (choice == "Later")
    leftover = fresh.autosave.orphans()
    assert len(leftover) == (choice == "Later")
    for orphan in leftover:
        orphan.release()


def test_live_session_is_not_offered(make_window, make_map, app):
    window = make_window()
    edited(window, make_map)
    autosave(window, app)
    assert make_window().autosave.orphans() == []


CHILD = textwrap.dedent("""
    import os, sys
    from tededit.autosave import AutosaveStore
    store = AutosaveStore()
    store._acquire()
    store.data_path.write_bytes(b"map")
    print(store.ident, flush=True)
    if sys.argv[1] == "crash":
        os._exit(1)
    sys.stdin.readline()
    store.close()
""")


def test_other_process_crash_and_live_lock(tmp_path):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.getcwd(), os.environ.get("PYTHONPATH", "")]))
    crashed = subprocess.run([sys.executable, "-c", CHILD, "crash"], env=env, capture_output=True,
                             text=True, timeout=60)
    live = subprocess.Popen([sys.executable, "-c", CHILD, "live"], env=env, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True)
    try:
        live_ident = live.stdout.readline().strip()
        orphans = AutosaveStore().orphans()
        assert [orphan.ident for orphan in orphans] == [crashed.stdout.strip()]
        assert live_ident not in [orphan.ident for orphan in orphans]
        assert orphans[0].map_path is None and orphans[0].read() == b"map"
        orphans[0].discard()
    finally:
        live.communicate("\n", timeout=60)


def test_layout_survives_restart(make_window, app):
    window = make_window()
    window.events_dock.hide()
    window.removeDockWidget(window.tools_dock)
    window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, window.tools_dock)
    window.tools_dock.show()
    window.resize(window.width() + 37, window.height() + 23)
    app.processEvents()
    geometry = window.saveGeometry()
    assert window.close()
    again = make_window()
    assert not again.events_dock.isVisible()
    assert again.dockWidgetArea(again.tools_dock) == Qt.DockWidgetArea.RightDockWidgetArea
    # The offscreen screen is smaller than the window's minimum size, so Qt
    # clamps the restored frame; check that the saved geometry was applied.
    assert again.settings.value("windowGeometry") == geometry
    assert again.layout_restored == (True, True)


def test_recover_after_the_map_changed_on_disk(make_window, make_map, app, monkeypatch, tmp_path):
    window = make_window()
    doc, raw = edited(window, make_map)
    autosave(window, app)
    crash(window)
    other, changed = make_map(7, 5)  # another tool rewrote the map after the crash
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    fresh = make_window()
    timer, _ = answer_recovery(app, "Recover")
    try:
        assert fresh.offer_recovery()
    finally:
        timer.stop()
    assert warnings and "changed on disk" in warnings[0]
    assert fresh.document.source_changed and fresh.document.dirty
    from tededit.document import SaveRefused
    with pytest.raises(SaveRefused, match="source-changed"):
        fresh.document.save()
    assert doc.path.read_bytes() == changed
    copy = tmp_path / "kept.ted"
    assert fresh.document.save(copy).written
    assert np.array_equal(MapDocument.open(copy).heights, doc.heights)


def test_stale_lighting_survives_repeated_recovery(make_window, make_map, app):
    window = make_window()
    doc, raw = edited(window, make_map)
    assert doc.lighting_stale
    autosave(window, app)
    crash(window)
    for _ in range(2):
        fresh = make_window()
        timer, _ = answer_recovery(app, "Recover")
        try:
            assert fresh.offer_recovery()
        finally:
            timer.stop()
        assert fresh.document.lighting_stale
        assert fresh.tools_dock.recompute_lighting.isChecked()
        brushes.raise_height(fresh.document, Brush(radius=55, strength=25), (30, 30))
        autosave(fresh, app)
        crash(fresh)


# -- Phase 8 M1: the map sidecar (P8-D4) -----------------------------------------

from tededit import sidecar as sidecars  # noqa: E402

REGION = sidecars.Sidecar((sidecars.ProtectRegion("Region 1", ((20.0, 20.0), (120.0, 20.0), (120.0, 120.0))),))


def opened(window, make_map):
    doc, raw = make_map(14, 14, lighting=True)
    assert window.open_map(doc.path)
    return window.document, raw


def test_repeated_deferred_autosaves_warn_until_a_write_succeeds(make_window, make_map, app, monkeypatch):
    """Autosave never stops in silence: three deferred cycles in a row show
    a persistent warning; a successful write clears it."""
    from tededit.autosave import AutosaveDeferred
    window = make_window()
    edited(window, make_map)
    real = window.autosave.write
    def deferred(*args, **kwargs):
        raise AutosaveDeferred("cannot read map.json (sharing violation)")
    monkeypatch.setattr(window.autosave, "write", deferred)
    for strike in (1, 2):
        autosave(window, app)
        assert window.autosave_warning.isHidden(), strike
    autosave(window, app)
    assert not window.autosave_warning.isHidden()
    text = window.autosave_warning.text()
    assert text == "Autosave has failed 3 times: cannot read map.json (sharing violation). Save your work."
    autosave(window, app)                       # it keeps retrying
    assert "failed 4 times" in window.autosave_warning.text()
    monkeypatch.setattr(window.autosave, "write", real)
    autosave(window, app)
    assert window.autosave_warning.isHidden() and window.autosave.exists()


def test_sidecar_messages_show_on_open(make_window, make_map):
    window = make_window()
    doc, _ = make_map(14, 14, lighting=True)
    sidecars.path_for(doc.path).write_text("{", encoding="utf-8")
    assert window.open_map(doc.path)
    assert "sidecar" in window.statusBar().currentMessage().lower()


def test_close_with_only_a_sidecar_change_asks_to_save(make_window, make_map, monkeypatch):
    window = make_window()
    doc, raw = opened(window, make_map)
    mtime = doc.path.stat().st_mtime_ns
    doc.set_sidecar(REGION, label="Protect region")
    asked = []
    def question(*args, **kwargs):
        asked.append(args)
        return QMessageBox.StandardButton.Save
    monkeypatch.setattr(QMessageBox, "question", question)
    assert window.close()
    assert asked
    assert doc.path.read_bytes() == raw and doc.path.stat().st_mtime_ns == mtime
    assert sidecars.read(sidecars.path_for(doc.path)) == (REGION, ())


def test_autosave_and_recovery_carry_the_sidecar(make_window, make_map, app):
    window = make_window()
    doc, raw = opened(window, make_map)
    doc.set_sidecar(REGION, label="Protect region")
    autosave(window, app)
    crash(window)
    fresh = make_window()
    orphans = fresh.autosave.orphans()
    assert [o.map_sidecar for o in orphans] == [sidecars.to_json(REGION)]
    for orphan in orphans:
        orphan.release()
    timer, seen = answer_recovery(app, "Recover")
    try:
        assert fresh.offer_recovery()
    finally:
        timer.stop()
    recovered = fresh.document
    assert recovered.sidecar == REGION and recovered.sidecar_dirty and recovered.dirty
    assert doc.path.read_bytes() == raw
    assert not sidecars.path_for(doc.path).exists()
    # The take-over copy keeps the sidecar too.
    meta = __import__("json").loads(fresh.autosave.meta_path.read_text(encoding="utf-8"))
    assert meta["map_sidecar"] == sidecars.to_json(REGION)


def test_save_status_names_the_sidecar(make_window, make_map, monkeypatch):
    window = make_window()
    doc, _ = opened(window, make_map)
    doc.set_sidecar(REGION, label="Protect region")
    assert window.save_map()
    assert "sidecar: written" in window.statusBar().currentMessage()
    brushes.raise_height(doc, Brush(radius=55, strength=25), (60, 40))
    doc.set_sidecar(sidecars.Sidecar(), label="Delete protect region")
    def refuse(path, value):
        raise OSError("disk full")
    monkeypatch.setattr(sidecars, "write", refuse)
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warned.append(args[2]))
    # A partial save (the map written, the sidecar not) is a failed save.
    assert not window.save_map()
    assert "disk full" in window.statusBar().currentMessage()
    assert warned and "disk full" in warned[0] and doc.dirty


def test_close_after_a_partial_save_keeps_recovery_and_stays_open(make_window, make_map, app, monkeypatch):
    """The map saves but its sidecar does not: close and quit refuse, the
    recovery copy stays, and the warning says what was not saved."""
    window = make_window()
    doc, _ = opened(window, make_map)
    brushes.raise_height(doc, Brush(radius=55, strength=25), (60, 40))
    doc.set_sidecar(REGION, label="Protect region")
    autosave(window, app)
    assert window.autosave.exists()
    def refuse(path, value):
        raise OSError("disk full")
    monkeypatch.setattr(sidecars, "write", refuse)
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warned.append(args[2]))
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Save)
    assert not window.close()
    assert window.autosave.exists()
    assert warned and "protect regions" in warned[0] and "disk full" in warned[0]
    assert doc.dirty and doc.sidecar_dirty and not doc.map_dirty


def recorded_sidecar(doc):
    """The document's sidecar with one path whose record fits its grid."""
    from dataclasses import replace
    from tededit import paths
    index = np.arange(0, 20, dtype=np.intp)
    values = {name: np.zeros(len(index), dtype=dtype) for name, dtype in paths.PLANE_DTYPES.items()}
    after = dict(values, heights=np.full(len(index), -50, dtype=np.int16))
    record = paths.make_record(doc.heights.shape, index, values, after, None)
    path = paths.StoredPath("P", ((10.0, 10.0), (90.0, 10.0)), paths.PRESETS["Path carve"], record=record)
    return replace(doc.sidecar, paths=(path,))


def test_legacy_recovery_metadata_holds_and_the_takeover_keeps_it_held(make_window, make_map, app):
    # a review (2): metadata without a digest is no proof that its
    # sidecar's records belong to the copy. The recovered records are held,
    # and the takeover writes the held sidecar under the fresh digest, so a
    # second recovery is held too.
    import json
    window = make_window()
    doc, _ = edited(window, make_map)
    assert doc.set_sidecar(recorded_sidecar(doc), label="Path")
    autosave(window, app)
    crash(window)
    meta_path = window.autosave.meta_path
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["map_sidecar"]["paths"]["items"][0].get("record")
    del meta["data_sha256"]                         # as a build before generations wrote it
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    for _ in range(2):
        fresh = make_window()
        timer, _seen = answer_recovery(app, "Recover")
        try:
            assert fresh.offer_recovery()
        finally:
            timer.stop()
        assert all(p.held() for p in fresh.document.sidecar.paths)
        kept = json.loads(fresh.autosave.meta_path.read_text(encoding="utf-8"))
        assert kept["data_sha256"] and all("held" in item for item in kept["map_sidecar"]["paths"]["items"])
        crash(fresh)
