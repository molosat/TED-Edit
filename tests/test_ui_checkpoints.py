"""History checkpoints in both shells (Phase 8 X8, M8 Decision 7): made
from the Edit menu, listed in Modern's History tab and Legacy's dialog,
jumped to, dropped with a reason, refused when they cannot be made, cleared
with the map and never saved."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import json

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest

from tededit import checkpoints, sidecar
from tededit.document import MapDocument
from editing_helpers import app, fake_3d, make_window, flat_map  # noqa: F401
from test_ui_interface_switch import switch
from test_ui_shaping import shell  # noqa: F401
from test_features import feature_map  # noqa: F401
from test_settings import settings_map  # noqa: F401


@pytest.fixture
def window(make_window, app, shell, flat_map):
    flat_map.path.write_bytes(flat_map.original_bytes)
    window = make_window()
    window.show_document(MapDocument.open(flat_map.path))
    window.view_host.show_workspace("2d")
    app.processEvents()
    if shell == "modern":
        assert switch(window, app, "modern") == (True, "")
    window.view.fit()
    app.processEvents()
    window.found = []
    for controller in window.controllers.all():
        controller.status.connect(lambda level, text: window.found.append((level, text)))
    assert window.controllers.session_controller.set("tool", "Raise")
    window.controllers.height.set("strength", 5.0)
    return window


def raise_at(window, app, x=320.0, y=320.0):
    """One Raise stroke in the 2D view, pressed and released at world (x, y)."""
    view = window.view
    point = view.mapFromScene(QPointF(x / 20, -y / 20))
    QTest.mousePress(view.viewport(), Qt.LeftButton, Qt.NoModifier, point)
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, Qt.NoModifier, point)
    app.processEvents()


def make(window, name):
    window.controllers.prompts.text = lambda *args: name
    window.command_actions["checkpoints.create"].trigger()


def warnings(window):
    return [text for level, text in window.found if level in ("warning", "error")]


def list_widget(window, app):
    """The checkpoints list the shell shows: Modern's History tab, Legacy's dialog."""
    window.command_actions["checkpoints.list"].trigger()
    app.processEvents()
    if window.shell.name == "modern":
        return window.shell.right_panel.history.checkpoints
    return window._checkpoint_dialog.list


def test_create_list_and_jump(window, app):
    doc = window.document
    raise_at(window, app)
    make(window, "Base")
    snapshot = window.controllers.checkpoints.items[0].snapshot
    raise_at(window, app, 200.0, 200.0)
    raise_at(window, app, 400.0, 300.0)
    assert window.session.history_entries("map")[1] == 3
    control = list_widget(window, app)
    assert control.isVisible() and control.rows.count() == 1
    assert control.rows.item(0).text().startswith("Base")
    control.rows.setCurrentRow(0)
    labels = doc.history.entries()
    QTest.mouseClick(control.buttons["checkpoints.jump"], Qt.LeftButton)
    app.processEvents()
    assert window.session.history_entries("map")[1] == 1
    np.testing.assert_array_equal(doc.heights, snapshot.heights)
    undo, redo = doc.history.entries()
    assert undo + redo == labels[0] + labels[1]          # no new entry


def test_modern_built_after_checkpoints_lists_them(make_window, app, flat_map):
    """a History tab built by a Legacy to Modern switch shows
    the checkpoints that already exist, before any further change."""
    flat_map.path.write_bytes(flat_map.original_bytes)
    window = make_window()
    window.show_document(MapDocument.open(flat_map.path))
    app.processEvents()
    assert window.shell.name == "legacy"
    window.controllers.prompts.text = lambda *args: "Base"
    assert window.command_dispatcher.dispatch("checkpoints.create")
    # A fresh Modern shell (the parked one released), built after the
    # checkpoint: its new tab must read the list it is built with.
    window.interface_switcher.release_parked()
    app.processEvents()
    assert switch(window, app, "modern") == (True, "")
    panel = window.shell.right_panel
    panel.tabs.setCurrentWidget(panel.history)
    app.processEvents()
    control = panel.history.checkpoints
    assert control is not None and control.isVisible()
    assert control.rows.count() == 1 and control.rows.item(0).text().startswith("Base")
    control.rows.setCurrentRow(0)
    app.processEvents()
    assert control.buttons["checkpoints.jump"].isEnabled()


def test_list_hidden_while_empty(make_window, app, flat_map):
    flat_map.path.write_bytes(flat_map.original_bytes)
    window = make_window()
    window.show_document(MapDocument.open(flat_map.path))
    assert switch(window, app, "modern") == (True, "")
    panel = window.shell.right_panel
    panel.tabs.setCurrentWidget(panel.history)
    app.processEvents()
    tab = panel.history
    height = tab.entries.height()
    assert tab.checkpoints is None
    window.controllers.prompts.text = lambda *args: "Base"
    assert window.command_dispatcher.dispatch("checkpoints.create")
    app.processEvents()
    assert tab.checkpoints is not None and tab.checkpoints.isVisible()
    window.controllers.checkpoints.select(0)
    assert window.command_dispatcher.dispatch("checkpoints.delete")
    app.processEvents()
    assert not tab.checkpoints.isVisible() and tab.entries.height() == height


def test_drop_reports_once(window, app):
    raise_at(window, app)
    raise_at(window, app, 200.0, 200.0)
    make(window, "Base")
    assert window.session.undo("map")
    assert window.controllers.checkpoints.items          # on the redo side: kept
    raise_at(window, app, 400.0, 300.0)
    assert warnings(window) == ['Checkpoint "Base" dropped: its entry was undone and replaced by a new edit']
    assert window.controllers.checkpoints.items == ()
    raise_at(window, app, 450.0, 300.0)
    assert len(warnings(window)) == 1


def test_eviction_drops_with_its_reason(window, app):
    doc = window.document
    doc.history.max_entries = 2
    raise_at(window, app)
    make(window, "Base")
    raise_at(window, app, 200.0, 200.0)
    assert window.controllers.checkpoints.items
    raise_at(window, app, 400.0, 300.0)
    assert warnings(window) == ['Checkpoint "Base" dropped: its entry fell out of the 200-entry history']


def test_refusals(window, app):
    doc, hub = window.document, window.controllers
    raise_at(window, app)
    make(window, "Base")
    cases = [("base", 'A checkpoint named "base" already exists'), ("   ", "A checkpoint needs a name")]
    for name, message in cases:
        before = hub.checkpoints.items
        make(window, name)
        assert hub.checkpoints.items == before and warnings(window)[-1] == message
    for n in range(2, checkpoints.MAX_CHECKPOINTS + 1):
        make(window, f"C{n}")
    assert len(hub.checkpoints.items) == checkpoints.MAX_CHECKPOINTS
    make(window, "One more")
    assert len(hub.checkpoints.items) == checkpoints.MAX_CHECKPOINTS
    assert warnings(window)[-1] == checkpoints.TOO_MANY
    assert hub.checkpoints.delete(1)
    labels = doc.history.entries()
    doc.begin_stroke("Raise")
    try:
        prompted = []
        hub.prompts.text = lambda *args: prompted.append(args) or "In a stroke"
        window.command_actions["checkpoints.create"].trigger()
        assert warnings(window)[-1] == "Finish the stroke first, then make a checkpoint" and prompted == []
        hub.checkpoints.select(0)
        assert window.command_dispatcher.dispatch("checkpoints.jump") is False
        assert warnings(window)[-1] == "History jump refused while a stroke is open"
    finally:
        doc.history.cancel_stroke()
    assert len(hub.checkpoints.items) == checkpoints.MAX_CHECKPOINTS - 1 and doc.history.entries() == labels
    # A stroke opened while the name prompt is up: the state is read again.
    hub.prompts.text = lambda *args: doc.begin_stroke("Raise") and "Late"
    try:
        window.command_actions["checkpoints.create"].trigger()
        assert warnings(window)[-1] == "Finish the stroke first, then make a checkpoint"
        assert len(hub.checkpoints.items) == checkpoints.MAX_CHECKPOINTS - 1
    finally:
        doc.history.cancel_stroke()


def test_map_replaced_clears(window, app, flat_map, tmp_path):
    hub = window.controllers
    raise_at(window, app)
    make(window, "Base")
    hub.checkpoints.select(0)
    other = MapDocument.from_bytes(flat_map.original_bytes, tmp_path / "other.ted")
    window.show_document(other)
    app.processEvents()
    assert hub.checkpoints.items == () and hub.checkpoints.selected is None
    assert not window.controllers.registry.state("checkpoints.jump").enabled
    assert window.command_dispatcher.dispatch("checkpoints.jump") is False


def test_never_persisted(window, app, monkeypatch):
    """Checkpoints live in the session only: not in the saved sidecar, the
    autosave copy or the settings."""
    from dataclasses import replace
    from tededit.tools.hotswap_spike import wait_for
    doc = window.document
    raise_at(window, app)
    make(window, "Base")
    region = sidecar.ProtectRegion("Region 1", ((40.0, 40.0), (100.0, 40.0), (100.0, 100.0)))
    assert doc.set_sidecar(replace(doc.sidecar, protect=(region,)), label="Protect region")
    written = []
    monkeypatch.setattr(window.autosave, "write", lambda *args, **kwargs: written.append((args, kwargs)))
    assert window.autosave_now()
    assert wait_for(lambda: written, 10000)
    (staged, *_rest), options = written[0]
    assert b"Base" not in staged and "Base" not in json.dumps(options.get("map_sidecar"))
    doc.save()
    text = sidecar.path_for(doc.path).read_text(encoding="utf-8")
    assert "Region 1" in text and "Base" not in text and "checkpoint" not in text.lower()
    settings = window.settings
    settings.sync()
    assert all("checkpoint" not in key.lower() and str(settings.value(key)) != "Base" for key in settings.allKeys())


# -- the diff overlay (M8 Decision 8) ----------------------------------------------------

from tededit.ui.map_view import TINT_LAYERS


def hold_debounce(window):
    """The checkpoint debounce fires only through ``fire_debounce``: on a
    loaded machine its 300 ms could pass inside one processEvents and queue
    a job the test has not reached yet."""
    window.controllers.overlays._tints["checkpoint"].timer.setInterval(3_600_000)


@pytest.fixture
def jobs(window, monkeypatch):
    hold_debounce(window)
    found = []

    def record(name, operation, deliver):
        found.append((name, operation, deliver))
        return name
    monkeypatch.setattr(window, "run_background", record)
    return found


def deliver(job, result=None):
    _name, operation, delivered = job
    return delivered(operation() if result is None else result)


def shown_3d(window, app):
    """The 3D view's tints, recorded on the substitute view (built by
    showing the 3D tab once; the 2D tab is shown again for the strokes)."""
    window.view_host.show_workspace("3d")
    app.processEvents()
    view = window.terrain_view
    assert view is not None
    found = {}
    view.set_tint_overlay = lambda key, overlay: found.__setitem__(key, overlay)
    window.view_host.show_workspace("2d")
    app.processEvents()
    return found


def show_diff(window, app, jobs, index=0):
    jobs.clear()
    control = list_widget(window, app)
    control.rows.setCurrentRow(index)
    QTest.mouseClick(control.buttons["checkpoints.diff"], Qt.LeftButton)
    app.processEvents()
    assert [name for name, *_ in jobs] == ["checkpoint"]
    return jobs.pop()


def fire_debounce(window):
    timer = window.controllers.overlays._tints["checkpoint"].timer
    assert timer.isActive()
    timer.stop()
    timer.timeout.emit()


def tint_2d(window):
    return window.view._tint_items.get("checkpoint")


def test_diff_shows_after_delivery_and_follows_edits(window, app, jobs):
    hub, doc = window.controllers, window.document
    found = shown_3d(window, app)
    raise_at(window, app)
    make(window, "Base")
    raise_at(window, app, 200.0, 200.0)
    job = show_diff(window, app, jobs)
    assert tint_2d(window) is None and found.get("checkpoint") is None
    assert deliver(job)
    report = hub.overlays.checkpoint_diff()
    assert report.height_cells > 0
    item = tint_2d(window)
    assert item.isVisible() and (item.zValue(), item.opacity()) == TINT_LAYERS["checkpoint"]
    assert found["checkpoint"] is report
    window.flush_chrome()
    assert report.summary in window.statusBar().currentMessage()
    # An edit clears the shown diff in both views at once (never a
    # stale diff on screen) and re-requests after the debounce; a stroke opened
    # during the job drops its delivery.
    raise_at(window, app, 400.0, 300.0)
    assert hub.overlays.checkpoint_diff() is None and tint_2d(window) is None and found["checkpoint"] is None
    fire_debounce(window)
    assert [name for name, *_ in jobs] == ["checkpoint"]
    stale = jobs.pop()
    point = window.view.mapFromScene(QPointF(500.0 / 20, -500.0 / 20))
    QTest.mousePress(window.view.viewport(), Qt.LeftButton, Qt.NoModifier, point)
    app.processEvents()
    assert doc.history.stroke is not None
    assert deliver(stale) is False
    assert hub.overlays.checkpoint_diff() is None and found["checkpoint"] is None
    QTest.mouseRelease(window.view.viewport(), Qt.LeftButton, Qt.NoModifier, point)
    app.processEvents()
    fire_debounce(window)
    assert deliver(jobs.pop())
    fresh = hub.overlays.checkpoint_diff()
    assert fresh is not report and fresh.height_cells > report.height_cells
    assert found["checkpoint"] is fresh
    window.flush_chrome()
    assert fresh.summary in window.statusBar().currentMessage()
    # Hide differences.
    QTest.mouseClick(list_widget(window, app).buttons["checkpoints.diff"], Qt.LeftButton)
    assert tint_2d(window) is None and found["checkpoint"] is None and hub.overlays.checkpoint_diff() is None


@pytest.mark.parametrize("tool", ["Raise", "Paint texture", "Paint passability"])
def test_diff_clears_at_the_first_stamp_and_returns_after_release(window, app, jobs, tool):
    """the session holds a stroke's stamps back until release,
    but the shown diff goes at the first stamp in both views; nothing is
    computed while the stroke is open, and the release brings it back."""
    hub, doc = window.controllers, window.document
    found = shown_3d(window, app)
    make(window, "Base")
    raise_at(window, app, 200.0, 200.0)
    assert deliver(show_diff(window, app, jobs))
    assert hub.overlays.checkpoint_diff() is not None and found["checkpoint"] is not None
    assert hub.session_controller.set("tool", tool)
    if tool == "Paint texture":                            # a value that differs from the ground's
        assert hub.texture.set("slot", (int(doc.layers[20, 20]) + 1) % 4)
    elif tool == "Paint passability":
        assert hub.passability.set("code", 0x100 if int(doc.passability[20, 20]) != 0x100 else 0)
    revision = doc.revision
    point = window.view.mapFromScene(QPointF(400.0 / 20, -400.0 / 20))
    QTest.mousePress(window.view.viewport(), Qt.LeftButton, Qt.NoModifier, point)
    app.processEvents()
    assert doc.history.stroke is not None and doc.revision > revision     # a stamp landed
    assert hub.overlays.checkpoint_diff() is None and tint_2d(window) is None and found["checkpoint"] is None
    fire_debounce(window)                                  # the debounce waits for the release
    assert jobs == []
    QTest.mouseRelease(window.view.viewport(), Qt.LeftButton, Qt.NoModifier, point)
    app.processEvents()
    fire_debounce(window)
    assert [name for name, *_ in jobs] == ["checkpoint"]
    assert deliver(jobs.pop())
    assert hub.overlays.checkpoint_diff() is not None and found["checkpoint"] is not None


def diff_kept_or_pending(window):
    """The one freshness rule: the diff shown is for the current inputs, or
    it is absent with a recompute pending (never absent with none)."""
    overlays = window.controllers.overlays
    tint = overlays._tints["checkpoint"]
    if overlays.checkpoint_diff() is not None:
        return tint.shown == overlays._checkpoint_inputs()
    return tint.timer.isActive()


def check_other_changes(window, app, jobs, act):
    """``act`` (a save, a sidecar change or a decal edit) while the first
    request is in flight, then twice while the diff is shown."""
    hub, doc = window.controllers, window.document
    found = shown_3d(window, app)
    make(window, "Base")
    raise_at(window, app, 200.0, 200.0)
    job = show_diff(window, app, jobs)
    revision = doc.revision
    act(0)
    app.processEvents()
    assert doc.revision > revision                         # the change moved the revision
    assert deliver(job) is False and diff_kept_or_pending(window)
    fire_debounce(window)
    assert deliver(jobs.pop()) and hub.overlays.checkpoint_diff() is not None
    for step in (1, 2):
        act(step)
        app.processEvents()
        assert diff_kept_or_pending(window), step
        if hub.overlays.checkpoint_diff() is None:
            assert found["checkpoint"] is None
            fire_debounce(window)
            assert deliver(jobs.pop())
        assert hub.overlays.checkpoint_diff() is not None and found["checkpoint"] is hub.overlays.checkpoint_diff()


@pytest.mark.parametrize("change", ["save", "sidecar"])
def test_other_document_changes_never_leave_the_diff_missing(window, app, jobs, change):
    """a save or a sidecar change moves the revision the diff
    is keyed on; the diff is recomputed, and a delivery that misses the
    revision schedules another instead of vanishing."""
    doc = window.document

    def act(step):
        if change == "save":
            raise_at(window, app, 100.0 + 40 * step, 100.0)    # something to save
            doc.save(doc.path, backup=False)
        else:
            region = sidecar.ProtectRegion(f"Keep {step}", ((0.0, 0.0), (100.0, 0.0), (100.0, 100.0)))
            assert doc.set_sidecar(sidecar.Sidecar(protect=(region,)), label="Protect region")
    check_other_changes(window, app, jobs, act)


def test_a_missed_revision_reschedules_instead_of_dropping(window, app, jobs):
    """a delivery that fails its freshness check schedules
    another request. A redelivery after a failed dispatch moves the revision
    while notifying only the callbacks that missed it, so the diff's own
    listener never hears it; the delivery must notice."""
    hub, doc = window.controllers, window.document
    make(window, "Base")
    raise_at(window, app, 200.0, 200.0)
    job = show_diff(window, app, jobs)
    heard = []
    doc.callbacks.append(heard.append)
    doc._missed.add(heard.append)                         # a consumer that missed a dispatch
    revision = doc.revision
    tint = hub.overlays._tints["checkpoint"]
    assert not tint.timer.isActive()
    doc.redeliver()                                        # only that consumer is owed
    assert doc.revision > revision and heard == [doc]
    assert deliver(job) is False and hub.overlays.checkpoint_diff() is None
    assert tint.timer.isActive()                           # rescheduled, not dropped
    fire_debounce(window)
    assert deliver(jobs.pop()) and hub.overlays.checkpoint_diff() is not None
    doc.callbacks.remove(heard.append)


def test_a_decal_edit_never_leaves_the_diff_missing(make_window, app, jobs_on_feature_window):
    window, jobs = jobs_on_feature_window
    doc = window.document

    def act(step):
        doc.add_decal(100.0 + 20 * step, 100.0)
    check_other_changes(window, app, jobs, act)


@pytest.fixture
def jobs_on_feature_window(make_window, app, feature_map, monkeypatch):
    """A Legacy window on a map with a decal chunk, background jobs recorded."""
    doc, _raw = feature_map
    window = make_window()
    window.show_document(doc)
    window.view_host.show_workspace("2d")
    app.processEvents()
    window.view.fit()
    app.processEvents()
    assert window.controllers.session_controller.set("tool", "Raise")
    window.controllers.height.set("strength", 5.0)
    hold_debounce(window)
    found = []
    monkeypatch.setattr(window, "run_background", lambda name, operation, deliver: found.append(
        (name, operation, deliver)) or name)
    return window, found


def test_diff_cleared_on_drop_delete_and_replace(window, app, jobs, flat_map, tmp_path):
    hub, doc = window.controllers, window.document
    found = shown_3d(window, app)

    def cleared():
        return tint_2d(window) is None and found.get("checkpoint") is None and hub.overlays.checkpoint_diff() is None

    # Dropped: undone past and replaced by a new edit; the job in flight is dropped silently.
    raise_at(window, app)
    make(window, "Base")
    assert deliver(show_diff(window, app, jobs)) and not cleared()
    assert window.session.undo("map")
    hub.overlays.request_checkpoint()
    pending = jobs.pop()
    raise_at(window, app, 200.0, 200.0)
    assert hub.checkpoints.items == () and cleared()
    count = len(window.found)
    assert deliver(pending) is False and cleared() and len(window.found) == count
    # Deleted.
    make(window, "Again")
    assert deliver(show_diff(window, app, jobs)) and not cleared()
    assert window.command_dispatcher.dispatch("checkpoints.delete")
    assert cleared()
    # The map replaced.
    make(window, "Third")
    assert deliver(show_diff(window, app, jobs)) and not cleared()
    hub.overlays.request_checkpoint()
    pending = jobs.pop()
    jobs.clear()
    window.show_document(MapDocument.from_bytes(flat_map.original_bytes, tmp_path / "other.ted"))
    app.processEvents()
    assert cleared() and jobs == []
    assert deliver(pending) is False and cleared()


def test_diff_failure_rules(window, app, jobs):
    hub = window.controllers
    raise_at(window, app)
    make(window, "Base")
    assert deliver(show_diff(window, app, jobs))
    report = hub.overlays.checkpoint_diff()
    hub.overlays.request_checkpoint()
    older = jobs.pop()
    hub.overlays.request_checkpoint()
    latest = jobs.pop()
    assert hub.overlays.checkpoint_diff() is report          # the same target: kept until replaced
    count = len(warnings(window))
    assert deliver(older, RuntimeError("boom")) is False
    assert hub.overlays.checkpoint_diff() is report and len(warnings(window)) == count
    assert deliver(latest, RuntimeError("boom")) is False
    assert hub.overlays.checkpoint_diff() is None and tint_2d(window) is None
    assert warnings(window)[-1] == "Checkpoint differences failed: RuntimeError: boom"


def test_no_diff_cost_inside_a_stroke(window, app, jobs, monkeypatch):
    raise_at(window, app)
    make(window, "Base")
    assert deliver(show_diff(window, app, jobs))
    captured = []
    real = checkpoints.capture
    monkeypatch.setattr(checkpoints, "capture", lambda doc: captured.append(doc) or real(doc))
    point = window.view.mapFromScene(QPointF(300.0 / 20, -300.0 / 20))
    QTest.mousePress(window.view.viewport(), Qt.LeftButton, Qt.NoModifier, point)
    for step in range(1, 6):
        QTest.mouseMove(window.view.viewport(), point + QPoint(step * 3, 0))
        app.processEvents()
    QTest.mouseRelease(window.view.viewport(), Qt.LeftButton, Qt.NoModifier, point + QPoint(15, 0))
    app.processEvents()
    assert captured == [] and jobs == []
    fire_debounce(window)
    assert len(captured) == 1 and [name for name, *_ in jobs] == ["checkpoint"]
