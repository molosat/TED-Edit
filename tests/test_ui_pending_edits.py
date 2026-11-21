"""Pending input is real user input, with deterministic kernel work budgets."""

from collections import Counter

import pytest
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QDoubleSpinBox

from tededit import fields, kernel
from tededit.controllers.schema import CommitPolicy, Setting, ValueState
from tededit.ui.bindings import PendingIdentity, document_edit
from tededit.ui.shells import Shell
from test_ui_bindings import bound, type_text
from test_ui_document_read_cost import large_map, environment_map, settings_map, fx  # noqa: F401
from test_features import feature_map  # noqa: F401
from test_ui_interface_switch import switch
from test_ui_shells import (app, fake_3d, make_map, make_window, map_window,  # noqa: F401
                           type_pending, document_bytes)


@pytest.fixture(autouse=True)
def retire_windows(app):
    yield
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.fixture
def pending_cost(monkeypatch):
    """Count only validate/commit, excluding destination view construction."""
    fmt = kernel.import_kernel_module("ted_format")
    counts = {phase: Counter(encode=0, parse=0, open_document=0, stage_operations=0)
              for phase in ("validate_pending", "commit_pending")}
    phase = None

    def count_call(owner, name, counter, predicate=lambda *a, **k: True):
        original = getattr(owner, name)

        def counted(*args, **kwargs):
            if phase is not None and predicate(*args, **kwargs):
                counts[phase][counter] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, name, counted)

    count_call(fmt, "_encode_chunk", "encode", lambda node, path: path == (("c", 1),))
    count_call(fmt, "_build_node", "parse", lambda *args, **kwargs: args[6] == (("c", 1),))
    for name in ("open_document", "stage_operations"):
        count_call(kernel, name, name)

    def instrument(name):
        original = getattr(Shell, name)

        def measured(shell):
            nonlocal phase
            previous, phase = phase, name
            try:
                return original(shell)
            finally:
                phase = previous

        monkeypatch.setattr(Shell, name, measured)

    for name in counts:
        instrument(name)
    return counts


def assert_zero_cost(counts):
    assert all(value == 0 for phase in counts.values() for value in phase.values()), counts


def test_large_untouched_round_trip_has_no_kernel_work(make_window, large_map, app, pending_cost):
    window = make_window()
    assert window.open_map(large_map)
    doc = window.document
    before = doc.preview_bytes
    assert not doc.dirty and not doc.history.labels
    assert window.settings_dock.prepare_pending() == []
    assert switch(window, app, "modern") == (True, "")
    assert switch(window, app, "legacy", workspace="2d") == (True, "")
    assert not doc.dirty and not doc.history.labels and doc.preview_bytes is before
    assert_zero_cost(pending_cost)
    print(f"NO_EDIT_ROUND_TRIP: {pending_cost}")


def test_one_settings_edit_stages_once_and_commits_once(make_window, large_map, app, pending_cost, monkeypatch):
    window = make_window()
    assert window.open_map(large_map)
    doc = window.document
    window.controllers.environment.set("force_fill", False)
    editor = window.settings_dock.editors["env.sun_z"].spins[0]
    target = dict(window.settings_dock.target(window.settings_dock.editors["env.sun_z"].spec))
    calls = []
    original = doc.set_field

    def set_field(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(doc, "set_field", set_field)
    type_pending(editor, "75")
    assert len(window.settings_dock.prepare_pending()) == 1
    assert switch(window, app, "modern") == (True, "")
    assert calls == [("env.sun_z", target, 75.0)]
    assert fields.read_value(doc, "env.sun_z", target) == pytest.approx(75)
    assert doc.dirty and len(doc.history.labels) == 1
    assert pending_cost["validate_pending"]["stage_operations"] == 1
    assert pending_cost["validate_pending"]["open_document"] == 0
    assert pending_cost["commit_pending"]["stage_operations"] == 1
    assert pending_cost["commit_pending"]["open_document"] == 0


def test_settings_batch_stages_once_and_invalid_field_changes_nothing(make_window, settings_map, app, pending_cost):
    window = make_window()
    window.show_document(settings_map[0])
    doc, dock = window.document, window.settings_dock
    before = doc.preview_bytes
    first = dock.editors["camera.pitch"].spins[0]
    second = dock.editors["env.sun_z"].spins[0]
    type_pending(first, "75")
    type_pending(second, "85")
    assert len(dock.prepare_pending()) == 2
    assert window.shell.validate_pending() is None
    assert pending_cost["validate_pending"]["stage_operations"] == 1
    assert doc.preview_bytes is before and not doc.dirty and not doc.history.labels
    # The line's encoding is checked by the kernel, beyond Qt acceptability.
    bad = dock.editors["env.cloud_texture"].line
    type_pending(bad, "bad\u2603")
    ok, message = switch(window, app, "modern")
    assert not ok and message and window.shell.name == "legacy"
    assert window.focusWidget() is bad
    assert doc.preview_bytes is before and not doc.dirty and not doc.history.labels
    assert all(value == 0 for value in pending_cost["commit_pending"].values())


def test_same_value_settings_focusout_does_not_repair_mirrors(make_window, settings_map, app, monkeypatch):
    import struct
    from test_settings import changed_fixture

    doc = changed_fixture(settings_map[0], (("c", 1), ("c", 0x10C)), 4, struct.pack("<f", 1))
    window = make_window()
    window.show_document(doc)
    before = doc.preview_bytes

    def unexpected(*args, **kwargs):
        pytest.fail("An equal pending value must not write settings")

    monkeypatch.setattr(doc, "set_field", unexpected)
    spin = window.settings_dock.editors["camera.distance"].spins[0]
    pitch = window.settings_dock.editors["camera.pitch"].spins[0]
    type_pending(pitch, "75")
    spin.editingFinished.emit()
    assert pitch.lineEdit().text() == "75"  # no-op focusout must not discard another draft
    type_pending(pitch, "50")
    type_pending(spin, "460")
    assert window.settings_dock.prepare_pending() == []
    assert switch(window, app, "modern") == (True, "")
    assert doc.preview_bytes is before and not doc.dirty and not doc.history.labels


def test_map_properties_and_settings_share_one_validation_staging(make_window, settings_map, pending_cost):
    window = make_window()
    window.show_document(settings_map[0])
    window.controllers.session_controller.set("tool", "Select", force=True)
    window._set_selection([11])
    window.flush_chrome()
    doc = window.document
    before = doc.preview_bytes
    type_pending(window.properties_dock.x, "35")
    type_pending(window.properties_dock.heading, "90")
    type_pending(window.settings_dock.editors["camera.pitch"].spins[0], "75")
    assert len(window.properties_dock.prepare_pending()) == 2
    assert window.shell.validate_pending() is None
    assert pending_cost["validate_pending"]["stage_operations"] == 1
    assert pending_cost["validate_pending"]["open_document"] == 0
    assert doc.preview_bytes is before and not doc.dirty and not doc.history.labels
    window.shell.commit_pending()
    assert (doc.object(11).position[0], doc.object(11).rotation[2]) == (35, 90)
    assert fields.read_value(doc, "camera.pitch") == 75
    assert len(doc.history.labels) == 3


@pytest.mark.parametrize("text", [None, "", "75"])
def test_settings_noop_or_invalid_input(make_window, settings_map, app, pending_cost, text):
    window = make_window()
    window.show_document(settings_map[0])
    dock, doc = window.settings_dock, window.document
    editor = dock.editors["camera.pitch"].spins[0]
    before = doc.preview_bytes
    if text == "75":
        type_pending(editor, text)
        type_pending(editor, "50")  # edited and then returned to the model
    elif text is not None:
        type_pending(editor, text)
    ok, message = switch(window, app, "modern")
    assert ok == (text != "")
    if text == "":
        assert message and window.focusWidget() is editor
    assert doc.preview_bytes is before and not doc.dirty and not doc.history.labels
    assert_zero_cost(pending_cost)


@pytest.mark.parametrize("text", [None, "", "0.6"])
def test_features_pending_float_is_a_draft_only(make_window, feature_map, app, pending_cost, text):
    window = make_window()
    window.show_document(feature_map[0])
    dock, doc = window.features_dock, window.document
    widget = dock.controls["tracks"]["opacity"]
    controller = window.controllers.tracks
    old = controller.get("opacity")
    before = doc.preview_bytes
    sets = []
    controller.changed.connect(lambda name: sets.append(name))
    if text is not None:
        type_pending(widget, text)
    ok, message = switch(window, app, "modern")
    assert ok == (text != "")
    if text == "":
        assert message and window.focusWidget() is widget
        assert controller.get("opacity") == old
    elif text is None:
        assert sets == [] and controller.get("opacity") == old
    else:
        assert sets == ["opacity"] and controller.get("opacity") == 0.6
    assert doc.preview_bytes is before and not doc.dirty and not doc.history.labels
    assert_zero_cost(pending_cost)


@pytest.mark.parametrize("text", [None, "0x0", "3", "99", "bad"])
def test_replay_delegate_only_stages_changed_input(map_window, app, pending_cost, monkeypatch, text):
    window = map_window
    controller = window.controllers.events
    controller.new()
    controller.add_event()
    dock, doc = window.events_dock, controller.document
    before, undo = doc.to_bytes(), len(doc._undo)
    dock.show()
    dock.raise_()
    dock.table.editItem(dock.table.item(0, 1))
    app.processEvents()
    editor = dock.pending_delegate.active[0]
    calls = []
    original = doc.set_entry_field

    def set_entry_field(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(doc, "set_entry_field", set_entry_field)
    if text is not None:
        type_pending(editor, text)
    if text in (None, "0x0"):
        assert dock.pending_delegate.prepare_pending() == []
    ok, message = switch(window, app, "modern")
    assert ok == (text not in ("99", "bad"))
    if not ok:
        assert message and window.focusWidget() is editor
    if text == "3":
        assert calls == [(0, "player", 3)] and doc.entry(0).player == 3
        assert len(doc._undo) == undo + 1 and doc.dirty
    else:
        assert calls == [] and doc.to_bytes() == before and len(doc._undo) == undo
    assert not window.document.dirty and not window.document.history.labels
    assert_zero_cost(pending_cost)


@pytest.mark.parametrize("state", [ValueState.CONCRETE, ValueState.MIXED, ValueState.UNSET])
def test_generated_untouched_and_equal_input_never_calls_set(app, state):
    widget = QDoubleSpinBox()
    widget.setDecimals(2)
    widget.setKeyboardTracking(False)
    setting = Setting("value", float, 1.23456789, "Value", "Test", 0,
                      commit_policy=CommitPolicy.EDITING_FINISHED, value_state=lambda c: c.state)
    controller, binder = bound(setting, widget)
    controller.state = state
    binder.bind(widget, "sample.value")
    assert binder.pending_invalid() is None and binder.commit_pending() == []
    assert controller.calls == []
    if state is ValueState.CONCRETE:
        type_text(widget.lineEdit(), "1.23")
        assert binder.pending_invalid() is None and binder.commit_pending() == []
        assert controller.calls == []
    binder.release()


def test_invalid_delegate_blocks_pending_settings_edit(make_window, settings_map, app):
    window = make_window()
    window.show_document(settings_map[0])
    doc = window.document
    type_pending(window.settings_dock.editors["camera.pitch"].spins[0], "75")
    controller = window.controllers.events
    controller.new()
    controller.add_event()
    # A real delegate schema refusal must leave the earlier valid map edit alone.
    dock = window.events_dock
    dock.show()
    dock.raise_()
    dock.table.editItem(dock.table.item(0, 1))
    app.processEvents()
    editor = dock.pending_delegate.active[0]
    type_pending(editor, "99")
    before = doc.preview_bytes, document_bytes(controller.document), len(controller.document._undo)
    assert not switch(window, app, "modern")[0]
    assert window.focusWidget() is editor
    assert (doc.preview_bytes, document_bytes(controller.document), len(controller.document._undo)) == before
    assert not doc.dirty and not doc.history.labels


def test_sidecar_edits_share_one_scratch_and_keep_record_identity(map_window, monkeypatch):
    controller = map_window.controllers.events
    controller.new()
    doc = controller.document
    doc.add_entry("Move", 10, 0, [])
    doc.add_entry("Move", 20, 0, [])
    before, undo = doc.to_bytes(), len(doc._undo)
    widget = map_window.events_dock.current_frame
    edits = [document_edit(widget, "events.entries", controller, doc, "replay",
                           lambda d, i: d.set_entry_field(i, "frame", 30),
                           identity=PendingIdentity(doc, "frame", (("record", id(doc.entry(0))),)), value=30, row=0),
             document_edit(widget, "events.entries", controller, doc, "replay",
                           lambda d, i: d.set_entry_field(i, "player", 3),
                           identity=PendingIdentity(doc, "player", (("record", id(doc.entry(0))),)), value=3, row=0)]
    opened = []
    original = type(doc).from_bytes

    def from_bytes(*args, **kwargs):
        opened.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(type(doc), "from_bytes", from_bytes)
    binder = map_window.shell.binder
    binder.register_editor("events.entries", widget, prepare=lambda: edits)
    assert binder.pending_invalid() is None and opened == [True]
    assert doc.to_bytes() == before and len(doc._undo) == undo
    binder.commit_pending()
    assert (doc.entry(1).frame, doc.entry(1).player) == (30, 3)
