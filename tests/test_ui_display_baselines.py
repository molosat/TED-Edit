"""Editors compare their text to the live model, including silent mutations."""

import math
import struct
from dataclasses import replace

import pytest

from PySide6.QtCore import QLocale, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDoubleSpinBox

from tededit import fields, kernel
from tededit.cinematic import CinematicDocument, codec
from tededit.controllers.schema import CommitPolicy, Setting
from tededit.document import MapDocument
from tededit.model import MapModel
from tededit.ui import map_view
from tededit.ui.bindings import display_matches, model_text, values_equal
from tededit.ui.settings_dock import FloatSpin
from test_ui_bindings import bound, type_text
from test_environments import environment_map  # noqa: F401
from test_ui_interface_switch import switch
from test_ui_shells import app, fake_3d, make_window, object_map, settings_map, type_pending  # noqa: F401


@pytest.mark.parametrize("spin_type", [QDoubleSpinBox, FloatSpin])
@pytest.mark.parametrize("stored", [float("nan"), float("inf"), -float("inf"), 1000., -1000., 1.25])
def test_model_text_matches_qt_clamping_and_custom_formatting(app, spin_type, stored):
    spin = spin_type()
    spin.setLocale(QLocale(QLocale.Language.German))
    spin.setDecimals(1)
    spin.setRange(-100, 100)
    spin.setPrefix("~")
    spin.setSuffix(" units")
    spin.setSpecialValueText("Unset")
    spin.setValue(stored)
    assert model_text(spin, stored) == spin.text()
    assert display_matches(spin, stored)


def test_values_equal_handles_separately_decoded_nan_components():
    left = {"form": "vector", "value": (float("nan"), 2., float("inf"))}
    right = {"form": "vector", "value": (float("nan"), 2., float("inf"))}
    assert values_equal(left, right)
    assert values_equal(float("nan"), float("nan"))
    assert not values_equal(left, {"form": "vector", "value": (float("nan"), 3., float("inf"))})
    assert not values_equal(float("nan"), float("inf"))
    assert not values_equal(float("inf"), -float("inf"))


@pytest.mark.parametrize("stored", [float("nan"), float("inf"), -float("inf"), 1000., -1000.])
def test_generated_exceptional_number_preserves_model_until_real_edit(app, stored):
    spin = QDoubleSpinBox()
    spin.setRange(-100, 100)
    spin.setKeyboardTracking(False)
    setting = Setting("value", float, stored, "Value", "Test", 0,
                      commit_policy=CommitPolicy.EDITING_FINISHED)
    controller, binder = bound(setting, spin)
    binder.bind(spin, "sample.value")
    try:
        spin.editingFinished.emit()
        assert binder.pending_invalid() is None and binder.commit_pending() == []
        assert values_equal(controller.get("value"), stored) and controller.calls == []
        type_text(spin.lineEdit(), "25")
        QTest.keyClick(spin, Qt.Key.Key_Return)
        assert binder.pending_invalid() is None and binder.commit_pending() == []
        assert controller.get("value") == 25 and controller.calls == [("set", 25.)]
    finally:
        binder.release()


@pytest.mark.parametrize("stored", [float("nan"), float("inf"), -float("inf"),
                                    3.4028234663852886e38, -3.4028234663852886e38],
                         ids=["nan", "positive-infinity", "negative-infinity", "above-range", "below-range"])
@pytest.mark.parametrize("kind", ["cinematic", "map"])
@pytest.mark.parametrize("finish", [False, True], ids=["pending", "return"])
def test_serialized_exceptional_numbers_survive_switch_and_real_edit(
        make_window, object_map, app, monkeypatch, stored, kind, finish):
    window = make_window()
    if kind == "cinematic":
        raw = codec().new_tec(camera=[codec().PositionKey(vector3=(stored, 2., 3.))]).to_bytes()
        doc = CinematicDocument.from_bytes(raw)
        window.cinematics_dock.set_document(doc)

        def spin():
            dock = window.cinematics_dock
            return dock.table.cellWidget(0, dock.columns.index(("vector3", 0)))

        snapshot = lambda: doc.tec.to_bytes()
        history = lambda: doc._undo
        read = lambda: doc.key(0, 0).vector3[0]
        method = "set_key_field"
    else:
        # Inject wire values through the structural fixture, bypassing the
        # kernel's intentional refusal to author non-finite field values.
        tree = kernel.import_kernel_module("ted_format").parse(object_map[1])
        spec = kernel.import_kernel_module("ted_fields").REGISTRY["object.rotation"]
        tree.find_all(spec.paths[0].path + (("m", spec.mini_id),))[0].payload = struct.pack("<3f", 3, 4, stored)
        raw = tree.to_bytes()
        doc = MapDocument.from_bytes(raw)
        marker = map_view.ObjectMarker

        def finite_marker(row: int, model: MapModel, type_name: str | None = None) -> map_view.ObjectMarker:
            # Isolate field bindings from marker geometry: trigonometry cannot
            # draw infinite headings. The document retains the wire rotation.
            objects = tuple(replace(obj, rotation=(0., 0., 0.)) for obj in model.objects)
            return marker(row, replace(model, objects=objects), type_name)

        monkeypatch.setattr(map_view, "ObjectMarker", finite_marker)
        window.show_document(doc)
        window._set_selection([11])
        spin = lambda: window.properties_dock.heading
        snapshot = lambda: doc.preview_bytes
        history = lambda: doc.history.labels
        read = lambda: doc.object(11).rotation[2]
        method = "set_object_fields"
    assert math.isnan(read()) if math.isnan(stored) else read() == stored
    calls = []
    original = getattr(type(doc), method)

    def record(target, *args, **kwargs):
        if target is doc:
            calls.append(args)
        return original(target, *args, **kwargs)

    monkeypatch.setattr(type(doc), method, record)
    for interface in ("modern", "legacy"):
        assert switch(window, app, interface, workspace="2d") == (True, "")
        assert snapshot() == raw and not history() and not doc.dirty and calls == []
    if kind == "map" and not math.isfinite(stored):
        # The map kernel refuses edits whose old payload is non-finite. The
        # Phase 3 field gate surfaces that refusal before editing: the heading
        # editor is disabled with the kernel's reason, so no draft can exist.
        assert not spin().isEnabled() and "non-finite" in spin().toolTip()
        type_pending(spin(), "25")
        ok, message = switch(window, app, "modern", workspace="2d")
        assert ok and message == ""
        assert snapshot() == raw and not history() and not doc.dirty and calls == []
        assert switch(window, app, "legacy", workspace="2d") == (True, "")
        assert snapshot() == raw and not history() and not doc.dirty and calls == []
        return
    type_pending(spin(), "25")
    if finish:
        QTest.keyClick(spin(), Qt.Key.Key_Return)
    for interface in ("modern", "legacy"):
        assert switch(window, app, interface, workspace="2d") == (True, "")
        assert read() == 25 and len(history()) == 1 and doc.dirty and len(calls) == 1
    assert doc.undo() and snapshot() == raw and not doc.dirty


@pytest.mark.parametrize("choices", ["duplicate", "renamed", "reordered"])
def test_environment_choice_identity_survives_equal_labels(make_window, environment_map, monkeypatch, choices):
    tree = kernel.import_kernel_module("ted_format").parse(environment_map[1])
    spec = kernel.import_kernel_module("ted_fields").REGISTRY["env.name"]
    for node in tree.find_all(spec.paths[0].path + (("m", spec.mini_id),)):
        node.payload = spec.codec.encode("Synthetic 0")
    doc = MapDocument.from_bytes(tree.to_bytes())
    window = make_window()
    window.show_document(doc)
    controller = window.controllers.environment
    original = controller.environment_choices
    if choices == "renamed":
        monkeypatch.setattr(controller, "environment_choices", lambda: tuple((value, "Renamed") for value, _ in original()))
        controller.reload()
    elif choices == "reordered":
        monkeypatch.setattr(controller, "environment_choices", lambda: tuple(reversed(original())))
        controller.reload()
    combo = window.settings_dock.environment_current
    assert combo.itemText(0) == combo.itemText(1)
    assert doc.current_environment() == combo.currentData() == 0
    before, history = doc.preview_bytes, len(doc.history.labels)
    combo.setCurrentIndex(combo.findData(1))
    assert doc.current_environment() == combo.currentData() == 1
    assert doc.preview_bytes != before and len(doc.history.labels) == history + 1
    assert doc.undo() and doc.preview_bytes == before


@pytest.mark.parametrize("pending_first", [False, True])
@pytest.mark.parametrize("finish_second", [False, True])
def test_replay_consecutive_position_edits(make_window, app, monkeypatch, pending_first, finish_second):
    window = make_window()
    controller = window.controllers.events
    controller.new()
    doc = controller.document
    doc.add_entry("Move", 10, 0, [])
    doc.set_entry_field(0, "position", (1.25, 2.125, 3.125))
    doc._saved = doc.to_bytes()
    doc._undo.clear()
    dock = window.events_dock
    assert dock.x.value() == 1.3
    before = doc.to_bytes()
    notifications = []
    doc.callbacks.append(lambda *_: notifications.append(True))
    calls = []
    original = doc.set_entry_field

    def set_entry_field(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(doc, "set_entry_field", set_entry_field)
    type_pending(dock.x, "1.2")
    if pending_first:
        assert window.shell.validate_pending() is None
        window.shell.commit_pending()
    else:
        QTest.keyClick(dock.x, Qt.Key.Key_Return)
    assert doc.entry(0).position == (1.2, 2.125, 3.125)
    assert doc.to_bytes() == before and notifications == [] and doc._undo == []
    assert dock.x.value() == 1.2
    assert dock.prepare_pending() == []

    type_pending(dock.x, "1.3")
    if finish_second:
        QTest.keyClick(dock.x, Qt.Key.Key_Return)
        assert doc.entry(0).position[0] == 1.3
    assert switch(window, app, "modern") == (True, "")
    assert doc.entry(0).position == (1.3, 2.125, 3.125)
    assert [(row, field, tuple(value)) for row, field, value in calls] == [
        (0, "position", (1.2, 2.125, 3.125)), (0, "position", (1.3, 2.125, 3.125))]
    assert doc.to_bytes() != before and len(doc._undo) == 1 and notifications == [True]


@pytest.mark.parametrize("pending_first", [False, True])
@pytest.mark.parametrize("finish_second", [False, True])
def test_cinematic_consecutive_edits_with_equal_f32_bytes(make_window, app, pending_first, finish_second):
    window = make_window()
    dock = window.cinematics_dock
    doc = CinematicDocument(codec().new_tec(camera=[codec().PositionKey(vector3=(100000., 2., 3.))]))
    dock.set_document(doc)
    column = dock.columns.index(("vector3", 0))
    spin = dock.table.cellWidget(0, column)
    before = doc.tec.to_bytes()
    notifications = []
    doc.callbacks.append(lambda *_: notifications.append(True))
    type_pending(spin, "100000.001")
    if pending_first:
        assert window.shell.validate_pending() is None
        window.shell.commit_pending()
    else:
        QTest.keyClick(spin, Qt.Key.Key_Return)
    assert doc.key(dock.slot_id, 0).vector3[0] == 100000.001
    assert doc.tec.to_bytes() == before and notifications == [] and doc._undo == []
    assert spin.value() == 100000.001
    assert dock.prepare_pending() == []
    type_pending(spin, "100000")
    if finish_second:
        QTest.keyClick(spin, Qt.Key.Key_Return)
        assert doc.key(dock.slot_id, 0).vector3[0] == 100000.
    assert switch(window, app, "modern") == (True, "")
    assert doc.key(0, 0).vector3 == (100000., 2., 3.)
    assert doc.tec.to_bytes() == before and notifications == [] and doc._undo == []


def test_generated_consecutive_edits_without_controller_notification(app):
    spin = QDoubleSpinBox()
    spin.setDecimals(1)
    spin.setKeyboardTracking(False)
    setting = Setting("value", float, 1.25, "Value", "Test", 0,
                      commit_policy=CommitPolicy.EDITING_FINISHED)
    controller, binder = bound(setting, spin)
    binder.bind(spin, "sample.value")
    # Record-backed controllers can accept a write without emitting changed.
    controller.blockSignals(True)
    try:
        for text in ("1.2", "1.3"):
            type_text(spin.lineEdit(), text)
            QTest.keyClick(spin, Qt.Key.Key_Return)
            assert controller.get("value") == float(text)
            assert binder.pending_invalid() is None and binder.commit_pending() == []
        assert controller.calls == [("set", 1.2), ("set", 1.3)]
    finally:
        binder.release()


@pytest.mark.parametrize("pending", [False, True])
def test_settings_equal_encoded_commit_consumes_display(make_window, settings_map, pending):
    window = make_window()
    window.show_document(settings_map[0])
    dock, doc = window.settings_dock, window.document
    editor = dock.editors["camera.pitch"]
    before = doc.preview_bytes
    type_pending(editor.spins[0], "50.0000001")
    if pending:
        assert window.shell.validate_pending() is None
        window.shell.commit_pending()
    else:
        QTest.keyClick(editor.spins[0], Qt.Key.Key_Return)
    assert doc.preview_bytes is before and fields.read_value(doc, "camera.pitch") == 50
    assert editor.spins[0].text() == editor.spins[0].textFromValue(fields.read_value(doc, "camera.pitch"))
    assert dock.prepare_pending() == []


@pytest.mark.parametrize("pending", [False, True])
def test_properties_equal_encoded_commit_consumes_display(make_window, object_map, pending):
    window = make_window()
    window.show_document(object_map[0])
    doc = window.document
    doc.rotate_object(11, 100000.)
    window._set_selection([11])
    window.flush_chrome()
    dock = window.properties_dock
    before = doc.preview_bytes
    type_pending(dock.heading, "100000.001")
    if pending:
        assert window.shell.validate_pending() is None
        window.shell.commit_pending()
    else:
        QTest.keyClick(dock.heading, Qt.Key.Key_Return)
    assert doc.preview_bytes is before and doc.object(11).rotation[2] == 100000.
    window.flush_chrome()
    assert dock.heading.value() == 100000.
    assert dock.prepare_pending() == []


@pytest.mark.parametrize("source", ["selection", "delegate"])
@pytest.mark.parametrize("finish", [False, True])
def test_replay_cross_editor_silent_position_change(make_window, object_map, app, source, finish):
    window = make_window()
    window.show_document(object_map[0])
    window.document.move_object(11, 1.2, 2.125)
    window._set_selection([11])
    controller = window.controllers.events
    controller.new()
    doc = controller.document
    doc.add_entry("Move", 10, 0, [])
    # Match the selected object's other axes to isolate an unchanged-byte X edit.
    position = window.document.object(11).position
    doc.set_entry_field(0, "position", (1.25, *position[1:]))
    dock = window.events_dock
    before, undo = doc.to_bytes(), len(doc._undo)
    if source == "selection":
        dock.position_from_selection()
    else:
        dock.show()
        dock.raise_()
        dock.table.editItem(dock.table.item(0, 4))
        app.processEvents()
        editor = dock.pending_delegate.active[0]
        type_pending(editor, "1.20")
        QTest.keyClick(editor, Qt.Key.Key_Return)
        app.processEvents()
    assert doc.entry(0).position[0] == pytest.approx(1.2)
    assert doc.to_bytes() == before and len(doc._undo) == undo
    assert dock.prepare_pending() == []
    type_pending(dock.x, "1.3")
    if finish:
        QTest.keyClick(dock.x, Qt.Key.Key_Return)
    assert switch(window, app, "modern") == (True, "")
    assert doc.entry(0).position[0] == 1.3
    assert len(doc._undo) == undo + 1


def test_prepared_properties_refresh_current_object(make_window, object_map):
    window = make_window()
    window.show_document(object_map[0])
    window.controllers.session_controller.set("tool", "Select", force=True)
    window._set_selection([11])
    window.flush_chrome()
    dock, doc = window.properties_dock, window.document
    type_pending(dock.x, "35")
    edits = dock.prepare_pending()
    assert len(edits) == 1
    window._set_selection([12])
    window.flush_chrome()
    assert dock.x.value() == 80
    for edit in edits:
        edit.validate()
        edit.commit()
    assert doc.object(11).position[0] == 35
    assert doc.object(12).position[0] == dock.x.value() == 80
    assert dock.prepare_pending() == []
    type_pending(dock.x, "35")
    edits = dock.prepare_pending()
    assert len(edits) == 1
    edits[0].validate()
    edits[0].commit()
    assert doc.object(12).position[0] == 35
    assert dock.prepare_pending() == []


def test_prepared_position_refresh_current_replay_record(make_window):
    window = make_window()
    controller = window.controllers.events
    controller.new()
    doc, dock = controller.document, window.events_dock
    doc.add_entry("Move", 10, 0, [])
    doc.add_entry("Move", 20, 0, [])
    doc.set_entry_field(1, "position", (80., 0., 0.))
    dock.table.selectRow(0)
    type_pending(dock.x, "35")
    edits = dock.prepare_pending()
    assert len(edits) == 1
    dock.table.selectRow(1)
    for edit in edits:
        edit.validate()
        edit.commit()
    assert doc.entry(0).position[0] == 35
    assert dock.table.currentRow() == 1
    assert doc.entry(1).position[0] == dock.x.value() == 80
    assert dock.prepare_pending() == []
    type_pending(dock.x, "35")
    edits = dock.prepare_pending()
    assert len(edits) == 1
    edits[0].validate()
    edits[0].commit()
    assert doc.entry(1).position[0] == 35
    assert dock.prepare_pending() == []


@pytest.mark.parametrize("value", [1.25, 1.35, 2.125, 0.05, 10.0])
@pytest.mark.parametrize("finish", [False, True])
def test_display_neighbours_commit_once(make_window, value, finish, monkeypatch):
    window = make_window()
    controller = window.controllers.events
    controller.new()
    doc, dock = controller.document, window.events_dock
    doc.add_entry("Move", 10, 0, [])
    calls = []
    original = doc.set_entry_field

    def commit(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(doc, "set_entry_field", commit)
    for direction in (-1, 1):
        original(0, "position", (value, 2.125, 3.125))
        dock.refresh()
        assert dock.prepare_pending() == []
        shown = dock.x.text()
        type_pending(dock.x, shown)
        assert dock.prepare_pending() == []
        neighbour = float(shown) + direction * dock.x.singleStep()
        type_pending(dock.x, dock.x.textFromValue(neighbour))
        if finish:
            QTest.keyClick(dock.x, Qt.Key.Key_Return)
        else:
            edits = dock.prepare_pending()
            assert len(edits) == 1
            edits[0].validate()
            edits[0].commit()
        assert len(calls) == 1
        assert doc.entry(0).position == (pytest.approx(neighbour), 2.125, 3.125)
        assert dock.prepare_pending() == []
        QTest.keyClick(dock.x, Qt.Key.Key_Return)
        assert len(calls) == 1
        calls.clear()
