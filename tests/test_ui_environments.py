"""Offscreen environment controls, target refresh and .tee file dialogs."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication, QFileDialog, QPushButton

from tededit import fields, kernel
from tededit.document import MapDocument
from tededit.ui.settings_dock import EnvironmentEditor, SettingsDock
from test_environments import environment_map, settings_map, state, fx


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def dock(app, environment_map):
    widget = SettingsDock()
    widget.configure(environment_map[0])
    widget.show()
    app.processEvents()
    yield widget
    widget.configure(None)
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def assert_counts(dock, count):
    assert dock.environment_available.text() == str(count)
    assert dock.environment_current.count() == count
    for group, selector in dock.selectors.items():
        if group.startswith("Environment/"):
            assert selector.count() == count


def test_buttons_current_combo_target_and_history(dock, environment_map):
    doc, raw = environment_map
    assert_counts(dock, 2)
    assert dock.environment_current.currentData() == 0
    assert dock.environment_current.itemText(1) == "Synthetic 1"
    target = dock.selectors["Environment/Lighting"]
    target.setCurrentIndex(1)
    assert doc.current_environment() == 0 and doc.preview_bytes == raw
    dock.environment_current.setCurrentIndex(1)
    assert doc.current_environment() == 1 and doc.history.labels == ("Select environment",)
    assert target.currentData() == {"env": 1}
    dock.environment_buttons["add"].click()
    assert_counts(dock, 3)
    assert dock.environment_current.currentData() == 2
    assert dock.environment_current.currentText() == "Environment 3"
    assert target.currentData() == {"env": 1}
    target.setCurrentIndex(2)
    spin = dock.editors["env.sun_intensity"].spins[0]
    spin.setValue(.375)
    spin.editingFinished.emit()
    assert fields.read_value(doc, "env.sun_intensity", {"env": 2}) == .375
    dock.force_fill.click()
    dock.environment_buttons["mirror_sun"].click()
    assert doc.history.labels[-1] == "Mirror Sun"
    dock.environment_buttons["remove"].click()
    assert_counts(dock, 2)
    assert dock.environment_current.currentData() == 1
    assert target.currentData() == {"env": 0}
    assert doc.undo()
    assert_counts(dock, 3)
    assert dock.environment_current.currentData() == 2
    assert doc.redo()
    assert_counts(dock, 2)
    dock.environment_buttons["remove"].click()
    assert_counts(dock, 1)
    assert not dock.environment_buttons["remove"].isEnabled()
    before = state(doc)
    dock.environment_buttons["remove"].click()
    assert state(doc) == before
    assert dock.environment_buttons["add"].isEnabled()


def test_read_only_and_kernel_unsupported_disable_controls(dock, environment_map, monkeypatch):
    doc, _ = environment_map
    monkeypatch.setattr(MapDocument, "editable", property(lambda self: False))
    dock.refresh()
    assert not dock.environment_current.isEnabled()
    assert all(not button.isEnabled() for button in dock.environment_buttons.values())
    before = state(doc)
    for button in dock.environment_buttons.values():
        button.click()
    assert state(doc) == before
    dock.configure(MapDocument.from_bytes(fx.space_map()))
    assert dock.environment_available.text() == "Unavailable"
    assert all(not button.isEnabled() for button in dock.environment_buttons.values())


def test_save_exports_preview_with_tee_suffix(dock, environment_map, monkeypatch, tmp_path):
    doc, _ = environment_map
    doc.add_environment()
    expected = doc.export_environment_set()
    path = tmp_path / "export"
    calls = []
    def dialog(*args):
        calls.append(args)
        return str(path), ""
    monkeypatch.setattr(QFileDialog, "getSaveFileName", dialog)
    before = state(doc)
    dock.environment_buttons["save"].click()
    assert path.with_suffix(".tee").read_bytes() == expected
    assert state(doc) == before and not dock.notice.text()
    assert calls[0][-1] == "Environment Sets (*.tee)"


@pytest.mark.parametrize("action", ["load", "merge"])
def test_load_merge_file_dialog_and_target_counts(dock, environment_map, monkeypatch, tmp_path, action):
    doc, raw = environment_map
    env = kernel.import_kernel_module("ted_envsets")
    tee = env.export_tee(env.add_env(raw))
    path = tmp_path / "incoming.tee"
    path.write_bytes(tee)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    dock.environment_buttons[action].click()
    expected = getattr(env, f"{action}_tee")(raw, tee)
    assert doc.preview_bytes == expected and not dock.notice.text()
    assert_counts(dock, 3 if action == "load" else 5)
    assert doc.undo() and doc.preview_bytes == raw
    assert_counts(dock, 2)
    assert doc.redo() and doc.preview_bytes == expected
    assert_counts(dock, 3 if action == "load" else 5)


@pytest.mark.parametrize("action", ["save", "load", "merge"])
def test_file_dialog_cancel_preserves_redo(dock, environment_map, monkeypatch, action):
    doc, _ = environment_map
    doc.add_environment()
    doc.undo()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: ("", ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: ("", ""))
    before = state(doc)
    dock.environment_buttons[action].click()
    assert state(doc) == before and doc.can_redo


@pytest.mark.parametrize("action", ["load", "merge"])
@pytest.mark.parametrize("failure", ["invalid", "missing"])
def test_file_errors_use_dock_notice_and_preserve_redo(dock, environment_map, monkeypatch, tmp_path, action, failure):
    doc, _ = environment_map
    doc.add_environment()
    doc.undo()
    path = tmp_path / "invalid.tee"
    if failure == "invalid":
        path.write_bytes(b"bad")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    before = state(doc)
    dock.environment_buttons[action].click()
    assert state(doc) == before and doc.can_redo
    assert ("environment-refused: invalid-tee" if failure == "invalid" else "FileNotFoundError") in dock.notice.text()
    assert_counts(dock, 2)


def test_select_refusal_restores_combo(dock, environment_map, monkeypatch):
    doc, _ = environment_map
    def refuse(index):
        raise kernel.WriteRefusal("environment-refused", "selection rejection")
    monkeypatch.setattr(doc, "select_environment", refuse)
    before = state(doc)
    dock.environment_current.setCurrentIndex(1)
    assert state(doc) == before and dock.environment_current.currentData() == 0
    assert "selection rejection" in dock.notice.text()


def test_environment_reason_and_fractional_rgb(app: QApplication, environment_map: tuple[MapDocument, bytes]) -> None:
    editor = EnvironmentEditor(compact=True)
    try:
        editor.configure(MapDocument.from_bytes(fx.space_map()))
        _, reason = editor.controller.environment_count()
        assert reason and editor.environment_available.text() == reason
        document, _ = environment_map
        target = {"env": 0}
        field = "env.fog_color"
        document.set_field(field, target, (100.125 / 255, 32.75 / 255, 16.5 / 255))
        editor.configure(document)
        colour = editor.editors[field]
        assert colour.colour.accessibleName() == colour.spec.label
        disclosure = colour.findChild(QPushButton, "colourChannels")
        assert disclosure is not None and not disclosure.isChecked()
        assert all(not spin.isVisibleTo(colour) for spin in colour.spins)
        before = fields.read_value(document, field, target)
        disclosure.click()
        assert all(spin.isVisibleTo(colour) for spin in colour.spins)
        colour.spins[0].editingFinished.emit()
        assert fields.read_value(document, field, target) == before
        colour.spins[0].setValue(101.375)
        colour.spins[0].editingFinished.emit()
        assert fields.read_value(document, field, target) == pytest.approx((101.375 / 255, *before[1:]))
    finally:
        editor.release()
        editor.deleteLater()
