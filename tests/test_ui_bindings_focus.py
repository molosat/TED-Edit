"""Indeterminate spinboxes under real Qt focus and keyboard events."""

import pytest
from collections.abc import Callable

pytest.importorskip("PySide6")
from PySide6.QtCore import QLocale, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDoubleSpinBox, QLineEdit, QSpinBox, QVBoxLayout, QWidget

from tededit.controllers.base import ToolController
from tededit.controllers.schema import PERCENT_RATIO_PRESENTATION, CommitPolicy, Setting, ValueState
from tededit.document import MapDocument
from tededit.ui.main_window import MainWindow
from tededit.ui.settings_dock import FloatSpin
from tededit.ui.shells.right_panel import RightPanel
from tededit.ui.theme.widgets import ValueSlider
from editing_helpers import fake_3d, land_map, make_window, settings_map  # noqa: F401
from test_features import feature_map  # noqa: F401
from test_ui_bindings import app, bound  # noqa: F401
from test_ui_interface_switch import switch


@pytest.mark.parametrize(("entry", "key", "selector", "command"), (
    ("Tracks", "tracks.point_width", "point", "set_point"),
    ("Tracks", "tracks.track_width", "point", "set_width"),
    ("AI Zones", "zones.value", "hints", "set_hint_value"),
))
def test_numeric_draft_does_not_follow_a_point_or_hint_selection(
    app: QApplication, make_window: Callable[[], MainWindow], feature_map: tuple[MapDocument, bytes],
    entry: str, key: str, selector: str, command: str,
) -> None:
    document, _ = feature_map
    window: MainWindow = make_window()
    window.show_document(document)
    assert switch(window, app, "modern")[0]
    assert window.shell.activate_entry(entry)
    controller: ToolController
    setting: Setting
    controller, setting = window.controllers.registry.setting(key)
    assert controller.set("record", 0)
    assert controller.set(selector, 0)
    panel: RightPanel = window.shell.right_panel
    panel.focus_details(controller.id)
    control: ValueSlider = panel.controls[key]
    control.inner.selectAll()
    QTest.keyClicks(control.inner, "19")
    assert controller.set(selector, 1)
    selected_value: float = controller.get(setting.name)
    before: bytes = document.preview_bytes
    QTest.keyClick(control.inner, Qt.Key.Key_Return)
    assert controller.get(setting.name) == selected_value
    controller.execute(command)
    assert document.preview_bytes == before


@pytest.mark.parametrize("state", [ValueState.MIXED, ValueState.UNSET])
@pytest.mark.parametrize("tracking", [False, True])
@pytest.mark.parametrize("policy", [CommitPolicy.IMMEDIATE, CommitPolicy.EDITING_FINISHED])
@pytest.mark.parametrize("spin_type", [QSpinBox, QDoubleSpinBox])
@pytest.mark.parametrize("finish", ["return", "focus"])
def test_indeterminate_spin_survives_focus_and_same_value_edit(app, state, tracking, policy, spin_type, finish):
    body = QWidget()
    layout = QVBoxLayout(body)
    other, spin = QLineEdit(), spin_type()
    layout.addWidget(other)
    layout.addWidget(spin)
    spin.setKeyboardTracking(tracking)
    setting = Setting("value", int if spin_type is QSpinBox else float, 10,
                      "Value", "Test", 0, commit_policy=policy, value_state=lambda c: c.state)
    controller, binder = bound(setting, spin)
    binder.bind(spin, "sample.value")
    controller.state = state
    controller.refresh()  # the hidden previous spin value is 10
    body.show()
    body.activateWindow()
    try:
        other.setFocus()
        app.processEvents()
        for _ in range(2):
            spin.setFocus()
            app.processEvents()
            assert spin.hasFocus()
            assert spin.lineEdit().text() == ""
            other.setFocus()
            app.processEvents()
            assert other.hasFocus()
            assert spin.lineEdit().text() == ""
            assert spin.lineEdit().placeholderText() == state.value.title()
            assert controller.calls == [] and controller.get("value") == 10

        spin.setFocus()
        QTest.keyClicks(spin, "10")
        if finish == "return":
            QTest.keyClick(spin, Qt.Key.Key_Return)
        other.setFocus()
        app.processEvents()
        assert controller.get("value") == 10
        assert controller.calls.count(("set", 10)) == 1
        assert spin.property("valueState") == "concrete"
        calls = list(controller.calls)
        spin.setFocus()
        other.setFocus()
        app.processEvents()
        assert controller.calls == calls
    finally:
        binder.release()
        body.close()
        body.deleteLater()


def test_explicit_spin_can_return_its_draft_to_the_original_value(app):
    spin = QSpinBox()
    controller, binder = bound(Setting("value", int, 10, "Value", "Test", 0,
                                      commit_policy=CommitPolicy.EXPLICIT), spin)
    try:
        binder.bind(spin, "sample.value")
        spin.stepUp()
        spin.stepDown()
        assert controller.calls == []
        assert binder.commit_pending()
        assert controller.get("value") == spin.value() == 10
        assert controller.calls == [("set", 10)]
    finally:
        binder.release()


def test_refresh_preserves_raw_and_draft(
    app: QApplication, make_window: Callable[[], MainWindow], land_map: MapDocument,
) -> None:
    window: MainWindow = make_window()
    window.show_document(land_map)
    assert switch(window, app, "modern")[0]
    window.shell.activate_entry("Water")
    window.shell.hint.close_hint()
    panel = window.shell.right_panel
    panel.focus_details("water")
    water = window.controllers.water
    precise = 12.345678
    assert water.set("table_height", precise)
    raw: float = water.get("table_height")
    history: tuple[str, ...] = land_map.history.labels
    control = panel.controls["water.table_height"]
    editor: QLineEdit = control.draft_focus_widget() if hasattr(control, "draft_focus_widget") else control.lineEdit()
    window.activateWindow()
    panel.pin_button.setFocus()
    app.processEvents()
    assert editor.text() == "12.346"
    editor.setFocus()
    app.processEvents()
    assert float(editor.text()) == raw
    window.shell.binder.refresh()
    panel.pin_button.setFocus()
    app.processEvents()
    assert editor.text() == "12.346"
    window.shell.activate_entry("Height")
    window.shell.activate_entry("Water")
    assert water.get("table_height") == raw and land_map.history.labels == history
    assert switch(window, app, "legacy")[0]
    assert switch(window, app, "modern")[0]
    assert water.get("table_height") == raw and land_map.history.labels == history

    panel = window.shell.right_panel
    panel.focus_details("water")
    control = panel.controls["water.table_height"]
    for state in (ValueState.MIXED, ValueState.UNSET):
        control.set_value_state(state)
        editor = control.draft_focus_widget()
        editor.setFocus()
        panel.pin_button.setFocus()
        assert editor.text() == "" and editor.placeholderText() == state.value.title()
    window.shell.binder.refresh()
    editor.setFocus()
    editor.selectAll()
    QTest.keyClicks(editor, "-")
    window.shell.binder.refresh()
    accepted, reason = switch(window, app, "legacy")
    assert not accepted and reason
    assert editor.text() == "-" and land_map.history.labels == history
    QTest.keyClick(editor, Qt.Key.Key_Escape)

    editor.selectAll()
    QTest.keyClicks(editor, "35.125")
    replacement: MapDocument = MapDocument.from_bytes(land_map.preview_bytes, "replacement.ted")
    window.show_document(replacement)
    app.processEvents()
    assert switch(window, app, "legacy")[0]
    assert water.get("table_height") == raw and replacement.history.labels == ()


def test_native_number_preserves_exact_percent_and_invalid_draft(app: QApplication) -> None:
    parent = QWidget()
    layout = QVBoxLayout(parent)
    spin = FloatSpin(parent, presentation=PERCENT_RATIO_PRESENTATION)
    spin.setLocale(QLocale(QLocale.Language.German))
    spin.setRange(0, 1)
    other = QLineEdit(parent)
    layout.addWidget(other)
    layout.addWidget(spin)
    ratio = .2512345
    spin.load_number(ratio)
    parent.show()
    parent.activateWindow()
    other.setFocus()
    app.processEvents()
    assert spin.text() == "25,1%"
    spin.setFocus()
    assert spin.text() == "25,12345%"
    other.setFocus()
    assert spin.text() == "25,1%" and spin.read_number_draft() == ratio
    assert not spin.has_number_draft()

    spin.setFocus()
    spin.selectAll()
    QTest.keyClicks(spin.lineEdit(), "150,5%")
    assert not spin.check_number_draft()
    QTest.keyClick(spin, Qt.Key.Key_Up)
    other.setFocus()
    assert spin.text() == "150,5%" and not spin.check_number_draft()
    parent.close()
    parent.deleteLater()
