"""Indeterminate spinboxes under real Qt focus and keyboard events."""

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDoubleSpinBox, QLineEdit, QSpinBox, QVBoxLayout, QWidget

from tededit.controllers.schema import CommitPolicy, Setting, ValueState
from test_ui_bindings import app, bound  # noqa: F401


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
