"""Stepping an indeterminate value is an edit, finished on real focus loss."""

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (QDoubleSpinBox, QLineEdit, QSpinBox, QStyle,
                               QStyleOptionSpinBox, QVBoxLayout, QWidget)

from tededit.controllers.schema import CommitPolicy, Setting, ValueState
from test_ui_bindings import app, bound  # noqa: F401


@pytest.mark.parametrize("spin_type", [QSpinBox, QDoubleSpinBox])
@pytest.mark.parametrize("state", [ValueState.MIXED, ValueState.UNSET])
@pytest.mark.parametrize("interaction", ["keys", "wheel", "button", "stepBy"])
@pytest.mark.parametrize("steps", [1, 2])
def test_indeterminate_steps_finish_once(app, spin_type, state, interaction, steps):
    body = QWidget()
    layout = QVBoxLayout(body)
    other, spin = QLineEdit(), spin_type()
    layout.addWidget(other)
    layout.addWidget(spin)
    spin.setKeyboardTracking(True)
    setting = Setting("value", int if spin_type is QSpinBox else float, 10,
                      "Value", "Test", 0, commit_policy=CommitPolicy.EDITING_FINISHED,
                      value_state=lambda c: c.state)
    controller, binder = bound(setting, spin)
    binder.bind(spin, "sample.value")
    controller.state = state
    controller.refresh()  # leave the hidden previous numeric value at 10
    body.show()
    body.activateWindow()
    try:
        other.setFocus()
        app.processEvents()
        spin.setFocus()
        app.processEvents()
        assert spin.hasFocus() and spin.lineEdit().text() == ""
        if interaction == "keys":
            for _ in range(steps):
                QTest.keyClick(spin, Qt.Key.Key_Up)
        elif interaction == "wheel":
            point = spin.rect().center()
            event = QWheelEvent(QPointF(point), QPointF(spin.mapToGlobal(point)),
                                QPoint(), QPoint(0, 120), Qt.MouseButton.NoButton,
                                Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
            for _ in range(steps):
                app.sendEvent(spin, event)
        elif interaction == "button":
            option = QStyleOptionSpinBox()
            spin.initStyleOption(option)
            rect = spin.style().subControlRect(QStyle.ComplexControl.CC_SpinBox, option,
                                              QStyle.SubControl.SC_SpinBoxUp, spin)
            for _ in range(steps):
                QTest.mouseClick(spin, Qt.MouseButton.LeftButton, pos=rect.center())
        else:
            for _ in range(steps):
                spin.stepBy(1)
        expected = spin.value()
        assert spin.lineEdit().text() and expected == 10 + steps - 1
        assert controller.calls == [] and controller.get("value") == 10
        other.setFocus()
        app.processEvents()
        assert other.hasFocus()
        assert controller.calls == [("set", expected)]
        assert controller.get("value") == spin.value() == expected
        assert spin.property("valueState") == "concrete"
        spin.setFocus()
        QTest.keyClick(spin, Qt.Key.Key_Return)
        other.setFocus()
        app.processEvents()
        assert controller.calls == [("set", expected)]
    finally:
        binder.release()
        body.close()
        body.deleteLater()
