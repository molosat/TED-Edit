"""Keyboard and focus regressions for controller-backed editors."""

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDoubleSpinBox, QLineEdit, QSpinBox, QVBoxLayout, QWidget

from tededit.controllers.schema import CommitPolicy, Setting, ValueState
from test_ui_bindings import bound
from test_ui_editor import app, window  # noqa: F401
from test_features import feature_map, settings_map  # noqa: F401


@pytest.mark.parametrize("position, inserted, expected", [
    (0, "New ", "New Alpha"),
    (2, "new ", "Alnew pha"),
])
def test_feature_name_keyboard_edit_keeps_cursor_and_undo(
        window, app, feature_map, position, inserted, expected):
    doc, _ = feature_map
    window.show_document(doc)
    dock = window.features_dock
    dock.select("zones", 0)
    window.activateWindow()
    app.processEvents()
    line = dock.controls["zones"]["name"]
    assert isinstance(line, QLineEdit) and not line.isReadOnly()
    line.setFocus()
    app.processEvents()
    assert line.hasFocus() and line.text() == "Alpha"
    line.setCursorPosition(position)
    QTest.keyClicks(line, inserted)
    cursor = position + len(inserted)
    assert line.text() == expected and line.cursorPosition() == cursor
    assert window.controllers.zones.get("name") == expected
    assert doc.zones[0].name == "Alpha"
    assert line.isUndoAvailable()

    QTest.keyClick(line, Qt.Key.Key_Backspace)
    deleted = expected[:cursor - 1] + expected[cursor:]
    assert line.text() == deleted and line.cursorPosition() == cursor - 1
    assert window.controllers.zones.get("name") == deleted
    QTest.keyClick(line, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert line.text() == expected and line.cursorPosition() == cursor
    assert window.controllers.zones.get("name") == expected
    QTest.keyClick(line, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert line.text() == "Alpha" and line.cursorPosition() == position
    assert window.controllers.zones.get("name") == "Alpha"

    QTest.keyClicks(line, inserted)
    assert line.text() == expected and line.cursorPosition() == cursor
    button = dock.commands["zones"]["Apply parameters"]
    assert button.isEnabled()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    assert doc.zones[0].name == expected and doc.can_undo


@pytest.mark.parametrize("spin_type", [QSpinBox, QDoubleSpinBox])
@pytest.mark.parametrize("state, step", [
    *((ValueState.CONCRETE, step) for step in ("up", "down", "wheel", "stepBy", "button")),
    *((state, "untouched") for state in ValueState),
])
def test_finished_spin_steps_commit_once_on_focus_loss(app, spin_type, state, step):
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
    controller.state = state
    binder.bind(spin, "sample.value")
    body.show()
    body.activateWindow()
    try:
        other.setFocus()
        app.processEvents()
        spin.setFocus()
        app.processEvents()
        assert spin.hasFocus() and controller.calls == []
        if step in ("up", "down"):
            QTest.keyClick(spin, Qt.Key.Key_Up if step == "up" else Qt.Key.Key_Down)
        elif step == "wheel":
            point = spin.rect().center()
            event = QWheelEvent(QPointF(point), QPointF(spin.mapToGlobal(point)),
                                QPoint(), QPoint(0, 120), Qt.MouseButton.NoButton,
                                Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
            app.sendEvent(spin, event)
        elif step == "stepBy":
            spin.stepBy(1)
        elif step == "button":
            from PySide6.QtWidgets import QStyle, QStyleOptionSpinBox
            option = QStyleOptionSpinBox()
            spin.initStyleOption(option)
            rect = spin.style().subControlRect(QStyle.ComplexControl.CC_SpinBox, option,
                                              QStyle.SubControl.SC_SpinBoxUp, spin)
            QTest.mouseClick(spin, Qt.MouseButton.LeftButton, pos=rect.center())
        expected = 9 if step == "down" else 11
        if step != "untouched":
            assert spin.value() == expected
        assert controller.get("value") == 10 and controller.calls == []
        other.setFocus()
        app.processEvents()
        assert other.hasFocus()
        if step == "untouched":
            assert controller.calls == [] and controller.get("value") == 10
            if state is not ValueState.CONCRETE:
                assert spin.lineEdit().text() == ""
        else:
            assert controller.get("value") == expected
            assert controller.calls == [("set", expected)]
            spin.setFocus()
            QTest.keyClick(spin, Qt.Key.Key_Return)
            other.setFocus()
            app.processEvents()
            assert controller.calls == [("set", expected)]
    finally:
        binder.release()
        body.close()
        body.deleteLater()
