"""LF13 pins shared Legacy control geometry alongside the windows-QPA pixels.
These offscreen checks do not style Modern or use persistent settings.
"""

# ruff: noqa: F811 -- shared app fixture is deliberately imported.
import pytest
from PySide6.QtCore import QRect
from PySide6.QtGui import QColor, QImage, QPalette
from PySide6.QtWidgets import (
    QAbstractSpinBox, QApplication, QComboBox, QMenuBar, QSpinBox, QStyle,
    QStyleOptionSpinBox, QTreeWidget,
)
from test_ui_shells import app  # noqa: F401
from tededit.ui.classic import style

CONTROL_WIDTH_PX = 120
CONTROL_HEIGHT_PX = 24
CONTROL_MAXIMUM = 10


def test_menu_mnemonics_start_hidden(app: QApplication) -> None:
    bar: QMenuBar = QMenuBar()
    bar.addMenu("&File")
    style.apply_classic(bar)
    assert not bar.style().styleHint(QStyle.StyleHint.SH_UnderlineShortcut, None, bar)
    bar.close()


@pytest.mark.parametrize("value", (0, CONTROL_MAXIMUM))
def test_spinner_buttons_are_inside_the_complete_field_frame(app: QApplication, value: int) -> None:
    spin: QSpinBox = QSpinBox()
    spin.setRange(0, CONTROL_MAXIMUM)
    spin.setValue(value)
    spin.resize(CONTROL_WIDTH_PX, CONTROL_HEIGHT_PX)
    style.apply_classic(spin)
    option: QStyleOptionSpinBox = QStyleOptionSpinBox()
    spin.initStyleOption(option)
    up: QRect = spin.style().subControlRect(QStyle.ComplexControl.CC_SpinBox, option,
                                    QStyle.SubControl.SC_SpinBoxUp, spin)
    down: QRect = spin.style().subControlRect(QStyle.ComplexControl.CC_SpinBox, option,
                                      QStyle.SubControl.SC_SpinBoxDown, spin)
    assert up.top() > spin.rect().top()
    assert down.bottom() < spin.rect().bottom()
    assert up.right() < spin.rect().right()
    assert up.bottom() + 1 == down.top()
    disabled_step: QAbstractSpinBox.StepEnabledFlag = (
        QAbstractSpinBox.StepEnabledFlag.StepDownEnabled if value == 0
        else QAbstractSpinBox.StepEnabledFlag.StepUpEnabled)
    assert not option.stepEnabled & disabled_step
    spin.close()


def test_combo_uses_the_lighter_reference_outline(app: QApplication) -> None:
    combo: QComboBox = QComboBox()
    combo.addItem("Circle")
    combo.resize(CONTROL_WIDTH_PX, CONTROL_HEIGHT_PX)
    style.apply_classic(combo)
    combo.show()
    app.processEvents()
    image: QImage = combo.grab().toImage()
    assert image.pixelColor(0, image.height() // 2).name() == style.COMBO_FRAME_COLOUR
    combo.close()


def test_item_view_restores_its_viewport_palette_and_autofill(app: QApplication) -> None:
    view: QTreeWidget = QTreeWidget()
    original_palette: QPalette = QPalette(view.viewport().palette())
    original_palette.setColor(QPalette.ColorRole.Base, QColor("#123456"))
    view.viewport().setPalette(original_palette)
    view.viewport().setAutoFillBackground(False)
    style.apply_classic(view)
    assert view.viewport().autoFillBackground()
    assert view.viewport().palette().color(QPalette.ColorRole.Base).name() == style.BASE_COLOUR
    style.remove_classic(view)
    assert not view.viewport().autoFillBackground()
    assert view.viewport().palette().color(QPalette.ColorRole.Base) == original_palette.color(QPalette.ColorRole.Base)
    view.close()
