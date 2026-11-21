"""LF10 checks Legacy widget pixels and original-first menu groups.
The existing shell fixtures isolate settings and substitute the renderer.
"""

# ruff: noqa: F811 -- shared fixtures intentionally match test arguments.
from collections.abc import Callable

import pytest
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QAction, QColor, QImage, QPainter, QPalette
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QLineEdit,
                               QListWidget, QRadioButton, QSpinBox, QStyle, QStyleOptionButton,
                               QTableWidget, QToolBar, QToolButton, QTreeWidget, QWidget)
from test_ui_shells import app, fake_3d, make_map, make_window  # noqa: F401

from tededit.ui.classic import style
from tededit.ui.classic.menus import ClassicMenus
from tededit.ui.main_window import MainWindow

CAPTURE_SCALE_RATIO = 1.5
CONTROL_WIDTH_PX = 120
CONTROL_HEIGHT_PX = 30
INDICATOR_CAPTURE_SIZE_PX = 20
WINDOW_WIDTH_PX = round(2560 / CAPTURE_SCALE_RATIO)
WINDOW_HEIGHT_PX = 900
CAPTION_EDGE_TOLERANCE_PX = 1
INDICATOR_BORDER_MAX_CHANNEL = 200


@pytest.mark.parametrize("kind", (QListWidget, QTreeWidget, QTableWidget))
@pytest.mark.parametrize("enabled", (True, False))
def test_item_view_grabs_white_with_native_window_role(
    app: QApplication, kind: type[QAbstractItemView], enabled: bool,
) -> None:
    view: QAbstractItemView = kind()
    view.setEnabled(enabled)
    style.apply_classic(view)
    view.viewport().setBackgroundRole(QPalette.ColorRole.Window)
    view.show()
    app.processEvents()
    image: QImage = view.viewport().grab().toImage()
    assert image.pixelColor(image.rect().center()).name() == "#ffffff"
    view.close()


@pytest.mark.parametrize("kind", (QCheckBox, QRadioButton))
@pytest.mark.parametrize("checked", (False, True))
def test_indicator_owns_capture_size_and_pixels(app: QApplication, kind: type[QWidget], checked: bool) -> None:
    control: QWidget = kind()
    control.setChecked(checked)
    control.resize(CONTROL_WIDTH_PX, CONTROL_HEIGHT_PX)
    style.apply_classic(control)
    control.show()
    app.processEvents()
    option: QStyleOptionButton = QStyleOptionButton()
    control.initStyleOption(option)
    element: QStyle.SubElement = (QStyle.SubElement.SE_CheckBoxIndicator if kind is QCheckBox
                                  else QStyle.SubElement.SE_RadioButtonIndicator)
    indicator: QRect = control.style().subElementRect(element, option, control)
    assert round(indicator.width() * CAPTURE_SCALE_RATIO) == INDICATOR_CAPTURE_SIZE_PX
    image: QImage = QImage(INDICATOR_CAPTURE_SIZE_PX, INDICATOR_CAPTURE_SIZE_PX, QImage.Format.Format_RGB32)
    image.setDevicePixelRatio(CAPTURE_SCALE_RATIO)
    image.fill(Qt.GlobalColor.magenta)
    painter: QPainter = QPainter(image)
    option.rect = QRect(0, 0, style.CONTROL_INDICATOR_SIZE_PX, style.CONTROL_INDICATOR_SIZE_PX)
    primitive: QStyle.PrimitiveElement = (QStyle.PrimitiveElement.PE_IndicatorCheckBox if kind is QCheckBox
                                           else QStyle.PrimitiveElement.PE_IndicatorRadioButton)
    control.style().drawPrimitive(primitive, option, painter, control)
    painter.end()
    painted_columns: list[int] = [x for x in range(image.width())
        if any(image.pixelColor(x, y).name() != "#ff00ff" for y in range(image.height()))]
    assert max(painted_columns) - min(painted_columns) + 1 == INDICATOR_CAPTURE_SIZE_PX
    expected_colour: str = style.CONTROL_CHECK_COLOUR if checked else "#858585"
    colours: list[QColor] = [image.pixelColor(x, y) for x in range(image.width()) for y in range(image.height())]
    if checked:
        assert expected_colour in {colour.name() for colour in colours}
    else:
        assert any(max(colour.red(), colour.green(), colour.blue()) < INDICATOR_BORDER_MAX_CHANNEL for colour in colours)
    assert not control.grab().isNull()
    control.close()


@pytest.mark.parametrize("kind", (QComboBox, QSpinBox, QLineEdit))
@pytest.mark.parametrize("enabled", (True, False))
def test_control_frames_grab_without_native_skin(app: QApplication, kind: type[QWidget], enabled: bool) -> None:
    control: QWidget = kind()
    control.setEnabled(enabled)
    control.resize(CONTROL_WIDTH_PX, CONTROL_HEIGHT_PX)
    style.apply_classic(control)
    control.show()
    app.processEvents()
    image: QImage = control.grab().toImage()
    if kind is QComboBox:
        assert image.pixelColor(0, 0).name() == (
            style.COMBO_FRAME_COLOUR if enabled else style.COMBO_DISABLED_FRAME_COLOUR)
    else:
        expected_colour: str = style.BEVEL_OUTER_COLOUR if kind is QSpinBox else style.CONTROL_TOP_EDGE_COLOUR
        assert image.pixelColor(0, 0).name() == expected_colour
    control.close()


def test_panel_captions_fit_the_actual_font(make_window: Callable[[], MainWindow], app: QApplication) -> None:
    window: MainWindow = make_window()
    window.resize(WINDOW_WIDTH_PX, WINDOW_HEIGHT_PX)
    app.processEvents()
    panels: QToolBar = window.shell.toolbars.bars[-1]
    for action in panels.actions():
        if action.isSeparator():
            continue
        button: QToolButton = panels.widgetForAction(action)
        required_width_px: int = (style.COMMAND_CONTENT_INSET_PX + button.iconSize().width()
            + style.COMMAND_TEXT_GAP_PX + min(style.COMMAND_CAPTION_WIDTH_PX, button.fontMetrics().horizontalAdvance(button.text())))
        assert button.width() >= required_width_px + CAPTION_EDGE_TOLERANCE_PX, button.text()
    assert panels.geometry().right() + 1 == window.width()


def test_original_menu_groups_precede_additions(make_window: Callable[[], MainWindow]) -> None:
    window: MainWindow = make_window()
    expected_groups: dict[str, tuple[str | None, ...]] = {
        "edit": ("edit.undo", "edit.redo", None, "objects.cut", "objects.copy", "objects.paste", None,
                 "passability.reset", "water.convert"),
        "tools": ("tool.texture", "tool.height", "tool.environment", "tool.objects", None,
                  "map.compute_shadows", "remove_teams", None, "file.export_map_preview", "map.rotate", None,
                  "file.test_in_game", None, "object_overview"),
    }
    menus: ClassicMenus = window.shell.classic_menus
    for name, keys in expected_groups.items():
        actions: list[QAction] = getattr(window, f"{name}_menu").actions()
        for action, key in zip(actions, keys, strict=False):
            if key is None:
                assert action.isSeparator()
            elif key == "remove_teams":
                assert action is menus.remove_teams_action
            elif key == "object_overview":
                assert action is menus.object_overview_action
            else:
                assert action is window.command_actions[key]
        assert actions[len(keys)].isSeparator()
    assert window.tools_menu.style().styleHint(QStyle.StyleHint.SH_Menu_Scrollable, None, window.tools_menu)


def test_readout_has_black_ink_and_restores_its_stylesheet(app: QApplication) -> None:
    readout: QLineEdit = QLineEdit("10, 20, 30")
    readout.setReadOnly(True)
    readout.setProperty("legacyReadout", True)
    original_style_sheet: str = "QLineEdit { background-color: #f0f0f0; }"
    readout.setStyleSheet(original_style_sheet)
    style.apply_classic(readout)
    readout.show()
    readout.clearFocus()
    app.processEvents()
    image: QImage = readout.grab().toImage()
    colours: set[str] = {image.pixelColor(x, y).name() for x in range(image.width()) for y in range(image.height())}
    assert {"#000000", "#f0f0f0", "#838383"}.issubset(colours)
    style.remove_classic(readout)
    assert readout.styleSheet() == original_style_sheet
    readout.close()
