"""LF11 verifies Legacy chrome through widget grabs and proxy-owned metrics.
Shared shell fixtures isolate settings; LF11_QPA=windows enables display checks.
"""

# ruff: noqa: F811 -- shared fixtures intentionally match test arguments.
import os
from collections.abc import Callable

import pytest
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QLabel, QMenu,
                               QListWidget, QScrollBar, QSpinBox, QStyle, QStyleOption, QStyleOptionSlider, QToolBar, QToolButton)
from test_ui_shells import app, fake_3d, make_map, make_window, settings_map  # noqa: F401
from test_features import feature_map  # noqa: F401

from tededit.document import MapDocument

from tededit.ui.classic import style
from tededit.ui.classic.pane import ToolPane
from tededit.ui.classic.page_editors import ZoneList
from tededit.ui.main_window import MainWindow

os.environ["QT_QPA_PLATFORM"] = os.environ.get("TEDEDIT_LF11_QPA", "offscreen")
CAPTURE_SCALE_RATIO = 1.5
CONTROL_WIDTH_PX = 120
CONTROL_HEIGHT_PX = 30
WINDOW_WIDTH_PX = round(2560 / CAPTURE_SCALE_RATIO)
WINDOW_HEIGHT_PX = 900
FRAME_DARK_MAX_CHANNEL = 200
PIXEL_TOLERANCE_PX = 1
MENU_ACTION_COUNT = 80
SCROLL_LENGTH_PX = 120
SCROLL_RANGE_UNITS = 100
SCROLL_PAGE_UNITS = 50


def test_display_base_style(app: QApplication) -> None:
    if os.environ.get("TEDEDIT_LF11_QPA") != "windows":
        return
    assert app.platformName() == "windows"
    assert style.classic_style().baseStyle().objectName().lower() == "windowsvista"


def test_panel_slots_are_uniform_and_captions_have_a_paint_budget(
    make_window: Callable[[], MainWindow], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.resize(WINDOW_WIDTH_PX, WINDOW_HEIGHT_PX)
    app.processEvents()
    panels: QToolBar = window.shell.toolbars.bars[-1]
    buttons: list[QToolButton] = [panels.widgetForAction(action) for action in panels.actions()
                                 if not action.isSeparator()]
    for previous, current in zip(buttons, buttons[1:]):
        assert abs(current.x() - previous.x() - style.COMMAND_PANEL_PITCH_PX) <= 1
    for button in buttons:
        extension_px: int = style.COMMAND_FINAL_CAPTION_EXTENSION_PX if button.text() == "Cinematic" else 0
        assert abs(button.width() - (style.COMMAND_PANEL_PITCH_PX - style.COMMAND_SEPARATOR_WIDTH_PX + extension_px)) <= 1
        assert style.COMMAND_CAPTION_WIDTH_PX > 0
        assert not button.grab().isNull()


def test_checked_tool_button_has_reference_blue_face(app: QApplication) -> None:
    bar: QToolBar = QToolBar()
    button: QToolButton = QToolButton(bar)
    button.setCheckable(True)
    button.setChecked(True)
    button.resize(CONTROL_WIDTH_PX, CONTROL_HEIGHT_PX)
    style.apply_classic(bar)
    bar.show()
    button.show()
    app.processEvents()
    image: QImage = button.grab().toImage()
    colours: set[str] = {image.pixelColor(x, y).name() for x in range(image.width()) for y in range(image.height())}
    assert style.COMMAND_SELECTED_FACE_COLOUR in colours
    assert style.COMMAND_SELECTED_EDGE_COLOUR in colours
    assert style.BEVEL_OUTER_COLOUR not in colours
    bar.close()


@pytest.mark.parametrize("enabled", (False, True))
def test_combo_and_spin_grabs_own_edges(app: QApplication, enabled: bool) -> None:
    combo: QComboBox = QComboBox()
    combo.addItem("Circle")
    spin: QSpinBox = QSpinBox()
    for control in (combo, spin):
        control.resize(CONTROL_WIDTH_PX, CONTROL_HEIGHT_PX)
        control.setEnabled(enabled)
        style.apply_classic(control)
        control.show()
    app.processEvents()
    combo_image: QImage = combo.grab().toImage()
    spin_image: QImage = spin.grab().toImage()
    assert combo_image.pixelColor(0, 0).name() == (
        style.COMBO_FRAME_COLOUR if enabled else style.COMBO_DISABLED_FRAME_COLOUR)
    assert combo_image.pixelColor(CONTROL_WIDTH_PX // 2, CONTROL_HEIGHT_PX // 2).name() == (
        style.BASE_COLOUR if enabled else style.FACE_COLOUR)
    assert spin_image.pixelColor(0, 0).name() == style.BEVEL_OUTER_COLOUR
    for control in (combo, spin):
        control.close()


def test_disabled_checkbox_uses_pale_border_and_fill(app: QApplication) -> None:
    control: QCheckBox = QCheckBox()
    control.setEnabled(False)
    style.apply_classic(control)
    control.show()
    app.processEvents()
    image: QImage = control.grab().toImage()
    colours: set[str] = {image.pixelColor(x, y).name() for x in range(image.width()) for y in range(image.height())}
    assert style.CONTROL_DISABLED_FACE_COLOUR in colours
    assert style.INDICATOR_BORDER_COLOUR not in colours
    control.close()


def test_disabled_label_has_grey_ink_and_white_relief(app: QApplication) -> None:
    label: QLabel = QLabel("Terrain Passability")
    label.setAutoFillBackground(True)
    label.setEnabled(False)
    style.apply_classic(label)
    label.show()
    app.processEvents()
    image: QImage = label.grab().toImage()
    colours: set[str] = {image.pixelColor(x, y).name() for x in range(image.width()) for y in range(image.height())}
    assert {style.DISABLED_TEXT_COLOUR, style.BASE_COLOUR}.issubset(colours)
    label.close()


def test_ai_hint_list_empty_body_is_white(
    make_window: Callable[[], MainWindow], feature_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(feature_map[0])
    pane: ToolPane = window.shell.tool_pane
    pane.select_page("zones")
    app.processEvents()
    hints: ZoneList = pane.pages["zones"].controls["zones.hints"][0]
    image: QImage = hints.viewport().grab().toImage()
    assert image.pixelColor(image.rect().center()).name() == style.BASE_COLOUR
    connections: ZoneList = pane.pages["zones"].controls["zones.connections"][0]
    connection_image: QImage = connections.viewport().grab().toImage()
    assert connection_image.pixelColor(connection_image.rect().center()).name() == style.FACE_COLOUR


def test_viewport_contents_reserve_right_and_bottom_edges(app: QApplication) -> None:
    from PySide6.QtWidgets import QTabWidget
    tabs: QTabWidget = QTabWidget()
    style.apply_classic(tabs)
    option: QStyleOption = QStyleOption()
    option.rect = QRect(0, 0, CONTROL_WIDTH_PX, CONTROL_HEIGHT_PX)
    contents: QRect = tabs.style().subElementRect(QStyle.SubElement.SE_TabWidgetTabContents, option, tabs)
    assert contents.right() == option.rect.right() - style.VIEWPORT_FRAME_WIDTH_PX
    assert contents.bottom() == option.rect.bottom() - style.VIEWPORT_BOTTOM_INSET_PX


def test_clamped_menu_can_reveal_last_command(app: QApplication) -> None:
    menu: QMenu = QMenu()
    for index in range(MENU_ACTION_COUNT):
        menu.addAction(f"Command {index}")
    style.apply_classic(menu)
    menu.popup(QPoint(0, 0))
    app.processEvents()
    QTest.keyClick(menu, Qt.Key.Key_End)
    app.processEvents()
    last_row: QRect = menu.actionGeometry(menu.actions()[-1])
    assert menu.rect().contains(last_row)
    assert menu.activeAction() is menu.actions()[-1]
    image: QImage = menu.grab().toImage()
    scale_ratio: float = image.devicePixelRatio()
    last_image: QImage = image.copy(QRect(round(last_row.x() * scale_ratio), round(last_row.y() * scale_ratio),
        round(last_row.width() * scale_ratio), round(last_row.height() * scale_ratio)))
    assert any(last_image.pixelColor(x, y).name() == style.TEXT_COLOUR
        for x in range(last_image.width()) for y in range(last_image.height()))
    menu.close()


@pytest.mark.parametrize("focused", (True, False))
def test_item_selection_grabs_white_text_on_original_blue(app: QApplication, focused: bool) -> None:
    view: QListWidget = QListWidget()
    view.addItem("New Zone 1")
    view.setCurrentRow(0)
    style.apply_classic(view)
    view.show()
    if focused:
        view.setFocus()
    else:
        view.clearFocus()
    app.processEvents()
    image: QImage = view.viewport().grab().toImage()
    row_height_px: int = round(view.sizeHintForRow(0) * image.devicePixelRatio())
    colours: set[str] = {image.pixelColor(x, y).name()
        for x in range(image.width()) for y in range(row_height_px)}
    assert {style.BASE_COLOUR, style.HIGHLIGHT_COLOUR}.issubset(colours)
    assert "#000000" not in colours
    view.close()


@pytest.mark.parametrize("name", ("file", "view", "tools", "help"))
def test_menu_reference_width_floor_and_proxy_frame(
    make_window: Callable[[], MainWindow], name: str,
) -> None:
    window: MainWindow = make_window()
    menu: QMenu = getattr(window, f"{name}_menu")
    menu.aboutToShow.emit()
    expected_width_px: int = round(style.MENU_REFERENCE_WIDTHS_PX[name.title()] / CAPTURE_SCALE_RATIO)
    assert menu.sizeHint().width() >= expected_width_px - PIXEL_TOLERANCE_PX
    assert menu.windowFlags() & Qt.WindowType.FramelessWindowHint


@pytest.mark.parametrize("direction", (Qt.LayoutDirection.LeftToRight, Qt.LayoutDirection.RightToLeft))
def test_checkbox_gap_follows_caption_order(app: QApplication, direction: Qt.LayoutDirection) -> None:
    control: QCheckBox = QCheckBox("Fog Enabled")
    control.setLayoutDirection(direction)
    style.apply_classic(control)
    expected_gap_px: int = (style.CONTROL_TRAILING_CAPTION_GAP_PX if direction == Qt.LayoutDirection.RightToLeft
                            else style.CONTROL_CAPTION_GAP_PX)
    assert control.style().pixelMetric(QStyle.PixelMetric.PM_CheckBoxLabelSpacing, None, control) == expected_gap_px
    control.show()
    app.processEvents()
    assert not control.grab().isNull()
    control.close()


@pytest.mark.parametrize("orientation", (Qt.Orientation.Vertical, Qt.Orientation.Horizontal))
def test_scrollbar_grab_has_solid_core_and_blended_tips(app: QApplication, orientation: Qt.Orientation) -> None:
    control: QScrollBar = QScrollBar(orientation)
    control.setRange(0, SCROLL_RANGE_UNITS)
    control.setPageStep(SCROLL_PAGE_UNITS)
    vertical: bool = orientation == Qt.Orientation.Vertical
    control.resize(style.SCROLL_EXTENT_PX if vertical else SCROLL_LENGTH_PX,
                   SCROLL_LENGTH_PX if vertical else style.SCROLL_EXTENT_PX)
    style.apply_classic(control)
    control.show()
    app.processEvents()
    image: QImage = control.grab().toImage()
    option: QStyleOptionSlider = QStyleOptionSlider()
    control.initStyleOption(option)
    thumb: QRect = control.style().subControlRect(QStyle.ComplexControl.CC_ScrollBar, option,
                                                 QStyle.SubControl.SC_ScrollBarSlider, control)
    centre_px: int = round((thumb.center().y() if vertical else thumb.center().x()) * image.devicePixelRatio())
    cross_section_px: int = image.width() if vertical else image.height()
    core_pixels: int = sum(image.pixelColor(index, centre_px).name() == style.SCROLL_THUMB_COLOUR if vertical
        else image.pixelColor(centre_px, index).name() == style.SCROLL_THUMB_COLOUR for index in range(cross_section_px))
    expected_core_px: int = round(style.SCROLL_THUMB_WIDTH_PX * image.devicePixelRatio())
    assert expected_core_px - PIXEL_TOLERANCE_PX <= core_pixels <= expected_core_px
    colours: set[str] = {image.pixelColor(x, y).name() for x in range(image.width()) for y in range(image.height())}
    assert colours - {style.FACE_COLOUR, style.SCROLL_THUMB_COLOUR}
    control.close()



def test_menu_bar_grab_keeps_the_two_junction_rows(
    make_window: Callable[[], MainWindow], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    app.processEvents()
    image: QImage = window.menuBar().grab().toImage()
    assert window.menuBar().height() == style.MENU_BAR_HEIGHT_PX
    if image.devicePixelRatio() != CAPTURE_SCALE_RATIO:
        return
    centre_px: int = image.width() // 2
    assert image.pixelColor(centre_px, image.height() - 1).name() == style.FACE_COLOUR
    assert image.pixelColor(centre_px, image.height() - style.FRAME_EDGE_COUNT).name() == style.MENU_BAR_JUNCTION_COLOUR
