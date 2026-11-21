"""LF9 chrome uses measured 150% capture geometry and Legacy-only colours.
Real windows use the suite's isolated settings and fake renderer fixtures.
"""

# ruff: noqa: F811 -- shared pytest fixtures intentionally match test arguments.
from collections.abc import Callable

import pytest
from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPalette
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QLabel, QLineEdit, QListWidget,
                               QSpinBox, QStyle, QStyleOption, QStyleOptionComboBox, QStyleOptionSlider,
                               QStyleOptionSpinBox, QStyleOptionViewItem,
                               QTableWidget, QToolBar, QToolButton, QTreeWidget, QTreeWidgetItem, QWidget)
from test_ui_interface_switch import switch
from test_ui_shells import app, fake_3d, make_map, make_window  # noqa: F401

from tededit.ui.classic import style
from tededit.ui.main_window import MainWindow
from tededit.ui.classic.status import StatusPane

CAPTURE_SCALE_RATIO = 1.5
WINDOW_WIDTH_PX = round(2560 / CAPTURE_SCALE_RATIO)
WINDOW_HEIGHT_PX = 900
BAR_HEIGHT_PX = round(27 / CAPTURE_SCALE_RATIO)
ICON_SIZE_PX = round(16 / CAPTURE_SCALE_RATIO)
CAPTION_FONT_SIZE_PX = round(12 / CAPTURE_SCALE_RATIO)
BUTTON_PITCH_PX = round(24 / CAPTURE_SCALE_RATIO)
MENU_HEIGHT_PX = round(30 / CAPTURE_SCALE_RATIO)
MENU_ITEM_PADDING_PX = round(21 / CAPTURE_SCALE_RATIO)
MOUSE_RIGHT_PX = round(1223 / CAPTURE_SCALE_RATIO)
HIT_RIGHT_PX = round(1511 / CAPTURE_SCALE_RATIO)
HIT_WIDTH_PX = round(288 / CAPTURE_SCALE_RATIO)
CONTEXT_WIDTH_PX = round(582 / CAPTURE_SCALE_RATIO)
STATUS_INSET_PX = round(1 / CAPTURE_SCALE_RATIO)
EDIT_HEIGHT_PX = round(34 / CAPTURE_SCALE_RATIO)
LIST_ROW_HEIGHT_PX = round(19 / CAPTURE_SCALE_RATIO)
TREE_ROW_HEIGHT_PX = round(22 / CAPTURE_SCALE_RATIO)
INDICATOR_SIZE_PX = round(20 / CAPTURE_SCALE_RATIO)
SPIN_BUTTON_WIDTH_PX = round(15 / CAPTURE_SCALE_RATIO)
PAINT_WIDTH_PX = 80
PAINT_HEIGHT_PX = 30
REFERENCE_SEPARATOR_HEIGHT_PX = 18
REFERENCE_THUMB_MIN_WIDTH_PX = 4
REFERENCE_THUMB_MAX_WIDTH_PX = 5
FRAME_INTERIOR_INSET_PX = 3
REFERENCE_STATUS_DIVIDER_WITH_TOP_EDGE_PX = 23


def test_command_bar_capture_dimensions(make_window: Callable[[], MainWindow], app: QApplication) -> None:
    window: MainWindow = make_window()
    window.resize(WINDOW_WIDTH_PX, WINDOW_HEIGHT_PX)
    app.processEvents()
    bars: tuple[QToolBar, ...] = window.shell.toolbars.bars
    assert len({bar.y() for bar in bars}) == 1
    for bar in bars:
        assert bar.height() == BAR_HEIGHT_PX
        assert bar.iconSize() == QSize(ICON_SIZE_PX, ICON_SIZE_PX)
        for button in bar.findChildren(QToolButton):
            if button.defaultAction() is None:
                continue
            assert button.font().pixelSize() == CAPTION_FONT_SIZE_PX
            assert button.height() == style.COMMAND_FACE_HEIGHT_PX
    buttons: list[QToolButton] = [bars[0].widgetForAction(action) for action in bars[0].actions()
                                  if not action.isSeparator() and action.data()]
    assert buttons[1].x() - buttons[0].x() == BUTTON_PITCH_PX
    assert bars[1].x() == window.width() - sum(bar.width() for bar in bars[1:])
    assert [action.text() for action in bars[-1].actions() if not action.isSeparator()][-3:] == [
        "Tracks", "Animation", "Cinematic",
    ]
    assert window.menuBar().height() == MENU_HEIGHT_PX
    first_menu_label: str = window.menuBar().actions()[0].text().replace("&", "")
    assert window.menuBar().actionGeometry(window.menuBar().actions()[0]).width() == (
        window.menuBar().fontMetrics().horizontalAdvance(first_menu_label) + MENU_ITEM_PADDING_PX)


def test_status_capture_boundaries_and_restore(make_window: Callable[[], MainWindow], app: QApplication) -> None:
    window: MainWindow = make_window()
    window.resize(WINDOW_WIDTH_PX, WINDOW_HEIGHT_PX)
    app.processEvents()
    assert window.statusBar().height() == BAR_HEIGHT_PX
    panes: dict[str, QLabel] = window.shell.status.panes
    mouse: QLabel = panes["classicMousePane"]
    hit: QLabel = panes["classicHitPane"]
    context: QLabel = panes["classicContextPane"]
    assert abs(mouse.geometry().right() + 1 - MOUSE_RIGHT_PX) <= 1
    assert hit.width() == HIT_WIDTH_PX
    assert abs(hit.geometry().right() + 1 - HIT_RIGHT_PX) <= 1
    assert context.width() == CONTEXT_WIDTH_PX
    assert panes["classicStatsPane"].x() == 0
    assert panes["classicStatsPane"].contentsMargins().left() == STATUS_INSET_PX
    assert switch(window, app, "modern") == (True, "")
    assert window.statusBar().maximumHeight() > BAR_HEIGHT_PX
    assert switch(window, app, "legacy") == (True, "")
    assert window.statusBar().height() == BAR_HEIGHT_PX


@pytest.mark.parametrize("kind", (QListWidget, QTreeWidget, QTableWidget))
@pytest.mark.parametrize("enabled", (True, False))
def test_native_item_view_background_stays_white(app: QApplication, kind: type[QAbstractItemView], enabled: bool) -> None:
    view: QAbstractItemView = kind()
    view.setEnabled(enabled)
    view.viewport().setBackgroundRole(QPalette.ColorRole.Window)
    style.apply_classic(view)
    view.show()
    app.processEvents()
    # Simulate native polishing restoring the role that bypassed LF4's Base rule.
    view.viewport().setBackgroundRole(QPalette.ColorRole.Window)
    assert view.viewport().grab().toImage().pixelColor(view.viewport().rect().center()).name() == "#ffffff"
    style.remove_classic(view)
    view.close()


def test_control_and_row_measurements(app: QApplication) -> None:
    root: QWidget = QWidget()
    combo: QComboBox = QComboBox(root)
    spin: QSpinBox = QSpinBox(root)
    edit: QLineEdit = QLineEdit(root)
    tree: QTreeWidget = QTreeWidget(root)
    tree.setHeaderHidden(True)
    QTreeWidgetItem(tree, ["Object Types"])
    listing: QListWidget = QListWidget(root)
    listing.addItems(["New Zone 1", "New Zone 2"])
    style.apply_classic(root)
    assert combo.sizeHint().height() == BAR_HEIGHT_PX
    assert spin.sizeHint().height() == EDIT_HEIGHT_PX
    assert edit.sizeHint().height() == EDIT_HEIGHT_PX
    assert tree.sizeHintForRow(0) == TREE_ROW_HEIGHT_PX
    assert listing.sizeHintForRow(0) == LIST_ROW_HEIGHT_PX
    for metric in (QStyle.PixelMetric.PM_IndicatorWidth, QStyle.PixelMetric.PM_IndicatorHeight,
                   QStyle.PixelMetric.PM_ExclusiveIndicatorWidth, QStyle.PixelMetric.PM_ExclusiveIndicatorHeight):
        assert style.classic_style().pixelMetric(metric) == INDICATOR_SIZE_PX
    root.close()


def render_primitive(element: QStyle.PrimitiveElement, state: QStyle.StateFlag) -> QImage:
    image: QImage = QImage(round(PAINT_WIDTH_PX * CAPTURE_SCALE_RATIO), round(PAINT_HEIGHT_PX * CAPTURE_SCALE_RATIO),
                   QImage.Format.Format_RGB32)
    image.fill(QColor(style.FACE_COLOUR))
    painter: QPainter = QPainter(image)
    painter.scale(CAPTURE_SCALE_RATIO, CAPTURE_SCALE_RATIO)
    option: QStyleOption = QStyleOption()
    option.rect = QRect(0, 0, PAINT_WIDTH_PX, PAINT_HEIGHT_PX)
    option.state = state
    style.classic_style().drawPrimitive(element, option, painter)
    painter.end()
    return image


def test_frame_and_separator_capture_colours(app: QApplication) -> None:
    frame: QImage = render_primitive(QStyle.PrimitiveElement.PE_FrameTabWidget, QStyle.StateFlag.State_Enabled)
    assert frame.pixelColor(0, 0).name() == "#a0a0a0"
    assert frame.pixelColor(1, 1).name() == "#646464"
    assert frame.pixelColor(2, 2).name() == "#f0f0f0"
    separator: QImage = render_primitive(QStyle.PrimitiveElement.PE_IndicatorToolBarSeparator, QStyle.StateFlag.State_Enabled)
    dark_pixels: list[tuple[int, int]] = [(x, y) for x in range(separator.width()) for y in range(separator.height())
                   if separator.pixelColor(x, y).name() == "#848484"]
    assert len({x for x, _ in dark_pixels}) == 1
    assert len(dark_pixels) == REFERENCE_SEPARATOR_HEIGHT_PX
    assert any(separator.pixelColor(x, y).name() == "#f5f5f5"
               for x in range(separator.width()) for y in range(separator.height()))
    pressed: QImage = render_primitive(QStyle.PrimitiveElement.PE_PanelButtonTool,
                               QStyle.StateFlag.State_On | QStyle.StateFlag.State_Enabled)
    assert pressed.pixelColor(pressed.rect().center()).name() == style.COMMAND_SELECTED_FACE_COLOUR


@pytest.mark.parametrize("orientation", (Qt.Orientation.Vertical, Qt.Orientation.Horizontal))
def test_scrollbar_thumb_capture_style(app: QApplication, orientation: Qt.Orientation) -> None:
    option: QStyleOptionSlider = QStyleOptionSlider()
    option.rect = QRect(0, 0, PAINT_HEIGHT_PX, PAINT_WIDTH_PX) if orientation == Qt.Orientation.Vertical else QRect(0, 0, PAINT_WIDTH_PX, PAINT_HEIGHT_PX)
    option.orientation = orientation
    option.minimum = 0
    option.maximum = PAINT_WIDTH_PX
    option.pageStep = PAINT_HEIGHT_PX
    option.state = QStyle.StateFlag.State_Enabled
    image: QImage = QImage(round(option.rect.width() * CAPTURE_SCALE_RATIO), round(option.rect.height() * CAPTURE_SCALE_RATIO), QImage.Format.Format_RGB32)
    image.fill(QColor("#ffffff"))
    painter: QPainter = QPainter(image)
    painter.scale(CAPTURE_SCALE_RATIO, CAPTURE_SCALE_RATIO)
    style.classic_style().drawComplexControl(QStyle.ComplexControl.CC_ScrollBar, option, painter)
    painter.end()
    thumb: list[tuple[int, int]] = [(x, y) for x in range(image.width()) for y in range(image.height())
             if image.pixelColor(x, y).name() == "#858585"]
    cross_section: set[int] = {x if orientation == Qt.Orientation.Vertical else y for x, y in thumb}
    # Antialiased rounded edges occupy at most one extra reference pixel.
    assert REFERENCE_THUMB_MIN_WIDTH_PX <= len(cross_section) <= REFERENCE_THUMB_MAX_WIDTH_PX


@pytest.mark.parametrize("enabled", (True, False))
def test_combo_faces_and_recessed_edit_edges(app: QApplication, enabled: bool) -> None:
    combo: QComboBox = QComboBox()
    option: QStyleOptionComboBox = QStyleOptionComboBox()
    option.initFrom(combo)
    option.rect = QRect(0, 0, PAINT_WIDTH_PX, PAINT_HEIGHT_PX)
    option.state = QStyle.StateFlag.State_Enabled if enabled else QStyle.StateFlag.State_None
    image: QImage = QImage(PAINT_WIDTH_PX, PAINT_HEIGHT_PX, QImage.Format.Format_RGB32)
    image.fill(QColor("#ff00ff"))
    painter: QPainter = QPainter(image)
    style.classic_style().drawComplexControl(QStyle.ComplexControl.CC_ComboBox, option, painter, combo)
    painter.end()
    assert image.pixelColor(FRAME_INTERIOR_INSET_PX, FRAME_INTERIOR_INSET_PX).name() == ("#ffffff" if enabled else "#f0f0f0")
    frame: QImage = render_primitive(QStyle.PrimitiveElement.PE_FrameLineEdit, option.state)
    assert frame.pixelColor(0, 0).name() == "#ececec"
    assert frame.pixelColor(1, 1).name() == "#fefefe"
    spin: QSpinBox = QSpinBox()
    spin_option: QStyleOptionSpinBox = QStyleOptionSpinBox()
    spin_option.initFrom(spin)
    spin_option.rect = option.rect
    for sub_control in (QStyle.SubControl.SC_SpinBoxUp, QStyle.SubControl.SC_SpinBoxDown):
        assert style.classic_style().subControlRect(QStyle.ComplexControl.CC_SpinBox, spin_option,
                                                   sub_control, spin).width() == SPIN_BUTTON_WIDTH_PX


@pytest.mark.parametrize("active", (True, False))
def test_selected_item_text_is_white(app: QApplication, active: bool) -> None:
    option: QStyleOptionViewItem = QStyleOptionViewItem()
    option.rect = QRect(0, 0, PAINT_WIDTH_PX, PAINT_HEIGHT_PX)
    option.text = "New Zone 1"
    option.features = QStyleOptionViewItem.ViewItemFeature.HasDisplay
    option.palette = style.classic_palette()
    option.state = QStyle.StateFlag.State_Enabled | QStyle.StateFlag.State_Selected
    if active:
        option.state |= QStyle.StateFlag.State_Active
    image: QImage = QImage(PAINT_WIDTH_PX, PAINT_HEIGHT_PX, QImage.Format.Format_RGB32)
    image.fill(QColor("#f0f0f0"))
    painter: QPainter = QPainter(image)
    style.classic_style().drawControl(QStyle.ControlElement.CE_ItemViewItem, option, painter)
    painter.end()
    colours: set[str] = {image.pixelColor(x, y).name() for x in range(image.width()) for y in range(image.height())}
    assert {"#ffffff", "#0078d7"}.issubset(colours)


def test_status_divider_and_top_edge_colours(app: QApplication) -> None:
    pane: StatusPane = StatusPane()
    pane.setObjectName("classicHitPane")
    pane.resize(PAINT_WIDTH_PX, style.STATUS_BAR_HEIGHT_PX)
    style.apply_classic(pane)
    image: QImage = QImage(round(pane.width() * CAPTURE_SCALE_RATIO), round(pane.height() * CAPTURE_SCALE_RATIO),
                   QImage.Format.Format_RGB32)
    image.fill(QColor("#ff00ff"))
    painter: QPainter = QPainter(image)
    painter.scale(CAPTURE_SCALE_RATIO, CAPTURE_SCALE_RATIO)
    pane.render(painter, pane.rect().topLeft())
    painter.end()
    assert image.pixelColor(0, 0).name() == "#ffffff"
    assert image.pixelColor(0, 1).name() == "#d7d7d7"
    divider_pixels: int = sum(image.pixelColor(image.width() - 1, y).name() == "#d7d7d7"
                              for y in range(image.height()))
    assert divider_pixels == REFERENCE_STATUS_DIVIDER_WITH_TOP_EDGE_PX
