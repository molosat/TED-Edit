"""LF13 pixel regressions run in isolated windows-QPA children at capture scale.
The parent remains offscreen; shared fixtures redirect all settings and caches.
"""

from __future__ import annotations

# ruff: noqa: F811 -- shared fixtures deliberately match pytest arguments.
import os
from pathlib import Path
import subprocess
import sys
from collections.abc import Callable

import pytest
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QStandardItem
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QLabel, QMenu,
    QMenuBar, QRadioButton, QSpinBox, QToolBar, QStyle, QStyleOptionSpinBox, QStyleOptionToolButton, QToolButton, QWidget,
)
from test_ui_shells import fake_3d, make_window, settings_map, make_map  # noqa: F401
from test_features import feature_map  # noqa: F401
from test_environments import environment_map  # noqa: F401
from test_ui_classic_cinematic import cinematic_window  # noqa: F401

from tededit.ui.classic import style
from tededit.ui.classic.cinematic import CinematicTracks, VerticalTimeline
from tededit.ui.classic.object_tree import AddListCombo, ObjectTypeTree
from tededit.ui.classic.field_row import ClassicField
from tededit.ui.classic.page_editors import ClassicObjectProperties
from tededit.ui.classic.pane import ClassicPage, ToolPane
from tededit.ui.classic.pages import PAGES
from tededit.ui.classic.slot_grid import SlotGrid
from tededit.ui.main_window import MainWindow
from tededit.ui.shells.legacy import DEFAULT_PANE_DOCK_WIDTH_PX

CHILD_ENVIRONMENT = "TEDEDIT_LF13_NATIVE_CHILD"
CAPTURE_SCALE_RATIO = 1.5
WINDOW_WIDTH_PX = 1707
WINDOW_HEIGHT_PX = 900
CONTROL_WIDTH_PX = 120
CONTROL_HEIGHT_PX = 24
PIXEL_TOLERANCE_PX = 2
DARK_INK_MAX_CHANNEL = 32
TREE_HEADER_TEXT_CAPTURE_INSET_PX = 5
REFERENCE_CANVAS_MULTIPLIER = 2
MODE_LEFT_CAPTURE_PX = 1775
MODE_LEFT_TOLERANCE_PX = 4
HEIGHT_PREVIEW_WIDTH_CAPTURE_PX = 240
HEIGHT_PREVIEW_HEIGHT_CAPTURE_PX = 229
DECAL_EXPOSED_WIDTH_CAPTURE_PX = 6
TIMELINE_THUMB_CAPTURE_WIDTH_PX = 23
TIMELINE_THUMB_CAPTURE_HEIGHT_PX = 15
TARGET_TEXT_CAPTURE_WIDTH_PX = 53
TARGET_TEXT_CAPTURE_HEIGHT_PX = 16
CHECKBOX_CAPTURE_SIZE_PX = 20
SPINNER_ARROW_CAPTURE_WIDTH_PX = 5
SPINNER_ARROW_CAPTURE_HEIGHT_PX = 3
CAPITAL_STEM_MIN_ROWS_PX = 10
TEXTURE_OUTLINE_PIXEL_COUNT = 688
TEXTURE_OUTLINE_WIDTH_CAPTURE_PX = 49
TEXTURE_OUTLINE_HEIGHT_CAPTURE_PX = 45
STRIP_MARKER_CAPTURE_HEIGHT_PX = 2
STRIP_MARKER_TOP_CAPTURE_PX = 6
TAB_SEAM_COLOUR = "#e5e5e5"
CINEMATIC_TAB_SELECTED_FACE = "#f9f9f9"
PANEL_PITCH_CAPTURE_PX = 65
CAPTION_BAR_COUNT = 2
GRIP_DOT_COUNT = 5
GRIP_SHADE_PIXEL_COUNT = 15
GROUP_CAPTION_INSET_CAPTURE_PX = 10
PALE_FIELD_EDGE_COLOUR = "#ededed"
SWATCH_TOP_REFERENCE_COLOURS = ("#a0a0a0", "#a0a0a0", "#696969", "#ff0000")
TREE_BODY_CAPTURE_WIDTH_PX = 243
NATIVE_TIMEOUT_SECONDS = 150
NATIVE_FAILURE_DETAIL_CHARACTERS = 240
SUCCESS_MARKER = "LF13_WINDOWS_PIXEL_CASE_PASSED"
CASES = ("toolbar", "menu_bar", "menus", "controls", "objects", "bodies", "height", "environment", "decals", "cinematic", "texture")
MENU_WIDTHS_CAPTURE_PX = {"file": 448, "edit": 310, "view": 368, "tools": 421, "help": 297}


@pytest.fixture
def app() -> QApplication:
    os.environ["QT_QPA_PLATFORM"] = "windows" if os.environ.get(CHILD_ENVIRONMENT) else "offscreen"
    application: QApplication = QApplication.instance() or QApplication([])
    if os.environ.get(CHILD_ENVIRONMENT):
        assert application.platformName() == "windows"
        assert style.classic_style().baseStyle().objectName().lower() == "windowsvista"
        assert application.devicePixelRatio() == CAPTURE_SCALE_RATIO
    return application


@pytest.fixture(scope="module")
def windows_environment(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    if sys.platform != "win32":
        pytest.skip("LF13 pixel regressions require Qt's windows QPA and windowsvista style")
    environment: dict[str, str] = dict(os.environ)
    # Other UI tests may pin offscreen DPI; native captures must use the real Windows font DPI.
    for override in ("QT_FONT_DPI", "QT_SCREEN_SCALE_FACTORS", "QT_AUTO_SCREEN_SCALE_FACTOR"):
        environment.pop(override, None)
    profile: Path = tmp_path_factory.mktemp("lf13-windows-profile")
    environment.update({
        CHILD_ENVIRONMENT: "1", "QT_QPA_PLATFORM": "windows", "QT_SCALE_FACTOR": "1.5",
        "QT_ENABLE_HIGHDPI_SCALING": "1", "PYTHONPATH": os.environ.get("PYTHONPATH", "."), "TEDEDIT_THUMBNAIL_BACKEND": "fake",
        "TEMP": str(profile), "TMP": str(profile),
        "LOCALAPPDATA": str(profile / "local"), "APPDATA": str(profile / "roaming"),
        "TEDEDIT_GOLDEN_DIR": str(profile / "golden"), "TEDEDIT_AUTOSAVE_DIR": str(profile / "autosave"),
        "TEDEDIT_USER_LIBRARY": str(profile / "library"),
    })
    probe: subprocess.CompletedProcess[str] = subprocess.run(
        [sys.executable, "-c", "from PySide6.QtWidgets import QApplication,QStyleFactory; "
         "app=QApplication([]); assert app.platformName()=='windows'; "
         "assert 'windowsvista' in [name.lower() for name in QStyleFactory.keys()]"],
        env=environment, capture_output=True, text=True, timeout=NATIVE_TIMEOUT_SECONDS,
    )
    if probe.returncode:
        pytest.skip("LF13 windows QPA/windowsvista unavailable: " + probe.stderr.strip()[-NATIVE_FAILURE_DETAIL_CHARACTERS:])
    return environment


@pytest.mark.parametrize("case", CASES)
def test_windowsvista_pixels(
    case: str, request: pytest.FixtureRequest, windows_environment: dict[str, str],
) -> None:
    if not os.environ.get(CHILD_ENVIRONMENT):
        result: subprocess.CompletedProcess[str] = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider", "--basetemp", str(Path(windows_environment["TEMP"]) / f"pytest-{case}"), f"{__file__}::test_windowsvista_pixels[{case}]"],
            env=windows_environment, capture_output=True, text=True, timeout=NATIVE_TIMEOUT_SECONDS,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert SUCCESS_MARKER in result.stdout, "Windows pixel case skipped without running: " + result.stdout
        return
    application: QApplication = request.getfixturevalue("app")
    if case == "controls":
        _assert_control_pixels(application)
    else:
        window_factory: Callable[[], MainWindow] = request.getfixturevalue("make_window")
        window: MainWindow = request.getfixturevalue("cinematic_window") if case == "cinematic" else window_factory()
        window.resize(WINDOW_WIDTH_PX, WINDOW_HEIGHT_PX)
        application.processEvents()
        _assert_window_pixels(case, window, application, request)
    print(SUCCESS_MARKER)


def _dark_bounds(image: QImage, rectangle: QRect | None = None) -> QRect:
    area: QRect = image.rect() if rectangle is None else rectangle.intersected(image.rect())
    points: list[QPoint] = [QPoint(x, y) for y in range(area.top(), area.bottom() + 1)
        for x in range(area.left(), area.right() + 1) if image.pixelColor(x, y).lightness() < DARK_INK_MAX_CHANNEL]
    assert points, "Expected visible text or arrow ink"
    return QRect(QPoint(min(point.x() for point in points), min(point.y() for point in points)),
                 QPoint(max(point.x() for point in points), max(point.y() for point in points)))


def _physical(rectangle: QRect) -> QRect:
    return QRect(round(rectangle.x() * CAPTURE_SCALE_RATIO), round(rectangle.y() * CAPTURE_SCALE_RATIO),
                 round(rectangle.width() * CAPTURE_SCALE_RATIO), round(rectangle.height() * CAPTURE_SCALE_RATIO))


def _assert_control_pixels(application: QApplication) -> None:
    combo: QComboBox = QComboBox()
    combo.addItem("Circle")
    spin: QSpinBox = QSpinBox()
    spin.setRange(0, CONTROL_WIDTH_PX)
    check: QCheckBox = QCheckBox("Fog Enabled")
    for control in (combo, spin, check):
        control.resize(CONTROL_WIDTH_PX, CONTROL_HEIGHT_PX)
        style.apply_classic(control)
        control.show()
    application.processEvents()
    combo_image: QImage = combo.grab().toImage()
    assert combo_image.pixelColor(0, combo_image.height() // 2) == QColor("#8d8d8d")
    assert combo_image.pixelColor(combo_image.width() // 2, combo_image.height() // 2) == QColor("white")
    option: QStyleOptionSpinBox = QStyleOptionSpinBox()
    spin.initStyleOption(option)
    up: QRect = _physical(spin.style().subControlRect(QStyle.ComplexControl.CC_SpinBox, option, QStyle.SubControl.SC_SpinBoxUp, spin))
    down: QRect = _physical(spin.style().subControlRect(QStyle.ComplexControl.CC_SpinBox, option, QStyle.SubControl.SC_SpinBoxDown, spin))
    spin_image: QImage = spin.grab().toImage()
    assert up.top() > 0 and down.bottom() < spin_image.height() - 1
    assert spin_image.pixelColor(spin_image.width() // 2, 0) == QColor(style.BEVEL_OUTER_COLOUR)
    # At minimum, only the downward arrow is disabled although the field stays enabled.
    assert not any(spin_image.pixelColor(x, y).lightness() < DARK_INK_MAX_CHANNEL
        for y in range(down.top() + PIXEL_TOLERANCE_PX, down.bottom() - PIXEL_TOLERANCE_PX)
        for x in range(down.left() + PIXEL_TOLERANCE_PX, down.right() - PIXEL_TOLERANCE_PX))
    arrow: QRect = _dark_bounds(spin_image, up.adjusted(PIXEL_TOLERANCE_PX, PIXEL_TOLERANCE_PX, -PIXEL_TOLERANCE_PX, -PIXEL_TOLERANCE_PX))
    assert arrow.width() == SPINNER_ARROW_CAPTURE_WIDTH_PX
    assert arrow.height() == SPINNER_ARROW_CAPTURE_HEIGHT_PX
    for value, disabled_arrow in ((spin.minimum(), down), (spin.maximum(), up)):
        spin.setValue(value)
        application.processEvents()
        limit_image: QImage = spin.grab().toImage()
        arrow_colours: set[str] = {limit_image.pixelColor(x, y).name()
            for y in range(disabled_arrow.top() + PIXEL_TOLERANCE_PX, disabled_arrow.bottom() - PIXEL_TOLERANCE_PX)
            for x in range(disabled_arrow.left() + PIXEL_TOLERANCE_PX, disabled_arrow.right() - PIXEL_TOLERANCE_PX)}
        assert style.CONTROL_ARROW_DISABLED_COLOUR in arrow_colours
        assert style.TEXT_COLOUR not in arrow_colours
    check.setChecked(True)
    check_image: QImage = check.grab().toImage()
    colours: set[str] = {check_image.pixelColor(x, y).name() for y in range(check_image.height()) for x in range(check_image.width())}
    assert style.CONTROL_CHECK_COLOUR in colours
    blue: list[QPoint] = [QPoint(x, y) for y in range(check_image.height()) for x in range(check_image.width())
        if check_image.pixelColor(x, y).name() == style.CONTROL_CHECK_COLOUR]
    assert max(point.x() for point in blue) - min(point.x() for point in blue) + 1 == CHECKBOX_CAPTURE_SIZE_PX
    assert max(point.y() for point in blue) - min(point.y() for point in blue) + 1 == CHECKBOX_CAPTURE_SIZE_PX
    assert _dark_bounds(check_image).right() < check_image.width() - PIXEL_TOLERANCE_PX
    for control in (combo, spin, check):
        control.close()


def _assert_window_pixels(case: str, window: MainWindow, application: QApplication, request: pytest.FixtureRequest) -> None:
    if case == "toolbar":
        _assert_toolbar_pixels(window)
        return
    if case == "menu_bar":
        _assert_menu_bar_pixels(window, application)
        return
    if case == "menus":
        _assert_menu_pixels(window, application)
        return
    fixture_name: str = "environment_map" if case == "environment" else "feature_map" if case in ("bodies", "decals") else "settings_map"
    if case != "cinematic":
        window.show_document(request.getfixturevalue(fixture_name)[0])
    page_id: str = {"objects": "objects", "bodies": "zones", "height": "height", "environment": "environment", "decals": "decals", "cinematic": "cinematics", "texture": "texture"}[case]
    pane: ToolPane = window.shell.tool_pane
    pane.select_page(page_id)
    application.processEvents()
    page: ClassicPage = pane.pages[page_id]
    if case == "texture":
        grid: SlotGrid = page.controls["texture.slot"][0]
        grid.setCurrentIndex(grid.model().index(0, 0))
        application.processEvents()
        image: QImage = grid.viewport().grab().toImage()
        green: list[QPoint] = [QPoint(x, y) for y in range(image.height()) for x in range(image.width())
            if image.pixelColor(x, y) == QColor("#7fff7f")]
        assert len(green) == TEXTURE_OUTLINE_PIXEL_COUNT
        assert max(point.x() for point in green) - min(point.x() for point in green) + 1 == TEXTURE_OUTLINE_WIDTH_CAPTURE_PX
        assert max(point.y() for point in green) - min(point.y() for point in green) + 1 == TEXTURE_OUTLINE_HEIGHT_CAPTURE_PX
        grid.clearSelection()
        application.processEvents()
        cleared: QImage = grid.viewport().grab().toImage()
        assert not any(cleared.pixelColor(x, y) == QColor("#7fff7f")
            for y in range(cleared.height()) for x in range(cleared.width()))
    elif case == "objects":
        _assert_object_pixels(page, application)
    elif case == "bodies":
        for declaration in PAGES:
            pane.select_page(declaration.id)
            application.processEvents()
            _assert_body_pixels(pane.pages[declaration.id])
    elif case == "cinematic":
        _assert_cinematic_pixels(page, application)
    else:
        _assert_page_pixels(case, page)


def _assert_toolbar_pixels(window: MainWindow) -> None:
    for bar in window.shell.toolbars.bars:
        bar_image: QImage = bar.grab().toImage()
        handle_width_px: int = round(style.COMMAND_HANDLE_WIDTH_PX * CAPTURE_SCALE_RATIO)
        handle_colours: list[str] = [bar_image.pixelColor(x, y).name() for y in range(bar_image.height()) for x in range(handle_width_px)]
        assert handle_colours.count(style.COMMAND_GRIP_COLOUR) == GRIP_SHADE_PIXEL_COUNT
        assert handle_colours.count(style.COMMAND_GRIP_LIGHT_COLOUR) == GRIP_DOT_COUNT
        assert bar_image.pixelColor(0, bar_image.height() // 2) == QColor("white")
        buttons: list[QToolButton] = [button for action in bar.actions()
            if isinstance((button := bar.widgetForAction(action)), QToolButton) and button.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextBesideIcon]
        for button in buttons:
            image: QImage = button.grab().toImage()
            text_left_px: int = round((style.COMMAND_CONTENT_INSET_PX + button.iconSize().width() + style.COMMAND_TEXT_GAP_PX) * CAPTURE_SCALE_RATIO)
            reference: QImage = QImage(image.width() * REFERENCE_CANVAS_MULTIPLIER, image.height(), QImage.Format.Format_ARGB32)
            reference.setDevicePixelRatio(CAPTURE_SCALE_RATIO)
            reference.fill(QColor(style.FACE_COLOUR))
            option: QStyleOptionToolButton = QStyleOptionToolButton()
            button.initStyleOption(option)
            # LF14 draws on the full face; the native inset clipped complete captions.
            option.rect.setWidth(button.width() * REFERENCE_CANVAS_MULTIPLIER)
            painter: QPainter = QPainter(reference)
            button.style().drawControl(QStyle.ControlElement.CE_ToolButtonLabel, option, painter, button)
            painter.end()
            caption_colour: QColor = QColor(style.TEXT_COLOUR if button.isEnabled() else style.DISABLED_TEXT_COLOUR)
            actual_ink: set[tuple[int, int]] = {(x, y) for y in range(PIXEL_TOLERANCE_PX, image.height() - PIXEL_TOLERANCE_PX)
                for x in range(text_left_px, image.width()) if image.pixelColor(x, y) == caption_colour}
            reference_ink: set[tuple[int, int]] = {(x, y) for y in range(PIXEL_TOLERANCE_PX, reference.height() - PIXEL_TOLERANCE_PX)
                for x in range(text_left_px, reference.width()) if reference.pixelColor(x, y) == caption_colour}
            actual_left_px: int = min(x for x, _y in actual_ink)
            reference_left_px: int = min(x for x, _y in reference_ink)
            assert {(x - actual_left_px, y) for x, y in actual_ink} == {(x - reference_left_px, y) for x, y in reference_ink}, button.text()
    for bar in window.shell.toolbars.bars[-CAPTION_BAR_COUNT:]:
        buttons = [button for action in bar.actions() if isinstance((button := bar.widgetForAction(action)), QToolButton)
            and button.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextBesideIcon]
        for previous, current in zip(buttons, buttons[1:]):
            pitch_px: float = (current.x() - previous.x()) * CAPTURE_SCALE_RATIO
            assert abs(pitch_px - PANEL_PITCH_CAPTURE_PX) <= 1
    modes: QToolBar = window.shell.toolbars.bars[-2]
    assert abs(modes.x() * CAPTURE_SCALE_RATIO - MODE_LEFT_CAPTURE_PX) <= MODE_LEFT_TOLERANCE_PX
    # The view starts past the default pane, the dock separator and its own frame (the original's
    # 287 capture px came from its narrower pane; owner widened the pane 2026-12-08).
    separator_width_px: int = style.classic_style().pixelMetric(QStyle.PixelMetric.PM_DockWidgetSeparatorExtent)
    expected_view_left_px: float = (DEFAULT_PANE_DOCK_WIDTH_PX + separator_width_px
                                    + style.VIEWPORT_FRAME_WIDTH_PX) * CAPTURE_SCALE_RATIO
    view_left_px: float = window.view_host.shortcut_owner().mapTo(window, QPoint()).x() * CAPTURE_SCALE_RATIO
    assert abs(view_left_px - expected_view_left_px) <= PIXEL_TOLERANCE_PX
    surround: QImage = window.tabs.grab().toImage()
    # 150 percent rounding puts the frame's white line within the last few physical columns.
    edge_colours: list[QColor] = [surround.pixelColor(surround.width() - offset_px, surround.height() // 2)
                                  for offset_px in range(1, PIXEL_TOLERANCE_PX + 2)]
    assert QColor("white") in edge_colours, [colour.name() for colour in edge_colours]
    assert surround.pixelColor(surround.width() - PIXEL_TOLERANCE_PX, surround.height() // 2) == QColor(style.FACE_COLOUR)


def _assert_menu_bar_pixels(window: MainWindow, application: QApplication) -> None:
    bar: QMenuBar = window.menuBar()
    bar.setActiveAction(None)
    application.processEvents()
    idle: QImage = bar.grab().toImage()
    for action in bar.actions():
        rectangle: QRect = _physical(bar.actionGeometry(action))
        assert idle.pixelColor(rectangle.left() + PIXEL_TOLERANCE_PX, rectangle.top() + PIXEL_TOLERANCE_PX) == QColor("white")
    QTest.keyPress(bar, Qt.Key.Key_Alt)
    bar.update()
    application.processEvents()
    pressed: QImage = bar.grab().toImage()
    QTest.keyRelease(bar, Qt.Key.Key_Alt)
    # Alt must add underline ink in the caption band, proving idle did not draw it.
    assert any(pressed.pixelColor(x, y).lightness() < DARK_INK_MAX_CHANNEL
        and idle.pixelColor(x, y).lightness() >= DARK_INK_MAX_CHANNEL
        for y in range(pressed.height()) for x in range(pressed.width() // 2))


def _assert_menu_pixels(window: MainWindow, application: QApplication) -> None:
    bar: QMenuBar = window.menuBar()
    for name, expected_width_px in MENU_WIDTHS_CAPTURE_PX.items():
        menu: QMenu = getattr(window, f"{name}_menu")
        action_rect: QRect = bar.actionGeometry(menu.menuAction())
        anchor: QPoint = bar.mapToGlobal(action_rect.bottomLeft() + QPoint(0, 1))
        QTest.mouseClick(bar, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, action_rect.center())
        application.processEvents()
        assert menu.isVisible(), name
        image: QImage = menu.grab().toImage()
        assert abs(image.width() - expected_width_px) <= PIXEL_TOLERANCE_PX, name
        assert abs(menu.x() - anchor.x()) <= 1, name
        assert abs(menu.y() - anchor.y()) <= 1, name
        menu.close()


def _assert_object_pixels(page: ClassicPage, application: QApplication) -> None:
    tree: ObjectTypeTree = page.controls["objects.placement_type"][0]
    assert tree.textElideMode() == Qt.TextElideMode.ElideNone
    tree.model().clear()
    tree.model().setHorizontalHeaderLabels(["Objects"])
    tree.model().appendRow(QStandardItem("Object_Name_With_A_Long_Clipped_End_Without_Dots"))
    tree.clearSelection()
    application.processEvents()
    body: QImage = tree.viewport().grab().toImage()
    visible: QRect = _physical(tree.viewport().visibleRegion().boundingRect())
    assert visible.width() >= TREE_BODY_CAPTURE_WIDTH_PX - PIXEL_TOLERANCE_PX
    assert body.pixelColor(visible.right(), visible.bottom()) == QColor("white")
    heading: QImage = tree.header().grab().toImage()
    ink: QRect = _dark_bounds(heading)
    assert abs(ink.left() - TREE_HEADER_TEXT_CAPTURE_INSET_PX) <= PIXEL_TOLERANCE_PX
    assert ink.bottom() < heading.height() - 1
    assert heading.pixelColor(heading.width() - PIXEL_TOLERANCE_PX, heading.height() // 2) == QColor("white")
    add_list: AddListCombo = page.controls["objects.add_list"][0]
    add_list_image: QImage = add_list.grab().toImage()
    assert add_list_image.pixelColor(add_list_image.width() // 2, 0) == QColor("#c8c8c8")
    properties: ClassicObjectProperties = page.controls["objects.properties"][0]
    readout: QImage = properties.type_name.grab().toImage()
    assert readout.pixelColor(readout.width() // 2, readout.height() - 1) == QColor(PALE_FIELD_EDGE_COLOUR)
    assert readout.pixelColor(readout.width() - 1, readout.height() // 2) == QColor(PALE_FIELD_EDGE_COLOUR)
    radio: QRadioButton = next(control for control in page.findChildren(QRadioButton) if control.text() == "List")
    radio_image: QImage = radio.grab().toImage()
    visible_radio: QRect = _physical(radio.visibleRegion().boundingRect())
    reference: QImage = QImage(round(CONTROL_WIDTH_PX * CAPTURE_SCALE_RATIO), radio_image.height(), QImage.Format.Format_ARGB32)
    reference.setDevicePixelRatio(CAPTURE_SCALE_RATIO)
    reference.fill(QColor(style.FACE_COLOUR))
    painter: QPainter = QPainter(reference)
    painter.setFont(radio.font())
    painter.setPen(QColor("black"))
    painter.drawText(QRect(0, 0, CONTROL_WIDTH_PX, radio.height()), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, radio.text())
    painter.end()
    reference_ink: QRect = _dark_bounds(reference)
    radio_ink: QRect = _dark_bounds(radio_image, visible_radio)
    assert abs(radio_ink.width() - reference_ink.width()) <= 1
    assert radio_ink.height() == reference_ink.height()


def _assert_body_pixels(page: ClassicPage) -> None:
    if page.spec.id == "zones":
        hints: QAbstractItemView = page.controls["zones.hints"][0]
        hint_body: QImage = hints.viewport().grab().toImage()
        assert hint_body.pixelColor(hint_body.rect().center()) == QColor("white")
        assert hint_body.pixelColor(hint_body.width() - 1, hint_body.height() - 1) == QColor("white")
    for view in page.findChildren(QAbstractItemView):
        if not view.isVisible() or view is page:
            continue
        # The disabled Connections box is gray in the original AI Data capture.
        if isinstance(view, SlotGrid) or view.objectName() == "zone_connections":
            continue
        # Below-fold bodies still need a sampled right edge in the native run.
        page.ensureWidgetVisible(view)
        QApplication.processEvents()
        # Collapsed Cinematic editor tables have no body pixels until a document is attached.
        if view.viewport().size().isEmpty():
            continue
        image: QImage = view.viewport().grab().toImage()
        visible: QRect = _physical(view.viewport().visibleRegion().boundingRect()).intersected(image.rect())
        assert image.pixelColor(image.width() - 1, image.height() - 1) == QColor("white"), view.objectName()
        if not visible.isEmpty():
            assert image.pixelColor(visible.right(), visible.bottom()) == QColor("white"), view.objectName()


def _assert_page_pixels(case: str, page: ClassicPage) -> None:
    if case == "height":
        group: QWidget = page.groups["Height Map"]
        group_image: QImage = group.grab().toImage()
        title_band: QRect = QRect(0, 0, group_image.width(), round(group.fontMetrics().height() * CAPTURE_SCALE_RATIO))
        assert abs(_dark_bounds(group_image, title_band).left() - GROUP_CAPTION_INSET_CAPTURE_PX) <= 1
        preview: QWidget = page.controls["height_preview"][0]
        assert preview.width() * CAPTURE_SCALE_RATIO >= HEIGHT_PREVIEW_WIDTH_CAPTURE_PX
        assert preview.height() * CAPTURE_SCALE_RATIO >= HEIGHT_PREVIEW_HEIGHT_CAPTURE_PX
        assert _physical(preview.visibleRegion().boundingRect()).width() >= HEIGHT_PREVIEW_WIDTH_CAPTURE_PX
        max_label: QLabel = next(label for label in page.findChildren(QLabel) if label.text() == "Max:")
        assert max_label.visibleRegion().boundingRect().width() >= max_label.fontMetrics().horizontalAdvance(max_label.text())
        for key in ("height.height_max", "height.recompute"):
            control: QWidget = page.controls[key][0]
            assert control.isVisibleTo(page.widget())
            image: QImage = control.grab().toImage()
            assert _dark_bounds(image).width() > PIXEL_TOLERANCE_PX
    elif case == "environment":
        field: ClassicField = next(row.control for row in page.rows if row.spec.widget_id == "field:env.sun_ambient")
        assert field.swatch is not None
        field.swatch.set_binding_value((1., 0., 0.))
        swatch: QImage = field.swatch.grab().toImage()
        for y_px, expected_colour in enumerate(SWATCH_TOP_REFERENCE_COLOURS):
            assert swatch.pixelColor(swatch.width() // 2, y_px) == QColor(expected_colour)
        checks: list[QCheckBox] = [check for check in page.findChildren(QCheckBox) if check.text() == "Fog Enabled"]
        assert checks
        for check in checks:
            image = check.grab().toImage()
            first_ink_px: int = _dark_bounds(image).left()
            stem_rows: int = sum(image.pixelColor(first_ink_px, y).lightness() < DARK_INK_MAX_CHANNEL for y in range(image.height()))
            assert stem_rows >= CAPITAL_STEM_MIN_ROWS_PX
    elif case == "decals":
        for key in ("decals.scale_x", "decals.scale_y", "decals.angle"):
            control = page.controls[key][0]
            visible: QRect = _physical(control.visibleRegion().boundingRect())
            assert visible.width() >= DECAL_EXPOSED_WIDTH_CAPTURE_PX
            image = control.grab().toImage()
            assert any(image.pixelColor(x, y) != QColor("white") for y in range(visible.top(), visible.bottom() + 1)
                for x in range(visible.left(), visible.right() + 1))


def _assert_cinematic_pixels(page: ClassicPage, application: QApplication) -> None:
    host: CinematicTracks = page.controls["cinematics.slot"][0]
    host.tabs.setCurrentIndex(0)
    application.processEvents()
    image: QImage = host.tabs.grab().toImage()
    for index in range(host.tabs.count()):
        rectangle: QRect = _physical(host.tabs.tabRect(index))
        assert _dark_bounds(image, rectangle.adjusted(PIXEL_TOLERANCE_PX, PIXEL_TOLERANCE_PX, -PIXEL_TOLERANCE_PX, -PIXEL_TOLERANCE_PX)).width() > PIXEL_TOLERANCE_PX
    target: QRect = _physical(host.tabs.tabRect(1)).adjusted(PIXEL_TOLERANCE_PX, PIXEL_TOLERANCE_PX, -PIXEL_TOLERANCE_PX, -PIXEL_TOLERANCE_PX)
    target_ink: QRect = _dark_bounds(image, target)
    assert abs(target_ink.width() - TARGET_TEXT_CAPTURE_WIDTH_PX) <= 1
    assert abs(target_ink.height() - TARGET_TEXT_CAPTURE_HEIGHT_PX) <= 1
    timeline: VerticalTimeline = page.controls["cinematics.frame"][0]
    strip: QWidget = page.controls["cinematic_key_strip"][0]
    timeline.setValue(timeline.minimum())
    thumb: QRect = timeline.thumb_rectangle()
    assert timeline.y() + thumb.top() > strip.y()
    assert abs(thumb.width() * CAPTURE_SCALE_RATIO - TIMELINE_THUMB_CAPTURE_WIDTH_PX) <= 1
    assert abs(thumb.height() * CAPTURE_SCALE_RATIO - TIMELINE_THUMB_CAPTURE_HEIGHT_PX) <= 1
    thumb_image: QImage = timeline.grab().toImage()
    colours: set[str] = {thumb_image.pixelColor(x, y).name() for y in range(thumb_image.height()) for x in range(thumb_image.width())}
    assert {"#cccccc", "#d6d6d6", "#e7eaea"}.issubset(colours)
    seam: QRect = _physical(host.tabs.tabRect(1))
    assert image.pixelColor(seam.center().x(), seam.top()) == QColor(TAB_SEAM_COLOUR)
    assert image.pixelColor(seam.center().x(), seam.top() + 1) == QColor("#f3f3f3")
    strip.set_frame(strip.range[0])
    strip_image: QImage = strip.grab().toImage()
    green_rows: list[int] = [y for y in range(strip_image.height())
        if strip_image.pixelColor(strip_image.width() // 2, y) == QColor("#00ff00")]
    assert len(green_rows) == STRIP_MARKER_CAPTURE_HEIGHT_PX
    assert min(green_rows) == STRIP_MARKER_TOP_CAPTURE_PX
    overlap: QRect = QRect(host.tabs.mapTo(page.widget(), QPoint()), host.tabs.size()).intersected(strip.geometry())
    # LF15 restores the original strip occlusion and overlapping frame rows.
    assert not overlap.isEmpty()
    selected: QRect = _physical(host.tabs.tabRect(0))
    assert image.pixelColor(selected.center().x(), selected.bottom() - PIXEL_TOLERANCE_PX) == QColor(CINEMATIC_TAB_SELECTED_FACE)
    for label in page.widget().findChildren(QLabel, options=Qt.FindChildOption.FindDirectChildrenOnly):
        if label.text() in ("Start Frame", "End Frame"):
            assert page.widget().childAt(label.geometry().center()) is label
