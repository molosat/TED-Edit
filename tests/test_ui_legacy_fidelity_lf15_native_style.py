"""LF15 Windows-QPA grabs pin original overlap and shared Legacy paint details.
Each child uses isolated INI settings and cache directories, never the user profile.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from collections.abc import Callable

import pytest
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QColor, QImage, QStandardItem
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QLabel, QSpinBox, QToolButton, QWidget

from test_ui_legacy_fidelity_lf13_native_style import (
    app, windows_environment, CHILD_ENVIRONMENT, NATIVE_TIMEOUT_SECONDS, _dark_bounds,
)
from test_ui_shells import fake_3d, make_window, settings_map, make_map
from tededit.ui.main_window import MainWindow
from tededit.ui.classic import style
from tededit.ui.classic.cinematic import CinematicTracks, VerticalTimeline
from tededit.ui.classic.object_tree import ObjectTypeTree
from tededit.ui.classic.pane import ClassicPage

# Imported fixtures are shared with the earlier native-style regressions.
# ruff: noqa: F401,F811
CAPTURE_SCALE_RATIO = 1.5
WINDOW_WIDTH_PX = 1707
WINDOW_HEIGHT_PX = 933
TEXTURE_INK_WIDTH_PX = 33
TEXTURE_INK_HEIGHT_PX = 9
PIXEL_TOLERANCE_PX = 1
GRIP_BACKING_HEIGHT_PX = 23
GRIP_BACKING_WIDTH_PX = 11
TOOLBAR_BEVEL_ROW_COUNT = 3
TREE_INDENT_CAPTURE_PX = 23
TREE_BRANCH_LEFT_CAPTURE_PX = 9
GRIP_SHADE_PIXEL_COUNT = 15
GRIP_HIGHLIGHT_PIXEL_COUNT = 5
DISABLED_CONTROL_WIDTH_PX = 120
TIMELINE_FACE_HEIGHT_PX = 12
SEPARATOR_SAMPLE_ROW_PX = 5
NUMERIC_HEIGHT_PX = 23
CONTROL_PROBE_LEFT_PX = 301
CONTROL_PROBE_TOP_PX = 201
CHECK_CAPTURE_SIZE_PX = 20
CASES = ("caption", "grip", "selection", "combo", "disabled_caption", "tree", "scroll", "cinematic", "timeline", "pitch", "numeric", "indicators")


@pytest.mark.parametrize("case", CASES)
def test_windows_grab(
    case: str, request: pytest.FixtureRequest, windows_environment: dict[str, str],
) -> None:
    if not os.environ.get(CHILD_ENVIRONMENT):
        result: subprocess.CompletedProcess[str] = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
             "--basetemp", str(Path(windows_environment["TEMP"]) / f"lf15-{case}"),
             f"{__file__}::test_windows_grab[{case}]"],
            env=windows_environment, capture_output=True, text=True, timeout=NATIVE_TIMEOUT_SECONDS,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "1 passed" in result.stdout, result.stdout
        return
    application: QApplication = request.getfixturevalue("app")
    factory: Callable[[], MainWindow] = request.getfixturevalue("make_window")
    window: MainWindow = factory()
    window.resize(WINDOW_WIDTH_PX, WINDOW_HEIGHT_PX)
    window.show_document(request.getfixturevalue("settings_map")[0])
    page_id: str = "cinematics" if case in ("cinematic", "timeline") else "objects"
    window.shell.tool_pane.select_page(page_id)
    application.processEvents()
    page: ClassicPage = window.shell.tool_pane.pages[page_id]
    capture: QImage = window.grab().toImage()
    assert not capture.isNull()
    if case == "caption":
        buttons: list[QToolButton] = window.shell.toolbars.bars[-1].findChildren(QToolButton)
        button: QToolButton = next(button for button in buttons if button.text() == "Texture")
        image: QImage = button.grab().toImage()
        left_px: int = round((button.iconSize().width() + style.COMMAND_TEXT_GAP_PX) * CAPTURE_SCALE_RATIO)
        ink: QRect = _dark_bounds(image, QRect(left_px, 0, image.width() - left_px, image.height()))
        assert ink.width() == TEXTURE_INK_WIDTH_PX
        assert ink.height() == TEXTURE_INK_HEIGHT_PX
    elif case == "pitch":
        image: QImage = window.shell.toolbars.bars[-1].grab().toImage()
        columns: list[int] = [x for x in range(image.width()) if image.pixelColor(x, SEPARATOR_SAMPLE_ROW_PX) == QColor(style.SEPARATOR_COLOUR)]
        assert len(columns) > 1
        assert all(right - left == style.COMMAND_PANEL_CAPTURE_PITCH_PX for left, right in zip(columns, columns[1:]))
    elif case in ("numeric", "indicators"):
        control: QSpinBox | QCheckBox = QSpinBox(window) if case == "numeric" else QCheckBox(window)
        if isinstance(control, QCheckBox):
            control.setChecked(True)
        control.setGeometry(CONTROL_PROBE_LEFT_PX, CONTROL_PROBE_TOP_PX, DISABLED_CONTROL_WIDTH_PX, NUMERIC_HEIGHT_PX)
        style.apply_classic(control)
        control.show()
        control.raise_()
        application.processEvents()
        image: QImage = window.grab().toImage()
        origin: QPoint = control.mapTo(window, QPoint())
        left_px: int = round(origin.x() * CAPTURE_SCALE_RATIO)
        top_px: int = round(origin.y() * CAPTURE_SCALE_RATIO)
        image = image.copy(left_px, top_px, round(control.width() * CAPTURE_SCALE_RATIO), round(control.height() * CAPTURE_SCALE_RATIO))
        if case == "numeric":
            middle_px: int = image.width() // 2
            assert image.pixelColor(middle_px, 0) == QColor("#a0a0a0")
            assert image.pixelColor(middle_px, 1) == QColor("#696969")
            assert image.pixelColor(middle_px, image.height() - 2) == QColor("#e3e3e3")
            assert image.pixelColor(middle_px, image.height() - 1) == QColor("white")
        else:
            blue: list[QPoint] = [QPoint(x, y) for y in range(image.height()) for x in range(image.width()) if image.pixelColor(x, y) == QColor("#005fb8")]
            assert max(point.x() for point in blue) - min(point.x() for point in blue) + 1 == CHECK_CAPTURE_SIZE_PX
            assert max(point.y() for point in blue) - min(point.y() for point in blue) + 1 == CHECK_CAPTURE_SIZE_PX
        control.close()
    elif case == "grip":
        for bar in window.shell.toolbars.bars:
            image: QImage = bar.grab().toImage()
            white_rows: list[int] = [row for row in range(image.height()) if image.pixelColor(0, row) == QColor("white")]
            assert len(white_rows) <= GRIP_BACKING_HEIGHT_PX
            for row in range(image.height() - TOOLBAR_BEVEL_ROW_COUNT, image.height()):
                assert image.pixelColor(0, row) != QColor("white")
            assert image.pixelColor(GRIP_BACKING_WIDTH_PX - 1, SEPARATOR_SAMPLE_ROW_PX) == QColor("white")
            assert image.pixelColor(GRIP_BACKING_WIDTH_PX, SEPARATOR_SAMPLE_ROW_PX) != QColor("white")
            handle_width_px: int = round(style.COMMAND_HANDLE_WIDTH_PX * CAPTURE_SCALE_RATIO)
            colours: list[str] = [image.pixelColor(x, y).name() for y in range(image.height()) for x in range(handle_width_px)]
            assert colours.count(style.COMMAND_GRIP_COLOUR) == GRIP_SHADE_PIXEL_COUNT
            assert colours.count(style.COMMAND_GRIP_LIGHT_COLOUR) == GRIP_HIGHLIGHT_PIXEL_COUNT
    elif case == "selection":
        button: QToolButton = next(button for button in window.shell.toolbars.bars[-1].findChildren(QToolButton) if button.isChecked())
        image: QImage = button.grab().toImage()
        assert image.pixelColor(image.width() - PIXEL_TOLERANCE_PX, image.height() // 2) == QColor(style.COMMAND_SELECTED_EDGE_COLOUR)
        assert image.pixelColor(image.width() - 1 - PIXEL_TOLERANCE_PX, image.height() // 2) == QColor(style.COMMAND_SELECTED_FACE_COLOUR)
    elif case in ("combo", "disabled_caption"):
        combo: QComboBox = QComboBox(page)
        combo.addItem("None")
        combo.setFixedWidth(DISABLED_CONTROL_WIDTH_PX)
        style.apply_classic(combo)
        combo.setEnabled(False)
        combo.show()
        application.processEvents()
        image: QImage = combo.grab().toImage()
        if case == "combo":
            assert image.pixelColor(image.width() // 2, 0) == QColor("#c8c8c8")
            assert image.pixelColor(image.width() // 2, 1) == QColor("#fefefe")
        else:
            assert any(image.pixelColor(x, y) == QColor("#838383") for y in range(image.height()) for x in range(image.width()))
        combo.close()
    elif case == "tree":
        tree: ObjectTypeTree = page.controls["objects.placement_type"][0]
        category: QStandardItem = QStandardItem("Category")
        category.appendRow(QStandardItem("Child"))
        tree.model().clear()
        tree.model().appendRow(category)
        application.processEvents()
        image: QImage = tree.viewport().grab().toImage()
        assert not image.isNull()
        assert abs(tree.indentation() * CAPTURE_SCALE_RATIO - TREE_INDENT_CAPTURE_PX) <= PIXEL_TOLERANCE_PX
        branch_columns: list[int] = [x for y in range(image.height()) for x in range(image.width()) if image.pixelColor(x, y) == QColor("#919191")]
        assert abs(min(branch_columns) - TREE_BRANCH_LEFT_CAPTURE_PX) <= PIXEL_TOLERANCE_PX
    elif case == "scroll":
        image: QImage = page.verticalScrollBar().grab().toImage()
        widths: list[int] = [sum(image.pixelColor(x, y) == QColor("#858585") for x in range(image.width())) for y in range(image.height())]
        assert max(widths) == round(style.SCROLL_THUMB_WIDTH_PX * CAPTURE_SCALE_RATIO)
    elif case == "cinematic":
        host: CinematicTracks = page.controls["cinematics.slot"][0]
        strip: QWidget = page.controls["cinematic_key_strip"][0]
        tabs: QRect = QRect(host.tabs.mapTo(page.widget(), QPoint()), host.tabs.size())
        assert tabs.intersects(strip.geometry())
        assert host.template_page.geometry().intersects(strip.geometry())
        cover: QWidget = page.widget().childAt(host.template_page.geometry().topLeft() + QPoint(1, 1))
        assert cover is host.template_page or host.template_page.isAncestorOf(cover)
        for label in page.widget().findChildren(QLabel, options=Qt.FindChildOption.FindDirectChildrenOnly):
            if label.text() in ("Start Frame", "End Frame"):
                assert page.widget().childAt(label.geometry().center()) is label
    else:
        timeline: VerticalTimeline = page.controls["cinematics.frame"][0]
        image: QImage = timeline.grab().toImage()
        rows: list[int] = [y for y in range(image.height()) if any(image.pixelColor(x, y) == QColor("#cccccc") for x in range(image.width()))]
        assert max(rows) - min(rows) + 1 == TIMELINE_FACE_HEIGHT_PX
