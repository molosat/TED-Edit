"""LF14 checks visible assembled-window geometry and native captures.
Child processes reuse LF13's isolated windows-QPA probe and settings fixtures.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from collections.abc import Callable

import pytest
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter
from PySide6.QtWidgets import QApplication, QLabel, QToolButton, QToolBar, QWidget, QTabBar

from test_ui_legacy_fidelity_lf13_native_style import (
    app, windows_environment, CHILD_ENVIRONMENT, NATIVE_TIMEOUT_SECONDS, _dark_bounds,
)
from test_ui_shells import fake_3d, make_window, settings_map, make_map
from tededit.ui.main_window import MainWindow
from tededit.ui.classic import style
from tededit.ui.classic.pane import ToolPane, ClassicPage
from tededit.ui.classic.object_tree import ObjectTypeTree

# Shared fixtures are intentionally imported for pytest discovery.
# ruff: noqa: F401,F811
CAPTURE_SCALE_RATIO = 1.5
WINDOW_WIDTH_PX = 1707
WINDOW_HEIGHT_PX = 933
HEADER_FONT_SIZE_PT = 8
NORMAL_FONT_STRETCH_PERCENT = 88
CAPTION_WIDTH_TOLERANCE_PX = 1
# The original's two narrow marks share their icon cells with these captions.
COMPACT_CAPTION_LEFT_CAPTURE_PX: dict[str, int] = {"Animation": 3, "Cinematic": 6}
COMPACT_CAPTION_WIDTH_CAPTURE_PX: dict[str, int] = {"Animation": 49, "Cinematic": 47}
CASES = ("captions", "mode_faces", "object_tree", "object_heading", "cinematic_rows")


@pytest.mark.parametrize("case", CASES)
def test_assembled_window(
    case: str, request: pytest.FixtureRequest, windows_environment: dict[str, str],
) -> None:
    if not os.environ.get(CHILD_ENVIRONMENT):
        result: subprocess.CompletedProcess[str] = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
             "--basetemp", str(Path(windows_environment["TEMP"]) / f"lf14-{case}"),
             f"{__file__}::test_assembled_window[{case}]"],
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
    pane: ToolPane = window.shell.tool_pane
    pane.select_page("cinematics" if case == "cinematic_rows" else "objects")
    application.processEvents()
    capture: QImage = window.grab().toImage()
    assert not capture.isNull()
    page: ClassicPage = pane.pages["cinematics" if case == "cinematic_rows" else "objects"]
    if case == "captions":
        panels: QToolBar = window.shell.toolbars.bars[-1]
        buttons: list[QToolButton] = [panels.widgetForAction(action) for action in panels.actions() if not action.isSeparator()]
        for button in buttons:
            text_left_px: int = (round(COMPACT_CAPTION_LEFT_CAPTURE_PX[button.text()] / CAPTURE_SCALE_RATIO)
                if button.text() in COMPACT_CAPTION_LEFT_CAPTURE_PX else
                style.COMMAND_CONTENT_INSET_PX + button.iconSize().width() + style.COMMAND_TEXT_GAP_PX)
            available_px: int = button.width() - text_left_px
            assert button.fontMetrics().horizontalAdvance(button.text()) <= available_px, button.text()
            assert button.visibleRegion().boundingRect().width() == button.width()
            assert button.font().stretch() in (0, NORMAL_FONT_STRETCH_PERCENT)
            origin: QPoint = button.mapTo(window, QPoint())
            caption: QImage = capture.copy(QRect(
                round((origin.x() + text_left_px) * CAPTURE_SCALE_RATIO), round(origin.y() * CAPTURE_SCALE_RATIO),
                round(available_px * CAPTURE_SCALE_RATIO), round(button.height() * CAPTURE_SCALE_RATIO)))
            if button.text() in COMPACT_CAPTION_WIDTH_CAPTURE_PX:
                assert abs(_dark_bounds(caption).width() - COMPACT_CAPTION_WIDTH_CAPTURE_PX[button.text()]) <= CAPTION_WIDTH_TOLERANCE_PX
                continue
            reference: QImage = QImage(caption.size(), QImage.Format.Format_ARGB32)
            reference.setDevicePixelRatio(CAPTURE_SCALE_RATIO)
            reference.fill(QColor(style.FACE_COLOUR))
            painter: QPainter = QPainter(reference)
            font: QFont = QFont(button.font())
            font.setStyleStrategy(QFont.StyleStrategy.NoAntialias)
            painter.setFont(font)
            painter.setPen(QColor(style.TEXT_COLOUR))
            painter.drawText(QRect(0, 0, available_px, button.height()), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, button.text())
            painter.end()
            assert abs(_dark_bounds(caption).width() - _dark_bounds(reference).width()) <= CAPTION_WIDTH_TOLERANCE_PX, button.text()

        for previous, current in zip(buttons, buttons[1:]):
            assert abs(current.x() - previous.x() - style.COMMAND_PANEL_PITCH_PX) <= CAPTION_WIDTH_TOLERANCE_PX
    elif case == "mode_faces":
        modes: QToolBar = window.shell.toolbars.bars[1]
        for action in modes.actions():
            button: QWidget = modes.widgetForAction(action)
            if not isinstance(button, QToolButton) or not button.isVisible():
                continue
            point: QPoint = button.mapTo(window, QPoint(1, 1))
            colour: QColor = capture.pixelColor(round(point.x() * CAPTURE_SCALE_RATIO), round(point.y() * CAPTURE_SCALE_RATIO))
            assert colour.name() != "#ffffff"
    elif case in ("object_tree", "object_heading"):
        tree: ObjectTypeTree = page.controls["objects.placement_type"][0]
        if case == "object_heading":
            assert tree.header().font().pointSize() == HEADER_FONT_SIZE_PT
            assert tree.header().fontMetrics().height() <= tree.fontMetrics().height()
        else:
            assert tree.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
            assert not tree.horizontalScrollBar().isVisible()
            field: QWidget = page.controls["objects.add_list"][0]
            assert not field.visibleRegion().isEmpty()
            assert field.mapTo(window, QPoint()).y() > tree.mapTo(window, QPoint(0, tree.height())).y()
            edge: QPoint = field.mapTo(window, QPoint(1, 0))
            assert capture.pixelColor(round(edge.x() * CAPTURE_SCALE_RATIO), round(edge.y() * CAPTURE_SCALE_RATIO)).name() != style.FACE_COLOUR
    else:
        tabs: QTabBar = page.controls["cinematics.slot"][0].tabs
        tab_area: QRect = QRect(tabs.mapTo(window, QPoint()), tabs.size())
        for key in ("cinematics.start_frame", "cinematics.end_frame"):
            field: QWidget = page.controls[key][0]
            field_area: QRect = QRect(field.mapTo(window, QPoint()), field.size())
            assert tab_area.top() < field_area.bottom()
        strip: QWidget = page.controls["cinematic_key_strip"][0]
        strip_area: QRect = QRect(strip.mapTo(window, QPoint()), strip.size())
        assert tab_area.intersects(strip_area)
