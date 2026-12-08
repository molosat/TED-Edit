"""LF13 pins Legacy toolbar placement, pane allocation and menu anchors.
Native pixel coverage lives in the companion Windows QPA regression tests.
"""

# ruff: noqa: F811 -- shared fixtures intentionally match test arguments.
from collections.abc import Callable

import pytest
from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QApplication, QMenu, QToolBar, QToolButton
from test_ui_shells import app, fake_3d, make_window  # noqa: F401

from tededit.ui.classic import style
from tededit.ui.classic.toolbars import PANEL_TRAILING_SPACE_PX
from tededit.ui.classic.pane import PANE_WIDTH_PX
from tededit.ui.main_window import MainWindow
from tededit.ui.shells.legacy import DEFAULT_PANE_DOCK_WIDTH_PX

CAPTURE_SCALE_RATIO = 1.5
WINDOW_WIDTH_PX = round(2560 / CAPTURE_SCALE_RATIO)
WINDOW_HEIGHT_PX = 900
# The offscreen Windows base reserves two more logical pixels than windowsvista.
# The original's view started 290 capture px in, past its narrow pane (classic.pane.PANE_WIDTH_PX).
ORIGINAL_VIEWPORT_START_CAPTURE_PX = 290
MODE_START_CAPTURE_PX = 1775
GEOMETRY_TOLERANCE_CAPTURE_PX = 4
MENU_WIDTHS_CAPTURE_PX: dict[str, int] = {
    "file": 448, "edit": 310, "view": 368, "tools": 421, "help": 297,
}


def test_toolbar_cluster_reserves_original_trailing_space(
    make_window: Callable[[], MainWindow], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.resize(WINDOW_WIDTH_PX, WINDOW_HEIGHT_PX)
    app.processEvents()
    modes: QToolBar = window.shell.toolbars.bars[1]
    panels: QToolBar = window.shell.toolbars.bars[-1]
    assert abs(modes.x() * CAPTURE_SCALE_RATIO - MODE_START_CAPTURE_PX) <= GEOMETRY_TOLERANCE_CAPTURE_PX
    last_button: QToolButton = panels.widgetForAction(panels.actions()[-1])
    last_button_right_px: int = last_button.mapTo(window, QPoint(last_button.width(), 0)).x()
    assert abs(window.width() - last_button_right_px - PANEL_TRAILING_SPACE_PX) <= 1
    assert [action.text() for action in panels.actions() if not action.isSeparator()][-3:] == [
        "Tracks", "Animation", "Cinematic",
    ]


def test_pane_allocation_keeps_measured_viewport_start(
    make_window: Callable[[], MainWindow], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.resize(WINDOW_WIDTH_PX, WINDOW_HEIGHT_PX)
    app.processEvents()
    viewport_left_px: int = window.view_host.tabs.widget(0).mapTo(window, QPoint()).x()
    # Today's default pane is wider than the original's; the separator and frame keep the same gap.
    expected_start_capture_px: float = (ORIGINAL_VIEWPORT_START_CAPTURE_PX
                                        + (DEFAULT_PANE_DOCK_WIDTH_PX - PANE_WIDTH_PX) * CAPTURE_SCALE_RATIO)
    assert abs(viewport_left_px * CAPTURE_SCALE_RATIO - expected_start_capture_px) <= 1


@pytest.mark.parametrize("name", MENU_WIDTHS_CAPTURE_PX)
def test_original_menu_width_includes_shortcuts_and_ted_edit_row(
    make_window: Callable[[], MainWindow], name: str,
) -> None:
    window: MainWindow = make_window()
    menu: QMenu = getattr(window, f"{name}_menu")
    menu.aboutToShow.emit()
    style.apply_classic(menu)
    expected_width_px: int = round(MENU_WIDTHS_CAPTURE_PX[name] / CAPTURE_SCALE_RATIO)
    assert abs(menu.sizeHint().width() - expected_width_px) <= 1


def test_help_retains_original_position_before_settings(make_window: Callable[[], MainWindow]) -> None:
    window: MainWindow = make_window()
    menus: list[str] = [action.text().replace("&", "") for action in window.menuBar().actions()]
    assert menus == ["File", "Edit", "View", "Tools", "Help", "Settings"]
