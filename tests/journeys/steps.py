"""The journey step: what a step does with real input (act), how it proves the editor
did it (prove), and the shared moves steps are built from (click a command through its
button or menu chain, wait on the event loop, check the foreground). It does not run
journeys, take stills or record results; the runner does."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import QEventLoop, QObject, QPoint, QRect, QTimer
from PySide6.QtGui import QAction, QCursor
from PySide6.QtWidgets import QAbstractButton, QApplication, QMenu, QWidget

from tededit.ui.main_window import MainWindow

from .controls import (
    CommandRoute,
    find_action_route,
    find_command_route,
    global_rect,
    menu_bar_entry_rect,
    menu_entry_rect,
)
from .real_input import CURSOR_MOVE_MS, click, foreground_window_handle, move_cursor
from .run_record import MS_PER_SECOND

STEP_TIMEOUT_SECONDS = 60
MENU_OPEN_TIMEOUT_SECONDS = 5
WAIT_POLL_MS = 10
# How far inside a menu's edge the cursor's path runs, so it stays clear of the border.
MENU_LANE_INSET_PX = 12


class ProofFailed(Exception):
    """A step's prove() found the editor not in the state the step promised."""


@dataclass
class Step:
    name: str
    # The feature-inventory ids (docs/testing/feature-inventory.md) this step exercises.
    coverage_ids: tuple[str, ...]
    act: Callable[[MainWindow], None]
    prove: Callable[[MainWindow], None]
    # The step shows a native file dialog (its sidebar lists the owner's folders): the
    # supervisor blanks the step in the video.
    not_footage: bool = False


def is_window_foreground(window: MainWindow) -> bool:
    return foreground_window_handle() == int(window.winId())


class _ConditionLoop(QEventLoop):
    """An event loop that ends once its condition holds. The poll timer calls a bound
    method, not a lambda: a lambda on a local QTimer leaks what it captures in PySide."""

    def __init__(self, condition: Callable[[], bool]) -> None:
        super().__init__()
        self._condition: Callable[[], bool] = condition

    def quit_if_condition_holds(self) -> None:
        if self._condition():
            self.quit()


def wait_until(condition: Callable[[], bool], timeout_seconds: float = STEP_TIMEOUT_SECONDS) -> bool:
    """Run the event loop until ``condition()`` holds or the timeout passes; True if it held.
    A QTimer checks the condition, so timers and queued work keep running meanwhile."""
    if condition():
        return True
    loop = _ConditionLoop(condition)
    poll = QTimer()
    poll.timeout.connect(loop.quit_if_condition_holds)
    deadline = QTimer()
    deadline.setSingleShot(True)
    deadline.timeout.connect(loop.quit)
    poll.start(WAIT_POLL_MS)
    deadline.start(round(timeout_seconds * MS_PER_SECOND))
    loop.exec()
    poll.stop()
    deadline.stop()
    return condition()


def click_command(window: MainWindow, command_id: str) -> None:
    """Trigger ``command_id`` as a user would: click its button, or click the menu-bar
    entry, then each submenu entry as its menu opens, then the command's own entry."""
    _click_route(window, find_command_route(window, command_id))


def click_menu_action(window: MainWindow, action: QAction, target: str) -> None:
    """Click a menu entry that is not a command (a Recent files path) through its menu chain."""
    _click_route(window, find_action_route(window, action, target))


def _click_route(window: MainWindow, route: CommandRoute) -> None:
    if route.button is not None:
        click(global_rect(route.button).center())
        return
    click(menu_bar_entry_rect(window.menuBar(), route.menus[0]).center())
    entries: list[QAction] = [menu.menuAction() for menu in route.menus[1:]] + [route.action]
    for depth, (menu, entry) in enumerate(zip(route.menus, entries)):
        _wait_for_menu_open(menu)
        menu_rect: QRect = global_rect(menu)
        entry_rect: QRect = menu_entry_rect(menu, entry)
        is_menu_bar_dropdown: bool = depth == 0
        waypoint: QPoint = (_point_below_title(menu_rect, entry_rect) if is_menu_bar_dropdown
                            else _point_inside_submenu(menu_rect))
        move_cursor(waypoint, CURSOR_MOVE_MS)
        click(QPoint(waypoint.x(), entry_rect.center().y()))


class ModalButtonClicker(QObject):
    """Clicks ``button_text`` on the next modal Qt dialog titled ``title`` once it shows.
    Start it before the click that opens the dialog: exec() keeps that click from returning
    until the dialog closes, and only timers run meanwhile. ``error`` says why it gave up."""

    def __init__(self, title: str, button_text: str) -> None:
        super().__init__()
        self.title: str = title
        self.button_text: str = button_text
        self.has_clicked: bool = False
        self.error: str = ""
        self._poll = QTimer(self)
        self._poll.timeout.connect(self._on_poll_timeout)

    def start(self) -> None:
        self._poll.start(WAIT_POLL_MS)

    def is_done(self) -> bool:
        return self.has_clicked or bool(self.error)

    def _on_poll_timeout(self) -> None:
        dialog: QWidget | None = QApplication.activeModalWidget()
        if dialog is None or dialog.windowTitle() != self.title:
            return
        # Stopped first: click() runs the event loop, which would call this again.
        self._poll.stop()
        buttons: list[QAbstractButton] = [button for button in dialog.findChildren(QAbstractButton)
                                          if button.isVisible() and button.text().replace("&", "") == self.button_text]
        if len(buttons) != 1:
            # Closing the dialog unanswered keeps the run from blocking; the step reads error.
            self.error = f"{len(buttons)} visible {self.button_text!r} buttons in {self.title!r}"
            dialog.close()
            return
        click(global_rect(buttons[0]).center())
        self.has_clicked = True


def _point_below_title(dropdown_rect: QRect, entry_rect: QRect) -> QPoint:
    """Leave the menu bar straight down. A diagonal path from the title to a wide dropdown's
    entry crosses the neighbouring titles, and QMenuBar opens a hovered title's menu while
    a popup is open. The x stays under the title, kept inside the entry's left part."""
    title_x: int = QCursor.pos().x()
    lane_x: int = _clamp(title_x, entry_rect.left() + MENU_LANE_INSET_PX, entry_rect.right() - MENU_LANE_INSET_PX)
    return QPoint(lane_x, dropdown_rect.top() + MENU_LANE_INSET_PX)


def _point_inside_submenu(submenu_rect: QRect) -> QPoint:
    """Enter a submenu horizontally from the parent entry, so the path does not sweep the
    parent's sibling entries (hovering one opens its own submenu instead)."""
    cursor_y: int = QCursor.pos().y()
    lane_y: int = _clamp(cursor_y, submenu_rect.top() + MENU_LANE_INSET_PX, submenu_rect.bottom() - MENU_LANE_INSET_PX)
    return QPoint(submenu_rect.left() + MENU_LANE_INSET_PX, lane_y)


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(value, high))


def _wait_for_menu_open(menu: QMenu) -> None:
    if not wait_until(menu.isVisible, MENU_OPEN_TIMEOUT_SECONDS):
        raise TimeoutError(f"menu {menu.title()!r} did not open within {MENU_OPEN_TIMEOUT_SECONDS} s")
