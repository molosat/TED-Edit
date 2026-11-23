"""Where a journey step clicks: a command, a named widget or a map point, as global screen
coordinates on a real editor window. Resolution only; it sends no input and waits for
nothing (tests/journeys/real_input.py and steps.py do). Rules from the M0 spikes,
docs/testing/journeys-spikes.md, "Lookup rules for verification criteria"."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QObject, QPoint, QPointF, QRect
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QAbstractButton, QMenu, QMenuBar, QToolButton, QWidget

from tededit.ui.main_window import MainWindow

# Qt names its own internal children (scroll area viewports, spin box line edits) qt_*.
QT_INTERNAL_NAME_PREFIX = "qt_"
# The Modern rail buttons carry their entry ("Height") in this property.
RAIL_ENTRY_PROPERTY = "railEntry"
# A projected map point must pick back to the ground within this distance.
MAP_POINT_TOLERANCE_WORLD_UNITS = 1.0


class ControlNotFound(Exception):
    """A step's target has no visible, usable control. ``target`` is the command id,
    widget name or map point asked for; ``reason`` says what was missing."""

    def __init__(self, target: str, reason: str) -> None:
        super().__init__(f"{target}: {reason}")
        self.target: str = target
        self.reason: str = reason


@dataclass(frozen=True)
class CommandRoute:
    """How a user reaches a command: one button click, or a menu chain from the menu bar.
    ``menus`` runs from the menu-bar menu down to the menu that holds the action."""

    command_id: str
    action: QAction
    button: QAbstractButton | None
    menus: tuple[QMenu, ...]


def global_rect(widget: QWidget) -> QRect:
    return QRect(widget.mapToGlobal(QPoint(0, 0)), widget.size())


def find_command_route(window: MainWindow, command_id: str) -> CommandRoute:
    action: QAction | None = window.command_actions.get(command_id)
    if action is None:
        raise ControlNotFound(command_id, "no such command")
    return find_action_route(window, action, command_id)


def find_action_route(window: MainWindow, action: QAction, target: str) -> CommandRoute:
    """The route to any menu or button action, commands included (a Recent files entry
    has no command id); ``target`` names it in errors and in the route."""
    if not action.isEnabled():
        reason: str = action.toolTip() or "no reason given"
        raise ControlNotFound(target, f"the command is disabled ({reason})")
    if not action.isVisible():
        # A hidden entry has an empty actionGeometry: a click there hits the menu's first entry.
        raise ControlNotFound(target, "the command is hidden")
    button: QAbstractButton | None = _visible_command_button(action)
    if button is not None:
        return CommandRoute(target, action, button, ())
    menus: tuple[QMenu, ...] | None = _menu_path(window.menuBar(), action, set())
    if menus is None:
        raise ControlNotFound(target, "no visible button and no menu reachable from the menu bar")
    return CommandRoute(target, action, None, menus)


def resolve_command(window: MainWindow, command_id: str) -> QRect:
    """The first control to click for ``command_id``: its button, or else the menu-bar
    entry that opens its menu chain. Opening the rest of the chain needs the menus on
    screen, so steps.click_command walks it with menu_entry_rect as each menu opens."""
    route: CommandRoute = find_command_route(window, command_id)
    if route.button is not None:
        return global_rect(route.button)
    return menu_bar_entry_rect(window.menuBar(), route.menus[0])


def menu_bar_entry_rect(menu_bar: QMenuBar, menu: QMenu) -> QRect:
    local_rect: QRect = menu_bar.actionGeometry(menu.menuAction())
    return local_rect.translated(menu_bar.mapToGlobal(QPoint(0, 0)))


def menu_entry_rect(menu: QMenu, action: QAction) -> QRect:
    """Where ``action`` sits in ``menu``; only meaningful while the menu is open."""
    local_rect: QRect = menu.actionGeometry(action)
    return local_rect.translated(menu.mapToGlobal(QPoint(0, 0)))


def _visible_command_button(action: QAction) -> QAbstractButton | None:
    # Every command action is also added to the window (for its shortcut), so only a
    # button that shows this action as its default action counts as its control.
    for owner in action.associatedObjects():
        if _is_usable_button_for(owner, action):
            return owner
    return None


def _is_usable_button_for(owner: QObject, action: QAction) -> bool:
    if not isinstance(owner, QToolButton) or owner.defaultAction() is not action:
        return False
    return owner.isVisible() and owner.isEnabled()


def _menu_path(menu_bar: QMenuBar, action: QAction, visited: set[int]) -> tuple[QMenu, ...] | None:
    """The menus from the menu bar down to ``action``, depth first. A menu can sit in more
    than one parent (Modern also nests the window menus in an untitled menu button), so
    every parent is tried and only a chain that ends at ``menu_bar`` counts."""
    for owner in action.associatedObjects():
        if not isinstance(owner, QMenu) or id(owner) in visited:
            continue
        visited.add(id(owner))
        entry: QAction = owner.menuAction()
        if not (entry.isVisible() and entry.isEnabled()):
            continue
        if menu_bar in entry.associatedObjects():
            return (owner,) if menu_bar.isVisible() else None
        parents: tuple[QMenu, ...] | None = _menu_path(menu_bar, entry, visited)
        if parents is not None:
            return (*parents, owner)
    return None


def widget_addresses(widget: QWidget) -> tuple[str, ...]:
    """The names a step can use for ``widget``: object name, accessible name, rail entry."""
    names: list[str] = [widget.objectName(), widget.accessibleName(), str(widget.property(RAIL_ENTRY_PROPERTY) or "")]
    return tuple(name for name in names if name and not name.startswith(QT_INTERNAL_NAME_PREFIX))


def resolve_widget(window: MainWindow, object_name: str) -> QRect:
    """The one visible widget answering to ``object_name``. A name that matches nothing but
    ends in ``.<role>`` resolves the part before it and takes its ``role`` attribute, so
    ``height.radius.inner`` is the line edit inside the ``height.radius`` field.
    Legacy's panel-bar and mode-bar tool buttons have no address yet (milestone M2)."""
    matches: list[QWidget] = _visible_widgets_named(window, object_name)
    if not matches and "." in object_name:
        owner_name, role = object_name.rsplit(".", 1)
        owners: list[QWidget] = _visible_widgets_named(window, owner_name)
        matches = [getattr(owner, role) for owner in owners if isinstance(getattr(owner, role, None), QWidget)]
    if not matches:
        raise ControlNotFound(object_name, "no visible widget has this name")
    if len(matches) > 1:
        raise ControlNotFound(object_name, f"{len(matches)} visible widgets have this name")
    return global_rect(matches[0])


def _visible_widgets_named(window: MainWindow, name: str) -> list[QWidget]:
    return [widget for widget in window.findChildren(QWidget)
            if widget.isVisible() and name in widget_addresses(widget)]


def map_point_to_screen(window: MainWindow, map_x: float, map_y: float) -> QPoint:
    """The screen pixel over map point (map_x, map_y) on the ground, in the active
    workspace's view (the 3D view, or the 2D map)."""
    target: str = f"map point ({map_x:g}, {map_y:g})"
    view: QWidget | None = window.terrain_view if window.view_host.three_d_active() else window.view
    if view is None:
        raise ControlNotFound(target, "no view is shown")
    # project() and pick_ground() speak the coordinates of the widget that takes the mouse
    # (the 2D map's viewport, the 3D view itself).
    surface: QWidget = view.mouse_capture_target
    ground_z: float = float(view.ground_height_at(map_x, map_y))
    projected: np.ndarray = view.project(np.array([(map_x, map_y, ground_z)], dtype=float))[0]
    if not np.all(np.isfinite(projected)):
        raise ControlNotFound(target, "the point is behind the camera")
    local_point = QPointF(float(projected[0]), float(projected[1]))
    if not QRect(QPoint(0, 0), surface.size()).contains(local_point.toPoint()):
        raise ControlNotFound(target, "the point is outside the view")
    _check_ground_round_trip(view, local_point, map_x, map_y, target)
    return surface.mapToGlobal(local_point).toPoint()


def _check_ground_round_trip(view: QWidget, local_point: QPointF, map_x: float, map_y: float, target: str) -> None:
    # Picking at the unrounded pixel checks that project() and pick_ground() agree on the
    # camera; the rounded click pixel can be further off on a zoomed-out 2D map.
    picked: tuple[float, float, float] | None = view.pick_ground(local_point)
    if picked is None:
        raise ControlNotFound(target, "the ground pick at the projected pixel found no ground")
    distance: float = float(np.hypot(picked[0] - map_x, picked[1] - map_y))
    if distance > MAP_POINT_TOLERANCE_WORLD_UNITS:
        raise ControlNotFound(target, f"the ground pick lands {distance:.2f} world units away")
