"""The object lists' right-click menu (Phase 8 X3): Select by, Replace type,
Drop to terrain and Raise by, as the window's command actions. RMB in the map
views pans (E1), so only the Legacy Objects dock and the Modern outliner
have it."""
from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from PySide6.QtCore import QPoint
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QInputDialog, QMenu, QWidget

from ..object_categories import CHIPS
from ..templates import TemplateChoice

if TYPE_CHECKING:
    from .main_window import MainWindow

SELECT_BY_MENU = ("objects.select_by_owner", "objects.select_by_category", "objects.select_by_type",
                  "objects.select_in_zone")
EDIT_COMMANDS = ("objects.replace_type", "objects.drop_to_terrain", "objects.raise_by")
GROUP_COMMANDS = ("objects.group", "objects.ungroup")
LAYER_MENU = ("object_layers.new", "object_layers.assign", "object_layers.unassign")
CONTEXT_GROUP_COMMANDS = (*GROUP_COMMANDS, "prefabs.save", "object_layers.assign")
DEFAULT_CATEGORY = "Automatic (from game XML)"


def add_set_category_action(menu: QMenu, window: MainWindow, name: str) -> None:
    action = menu.addAction("Set category...")
    library = window.controllers.profiles.known_library()
    action.setEnabled(library.writable)
    action.setToolTip(library.reason)
    action.triggered.connect(partial(_on_set_category_triggered, window, menu.parentWidget(), name))


def _on_set_category_triggered(window: MainWindow, parent: QWidget, name: str) -> None:
    choices = (DEFAULT_CATEGORY, *CHIPS)
    current = window.template_provider.category_override(TemplateChoice(name, "map")) or DEFAULT_CATEGORY
    category, accepted = QInputDialog.getItem(parent, "Set category", name, choices,
                                               choices.index(current), editable=False)
    if accepted:
        window.controllers.profiles.set_category_override(name, None if category == DEFAULT_CATEGORY else category)


def object_context_menu(window, parent) -> QMenu:
    """A menu of the window's own actions, so their enablement follows the
    commands' availability."""
    menu = QMenu(parent)
    menu.setObjectName("objectContextMenu")
    for group in (SELECT_BY_MENU, EDIT_COMMANDS, CONTEXT_GROUP_COMMANDS):
        if menu.actions():
            menu.addSeparator()
        for cid in group:
            window._sync_command(cid)
            menu.addAction(window.command_actions[cid])
    return menu


def show_object_menu(window: MainWindow | None, parent: QWidget, objectid: int | None,
                     global_pos: QPoint) -> QAction | None:
    """Right-click on a list row: a row that is not selected becomes the
    primary selection first, then the menu shows."""
    if window is None or not hasattr(window, "command_actions"):
        return None
    objects = window.controllers.objects
    if objectid is not None and objectid not in objects.selected_ids():
        objects.select((objectid,), mode="primary")
    menu = object_context_menu(window, parent)
    placed = objects._roster.get(objectid)
    if placed is not None and objects.provider is not None:
        menu.addSeparator()
        add_set_category_action(menu, window, objects.provider.type_name(placed))
    try:
        return exec_menu(menu, global_pos)
    finally:
        menu.deleteLater()


def exec_menu(menu, global_pos):
    """The modal menu loop (offscreen tests replace it)."""
    return menu.exec(global_pos)
