"""The object lists' right-click menu (Phase 8 X3): Select by, Replace type,
Drop to terrain and Raise by, as the window's command actions. RMB in the map
views pans (E1), so only the Legacy Objects dock and the Modern outliner
have it."""
from PySide6.QtWidgets import QMenu

SELECT_BY_MENU = ("objects.select_by_owner", "objects.select_by_category", "objects.select_by_type",
                  "objects.select_in_zone")
EDIT_COMMANDS = ("objects.replace_type", "objects.drop_to_terrain", "objects.raise_by")
GROUP_COMMANDS = ("objects.group", "objects.ungroup")
LAYER_MENU = ("object_layers.new", "object_layers.assign", "object_layers.unassign")
CONTEXT_GROUP_COMMANDS = (*GROUP_COMMANDS, "prefabs.save", "object_layers.assign")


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


def show_object_menu(window, parent, objectid, global_pos):
    """Right-click on a list row: a row that is not selected becomes the
    primary selection first, then the menu shows."""
    if window is None or not hasattr(window, "command_actions"):
        return None
    objects = window.controllers.objects
    if objectid is not None and objectid not in objects.selected_ids():
        objects.select((objectid,), mode="primary")
    menu = object_context_menu(window, parent)
    try:
        return exec_menu(menu, global_pos)
    finally:
        menu.deleteLater()


def exec_menu(menu, global_pos):
    """The modal menu loop (offscreen tests replace it)."""
    return menu.exec(global_pos)
