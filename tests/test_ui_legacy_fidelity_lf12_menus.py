"""LF12 pins original Legacy popups and the trailing TED-Edit command submenus.
Shared shell fixtures isolate settings; Modern restoration is covered by Classic tests.
"""

# ruff: noqa: F811 -- shared fixtures intentionally match test arguments.
from collections.abc import Callable

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QMenu
from test_ui_shells import app, fake_3d, make_window  # noqa: F401

from tededit.ui.classic.menus import ClassicMenus
from tededit.ui.main_window import MainWindow

# Frozen from the LF11 menu tree, including the original separator rows.
ORIGINAL_ROWS: dict[str, list[str]] = {
    "file": [
        "&New Land",
        "New S&pace",
        "&Open\u2026",
        "&Save",
        "Save &As...",
        "&Revert",
        "---",
        "&Map Properties",
        "---",
        "E&xit"
    ],
    "edit": [
        "Undo",
        "Redo",
        "---",
        "Cu&t",
        "&Copy",
        "&Paste",
        "---",
        "Reset Passability",
        "Convert Water"
    ],
    "view": [
        "&Toolbar",
        "Status &Bar",
        "---",
        "&Wireframe",
        "&Hide Objects",
        "View &Passability",
        "V&iew Water",
        "View &Fog",
        "View Map Overhea&d",
        "View By Faction",
        "Show Object Ranges",
        "---",
        "Lock Camera",
        "Reset Camera",
        "---",
        "Shader LOD",
        "Water LOD",
        "Detail Settings",
        "Soft Shadows",
        "Bloom",
        "Heat Distortions",
        "Anti-Aliasing"
    ],
    "tools": [
        "Texture View",
        "Height View",
        "Scene View",
        "Object View",
        "---",
        "Compute T&errain Shadows",
        "Remove All Teams",
        "---",
        "Generate Map Preview Image",
        "Rotate Map...",
        "---",
        "Test Map In &Game",
        "---",
        "Object Overview Dialog"
    ],
    "help": [
        "&About TerrainEditor..."
    ]
}

ADDITION_ROWS: dict[str, list[str]] = {
    "file": [
        "Import",
        "Recompute lighting on save",
        "Export",
        "More recent files"
    ],
    "edit": [
        "Checkpoint...",
        "Checkpoints...",
        "Delete objects",
        "Delete decal",
        "Duplicate objects",
        "Rotate heading +15\u00b0",
        "Rotate selection -5\u00b0",
        "Rotate selection +5\u00b0",
        "Replace type...",
        "Pin type to Favourites",
        "Unpin type from Favourites",
        "Arrange",
        "Drop to terrain",
        "Raise by",
        "Select by",
        "Group",
        "Ungroup",
        "Save selection as prefab...",
        "Layers",
        "Scatter field",
        "Reset Passability (slope codes only)"
    ],
    "view": [
        "Centre camera",
        "3D View",
        "2D Map",
        "Profiles",
        "Camera",
        "&Fit",
        "Map camera",
        "Key hints",
        "Grid",
        "Compass",
        "Reference image",
        "Interface",
        "Theme",
        "Original numeric limits",
        "Panels"
    ],
    "tools": [
        "Smaller brush",
        "Larger brush",
        "Auto-paint...",
        "Brush presets",
        "Erosion...",
        "Measure",
        "Clear measurement",
        "Environment",
        "Height",
        "Texture",
        "Passability",
        "Water",
        "Objects",
        "Decals",
        "Tracks",
        "AI Zones",
        "Cinematics",
        "Export map preview…",
        "Shift Map...",
        "Resize Map...",
        "Mirror Map Half...",
        "Drag playable bounds",
        "Place backdrop or planet...",
        "Test again",
        "Check map",
        "Replay Events",
        "Animation",
        "Look Through Camera",
        "Camera track",
        "Target track",
        "Command palette",
        "Python console",
        "Macros",
        "Agent bridge",
        "Set up agent..."
    ],
    "help": [
        "Show &log files"
    ]
}

ADDITION_COMMANDS: dict[str, list[str]] = {
    "file": [
        "height.load_tip",
        "transfer.export_all_objects",
        "transfer.export_heights_png",
        "transfer.export_heights_r16",
        "transfer.export_selected_objects",
        "transfer.import_heights",
        "transfer.import_mask",
        "transfer.import_objects",
        "transfer.import_region"
    ],
    "edit": [
        "checkpoints.create",
        "checkpoints.list",
        "favourites.pin",
        "favourites.unpin",
        "object_layers.assign",
        "object_layers.new",
        "object_layers.unassign",
        "objects.align",
        "objects.arrange_circle",
        "objects.arrange_grid",
        "objects.delete",
        "objects.distribute",
        "objects.drop_to_terrain",
        "objects.duplicate",
        "objects.face_point",
        "objects.field_apply",
        "objects.field_cancel",
        "objects.group",
        "objects.raise_by",
        "objects.replace_type",
        "objects.rotate",
        "objects.rotate_left",
        "objects.rotate_right",
        "objects.select_by_category",
        "objects.select_by_owner",
        "objects.select_by_type",
        "objects.select_in_zone",
        "objects.snap_headings",
        "objects.ungroup",
        "objects.z_spread_50",
        "passability.reset_slopes",
        "prefabs.save"
    ],
    "view": [
        "camera.centre_on",
        "camera.game",
        "camera.home",
        "camera.overhead",
        "camera.perspective",
        "interface.legacy",
        "interface.modern",
        "interface.toggle",
        "profiles.delete",
        "profiles.rename",
        "profiles.save_as",
        "profiles.update",
        "reference.fit",
        "reference.load",
        "reference.lock",
        "reference.place",
        "reference.remove",
        "tactical.next_opening",
        "tactical.preview",
        "theme.dark",
        "theme.light",
        "view.fit",
        "view.grid_custom",
        "view.map_camera"
    ],
    "tools": [
        "agent.bridge",
        "agent.setup",
        "bounds.toggle",
        "brush.larger",
        "brush.smaller",
        "file.test_again",
        "generators.autopaint",
        "generators.erosion",
        "map.check",
        "map.mirror_half",
        "map.resize",
        "map.shift",
        "measure.tool",
        "palette.open",
        "presets.delete",
        "presets.save",
        "rail.0",
        "rail.1",
        "rail.2",
        "rail.3",
        "rail.4",
        "rail.5",
        "rail.6",
        "rail.7",
        "rail.8",
        "rail.9",
        "scripting.batch",
        "scripting.console",
        "space.backdrop",
        "tool.events",
        "measure.clear",
        "cinematic.toggle_look_through",
        "cinematic.camera_track",
        "cinematic.target_track"
    ],
    "help": [
        "help.show_logs"
    ]
}


def menu_rows(menu: QMenu) -> list[str]:
    return ["---" if action.isSeparator() else action.text().split("\t")[0]
            for action in menu.actions()]


def descendant_actions(menu: QMenu) -> set[QAction]:
    actions: set[QAction] = set(menu.actions())
    for action in menu.actions():
        if action.menu() is not None:
            actions.update(descendant_actions(action.menu()))
    return actions


@pytest.mark.parametrize("name", ORIGINAL_ROWS)
def test_original_rows_and_trailing_ted_edit_submenu(
    name: str, make_window: Callable[[], MainWindow],
) -> None:
    window: MainWindow = make_window()
    menu: QMenu = getattr(window, f"{name}_menu")
    menus: ClassicMenus = window.shell.classic_menus
    if name not in ADDITION_ROWS:
        assert menu_rows(menu) == ORIGINAL_ROWS[name]
        assert name not in menus.ted_edit_menus
        return
    extra_rows: list[str] = ["Bookmarks"] if name == "view" else []
    assert menu_rows(menu) == [*ORIGINAL_ROWS[name], "---", *extra_rows, "TED-Edit"]
    submenu: QMenu = menus.ted_edit_menus[name]
    assert menu.actions()[-1].menu() is submenu
    assert menu_rows(submenu) == ADDITION_ROWS[name]
    descendants: set[QAction] = descendant_actions(submenu)
    commands: dict[str, QAction] = {**window.command_actions, **menus.additional_actions}
    reachable: set[str] = window.shell.reachable()
    for command_id in ADDITION_COMMANDS[name]:
        assert commands[command_id] in descendants, command_id
        assert command_id in reachable
        # The palette uses this metadata search, including disabled commands.
        label: str = window.controllers.registry.command(command_id)[1].label
        assert command_id in {entry.id for entry in window.controllers.registry.search(label.replace("&", ""))}


def test_ted_edit_shortcut_triggers_with_submenu_closed(
    make_window: Callable[[], MainWindow], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    submenu: QMenu = window.shell.classic_menus.ted_edit_menus["tools"]
    action: QAction = window.command_actions["palette.open"]
    assert action in submenu.actions() and action in window.actions()
    assert not submenu.isVisible()
    triggered: QSignalSpy = QSignalSpy(action.triggered)
    window.activateWindow()
    window.setFocus()
    app.processEvents()
    QTest.keyClick(window, Qt.Key.Key_K, Qt.KeyboardModifier.ControlModifier)
    app.processEvents()
    assert triggered.count() == 1
    assert window.command_palette.isVisible()
    assert not submenu.isVisible()
    window.command_palette.hide()
