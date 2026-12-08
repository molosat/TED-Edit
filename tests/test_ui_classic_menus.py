"""Legacy Classic M1: per-shell menu layouts (the recorded test results, LC-D14, LC-K8).

Modern's menu tree is pinned by tests/golden/modern_menu_tree.json (today's
tree). Regenerate it only for a deliberate Modern menu change:
TEDEDIT_WRITE_MENU_GOLDEN=1 py -3.12 -m pytest tests/test_ui_classic_menus.py -k golden
"""

import json
import os
import sys
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QApplication

from tededit import kernel
from tededit.controllers.view import OUTSIDE_DIM_LABEL
from tededit.document import MapDocument
from tededit.model import ObjectInfo
from tededit.ui.classic.menus import LABELS, STATUS_BAR_SHORTCUT, TOOLBAR_SHORTCUT
from tededit.ui.main_window import MainWindow
from tededit.ui.view_host import WORKSPACE_3D
from test_d3d_objects import assets_for, crc
from test_ui_interface_switch import switch
from test_ui_shells import app, fake_3d, make_window, make_map  # noqa: F401

sys.path.insert(0, str(kernel.locate_kernel() / "tests"))
import ted_fixtures as fx  # noqa: E402

GOLDEN = Path(__file__).parent / "golden" / "modern_menu_tree.json"
CLASSIC_BAR = ["&File", "&Edit", "&View", "&Tools", "&Help", "&Settings"]
TEAM_MAP_CELLS = 8
PASSABILITY_CLEAR = 1
POPULATED_TEAM_ID = 11
POPULATED_POSITION = (80, 80, 0)
# Every member candidate of a company this far off the map lies outside it, so none spawns.
STRANDED_TEAM_ID = 12
STRANDED_POSITION = (-5000, -5000, 0)


def entries(menu):
    out = []
    for action in menu.actions():
        if action.isSeparator():
            out.append("---")
        elif action.menu() is not None:
            out.append({"menu": action.text(), "items": entries(action.menu())})
        else:
            out.append({"text": action.text(), "data": str(action.data()) if action.data() is not None else None,
                        "shortcuts": [key.toString() for key in action.shortcuts()],
                        "checkable": action.isCheckable(), "icon_null": action.icon().isNull(),
                        "status_tip": action.statusTip(), "visible": action.isVisible()})
    return out


def menu_tree(window):
    return [{"menu": action.text(), "items": entries(action.menu())}
            for action in window.menuBar().actions() if action.menu() is not None]


def titles(menu):
    """Each entry's label (a proxy's displayed shortcut, after a tab, left out)."""
    return [("---" if action.isSeparator() else action.text().split("\t")[0]) for action in menu.actions()]


def reachable(window):
    """Every action reachable from the menu bar (by identity)."""
    found, pending = set(), [action.menu() for action in window.menuBar().actions() if action.menu()]
    while pending:
        menu = pending.pop()
        for action in menu.actions():
            if action.menu() is not None:
                pending.append(action.menu())
            elif not action.isSeparator():
                found.add(action)
    return found


def command(window, command_id):
    return window.command_actions[command_id]


def test_modern_menu_tree_unchanged_except_agent_actions(
    make_window: Callable[[], MainWindow], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    assert switch(window, app, "modern") == (True, "")
    tree: list[dict[str, Any]] = menu_tree(window)
    existing_tree: list[dict[str, Any]] = deepcopy(tree)
    tools_menu: dict[str, Any] = next(menu for menu in existing_tree if menu["menu"] == "&Tools")
    assert tools_menu["items"].pop(0) == {
        "text": "Agent bridge", "data": "agent.bridge", "shortcuts": [], "checkable": True,
        "icon_null": True, "status_tip": "Agent bridge", "visible": True,
    }
    assert tools_menu["items"].pop(0) == {
        "text": "Set up agent...", "data": "agent.setup", "shortcuts": [], "checkable": False,
        "icon_null": True, "status_tip": "Set up agent...", "visible": True,
    }
    view: dict[str, Any] = next(menu for menu in existing_tree if menu["menu"] == "&View")
    graphics: dict[str, Any] = view["items"].pop(0)
    assert graphics["menu"] == "Graphics quality"
    assert [item["menu"] for item in graphics["items"]] == ["Shader LOD", "Water LOD", "Detail Settings"]
    assert view["items"].pop(0)["text"] == "Original numeric limits"
    if os.environ.get("TEDEDIT_WRITE_MENU_GOLDEN") == "1":
        GOLDEN.write_text(json.dumps(existing_tree, indent=1, ensure_ascii=True) + "\n", encoding="utf-8")
    assert existing_tree == json.loads(GOLDEN.read_text(encoding="utf-8"))
    # A round trip through Legacy puts back the same tree, labels and checks.
    assert switch(window, app, "legacy") == (True, "")
    assert menu_tree(window) != tree
    assert switch(window, app, "modern") == (True, "")
    assert menu_tree(window) == tree


def test_classic_menu_order_and_contents(make_window, app):
    window = make_window()
    assert [action.text() for action in window.menuBar().actions()] == CLASSIC_BAR
    file_titles = titles(window.file_menu)
    assert file_titles[:10] == ["&New Land", "New S&pace", command(window, "file.open").text(), "&Save",
                                command(window, "file.save_as").text(), "&Revert", "---",
                                command(window, "map.properties").text(), "---", "E&xit"]
    assert file_titles[10:] == ["---", "TED-Edit"]
    assert titles(window.shell.classic_menus.ted_edit_menus["file"]) == [
        "Import", "Recompute lighting on save", "Export", "More recent files"]
    edit = window.edit_menu.actions()
    originals = ("edit.undo", "edit.redo", "objects.cut", "objects.copy", "objects.paste",
                 "passability.reset", "water.convert")
    assert [action for action in edit if action in [command(window, key) for key in originals]] == [
        command(window, key) for key in originals]
    assert edit[edit.index(command(window, "edit.redo")) + 1].isSeparator()
    assert edit[edit.index(command(window, "passability.reset")) + 1] is command(window, "water.convert")
    tools: list[QAction] = window.tools_menu.actions()
    original_tools: list[QAction] = [command(window, key) for key in ("tool.texture", "tool.height", "tool.environment", "tool.objects",
                       "map.compute_shadows")] + [window.shell.classic_menus.remove_teams_action,
                       command(window, "file.export_map_preview"), command(window, "map.rotate"),
                       command(window, "file.test_in_game"), window.shell.classic_menus.object_overview_action]
    assert [action for action in tools if action in original_tools] == original_tools
    assert tools[tools.index(command(window, "tool.height")) + 1] is command(window, "tool.environment")
    assert tools[tools.index(command(window, "map.rotate")) + 1].isSeparator()
    assert window.shell.classic_menus.additional_menu.menuAction() not in window.shell.classic_menus.panels_menu.actions()
    assert window.settings_menu.actions() and "Thumbnails..." in titles(window.settings_menu)
    assert titles(window.help_menu) == ["&About TerrainEditor...", "---", "TED-Edit"]


def test_inline_recent_files_four_then_more(make_window, app, tmp_path):
    window = make_window()
    paths = [str(tmp_path / f"map{index}.ted") for index in range(1, 8)]
    window.settings.setValue("recentFiles", paths)
    window._refresh_recent()
    file_titles = titles(window.file_menu)
    start = file_titles.index(command(window, "map.properties").text()) + 2
    assert file_titles[start:start + 4] == ["&1 map1.ted", "&2 map2.ted", "&3 map3.ted", "&4 map4.ted"]
    more = window.shell.classic_menus.more_recent_menu
    assert [action.data() for action in more.actions()] == paths[4:] and more.isEnabled()
    inline = [action for action in window.file_menu.actions() if action.text().startswith("&1 ")][0]
    assert inline.data() == paths[0] and inline.statusTip() == f"Open {paths[0]}"
    opened = []
    window.open_map = opened.append
    inline.trigger()
    assert opened == [paths[0]]
    assert switch(window, app, "modern") == (True, "")
    assert [action.data() for action in window.recent_menu.actions()] == paths    # Modern's submenu keeps all 10


def test_view_flat_list_and_panels_submenu(make_window, make_map, app):
    window = make_window()
    view = titles(window.view_menu)
    assert view[:23] == ["&Toolbar", "Status &Bar", "---", "&Wireframe", "&Hide Objects", "View &Passability", "V&iew Water",
                         "View &Fog", "View Map Overhea&d", "View By Faction", "Show Object Ranges", "---",
                         "Lock Camera", "Reset Camera", "---", "Shader LOD", "Water LOD", "Detail Settings",
                         "Soft Shadows", "Bloom", "Heat Distortions", "Anti-Aliasing", "---"]
    assert view[-1] == "TED-Edit"
    assert titles(window.shell.classic_menus.ted_edit_menus["view"])[-1] == "Panels"
    panels = window.shell.classic_menus.panels_menu
    assert [action for action in panels.actions()] == [
        window.shell.docks[name].toggleViewAction()
        for name in ("tool_pane", "tools", "layers", "objects", "properties", "placement", "cinematics", "events", "settings",
                     "features", "gameplay", "check", "game_log", "prefabs", "console")] + [
                         window.shell.classic_menus.pages_menu.menuAction(),
                         window.shell.classic_menus.panel_separator, window.shell.reset_layout_action]
    hide = command(window, "view.toggle_objects")
    assert hide.isCheckable() and not hide.isChecked()
    hide.trigger()
    assert hide.isChecked() and not window.controllers.view.get("objects_visible")
    doc, _ = make_map(14, 14, lighting=True)
    assert window.open_map(doc.path)
    view_controller = window.controllers.view
    for key, action in window.shell.classic_menus.layer_actions.items():
        applicability = view_controller.applicability(key)
        assert action.isEnabled() == applicability.enabled, key
        assert action.isEnabled() or action.toolTip() == applicability.reason, key
        if action.isEnabled():
            before = view_controller.get(key)
            action.trigger()
            assert view_controller.get(key) == (not before) == action.isChecked(), key
    window.shell.classic_menus.status_bar_action.trigger()
    assert window.statusBar().isHidden()
    window.shell.classic_menus.status_bar_action.trigger()
    assert not window.statusBar().isHidden()


def test_tools_view_items_on_ctrl_f1_to_f4(make_window, app):
    window = make_window()
    for command_id, label, key in (("tool.texture", "Texture View", "Ctrl+F1"), ("tool.height", "Height View", "Ctrl+F2"),
                                   ("tool.environment", "Scene View", "Ctrl+F3"),
                                   ("tool.objects", "Object View", "Ctrl+F4")):
        action = command(window, command_id)
        assert action in window.tools_menu.actions() and action.text() == label
        assert QKeySequence(key) in action.shortcuts() and not action.isCheckable()


def test_label_overrides_restored_on_swap(make_window, app):
    window = make_window()
    classic = {command_id: command(window, command_id).text() for command_id in LABELS}
    assert classic == LABELS
    assert switch(window, app, "modern") == (True, "")
    for command_id in LABELS:
        _, spec = window.controllers.registry.command(command_id)
        assert command(window, command_id).text() == spec.label, command_id
    assert not command(window, "view.toggle_objects").isCheckable()
    assert switch(window, app, "legacy") == (True, "")
    assert {command_id: command(window, command_id).text() for command_id in LABELS} == LABELS


def test_every_action_reachable_in_both_layouts(make_window, app):
    window = make_window()
    assert switch(window, app, "modern") == (True, "")
    modern = reachable(window)
    modern_recent = {action.data() for action in window.recent_menu.actions()}
    assert switch(window, app, "legacy") == (True, "")
    classic = reachable(window)
    missing = {action.text() for action in modern - classic if action.parent() is not window.recent_menu}
    assert missing == {OUTSIDE_DIM_LABEL}
    classic_recent = {action.data() for action in classic if action.data() in modern_recent}
    assert classic_recent == modern_recent
    # The docks' toggles and the faction menu are reachable only in Legacy, as before.
    assert all(dock.toggleViewAction() in classic for dock in window.shell.docks.values())


def test_ctrl_t_ctrl_b_legacy_only_no_conflicts(make_window, app):
    window = make_window()
    bound = {QKeySequence(key).toString() for _id, (_c, spec) in window.controllers.registry.commands()
             for key in (spec.shortcut or ()) if not key.startswith("std:")}
    window_keys = {key.toString() for action in window.actions() for key in action.shortcuts()
                   if action not in (window.shell.classic_menus.status_bar_action, window.shell.toolbars.toolbar_action)}
    for key in (STATUS_BAR_SHORTCUT, TOOLBAR_SHORTCUT):
        assert QKeySequence(key).toString() not in bound and QKeySequence(key).toString() not in window_keys, key
    status = window.shell.classic_menus.status_bar_action
    assert status in window.actions() and status.shortcut() == QKeySequence(STATUS_BAR_SHORTCUT)
    assert switch(window, app, "modern") == (True, "")
    keys = {key.toString() for action in window.actions() for key in action.shortcuts()}
    assert QKeySequence(STATUS_BAR_SHORTCUT).toString() not in keys
    assert QKeySequence(TOOLBAR_SHORTCUT).toString() not in keys


def team_map(tmp_path: Path, *, stranded: bool) -> Path:
    """An all-Clear map with a company inside it and, when ``stranded``, one far off it."""
    records: list[bytes] = [fx.modern_object_record(POPULATED_TEAM_ID, crc("SQUAD"), POPULATED_POSITION, (0, 0, 0))]
    if stranded:
        records.append(fx.modern_object_record(STRANDED_TEAM_ID, crc("SQUAD"), STRANDED_POSITION, (0, 0, 0)))
    cell_count: int = TEAM_MAP_CELLS * TEAM_MAP_CELLS
    raw: bytes = fx.land_map(*records, grid=fx.height_grid(TEAM_MAP_CELLS, TEAM_MAP_CELLS,
                                                           layers=fx.layer_list(fx.retail_like_names())),
                             extra_terrain=fx.passability_chunk([PASSABILITY_CLEAR] * cell_count))
    path: Path = tmp_path / "teams.ted"
    path.write_bytes(raw)
    return path


def open_team_map(make_window: Callable[[], MainWindow], path: Path) -> MainWindow:
    window: MainWindow = make_window()
    assert window.open_map(path)
    window.view_host.show_workspace(WORKSPACE_3D)
    window.terrain_view.object_assets = assets_for(names=("SQUAD",))
    return window


def object_ids(document: MapDocument) -> list[int]:
    return sorted(placed.objectid for placed in document.objects)


def test_remove_all_teams_reports_when_every_team_has_members(
    make_window: Callable[[], MainWindow], app: QApplication, tmp_path: Path,
) -> None:
    window: MainWindow = open_team_map(make_window, team_map(tmp_path, stranded=False))
    window.shell.classic_menus.remove_teams_action.trigger()
    assert object_ids(window.document) == [POPULATED_TEAM_ID]
    assert not window.document.dirty
    assert window.statusBar().currentMessage() == "No memberless teams to remove"


def test_remove_all_teams_deletes_memberless_teams_as_one_undo_step(
    make_window: Callable[[], MainWindow], app: QApplication, tmp_path: Path,
) -> None:
    window: MainWindow = open_team_map(make_window, team_map(tmp_path, stranded=True))
    document: MapDocument = window.document
    before: tuple[ObjectInfo, ...] = document.objects
    window.shell.classic_menus.remove_teams_action.trigger()
    app.processEvents()
    assert object_ids(document) == [POPULATED_TEAM_ID]
    assert document.dirty
    document.undo()
    assert document.objects == before
