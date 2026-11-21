"""Exercise Classic's user-visible routes against the pre-Classic frozen surface.
Coverage uses live controls, including the fields inside bespoke editors.
"""

import json
import os
from collections.abc import Callable
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import TypedDict

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

import test_ui_classic_reach as reach_module

pytest.importorskip("PySide6")
from PySide6.QtGui import QAction, QImage
from PySide6.QtWidgets import QApplication, QGroupBox, QMenu, QTabWidget, QTableWidget, QToolBar, QWidget

from tededit.cinematic import TRACK_NAMES
from tededit.document import MapDocument
from tededit.controllers.base import Prompts
from tededit.controllers.schema import Registry, Setting
from tededit.controllers.base import ToolController
from tededit.controllers.objects import ObjectsController
from tededit.object_fields import FIELDS as OBJECT_FIELDS
from tededit.ui.classic.field_row import ClassicField
from tededit.ui.classic.pages import PAGES
from tededit.ui.classic.pane import PASSABILITY_REASON, ToolPane
from tededit.ui.main_window import MainWindow
from tededit.ui.shells.legacy import LegacyShell
from tededit.ui.slot_usage import SlotUsage
from tededit.ui.settings_dock import WaterFieldAdapter
from editing_helpers import fake_provider
from test_settings import space_settings_map  # noqa: F401
from test_environments import environment_map  # noqa: F401
from test_ui_session import run_until
from test_ui_shells import app, fake_3d, make_window, settings_map  # noqa: F401

BASELINE_PATH = next((Path(__file__).parent / "data").glob("classic_reachable_*.json"))
BASELINE_REVISION = "pre-classic-baseline"
OBJECT_ID = 11
VECTOR_AXIS_COUNT = 3
TIP_SIZE_PX = 4
TIP_WHITE = 255
BRUSH_FAMILY_TOOLS = (("height", "Raise"), ("texture", "Paint texture"), ("passability", "Paint passability"))
EVENT_HEADERS = ("Frame", "Player", "Type", "Objects", "X", "Y", "Z", "Target", "Hard point")
HINT_HEADERS = ("Hint Token", "Hint Value")
USAGE_HEADERS = ("Slot", "Texture", "Cells", "Share")
# These rows have no land presentation; the space pass must expose them independently.
SPACE_ONLY_SETTINGS = frozenset({"objects.scatter_depth", "objects.scatter_z_min", "objects.scatter_z_max"})


class ReachableBaseline(TypedDict):
    revision: str
    source: str
    setting_keys: list[str]
    command_ids: list[str]


def _reachable_menu_actions(window: MainWindow) -> set[QAction]:
    actions: set[QAction] = set()
    pending: list[QAction] = list(window.menuBar().actions())
    while pending:
        action = pending.pop()
        if not action.isVisible() or action in actions:
            continue
        actions.add(action)
        menu: QMenu | None = action.menu()
        if menu is not None:
            pending.extend(menu.actions())
    for toolbar in window.findChildren(QToolBar):
        if toolbar.isVisibleTo(window):
            actions.update(action for action in toolbar.actions() if action.isVisible())
    return actions


def _assert_enabled_or_reason(control: QWidget | QAction, key: str, reason: str) -> None:
    if control.isEnabled():
        return
    # Menu actions can own their tooltip; command gates then explain themselves in the status bar.
    explanations: tuple[str, ...] = (control.toolTip(), control.statusTip()) if isinstance(control, QAction) else tuple(
        (control.toolTip() + "\n" + control.statusTip()).splitlines()
    )
    assert reason and reason in explanations, (
        key, control.objectName(), "disabled without its gating reason", reason, explanations
    )


def _schema_reason(window: MainWindow, key: str) -> str:
    registry: Registry = window.controllers.registry
    if key == "passability.code" and window.controllers.tool() != "Paint passability":
        return registry.setting(key)[1].applies(registry.setting(key)[0]).reason or PASSABILITY_REASON
    if key in registry._settings:
        controller: ToolController
        setting: Setting
        controller, setting = registry.setting(key)
        return setting.applies(controller).reason
    if key in registry._commands:
        return registry.state(key).reason
    return ""


def _collect_exposed(window: MainWindow, exposed: set[str]) -> None:
    shell: LegacyShell = window.shell
    menu_actions: set[QAction] = _reachable_menu_actions(window)
    for bindings in (shell.binder.widgets, shell.binder.editors, shell.binder.triggers):
        for key, controls in bindings.items():
            for control in controls:
                visible: bool = (control in menu_actions if isinstance(control, QAction)
                                 else isinstance(control, QWidget) and control.isVisibleTo(window))
                if visible:
                    # Page gates belong to the pane; bespoke editor states are checked below.
                    if isinstance(control, QWidget) and any(
                        page.isAncestorOf(control) for page in shell.tool_pane.pages.values()
                    ):
                        reason: str = (control.notice.text() if isinstance(control, ClassicField)
                                       else _schema_reason(window, key))
                        _assert_enabled_or_reason(control, key, reason)
                    else:
                        reason = _schema_reason(window, key)
                        if bindings is shell.binder.editors and key == "zones.zone_mode":
                            command_id: str = next(command_id for command_id, triggers in shell.binder.triggers.items()
                                                   if control in triggers)
                            reason = _schema_reason(window, command_id)
                        _assert_enabled_or_reason(control, key, reason)
                    exposed.add(key)
    for command_id, action in window.command_actions.items():
        if action in menu_actions:
            _assert_enabled_or_reason(action, command_id, _schema_reason(window, command_id))
            exposed.add(command_id)


def _visit_branches(root: QWidget, observe: Callable[[], None], window: MainWindow) -> None:
    for group in root.findChildren(QGroupBox):
        if group.isCheckable() and group.title().startswith("Advanced"):
            group.setChecked(True)
    observe()
    for tabs in root.findChildren(QTabWidget):
        if not tabs.isVisibleTo(window):
            continue
        for index in range(tabs.count()):
            if tabs.isTabEnabled(index):
                tabs.setCurrentIndex(index)
                observe()


def _check_menu_settings(window: MainWindow, exposed: set[str]) -> None:
    actions: set[QAction] = _reachable_menu_actions(window)
    settings_actions: dict[str, list[QAction]] = {
        "camera.mode": list(window.camera_mode_actions.values()),
        "session.renderer": list(window.renderer_actions.values()),
        "session.autosave_minutes": list(window.autosave_actions.values()),
        "session.recompute_lighting": [window.lighting_action],
        "session.theme": [window.command_actions["theme.dark"], window.command_actions["theme.light"]],
        "view.key_hints": [window.key_hints_action],
        "view.grid": list(window.grid_actions.values()),
        "view.grid_units": [window.command_actions["view.grid_custom"]],
        "view.compass": [window.compass_action],
        "view.faction_filter": list(window.shell.faction_menu.actions()),
    }
    for key, candidates in settings_actions.items():
        reachable: list[QAction] = [action for action in candidates if not action.isSeparator() and action in actions]
        assert reachable, key
        for action in reachable:
            command_id: object = action.data()
            reason_key: str = command_id if command_id in window.controllers.registry._commands else key
            _assert_enabled_or_reason(action, key, _schema_reason(window, reason_key))
        exposed.add(key)


def _assert_table_fields(table: QTableWidget, headers: tuple[str, ...], window: MainWindow) -> None:
    assert table.isVisibleTo(window), table.objectName()
    assert tuple(table.horizontalHeaderItem(index).text() for index in range(table.columnCount())) == headers
    for column in range(table.columnCount()):
        assert not table.isColumnHidden(column), headers[column]


def _check_bespoke_fields(window: MainWindow, application: QApplication, observe: Callable[[], None]) -> None:
    settings = window.shell.docks["settings"]
    settings.show()
    settings.raise_()
    from tededit.controllers.environment import FILL_ANGLE_FIELDS, FILL_ALIGNMENT_REASON
    if window.controllers.environment.get("force_fill"):
        for name in FILL_ANGLE_FIELDS:
            _assert_enabled_or_reason(settings.editors[name], name, FILL_ALIGNMENT_REASON)
        assert settings.show_group("Environment")
        assert settings.force_fill.isEnabled()
        settings.force_fill.click()
        assert not window.controllers.environment.get("force_fill")
    for name, editor in settings.editors.items():
        assert settings.show_group(editor.spec.group), name
        application.processEvents()
        assert editor.isVisibleTo(window), name
        if not editor.isEnabled():
            if editor.state.text():
                assert editor.state.isVisibleTo(window), name
            elif hasattr(editor, "water_adapter"):
                adapter: WaterFieldAdapter = editor.water_adapter
                _assert_enabled_or_reason(editor, name, adapter.controller.record_applicability(adapter.name).reason)
            else:
                assert editor.spec.access != "read-write", name
                _assert_enabled_or_reason(editor, name, "Access: " + editor.spec.access)
        controls: list[QWidget] = [*editor.spins]
        controls.extend(control for control in (editor.line, editor.combo, editor.unset, editor.colour)
                        if control is not None)
        assert controls, name
        for control in controls:
            assert control.isVisibleTo(window), (name, control.objectName())
            if editor.isEnabled():
                assert control.isEnabled() or control is editor.line and editor.unset.isChecked(), name
        observe()
    properties = window.shell.docks["properties"]
    properties.show()
    properties.raise_()
    properties = properties.body_dock
    assert properties is not None
    for name in ("x", "y", "z"):
        assert getattr(properties, name).isVisibleTo(window), name
    for field in OBJECT_FIELDS:
        control: QWidget = properties.editors[field.key]
        assert control.isVisibleTo(window), field.key
        _assert_enabled_or_reason(control, field.key, window.controllers.objects.field_state(field.key)[1])
    observe()

    cinematic = window.shell.docks["cinematics"]
    cinematic.show()
    cinematic.raise_()
    window.controllers.cinematics.new()
    for slot in TRACK_NAMES:
        window.session.cinematic_document.add_key(slot, 0)
        cinematic.tracks.setCurrentIndex(cinematic.tracks.findData(slot))
        application.processEvents()
        key = window.session.cinematic_document.key(slot, 0)
        headers: tuple[str, ...] = tuple(
            field.name + ("." + "xyz"[axis] if axis is not None else "")
            for field in dataclass_fields(key) if not field.name.startswith("_")
            for axis in (range(VECTOR_AXIS_COUNT) if isinstance(getattr(key, field.name), tuple) else (None,))
        )
        _assert_table_fields(cinematic.table, headers, window)
        for column, name in enumerate(headers):
            control = cinematic.table.cellWidget(0, column)
            assert control is not None and control.isVisibleTo(window), (slot, name)
            assert control.isEnabled(), (slot, name)
        observe()

    events = window.shell.docks["events"]
    events.show()
    events.raise_()
    events = events.body_dock
    assert events is not None
    window.controllers.events.new()
    window.session.replay_document.add_entry("Move", 0, 0, [])
    application.processEvents()
    _assert_table_fields(events.table, EVENT_HEADERS, window)
    for name in ("current_frame", "player", "type_combo", "x", "y", "z"):
        control = getattr(events, name)
        assert control.isVisibleTo(window) and control.isEnabled(), name
    window.session.replay_document.add_entry("Attack", 0, 0, [])
    events.table.selectRow(1)
    for name in ("target", "hard_point", "hard_point_name"):
        control = getattr(events, name)
        assert control.isVisibleTo(window) and control.isEnabled(), name
    observe()
    features = window.shell.docks["features"]
    features.show()
    features.raise_()
    features.tabs.setCurrentIndex(tuple(features.selectors).index("zones"))
    application.processEvents()
    _assert_table_fields(features.hints, HINT_HEADERS, window)
    for name in ("token", "value"):
        assert features.controls["zones"][name].isVisibleTo(window), name
    observe()
    assert settings.show_group("Layer materials")
    settings.show()
    settings.raise_()
    application.processEvents()
    usage_tables: list[SlotUsage] = settings.findChildren(SlotUsage)
    assert usage_tables, "Layer materials must expose the slot usage fields"
    for usage in usage_tables:
        _assert_table_fields(usage.table, USAGE_HEADERS, window)
    observe()


def _prepare_brush_resources(window: MainWindow, application: QApplication, scratch: Path) -> None:
    window.controllers.prompts = Prompts()
    for family, tool in BRUSH_FAMILY_TOOLS:
        assert window.controllers.session_controller.set("tool", tool)
        window.controllers.prompts.answers.append("Classic reach " + family)
        window.command_actions["presets.save"].trigger()
        assert window.controllers.presets.names(family), family
    image = QImage(TIP_SIZE_PX, TIP_SIZE_PX, QImage.Format.Format_Grayscale8)
    image.fill(TIP_WHITE)
    image_path: Path = scratch / "brush-tip.png"
    assert image.save(str(image_path))
    assert window.controllers.height.load_tip(image_path)
    run_until(application, lambda: window.controllers.height.tip is not None)


def _visit_space_controls(
    window: MainWindow, space_document: MapDocument, observe: Callable[[], None],
) -> set[str]:
    window.show_document(space_document)
    pane: ToolPane = window.shell.tool_pane
    objects: ObjectsController = window.controllers.objects
    window.template_provider = fake_provider(space_document)
    objects.provider = window.template_provider
    assert objects.set("placement_type", objects.provider.choices()[0])
    objectid: int = space_document.place_object(objects.provider, objects.get("placement_type"), 0.0, 0.0)
    objects.select([objectid])
    assert objects.set("mode", "Scatter")
    assert objects.set("scatter_fill", "Density")
    assert objects.set("scatter_shape", "Ring")
    assert objects.set("scatter_depth", "Layer depth")
    gated: set[str] = set()
    for spec in PAGES:
        action: QAction = pane.page_actions[spec.id]
        reason: str = pane.page_reason(spec.id)
        if reason:
            assert not action.isEnabled(), spec.id
            _assert_enabled_or_reason(action, spec.id, reason)
            assert action.statusTip() == reason
            previous_page: str = pane.current_page_id
            action.trigger()
            assert not pane.select_page(spec.id) and pane.current_page_id == previous_page
            gated.update(row.key for group in spec.groups for row in group.rows if row.key)
            gated.update(key for group in spec.groups for row in group.rows for _tool, key in row.bind_by_tool)
            continue
        action.trigger()
        assert pane.current_page_id == spec.id
        for tool in spec.tools:
            window.controllers.session_controller.set("tool", tool, force=True)
            _visit_branches(pane.pages[spec.id], observe, window)
    return gated


def test_every_setting_exposable_through_menus_or_panels(
    make_window: Callable[[], MainWindow], environment_map: tuple[MapDocument, bytes],
    space_settings_map: tuple[MapDocument, bytes], app: QApplication, tmp_path: Path,
) -> None:
    baseline: ReachableBaseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    assert baseline["revision"] == BASELINE_REVISION
    window: MainWindow = make_window()
    document, _raw = environment_map
    window.show_document(document)
    # Viewport commands need their live surface before registry gates can be checked.
    window.view_host.show_workspace("3d")
    app.processEvents()
    window.controllers.objects.select([OBJECT_ID])
    _prepare_brush_resources(window, app, tmp_path)
    shell: LegacyShell = window.shell
    land_exposed: set[str] = set()
    space_exposed: set[str] = set()

    def observe() -> None:
        app.processEvents()
        _collect_exposed(window, land_exposed)

    for page in PAGES:
        page_action: QAction = shell.tool_pane.page_actions[page.id]
        assert page_action in _reachable_menu_actions(window), page.id
        page_action.trigger()
        assert shell.tool_pane.current_page_id == page.id
        if page.id == "objects":
            objects: ObjectsController = window.controllers.objects
            window.template_provider = fake_provider(document)
            objects.provider = window.template_provider
            assert objects.set("mode", "Scatter")
            assert objects.set("scatter_fill", "Density")
            assert objects.set("scatter_shape", "Ring")
        _visit_branches(shell.tool_pane.pages[page.id], observe, window)
        for tool in page.tools:
            window.controllers.session_controller.set("tool", tool, force=True)
            _visit_branches(shell.tool_pane.pages[page.id], observe, window)
    _check_bespoke_fields(window, app, observe)
    panels: set[QAction] = _reachable_menu_actions(window)
    for dock in shell.docks.values():
        toggle: QAction = dock.toggleViewAction()
        assert toggle in panels, dock.objectName()
        if not toggle.isChecked():
            toggle.trigger()
        dock.raise_()
        observe()
        assert dock.isVisibleTo(window), dock.objectName()
        _visit_branches(dock, observe, window)
        if dock is not shell.tool_pane:
            toggle.trigger()

    window.command_actions["checkpoints.list"].trigger()
    observe()
    _check_menu_settings(window, land_exposed)
    expected: set[str] = set(baseline["setting_keys"]) | set(baseline["command_ids"])
    land_expected: set[str] = expected - SPACE_ONLY_SETTINGS
    assert expected <= shell.reachable(), sorted(expected - shell.reachable())
    assert land_expected <= land_exposed, f"No visible land route: {sorted(land_expected - land_exposed)}"

    def observe_space() -> None:
        app.processEvents()
        _collect_exposed(window, space_exposed)

    gated: set[str] = _visit_space_controls(window, space_settings_map[0], observe_space)
    _check_menu_settings(window, space_exposed)
    # Auxiliary docks retain controls outside the page schema on both map kinds.
    for dock in shell.docks.values():
        dock.show()
        dock.raise_()
        _visit_branches(dock, observe_space, window)
        if dock is not shell.tool_pane:
            dock.hide()
    space_expected: set[str] = expected
    assert space_expected <= space_exposed | gated, f"No space route or gate: {sorted(space_expected - space_exposed - gated)}"



@pytest.mark.parametrize("route", ["menu_command", "menu_setting", "auxiliary_control", "auxiliary_editor"])
def test_reach_rejects_disabled_routes_with_unrelated_explanations(
    make_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch, route: str,
) -> None:
    window: MainWindow = make_window()
    action: QAction = window.command_actions["file.save"]
    control: QWidget | QAction = action
    if route in ("auxiliary_control", "auxiliary_editor"):
        window.shell.docks["placement"].show()
        window.shell.docks["placement"].raise_()
        control = window.placement_dock.types if route == "auxiliary_editor" else window.placement_dock.spacing
        assert control.isVisibleTo(window)
    elif route == "menu_setting":
        action = next(iter(window.camera_mode_actions.values()))
        control = action
    control.setEnabled(False)
    control.setToolTip("Unrelated description")
    control.setStatusTip("")
    actions: set[QAction] = _reachable_menu_actions(window) if route == "menu_setting" else {action}

    def reachable_actions(_window: MainWindow) -> set[QAction]:
        return actions if not route.startswith("auxiliary_") else set()

    def gating_reason(_window: MainWindow, _key: str) -> str:
        return "Actual gating reason"

    with monkeypatch.context() as patch:
        patch.setattr(window.shell.binder, "widgets", {"objects.spacing": [control]} if route == "auxiliary_control" else {})
        patch.setattr(window.shell.binder, "editors", {"objects.placement_type": [control]} if route == "auxiliary_editor" else {})
        patch.setattr(window.shell.binder, "triggers", {})

        patch.setattr(reach_module, "_reachable_menu_actions", reachable_actions)
        patch.setattr(reach_module, "_schema_reason", gating_reason)
        with pytest.raises(AssertionError, match="disabled without its gating reason"):
            if route == "menu_setting":
                _check_menu_settings(window, set())
            else:
                _collect_exposed(window, set())
