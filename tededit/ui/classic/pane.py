"""Classic tool pages bind presentation rows to the shared controllers.
The pane owns page/tool routing; named widget systems own their editors.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction, QActionGroup, QShowEvent
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDockWidget, QFormLayout, QGroupBox,
                               QLabel, QLineEdit, QPushButton, QSizePolicy,
                               QSpinBox, QStackedWidget, QVBoxLayout, QWidget)

from ...controllers.schema import Applicability, CommitPolicy, Registry, Setting
from ...controllers.terrain import HEIGHT_TOOLS, SHAPE_TOOLS
from ...features import TOOLS as FEATURE_TOOLS
from ..bindings import DockScroll, Links
from .float_spin import ClassicFloatSpin
from .pages import PAGES, PAGE_BY_ID, Group, Page, Row
from .style import apply_classic, mark_legacy_owned

if TYPE_CHECKING:
    from ...document import MapDocument
    from ...controllers import Controllers
    from ...controllers.base import ToolController
    from ...controllers.objects import ObjectsController
    from ..bindings import _BindingScope
    from ..interface_switch import InterfaceSwitcher
    from ..main_window import MainWindow
    from ..shells.legacy import LegacyShell

PANE_WIDTH_PX = 278
PAGE_MARGIN_PX = 6
CHOICE_MIN_CHARACTERS = 6
SIGNED_INT_MIN = -(2 ** 31)
SIGNED_INT_MAX = 2 ** 31 - 1
# Matches the original editor's tooltip.
ENVIRONMENT_TOOLTIP = "Environment (Nature)"
LAND_PAGE_REASON = "This page requires a land map"
PASSABILITY_REASON = "Select Paint passability to edit the terrain passability code"
# M4 replaces these generic entry points with embedded bespoke editors.
EDITOR_PANELS = {"texture": "settings", "environment": "settings", "water": "settings", "objects": "properties",
                 "cinematics": "cinematics", "events": "events", "prefabs": "prefabs",
                 "protect": "layers", "paths": "tools", "measure": "tools",
                 "decals": "features", "tracks": "features", "zones": "features"}


@dataclass
class PageRow:
    spec: Row
    key: str
    control: QWidget
    label: QLabel | None


class ClassicPage(DockScroll):
    def __init__(self, pane: ToolPane, spec: Page) -> None:
        super().__init__()
        self.setParent(pane.stack)
        self._links: Links = Links()
        self.pane: ToolPane = pane
        self.spec: Page = spec
        self.setObjectName("classicPage_" + spec.id)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._dirty = True
        self.rows: list[PageRow] = []
        self.groups: dict[str, QGroupBox] = {}
        self._advanced_contents: dict[QGroupBox, QWidget] = {}
        self.controls: dict[str, list[QWidget]] = {}
        body: QWidget = QWidget(self)
        layout: QVBoxLayout = QVBoxLayout(body)
        layout.setContentsMargins(PAGE_MARGIN_PX, PAGE_MARGIN_PX, PAGE_MARGIN_PX, PAGE_MARGIN_PX)
        self.setWidget(body)
        self.scope: _BindingScope = pane.shell.binder.scope(self)
        for group in spec.groups:
            self._build_group(group, layout)
        layout.addStretch()
        self._register_handlers()
        self.refresh()
        apply_classic(self)

    def _build_group(self, spec: Group, layout: QVBoxLayout) -> None:
        group: QGroupBox = QGroupBox(spec.label, self.widget())
        group.setObjectName("classicGroup_" + self.spec.id + "_" + spec.label)
        self.groups[spec.label] = group
        group.setProperty("showWhen", spec.show_when)
        group.setProperty("advanced", spec.advanced)
        group_layout: QVBoxLayout = QVBoxLayout(group)
        content: QWidget = QWidget(group)
        form: QFormLayout = QFormLayout(content)
        form.setContentsMargins(0, 0, 0, 0)
        # Labels above fields keep the widest page within the classic 278 px.
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        group_layout.addWidget(content)
        if spec.advanced:
            group.setCheckable(True)
            group.setChecked(False)
            content.hide()
            self._advanced_contents[group] = content
        for row in spec.rows:
            bindings: tuple[tuple[str, str], ...] = tuple(dict.fromkeys(("", key) for _tool, key in row.bind_by_tool)) or (("", row.key),)
            for _tool, key in bindings:
                control: QWidget = self._build_control(row, key, content)
                caption: str = row.label or self._label_for(key)
                label: QLabel | None = QLabel(caption, content) if caption else None
                if label is not None:
                    label.setWordWrap(True)
                    label.setBuddy(control)
                    form.addRow(label, control)
                else:
                    form.addRow(control)
                self.rows.append(PageRow(row, key, control, label))
                self.controls.setdefault(key or row.widget_id, []).append(control)
        layout.addWidget(group)

    def _label_for(self, key: str) -> str:
        registry: Registry = self.pane.shell.window.controllers.registry
        if key in registry._settings:
            setting: Setting = registry.setting(key)[1]
            return setting.legacy_alias or setting.label
        if key in registry._commands:
            return registry.command(key)[1].legacy_alias or registry.command(key)[1].plain_label
        return ""

    def _build_control(self, row: Row, key: str, parent: QWidget) -> QWidget:
        registry: Registry = self.pane.shell.window.controllers.registry
        control: QWidget
        if row.widget_id == "texture_slot_search":
            from .slot_grid import ClassicSlotSearch
            control = ClassicSlotSearch(self.controls["texture.slot"][0], parent)
        elif row.widget_id == "slot_grid":
            from .slot_grid import SlotGrid
            control = SlotGrid(self.pane.shell, self.scope, parent)
        elif row.widget_id == "object_type_tree":
            from .object_tree import ObjectTypeTree
            control = ObjectTypeTree(self.pane.shell, self.scope, parent)
        elif row.widget_id == "object_add_list":
            from .object_tree import AddListCombo
            control = AddListCombo(self.pane.shell, self.scope, parent)
        elif row.widget_id == "object_preview":
            from .object_tree import ObjectPreview
            control = ObjectPreview(self.pane.shell, parent)
        elif key == "decals.picker":
            from .decal_picker import ClassicDecalPicker
            control = ClassicDecalPicker(self.pane.shell, parent)
            self.scope.register_editor(key, control)
        elif row.widget_id == "height_operation":
            control = QComboBox(parent)
            for tool in (*HEIGHT_TOOLS, *SHAPE_TOOLS, "Paint passability"):
                control.addItem("Passability" if tool == "Paint passability" else tool, tool)
            self.scope.register_editor(key, control)
        elif row.widget_id == "texture_brush_style":
            control = QComboBox(parent)
            for shape in ("circle", "square"):
                control.addItem(shape.title(), shape)
            control.addItem("Passability", "Paint passability")
            self.scope.register_editor(key, control)
        elif key in registry._commands:
            control = QPushButton(row.label or self._label_for(key), parent)
            self.scope.bind_command(control, key, run=False)
        elif row.widget_id.startswith("field:"):
            from .field_row import ClassicField
            control = ClassicField(self.pane.shell, row.widget_id.removeprefix("field:"), key, parent, self._links)
        elif key in registry._settings:
            control = self._setting_control(key, registry.setting(key)[1], parent)
        else:
            control = QLabel(row.label or row.widget_id.replace("_", " ").capitalize(), parent)
            control.setWordWrap(True)
        control.setObjectName(row.widget_id or key)
        control.setAccessibleName(row.label or self._label_for(key))
        control.setToolTip(control.toolTip() or row.label or self._label_for(key))
        control.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        if isinstance(control, QComboBox):
            control.setMinimumContentsLength(CHOICE_MIN_CHARACTERS)
            control.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        return control

    def _setting_control(self, key: str, setting: Setting, parent: QWidget) -> QWidget:
        control: QWidget
        if setting.editor_id == "colour":
            from .swatch_button import SwatchButton
            controller: ToolController = self.pane.shell.window.controllers.registry.setting(key)[0]
            control = SwatchButton(controller, controller.preview_field(setting.name), parent)
            self.scope.bind(control, key, signal=control.colour_selected)
            return control
        if setting.type is bool:
            control = QCheckBox(parent)
        elif setting.choices is not None:
            control = QComboBox(parent)
        elif setting.type is int:
            control = QSpinBox(parent)
            control.setRange(SIGNED_INT_MIN, SIGNED_INT_MAX)
        elif setting.type is float:
            control = ClassicFloatSpin(parent, decimals=setting.decimals)
        elif setting.type is str:
            control = QLineEdit(parent)
        else:
            control = QPushButton("Edit...", parent)
            control.setProperty("editorKey", key)
            self.scope.register_editor(key, control)
            return control
        if isinstance(control, (QSpinBox, ClassicFloatSpin)):
            control.setKeyboardTracking(setting.commit_policy is not CommitPolicy.EDITING_FINISHED)
        self.scope.bind(control, key)
        return control

    def _register_handlers(self) -> None:
        links: Links = self._links
        registry: Registry = self.pane.shell.window.controllers.registry
        if self.spec.id == "objects":
            objects: ObjectsController = self.pane.shell.window.controllers.objects
            links.connect(objects.changed, self._on_objects_changed)
            links.connect(objects.availability_changed, self._on_objects_availability_changed)
        for group, content in self._advanced_contents.items():
            links.connect(group.toggled, content.setVisible)
        for row in self.rows:
            if row.spec.widget_id == "height_operation":
                links.connect(row.control.activated, partial(self._on_operation_activated, row.control))
            elif row.spec.widget_id == "texture_brush_style":
                links.connect(row.control.activated, partial(self._on_brush_style_activated, row.control))
            elif row.key in registry._commands:
                links.connect(row.control.clicked, partial(self._on_command_clicked, row.key))
            elif isinstance(row.control, QPushButton) and row.control.property("editorKey"):
                links.connect(row.control.clicked, partial(self._on_editor_clicked, row.key))

    def _on_objects_changed(self, _name: str) -> None:
        self.refresh()

    def _on_objects_availability_changed(self) -> None:
        self.refresh()

    def _on_command_clicked(self, key: str, _checked: bool = False) -> None:
        self.pane.shell.window.command_dispatcher.dispatch(key)

    def _on_editor_clicked(self, key: str, _checked: bool = False) -> None:
        family: str = key.split(".", 1)[0]
        name: str = "placement" if family == "objects" and key != "objects.properties" else EDITOR_PANELS.get(family, "tools")
        dock: QDockWidget = self.pane.shell.docks[name]
        dock.show()
        dock.raise_()
        if name == "features":
            dock.tabs.setCurrentIndex(tuple(FEATURE_TOOLS.values()).index(family))
        if name == "settings":
            dock.show_group("Layer materials" if family == "texture" else "Water" if family == "water" else "Environment/Lighting")

    def _on_operation_activated(self, control: QComboBox, index: int) -> None:
        self.pane.shell.window.controllers.session_controller.set("tool", control.itemData(index))

    def _on_brush_style_activated(self, control: QComboBox, index: int) -> None:
        choice: str = control.itemData(index)
        hub: Controllers = self.pane.shell.window.controllers
        if choice == "Paint passability":
            hub.session_controller.set("tool", choice)
            return
        family: str = "passability" if hub.tool() == "Paint passability" else "texture"
        hub.by_id(family).set("shape", choice)

    def refresh(self) -> None:
        shell: LegacyShell = self.pane.shell
        self._dirty = True
        if shell._parked or shell.window.interface_switcher.pending is not None:
            return
        self._dirty = False
        hub: Controllers = self.pane.shell.window.controllers
        tool: str = hub.tool()
        controller: ToolController
        setting: Setting
        for group in self.groups.values():
            group_tools: frozenset[str] | None = group.property("showWhen")
            group.setVisible(group_tools is None or tool in group_tools)
        for row in self.rows:
            refresh: Callable[[], None] | None = getattr(row.control, "refresh", None)
            if refresh is not None:
                refresh()
            shown: bool = row.spec.show_when is None or tool in row.spec.show_when
            if row.spec.bind_by_tool:
                shown = shown and any(owner == tool and key == row.key for owner, key in row.spec.bind_by_tool)
            if row.key in hub.registry._settings:
                controller, setting = hub.registry.setting(row.key)
                state: Applicability = setting.applies(controller)
                shown = shown and not state.hidden
                if isinstance(row.control, QPushButton) and setting.type is object:
                    row.control.setEnabled(state.enabled)
                    row.control.setToolTip(state.reason or setting.tooltip or setting.label)
            elif row.key in hub.registry._commands:
                state = hub.registry.state(row.key)
                row.control.setStatusTip(state.reason)
            row.control.setVisible(shown)
            if row.label is not None:
                row.label.setVisible(shown)
            if row.spec.widget_id == "height_operation":
                row.control.setCurrentIndex(row.control.findData(tool))
            elif row.spec.widget_id == "texture_brush_style":
                shape: str = "Paint passability" if tool == "Paint passability" else hub.texture.get("shape")
                row.control.setCurrentIndex(row.control.findData(shape))
            elif row.key == "passability.code":
                controller, setting = hub.registry.setting(row.key)
                state: Applicability = setting.applies(controller)
                row.control.setEnabled(state.enabled and tool == "Paint passability")
                reason: str = (state.reason or PASSABILITY_REASON) if tool != "Paint passability" else state.reason
                row.control.setToolTip(reason or setting.tooltip or setting.label)


    def release(self) -> None:
        from .field_row import ClassicField
        links: Links | None = getattr(self, "_links", None)
        if links is not None:
            links.release()
        scope: _BindingScope | None = getattr(self, "scope", None)
        if scope is not None:
            scope.release()
        # A field can fail midway through construction, before it becomes a row.
        for field in self.findChildren(ClassicField):
            field.release()
        for row in getattr(self, "rows", ()):
            if isinstance(row.control, ClassicField):
                continue
            release: Callable[[], None] | None = getattr(row.control, "release", None)
            if release is not None:
                release()


class ToolPane(QDockWidget):
    # The pane announces page routing; the toolbar follows without building a page.
    page_selected = Signal(str)

    def __init__(self, shell: LegacyShell) -> None:
        super().__init__("Tool pane", shell.window)
        self.shell: LegacyShell = shell
        self.setObjectName("toolPaneDock")
        self.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea)
        self.setFeatures(QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        self.setTitleBarWidget(QWidget(self))
        self.stack: QStackedWidget = QStackedWidget(self)
        self.stack.setObjectName("classicToolPages")
        self.setWidget(self.stack)
        self.pages: dict[str, ClassicPage] = {}
        self.placeholders: dict[str, QWidget] = {}
        self.last_tools: dict[str, str] = {}
        self.current_page_id = ""
        self.page_actions: dict[str, QAction] = {}
        self._links: Links = Links()
        group: QActionGroup = QActionGroup(self)
        group.setExclusive(True)
        for spec in PAGES:
            placeholder: QWidget = QWidget(self.stack)
            self.placeholders[spec.id] = placeholder
            self.stack.addWidget(placeholder)
            action: QAction = QAction(spec.label, self)
            action.setCheckable(True)
            action.setData(spec.id)
            group.addAction(action)
            self.page_actions[spec.id] = action
        self._register_handlers()
        shell.binder.register_editor("session.tool", self)
        mark_legacy_owned(self)
        apply_classic(self)
        self.hide()

    def showEvent(self, event: QShowEvent) -> None:
        from ..timers import call_later
        if self.shell.window.interface_switcher.pending is None:
            call_later(0, self, self.shell.apply_initial_layout)
        super().showEvent(event)

    def _register_handlers(self) -> None:
        for action in self.page_actions.values():
            self._links.connect(action.triggered, partial(self._on_page_action_triggered, action))
        self._links.connect(self.shell.window.controllers.session_controller.changed, self._on_session_changed)
        self._links.connect(self.shell.window.session.document_replaced, self._on_document_replaced)

    def _on_page_action_triggered(self, action: QAction, _checked: bool = False) -> None:
        self.select_page(action.data())

    def _on_session_changed(self, name: str) -> None:
        if name == "tool":
            self.sync()

    def _on_document_replaced(self, _kind: str, _document: object) -> None:
        self.sync()

    def page_reason(self, page_id: str) -> str:
        document: MapDocument | None = self.shell.window.session.map_document
        is_space: bool = document is not None and getattr(document, "kind", None) == "space"
        return LAND_PAGE_REASON if is_space and PAGE_BY_ID[page_id].land_only else ""

    def select_page(self, page_id: str) -> bool:
        if self.page_reason(page_id):
            return False
        spec: Page = PAGE_BY_ID[page_id]
        tool: str = self.last_tools.get(page_id, spec.tools[0])
        self._show_page(page_id)
        self.shell.window.controllers.session_controller.set("tool", tool)
        return True

    def sync(self) -> None:
        tool: str = self.shell.window.controllers.tool()
        current: Page | None = PAGE_BY_ID.get(self.current_page_id)
        # Measure has several homes; Height is the fallback when the current page has none.
        home: Page = PAGE_BY_ID["height"] if tool == "Measure" else next(page for page in PAGES if tool in page.tools)
        page_id: str = current.id if current is not None and tool in current.tools else home.id
        self.last_tools[page_id] = tool
        for name, action in self.page_actions.items():
            reason: str = self.page_reason(name)
            action.setEnabled(not reason)
            tooltip: str = ENVIRONMENT_TOOLTIP if name == "environment" else PAGE_BY_ID[name].label
            action.setToolTip(reason or tooltip)
            action.setStatusTip(reason or PAGE_BY_ID[name].label)
        self._show_page(page_id)

    def _show_page(self, page_id: str) -> None:
        page_changed: bool = self.current_page_id != page_id
        self.current_page_id = page_id
        self.page_actions[page_id].setChecked(True)
        switcher: InterfaceSwitcher = self.shell.window.interface_switcher
        # A parked pane can follow tool changes without constructing a page
        # in Modern or inside the request-to-readiness timing window.
        window: MainWindow = self.shell.window
        is_mounted_or_starting: bool = window.shell is None or window.shell is self.shell
        can_build: bool = is_mounted_or_starting and not self.shell._parked and switcher.pending is None
        if page_id not in self.pages and can_build:
            # Retain the half-built page so release can undo bindings if construction fails.
            page: ClassicPage = ClassicPage.__new__(ClassicPage)
            try:
                ClassicPage.__init__(page, self, PAGE_BY_ID[page_id])
            except Exception:
                page.release()
                page.setParent(None)
                page.deleteLater()
                raise
            index: int = self.stack.indexOf(self.placeholders[page_id])
            self.stack.removeWidget(self.placeholders[page_id])
            self.stack.insertWidget(index, page)
            self.pages[page_id] = page
        shown_page: QWidget = self.pages.get(page_id, self.placeholders[page_id])
        self.stack.setCurrentWidget(shown_page)
        if page_id in self.pages:
            page = self.pages[page_id]
            if can_build or not page._dirty:
                page.refresh()
        if page_changed:
            self.page_selected.emit(page_id)

    def release(self) -> None:
        links: Links | None = getattr(self, "_links", None)
        if links is not None:
            links.release()
        pages: dict[str, ClassicPage] = getattr(self, "pages", {})
        for page in pages.values():
            page.release()
