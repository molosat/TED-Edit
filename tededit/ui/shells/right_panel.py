"""Pinnable schema details and view layers, retained while the shell is parked."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QFormLayout, QGroupBox, QPushButton,
                              QScrollArea, QTabWidget, QVBoxLayout, QWidget)
from ..controls import build_control
from .selection_tab import SelectionTab
from .outliner_tab import OutlinerTab
from .history_tab import HistoryTab
from ..theme import apply_theme, theme_batch
from ..theme.widgets import SegmentedControl, ValueSlider

TOOL_COMMANDS = {"height": ("height.recompute", "height.load_png", "height.export_png"),
                 "texture": ("materials.load", "materials.save"), "water": ("water.convert",),
                 "objects": ("objects.place_at_centre", "objects.clear_add_list", "objects.duplicate", "objects.delete")}


def layer_setting(key):
    return key.startswith("view.") and (key.endswith(("_visible", "_opacity")) or key == "view.faction_filter")


class RightPanel(QWidget):
    def __init__(self, window, binder, parent=None):
        super().__init__(parent)
        self.window, self.registry = window, binder.registry
        self.scope = binder.scope(self)
        self.controller_id = ""
        self.pinned = False
        self.pages = {}
        self.controls = {}
        self.setObjectName("modernRightPanel")
        self.setMinimumWidth(200)
        self.resize(296, 500)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget(self)
        layout.addWidget(self.tabs)
        self.details = QWidget(self.tabs)
        details_layout = QVBoxLayout(self.details)
        details_layout.setContentsMargins(6, 6, 6, 6)
        self.pin_button = QPushButton("Pin Tool Details", self.details)
        self.pin_button.setCheckable(True)
        self.pin_button.clicked.connect(self.pin)
        details_layout.addWidget(self.pin_button)
        self.scroll = QScrollArea(self.details)
        self.scroll.setWidgetResizable(True)
        self.stack = QWidget()
        self.stack_layout = QVBoxLayout(self.stack)
        self.stack_layout.setContentsMargins(0, 0, 0, 0)
        self.scroll.setWidget(self.stack)
        details_layout.addWidget(self.scroll)
        self.layers = QScrollArea(self.tabs)
        self.layers.setWidgetResizable(True)
        self.layer_controls = {}
        self.selection = SelectionTab(window, binder, self.tabs)
        self.outliner = OutlinerTab(window, binder, self.tabs)
        self.history = HistoryTab(window, binder, self.tabs)
        self.tabs.addTab(self.selection, "Selection")
        self.tabs.addTab(self.outliner, "Outliner")
        self.tabs.addTab(self.layers, "Layers")
        self.tabs.addTab(self.history, "History")
        self.tabs.addTab(self.details, "Tool Details")
        self.tabs.currentChanged.connect(self._show_layers)

    @theme_batch()
    def _show_layers(self, index):
        if self.tabs.widget(index) is not self.layers or self.layers.widget() is not None:
            return
        layer_root = QWidget(self.layers)
        form = QFormLayout(layer_root)
        for key, (_controller, setting) in self.registry.settings():
            if layer_setting(key):
                control = build_control(self.scope, key, setting, layer_root)
                self.layer_controls[key] = control
                form.addRow(setting.label, control)
        self.layers.setWidget(layer_root)
        apply_theme(layer_root)

    def pin(self, on):
        self.pinned = bool(on)
        self.pin_button.setChecked(self.pinned)
        self.pin_button.setText("Unpin Tool Details" if self.pinned else "Pin Tool Details")

    @theme_batch()
    def show_controller(self, controller_id, *, force=False):
        if self.pinned and not force:
            return
        if self.controller_id == controller_id and controller_id in self.pages:
            self.pages[controller_id][0].show()
            return
        self.controller_id = controller_id
        for page, _controls in self.pages.values():
            page.hide()
        if controller_id not in self.pages:
            page = QWidget(self.stack)
            layout = QVBoxLayout(page)
            layout.setContentsMargins(0, 0, 0, 0)
            controls, groups = {}, {}
            entries = [(key, setting) for key, (controller, setting) in self.registry.settings()
                       if controller.id == controller_id]
            for key, setting in sorted(entries, key=lambda pair: pair[1].pane_order):
                if setting.group not in groups:
                    box = QGroupBox(setting.group, page)
                    groups[setting.group] = QFormLayout(box)
                    groups[setting.group].setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
                    groups[setting.group].setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
                    layout.addWidget(box)
                control = build_control(self.scope, key, setting, page)
                if control is None:   # shown by its page editor
                    continue
                if isinstance(control, SegmentedControl):
                    control.set_wrapping()
                elif isinstance(control, ValueSlider):
                    control.set_wrapping(True)
                groups[setting.group].addRow(setting.label, control)
                controls[key] = control
            for cid in TOOL_COMMANDS.get(controller_id, ()):
                _controller, command = self.registry.command(cid)
                button = QPushButton(command.label, page)
                button.setObjectName(cid)
                self.scope.bind_command(button, cid, run=False)
                self.scope._links.connect(button.clicked, self._dispatch_command)
                # Commands stack at the same width as their setting group.
                if controller_id == "height":
                    groups["Height Map"].addRow(button)
                else:
                    layout.addWidget(button)
            layout.addStretch(1)
            self.stack_layout.addWidget(page)
            self.pages[controller_id] = page, controls
            apply_theme(page)
        page, self.controls = self.pages[controller_id]
        page.show()

    def _dispatch_command(self, _checked=False):
        self.window.command_dispatcher.dispatch(self.sender().objectName(), parent=self)

    def focus_details(self, controller_id, key=""):
        self.pin(False)
        self.show_controller(controller_id, force=True)
        self.tabs.setCurrentWidget(self.details)
        widget = self.controls.get(key) or next(iter(self.controls.values()), self.pin_button)
        self.scroll.ensureWidgetVisible(widget)
        focus = widget.draft_focus_widget() if hasattr(widget, "draft_focus_widget") else widget
        focus.setFocus(Qt.FocusReason.ShortcutFocusReason)

    def current_tab(self):
        return self.tabs.tabText(self.tabs.currentIndex())

    def reveal_editor(self, widget):
        for controller_id, (page, _controls) in self.pages.items():
            if widget is page or page.isAncestorOf(widget):
                self.show_controller(controller_id, force=True)
                self.tabs.setCurrentWidget(self.details)
                page.layout().activate()
                self.stack_layout.activate()
                self.scroll.ensureWidgetVisible(widget)
                return True
        if self.selection.isAncestorOf(widget):
            self.tabs.setCurrentWidget(self.selection)
            return True
        if self.layers.isAncestorOf(widget):
            self.tabs.setCurrentWidget(self.layers)
            self.layers.ensureWidgetVisible(widget)
            return True
        return False

    def has_details_focus(self):
        from PySide6.QtWidgets import QApplication
        focus = QApplication.focusWidget()
        return focus is self.details or (focus is not None and self.details.isAncestorOf(focus))
