"""The protect regions list (X1), shared by both shells' Layers panes: one
row per region with Draw, Delete and Delete all buttons bound to the
protect commands. A binder control for ``protect.regions`` (read-only: the
regions change through the Protect tool and the commands)."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QListWidget, QPushButton, QVBoxLayout, QWidget

from .theme import apply_theme


class ProtectList(QWidget):
    edited = Signal()
    committed = Signal()
    cancelled = Signal()

    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.setObjectName("protectList")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.rows = QListWidget(self)
        self.rows.setObjectName("protectRegions")
        self.rows.setMaximumHeight(110)
        self.rows.currentRowChanged.connect(self._row_changed)
        layout.addWidget(self.rows)
        row = QHBoxLayout()
        self.buttons = {}
        for command_id, text in (("protect.draw", "Draw"), ("protect.delete", "Delete"),
                                 ("protect.clear", "Delete all")):
            button = QPushButton(text, self)
            button.setObjectName(command_id)
            row.addWidget(button)
            self.buttons[command_id] = button
        layout.addLayout(row)
        self._value = None

    def bind_commands(self, scope):
        for command_id, button in self.buttons.items():
            scope.bind_command(button, command_id)

    def _row_changed(self, row):
        self.controller.select(row if row >= 0 else None)

    # The binder contract.
    def binding_value(self):
        return self._value

    def set_binding_value(self, value):
        if value is self._value and self.rows.count() == len(value or ()):
            return
        self._value = value
        blocked = self.rows.blockSignals(True)
        try:
            self.rows.clear()
            self.rows.addItems(list(self.controller.region_texts()))
            selected = self.controller.selected_index()
            self.rows.setCurrentRow(-1 if selected is None else selected)
        finally:
            self.rows.blockSignals(blocked)

    def set_value_state(self, state): pass
    def capture_draft(self, key): return None
    def clear_draft(self): pass
    def draft_focus_widget(self): return self.rows


def protect_regions(scope, key, setting, parent):
    controller = scope._binder.registry.setting(key)[0]
    control = ProtectList(controller, parent)
    scope.bind(control, key)
    control.bind_commands(scope)
    apply_theme(control)
    return control
