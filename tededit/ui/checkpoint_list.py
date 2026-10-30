"""The checkpoints list (Phase 8 X8), as the protect regions list is: one
row per checkpoint with Jump, Differences and Delete buttons bound to the
checkpoint commands. A binder control for ``checkpoints.rows`` (read-only:
checkpoints change through their commands). Modern's History tab builds it
at the first checkpoint; Legacy shows it in ``CheckpointDialog``."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QDialog, QHBoxLayout, QListWidget, QPushButton, QVBoxLayout, QWidget

from .theme import apply_theme

KEYS = ("checkpoints.rows", "checkpoints.jump", "checkpoints.diff", "checkpoints.delete")


def row_text(name, position):
    return f"{name}  (entry {position})" if position else f"{name}  (initial state)"


class CheckpointList(QWidget):
    edited = Signal()
    committed = Signal()
    cancelled = Signal()

    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.setObjectName("checkpointList")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.rows = QListWidget(self)
        self.rows.setObjectName("checkpointRows")
        self.rows.setMaximumHeight(110)
        self.rows.currentRowChanged.connect(self._row_changed)
        layout.addWidget(self.rows)
        row = QHBoxLayout()
        self.buttons = {}
        for command_id, text in (("checkpoints.jump", "Jump"), ("checkpoints.diff", "Show differences"),
                                 ("checkpoints.delete", "Delete")):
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
        value = tuple(value or ())
        target = self.controller.diff_target
        self.buttons["checkpoints.diff"].setText(
            "Hide differences" if target is not None and self.controller.selected_index() is not None
            and self.controller.items[self.controller.selected_index()] is target else "Show differences")
        if value == self._value and self.rows.count() == len(value):
            selected = self.controller.selected_index()
            if self.rows.currentRow() != (-1 if selected is None else selected):
                blocked = self.rows.blockSignals(True)
                self.rows.setCurrentRow(-1 if selected is None else selected)
                self.rows.blockSignals(blocked)
            return
        self._value = value
        blocked = self.rows.blockSignals(True)
        try:
            self.rows.clear()
            self.rows.addItems([row_text(name, position) for name, position in value])
            selected = self.controller.selected_index()
            self.rows.setCurrentRow(-1 if selected is None else selected)
        finally:
            self.rows.blockSignals(blocked)

    def set_value_state(self, state): pass
    def capture_draft(self, key): return None
    def clear_draft(self): pass
    def draft_focus_widget(self): return self.rows


def checkpoint_list(scope, key, setting, parent):
    controller = scope._binder.registry.setting(key)[0]
    control = CheckpointList(controller, parent)
    scope.bind(control, key)
    control.bind_commands(scope)
    apply_theme(control)
    return control


class CheckpointDialog(QDialog):
    """Legacy's Edit > Checkpoints...: the list, non-modal, built at first use
    under the Legacy shell's binder."""

    def __init__(self, window, binder):
        super().__init__(window)
        self.setWindowTitle("Checkpoints")
        self.setModal(False)
        self.binder = binder
        self.scope = binder.scope(self)
        layout = QVBoxLayout(self)
        self.list = CheckpointList(window.controllers.checkpoints, self)
        self.scope.bind(self.list, "checkpoints.rows")
        self.list.bind_commands(self.scope)
        layout.addWidget(self.list)
        apply_theme(self)
