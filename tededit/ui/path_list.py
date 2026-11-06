"""The stored paths list (X4), shared by both shells' Path pages: one row per
path with New, Add and Delete buttons bound to the path commands. A row is
renamed by editing it (double-click or F2). A binder control for
``paths.paths`` (read-only: the paths change through the Path tool and the
commands)."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QListWidget, QListWidgetItem, QPushButton,
                               QStyledItemDelegate, QVBoxLayout, QWidget)

from .theme import apply_theme


class _NameDelegate(QStyledItemDelegate):
    """Edits a row's path name, not its whole text."""

    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner

    def setEditorData(self, editor, index):
        paths = self.owner.controller.stored_paths()
        row = index.row()
        editor.setText(paths[row].name if 0 <= row < len(paths) else "")


class PathList(QWidget):
    edited = Signal()
    committed = Signal()
    cancelled = Signal()

    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.setObjectName("pathList")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.rows = QListWidget(self)
        self.rows.setObjectName("pathRows")
        self.rows.setUniformItemSizes(True)
        self.rows.setMaximumHeight(110)
        self.rows.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked
                                  | QAbstractItemView.EditTrigger.EditKeyPressed)
        self.rows.setItemDelegate(_NameDelegate(self))
        self.rows.currentRowChanged.connect(self._row_changed)
        self.rows.itemChanged.connect(self._item_changed)
        layout.addWidget(self.rows)
        row = QHBoxLayout()
        self.buttons = {}
        for command_id, text in (("paths.new", "New"), ("paths.store", "Add"), ("paths.delete", "Delete")):
            button = QPushButton(text, self)
            button.setObjectName(command_id)
            row.addWidget(button)
            self.buttons[command_id] = button
        layout.addLayout(row)
        self._value = None
        self._texts = None
        self._filling = False

    def bind_commands(self, scope):
        for command_id, button in self.buttons.items():
            scope.bind_command(button, command_id)

    def _row_changed(self, row):
        if not self._filling:
            self.controller.select(row if row >= 0 else None)

    def _item_changed(self, item):
        if self._filling:
            return
        row = self.rows.row(item)
        paths = self.controller.stored_paths()
        if not 0 <= row < len(paths):
            return
        text = item.text()
        texts = self._texts or ()
        if row < len(texts):
            # A whole-row edit: the name is the text before the row's own suffix.
            suffix = texts[row][len(paths[row].name):]
            if suffix and text.endswith(suffix):
                text = text[:-len(suffix)]
        if not self.controller.rename(row, text):
            self._fill(force=True)

    def _fill(self, force=False):
        texts = self.controller.path_texts()
        self._filling = True
        try:
            if self.rows.count() != len(texts):
                self.rows.clear()
                for text in texts:
                    item = QListWidgetItem(text, self.rows)
                    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)
            elif force or texts != self._texts:
                # In place: a rename arrives inside the edited item's own signal.
                for row, text in enumerate(texts):
                    item = self.rows.item(row)
                    if item.text() != text:
                        item.setText(text)
            self._texts = texts
            selected = self.controller.selected_index()
            self.rows.setCurrentRow(-1 if selected is None else selected)
        finally:
            self._filling = False

    # The binder contract.
    def binding_value(self):
        return self._value

    def set_binding_value(self, value):
        self._value = value
        self._fill()

    def set_value_state(self, state): pass
    def capture_draft(self, key): return None
    def clear_draft(self): pass
    def draft_focus_widget(self): return self.rows


def path_list(scope, key, setting, parent):
    controller = scope._binder.registry.setting(key)[0]
    control = PathList(controller, parent)
    scope.bind(control, key)
    control.bind_commands(scope)
    apply_theme(control)
    return control
