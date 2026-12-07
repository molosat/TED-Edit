"""The object layers list (X5), shared by both shells' Layers panes: one row
per user layer, then the automatic layers, with Hide and Lock check boxes
that run the toggle commands, and New, Rename, Delete, Assign selection and
Remove selection buttons bound to the layer commands. A binder control for
``object_layers.rows`` (read-only: the rows change through the commands)."""

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QColorDialog, QGridLayout, QHeaderView, QMenu, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from .theme import apply_theme

HEADERS = ("Name", "Objects", "Hide", "Lock")
BUTTONS = (("object_layers.new", "New"), ("object_layers.rename", "Rename"),
           ("object_layers.delete", "Delete"), ("object_layers.assign", "Assign selection"),
           ("object_layers.unassign", "Remove selection"), ("object_layers.toggle_hidden", "Hide or show"),
           ("object_layers.toggle_locked", "Lock or unlock"))


class ObjectLayersList(QWidget):
    edited = Signal()
    committed = Signal()
    cancelled = Signal()

    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.setObjectName("objectLayersList")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.table = QTableWidget(0, len(HEADERS), self)
        self.table.setObjectName("objectLayerRows")
        self.table.setHorizontalHeaderLabels(list(HEADERS))
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in (1, 2, 3):
            self.table.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self.table.currentCellChanged.connect(self._row_changed)
        self.table.itemChanged.connect(self._item_changed)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._on_table_context_menu_requested)
        layout.addWidget(self.table)
        grid = QGridLayout()
        self.buttons = {}
        for n, (command_id, text) in enumerate(BUTTONS):
            button = QPushButton(text, self)
            button.setObjectName(command_id)
            grid.addWidget(button, n // 3, n % 3)
            self.buttons[command_id] = button
        layout.addLayout(grid)
        self._value = None
        self._filling = False

    def _on_table_context_menu_requested(self, pos: QPoint) -> None:
        index = self.table.indexAt(pos)
        if not index.isValid():
            return
        row = self.controller.rows()[index.row()]
        if row.automatic or not row.enabled:
            return
        menu = QMenu(self)
        action = menu.addAction("Set colour...")
        picked = menu.exec(self.table.viewport().mapToGlobal(pos))
        menu.deleteLater()
        if picked != action:
            return
        colour = QColorDialog.getColor(QColor(row.colour), self, "Set layer colour")
        if colour.isValid():
            self.controller.set_colour(row.name, colour.name())

    def bind_commands(self, scope):
        for command_id, button in self.buttons.items():
            scope.bind_command(button, command_id)

    def _row_changed(self, row, *_):
        if not self._filling:
            self.controller.select(row if row >= 0 else None)

    def _item_changed(self, item):
        if self._filling or item.column() not in (2, 3):
            return
        rows = self.controller.rows()
        row = item.row()
        if not 0 <= row < len(rows):
            return
        wanted = item.checkState() == Qt.CheckState.Checked
        current = rows[row].hidden if item.column() == 2 else rows[row].locked
        if wanted == current:
            return
        self.controller.select(row)
        command = "object_layers.toggle_hidden" if item.column() == 2 else "object_layers.toggle_locked"
        if not self.controller.hub.registry.run(command):
            self.set_binding_value(self.controller.rows(), force=True)

    # The binder contract.
    def binding_value(self):
        return self._value

    def set_binding_value(self, value, *, force=False):
        if value is self._value and not force:
            return
        self._value = value
        rows = value or ()
        self._filling = True
        blocked = self.table.blockSignals(True)
        try:
            self.table.setRowCount(len(rows))
            for n, row in enumerate(rows):
                name = QTableWidgetItem(row.name if not row.automatic else f"{row.name} (automatic)")
                name.setToolTip(row.reason or row.name)
                name.setData(Qt.ItemDataRole.DecorationRole, QColor(row.colour))
                count = QTableWidgetItem(str(row.count))
                cells = [name, count]
                for flag in (row.hidden, row.locked):
                    check = QTableWidgetItem()
                    check.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable
                                   | (Qt.ItemFlag.ItemIsEnabled if row.enabled else Qt.ItemFlag.NoItemFlags))
                    check.setCheckState(Qt.CheckState.Checked if flag else Qt.CheckState.Unchecked)
                    cells.append(check)
                for column, cell in enumerate(cells):
                    if column < 2 and not row.enabled:
                        cell.setFlags(cell.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                    self.table.setItem(n, column, cell)
            selected = self.controller.selected_index()
            self.table.setCurrentCell(-1 if selected is None else selected, 0)
        finally:
            self.table.blockSignals(blocked)
            self._filling = False

    def set_value_state(self, state): pass
    def capture_draft(self, key): return None
    def clear_draft(self): pass
    def draft_focus_widget(self): return self.table


def object_layers_editor(scope, key, setting, parent):
    controller = scope._binder.registry.setting(key)[0]
    control = ObjectLayersList(controller, parent)
    scope.bind(control, key)
    control.bind_commands(scope)
    apply_theme(control)
    return control
