"""The object layers list (X5), shared by both shells' Layers panes: one row
per user layer, then the automatic layers, with Hide, Lock and Focus checks.
The binder supplies saved layer rows and the controller supplies view focus."""

from functools import lru_cache

from PySide6.QtCore import QPoint, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QColorDialog, QGridLayout, QHeaderView, QMenu, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from ..controllers.object_layers import ObjectLayersController
from ..object_layers import LayerFocus
from .theme import apply_theme
from .theme.tokens import LAYER_SWATCH_PX

HEADERS = ("Name", "Objects", "Hide", "Lock", "Focus")
HIDE_COLUMN = HEADERS.index("Hide")
LOCK_COLUMN = HEADERS.index("Lock")
FOCUS_COLUMN = HEADERS.index("Focus")
BUTTON_COLUMNS = 3
BUTTONS = (("object_layers.new", "New"), ("object_layers.rename", "Rename"),
           ("object_layers.delete", "Delete"), ("object_layers.assign", "Assign selection"),
           ("object_layers.unassign", "Remove selection"), ("object_layers.toggle_hidden", "Hide or show"),
           ("object_layers.toggle_locked", "Lock or unlock"), ("object_layers.clear_focus", "Clear focus"),
           ("object_layers.frame_focus", "Frame focus"), ("object_layers.select_focused", "Select focused"))


@lru_cache(maxsize=None)
def layer_swatch(colour: str) -> QPixmap:
    """The square beside an object's Layer text in the Outliner and Objects dock.
    A pixmap is drawn at its own size, where a bare QColor fills the view's icon
    size and makes dense rows taller; one cached pixmap per colour keeps a stable
    cacheKey, which cells compare to skip rewriting an unchanged swatch."""
    swatch = QPixmap(LAYER_SWATCH_PX, LAYER_SWATCH_PX)
    swatch.fill(QColor(colour))
    return swatch


def shows_swatch(decoration: object, swatch: QPixmap) -> bool:
    return isinstance(decoration, QPixmap) and decoration.cacheKey() == swatch.cacheKey()


class ObjectLayersList(QWidget):
    edited = Signal()
    committed = Signal()
    cancelled = Signal()

    def __init__(self, controller: ObjectLayersController, parent: QWidget | None = None) -> None:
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
        for column in range(1, len(HEADERS)):
            self.table.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self.table)
        grid = QGridLayout()
        self.buttons = {}
        for n, (command_id, text) in enumerate(BUTTONS):
            button = QPushButton(text, self)
            button.setObjectName(command_id)
            grid.addWidget(button, n // BUTTON_COLUMNS, n % BUTTON_COLUMNS)
            self.buttons[command_id] = button
        layout.addLayout(grid)
        self._value = None
        self._filling = False
        self._register_handlers()

    def _register_handlers(self) -> None:
        self.table.currentCellChanged.connect(self._on_table_current_cell_changed)
        self.table.itemChanged.connect(self._on_table_item_changed)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._on_table_context_menu_requested)
        self.controller.focus_changed.connect(self._on_controller_focus_changed)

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

    def _on_table_current_cell_changed(self, row: int, _column: int, _old_row: int, _old_column: int) -> None:
        if not self._filling:
            self.controller.select(row if row >= 0 else None)

    def _on_table_item_changed(self, item: QTableWidgetItem) -> None:
        column = item.column()
        if self._filling or column not in (HIDE_COLUMN, LOCK_COLUMN, FOCUS_COLUMN):
            return
        rows = self.controller.rows()
        row = item.row()
        if not 0 <= row < len(rows):
            return
        wanted = item.checkState() == Qt.CheckState.Checked
        if column == FOCUS_COLUMN:
            self.controller.set_focused(rows[row], wanted)
            return
        current = rows[row].hidden if column == HIDE_COLUMN else rows[row].locked
        if wanted == current:
            return
        self.controller.select(row)
        command = "object_layers.toggle_hidden" if column == HIDE_COLUMN else "object_layers.toggle_locked"
        if not self.controller.hub.registry.run(command):
            self.set_binding_value(self.controller.rows(), force=True)

    def _on_controller_focus_changed(self, _focus: LayerFocus) -> None:
        with QSignalBlocker(self.table):
            for index, row in enumerate(self._value or ()):
                check = self.table.item(index, FOCUS_COLUMN)
                check.setCheckState(Qt.CheckState.Checked if self.controller.is_focused(row)
                                    else Qt.CheckState.Unchecked)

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
                for flag in (row.hidden, row.locked, self.controller.is_focused(row)):
                    check = QTableWidgetItem()
                    check.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable
                                   | (Qt.ItemFlag.ItemIsEnabled if row.enabled else Qt.ItemFlag.NoItemFlags))
                    check.setCheckState(Qt.CheckState.Checked if flag else Qt.CheckState.Unchecked)
                    cells.append(check)
                for column, cell in enumerate(cells):
                    if column < HIDE_COLUMN and not row.enabled:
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
