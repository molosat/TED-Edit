"""The slot usage table (Phase 8 X2), shared by Legacy's Layer materials page
and Modern's Texture Material Settings group: Slot, Texture, Cells and Share
per named or used slot, read from ``TextureController.usage_rows``.

Read-only. It rebuilds only after a change that can move the counts (layers,
settings, or a full change) once any stroke has closed, and only while it is
shown; a hidden table marks itself stale and rebuilds when shown."""

from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QHeaderView, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from .bindings import Links
from .theme import apply_theme

COMMANDS = (("texture.replace_slot", "Replace"), ("texture.swap_slots", "Swap"),
            ("texture.clear_unused", "Clear unused..."))


class SlotUsage(QWidget):
    def __init__(self, controller, parent=None, *, buttons=True):
        super().__init__(parent)
        self.controller = controller
        self.setObjectName("slotUsage")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.table = QTableWidget(0, 4, self)
        self.table.setObjectName("slotUsageTable")
        self.table.setHorizontalHeaderLabels(("Slot", "Texture", "Cells", "Share"))
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.setTabKeyNavigation(False)     # Tab leaves the read-only table
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.setMinimumHeight(120)
        layout.addWidget(self.table)
        self.buttons = {}
        if buttons:
            row = QHBoxLayout()
            for command_id, text in COMMANDS:
                button = QPushButton(text, self)
                button.setObjectName(command_id)
                row.addWidget(button)
                self.buttons[command_id] = button
            layout.addLayout(row)
        self._counts = {}
        self._stale = True
        self._links = Links()
        session = controller.session
        self._links.connect(session.document_edited, self._edited)
        self._links.connect(session.document_replaced, self._replaced)
        self.refresh()

    def bind_commands(self, scope):
        for command_id, button in self.buttons.items():
            scope.bind_command(button, command_id)

    def release(self):
        self._links.release()

    def count_for(self, slot):
        return self._counts.get(slot)

    def _edited(self, kind, document):
        if kind != "map":
            return
        change = getattr(document, "change", None)
        if change is not None:
            if change.stroke_active:
                return          # the stroke's closing change carries the merged planes
            if not (change.full or change.settings_changed or "layers" in change.planes):
                return
        self._changed()

    def _replaced(self, kind, _document):
        if kind == "map":
            self._changed()

    def _changed(self):
        if self.isVisible():
            self.refresh()
        else:
            self._stale = True

    def showEvent(self, event):
        if self._stale:
            self.refresh()
        super().showEvent(event)

    def refresh(self):
        self._stale = False
        rows = self.controller.usage_rows()
        total = sum(count for _slot, _name, count in rows) or 1
        self._counts = {slot: count for slot, _name, count in rows}
        table = self.table
        table.setUpdatesEnabled(False)
        try:
            table.setRowCount(len(rows))
            for index, (slot, name, count) in enumerate(rows):
                for column, text in enumerate((str(slot), name or "(unnamed)", f"{count:,}",
                                               f"{100.0 * count / total:.1f}%")):
                    item = table.item(index, column)
                    if item is None:
                        table.setItem(index, column, QTableWidgetItem(text))
                    elif item.text() != text:
                        item.setText(text)
        finally:
            table.setUpdatesEnabled(True)


def register(scope, key, control):
    """Register ``control`` for ``key`` in ``scope``; its session links are
    released with the scope or when the widget dies."""
    scope.register_editor(key, control)

    def release(*_, destroyed=False):
        if release in scope._releases:
            scope._releases.discard(release)
            control.release()
    scope._releases.add(release)
    control.destroyed.connect(lambda *_: release(destroyed=True))
    return control


def slot_usage(scope, key, setting, parent):
    """BESPOKE builder (Modern): the page lists the texture commands itself."""
    controller = scope._binder.registry.setting(key)[0]
    control = register(scope, key, SlotUsage(controller, parent, buttons=False))
    apply_theme(control)
    return control
