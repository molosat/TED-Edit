"""The weighted type palette (Phase 7 Decision 9): one row per type with its
weight (1-100). Both shells show it; the Add, Remove and Clear commands sit
beside it (Legacy's Place type dock, Modern's Objects Tool Details)."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QAbstractItemView, QSpinBox, QTableWidget, QTableWidgetItem

from ..palette import WEIGHT_MAX, WEIGHT_MIN
from .bindings import Links


class PaletteEditor(QTableWidget):
    def __init__(self, controller, parent=None):
        super().__init__(0, 2, parent)
        self.controller = controller
        self._entries = None
        self._links = Links()
        self.setObjectName("objects.palette")
        self.setAccessibleName("Palette")
        self.setHorizontalHeaderLabels(["Type", "Weight"])
        self.verticalHeader().hide()
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.horizontalHeader().setStretchLastSection(False)
        self.horizontalHeader().setSectionResizeMode(0, self.horizontalHeader().ResizeMode.Stretch)
        self.setMinimumHeight(90)
        self.setToolTip("Weighted types (1-100) for the spline's Palette types; "
                        "add the current type with Add current type to palette")
        self._links.connect(controller.changed, self._changed)
        self.sync()

    def release(self):
        self._links.release()

    def _changed(self, name):
        if name == "palette":
            self.sync()

    def sync(self):
        entries = self.controller.get("palette").entries
        if entries == self._entries:
            return
        if self._entries is not None and len(entries) == len(self._entries) and all(
                a[0] == b[0] for a, b in zip(entries, self._entries)):
            # A weight edit: keep the spin boxes (and their focus).
            for row, (_name, weight) in enumerate(entries):
                spin = self.cellWidget(row, 1)
                if spin.value() != weight:
                    blocked = spin.blockSignals(True)
                    spin.setValue(weight)
                    spin.blockSignals(blocked)
            self._entries = entries
            return
        self._entries = entries
        self.setRowCount(len(entries))
        for row, (name, weight) in enumerate(entries):
            self.setItem(row, 0, QTableWidgetItem(name))
            spin = QSpinBox(self)
            spin.setRange(WEIGHT_MIN, WEIGHT_MAX)
            spin.setValue(weight)
            spin.setAccessibleName(f"{name} weight")
            spin.setAlignment(Qt.AlignmentFlag.AlignRight)
            spin.setProperty("paletteName", name)
            spin.valueChanged.connect(self._weight_changed)
            self.setCellWidget(row, 1, spin)

    def _weight_changed(self, value):
        name = self.sender().property("paletteName")
        if name:
            self.controller.set_palette_weight(name, value)


def palette_editor(scope, key, setting, parent):
    """The BESPOKE builder (Modern's Tool Details)."""
    editor = PaletteEditor(scope._binder.registry.setting(key)[0], parent)
    scope.register_editor(key, editor)

    def release(*_, destroyed=False):
        if release in scope._releases:
            scope._releases.discard(release)
            editor.release()
    scope._releases.add(release)
    editor.destroyed.connect(lambda *_: release(destroyed=True))
    return editor
