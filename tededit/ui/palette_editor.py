"""Shared palette table and weight controls for the placement panels.

ObjectsController owns the palette contents and their storage.
"""
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QPushButton, QSlider, QSpinBox, QTableWidget, QTableWidgetItem, QWidget,
)

from ..palette import WEIGHT_MAX, WEIGHT_MIN
from ..controllers.schema import Setting
from .bindings import Links, _BindingScope

if TYPE_CHECKING:
    from ..controllers.objects import ObjectsController

WEIGHT_CONTROL_COLUMN = 1
WEIGHT_TEXT_COLUMN = 2
PALETTE_MIN_HEIGHT_PX = 90
WEIGHT_SLIDER_WIDTH_PX = 68


class PaletteEditor(QTableWidget):
    def __init__(
        self, controller: "ObjectsController", parent: QWidget | None = None, *, sliders: bool = False,
    ) -> None:
        columns: list[str] = ["Type", "Weight", ""] if sliders else ["Type", "Weight"]
        super().__init__(0, len(columns), parent)
        self.controller = controller
        self._sliders = sliders
        self._entries: tuple[tuple[str, int], ...] | None = None
        self._links = Links()
        self.remove_button: QPushButton | None = QPushButton("Remove selected row", self) if sliders else None
        self.setObjectName("objects.palette")
        self.setAccessibleName("Palette")
        self.setHorizontalHeaderLabels(columns)
        self.verticalHeader().hide()
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection if sliders
                              else QAbstractItemView.SelectionMode.NoSelection)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.horizontalHeader().setStretchLastSection(False)
        self.horizontalHeader().setSectionResizeMode(0, self.horizontalHeader().ResizeMode.Stretch)
        if sliders:
            self.setColumnWidth(WEIGHT_CONTROL_COLUMN, WEIGHT_SLIDER_WIDTH_PX)
            self.horizontalHeader().setSectionResizeMode(WEIGHT_TEXT_COLUMN, self.horizontalHeader().ResizeMode.ResizeToContents)
        self.setMinimumHeight(PALETTE_MIN_HEIGHT_PX)
        self.setToolTip("Higher weights make a type appear more often")
        if self.remove_button is not None:
            remove_tip: str = "Remove the selected type from the palette"
            self.remove_button.setToolTip(remove_tip)
            self.remove_button.setStatusTip(remove_tip)
        self._register_handlers()
        self.sync()

    def _register_handlers(self, weight_control: QSlider | QSpinBox | None = None) -> None:
        if weight_control is not None:
            weight_control.valueChanged.connect(self._on_weight_control_value_changed)
            return
        self._links.connect(self.controller.changed, self._on_controller_setting_changed)
        if self.remove_button is not None:
            self._links.connect(self.itemSelectionChanged, self._on_table_selection_changed)
            self._links.connect(self.remove_button.clicked, self._on_remove_button_clicked)

    def _on_table_selection_changed(self) -> None:
        if self.remove_button is not None:
            self.remove_button.setEnabled(bool(self.selectedItems()))

    def _on_remove_button_clicked(self) -> None:
        type_item: QTableWidgetItem | None = self.item(self.currentRow(), 0)
        if type_item is not None:
            self.controller.palette_remove(type_item.text())

    def release(self):
        self._links.release()

    def _on_controller_setting_changed(self, name: str) -> None:
        if name == "palette":
            self.sync()

    def sync(self) -> None:
        entries: tuple[tuple[str, int], ...] = self.controller.get("palette").entries
        if entries == self._entries:
            return
        if self._entries is not None and tuple(name for name, _weight in entries) == tuple(
            name for name, _weight in self._entries
        ):
            # Updating a weight must preserve mouse capture on the slider.
            for row, (_name, weight) in enumerate(entries):
                control: QSlider | QSpinBox = self.cellWidget(row, WEIGHT_CONTROL_COLUMN)
                if control.value() != weight:
                    blocked: bool = control.blockSignals(True)
                    control.setValue(weight)
                    control.blockSignals(blocked)
                if self._sliders:
                    self.item(row, WEIGHT_TEXT_COLUMN).setText(str(weight))
            self._entries = entries
            return
        self._entries = entries
        self.setRowCount(len(entries))
        for row, (name, weight) in enumerate(entries):
            type_item: QTableWidgetItem = QTableWidgetItem(name)
            type_item.setToolTip(name)
            self.setItem(row, 0, type_item)
            self.setCellWidget(row, WEIGHT_CONTROL_COLUMN, self._build_weight_control(name, weight))
            if self._sliders:
                self.setItem(row, WEIGHT_TEXT_COLUMN, QTableWidgetItem(str(weight)))
        self._on_table_selection_changed()

    def _build_weight_control(self, name: str, weight: int) -> QSlider | QSpinBox:
        control: QSlider | QSpinBox
        if self._sliders:
            control = QSlider(Qt.Orientation.Horizontal, self)
        else:
            control = QSpinBox(self)
            control.setAlignment(Qt.AlignmentFlag.AlignRight)
        control.setRange(WEIGHT_MIN, WEIGHT_MAX)
        control.setValue(weight)
        control.setAccessibleName(f"{name} weight")
        if self._sliders:
            weight_tip: str = f"Change how often {name} appears relative to other palette types"
            control.setToolTip(weight_tip)
            control.setStatusTip(weight_tip)
        control.setProperty("paletteName", name)
        self._register_handlers(weight_control=control)
        return control

    def _on_weight_control_value_changed(self, value: int) -> None:
        name: str = self.sender().property("paletteName")
        if name:
            self.controller.set_palette_weight(name, value)


def palette_editor(scope: _BindingScope, key: str, _setting: Setting, parent: QWidget) -> PaletteEditor:
    """The BESPOKE builder (Modern's Tool Details)."""
    editor = PaletteEditor(scope._binder.registry.setting(key)[0], parent, sliders=True)
    scope.register_editor(key, editor)

    def release(*_, destroyed=False):
        if release in scope._releases:
            scope._releases.discard(release)
            editor.release()
    scope._releases.add(release)
    editor.destroyed.connect(lambda *_: release(destroyed=True))
    return editor
