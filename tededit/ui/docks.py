"""Layer controls, legends, and the read-only object roster."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QDockWidget, QHBoxLayout, QLabel,
    QScrollArea, QSlider, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ..model import MapModel
from ..raster import PASSABILITY_COLOURS, PASSABILITY_NAMES, UNKNOWN_COLOUR, slot_palette

LAYER_LABELS = {
    "height": "Height", "light": "Baked light", "texture": "Texture layer",
    "passability": "Passability", "objects": "Objects",
}


class LayersDock(QDockWidget):
    changed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__("Layers", parent)
        self.setObjectName("layersDock")
        body = QWidget()
        layout = QVBoxLayout(body)
        self.checkboxes: dict[str, QCheckBox] = {}
        self.sliders: dict[str, QSlider] = {}
        defaults = {"height": 100, "light": 25, "texture": 35, "passability": 35, "objects": 100}
        for key, label in LAYER_LABELS.items():
            row = QHBoxLayout()
            check = QCheckBox(label)
            check.setChecked(True)
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, 100)
            slider.setValue(defaults[key])
            slider.setAccessibleName(f"{label} opacity")
            slider.valueChanged.connect(lambda value, s=slider: s.setToolTip(f"Opacity: {value}%"))
            slider.setToolTip(f"Opacity: {defaults[key]}%")
            check.toggled.connect(lambda _value: self.changed.emit())
            slider.valueChanged.connect(lambda _value: self.changed.emit())
            self.checkboxes[key], self.sliders[key] = check, slider
            row.addWidget(check)
            row.addWidget(slider)
            layout.addLayout(row)
        self.elevation = QCheckBox("Elevation colours")
        self.elevation.toggled.connect(lambda _value: self.changed.emit())
        layout.addWidget(self.elevation)
        self.notice = QLabel()
        self.notice.setWordWrap(True)
        layout.addWidget(self.notice)
        self.legend_body = QWidget()
        self.legend = QVBoxLayout(self.legend_body)
        layout.addWidget(self.legend_body)
        layout.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        self.setWidget(scroll)
        for key in LAYER_LABELS:
            self.checkboxes[key].setEnabled(False)
            self.sliders[key].setEnabled(False)

    def configure(self, model: MapModel) -> None:
        values = {"height": model.heights, "light": model.light, "texture": model.layers,
                  "passability": model.passability, "objects": model.objects}
        for key in LAYER_LABELS:
            error = model.errors.get(key, "")
            enabled = values[key] is not None and not error
            check, slider = self.checkboxes[key], self.sliders[key]
            check.setEnabled(enabled)
            slider.setEnabled(enabled)
            check.setToolTip(error or ("Unavailable" if not enabled else ""))
            slider.setToolTip(error or f"Opacity: {slider.value()}%")
        self.elevation.setEnabled(self.checkboxes["height"].isEnabled())
        self.elevation.setToolTip(model.errors.get("height", ""))
        self.notice.setText("No readable heightfield; showing objects on a neutral canvas."
                            if model.heights is None else "")
        while self.legend.count():
            item = self.legend.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.legend.addWidget(QLabel("Texture slots"))
        for index, colour in enumerate(slot_palette()):
            name = model.layer_names[index] if index < len(model.layer_names) else ""
            self._legend_row(f"{index}: {name or '(unnamed)'}", colour)
        self.legend.addWidget(QLabel("Passability"))
        for code, name in PASSABILITY_NAMES.items():
            self._legend_row(f"0x{code:X}: {name}", PASSABILITY_COLOURS[code])
        self._legend_row("Unknown", UNKNOWN_COLOUR)

    def _legend_row(self, text: str, colour) -> None:
        label = QLabel(text)
        r, g, b = (int(c) for c in colour[:3])
        label.setStyleSheet(f"border-left: 12px solid rgb({r},{g},{b}); padding-left: 5px;")
        label.setToolTip(text)
        self.legend.addWidget(label)

    def state(self, key: str) -> tuple[bool, float]:
        check = self.checkboxes[key]
        return check.isEnabled() and check.isChecked(), self.sliders[key].value() / 100


class ObjectsDock(QDockWidget):
    selected = Signal(int)

    def __init__(self, parent=None) -> None:
        super().__init__("Objects", parent)
        self.setObjectName("objectsDock")
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["objectid", "type CRC", "x", "y", "z", "team"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.setWidget(self.table)

    def configure(self, model: MapModel) -> None:
        self.table.blockSignals(True)
        self.table.clearContents()
        self.table.setRowCount(len(model.objects))
        for row, obj in enumerate(model.objects):
            values = [str(obj.objectid), f"0x{obj.type_crc:08X}",
                      *(f"{p:.3f}" for p in obj.position), "Yes" if obj.has_team_entry else "No"]
            for column, value in enumerate(values):
                self.table.setItem(row, column, QTableWidgetItem(value))
        self.table.blockSignals(False)
        self.table.setEnabled("objects" not in model.errors)
        self.table.setToolTip(model.errors.get("objects", ""))
        self.table.resizeColumnsToContents()

    def _selection_changed(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if rows:
            self.selected.emit(rows[0].row())

    def select_row(self, row: int) -> None:
        self.table.blockSignals(True)
        self.table.selectRow(row)
        self.table.blockSignals(False)
