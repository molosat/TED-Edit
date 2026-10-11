"""Layer controls, legends, and the read-only object roster."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QDockWidget, QHBoxLayout, QLabel,
    QScrollArea, QSlider, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
    QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox, QFormLayout, QButtonGroup, QToolButton,
)

from ..model import MapModel
from ..kernel import layer_index_max
from ..brushes import Brush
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
            check.setChecked(key in ("height", "texture", "objects"))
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
        used = set(map(int, model.layers.ravel())) if model.layers is not None else set()
        maximum, palette = layer_index_max(), slot_palette()
        self.legend.addWidget(QLabel(f"Texture slots ({len(used)} used)"))
        for index in sorted(used | {i for i, name in enumerate(model.layer_names)
                                    if name and i <= maximum}):
            name = model.layer_names[index] if index < len(model.layer_names) else ""
            colour = palette[index] if 0 <= index <= maximum else UNKNOWN_COLOUR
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
        self.table.setHorizontalHeaderLabels(["objectid", "Type", "x", "y", "z", "team"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.names = {}
        self.model = None
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Filter object names…")
        self.filter.textChanged.connect(self._filter_rows)
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.addWidget(self.filter)
        layout.addWidget(self.table)
        self.setWidget(body)

    def configure(self, model: MapModel) -> None:
        self.model = model
        self.table.blockSignals(True)
        self.table.clearContents()
        self.table.setRowCount(len(model.objects))
        for row, obj in enumerate(model.objects):
            values = [str(obj.objectid), self.names.get(obj.type_crc, f"0x{obj.type_crc:08X}"),
                      *(f"{p:.3f}" for p in obj.position), "Yes" if obj.has_team_entry else "No"]
            for column, value in enumerate(values):
                self.table.setItem(row, column, QTableWidgetItem(value))
            self.table.item(row, 1).setToolTip(f"0x{obj.type_crc:08X}")
        self.table.blockSignals(False)
        self.table.setEnabled("objects" not in model.errors)
        self.table.setToolTip(model.errors.get("objects", ""))
        self.table.resizeColumnsToContents()
        self._filter_rows()

    def set_type_names(self, names: dict[int, str]) -> None:
        self.names = dict(names)
        if self.model is not None:
            selected = self.table.currentRow()
            self.configure(self.model)
            if selected >= 0:
                self.select_row(selected)

    def _filter_rows(self) -> None:
        query = self.filter.text().casefold().strip()
        for row in range(self.table.rowCount()):
            self.table.setRowHidden(row, query not in self.table.item(row, 1).text().casefold())

    def _selection_changed(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if rows:
            self.selected.emit(rows[0].row())

    def select_row(self, row: int) -> None:
        self.table.blockSignals(True)
        self.table.selectRow(row)
        self.table.blockSignals(False)


class ToolsDock(QDockWidget):
    changed = Signal()
    TOOLS = ("Navigate", "Raise", "Lower", "Smooth", "Flatten", "Set height", "Noise",
             "Paint texture", "Paint passability")

    def __init__(self, parent=None):
        super().__init__("Tools", parent)
        self.setObjectName("toolsDock")
        body = QWidget()
        layout = QVBoxLayout(body)
        self.group = QButtonGroup(self)
        self.buttons = {}
        for tool in self.TOOLS:
            button = QToolButton()
            button.setText(tool)
            button.setCheckable(True)
            self.group.addButton(button)
            self.buttons[tool] = button
            layout.addWidget(button)
        self.buttons["Navigate"].setChecked(True)
        self.group.buttonClicked.connect(self._changed)
        form = QFormLayout()
        self.shape = QComboBox()
        self.shape.addItems(["circle", "square"])
        self.radius = QDoubleSpinBox()
        self.radius.setRange(1, 100000)
        self.radius.setValue(100)
        self.radius.setSuffix(" world units")
        self.strength = QDoubleSpinBox()
        self.strength.setRange(0, 1000000)
        self.strength.setDecimals(3)
        self.strength.setValue(1)
        self.falloff = QComboBox()
        self.falloff.addItems(["smooth", "linear", "constant", "spherical"])
        self.target = QDoubleSpinBox()
        self.target.setRange(-100000, 100000)
        self.target.setDecimals(3)
        self.seed = QSpinBox()
        self.seed.setRange(-2147483647, 2147483647)
        self.texture = QComboBox()
        self.passability = QComboBox()
        for label, control in (("Shape", self.shape), ("Radius", self.radius),
                               ("Strength", self.strength), ("Falloff", self.falloff),
                               ("Target height", self.target), ("Noise seed", self.seed),
                               ("Texture slot", self.texture), ("Passability code", self.passability)):
            form.addRow(label, control)
            if isinstance(control, QComboBox):
                control.currentIndexChanged.connect(self._changed)
            else:
                control.valueChanged.connect(self._changed)
        layout.addLayout(form)
        self.recompute_lighting = QCheckBox("Recompute lighting on save")
        self.recompute_lighting.setToolTip("Height edits make baked lighting stale.")
        layout.addWidget(self.recompute_lighting)
        layout.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        self.setWidget(scroll)
        self.configure(None, {})

    @property
    def tool(self):
        return self.group.checkedButton().text()

    def set_tool(self, tool):
        self.buttons[tool].setChecked(True)
        self._changed()

    def brush(self):
        return Brush(self.shape.currentText(), self.radius.value(), self.strength.value(),
                     self.falloff.currentText())

    def configure(self, document, codes):
        editable = document is not None and document.editable
        for tool, button in self.buttons.items():
            available = editable
            if tool == "Paint texture":
                available = available and document.layers is not None and "texture" not in document.errors
            elif tool == "Paint passability":
                available = available and document.passability is not None
            button.setEnabled(tool == "Navigate" or available)
        if not self.buttons[self.tool].isEnabled():
            self.set_tool("Navigate")
        self.texture.clear()
        if document is not None:
            maximum, palette = layer_index_max(), slot_palette()
            for slot, name in enumerate(document.layer_names):
                if not name or slot > maximum:
                    continue
                colour = palette[slot]
                swatch = QPixmap(14, 14)
                swatch.fill(QColor(*map(int, colour)))
                self.texture.addItem(QIcon(swatch), f"{slot}: {name}", slot)
            self.texture.setCurrentIndex(0 if self.texture.count() else -1)
        self.passability.clear()
        for code, name in codes.items():
            self.passability.addItem(f"{name} (0x{code:X})", code)
        self._changed()

    def _changed(self, *_):
        self.target.setEnabled(self.tool == "Set height")
        self.seed.setEnabled(self.tool == "Noise")
        self.texture.setEnabled(self.tool == "Paint texture")
        self.passability.setEnabled(self.tool == "Paint passability")
        self.changed.emit()
