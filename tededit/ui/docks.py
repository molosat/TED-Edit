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
from .height_map import HeightMapPanel

LAYER_LABELS = {
    "height": "Height", "light": "Baked light", "texture": "Texture layer",
    "passability": "Passability", "objects": "Objects",
    "decals": "Decals", "tracks": "Tracks", "zones": "AI Zones",
    # The editor's View Water: the D3D view's water, lava or ice (pass42).
    "water": "Water",
    # The editor's View Shadows (on) and Soft Shadows (off): the D3D view's
    # stencil shadow volumes and darken pass (pass46).
    "shadows": "Shadows", "soft_shadows": "Soft shadows",
    # The editor's View Heat (on) and Bloom (off): the D3D view's heat
    # distortion and bloom passes after the transparent phase (pass47).
    "heat": "Heat", "bloom": "Bloom",
    # The editor's View > Heat Distortions > Heat Debug (off): the heat
    # objects drawn plainly in the transparent phase (pass51).
    "heat_debug": "Heat debug",
    # The editor's View Wireframe (off): the D3D view's terrain wireframe
    # overlay (pass48).
    "wireframe": "Wireframe",
    # The editor's View Fog (on): the environment's distance fog (pass49).
    "fog": "Fog",
    # The editor's View > Show Object Ranges (off): yellow range rings (pass51).
    "ranges": "Object ranges",
    # Particle systems (pass53): the editor has no switch and always draws them.
    "particles": "Particles",
}
# Layers drawn all-or-nothing, without an opacity slider.
TOGGLE_ONLY_LAYERS = ("water", "shadows", "soft_shadows", "heat", "bloom", "heat_debug", "wireframe", "fog",
                      "ranges", "particles")
# Layers that only the Direct3D 9 view draws, with their tooltips.
D3D_LAYER_NOTES = {"water": "Water, lava and ice in the Direct3D 9 view",
                   "shadows": "Object shadows in the Direct3D 9 view (land maps)",
                   "soft_shadows": "Blurred shadow edges in the Direct3D 9 view (the editor's Soft Shadows)",
                   "heat": "Heat distortion in the Direct3D 9 view (the editor's Heat)",
                   "bloom": "Bloom glow in the Direct3D 9 view, from the map's environment (the editor's Bloom)",
                   "heat_debug": ("Heat-distortion objects drawn as plain transparent objects in the Direct3D 9 view "
                                  "(the editor's Heat Debug)"),
                   "wireframe": "Terrain wireframe overlay in the Direct3D 9 view (the editor's Wireframe)",
                   "fog": "The environment's distance fog in the Direct3D 9 view (the editor's View Fog)",
                   "ranges": ("Shield and weapon range rings of placed objects in the Direct3D 9 view "
                              "(the editor's Show Object Ranges)"),
                   "particles": ("Particle systems (smoke, sparks, weather, space dust) in the Direct3D 9 view; "
                                 "the editor always draws them")}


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
            check.setChecked(key in ("height", "texture", "objects", "water", "shadows", "heat", "fog", "particles"))
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, 100)
            slider.setValue(defaults.get(key, 100))
            slider.setAccessibleName(f"{label} opacity")
            slider.valueChanged.connect(lambda value, s=slider: s.setToolTip(f"Opacity: {value}%"))
            slider.setToolTip(f"Opacity: {defaults.get(key, 100)}%")
            check.toggled.connect(lambda _value: self.changed.emit())
            slider.valueChanged.connect(lambda _value: self.changed.emit())
            self.checkboxes[key], self.sliders[key] = check, slider
            row.addWidget(check)
            row.addWidget(slider)
            slider.setVisible(key not in TOGGLE_ONLY_LAYERS)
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
                  "passability": model.passability, "objects": model.objects,
                  "decals": model.decals, "tracks": model.tracks, "zones": model.zones,
                  "water": model.heights if model.kind != "space" else None,
                  "shadows": model.objects if model.kind != "space" else None,
                  "soft_shadows": model.objects if model.kind != "space" else None,
                  "heat": model.kind, "bloom": model.kind, "heat_debug": model.kind,
                  "wireframe": model.heights if model.kind != "space" else None,
                  "fog": model.heights if model.kind != "space" else None,
                  "ranges": model.objects, "particles": model.kind}
        for key in LAYER_LABELS:
            error = model.errors.get(key, "")
            enabled = values[key] is not None and not error
            check, slider = self.checkboxes[key], self.sliders[key]
            check.setEnabled(enabled)
            slider.setEnabled(enabled)
            note = D3D_LAYER_NOTES.get(key, "")
            check.setToolTip(error or ("Unavailable" if not enabled else note))
            slider.setToolTip(error or f"Opacity: {slider.value()}%")
        self.elevation.setEnabled(self.checkboxes["height"].isEnabled())
        self.elevation.setToolTip(model.errors.get("height", ""))
        self.notice.setText("Space map; object editing available, terrain tools unavailable."
                            if model.kind == "space" else
                            "No readable heightfield; showing objects on a neutral canvas."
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
    selection_changed = Signal(object)

    def __init__(self, parent=None) -> None:
        super().__init__("Objects", parent)
        self.setObjectName("objectsDock")
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["objectid", "Type", "x", "y", "z", "team"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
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
        self.selection_changed.emit([row.row() for row in rows])
        if rows:
            self.selected.emit(rows[0].row())

    def select_row(self, row: int) -> None:
        self.table.blockSignals(True)
        self.table.selectRow(row)
        self.table.blockSignals(False)

    def select_rows(self, rows):
        from PySide6.QtCore import QItemSelectionModel
        self.table.blockSignals(True)
        self.table.clearSelection()
        for row in rows:
            index = self.table.model().index(row, 0)
            self.table.selectionModel().select(index, QItemSelectionModel.SelectionFlag.Select
                                              | QItemSelectionModel.SelectionFlag.Rows)
            self.table.selectionModel().setCurrentIndex(index, QItemSelectionModel.SelectionFlag.NoUpdate)
        self.table.blockSignals(False)


class ToolsDock(QDockWidget):
    changed = Signal()
    TOOLS = ("Select", "Place", "Raise", "Lower", "Smooth", "Flatten", "Set height", "Noise",
             "Paint texture", "Paint passability", "Decals", "Tracks", "AI Zones")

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
        self.buttons["Select"].setChecked(True)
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
        self.height_map = HeightMapPanel(self)
        layout.addWidget(self.height_map)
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
        if tool == "Navigate":  # older callers
            tool = "Select"
        self.buttons[tool].setChecked(True)
        self._changed()

    def brush(self):
        return Brush(self.shape.currentText(), self.radius.value(), self.strength.value(),
                     self.falloff.currentText())

    def configure(self, document, codes):
        self.height_map.configure(document)
        editable = document is not None and document.editable
        self._terrain_editable = editable
        self.recompute_lighting.setEnabled(editable)
        if not editable:
            self.recompute_lighting.setChecked(False)
        for tool, button in self.buttons.items():
            from ..features import TOOLS, capability
            available = editable
            if tool in TOOLS:
                # Tool selection is read-only browsing; every authoring command
                # lives in FeaturesDock and remains evidence-gated.
                kind = getattr(document, "kind", "unknown")
                available = document is not None and kind == "land"
                button.setToolTip("Select to inspect. " + capability(TOOLS[tool],
                    kind).reason)
            elif tool == "Paint texture":
                available = available and document.layers is not None and "texture" not in document.errors
            elif tool == "Paint passability":
                available = available and document.passability is not None
            button.setEnabled(tool == "Select" or available)
        if not self.buttons[self.tool].isEnabled():
            self.set_tool("Select")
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
        from ..features import TOOLS
        terrain = self._terrain_editable and self.tool not in TOOLS
        for control in (self.shape, self.radius, self.strength, self.falloff):
            control.setEnabled(terrain)
        self.target.setEnabled(terrain and self.tool == "Set height")
        self.seed.setEnabled(terrain and self.tool == "Noise")
        self.texture.setEnabled(terrain and self.tool == "Paint texture")
        self.passability.setEnabled(terrain and self.tool == "Paint passability")
        self.changed.emit()


class PropertiesDock(QDockWidget):
    move_requested = Signal(int, float, float, object)
    heading_requested = Signal(int, float)

    def __init__(self, parent=None):
        super().__init__("Properties", parent)
        self.setObjectName("propertiesDock")
        self.objectid = None
        body = QWidget()
        form = QFormLayout(body)
        self.identity, self.type_name, self.team = QLabel(), QLabel(), QLabel()
        self.z = QDoubleSpinBox()
        self.x, self.y, self.heading = QDoubleSpinBox(), QDoubleSpinBox(), QDoubleSpinBox()
        for field in (self.x, self.y, self.z, self.heading):
            field.setDecimals(4)
            field.setRange(-1e12, 1e12)
            field.setKeyboardTracking(False)
        self.heading.setSuffix(" deg")
        for label, field in (("objectid", self.identity), ("Type", self.type_name), ("x", self.x),
                             ("y", self.y), ("z", self.z), ("Heading", self.heading), ("Team entry", self.team)):
            form.addRow(label, field)
        for field in (self.x, self.y, self.z):
            field.editingFinished.connect(self._move)
        self.heading.editingFinished.connect(self._rotate)
        self.setWidget(body)
        self.configure(None, {}, False)

    def configure(self, obj, names, editable, *, move_enabled=True, space=False):
        self.objectid = obj.objectid if obj else None
        self.identity.setText(str(obj.objectid) if obj else "Select one object")
        self.type_name.setText(names.get(obj.type_crc, f"0x{obj.type_crc:08X}") if obj else "")
        self.z.setReadOnly(not space)
        self.z.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.UpDownArrows if space
                                else QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.team.setText(("Yes" if obj.has_team_entry else "No") if obj else "")
        for field, value in ((self.x, obj.position[0] if obj else 0),
                             (self.y, obj.position[1] if obj else 0),
                             (self.z, obj.position[2] if obj else 0),
                             (self.heading, obj.rotation[2] if obj else 0)):
            field.blockSignals(True)
            field.setValue(value)
            field.setEnabled(obj is not None and editable and move_enabled and (field is not self.z or space))
            field.blockSignals(False)

    def _move(self):
        if self.objectid is not None and self.x.isEnabled():
            self.move_requested.emit(self.objectid, self.x.value(), self.y.value(),
                                     self.z.value() if not self.z.isReadOnly() else None)

    def _rotate(self):
        if self.objectid is not None and self.heading.isEnabled():
            self.heading_requested.emit(self.objectid, self.heading.value())


class PlacementDock(QDockWidget):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__("Place type", parent)
        self.setObjectName("placementDock")
        self.provider = None
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search available type names…")
        self.types = QComboBox()
        self.cell_snap = QCheckBox("Cell Snap")
        self.spacing = QDoubleSpinBox()
        self.spacing.setRange(0., 100.)
        self.spacing.setDecimals(2)
        self.spacing.setSingleStep(.01)
        self.spacing.setPrefix("Spacing: ")
        self.notice = QLabel()
        self.notice.setWordWrap(True)
        body = QWidget()
        layout = QVBoxLayout(body)
        for widget in (self.search, self.types, self.cell_snap, self.spacing, self.notice):
            layout.addWidget(widget)
        self.setWidget(body)
        self.search.textChanged.connect(self.refresh)
        self.types.currentIndexChanged.connect(lambda *_: self.changed.emit())

    def refresh(self, *_):
        from ..templates import IN_MAP_NOTICE
        previous = self.types.currentData()
        self.types.blockSignals(True)
        self.types.clear()
        query = self.search.text().strip().casefold()
        if self.provider is not None:
            for choice in self.provider.choices():
                if query not in choice.name.casefold():
                    continue
                self.types.addItem(f"{choice.name} ({choice.source})", choice)
                item = self.types.model().item(self.types.count()-1)
                if not self.provider.enabled(choice):
                    item.setEnabled(False)
                    item.setToolTip(IN_MAP_NOTICE)
            enabled = [i for i in range(self.types.count()) if self.types.model().item(i).isEnabled()]
            selected = next((i for i in enabled if self.types.itemData(i) == previous), enabled[0] if enabled else -1)
            self.types.setCurrentIndex(selected)
        self.types.blockSignals(False)
        self.notice.setText(IN_MAP_NOTICE if self.provider is not None
                            and any(not self.provider.enabled(choice) for choice in self.provider.choices()) else "")
        self.changed.emit()

    @property
    def choice(self):
        return self.types.currentData()
