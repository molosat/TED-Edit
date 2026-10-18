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
from ..controllers.terrain import BRUSH_SETTINGS, TOOL_NAMES
from ..raster import PASSABILITY_COLOURS, PASSABILITY_NAMES, UNKNOWN_COLOUR, slot_palette
from .height_map import HeightMapPanel

from ..controllers.view import D3D_LAYER_NOTES, DEFAULT_OPACITY, LAYER_LABELS, TOGGLE_ONLY_LAYERS  # noqa: F401
from .bindings import (Links, PendingIdentity, dock_context, DockScroll, document_edit, pending_value,
                       values_equal)


class LayersDock(QDockWidget):
    changed = Signal()

    def __init__(self, parent=None, controllers=None, binder=None) -> None:
        super().__init__("Layers", parent)
        self.setObjectName("layersDock")
        self.controllers, self.binder = dock_context(parent, controllers, binder)
        self.binder = self.binder.scope(self)
        self.controller = self.controllers.view
        self._links = Links()
        body = QWidget()
        layout = QVBoxLayout(body)
        self.checkboxes: dict[str, QCheckBox] = {}
        self.sliders: dict[str, QSlider] = {}
        for key, label in LAYER_LABELS.items():
            row = QHBoxLayout()
            check = QCheckBox(label)
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, 100)
            slider.setAccessibleName(f"{label} opacity")
            slider.setToolTip(f"Opacity: {self.controller.get(f'{key}_opacity')}%")
            slider.valueChanged.connect(lambda value, s=slider: s.setToolTip(f"Opacity: {value}%"))
            self.checkboxes[key], self.sliders[key] = check, slider
            row.addWidget(check)
            row.addWidget(slider)
            slider.setVisible(key not in TOGGLE_ONLY_LAYERS)
            layout.addLayout(row)
            self.binder.bind(check, f"view.{key}_visible")
            self.binder.bind(slider, f"view.{key}_opacity")
        self.elevation = QCheckBox("Elevation colours")
        self.binder.bind(self.elevation, "view.elevation")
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
        self._links.connect(self.controller.changed, lambda _name: self.changed.emit())

    def release(self):
        for name in ("_links", "binder"):
            resource = getattr(self, name, None)
            if resource is not None:
                resource.release()

    def configure(self, model: MapModel, *, configure_controller=True) -> None:
        self._legend_model = model
        if configure_controller:
            self.controller.configure_model(model)
        self.notice.setText(self.controller.notice)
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
        return self.controller.state(key)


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
    TOOLS = TOOL_NAMES

    def __init__(self, parent=None, controllers=None, binder=None):
        super().__init__("Tools", parent)
        self.setObjectName("toolsDock")
        self.controllers, self.binder = dock_context(parent, controllers, binder)
        self.binder = self.binder.scope(self)
        self.controller = self.controllers.session_controller
        self._links = Links()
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
        self.binder.register_editor("session.tool", self)
        self.binder.register_editor("height.operation", self)
        self.group.buttonClicked.connect(lambda button: self.controller.set("tool", button.text(), force=True))
        form = QFormLayout()
        self._brush_form = form
        self.shape, self.falloff = QComboBox(), QComboBox()
        self.radius, self.strength, self.target = QDoubleSpinBox(), QDoubleSpinBox(), QDoubleSpinBox()
        self.radius.setSuffix(" world units")
        self.strength.setDecimals(3)
        self.target.setDecimals(3)
        self.seed = QSpinBox()
        self.texture, self.passability = QComboBox(), QComboBox()
        self.texture_mode = QComboBox()
        form.addRow("Mode", self.texture_mode)
        self.binder.bind(self.texture_mode, "texture.mode")
        for label, control, key in (("Shape", self.shape, "height.shape"), ("Radius", self.radius, "height.radius"),
                                    ("Strength", self.strength, "height.strength"),
                                    ("Falloff", self.falloff, "height.falloff"),
                                    ("Target height", self.target, "height.target"),
                                    ("Noise seed", self.seed, "height.seed"),
                                    ("Texture slot", self.texture, "texture.slot"),
                                    ("Passability code", self.passability, "passability.code")):
            form.addRow(label, control)
            if key not in ("height.shape", "height.radius", "height.strength", "height.falloff"):
                self.binder.bind(control, key)
        self._brush_scope = None
        self._brush_family = None
        self._bind_brush()
        for family, names in (("height", ("shape", "radius", "strength", "falloff")),
                              ("texture", ("shape", "radius", "strength", "falloff")),
                              ("passability", ("shape", "radius"))):
            for name in names:
                self.binder.register_editor(f"{family}.{name}", getattr(self, name))
        layout.addLayout(form)
        self.build_up = QCheckBox("Build up while held")
        self.binder.bind(self.build_up, "height.build_up")
        layout.addWidget(self.build_up)
        self.height_map = HeightMapPanel(self, self.controllers, self.binder)
        layout.addWidget(self.height_map)
        self.recompute_lighting = QCheckBox("Recompute lighting on save")
        self.binder.bind(self.recompute_lighting, "session.recompute_lighting")
        layout.addWidget(self.recompute_lighting)
        layout.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        self.setWidget(scroll)
        self._links.connect(self.controller.changed, self._session_changed)
        self._links.connect(self.controller.availability_changed, self._sync_buttons)
        # The old dock announced every tool-option change (the window re-reads the brush).
        for name, keys in (("height", BRUSH_SETTINGS), ("texture", ("shape", "radius", "strength", "falloff", "slot", "mode")),
                           ("passability", ("shape", "radius", "code"))):
            self._links.connect(getattr(self.controllers, name).changed,
                                lambda key, keys=keys: self.changed.emit() if key in keys else None)
        self.sync()

    def release(self):
        for name in ("_links", "height_map", "_brush_scope", "binder"):
            resource = getattr(self, name, None)
            if resource is not None:
                resource.release()

    @property
    def tool(self):
        return self.controller.get("tool")

    def set_tool(self, tool):
        if tool == "Navigate":  # older callers
            tool = "Select"
        self.controller.set("tool", tool, force=True)

    def brush(self):
        return self.controllers.brush_for(self.tool)

    def _bind_brush(self):
        from ..controllers.terrain import family_of
        family = family_of(self.tool) or "height"
        if family == self._brush_family:
            return
        if self._brush_scope is not None:
            self._brush_scope.release()
        self._brush_scope = self.binder.scope(self)
        self._brush_family = family
        for name in ("shape", "radius", "strength", "falloff"):
            if name in getattr(self.controllers, family)._settings:
                self._brush_scope.bind(getattr(self, name), f"{family}.{name}")
            else:
                getattr(self, name).setEnabled(False)

    def sync(self):
        """Show the controllers' current state without reconfiguring them (a
        Legacy shell built mid-session must not reset the tool)."""
        self.height_map.refresh()
        self._sync_buttons()

    def configure(self, document, codes):
        self.controllers.configure_tools(document, codes)
        self.height_map.configure(document)
        self._sync_buttons()
        self.changed.emit()

    def _session_changed(self, name):
        if name == "tool":
            self._sync_buttons()
            self.changed.emit()

    def _sync_buttons(self):
        self._bind_brush()
        self.texture_mode.setVisible(self.tool == "Paint texture")
        self._brush_form.labelForField(self.texture_mode).setVisible(self.tool == "Paint texture")
        choices = {c.value: c for c in self.controller.choices("tool")}
        self.group.setExclusive(False)
        for name, button in self.buttons.items():
            choice = choices.get(name)
            button.setEnabled(choice is not None and choice.enabled)
            button.setChecked(name == self.tool)
            tooltip = self.controller.tool_tooltip(name)
            if tooltip is not None:
                button.setToolTip(tooltip)
        self.group.setExclusive(True)


class PropertiesDock(QDockWidget):
    move_requested = Signal(int, float, float, object)
    heading_requested = Signal(int, float)

    def __init__(self, parent=None, controllers=None, binder=None):
        super().__init__("Properties", parent)
        self.setObjectName("propertiesDock")
        self.controllers, self.binder = dock_context(parent, controllers, binder)
        self.binder = self.binder.scope(self)
        self.binder.register_editor("objects.properties", self, prepare=self.prepare_pending)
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
        self.setWidget(DockScroll(body))
        self.configure(None, {}, False)

    def release(self):
        if getattr(self, "binder", None) is not None:
            self.binder.release()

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

    def refresh_values(self):
        doc = self.controllers.objects.session.map_document
        if doc is None or self.objectid is None:
            return
        obj = doc.object(self.objectid)
        for widget, value in zip((self.x, self.y, self.z, self.heading), (*obj.position, obj.rotation[2])):
            blocked = widget.blockSignals(True)
            try:
                widget.setValue(value)
            finally:
                widget.blockSignals(blocked)

    def prepare_pending(self):
        doc, oid = self.controllers.objects.session.map_document, self.objectid
        if doc is None or oid is None:
            return []
        widgets = (self.x, self.y, self.z, self.heading)
        edits = []
        obj = doc.object(oid)
        values = tuple(pending_value(w, "objects.properties", old) if w.isEnabled() else old
                       for w, old in zip(widgets, (*obj.position, obj.rotation[2])))
        axes = 3 if self.z.isEnabled() and not self.z.isReadOnly() else 2
        position = values[:axes]
        if not values_equal(position, obj.position[:axes]):
            x, y = position[:2]
            z = position[2] if axes == 3 else None

            def move(d, _):
                if not values_equal((x, y, z)[:axes], d.object(oid).position[:axes]):
                    return d.move_object(oid, x, y, z=z)

            edits.append(document_edit(self.x, "objects.properties", self.controllers.objects, doc, "map",
                                       move, identity=PendingIdentity(doc, "object.position", (("objectid", oid),)),
                                       value=position, refresh=self.refresh_values))
        if not values_equal(values[3], obj.rotation[2]):
            heading = values[3]

            def rotate(d, _):
                if not values_equal(heading, d.object(oid).rotation[2]):
                    return d.rotate_object(oid, heading)

            edits.append(document_edit(self.heading, "objects.properties", self.controllers.objects, doc, "map",
                                       rotate, identity=PendingIdentity(doc, "object.heading", (("objectid", oid),)),
                                       value=heading, refresh=self.refresh_values))
        return edits

    def _move(self):
        if self.objectid is not None and self.x.isEnabled():
            obj = self.controllers.objects.session.map_document.object(self.objectid)
            axes = 2 if self.z.isReadOnly() else 3
            position = tuple(pending_value(widget, "objects.properties", old)
                             for widget, old in zip((self.x, self.y, self.z)[:axes], obj.position))
            if not values_equal(position, obj.position[:axes]):
                self.move_requested.emit(self.objectid, *position[:2], position[2] if axes == 3 else None)

    def _rotate(self):
        if self.objectid is not None and self.heading.isEnabled():
            current = self.controllers.objects.session.map_document.object(self.objectid).rotation[2]
            value = pending_value(self.heading, "objects.properties", current)
            if not values_equal(value, current):
                self.heading_requested.emit(self.objectid, value)


class PlacementDock(QDockWidget):
    changed = Signal()

    def __init__(self, parent=None, controllers=None, binder=None):
        super().__init__("Place type", parent)
        self.setObjectName("placementDock")
        self.controllers, self.binder = dock_context(parent, controllers, binder)
        self.binder = self.binder.scope(self)
        self.controller = self.controllers.objects
        self._links = Links()
        self.provider = None
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search available type names…")
        self.types = QComboBox()
        self.cell_snap = QCheckBox("Cell Snap")
        self.spacing = QDoubleSpinBox()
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
        self.binder.bind(self.search, "objects.type_search")
        self.binder.bind(self.cell_snap, "objects.cell_snap")
        self.binder.bind(self.spacing, "objects.spacing")
        self.binder.register_editor("objects.placement_type", self.types)
        self._links.connect(self.controller.changed, self._controller_changed)
        self._links.connect(self.controller.availability_changed, self._availability)
        self.types.currentIndexChanged.connect(self._type_chosen)
        self._availability()

    def release(self):
        for name in ("_links", "binder"):
            resource = getattr(self, name, None)
            if resource is not None:
                resource.release()

    def _controller_changed(self, name):
        if name in ("type_search", "placement_type"):
            self.refresh()

    def _availability(self):
        self.types.setEnabled(self.controller.applicability("placement_type").enabled)

    def _type_chosen(self, *_):
        self.controller.set("placement_type", self.types.currentData())
        self.changed.emit()

    def refresh(self, *_):
        from ..templates import IN_MAP_NOTICE
        if self.provider is None:
            return  # construction has no catalogue yet; keep controller state
        self.controller.provider = self.provider
        previous = self.controller.get("placement_type")
        self.types.blockSignals(True)
        self.types.clear()
        if self.provider is not None:
            for choice in self.controller.placement_choices():
                self.types.addItem(choice.label, choice.value)
                item = self.types.model().item(self.types.count()-1)
                if not choice.enabled:
                    item.setEnabled(False)
                    item.setToolTip(choice.reason)
            enabled = [i for i in range(self.types.count()) if self.types.model().item(i).isEnabled()]
            selected = next((i for i in enabled if self.types.itemData(i) == previous), enabled[0] if enabled else -1)
            self.types.setCurrentIndex(selected)
        self.types.blockSignals(False)
        self.notice.setText(IN_MAP_NOTICE if self.provider is not None
                            and any(not self.provider.enabled(choice) for choice in self.provider.choices()) else "")
        if self.types.currentData() != previous:
            self.controller.set("placement_type", self.types.currentData())
        self.changed.emit()

    @property
    def choice(self):
        return self.types.currentData()
