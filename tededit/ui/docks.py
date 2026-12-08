"""Layer controls, legends, and the read-only object roster."""

from functools import partial
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap, QStandardItem
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QDockWidget, QHBoxLayout, QLabel,
    QScrollArea, QSlider, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
    QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox, QFormLayout, QButtonGroup, QToolButton, QPushButton, QGroupBox,
)

from ..model import MapModel, ObjectInfo
from ..templates import IN_MAP_NOTICE, TemplateChoice
from ..kernel import layer_index_max, error_message
from ..controllers.terrain import BRUSH_SETTINGS, STAMP_TOOL, TOOL_NAMES
from ..raster import PASSABILITY_COLOURS, PASSABILITY_NAMES, UNKNOWN_COLOUR, slot_palette
from .height_map import HeightMapPanel
from .object_layers_list import layer_swatch, shows_swatch

from ..controllers.view import D3D_LAYER_NOTES, DEFAULT_OPACITY, LAYER_LABELS, TOGGLE_ONLY_LAYERS  # noqa: F401
from .bindings import (Links, PendingIdentity, dock_context, DockScroll, document_edit, pending_value,
                       values_equal)
from .theme.tokens import PANEL_LABEL_HELP_GAP_PX

if TYPE_CHECKING:
    from ..controllers import Controllers
    from .bindings import Binder, _BindingScope


def _slots_used(layers):
    """The texture slots on the grid. A uint8 grid is counted: np.unique's
    first call imports numpy.ma, about 20 ms of a first map open on the GUI
    thread (the real map, Direct3D9 or OpenGL)."""
    layers = np.asarray(layers)
    if layers.dtype == np.uint8:
        return set(np.flatnonzero(np.bincount(layers.ravel(), minlength=256)).tolist())
    return {int(v) for v in np.unique(layers)}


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
            slider.valueChanged.connect(self._opacity_changed)
            self.checkboxes[key], self.sliders[key] = check, slider
            row.addWidget(check)
            row.addWidget(slider)
            slider.setVisible(key not in TOGGLE_ONLY_LAYERS)
            layout.addLayout(row)
            self.binder.bind(check, f"view.{key}_visible")
            self.binder.bind(slider, f"view.{key}_opacity")
            if key == "openness":
                # The class Openness measures for (X6), right under its checkbox.
                class_row = QHBoxLayout()
                class_row.addWidget(QLabel("Openness class"))
                self.openness_class = QComboBox()
                self.openness_class.setAccessibleName("Openness class")
                class_row.addWidget(self.openness_class)
                layout.addLayout(class_row)
                self.binder.bind(self.openness_class, "view.openness_class")
            if key == "ranges":
                # Phase 8 X8: the selected objects' rings only, under the ranges row.
                self.ranges_selection = QCheckBox("Selection only")
                self.ranges_selection.setObjectName("view.ranges_selection")
                self.ranges_selection.setToolTip(self.controller.setting("ranges_selection").tooltip)
                layout.addWidget(self.ranges_selection)
                self.binder.bind(self.ranges_selection, "view.ranges_selection")
        # The old coverage union counted these sliders even while permanently
        # hidden. Keep their disabled reasons inspectable in a collapsed group.
        opacity_group = QGroupBox("Advanced opacity", body)
        opacity_group.setCheckable(True)
        opacity_group.setChecked(False)
        opacity_body = QWidget(opacity_group)
        opacity_form = QFormLayout(opacity_body)
        for key in TOGGLE_ONLY_LAYERS:
            opacity_form.addRow(LAYER_LABELS[key], self.sliders[key])
            self.sliders[key].show()
        opacity_layout = QVBoxLayout(opacity_group)
        opacity_layout.addWidget(opacity_body)
        opacity_body.hide()
        self._links.connect(opacity_group.toggled, opacity_body.setVisible)
        layout.addWidget(opacity_group)
        self.elevation = QCheckBox("Elevation colours")
        self.binder.bind(self.elevation, "view.elevation")
        layout.addWidget(self.elevation)
        # Phase 8 X8: the land grid and the 3D compass.
        grid_row = QHBoxLayout()
        grid_row.addWidget(QLabel("Grid"))
        self.grid = QComboBox()
        self.grid.setObjectName("view.grid")
        self.grid.setAccessibleName("Grid")
        grid_row.addWidget(self.grid)
        layout.addLayout(grid_row)
        self.binder.bind(self.grid, "view.grid")
        self.compass = QCheckBox("Compass")
        self.compass.setObjectName("view.compass")
        self.compass.setToolTip(self.controller.setting("compass").tooltip)
        self.binder.bind(self.compass, "view.compass")
        layout.addWidget(self.compass)
        # Protect regions (X1): the list with Draw, Delete and Delete all.
        from .protect_list import ProtectList
        layout.addWidget(QLabel("Protect regions"))
        self.protect_list = ProtectList(self.controllers.protect, body)
        self.binder.bind(self.protect_list, "protect.regions")
        self.protect_list.bind_commands(self.binder)
        layout.addWidget(self.protect_list)
        # Object layers (X5): user and automatic layers with Hide and Lock.
        from .object_layers_list import ObjectLayersList
        layout.addWidget(QLabel("Object layers"))
        self.object_layers_list = ObjectLayersList(self.controllers.object_layers, body)
        self.binder.bind(self.object_layers_list, "object_layers.rows")
        self.object_layers_list.bind_commands(self.binder)
        layout.addWidget(self.object_layers_list)
        self.notice = QLabel()
        self.notice.setWordWrap(True)
        layout.addWidget(self.notice)
        self._legend_rows = None   # the rows the legend shows (configure)
        self.legend_body = QWidget()
        self.legend = QVBoxLayout(self.legend_body)
        layout.addWidget(self.legend_body)
        layout.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        self.setWidget(scroll)
        self._links.connect(self.controller.changed, self._controller_changed)

    def _opacity_changed(self, value):
        self.sender().setToolTip(f"Opacity: {value}%")

    def _controller_changed(self, _name):
        self.changed.emit()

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
        used = _slots_used(model.layers) if model.layers is not None else set()
        maximum, palette = layer_index_max(), slot_palette()
        rows = [(f"Texture slots ({len(used)} used)", None)]
        for index in sorted(used | {i for i, name in enumerate(model.layer_names)
                                    if name and i <= maximum}):
            name = model.layer_names[index] if index < len(model.layer_names) else ""
            colour = palette[index] if 0 <= index <= maximum else UNKNOWN_COLOUR
            rows.append((f"{index}: {name or '(unnamed)'}", tuple(int(c) for c in colour[:3])))
        # The passability codes with the classes each blocks (X2).
        from .passability_legend import passability_rows
        rows.extend(passability_rows())
        rows.append(("Unknown", tuple(int(c) for c in UNKNOWN_COLOUR[:3])))
        if rows == self._legend_rows:
            return      # an edit that kept the slots (a height stroke): the legend widgets stand
        self._legend_rows = rows
        while self.legend.count():
            item = self.legend.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        from .passability_legend import legend_label
        for text, colour, *tooltip in rows:     # a heading (or a note) has no colour
            if colour is None and not tooltip:
                self.legend.addWidget(QLabel(text))
            elif tooltip:
                self.legend.addWidget(legend_label(text, colour, tooltip[0]))
            else:
                self._legend_row(text, colour)

    def _legend_row(self, text: str, colour) -> None:
        label = QLabel(text)
        r, g, b = colour
        label.setStyleSheet(f"border-left: 12px solid rgb({r},{g},{b}); padding-left: 5px;")
        label.setToolTip(text)
        self.legend.addWidget(label)


    def state(self, key: str) -> tuple[bool, float]:
        return self.controller.state(key)


class ObjectsDock(QDockWidget):
    selected = Signal(int)
    selection_changed = Signal(object)

    COLUMNS = ("objectid", "Type", "x", "y", "z", "team", "Category", "Layer")
    LAYER_COLUMN = COLUMNS.index("Layer")

    def __init__(self, parent=None, controllers=None, binder=None) -> None:
        super().__init__("Objects", parent)
        self.setObjectName("objectsDock")
        # The hub gives the Category column (objects.provider) and the
        # double-click's camera centring (G20); a bare dock gets a private one.
        self.controllers, _binder = dock_context(parent, controllers, binder)
        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(list(self.COLUMNS))
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.table.doubleClicked.connect(self._centre_row)
        # The object menu (X3): Select by, Replace type, Drop and Raise.
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._context_menu)
        self.names = {}
        self.model = None
        self.catalogue = None    # the XML catalogue the Category column was read from
        # The object id of each table row, in row order (the table's own
        # items read back through Qt one by one).
        self._row_ids = []
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Filter object names or categories…")
        self.filter.textChanged.connect(self._filter_rows)
        # The layer filter (X5): view state, not persisted.
        self.layer_filter = QComboBox()
        self.layer_filter.setObjectName("objectsLayerFilter")
        self.layer_filter.setToolTip("Show the objects of one layer")
        self.layer_filter.addItem("All layers")
        self.layer_filter.currentIndexChanged.connect(self._filter_rows)
        layers = getattr(self.controllers, "object_layers", None)
        if layers is not None:
            layers.changed.connect(self._layers_changed)
        self._layers_stale = False      # a layer change while hidden: caught up when shown
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.addWidget(self.filter)
        layout.addWidget(self.layer_filter)
        layout.addWidget(self.table)
        self.setWidget(body)

    def _layer_text(self, obj):
        layers = getattr(self.controllers, "object_layers", None)
        return "" if layers is None else layers.layer_text(obj.objectid, obj.type_crc)

    def _set_layer_swatch(self, item: QTableWidgetItem, placed: ObjectInfo) -> None:
        layers = self.controllers.object_layers
        swatch = layer_swatch(layers.layer_colour(placed.objectid, placed.type_crc))
        if not shows_swatch(item.data(Qt.ItemDataRole.DecorationRole), swatch):
            item.setData(Qt.ItemDataRole.DecorationRole, swatch)

    def _layers_changed(self, name):
        """The layers changed (a membership, a hide or lock, the automatic
        map): the filter's entries and the Layer cells whose text changes."""
        if name != "rows":
            return
        if not self.isVisible():
            # Hidden (Modern, or a tab behind another): rows built later
            # read their Layer text afresh; the rest catch up when shown.
            self._layers_stale = True
            return
        self._layers_stale = False
        layers = self.controllers.object_layers
        names = layers.filter_names()
        current = self.layer_filter.currentText()
        if [self.layer_filter.itemText(i) for i in range(self.layer_filter.count())] != names:
            blocked = self.layer_filter.blockSignals(True)
            self.layer_filter.clear()
            self.layer_filter.addItems(names)
            self.layer_filter.setCurrentIndex(max(0, self.layer_filter.findText(current)))
            self.layer_filter.blockSignals(blocked)
        if self.model is None:
            return
        objects = {obj.objectid: obj for obj in self.model.objects}
        written = []
        self.table.blockSignals(True)
        try:
            for row, objectid in enumerate(self.shown_ids()):
                obj = objects.get(objectid)
                item = self.table.item(row, self.LAYER_COLUMN)
                if obj is None or item is None:
                    continue
                self._set_layer_swatch(item, obj)
                text = self._layer_text(obj)
                if item.text() != text:
                    item.setText(text)
                    written.append(row)
        finally:
            self.table.blockSignals(False)
        if self.layer_filter.currentText() in ("", "All layers") and current in ("", "All layers"):
            self._filter_some_rows(written)     # the text filter reads only the cells written
        else:
            # A layer filter, or its fallback to All layers when its layer
            # went: a membership change can move any row in or out.
            self._filter_rows()

    def showEvent(self, event):
        super().showEvent(event)
        if self._layers_stale:
            self._layers_changed("rows")

    def _catalogue(self):
        return getattr(getattr(self.controllers.objects, "provider", None), "xml", None)

    def _type_name(self, obj):
        return self.names.get(obj.type_crc, f"0x{obj.type_crc:08X}")

    def _category(self, obj, name):
        provider = getattr(self.controllers.objects, "provider", None)
        return "Unknown" if provider is None else provider.category(TemplateChoice(name, "map", obj.type_crc))

    def _row_values(self, obj):
        name = self._type_name(obj)
        return [str(obj.objectid), name, *(f"{p:.3f}" for p in obj.position),
                "Yes" if obj.has_team_entry else "No", self._category(obj, name), self._layer_text(obj)]

    def configure(self, model: MapModel) -> None:
        self.model = model
        self.catalogue = self._catalogue()
        self.table.blockSignals(True)
        self.table.clearContents()
        self.table.setRowCount(len(model.objects))
        for row, obj in enumerate(model.objects):
            for column, value in enumerate(self._row_values(obj)):
                self.table.setItem(row, column, QTableWidgetItem(value))
            self._set_layer_swatch(self.table.item(row, self.LAYER_COLUMN), obj)
            self.table.item(row, 0).setData(Qt.UserRole, obj.objectid)
            self.table.item(row, 1).setToolTip(f"0x{obj.type_crc:08X}")
        self._row_ids = [obj.objectid for obj in model.objects]
        self.table.blockSignals(False)
        self.table.setEnabled("objects" not in model.errors)
        self.table.setToolTip(model.errors.get("objects", ""))
        self.table.resizeColumnsToContents()
        self._filter_rows()

    def shown_ids(self):
        """The object ids of the table's rows, in row order."""
        if len(self._row_ids) != self.table.rowCount():
            self._row_ids = [self.table.item(row, 0).data(Qt.UserRole) for row in range(self.table.rowCount())]
        return self._row_ids

    def sync_objects(self, model, changed_ids):
        """Update the rows of ``changed_ids`` and drop rows whose objects are
        gone; every other row, and its filter state, is left as it is. A new
        object's row is inserted after the row of the object before it in
        the model (an undone delete returns to its place). None compares
        every row with the model. Records sharing an id cannot be told apart
        by id: such a roster is built again, keeping the selection."""
        ids = self.shown_ids()
        model_ids = [obj.objectid for obj in model.objects]
        if len(set(model_ids)) != len(model_ids) or len(set(ids)) != len(ids):
            selected = [self.table.item(index.row(), 0).data(Qt.UserRole)
                        for index in self.table.selectionModel().selectedRows()]
            self.configure(model)
            self.select_objectids(selected)
            return
        self.model = model
        if changed_ids is None:
            shown = {}
            for row, objectid in enumerate(ids):
                shown[objectid] = row
            changed_ids = {o.objectid for o in model.objects if o.objectid not in shown}
            changed_ids |= set(ids)
        changed_ids = set(changed_ids)
        if not changed_ids:
            return
        self.table.blockSignals(True)
        try:
            gone = changed_ids - {o.objectid for o in model.objects if o.objectid in changed_ids}
            if gone:
                for row in range(len(ids)-1, -1, -1):
                    if ids[row] in gone:
                        self.table.removeRow(row)
                        del ids[row]
            rows = {objectid: row for row, objectid in enumerate(ids)}
            written = set()
            before = -1                     # the row of the last model object shown
            for obj in model.objects:
                row = rows.get(obj.objectid)
                if obj.objectid not in changed_ids:
                    before = before if row is None else row
                    continue
                if row is None:
                    row = before + 1
                    self.table.insertRow(row)
                    ids.insert(row, obj.objectid)
                    if row == len(ids) - 1:
                        rows[obj.objectid] = row        # appended (placed, pasted)
                    else:
                        rows = {objectid: r for r, objectid in enumerate(ids)}
                before = row
                # A row's items hold its texts, the id (column 0) and the
                # type tooltip (column 1) only: an existing item is given the
                # values it lacks, as a new one would be made with them (a
                # move rewrites three of seven texts).
                for col, value in enumerate(self._row_values(obj)):
                    item = self.table.item(row, col)
                    if item is None:
                        self.table.setItem(row, col, QTableWidgetItem(value))
                    elif item.text() != value:
                        item.setText(value)
                self._set_layer_swatch(self.table.item(row, self.LAYER_COLUMN), obj)
                first, second = self.table.item(row, 0), self.table.item(row, 1)
                if first.data(Qt.UserRole) != obj.objectid:
                    first.setData(Qt.UserRole, obj.objectid)
                tip = f"0x{obj.type_crc:08X}"
                if second.toolTip() != tip:
                    second.setToolTip(tip)
                written.add(obj.objectid)
        finally:
            self.table.blockSignals(False)
        # The filter text is unchanged: only the rewritten rows can change
        # their match (a removed row takes its hidden state with it).
        self._filter_some_rows([row for row, objectid in enumerate(ids) if objectid in written])

    def sync_categories(self) -> None:
        """Re-read the Category column for the catalogue in hand (it arrives
        after the roster is built, and may arrive while the roster is parked
        with its shell): only the cells whose text changes are written."""
        catalogue = self._catalogue()
        if catalogue is self.catalogue or self.model is None:
            return
        self.catalogue = catalogue
        column = self.COLUMNS.index("Category")
        # Records may share an id: the k-th row showing an id is the k-th
        # object with it, so each occurrence keeps its own type's category.
        occurrences = {}
        for obj in self.model.objects:
            occurrences.setdefault(obj.objectid, []).append(obj)
        seen = {}
        written = []
        self.table.blockSignals(True)
        try:
            for row in range(self.table.rowCount()):
                objectid = self.table.item(row, 0).data(Qt.UserRole)
                index = seen[objectid] = seen.get(objectid, -1) + 1
                same = occurrences.get(objectid, ())
                if index >= len(same):
                    continue
                obj = same[index]
                value = self._category(obj, self._type_name(obj))
                item = self.table.item(row, column)
                if item.text() != value:
                    item.setText(value)
                    written.append(row)
        finally:
            self.table.blockSignals(False)
        self._filter_some_rows(written)

    def set_type_names(self, names: dict[int, str]) -> None:
        self.names = dict(names)
        if self.model is not None:
            selected = [self.table.item(index.row(), 0).data(Qt.UserRole)
                        for index in self.table.selectionModel().selectedRows()]
            self.configure(self.model)
            self.select_objectids(selected)

    def _filter_rows(self) -> None:
        self._filter_some_rows(range(self.table.rowCount()))

    def _filter_some_rows(self, rows) -> None:
        query = self.filter.text().casefold().strip()
        category = self.COLUMNS.index("Category")
        layer = self.layer_filter.currentText()
        layers = getattr(self.controllers, "object_layers", None)
        objects = ({obj.objectid: obj for obj in self.model.objects}
                   if layer not in ("", "All layers") and self.model is not None else {})
        for row in rows:
            texts = (self.table.item(row, 1).text(), self.table.item(row, category).text())
            shown = any(query in text.casefold() for text in texts)
            if shown and objects:
                obj = objects.get(self.table.item(row, 0).data(Qt.UserRole))
                shown = obj is not None and layers.matches(layer, obj.objectid, obj.type_crc)
            self.table.setRowHidden(row, not shown)

    def _context_menu(self, pos) -> None:
        from .object_menu import show_object_menu
        index = self.table.indexAt(pos)
        item = self.table.item(index.row(), 0) if index.isValid() else None
        show_object_menu(self.window(), self.table, item.data(Qt.UserRole) if item is not None else None,
                         self.table.viewport().mapToGlobal(pos))

    def _centre_row(self, index) -> None:
        """G20: a double-click selects the object and centres the camera on
        it; a hidden object is neither selected nor centred (K20)."""
        item = self.table.item(index.row(), 0)
        if item is None:
            return
        objectid = item.data(Qt.UserRole)
        self.selection_changed.emit([objectid])
        objects = self.controllers.objects
        if not objects.visible(objectid):
            return
        obj = next((o for o in self.model.objects if o.objectid == objectid), None) if self.model else None
        if obj is not None:
            self.controllers.camera.centre_on(float(obj.position[0]), float(obj.position[1]))

    def _selection_changed(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        objectids = [self.table.item(row.row(), 0).data(Qt.UserRole) for row in rows]
        self.selection_changed.emit(objectids)
        if rows:
            self.selected.emit(objectids[0])

    def select_objectids(self, objectids):
        ids = set(objectids)
        if len(self._row_ids) != self.table.rowCount():
            self._row_ids = [self.table.item(row, 0).data(Qt.UserRole) for row in range(self.table.rowCount())]
        self.select_rows(row for row, objectid in enumerate(self._row_ids) if objectid in ids)

    def select_row(self, row: int) -> None:
        self.table.blockSignals(True)
        self.table.selectRow(row)
        self.table.blockSignals(False)

    def select_rows(self, rows):
        from PySide6.QtCore import QItemSelection, QItemSelectionModel
        rows = sorted(set(rows))
        model, selection_model = self.table.model(), self.table.selectionModel()
        last = model.columnCount() - 1
        selection = QItemSelection()
        start = previous = None
        # One range per run of adjacent rows, applied in one call.
        for row in (*rows, None):
            if start is not None and (row is None or row != previous + 1):
                selection.select(model.index(start, 0), model.index(previous, last))
                start = None
            if row is not None and start is None:
                start = row
            previous = row
        flags = QItemSelectionModel.SelectionFlag
        self.table.blockSignals(True)
        try:
            current = self.table.currentIndex()
            if selection_model.selection() != selection:
                selection_model.select(selection, flags.ClearAndSelect | flags.Rows)
            if rows and (current.row() != rows[-1] or current.column() != 0):
                selection_model.setCurrentIndex(model.index(rows[-1], 0), flags.NoUpdate)
        finally:
            self.table.blockSignals(False)


# The brush image's settings (X7): Legacy builds their group at the first load.
TIP_KEYS = ("height.tip_enabled", "height.tip_angle", "height.tip_once")
# Brush presets (X8): a family's group is built once it has a preset.
PRESET_KEYS = ("height.preset", "texture.preset", "passability.preset")
# The Density fill's field rows (M9): Legacy builds their group at the
# first Density choice.
FIELD_KEYS = ("objects.scatter_shape", "objects.scatter_ring_inner", "objects.scatter_depth",
              "objects.scatter_z_min", "objects.scatter_z_max", "objects.palette_load")
# The Ring and Polygon fields' commands (M9 Decision 6): the Field group's
# buttons, shown under those shapes only.
FIELD_COMMANDS = ("objects.field_apply", "objects.field_cancel")


class SlotSearch(QLineEdit):
    """Legacy's slot search (QOL 2.5): typing part of a slot's number or name
    lists every match of the Texture slot list (as Modern's slot picker
    does), and choosing one picks it in that list, which commits as a
    choice made there. The list itself stays a plain combo."""

    def __init__(self, combo, parent=None):
        from PySide6.QtWidgets import QCompleter
        super().__init__(parent)
        self.combo = combo
        self.setObjectName("texture.slot_search")
        self.setPlaceholderText("Search slots…")
        self.setToolTip("Type part of a slot's number or name, then choose a match")
        self.setClearButtonEnabled(True)
        completer = QCompleter(combo.model(), self)
        completer.setFilterMode(Qt.MatchContains)
        completer.setCaseSensitivity(Qt.CaseInsensitive)
        completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        self.setCompleter(completer)
        completer.activated[str].connect(self.choose)
        self.returnPressed.connect(self._return_pressed)
        combo.installEventFilter(self)
        self.setEnabled(combo.isEnabled())

    def eventFilter(self, watched, event):
        from PySide6.QtCore import QEvent
        if watched is self.combo and event.type() == QEvent.Type.EnabledChange:
            self.setEnabled(self.combo.isEnabled())
        return super().eventFilter(watched, event)

    def _return_pressed(self):
        completer = self.completer()
        completer.setCompletionPrefix(self.text())
        if self.text() and completer.completionCount():
            self.choose(completer.currentCompletion())

    def choose(self, text):
        """Pick the slot labelled ``text`` in the list; False when there is
        none, or it is disabled."""
        row = self.combo.findText(text, Qt.MatchFlag.MatchExactly)
        item = self.combo.model().item(row) if row >= 0 else None
        if item is None or not item.isEnabled() or not self.combo.isEnabled():
            return False
        self.combo.setCurrentIndex(row)
        # The completer writes the chosen text after this signal: clear the
        # search once it has (no context singleShot; timers.call_later).
        from .timers import call_later
        call_later(0, self, self._cleared)
        return True

    def _cleared(self):
        self.clear()


class ToolsDock(QDockWidget):
    changed = Signal()
    TOOLS = TOOL_NAMES
    LAZY_KEYS = (*TIP_KEYS, *PRESET_KEYS)        # reachable before their group exists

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
            button.setToolTip(self.controller.tool_tooltip(tool) or f"{tool} tool")
            self.group.addButton(button)
            self.buttons[tool] = button
            layout.addWidget(button)
        self.binder.register_editor("session.tool", self)
        self.binder.register_editor("height.operation", self)
        self.group.buttonClicked.connect(self._tool_clicked)
        # Live mirror (Phase 7 W4): brushes, Ramp, Plateau and new objects.
        mirror_row = QFormLayout()
        self.mirror = QComboBox()
        self.mirror.setObjectName("session.mirror")
        self.mirror.setToolTip(self.controller.setting("mirror").tooltip)
        mirror_row.addRow("Mirror", self.mirror)
        self.binder.bind(self.mirror, "session.mirror")
        layout.addLayout(mirror_row)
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
        # Polygon fill (X2): Paint passability's Draw or Polygon.
        self.passability_mode = QComboBox()
        self.passability_mode.setObjectName("passability.mode")
        form.addRow("Mode", self.passability_mode)
        self.binder.bind(self.passability_mode, "passability.mode")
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
        # Slot search (QOL 2.5) under the Texture slot list.
        self.texture_search = SlotSearch(self.texture, body)
        form.insertRow(form.getWidgetPosition(self.texture)[0] + 1, "Find slot", self.texture_search)
        self._brush_scope = None
        self._brush_family = None
        self._bind_brush()
        for family, names in (("height", ("shape", "radius", "strength", "falloff")),
                              ("texture", ("shape", "radius", "strength", "falloff")),
                              ("passability", ("shape", "radius"))):
            for name in names:
                self.binder.register_editor(f"{family}.{name}", getattr(self, name))
        layout.addLayout(form)
        self._build_shape_form(layout)
        self._build_path_box(layout, body)
        # Brush mask filters (X1): one group per tool family.
        self.mask_groups = {}
        for family in ("height", "texture", "passability"):
            group = self._mask_controls(family, body)
            self.mask_groups[family] = group
            layout.addWidget(group)
        # Brush presets (X8): built at the family's first preset (lazy).
        self.preset_groups = {}
        self._presets_layout, self._presets_parent = layout, body
        for family in ("height", "texture", "passability"):
            self._links.connect(getattr(self.controllers, family).changed,
                                partial(self._presets_setting_changed, family))
            self._build_presets_group(family)
        self._build_height_extras(layout, body)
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
        self._brush_setting_keys = {}
        for name, keys in (("height", BRUSH_SETTINGS), ("texture", ("shape", "radius", "strength", "falloff", "slot", "mode")),
                           ("passability", ("shape", "radius", "code", "mode"))):
            controller = getattr(self.controllers, name)
            self._brush_setting_keys[controller] = keys
            self._links.connect(controller.changed, self._brush_setting_changed)
        self._links.connect(self.controllers.paths.changed, self._path_setting_changed)
        self._links.connect(self.controllers.shape.changed, self._on_shape_setting_changed)
        self.sync()

    def _build_path_box(self, layout, parent):
        """The Path tool (X4): the paths list, every recipe setting, Apply and
        Cancel; shown only for the Path tool, with the rows a recipe's kind
        does not use hidden."""
        from ..controllers.paths import PathController
        from .path_list import PathList
        self.path_box = QGroupBox("Path", parent)
        self.path_box.setObjectName("pathGroup")
        box = QVBoxLayout(self.path_box)
        self.path_list = PathList(self.controllers.paths, self.path_box)
        self.binder.bind(self.path_list, "paths.paths")
        self.path_list.bind_commands(self.binder)
        box.addWidget(self.path_list)
        form = QFormLayout()
        self._path_form = form
        self.path_controls = {}
        for setting in PathController.SETTINGS:
            if setting.name == "paths":
                continue
            key = f"paths.{setting.name}"
            if setting.type is bool:
                control = QCheckBox(setting.label)
            elif setting.choices is not None:
                control = QComboBox()
            else:
                control = QDoubleSpinBox()
                control.setDecimals(setting.decimals or 3)
            control.setObjectName(key)
            if setting.tooltip:
                control.setToolTip(setting.tooltip)
            form.addRow("" if setting.type is bool else setting.label, control)
            self.binder.bind(control, key)
            self.path_controls[key] = control
        box.addLayout(form)
        buttons = QHBoxLayout()
        self.path_buttons = {}
        for cid in ("paths.apply", "paths.cancel"):
            _controller, command = self.controllers.registry.command(cid)
            button = QPushButton(command.label)
            button.setObjectName(cid)
            button.setToolTip(command.description)
            self.binder.bind_command(button, cid)
            buttons.addWidget(button)
            self.path_buttons[cid] = button
        box.addLayout(buttons)
        layout.addWidget(self.path_box)

    def _path_setting_changed(self, name):
        if name in ("kind", "grade", "texture"):
            self._sync_path_box()

    def _sync_path_box(self):
        from ..controllers.paths import KIND_REASONS
        from ..controllers.terrain import PATH_TOOL
        shown = self.tool == PATH_TOOL
        self.path_box.setVisible(shown)
        if not shown:
            return
        paths = self.controllers.paths
        for key, control in self.path_controls.items():
            applies = paths.applicability(key.partition(".")[2])
            # A row the recipe's kind (or grade) does not use is hidden; one
            # unavailable for another reason (a newer paths format) stays, greyed.
            visible = applies.enabled or applies.reason not in KIND_REASONS
            control.setVisible(visible)
            label = self._path_form.labelForField(control)
            if label is not None:
                label.setVisible(visible)

    def _build_shape_form(self, layout):
        """Ramp and Plateau settings (W1), shown while either is the tool."""
        from ..controllers.shaping import ShapeController
        self.shape_box = QWidget()
        box = QVBoxLayout(self.shape_box)
        box.setContentsMargins(0, 0, 0, 0)
        form = QFormLayout()
        self._shape_form = form
        self.shape_controls = {}
        for setting in ShapeController.SETTINGS:
            key = f"shape.{setting.name}"
            if setting.type is bool:
                control = QCheckBox(setting.label)
            elif setting.choices is not None:
                control = QComboBox()
            elif setting.type is int:
                control = QSpinBox()
            elif setting.type is str:
                control = QLineEdit()
            else:
                control = QDoubleSpinBox()
                control.setDecimals(setting.decimals or 3)
            control.setObjectName(key)
            if setting.tooltip:
                control.setToolTip(setting.tooltip)
            form.addRow("" if setting.type is bool else setting.label, control)
            self.binder.bind(control, key)
            self.shape_controls[key] = control
        box.addLayout(form)
        buttons = QHBoxLayout()
        self.shape_buttons = {}
        for cid in ("shape.apply", "shape.cancel"):
            _controller, command = self.controllers.registry.command(cid)
            button = QPushButton(command.label)
            button.setObjectName(cid)
            button.setToolTip(command.description)
            self.binder.bind_command(button, cid)
            buttons.addWidget(button)
            self.shape_buttons[cid] = button
        box.addLayout(buttons)
        layout.addWidget(self.shape_box)
        # The Measure tool (W2): its readout is in the status bar.
        self.measure_clear = QPushButton("Clear measurement")
        self.measure_clear.setObjectName("measure.clear")
        self.binder.bind_command(self.measure_clear, "measure.clear")
        layout.addWidget(self.measure_clear)
        from .feature_editors import MeasureSegments
        self.measure_segments = MeasureSegments(self.controllers.measure, self)
        self.binder.register_editor("measure.segments", self.measure_segments)
        layout.addWidget(self.measure_segments)

    def _mask_controls(self, family, parent):
        """The family's mask filters (X1), bound to ``<family>.mask_*``."""
        from .scatter_editors import ChoiceChecklist, CodeChecklist, OptionalNumber, PolygonSummary
        controller = getattr(self.controllers, family)
        group = QGroupBox(f"{family.capitalize()} mask", parent)
        group.setObjectName(f"{family}MaskGroup")
        form = QVBoxLayout(group)
        for name, widget in (("mask_height_min", OptionalNumber("On", group, low=-100000.0, high=100000.0)),
                             ("mask_height_max", OptionalNumber("On", group, low=-100000.0, high=100000.0)),
                             ("mask_slope_min", QDoubleSpinBox(group)), ("mask_slope_max", QDoubleSpinBox(group)),
                             ("mask_slots", ChoiceChecklist((), group)), ("mask_codes", CodeChecklist(group)),
                             ("mask_zones", ChoiceChecklist((), group)),
                             ("mask_polygon", PolygonSummary(group)),
                             ("mask_invert", QCheckBox("Invert mask", group))):
            key = f"{family}.{name}"
            setting = controller.setting(name)
            widget.setObjectName(key)
            if setting.tooltip:
                widget.setToolTip(setting.tooltip)
            if not isinstance(widget, QCheckBox):
                form.addWidget(QLabel(setting.label, group))
            form.addWidget(widget)
            self.binder.bind(widget, key)
            if name == "mask_polygon":
                # Draw and Clear (row 1.7) under the polygon's state.
                for cid in (f"{family}.mask_polygon_draw", f"{family}.mask_polygon_clear"):
                    _controller, command = self.controllers.registry.command(cid)
                    button = QPushButton(command.label, group)
                    button.setObjectName(cid)
                    self.binder.bind_command(button, cid)
                    form.addWidget(button)
        return group

    def _presets_setting_changed(self, family, name):
        if name == "presets":
            if self._build_presets_group(family):
                self._sync_mask_box()

    def _build_presets_group(self, family):
        if family in self.preset_groups or not self.controllers.presets.names(family):
            return False
        controller = getattr(self.controllers, family)
        setting = controller.setting("preset")
        group = QGroupBox("Brush presets", self._presets_parent)
        group.setObjectName(f"presetsGroup_{family}")
        form = QFormLayout(group)
        combo = QComboBox(group)
        key = f"{family}.preset"
        combo.setObjectName(key)
        combo.setToolTip(setting.tooltip)
        form.addRow(setting.label, combo)
        self.binder.bind(combo, key)
        layout = self._presets_layout
        layout.insertWidget(layout.indexOf(self.mask_groups[family]), group)
        self.preset_groups[family] = group
        group.setVisible(False)
        return True

    def _height_group(self, title, name, keys, commands, parent):
        """A group of height settings and command buttons (Phase 8 X1)."""
        group = QGroupBox(title, parent)
        group.setObjectName(name)
        form = QFormLayout(group)
        for key in keys:
            setting = self.controllers.height.setting(key.split(".", 1)[1])
            if setting.type is bool:
                control = QCheckBox(setting.label, group)
            elif setting.choices is not None:
                control = QComboBox(group)
            elif setting.type is int:
                control = QSpinBox(group)
            else:
                control = QDoubleSpinBox(group)
                control.setDecimals(setting.decimals or 3)
            control.setObjectName(key)
            if setting.tooltip:
                control.setToolTip(setting.tooltip)
            form.addRow("" if setting.type is bool else setting.label, control)
            self.binder.bind(control, key)
            self.height_controls[key] = control
        for cid in commands:
            _controller, command = self.controllers.registry.command(cid)
            button = QPushButton(command.label, group)
            button.setObjectName(cid)
            self.binder.bind_command(button, cid)
            form.addRow(button)
            self.height_controls[cid] = button
        return group

    def _build_height_extras(self, layout, parent):
        """Terrace's settings and Re-roll, Flatten's source, Lower's water
        stop and Round heights (Phase 8 X1), shown with their tools."""
        self.height_controls = {}
        self.terrace_box = self._height_group(
            "Terrace", "terraceGroup", ("height.terrace_step", "height.terrace_jitter", "height.terrace_corner",
                                        "height.terrace_seed"), ("height.terrace_reroll",), parent)
        self.flatten_box = self._height_group("Flatten", "flattenGroup", ("height.flatten_source",), (), parent)
        self.lower_box = self._height_group("Lower", "lowerGroup", ("height.lower_water",), (), parent)
        self.round_box = self._height_group("Round heights", "roundGroup", ("height.round_step", "height.round_scope"),
                                            ("height.round",), parent)
        for box in (self.terrace_box, self.flatten_box, self.lower_box, self.round_box):
            layout.addWidget(box)
        # The brush image (X7) group is built when the first image loads
        # (M5's lazy-widget rule): no hidden widget before then.
        self.tip_box = None
        self._extras_layout, self._parent_body = layout, parent
        self._links.connect(self.controllers.height.changed, self._height_setting_changed)
        self._build_tip_box()        # an image loaded before this dock was built (a shell switch)

    def _height_setting_changed(self, name):
        if name == "tip" and self._build_tip_box():
            self._sync_height_extras()

    def _build_tip_box(self):
        if self.tip_box is not None or self.controllers.height.tip is None:
            return False
        self.tip_box = self._height_group("Brush image", "brushImageGroup", TIP_KEYS, (), self._parent_body)
        layout = self._extras_layout
        layout.insertWidget(layout.indexOf(self.round_box) + 1, self.tip_box)
        return True

    def _sync_height_extras(self):
        from ..controllers.terrain import HEIGHT_TOOLS
        tool = self.tool
        self.terrace_box.setVisible(tool == "Terrace")
        self.flatten_box.setVisible(tool == "Flatten")
        self.lower_box.setVisible(tool in ("Lower", "Raise"))
        self.round_box.setVisible(tool in (*HEIGHT_TOOLS, "Ramp", "Plateau"))
        if self.tip_box is not None:
            self.tip_box.setVisible(tool in HEIGHT_TOOLS)

    def _sync_mask_box(self):
        from ..controllers.terrain import family_of
        tool = self.tool
        shown = "height" if tool in ("Ramp", "Plateau", STAMP_TOOL) else family_of(tool)
        for family, group in self.mask_groups.items():
            group.setVisible(family == shown)
        for family, group in getattr(self, "preset_groups", {}).items():
            group.setVisible(family == family_of(tool))

    def _on_shape_setting_changed(self, name: str) -> None:
        if name == "stamp_shape":
            self._sync_shape_form()

    def _sync_shape_form(self) -> None:
        # Ramp, Plateau, Protect and the polygon fills (X2): the shape tool
        # the views route, so a fill shows only Apply and Cancel. Measure is
        # not a shape tool: its widgets follow the session tool.
        tool = self.controllers.shape.tool()
        self.shape_box.setVisible(tool is not None)
        self.measure_clear.setVisible(self.tool == "Measure")
        self.measure_segments.setVisible(self.tool == "Measure")
        for button in self.shape_buttons.values():
            button.setVisible(tool != STAMP_TOOL)
        for key, control in self.shape_controls.items():
            ramp = key.startswith(("shape.ramp_", "shape.keep_walkable"))
            plateau = key.startswith("shape.plateau_")
            shown = ((not ramp or tool == "Ramp") and (not plateau or tool == "Plateau")
                     and tool in ("Ramp", "Plateau"))   # Protect and the fills have only the polygon
            if key.startswith("shape.stamp_"):
                shown = not self.controllers.shape.applicability(key.removeprefix("shape.")).hidden
            control.setVisible(shown)
            label = self._shape_form.labelForField(control)
            if label is not None:
                label.setVisible(shown)

    def _tool_clicked(self, button):
        self.controller.set("tool", button.text(), force=True)

    def _brush_setting_changed(self, key):
        if key in self._brush_setting_keys[self.sender()]:
            if key == "mode":
                self._sync_shape_form()     # Polygon mode shows Apply and Cancel (X2)
            self.changed.emit()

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
        self._sync_shape_form()
        self._sync_path_box()
        self._sync_mask_box()
        self._sync_height_extras()
        for control, tool in ((self.texture_mode, "Paint texture"), (self.passability_mode, "Paint passability")):
            control.setVisible(self.tool == tool)
            self._brush_form.labelForField(control).setVisible(self.tool == tool)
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


# The Properties fields the ± mode (X3, P8-D10 c) adds to each object's own value.
RELATIVE_KEYS = ("x", "y", "z", "angle_x", "angle_y", "angle_z", "vertical_offset", "health", "enable_level")
RELATIVE_PREFIX = "± "
PRIMARY_POSITION_HELP = "Editing primary X or Y translates the whole selection by the difference."
OFFSET_POSITION_HELP = "Entries add to each object's own value."


class ObjectPropertiesMixin:
    """Shared field editor and frozen-draft contract for both shells."""
    move_requested = Signal(int, float, float, object)
    heading_requested = Signal(int, float)

    def __init__(self, parent: QWidget | None = None, controllers: "Controllers | None" = None,
                 binder: "Binder | _BindingScope | None" = None, *, modern: bool = False) -> None:
        from ..object_fields import FIELDS
        self.controllers, self.binder = dock_context(parent, controllers, binder)
        self.binder = self.binder.scope(self)
        self.binder.register_editor("objects.properties", self, prepare=self.prepare_pending)
        self.controller = self.controllers.objects
        self._links = Links()
        self._loading = False
        self._generation = 0
        self._drafts, self._baselines, self._draft_generations = {}, {}, {}
        self._draft_modes = {}          # key -> the ± mode a draft was typed in
        self._pending, self._pending_meta = {}, {}
        self._displayed_target = self.controller.prepared_target()
        self.objectid = None
        self._modern_properties: bool = modern
        body = QWidget(); form = QFormLayout(body)
        # The ± mode (X3): one checkbox per Properties surface, above the fields.
        self.relative = QCheckBox("Edit by offset" if modern else self.controller.setting("relative_edit").label, body)
        self.relative.setObjectName("objects.relative_edit")
        self.relative.setToolTip(OFFSET_POSITION_HELP if modern else self.controller.setting("relative_edit").tooltip)
        if not modern:
            form.addRow(self.relative)
        self.binder.bind(self.relative, "objects.relative_edit")
        self._links.connect(self.controller.changed, self._setting_changed)
        # A click on the box takes the focus (the field's editingFinished)
        # before the box toggles: the commit waits until the focus leaves the
        # box, so a draft typed in the old mode is dropped by the mode change.
        self._links.connect(QApplication.instance().focusChanged, self._focus_changed)
        # A commit deferred that way is dropped, never applied, once the
        # document changes under the dock (undo, redo, revert, open...).
        self._deferred = False
        session = self.controller.session
        if hasattr(session, "document_edited"):
            self._links.connect(session.document_edited, self._document_edited)
            self._links.connect(session.document_replaced, self._document_replaced)
        self.identity, self.type_name, self.team = QLabel(), QLabel(), QLabel()
        form.addRow("Instance ID" if modern else "objectid", self.identity)
        form.addRow("Type", self.type_name)
        self.editors = {}
        self._field_contexts = {}
        self._build_position_fields(form)
        for field in FIELDS:
            if field.kind in ("bool", "bit"):
                widget = QCheckBox(body)
            elif field.kind == "owner":
                widget = QComboBox(body)
                widget.addItems([f"Owner {i}" for i in range(12)])
            elif field.kind == "choice":
                widget = QComboBox(body)   # filled per selection from field_choices
            elif field.kind == "text":
                widget = QLineEdit(body)
            else:
                widget = self._spin(body)
            self.editors[field.key] = widget
            widget.setObjectName("objects."+field.key)
            form.addRow(field.label, widget)
            self._connect_editor(field.key, widget)
        self.heading = self.editors["angle_z"]
        self.heading.setSuffix(" deg")
        form.addRow("Team entry", self.team)
        self._set_properties_body(body)
        self.configure(None, {}, False)

    def _build_position_fields(self, form: QFormLayout) -> None:
        body: QWidget = form.parentWidget()
        position_form: QFormLayout = form
        if self._modern_properties:
            position: QGroupBox = QGroupBox("Position · world units", body)
            position.setObjectName("objectPosition")
            position_form = QFormLayout(position)
            position_form.setSpacing(PANEL_LABEL_HELP_GAP_PX)
            self.position_help: QLabel = QLabel(position)
            self.position_help.setWordWrap(True)
            self.position_help.setProperty("role", "muted")
            position_form.addRow(self.position_help)
            position_form.addRow(self.relative)
            form.addRow(position)
        for axis in "xyz":
            widget: QDoubleSpinBox = self._spin(body)
            setattr(self, axis, widget)
            position_form.addRow(axis.upper() if self._modern_properties else axis, widget)
            self._connect_editor(axis, widget)
        if self._modern_properties:
            self.terrain_z: QLabel = QLabel("Follows terrain", body)
            self.terrain_z.setObjectName("terrainFollowingZ")
            position_form.addRow("Z", self.terrain_z)
            self._position_form: QFormLayout = position_form

    def _sync_position_presentation(self, *, relative: bool, space: bool) -> None:
        self.position_help.setText(OFFSET_POSITION_HELP if relative else PRIMARY_POSITION_HELP)
        has_editable_z: bool = space or relative
        self._position_form.setRowVisible(self.z, has_editable_z)
        self._position_form.setRowVisible(self.terrain_z, not has_editable_z)
        for axis, widget in zip("XYZ", (self.x, self.y, self.z)):
            label: QLabel = self._position_form.labelForField(widget)
            caption: str = f"{axis} offset" if relative else f"Primary {axis}"
            label.setText(caption)
            widget.setAccessibleName(caption)

    @staticmethod
    def _spin(parent):
        widget = QDoubleSpinBox(parent)
        widget.setDecimals(4); widget.setRange(-1e8, 1e8); widget.setKeyboardTracking(False)
        return widget

    def _connect_editor(self, key, widget):
        self._field_contexts[key] = widget
        widget.setProperty("objectField", key)
        if isinstance(widget, QDoubleSpinBox):
            widget.lineEdit().setProperty("objectField", key)
            self._links.connect(widget.lineEdit().textChanged, self._editor_changed)
            self._links.connect(widget.valueChanged, self._editor_changed)
            self._links.connect(widget.editingFinished, self._commit_editors)
        elif isinstance(widget, QLineEdit):
            # Typed text is a draft until the edit is left, like a spin's.
            self._links.connect(widget.textEdited, self._editor_changed)
            self._links.connect(widget.editingFinished, self._commit_editors)
        else:
            signal = widget.checkStateChanged if isinstance(widget, QCheckBox) else widget.currentIndexChanged
            self._links.connect(signal, self._editor_changed)

    def _editor_changed(self, *_):
        key = self.sender().property("objectField")
        widget = self._field_contexts[key]
        if isinstance(widget, QCheckBox) and widget.checkState() == Qt.PartiallyChecked:
            return
        self._capture(key)
        if not isinstance(widget, (QDoubleSpinBox, QLineEdit)):
            self._commit_editors()

    def _relative_mode(self):
        return bool(self.controller.get("relative_edit"))

    def _capture(self, key):
        if self._loading or key in self._drafts or not self._field_contexts[key].isEnabled(): return
        target = self._displayed_target
        if not target.objectids: return
        doc = self.controller.session.map_document
        if id(doc) != target.document_id: return
        relative = self._relative_mode() and key in RELATIVE_KEYS
        try:
            obj = doc.object(target.objectids[-1])
            if key in ("x", "y", "z"):
                baseline = (0., 0., 0.) if relative else obj.position
            else:
                baseline = 0. if relative else doc.field_values(target.objectids, key)
        except Exception as exc:
            self._refuse_primary(error_message(exc))
            return
        for token, (names, frozen) in tuple(self._pending_meta.items()):
            if key in names and frozen == target:
                self._pending.pop(token,None); self._pending_meta.pop(token,None)
        self._drafts[key] = target
        self._draft_generations[key] = self._generation
        self._baselines[key] = baseline
        self._draft_modes[key] = relative

    def _refuse_primary(self, reason):
        from ..object_fields import PreparedTarget
        self._displayed_target = PreparedTarget(id(self.controller.session.map_document), ())
        self.invalidate_drafts()
        self._drafts.clear(); self._baselines.clear(); self._draft_generations.clear()
        self._draft_modes.clear()
        self._pending.clear(); self._pending_meta.clear()
        self.objectid = None
        self.identity.setText(reason)
        self.type_name.clear(); self.team.clear()
        for widget in self._field_contexts.values():
            widget.setEnabled(False)
            widget.setToolTip(reason)

    def invalidate_drafts(self):
        self._generation = getattr(self,"_generation",0) + 1

    def _setting_changed(self, name):
        """A change of the ± mode drops every draft and pending edit: a typed
        value never commits under the other mode (X3)."""
        if name != "relative_edit":
            return
        self._drop_drafts()

    def _document_edited(self, _kind, changed):
        """A draft whose commit waits for the focus to leave the ± box is
        dropped when the document changes first: applied afterwards it would
        write over the undone (or reverted) state and erase redo. A save is
        not a change."""
        if self._deferred and not getattr(changed, "saving", False):
            self._drop_drafts()

    def _document_replaced(self, _kind, _document):
        if self._deferred:
            self._drop_drafts()

    def _drop_drafts(self):
        self._deferred = False
        self.invalidate_drafts()
        self._drafts.clear(); self._baselines.clear(); self._draft_generations.clear()
        self._draft_modes.clear()
        self._pending.clear(); self._pending_meta.clear()
        self.refresh_values()

    def release(self):
        self.invalidate_drafts()
        for name in ("_links","binder"):
            resource = getattr(self,name,None)
            if resource is not None: resource.release()

    def _pending_for_display(self, key):
        return any(key in names and target == self._displayed_target for names,target in self._pending_meta.values())

    def configure(self, obj, names, editable, *, move_enabled=True, space=False):
        from ..object_fields import FIELDS, MIXED, PreparedTarget
        ids = self.controller.selected_ids()
        doc = self.controller.session.map_document
        self._displayed_target = PreparedTarget(id(doc), ())
        self.objectid = None
        self.identity.clear(); self.type_name.clear(); self.team.clear()
        try:
            primary_id = ids[-1] if ids else None
            selection = self.controller.session.selection
            if doc is not None and selection and selection[-1] not in doc.object_occurrences():
                primary_id = selection[-1]
            primary = doc.object(primary_id) if doc is not None and primary_id is not None else obj
        except Exception as exc:
            self._refuse_primary(error_message(exc))
            return
        self.objectid = primary.objectid if primary is not None and len(ids) <= 1 else None
        if self._modern_properties and primary is not None:
            self.identity.setText(str(primary.objectid))
        else:
            self.identity.setText(str(self.objectid) if self.objectid is not None else f"{len(ids)} objects" if ids else "Select one object")
        self.type_name.setText(names.get(primary.type_crc, f"0x{primary.type_crc:08X}") if primary else "")
        self.team.setText(("Yes" if primary.has_team_entry else "No") if primary else "")
        self._displayed_target = self.controller.prepared_target()
        relative = self._relative_mode()
        self._loading = True
        try:
            if self._modern_properties:
                self._sync_position_presentation(relative=relative, space=space)
            # Land z is editable in the ± mode only (P8-D10 c).
            z_editable = space or relative
            for axis, widget in zip("xyz", (self.x,self.y,self.z)):
                if axis in self._drafts or self._pending_for_display(axis): continue
                index = "xyz".index(axis)
                widget.setPrefix(RELATIVE_PREFIX if relative else "")
                widget.setValue(0 if relative else primary.position[index] if primary else 0)
                widget.setEnabled(primary is not None and editable and move_enabled and (axis != "z" or z_editable))
                widget.setToolTip("Land object z follows terrain" if axis == "z" and not z_editable else "")
            self.z.setReadOnly(not z_editable)
            self.z.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.UpDownArrows if z_editable
                                    else QDoubleSpinBox.ButtonSymbols.NoButtons)
            for field in FIELDS:
                key, widget = field.key, self.editors[field.key]
                if key in self._drafts or self._pending_for_display(key): continue
                enabled, reason, value = self.controller.field_state(key)
                if self._modern_properties and not enabled:
                    value = None
                if relative and key in RELATIVE_KEYS:
                    # Objects without a value are skipped, so the gate is the
                    # one of the objects with a value; the box shows the delta.
                    if not enabled:
                        enabled, reason = self.controller.relative_state(key)
                    widget.setEnabled(enabled and editable)
                    widget.setToolTip(reason)
                    widget.setPrefix(RELATIVE_PREFIX)
                    widget.lineEdit().setPlaceholderText("")
                    widget.setValue(0)
                    continue
                if isinstance(widget, QDoubleSpinBox):
                    widget.setPrefix("")
                widget.setEnabled(enabled and editable)
                widget.setToolTip(reason)
                if isinstance(widget, QDoubleSpinBox):
                    widget.lineEdit().setPlaceholderText("Mixed" if value is MIXED else "")
                    if value is MIXED or value is None: widget.clear()
                    else: widget.setValue(float(value))
                elif isinstance(widget, QCheckBox):
                    widget.setTristate(value is MIXED)
                    widget.setCheckState(Qt.PartiallyChecked if value is MIXED else Qt.Checked if value else Qt.Unchecked)
                elif isinstance(widget, QLineEdit):
                    widget.setPlaceholderText("Mixed" if value is MIXED else "")
                    widget.setText("" if value is MIXED or value is None else str(value))
                elif field.kind == "choice":
                    choices = self.controller.field_choices(key)
                    widget.clear()
                    for label, data in choices: widget.addItem(label, data)
                    widget.setCurrentIndex(next((i for i, (_, data) in enumerate(choices)
                                                 if value is not MIXED and value == data), -1))
                else:
                    catalogue = getattr(self.controller.provider,"xml",None)
                    factions = catalogue.factions if catalogue else []
                    for i in range(12): widget.setItemText(i, factions[i] if i < len(factions) else f"Owner {i}")
                    widget.setCurrentIndex(-1 if value is MIXED or value is None else int(value))
        finally:
            self._loading = False

    def refresh_values(self):
        host = self.controller.host
        if host is not None and hasattr(host, "_request_object_actions"): host._request_object_actions()

    def prepare_pending(self):
        from .bindings import PendingEdit, PendingInputError, read_pending
        from ..object_fields import MIXED
        self._deferred = False          # resolved here, committed or refused
        existing = list(self._pending.values())
        for edit in existing:
            try: edit.stage()
            except Exception as exc: raise PendingInputError(edit.widget,edit.key,error_message(exc)) from exc
        specs, positions = [], {}
        for key, target in tuple(self._drafts.items()):
            widget = getattr(self,key) if key in ("x","y","z") else self.editors[key]
            if self._draft_generations[key] != self._generation:
                self.controller.report("warning", "The pending editor was unmounted")
                raise PendingInputError(widget,"objects.properties","The pending editor was unmounted")
            baseline = self._baselines[key]
            relative = self._draft_modes.get(key, False)
            if relative != (self._relative_mode() and key in RELATIVE_KEYS):
                # Typed under the other mode: never committed (X3).
                self._drafts.pop(key,None); self._baselines.pop(key,None); self._draft_generations.pop(key,None)
                self._draft_modes.pop(key,None)
                continue
            previous = baseline["xyz".index(key)] if key in ("x","y","z") else baseline
            if isinstance(widget, QDoubleSpinBox):
                value = read_pending(widget,"objects.properties") if previous is MIXED else pending_value(widget,"objects.properties",previous)
            elif isinstance(widget, QCheckBox): value = widget.isChecked()
            elif isinstance(widget, QLineEdit): value = widget.text()
            else:
                data = widget.currentData()   # a choice combo carries its value; the owner combo its index
                value = widget.currentIndex() if data is None else data
            if values_equal(value, previous):
                self._drafts.pop(key,None); self._baselines.pop(key,None); self._draft_generations.pop(key,None)
                self._draft_modes.pop(key,None)
                continue
            if key in ("x","y"):
                if (target, relative) not in positions:
                    spec = dict(key="xy", target=target, widget=widget, names=[], baseline=baseline,
                                value=list(baseline[:2]), argument=[0.,0.], relative=relative)
                    positions[(target, relative)] = spec; specs.append(spec)
                spec = positions[(target, relative)]; index = "xy".index(key)
                spec["value"][index] = value; spec["argument"][index] = value-baseline[index]
                spec["names"].append(key)
            else:
                specs.append(dict(key=key,target=target,widget=widget,names=[key],value=value,argument=value,
                                  relative=relative))
        edits = existing
        for spec in specs:
            key, target, widget = spec["key"],spec["target"],spec["widget"]
            value = tuple(spec["value"]) if key == "xy" else spec["value"]
            argument = tuple(spec["argument"]) if key == "xy" else spec["argument"]
            generation = self._generation
            document = self.controller.session.map_document
            relative = spec["relative"]
            def stage(k=key,v=argument,t=target,g=generation,r=relative):
                if g != self._generation:
                    self.controller.report("warning", "The pending editor was unmounted")
                    raise ValueError("The pending editor was unmounted")
                if r:
                    return self.controller.offset_operations(k,v,target=t)
                return self.controller.property_operations(k,v,target=t)
            try: stage()
            except Exception as exc: raise PendingInputError(widget,"objects.properties",error_message(exc)) from exc
            token = object()
            def commit(k=key,v=argument,t=target,g=generation,token=token,r=relative):
                if g != self._generation:
                    self.controller.report("warning", "The pending editor was unmounted")
                    return False
                if not self.controller.validate_target(t): return False
                if r: accepted = self.controller.offset_field(k,v,target=t)
                elif k == "xy": accepted = self.controller.move_selection_by(*v,target=t)
                elif k == "z": accepted = self.controller.set_selection_z(v,target=t)
                else: accepted = self.controller.set_field(k,v,target=t)
                if accepted:
                    self._pending.pop(token,None); self._pending_meta.pop(token,None)
                    self.refresh_values()
                return accepted
            field = "object.position" if key == "xy" else "object.heading" if key == "angle_z" else "object."+key
            selector = (("objectid",target.objectids[0]),) if len(target.objectids) == 1 else (("objectids",target.objectids),)
            identity = PendingIdentity(document, field, selector)
            edit = PendingEdit(widget,"objects.properties",lambda: None,commit,identity,value,document,stage)
            self._pending[token] = edit
            self._pending_meta[token] = (tuple(spec["names"]),target)
            for name in spec["names"]:
                self._drafts.pop(name,None); self._baselines.pop(name,None); self._draft_generations.pop(name,None)
                self._draft_modes.pop(name,None)
            edits.append(edit)
        return edits

    def _focus_changed(self, old, _new):
        if old is self.relative and (self._drafts or self._pending):
            self._commit_editors()

    def _commit_editors(self, *_):
        if self._loading: return
        if QApplication.focusWidget() is self.relative:
            # Deferred to _focus_changed: the box may be about to toggle.
            self._deferred = bool(self._drafts or self._pending)
            return
        try:
            for edit in self.prepare_pending(): edit.commit()
        except Exception as exc:
            doc = self.controller.session.map_document
            valid_ids = {o.objectid for o in getattr(doc, "objects", ())}
            targets = [*self._drafts.values(),*(target for _,target in self._pending_meta.values())]
            if all(t.document_id == id(doc) and all(oid in valid_ids and self.controller.visible(oid) for oid in t.objectids)
                   for t in targets):
                self._drafts.clear(); self._baselines.clear(); self._draft_generations.clear()
                self._draft_modes.clear()
                self._pending.clear(); self._pending_meta.clear()
                self.refresh_values()
            self.controller.report("warning", str(exc))

    def _move(self): self._commit_editors()
    def _rotate(self): self._commit_editors()


class PropertiesDock(ObjectPropertiesMixin, QDockWidget):
    def __init__(self, parent=None, controllers=None, binder=None):
        QDockWidget.__init__(self, "Properties", parent)
        self.setObjectName("propertiesDock")
        ObjectPropertiesMixin.__init__(self, parent, controllers, binder)

    def _set_properties_body(self, body):
        # Legacy shows the Arrange group (X3) below the fields.
        from .arrange_group import ArrangeGroup
        holder = QWidget()
        layout = QVBoxLayout(holder)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(body)
        self.arrange_group = ArrangeGroup(self.controllers, self.binder, holder)
        layout.addWidget(self.arrange_group)
        layout.addStretch(1)
        self.setWidget(DockScroll(holder))


class PrefabsDock(QDockWidget):
    """Legacy's Prefabs dock (X5): the shared PrefabPanel, tabbed with the
    Place type dock."""

    def __init__(self, parent=None, controllers=None, binder=None):
        super().__init__("Prefabs", parent)
        self.setObjectName("prefabsDock")
        self.controllers, self.binder = dock_context(parent, controllers, binder)
        self.binder = self.binder.scope(self)
        from .prefab_panel import PrefabPanel
        self.panel = PrefabPanel(self.controllers.prefabs, self)
        self.binder.bind(self.panel, "prefabs.prefab")
        self.panel.bind_commands(self.binder)
        self.setWidget(self.panel)


class PlacementDock(QDockWidget):
    changed = Signal()
    LAZY_KEYS = FIELD_KEYS                       # reachable before their group exists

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
        self._body_layout = layout
        self.favourites_list = None      # built at the first favourite (X8)
        for widget in (self.search, self.types, self.cell_snap, self.spacing, self.notice):
            layout.addWidget(widget)
        for key, label, widget in (
            ("mode", "Mode", QComboBox(body)),
            ("select_shape", "Select shape", QComboBox(body)),
            ("random_angle", "Random Angle", QCheckBox("Random Angle",body)),
            ("scatter_rate", "Objects per second", QDoubleSpinBox(body)),
            ("scatter_radius", "Scatter radius", QDoubleSpinBox(body)),
            ("scatter_fill", "Fill", QComboBox(body))):
            widget.setObjectName("objects."+key)
            if not isinstance(widget,QCheckBox): layout.addWidget(QLabel(label,body))
            layout.addWidget(widget)
            self.binder.bind(widget,"objects."+key)
            setattr(self,key,widget)
        self.binder.register_editor("objects.add_list", self.types)
        for cid in ("objects.clear_add_list","objects.place_at_centre"):
            button=QPushButton(self.controllers.registry.command(cid)[1].label,body)
            button.setObjectName(cid);layout.addWidget(button)
            self.binder.bind_command(button,cid)
        self.spline_group = self._spline_controls(body)
        layout.addWidget(self.spline_group)
        self.density_group = self._density_controls(body)
        layout.addWidget(self.density_group)
        self.palette_group = self._palette_controls(body)
        layout.addWidget(self.palette_group)
        # The field group (M9) is built at the first Density choice (M5's
        # lazy-widget rule): no hidden widget before then.
        self.field_group = None
        self._build_field_group()          # the fill was chosen before this dock was built
        self._show_groups()
        self.setWidget(DockScroll(body))
        self.binder.bind(self.search, "objects.type_search")
        self.search.textChanged.connect(self._on_search_text_changed)
        self.binder.bind(self.cell_snap, "objects.cell_snap")
        self.binder.bind(self.spacing, "objects.spacing")
        self.binder.register_editor("objects.placement_type", self.types)
        self._links.connect(self.controller.changed, self._controller_changed)
        self._links.connect(self.controller.availability_changed, self._availability)
        self.types.currentIndexChanged.connect(self._type_chosen)
        favourites = self.controllers.favourites
        self._links.connect(favourites.library_changed, self._favourites_changed)
        self._links.connect(favourites.session.document_replaced, self._favourites_changed)
        self._links.connect(self.controller.types_changed, self._favourites_changed)
        self._availability()
        self._favourites_changed()

    def _favourites_changed(self, *_):
        """The pinned types of the shown map's kind (X8) under the type
        combo, built at the first favourite: a type nothing offers is a
        disabled row saying why (and stays in the file)."""
        favourites = self.controllers.favourites
        if self.favourites_list is None and not favourites.names():
            return
        rows = favourites.choices()
        if self.favourites_list is None:
            from PySide6.QtWidgets import QListWidget
            from .theme import apply_theme
            widget = self.favourites_list = QListWidget(self.widget())
            widget.setObjectName("favouritesList")
            widget.setMaximumHeight(120)
            widget.setToolTip("Favourite types: click one to place it")
            widget.itemClicked.connect(self._favourite_clicked)
            self._body_layout.insertWidget(self._body_layout.indexOf(self.types) + 1, widget)
            apply_theme(widget)
        widget = self.favourites_list
        widget.clear()
        from PySide6.QtWidgets import QListWidgetItem
        for row in rows:
            item = QListWidgetItem(row.label, widget)
            item.setData(Qt.UserRole, row.value if row.enabled else None)
            if not row.enabled:
                item.setFlags(item.flags() & ~Qt.ItemIsEnabled)
                item.setToolTip(row.reason)
        widget.setVisible(bool(rows))

    def _favourite_clicked(self, item):
        choice = item.data(Qt.UserRole)
        if choice is not None and item.flags() & Qt.ItemIsEnabled:
            self.controller.set("placement_type", choice)

    def _spline_controls(self, body):
        """The Spline mode's settings and commands (W3), shown while the
        mode is Spline."""
        from .scatter_editors import OptionalNumber
        height_range = self.controller.setting("spline_height").range
        group = QGroupBox("Spline", body)
        group.setObjectName("splineGroup")
        form = QVBoxLayout(group)
        for key, widget in (("spline_types", QComboBox(group)), ("spline_interval", QDoubleSpinBox(group)),
                            ("spline_jitter_along", QDoubleSpinBox(group)),
                            ("spline_jitter_across", QDoubleSpinBox(group)),
                            ("spline_heading", QComboBox(group)), ("spline_heading_offset", QDoubleSpinBox(group)),
                            ("spline_skip_occupied", QCheckBox("Skip occupied", group)),
                            ("spline_fixed_height", QCheckBox("Fixed height", group)),
                            ("spline_height", OptionalNumber("On", group, low=height_range[0],
                                                             high=height_range[1])),
                            ("spline_seed", QSpinBox(group))):
            widget.setObjectName("objects." + key)
            if not isinstance(widget, QCheckBox):
                form.addWidget(QLabel(self.controller.setting(key).label, group))
            form.addWidget(widget)
            self.binder.bind(widget, "objects." + key)
            setattr(self, key, widget)
        self._commands(group, form, ("objects.spline_edit", "objects.spline_reroll", "objects.spline_apply",
                                     "objects.spline_cancel", "objects.spline_detach"))
        return group

    def _commands(self, group, form, ids):
        for cid in ids:
            button = QPushButton(self.controllers.registry.command(cid)[1].label, group)
            button.setObjectName(cid)
            form.addWidget(button)
            self.binder.bind_command(button, cid)

    def _density_controls(self, body):
        """The Scatter mode's Density fill (W5): its settings, filters and
        commands, shown while the fill is Density."""
        from .scatter_editors import CodeChecklist, OptionalNumber
        group = QGroupBox("Density", body)
        group.setObjectName("densityGroup")
        form = QVBoxLayout(group)
        for key, widget in (("scatter_density", QDoubleSpinBox(group)), ("scatter_spacing", QDoubleSpinBox(group)),
                            ("scatter_random_heading", QCheckBox("Random heading", group)),
                            ("scatter_max_slope", QDoubleSpinBox(group)),
                            ("scatter_height_min", OptionalNumber("On", group)),
                            ("scatter_height_max", OptionalNumber("On", group)),
                            ("scatter_codes", CodeChecklist(group)),
                            ("scatter_skip_occupied", QCheckBox("Skip occupied", group)),
                            ("scatter_seed", QSpinBox(group))):
            widget.setObjectName("objects." + key)
            if not isinstance(widget, QCheckBox):
                form.addWidget(QLabel(self.controller.setting(key).label, group))
            form.addWidget(widget)
            self.binder.bind(widget, "objects." + key)
            setattr(self, key, widget)
        self._commands(group, form, ("objects.reroll_seed", "objects.reapply_scatter"))
        return group

    def _build_field_group(self):
        """The Density fill's "Field" rows (M9 Decision 4; verification criteria and 6 add
        theirs), after the Density group, once the fill has been chosen."""
        if self.field_group is not None or not self.controller.field_ready():
            return False
        body = self.density_group.parentWidget()
        from .controls import RowCaptions
        group = QGroupBox("Field", body)
        group.setObjectName("fieldGroup")
        form = QVBoxLayout(group)
        self.field_labels = {}
        for key, widget in (("scatter_shape", QComboBox(group)), ("scatter_ring_inner", QSpinBox(group)),
                            ("scatter_depth", QComboBox(group)), ("scatter_z_min", QDoubleSpinBox(group)),
                            ("scatter_z_max", QDoubleSpinBox(group)),
                            ("palette_load", QComboBox(group))):
            widget.setObjectName("objects." + key)
            label = QLabel(self.controller.setting(key).label, group)
            form.addWidget(label)
            form.addWidget(widget)
            self.binder.bind(widget, "objects." + key)
            setattr(self, key, widget)
            self.field_labels["objects." + key] = label
        self._commands(group, form, FIELD_COMMANDS)
        self.field_buttons = [group.findChild(QPushButton, cid) for cid in FIELD_COMMANDS]
        self.field_group = group
        layout = self._body_layout
        layout.insertWidget(layout.indexOf(self.density_group) + 1, group)
        from .theme import apply_theme
        apply_theme(group)
        # A HIDDEN row hides its caption; the box shows with the Density fill
        # while any of its rows shows.
        self._field_rows = RowCaptions(group, [(self.field_labels[key], getattr(self, key.split(".", 1)[1]))
                                               for key in self.field_labels], self._show_groups)
        self._field_rows.sync()
        return True

    def _palette_controls(self, body):
        """The weighted palette (W3 and W5), saved by name, shown in the
        Spline mode and the Scatter mode's Density fill."""
        from .palette_editor import PaletteEditor
        group = QGroupBox("Palette", body)
        group.setObjectName("paletteGroup")
        form = QVBoxLayout(group)
        self.palette_name = QLineEdit(group)
        self.palette_name.setObjectName("objects.palette_name")
        form.addWidget(QLabel(self.controller.setting("palette_name").label, group))
        form.addWidget(self.palette_name)
        self.binder.bind(self.palette_name, "objects.palette_name")
        self.palette_editor = PaletteEditor(self.controller, group)
        self.binder.register_editor("objects.palette", self.palette_editor)
        form.addWidget(self.palette_editor)
        self._commands(group, form, ("objects.palette_add", "objects.palette_remove", "objects.palette_clear"))
        return group

    def _show_groups(self):
        mode = self.controller.get("mode")
        density = mode == "Scatter" and self.controller.get("scatter_fill") == "Density"
        self.spline_group.setVisible(mode == "Spline")
        self.density_group.setVisible(density)
        self.palette_group.setVisible(mode == "Spline" or density)
        if self.field_group is not None and getattr(self, "_field_rows", None) is not None:
            # The rows decide the box; the field buttons only follow the shape.
            shaped = density and self.controller.get("scatter_shape") in ("Ring", "Polygon")
            for button in self.field_buttons:
                button.setVisible(shaped)
            self.field_group.setVisible(density and self._field_rows.shown())

    def release(self):
        palette = getattr(self, "palette_editor", None)
        if palette is not None:
            palette.release()
        for name in ("_links", "binder"):
            resource = getattr(self, name, None)
            if resource is not None:
                resource.release()

    def _controller_changed(self, name):
        if name == "scatter_fill":
            self._build_field_group()
        if name in ("mode", "scatter_fill", "scatter_shape"):
            self._show_groups()
        if name == "type_search":
            self.refresh()
        elif name == "placement_type":
            blocked = self.types.blockSignals(True)
            current = self.controller.get(name)
            self.types.setCurrentIndex(next((i for i in range(self.types.count()) if self.types.itemData(i) == current), -1))
            self.types.blockSignals(blocked)
            self.changed.emit()

    def _availability(self):
        self.types.setEnabled(self.controller.applicability("placement_type").enabled)

    def _type_chosen(self, *_):
        self.controller.set("placement_type", self.types.currentData())
        self.changed.emit()

    def _on_search_text_changed(self, _text: str) -> None:
        if self.provider is None or self.types.currentIndex() >= 0:
            return
        # The binding refreshes rows first. Only a search edit chooses a visible
        # replacement; passive refreshes keep a valid choice outside the filter.
        selected: int = next((i for i, row in enumerate(self._rows) if row[2]), -1)
        self.types.setCurrentIndex(selected)

    def refresh(self, *_: object) -> None:
        if self.provider is None:
            return  # construction has no catalogue yet; keep controller state
        self.controller.provider = self.provider
        self.controller._sync_placement_choice()
        previous: TemplateChoice | None = self.controller.get("placement_type")
        self.types.blockSignals(True)
        if self.provider is not None:
            self._replace_rows(self.controller.placement_choices())
            # A search may hide the controller's choice without invalidating it.
            selected: int = next((i for i, row in enumerate(self._rows) if row[1] == previous), -1)
            self.types.setCurrentIndex(selected)
        self.types.blockSignals(False)
        if self.controller.get("type_search").strip():
            disabled: bool = any(not self.provider.enabled(choice) for choice in self.provider.choices())
        else:
            disabled = any(not row[2] for row in self._rows)   # the rows are every choice
        self.notice.setText(IN_MAP_NOTICE if disabled else "")
        self.changed.emit()

    def _replace_rows(self, choices):
        """Make the type list show ``choices``, replacing only the rows that
        differ (a placement or its undo changes one type of a few thousand;
        a rebuild of the list cost about 10 ms)."""
        # An enabled row's tooltip names where its definition was read from
        # (QOL 3.11; kept on the catalogue, so no disk read); a disabled row's says why.
        origin = getattr(self.provider, "definition_source", None)
        rows = [(choice.label, choice.value, choice.enabled,
                 choice.reason if not choice.enabled
                 else (f"Defined by: {source}" if origin is not None and (source := origin(choice.value.name)) else ""))
                for choice in choices]
        shown = getattr(self, "_rows", None)
        if shown is None or len(shown) != self.types.count():
            shown = []
            self.types.clear()
        start, end = 0, 0
        limit = min(len(shown), len(rows))
        while start < limit and shown[start] == rows[start]:
            start += 1
        while end < limit - start and shown[-1 - end] == rows[-1 - end]:
            end += 1
        # Each block in one call: a row inserted or removed one at a time
        # cost about 5 ms on the native list of a few thousand (the combo
        # re-measures its contents per row), seconds of GUI thread when the
        # templates and then the XML catalogue replaced about 920 rows.
        removed = len(shown) - start - end
        if removed:
            self.types.model().removeRows(start, removed)
        items = []
        for label, value, enabled, tooltip in rows[start:len(rows) - end]:
            item = QStandardItem(label)                  # as QComboBox.insertItem(index, label, value) makes it
            item.setData(value, Qt.ItemDataRole.UserRole)
            if not enabled:
                item.setEnabled(False)
            if tooltip:
                item.setToolTip(tooltip)
            items.append(item)
        if items:
            self.types.model().invisibleRootItem().insertRows(start, items)
        self._rows = rows

    @property
    def choice(self):
        return self.types.currentData()
