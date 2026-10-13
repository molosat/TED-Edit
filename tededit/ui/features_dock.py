"""Decal Properties, Track/Current Control Point and AI Zone Parameters."""

import math

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDockWidget, QFormLayout,
    QGroupBox, QLabel, QLineEdit, QPushButton, QScrollArea, QSpinBox, QTabWidget,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..features import HINT_TOKENS, TOOLS, capability, connection_types
from .settings_dock import FloatSpin


class FeaturesDock(QDockWidget):
    selected = Signal(str, int, int)
    requested = Signal(str, str)
    zone_mode_changed = Signal(str)

    ZONE_MODES = ("paint_cells", "erase_cells", "connect", "set_centre")
    ZONE_SETTINGS = ("brush", "cell_radius", "connection_type", "preserve")

    BUTTONS = {
        "decals": {"Place decal": "add", "Move": "move", "Rotate": "rotate", "Scale": "scale",
                   "Apply fields": "set", "Delete decal": "delete"},
        "tracks": {"New track": "new_track", "Finish track": "finish_track",
                   "Cancel track": "cancel_track", "Set texture": "set_texture", "Add track": "add", "Add point": "add_point", "Move point": "move_point",
                   "Delete point": "delete_point", "Apply properties": "set", "Delete track": "delete",
                   "Apply point width": "set_point", "Apply track width": "set_width",
                   "Apply river passability": "apply_river_passability"},
        "zones": {"Add zone": "add", "Apply parameters": "set", "Add hint": "add_hint",
                  "Remove hint": "remove_hint", "Replace token": "replace_hint", "Delete zone": "delete",
                  "Apply hint value": "set_hint_value", "Paint cells": "paint_cells",
                  "Erase cells": "erase_cells", "Connect": "connect", "Set centre": "set_centre",
                  "Reset connections": "reset_connections", "Auto connect": "auto_connect", "Generate zones": "generate"},
    }

    def __init__(self, parent=None):
        super().__init__("Decals, Tracks and AI Zones", parent)
        self.setObjectName("featuresDock")
        self.model = None
        self.editable_land = False
        self._loading = False
        self.track_placement = False
        self.track_point_count = 0
        self.track_textures = ()
        self.selectors, self.controls, self.commands, self.notices = {}, {}, {}, {}
        self.tabs = QTabWidget()
        self.setWidget(self.tabs)
        for title, family in TOOLS.items():
            page = QWidget()
            layout = QVBoxLayout(page)
            selector = QComboBox()
            selector.setAccessibleName(title + " list")
            self.selectors[family] = selector
            layout.addWidget(selector)
            form = QFormLayout()
            layout.addLayout(form)
            self.controls[family] = {}
            self.commands[family] = {}
            if family == "decals":
                self._line(form, family, "position", "Position x, y, z")
                mode = QComboBox()
                mode.addItems([str(i) for i in range(14)])
                self._control(form, family, "render_mode", "Render Mode", mode)
                for key, label, low, high in (("scale_x", "Scale X", 1, 100),
                        ("scale_y", "Scale Y", 1, 100), ("angle", "Angle (degrees)", -1e12, 1e12),
                        ("intensity", "Intensity", .1, 1)):
                    self._spin(form, family, key, label, low, high)
                for key, label in (("column", "Picker column"), ("row", "Picker row")):
                    spin = QSpinBox()
                    spin.setRange(0, 3)  # pass14 §1, audited 16-slot atlas
                    self._control(form, family, key, label, spin)
                self._buttons(layout, family, ("Place decal", "Move", "Rotate", "Scale", "Apply fields", "Delete decal"))
            elif family == "tracks":
                texture = QComboBox()
                texture.setEditable(True)
                self._control(form, family, "texture", "Texture", texture)
                typ = QComboBox()
                typ.addItems(["Shoreline", "Road", "River"])
                self._control(form, family, "track_type", "Type", typ)
                self._spin(form, family, "segment_width", "Segment Width", 1, 100)
                ranges = {"u_scroll": (-1, 1), "v_scroll": (-1, 1), "opacity": (0, 1),
                    "start_opacity": (0, 1), "end_opacity": (0, 1), "edge1_opacity": (0, 1),
                    "edge2_opacity": (0, 1), "u_stretch": (0, 1000), "z_adjust": (0, 1000)}
                for key, bounds in ranges.items():
                    self._spin(form, family, key, key.replace("_", " ").title(), *bounds)
                for key in ("clamp_u", "clamp_v"):
                    combo = QComboBox()
                    combo.addItems(["Off", "On"])
                    self._control(form, family, key, key.replace("_", " ").title(), combo)
                self._line(form, family, "counts", "Points / Display flags / Spacing")
                group = QGroupBox("Current Control Point")
                point_form = QFormLayout(group)
                self.point_selector = QComboBox()
                self.point_selector.setAccessibleName("Current control point")
                point_form.addRow("Point", self.point_selector)
                self._line(point_form, family, "point_position", "Position x, y, z")
                self._spin(point_form, family, "point_width", "Width", -2e40, 2e40)
                self._spin(point_form, family, "track_width", "Track Width (delta to all points)", -2e40, 2e40)
                layout.addWidget(group)
                self._buttons(layout, family, tuple(self.BUTTONS[family]))
                self.point_selector.currentIndexChanged.connect(self._point_changed)
                self.point_selector.activated.connect(self._point_changed)
            else:
                preserve = QCheckBox("Preserve existing zones")
                preserve.setChecked(True)
                self._control(form, family, "preserve", "", preserve)
                brush = QComboBox()
                brush.addItems(["Circle", "Square"])
                self._control(form, family, "brush", "Brush", brush)
                radius = QSpinBox()
                radius.setRange(0, 10)
                self._control(form, family, "cell_radius", "Cell radius", radius)
                connection = QComboBox()
                try:
                    connection.addItems(list(connection_types().values()))
                except (ImportError, RuntimeError):
                    pass  # A missing kernel still permits opening the editor.
                self._control(form, family, "connection_type", "Connection type", connection)
                self._line(form, family, "name", "Current Zone Name")
                self._line(form, family, "centre", "Current Zone Center Point")
                self._line(form, family, "identity", "Zone ID")
                self._line(form, family, "connections", "Current Zone Connections")
                self._line(form, family, "counts", "Cells / Hint count")
                self.hints = QTableWidget(0, 2)
                self.hints.setHorizontalHeaderLabels(["Hint Token", "Hint Value"])
                self.hints.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
                self.hints.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
                layout.addWidget(self.hints)
                token = QComboBox()
                token.addItems(HINT_TOKENS)
                self._control(form, family, "token", "Hint Token", token)
                self._spin(form, family, "value", "Hint Value", -2e40, 2e40)
                self.hints.currentCellChanged.connect(self._hint_changed)
                self.hints.cellClicked.connect(lambda *_: self.selected.emit(
                    "zones", self.selectors["zones"].currentIndex(), -1))
                self._buttons(layout, family, tuple(self.BUTTONS[family]))
            notice = QLabel()
            notice.setWordWrap(True)
            self.notices[family] = notice
            layout.addWidget(notice)
            layout.addStretch()
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(page)
            self.tabs.addTab(scroll, {"decals": "Decal Properties", "tracks": "Track", "zones": "AI Zone Parameters"}[family])
            selector.currentIndexChanged.connect(lambda _index, f=family: self._changed(f))
            selector.activated.connect(lambda _index, f=family: self._changed(f))
        self.configure(None)

    def _control(self, form, family, key, label, control):
        control.setObjectName(f"{family}.{key}")
        self.controls[family][key] = control
        form.addRow(label, control)
        return control

    def _line(self, form, family, key, label):
        line = QLineEdit()
        line.setReadOnly(True)
        return self._control(form, family, key, label, line)

    def _spin(self, form, family, key, label, low, high):
        spin = FloatSpin()
        spin.setRange(low, high)
        return self._control(form, family, key, label, spin)

    def _buttons(self, layout, family, labels):
        for label in labels:
            button = QPushButton(label)
            self.commands[family][label] = button
            command = self.BUTTONS[family][label]
            if family == "zones" and command in self.ZONE_MODES:
                button.setCheckable(True)
                button.toggled.connect(lambda checked, c=command: self._zone_mode_toggled(c, checked))
            else:
                button.clicked.connect(lambda _checked=False, f=family, c=command: self._request(f, c))
            layout.addWidget(button)

    def _zone_mode_toggled(self, command, checked):
        if checked:
            for label, button in self.commands["zones"].items():
                if self.BUTTONS["zones"][label] in self.ZONE_MODES and self.BUTTONS["zones"][label] != command:
                    button.blockSignals(True)
                    button.setChecked(False)
                    button.blockSignals(False)
        self.zone_mode_changed.emit(command if checked else "")

    def clear_zone_mode(self):
        for label, button in self.commands["zones"].items():
            if self.BUTTONS["zones"][label] in self.ZONE_MODES:
                button.setChecked(False)

    def _request(self, family, command):
        if not self._loading:
            self.requested.emit(family, command)

    def decal_settings(self):
        c = self.controls["decals"]
        return dict(render_mode=c["render_mode"].currentIndex(), angle=math.radians(c["angle"].value()),
                    scale=(c["scale_x"].value(), c["scale_y"].value()), intensity=c["intensity"].value(),
                    picker=(c["column"].value(), c["row"].value()))

    def _gates(self, family):
        kind = self.model.kind if self.model else "unknown"
        index = self.selectors[family].currentIndex()
        available = self.model is not None and family not in self.model.errors
        records = getattr(self.model, family, None)
        available = available and records is not None
        for label, control in self.commands[family].items():
            command = self.BUTTONS[family][label]
            gate = capability(family, kind, "new_track" if command in ("finish_track", "cancel_track") else command)
            selected = index >= 0 or (family == "decals" and command == "add")
            if family == "tracks" and command == "apply_river_passability":
                selected = (selected and index < len(records or ())
                            and dict(records[index].properties).get("track_type") == 2)
                available_land = (self.editable_land and kind == "land" and self.model.heights is not None
                                  and self.model.passability is not None)
                control.setEnabled(available and selected and available_land and gate.enabled)
                control.setToolTip(gate.reason or "River tracks only; marks cells under the river as Water")
                continue
            if family == "tracks" and command in ("new_track", "finish_track", "cancel_track"):
                selected = command == "new_track" or self.track_placement
                if command == "finish_track":
                    selected = selected and self.track_point_count >= 3
            if family == "zones" and command == "generate":
                selected = self.editable_land and kind == "land"
            if family == "zones" and command in ("reset_connections", "auto_connect"):
                selected = bool(records)
            if family == "tracks" and command in ("move_point", "delete_point", "set_point", "set_width"):
                selected = selected and self.point_selector.currentIndex() >= 0
            if family == "zones" and command in ("remove_hint", "replace_hint", "set_hint_value"):
                selected = selected and self.hints.currentRow() >= 0
            control.setEnabled(available and selected and (gate.enabled or command == "cancel_track"))
            reason = "" if command == "cancel_track" else gate.reason
            if not reason and not selected:
                reason = "Place at least three points" if command == "finish_track" else "Select a record"
            control.setToolTip(reason)
            if control.isCheckable() and not control.isEnabled():
                control.setChecked(False)
        for key, control in self.controls[family].items():
            command = "set"
            if family == "decals":
                command = "move" if key == "position" else "add"
            elif family == "tracks":
                command = {"texture": "set_texture", "point_position": "move_point", "point_width": "set_point", "track_width": "set_width"}.get(key, "set")
            elif family == "zones" and key == "preserve":
                command = "generate"
            elif key == "token":
                command = "add_hint"
            elif key == "value":
                command = "set_hint_value"
            elif key in ("brush", "cell_radius"):
                command = "paint_cells"
            elif key == "connection_type":
                command = "connect"
            gate = capability(family, kind, command)
            if family == "decals" and command == "add" and not gate.enabled:
                # Existing property edits can outlive placement authorization.
                gate = capability(family, kind, "set")
                if index < 0:
                    gate = capability(family, kind, "add")
            readonly = ((family == "tracks" and key in ("counts",)) or
                        (family == "zones" and key in ("centre", "identity", "connections", "counts")))
            enabled = available and gate.enabled and not readonly and (index >= 0 or family == "decals")
            if family == "zones" and key == "preserve":
                enabled = available and self.editable_land and kind == "land" and gate.enabled
            elif family == "tracks" and key in ("point_position", "point_width"):
                enabled = available and index >= 0 and capability(family, kind, "add_point").enabled
            elif family == "tracks" and key == "track_width":
                enabled = enabled and self.point_selector.currentIndex() >= 0
            control.setEnabled(enabled)
            control.setToolTip(f"Kernel lacks the operation for {key}" if readonly else gate.reason)
            if isinstance(control, QLineEdit):
                control.setReadOnly(not enabled)
        if family == "tracks":
            self.commands[family]["Add track"].setToolTip(
                capability(family, kind, "add").reason or "Append a copy of the selected complete track record")
        if family == "decals":
            for key in ("render_mode", "angle", "scale_x", "scale_y", "intensity", "column", "row"):
                gate = capability(family, kind, "set")
                if self.controls[family][key].isEnabled():
                    self.controls[family][key].setToolTip("Current placement settings. " + gate.reason)

    def set_track_placement(self, active, count):
        self.track_placement, self.track_point_count = active, count
        self._gates("tracks")

    def set_track_textures(self, names):
        self.track_textures = tuple(names)
        self._refresh_track_textures()

    def _refresh_track_textures(self):
        combo = self.controls["tracks"]["texture"]
        current = combo.currentText()
        names = list(self.track_textures) + [t.texture for t in getattr(self.model, "tracks", None) or ()]
        unique = {}
        for name in names:
            unique.setdefault(name.casefold(), name)
        combo.clear()
        combo.addItems(sorted(unique.values(), key=str.casefold))
        combo.setEditText(current)

    def configure(self, model, *, editable_land=False):
        self.model = model
        self.editable_land = editable_land
        self._refresh_track_textures()
        for family, selector in self.selectors.items():
            selected = selector.currentIndex()
            selector.blockSignals(True)
            selector.clear()
            records = getattr(model, family, None) or ()
            for i, record in enumerate(records):
                label = record.name if family == "zones" else record.texture if family == "tracks" else "Decal"
                selector.addItem(f"{i}: {label or '(unnamed)'}")
            selector.setCurrentIndex(min(max(0, selected), len(records)-1))
            selector.setEnabled(bool(records))
            selector.blockSignals(False)
            reason = capability(family, model.kind if model else "unknown").reason
            error = model.errors.get(family, "") if model else "Open a map"
            self.notices[family].setText((error + "\n" if error else "") + reason)
            selector.setToolTip(error)
            self._load(family)

    def _set(self, family, key, value):
        control = self.controls[family][key]
        if isinstance(control, QLineEdit):
            control.setText("" if value is None else str(value))
        elif isinstance(control, QComboBox) and control.isEditable():
            control.setEditText("" if value is None else str(value))
        elif isinstance(control, QComboBox):
            control.setCurrentIndex(-1 if value is None else int(value))
        else:
            control.setValue(value if value is not None and math.isfinite(value) else 0.)

    def _load(self, family):
        self._loading = True
        try:
            self._load_values(family)
        finally:
            self._loading = False
            self._gates(family)
            if family == "decals":
                records = getattr(self.model, family, None) or ()
                index = self.selectors[family].currentIndex()
                if 0 <= index < len(records) and records[index].picker is not None:
                    for key in ("column", "row"):
                        control = self.controls[family][key]
                        control.setToolTip(control.toolTip() +
                            f"\nStored cell: {records[index].picker}; authoring clamps to 0..3")

    def _load_values(self, family):
        records = getattr(self.model, family, None) or ()
        index = self.selectors[family].currentIndex()
        record = records[index] if 0 <= index < len(records) else None
        for key, control in self.controls[family].items():
            if family == "zones" and key in self.ZONE_SETTINGS:
                continue
            if isinstance(control, QLineEdit):
                control.clear()
            elif isinstance(control, QComboBox):
                control.setCurrentIndex(-1)
            else:
                control.setValue(0)
        if family == "tracks":
            self.point_selector.blockSignals(True)
            old = self.point_selector.currentIndex()
            self.point_selector.clear()
            if record:
                self.point_selector.addItems([str(i) for i in range(len(record.points))])
            self.point_selector.setCurrentIndex(min(max(0, old), self.point_selector.count()-1))
            self.point_selector.setEnabled(bool(record and record.points))
            self.point_selector.blockSignals(False)
        if family == "zones":
            self.hints.setRowCount(0)
        if record is None:
            if family == "decals":
                for key, value in (("render_mode", 0), ("scale_x", 10), ("scale_y", 10), ("intensity", 1)):
                    self._set(family, key, value)
            if family == "zones":
                self.controls[family]["token"].setCurrentIndex(0)
            return
        if family == "decals":
            for key, value in (("position", record.position), ("render_mode", record.render_mode),
                    ("angle", None if record.angle is None else math.degrees(record.angle)),
                    ("intensity", record.intensity)):
                self._set(family, key, value)
            if record.scale:
                for key, value in zip(("scale_x", "scale_y"), record.scale):
                    self._set(family, key, value)
            if record.picker:
                for key, value in zip(("column", "row"), record.picker):
                    self._set(family, key, value)
        elif family == "tracks":
            props = dict(record.properties)
            self._set(family, "texture", record.texture)
            self._set(family, "counts", f"{len(record.points)} / {props['display_flags']} / {props['spacing']}")
            for key in self.controls[family]:
                if key in props:
                    self._set(family, key, props[key])
            self._point_changed(emit=False)
        else:
            for key, value in (("name", record.name), ("centre", record.centre),
                    ("identity", record.zone_id), ("connections", record.connections),
                    ("counts", f"{len(record.cells)} / {record.hint_count}")):
                self._set(family, key, value)
            self.hints.setRowCount(len(record.hints))
            for row, hint in enumerate(record.hints):
                for column, value in enumerate(hint):
                    self.hints.setItem(row, column, QTableWidgetItem(str(value)))
            if record.hints:
                self.hints.setCurrentCell(0, 0)
                self._hint_changed(0)

    def _changed(self, family):
        self._load(family)
        index = self.selectors[family].currentIndex()
        if index >= 0:
            self.selected.emit(family, index, self.point_selector.currentIndex() if family == "tracks" else -1)

    def _point_changed(self, *_, emit=True):
        tracks = getattr(self.model, "tracks", None) or ()
        index, point = self.selectors["tracks"].currentIndex(), self.point_selector.currentIndex()
        if 0 <= index < len(tracks) and 0 <= point < len(tracks[index].points):
            track = tracks[index]
            self._set("tracks", "point_position", track.points[point])
            width = track.widths[point] if point < len(track.widths) else None
            self._set("tracks", "point_width", width)
            self._set("tracks", "track_width", width)
            if emit:
                self.selected.emit("tracks", index, point)
        elif 0 <= index < len(tracks):
            self._set("tracks", "point_position", (0., 0., 0.))
            self._set("tracks", "point_width", 10.)
        if not self._loading:
            self._gates("tracks")

    def _hint_changed(self, row, *_):
        zones = getattr(self.model, "zones", None) or ()
        index = self.selectors["zones"].currentIndex()
        if 0 <= index < len(zones) and 0 <= row < len(zones[index].hints):
            token, value = zones[index].hints[row]
            combo = self.controls["zones"]["token"]
            combo.setCurrentIndex(combo.findText(token))
            self._set("zones", "value", value)
        if not self._loading:
            self._gates("zones")

    def select(self, family, index, point=-1):
        self.tabs.setCurrentIndex(tuple(self.selectors).index(family))
        selector = self.selectors[family]
        selector.blockSignals(True)
        selector.setCurrentIndex(index)
        selector.blockSignals(False)
        self._load(family)
        if family == "tracks" and point >= 0:
            self.point_selector.setCurrentIndex(point)
