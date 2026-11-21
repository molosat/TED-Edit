"""Decal Properties, Track/Current Control Point and AI Zone Parameters."""

import math

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDockWidget, QFormLayout,
    QGroupBox, QLabel, QLineEdit, QPushButton, QScrollArea, QSpinBox, QTabWidget,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..features import HINT_TOKENS, TOOLS, capability, connection_types
from .settings_dock import FloatSpin
from ..controllers.features import BUTTONS, DECAL_RENDER_MODES, ZONE_MODES, ZONE_SETTINGS
from .bindings import Links, dock_context
from .feature_editors import DecalPicker


class FeaturesDock(QDockWidget):
    selected = Signal(str, int, int)
    requested = Signal(str, str)
    zone_mode_changed = Signal(str)

    ZONE_MODES = ZONE_MODES
    ZONE_SETTINGS = ZONE_SETTINGS
    BUTTONS = BUTTONS

    def __init__(self, parent=None, controllers=None, binder=None):
        super().__init__("Decals, Tracks and AI Zones", parent)
        self.setObjectName("featuresDock")
        self.controllers, self.binder = dock_context(parent, controllers, binder)
        self.binder = self.binder.scope(self)
        self._links = Links()
        self.selectors, self.controls, self.commands, self.notices = {}, {}, {}, {}
        self.tabs = QTabWidget()
        self.setWidget(self.tabs)
        for title, family in TOOLS.items():
            page = QWidget()
            layout = QVBoxLayout(page)
            selector = QComboBox()
            selector.setAccessibleName(title + " list")
            selector.setToolTip(f"{title} record the fields below edit")
            self.selectors[family] = selector
            self.binder.register_editor(f"{family}.record", selector)
            layout.addWidget(selector)
            form = QFormLayout()
            layout.addLayout(form)
            self.controls[family] = {}
            self.commands[family] = {}
            if family == "decals":
                self._line(form, family, "position", "Position x, y, z")
                mode = QComboBox()
                mode.addItems(list(DECAL_RENDER_MODES))
                self._control(form, family, "render_mode", "Render Mode", mode)
                self._control(form, family, "scale_lock", "", QCheckBox("Scale X and Y Simultaneously"))
                for key, label, low, high in (("scale_x", "Scale X", 1, 100),
                        ("scale_y", "Scale Y", 1, 100), ("angle", "Angle (degrees)", -1e12, 1e12),
                        ("intensity", "Intensity", .1, 1)):
                    self._spin(form, family, key, label, low, high)
                self.decal_picker = DecalPicker(self.controllers.decals)
                self.binder.register_editor("decals.picker", self.decal_picker)
                form.addRow("Decal", self.decal_picker)
                for key, label in (("column", "Picker column"), ("row", "Picker row")):
                    spin = QSpinBox()
                    spin.setRange(0, 3)  # pass14 §1, audited 16-slot atlas
                    self._control(form, family, key, label, spin)
                self._buttons(layout, family, ("Place decal", "Place decal at view centre", "Move", "Rotate",
                                               "Scale", "Apply fields", "Delete decal"))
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
                self.point_selector.setToolTip("Control point of the current track the fields below edit")
                self.binder.register_editor("tracks.point", self.point_selector)
                point_form.addRow("Point", self.point_selector)
                self._line(point_form, family, "point_position", "Position x, y, z")
                self._spin(point_form, family, "point_width", "Width", -2e40, 2e40)
                self._spin(point_form, family, "track_width", "Track Width (delta to all points)", -2e40, 2e40)
                layout.addWidget(group)
                self._buttons(layout, family, tuple(self.BUTTONS[family]))
                self.point_selector.currentIndexChanged.connect(self._point_changed)
                self.point_selector.activated.connect(self._point_changed)
            else:
                preserve = QCheckBox("Preserve user defined zones")
                self._control(form, family, "preserve", "", preserve)
                for name, label in (("total_count", "Total Zone Count"), ("minimum_size", "Min Size (cells)"),
                        ("maximum_size", "Max Size (cells)"), ("average_size", "Average Size (cells)"),
                        ("colour", "Current Zone Color")):
                    self._line(form, family, name, label)
                brush = QComboBox()
                brush.addItems(["Circle", "Square"])
                self._control(form, family, "brush", "Brush", brush)
                radius = QSpinBox()
                radius.setRange(0, 10)
                self._control(form, family, "cell_radius", "Cell radius", radius)
                connection = QComboBox()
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
                self.binder.register_editor("zones.hints", self.hints)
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
        for family in self.selectors:
            controller = self._controller(family)
            self._links.connect(controller.record_loaded, lambda f=family: self._sync_record(f))
            self._links.connect(controller.changed, lambda name, f=family: self._controller_changed(f, name))
        self.sync()

    def _control(self, form, family, key, label, control):
        control.setObjectName(f"{family}.{key}")
        self.controls[family][key] = control
        form.addRow(label, control)
        self.binder.bind(control, f"{family}.{key}")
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
                self.binder.bind_command(button, f"{family}.{command}", run=False)
                self.binder.register_editor("zones.zone_mode", button)
                button.toggled.connect(lambda checked, c=command: self._zone_mode_toggled(c, checked))
            else:
                self.binder.bind_command(button, f"{family}.{command}")
            layout.addWidget(button)

    def release(self):
        picker = getattr(self, "decal_picker", None)   # absent when construction failed early
        if picker is not None:
            picker.release()
        for name in ("_links", "binder"):
            resource = getattr(self, name, None)
            if resource is not None:
                resource.release()

    def _controller(self, family):
        return self.controllers.by_id(family)

    @property
    def model(self):
        return self.controllers.decals.model

    @property
    def editable_land(self):
        return self.controllers.decals.editable_land

    @editable_land.setter
    def editable_land(self, value):
        for family in self.selectors:
            self._controller(family).editable_land = value

    def _zone_mode_toggled(self, command, checked):
        zones = self.controllers.zones
        if checked:
            zones.set("zone_mode", command)
        elif zones.get("zone_mode") == command:
            zones.set("zone_mode", "")

    def _sync_zone_buttons(self):
        mode = self.controllers.zones.get("zone_mode")
        for label, button in self.commands["zones"].items():
            if self.BUTTONS["zones"][label] in self.ZONE_MODES:
                blocked = button.blockSignals(True)
                button.setChecked(self.BUTTONS["zones"][label] == mode)
                button.blockSignals(blocked)

    def _controller_changed(self, family, name):
        if family == "zones" and name == "zone_mode":
            self._sync_zone_buttons()
            self.zone_mode_changed.emit(self.controllers.zones.get("zone_mode"))
        elif family == "tracks" and name == "texture_names":
            self._refresh_track_textures()

    def clear_zone_mode(self):
        self.controllers.zones.set("zone_mode", "")

    def decal_settings(self):
        return self.controllers.decals.decal_settings()

    def _gates(self, family):
        self._controller(family).request_refresh()

    def set_track_placement(self, active, count):
        self.controllers.tracks.request_refresh()  # the pending track is shared with the views

    def set_track_textures(self, names):
        self.controllers.tracks.set_textures(names)

    def _refresh_track_textures(self):
        combo = self.controls["tracks"]["texture"]
        names = self.controllers.tracks.texture_names()
        if self._combo_matches(combo, names):
            return
        current = combo.currentText()
        blocked = combo.blockSignals(True)
        combo.clear()
        combo.addItems(names)
        combo.setEditText(current)
        combo.blockSignals(blocked)

    @staticmethod
    def _combo_matches(combo, labels):
        return combo.count() == len(labels) and all(
            combo.itemText(index) == label for index, label in enumerate(labels))

    def configure(self, model, *, editable_land=False):
        for family in self.selectors:
            self._controller(family).configure_model(model, editable_land)
        self.sync()

    def sync(self):
        """Selectors, notices and record panels from the controllers' current
        records; no controller is reconfigured, so pending field values stay."""
        for family, selector in self.selectors.items():
            controller = self._controller(family)
            labels = controller.labels()
            blocked = selector.blockSignals(True)
            if not self._combo_matches(selector, labels):
                selector.clear()
                selector.addItems(labels)
            selector.setCurrentIndex(controller.record)
            selector.setEnabled(bool(labels))
            selector.setStatusTip(controller.applicability("record").reason)
            selector.blockSignals(blocked)
            self.notices[family].setText(controller.notice())
            selector.setToolTip(controller.error() or f"{controller.title} record the fields below edit")
            self._sync_record(family)
        self._sync_zone_buttons()
        self._refresh_track_textures()

    def _sync_record(self, family):
        """Selector, point list and hint table follow the controller's loaded record."""
        controller = self._controller(family)
        selector = self.selectors[family]
        blocked = selector.blockSignals(True)
        selector.setCurrentIndex(controller.record)
        selector.blockSignals(blocked)
        record = controller.current()
        if family == "tracks":
            points = self.point_selector
            blocked = points.blockSignals(True)
            labels = [str(i) for i in range(len(record.points))] if record else []
            if not self._combo_matches(points, labels):
                points.clear()
                points.addItems(labels)
            points.setCurrentIndex(controller.point)
            points.setEnabled(bool(record and record.points))
            points.setStatusTip(controller.applicability("point").reason)
            points.blockSignals(blocked)
        elif family == "zones":
            blocked = self.hints.blockSignals(True)
            self.hints.setRowCount(0)
            if record is not None:
                self.hints.setRowCount(len(record.hints))
                for row, hint in enumerate(record.hints):
                    for column, value in enumerate(hint):
                        self.hints.setItem(row, column, QTableWidgetItem(str(value)))
                if record.hints:
                    self.hints.setCurrentCell(controller.hint, 0)
            self.hints.blockSignals(blocked)

    def _load(self, family):
        self._controller(family).load_record()

    def _changed(self, family):
        controller = self._controller(family)
        controller.select_record(self.selectors[family].currentIndex())
        if controller.record >= 0:
            point = self.controllers.tracks.point if family == "tracks" else -1
            self.selected.emit(family, controller.record, point)

    def _point_changed(self, *_):
        tracks = self.controllers.tracks
        if tracks.select_point(self.point_selector.currentIndex()):
            self.selected.emit("tracks", tracks.record, tracks.point)

    def _hint_changed(self, row, *_):
        self.controllers.zones.select_hint(row)

    def select(self, family, index, point=-1):
        self.tabs.setCurrentIndex(tuple(self.selectors).index(family))
        self._controller(family).select_record(index)
        if family == "tracks" and point >= 0:
            self.point_selector.setCurrentIndex(point)
