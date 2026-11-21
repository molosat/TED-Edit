"""Transactional map metadata and playable edge insets; raw corners remain an advanced option."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeAlias

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                              QDoubleSpinBox, QFormLayout, QGroupBox, QLabel,
                              QSpinBox, QVBoxLayout, QWidget)

from .. import bounds_edit, fields, kernel
from .settings_dock import FieldEditor

if TYPE_CHECKING:
    from ..document import MapDocument

Corner: TypeAlias = tuple[float, float, float]
MapFrame: TypeAlias = tuple[tuple[float, float], tuple[float, float]]

MAX_PLAYERS = 128
MAX_MAP_LEVELS = 5
MULTIPLAYER_MIN_PLAYERS = 2
EDGE_DECIMAL_PLACES = 2
EDGE_STEP_WORLD_UNITS = 0.01
# Each patch has 31 cells, with the far edge shared with its neighbour.
PATCH_VERTEX_COUNT = kernel.LAND_PATCH_CELLS + 1
PROPERTY_FIELDS: tuple[str, ...] = (
    "map.name", "map.type", "map.faction_owner", "map.planet_name", "map.game_types")
EDGE_NAMES: tuple[str, ...] = ("Left", "Right", "Top", "Bottom")


def _land_extent_world_units(patches: int) -> int:
    # A side of N patches has N * LAND_PATCH_CELLS cells and one more vertex row: the far edge.
    return (patches * kernel.LAND_PATCH_CELLS + 1) * kernel.TERRAIN_CELL_WORLD_UNITS


class MapPropertiesDialog(QDialog):
    def __init__(self, document: MapDocument, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Map Properties")
        self.document: MapDocument = document
        # This dialog hosts its FieldEditors in place of a settings dock: _loading, target() and commit() are
        # that host interface (settings_dock.FieldEditor reads them); commits stay local until OK.
        self._loading = False
        self.editors: dict[str, FieldEditor] = {}
        layout: QVBoxLayout = QVBoxLayout(self)
        form: QFormLayout = QFormLayout()
        specs: dict[str, fields.Field] = {spec.name: spec for spec in fields.list_fields(document)}
        for name in PROPERTY_FIELDS:
            self._add_field(form, specs[name])
        self.custom: QCheckBox = QCheckBox("Custom Map", self)
        self.custom.setChecked(bool(fields.read_value(document, "map.custom")))
        form.addRow(self.custom)
        self.player_mode: QComboBox = QComboBox(self)
        self.player_mode.addItems(("SinglePlayer", "MultiPlayer"))
        self.players: QSpinBox = QSpinBox(self)
        self.players.setRange(1, MAX_PLAYERS)
        self.players.setValue(fields.read_value(document, "map.num_players") or 1)
        self.levels: QSpinBox = QSpinBox(self)
        self.levels.setRange(0, MAX_MAP_LEVELS)
        self.levels.setValue(fields.read_value(document, "map.levels") or 0)
        form.addRow("Player Mode", self.player_mode)
        form.addRow("Number Players", self.players)
        form.addRow("Map Levels", self.levels)
        information: kernel.MapInformation = kernel.read_map_information(document.preview_bytes)
        if document.kind == "land":
            self.initial_size: tuple[int, int] = (
                (document.width - 1) // kernel.LAND_PATCH_CELLS,
                (document.height - 1) // kernel.LAND_PATCH_CELLS)
        else:
            self.initial_size = tuple(round(axis) for axis in information.size_world_units)
        # Named as in the resize and new-map dialogs; on a space map these hold the world-unit extent.
        self.width_patches: QSpinBox = QSpinBox(self)
        self.height_patches: QSpinBox = QSpinBox(self)
        for label, spin, value in zip(("Width", "Height"),
                                     (self.width_patches, self.height_patches), self.initial_size):
            if document.kind == "land":
                spin.setRange(1, kernel.LAND_PATCH_LIMIT)
                units = "patches"
            else:
                spin.setRange(kernel.SPACE_MIN_EXTENT_WORLD_UNITS, kernel.SPACE_MAX_EXTENT_WORLD_UNITS)
                spin.setSingleStep(kernel.SPACE_MIN_EXTENT_WORLD_UNITS)
                units = "world units"
            spin.setValue(value)
            form.addRow(f"{label} ({units})", spin)
        self.vertices_per_patch: QLabel = QLabel(str(PATCH_VERTEX_COUNT), self)
        self.vertices_per_patch.setToolTip("31 cells plus the shared far edge")
        form.addRow("Number Of Vertices Per Patch", self.vertices_per_patch)
        layout.addLayout(form)
        self.corner_names: tuple[str, str] = bounds_edit.FIELDS[document.kind]
        self.original_corners: tuple[Corner | None, Corner | None] = document.playable_corners()
        self.edges: dict[str, QDoubleSpinBox] = {}
        self._build_bounds(layout, specs)
        self.refusal: QLabel = QLabel(self)
        self.refusal.setWordWrap(True)
        layout.addWidget(self.refusal)
        self.buttons: QDialogButtonBox = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(document.settings_editable)
        layout.addWidget(self.buttons)
        self._register_handlers()
        self._on_players_changed(self.players.value())
        self.initial_values: dict[str, object] = dict(self._read_changes())
        self.initial_values.update((name, self.editors[name].value()) for name in self.corner_names
                                   if self.editors[name].isEnabled())

    def _add_field(self, form: QFormLayout, spec: fields.Field) -> None:
        editor: FieldEditor = FieldEditor(self, spec, fields.read_field(self.document, spec.name))
        editor.load(fields.read_field(self.document, spec.name))
        self.editors[spec.name] = editor
        form.addRow(spec.label, editor)

    def _build_bounds(self, layout: QVBoxLayout, specs: dict[str, fields.Field]) -> None:
        form: QFormLayout = QFormLayout()
        lower: Corner | None
        upper: Corner | None
        lower, upper = self.original_corners
        if lower is not None and upper is not None:
            # Land's dialog uses the header extent (one vertex beyond the heightfield).
            if self.document.kind == "land":
                self.frame: MapFrame = (
                    (0.0, 0.0), (self.document.width * kernel.TERRAIN_CELL_WORLD_UNITS,
                                 self.document.height * kernel.TERRAIN_CELL_WORLD_UNITS))
            else:
                self.frame = self.document.bounds_frame()
            x0: float
            y0: float
            x1: float
            y1: float
            (x0, y0), (x1, y1) = self.frame
            insets: tuple[float, ...] = (lower[0] - x0, x1 - upper[0], y1 - upper[1], lower[1] - y0)
            for name, value in zip(EDGE_NAMES, insets):
                spin: QDoubleSpinBox = QDoubleSpinBox(self)
                spin.setDecimals(EDGE_DECIMAL_PLACES)
                spin.setRange(0, x1 - x0 if name in ("Left", "Right") else y1 - y0)
                spin.setSingleStep(EDGE_STEP_WORLD_UNITS)
                spin.setValue(value)
                self.edges[name] = spin
                form.addRow(name + " Bounds Size", spin)
        layout.addLayout(form)
        self.initial_edges: dict[str, float] = {name: spin.value() for name, spin in self.edges.items()}
        self.advanced: QGroupBox = QGroupBox("Advanced: raw playable corners", self)
        self.advanced.setCheckable(True)
        self.advanced.setChecked(False)
        raw_form: QFormLayout = QFormLayout(self.advanced)
        for name in self.corner_names:
            self._add_field(raw_form, specs[name])
        layout.addWidget(self.advanced)

    def _register_handlers(self) -> None:
        self.width_patches.valueChanged.connect(self._on_size_changed)
        self.height_patches.valueChanged.connect(self._on_size_changed)
        self.player_mode.activated.connect(self._on_player_mode_changed)
        self.players.valueChanged.connect(self._on_players_changed)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

    def _on_size_changed(self, _value: int) -> None:
        width: int
        height: int
        width, height = self.requested_size()
        if self.document.kind == "land":
            width = _land_extent_world_units(width)
            height = _land_extent_world_units(height)
        for name, spin in self.edges.items():
            extent_world_units: int = width if name in ("Left", "Right") else height
            # Keep the entered inset visible when a shrink may be refused by the kernel.
            spin.setMaximum(max(extent_world_units, spin.value()))

    def _on_player_mode_changed(self, index: int) -> None:
        if index == 0:
            self.players.setValue(1)
        elif self.players.value() == 1:
            self.players.setValue(MULTIPLAYER_MIN_PLAYERS)
        self.players.setEnabled(index != 0)

    def _on_players_changed(self, count: int) -> None:
        self.player_mode.setCurrentIndex(int(count != 1))
        self.players.setEnabled(count != 1)

    def target(self, _spec: fields.Field) -> None:
        return None

    def commit(self, _spec: fields.Field, _value: object) -> None:
        # FieldEditor commits remain local until this dialog's OK.
        return None

    def _read_changes(self) -> tuple[tuple[str, object], ...]:
        changes: list[tuple[str, object]] = [(name, self.editors[name].value()) for name in PROPERTY_FIELDS]
        changes.extend((("map.num_players", self.players.value()), ("map.levels", self.levels.value()),
                        ("map.custom", int(self.custom.isChecked()))))
        if self.advanced.isChecked():
            changes.extend((name, self.editors[name].value()) for name in self.corner_names
                           if self.editors[name].isEnabled())
        elif any(spin.value() != self.initial_edges[name] for name, spin in self.edges.items()):
            x0: float
            y0: float
            x1: float
            y1: float
            (x0, y0), (x1, y1) = self.frame
            if self.requested_size() != self.initial_size:
                width, height = self.requested_size()
                if self.document.kind == "land":
                    x1 = _land_extent_world_units(width)
                    y1 = _land_extent_world_units(height)
                else:
                    x0, y0 = -width / 2, -height / 2
                    x1, y1 = width / 2, height / 2
            lower: Corner | None
            upper: Corner | None
            lower, upper = self.original_corners
            assert lower is not None and upper is not None
            coordinates: dict[str, float] = dict(zip(EDGE_NAMES, (lower[0], upper[0], upper[1], lower[1])))
            for name, origin, direction in (("Left", x0, 1), ("Right", x1, -1),
                                             ("Top", y1, -1), ("Bottom", y0, 1)):
                if self.requested_size() != self.initial_size or self.edges[name].value() != self.initial_edges[name]:
                    coordinates[name] = origin + direction * self.edges[name].value()
            new_min: tuple[float, ...] = (coordinates["Left"], coordinates["Bottom"], lower[2])
            new_max: tuple[float, ...] = (coordinates["Right"], coordinates["Top"], upper[2])
            changes.extend(zip(self.corner_names, (new_min, new_max)))
        return tuple(changes)

    def requested_size(self) -> tuple[int, int]:
        return self.width_patches.value(), self.height_patches.value()

    def accept(self) -> None:
        field_error: type[Exception] = kernel.import_kernel_module("ted_edit").TedEditError
        try:
            size_changed: bool = self.requested_size() != self.initial_size
            changes: tuple[tuple[str, object], ...] = tuple(
                (name, value) for name, value in self._read_changes()
                if name not in self.initial_values or value != self.initial_values[name]
                or (size_changed and name in self.corner_names))
            size: tuple[int, int] | None = self.requested_size() if size_changed else None
            self.document.apply_map_properties(changes, size=size)
        except (kernel.WriteRefusal, field_error, ValueError, RuntimeError) as exc:
            message: str = kernel.error_message(exc)
            self.refusal.setText(message)
            if self.parentWidget() is not None:
                self.parentWidget().statusBar().showMessage(message)
            return
        super().accept()
