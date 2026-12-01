"""Modern setting editors, generated from the shared controller schema."""
import math
from typing import TYPE_CHECKING
from PySide6.QtCore import QEvent, QLocale, QObject, Qt, Signal
from PySide6.QtGui import QAction, QShowEvent
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QHeaderView, QMenu, QStyledItemDelegate,
                              QTableWidget, QTableWidgetItem, QVBoxLayout)
from PySide6.QtWidgets import QBoxLayout, QComboBox, QDoubleSpinBox, QFormLayout, QLabel, QLineEdit, QWidget

from .theme import apply_theme, theme_batch
from .theme.tokens import PANEL_INSET_PX, PANEL_ROW_GAP_PX
from .theme.widgets import (ColourSwatch, SearchableChoice, SegmentedControl,
                            SwatchStrip, ToggleSwitch, ValueSlider)
from .settings_dock import FieldEditor, FloatSpin, MODERN_FLOAT_DECIMAL_PLACES, prepare_material_edit
from .bindings import BoundControl, ChoiceControl, Links, _BindingScope, values_equal
from .. import fields
from ..kernel import KernelNotFound
from ..controllers.features import ZonesController
from ..controllers.base import ToolController
from ..controllers.schema import NumericPresentation, Setting
from ..features import ZoneInfo, connection_types

if TYPE_CHECKING:
    from .main_window import MainWindow

ZONE_READOUT_KEYS = frozenset(("zones.centre", "zones.connections", "zones.counts", "zones.identity"))
RECORD_LIST_MIN_HEIGHT_PX = 160
RECORD_LIST_HEADERS = ("Frame", "Summary")

MODERN_SETTING_LABELS: dict[str, str] = {
    "decals.scale_lock": "Link X/Y scale",
    "decals.angle": "Angle",
    "zones.name": "Name",
    "objects.grid_columns": "Grid columns",
    "height.target": "Target height (world units)",
    "objects.raise_offset": "Raise by (world units)",
}


def modern_setting_caption(key: str, controller: ToolController, setting: Setting) -> str:
    return MODERN_SETTING_LABELS.get(key, controller.label_for(setting.name))


def configure_modern_form(form: QFormLayout, *, inset_px: int = PANEL_INSET_PX) -> None:
    form.setContentsMargins(inset_px, inset_px, inset_px, inset_px)
    form.setSpacing(PANEL_ROW_GAP_PX)


def configure_record_list(table: QTableWidget) -> None:
    table.setColumnCount(len(RECORD_LIST_HEADERS))
    table.setHorizontalHeaderLabels(RECORD_LIST_HEADERS)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setTabKeyNavigation(False)
    table.setAlternatingRowColors(True)
    table.verticalHeader().hide()
    header: QHeaderView = table.horizontalHeader()
    header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
    header.setResizeContentsPrecision(0)
    header.setStretchLastSection(True)
    table.setMinimumHeight(RECORD_LIST_MIN_HEIGHT_PX)


def write_record_list_row(table: QTableWidget, row: int, frame: str, summary: str) -> None:
    for column, text in enumerate((frame, summary)):
        item: QTableWidgetItem | None = table.item(row, column)
        if item is None:
            item = QTableWidgetItem()
            table.setItem(row, column, item)
        if item.text() != text:
            item.setText(text)
            item.setToolTip(text)


def explicitly_hidden(widget):
    """Hidden by a hide() (the binder's HIDDEN), not merely not shown yet: a
    child added to a shown parent is isHidden() until its layout shows it."""
    return (widget.testAttribute(Qt.WidgetAttribute.WA_WState_ExplicitShowHide)
            and widget.testAttribute(Qt.WidgetAttribute.WA_WState_Hidden))


class RowCaptions(QObject):
    """A lazy group's rows: each caption follows its
    control's own visibility (a HIDDEN row hides its caption too), and the
    group box hides while every row in it is hidden, through ``on_change``
    when given (the Legacy dock also gates its box on the fill), else
    directly. Call ``sync()`` once the rows are bound."""

    def __init__(self, box, rows, on_change=None):
        super().__init__(box)
        self.box, self.rows, self.on_change = box, tuple(rows), on_change
        for _label, control in self.rows:
            control.installEventFilter(self)

    def shown(self):
        return any(not explicitly_hidden(control) for _label, control in self.rows)

    def sync(self):
        for label, control in self.rows:
            if label is not None:
                label.setVisible(not explicitly_hidden(control))
        if self.on_change is not None:
            self.on_change()
        else:
            self.box.setVisible(self.shown())

    def eventFilter(self, watched, event):
        if event.type() in (QEvent.Type.ShowToParent, QEvent.Type.HideToParent):
            self.sync()
        return False


class HintValueDelegate(QStyledItemDelegate):
    def displayText(self, value: object, locale: QLocale) -> str:
        try:
            number: float = float(value)
        except (TypeError, ValueError):
            return super().displayText(value, locale)
        return f"{number:.{MODERN_FLOAT_DECIMAL_PLACES}f}".rstrip("0").rstrip(".")


class ZoneReadout(QLineEdit):
    """Render zone geometry and links without parsing or changing model text."""

    def __init__(self, controller: ZonesController, name: str, parent: QWidget, *, modern: bool = False) -> None:
        super().__init__(parent)
        self.controller: ZonesController = controller
        self.name: str = name
        self._modern: bool = modern
        self._shown_input: object = None
        self._shown_zones: tuple[ZoneInfo, ...] | None = None
        self._connection_types: dict[int, str] | None = None
        self.setReadOnly(True)
        if modern and name == "connections":
            self.setPlaceholderText("Unavailable")

    def binding_value(self) -> str:
        return self.controller.get(self.name)

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        if self._modern:
            self.refresh()

    def refresh(self) -> None:
        if self._modern and not self.isVisible():
            return
        self.set_binding_value(self.controller.get(self.name))

    def set_binding_value(self, value: object) -> None:
        record: ZoneInfo | None = self.controller.current()
        if self._modern and not self._store_readout_inputs_if_changed(record, value):
            return
        if record is None:
            self.clear()
            if self._modern:
                self.setToolTip("Select a zone to view its record")
            return
        if self.name in ("identity", "counts"):
            self.setText(str(value))
            self.setToolTip(self.text())
            return
        if self.name == "centre":
            coordinates: str = ", ".join(
                f"{axis}: {number:.{MODERN_FLOAT_DECIMAL_PLACES}f}".rstrip("0").rstrip(".")
                for axis, number in zip(("X", "Y", "Z"), (record.centre or ())))
            self.setText(coordinates or "Unavailable")
            return
        self._show_connections(record)

    def _store_readout_inputs_if_changed(self, record: ZoneInfo | None, value: object) -> bool:
        # Only a changed input needs a new render.
        zones: tuple[ZoneInfo, ...] | None = None
        shown_input: object = (record is not None, value)
        if record is not None and self.name == "connections":
            # Unrelated feature edits retain the immutable zone snapshot.
            zones = self.controller.records()
            shown_input = record.connections
        elif record is not None and self.name == "centre":
            shown_input = record.centre
        if self._shown_zones is zones and self._shown_input == shown_input:
            return False
        self._shown_zones, self._shown_input = zones, shown_input
        return True

    def _show_connections(self, record: ZoneInfo) -> None:
        if self._modern:
            if self._connection_types is None:
                try:
                    self._connection_types = connection_types()
                except (ImportError, KernelNotFound):
                    # The zone codec is optional; AI Zones still opens without it, as the controller does.
                    self.setText("Unavailable")
                    self.setToolTip("Zone connection types are unavailable")
                    return
            kinds: dict[int, str] = self._connection_types
            zone_records: tuple[ZoneInfo, ...] = self._shown_zones
        else:
            kinds = connection_types()
            zone_records = self.controller.records()
        zones: dict[int | None, str] = {
            zone.zone_id: f"{index}: {zone.name or '(unnamed)'}" for index, zone in enumerate(zone_records)
        }
        known_flags: int = 0
        bit: int
        for bit in kinds:
            known_flags |= bit
        connections: list[str] = []
        zone_id: int
        flags: int
        for zone_id, flags in record.connections:
            target: str = zones.get(zone_id, f"Unknown zone (ID {zone_id})")
            names: list[str] = [name for bit, name in kinds.items() if flags & bit]
            unknown_flags: int = flags & ~known_flags
            if unknown_flags:
                names.append(f"unknown flags {unknown_flags:#x}")
            connections.append(f"{target} ({', '.join(names) or 'no flags'})")
        self.setText("; ".join(connections) or "No connections")
        self.setToolTip(self.text())


class MaterialBundle(QWidget):
    """Reuse the Legacy FieldEditor codecs with an explicit texture-slot target."""
    # FieldEditor reads this to show floats at the Modern decimal places.
    modern_display = True
    def __init__(self, scope, key, setting, parent):
        super().__init__(parent)
        self.scope, self.key = scope, key
        self.controller = scope._binder.registry.setting(key)[0]
        self.document = self.controller.map_document
        self._loading = False
        self.editors = {}
        self._dirty_fields = set()
        self._signature = None
        self.form = QFormLayout(self)
        self.form.setContentsMargins(0, 0, 0, 0)
        self.form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        scope.register_editor(key, self, prepare=self.prepare_pending)
        scope._links.connect(self.controller.changed, self.refresh)
        scope._links.connect(self.controller.availability_changed, self.refresh)
        scope._links.connect(self.controller.session.document_edited, self.refresh)
        self.refresh()

    def target(self, spec):
        return self.controller.material_target()

    def commit(self, spec, value):
        if not self._loading:
            editor = self.editors[spec.name]
            if editor.displayed_document is not self.controller.map_document:
                self.controller.report("warning", "The material editor's document was replaced")
                return
            self._dirty_fields.discard(spec.name)
            if editor.displayed_target == self.controller.material_target():
                accepted = self.controller.commit_material(spec.name, value)
            else:
                accepted = self.controller.hub.environment.commit_field(spec.name, editor.displayed_target, value)
            if not accepted:
                self.controller.report("warning", f"{spec.label}: material change was refused")
                # A refusal does not change the cached record signature. Restore
                # this field explicitly, leaving other unfinished drafts alone.
                self._loading = True
                try:
                    editor.load(fields.read_field(editor.displayed_document, spec.name, editor.displayed_target))
                finally:
                    self._loading = False
            self.refresh()

    def refresh(self, *_):
        if self.scope._binder._suspended:
            return
        doc = self.controller.map_document
        # A refresh is cheap when neither the record bytes nor selected slot changed.
        signature = (doc, getattr(doc, "_object_preview_bytes", None), self.controller.get("slot"))
        if signature == self._signature:
            return
        self._signature = signature
        self.document = doc
        if doc is None or self.target(None) is None:
            self.setEnabled(False)
            return
        self.setEnabled(True)
        self._loading = True
        try:
            specs = self.controller.material_fields()
            for spec in specs:
                read = fields.read_field(doc, spec.name, self.target(spec))
                editor = self.editors.get(spec.name)
                if editor is None:
                    editor = self.editors[spec.name] = FieldEditor(self, spec, read)
                    editor.layout().setDirection(QBoxLayout.Direction.TopToBottom)
                    for label in editor.findChildren(QLabel):
                        label.setWordWrap(True)
                    if editor.combo is not None:
                        editor.combo.setMinimumContentsLength(6)
                        editor.combo.setSizeAdjustPolicy(
                            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
                    self.form.addRow(spec.label, editor)
                    self.form.labelForField(editor).setWordWrap(True)
                    apply_theme(editor)
                    apply_theme(self.form.labelForField(editor))
                    for spin in editor.spins:
                        spin.lineEdit().setProperty("materialField", spec.name)
                        self.scope._links.connect(spin.lineEdit().textEdited, self._field_edited)
                    if editor.line is not None:
                        editor.line.setProperty("materialField", spec.name)
                        self.scope._links.connect(editor.line.textEdited, self._field_edited)
                # Preserve unfinished text and its frozen displayed document/slot.
                if spec.name in self._dirty_fields and hasattr(editor, "displayed_document") and editor.isEnabled():
                    current = fields.read_value(editor.displayed_document, spec.name, editor.displayed_target)
                    try:
                        if not values_equal(editor.value(pending=True), current):
                            continue
                        self._dirty_fields.discard(spec.name)
                    except ValueError:
                        continue
                editor.load(read)
        finally:
            self._loading = False

    def _field_edited(self, *_):
        if not self._loading:
            self._dirty_fields.add(self.sender().property("materialField"))

    def prepare_pending(self):
        prepared = []
        for name, editor in self.editors.items():
            if not editor.isEnabled():
                continue
            value = editor.value(pending=True)
            if values_equal(value, fields.read_value(editor.displayed_document, name, editor.displayed_target)):
                continue
            focus = editor.spins[0] if editor.spins else editor.line or editor.combo or editor
            prepared.append(prepare_material_edit(focus, self.controller, name, value,
                document=editor.displayed_document, target=editor.displayed_target))
        return prepared


def _resource(scope, key, setting, parent):
    control = QLineEdit(parent)
    scope.bind(control, key)
    return control


class FactionControl:
    """Immediate, binder-backed view state shared by menu and checklist."""
    def initialize(self, scope: _BindingScope, key: str, *, links: Links | None = None) -> None:
        self.scope, self.key = scope, key
        self.controller = scope._binder.registry.setting(key)[0]
        self._value = frozenset()
        self._signature = None
        self.checks = {}
        scope.bind(self, key)
        listeners: Links = scope._links if links is None else links
        listeners.connect(self.controller.availability_changed, self.refresh)
        listeners.connect(self.controller.session.document_replaced, self.refresh)
        self.refresh()

    def refresh(self, *_):
        entries = self.controller.owner_choices()
        if entries != self._signature:
            self._signature = entries
            self.rebuild(entries)
        self.set_binding_value(self.controller.get("faction_filter"))

    def activate_owner(self):
        item = self.sender()
        owner = item.property("ownerIndex")
        current = set(self._value)
        if owner is None:
            current.clear()
        elif item.isChecked():
            current.add(owner)
        else:
            current.discard(owner)
        self._value = frozenset(current)
        self.committed.emit()

    def binding_value(self): return self._value
    def set_binding_value(self, value):
        self._value = frozenset(value)
        for owner, item in self.checks.items():
            blocked = item.blockSignals(True)
            item.setChecked(not value if owner is None else owner in value)
            item.blockSignals(blocked)
    def capture_draft(self, key): return None
    def clear_draft(self): pass
    def draft_focus_widget(self): return self
    def set_value_state(self, state): pass


class FactionFilter(FactionControl, QWidget):
    edited = Signal()
    committed = Signal()
    cancelled = Signal()
    def __init__(self, scope, key, setting, parent):
        super().__init__(parent)
        self.box = QVBoxLayout(self)
        self.box.setContentsMargins(0, 0, 0, 0)
        self.initialize(scope, key)

    def rebuild(self, entries):
        for check in self.checks.values():
            check.clicked.disconnect(self.activate_owner)
            self.box.removeWidget(check)
            check.deleteLater()
        self.checks = {}
        for owner, label in entries:
            check = QCheckBox(label, self)
            check.setProperty("ownerIndex", owner)
            check.clicked.connect(self.activate_owner)
            self.box.addWidget(check)
            self.checks[owner] = check
        apply_theme(self)


class FactionMenu(FactionControl, QMenu):
    edited = Signal()
    committed = Signal()
    cancelled = Signal()
    def __init__(self, scope: _BindingScope, parent: "MainWindow", links: Links) -> None:
        super().__init__("View By Faction", parent)
        self._owner: MainWindow = parent
        # The parked menu must drop document notifications with the rest of its shell.
        self.initialize(scope, "view.faction_filter", links=links)

    def refresh(self, *events: object) -> None:
        # A closing window tears down its document; rebuilding this menu then touches destroyed Qt objects.
        if not self._owner._closed:
            super().refresh(*events)

    def rebuild(self, entries):
        for action in self.actions():
            action.triggered.disconnect(self.activate_owner)
        self.clear()
        self.checks = {}
        for owner, label in entries:
            action = self.addAction(label)
            action.setStatusTip("Show every owner's objects" if owner is None else f"Show only the objects of {label}")
            action.setCheckable(True)
            action.setData(owner)
            action.setProperty("ownerIndex", owner)
            action.triggered.connect(self.activate_owner)
            self.checks[owner] = action


from .object_editors import AddList, TypePicker, ObjectPropertiesEditor
from .feature_editors import (compact_feature_record, decal_cell, decal_picker, feature_record,
                              measure_segments, track_points, zone_hints)
from .palette_editor import palette_editor
from .scatter_editors import choice_set, mask_polygon, optional_number, passability_codes
from .protect_list import protect_regions
from .checkpoint_list import checkpoint_list
from .path_list import path_list
from .object_layers_list import object_layers_editor
from .prefab_panel import prefab_list
from .slot_usage import slot_usage


def _page_editor(module, name, **options):
    """A BESPOKE builder for a shared page editor (CinematicsEditor,
    EventsEditor, EnvironmentEditor). The editor releases its session and
    document hooks when its host scope is released or the widget dies."""
    def build(scope, key, setting, parent):
        from importlib import import_module
        cls = getattr(import_module(module, __package__), name)
        controller = scope._binder.registry.setting(key)[0]
        editor = cls(parent, controllers=controller.hub, binder=scope._binder, **options)

        def release(*_, destroyed=False):
            if release in scope._releases:
                scope._releases.discard(release)
                editor.release()
        scope._releases.add(release)
        editor.destroyed.connect(lambda *_: release(destroyed=True))
        return editor
    return build


# Settings whose control is part of a page editor: the page editor built for
# its primary setting already shows them, so build_control returns None.
# relative_toggle: the ± mode checkbox each Properties surface owns (X3).
PAGE_PARTS = frozenset({"track_slots", "timeline", "field_targets", "relative_toggle", "nature_alignment"})

BESPOKE = {"layer_material": MaterialBundle, "resource": _resource, "faction_filter": FactionFilter,
           "type_picker": TypePicker, "object_properties": ObjectPropertiesEditor, "add_list": AddList,
           "decal_picker": decal_picker, "feature_record": feature_record, "track_points": track_points,
           "zone_hints": zone_hints, "measure_segments": measure_segments, "palette": palette_editor,
           "passability_codes": passability_codes,
           "choice_set": choice_set, "mask_polygon": mask_polygon, "protect_regions": protect_regions, "slot_usage": slot_usage,
           "checkpoint_list": checkpoint_list,
           "path_list": path_list, "object_layers": object_layers_editor, "prefab_list": prefab_list,
           "cinematic_keys": _page_editor(".cinematics", "CinematicsEditor", compact=True),
           "replay_events": _page_editor(".events_dock", "EventsEditor", compact=True, modern_records=True),
           "map_fields": _page_editor(".settings_dock", "EnvironmentEditor", follow_map=True, compact=True,
                                      modern_display=True)}


# The context bar's compact form of an editor whose Tool Details form is large.
BAR_BESPOKE = {"decal_picker": decal_cell}
# The most segments the context bar shows in a row; a longer segmented
# setting is a dropdown on the bar.
BAR_SEGMENTS = 6
COMPACT_BAR_PICKERS = frozenset(("height.operation", "objects.mode", "objects.select_shape",
                                "objects.scatter_shape", "objects.spline_types"))
DECIMAL_PRESENTATION = NumericPresentation()
INTEGER_PRESENTATION = NumericPresentation(display_decimals=0)


def build_modern_number(setting: Setting, controller: ToolController, parent: QWidget,
                        surface: str) -> ValueSlider:
    is_integer: bool = setting.type is int
    presentation: NumericPresentation = setting.presentation or (
        INTEGER_PRESENTATION if is_integer else DECIMAL_PRESENTATION)
    bounds: tuple[float, float] | None = setting.bounds(controller)
    minimum, maximum = bounds or (-math.inf, math.inf)
    has_track: bool = surface != "bar" and presentation.slider_range is not None
    control: ValueSlider = ValueSlider(minimum, maximum, setting.decimals or 0, parent,
                                      presentation=presentation, track=has_track, integer=is_integer,
                                      keyboard_step=surface != "bar")
    tip: str = setting.tooltip or setting.label
    if presentation.unit:
        tip = f"{tip}\nUnits: {presentation.unit}"
    if has_track:
        low, high = presentation.slider_range
        if math.isfinite(low) and math.isfinite(high):
            tip += (f"\nTrack: {low:g}–{high:g}{presentation.suffix}. "
                    "Type a value for the full range.")
        control.slider.setToolTip(tip)
    control.inner.setToolTip(tip)
    control.setToolTip(tip)
    return control


@theme_batch()
def build_control(scope: _BindingScope, key: str, setting: Setting, parent: QWidget,
                  *, surface: str = "details", modern: bool = True) -> QWidget | None:
    controller = scope._binder.registry.setting(key)[0]
    label: str = modern_setting_caption(key, controller, setting) if modern else setting.label
    bespoke = False
    if setting.editor_id in PAGE_PARTS and surface != "bar":
        return None
    if modern and surface == "bar" and key in COMPACT_BAR_PICKERS:
        picker: SearchableChoice = SearchableChoice(setting.choice_list(controller), parent)
        picker.combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        control = picker
    elif modern and surface == "bar" and setting.editor_id == "feature_record":
        control = compact_feature_record(scope, key, setting, parent)
        bespoke = True
    elif setting.editor_id and not (surface == "bar" and setting.editor_id in PAGE_PARTS):
        if surface == "bar" and setting.editor_id in BAR_BESPOKE:
            control = BAR_BESPOKE[setting.editor_id](scope, key, setting, parent)
            bespoke = True
        elif setting.editor_id == "segmented" and surface == "bar" and len(setting.choice_list(controller)) > BAR_SEGMENTS:
            # Phase 7: the Height operations grew to eight with Ramp and Plateau;
            # eight segments push Radius into More at 1024 wide, so the bar
            # shows them as a list. Tool Details keeps the segmented grid.
            control = SearchableChoice(setting.choice_list(controller), parent)
        elif setting.editor_id == "segmented":
            control = SegmentedControl(setting.choice_list(controller), parent)
        elif setting.editor_id == "scatter_dimension" and modern:
            control = build_modern_number(setting, controller, parent, surface)
        elif setting.editor_id == "scatter_dimension":
            control = QDoubleSpinBox(parent)
            control.setDecimals(setting.decimals)
            control.setSuffix(" units")
            control.setKeyboardTracking(False)
        elif setting.editor_id == "layer_swatches":
            control = SwatchStrip(setting.choice_list(controller), parent)
            control.set_thumbnail_source(controller)
        elif setting.editor_id == "colour":
            control = ColourSwatch(parent)
            control.set_preview_source(controller, controller.preview_field(setting.name))
        elif setting.editor_id == "optional_number":
            control = optional_number(scope, key, setting, parent, modern=modern)
            bespoke = True
        elif setting.editor_id in BESPOKE:
            control = BESPOKE[setting.editor_id](scope, key, setting, parent)
            if key == "zones.hints":
                control.setItemDelegateForColumn(1, HintValueDelegate(control))
            bespoke = True
        else:
            raise ValueError(f"Unsupported editor {setting.editor_id!r} for {key}")
    elif modern and key in ZONE_READOUT_KEYS:
        control = ZoneReadout(controller, setting.name, parent, modern=True)
        scope.connect(controller.record_loaded, control.refresh)
        scope.register_editor(key, control)
        control.refresh()
        bespoke = True
    elif key in ("zones.centre", "zones.connections"):
        control = ZoneReadout(controller, setting.name, parent)
    elif key == "environment.environment":
        from .settings_dock import CurrentEnvironmentCombo
        control = CurrentEnvironmentCombo(controller, parent)
    elif setting.type is bool:
        control = ToggleSwitch(parent, caption=label if modern else None, wrap_caption=surface != "bar")
    elif setting.choices is not None:
        control = SearchableChoice(setting.choice_list(controller), parent)
    elif modern and setting.type in (int, float):
        control = build_modern_number(setting, controller, parent, surface)
    elif setting.type in (int, float):
        bounds = setting.bounds(controller)
        decimals = 0 if setting.type is int else setting.decimals or 3
        finite = bounds is not None and all(math.isfinite(v) for v in bounds)
        # A slider over an effectively unbounded value (the track widths take
        # any float) is meaningless, and its field would size for 40 digits.
        if finite and all(abs(v) < 1e9 for v in bounds):
            control = ValueSlider(*bounds, decimals, parent, logarithmic=key == "objects.scatter_density")
        else:
            control = FloatSpin(parent)
            if finite:
                control.display_decimals = decimals   # the setting's precision, not f32 round-trip digits
    else:
        control = QLineEdit(parent)
    control.setObjectName(key)
    control.setAccessibleName(label)
    has_numeric_help: bool = modern and isinstance(control, ValueSlider)
    if has_numeric_help:
        control.inner.setAccessibleName(label)
        if control.slider is not None:
            control.slider.setAccessibleName(f"{label} track")
    if not has_numeric_help and not (bespoke and control.toolTip()):
        control.setToolTip(setting.tooltip or setting.label)
    if not bespoke:
        scope.bind(control, key, signal=control.currentIndexChanged if key == "environment.environment" else None)
    apply_theme(control)
    return control
