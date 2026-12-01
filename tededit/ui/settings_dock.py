"""Registry-generated settings widgets. All writes go through MapDocument."""

from __future__ import annotations

import math
from collections.abc import Callable
from copy import deepcopy
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QColor, QFocusEvent, QIcon, QKeyEvent, QPixmap, QValidator
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDockWidget, QFileDialog,
                              QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                              QLineEdit, QPushButton, QScrollArea, QSpinBox,
                              QTabWidget, QVBoxLayout, QWidget)

from .. import fields, kernel
from ..controllers.environment import EnvironmentController, FILL_ANGLE_FIELDS, FILL_ALIGNMENT_REASON
from .bindings import (THUMBNAIL_ICON, ForwardingDock, Links, PendingEdit, PendingIdentity, _swatch, decoration_generation,
                       dock_context, document_edit, read_pending, display_matches, values_equal, prepare_record_edit)
from ..controllers.schema import ANGLE_PRESENTATION, Applicability, NumericPresentation
from ..controllers.terrain import WATER_FIELDS, WATER_NAMES, WATER_NUMERIC_PRESENTATION
from .theme.widgets import format_display, format_edit, parse_edit
from .timers import call_later
from .command_dispatch import CommandDispatcher

if TYPE_CHECKING:
    from ..document import MapDocument
    from ..controllers import Controllers
    from ..controllers.terrain import TextureController
    from .bindings import Binder
    from .main_window import MainWindow


MODERN_FLOAT_DECIMAL_PLACES = 3
EXACT_FLOAT_DECIMAL_PLACES = 55  # Qt must also keep subnormal f32 values.
FLOAT_SPIN_BOUND = 2e40
RGB_CHANNEL_MAX = 255
RGB_CHANNEL_NAMES = ("Red", "Green", "Blue")
COMPACT_FIELD_MIN_WIDTH_PX = 48
FIELD_FLOAT_PRESENTATION = NumericPresentation(display_decimals=MODERN_FLOAT_DECIMAL_PLACES)
RESOURCE_CHOICE_FIELDS = frozenset(("env.skydome_primary", "env.skydome_secondary", "env.weather_scenario"))


class CurrentEnvironmentCombo(QComboBox):
    """Current selects by record index and renames through user text edits in either shell."""

    def __init__(self, controller: EnvironmentController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.controller: EnvironmentController = controller
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.lineEdit().setMaxLength(kernel.ENVIRONMENT_NAME_MAX_PAYLOAD_BYTES - 1)
        self.lineEdit().textEdited.connect(self._on_name_edited)

    def binding_value(self) -> int | None:
        return self.currentData()

    def set_binding_value(self, value: int | None) -> None:
        choices: tuple[tuple[int, str], ...] = self.controller.environment_choices()
        cursor_position: int = self.lineEdit().cursorPosition()
        previous_text: str = self.currentText()
        with QSignalBlocker(self):
            if choices != tuple((self.itemData(index), self.itemText(index)) for index in range(self.count())):
                self.clear()
                for index, name in choices:
                    self.addItem(name, index)
            self.setCurrentIndex(self.findData(value))
            if self.currentText() == previous_text:
                self.lineEdit().setCursorPosition(cursor_position)

    def _on_name_edited(self, name: str) -> None:
        if not self.controller.rename_current(name):
            self.set_binding_value(self.controller.get("environment"))


class FloatSpin(QDoubleSpinBox):
    """Keep tiny f32 values and show enough significant digits to round-trip."""

    def __init__(self, parent: QWidget | None = None, *, presentation: NumericPresentation | None = None) -> None:
        super().__init__(parent)
        self.presentation: NumericPresentation | None = presentation
        self._draft_text: str | None = None
        self._raw_number = 0.
        self.setDecimals(EXACT_FLOAT_DECIMAL_PLACES)
        self.setRange(-FLOAT_SPIN_BOUND, FLOAT_SPIN_BOUND)
        self.setKeyboardTracking(False)
        if presentation is not None:
            self.setAlignment(Qt.AlignmentFlag.AlignRight)
            if presentation.step is not None:
                self.setSingleStep(presentation.step / presentation.display_factor)
            self._register_number_handlers()

    def _register_number_handlers(self) -> None:
        self.lineEdit().textChanged.connect(self._on_number_text_changed)
        self.valueChanged.connect(self._on_number_changed)

    def _on_number_text_changed(self, text: str) -> None:
        self._draft_text = text

    def _on_number_changed(self, value: float) -> None:
        if not self.has_number_draft():
            presentation = self.presentation
            assert presentation is not None
            self._draft_text = format_edit(value, presentation).replace(".", self.locale().decimalPoint())
            self.editingFinished.emit()

    def has_number_draft(self) -> bool:
        return self._draft_text is not None

    def load_number(self, value: float, *, preserve_draft: bool = False) -> None:
        self._raw_number = value
        if preserve_draft and self.has_number_draft():
            return
        self._draft_text = None
        with QSignalBlocker(self):
            self.setValue(value)
        self._show_number()

    def discard_number_draft(self) -> None:
        if self.has_number_draft():
            self.load_number(self._raw_number)

    def check_number_draft(self) -> bool:
        if self._draft_text is None:
            return True
        state, _, _ = self.validate(self._draft_text, len(self._draft_text))
        return state == QValidator.State.Acceptable

    def read_number_draft(self) -> float:
        if self._draft_text is None:
            return self._raw_number
        return self.valueFromText(self._draft_text)

    def _show_number(self) -> None:
        text: str = self._draft_text if self._draft_text is not None else self.textFromValue(self._raw_number)
        line: QLineEdit = self.lineEdit()
        if text != line.text():
            # Refresh and focus formatting must not turn the displayed number into a draft.
            with QSignalBlocker(line):
                line.setText(text)

    def focusInEvent(self, event: QFocusEvent) -> None:
        super().focusInEvent(event)
        if self.presentation is not None:
            self._show_number()
            if event.reason() in (Qt.FocusReason.TabFocusReason, Qt.FocusReason.BacktabFocusReason):
                self.selectAll()

    def focusOutEvent(self, event: QFocusEvent) -> None:
        super().focusOutEvent(event)
        if self.presentation is not None:
            self._show_number()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        super().keyPressEvent(event)
        if self.presentation is not None and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._show_number()

    def stepBy(self, steps: int) -> None:
        presentation = self.presentation
        if presentation is None:
            super().stepBy(steps)
            return
        if not self.check_number_draft():
            return
        current: float = self.read_number_draft()
        delta: Decimal = steps * Decimal(str(self.singleStep()))
        stepped: float = float(Decimal(str(current)) + delta)
        stepped = min(self.maximum(), max(self.minimum(), stepped))
        self._draft_text = format_edit(stepped, presentation).replace(".", self.locale().decimalPoint())
        with QSignalBlocker(self):
            self.setValue(stepped)
        self._show_number()
        self.editingFinished.emit()

    display_decimals = None   # fixed precision for a settings control (controls.build_control)

    def textFromValue(self, value: float) -> str:
        if self.presentation is not None:
            formatter = format_edit if self.hasFocus() else format_display
            return formatter(value, self.presentation).replace(".", self.locale().decimalPoint())
        # Fixed precision for ordinary values; the +-2e40 range ends keep the
        # short form, since the spin sizes itself from them.
        if self.display_decimals is not None and abs(value) < 1e6:
            return f"{value:.{self.display_decimals}f}"
        return format(value, ".12g")

    def valueFromText(self, text: str) -> float:
        if self.presentation is not None:
            return parse_edit(text.replace(self.locale().decimalPoint(), "."), self.presentation)
        return float(text.removesuffix(self.suffix()).strip())

    def validate(self, text: str, pos: int) -> tuple[QValidator.State, str, int]:
        try:
            value = self.valueFromText(text)
            valid = math.isfinite(value) and self.minimum() <= value <= self.maximum()
            rejected = QValidator.State.Intermediate if self.presentation else QValidator.State.Invalid
            state = QValidator.State.Acceptable if valid else rejected
        except ValueError:
            state = QValidator.State.Intermediate
        return state, text, pos


def prepare_material_edit(widget: QWidget, controller: TextureController, name: str, value: object, *,
                          document: MapDocument | None = None, target: dict[str, int] | None = None,
                          refresh: Callable[[], None] | None = None) -> PendingEdit:
    doc = controller.map_document if document is None else document
    target = dict(controller.material_target() if target is None else target)
    value = deepcopy(value)
    def operation(document: MapDocument, _row: int | None) -> bool | None:
        if not values_equal(value, fields.read_value(document, name, target)):
            return document.set_field(name, target, value)
    return document_edit(widget, "texture.layer_material", controller, doc, "map", operation,
                         identity=PendingIdentity(doc, name, tuple(sorted(target.items()))), value=value, refresh=refresh)


def field_tooltip(spec: fields.Field) -> str:
    return f"{spec.name}\nEvidence grade: {spec.grade}\nAccess: {spec.access}"


def is_field_writable(spec: fields.Field, read: Any, document: MapDocument) -> bool:
    # Editable only when the value is readable, the field allows writes, the
    # map is editable, and the field applies to this map kind.
    available: bool = read.state in ("value", "unset")
    return (available and spec.access == "read-write" and document.settings_editable
            and spec.applicability in ("both", document.kind))


class FieldEditor(QWidget):
    def __init__(self, dock: Any, spec: fields.Field, read: Any) -> None:
        super().__init__()
        self.dock, self.spec = dock, spec
        self.displayed_document: MapDocument | None = None
        self.displayed_target: dict[str, int] | None = None
        self.spins = []
        self.line = self.combo = self.unset = self.colour = None
        self.is_resource_choice: bool = spec.name in RESOURCE_CHOICE_FIELDS
        self.scalar = isinstance(read.value, dict) and read.value.get("form") == "scalar"
        # Compact (Modern Tool Details): spins may narrow, and Colour... takes
        # its own row, so a vector field fits the panel.
        compact: bool = getattr(dock, "_compact", False)
        self._compact_colour: bool = compact and spec.codec_name == "vec3_rgb255"
        outer = None
        if compact:
            outer = QVBoxLayout(self)
            outer.setContentsMargins(0, 0, 0, 0)
            if self._compact_colour:
                channels: QWidget = QWidget(self)
                layout = QHBoxLayout(channels)
            else:
                layout = QHBoxLayout()
                outer.addLayout(layout)
        else:
            layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        codec = spec.codec_name
        if codec in ("f32", "f32_degrees", "f32_radians", "vec3_f32",
                     "vec3_rgb255", "vec3_or_scalar_f32", "u8", "u32"):
            count = 3 if codec.startswith("vec3") and not self.scalar else 1
            for index in range(count):
                if codec == "u8":
                    spin = QSpinBox()
                    values = spec.constraints.get("values", (0, 255))
                    spin.setRange(*spec.constraints.get("range", (min(values), max(values))))
                elif codec == "u32":
                    # QSpinBox is signed int32; QDoubleSpinBox represents every
                    # uint32 exactly and gives the same integer stepping UI.
                    spin = QDoubleSpinBox()
                    spin.setDecimals(0)
                    spin.setRange(*spec.constraints.get("range", (0, 0xFFFFFFFF)))
                else:
                    if getattr(dock, "modern_display", False):
                        presentation: NumericPresentation = WATER_NUMERIC_PRESENTATION.get(
                            spec.name.removeprefix("terrain.water_"), FIELD_FLOAT_PRESENTATION)
                        if codec in ("f32_degrees", "f32_radians"):
                            presentation = ANGLE_PRESENTATION
                        spin = FloatSpin(presentation=presentation)
                    else:
                        spin = getattr(dock, "float_spin_class", FloatSpin)()
                    if codec == "vec3_rgb255":
                        spin.setRange(0, 255)
                    elif "range" in spec.constraints:
                        spin.setRange(*spec.constraints["range"])
                    if codec in ("f32_degrees", "f32_radians") and spin.presentation is None:
                        spin.setSuffix(" degrees")
                spin.setKeyboardTracking(False)
                spin.setObjectName(f"{spec.name}.{index}")
                spin.editingFinished.connect(self.commit)
                self.spins.append(spin)
                if compact:
                    spin.setMinimumWidth(COMPACT_FIELD_MIN_WIDTH_PX)
                if self._compact_colour:
                    spin.setAccessibleName(f"{spec.label} · {RGB_CHANNEL_NAMES[index]}")
                layout.addWidget(spin)
            if codec == "vec3_rgb255":
                self.colour = QPushButton("Colour…")
                self.colour.clicked.connect(self.choose_colour)
                (outer or layout).addWidget(self.colour)
        elif codec == "u32_enum":
            self.combo = QComboBox()
            for number, label in spec.constraints["values"].items():
                self.combo.addItem(f"{number}: {label}", label)
            self.combo.activated.connect(self.commit)
            layout.addWidget(self.combo)
        elif self.is_resource_choice:
            self.combo = QComboBox()
            self.combo.setEditable(True)
            self.combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
            self.line = self.combo.lineEdit()
            self.line.setMaxLength(kernel.ENVIRONMENT_NAME_MAX_PAYLOAD_BYTES - 1)
            self.line.editingFinished.connect(self.commit)
            self.line.textEdited.connect(self._on_resource_text_edited)
            self.combo.activated.connect(self._on_resource_activated)
            layout.addWidget(self.combo)
            self.unset = QCheckBox("Unset")
            self.unset.clicked.connect(self.commit)
            layout.addWidget(self.unset)
        elif codec in ("asciiz", "asciiz_or_unset", "asciiz_latin1_or_unset", "latin1", "utf16z"):
            self.line = QLineEdit()
            limit = spec.constraints.get("max_payload", 255)
            self.line.setMaxLength((limit - 2) // 2 if codec == "utf16z" else limit - 1)
            self.line.editingFinished.connect(self.commit)
            layout.addWidget(self.line)
            if spec.name in ("terrain.layer_color", "terrain.layer_normal", "env.cloud_texture"):
                self.resource: QPushButton = QPushButton("Browse...", self)
                self.resource.clicked.connect(self._on_resource_clicked)
                layout.addWidget(self.resource)
            if "unset_sentinel" in spec.constraints:
                self.unset = QCheckBox("Unset")
                self.unset.clicked.connect(self.commit)
                layout.addWidget(self.unset)
        else:
            self.line = QLineEdit()
            self.line.setReadOnly(True)
            layout.addWidget(self.line)
        self.state = QLabel()
        if self._compact_colour:
            self.colour.setText(spec.label)
            self.colour.setAccessibleName(spec.label)
            disclosure: QPushButton = QPushButton("RGB channels", self)
            disclosure.setObjectName("colourChannels")
            disclosure.setCheckable(True)
            disclosure.toggled.connect(channels.setVisible)
            outer.addWidget(disclosure)
            outer.addWidget(channels)
            outer.addWidget(self.state)
            channels.hide()
        else:
            layout.addWidget(self.state)
        tip = field_tooltip(spec)
        self.setToolTip(tip)
        for control in self.findChildren(QWidget):
            control.setToolTip(tip)
        self.setObjectName(spec.name)

    def load(self, read: Any, *, preserve_number_drafts: bool = False) -> None:
        document: MapDocument = self.dock.document
        target: dict[str, int] | None = self.dock.target(self.spec)
        has_same_target: bool = self.displayed_document is document and self.displayed_target == target
        preserve_drafts: bool = preserve_number_drafts and has_same_target
        self.displayed_document = document
        self.displayed_target = dict(target) if target is not None else None
        available = read.state in ("value", "unset")
        writable: bool = is_field_writable(self.spec, read, self.dock.document)
        is_aligned_fill: bool = self.spec.name in FILL_ANGLE_FIELDS and self.dock.controller.get("force_fill")
        if is_aligned_fill:
            writable = False
        self.setStatusTip(FILL_ALIGNMENT_REASON if is_aligned_fill else "")
        self.setEnabled(writable)
        self.state.setText("" if available else read.state + (
            f" ({read.ambiguous_kind})" if read.ambiguous_kind else ""))
        if self.line:
            self.line.setReadOnly(not writable)
            self.line.setText("" if read.value is None else str(read.value))
            self.line.setEnabled(self.is_resource_choice or read.state != "unset")
        if self.unset:
            self.unset.setChecked(read.state == "unset")
        if self.combo:
            if self.is_resource_choice:
                names: set[str] = set(self.dock.controller.resource_choices(self.spec.name))
                for target in self.spec.targets:
                    name: object = fields.read_value(self.dock.document, self.spec.name, target)
                    if isinstance(name, str):
                        names.add(name)
                with QSignalBlocker(self.combo):
                    self.combo.clear()
                    self.combo.addItem("", None)
                    for name in sorted(names):
                        self.combo.addItem(name, name)
            self.combo.setCurrentIndex(self.combo.findData(read.value))
        if self.spins and read.state == "value":
            value = read.value["value"] if self.scalar else read.value
            values = value if len(self.spins) == 3 else (value,)
            for spin, number in zip(self.spins, values):
                shown: float = number * RGB_CHANNEL_MAX if self.spec.codec_name == "vec3_rgb255" else number
                if isinstance(spin, FloatSpin) and spin.presentation is not None:
                    spin.load_number(shown, preserve_draft=preserve_drafts)
                else:
                    spin.setValue(shown)
        elif not preserve_drafts:
            self.discard_number_drafts()
        if self.colour and read.state == "value":
            self._paint_colour(read.value)

    def value(self, *, pending: bool = False) -> object:
        current = fields.read_value(self.displayed_document, self.spec.name, self.displayed_target)
        if self.spins:
            previous = current["value"] if self.scalar else current
            previous = previous if len(self.spins) == 3 else (previous,)
            rgb = self.spec.codec_name == "vec3_rgb255"
            values = []
            for spin, old in zip(self.spins, previous):
                if isinstance(spin, FloatSpin) and spin.presentation is not None:
                    if spin.has_number_draft():
                        values.append(read_pending(spin, "environment.fields") / (RGB_CHANNEL_MAX if rgb else 1))
                    else:
                        values.append(old)
                    continue
                shown = old * 255 if rgb else old
                new = read_pending(spin, "environment.fields")
                values.append(old if display_matches(spin, shown) else new / (255 if rgb else 1))
            values = tuple(values)
            if self.scalar:
                return {"form": "scalar", "value": values[0]}
            if self.spec.codec_name in ("u8", "u32"):
                return int(values[0])
            return values if len(values) == 3 else values[0]
        if self.unset and self.unset.isChecked():
            return None
        if self.is_resource_choice:
            return self.combo.currentText() or None
        if self.combo:
            return self.combo.currentData()
        return self.line.text()

    def _on_resource_activated(self, _index: int) -> None:
        self.unset.setChecked(not self.combo.currentText())
        self.commit()

    def _on_resource_text_edited(self, name: str) -> None:
        self.unset.setChecked(not name)

    def commit(self, *_: object) -> None:
        presented: list[FloatSpin] = [spin for spin in self.spins
                                      if isinstance(spin, FloatSpin) and spin.presentation is not None]
        if presented and not any(spin.has_number_draft() for spin in presented):
            return  # An untouched exact field must not rewrite the stored high-precision value.
        if any(not spin.check_number_draft() for spin in presented):
            return  # The pending-edits gate still reports the invalid draft.
        if self.isEnabled() and not self.dock._loading:
            if getattr(self, "water_adapter", None) is not None:
                self.water_adapter.commit()
            else:
                self.dock.commit(self.spec, self.value())
            self.discard_number_drafts()

    def discard_number_drafts(self) -> None:
        for spin in self.spins:
            if isinstance(spin, FloatSpin) and spin.presentation is not None:
                spin.discard_number_draft()

    def _on_resource_clicked(self, _checked: bool = False) -> None:
        from .resource_dialog import AvailableResourcesDialog, ResourceChoice
        document: MapDocument = self.displayed_document
        hub: Controllers = self.dock.controller.hub
        host: MainWindow = hub.host
        names: set[str] = set(host.texture_catalog or ())
        names.update(filter(None, document.layer_names))
        dialog: AvailableResourcesDialog = AvailableResourcesDialog(
            names, self.line.text(), colour=self.spec.name == "terrain.layer_color", parent=self)
        if dialog.exec() == QDialog.DialogCode.Accepted and document is hub.environment.map_document:
            choice: ResourceChoice = dialog.choice()
            hub.environment.commit_resource(self.spec.name, self.displayed_target, choice.name,
                                                 choice.initialize_matching_bump)
            self.dock.refresh()
        dialog.deleteLater()

    def choose_colour(self):
        """Open the live-preview colour dialog (I11): the view follows the
        picker, OK writes one entry, Cancel restores."""
        from .colour_dialog import ColourPreviewer
        current = fields.read_value(self.displayed_document, self.spec.name, self.displayed_target)
        adapter = getattr(self, "water_adapter", None)
        controller = adapter.controller if adapter is not None else self.dock.controller
        self._colour_previewer = ColourPreviewer(
            self, controller, self.spec.name, paint=self._paint_colour,
            commit=self._commit_colour, restore=self._restore_colour, preserve_unchanged=self._compact_colour)
        self._colour_previewer.open(current if current is not None else (0., 0., 0.), self.spec.label)

    @property
    def colour_dialog(self):
        previewer = getattr(self, "_colour_previewer", None)
        return previewer.dialog if previewer is not None else None

    def _paint_colour(self, rgb: tuple[float, float, float]) -> None:
        colour: QColor = QColor.fromRgbF(*rgb)
        if self._compact_colour:
            swatch: QPixmap = QPixmap(self.colour.iconSize())
            swatch.fill(colour)
            self.colour.setIcon(QIcon(swatch))
        else:
            self.colour.setStyleSheet(f"background-color: {colour.name()}")

    def _commit_colour(self, rgb):
        adapter = getattr(self, "water_adapter", None)
        if adapter is not None:                 # the Water record contract (refresh, applicability)
            adapter.controller.set(adapter.name, tuple(rgb))
            adapter.refresh()
        else:
            self.dock.commit(self.spec, tuple(rgb))

    def _restore_colour(self):
        current = fields.read_value(self.displayed_document, self.spec.name, self.displayed_target)
        if current is not None:
            self._paint_colour(current)


class WaterFieldAdapter:
    """Bind the existing FieldEditor to the Water record contract."""

    def __init__(self, editor, controller, name, scope):
        self.editor, self.controller, self.name, self.scope = editor, controller, name, scope
        self.tip = editor.toolTip()
        editor.water_adapter = self
        scope.register_editor(f"water.{name}", editor, prepare=self.prepare_pending)
        scope._links.connect(controller.changed, self._changed)

    def _changed(self, name: str) -> None:
        if name == self.name:
            self.refresh(preserve_number_drafts=True)

    def refresh(self, *, preserve_number_drafts: bool = False) -> None:
        if self.scope._binder._suspended or self.editor.dock._loading:
            return
        dock: EnvironmentEditor = self.editor.dock
        dock._loading = True
        try:
            self.editor.load(fields.read_field(dock.document, self.controller.field_for(self.name)),
                             preserve_number_drafts=preserve_number_drafts)
        finally:
            dock._loading = False
        self.apply_state()

    def apply_state(self):
        """An Unused field (Decision 11) is inert in this mode: disabled, with
        the reason as its tooltip; the value stays displayed and stored."""
        editor = self.editor
        if self.controller.is_unused(self.name):
            editor.setEnabled(False)
            editor.setToolTip(self.controller.record_applicability(self.name).reason)
        elif editor.toolTip() != self.tip:
            editor.setToolTip(self.tip)

    def commit(self):
        accepted = self.controller.set(self.name, self.editor.value())
        self.refresh()
        return accepted

    def prepare_pending(self) -> list[PendingEdit]:
        editor = self.editor
        if not editor.isEnabled():
            return []
        value = editor.value(pending=True)
        if values_equal(value, self.controller.get(self.name)):
            return []
        focus = editor.spins[0] if editor.spins else editor.line or editor.combo or editor
        return [prepare_record_edit(focus, f"water.{self.name}", self.controller, value,
                                    refresh=editor.discard_number_drafts)]

    def release(self):
        self.editor.water_adapter = None


class SettingsDock(ForwardingDock):
    def __init__(self, parent=None, controllers=None, binder=None):
        super().__init__("Settings", parent)
        self.setObjectName("settingsDock")
        controllers, binder = dock_context(parent, controllers, binder)
        self._mount(EnvironmentEditor, None, controllers=controllers, binder=binder)


class EnvironmentEditor(QWidget):
    """Environments, map field groups with their targets, and Material Sets;
    shared by the Legacy Settings dock and Modern Tool Details. The page is
    rebuilt per document inside this widget (self.body)."""

    def __init__(self, parent: QWidget | None = None, controllers: Controllers | None = None,
                 binder: Binder | None = None, *, follow_map: bool = False, compact: bool = False,
                 modern_display: bool | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("environmentEditor")
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self.body = None
        self.controllers, self.binder = dock_context(parent, controllers, binder)
        self.binder = self.binder.scope(self)
        self.controller = self.controllers.environment
        self._page_binder = None
        self.binder.register_editor("environment.fields", self, prepare=self.prepare_pending)
        self.binder.register_editor("texture.layer_material", self, prepare=self.prepare_material_pending)
        for name in WATER_NAMES:
            self.binder.register_editor(f"water.{name}", self)
        self.binder.register_editor("environment.targets", self)
        self._links = Links()
        self._links.connect(self.controller.status, self._status)
        self._links.connect(self.controller.changed, self._controller_changed)
        self._links.connect(self.controllers.texture.changed, self._texture_changed)
        # Slot thumbnails (QOL 2.5): the texture controller refreshes when they arrive or are cleared.
        self._links.connect(self.controllers.texture.availability_changed, self._redecorate_slots)
        self._slot_decoration = None
        self._links.connect(self.controllers.water.changed, self._water_changed)
        self.water_labels = {}   # water setting name -> the row's QLabel (relabelled per Render Mode)
        self._follow_map, self._stale = follow_map, False
        # Compact (Modern Tool Details): labels above fields, and the outer
        # panel scrolls instead of a scroll area per field group.
        self._compact = compact
        self.modern_display: bool = compact if modern_display is None else modern_display
        if follow_map:
            # Modern's Tool Details page has no dock configure to follow maps.
            self._links.connect(self.controllers.session.document_replaced, self._map_replaced)
        self.document = None
        self.editors, self.selectors = {}, {}
        self.environment_buttons = {}
        self.material_set_buttons = {}
        self.environment_current = self.environment_available = None
        self._loading = False
        self._deferred = False
        self.configure(self.controller.map_document)

    def configure(self, document, *, defer=False):
        self._stale = False   # a deferred page refreshes when it is built
        if defer and document is not None:
            # Retire the previous document's editors and pending bindings now.
            # Build the replacement page only when its hidden dock is exposed.
            self.configure(None)
            self.document = document
            self._deferred = True
            self.controllers.water.configure(document)
            self.controllers.texture.configure(document)
            self.controller.configure(document)
            return
        self._deferred = False
        # Replacing the page moves focus off the old editors, whose
        # editingFinished would otherwise commit against the new document.
        was_loading = self._loading
        self._loading = True
        try:
            built = self._configure(document)
        finally:
            self._loading = was_loading
        if built:
            self.refresh(force=True)   # new editors hold no values until loaded

    def showEvent(self, event):
        self.realize()
        if self._stale:
            self._stale = False
            self.refresh(force=True)
        super().showEvent(event)

    def realize(self):
        """Build a page deferred while hidden (at its show, or the Tool Details
        idle prebuild)."""
        if self._deferred:
            self.configure(self.document)

    def show_group(self, group):
        """Select the page of a field group ("Map", "Water", ...); False when
        the current document has no such group."""
        self.realize()
        if self._compact:
            page: QWidget | None = self.groups.get(group)
            if page is None:
                return False
            ancestor: QWidget | None = self.parentWidget()
            while ancestor is not None and not isinstance(ancestor, QScrollArea):
                ancestor = ancestor.parentWidget()
            if ancestor is not None:
                ancestor.ensureWidgetVisible(page)
            return True
        tabs = getattr(self, "tabs", None)
        if tabs is None:
            return False
        title = group.replace("/", " · ")
        for index in range(tabs.count()):
            if tabs.tabText(index) == title:
                tabs.setCurrentIndex(index)
                return True
        return False

    def _refresh_stale(self):
        if self._stale and self._page_binder is not None:   # not after release()
            self.refresh(force=True)

    def _map_replaced(self, kind, document):
        if kind == "map" and document is not self.document:
            self.configure(document, defer=not self.isVisible())

    def _configure(self, document: MapDocument | None) -> bool | None:
        if self.document is not None and self.refresh in self.document.callbacks:
            self.document.callbacks.remove(self.refresh)
        self.document = document
        self.controllers.water.configure(document)
        if not self.controllers.texture._has_configuration or self.controllers.texture.map_document is not document:
            self.controllers.texture.configure(document)
        if self._page_binder is not None:
            self._page_binder.release()
            self._page_binder = None
        old = self.body
        if old is not None:
            self._layout.removeWidget(old)
        body = QWidget()
        layout = QVBoxLayout(body)
        self.tabs: QTabWidget | None = None if self._compact else QTabWidget()
        self.groups: dict[str, QWidget] = {}
        self.group_layout: QVBoxLayout = layout
        self.notice = QLabel()
        self.notice.setWordWrap(True)
        if self.tabs is not None:
            layout.addWidget(self.tabs)
        layout.addWidget(self.notice)
        self.body = body
        self._layout.addWidget(body)
        if old is not None:
            old.deleteLater()
        self.editors, self.selectors = {}, {}
        self.water_labels = {}
        self.environment_buttons = {}
        self.material_set_buttons = {}
        self.environment_current = self.environment_available = None
        if not self.controller._has_configuration or document is not self.controller.map_document:
            self.controller.configure(document)
        self._page_binder = self.binder.scope(body)
        if document is None:
            self._build_environments()
            # Keep real registrations for coverage without changing Legacy's
            # empty panel or its initial layout/viewport size.
            while self.tabs is not None and self.tabs.count():
                page = self.tabs.widget(0)
                self.tabs.removeTab(0)
                page.hide()
            for action in ("save", "load"):
                button = QPushButton(f"Material Set {action.capitalize()}...")
                self.material_set_buttons[action] = button
                layout.addWidget(button)
                button.hide()
                self._page_binder.bind_command(button, f"materials.{action}", run=False)
            if not self._compact:
                holder = QWidget(body)
                self._add_slot_tools(QFormLayout(holder))
                layout.addWidget(holder)
                holder.hide()
            body.setEnabled(False)
            return
        groups = {}
        try:
            specs = fields.list_fields(document)
        except Exception as exc:
            # Partial viewer documents may have no reliable bytes/header.
            # Settings must not prevent the other readable surfaces opening.
            self.notice.setText(f"Settings unavailable: {kernel.error_message(exc)}")
            body.setEnabled(False)
            return
        self._build_environments()
        for spec in specs:
            groups.setdefault(spec.group, []).append(spec)
        for group, specs in groups.items():
            page: QWidget = QGroupBox(group.replace("/", " \u00b7 ")) if self._compact else QWidget()
            self.groups[group] = page
            form = QFormLayout(page)
            if self._compact:
                form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
            if (not self._compact and any(s.name.startswith("env.") for s in specs)) or group == "Layer materials":
                selector = QComboBox()
                self.selectors[group] = selector
                caption = "Layer slot" if group == "Layer materials" else "Environment index"
                if group == "Layer materials":
                    selector.setObjectName("layerSlotSelector")
                    selector.setIconSize(THUMBNAIL_ICON)    # the colour swatch, then the thumbnail
                selector.setToolTip(f"{caption} the fields below edit")
                form.addRow(caption, selector)
                selector.currentIndexChanged.connect(lambda *_, g=group, s=selector: self._target_chosen(g, s))
            if group == "Layer materials":
                for action in ("save", "load"):
                    button = QPushButton(f"Material Set {action.capitalize()}...")
                    button.setObjectName(f"material_set_{action}")
                    self.material_set_buttons[action] = button
                    form.addRow(button)
                    self._page_binder.bind_command(button, f"materials.{action}", run=False)
                    self._page_binder._links.connect(button.clicked, lambda checked=False, action=action: self._material_set_action(action))
                if not self._compact:
                    self._add_slot_tools(form)
            for spec in specs:
                target = spec.targets[0] if spec.targets else None
                editor = FieldEditor(self, spec, fields.read_field(document, spec.name, target))
                self.editors[spec.name] = editor
                if spec.name in WATER_FIELDS.values():
                    name = next(n for n, field in WATER_FIELDS.items() if field == spec.name)
                    WaterFieldAdapter(editor, self.controllers.water, name, self._page_binder)
                    form.addRow(self.controllers.water.label_for(name), editor)
                    self.water_labels[name] = form.labelForField(editor)
                    continue
                if editor._compact_colour:
                    form.addRow(editor)
                else:
                    form.addRow(spec.label, editor)
            if self._compact:
                self.group_layout.addWidget(page)
                continue
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(page)
            self.tabs.addTab(scroll, group.replace("/", " · "))
        document.callbacks.append(self.refresh)
        return True

    def _add_slot_tools(self, form):
        """The slot tools (X2) on Legacy's Layer materials page: Replace's two
        slots and scope, the usage table and its Replace, Swap and Clear
        unused buttons. Modern shows them in the Texture Material Settings
        group instead (its Environment page is compact)."""
        from .slot_usage import SlotUsage, register
        texture = self.controllers.texture
        self.slot_tools = {}
        for name in ("slot_from", "slot_to", "slot_scope"):
            key = f"texture.{name}"
            setting = texture.setting(name)
            combo = QComboBox()
            combo.setObjectName(key)
            combo.setToolTip(setting.tooltip or setting.label)
            form.addRow(setting.label, combo)
            self._page_binder.bind(combo, key)
            self.slot_tools[key] = combo
        usage = SlotUsage(texture)
        form.addRow(usage)
        register(self._page_binder, "texture.slot_usage", usage)
        usage.bind_commands(self._page_binder)
        self.slot_usage = usage

    def _build_environments(self) -> None:
        page: QWidget = QGroupBox("Environment") if self._compact else QWidget()
        self.groups["Environment"] = page
        form = QFormLayout(page)
        if self._compact:
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        self.environment_available = QLabel()
        self.environment_available.setObjectName("environmentAvailable")
        if self._compact:
            self.environment_available.setWordWrap(True)
        form.addRow("Available", self.environment_available)
        self.environment_current = CurrentEnvironmentCombo(self.controller)
        self.environment_current.setObjectName("currentEnvironment")
        form.addRow("Current environment", self.environment_current)
        self._page_binder.bind(self.environment_current, "environment.environment",
                               signal=self.environment_current.currentIndexChanged)
        self.force_fill: QCheckBox = QCheckBox("Force Fill Light Alignment")
        form.addRow(self.force_fill)
        self._page_binder.bind(self.force_fill, "environment.force_fill")
        for key, caption in (("add", "Add"), ("remove", "Remove"), ("mirror_sun", "Mirror Sun"),
                             ("save", "Save..."), ("load", "Load..."), ("merge", "Merge...")):
            button = QPushButton(caption)
            button.setObjectName(f"environment_{key}")
            self.environment_buttons[key] = button
            form.addRow("Environment Set" if key == "save" else "", button)
            if key in ("save", "load", "merge"):
                self._page_binder.bind_command(button, f"environment.{key}", run=False)
                self._page_binder._links.connect(button.clicked, lambda checked=False, action=key: self._environment_action(action))
            else:
                self._page_binder.bind_command(button, f"environment.{key}")
        if self._compact:
            self.group_layout.addWidget(page)
        else:
            self.tabs.addTab(page, "Environment")



    def _refresh_texture_selector(self):
        # The brush picker shows the reopened layer names (material-set load, undo).
        self.controllers.texture.request_refresh()



    def target(self, spec: fields.Field) -> dict[str, int] | None:
        if self._compact and spec.name.startswith("env."):
            index: int | None = self.controller.get("environment")
            if index is not None:
                return {"env": index}
            # A map without one readable current marker has no Current; edit the first environment, as the
            # compact page's environment selector did before Nature fields followed Current.
            first_target: dict[str, int] | None = spec.targets[0] if spec.targets else None
            return dict(first_target) if first_target is not None else None
        selector = self.selectors.get(spec.group)
        return selector.currentData() if selector is not None else None

    def refresh(self, *_, force=False):
        if self._loading or self._deferred or self.document is None:
            return
        change = getattr(self.document, "change", None)
        if (not force and change is not None and not change.full and not change.settings_changed
                and not change.saving):
            return      # objects, features and planes are not settings reads (settings_revision)
        if self._follow_map and not force and not self.isVisible():
            # Modern's hidden page: one refresh at idle after a burst of edits.
            if not self._stale:
                self._stale = True
                call_later(250, self, self._refresh_stale)
            return
        self._stale = False
        self._loading = True
        try:
            current = fields.view(self.document)
            # Record edits change targets after the editors were constructed.
            specs_by_name = {spec.name: spec for spec in fields.list_fields(self.document)}
            for editor in self.editors.values():
                editor.spec = specs_by_name[editor.spec.name]
            self._refresh_environments(current)
            self._refresh_texture_selector()
            for group, selector in self.selectors.items():
                selected = (self.controller.get("targets") or {}).get(group)
                specs = [editor.spec for editor in self.editors.values() if editor.spec.group == group]
                targets = specs[0].targets
                blocked = selector.blockSignals(True)
                slots = group == "Layer materials"
                texture = self.controllers.texture
                try:
                    selector.clear()
                    for target in targets:
                        label = (f"{target['slot']}: {current.get('terrain.layer_color', target).value or '(unset)'}"
                                 if slots else str(target["env"]))
                        if slots:
                            # The swatch alone (the placeholder) until the slot's
                            # thumbnail for its current name has arrived (QOL 2.5).
                            selector.addItem(_swatch(target["slot"], texture), label, target)
                        else:
                            selector.addItem(label, target)
                    if slots:
                        self._slot_decoration = decoration_generation(texture)
                    selector.setCurrentIndex(selector.findData(selected))
                    selector.setEnabled(self.document.settings_editable and bool(targets))
                finally:
                    selector.blockSignals(blocked)
            for editor in self.editors.values():
                read = current.get(editor.spec.name, self.target(editor.spec))
                editor.load(read, preserve_number_drafts=self.modern_display)
                adapter = getattr(editor, "water_adapter", None)
                if adapter is not None:
                    adapter.apply_state()
        finally:
            self._loading = False
        self._relabel_water()

    def _water_changed(self, name):
        if name in self.controllers.water.RELABEL_ON:
            self._relabel_water()

    def _relabel_water(self):
        """Decision 11: the water rows re-read their labels and Unused state
        when the Render Mode changes; the values stay."""
        water = self.controllers.water
        for name, label in self.water_labels.items():
            text = water.label_for(name)
            if label.text() != text:
                label.setText(text)
            if self._compact:
                visible: bool = not water.is_unused(name)
                label.setVisible(visible)
                self.editors[water.field_for(name)].setVisible(visible)
            adapter = getattr(self.editors.get(water.field_for(name)), "water_adapter", None)
            if adapter is not None and not self._loading:
                adapter.apply_state()

    def release(self):
        self._stale = False
        if getattr(self, "binder", None) is not None:
            self.binder.release()
        if getattr(self, "document", None) is not None and self.refresh in self.document.callbacks:
            self.document.callbacks.remove(self.refresh)
        if getattr(self, "_page_binder", None) is not None:
            self._page_binder.release()
            self._page_binder = None
        if getattr(self, "_links", None) is not None:
            self._links.release()

    def _controller_changed(self, name: str) -> None:
        if name in ("targets", "environment", "force_fill", "resource_choices"):
            self.refresh(force=True)

    def _redecorate_slots(self):
        """Re-draw the Layer slot icons when the slot thumbnails changed (they
        were decoded and downscaled on a worker; this only paints icons)."""
        selector = self.selectors.get("Layer materials")
        texture = self.controllers.texture
        generation = decoration_generation(texture)
        if selector is None or self._loading or generation == self._slot_decoration:
            return
        self._slot_decoration = generation
        for index in range(selector.count()):
            target = selector.itemData(index)
            if target is not None:
                selector.setItemIcon(index, _swatch(target["slot"], texture))

    def _texture_changed(self, name):
        selector = self.selectors.get("Layer materials")
        if (name == "slot" and not self._loading and selector is not None
                and selector.currentData() != self.controllers.texture.material_target()):
            self.refresh()

    def _target_chosen(self, group, selector):
        if not self._loading:
            targets = dict(self.controller.get("targets") or {})
            targets[group] = selector.currentData()
            self.controller.set("targets", targets)
            if group == "Layer materials" and selector.currentData() is not None:
                self.controllers.texture.set("slot", selector.currentData()["slot"])
            self.refresh()

    def _status(self, level, text):
        if level == "notice":
            self.notice.setText(text)
        elif level == "ok":
            self.notice.clear()

    def _material_set_action(self, action):
        if self._loading:
            return
        dispatcher = getattr(self.controllers.host, "command_dispatcher", None) or CommandDispatcher(self)
        result = dispatcher.dispatch(f"materials.{action}")
        self.refresh()
        return result

    def _environment_action(self, action):
        if self._loading:
            return
        dispatcher = getattr(self.controllers.host, "command_dispatcher", None) or CommandDispatcher(self)
        result = dispatcher.dispatch(f"environment.{action}")
        self.refresh()
        return result

    def _refresh_environments(self, current):
        if self.environment_current is None:
            return
        count, error = self.controller.environment_count()
        if self._compact:
            availability: Applicability = self.controller.environment_applicability()
            error = availability.reason if not availability.enabled else error
        if error:
            self.environment_available.setText(error if self._compact else "Unavailable")
        else:
            self.environment_available.setText(str(count))
        self.controller.reload()

    def commit(self, spec, value):
        editor = self.editors[spec.name]
        doc, target = (editor.displayed_document, editor.displayed_target) if spec.group == "Layer materials" else (
            self.document, self.target(spec))
        if not values_equal(value, fields.read_value(doc, spec.name, target)):
            if spec.name in WATER_FIELDS.values():
                name = next(n for n, field in WATER_FIELDS.items() if field == spec.name)
                self.controllers.water.set(name, value)
            elif spec.group == "Layer materials":
                if editor.displayed_document is not self.controllers.texture.map_document:
                    self.controllers.texture.report("warning", "The material editor's document was replaced")
                    return
                self.controller.commit_field(spec.name, editor.displayed_target, value)
            else:
                self.controller.commit_field(spec.name, target, value)
            self.refresh()

    def prepare_pending(self) -> list[PendingEdit]:
        # A stale hidden page would report its old values as pending edits.
        self._refresh_stale()
        doc, edits = self.document, []
        if doc is None:
            return edits
        for editor in self.editors.values():
            if editor.spec.group == "Layer materials" or editor.spec.name in WATER_FIELDS.values():
                continue
            if not editor.isEnabled():
                continue
            if editor.line is not None and editor.line.isEnabled():
                read_pending(editor.line, "environment.fields")
            value = editor.value(pending=True)
            name = editor.spec.name
            selected = self.target(editor.spec)
            target = dict(selected) if selected is not None else None
            if values_equal(value, fields.read_value(doc, name, target)):
                continue
            focus = editor.spins[0] if editor.spins else editor.line or editor.combo or editor

            def operation(d: MapDocument, _: int | None, n: str = name,
                          t: dict[str, int] | None = target, v: object = value) -> bool | None:
                # A previous pending commit can refresh the model. Do not
                # stage an equal value (which could repair unrelated mirrors).
                if not values_equal(v, fields.read_value(d, n, t)):
                    return self.controller.apply_field(d, n, t, v)

            def refresh_after_commit(field_editor: FieldEditor = editor) -> None:
                field_editor.discard_number_drafts()
                self.refresh()

            edits.append(document_edit(focus, "environment.fields", self.controller, doc, "map",
                                       operation, identity=PendingIdentity(doc, name, tuple(sorted((target or {}).items()))),
                                       value=value, refresh=refresh_after_commit))
        return edits

    def prepare_material_pending(self):
        self._refresh_stale()
        edits = []
        for editor in self.editors.values():
            if editor.spec.group != "Layer materials" or not editor.isEnabled():
                continue
            value = editor.value(pending=True)
            name = editor.spec.name
            doc, target = editor.displayed_document, editor.displayed_target
            if not values_equal(value, fields.read_value(doc, name, target)):
                focus = editor.spins[0] if editor.spins else editor.line or editor.combo or editor
                edits.append(prepare_material_edit(focus, self.controllers.texture, name, value,
                                                  document=doc, target=target, refresh=editor.discard_number_drafts))
        return edits
