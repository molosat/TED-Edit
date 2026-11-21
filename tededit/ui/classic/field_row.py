"""Generic Classic field rows reuse the existing kernel codecs and pending edits.
M4 changes their presentation, not their values or transaction targets.
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

from PySide6.QtCore import QRect, QRectF, QSignalBlocker, Qt
from PySide6.QtGui import QFont, QShowEvent, QColor, QPainter, QPaintEvent
from PySide6.QtWidgets import QCheckBox, QComboBox, QLabel, QSizePolicy, QVBoxLayout, QWidget

from ... import fields
from ..bindings import PendingEdit, _write_text, document_edit, values_equal
from ..settings_dock import FieldEditor, field_tooltip, is_field_writable, prepare_material_edit
from .float_spin import ClassicFloatSpin, SPIN_FONT_SIZE_PT, STORED_VALUE_LABEL
from .swatch_button import SwatchButton, RGB

if TYPE_CHECKING:
    from ...controllers import Controllers
    from ...controllers.environment import EnvironmentController
    from ...document import MapDocument
    from ..bindings import _BindingScope
    from ..shells.legacy import LegacyShell
    from .page_editors import TextureResource
    from .pane import ClassicPage

FIELD_MARGIN_PX = 0
SWATCH_BEVEL_WIDTH_PX = 2
SWATCH_EDGE_WIDTH_PX = 2 / 1.5
SWATCH_HIGHLIGHT_WIDTH_PX = 2 / 1.5
SWATCH_HIGHLIGHT_COLOUR = "#e3e3e3"
# Terrain diffuse/specular store RGB colours as vec3_f32 rather than vec3_rgb255.
COLOUR_FIELD_NAMES = {"terrain.layer_diffuse", "terrain.layer_specular"}
CHECKBOX_FIELD_NAMES = {"terrain.layer_lock", "terrain.layer_hard_edge", "terrain.layer_hole", "env.fog_enabled"}
RESOURCE_FIELD_NAMES = {"terrain.layer_color", "terrain.layer_normal", "env.cloud_texture"}
COMBO_FIELD_NAMES = {"env.skydome_primary", "env.skydome_secondary", "env.weather_scenario"}


class ClassicSwatchButton(SwatchButton):
    def paintEvent(self, _event: QPaintEvent) -> None:
        painter: QPainter = QPainter(self)
        colour: QColor = (QColor.fromRgbF(*self._painted)
            if self._painted is not None and not self.is_out_of_range() else self.palette().base().color())
        is_flat: bool = bool(self.property("legacyFlatSwatch"))
        face: QRect = self.rect()
        if is_flat:
            painter.fillRect(face, QColor("#f0f0f0"))
            face.adjust(SWATCH_BEVEL_WIDTH_PX, SWATCH_BEVEL_WIDTH_PX, -SWATCH_BEVEL_WIDTH_PX, -SWATCH_BEVEL_WIDTH_PX)
        painter.fillRect(face, colour)
        if not is_flat:
            # Filled bands reach the widget boundary at fractional display scales.
            # Integer pen centres left a coloured row outside the lower/right bevel.
            bounds: QRectF = QRectF(self.rect())
            painter.fillRect(bounds, QColor("white"))
            painter.fillRect(bounds.adjusted(0, 0, -SWATCH_HIGHLIGHT_WIDTH_PX, -SWATCH_HIGHLIGHT_WIDTH_PX), QColor(SWATCH_HIGHLIGHT_COLOUR))
            painter.fillRect(QRectF(0, 0, bounds.width(), SWATCH_BEVEL_WIDTH_PX), QColor("#696969"))
            painter.fillRect(QRectF(0, 0, SWATCH_BEVEL_WIDTH_PX, bounds.height()), QColor("#696969"))
            painter.fillRect(QRectF(0, 0, bounds.width(), SWATCH_EDGE_WIDTH_PX), QColor("#a0a0a0"))
            painter.fillRect(QRectF(0, 0, SWATCH_EDGE_WIDTH_PX, bounds.height()), QColor("#a0a0a0"))
            painter.fillRect(bounds.adjusted(SWATCH_BEVEL_WIDTH_PX, SWATCH_BEVEL_WIDTH_PX,
                -SWATCH_BEVEL_WIDTH_PX, -SWATCH_BEVEL_WIDTH_PX), colour)
        if self.is_out_of_range():
            painter.setPen(QColor("black"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "!")
        painter.end()


class ClassicField(QWidget):
    _compact = True
    float_spin_class = ClassicFloatSpin

    def __init__(self, page: ClassicPage, name: str, key: str, parent: QWidget) -> None:
        super().__init__(parent)
        shell: LegacyShell = page.pane.shell
        self.page: ClassicPage = page
        self._links = page._links
        self.shell = shell
        self.name = name
        self.key = key
        self.controller: EnvironmentController = shell.window.controllers.environment
        self.document: MapDocument | None = None
        self.editor: FieldEditor | None = None
        self._field_spec: fields.Field | None = None
        self._displayed_target: dict[str, int] | None = None
        self.swatch: SwatchButton | None = None
        self.checkbox: QCheckBox | None = None
        self.resource: TextureResource | None = None
        self.choice: QComboBox | None = None
        self._loading = False
        self._refusal_reason = ""
        self._signature: tuple[object, ...] | None = None
        self._choice_names: tuple[str, ...] | None = None
        self.layout_box = QVBoxLayout(self)
        self.layout_box.setContentsMargins(FIELD_MARGIN_PX, FIELD_MARGIN_PX, FIELD_MARGIN_PX, FIELD_MARGIN_PX)
        self.layout_box.setSpacing(FIELD_MARGIN_PX)
        self.notice = QLabel("Open a map to edit this field", self)
        self.notice.setWordWrap(True)
        self.layout_box.addWidget(self.notice)
        self._build_field_presentation()
        self.scope: _BindingScope = page.scope.scope(self)
        self.scope.register_editor(key, self, prepare=self.prepare_pending)
        self._register_handlers()

    def _register_handlers(self) -> None:
        # The page owns controller/document invalidation, so hidden fields have
        # no per-field signal work. Status still records transaction refusals.
        self._links.connect(self.controller.status, self._on_environment_status)
        if self.checkbox is not None:
            self._links.connect(self.checkbox.clicked, self._on_checkbox_clicked)
        if self.resource is not None:
            self._links.connect(self.resource.choose.clicked, self._on_resource_clicked)
        if self.choice is not None:
            self._links.connect(self.choice.activated, self._on_choice_activated)
            self._links.connect(self.choice.lineEdit().editingFinished, self._on_choice_editing_finished)

    def _on_environment_status(self, level: str, text: str) -> None:
        if level in ("notice", "warning", "error", "ok"):
            self._refusal_reason = text if level != "ok" else ""
            # Invalidate the next refresh for status alone; hidden rows defer notice writes until shown.
            self._signature = None
            if self.isVisible():
                _write_text(self.notice, self._refusal_reason)
                self.notice.setVisible(bool(self._refusal_reason))

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        # Expanding an advanced group has no controller notification to replay its latest status.
        self.refresh()

    def target(self, spec: fields.Field) -> dict[str, int] | None:
        hub: Controllers = self.shell.window.controllers
        if self.key == "texture.layer_material":
            return hub.texture.material_target()
        if spec.name.startswith("env."):
            index: int | None = self.controller.get("environment")
            return {"env": index} if index is not None else None
        return None

    def refresh(self) -> None:
        if not self.scope.is_active() or self.shell.window.interface_switcher.pending is not None:
            self._signature = None
            return
        document: MapDocument | None = self.controller.map_document
        # The immutable record preview identifies edits without serializing the map.
        signature: tuple[object, ...] = (document, getattr(document, "_object_preview_bytes", None),
                                         self.controller.get("environment"),
                                         self.controller.get("force_fill"),
                                         self.controller.resource_choices(self.name),
                                         self.shell.window.controllers.texture.get("slot"))
        if self._signature == signature:
            return
        self._signature = signature
        self.document = document
        if document is None:
            self.notice.show()
            self.setToolTip("Open a map to edit this field")
            self.setEnabled(False)
            return
        spec: fields.Field | None = self.page.get_field_spec(document, self.name)
        if spec is None:
            self.notice.setText("This field is unavailable on this map")
            self.notice.show()
            self.setToolTip(self.notice.text())
            self.setEnabled(False)
            return
        self._loading = True
        try:
            read: Any = fields.read_field(document, self.name, self.target(spec))
            is_colour: bool = spec.codec_name == "vec3_rgb255" or spec.name in COLOUR_FIELD_NAMES
            self._field_spec = spec
            target: dict[str, int] | None = self.target(spec)
            self._displayed_target = dict(target) if target is not None else None
            has_presentation: bool = self.checkbox is not None or self.resource is not None or self.choice is not None
            if is_colour:
                if self.swatch is None:
                    self._build_colour_swatch(spec)
            elif self.editor is None and not has_presentation:
                self._build_field_editor(spec, read)
            writable: bool = is_field_writable(spec, read, document)
            is_fill_angle: bool = self.name in ("env.fill1_z", "env.fill1_tilt", "env.fill2_z", "env.fill2_tilt")
            is_empty_dome_angle: bool = (self.name in ("env.dome1_z", "env.dome1_tilt", "env.dome2_z", "env.dome2_tilt")
                and not fields.read_value(document, "env.skydome_primary" if "dome1" in self.name else "env.skydome_secondary", self.target(spec)))
            is_legacy_readonly: bool = ((is_fill_angle and self.controller.get("force_fill"))
                or is_empty_dome_angle or self.name == "terrain.layer_shininess")
            self.setEnabled(True)
            if self.swatch is not None and self.swatch.dialog is not None:
                self.swatch.dialog.reject()
            if self.editor is not None:
                self.editor.spec = spec
                self.editor.load(read)
                # Template fields reserve no inline space for codec diagnostics.
                self.editor.state.hide()
                self.editor.setEnabled(writable and not is_legacy_readonly)
            if self.checkbox is not None:
                with QSignalBlocker(self.checkbox):
                    self.checkbox.setChecked(bool(read.value))
                self.checkbox.setEnabled(writable)
            if self.resource is not None:
                _write_text(self.resource.name, read.value or "")
                _write_text(self.resource.choose, read.value or "None")
                self.resource.setEnabled(writable)
            if self.choice is not None:
                self._refresh_choice(spec, read.value)
                self.choice.setEnabled(writable)
            if self.swatch is not None:
                self.swatch.set_binding_value(read.value)
                self.swatch.setEnabled(writable)
            _write_text(self.notice, self._refusal_reason)
            self.notice.setVisible(bool(self._refusal_reason))
            self._refresh_field_tooltips(spec)
        finally:
            self._loading = False

    def _refresh_field_tooltips(self, spec: fields.Field) -> None:
        tooltip: str = field_tooltip(spec)
        controls: list[QWidget] = [self]
        if self.editor is not None:
            if self.editor.state.text():
                tooltip = f"{tooltip}\n{self.editor.state.text()}"
            controls.extend((self.editor, *self.editor.findChildren(QWidget)))
        for control in controls:
            # Float editors append their precise stored value to the same base tooltip.
            shown_base: str = control.toolTip().split(f"\n{STORED_VALUE_LABEL}", 1)[0]
            if shown_base != tooltip:
                control.setToolTip(tooltip)

    def _build_field_editor(self, spec: fields.Field, read: Any) -> None:
        self.editor = FieldEditor(self, spec, read)
        from .pane import MAX_WIDGET_SIZE_PX
        self.editor.setMinimumSize(0, 0)
        self.editor.setMaximumSize(MAX_WIDGET_SIZE_PX, MAX_WIDGET_SIZE_PX)
        for spin in self.editor.spins:
            # Shared compact fields impose a minimum wider than some templates.
            spin.setMinimumSize(0, 0)
            spin.setMaximumSize(MAX_WIDGET_SIZE_PX, MAX_WIDGET_SIZE_PX)
            spin.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            spin.setFont(QFont("MS Shell Dlg", SPIN_FONT_SIZE_PT))
            spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if self.editor.combo is not None:
            self.editor.combo.setMinimumSize(0, 0)
            self.editor.combo.setMaximumSize(MAX_WIDGET_SIZE_PX, MAX_WIDGET_SIZE_PX)
            self.editor.combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            # Classic templates show stored enum tokens rather than the shared editor's friendly labels.
            for index in range(self.editor.combo.count()):
                self.editor.combo.setItemText(index, str(self.editor.combo.itemData(index)))
        self.editor.layout().setContentsMargins(FIELD_MARGIN_PX, FIELD_MARGIN_PX, FIELD_MARGIN_PX, FIELD_MARGIN_PX)
        self.layout_box.addWidget(self.editor)

    def _build_field_presentation(self) -> None:
        if self.name in CHECKBOX_FIELD_NAMES:
            self.checkbox = QCheckBox(self)
            self.checkbox.setAccessibleName(self.name)
            caption: str = next(row.label for group in self.page.spec.groups for row in group.rows
                if row.widget_id == "field:" + self.name)
            self.checkbox.setText(caption)
            if self.name == "env.fog_enabled":
                self.checkbox.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
            self.layout_box.insertWidget(0, self.checkbox)
        elif self.name in RESOURCE_FIELD_NAMES:
            from .page_editors import TextureResource
            self.resource = TextureResource(self.shell, self)
            self.resource.name.hide()
            self.layout_box.insertWidget(0, self.resource)
        elif self.name in COMBO_FIELD_NAMES:
            self.choice = QComboBox(self)
            self.choice.setEditable(True)
            self.choice.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
            self.layout_box.insertWidget(0, self.choice)

    def _refresh_choice(self, spec: fields.Field, value: str | None) -> None:
        assert self.choice is not None
        # The worker's game catalogue and map-only names remain available together.
        names: set[str] = set(self.controller.resource_choices(self.name))
        for target in spec.targets:
            name: object = fields.read_value(self.document, self.name, target)
            if isinstance(name, str):
                names.add(name)
        choices: tuple[str, ...] = tuple(sorted(names))
        with QSignalBlocker(self.choice):
            if self._choice_names != choices:
                self._choice_names = choices
                self.choice.clear()
                self.choice.addItem("", None)
                for name in choices:
                    self.choice.addItem(name, name)
            self.choice.setCurrentIndex(self.choice.findData(value))
            self.choice.lineEdit().setModified(False)

    def _on_choice_activated(self, index: int) -> None:
        assert self._field_spec is not None and self.choice is not None
        self.commit(self._field_spec, self.choice.itemData(index))

    def _on_choice_editing_finished(self) -> None:
        assert self._field_spec is not None and self.choice is not None
        if self.choice.lineEdit().isModified():
            self.commit(self._field_spec, self.choice.currentText() or None)

    def _on_checkbox_clicked(self, checked: bool) -> None:
        assert self._field_spec is not None
        self.commit(self._field_spec, int(checked))

    def _on_resource_clicked(self, _checked: bool = False) -> None:
        assert self._field_spec is not None and self.resource is not None
        from ..resource_dialog import ResourceChoice
        selected: ResourceChoice | None = self.resource.choose_name(colour=self.name == "terrain.layer_color")
        if selected is not None and self.document is self.controller.map_document:
            self.controller.commit_resource(self.name, self.target(self._field_spec), selected.name,
                                            selected.initialize_matching_bump)
            self.refresh()

    def _build_colour_swatch(self, spec: fields.Field) -> None:
        if spec.codec_name != "vec3_rgb255" and spec.name not in COLOUR_FIELD_NAMES:
            return
        self.swatch = ClassicSwatchButton(self.controller, spec.name, self,
                                   commit=self._on_swatch_colour_selected, numeric=self._on_swatch_numeric_requested)
        from .pane import MAX_WIDGET_SIZE_PX
        self.swatch.setMinimumSize(0, 0)
        self.swatch.setMaximumSize(MAX_WIDGET_SIZE_PX, MAX_WIDGET_SIZE_PX)
        self.swatch.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.swatch.setAccessibleName(spec.label)
        self.swatch.setProperty("legacyFlatSwatch", self.name == "env.water_sky_color")
        self.layout_box.insertWidget(0, self.swatch)

    def _on_swatch_colour_selected(self, rgb: RGB) -> None:
        assert self._field_spec is not None
        self.commit(self._field_spec, rgb)

    def _on_swatch_numeric_requested(self) -> None:
        from .style import apply_classic

        assert self._field_spec is not None
        if self.editor is None:
            read: Any = fields.read_field(self.document, self.name, self.target(self._field_spec))
            self._build_field_editor(self._field_spec, read)
            self.editor.load(read)
            if self.editor.colour is not None:
                self.editor.colour.hide()
            apply_classic(self.editor)
        self.editor.show()
        self.editor.spins[0].setFocus()

    def commit(self, spec: fields.Field, value: object) -> None:
        if self._loading:
            return
        if values_equal(value, fields.read_value(self.document, spec.name, self.target(spec))):
            return
        if self.key == "texture.layer_material":
            accepted: bool = self.shell.window.controllers.texture.commit_material(spec.name, value)
        else:
            accepted = self.controller.commit_field(spec.name, self.target(spec), value)
        if not accepted:
            # Refusals leave the preview unchanged, but the displayed draft must be discarded.
            self._signature = None
        self.refresh()

    def prepare_pending(self) -> list[PendingEdit]:
        editor: FieldEditor | None = self.editor
        choice_edited: bool = self.choice is not None and self.choice.lineEdit().isModified()
        document: MapDocument
        target: dict[str, int] | None
        value: object
        focus: QWidget
        if choice_edited and self.choice.isEnabled():
            document = self.document
            target = self._displayed_target
            value = self.choice.currentText() or None
            focus = self.choice.lineEdit()
        elif editor is not None and editor.isEnabled():
            document = editor.displayed_document
            target = editor.displayed_target
            value = editor.value(pending=True)
            focus = editor.spins[0] if editor.spins else editor.line or editor.combo or editor
        else:
            # Specialised presentations commit immediately; they have no hidden numeric draft.
            return []
        if values_equal(value, fields.read_value(document, self.name, target)):
            return []
        if self.key == "texture.layer_material":
            return [prepare_material_edit(focus, self.shell.window.controllers.texture, self.name, value,
                                          document=document, target=target)]
        from ..bindings import PendingIdentity

        def operation(saved_document: MapDocument, _row: int | None) -> object:
            return self.controller.apply_field(saved_document, self.name, target, value)

        return [document_edit(focus, self.key, self.controller, document, "map", operation,
                              identity=PendingIdentity(document, self.name, tuple(sorted((target or {}).items()))),
                              value=value)]


    def release(self) -> None:
        if self.swatch is not None:
            self.swatch.release()
        self.scope.release()
