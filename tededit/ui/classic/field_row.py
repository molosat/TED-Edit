"""Generic Classic field rows reuse the existing kernel codecs and pending edits.
M4 changes their presentation, not their values or transaction targets.
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from ... import fields
from ..bindings import Links, PendingEdit, document_edit, values_equal
from ..settings_dock import FieldEditor, prepare_material_edit
from .style import apply_classic
from .float_spin import ClassicFloatSpin
from .swatch_button import SwatchButton, RGB

if TYPE_CHECKING:
    from ...controllers import Controllers
    from ...controllers.environment import EnvironmentController
    from ...document import MapDocument
    from ..bindings import _BindingScope
    from ..shells.legacy import LegacyShell

FIELD_MARGIN_PX = 0
# Terrain diffuse/specular store RGB colours as vec3_f32 rather than vec3_rgb255.
COLOUR_FIELD_NAMES = {"terrain.layer_diffuse", "terrain.layer_specular"}


class ClassicField(QWidget):
    _compact = True
    float_spin_class = ClassicFloatSpin

    def __init__(self, shell: LegacyShell, name: str, key: str, parent: QWidget, links: Links) -> None:
        super().__init__(parent)
        self._links = links
        self.shell = shell
        self.name = name
        self.key = key
        self.controller: EnvironmentController = shell.window.controllers.environment
        self.document: MapDocument | None = None
        self.editor: FieldEditor | None = None
        self.swatch: SwatchButton | None = None
        self._loading = False
        self._refusal_reason = ""
        self._signature: tuple[object, ...] | None = None
        self.layout_box = QVBoxLayout(self)
        self.layout_box.setContentsMargins(FIELD_MARGIN_PX, FIELD_MARGIN_PX, FIELD_MARGIN_PX, FIELD_MARGIN_PX)
        self.notice = QLabel("Open a map to edit this field", self)
        self.notice.setWordWrap(True)
        self.layout_box.addWidget(self.notice)
        self.scope: _BindingScope = shell.binder.scope(self)
        self.scope.register_editor(key, self, prepare=self.prepare_pending)
        self._register_handlers()
        self.refresh()

    def _register_handlers(self) -> None:
        self._links.connect(self.controller.changed, self._on_environment_changed)
        self._links.connect(self.controller.status, self._on_environment_status)
        self._links.connect(self.shell.window.controllers.texture.changed, self._on_texture_changed)
        self._links.connect(self.shell.window.session.document_replaced, self._on_session_document_replaced)
        self._links.connect(self.shell.window.session.document_edited, self._on_session_document_edited)

    def _on_environment_changed(self, _name: str) -> None:
        self.refresh()

    def _on_texture_changed(self, _name: str) -> None:
        self.refresh()

    def _on_session_document_replaced(self, kind: str, _document: object) -> None:
        if kind == "map":
            self.refresh()

    def _on_session_document_edited(self, kind: str, _document: object) -> None:
        if kind == "map":
            self.refresh()

    def _on_environment_status(self, level: str, text: str) -> None:
        if level in ("notice", "warning", "error", "ok"):
            self._refusal_reason = text if level != "ok" else ""
            self.notice.setText(self._refusal_reason)
            self.notice.setVisible(bool(self._refusal_reason))

    def target(self, spec: fields.Field) -> dict[str, int] | None:
        hub: Controllers = self.shell.window.controllers
        if self.key == "texture.layer_material":
            return hub.texture.material_target()
        if spec.name.startswith("env."):
            index: int | None = self.controller.get("environment")
            return {"env": index} if index is not None else None
        return None

    def refresh(self) -> None:
        if self.shell._parked or self.shell.window.interface_switcher.pending is not None:
            self._signature = None
            return
        document: MapDocument | None = self.controller.map_document
        # The immutable record preview identifies edits without serializing the map.
        signature: tuple[object, ...] = (document, getattr(document, "_object_preview_bytes", None),
                                         self.controller.get("environment"),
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
        specs: dict[str, fields.Field] = {spec.name: spec for spec in fields.list_fields(document)}
        spec: fields.Field | None = specs.get(self.name)
        if spec is None:
            self.notice.setText("This field is unavailable on this map")
            self.notice.show()
            self.setToolTip(self.notice.text())
            self.setEnabled(False)
            return
        self._loading = True
        try:
            read: Any = fields.read_field(document, self.name, self.target(spec))
            if self.editor is None:
                self.editor = FieldEditor(self, spec, read)
                self.layout_box.addWidget(self.editor)
                self._build_colour_swatch(spec)
                apply_classic(self.editor)
            self.editor.spec = spec
            self.setEnabled(True)
            if self.swatch is not None and self.swatch.dialog is not None:
                self.swatch.dialog.reject()
            self.editor.load(read)
            if self.swatch is not None:
                self.swatch.set_binding_value(read.value)
                self.swatch.setEnabled(self.editor.isEnabled())
            self.notice.setText(self._refusal_reason)
            self.notice.setVisible(bool(self._refusal_reason))
            self.setToolTip(self.editor.toolTip())
        finally:
            self._loading = False

    def _build_colour_swatch(self, spec: fields.Field) -> None:
        if spec.codec_name != "vec3_rgb255" and spec.name not in COLOUR_FIELD_NAMES:
            return
        assert self.editor is not None
        self.swatch = SwatchButton(self.controller, spec.name, self,
                                   commit=self._on_swatch_colour_selected, numeric=self._on_swatch_numeric_requested)
        self.swatch.setAccessibleName(spec.label)
        self.layout_box.insertWidget(0, self.swatch)
        self.editor.hide()
        if self.editor.colour is not None:
            self.editor.colour.hide()

    def _on_swatch_colour_selected(self, rgb: RGB) -> None:
        assert self.editor is not None
        self.commit(self.editor.spec, rgb)

    def _on_swatch_numeric_requested(self) -> None:
        assert self.editor is not None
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
        if editor is None or not editor.isEnabled():
            return []
        value: object = editor.value(pending=True)
        document: MapDocument = editor.displayed_document
        target: dict[str, int] | None = editor.displayed_target
        if values_equal(value, fields.read_value(document, self.name, target)):
            return []
        focus: QWidget = editor.spins[0] if editor.spins else editor.line or editor.combo or editor
        if self.key == "texture.layer_material":
            return [prepare_material_edit(focus, self.shell.window.controllers.texture, self.name, value,
                                          document=document, target=target)]
        from ..bindings import PendingIdentity

        def operation(saved_document: MapDocument, _row: int | None) -> object:
            return saved_document.set_field(self.name, target, value)

        return [document_edit(focus, self.key, self.controller, document, "map", operation,
                              identity=PendingIdentity(document, self.name, tuple(sorted((target or {}).items()))),
                              value=value)]


    def release(self) -> None:
        if self.swatch is not None:
            self.swatch.release()
        self.scope.release()
