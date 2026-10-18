"""Modern setting editors, generated from the shared controller schema."""
import math
from PySide6.QtWidgets import QBoxLayout, QComboBox, QFormLayout, QLabel, QLineEdit, QWidget

from .theme import apply_theme, theme_batch
from .theme.widgets import (ColourSwatch, SearchableChoice, SegmentedControl,
                            SwatchStrip, ToggleSwitch, ValueSlider)
from .settings_dock import FieldEditor, FloatSpin, prepare_material_edit
from .bindings import BoundControl, ChoiceControl, values_equal
from .. import fields


class MaterialBundle(QWidget):
    """Reuse the Legacy FieldEditor codecs with an explicit texture-slot target."""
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
                    def edited(*_, name=spec.name):
                        if not self._loading:
                            self._dirty_fields.add(name)
                    for spin in editor.spins:
                        self.scope._links.connect(spin.lineEdit().textEdited, edited)
                    if editor.line is not None:
                        self.scope._links.connect(editor.line.textEdited, edited)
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


BESPOKE = {"layer_material": MaterialBundle, "resource": _resource}


@theme_batch()
def build_control(scope, key, setting, parent):
    controller = scope._binder.registry.setting(key)[0]
    bespoke = False
    if setting.editor_id:
        if setting.editor_id == "segmented":
            control = SegmentedControl(setting.choice_list(controller), parent)
        elif setting.editor_id == "layer_swatches":
            control = SwatchStrip(setting.choice_list(controller), parent)
        elif setting.editor_id == "colour":
            control = ColourSwatch(parent)
        elif setting.editor_id in BESPOKE:
            control = BESPOKE[setting.editor_id](scope, key, setting, parent)
            bespoke = True
        else:
            raise ValueError(f"Unsupported editor {setting.editor_id!r} for {key}")
    elif setting.type is bool:
        control = ToggleSwitch(parent)
    elif setting.choices is not None:
        control = SearchableChoice(setting.choice_list(controller), parent)
    elif setting.type in (int, float):
        bounds = setting.bounds(controller)
        if bounds is not None and all(math.isfinite(v) for v in bounds):
            control = ValueSlider(*bounds, 0 if setting.type is int else setting.decimals or 3, parent)
        else:
            control = FloatSpin(parent)
    else:
        control = QLineEdit(parent)
    control.setObjectName(key)
    control.setAccessibleName(setting.label)
    control.setToolTip(setting.label)
    if not bespoke:
        scope.bind(control, key)
    apply_theme(control)
    return control
