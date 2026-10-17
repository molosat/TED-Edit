"""Registry-generated settings widgets. All writes go through MapDocument."""

import math
from pathlib import Path

from PySide6.QtGui import QColor, QIcon, QPixmap, QValidator
from PySide6.QtWidgets import (QCheckBox, QColorDialog, QComboBox, QDockWidget, QFileDialog,
                              QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel,
                              QLineEdit, QPushButton, QScrollArea, QSpinBox,
                              QTabWidget, QVBoxLayout, QWidget)

from .. import fields, kernel
from .bindings import Links, dock_context, document_edit, read_pending, display_matches, values_equal


class FloatSpin(QDoubleSpinBox):
    """Keep tiny f32 values and show enough significant digits to round-trip."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDecimals(55)
        self.setRange(-2e40, 2e40)
        self.setKeyboardTracking(False)

    def textFromValue(self, value):
        return format(value, ".12g")

    def valueFromText(self, text):
        return float(text.removesuffix(self.suffix()).strip())

    def validate(self, text, pos):
        try:
            value = self.valueFromText(text)
            valid = math.isfinite(value) and self.minimum() <= value <= self.maximum()
            state = QValidator.State.Acceptable if valid else QValidator.State.Invalid
        except ValueError:
            state = QValidator.State.Intermediate
        return state, text, pos


class FieldEditor(QWidget):
    def __init__(self, dock, spec, read):
        super().__init__()
        self.dock, self.spec = dock, spec
        self.spins = []
        self.line = self.combo = self.unset = self.colour = None
        self.scalar = isinstance(read.value, dict) and read.value.get("form") == "scalar"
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
                    spin = FloatSpin()
                    if codec == "vec3_rgb255":
                        spin.setRange(0, 255)
                    elif "range" in spec.constraints:
                        spin.setRange(*spec.constraints["range"])
                    if codec in ("f32_degrees", "f32_radians"):
                        spin.setSuffix(" degrees")
                spin.setKeyboardTracking(False)
                spin.setObjectName(f"{spec.name}.{index}")
                spin.editingFinished.connect(self.commit)
                self.spins.append(spin)
                layout.addWidget(spin)
            if codec == "vec3_rgb255":
                self.colour = QPushButton("Colour…")
                self.colour.clicked.connect(self.choose_colour)
                layout.addWidget(self.colour)
        elif codec == "u32_enum":
            self.combo = QComboBox()
            for number, label in spec.constraints["values"].items():
                self.combo.addItem(f"{number}: {label}", label)
            self.combo.activated.connect(self.commit)
            layout.addWidget(self.combo)
        elif codec in ("asciiz", "asciiz_or_unset", "asciiz_latin1_or_unset", "latin1", "utf16z"):
            self.line = QLineEdit()
            limit = spec.constraints.get("max_payload", 255)
            self.line.setMaxLength((limit - 2) // 2 if codec == "utf16z" else limit - 1)
            self.line.editingFinished.connect(self.commit)
            layout.addWidget(self.line)
            if "unset_sentinel" in spec.constraints:
                self.unset = QCheckBox("Unset")
                self.unset.clicked.connect(self.commit)
                layout.addWidget(self.unset)
        else:
            self.line = QLineEdit()
            self.line.setReadOnly(True)
            layout.addWidget(self.line)
        self.state = QLabel()
        layout.addWidget(self.state)
        tip = f"{spec.name}\nEvidence grade: {spec.grade}\nAccess: {spec.access}"
        self.setToolTip(tip)
        for control in self.findChildren(QWidget):
            control.setToolTip(tip)
        self.setObjectName(spec.name)

    def load(self, read):
        available = read.state in ("value", "unset")
        writable = (available and self.spec.access == "read-write"
                    and self.dock.document.settings_editable
                    and self.spec.applicability in ("both", self.dock.document.kind))
        self.setEnabled(writable)
        self.state.setText("" if available else read.state + (
            f" ({read.ambiguous_kind})" if read.ambiguous_kind else ""))
        if self.line:
            self.line.setReadOnly(not writable)
            self.line.setText("" if read.value is None else str(read.value))
            self.line.setEnabled(read.state != "unset")
        if self.unset:
            self.unset.setChecked(read.state == "unset")
        if self.combo:
            self.combo.setCurrentIndex(self.combo.findData(read.value))
        if self.spins and read.state == "value":
            value = read.value["value"] if self.scalar else read.value
            values = value if len(self.spins) == 3 else (value,)
            for spin, number in zip(self.spins, values):
                spin.setValue(number * 255 if self.spec.codec_name == "vec3_rgb255" else number)
        if self.colour and read.state == "value":
            colour = QColor.fromRgbF(*read.value)
            self.colour.setStyleSheet(f"background-color: {colour.name()}")

    def value(self, *, pending=False):
        current = fields.read_value(self.dock.document, self.spec.name, self.dock.target(self.spec))
        if self.spins:
            previous = current["value"] if self.scalar else current
            previous = previous if len(self.spins) == 3 else (previous,)
            rgb = self.spec.codec_name == "vec3_rgb255"
            values = []
            for spin, old in zip(self.spins, previous):
                shown = old * 255 if rgb else old
                new = read_pending(spin, "environment.fields")
                values.append(old if display_matches(spin, shown) else new / (255 if rgb else 1))
            values = tuple(values)
            if self.scalar:
                return {"form": "scalar", "value": values[0]}
            if self.spec.codec_name in ("u8", "u32"):
                return int(values[0])
            return values if len(values) == 3 else values[0]
        if self.combo:
            return self.combo.currentData()
        if self.unset and self.unset.isChecked():
            return None
        return self.line.text()

    def commit(self, *_):
        if self.isEnabled() and not self.dock._loading:
            self.dock.commit(self.spec, self.value())

    def choose_colour(self):
        current = fields.read_value(self.dock.document, self.spec.name, self.dock.target(self.spec))
        colour = QColorDialog.getColor(QColor.fromRgbF(*current), self, self.spec.label)
        if colour.isValid():
            self.dock.commit(self.spec, (colour.redF(), colour.greenF(), colour.blueF()))


class SettingsDock(QDockWidget):
    def __init__(self, parent=None, controllers=None, binder=None):
        super().__init__("Settings", parent)
        self.setObjectName("settingsDock")
        self.controllers, self.binder = dock_context(parent, controllers, binder)
        self.binder = self.binder.scope(self)
        self.controller = self.controllers.environment
        self._page_binder = None
        self.binder.register_editor("environment.fields", self, prepare=self.prepare_pending)
        self.binder.register_editor("environment.targets", self)
        self._links = Links()
        self._links.connect(self.controller.status, self._status)
        self._links.connect(self.controller.changed, self._controller_changed)
        self.document = None
        self.editors, self.selectors = {}, {}
        self.environment_buttons = {}
        self.material_set_buttons = {}
        self.environment_current = self.environment_available = None
        self._loading = False
        self.configure(self.controller.map_document)

    def configure(self, document):
        # Replacing the page moves focus off the old editors, whose
        # editingFinished would otherwise commit against the new document.
        was_loading = self._loading
        self._loading = True
        try:
            built = self._configure(document)
        finally:
            self._loading = was_loading
        if built:
            self.refresh()

    def _configure(self, document):
        if self.document is not None and self.refresh in self.document.callbacks:
            self.document.callbacks.remove(self.refresh)
        self.document = document
        if self._page_binder is not None:
            self._page_binder.release()
            self._page_binder = None
        old = self.widget()
        body = QWidget()
        layout = QVBoxLayout(body)
        self.tabs = QTabWidget()
        self.notice = QLabel()
        self.notice.setWordWrap(True)
        layout.addWidget(self.tabs)
        layout.addWidget(self.notice)
        self.setWidget(body)
        if old is not None:
            old.deleteLater()
        self.editors, self.selectors = {}, {}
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
            while self.tabs.count():
                page = self.tabs.widget(0)
                self.tabs.removeTab(0)
                page.hide()
            for action in ("save", "load"):
                button = QPushButton(f"Material Set {action.capitalize()}...")
                self.material_set_buttons[action] = button
                layout.addWidget(button)
                button.hide()
                self._page_binder.bind_command(button, f"materials.{action}", run=False)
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
            page = QWidget()
            form = QFormLayout(page)
            if any(s.name.startswith("env.") for s in specs) or group == "Layer materials":
                selector = QComboBox()
                self.selectors[group] = selector
                form.addRow("Layer slot" if group == "Layer materials" else "Environment index", selector)
                selector.currentIndexChanged.connect(lambda *_, g=group, s=selector: self._target_chosen(g, s))
            if group == "Layer materials":
                for action in ("save", "load"):
                    button = QPushButton(f"Material Set {action.capitalize()}...")
                    button.setObjectName(f"material_set_{action}")
                    self.material_set_buttons[action] = button
                    form.addRow(button)
                    self._page_binder.bind_command(button, f"materials.{action}", run=False)
                    button.clicked.connect(lambda checked=False, action=action: self._material_set_action(action))
            for spec in specs:
                target = spec.targets[0] if spec.targets else None
                editor = FieldEditor(self, spec, fields.read_field(document, spec.name, target))
                self.editors[spec.name] = editor
                form.addRow(spec.label, editor)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(page)
            self.tabs.addTab(scroll, group.replace("/", " · "))
        document.callbacks.append(self.refresh)
        return True

    def _build_environments(self):
        page = QWidget()
        form = QFormLayout(page)
        self.environment_available = QLabel()
        self.environment_available.setObjectName("environmentAvailable")
        form.addRow("Available", self.environment_available)
        self.environment_current = QComboBox()
        self.environment_current.setObjectName("currentEnvironment")
        form.addRow("Current environment", self.environment_current)
        self._page_binder.bind(self.environment_current, "environment.environment")
        for key, caption in (("add", "Add"), ("remove", "Remove"), ("mirror_sun", "Mirror Sun"),
                             ("save", "Save..."), ("load", "Load..."), ("merge", "Merge...")):
            button = QPushButton(caption)
            button.setObjectName(f"environment_{key}")
            self.environment_buttons[key] = button
            form.addRow("Environment Set" if key == "save" else "", button)
            if key in ("save", "load", "merge"):
                self._page_binder.bind_command(button, f"environment.{key}", run=False)
                button.clicked.connect(lambda checked=False, action=key: self._environment_action(action))
            else:
                self._page_binder.bind_command(button, f"environment.{key}")
        self.tabs.addTab(page, "Environment")



    def _refresh_texture_selector(self):
        # The brush picker shows the reopened layer names (material-set load, undo).
        self.controllers.texture.request_refresh()



    def target(self, spec):
        selector = self.selectors.get(spec.group)
        return selector.currentData() if selector is not None else None

    def refresh(self, *_):
        if self._loading or self.document is None:
            return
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
                try:
                    selector.clear()
                    for target in targets:
                        label = (f"{target['slot']}: {current.get('terrain.layer_color', target).value or '(unset)'}"
                                 if group == "Layer materials" else str(target["env"]))
                        selector.addItem(label, target)
                    selector.setCurrentIndex(selector.findData(selected))
                    selector.setEnabled(self.document.settings_editable and bool(targets))
                finally:
                    selector.blockSignals(blocked)
            for editor in self.editors.values():
                read = current.get(editor.spec.name, self.target(editor.spec))
                editor.load(read)
        finally:
            self._loading = False

    def release(self):
        if getattr(self, "binder", None) is not None:
            self.binder.release()
        if getattr(self, "document", None) is not None and self.refresh in self.document.callbacks:
            self.document.callbacks.remove(self.refresh)
        if getattr(self, "_page_binder", None) is not None:
            self._page_binder.release()
            self._page_binder = None
        if getattr(self, "_links", None) is not None:
            self._links.release()

    def _controller_changed(self, name):
        if name == "targets":
            self.refresh()

    def _target_chosen(self, group, selector):
        if not self._loading:
            targets = dict(self.controller.get("targets") or {})
            targets[group] = selector.currentData()
            self.controller.set("targets", targets)
            self.refresh()

    def _status(self, level, text):
        if level == "notice":
            self.notice.setText(text)
        elif level == "ok":
            self.notice.clear()

    def _material_set_action(self, action):
        if self._loading:
            return
        dialog = QFileDialog.getSaveFileName if action == "save" else QFileDialog.getOpenFileName
        filename, _ = dialog(self, f"{action.capitalize()} Material Set", "", "Material Files (*.tem)")
        if filename:
            self.controllers.registry.run(f"materials.{action}", path=filename)
        self.refresh()

    def _environment_action(self, action):
        if self._loading:
            return
        dialog = QFileDialog.getSaveFileName if action == "save" else QFileDialog.getOpenFileName
        filename, _ = dialog(self, f"{action.capitalize()} Environment Set", "", "Environment Sets (*.tee)")
        if filename:
            self.controllers.registry.run(f"environment.{action}", path=filename)
        self.refresh()

    def _refresh_environments(self, current):
        if self.environment_current is None:
            return
        count, error = self.controller.environment_count()
        self.environment_available.setText("Unavailable" if error else str(count))
        self.controller.reload()

    def commit(self, spec, value):
        target = self.target(spec)
        if not values_equal(value, fields.read_value(self.document, spec.name, target)):
            self.controller.commit_field(spec.name, target, value)
            self.refresh()

    def prepare_pending(self):
        doc, edits = self.document, []
        if doc is None:
            return edits
        for editor in self.editors.values():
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

            def operation(d, _, n=name, t=target, v=value):
                # A previous pending commit can refresh the model. Do not
                # stage an equal value (which could repair unrelated mirrors).
                if not values_equal(v, fields.read_value(d, n, t)):
                    return d.set_field(n, t, v)

            edits.append(document_edit(focus, "environment.fields", self.controller, doc, "map",
                                       operation, refresh=self.refresh))
        return edits
