"""Registry-generated settings widgets. All writes go through MapDocument."""

import math
from pathlib import Path

from PySide6.QtGui import QColor, QIcon, QPixmap, QValidator
from PySide6.QtWidgets import (QCheckBox, QColorDialog, QComboBox, QDockWidget, QFileDialog,
                              QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel,
                              QLineEdit, QPushButton, QScrollArea, QSpinBox,
                              QTabWidget, QVBoxLayout, QWidget)

from .. import fields, kernel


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
        self.original = None
        self.displayed = None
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
        self.original = read.value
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
        self.displayed = tuple(spin.value() for spin in self.spins)
        if self.colour and read.state == "value":
            colour = QColor.fromRgbF(*read.value)
            self.colour.setStyleSheet(f"background-color: {colour.name()}")

    def value(self):
        if self.spins:
            current = tuple(spin.value() for spin in self.spins)
            if current == self.displayed:
                return self.original  # retain exact f32 and non-integer RGB
            previous = self.original["value"] if self.scalar else self.original
            previous = previous if len(self.spins) == 3 else (previous,)
            values = tuple(old if new == shown else (
                new / 255 if self.spec.codec_name == "vec3_rgb255" else new)
                for new, shown, old in zip(current, self.displayed, previous))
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
        colour = QColorDialog.getColor(QColor.fromRgbF(*self.original), self, self.spec.label)
        if colour.isValid():
            self.dock.commit(self.spec, (colour.redF(), colour.greenF(), colour.blueF()))


class SettingsDock(QDockWidget):
    def __init__(self, parent=None):
        super().__init__("Settings", parent)
        self.setObjectName("settingsDock")
        self.document = None
        self.editors, self.selectors = {}, {}
        self.environment_buttons = {}
        self.material_set_buttons = {}
        self.environment_current = self.environment_available = None
        self._loading = False
        self.configure(None)

    def configure(self, document):
        if self.document is not None and self.refresh in self.document.callbacks:
            self.document.callbacks.remove(self.refresh)
        self.document = document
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
        if document is None:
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
        for spec in specs:
            groups.setdefault(spec.group, []).append(spec)
        self._build_environments()
        for group, specs in groups.items():
            page = QWidget()
            form = QFormLayout(page)
            if any(s.name.startswith("env.") for s in specs) or group == "Layer materials":
                selector = QComboBox()
                self.selectors[group] = selector
                form.addRow("Layer slot" if group == "Layer materials" else "Environment index", selector)
                selector.currentIndexChanged.connect(lambda *_: self.refresh())
            if group == "Layer materials":
                for action in ("save", "load"):
                    button = QPushButton(f"Material Set {action.capitalize()}...")
                    button.setObjectName(f"material_set_{action}")
                    self.material_set_buttons[action] = button
                    form.addRow(button)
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
        self.refresh()

    def _build_environments(self):
        page = QWidget()
        form = QFormLayout(page)
        self.environment_available = QLabel()
        self.environment_available.setObjectName("environmentAvailable")
        form.addRow("Available", self.environment_available)
        self.environment_current = QComboBox()
        self.environment_current.setObjectName("currentEnvironment")
        self.environment_current.setToolTip("Map current environment; updates fog and cloud mirrors")
        form.addRow("Current environment", self.environment_current)
        self.environment_current.currentIndexChanged.connect(self._select_environment)
        for key, caption in (("add", "Add"), ("remove", "Remove"), ("mirror_sun", "Mirror Sun"),
                             ("save", "Save..."), ("load", "Load..."), ("merge", "Merge...")):
            button = QPushButton(caption)
            button.setObjectName(f"environment_{key}")
            self.environment_buttons[key] = button
            form.addRow("Environment Set" if key == "save" else "", button)
            button.clicked.connect(lambda checked=False, action=key: self._environment_action(action))
        self.tabs.addTab(page, "Environment")

    def _select_environment(self, index):
        if not self._loading and index >= 0:
            self._environment_action("select", self.environment_current.itemData(index))

    def _material_set_action(self, action):
        if (self._loading or self.document is None or not self.document.editable
                or self.document.kind != "land"):
            return
        try:
            dialog = QFileDialog.getSaveFileName if action == "save" else QFileDialog.getOpenFileName
            filename, _ = dialog(self, f"{action.capitalize()} Material Set", "", "Material Files (*.tem)")
            if not filename:
                return
            path = Path(filename)
            if action == "save":
                if path.suffix.lower() != ".tem":
                    path = path.with_suffix(".tem")
                path.write_bytes(self.document.export_material_set())
            else:
                self.document.load_material_set(path.read_bytes())
            self.notice.clear()
        except Exception as exc:
            self.notice.setText(kernel.error_message(exc))
        self.refresh()

    def _refresh_texture_selector(self):
        # The main window's brush picker also needs the reopened layer names.
        tools = getattr(self.parent(), "tools_dock", None)
        if tools is None:
            return
        selector = tools.texture
        items = [(slot, f"{slot}: {name}") for slot, name in enumerate(self.document.layer_names)
                 if name and slot <= kernel.layer_index_max()]
        if items == [(selector.itemData(i), selector.itemText(i)) for i in range(selector.count())]:
            return
        from ..raster import slot_palette
        palette = slot_palette()
        selected = selector.currentData()
        selector.blockSignals(True)
        try:
            selector.clear()
            for slot, label in items:
                swatch = QPixmap(14, 14)
                swatch.fill(QColor(*map(int, palette[slot])))
                selector.addItem(QIcon(swatch), label, slot)
            index = selector.findData(selected)
            selector.setCurrentIndex(index if index >= 0 else (0 if items else -1))
        finally:
            selector.blockSignals(False)

    def _environment_action(self, action, index=None):
        if self._loading or self.document is None or not self.document.settings_editable:
            return
        try:
            if action == "select":
                self.document.select_environment(index)
            elif action in ("save", "load", "merge"):
                dialog = QFileDialog.getSaveFileName if action == "save" else QFileDialog.getOpenFileName
                filename, _ = dialog(self, f"{action.capitalize()} Environment Set", "", "Environment Sets (*.tee)")
                if not filename:
                    return
                path = Path(filename)
                if action == "save":
                    if path.suffix.lower() != ".tee":
                        path = path.with_suffix(".tee")
                    path.write_bytes(self.document.export_environment_set())
                else:
                    method = self.document.load_environment_set if action == "load" else self.document.merge_environment_set
                    method(path.read_bytes())
            else:
                method = {"add": self.document.add_environment, "remove": self.document.remove_environment,
                          "mirror_sun": self.document.mirror_sun}[action]
                method()
            self.notice.clear()
        except Exception as exc:
            self.notice.setText(kernel.error_message(exc))
        self.refresh()

    def _refresh_environments(self, current):
        combo = self.environment_current
        if combo is None:
            return
        combo.blockSignals(True)
        try:
            combo.clear()
            try:
                count = self.document.environment_count()
                index = self.document.current_environment()
            except Exception as exc:
                self.environment_available.setText("Unavailable")
                combo.setToolTip(kernel.error_message(exc))
                count, index = 0, -1
            else:
                self.environment_available.setText(str(count))
                for target in range(count):
                    name = current.get("env.name", {"env": target}).value
                    combo.addItem(name or f"Environment {target + 1}", target)
                combo.setCurrentIndex(index)
            enabled = self.document.settings_editable and count > 0
            combo.setEnabled(enabled)
            for key, button in self.environment_buttons.items():
                button.setEnabled(enabled and (key != "remove" or count > 1))
        finally:
            combo.blockSignals(False)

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
            for button in self.material_set_buttons.values():
                button.setEnabled(self.document.editable and self.document.kind == "land")
            self._refresh_texture_selector()
            for group, selector in self.selectors.items():
                selected = selector.currentData()
                specs = [editor.spec for editor in self.editors.values() if editor.spec.group == group]
                targets = specs[0].targets
                selector.blockSignals(True)
                selector.clear()
                for target in targets:
                    if group == "Layer materials":
                        texture = current.get("terrain.layer_color", target).value
                        label = f"{target['slot']}: {texture or '(unset)'}"
                    else:
                        label = str(target["env"])
                    selector.addItem(label, target)
                index = selector.findData(selected)
                selector.setCurrentIndex(index if index >= 0 else 0)
                selector.setEnabled(self.document.settings_editable and bool(targets))
                selector.blockSignals(False)
            for editor in self.editors.values():
                read = current.get(editor.spec.name, self.target(editor.spec))
                editor.load(read)
        finally:
            self._loading = False

    def commit(self, spec, value):
        try:
            self.document.set_field(spec.name, self.target(spec), value)
            self.notice.clear()
        except Exception as exc:
            self.notice.setText(kernel.error_message(exc))
        self.refresh()
