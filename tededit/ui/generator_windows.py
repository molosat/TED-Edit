"""The Erosion and Auto-paint windows (Phase 8 X10, M10 Decision 7).

Two modeless dialogs, one per generator kind, built at the first Tools menu
command and shown with ``show()`` (as ``colour_dialog`` shows its dialog).
They hold no parameter state: every control writes through the
``GeneratorController``'s setters, and the windows reread the controller on
its signals (bound slots, disconnected in ``release()``). Every number a
window reads is a ``transfer_dialogs.NumberBox``: a text that is not a
complete in-range number disables Preview and Apply with its reason and the
controller is not called. Closing a window (Esc, Close or the title bar) goes
through ``done()`` and ``release()``: its Preview turns off and its job is
cancelled, and the document is never touched.
"""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QFormLayout, QGroupBox,
                               QHBoxLayout, QLabel, QProgressBar, QPushButton, QTableWidget, QVBoxLayout)

from .. import erosion, paint_rules, scatter
from .timers import call_later
from .transfer_dialogs import NumberBox

ORDER_NOTE = "Rules lower in the list paint over earlier ones"
RULE_SETS = "(choose a rule set)"
NO_SLOT = "{name} (no slot on this map)"
_UNSHOWN = object()


def _button(text, slot, name, *, checkable=False):
    button = QPushButton(text)
    button.setObjectName(name)
    button.setAutoDefault(False)            # Enter in a number box never applies
    button.setCheckable(checkable)
    button.clicked.connect(slot)
    return button


def _read(box, optional=False):
    """(complete, value): an empty optional box is complete with None (off)."""
    if optional and not box.lineEdit().text().strip():
        return True, None
    value = box.value()
    return value is not None, value


def _box_reason(box, label, optional=False) -> str:
    if _read(box, optional)[0]:
        return ""
    reason = f"{label}: type a number from {box.textFromValue(box.minimum())} to {box.textFromValue(box.maximum())}"
    return reason + (", or leave it empty for no limit" if optional else "")


def _sync_box(box, value, optional=False):
    """Show the controller's ``value`` unless the text already names it, or
    the text is the user's unfinished input over the value shown last."""
    complete, now = _read(box, optional)
    if complete and now == value:
        box._shown = value
        return
    if not complete and getattr(box, "_shown", _UNSHOWN) == value:
        return
    box.blockSignals(True)
    if value is None:
        box.lineEdit().setText("")
    else:
        box.setValue(value)
    box.blockSignals(False)
    box._shown = value


def _named_slots(document):
    return tuple(name for name in (getattr(document, "layer_names", None) or ()) if name)


class _GeneratorWindow(QDialog):
    """The parts both windows share: Scope, Preview, the progress bar, the
    reason, the summary, Cancel, Apply and Close."""

    kind = ""

    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.setModal(False)
        self.setWindowTitle(controller.LABELS[self.kind])
        self.setObjectName(f"{self.kind}Window")
        layout = QVBoxLayout(self)
        self._build(layout)
        form = QFormLayout()
        self.scope_box = QComboBox()
        self.scope_box.setObjectName("scopeBox")
        self.scope_box.addItems(controller.SCOPES[self.kind])
        self.scope_box.activated.connect(self._scope_chosen)
        form.addRow("Scope", self.scope_box)
        layout.addLayout(form)
        self.preview_button = _button("Preview", self._preview_clicked, "previewButton", checkable=True)
        layout.addWidget(self.preview_button)
        self.progress = QProgressBar()
        self.progress.setObjectName("progressBar")
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        layout.addWidget(self.progress)
        self.reason = QLabel("")
        self.reason.setObjectName("reason")
        self.reason.setWordWrap(True)
        layout.addWidget(self.reason)
        self.summary = QLabel("")
        self.summary.setObjectName("summary")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        row = QHBoxLayout()
        self.cancel_button = _button("Cancel", self._cancel_clicked, "cancelButton")
        self.apply_button = _button("Apply", self._apply_clicked, "applyButton")
        self.close_button = _button("Close", self.close, "closeButton")
        for button in (self.cancel_button, self.apply_button, self.close_button):
            row.addWidget(button)
        layout.addLayout(row)
        self._listening = True
        for signal, slot in self._connections():
            signal.connect(slot)
        controller.prime_refusals()
        self._reread()

    def _build(self, layout):
        raise NotImplementedError

    def _connections(self):
        """(signal, bound slot) pairs this window follows until ``release``:
        the controller's signals only (it owns what moves its refusal)."""
        controller = self.controller
        return ((controller.state_changed, self._state_changed),
                (controller.preview_changed, self._preview_changed),
                (controller.progress_changed, self._progress_changed),
                (controller.library_changed, self._library_changed),
                (controller.refusal_changed, self._refusal_changed))

    # -- rereading the controller -----------------------------------------------------

    def _state_changed(self, kind):
        if kind == self.kind:
            self._reread()

    def _preview_changed(self, kind):
        if kind == self.kind:
            self._update()

    def _progress_changed(self, kind, done, total):
        if kind == self.kind:
            self.progress.setMaximum(max(total, 1))
            self.progress.setValue(min(done, max(total, 1)))

    def _library_changed(self):
        pass

    def _refusal_changed(self, kind):
        if kind == self.kind:
            self._reread()              # the slot lists follow what moved the refusal

    def _reread(self):
        controller = self.controller
        self._read_params()
        scope = controller.scope(self.kind)
        if self.scope_box.currentText() != scope:
            self.scope_box.setCurrentIndex(controller.SCOPES[self.kind].index(scope))
        self.preview_button.setChecked(controller.preview_on(self.kind))
        self._update()

    def _read_params(self):
        raise NotImplementedError

    def input_reason(self) -> str:
        """Why a number box keeps Preview and Apply disabled ("" when none does)."""
        return ""

    def reason_now(self) -> str:
        return self.input_reason() or self.controller.refusal(self.kind)

    def _update(self, *_):
        controller, kind = self.controller, self.kind
        reason = self.reason_now()
        self.reason.setText(reason)
        on = controller.preview_on(kind)
        preview = controller.preview(kind)
        self.preview_button.setEnabled(on or not reason)    # turning it on is gated; off never is
        self.apply_button.setEnabled(not reason and on and preview is not None and bool(preview.changed))
        running = controller.state(kind) == "running"
        self.cancel_button.setEnabled(on or running)
        if preview is not None:
            self.summary.setText(preview.summary)
        elif on and controller.state(kind) == "failed":
            self.summary.setText(f"{controller.LABELS[kind]} preview failed: {controller.failure(kind)}")
        else:
            self.summary.setText("Computing the preview..." if running else "")

    # -- the controls -------------------------------------------------------------------

    def _scope_chosen(self, index):
        self.controller.set_scope(self.kind, self.controller.SCOPES[self.kind][index])
        self._reread()

    def _preview_clicked(self, checked):
        if checked and not self.reason_now():
            self.controller.set_preview(self.kind, True)
        elif not checked:
            self.controller.set_preview(self.kind, False)
        self._reread()                  # a refused Preview is unchecked again

    def _cancel_clicked(self):
        self.controller.cancel(self.kind)

    def _apply_clicked(self):
        self._update()
        if self.reason_now():
            return
        self.controller.apply(self.kind)

    # -- closing --------------------------------------------------------------------------

    def release(self):
        """Stop following the controller, turn this kind's Preview off and
        cancel its job (the window is closing)."""
        if not self._listening:
            return
        self._listening = False
        for signal, slot in self._connections():
            signal.disconnect(slot)
        self.controller.window_closed(self.kind)

    def done(self, result):
        self.release()
        super().done(result)


class ErosionWindow(_GeneratorWindow):
    """Kind; Iterations, Talus angle, Rain and Solubility (the other kind's
    rows hidden); Update passability; then the shared rows."""

    kind = "erosion"

    def _build(self, layout):
        self.form = form = QFormLayout()
        self.kind_box = QComboBox()
        self.kind_box.setObjectName("kindBox")
        self.kind_box.addItems(erosion.KINDS)
        self.kind_box.activated.connect(self._kind_chosen)
        form.addRow("Kind", self.kind_box)
        params = self.controller.erosion_params()
        lo, hi = erosion.RANGES["iterations"][params.kind]
        self.iterations = self._box("iterationsBox", "int", lo, hi, params.iterations, 0)
        self.talus = self._box("talusBox", "decimal", *erosion.RANGES["talus"], params.talus, 1)
        self.rain = self._box("rainBox", "decimal", *erosion.RANGES["rain"], params.rain, 2)
        self.solubility = self._box("solubilityBox", "decimal", *erosion.RANGES["solubility"], params.solubility, 3)
        form.addRow("Iterations", self.iterations)
        form.addRow("Talus angle (degrees)", self.talus)
        form.addRow("Rain (world units per iteration)", self.rain)
        form.addRow("Solubility", self.solubility)
        layout.addLayout(form)
        self.passability_box = QCheckBox("Update passability (Clear and Steep only)")
        self.passability_box.setObjectName("passabilityBox")
        self.passability_box.clicked.connect(self._passability_clicked)
        layout.addWidget(self.passability_box)

    def _box(self, name, kind, minimum, maximum, value, decimals):
        box = NumberBox(kind, minimum, maximum, value, decimals=decimals)
        box.setObjectName(name)
        box._shown = value
        box.changed.connect(self._values_changed)
        return box

    def _thermal(self) -> bool:
        return self.controller.erosion_params().kind == erosion.THERMAL

    def _boxes(self):
        if self._thermal():
            return ((self.iterations, "Iterations"), (self.talus, "Talus angle"))
        return ((self.iterations, "Iterations"), (self.rain, "Rain"), (self.solubility, "Solubility"))

    def input_reason(self) -> str:
        for box, label in self._boxes():
            reason = _box_reason(box, label)
            if reason:
                return reason
        return ""

    def _read_params(self):
        params = self.controller.erosion_params()
        self.kind_box.setCurrentIndex(erosion.KINDS.index(params.kind))
        self.iterations.setRange(*erosion.RANGES["iterations"][params.kind])
        for box, value in ((self.iterations, params.iterations), (self.talus, params.talus),
                           (self.rain, params.rain), (self.solubility, params.solubility)):
            _sync_box(box, value)
        thermal = params.kind == erosion.THERMAL
        self.form.setRowVisible(self.talus, thermal)
        self.form.setRowVisible(self.rain, not thermal)
        self.form.setRowVisible(self.solubility, not thermal)
        doc = self.controller.session.map_document
        self.passability_box.setEnabled(getattr(doc, "passability", None) is not None)
        self.passability_box.setChecked(params.update_passability)

    def _values_changed(self, *_):
        if self.input_reason():
            self._update()              # the controller is not called
            return
        params = self.controller.erosion_params()
        values = {box: box.value() for box, _label in self._boxes()}
        for box, value in values.items():
            box._shown = value
        changes = {"iterations": int(values[self.iterations])}
        if self._thermal():
            changes["talus"] = float(values[self.talus])
        else:
            changes.update(rain=float(values[self.rain]), solubility=float(values[self.solubility]))
        self.controller.set_erosion_params(replace(params, **changes))
        self._update()

    def _kind_chosen(self, index):
        kind = erosion.KINDS[index]
        params = self.controller.erosion_params()
        if kind != params.kind:
            # The old kind's default becomes the new kind's; a count the user chose is kept (clamped).
            lo, hi = erosion.RANGES["iterations"][kind]
            iterations = (erosion.default_for(kind).iterations
                          if params.iterations == erosion.default_for(params.kind).iterations
                          else min(max(params.iterations, lo), hi))
            self.controller.set_erosion_params(replace(params, kind=kind, iterations=iterations))
        self._reread()

    def _passability_clicked(self, checked):
        params = self.controller.erosion_params()
        self.controller.set_erosion_params(replace(params, update_passability=bool(checked)))
        self._reread()


class RuleTable(QTableWidget):
    """One row per auto-paint rule: Texture (a combo of the map's named
    slots) and the range and blend cells as NumberBox editors. An empty range
    cell means "off". It shows rules and reports which cell the user edited
    (``edited(row, key)``); the window replaces that field on the rule."""

    COLUMNS = (("texture", "Texture"), ("height_min", "Height min"), ("height_max", "Height max"),
               ("slope_min", "Slope min"), ("slope_max", "Slope max"), ("blend", "Blend"))
    LIMITS = {"height_min": (-100000.0, 100000.0), "height_max": (-100000.0, 100000.0),
              "slope_min": (0.0, paint_rules.MAX_SLOPE), "slope_max": (0.0, paint_rules.MAX_SLOPE),
              "blend": (0.0, paint_rules.MAX_BLEND)}
    OPTIONAL = frozenset({"height_min", "height_max", "slope_min", "slope_max"})
    UNITS = {"height_min": "world units", "height_max": "world units", "slope_min": "degrees",
             "slope_max": "degrees", "blend": "world units"}

    edited = Signal(int, str)

    def __init__(self, parent=None):
        super().__init__(0, len(self.COLUMNS), parent)
        self.setObjectName("ruleTable")
        self.setHorizontalHeaderLabels([label for _key, label in self.COLUMNS])
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)

    def column(self, key) -> int:
        return [k for k, _label in self.COLUMNS].index(key)

    def texture_box(self, row) -> QComboBox:
        return self.cellWidget(row, 0)

    def box(self, row, key) -> NumberBox:
        return self.cellWidget(row, self.column(key))

    def _add_row(self):
        row = self.rowCount()
        self.insertRow(row)
        combo = QComboBox()
        combo.activated.connect(self._texture_chosen)
        self.setCellWidget(row, 0, combo)
        for key, label in self.COLUMNS[1:]:
            box = NumberBox("decimal", *self.LIMITS[key], 0.0, decimals=1)
            box.setProperty("rule_key", key)
            box.setToolTip(self._tooltip(box, key, label))
            box.changed.connect(self._box_changed)
            self.setCellWidget(row, self.column(key), box)

    def _tooltip(self, box, key, label) -> str:
        """The cell's limits and units, and that an empty range cell is off."""
        text = (f"{label} ({self.UNITS[key]}): {box.textFromValue(box.minimum())} to "
                f"{box.textFromValue(box.maximum())}")
        return text + (", or empty for no limit" if key in self.OPTIONAL else "")

    def show_rules(self, rules, names):
        """Show ``rules`` over the map's named slots ``names``, in place: a
        box keeps the text being typed while it is the value shown last."""
        while self.rowCount() < len(rules):
            self._add_row()
        while self.rowCount() > len(rules):
            self.removeRow(self.rowCount() - 1)
        for row, rule in enumerate(rules):
            self._show_texture(self.texture_box(row), rule.texture, names)
            for key, _label in self.COLUMNS[1:]:
                _sync_box(self.box(row, key), getattr(rule, key), key in self.OPTIONAL)

    @staticmethod
    def _show_texture(combo, texture, names):
        folded = {name.casefold() for name in names}
        items = [(name, name) for name in names]
        if texture.casefold() not in folded:
            items.append((NO_SLOT.format(name=texture) if texture else "", texture))
        current = [(combo.itemText(i), combo.itemData(i)) for i in range(combo.count())]
        combo.blockSignals(True)
        if current != items:
            combo.clear()
            for text, data in items:
                combo.addItem(text, data)
        index = next((i for i, (_text, data) in enumerate(items) if data.casefold() == texture.casefold()), -1)
        combo.setCurrentIndex(index)
        combo.blockSignals(False)

    def _cell_of(self, widget):
        for row in range(self.rowCount()):
            for column in range(self.columnCount()):
                if self.cellWidget(row, column) is widget:
                    return row, column
        return None

    def _texture_chosen(self, _index):
        cell = self._cell_of(self.sender())
        if cell is not None:
            self.setCurrentCell(cell[0], 0)
            self.edited.emit(cell[0], "texture")

    def _box_changed(self):
        cell = self._cell_of(self.sender())
        if cell is not None:
            self.edited.emit(cell[0], self.COLUMNS[cell[1]][0])

    def texture(self, row):
        return self.texture_box(row).currentData()

    def value(self, row, key):
        """(complete, value) of a range or blend cell."""
        return _read(self.box(row, key), key in self.OPTIONAL)

    def reason(self) -> str:
        """The first cell whose text is not a complete in-range number."""
        for row in range(self.rowCount()):
            for key, label in self.COLUMNS[1:]:
                reason = _box_reason(self.box(row, key), f"Rule {row + 1} {label}", key in self.OPTIONAL)
                if reason:
                    return reason
        return ""


class AutoPaintWindow(_GeneratorWindow):
    """The rule table, the selected rule's mask, Add, Remove, Up and Down,
    Seed and Re-roll, the rule sets, then the shared rows."""

    kind = "autopaint"

    def _build(self, layout):
        self.table = RuleTable()
        self.table.edited.connect(self._rule_edited)
        self.table.currentCellChanged.connect(self._selection_moved)
        layout.addWidget(self.table)
        self.mask_group = QGroupBox("Selected rule's mask")
        mask = QVBoxLayout(self.mask_group)
        codes = QHBoxLayout()
        codes.addWidget(QLabel("Passability"))
        self.code_boxes = []
        for code, name in scatter.CODE_NAMES:
            box = QCheckBox(name)
            box.setProperty("code", code)
            box.clicked.connect(self._code_clicked)
            codes.addWidget(box)
            self.code_boxes.append(box)
        mask.addLayout(codes)
        self.textures_row = QHBoxLayout()
        self.textures_row.addWidget(QLabel("On textures"))
        mask.addLayout(self.textures_row)
        self.texture_boxes = []
        self.invert_box = QCheckBox("Invert")
        self.invert_box.setObjectName("invertBox")
        self.invert_box.clicked.connect(self._invert_clicked)
        mask.addWidget(self.invert_box)
        layout.addWidget(self.mask_group)
        row = QHBoxLayout()
        self.add_button = _button("Add", self._add, "addButton")
        self.remove_button = _button("Remove", self._remove, "removeButton")
        self.up_button = _button("Up", self._up, "upButton")
        self.down_button = _button("Down", self._down, "downButton")
        for button in (self.add_button, self.remove_button, self.up_button, self.down_button):
            row.addWidget(button)
        layout.addLayout(row)
        layout.addWidget(QLabel(ORDER_NOTE))
        seed_row = QHBoxLayout()
        seed_row.addWidget(QLabel("Seed"))
        seed = self.controller.paint_seed()
        self.seed_box = NumberBox("int", 0, paint_rules.MAX_SEED, seed)
        self.seed_box.setObjectName("seedBox")
        self.seed_box._shown = seed
        self.seed_box.changed.connect(self._seed_changed)
        seed_row.addWidget(self.seed_box)
        self.reroll_button = _button("Re-roll", self._reroll, "rerollButton")
        seed_row.addWidget(self.reroll_button)
        layout.addLayout(seed_row)
        sets = QHBoxLayout()
        sets.addWidget(QLabel("Rule set"))
        self.set_box = QComboBox()
        self.set_box.setObjectName("ruleSetBox")
        self.set_box.addItem(RULE_SETS)
        self.set_box.activated.connect(self._set_chosen)
        sets.addWidget(self.set_box)
        self.save_button = _button("Save...", self._save, "saveButton")
        self.delete_button = _button("Delete...", self._delete, "deleteButton")
        sets.addWidget(self.save_button)
        sets.addWidget(self.delete_button)
        layout.addLayout(sets)
        self.library_note = QLabel("")
        self.library_note.setObjectName("libraryNote")
        self.library_note.setWordWrap(True)
        layout.addWidget(self.library_note)
        self._show_library()
        self._library_asked = False

    def showEvent(self, event):
        super().showEvent(event)
        if not self._library_asked:
            self._library_asked = True
            call_later(0, self, self._load_library)     # at idle, never inside a widget change

    def _load_library(self):
        self.controller.load_library()

    # -- rereading ------------------------------------------------------------------------

    def _names(self):
        return _named_slots(self.controller.session.map_document)

    def _read_params(self):
        controller = self.controller
        self.table.show_rules(controller.paint_rules(), self._names())
        _sync_box(self.seed_box, controller.paint_seed())
        self._show_mask()

    def _library_changed(self):
        self._show_library()
        self._update()

    def _show_library(self):
        library = self.controller.rule_sets()
        chosen = self.set_box.currentText()
        names = library.names()
        self.set_box.blockSignals(True)
        self.set_box.clear()
        self.set_box.addItem(RULE_SETS)
        self.set_box.addItems(names)
        index = self.set_box.findText(chosen) if chosen in names else 0
        self.set_box.setCurrentIndex(max(index, 0))
        self.set_box.blockSignals(False)
        self.library_note.setText(library.reason if not library.writable else "")

    def input_reason(self) -> str:
        return self.table.reason() or _box_reason(self.seed_box, "Seed")

    def _update(self, *_):
        super()._update()
        rules = self.controller.paint_rules()
        row = self._row()
        self.remove_button.setEnabled(bool(rules))
        self.up_button.setEnabled(row is not None and row > 0)
        self.down_button.setEnabled(row is not None and row < len(rules) - 1)
        library = self.controller.rule_sets()
        self.save_button.setEnabled(library.writable)
        self.delete_button.setEnabled(library.writable and self.set_box.currentIndex() > 0)

    def _row(self):
        row = self.table.currentRow()
        return row if 0 <= row < len(self.controller.paint_rules()) else None

    # -- the selected rule's mask ----------------------------------------------------------

    def _selection_moved(self, *_):
        self._show_mask()
        self._update()

    def _show_mask(self):
        row = self._row()
        rule = self.controller.paint_rules()[row] if row is not None else None
        self.mask_group.setEnabled(rule is not None)
        codes = set(rule.codes or ()) if rule is not None else set()
        for box in self.code_boxes:
            box.setChecked(box.property("code") in codes)
        names = self._names()
        chosen = tuple(rule.on_textures or ()) if rule is not None else ()
        folded = {name.casefold() for name in names}
        labels = [(name, name) for name in names]
        labels += [(NO_SLOT.format(name=name), name) for name in chosen if name.casefold() not in folded]
        if [(box.text(), box.property("texture")) for box in self.texture_boxes] != labels:
            for box in self.texture_boxes:
                self.textures_row.removeWidget(box)
                box.deleteLater()
            self.texture_boxes = []
            for text, name in labels:
                box = QCheckBox(text)
                box.setProperty("texture", name)
                box.clicked.connect(self._texture_clicked)
                self.textures_row.addWidget(box)
                self.texture_boxes.append(box)
        on = {name.casefold() for name in chosen}
        for box in self.texture_boxes:
            box.setChecked(box.property("texture").casefold() in on)
        self.invert_box.setChecked(bool(rule is not None and rule.invert))

    def _replace_rule(self, row, **changes):
        rules = list(self.controller.paint_rules())
        if row is None or row >= len(rules):
            return
        rules[row] = replace(rules[row], **changes)     # the rule's unknown keys (extra) are kept
        self.controller.set_paint_rules(rules)

    def _code_clicked(self, checked):
        row = self._row()
        if row is None:
            return
        code = self.sender().property("code")
        codes = set(self.controller.paint_rules()[row].codes or ())
        codes = codes | {code} if checked else codes - {code}
        self._replace_rule(row, codes=frozenset(codes) or None)
        self._reread()

    def _texture_clicked(self, checked):
        row = self._row()
        if row is None:
            return
        name = self.sender().property("texture")
        kept = tuple(t for t in (self.controller.paint_rules()[row].on_textures or ())
                     if t.casefold() != name.casefold())
        self._replace_rule(row, on_textures=(kept + (name,) if checked else kept) or None)
        self._reread()

    def _invert_clicked(self, checked):
        self._replace_rule(self._row(), invert=bool(checked))
        self._reread()

    # -- the table --------------------------------------------------------------------------

    def _rule_edited(self, row, key):
        rules = self.controller.paint_rules()
        if row >= len(rules):
            return
        if key == "texture":
            value = self.table.texture(row)
            complete = value is not None
        else:
            complete, value = self.table.value(row, key)
            if complete:
                self.table.box(row, key)._shown = value
        if complete and getattr(rules[row], key) != value:
            self._replace_rule(row, **{key: value})
        self._update()                  # an unfinished cell: the controller is not called

    def _add(self):
        names = self._names()
        doc = self.controller.session.map_document
        slot = self.controller.hub.texture.get("slot")
        layer_names = getattr(doc, "layer_names", None) or ()
        texture = (layer_names[slot] if isinstance(slot, int) and 0 <= slot < len(layer_names) and layer_names[slot]
                   else (names[0] if names else ""))
        rules = self.controller.paint_rules() + (paint_rules.PaintRule(texture),)
        self.controller.set_paint_rules(rules)
        self.table.setCurrentCell(len(rules) - 1, 0)
        self._reread()

    def _remove(self):
        rules = list(self.controller.paint_rules())
        if not rules:
            return
        row = self._row()
        row = len(rules) - 1 if row is None else row
        del rules[row]
        self.controller.set_paint_rules(rules)
        if rules:
            self.table.setCurrentCell(min(row, len(rules) - 1), 0)
        self._reread()

    def _move(self, step):
        rules = list(self.controller.paint_rules())
        row = self._row()
        if row is None or not 0 <= row + step < len(rules):
            return
        rules[row], rules[row + step] = rules[row + step], rules[row]
        self.controller.set_paint_rules(rules)
        self.table.setCurrentCell(row + step, 0)
        self._reread()

    def _up(self):
        self._move(-1)

    def _down(self):
        self._move(1)

    # -- the seed and the rule sets -----------------------------------------------------------

    def _seed_changed(self, *_):
        value = self.seed_box.value()
        if value is None:
            self._update()              # the controller is not called
            return
        self.seed_box._shown = value
        self.controller.set_paint_seed(int(value))
        self._update()

    def _reroll(self):
        self.controller.reroll_seed()

    def _set_chosen(self, index):
        if index > 0:
            self.controller.load_rule_set(self.set_box.itemText(index))
        self._update()

    def _save(self):
        self.controller.save_rule_set()

    def _delete(self):
        if self.set_box.currentIndex() > 0:
            self.controller.delete_rule_set(self.set_box.currentText())


WINDOWS = {"erosion": ErosionWindow, "autopaint": AutoPaintWindow}
