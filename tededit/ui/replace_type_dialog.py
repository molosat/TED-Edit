"""The Replace type dialog (Phase 8 X3, G30): From, To, scope and a count."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QCompleter, QDialog, QDialogButtonBox, QFormLayout,
                               QLabel, QRadioButton, QVBoxLayout, QWidget)

from .. import kernel
from ..controllers.objects import NO_LASSO, REPLACE_SCOPES


class ReplaceTypeDialog(QDialog):
    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Replace type")
        self.setObjectName("replaceTypeDialog")
        self.controller = controller
        provider = controller.provider
        doc = controller.session.map_document
        crc = kernel.import_kernel_module("crc").eaw_crc32
        self._crc = crc
        # From: the map's types by name.
        names = {}
        for obj in getattr(doc, "objects", ()):
            if obj.type_crc not in names:
                names[obj.type_crc] = provider.type_name(obj) if provider is not None else f"0x{obj.type_crc:08X}"
        self.from_box = QComboBox(self)
        self.from_box.setObjectName("replaceFrom")
        for type_crc, name in sorted(names.items(), key=lambda item: item[1]):
            self.from_box.addItem(name, type_crc)
        primary = controller.primary()
        if primary is not None and doc is not None:
            index = self.from_box.findData(doc.object(primary).type_crc)
            if index >= 0:
                self.from_box.setCurrentIndex(index)
        # To: the placeable types, completing on any part of the name.
        self.choices = [c for c in (provider.choices() if provider is not None else ()) if provider.enabled(c)]
        self.to_box = QComboBox(self)
        self.to_box.setObjectName("replaceTo")
        self.to_box.setEditable(True)
        self.to_box.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        for choice in self.choices:
            self.to_box.addItem(choice.name)
        completer = QCompleter(self.to_box.model(), self.to_box)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        self.to_box.setCompleter(completer)
        current = controller.get("placement_type")
        self.to_box.setCurrentIndex(self.choices.index(current) if current in self.choices else -1)
        # Scope.
        scopes = QWidget(self)
        scope_layout = QVBoxLayout(scopes)
        scope_layout.setContentsMargins(0, 0, 0, 0)
        self.scope_group = QButtonGroup(self)
        self.scope_buttons = {}
        for index, scope in enumerate(REPLACE_SCOPES):
            button = QRadioButton(scope, scopes)
            button.setObjectName("replaceScope" + str(index))
            self.scope_group.addButton(button, index)
            scope_layout.addWidget(button)
            self.scope_buttons[scope] = button
        lasso = self.scope_buttons["Inside the last lasso"]
        if controller.lasso_polygon() is None:
            lasso.setEnabled(False)
            lasso.setToolTip(NO_LASSO)
        self.scope_buttons["Selection" if controller.selected_ids() else "Whole map"].setChecked(True)
        self.count = QLabel(self)
        self.count.setObjectName("replaceCount")
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                        | QDialogButtonBox.StandardButton.Cancel, self)
        self.ok = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.ok.setText("Replace")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        form = QFormLayout(self)
        form.addRow("From", self.from_box)
        form.addRow("To", self.to_box)
        form.addRow("Where", scopes)
        form.addRow(self.count)
        form.addRow(self.buttons)
        self.from_box.currentIndexChanged.connect(self.refresh)
        self.to_box.currentIndexChanged.connect(self.refresh)
        self.to_box.editTextChanged.connect(self.refresh)
        self.scope_group.idClicked.connect(self.refresh)
        self.refresh()

    def to_choice(self):
        """The To choice: the entry whose name the box shows (case-insensitive)."""
        text = self.to_box.currentText().strip().upper()
        return next((c for c in self.choices if c.name.upper() == text), None)

    def scope(self):
        return REPLACE_SCOPES[max(0, self.scope_group.checkedId())]

    def values(self):
        return self.from_box.currentData(), self.to_choice(), self.scope()

    def replaced_count(self):
        """(objects that will be replaced, locked objects skipped)."""
        from_crc, to, scope = self.values()
        ids, locked = self.controller.replace_candidates(from_crc, scope)
        doc = self.controller.session.map_document
        if to is not None and doc is not None:
            target = self._crc(to.name)
            ids = [oid for oid in ids if doc.object(oid).type_crc != target]
        return len(ids), locked

    def refresh(self, *_):
        from_crc, to, _scope = self.values()
        count, locked = self.replaced_count()
        self.count.setText(f"{count} objects will be replaced"
                           + (f"; {locked} locked skipped" if locked else ""))
        same = to is not None and from_crc is not None and self._crc(to.name) == from_crc
        self.ok.setEnabled(bool(count and to is not None and not same))
