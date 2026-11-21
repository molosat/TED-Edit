"""File New dimensions, validated before replacing the current map."""

from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFormLayout, QLabel,
                               QLineEdit, QSpinBox, QVBoxLayout)

from .. import kernel


class NewMapDialog(QDialog):
    def __init__(self, kind, parent=None):
        super().__init__(parent)
        self.kind = kind
        self.setWindowTitle("New Land" if kind == "land" else "New Space")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        if kind == "land":
            self.width_patches, self.height_patches = QSpinBox(), QSpinBox()
            for spin in (self.width_patches, self.height_patches):
                spin.setRange(1, kernel.LAND_PATCH_LIMIT)
                spin.setValue(5)
                spin.valueChanged.connect(self._update_size)
            form.addRow("Width (patches)", self.width_patches)
            form.addRow("Height (patches)", self.height_patches)
        else:
            self.width_units, self.height_units = QLineEdit("10000"), QLineEdit("10000")
            for edit in (self.width_units, self.height_units):
                edit.textChanged.connect(self._update_size)
            form.addRow("Width (world units)", self.width_units)
            form.addRow("Height (world units)", self.height_units)
        layout.addLayout(form)
        self.result_size = QLabel()
        self.result_size.setWordWrap(True)
        layout.addWidget(self.result_size)
        self.refusal = QLabel()
        self.refusal.setWordWrap(True)
        layout.addWidget(self.refusal)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self._update_size()

    def options(self):
        if self.kind == "land":
            return {"patches": f"{self.width_patches.value()}x{self.height_patches.value()}"}
        return {"extent": f"{self.width_units.text().strip()}x{self.height_units.text().strip()}"}

    def _update_size(self, *_):
        try:
            if self.kind == "land":
                width = 31 * self.width_patches.value() + 1
                height = 31 * self.height_patches.value() + 1
                text = (f"{width} × {height} vertices; "
                        f"{(width - 1) * 20} × {(height - 1) * 20} world units")
            else:
                width, height = kernel.plan_space_extent(self.options()["extent"])
                text = f"{width:g} × {height:g} world units"
        except Exception as exc:
            self.result_size.clear()
            self.refusal.setText(kernel.error_message(exc))
            self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
            return False
        self.result_size.setText(text)
        self.refusal.clear()
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(True)
        return True

    def accept(self):
        if self._update_size():
            super().accept()
