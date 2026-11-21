"""Shared texture selection for both shells; accepting returns a choice, never writes a map."""

from collections.abc import Iterable
from dataclasses import dataclass

from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QFormLayout,
                              QLineEdit, QListWidget, QListWidgetItem, QVBoxLayout, QWidget)

BUMP_SUFFIXES: tuple[str, ...] = ("_b", "_bc", "_bump")


@dataclass(frozen=True)
class ResourceChoice:
    name: str
    initialize_matching_bump: bool


class AvailableResourcesDialog(QDialog):
    def __init__(self, names: Iterable[str], current: str, *, colour: bool,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Available Resources")
        self.colour: bool = colour
        self.catalog: frozenset[str] = frozenset(name.lower().rsplit(".", 1)[0] for name in names)
        self.names: tuple[str, ...] = tuple(sorted(name for name in self.catalog
            if not colour or not name.endswith(BUMP_SUFFIXES)))
        layout: QVBoxLayout = QVBoxLayout(self)
        form: QFormLayout = QFormLayout()
        self.filter: QLineEdit = QLineEdit(self)
        form.addRow("Filter", self.filter)
        layout.addLayout(form)
        self.resources: QListWidget = QListWidget(self)
        self.resources.addItems(self.names)
        layout.addWidget(self.resources)
        self.name: QLineEdit = QLineEdit(current, self)
        self.name.setAccessibleName("Texture name")
        layout.addWidget(self.name)
        self.matching_bump: QCheckBox = QCheckBox("Initialize matching bump texture?", self)
        self.matching_bump.setVisible(colour)
        layout.addWidget(self.matching_bump)
        self.buttons: QDialogButtonBox = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self)
        layout.addWidget(self.buttons)
        self._register_handlers()
        self._on_name_changed(current)

    def _register_handlers(self) -> None:
        self.filter.textChanged.connect(self._on_filter_changed)
        self.resources.currentTextChanged.connect(self.name.setText)
        self.name.textChanged.connect(self._on_name_changed)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

    def _on_filter_changed(self, text: str) -> None:
        for index in range(self.resources.count()):
            item: QListWidgetItem = self.resources.item(index)
            item.setHidden(text.casefold() not in item.text().casefold())

    def _on_name_changed(self, text: str) -> None:
        stem: str = text.lower().rsplit(".", 1)[0]
        has_companion: bool = self.colour and any(stem + suffix in self.catalog for suffix in BUMP_SUFFIXES)
        self.matching_bump.setEnabled(has_companion)
        self.matching_bump.setChecked(has_companion)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(bool(text.strip()))

    def choice(self) -> ResourceChoice:
        return ResourceChoice(self.name.text().strip(), self.matching_bump.isChecked())
