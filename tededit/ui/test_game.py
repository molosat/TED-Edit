"""Choose a retail game install and a mod skirmish slot."""

from pathlib import Path
import subprocess

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                              QFileDialog, QFormLayout, QHBoxLayout, QLabel,
                              QLineEdit, QMessageBox, QPushButton, QVBoxLayout)

from .. import gamedata, testgame
from ..kernel import error_message


class TestGameDialog(QDialog):
    def __init__(self, document, settings, game_data=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Test in game")
        self.document, self.settings, self.game_data = document, settings, game_data
        self.installed_path = self.executable = None
        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)
        self.game_folder = QComboBox()
        for root in gamedata.find_game_roots():
            try:
                testgame.game_executable(root)
            except ValueError:
                continue
            self.game_folder.addItem(str(root), root)
        selected = self.game_folder.findText(str(settings.value("gameFolder", "")))
        if selected >= 0:
            self.game_folder.setCurrentIndex(selected)
        form.addRow("Game folder", self.game_folder)
        self.mod_folder = QLineEdit(str(settings.value("modFolder", "")))
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        mod_row = QHBoxLayout()
        mod_row.addWidget(self.mod_folder)
        mod_row.addWidget(browse)
        form.addRow("Mod folder", mod_row)
        self.slot = QComboBox()
        self.slot.setEditable(True)
        form.addRow("Skirmish slot", self.slot)
        self.game_folder.currentIndexChanged.connect(self._update_slots)
        self._update_slots()
        self.windowed = QCheckBox("Windowed")
        self.windowed.setChecked(settings.value("testGameWindowed", True, type=bool))
        form.addRow(self.windowed)
        note = QLabel("The slot file is replaced. The skirmish list shows the map name.")
        note.setWordWrap(True)
        layout.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _browse(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose mod folder", self.mod_folder.text())
        if folder:
            self.mod_folder.setText(folder)

    def _update_slots(self):
        root = self.game_folder.currentData()
        data = self.game_data
        if root is not None and (data is None or Path(data.root).resolve() != Path(root).resolve()):
            try:
                data = gamedata.GameData(root)
            except Exception:
                data = None
        self.slot.clear()
        self.slot.addItems(testgame.slot_names(data, self.document.kind))
        saved = str(self.settings.value("testGameSlot", ""))
        if saved:
            self.slot.setCurrentText(saved.upper())

    def accept(self):
        try:
            root = self.game_folder.currentData()
            if root is None:
                raise ValueError("No retail FoC game folder found")
            folder = self.mod_folder.text().strip()
            if not folder:
                raise ValueError("Choose a mod folder")
            slot = self.slot.currentText().strip().upper()
            executable = testgame.game_executable(root)
            installed = testgame.install_test_map(self.document.path, root, folder, slot)
            testgame.launch(root, folder, self.windowed.isChecked(), popen=subprocess.Popen)
        except Exception as exc:
            QMessageBox.critical(self, "Test in game failed", error_message(exc))
            return
        self.installed_path, self.executable = installed, executable
        self.settings.setValue("gameFolder", str(root))
        self.settings.setValue("modFolder", folder)
        self.settings.setValue("testGameSlot", slot)
        self.settings.setValue("testGameWindowed", self.windowed.isChecked())
        super().accept()
