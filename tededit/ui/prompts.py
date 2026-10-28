"""QMessageBox prompts for controllers (Legacy shows message boxes where it does today, §6)."""

from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox

from ..controllers.base import Prompts

BUTTONS = {name: getattr(QMessageBox.StandardButton, name)
           for name in ("Yes", "No", "Save", "Discard", "Cancel", "Ok")}


class QtPrompts(Prompts):
    def __init__(self, parent):
        super().__init__()
        self.parent = parent

    def ask(self, title, text, *, buttons=("Save", "Discard", "Cancel"), default="Cancel"):
        flags = QMessageBox.StandardButton.NoButton
        for name in buttons:
            flags |= BUTTONS[name]
        self.asked.append(("ask", title, text))
        answer = QMessageBox.question(self.parent, title, text, flags, BUTTONS[default])
        return next((name for name in buttons if BUTTONS[name] == answer), default)

    def text(self, title, label, default=""):
        self.asked.append(("text", title, label))
        value, accepted = QInputDialog.getText(self.parent, title, label, text=default)
        return value if accepted else None

    def warn(self, title, text):
        self.asked.append(("warn", title, text))
        QMessageBox.warning(self.parent, title, text)

    def error(self, title, text):
        self.asked.append(("error", title, text))
        QMessageBox.critical(self.parent, title, text)

    def choose_open(self, title, directory, pattern):
        self.asked.append(("open", title, pattern))
        return QFileDialog.getOpenFileName(self.parent, title, directory, pattern)[0]

    def choose_folder(self, title, directory):
        self.asked.append(("folder", title, directory))
        return QFileDialog.getExistingDirectory(self.parent, title, directory)

    def choose_save(self, title, directory, pattern):
        self.asked.append(("save", title, pattern))
        return QFileDialog.getSaveFileName(self.parent, title, directory, pattern)[0]
