"""Preview one client registration and apply only on confirmation; no editor settings writes."""

from pathlib import Path

from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QLabel, QMessageBox, QPlainTextEdit,
    QVBoxLayout, QWidget,
)

from tededit.agent.register_clients import Client, RegistrationPlan, apply_registration, planned_registration


class AgentSetupDialog(QDialog):
    def __init__(self, parent: QWidget | None, *, exe: Path, config_root: Path,
                 roaming_root: Path | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Set up agent")
        self._exe: Path = exe
        self._config_root: Path = config_root
        self._roaming_root: Path | None = roaming_root
        self.plan: RegistrationPlan | None = None
        layout: QVBoxLayout = QVBoxLayout(self)
        layout.addWidget(QLabel("Choose a client. Confirm adds only the shown tededit entry.\n"
                               "Restart the client after registration.", self))
        self.client: QComboBox = QComboBox(self)
        self.client.addItem("Claude Desktop", "claude_desktop")
        self.client.addItem("Claude Code (user scope)", "claude_code")
        layout.addWidget(self.client)
        self.preview: QPlainTextEdit = QPlainTextEdit(self)
        self.preview.setReadOnly(True)
        layout.addWidget(self.preview)
        self.buttons: QDialogButtonBox = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self)
        layout.addWidget(self.buttons)
        self._register_handlers()
        self._on_client_current_index_changed()

    def _register_handlers(self) -> None:
        self.client.currentIndexChanged.connect(self._on_client_current_index_changed)
        self.buttons.accepted.connect(self._on_buttons_accepted)
        self.buttons.rejected.connect(self.reject)

    def _on_client_current_index_changed(self, _index: int = 0) -> None:
        client: Client = self.client.currentData()
        try:
            self.plan = planned_registration(client, self._exe, self._config_root,
                                             roaming_root=self._roaming_root)
            self.preview.setPlainText(self.plan.describe())
        except (OSError, ValueError) as error:
            self.plan = None
            self.preview.setPlainText(f"Registration refused: {error}")
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(self.plan is not None)

    def _on_buttons_accepted(self) -> None:
        if self.plan is None:
            return
        try:
            apply_registration(self.plan)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Registration refused", str(error))
            self._on_client_current_index_changed()
            return
        self.accept()
