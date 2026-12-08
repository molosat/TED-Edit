"""The crash report a launch writes after an earlier session died: the dead session's log copied,
redacted, to the Desktop where a user finds it, and the one dialog that tells them about it and
any other recovery notices. Does not write or detect logs (app_log.py)."""

import logging
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QStandardPaths, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QMessageBox, QWidget

from ..app_log import redact_home

REPORT_NAME_FORMAT = "TED-Edit crash report %Y-%m-%d %H-%M.txt"
CRASH_NOTICE = "TED-Edit closed unexpectedly last time."
REPORT_REQUEST = "If you report the problem, please attach this file:"

_LOG: logging.Logger = logging.getLogger(__name__)


def write_crash_report(session_log: Path) -> Path | None:
    """Copy the dead session's log to the Desktop with the profile path redacted (the native crash
    stack in it was written unredacted). Returns the report's path, or None when it could not be written."""
    desktop_location: str = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DesktopLocation)
    # Without a Desktop the report stays beside the logs, never in whatever folder TED-Edit was started from.
    folder: Path = Path(desktop_location) if desktop_location else session_log.parent
    report_path: Path = folder / datetime.now().strftime(REPORT_NAME_FORMAT)
    try:
        text: str = session_log.read_text(encoding="utf-8", errors="replace")
        report_path.write_text(redact_home(text), encoding="utf-8")
    except OSError as error:
        # The crash is still in the logs folder; a missing report must not stop TED-Edit from starting.
        _LOG.error("Cannot write the crash report for %s to %s: %s", session_log, report_path, error)
        return None
    _LOG.info("Wrote the crash report %s for %s", report_path, session_log)
    return report_path


def recovery_message(report_path: Path | None, notices: list[str]) -> str:
    """The text of the startup dialog: the crash and its report first, then the other notices."""
    paragraphs: list[str] = []
    if report_path is not None:
        paragraphs.append(f"{CRASH_NOTICE} {REPORT_REQUEST}\n{report_path}")
    paragraphs.extend(notices)
    return "\n\n".join(paragraphs)


def show_recovery_dialog(parent: QWidget, report_path: Path | None, notices: list[str]) -> None:
    """One dialog for everything a launch recovered from; nothing when there was nothing."""
    message: str = recovery_message(report_path, notices)
    if not message:
        return
    box = QMessageBox(QMessageBox.Icon.Information, "TED-Edit recovered from a problem", message,
                      QMessageBox.StandardButton.Ok, parent)
    show_button = box.addButton("Show report", QMessageBox.ButtonRole.ActionRole) if report_path else None
    box.exec()
    if show_button is not None and box.clickedButton() is show_button:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(report_path.parent)))
