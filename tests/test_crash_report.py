"""The crash report: a dead session's log copied to the Desktop with the profile path redacted,
and the one startup dialog's text."""

from pathlib import Path

import pytest
from PySide6.QtCore import QStandardPaths

from tededit.ui import crash_report

RESET_NOTICE = "Settings were reset."


@pytest.fixture
def desktop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder: Path = tmp_path / "Desktop"
    folder.mkdir()
    monkeypatch.setattr(QStandardPaths, "writableLocation", lambda _location: str(folder))
    return folder


def test_the_report_is_the_log_on_the_desktop_without_the_profile_path(tmp_path: Path, desktop: Path) -> None:
    session_log: Path = tmp_path / "session.log"
    session_log.write_text(f'File "{Path.home()}\\Downloads\\TED-Edit\\main.py", line 3\n', encoding="utf-8")

    report_path: Path | None = crash_report.write_crash_report(session_log)

    assert report_path is not None and report_path.parent == desktop
    text: str = report_path.read_text(encoding="utf-8")
    assert 'File "~\\Downloads\\TED-Edit\\main.py"' in text
    assert str(Path.home()) not in text


def test_an_unwritable_desktop_gives_no_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(QStandardPaths, "writableLocation", lambda _location: str(tmp_path / "missing"))
    session_log: Path = tmp_path / "session.log"
    session_log.write_text("log", encoding="utf-8")

    assert crash_report.write_crash_report(session_log) is None


def test_the_dialog_names_the_report_first_then_the_other_notices(tmp_path: Path) -> None:
    report_path: Path = tmp_path / "report.txt"

    message: str = crash_report.recovery_message(report_path, [RESET_NOTICE])

    assert message.startswith(crash_report.CRASH_NOTICE)
    assert message.index(str(report_path)) < message.index(RESET_NOTICE)


def test_nothing_to_say_is_an_empty_message() -> None:
    assert crash_report.recovery_message(None, []) == ""
