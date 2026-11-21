"""Registration previews, narrow JSON changes and explicit confirmation use temporary profiles."""

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, cast
from unittest.mock import Mock

import pytest
from PySide6.QtWidgets import QApplication, QDialogButtonBox

from tededit.agent.register_clients import (
    Client, RegistrationPlan, apply_registration, installed_server_executable,
    planned_registration, production_roaming_root,
)
from tededit.agent.server import main
from tededit.ui.agent_setup_dialog import AgentSetupDialog


@pytest.mark.parametrize("client,relative", [
    ("claude_desktop", "AppData/Roaming/Claude/claude_desktop_config.json"),
    ("claude_code", ".claude.json"),
])
@pytest.mark.parametrize("original", [
    b'{\r\n\t"mcpServers": {"existing": {"command":"other", "args":[]}},\r\n\t"theme": "dark"\r\n}\r\n',
    b'{"theme": "dark"}',
    b'{"mcpServers":{}}',
])
def test_registration_preserves_existing_entries_and_text(
    tmp_path: Path, client: Client, relative: str, original: bytes,
) -> None:
    config: Path = tmp_path / relative
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_bytes(original)
    executable: Path = tmp_path / "TED-Edit/tededit-mcp.exe"
    plan: RegistrationPlan = planned_registration(client, executable, tmp_path)
    assert plan.config_file == config
    assert plan.entry == ({"command": str(executable.resolve()), "args": []}
                          | ({"type": "stdio"} if client == "claude_code" else {}))
    assert config.read_bytes() == original
    apply_registration(plan)
    updated: bytes = config.read_bytes()
    before: dict[str, object] = json.loads(original)
    after: dict[str, object] = json.loads(updated)
    assert after["mcpServers"].pop("tededit") == plan.entry
    if "mcpServers" not in before:
        del after["mcpServers"]
    assert after == before
    if b'"existing"' in original:
        assert b'"existing": {"command":"other", "args":[]}' in updated
        assert updated.count(b'\r\n') == updated.count(b'\n')
    again: RegistrationPlan = planned_registration(client, executable, tmp_path)
    apply_registration(again)
    assert config.read_bytes() == updated


@pytest.mark.parametrize("payload", [b'{broken', b'[]', b'{"mcpServers": []}',
                                     b'{"mcpServers":null}', b'{"value":NaN}',
                                     b'{"a":1,"a":2}',
                                     b'{"mcpServers":{"tededit":{"command":"mine"}}}'])
def test_registration_refuses_invalid_or_conflicting_config(tmp_path: Path, payload: bytes) -> None:
    config: Path = tmp_path / ".claude.json"
    config.write_bytes(payload)
    with pytest.raises(ValueError):
        planned_registration("claude_code", tmp_path / "tededit-mcp.exe", tmp_path)
    assert config.read_bytes() == payload


def test_registration_refuses_stale_plan(tmp_path: Path) -> None:
    plan: RegistrationPlan = planned_registration("claude_code", tmp_path / "mcp.exe", tmp_path)
    plan.config_file.write_bytes(b'{"newPreference": true}')
    with pytest.raises(ValueError, match="changed"):
        apply_registration(plan)
    assert plan.config_file.read_bytes() == b'{"newPreference": true}'


@pytest.mark.parametrize("client", ["claude_desktop", "claude_code"])
def test_cli_dry_run_prints_plan_and_writes_nothing(tmp_path: Path, client: Client,
                                                  capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--register", client, "--config-root", str(tmp_path), "--exe",
                 str(tmp_path / "tededit-mcp.exe"), "--dry-run"]) == 0
    assert list(tmp_path.iterdir()) == []
    output: str = capsys.readouterr().out
    assert "File:" in output and '"tededit"' in output


def test_cli_apply_writes_only_named_entry(tmp_path: Path) -> None:
    config: Path = tmp_path / ".claude.json"
    config.write_bytes(b'{"mcpServers":{"existing":{"command":"keep"}}}')
    assert main(["--register", "claude_code", "--config-root", str(tmp_path),
                 "--exe", str(tmp_path / "tededit-mcp.exe")]) == 0
    assert json.loads(config.read_bytes())["mcpServers"]["existing"] == {"command": "keep"}


def test_dialog_writes_only_after_confirm(tmp_path: Path) -> None:
    application: QApplication = QApplication.instance() or QApplication([])
    dialog: AgentSetupDialog = AgentSetupDialog(None, exe=tmp_path / "mcp.exe", config_root=tmp_path)
    assert dialog.plan is not None
    assert str(dialog.plan.config_file) in dialog.preview.toPlainText()
    assert list(tmp_path.iterdir()) == []
    dialog.reject()
    assert list(tmp_path.iterdir()) == []
    dialog.client.setCurrentIndex(1)
    dialog.buttons.button(QDialogButtonBox.StandardButton.Ok).click()
    assert (tmp_path / ".claude.json").is_file()
    assert not (tmp_path / "AppData").exists()
    dialog.deleteLater()
    application.processEvents()


def test_server_executable_uses_scripts_for_source_and_sibling_for_frozen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("tededit.agent.register_clients.sysconfig.get_path", lambda _name: str(tmp_path / "Scripts"))
    monkeypatch.setattr("tededit.agent.register_clients.sys.frozen", False, raising=False)
    assert installed_server_executable() == tmp_path / "Scripts/tededit-mcp.exe"
    monkeypatch.setattr("tededit.agent.register_clients.sys.frozen", True)
    monkeypatch.setattr("tededit.agent.register_clients.sys.executable", str(tmp_path / "TED-Edit.exe"))
    assert installed_server_executable() == tmp_path / "tededit-mcp.exe"


@pytest.mark.parametrize("failure", ["create", "write", "close", "replace"])
def test_registration_failure_cleans_owned_temporary_and_allows_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    config: Path = tmp_path / ".claude.json"
    original = b'{"theme":"keep"}'
    config.write_bytes(original)
    plan: RegistrationPlan = planned_registration("claude_code", tmp_path / "mcp.exe", tmp_path)
    temporary: Path = config.with_name(config.name + ".tededit-tmp")
    open_file: Callable[..., BinaryIO] = Path.open

    @contextmanager
    def failing_open(path: Path, mode: str) -> Iterator[BinaryIO]:
        stream: BinaryIO
        if path != temporary:
            with open_file(path, mode) as stream:
                yield stream
            return
        assert mode == "xb"
        if failure == "create":
            raise OSError("injected create failure")
        with open_file(path, mode) as stream:
            wrapped: Mock = Mock(wraps=stream)

            def failing_write(payload: bytes) -> None:
                stream.write(payload[:1])
                raise OSError("injected write failure")

            if failure == "write":
                wrapped.write.side_effect = failing_write
            yield cast(BinaryIO, wrapped)
        if failure == "close":
            raise OSError("injected close failure")

    def failing_replace(source: Path, destination: Path) -> Path:
        raise OSError("injected replace failure")

    injection: pytest.MonkeyPatch
    with monkeypatch.context() as injection:
        injection.setattr(Path, "open", failing_open)
        if failure == "replace":
            injection.setattr(Path, "replace", failing_replace)
        with pytest.raises(OSError, match="injected"):
            apply_registration(plan)
    assert config.read_bytes() == original
    assert not temporary.exists()
    apply_registration(plan)
    assert config.read_bytes() == plan.updated
    assert not temporary.exists()


def test_registration_does_not_clean_another_writers_temporary(tmp_path: Path) -> None:
    plan: RegistrationPlan = planned_registration("claude_code", tmp_path / "mcp.exe", tmp_path)
    temporary: Path = plan.config_file.with_name(plan.config_file.name + ".tededit-tmp")
    temporary.write_bytes(b"another writer")
    with pytest.raises(FileExistsError):
        apply_registration(plan)
    assert temporary.read_bytes() == b"another writer"
    assert not plan.config_file.exists()


def test_production_registration_uses_redirected_roaming_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile: Path = tmp_path / "profile"
    redirected: Path = tmp_path / "redirected-roaming"
    monkeypatch.setenv("APPDATA", str(redirected))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: profile))
    assert production_roaming_root() == redirected
    assert main(["--register", "claude_desktop", "--exe", str(tmp_path / "mcp.exe")]) == 0
    config: Path = redirected / "Claude/claude_desktop_config.json"
    assert json.loads(config.read_bytes())["mcpServers"]["tededit"]["args"] == []
    assert not profile.exists()


def test_dialog_uses_injected_redirected_roaming_folder(tmp_path: Path) -> None:
    application: QApplication = QApplication.instance() or QApplication([])
    redirected: Path = tmp_path / "redirected-roaming"
    dialog: AgentSetupDialog = AgentSetupDialog(None, exe=tmp_path / "mcp.exe",
                                               config_root=tmp_path / "profile",
                                               roaming_root=redirected)
    assert dialog.plan is not None
    assert dialog.plan.config_file == redirected / "Claude/claude_desktop_config.json"
    dialog.reject()
    assert not redirected.exists()
    dialog.deleteLater()
    application.processEvents()
