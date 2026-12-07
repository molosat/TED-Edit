"""Inspect release wiring without building or launching a frozen executable."""

import ast
from pathlib import Path
import subprocess
from typing import cast
from unittest.mock import Mock

import pytest

from tededit.agent import AgentContext
from tededit.agent import render_host
from tededit.agent.server import main

ROOT: Path = Path(__file__).resolve().parents[1]


def test_spec_collects_both_console_and_gui_executables() -> None:
    tree: ast.Module = ast.parse((ROOT / "packaging/tededit.spec").read_text(encoding="utf-8"))
    calls: list[ast.Call] = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                           and isinstance(node.func, ast.Name)]
    # Keywords that name spec variables (icon=app_icon) keep the variable name; literals are evaluated.
    executables: dict[str, dict[str, object]] = {
        next(keyword.value.value for keyword in node.keywords if keyword.arg == "name"):
        {keyword.arg: keyword.value.id if isinstance(keyword.value, ast.Name) else ast.literal_eval(keyword.value)
         for keyword in node.keywords}
        for node in calls if node.func.id == "EXE"
    }
    assert executables["TED-Edit"]["console"] is False
    assert executables["tededit-mcp"]["console"] is True
    assert executables["TED-Edit"]["icon"] == executables["tededit-mcp"]["icon"] == "app_icon"
    # The running window loads the same file at runtime, so the spec must also bundle it.
    assert '(app_icon, "tededit/ui")' in (ROOT / "packaging/tededit.spec").read_text(encoding="utf-8")
    collection: ast.Call = next(node for node in calls if node.func.id == "COLLECT")
    assert {argument.id for argument in collection.args if isinstance(argument, ast.Name)} >= {"exe", "agent_exe"}
    entrypoint: str = (ROOT / "packaging/agent_entrypoint.py").read_text(encoding="utf-8")
    assert "from tededit.agent.server import main" in entrypoint
    assert "ui.main_window" not in entrypoint


def test_app_icon_carries_small_and_large_frames() -> None:
    from PIL import Image
    from tededit.__main__ import APP_ICON_PATH

    with Image.open(APP_ICON_PATH) as icon:
        frame_sizes: set[tuple[int, int]] = set(icon.info["sizes"])
    # Windows draws 16 px in title bars, 32 px on the taskbar and in Alt-Tab, 256 px in large Explorer views.
    assert {(16, 16), (32, 32), (256, 256)} <= frame_sizes


def test_frozen_render_host_uses_console_executable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(render_host.sys, "frozen", True, raising=False)
    monkeypatch.setattr(render_host.sys, "executable", str(tmp_path / "TED-Edit.exe"))
    monkeypatch.setattr("tededit.agent.tools_render.prepare_review", lambda _context: None)
    child: Mock = Mock(args=[], returncode=0)
    child.communicate.return_value = (b"images", b"")
    child.poll.return_value = 0
    launch: Mock = Mock(return_value=child)
    monkeypatch.setattr(render_host.subprocess, "Popen", launch)
    result: subprocess.CompletedProcess[bytes] = render_host.run_host(
        cast(AgentContext, None), cast(render_host.RenderRequest, {}))
    assert launch.call_args.args[0] == [str(tmp_path / "tededit-mcp.exe"), "--render-host"]
    assert result.stdout == b"images"
    render: Mock = Mock(return_value=0)
    monkeypatch.setattr(render_host, "main", render)
    assert main(["--render-host"]) == 0
    render.assert_called_once_with()
