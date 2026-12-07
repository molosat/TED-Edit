"""Both MCP launchers, run in fresh processes with the SDK hidden, exit with the agent-extra message."""

import subprocess
import sys
from pathlib import Path

import pytest

from tededit.agent.server import MCP_EXTRA_MISSING_EXIT_CODE, MCP_EXTRA_REQUIRED_MESSAGE


REPOSITORY_ROOT: Path = Path(__file__).resolve().parent.parent
STARTUP_TIMEOUT_SECONDS = 30
EXPECTED_STDERR: str = MCP_EXTRA_REQUIRED_MESSAGE + "\n"
HIDE_MCP = (
    "import sys\n"
    "sys.modules['mcp'] = None\n"
    "sys.modules['anyio'] = None\n"
)


@pytest.mark.parametrize("launch", [
    pytest.param(
        "from tededit.agent.server import main\nraise SystemExit(main())",
        id="console-script",
    ),
    pytest.param(
        "import runpy\nsys.argv.append('mcp')\nrunpy.run_module('tededit', run_name='__main__', alter_sys=True)",
        id="python-module",
    ),
])
def test_mcp_launch_requires_agent_extra(launch: str) -> None:
    result: subprocess.CompletedProcess[str] = subprocess.run(
        [sys.executable, "-c", HIDE_MCP + launch],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        timeout=STARTUP_TIMEOUT_SECONDS,
    )
    assert result.stdout == ""
    assert result.stderr == EXPECTED_STDERR
    assert result.returncode == MCP_EXTRA_MISSING_EXIT_CODE
