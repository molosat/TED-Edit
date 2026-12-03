"""Compare GC map bytes across hash seeds and a cold and warm census.
Pytest runs this file as a script in each build subprocess.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tededit.agent.background import GameFolders
from tededit.agent.results import ToolResult
from tededit.agent.server import call_tool
from tededit.agent.sessions import SessionTable
from test_agent_map_builder import DESERT_BRIEF, wait_for_build
from test_agent_terrain_w7 import configured_game_root

DETERMINISM_TIMEOUT_SECONDS = 3600
HASH_SEEDS = ("1", "2")


def build_desert_file(game_root: Path, output: Path) -> None:
    table: SessionTable = SessionTable(lambda: GameFolders(game_root))
    started: ToolResult = call_tool(table, "build_map", {"brief": DESERT_BRIEF})
    finished: ToolResult = wait_for_build(table, str(started.data["build_id"]), DETERMINISM_TIMEOUT_SECONDS)
    assert finished.data["status"] == "finished", finished.data
    output.write_bytes(Path(str(finished.data["working_path"])).read_bytes())


@pytest.mark.hang_timeout(DETERMINISM_TIMEOUT_SECONDS)
def test_same_brief_same_bytes_across_processes(tmp_path: Path) -> None:
    game_root: Path = configured_game_root()
    local_profile: Path = tmp_path / "local"
    local_profile.mkdir()
    environment: dict[str, str] = {**os.environ, "LOCALAPPDATA": str(local_profile)}
    script: Path = Path(__file__).resolve()
    outputs: list[Path] = []
    census_cache: Path = local_profile / "TED-Edit" / "cache" / "map-census"
    for hash_seed in HASH_SEEDS:
        output: Path = tmp_path / f"hash-{hash_seed}.ted"
        child: subprocess.CompletedProcess[str] = subprocess.run(
            [sys.executable, str(script), str(game_root), str(output)],
            env={**environment, "PYTHONHASHSEED": hash_seed}, timeout=DETERMINISM_TIMEOUT_SECONDS,
            capture_output=True, text=True,
        )
        assert child.returncode == 0, child.stdout + child.stderr
        assert any(census_cache.glob("*.json")), "The build did not populate the census cache"
        outputs.append(output)
    cold, warm = outputs
    assert cold.read_bytes() == warm.read_bytes()


if __name__ == "__main__":
    build_desert_file(Path(sys.argv[1]), Path(sys.argv[2]))
