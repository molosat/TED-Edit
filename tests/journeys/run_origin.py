"""Where a run's code came from: run.json in the run folder, written when a run starts (the
commit, whether the work tree had uncommitted changes, the UTC start), and read back when a pass
is approved. It reads git and that one file; it approves nothing (approval.py does)."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .run_record import JSON_INDENT_SPACES

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
RUN_ORIGIN_FILE_NAME = "run.json"
GIT_TIMEOUT_SECONDS = 30
# Where an approval's commit and dirty flag were read: approved.json's commit_source.
COMMIT_SOURCE_RUN_START = "run start"
# A run folder recorded before run.json existed: HEAD when approving, which may not be the run's.
COMMIT_SOURCE_APPROVE_TIME = "approve-time HEAD"


@dataclass
class RunOrigin:
    commit: str
    # The work tree had uncommitted changes to tracked files.
    is_dirty: bool
    # "" when the run folder has no run.json.
    started_utc: str
    commit_source: str


def read_git_commit(repository: Path = REPOSITORY_ROOT) -> str:
    """``git rev-parse HEAD`` of the repository the journeys run from."""
    return run_git(repository, ["rev-parse", "HEAD"]).strip()


def is_work_tree_dirty(repository: Path = REPOSITORY_ROOT) -> bool:
    # Untracked files (scratch notes, a local backlog) do not change what ran.
    return bool(run_git(repository, ["status", "--porcelain", "--untracked-files=no"]).strip())


def run_git(repository: Path, git_arguments: list[str]) -> str:
    completed: subprocess.CompletedProcess[str] = subprocess.run(
        ["git", "-C", str(repository), *git_arguments], capture_output=True, text=True,
        timeout=GIT_TIMEOUT_SECONDS, check=True)
    return completed.stdout


def write_run_origin(run_folder: Path, repository: Path = REPOSITORY_ROOT) -> RunOrigin:
    """Record the repository's commit and dirty flag in ``run_folder``/run.json, now."""
    origin = RunOrigin(read_git_commit(repository), is_work_tree_dirty(repository),
                       datetime.now(UTC).isoformat(timespec="seconds"), COMMIT_SOURCE_RUN_START)
    origin_entry: dict[str, object] = {"commit": origin.commit, "dirty": origin.is_dirty,
                                       "started_utc": origin.started_utc}
    (run_folder / RUN_ORIGIN_FILE_NAME).write_text(json.dumps(origin_entry, indent=JSON_INDENT_SPACES) + "\n",
                                                  encoding="utf-8")
    return origin


def find_run_origin(run_folder: Path, repository: Path = REPOSITORY_ROOT) -> RunOrigin:
    """The run's origin from its run.json; for an older run folder without one, the
    repository's state now, marked COMMIT_SOURCE_APPROVE_TIME."""
    origin_path: Path = run_folder / RUN_ORIGIN_FILE_NAME
    if not origin_path.is_file():
        return RunOrigin(read_git_commit(repository), is_work_tree_dirty(repository), "",
                         COMMIT_SOURCE_APPROVE_TIME)
    origin_entry: dict[str, object] = json.loads(origin_path.read_text(encoding="utf-8"))
    return RunOrigin(str(origin_entry["commit"]), bool(origin_entry["dirty"]), str(origin_entry["started_utc"]),
                     COMMIT_SOURCE_RUN_START)
