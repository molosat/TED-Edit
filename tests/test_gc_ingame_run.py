# These tests cover run state and ownership decisions without calling Windows or Steam.
"""Unit tests for the GC in-game run tool."""

import importlib.util
import sys
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).resolve().parents[1] / "tools" / "gc_ingame_run.py"
spec = importlib.util.spec_from_file_location("gc_ingame_run", MODULE_PATH)
assert spec is not None and spec.loader is not None
run_tool = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = run_tool
spec.loader.exec_module(run_tool)


@pytest.fixture
def run_state() -> run_tool.RunState:
    return run_tool.RunState(
        ted_path="map.ted",
        planet="Tatooine",
        mod_folder=r"C:\temp\tededit_gc_test_mod",
        memo_ini_created=True,
        folder_snapshot={"Data/x.xml": 3},
        profile_snapshot={"Language": "ENGLISH"},
        checks=[{"id": "ai_defends", "verdict": "pass"}],
        recording="battle.mp4",
        finished=False,
    )


def test_judge_steam_state_reports_stale_pid() -> None:
    problems: list[str] = run_tool.judge_steam_state(run_tool.SteamState(0, 1509820522, (134500,)))
    assert len(problems) == 1
    assert "pid 0" in problems[0]
    assert "134500" in problems[0]


def test_judge_steam_state_reports_zero_user() -> None:
    problems: list[str] = run_tool.judge_steam_state(run_tool.SteamState(134500, 0, (134500,)))
    assert len(problems) == 1
    assert "ActiveUser" in problems[0]


def test_judge_steam_state_accepts_live() -> None:
    assert run_tool.judge_steam_state(run_tool.SteamState(134500, 1509820522, (134500,))) == []


def test_select_own_game_pids_ignores_other_modpaths() -> None:
    processes: list[tuple[int, str]] = [
        (1, r"StarWarsG.exe LANGUAGE=ENGLISH MODPATH=C:\Temp\tededit_gc_test_mod -WINDOWED"),
        (2, r"StarWarsG.exe MODPATH=Mods\other"),
    ]
    mod_folder: Path = Path(r"C:\temp\tededit_gc_test_mod")
    assert run_tool.select_own_game_pids(processes, mod_folder) == [1]
    assert run_tool.select_own_game_pids([(3, "StarWarsG.exe -WINDOWED")], mod_folder) == []


def test_diff_snapshots_ignores_launch_logs_only() -> None:
    before: dict[str, int] = {"a.txt": 1, "log/PGCrashCollector.txt": 5}
    after: dict[str, int] = {"a.txt": 2, "log/PGCrashCollector.txt": 9, "new.ini": 3}
    assert run_tool.diff_snapshots(before, after) == ["changed a.txt", "added new.ini"]


def test_snapshot_folder_uses_posix_relative_paths(tmp_path: Path) -> None:
    data_folder: Path = tmp_path / "Data"
    data_folder.mkdir()
    (data_folder / "x.xml").write_bytes(b"xml")
    assert run_tool.snapshot_folder(tmp_path) == {"Data/x.xml": (data_folder / "x.xml").stat().st_mtime_ns}


def test_start_refuses_unfinished_run(tmp_path: Path, run_state: run_tool.RunState) -> None:
    run_tool.save_run(tmp_path, run_state)
    with pytest.raises(SystemExit, match="finish"):
        run_tool.start(tmp_path, Path("second.ted"), "Tatooine")


def test_run_state_round_trips(tmp_path: Path, run_state: run_tool.RunState) -> None:
    run_tool.save_run(tmp_path, run_state)
    assert run_tool.load_run(tmp_path) == run_state


def test_record_keeps_checks_recorded_while_it_runs(
    tmp_path: Path, run_state: run_tool.RunState, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_state.checks = []
    run_tool.save_run(tmp_path, run_state)
    recorded_check: run_tool.CheckRecord = {"id": "ai_defends", "verdict": "pass", "capture": "a.png", "note": "n"}

    def record_check_meanwhile(recording: Path, seconds: int) -> None:
        state: run_tool.RunState = run_tool.load_run(tmp_path)
        state.checks.append(recorded_check)
        run_tool.save_run(tmp_path, state)

    monkeypatch.setattr(run_tool, "_record_desktop", record_check_meanwhile)
    run_tool.record(tmp_path, 1)
    assert run_tool.load_run(tmp_path).checks == [recorded_check]
