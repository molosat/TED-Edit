# Owns the setup, capture and cleanup of one FoC galactic conquest test run.
"""Run with py -3.12 tools/gc_ingame_run.py <command> --run-folder DIR.
Run launch from an interactive terminal.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from ctypes import wintypes
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType
from typing import TypeVar, TypedDict

RECORD_FRAMES_PER_SECOND = 8
RECORD_WIDTH_PX = 1280
LAUNCH_WAIT_SECONDS = 20
GAME_POLL_SECONDS = 10
STOP_WAIT_SECONDS = 10
STOP_POLL_SECONDS = 0.1
STEAM_ID64_BASE = 76561197960265728
STEAM_PROCESS_KEY = r"Software\Valve\Steam\ActiveProcess"
PROFILE_KEY = r"Software\Petroglyph\StarWars FOC\Profiles\Profile0"
GAME_NAMES = ("StarWarsG.exe", "swfoc.exe")
RUN_FILENAME = "run.json"
MEMO_INI_FILENAME = "d3d9_profile.ini"
SW_RESTORE = 9
VK_MENU = 0x12
KEYEVENTF_KEYUP = 0x0002
_SnapshotValue = TypeVar("_SnapshotValue")
LAUNCH_REWRITTEN_FILES = frozenset({
    "log/PGCrashCollector.txt",
    "log/CrashLog.txt",
    "_Audio_Drivers.txt",
    "_GraphicsInit.txt",
    "_MemLog.txt",
    "_warn_message_popup.txt",
    "d3d9_profile.log",
})


@dataclass(frozen=True)
class SteamState:
    steam_pid: int
    active_user: int
    live_steam_pids: tuple[int, ...]


@dataclass
class RunState:
    ted_path: str
    planet: str
    mod_folder: str
    memo_ini_created: bool
    folder_snapshot: dict[str, int]
    profile_snapshot: dict[str, object]
    checks: list[CheckRecord]
    recording: str | None
    finished: bool


class CheckRecord(TypedDict):
    id: str
    verdict: str
    capture: str
    note: str


class _CimProcess(TypedDict):
    ProcessId: int
    Name: str
    CommandLine: str | None
    ExecutablePath: str | None


def judge_steam_state(state: SteamState) -> list[str]:
    problems: list[str] = []
    if state.steam_pid not in state.live_steam_pids:
        live_pids: str = ", ".join(map(str, state.live_steam_pids)) or "none"
        problems.append(f"Steam pid {state.steam_pid} is stale. Live steam.exe PIDs: {live_pids}.")
    if state.active_user == 0:
        problems.append("Steam ActiveUser is 0.")
    return problems


def select_own_game_pids(processes: list[tuple[int, str]], mod_folder: Path) -> list[int]:
    own_argument: str = f"modpath={mod_folder}".casefold()
    return [pid for pid, command_line in processes if own_argument in command_line.casefold().split()]


def snapshot_folder(folder: Path) -> dict[str, int]:
    # Modification time, not size: a rewrite to the same length must still show as a change.
    return {
        path.relative_to(folder).as_posix(): path.stat().st_mtime_ns for path in folder.rglob("*") if path.is_file()
    }


def diff_snapshots(before: dict[str, int], after: dict[str, int]) -> list[str]:
    return _diff_values(before, after, LAUNCH_REWRITTEN_FILES)


def _diff_values(
    before: dict[str, _SnapshotValue],
    after: dict[str, _SnapshotValue],
    ignored: frozenset[str] = frozenset(),
) -> list[str]:
    differences: list[str] = []
    for name in sorted((before.keys() | after.keys()) - ignored):
        if name not in before:
            differences.append(f"added {name}")
        elif name not in after:
            differences.append(f"removed {name}")
        elif before[name] != after[name]:
            differences.append(f"changed {name}")
    return differences


def load_run(run_folder: Path) -> RunState:
    return RunState(**json.loads((run_folder / RUN_FILENAME).read_text(encoding="utf-8")))


def save_run(run_folder: Path, state: RunState) -> None:
    run_folder.mkdir(parents=True, exist_ok=True)
    (run_folder / RUN_FILENAME).write_text(json.dumps(asdict(state), indent=2) + "\n", encoding="utf-8")


def _load_test_mod() -> ModuleType:
    spec = importlib.util.spec_from_file_location("gc_test_mod", Path(__file__).with_name("gc_test_mod.py"))
    assert spec is not None and spec.loader is not None
    test_mod: ModuleType = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(test_mod)
    return test_mod


def _game_root() -> Path:
    from tededit.gamedata import find_game_roots

    configured_root: str | None = os.environ.get("TEDEDIT_GAME_ROOT")
    roots: list[Path] = [Path(configured_root).expanduser().resolve()] if configured_root else find_game_roots()
    for root in roots:
        if (root / "swfoc.exe").is_file():
            return root
    raise SystemExit("Set TEDEDIT_GAME_ROOT to the game's corruption folder containing swfoc.exe.")


def _list_processes(*names: str) -> list[_CimProcess]:
    # CIM supplies the command lines used to verify ownership without adding a psutil dependency.
    process_filter: str = " OR ".join(f"Name = '{name}'" for name in names)
    script: str = (
        "$ErrorActionPreference = 'Stop'; "
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
        f'Get-CimInstance Win32_Process -Filter "{process_filter}" | '
        "Select-Object ProcessId,Name,CommandLine,ExecutablePath | ConvertTo-Json -Compress"
    )
    result: subprocess.CompletedProcess[str] = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
        check=True, capture_output=True, encoding="utf-8",
    )
    if not result.stdout.strip():
        return []
    processes: _CimProcess | list[_CimProcess] = json.loads(result.stdout)
    return processes if isinstance(processes, list) else [processes]


def _list_games() -> list[tuple[int, str]]:
    return [(process["ProcessId"], process["CommandLine"] or "") for process in _list_processes(*GAME_NAMES)]


def _refuse_running_games() -> None:
    games: list[_CimProcess] = _list_processes(*GAME_NAMES)
    if games:
        for game in games:
            print(f'{game["Name"]} PID {game["ProcessId"]}: {game["CommandLine"] or "(command line unavailable)"}')
        raise SystemExit("Close the running game(s) above first; two game instances crashed the GPU driver once.")


def _read_steam_state(live_pids: tuple[int, ...]) -> SteamState:
    import winreg

    values: dict[str, int] = {}
    try:
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, STEAM_PROCESS_KEY)
    except FileNotFoundError:
        return SteamState(0, 0, live_pids)
    with key:
        for name in ("pid", "ActiveUser"):
            try:
                values[name] = winreg.QueryValueEx(key, name)[0]
            except FileNotFoundError:
                # A missing value has the same launch consequence as zero.
                values[name] = 0
    return SteamState(values["pid"], values["ActiveUser"], live_pids)


def _write_steam_state(steam_pid: int, active_user: int) -> None:
    import winreg

    if steam_pid <= 0 or active_user <= 0:
        raise ValueError("Steam launch state requires a live PID and a positive account ID.")
    with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, STEAM_PROCESS_KEY, access=winreg.KEY_SET_VALUE) as key:
        winreg.SetValueEx(key, "pid", 0, winreg.REG_DWORD, steam_pid)
        winreg.SetValueEx(key, "ActiveUser", 0, winreg.REG_DWORD, active_user)


def _read_steam_account(steam_executable: Path) -> int:
    loginusers: Path = steam_executable.parent / "config" / "loginusers.vdf"
    users: list[tuple[str, str]] = re.findall(
        r'"(\d+)"\s*\{([^{}]*)\}', loginusers.read_text(encoding="utf-8-sig")
    )
    if len(users) != 1:
        users = [(steam_id, fields) for steam_id, fields in users if re.search(r'"MostRecent"\s*"1"', fields)]
    if len(users) != 1 or int(users[0][0]) <= STEAM_ID64_BASE:
        raise ValueError(f"Could not identify the Steam account in {loginusers}")
    return int(users[0][0]) - STEAM_ID64_BASE


def _snapshot_profile() -> dict[str, object]:
    import winreg

    try:
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, PROFILE_KEY)
    except FileNotFoundError:
        # The first launch may create Profile0, which the diff will report.
        return {}
    values: dict[str, object] = {}
    with key:
        for index in range(winreg.QueryInfoKey(key)[1]):
            name, value, value_type = winreg.EnumValue(key, index)
            values[name] = [value_type, value.hex() if isinstance(value, bytes) else value]
    return values


def preflight(fix_steam: bool = False) -> int:
    _refuse_running_games()
    steam_processes: list[_CimProcess] = _list_processes("steam.exe")
    state: SteamState = _read_steam_state(tuple(process["ProcessId"] for process in steam_processes))
    problems: list[str] = judge_steam_state(state)
    if not problems:
        print("Steam is ready to launch FoC.")
        return 0
    for problem in problems:
        print(problem)
    candidates: list[_CimProcess] = steam_processes
    if state.steam_pid in state.live_steam_pids:
        candidates = [process for process in steam_processes if process["ProcessId"] == state.steam_pid]
    steam_executable: str | None = candidates[0]["ExecutablePath"] if len(candidates) == 1 else None
    if not steam_executable:
        raise SystemExit("Could not identify one live steam.exe and its executable path.")
    steam_pid: int = candidates[0]["ProcessId"]
    active_user: int = _read_steam_account(Path(steam_executable))
    print(f"--fix-steam would write pid {steam_pid} and ActiveUser {active_user}.")
    if not fix_steam:
        return 1
    _write_steam_state(steam_pid, active_user)
    print("Updated Steam launch state.")
    return 0


def _create_memo_ini(game_root: Path) -> bool:
    if not (game_root / "d3d9.dll").is_file():
        return False
    memo_path: Path = game_root / MEMO_INI_FILENAME
    try:
        memo = memo_path.open("x", encoding="utf-8")
    except FileExistsError:
        return False
    try:
        with memo:
            memo.write("[memo]\nmode=off\n")
    except OSError:
        memo_path.unlink(missing_ok=True)
        raise
    return True


def start(run_folder: Path, ted_path: Path, planet: str) -> int:
    if (run_folder / RUN_FILENAME).exists() and not load_run(run_folder).finished:
        raise SystemExit("This run is unfinished. Run finish before starting a second map.")
    ted_path = ted_path.resolve(strict=True)
    _refuse_running_games()
    game_root: Path = _game_root()
    if run_folder.resolve().is_relative_to(game_root):
        raise SystemExit("Choose a run folder outside the game folder.")
    test_mod: ModuleType = _load_test_mod()
    # Every run shares one mod folder and owns games by its MODPATH, so a second run would claim the first one's game.
    shared_mod_folder: Path = Path(tempfile.gettempdir()) / test_mod.MOD_FOLDER_NAME
    if shared_mod_folder.exists():
        raise SystemExit(f"{shared_mod_folder} belongs to another unfinished run; finish that run first.")
    folder_snapshot: dict[str, int] = snapshot_folder(game_root)
    profile_snapshot: dict[str, object] = _snapshot_profile()
    mod_folder: Path = test_mod.install_gc_test_mod(game_root, ted_path, planet)
    memo_ini_created: bool = False
    try:
        memo_ini_created = _create_memo_ini(game_root)
        save_run(run_folder, RunState(
            ted_path=str(ted_path), planet=planet, mod_folder=str(mod_folder), memo_ini_created=memo_ini_created,
            folder_snapshot=folder_snapshot, profile_snapshot=profile_snapshot, checks=[], recording=None,
            finished=False,
        ))
    except OSError:
        if memo_ini_created:
            (game_root / MEMO_INI_FILENAME).unlink(missing_ok=True)
        test_mod.remove_gc_test_mod(mod_folder)
        raise
    return 0


def _load_unfinished_run(run_folder: Path) -> RunState:
    state: RunState = load_run(run_folder)
    if state.finished:
        raise SystemExit("This run is finished. Use start to begin another run.")
    return state


def _launch_game(game_root: Path, mod_folder: Path) -> None:
    subprocess.Popen(
        [str(game_root / "swfoc.exe"), "LANGUAGE=ENGLISH", f"MODPATH={mod_folder}", "-WINDOWED"],
        cwd=game_root,
        creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP,
    )


def launch(run_folder: Path) -> int:
    state: RunState = _load_unfinished_run(run_folder)
    _refuse_running_games()
    mod_folder: Path = Path(state.mod_folder)
    _launch_game(_game_root(), mod_folder)
    time.sleep(LAUNCH_WAIT_SECONDS)
    # Steam builds can bootstrap a second process, so check the live command lines after startup.
    own_pids: list[int] = select_own_game_pids(_list_games(), mod_folder)
    if not own_pids:
        print("the game exited; run preflight")
        return 1
    for pid in own_pids:
        print(f"Game PID {pid}", flush=True)
    # Stay alive while the game runs: the stall guard kills its whole job, the detached game included, on exit.
    while select_own_game_pids(_list_games(), mod_folder):
        time.sleep(GAME_POLL_SECONDS)
    print("the game exited")
    return 0


def _focus_game_window(own_pids: list[int]) -> tuple[int, int, int, int]:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.EnumWindows.argtypes = (callback_type, wintypes.LPARAM)
    user32.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
    user32.IsWindowVisible.argtypes = (wintypes.HWND,)
    user32.ShowWindow.argtypes = (wintypes.HWND, ctypes.c_int)
    user32.SetForegroundWindow.argtypes = (wintypes.HWND,)
    user32.GetWindowRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
    game_window: int | None = None

    @callback_type
    def find_window(window: int, _parameter: int) -> bool:
        nonlocal game_window
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(window, ctypes.byref(owner))
        if owner.value in own_pids and user32.IsWindowVisible(window):
            game_window = window
            return False
        return True

    user32.EnumWindows(find_window, 0)
    if game_window is None:
        raise SystemExit("No visible window belongs to this run's game.")
    user32.ShowWindow(game_window, SW_RESTORE)
    # Windows restricts background foreground changes. An Alt tap releases the foreground lock.
    user32.keybd_event(VK_MENU, 0, 0, 0)
    user32.keybd_event(VK_MENU, 0, KEYEVENTF_KEYUP, 0)
    if not user32.SetForegroundWindow(game_window):
        raise SystemExit("Windows refused to foreground the game window.")
    rect = wintypes.RECT()
    if not user32.GetWindowRect(game_window, ctypes.byref(rect)):
        raise ctypes.WinError(ctypes.get_last_error())
    return rect.left, rect.top, rect.right, rect.bottom


def focus(run_folder: Path) -> int:
    state: RunState = _load_unfinished_run(run_folder)
    own_pids: list[int] = select_own_game_pids(_list_games(), Path(state.mod_folder))
    print(_focus_game_window(own_pids))
    return 0


def _record_desktop(recording: Path, seconds: int) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-f", "gdigrab", "-framerate", str(RECORD_FRAMES_PER_SECOND), "-i", "desktop",
         "-t", str(seconds), "-vf", f"scale={RECORD_WIDTH_PX}:-2", "-pix_fmt", "yuv420p", str(recording)],
        check=True,
    )


def record(run_folder: Path, seconds: int) -> int:
    if seconds <= 0:
        raise SystemExit("Recording duration must be positive.")
    _load_unfinished_run(run_folder)
    recording: Path = run_folder.resolve() / "battle.mp4"
    _record_desktop(recording, seconds)
    # Reload after recording: checks are recorded into run.json while the recording runs.
    state: RunState = _load_unfinished_run(run_folder)
    state.recording = str(recording)
    save_run(run_folder, state)
    return 0


def _stop_own_game(pid: int, mod_folder: Path) -> None:
    from tededit.testgame import GameProcess

    game = GameProcess.open(pid)
    if game is None:
        # open() gives None only for a process that has already exited: nothing left to stop.
        return
    try:
        # Hold the process handle while rechecking MODPATH so a recycled PID cannot stop a different process.
        if pid not in select_own_game_pids(_list_games(), mod_folder):
            print(f"Leaving game PID {pid} running; MODPATH ownership could not be confirmed.")
            return
        # terminate() also fails when the game exits on its own meanwhile, so only a still-live game is an error.
        is_terminate_refused: bool = game.alive() and not game.terminate() and game.alive()
        if is_terminate_refused:
            raise OSError(f"Could not stop game PID {pid}.")
        deadline: float = time.monotonic() + STOP_WAIT_SECONDS
        while game.alive():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Game PID {pid} did not exit.")
            time.sleep(STOP_POLL_SECONDS)
    finally:
        game.release()


def finish(run_folder: Path) -> int:
    state: RunState = _load_unfinished_run(run_folder)
    game_root: Path = _game_root()
    mod_folder: Path = Path(state.mod_folder)
    games: list[tuple[int, str]] = _list_games()
    own_pids: list[int] = select_own_game_pids(games, mod_folder)
    for pid, command_line in games:
        if pid not in own_pids:
            print(f"Leaving game PID {pid} running: {command_line or '(command line unavailable)'}")
    for pid in own_pids:
        _stop_own_game(pid, mod_folder)
    if mod_folder.exists():
        _load_test_mod().remove_gc_test_mod(mod_folder)
    if state.memo_ini_created:
        (game_root / MEMO_INI_FILENAME).unlink(missing_ok=True)
    folder_diff: list[str] = diff_snapshots(state.folder_snapshot, snapshot_folder(game_root))
    profile_diff: list[str] = _diff_values(state.profile_snapshot, _snapshot_profile())
    for change in folder_diff:
        print(f"Game folder: {change}")
    for change in profile_diff:
        print(f"Profile0: {change}")
    state.finished = True
    save_run(run_folder, state)
    return int(bool(folder_diff or profile_diff))


def main() -> int:
    # Direct script invocation puts tools/ on sys.path instead of the repository root.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    run_option = argparse.ArgumentParser(add_help=False)
    run_option.add_argument("--run-folder", type=Path, required=True, metavar="DIR")
    commands = parser.add_subparsers(dest="command", required=True)
    preflight_parser = commands.add_parser("preflight", parents=[run_option])
    preflight_parser.add_argument("--fix-steam", action="store_true")
    start_parser = commands.add_parser("start", parents=[run_option])
    start_parser.add_argument("ted_path", type=Path, metavar="map.ted")
    start_parser.add_argument("planet")
    commands.add_parser("launch", parents=[run_option], help="Launch from a real terminal tab.")
    commands.add_parser("focus", parents=[run_option])
    record_parser = commands.add_parser("record", parents=[run_option])
    record_parser.add_argument("seconds", type=int)
    commands.add_parser("finish", parents=[run_option])

    arguments: argparse.Namespace = parser.parse_args()
    try:
        match arguments.command:
            case "preflight":
                return preflight(arguments.fix_steam)
            case "start":
                return start(arguments.run_folder, arguments.ted_path, arguments.planet)
            case "launch":
                return launch(arguments.run_folder)
            case "focus":
                return focus(arguments.run_folder)
            case "record":
                return record(arguments.run_folder, arguments.seconds)
            case "finish":
                return finish(arguments.run_folder)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
    raise AssertionError(f"Unhandled command {arguments.command}")


if __name__ == "__main__":
    raise SystemExit(main())
