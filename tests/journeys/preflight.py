"""The checks the supervisor runs before any journey: is the machine fit to record one? Each
check returns a short problem or None; check_preflight lists the problems. It changes nothing
on the machine: it does not wake the display, close a game, take the lock or mute anything.

How each item is detected:
- display asleep: the console display state (GUID_CONSOLE_DISPLAY_STATE), which Windows
  reports to a power-setting callback as soon as it is registered. A suspended display can
  still read "on"; the runner's present check catches that case during the run.
- game running: StarWarsG.exe or swfoc.exe in tasklist's process list.
- machine lock: %PUBLIC%\\Documents\\TED-Edit\\runner-locks\\MACHINE_BUSY exists (machine_lock.py). A lock a dead TED-Edit
  journeys supervisor left (its owner line names a process id that has ended) reads as stale.
- notifications not muted: best effort through the undocumented WNF state Windows' Focus
  Assist / Do Not Disturb publishes (0 = off, 1 = priority only, 2 = alarms only).
- DPI: the primary display's effective DPI read under a DPI-aware thread context, against
  96 (100%).
A check that cannot read the machine (tasklist or the DPI call fails) reports that as its
problem: the run must not start on a machine it could not check."""

from __future__ import annotations

import ctypes
import subprocess
import threading
from collections.abc import Callable
from ctypes import wintypes
from pathlib import Path

from . import machine_lock

GAME_PROCESS_NAMES: tuple[str, ...] = ("StarWarsG.exe", "swfoc.exe")
REQUIRED_DPI_PERCENT = 100
DPI_AT_100_PERCENT = 96
DISPLAY_STATE_TIMEOUT_SECONDS = 2.0

# GUID_CONSOLE_DISPLAY_STATE: 0 off, 1 on, 2 dimmed.
DISPLAY_STATE_GUID: tuple[int, int, int, bytes] = (0x6FE69556, 0x704A, 0x47A0,
                                                   bytes((0x8F, 0x24, 0xC2, 0x8D, 0x93, 0x6F, 0xDA, 0x47)))
DISPLAY_OFF = 0
DEVICE_NOTIFY_CALLBACK = 2
# POWERBROADCAST_SETTING: a 16-byte GUID and a 4-byte DataLength, then the data.
POWER_SETTING_DATA_OFFSET_BYTES = 20
# WNF_SHEL_QUIETHOURS_ACTIVE_PROFILE_CHANGED, the Focus Assist profile (0 means off).
FOCUS_ASSIST_WNF_STATE_NAME = 0x0D83063EA3BF1C75
FOCUS_ASSIST_OFF = 0
DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
MONITOR_DEFAULTTOPRIMARY = 1
MDT_EFFECTIVE_DPI = 0

_user32 = ctypes.WinDLL("user32")
_user32.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
_user32.SetThreadDpiAwarenessContext.argtypes = (ctypes.c_void_p,)
_user32.MonitorFromPoint.restype = ctypes.c_void_p
_user32.MonitorFromPoint.argtypes = (wintypes.POINT, wintypes.DWORD)


class _Guid(ctypes.Structure):
    _fields_ = [("data1", wintypes.DWORD), ("data2", wintypes.WORD), ("data3", wintypes.WORD),
                ("data4", ctypes.c_ubyte * 8)]


# ULONG callback(PVOID context, ULONG type, PVOID setting), from powrprof's notifications.
_PowerCallback = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p, wintypes.ULONG, ctypes.c_void_p)


class _CallbackParameters(ctypes.Structure):
    _fields_ = [("callback", _PowerCallback), ("context", ctypes.c_void_p)]


def check_preflight() -> list[str]:
    """Every problem found; empty when the machine is ready."""
    checks: list[Callable[[], str | None]] = [check_display_awake, check_no_game_running, check_machine_lock_free,
                                              check_notifications_muted, check_dpi]
    problems: list[str | None] = [check() for check in checks]
    return [problem for problem in problems if problem is not None]


def check_display_awake() -> str | None:
    state: int | None = read_display_state()
    # An unknown state passes on purpose: the runner's check_presenting still stops a run on an
    # asleep display (three blank frame skips), and failing here would block runs whenever
    # Windows is slow to report.
    return "display asleep" if state == DISPLAY_OFF else None


def check_no_game_running() -> str | None:
    try:
        process_names: list[str] = list_process_names()
    except (OSError, subprocess.CalledProcessError) as exc:
        return f"could not list processes: {exc}"
    running: set[str] = {name.casefold() for name in process_names}
    games: list[str] = [name for name in GAME_PROCESS_NAMES if name.casefold() in running]
    return f"game running: {', '.join(games)}" if games else None


def check_machine_lock_free() -> str | None:
    lock_path: Path = machine_lock.MACHINE_LOCK_PATH
    if not lock_path.exists():
        return None
    owner: str = machine_lock.read_lock_owner(lock_path)
    dead_pid: int | None = machine_lock.find_dead_owner_pid(owner)
    if dead_pid is not None:
        return f"stale lock from a dead TED-Edit journeys run (pid {dead_pid})"
    return f"machine lock held by {owner}"


def check_notifications_muted() -> str | None:
    profile: int | None = read_focus_assist_profile()
    if profile is None:
        return None  # best effort: Windows did not say, and a toast is unlikely to cover a step
    return "notifications not muted" if profile == FOCUS_ASSIST_OFF else None


def check_dpi() -> str | None:
    try:
        dpi: int = read_primary_display_dpi()
    except OSError as exc:
        return f"could not read the display's DPI: {exc}"
    # 96 DPI is 100% scaling.
    percent: int = dpi * REQUIRED_DPI_PERCENT // DPI_AT_100_PERCENT
    return None if percent == REQUIRED_DPI_PERCENT else f"DPI is {percent}%, need {REQUIRED_DPI_PERCENT}%"


def list_process_names() -> list[str]:
    """The image names of every running process."""
    listing: str = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True,
                                  check=True).stdout
    # Each line is "Image Name","PID",...; the image name is the first quoted field.
    return [line.split('","', 1)[0].strip('"') for line in listing.splitlines() if line.startswith('"')]


def read_display_state() -> int | None:
    """The console display state, or None if Windows did not report it in time or the
    notification registration failed."""
    reported_states: list[int] = []
    reported = threading.Event()

    def on_power_setting(_context: int | None, _event_type: int, setting_address: int | None) -> int:
        if setting_address:
            reported_states.append(wintypes.DWORD.from_address(setting_address + POWER_SETTING_DATA_OFFSET_BYTES).value)
            reported.set()
        return 0

    data1, data2, data3, data4 = DISPLAY_STATE_GUID
    guid = _Guid(data1, data2, data3, (ctypes.c_ubyte * 8)(*data4))
    parameters = _CallbackParameters(_PowerCallback(on_power_setting), None)
    registration = ctypes.c_void_p()
    powrprof = ctypes.WinDLL("powrprof")
    if powrprof.PowerSettingRegisterNotification(ctypes.byref(guid), DEVICE_NOTIFY_CALLBACK,
                                                 ctypes.byref(parameters), ctypes.byref(registration)) != 0:
        return None
    try:
        reported.wait(DISPLAY_STATE_TIMEOUT_SECONDS)
    finally:
        powrprof.PowerSettingUnregisterNotification(registration)
    return reported_states[0] if reported_states else None


def read_focus_assist_profile() -> int | None:
    """Focus Assist's active profile, or None if the WNF state cannot be read."""
    state_name = ctypes.c_uint64(FOCUS_ASSIST_WNF_STATE_NAME)
    change_stamp = wintypes.ULONG()
    profile = wintypes.DWORD()
    profile_size = wintypes.ULONG(ctypes.sizeof(profile))
    status: int = ctypes.WinDLL("ntdll").NtQueryWnfStateData(ctypes.byref(state_name), None, None,
                                                             ctypes.byref(change_stamp), ctypes.byref(profile),
                                                             ctypes.byref(profile_size))
    return profile.value if status == 0 else None


def read_primary_display_dpi() -> int:
    """The primary display's DPI now, read under a DPI-aware thread context: an unaware thread
    is always told 96. (The system DPI would miss a scale changed since sign-in.)"""
    previous_context: int | None = _user32.SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)
    try:
        monitor: int | None = _user32.MonitorFromPoint(wintypes.POINT(0, 0), MONITOR_DEFAULTTOPRIMARY)
        dpi_x, dpi_y = wintypes.UINT(), wintypes.UINT()
        status: int = ctypes.WinDLL("shcore").GetDpiForMonitor(monitor, MDT_EFFECTIVE_DPI, ctypes.byref(dpi_x),
                                                               ctypes.byref(dpi_y))
    finally:
        _user32.SetThreadDpiAwarenessContext(previous_context)
    if status != 0:
        raise OSError(f"GetDpiForMonitor failed (HRESULT {status:#x})")
    return dpi_x.value
