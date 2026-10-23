"""Install a saved map in a mod skirmish slot and launch FoC.

Phase 7 W7 (Decision 17) adds the test loop's Qt-free parts: the running
games under the configured game folder (P7-K4), closing one (ask its windows,
then terminate after a timeout), the slot's lobby preview with its one-time
backup, and the game's log folder before and after a run. Process functions
take injected listings, openers and clocks, so tests never touch a real one.
"""

import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import weakref

from . import gamedata


SLOT = re.compile(r"^_MP_(LAND|SPACE)_[A-Z0-9_]+$", re.I | re.ASCII)


def slot_names(game_data, kind):
    """List shipped multiplayer slots for a map kind."""
    if game_data is None or kind.lower() not in ("land", "space"):
        return []
    try:
        names = game_data.list(f"DATA/ART/MAPS/_MP_{kind.upper()}_*.TED")
        paths = [Path(name.replace("\\", "/").upper()) for name in names]
        return sorted({path.stem for path in paths
                       if path.suffix == ".TED" and SLOT.fullmatch(path.stem)
                       and path.stem.startswith(f"_MP_{kind.upper()}_")})
    except Exception:
        return []


def game_executable(root):
    """Find the retail FoC launcher."""
    for name in ("swfoc.exe", "StarWarsG.exe"):
        path = Path(root) / name
        if path.is_file():
            return path
    raise ValueError(f"No swfoc.exe or StarWarsG.exe in {root}")


def check_destination(game_root, mod_folder, slot):
    """The mod folder and slot checks the install makes before it writes;
    returns the resolved mod folder."""
    root, mod = Path(game_root).resolve(), Path(mod_folder).resolve()
    data = (root / "Data").resolve()
    if mod == root or mod == data or data in mod.parents:
        raise ValueError("Choose a mod folder outside the game's own Data directory and game root")
    if not SLOT.fullmatch(slot):
        raise ValueError("Slot must be _MP_LAND_<NAME> or _MP_SPACE_<NAME>, without an extension")
    return mod


def _replace_atomically(target, payload):
    """Write ``payload`` beside ``target`` and move it over in one step: a
    failure leaves the old file as it was and no temporary behind."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def install_test_map(map_path, game_root, mod_folder, slot):
    """Atomically replace a mod's multiplayer slot with saved map bytes."""
    mod = check_destination(game_root, mod_folder, slot)
    target = mod / "Data/Art/Maps" / f"{slot.upper()}.TED"
    payload = Path(map_path).read_bytes()
    _replace_atomically(target, payload)
    return target


def launch_arguments(game_root, mod_folder, windowed):
    """Build the retail MODPATH command line and working directory."""
    root, mod = Path(game_root).resolve(), Path(mod_folder).resolve()
    value = mod.relative_to(root) if mod.is_relative_to(root) else mod
    modpath = str(value).replace("/", "\\")
    argv = [str(game_executable(root)), f"MODPATH={modpath}"]
    if windowed:
        argv.append("WINDOWED")
    return argv, root


def launch(game_root, mod_folder, windowed, popen=subprocess.Popen):
    """Start the game without waiting for it to exit."""
    argv, cwd = launch_arguments(game_root, mod_folder, windowed)
    if os.name == "nt":
        options = {"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP}
    else:
        options = {"start_new_session": True}
    return popen(argv, cwd=cwd, **options)


# -- Phase 7 W7: running games (P7-K4) ------------------------------------------

GAME_EXECUTABLES = ("swfoc.exe", "StarWarsG.exe")
_GAME_NAMES = frozenset(name.casefold() for name in GAME_EXECUTABLES)


def _image_name(image):
    return Path(str(image).replace("\\", "/")).name.casefold()


def _key(path):
    """A path compared as Windows compares it: resolved and case-folded."""
    return Path(os.path.normcase(str(Path(str(path).replace("\\", "/")).resolve())))


def is_game_under(game_root, image):
    """True when ``image`` is ``swfoc.exe`` or ``StarWarsG.exe`` under
    ``game_root`` (P7-K4). An unreadable path (None, empty) never is."""
    if not image or _image_name(image) not in _GAME_NAMES:
        return False
    try:
        path, root = _key(image), _key(game_root)
    except (OSError, ValueError):
        return False
    return path != root and path.is_relative_to(root)


def running_games(game_root, processes=None):
    """The ids of the game processes under ``game_root``, in listing order.

    ``processes`` is an iterable of ``(pid, image_path)``. By default the
    system is asked (``open_games`` with wait-only handles, released at once):
    use ``open_games`` itself to act on a game, since a bare id can name
    another process by the time it is used."""
    if processes is None:
        held = open_games(game_root, opener=GameProcess.watch)
        for process in held:
            process.release()
        return [process.pid for process in held]
    return [int(pid) for pid, image in processes if is_game_under(game_root, image)]


_WAIT_OBJECT_0, _WAIT_TIMEOUT = 0x0, 0x102     # WaitForSingleObject: exited, still running


if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _TH32CS_SNAPPROCESS = 0x2
    _PROCESS_TERMINATE, _SYNCHRONIZE, _PROCESS_QUERY_LIMITED = 0x0001, 0x00100000, 0x1000
    _WM_CLOSE = 0x0010
    _ERROR_INVALID_PARAMETER = 87
    _INVALID_HANDLE = wintypes.HANDLE(-1).value

    class _ProcessEntry(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
                    ("th32ProcessID", wintypes.DWORD), ("th32DefaultHeapID", ctypes.c_size_t),
                    ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
                    ("th32ParentProcessID", wintypes.DWORD), ("pcPriClassBase", ctypes.c_long),
                    ("dwFlags", wintypes.DWORD), ("szExeFile", wintypes.WCHAR * 260)]

    _kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    _kernel32.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
    _kernel32.Process32FirstW.argtypes = (wintypes.HANDLE, ctypes.POINTER(_ProcessEntry))
    _kernel32.Process32NextW.argtypes = (wintypes.HANDLE, ctypes.POINTER(_ProcessEntry))
    _kernel32.OpenProcess.restype = wintypes.HANDLE
    _kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    _kernel32.QueryFullProcessImageNameW.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                                     ctypes.POINTER(wintypes.DWORD))
    _kernel32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    _kernel32.WaitForSingleObject.restype = wintypes.DWORD
    _kernel32.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)
    _WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    _user32.EnumWindows.argtypes = (_WNDENUMPROC, wintypes.LPARAM)
    _user32.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
    _user32.PostMessageW.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)


def _open_process(access, pid):
    """The one place a process handle is opened (tests guard it): the handle,
    None when the process no longer exists, PermissionError when refused."""
    if sys.platform != "win32":
        raise PermissionError("Opening a game process is supported on Windows only")
    handle = _kernel32.OpenProcess(access, False, int(pid))
    if not handle:
        error = ctypes.get_last_error()
        if error == _ERROR_INVALID_PARAMETER:
            return None
        raise PermissionError(f"Windows refused access to process {pid} (error {error})")
    return handle


def _query_image(handle):
    """The executable path of a held process handle, None when unreadable
    (tests guard it)."""
    if sys.platform != "win32":
        return None
    size = wintypes.DWORD(32768)
    buffer = ctypes.create_unicode_buffer(size.value)
    if not _kernel32.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)):
        return None
    return buffer.value


def _close_handle(handle):
    if sys.platform == "win32" and handle:
        _kernel32.CloseHandle(handle)


def process_names():
    """``(pid, executable name)`` for every process: a Toolhelp snapshot,
    names only, no process is opened."""
    if sys.platform != "win32":
        return []
    snapshot = _kernel32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
    if snapshot in (None, _INVALID_HANDLE):
        raise OSError(ctypes.get_last_error(), "Could not list the running processes")
    try:
        entry = _ProcessEntry()
        entry.dwSize = ctypes.sizeof(_ProcessEntry)
        names = []
        more = _kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
        while more:
            names.append((int(entry.th32ProcessID), entry.szExeFile))
            more = _kernel32.Process32NextW(snapshot, ctypes.byref(entry))
        return names
    finally:
        _kernel32.CloseHandle(snapshot)


class GameProcess:
    """One game process held by a handle. While it is held the process
    object cannot go away, so its id cannot name another process: the path
    check, the wait, the close request and the terminate all go through this
    handle. ``release`` closes it; a finalizer closes a forgotten one."""

    def __init__(self, pid, handle):
        self.pid, self._handle = int(pid), handle
        self._finalizer = weakref.finalize(self, _close_handle, handle)

    @classmethod
    def open(cls, pid):
        """Query, wait and terminate rights; None when the process no longer
        exists, PermissionError when Windows refuses."""
        handle = _open_process(_PROCESS_TERMINATE | _SYNCHRONIZE | _PROCESS_QUERY_LIMITED, pid)
        return None if handle is None else cls(pid, handle)

    @classmethod
    def watch(cls, pid):
        """Query and wait rights only: a watch can never terminate."""
        handle = _open_process(_SYNCHRONIZE | _PROCESS_QUERY_LIMITED, pid)
        return None if handle is None else cls(pid, handle)

    @property
    def released(self):
        return self._handle is None

    def _held(self):
        if self._handle is None:
            raise ValueError(f"Process {self.pid}'s handle was released")
        return self._handle

    def image_path(self):
        return _query_image(self._held())

    def alive(self):
        """True while the process runs, False once it exited. A failed wait
        (WAIT_FAILED, or any other result) raises: it is never an exit. The
        closer and the watch end failed on it, reported, handles released."""
        result = _kernel32.WaitForSingleObject(self._held(), 0)
        if result == _WAIT_OBJECT_0:
            return False
        if result == _WAIT_TIMEOUT:
            return True
        error = ctypes.get_last_error() if sys.platform == "win32" else 0
        raise OSError(error, f"Waiting on process {self.pid} failed (code {result:#x}, error {error})")

    def request_close(self):
        """Post WM_CLOSE to the process's top-level windows; the count posted."""
        self._held()
        posted = []

        def visit(hwnd, _param):
            owner = wintypes.DWORD()
            _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
            if owner.value == self.pid and _user32.PostMessageW(hwnd, _WM_CLOSE, 0, 0):
                posted.append(hwnd)
            return True
        _user32.EnumWindows(_WNDENUMPROC(visit), 0)
        return len(posted)

    def terminate(self):
        return bool(_kernel32.TerminateProcess(self._held(), 1))

    def release(self):
        if self._handle is not None:
            self._handle = None
            self._finalizer()


def image_of(process):
    try:
        return process.image_path()
    except Exception:          # an unreadable path is never the game
        return None


def open_games(game_root, *, opener=None, names=None, strict=False):
    """Held handles for the game processes under ``game_root`` (P7-K4).

    The names come from a snapshot (``names`` injects one); each game-named
    process is opened (``opener``, by default with the rights to close it)
    and its path is read through that handle, so the process checked is the
    process held. Processes outside the root are released at once and never
    returned. One refused by Windows or with an unreadable path is skipped,
    or, ``strict`` (the launch gate, which cannot tell it is not a running
    game), raises ``OSError``. The caller owns the handles and releases each;
    on an error every handle taken is released."""
    opener = GameProcess.open if opener is None else opener
    listing = process_names() if names is None else names()
    held = []
    try:
        for pid, name in listing:
            if _image_name(name) not in _GAME_NAMES:
                continue
            try:
                process = opener(pid)
            except PermissionError:
                if strict:
                    raise
                continue
            if process is None:
                continue                       # it exited meanwhile
            try:
                image = process.image_path() if strict else image_of(process)
                if strict and image is None:
                    raise OSError(f"The path of game process {pid} ({name}) could not be read")
            except BaseException:
                process.release()
                raise
            if is_game_under(game_root, image):
                held.append(process)
            else:
                process.release()
    except BaseException:
        for process in held:
            process.release()
        raise
    return held


CLOSE_TIMEOUT = 10.0      # W7: ask the window to close, terminate after 10 s
TERMINATE_GRACE = 5.0     # how long a terminated game may take to exit
CLOSE_POLL = 0.25
DONE_STATES = frozenset({"closed", "terminated", "refused", "failed", "cancelled"})


class GameCloser:
    """Close one held game process a step at a time, so the GUI can drive it
    from a timer and never wait.

    The first step checks, through the held handle, that the executable lies
    under ``game_root`` (P7-K4; otherwise ``refused``, and nothing is asked
    of it) and asks its windows to close. Later steps watch it exit. Past
    ``timeout`` the path is checked through the handle again, and only then
    is it terminated, once; a game still alive ``grace`` seconds after that
    has ``failed``. Every path ends in one of ``DONE_STATES`` within
    ``timeout + grace`` seconds, and the handle is released on every one.
    ``cancel`` releases it without closing anything."""

    def __init__(self, process, game_root, timeout=CLOSE_TIMEOUT, *, clock=time.monotonic, grace=TERMINATE_GRACE):
        self.process, self.game_root = process, game_root
        self.pid = process.pid
        self.timeout, self.grace, self.clock = float(timeout), float(grace), clock
        self.state, self.message, self.deadline = "opening", "", None
        self.acted = False       # asked to close (or terminated): not a process found already gone

    @property
    def done(self):
        return self.state in DONE_STATES

    def _finish(self, state, message=""):
        self.state, self.message = state, message
        self.process.release()
        return state

    def _refuse(self, doing):
        image = image_of(self.process)
        if is_game_under(self.game_root, image):
            return None
        return self._finish("refused", f"Process {self.pid} ({image or 'executable path unreadable'}) is not the "
                                       f"game under the game folder {self.game_root}; it was not {doing}")

    def cancel(self):
        if not self.done:
            self._finish("cancelled", "Closing was cancelled; the game was left as it was")

    def step(self):
        if self.done:
            return self.state
        try:
            if self.state == "opening":
                if not self.process.alive():
                    return self._finish("closed")
                refused = self._refuse("asked to close")
                if refused:
                    return refused
                self.process.request_close()
                self.acted = True
                self.state, self.deadline = "closing", self.clock() + self.timeout
                return self.state
            if not self.process.alive():
                return self._finish("closed" if self.state == "closing" else "terminated")
            if self.clock() < self.deadline:
                return self.state
            if self.state == "closing":
                refused = self._refuse("terminated")       # checked again, through the handle, right before
                if refused:
                    return refused
                if not self.process.terminate():
                    return self._finish("failed", f"Could not terminate the game (process {self.pid})")
                self.state, self.deadline = "terminating", self.clock() + self.grace
                return self.state
            return self._finish("failed", f"The game (process {self.pid}) did not exit after it was terminated")
        except Exception as exc:   # an OS error ends the close; it is reported, never retried
            return self._finish("failed", f"Closing the game (process {self.pid}) failed: {exc}")


HANDOVER_SECONDS = 10.0    # how long the launcher's game may take to appear after the launcher exits


class GameWatch:
    """Follow a launched game until no game process is left under
    ``game_root``, a step at a time (the GUI steps it from a timer).

    What was launched is a bootstrap launcher (``swfoc.exe``, and the default
    when ``executable`` is not given) or the game itself (``StarWarsG.exe``).

    Phases: ``starting`` (the launcher runs and no game is held yet; a
    listed launcher may be held, and it is never the game), ``handover`` (the
    launcher exited by itself and its game has not appeared; at most
    ``handover`` seconds; it starts when the exit is seen, before the listing,
    which can fail) and ``playing`` (a game process other than the launcher
    is held by a wait-only handle, or the launched game itself runs). A
    launched game, or a launcher Test again closed
    (``launcher_was_closed``), ends the run when it exits: no hand-over. The listing costs about 14 ms, so once a game is
    held a step is a few handle checks; it runs again only when no game held
    is alive. The watch ends ``exited`` when no game is left (or none appeared
    within the hand-over), or ``failed``, with the reason, after
    ``MAX_FAILURES`` listings in a row raise or on any other error. Every
    end and ``cancel`` release the handles."""

    MAX_FAILURES = 3

    def __init__(self, game_root, launched=None, *, opener=None, names=None, clock=time.monotonic,
                 handover=HANDOVER_SECONDS, executable=None):
        self.game_root, self.launched = game_root, launched
        self.opener, self.names = opener, names       # None: the system's, looked up per step
        self.clock, self.handover = clock, float(handover)
        self.tracked = {}
        self.state, self.message, self.failures, self.exit_code = "running", "", 0, None
        self.error = ""                                 # the last listing error, while it repeats
        self.bootstrap = executable is None or _image_name(executable) != "starwarsg.exe"
        self.phase, self.found = "starting", False      # found: a game other than the launcher was held
        self.launcher_pid = getattr(launched, "pid", None) if launched is not None and self.bootstrap else None
        self.launcher_exited = None if launched is not None else clock()
        self.launcher_closed = False

    @property
    def done(self):
        return self.state != "running"

    @property
    def pids(self):
        return sorted(self.tracked)

    @property
    def launcher(self):
        """The launched process while it runs, else None."""
        return self.launched

    def _finish(self, state, message=""):
        self.state, self.message, self.phase = state, message, "ended"
        for handle in self.tracked.values():
            handle.release()
        self.tracked.clear()
        return state

    def cancel(self):
        if not self.done:
            self._finish("cancelled", "No longer followed")

    def launcher_was_closed(self):
        """Test again asked the launcher to close (or terminated it): its
        exit is not a hand-over to a game still to appear."""
        self.launcher_closed = True

    def unresolved(self):
        """A failed watch that may still own a running process: its launcher
        has not reported an exit (or its poll fails), or its game may still
        appear within the hand-over. The launch gate refuses while it is; a
        game seen before the failure is in the gate's own listing."""
        if self.state != "failed":
            return False
        if self.launched is not None:
            try:
                code = self.launched.poll()
            except Exception:
                return True
            if code is None:
                return True
            self.exit_code, self.launched, self.launcher_exited = code, None, self.clock()
        return self._awaiting_game() and self.clock() - self.launcher_exited < self.handover

    def _awaiting_game(self):
        """The bootstrap launcher exited by itself and no game was seen."""
        return (self.bootstrap and self.launched is None and not self.found and not self.launcher_closed
                and not self._game_held())

    def step(self):
        if self.done:
            return self.state
        try:
            return self._step()
        except Exception as exc:     # a failed poll or handle check ends the watch, reported
            return self._finish("failed", f"Following the game failed: {exc}")

    def _step(self):
        if self.launched is not None:
            code = self.launched.poll()
            if code is not None:
                self.exit_code, self.launched, self.launcher_exited = code, None, self.clock()
        for pid, handle in list(self.tracked.items()):
            if not handle.alive():
                handle.release()
                del self.tracked[pid]
        launched_game = not self.bootstrap and self.launched is not None
        if launched_game:
            self.found = True                    # the game itself runs
        if self._awaiting_game():
            self.phase = "handover"              # before the listing, which can fail
        if not self._game_held() and not self._discover():
            return self.state
        if self._game_held() or launched_game:
            self.phase = "playing"
            return self.state
        if self.launched is not None or self.tracked:    # only the launcher runs
            self.phase = "starting"
            return self.state
        if self._awaiting_game() and self.clock() - self.launcher_exited < self.handover:
            self.phase = "handover"
            return self.state
        code = "" if self.exit_code in (None, 0) else f" (the launcher returned {self.exit_code})"
        if self.found:
            return self._finish("exited", f"The game exited{code}")
        if self.launcher_closed:
            return self._finish("exited", f"The launcher was closed by Test again before its game appeared{code}")
        return self._finish("exited", f"The game exited{code}; no game process appeared after the launcher")

    def _discover(self):
        try:
            held = open_games(self.game_root, opener=self.opener or GameProcess.watch, names=self.names)
        except Exception as exc:
            self.failures, self.error = self.failures + 1, str(exc)
            if self.failures >= self.MAX_FAILURES:
                self._finish("failed", f"Could not read the running processes: {exc}")
            return False
        self.failures, self.error = 0, ""
        for process in held:
            if process.pid in self.tracked:
                process.release()
            else:
                self.tracked[process.pid] = process
                self.found = self.found or process.pid != self.launcher_pid
        return True

    def _game_held(self):
        """A game other than the launcher is held (the launcher is listed
        under the root too, and its exit starts the hand-over)."""
        return any(pid != self.launcher_pid for pid in self.tracked)


def close_game(pid, game_root, timeout=CLOSE_TIMEOUT, wait=time.sleep, *, opener=None, clock=time.monotonic):
    """Close one game process and wait for it (for a worker or a script; the
    GUI drives ``GameCloser`` from a timer instead). True when it is gone."""
    try:
        process = (GameProcess.open if opener is None else opener)(pid)
    except PermissionError:
        return False                    # Windows refused: it cannot be closed from here
    if process is None:
        return True                     # it exited already
    closer = GameCloser(process, game_root, timeout, clock=clock)
    while closer.step() not in DONE_STATES:
        wait(CLOSE_POLL)
    return closer.state in ("closed", "terminated")


# -- Phase 7 W7: the slot's lobby preview -------------------------------------

def slot_preview_path(mod_root, slot, game_root=None):
    """``<mod>/Data/Art/Textures/<SLOT>.DDS``: the game reads a map's lobby
    preview by the installed file's name. The install's mod folder checks
    apply, and so does ``preview_path``'s refusal of the game's own folders."""
    from .preview import preview_path
    if not SLOT.fullmatch(slot):
        raise ValueError("Slot must be _MP_LAND_<NAME> or _MP_SPACE_<NAME>, without an extension")
    if game_root is not None:
        check_destination(game_root, mod_root, slot)
    destination = Path(mod_root).expanduser() / "Data/Art/Textures" / f"{slot.upper()}.DDS"
    return preview_path(None, path=destination)


def file_hash(path):
    """The SHA-256 of a file's bytes, as hex."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _publish_new(temporary, target):
    """Give ``temporary`` the name ``target`` only if nothing has it:
    FileExistsError otherwise, never a replacement. A hard link is atomic
    and never replaces; where links are unsupported, Windows' rename also
    refuses an existing target."""
    try:
        os.link(temporary, target)
    except FileExistsError:
        raise
    except OSError:
        if sys.platform != "win32":
            raise
        os.rename(temporary, target)
        return
    os.unlink(temporary)


def preview_backup(path, last_hash):
    """Copy a preview TED-Edit did not write (its hash is not ``last_hash``)
    to ``<SLOT>.DDS.bak`` before it is overwritten, and return the copy;
    None when there is nothing to keep. A backup is never overwritten, even
    by a writer racing this one: the copy is published under a new name or
    not at all, and a name taken meanwhile moves it to the next ``.bakN``;
    a backup holding the same bytes is reused."""
    path = Path(path)
    if not path.is_file():
        return None
    payload = path.read_bytes()
    if last_hash is not None and hashlib.sha256(payload).hexdigest() == last_hash:
        return None
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
        number = 1
        while True:
            backup = path.with_name(path.name + (".bak" if number == 1 else f".bak{number}"))
            if backup.is_file() and backup.read_bytes() == payload:
                return backup
            if not backup.exists():
                try:
                    _publish_new(temporary, backup)
                    return backup
                except FileExistsError:
                    pass                     # taken meanwhile: judge it again, then move on
                if backup.is_file() and backup.read_bytes() == payload:
                    return backup
            number += 1
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_slot_preview(path, rgba):
    """Write a 512 square DXT5 preview atomically; ``(path, sha256)``."""
    import numpy as np
    from .dds_write import build_mips, write_dds
    image = np.asarray(rgba)
    if image.shape != (512, 512, 4) or image.dtype != np.uint8:
        raise ValueError("The lobby preview must be a 512x512 uint8 RGBA image")
    payload = write_dds(None, build_mips(image))
    path = Path(path)
    _replace_atomically(path, payload)
    return path, hashlib.sha256(payload).hexdigest()


# -- Phase 7 W7: the game's logs ----------------------------------------------

def log_dir(game_root):
    """The retail game's log folder (CrashLog.txt, PGCrashCollector.txt)."""
    return Path(game_root) / "log"


def log_snapshot(folder):
    """``{file name: (size, mtime_ns)}`` for the files directly in
    ``folder``. A folder that does not exist is empty (the game has written
    nothing yet); any other failure to read it, or a file in it, raises
    OSError, so a failure is never taken for an empty folder."""
    snapshot = {}
    try:
        entries = list(os.scandir(folder))
    except FileNotFoundError:
        return snapshot
    for entry in entries:
        try:
            if entry.is_file():
                stat = entry.stat()
                snapshot[entry.name] = (stat.st_size, stat.st_mtime_ns)
        except FileNotFoundError:
            continue                         # removed while listing
    return snapshot


def log_changes(before, folder):
    """The files in ``folder`` that are new or changed since ``before`` (a
    ``log_snapshot``), by name. Raises OSError as ``log_snapshot`` does."""
    after = log_snapshot(folder)
    return [Path(folder) / name for name in sorted(after, key=str.casefold) if before.get(name) != after[name]]


LOG_TEXT_LIMIT = 256 * 1024


def read_log(path, limit=LOG_TEXT_LIMIT):
    """A log's text for the Game Log panel: UTF-16 when the file starts with
    its mark (the tail then starts on a code unit), else UTF-8 with
    replacements; only the last ``limit`` bytes."""
    try:
        with open(path, "rb") as stream:
            mark = stream.read(2)
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            wide = mark in (b"\xff\xfe", b"\xfe\xff")
            start = max(0, size - limit)
            if wide:
                start = max(2, start + (start % 2))     # past the mark, on a code unit
            stream.seek(start)
            payload = stream.read()
    except OSError as exc:
        return f"Could not read {Path(path).name}: {exc}"
    if wide:
        text = payload.decode("utf-16-le" if mark == b"\xff\xfe" else "utf-16-be", errors="replace")
        skipped = start - 2
    else:
        text = payload.decode("utf-8", errors="replace").removeprefix("﻿")
        skipped = start
    text = text.replace("\r\n", "\n")
    if skipped:
        text = f"(the first {skipped} bytes are not shown)\n" + text
    return text
