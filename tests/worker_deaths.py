"""Evidence for xdist worker deaths, registered by tests/conftest.py after the
hang guard (tests/hang_guard.py), whose session and folder it shares.

A worker that dies mid-test (a native library's exit(1), a crash, a failed
allocation) used to leave only "node down: Not properly terminated" and a
failure with no traceback, blamed on the test it was running: the output
that test had written went with pytest's capture file (a delete-on-close
temporary file), and nothing recorded how the process ended. OpenBLAS, for
one, prints "Memory allocation still failed" to stderr and calls exit(1).

Each worker keeps three files in the hang folder,
<session>-<worker>-<pid>.worker (the running test), .out and .err (pytest's
global capture files, moved onto named files, so they hold what the running
test has written so far). The controller opens a handle to each worker when
it is ready. When one dies it reads the exit code, the free memory and those
files into <session>-deaths.txt, names each death in the summary and on its
own line at once, and deletes the worker's files; a worker that ends
normally has its files deleted too. A run that is itself killed leaves its
files behind (small, in TEMP): the folder is shared by concurrent runs, and
nothing here can prove another run's files abandoned. Exit codes are read
on Windows only.

Everything here is best effort: an error (an unwritable folder, a pytest
whose capture internals moved) loses that evidence, with a warning line on
the controller, and the run goes on exactly as without the plugin. Output a test
holds in its own capsys or capfd fixture is not kept."""

import ctypes
import functools
import os
import sys
import time

import pytest

import hang_guard

WAIT = 10.0          # seconds the controller waits for a dead worker's process to end
KEPT = 64 * 1024     # bytes of each output file kept in the deaths file (its end)
MEANINGS = {
    1: "exit(1); OpenBLAS exits so after an allocation failure",
    3: "abort()",
    15: "the hang guard's kill (see its hang file)",
    0xC0000005: "access violation",
    0xC0000017: "out of memory",
    0xC00000FD: "stack overflow",
    0xC0000374: "heap corruption",
    0xC0000409: "fail-fast (abort or a stack buffer overrun)",
}
SUFFIXES = (".worker", ".out", ".err")
_record = None       # a worker's .worker file
_warned = False      # a contained error has been reported
_config = None       # controller: its config, for the terminal reporter
_workers = {}        # controller: gateway id -> _Worker
_deaths = []         # controller: (gateway id, pid, exit code text, test)


def _contained(hook):
    """Runs a hook so that no error of ours reaches pytest; the first one is
    reported in a warning line (on the controller, which has the terminal)."""
    @functools.wraps(hook)
    def run(*args, **kwargs):
        global _warned
        try:
            return hook(*args, **kwargs)
        except Exception as error:
            reporter = _reporter()
            if reporter is not None and not _warned:
                _warned = True
                try:
                    reporter.write_line(f"worker death evidence not kept: {type(error).__name__}: {error}",
                                         yellow=True)
                except Exception:
                    pass
            return None
    return run


def _reporter():
    return _config.pluginmanager.get_plugin("terminalreporter") if _config is not None else None


def _session():
    return os.environ[hang_guard.SESSION_ENV]


def deaths_file():
    return hang_guard.hang_dir() / f"{_session()}-deaths.txt"


@_contained
def pytest_configure(config):
    if hasattr(config, "workerinput"):
        _start_worker(config)
    else:
        global _config
        _config = config


# The worker side.
def _start_worker(config):
    global _record
    folder = hang_guard.hang_dir()
    folder.mkdir(parents=True, exist_ok=True)
    base = folder / f"{_session()}-{config.workerinput['workerid']}-{os.getpid()}"
    _record = open(base.with_suffix(".worker"), "w", encoding="utf-8")
    capman = config.pluginmanager.getplugin("capturemanager")
    reason = _keep_capture(getattr(capman, "_global_capturing", None), base)
    _write("starting" + (f" (output not kept: {reason})" if reason else ""))


def _keep_capture(capturing, base):
    """Moves pytest's global fd capture onto named files: its temporary files
    are deleted with the process, and with them the running test's output.

    The capture keeps its file objects (sys.stdout among them, while it is
    capturing) and its state: each one's descriptor is pointed at the named
    file with dup2, and so is the captured fd while capture is on. All or
    nothing: an error puts back every descriptor already moved. Returns why
    the output is not kept ("" when it is)."""
    from _pytest import capture
    captures = [(getattr(capturing, name, None), suffix) for name, suffix in (("out", ".out"), ("err", ".err"))]
    if not all(isinstance(cap, capture.FDCapture) and hasattr(cap, "tmpfile") for cap, _ in captures):
        return "pytest is not capturing at the fd level (-s or --capture=sys)"
    opened, offsets, saved = [], [], []    # (path, fd) named files; (fd, offset) old files; (fd, copy, inheritable)
    moved = False
    try:
        for cap, suffix in captures:
            path = base.with_suffix(suffix)
            opened.append((path, os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0))))
            old = cap.tmpfile.fileno()
            offsets.append((old, os.lseek(old, 0, os.SEEK_CUR)))
            os.lseek(old, 0, os.SEEK_SET)
            while chunk := os.read(old, 1 << 16):
                os.write(opened[-1][1], chunk)
        for (cap, _), (_, new) in zip(captures, opened):
            targets = [(cap.tmpfile.fileno(), False)]
            if cap._state == "started":                  # the captured fd is a copy of the old file
                targets.append((cap.targetfd, True))
            for fd, inheritable in targets:
                saved.append((fd, os.dup(fd), inheritable))
                os.dup2(new, fd, inheritable=inheritable)
        moved = True
    finally:
        # Each step is tried even when one before it fails. Put back every
        # old description, then every offset (the captured fd shares it).
        steps = []
        if not moved:
            steps += [functools.partial(os.dup2, copy, fd, inheritable=inheritable)
                      for fd, copy, inheritable in reversed(saved)]
            steps += [functools.partial(os.lseek, fd, offset, os.SEEK_SET) for fd, offset in offsets]
        # The last handle on a replaced temporary file deletes it.
        steps += [functools.partial(os.close, copy) for _, copy, _ in saved]
        steps += [functools.partial(os.close, new) for _, new in opened]
        if not moved:
            steps += [functools.partial(path.unlink, missing_ok=True) for path, _ in opened]
        _each(steps)
    return ""


def _each(steps):
    """Runs every step, whatever the ones before it raised; returns the
    first error (None when there was none)."""
    first = None
    for step in steps:
        try:
            step()
        except Exception as error:
            first = first or error
    return first


def _write(line):
    global _record
    try:
        _record.seek(0)
        _record.truncate()
        _record.write(line + "\n")
        _record.flush()
    except Exception:
        _record = None


def pytest_runtest_logstart(nodeid, location):
    if _record is not None:
        _write(f"running {nodeid}")


def pytest_runtest_logfinish(nodeid, location):
    if _record is not None:
        _write(f"between tests, after {nodeid}")


# The controller side.
class _Worker:
    def __init__(self, base, pid):
        self.base, self.pid = base, pid
        self.entry = None    # a dead worker's deaths-file entry, until it is written
        self.handle = None
        if sys.platform == "win32":
            # PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE: enough to wait and read the exit code.
            self.handle = ctypes.windll.kernel32.OpenProcess(0x1000 | 0x00100000, False, pid) or None

    def exit_code(self):
        """The exit code once the process has ended (None while it runs or
        unknown); it never raises, so a failed wait still lets the death be
        written and the files go."""
        if self.handle is None:
            return None
        try:
            kernel32 = ctypes.windll.kernel32
            kernel32.WaitForSingleObject(self.handle, int(WAIT * 1000))
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(self.handle, ctypes.byref(code)) or code.value == 259:  # STILL_ACTIVE
                return None
            return code.value
        except Exception:
            return None

    def close(self):
        handle, self.handle = self.handle, None
        if handle is not None:
            try:
                ctypes.windll.kernel32.CloseHandle(handle)
            except Exception:
                pass

    def files(self):
        return [self.base.with_suffix(suffix) for suffix in SUFFIXES]

    def remove(self):
        """Deletes the worker's files; raises if one is still there."""
        # The hang guard's own file for this process names the test in a
        # header that says it was killed; only a real hang adds its stacks.
        hang = hang_guard.hang_dir() / f"{_session()}-{self.pid}.log"
        for path in [*self.files(), *([] if _contains(hang, b"Timeout (") else [hang])]:
            for attempt in range(20):    # the process may still hold them for a moment after it ends
                try:
                    path.unlink(missing_ok=True)
                    break
                except PermissionError:
                    if attempt == 19:
                        raise
                    time.sleep(0.05)


def _settle(gateway, worker):
    """Writes a dead worker's entry, then deletes its files once its process
    has ended. It stays tracked until both are done, so unconfigure tries
    again after an error."""
    if worker.entry is not None:
        _append(worker.entry)
        worker.entry = None
    worker.exit_code()
    worker.close()
    worker.remove()
    _workers.pop(gateway, None)


def _append(entry):
    path = deaths_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as sink:
        sink.write(entry)


@pytest.hookimpl(optionalhook=True)
@_contained
def pytest_testnodeready(node):
    gateway = node.gateway.id
    for path in hang_guard.hang_dir().glob(f"{_session()}-{gateway}-*.worker"):
        pid = int(path.stem.rsplit("-", 1)[1])
        _workers[gateway] = _Worker(path.with_suffix(""), pid)


def _describe(code):
    if code is None:
        return "exit code unknown" if sys.platform == "win32" else "exit code not read on this platform"
    text = f"exit code {code}" if code < 0x10000 else f"exit code 0x{code:08X}"
    meaning = MEANINGS.get(code)
    return f"{text} ({meaning})" if meaning else text


def _memory():
    if sys.platform != "win32":
        return "free memory: not read on this platform"

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total_phys", ctypes.c_ulonglong),
                    ("avail_phys", ctypes.c_ulonglong), ("total_commit", ctypes.c_ulonglong),
                    ("avail_commit", ctypes.c_ulonglong), ("total_virtual", ctypes.c_ulonglong),
                    ("avail_virtual", ctypes.c_ulonglong), ("avail_extended", ctypes.c_ulonglong)]
    status = Status()
    status.length = ctypes.sizeof(Status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return "free memory: unknown"
    gb = 1 << 30
    return (f"free memory: {status.avail_phys / gb:.1f} of {status.total_phys / gb:.1f} GB physical, "
            f"{status.avail_commit / gb:.1f} of {status.total_commit / gb:.1f} GB commit")


def _read(path):
    """The file's last KEPT bytes, or None when it cannot be read."""
    try:
        with open(path, "rb") as file:
            size = file.seek(0, os.SEEK_END)
            file.seek(max(0, size - KEPT))
            data = (b"[...]" if size > KEPT else b"") + file.read(KEPT)
    except OSError:
        return None
    return data.decode("utf-8", errors="replace")


def _contains(path, text):
    """Whether the file holds text, read a block at a time; True when it
    cannot be read, so it is kept."""
    try:
        with open(path, "rb") as file:
            tail = b""
            while block := file.read(1 << 20):
                if text in tail + block:
                    return True
                tail = block[-len(text):]
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return False


@pytest.hookimpl(optionalhook=True)
@_contained
def pytest_testnodedown(node, error):
    gateway = node.gateway.id
    worker = _workers.get(gateway)
    if not error:
        return               # its files go at unconfigure, once its process has ended
    code = worker.exit_code() if worker is not None else None
    memory = _memory()
    if worker is None:
        pid, state, sections = "?", "no worker record (it died before its configure)", ""
    else:
        pid = worker.pid
        record, out, err = (_read(path) for path in worker.files())
        state = (record or "no worker record").strip()
        sections = "".join(f"--- {name} ---\n{text if text else '(empty)'}\n"
                           for name, text in (("stdout", out), ("stderr", err)) if text is not None)
    test = state.split(" ", 1)[1] if state.startswith("running ") else None
    _deaths.append((gateway, pid, _describe(code), test or state))
    reporter = _reporter()
    if reporter is not None:
        reporter.write_line(f"[{gateway}] worker death: pid {pid}, {_describe(code)}, {state}; {memory}; "
                            f"in {deaths_file()}", red=True)
    entry = f"=== {gateway} pid {pid}: {error}; {_describe(code)}\n{state}\n{memory}\n{sections}\n"
    if worker is None:
        _append(entry)
    else:
        worker.entry = entry
        _settle(gateway, worker)


def pytest_unconfigure(config):
    global _record
    record, _record = _record, None
    steps = [record.close] if record is not None else []
    # Every worker still tracked: one that ended normally, one whose death
    # could not be written or whose files could not go yet, and one that
    # never reached node down (xdist's internal-error path skips it).
    steps += [functools.partial(_settle, gateway, worker) for gateway, worker in list(_workers.items())]
    steps += [worker.close for worker in list(_workers.values())]
    _each(steps)
    _workers.clear()


@_contained
def pytest_terminal_summary(terminalreporter, config):
    if not _deaths:
        return
    terminalreporter.write_line(f"worker deaths: {len(_deaths)}; output and memory in {deaths_file()}", red=True)
    for gateway, pid, code, test in _deaths:
        terminalreporter.write_line(f"  {test}  ({gateway}, pid {pid}, {code})", red=True)
