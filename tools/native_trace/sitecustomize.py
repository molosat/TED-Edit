"""Evidence tracer for tools/select_natives.py: what a native process ran and read.

tools/run_natives.py --write-evidence puts this folder on PYTHONPATH and sets
TEDEDIT_NATIVE_TRACE_DIR, so every Python process of the run imports it at
start-up through the site module: the pytest processes, the DPI child
processes and the workers they start (game templates, thumbnails), which all
inherit the environment. Without TEDEDIT_NATIVE_TRACE_DIR it does nothing.

Each process appends lines to <dir>/<pid>.trace, one write per new fact,
straight to the file descriptor: a process killed half-way keeps every line
written before the code it reports went on running. Lines are
"<kind>\\t<value>"; paths are the logical paths the process used (absolute,
symbolic links not resolved). STAT is the file's identity at the moment of
first access, "size mtime_ns inode", or "-" when it did not exist then:

- H: the header, "pid ppid" and the label (TEDEDIT_NATIVE_TRACE_LABEL, the
  native file); A: the command line;
- X "path\\tSTAT": a source file one of whose code objects started
  (sys.monitoring PY_START, the module's own top level included; each code
  object reports once and is then disabled, so the run's timings stay
  comparable), or an extension module's file (the "import" audit event's
  file name: a .pyd the import system loads without an "open" event);
- R "path\\tSTAT": a file opened for reading, whether or not it opened (a
  failed read is a negative dependency); W "path": a file opened for
  writing, the source and target of a rename or replace, a removed and a
  truncated file. A read-write open (r+, a+, O_RDWR) writes both lines;
- M: a directory created (not one that already existed, as
  os.makedirs(..., exist_ok=True) tries);
- L "lister\\tdir\\t1 or -": a directory listing (os.listdir, os.scandir) and
  whether the directory existed; the lister is "import" (the import
  system's path finder), "pytest" (code in the pytest or pluggy package)
  or "code" (anything else), from the first frame outside the standard
  library, judged on the frame file's resolved (on-disk) spelling;
- I: a module name the import system looked for (found or not);
- D "path\\tSTAT": a library loaded with ctypes by path; S: a process
  started from Python;
- E: an error inside the tracer (the evidence then trusts nothing this
  process reported); Z: a normal interpreter exit.
"""

import os
import sys


def _install():
    folder = os.environ.get("TEDEDIT_NATIVE_TRACE_DIR")
    if not folder:
        return
    import _thread

    lock = _thread.allocate_lock()
    seen, first = set(), set()
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0)
    os.makedirs(folder, exist_ok=True)
    handle = os.open(os.path.join(folder, f"{os.getpid()}.trace"), flags, 0o644)
    resolved = {}

    def real(name):
        """A frame's file as it is spelled on disk (the final path; a missing
        tail kept as given)."""
        found = resolved.get(name)
        if found is None:
            try:
                found = os.path.realpath(name)
            except (OSError, ValueError):
                found = os.path.abspath(name)
            resolved[name] = found
        return found

    # Exempting a frame narrows (the reader is dropped), so it takes exact
    # evidence on resolved spellings; failing to exempt only widens.
    stdlib = real(os.path.dirname(os.__file__)) + os.sep
    site_packages = os.sep + "site-packages" + os.sep

    def pytest_folders():
        """Where pytest and pluggy really are, once they are imported."""
        folders = []
        for module in ("_pytest", "pluggy"):
            filename = getattr(sys.modules.get(module), "__file__", None)
            if filename:
                folders.append(real(os.path.dirname(filename)) + os.sep)
        return folders

    def emit(kind, value):
        line = f"{kind}\t{value}".replace("\n", "\\n").replace("\r", "\\r") + "\n"
        with lock:
            if line in seen:
                return
            seen.add(line)
            os.write(handle, line.encode("utf-8", "surrogatepass"))

    def identity(path):
        try:
            stat = os.stat(path)
        except (OSError, ValueError):
            return "-"
        return f"{stat.st_size} {stat.st_mtime_ns} {stat.st_ino}"

    def access(kind, path):
        """The first access of ``kind`` to ``path`` in this process, with the
        file's identity at that moment (taken before the access proceeds)."""
        marker = (kind, path)
        if marker in first:
            return
        first.add(marker)
        emit(kind, f"{path}\t{identity(path)}")

    def failed(where, error):
        try:
            emit("E", f"{where}: {type(error).__name__}: {error}")
        except BaseException:
            pass

    def path_of(value):
        if isinstance(value, int) or value is None:
            return None
        value = os.fsdecode(value)
        return os.path.abspath(value) if value else None

    def lister():
        frame = sys._getframe(2)
        while frame is not None:
            name = frame.f_code.co_filename
            if name.startswith("<frozen importlib"):
                return "import"
            if name.startswith("<frozen "):
                frame = frame.f_back
                continue
            normal = real(name)
            # standard library: exactly under it, and no site-packages folder in any case
            if normal.startswith(stdlib) and site_packages not in normal.casefold():
                frame = frame.f_back
                continue
            return "pytest" if any(normal.startswith(folder) for folder in pytest_folders()) else "code"
        return "code"

    write_flags = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC

    def hook(event, args):
        if event not in INTERESTING:
            return
        try:
            if event == "open":
                path = path_of(args[0])
                if path is not None:
                    mode, flags_ = args[1], args[2]
                    if isinstance(mode, str):
                        reads, writes = ("r" in mode or "+" in mode), any(c in mode for c in "wax+")
                    else:
                        flags_ = flags_ or 0
                        reads = not flags_ & os.O_WRONLY           # O_RDONLY (0) or O_RDWR
                        writes = bool(flags_ & write_flags)
                    if reads:
                        access("R", path)                          # before the write can change it
                    if writes:
                        emit("W", path)
            elif event == "os.rename":
                for value in args[:2]:
                    path = path_of(value)
                    if path is not None:
                        emit("W", path)
            elif event in ("os.remove", "os.truncate", "os.rmdir"):
                path = path_of(args[0])
                if path is not None:
                    emit("W", path)
            elif event == "os.mkdir":
                path = path_of(args[0])
                if path is not None and not os.path.exists(path):      # makedirs(exist_ok) of an input
                    emit("M", path)
            elif event in ("os.listdir", "os.scandir"):
                target = args[0] if args else None
                if not isinstance(target, int):
                    path = path_of(target) or os.getcwd()
                    emit("L", f"{lister()}\t{path}\t{'1' if os.path.isdir(path) else '-'}")
            elif event == "import":
                emit("I", args[0])
                if len(args) > 1 and isinstance(args[1], (str, bytes, os.PathLike)):
                    filename = path_of(args[1])                    # an extension module's .pyd
                    if filename is not None:
                        access("X", filename)
            elif event == "ctypes.dlopen":
                name = os.fsdecode(args[0]) if args[0] is not None else ""
                if os.sep in name or (os.altsep and os.altsep in name):   # by path; a bare name is the system's
                    access("D", os.path.abspath(name))
            else:
                emit("S", f"{event} {args[:2]!r}"[:400])
        except BaseException as error:          # never break the audited operation
            failed(event, error)

    def started(code, offset):
        name = code.co_filename
        if name and not name.startswith("<"):
            try:
                access("X", os.path.abspath(name))
            except BaseException as error:
                failed("PY_START", error)
        return sys.monitoring.DISABLE

    emit("H", f"{os.getpid()} {os.getppid()}\t{os.environ.get('TEDEDIT_NATIVE_TRACE_LABEL', '')}")
    emit("A", repr(getattr(sys, "orig_argv", sys.argv)))
    monitoring = getattr(sys, "monitoring", None)
    if monitoring is None:
        emit("E", "sys.monitoring is not available")
    else:
        for tool in (4, 5):
            try:
                monitoring.use_tool_id(tool, "tededit_native_trace")
            except ValueError:
                continue
            monitoring.register_callback(tool, monitoring.events.PY_START, started)
            monitoring.set_events(tool, monitoring.events.PY_START)
            break
        else:
            emit("E", "no free sys.monitoring tool id")
    sys.addaudithook(hook)

    class Looked:
        """First on sys.meta_path: records every module name the import system
        looks for, including importlib.import_module and __import__ calls the
        "import" audit event does not report; finds nothing itself."""

        @staticmethod
        def find_spec(fullname, path=None, target=None):
            try:
                emit("I", fullname)
            except BaseException as error:
                failed("find_spec", error)
            return None

    sys.meta_path.insert(0, Looked)

    import atexit
    atexit.register(emit, "Z", "exit")


INTERESTING = frozenset((
    "open", "os.rename", "os.remove", "os.truncate", "os.rmdir", "os.mkdir", "os.listdir", "os.scandir", "import",
    "ctypes.dlopen", "subprocess.Popen", "_winapi.CreateProcess", "os.system", "os.startfile", "os.spawn",
    "os.exec", "os.posix_spawn", "os.fork"))

try:
    _install()
except BaseException as _error:                 # an unusable tracer must not stop the process
    try:
        _folder = os.environ.get("TEDEDIT_NATIVE_TRACE_DIR")
        if _folder:
            with open(os.path.join(_folder, f"{os.getpid()}.trace"), "a", encoding="utf-8") as _file:
                _file.write(f"E\tinstall: {type(_error).__name__}: {_error}\n")
    except BaseException:
        pass
