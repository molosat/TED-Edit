"""The one script runner (Phase 8 X12, M12 Decisions 1, 3, 4 and 5).

``run`` compiles the owner's code, builds a fresh namespace for it, and
executes it inside ``MapDocument.script_run()``: a run is one undo entry
"Script" or nothing. A ``Watchdog`` stops it at the time limit (or on a
cancel) by raising an asynchronous exception in the running thread, and the
``PlaneGuard`` refuses writes that went around the verified paths
(``write_plane`` and the document's own methods) through the document's own
provenance check; a failed run puts back only the document's owned record.

Qt-free (P7-D9): the console, the Macros menu and every batch map call
``run``; nothing else in TED-Edit calls ``exec``."""

import builtins
import ctypes
import importlib
import math
import operator
import re
import sys
import threading
import time
import traceback
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np

from .document import (ATTRIBUTE_REPLACED, ENTRY_KEPT, NO_ENTRY_KEPT, OWNED_ATTRIBUTES,  # noqa: F401
                       OWNED_PLANES, PLANE_CHANGED, SCRIPT_LABEL, ScriptDirectWrite)

# The Qt-free modules a script sees by name (tededit.<name>).
SCRIPT_MODULES = ("arrange", "masking", "object_ops", "openness", "paint_rules", "raster", "scatter", "seeded",
                  "shaping", "slope_rule", "splines", "symmetry", "terrain")
DEFAULT_LIMIT_S = 30
MIN_LIMIT_S = 1
MAX_LIMIT_S = 3600
# A swallowed stop (a bare except:) is raised again this often.
RETRY_S = 0.5
OUTPUT_CAP = 1_000_000
TRUNCATED = "\n[output truncated]"
SCRIPT_NAME = "__tededit_script__"
PLANES = OWNED_PLANES
# What the guard holds by identity: replaced only through the document's methods.
ATTRIBUTES = OWNED_ATTRIBUTES

NO_INPUT = "input() is not available in scripts"
BATCH_SELECT = "select() is ignored in batch runs"
# PLANE_CHANGED, ATTRIBUTE_REPLACED and ScriptDirectWrite belong to the
# document's provenance check (Ruling R18) and are re-exported here.


class ScriptError(Exception):
    """A refusal from the script API (write_plane, input, select)."""


class ScriptTimeout(BaseException):
    """The time limit; not an Exception, so ``except Exception:`` cannot keep it."""


class ScriptCancelled(BaseException):
    """A cancel (the batch's Cancel); not an Exception either."""


@dataclass(frozen=True)
class ScriptView:
    """The view as the run started: ``centre`` and ``cursor`` as (x, y) world
    positions or None, ``tool`` the session's tool. No widget is handed out."""
    centre: tuple | None
    cursor: tuple | None
    tool: str | None


@dataclass(frozen=True)
class RunResult:
    ok: bool
    changed: bool           # the run changed the document (MapDocument._run_verdict, Rulings R31, R32)
    output: str
    error: str              # the traceback, "" on success
    summary: str
    selected: tuple | None  # select()'s ids, kept only on success
    elapsed_s: float
    stop: str = ""          # "", "timeout" or "cancelled" (Ruling R2)


class RunOutput:
    """A run's print buffer: at most OUTPUT_CAP characters, then a note."""

    def __init__(self, cap=OUTPUT_CAP):
        self.cap = cap
        self._parts = []
        self._size = 0
        self.truncated = False

    def write(self, text):
        text = str(text)
        room = self.cap - self._size
        if len(text) > room:
            self.truncated = self.truncated or bool(text)
            text = text[:max(room, 0)]
        if text:
            self._parts.append(text)
            self._size += len(text)
        return len(text)

    def flush(self):
        pass

    def getvalue(self):
        return "".join(self._parts) + (TRUNCATED if self.truncated else "")


# --- time limit and cancel -------------------------------------------------------

_set_async_exc = ctypes.pythonapi.PyThreadState_SetAsyncExc


class Watchdog:
    """Raises ``ScriptTimeout`` in the thread ``thread_id`` at ``limit_s``
    (None: no limit), or the type given to ``interrupt()`` when another
    thread asks, and again every ``retry_s`` until the running thread calls
    ``stop()``. It raises only under its lock while running, and ``stop()``
    clears a pending one under the same lock, so nothing lands after it."""

    def __init__(self, thread_id, limit_s, *, retry_s=RETRY_S):
        self.thread_id = thread_id
        self.limit_s = limit_s
        self.retry_s = retry_s
        self.fired = False
        self.kind = None            # the exception type raised (the first one)
        self._ident = ctypes.c_ulong(thread_id)
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._started = self._stopped = self._running = False
        self._requested = None
        self._deadline = None

    def start(self):
        """Arm the watchdog (idempotent; a stopped one stays stopped)."""
        with self._lock:
            if self._started or self._stopped:
                return
            self._started = self._running = True
            self._deadline = None if self.limit_s is None else time.monotonic() + self.limit_s
        threading.Thread(target=self._watch, name="tededit-script-watchdog", daemon=True).start()

    def interrupt(self, exc_type=ScriptCancelled):
        """From another thread: raise ``exc_type`` in the running thread now
        (or as soon as the watchdog starts)."""
        with self._lock:
            if self._requested is None:
                self._requested = exc_type
        self._wake.set()

    def stop(self) -> bool:
        """From the running thread: disarm, clear an exception raised but not
        yet delivered, and return whether the watchdog fired."""
        ident = self._ident
        with self._lock:
            self._running = False
            self._stopped = True
            if self.fired:
                _set_async_exc(ident, None)
            fired = self.fired
        self._wake.set()
        return fired

    def _fire(self, kind):
        """Raise in the running thread; the caller holds the lock."""
        if self.kind is None:
            self.kind = kind
        self.fired = True
        _set_async_exc(self._ident, ctypes.py_object(self.kind))

    def _watch(self):
        while True:
            with self._lock:
                if not self._running:
                    return
                now = time.monotonic()
                kind = self._requested
                if kind is None and self._deadline is not None and now >= self._deadline:
                    kind = ScriptTimeout
                if kind is not None or self.fired:
                    self._fire(kind or self.kind)
                    timeout = self.retry_s
                else:
                    timeout = None if self._deadline is None else self._deadline - now
                self._wake.clear()
            self._wake.wait(timeout)


# --- the plane guard -------------------------------------------------------------

class PlaneGuard:
    """The end-of-run check: the document's own provenance check (Ruling
    R18), the same function every document-owned operation runs on entry.
    A failed run's restore is the document's too (``script_run``)."""

    @classmethod
    def take(cls, doc):
        return cls()

    def violation(self, doc) -> str:
        """"" when the document is what its own operations produced, else the text."""
        return doc._check_provenance()


# --- the script API ----------------------------------------------------------------

def _window(part, size, axis):
    if part is None:
        return slice(0, size)
    if not isinstance(part, slice):
        raise ScriptError(f"write_plane: {axis} must be a slice")
    start, stop, step = part.indices(size)
    if step != 1 or stop <= start:
        raise ScriptError(f"write_plane: {axis} must be a non-empty slice with step 1")
    return slice(start, stop)


def _write_plane(doc, name, values, rows=None, cols=None) -> int:
    """Write ``values`` into the plane ``name`` over ``rows`` x ``cols``
    (the whole grid by default) as part of the run's one undo entry, and
    return the changed count. Heights go through ``apply_shape`` (objects
    reseated, as the Ramp and Plateau tools do); protect regions hold."""
    if doc is None:
        raise ScriptError("write_plane: no map is open")
    if name not in PLANES:
        raise ScriptError(f"write_plane: unknown plane {name!r}; use heights, layers or passability")
    if doc.kind != "land" or not doc.editable:
        raise ScriptError("write_plane: open an editable land map")
    plane = getattr(doc, name)
    if plane is None:
        raise ScriptError(f"write_plane: this map has no {name} plane")
    rows = _window(rows, plane.shape[0], "rows")
    cols = _window(cols, plane.shape[1], "cols")
    values = np.asarray(values)
    window = (rows.stop - rows.start, cols.stop - cols.start)
    if values.shape != window:
        raise ScriptError(f"write_plane: values have shape {tuple(values.shape)}; the window is {window}")
    info = np.iinfo(plane.dtype)
    kind = values.dtype.kind
    if (kind not in "biuf" or (kind == "f" and not (np.all(np.isfinite(values)) and np.all(values == np.trunc(values))))
            or values.min() < info.min or values.max() > info.max):
        raise ScriptError(f"write_plane: {name} values must be whole numbers from {info.min} to {info.max}")
    values = values.astype(plane.dtype)
    if name == "heights":
        # Every object's offset, as the UI's own shaping paths pass them
        # (Ruling R6): a window with an object a read-only map cannot move
        # refuses as the Ramp tool does.
        return doc.apply_shape(rows, cols, values, label=SCRIPT_LABEL, offsets=doc.ground_offsets())
    return doc._apply_plane(name, rows, cols, values, label=SCRIPT_LABEL)


_modules = None


def _script_modules():
    """SCRIPT_MODULES by name, imported at the first run (a batch worker and
    the GUI thread may both get here first: the dict is published whole)."""
    global _modules
    if _modules is None:
        _modules = {name: importlib.import_module(f"{__package__}.{name}") for name in SCRIPT_MODULES}
    return dict(_modules)


def _namespace(doc, selection, view, provider, output, chosen, batch):
    def print_(*args, sep=" ", end="\n", file=None, flush=False):
        builtins.print(*args, sep=sep, end=end, file=output if file is None else file, flush=flush)

    def input_(*_args):
        raise ScriptError(NO_INPUT)

    def exit_(code=None):
        # site's exit() closes sys.stdin first; the editor's must stay open.
        raise SystemExit() if code is None else SystemExit(code)

    def write_plane(name, values, rows=None, cols=None):
        return _write_plane(doc, name, values, rows, cols)

    def select(ids):
        if batch:
            print_(BATCH_SELECT)
            return
        try:
            chosen[:] = [tuple(int(operator.index(i)) for i in ids)]
        except TypeError:
            raise ScriptError("select: ids must be whole numbers") from None

    namespace = {"__name__": SCRIPT_NAME, "__builtins__": builtins, "doc": doc, "selection": tuple(selection),
                 "view": view, "provider": provider, "write_plane": write_plane, "select": select,
                 "print": print_, "input": input_, "exit": exit_, "quit": exit_, "np": np, "math": math}
    namespace.update(_script_modules())
    return namespace


# --- tracebacks ----------------------------------------------------------------------

_PACKAGE_NAME = re.compile(r"^tededit(?:\.\w+)+\.(\w+)", re.MULTILINE)


def _trim(te, filename, lines, seen):
    """Drop every frame before the script's first (the runner's) and this
    module's own frames (the API's), and give the script's frames their
    source lines, through the chained exceptions too."""
    if te is None or id(te) in seen:
        return
    seen.add(id(te))
    stack = list(te.stack)
    start = next((i for i, frame in enumerate(stack) if frame.filename == filename), len(stack))
    frames = []
    for frame in stack[start:]:
        if frame.filename == __file__:
            continue            # the API's own frames (write_plane, exit, print)
        if frame.filename == filename and frame.lineno and 0 < frame.lineno <= len(lines):
            # A statement spanning lines keeps only its first line and no
            # columns: Python 3.13 indexes the given line by end_lineno and
            # raised IndexError; 3.12 printed the first line without carets.
            is_one_line: bool = frame.end_lineno == frame.lineno
            frame = traceback.FrameSummary(frame.filename, frame.lineno, frame.name, lookup_line=False,
                                           line=lines[frame.lineno - 1], end_lineno=frame.lineno,
                                           colno=frame.colno if is_one_line else None,
                                           end_colno=frame.end_colno if is_one_line else None)
        frames.append(frame)
    te.stack = traceback.StackSummary.from_list(frames)
    _trim(te.__cause__, filename, lines, seen)
    _trim(te.__context__, filename, lines, seen)


def _format(exc, filename, code):
    """(the traceback, the exception's last line), TED-Edit's own exception
    names without their module path."""
    te = traceback.TracebackException.from_exception(exc, lookup_lines=False)
    _trim(te, filename, code.splitlines(), set())
    text = _PACKAGE_NAME.sub(r"\1", "".join(te.format()))
    last = _PACKAGE_NAME.sub(r"\1", "".join(te.format_exception_only()).rstrip().splitlines()[-1])
    return text, last


def _replace_last_line(text, line):
    lines = text.rstrip("\n").split("\n")
    lines[-1] = line
    return "\n".join(lines) + "\n"


# --- the runner -----------------------------------------------------------------------

def run(code, *, filename, doc, selection=(), view=None, provider=None, limit_s=DEFAULT_LIMIT_S, watchdog=None,
        batch=False) -> RunResult:
    """Run ``code`` as one undo entry "Script" or nothing (Decision 3).

    ``watchdog``: a Watchdog made by the caller (the batch, to cancel it);
    its own limit is used and run() starts it (Ruling R1). Without one, run()
    makes ``Watchdog(threading.get_ident(), limit_s)``. Every exception from
    the script, ``SystemExit`` and ``KeyboardInterrupt`` included, ends in
    the result; nothing is raised to the caller."""
    started = time.monotonic()
    output = RunOutput()
    chosen = []
    try:
        compiled = compile(code, filename, "exec", dont_inherit=True)
    except Exception as exc:    # noqa: BLE001 - SyntaxError, ValueError, MemoryError (a parser overflow)
        error, last = _format(exc, filename, code)
        return RunResult(False, False, "", error, f"Script failed: {last}; nothing changed", None,
                         time.monotonic() - started)
    if watchdog is None:
        watchdog = Watchdog(threading.get_ident(), limit_s)
    namespace = _namespace(doc, selection, view, provider, output, chosen, batch)
    guard = None if doc is None else PlaneGuard.take(doc)
    failure = None
    # The interpreter hooks before the run (Ruling R25 (c)): a profile or
    # trace function the script sets ends with exec, so none sees the run's
    # abandon or commit.
    profile, trace = sys.getprofile(), sys.gettrace()
    thread_profile, thread_trace = threading.getprofile(), threading.gettrace()
    try:
        with nullcontext() if doc is None else doc.script_run():
            try:
                watchdog.start()
                exec(compiled, namespace)
            finally:
                # Stopped before script_run can abandon. The loop is inline: a
                # stop delivered at a helper's entry (CPython delivers a pending
                # async exception at a function's RESUME) would escape before
                # any try, leaving the watchdog armed through the abandon. Here
                # the first point it can land is the first call inside the try.
                # The hooks go back first, profile then trace (both C calls, so
                # a script's trace function sees neither, and its profile
                # function sees only its own removal, when no token is issued),
                # then the threading module's (Python calls, run untraced).
                while True:
                    try:
                        sys.setprofile(profile)
                        sys.settrace(trace)
                        threading.setprofile(thread_profile)
                        threading.settrace(thread_trace)
                        fired = watchdog.stop()
                        break
                    except BaseException:   # noqa: BLE001 - the watchdog's own exception
                        pass
            if fired:
                # The limit or a cancel came, even if the script kept the exception.
                raise watchdog.kind()
            if guard is not None:
                text = guard.violation(doc)
                if text:
                    raise ScriptDirectWrite(text)
    except BaseException as exc:    # noqa: BLE001 - exit(), Ctrl+C and the watchdog's too
        failure = exc
    # Again (a no-op after the stop above), inline for the same reason: a stop
    # landing here must not escape run() and skip guard.restore.
    while True:
        try:
            watchdog.stop()
            break
        except BaseException:   # noqa: BLE001 - the watchdog's own exception
            pass
    # The document's one verdict, recorded by script_run (Rulings R31, R32):
    # the summary says what the commit decided, never what the history shows.
    verdict = "" if doc is None else doc._run_verdict
    changed = bool(verdict)
    kept = {ENTRY_KEPT: "one undo entry", NO_ENTRY_KEPT: "the map changed; no undo entry is kept"}
    elapsed = time.monotonic() - started
    namespace.clear()
    if failure is None:
        summary = f"Script done: {kept[verdict]}" if changed else "Script done: no change"
        return RunResult(True, changed, output.getvalue(), "", summary, chosen[0] if chosen else None, elapsed)
    error, last = _format(failure, filename, code)
    stop = ""
    if watchdog.fired:
        stop = "cancelled" if watchdog.kind is ScriptCancelled else "timeout"
    if stop == "timeout":
        # interrupt(ScriptTimeout) on a watchdog without a limit has no time to name.
        after = "" if watchdog.limit_s is None else f" after {watchdog.limit_s:g} s"
        error = _replace_last_line(error, f"Stopped{after} (the time limit)")
        summary = f"Script stopped{after}; nothing changed"
    elif stop == "cancelled":
        error = _replace_last_line(error, "Cancelled")
        summary = "Script cancelled; nothing changed"
    else:
        if verdict == ENTRY_KEPT:
            summary = f"Script failed: {last}; its one undo entry was kept"
        else:
            summary = f"Script failed: {last}; " + (kept[verdict] if changed else "nothing changed")
    del failure
    return RunResult(False, changed, output.getvalue(), error, summary, None, elapsed, stop)
