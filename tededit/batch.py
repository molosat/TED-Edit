"""Batch: run a snippet over a list of maps (Phase 8 X12, P8-K6, P8-K9; M12
Decision 6).

Each map is opened as its own document on the worker
(``MapDocument.open(path, persist_cache=False)``), never the window's; the
snippet runs through ``scripting.run`` (the one runner); a changed map is
saved through ``MapDocument.save`` (its checks run first) to the output
folder, or over the original with Overwrite originals. Every path rule is in
``plan_targets``; the worker calls it again before each save. One map's
failure is its own row, keyed by its index, and never stops the others.

The pipeline runs in a worker process (ruling Q5, the thumbnail and
template workers' pattern): a thread in the editor sends the inputs as one
JSON line and reads one line per map back, so neither the kernel's parse nor
a script holds the editor's GIL. The worker uses a snapshot of the names and
resolved object categories. A job given another pipeline (``run=``) runs it
on a thread in this process instead (tests).
A worker that does not stop after a cancel is killed (``BatchJob.stop``).

Qt-free (P7-D9)."""

from __future__ import annotations

import atexit
import json
import os
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from . import kernel, progress, scripting
from . import sidecar as sidecars
from .templates import TemplateProvider, XmlCatalogue

if TYPE_CHECKING:
    from .document import MapDocument

STATUSES = ("written", "overwritten", "unchanged", "refused", "failed", "stopped", "cancelled", "not run")

# One map's refusals (the others proceed).
NOT_TED = "{name} is not a .ted map"
MISSING = "{name} no longer exists"
OPEN_IN_WINDOW = "This map is open in the editor window; save or close it there, or untick Overwrite originals"
SAME_AS_SOURCE = "The output would replace the original; tick Overwrite originals or choose another folder"
EXISTS = "{name} already exists in the output folder; choose an empty folder or move it"
NAME_CLASH = "Another map in this batch is written as {name}"
# Whole-run refusals (Run stays disabled with the reason).
NO_MAPS = "Add maps first"
NO_OUTPUT = "Choose an output folder, or tick Overwrite originals"
NO_CODE = "The snippet is empty"
NO_FOLDER = "The output folder no longer exists; choose another"

READ_FROM_DISK = "read from disk; unsaved changes in the window are not included"
UNCHANGED = "No change; nothing written"
SIDECAR_NOT_WRITTEN = "; sidecar not written ({error})"
NOT_RUN = "Not run (cancelled)"
SAVE_CANCELLED = "Cancelled before saving; nothing written"
CONSOLE_TEXT = "Console text"      # the console item's caption only, never its identity
WORKER_STOPPED = "The batch worker stopped: {reason}"

# A batch source is an identity, (kind, name), never a caption (Ruling R17):
# a snippet may be named exactly like the console item's caption.
SOURCE_KINDS = ("console", "snippet")
CONSOLE_SOURCE = ("console", "")


def snippet_source(name) -> tuple:
    """The identity of the library's snippet ``name``."""
    return ("snippet", str(name))


def source_identity(source) -> tuple:
    """``source`` as (kind, name); a pair from a combo's item data may come
    back as a list. Anything else (a caption string) is refused."""
    if isinstance(source, (tuple, list)) and len(source) == 2 and source[0] in SOURCE_KINDS:
        return CONSOLE_SOURCE if source[0] == "console" else snippet_source(source[1])
    raise TypeError(f"a batch source is (kind, name), not {source!r}")


@dataclass(frozen=True)
class ProviderParts:
    """The window's TemplateProvider as taken on the GUI thread at Run."""
    names: dict
    index: object
    game: dict
    xml: XmlCatalogue | None
    category_lookup: dict[int, str] | None = None
    category_overrides: dict[str, str] = field(default_factory=dict)


def provider_parts(provider: TemplateProvider | None) -> ProviderParts:
    """Copies of the window provider's ``names`` and ``game`` dicts, and its
    ``index`` and ``xml`` by reference (a catalogue is never mutated once
    built; a game change builds a new one)."""
    if provider is None:
        return ProviderParts({}, None, {}, None)
    return ProviderParts(dict(provider.names), provider.index, dict(provider.game), provider.xml,
                         provider.category_lookup(), dict(provider.category_overrides))


def provider_copy(parts: ProviderParts, doc: MapDocument) -> TemplateProvider:
    """A provider for one batch document. It gets no footprint, occupancy or
    Layer_Z_Adjust hooks (the window sets those for its own map)."""
    provider = TemplateProvider(doc, parts.names, parts.index)
    provider.game = dict(parts.game)
    provider.xml = parts.xml
    provider.set_category_overrides(parts.category_overrides)
    doc.automatic_layers = parts.category_lookup
    return provider


@dataclass(frozen=True)
class BatchInputs:
    """Everything a run uses, built before any confirmation and run as is."""
    maps: tuple
    code: str
    source_name: str = CONSOLE_TEXT
    output: Path | None = None
    overwrite: bool = False
    open_map: Path | None = None
    limit_s: int = scripting.DEFAULT_LIMIT_S
    provider: ProviderParts = field(default_factory=lambda: provider_parts(None))
    # The snippet named ``source_name`` was not in the library when these
    # inputs were taken (``code`` is then ""): the controller refuses from
    # this, never from a second library read (Ruling R10 a).
    missing: bool = False


def inputs_to_json(inputs: BatchInputs) -> dict[str, object]:
    """Pass the category lookup to the worker without reloading the game XML."""
    return dict(maps=[str(path) for path in inputs.maps], code=inputs.code, source_name=inputs.source_name,
                output=None if inputs.output is None else str(inputs.output), overwrite=bool(inputs.overwrite),
                open_map=None if inputs.open_map is None else str(inputs.open_map), limit_s=inputs.limit_s,
                names={str(key): name for key, name in inputs.provider.names.items()},
                category_lookup=inputs.provider.category_lookup,
                category_overrides=inputs.provider.category_overrides,
                missing=bool(inputs.missing))


def _name_key(key):
    try:
        return int(key)
    except ValueError:
        return key


def inputs_from_json(data: dict[str, object]) -> BatchInputs:
    categories = data.get("category_lookup")
    return BatchInputs(
        maps=tuple(Path(path) for path in data["maps"]), code=data["code"], source_name=data["source_name"],
        output=None if data["output"] is None else Path(data["output"]), overwrite=data["overwrite"],
        open_map=None if data["open_map"] is None else Path(data["open_map"]), limit_s=data["limit_s"],
        provider=ProviderParts({_name_key(key): name for key, name in data["names"].items()}, None, {}, None,
                               None if categories is None else {int(key): name for key, name in categories.items()},
                               data.get("category_overrides", {})),
        missing=data["missing"])


def row_to_json(row) -> dict:
    return dict(index=row.index, source=str(row.source), status=row.status,
                target=None if row.target is None else str(row.target), message=row.message, output=row.output,
                elapsed_s=row.elapsed_s)


def row_from_json(data) -> "MapResult":
    return MapResult(int(data["index"]), Path(data["source"]), data["status"],
                     None if data["target"] is None else Path(data["target"]), data["message"], data["output"],
                     float(data["elapsed_s"]))


def worker_command():
    if getattr(sys, "frozen", False):
        return [sys.executable, "--batch-worker"]
    return [sys.executable, "-m", "tededit.batch_worker"]


def spawn_worker():
    """The worker process (no console, below-normal priority, the package on
    its path), its pipes binary."""
    from .game_templates import spawn_options
    environment, flags = spawn_options()
    return subprocess.Popen(worker_command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, env=environment, creationflags=flags)


@dataclass(frozen=True)
class Target:
    index: int
    source: Path
    target: Path | None     # None when refused
    refusal: str            # "" when the map runs


@dataclass(frozen=True)
class MapResult:
    index: int
    source: Path
    status: str             # one of STATUSES
    target: Path | None     # the file written; None unless written or overwritten
    message: str
    output: str = ""
    elapsed_s: float = 0.0


def _key(path) -> str:
    """One spelling per file: absolute, ``..`` and links resolved, and the
    case folded where the file system ignores it (Windows)."""
    return os.path.normcase(str(Path(path).resolve()))


def inputs_refusal(inputs) -> str:
    """The whole-run refusal, or ""."""
    if not inputs.maps:
        return NO_MAPS
    if not inputs.overwrite and inputs.output is None:
        return NO_OUTPUT
    if not inputs.overwrite and not Path(inputs.output).is_dir():
        return NO_FOLDER
    if not inputs.code.strip():
        return NO_CODE
    return ""


def plan_targets(inputs) -> tuple[Target, ...]:
    """Every path rule, one Target per map in input order. A whole-run
    refusal is every map's refusal."""
    whole = inputs_refusal(inputs)
    open_key = None if inputs.open_map is None else _key(inputs.open_map)
    claimed = set()
    targets = []
    for index, source in enumerate(inputs.maps):
        source = Path(source)

        def refused(text):
            targets.append(Target(index, source, None, text))

        if whole:
            refused(whole)
            continue
        if source.suffix.lower() != ".ted" or source.is_dir():
            refused(NOT_TED.format(name=source.name))
            continue
        if not source.is_file():
            refused(MISSING.format(name=source.name))
            continue
        if inputs.overwrite:
            target = source
            if _key(source) == open_key:
                refused(OPEN_IN_WINDOW)
                continue
        else:
            target = Path(inputs.output) / source.name
            if _key(target) == _key(source):
                refused(SAME_AS_SOURCE)
                continue
        key = _key(target)
        if key in claimed:
            # The same file listed twice, or two maps of one name.
            refused(NAME_CLASH.format(name=target.name))
            continue
        claimed.add(key)
        if not inputs.overwrite:
            # Ruling R14: an existing file in the output folder is never
            # replaced, the map's sidecar name included.
            existing = next((path for path in (target, sidecars.path_for(target)) if path.exists()), None)
            if existing is not None:
                refused(EXISTS.format(name=existing.name))
                continue
        targets.append(Target(index, source, target, ""))
    return tuple(targets)


def _result(target, status, message, *, path=None, output="", started=None):
    elapsed = 0.0 if started is None else time.monotonic() - started
    return MapResult(target.index, target.source, status, path, message, output, elapsed)


def run_map(target, inputs, job) -> MapResult:
    """One map's pipeline, on the worker (Decision 6)."""
    from .document import MapDocument
    started = time.monotonic()
    if target.refusal:
        return _result(target, "refused", target.refusal, started=started)
    try:
        doc = MapDocument.open(target.source, persist_cache=False)
    except Exception as exc:    # noqa: BLE001 - any unreadable map is this map's failure
        return _result(target, "failed", f"Cannot be opened: {kernel.error_message(exc)}", started=started)
    note = ""
    if (not inputs.overwrite and inputs.open_map is not None
            and _key(target.source) == _key(inputs.open_map)):
        note = f"; {READ_FROM_DISK}"
    # Ruling R1: this map's watchdog, made on the running thread, held by the
    # job so cancel() can interrupt it.
    watchdog = scripting.Watchdog(threading.get_ident(), inputs.limit_s)
    if job is not None and not job._arm(watchdog):
        return _result(target, "not run", NOT_RUN, started=started)
    try:
        result = scripting.run(inputs.code, filename=f"<snippet {inputs.source_name}>", doc=doc,
                               provider=provider_copy(inputs.provider, doc), limit_s=inputs.limit_s,
                               watchdog=watchdog, batch=True)
    finally:
        if job is not None:
            job._arm(None)
    if not result.ok:
        # Ruling R2: from the result's stop field, never from its text.
        status = {"timeout": "stopped", "cancelled": "cancelled"}.get(result.stop, "failed")
        return _result(target, status, result.summary + note, output=result.output + result.error,
                       started=started)
    if not doc.dirty:
        return _result(target, "unchanged", UNCHANGED + note, output=result.output, started=started)
    # The path rules again (an output created since planning).
    again = plan_targets(inputs)[target.index]
    if again.refusal:
        return _result(target, "failed", again.refusal + note, output=result.output, started=started)
    # Ruling R9: phase 1 of a save to a new target may write the sidecar
    # beside it before the install fails; a failed map leaves no file.
    sidecar = sidecars.path_for(target.target)
    stray = not inputs.overwrite and not sidecar.exists()
    # Ruling R16: the save starts only once admitted (in the worker, after
    # the editor has set its own saving flag), so the editor never kills it
    # from here until this map's row arrives (Ruling R13): no temp or .part
    # file is left and a written map is never reported "not run". A refused
    # save (a cancel pending) writes nothing. A successful save is ended by
    # its row (BatchJob._append); only a failed one says so here.
    if job is not None and not job._admit_save():
        return _result(target, "cancelled", SAVE_CANCELLED + note, output=result.output, started=started)
    try:
        if inputs.overwrite:
            saved = doc.save(None, backup=True)
        else:
            saved = doc.save(target.target, backup=False)
    except BaseException as exc:
        if stray:
            try:
                sidecar.unlink(missing_ok=True)
            except OSError:
                pass
        if job is not None:
            job._end_save()
        if not isinstance(exc, Exception):
            raise
        return _result(target, "failed", f"Not saved: {exc}" + note, output=result.output, started=started)
    # Ruling R7: the map is installed; a sidecar that was not is said so.
    if saved.sidecar_error:
        note = SIDECAR_NOT_WRITTEN.format(error=saved.sidecar_error) + note
    if inputs.overwrite:
        backup = "" if saved.backup_path is None else f"; backup {Path(saved.backup_path).name}"
        return _result(target, "overwritten", f"Saved over the original{backup}" + note, path=target.target,
                       output=result.output, started=started)
    return _result(target, "written", f"Written to {target.target}" + note, path=target.target,
                   output=result.output, started=started)


class BatchJob:
    """The maps run one at a time. With no ``run`` given, ``start`` runs
    ``run_map`` in a worker process, read by a thread here (Q5); a job given
    a pipeline (``run=``) runs it on a thread here instead (the tests' seam,
    chosen by the caller, never by comparing functions). ``run_inline`` runs
    the pipeline (``run``, else ``run_map``) on the caller's thread.
    ``rows()`` is read from any thread.

    ``after`` is the job this one replaces (Ruling R10 b): the loop stops it
    (``stop``: a cancel, a grace period, then a kill) before planning and
    before the first map, so two jobs never open or save maps at the same
    time and the wait is bounded. ``emit`` (the worker process's) is told
    each row and when a map's snippet starts or ends, as JSON-ready dicts.

    Only the job's own writer thread writes to the worker's standard input:
    the inputs line first, then "cancel" once ``cancel`` asks for it and a
    reply to each save request, so a cancel never waits on a pipe and never
    reaches the worker before its inputs.

    Save admission (Ruling R16): ``run_map`` saves only when
    ``_admit_save()`` is true. Here (no ``ask``) it decides directly: a
    cancel pending refuses. In the worker process, ``ask`` (the worker's)
    sends ``{"save": true}`` and waits for the editor's reply: its reader,
    under the job lock, replies "save no" when a cancel is pending (or the
    worker is being killed), else sets the editor's own ``saving`` flag and
    then replies "save ok". ``kill(unless_saving=True)`` (the controller's
    reaper after a Cancel, Ruling R13) reads only that flag. The map's row
    clears it; a failed save clears it first with ``{"saving": false}``."""

    def __init__(self, inputs, *, run=None, after=None, emit=None, ask=None):
        self.inputs = inputs
        self._run = run
        self._after = after
        self._emit = emit
        self._ask = ask
        self.progress = progress.Progress(len(inputs.maps))
        self.finished = False
        self._rows = []
        self._lock = threading.Lock()
        self._wake = threading.Event()      # the writer: a cancel was asked, or the job ended
        self._ended = False
        self._killed = False
        self._watchdog = None
        self._process = None
        self._remote_armed = False
        self._local_saving = False          # run_map is saving (this process)
        self._remote_saving = False         # the editor admitted the worker's save (Ruling R16)
        self._replies = []                  # save replies for the writer thread to send
        self._thread = None
        self.worker = None                  # the worker process (kept after it ended)
        self.worker_peak_mb = None          # the worker's peak working set, as it reported it

    @property
    def snippet_started(self) -> bool:
        """A map's snippet is running (here, or in the worker process)."""
        return self._watchdog is not None or self._remote_armed

    @property
    def saving(self) -> bool:
        """A map is being saved (here, or admitted in the worker process)."""
        return self._local_saving or self._remote_saving

    def start(self):
        if self._thread is None:
            target = self._loop_worker if self._run is None else self._loop
            self._thread = threading.Thread(target=target, name="tededit-batch", daemon=True)
            self._thread.start()

    def run_inline(self):
        self._loop()

    def cancel(self):
        """Stop the current map's snippet now; maps not started are not run.
        Never blocks: the writer thread tells the worker process."""
        with self._lock:
            self.progress.cancel()
            watchdog = self._watchdog
        self._wake.set()
        if watchdog is not None:
            watchdog.interrupt(scripting.ScriptCancelled)

    def stop(self, grace=None) -> bool:
        """Cancel, wait up to ``grace`` seconds (STOP_GRACE_S) for the job to
        end, then kill its worker process and reap it: bounded by about
        ``grace`` + 2 x KILL_WAIT_S, however the snippet or a map's open is
        stuck. A worker spawned after this is killed at once. A pipeline on a
        thread here (``run=``) cannot be killed and is only waited for."""
        grace = STOP_GRACE_S if grace is None else max(0.0, grace)
        self.cancel()
        thread = self._thread
        if thread is not None:
            thread.join(grace)
        with self._lock:
            self._killed = True
            process = self._process
        if process is not None:
            _kill(process)
        if thread is not None:
            thread.join(KILL_WAIT_S)
        return self.finished

    def kill(self, *, unless_saving=False) -> bool:
        """Kill the worker process now, without waiting for it: the job's
        thread reaps it and ends the job (after a cancel, the maps it did
        not report are "not run"). A worker spawned after this is killed at
        once. With ``unless_saving``, nothing is done and False is returned
        while the editor has admitted a save (Rulings R13 and R16: no temp or
        .part file is left; a save not admitted has not started). A pipeline
        on a thread here (``run=``) cannot be killed."""
        with self._lock:
            if unless_saving and self._remote_saving:
                return False
            self._killed = True
            process = self._process
        if process is not None:
            try:
                process.kill()
            except OSError:
                pass            # it has ended already
        return True

    def alive(self) -> bool:
        """The job's thread or its worker process still runs."""
        thread, process = self._thread, self.worker
        return ((thread is not None and thread.is_alive())
                or (process is not None and process.poll() is None))

    def rows(self) -> tuple:
        with self._lock:
            return tuple(self._rows)

    def join(self, timeout=None) -> bool:
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return self.finished

    def _arm(self, watchdog) -> bool:
        """The running map's watchdog (None after it). False, and nothing
        held, when a cancel came first: that map's snippet does not run."""
        with self._lock:
            if watchdog is not None and self.progress.cancelled():
                return False
            self._watchdog = watchdog
        if self._emit is not None:
            self._emit({"armed": watchdog is not None})
        return True

    def _admit_save(self) -> bool:
        """Ruling R16: may run_map save now? Here (no ``ask``): False when a
        cancel is pending, else True with this job's saving flag set. In the
        worker process: False when a cancel is pending here, else the
        editor's answer to ``ask`` (the round trip; False when the editor is
        gone)."""
        if self._ask is None:
            with self._lock:
                if self.progress.cancelled():
                    return False
                self._local_saving = True
            return True
        if self.progress.cancelled() or not self._ask():
            return False
        self._local_saving = True
        return True

    def _end_save(self):
        """A save that failed (a successful one is ended by its row)."""
        self._local_saving = False
        if self._emit is not None:
            self._emit({"saving": False})

    def _admit_remote(self):
        """The reader's answer to the worker's save request, under the job
        lock: refused when a cancel is pending or the worker is being
        killed, else the editor's saving flag is set before "save ok" is
        queued for the writer thread."""
        with self._lock:
            admitted = not self.progress.cancelled() and not self._killed
            if admitted:
                self._remote_saving = True
            self._replies.append("save ok" if admitted else "save no")
        self._wake.set()

    def _append(self, row):
        with self._lock:
            self._local_saving = False      # a map's row ends its save (Ruling R13)
            self._rows.append(row)
            self.progress.done = len(self._rows)
        if self._emit is not None:
            self._emit({"row": row_to_json(row)})

    def _join_after(self):
        after, self._after = self._after, None
        if after is not None:
            after.stop()        # cancelled by the caller; killed after the grace period
            del after

    def _writer(self, process):
        """The only writer of the worker's standard input: the inputs line,
        then each save reply as the reader queues it, and "cancel" (once)
        when a cancel is asked before the job ends."""
        if not _write(process, json.dumps(inputs_to_json(self.inputs), ensure_ascii=True)):
            return
        told = False
        while True:
            self._wake.wait()
            with self._lock:
                self._wake.clear()
                replies, self._replies = self._replies, []
                cancel = not told and self.progress.cancelled() and not self._ended
                ended = self._ended
            for reply in replies:
                if not _write(process, reply):
                    return
            if cancel:
                told = True
                if not _write(process, "cancel"):
                    return
            if ended:
                return

    def _loop_worker(self):
        """``run_map`` over the maps in a worker process: one JSON line of
        inputs sent, then "cancel" on Cancel and a reply to each save request
        (all by the writer thread); one line read per row, per armed snippet,
        per save request or failed save, and the worker's peak working set. A map the worker never reported is "not run" after a cancel,
        otherwise "failed" with the worker's last error line."""
        reason = ""
        try:
            self._join_after()
            process = None
            if not self.progress.cancelled():
                try:
                    process = spawn_worker()
                except OSError as exc:
                    reason = kernel.error_message(exc)
            if process is not None:
                _LIVE.add(process)
                with self._lock:
                    self._process = self.worker = process
                    killed = self._killed
                if killed:
                    _kill(process)      # stopped while it was spawning
                errors = deque(maxlen=20)
                drain = threading.Thread(target=_drain, args=(process.stderr, errors), name="tededit-batch-errors",
                                         daemon=True)
                drain.start()
                writer = threading.Thread(target=self._writer, args=(process,), name="tededit-batch-writer",
                                          daemon=True)
                writer.start()
                for line in iter(process.stdout.readline, b""):
                    try:
                        message = json.loads(line)
                        if "row" in message:
                            row = row_from_json(message["row"])
                        elif "peak_mb" in message:
                            self.worker_peak_mb = float(message["peak_mb"])
                            continue
                        elif "save" in message:
                            self._admit_remote()    # Ruling R16
                            continue
                        elif "saving" in message:
                            with self._lock:        # a failed save ended (read with the kill decision)
                                self._remote_saving = False
                            continue
                        else:
                            self._remote_armed = bool(message.get("armed"))
                            continue
                    except (ValueError, KeyError, TypeError, AttributeError):
                        continue    # not a protocol line
                    self._remote_armed = False
                    with self._lock:
                        self._remote_saving = False
                    self._append(row)
                status = process.wait()
                _LIVE.discard(process)
                self._ended = True
                self._wake.set()
                writer.join(KILL_WAIT_S)
                drain.join(KILL_WAIT_S)
                try:
                    process.stdin.close()
                except OSError:
                    pass
                reason = errors[-1] if errors else f"exit status {status}"
            reported = {row.index for row in self.rows()}
            for index, source in enumerate(self.inputs.maps):
                if index in reported:
                    continue
                target = Target(index, Path(source), None, "")
                if self.progress.cancelled():
                    self._append(_result(target, "not run", NOT_RUN))
                else:
                    self._append(_result(target, "failed", WORKER_STOPPED.format(reason=reason or "no result")))
        finally:
            with self._lock:
                self._watchdog = None
                self._process = None
                self._remote_saving = False
            self._ended = True
            self._wake.set()
            self._remote_armed = False
            self.finished = True

    def _loop(self):
        try:
            self._join_after()
            run = run_map if self._run is None else self._run
            targets = plan_targets(self.inputs)
            for target in targets:
                if self.progress.cancelled():
                    self._append(_result(target, "not run", NOT_RUN))
                    continue
                started = time.monotonic()
                try:
                    row = run(target, self.inputs, self)
                except BaseException as exc:    # noqa: BLE001 - no map stops the loop
                    if isinstance(exc, scripting.ScriptCancelled):
                        row = _result(target, "cancelled", "Cancelled", started=started)
                    else:
                        row = _result(target, "failed", f"Failed: {kernel.error_message(exc)}", started=started)
                    del exc
                self._append(row)
        finally:
            with self._lock:
                self._watchdog = None
            self.finished = True


STOP_GRACE_S = 2.0      # a cancelled worker process gets this long to end before it is killed
KILL_WAIT_S = 2.0       # how long a killed worker, or its job's thread, is waited for
_LIVE = set()           # worker processes not reaped yet: killed at exit (``kill_workers``)


def _write(process, line) -> bool:
    try:
        process.stdin.write(line.encode("utf-8") + b"\n")
        process.stdin.flush()
    except (OSError, ValueError):
        return False            # the worker has ended: its rows say how
    return True


def _kill(process):
    """Kill and reap one worker process (it may have ended already)."""
    try:
        process.kill()
    except OSError:
        pass
    try:
        process.wait(KILL_WAIT_S)
    except subprocess.TimeoutExpired:
        pass


def kill_workers():
    """Every worker process still alive is killed: the interpreter is
    exiting, and a worker never outlives the editor that started it."""
    for process in tuple(_LIVE):
        _kill(process)
        _LIVE.discard(process)


atexit.register(kill_workers)


def _drain(stream, lines):
    """Keep the worker's last error lines (a full pipe would stall it)."""
    for raw in iter(stream.readline, b""):
        text = raw.decode("utf-8", errors="replace").strip()
        if text:
            lines.append(text)
