"""The script controller (Phase 8 X12, M12 Decision 7): one owner for the
console and macro runs, the output log, the snippet library as last read,
the time limit and the batch job's lifecycle.

Console and macro runs are synchronous on the GUI thread through
``scripting.run`` (the one runner): a run is one undo entry "Script" or
nothing. The batch runs on its own worker (``batch.BatchJob``); a row is
shown only when it belongs to the current job (``_job``, by identity), so a
replaced or cancelled job's late rows never appear. A replaced job is held
in ``_retired`` until it has ended, so ``stop_runs`` stops (and, past the
grace period, kills) every worker this controller started. ``_poll_timer``
(bound slot ``_poll_batch``) runs only while a job runs. A Cancel arms the
reaper (``_reap_cancelled``, Ruling R13): a cancelled worker still alive
after the grace period is killed, never while it reports a save, so a
snippet stuck inside a C call or a long map open still ends the batch."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any
from collections.abc import Callable

from PySide6.QtCore import QTimer, Qt, Signal

from .. import batch, kernel, scripting, snippets
from ..user_library import LibraryReadOnly
from .base import ToolController
from .schema import Command

if TYPE_CHECKING:
    from . import Controllers
    from ..batch import BatchInputs, MapResult
    from ..scripting import RunResult, ScriptView
    from ..ui.batch_dialog import BatchDialog
    from ..ui.console_panel import ConsolePanel
    from PySide6.QtCore import QSettings

POLL_MS = 100
LOG_CAP = 1_000_000
# What a host's view that cannot answer raises from ``view_centre_world``
# (none yet, a deleted widget, a malformed point); anything else is a bug.
NO_VIEW_ERRORS = (AttributeError, RuntimeError, TypeError, ValueError, IndexError)
CLOSE_WAIT_S = 5.0
SETTINGS_KEY = "scripting/time_limit_s"

RUNNING = "A script is already running"
UNREADABLE_LIMIT = "The saved script time limit could not be read; using {default} s"
LIMIT_RANGE = "Time limit must be a whole number of seconds from {low} to {high}"
NO_SNIPPET = "No snippet named {name}"
NO_NAME = "A snippet needs a name"
LONG_NAME = "A snippet name has at most {cap} characters"
LONG_CODE = "A snippet has at most {cap} characters"
NOT_SELECTED = "{n} object{s} not selected (locked, hidden or missing)"
NOT_SAVED = "The snippet library was not saved: {error}"
UNREADABLE_LIBRARY = "{name} could not be read; fix or move it to save snippets"
BATCH_DONE = "Batch done: {written} written, {unchanged} unchanged, {failed} failed"
BATCH_NOT_RUN = ", {n} not run"
OVERWRITE = "Save over {n} original maps? Each gets a backup."
_UNREAD = object()      # the signature before the first read (or after a failed stat)
_WHOLE = re.compile(r"[0-9]+")


def limit_from(value: int | str) -> int | None:
    """A stored time limit read strictly: a whole number of seconds in
    range (an int, or the digits an ini file gives back), else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        number = value
    elif isinstance(value, str) and _WHOLE.fullmatch(value.strip()):
        number = int(value.strip())
    else:
        return None
    return number if scripting.MIN_LIMIT_S <= number <= scripting.MAX_LIMIT_S else None


def batch_summary(rows: tuple[MapResult, ...]) -> str:
    """The end summary: cancelled and not-run maps are counted apart from
    the failures (refused, failed, stopped)."""
    written = sum(row.status in ("written", "overwritten") for row in rows)
    unchanged = sum(row.status == "unchanged" for row in rows)
    not_run = sum(row.status in ("cancelled", "not run") for row in rows)
    text = BATCH_DONE.format(written=written, unchanged=unchanged,
                             failed=len(rows) - written - unchanged - not_run)
    return text + (BATCH_NOT_RUN.format(n=not_run) if not_run else "")


class ScriptController(ToolController):
    id = "scripting"
    title = "Scripting"
    attribute = "scripting"
    rail = None

    POLL_MS = POLL_MS
    LOG_CAP = LOG_CAP
    CLOSE_WAIT_S = CLOSE_WAIT_S
    SETTINGS_KEY = SETTINGS_KEY
    # The pipeline a batch job runs on a thread here instead of the worker
    # process (``BatchJob(run=)``); None runs ``batch.run_map`` in the worker
    # process. Tests set it explicitly.
    batch_run = None

    output_appended = Signal(str)       # the text appended to the log
    library_changed = Signal()
    batch_changed = Signal()            # the current job's rows moved, or the job was replaced
    batch_progress = Signal(int, int)   # done, total; (0, 0) with no job
    limit_changed = Signal(int)
    console_text_changed = Signal()     # console_text was set to another text

    COMMANDS = (
        Command("scripting.console", "Python console", "open_console", target_document="none",
                tooltip="Run Python on the open map: one undo entry per run; snippets are saved in the library"),
        Command("scripting.batch", "Batch run...", "open_batch", target_document="none",
                tooltip="Run a snippet over a list of maps, each as its own document, saved to an output folder "
                        "or over the originals"),
    )

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self._log = ""
        self._log_clears = 0            # Clear output count (a panel shows the log whole after one)
        self._log_trimmed = 0           # characters the cap trimmed from the log's start since the last Clear
        self._pending_cr = False        # the last append ended in a CR, held back: an LF may follow it
        self._running = False
        self._console_text = ""         # the console editor's text (the panel writes it)
        self._library = None
        self._signature = _UNREAD
        self._library_messages = ()
        self._loaded_name = ""
        self._limit_message = ""
        self._limit = self._read_limit()
        self._job = None
        self._retired = []              # replaced jobs not ended yet
        self._rows_seen = 0
        self._reported = None           # the job whose end summary was reported
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(POLL_MS)
        self._poll_timer.timeout.connect(self._poll_batch)

    @property
    def console_text(self) -> str | None:
        """The console editor's text, the one holder (Ruling R10 e): the
        panel writes it on every edit. A change emits console_text_changed,
        so the Batch dialog's "Console text" source re-derives Run."""
        return self._console_text

    @console_text.setter
    def console_text(self, text: str) -> None:
        if text != self._console_text:
            self._console_text = text
            self.console_text_changed.emit()

    def attached(self) -> None:
        if self._limit_message:
            from ..ui.timers import call_later
            call_later(0, self, self._announce_limit)

    # -- runs ----------------------------------------------------------------------------

    def run_console(self, code: str) -> RunResult | None:
        return self._run(code, "<console>")

    def run_snippet(self, name: str) -> RunResult | None:
        snippet = self.snippets().get(name)
        if snippet is None:
            self.report("warning", NO_SNIPPET.format(name=name))
            return None
        result = self._run(snippet.code, f"<snippet {snippet.name}>")
        if result is not None and not result.ok:
            show = getattr(self.host, "show_console", None)
            if callable(show):
                show()
        return result

    def _run(self, code: str, filename: str) -> RunResult | None:
        if self._running:
            self.report("warning", RUNNING)
            return None
        doc = self.session.map_document
        if doc is not None:
            try:
                doc._require_no_stroke()
            except kernel.WriteRefusal as exc:
                self.report("warning", str(exc))
                return None
        self.hub.end_stroke()
        selection = tuple(self.hub.objects.selected_ids()) if doc is not None else ()
        view = self._view()
        provider = self.hub.objects.provider
        from PySide6.QtWidgets import QApplication
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        self._running = True
        try:
            result = scripting.run(code, filename=filename, doc=doc, selection=selection, view=view,
                                   provider=provider, limit_s=self.time_limit())
        finally:
            self._running = False
            QApplication.restoreOverrideCursor()
        if result.ok and result.selected is not None:
            self._select(result.selected)
        self._append(f"\n>>> {filename} ({result.elapsed_s:.2f} s)\n{result.output}{result.error}")
        self.flush_output()                 # the run's output ends here: a trailing CR is a line end
        self.report("info" if result.ok else "error", result.summary)
        return result

    def _view(self) -> ScriptView | None:
        host = self.host
        if host is None:
            return None
        centre = cursor = None
        try:
            point = host.view_centre_world()
            centre = None if point is None else (float(point[0]), float(point[1]))
        except NO_VIEW_ERRORS:      # no view yet, a deleted one or a malformed point: the script sees None
            centre = None
        view = getattr(host, "view", None)
        point = getattr(view, "cursor_world_position", None)
        if point is not None:
            cursor = (float(point[0]), float(point[1]))
        return scripting.ScriptView(centre, cursor, self.hub.session_controller.get("tool"))

    def _select(self, ids: tuple[int, ...]) -> None:
        objects = self.hub.objects
        wanted = tuple(dict.fromkeys(ids))
        pickable = [oid for oid in wanted if objects.pickable(oid)]
        objects.select(pickable, mode="replace")
        dropped = len(wanted) - len(pickable)
        if dropped:
            self.report("warning", NOT_SELECTED.format(n=dropped, s="" if dropped == 1 else "s"))

    # -- the output log --------------------------------------------------------------------

    def output_text(self) -> str:
        return self._log

    def output_trim(self) -> tuple[int, int]:
        """(Clear output count, characters trimmed since the last Clear): a
        panel edits what it shows in place from these, never comparing the
        whole log."""
        return self._log_clears, self._log_trimmed

    def clear_output(self) -> None:
        self._log = ""
        self._pending_cr = False
        self._log_clears += 1
        self._log_trimmed = 0
        self.output_appended.emit("")

    def _append(self, text: str) -> None:
        """Add ``text`` with its line ends as the log shows them (CRLF and a
        lone CR are a line end, as a QPlainTextEdit shows them), then cap. A
        trailing CR is held back until the next append or ``flush_output``,
        so a CRLF split across two appends is one line end."""
        if self._pending_cr:
            text = "\r" + text
        self._pending_cr = text.endswith("\r")
        if self._pending_cr:
            text = text[:-1]
        self._add(text.replace("\r\n", "\n").replace("\r", "\n"))

    def flush_output(self) -> None:
        """The output ends here (a run ended): a held-back CR is a line end."""
        if self._pending_cr:
            self._pending_cr = False
            self._add("\n")

    def _add(self, text: str) -> None:
        if not text:
            return
        log = self._log + text
        if len(log) > LOG_CAP:
            self._log_trimmed += len(log) - LOG_CAP
            log = log[len(log) - LOG_CAP:]
        self._log = log
        self.output_appended.emit(text)

    # -- the time limit ----------------------------------------------------------------------

    def _qsettings(self) -> QSettings | None:
        return getattr(self.host, "settings", None)

    def _read_limit(self) -> int:
        settings = self._qsettings()
        value = None if settings is None else settings.value(SETTINGS_KEY)
        if value is None:
            return scripting.DEFAULT_LIMIT_S
        limit = limit_from(value)
        if limit is None:
            self._limit_message = UNREADABLE_LIMIT.format(default=scripting.DEFAULT_LIMIT_S)
            return scripting.DEFAULT_LIMIT_S
        return limit

    def _announce_limit(self) -> None:
        message, self._limit_message = self._limit_message, ""
        if message:
            self.report("warning", message)

    def time_limit(self) -> int:
        return self._limit

    def set_time_limit(self, seconds: float | str) -> bool:
        limit = seconds if isinstance(seconds, int) else None
        if limit is None or limit_from(limit) is None:
            self.report("warning", LIMIT_RANGE.format(low=scripting.MIN_LIMIT_S, high=scripting.MAX_LIMIT_S))
            return False
        settings = self._qsettings()
        if settings is not None:
            settings.setValue(SETTINGS_KEY, limit)
        if limit != self._limit:
            self._limit = limit
            self.limit_changed.emit(limit)
        return True

    # -- the snippet library --------------------------------------------------------------------

    def snippets(self) -> snippets.Library:
        """The library as last read, read again when the file's signature
        moved (another window's save). A read error is held as the
        library's read-only reason."""
        path = snippets.path_of()
        try:
            signature = snippets.signature(path)
        except OSError:
            reason = UNREADABLE_LIBRARY.format(name=path.name)
            self._library, self._signature = snippets.Library(writable=False, reason=reason), _UNREAD
            self._tell((reason,))
            return self._library
        if self._library is None or signature != self._signature:
            self._library, messages = snippets.load(path)
            self._signature = signature
            self._tell(messages)
        return self._library

    def _tell(self, messages: tuple) -> None:
        if messages != self._library_messages:
            self._library_messages = messages
            for message in messages:
                self.report("warning", message)

    def snippet_code(self, name: str) -> str | None:
        snippet = self.snippets().get(name)
        if snippet is None:
            self.report("warning", NO_SNIPPET.format(name=name))
            return None
        self._loaded_name = snippet.name
        return snippet.code

    def save_snippet(self, code: str) -> bool:
        """Save ``code`` (the editor text, read by the caller before this)
        under a name asked with ``prompts.text``."""
        code = str(code)
        library = self.snippets()
        if not library.writable:
            self.report("warning", library.reason)
            return False
        if len(code) > snippets.MAX_CODE:
            self.report("warning", LONG_CODE.format(cap=snippets.MAX_CODE))
            return False
        name = self.prompts.text("Save snippet", "Snippet name", self._loaded_name)
        if name is None:
            return False
        name = str(name).strip()
        if not name:
            self.report("warning", NO_NAME)
            return False
        if len(name) > snippets.MAX_NAME:
            self.report("warning", LONG_NAME.format(cap=snippets.MAX_NAME))
            return False
        existing = library.get(name)
        if existing is not None and not self.prompts.confirm(
                "Save snippet", f"Replace the snippet {existing.name}?", buttons=("Replace", "Cancel"),
                default="Cancel"):
            return False
        snippet = snippets.Snippet(name, code)
        if not self._write(lambda current: snippets.upsert(current, snippet)):
            return False
        self._loaded_name = name
        self.report("info", f"Saved snippet {name}")
        return True

    def delete_snippet(self, name: str) -> bool:
        library = self.snippets()
        snippet = library.get(name)
        if snippet is None:
            self.report("warning", NO_SNIPPET.format(name=name))
            return False
        if not library.writable:
            self.report("warning", library.reason)
            return False
        if not self.prompts.confirm("Delete snippet", f"Delete the snippet {snippet.name}?",
                                    buttons=("Delete", "Cancel"), default="Cancel"):
            return False
        if not self._write(lambda current: snippets.removed(current, snippet.name)):
            return False
        if self._loaded_name.casefold() == snippet.name.casefold():
            self._loaded_name = ""
        self.report("info", f"Deleted snippet {snippet.name}")
        return True

    def _write(self, change: Callable[..., Any]) -> bool:
        path = snippets.path_of()
        try:
            updated = snippets.update(change, path)
        except LibraryReadOnly as exc:
            self._library = None            # read again: the file's own reason is shown
            self.snippets()
            self.report("warning", str(exc))
            self.library_changed.emit()
            return False
        except OSError as exc:
            self.report("warning", NOT_SAVED.format(error=exc))
            return False
        if updated is None:
            return False
        try:
            self._library, self._signature = updated, snippets.signature(path)
        except OSError:
            self._library, self._signature = updated, _UNREAD
        self.library_changed.emit()
        return True

    # -- batch -----------------------------------------------------------------------------------

    def _batch_code(self, source: str | tuple[str, str]) -> tuple[str | None, str]:
        """(code, source name) for the batch's source identity, (kind, name)
        (Ruling R17: never a caption); code is None for a snippet that is not
        in the library."""
        kind, name = batch.source_identity(source)
        if kind == "console":
            return self.console_text, batch.CONSOLE_TEXT
        snippet = self.snippets().get(name)
        return (None, name) if snippet is None else (snippet.code, snippet.name)

    def batch_inputs(self, maps: list[Path] | tuple, source: str | tuple[str, str],
                     output: Path | str | None, overwrite: bool) -> batch.BatchInputs:
        """Every input a run uses, taken now (before any confirmation): the
        library is read once, here."""
        code, name = self._batch_code(source)
        doc = self.session.map_document
        path = getattr(doc, "path", None)
        return batch.BatchInputs(
            maps=tuple(Path(m).resolve() for m in maps), code=code or "", source_name=name,
            output=None if output in (None, "") else Path(output).resolve(), overwrite=bool(overwrite),
            open_map=None if path is None else Path(path).resolve(), limit_s=self.time_limit(),
            provider=batch.provider_parts(self.hub.objects.provider), missing=code is None)

    @staticmethod
    def _refusal(inputs: BatchInputs) -> str:
        """The whole-run refusal, from the captured inputs alone (Ruling R10 a)."""
        if inputs.missing and inputs.maps:
            return NO_SNIPPET.format(name=inputs.source_name)
        return batch.inputs_refusal(inputs)

    def batch_refusal(self, maps: tuple, source: tuple[str, str], output: Path | str | None,
                      overwrite: bool) -> str:
        """The whole-run refusal ("" when Run may start)."""
        return self._refusal(self.batch_inputs(maps, source, output, overwrite))

    def batch_targets(self, maps: tuple[Path, ...], source: tuple[str, str], output: str | None,
                      overwrite: bool) -> tuple:
        """The planned targets (the dialog's preview before Run)."""
        return batch.plan_targets(self.batch_inputs(maps, source, output, overwrite))

    def start_batch(self, maps: list[Path] | tuple[Path, ...], source: tuple[str, str],
                    output: Path | str | None, overwrite: bool) -> bool:
        inputs = self.batch_inputs(maps, source, output, overwrite)      # before the confirmation
        refusal = self._refusal(inputs)
        if refusal:
            self.report("warning", refusal)
            return False
        if inputs.overwrite:
            count = sum(1 for target in batch.plan_targets(inputs) if not target.refusal)
            if not self.prompts.confirm("Batch run", OVERWRITE.format(n=count), default="No"):
                return False
        old = self._job
        self._retired = [job for job in self._retired if job.alive()]
        if old is not None:
            old.cancel()        # its late rows are dropped: only _job's are read
            self._retired.append(old)
        # Ruling R10 b: replaced at once (its rows cleared), but the new
        # job stops the old one (killed after the grace period) before its
        # first map.
        self._job = batch.BatchJob(inputs, run=self.batch_run, after=old)   # a worker process (Q5)
        self._rows_seen = 0
        self.batch_changed.emit()
        self.batch_progress.emit(0, len(inputs.maps))
        self._poll_timer.start()
        self._job.start()
        return True

    def cancel_batch(self) -> bool:
        if not self.batch_running():
            return False
        job = self._job
        if job.progress.cancelled():
            return False        # already cancelling: one reaper per job
        job.cancel()
        from ..ui.timers import call_later
        call_later(int(batch.STOP_GRACE_S * 1000), self, self._reap_cancelled, job)
        self.report("info", "Batch cancelling")
        return True

    def _reap_cancelled(self, job) -> None:
        """Ruling R13: STOP_GRACE_S after a Cancel, a cancelled job whose
        worker is still alive (a snippet inside a C call, a map still
        opening) is killed, unless the worker reports a save: then this runs
        again after POLL_MS, and the kill comes once the save has ended (no
        temp or .part file is left). The kill does not wait for the process
        (the job's own thread reaps it and marks its unfinished maps "not
        run"; the poll timer then reports the end). A job no longer current
        or retired, or already ended, is left alone."""
        if not job.alive() or (job is not self._job and job not in self._retired):
            return
        if not job.kill(unless_saving=True):
            from ..ui.timers import call_later
            call_later(POLL_MS, self, self._reap_cancelled, job)

    def batch_rows(self) -> tuple:
        """The current job's rows (() before any run)."""
        return () if self._job is None else self._job.rows()

    def batch_maps(self) -> tuple:
        """The current job's maps in run order (() before any run): the
        dialog names the rows not yet run from them."""
        return () if self._job is None else self._job.inputs.maps

    def batch_running(self) -> bool:
        return self._job is not None and not self._job.finished

    def _poll_batch(self) -> None:
        job = self._job
        if job is None:
            self._poll_timer.stop()
            self.batch_progress.emit(0, 0)
            return
        finished = job.finished         # read first: rows read after it are complete
        rows = job.rows()
        self.batch_progress.emit(len(rows), job.progress.total)
        if len(rows) != self._rows_seen:
            self._rows_seen = len(rows)
            self.batch_changed.emit()
        if finished:
            self._poll_timer.stop()
            if self._reported is job:
                return
            self._reported = job        # once, on the finishing transition (Ruling R10 c)
            self.report("info", batch_summary(rows))

    def stop_runs(self) -> None:
        """The window is closing: cancel the current job and every replaced
        one still alive, give them one shared grace period, then kill and
        reap the worker processes that did not stop (``BatchJob.stop``), so
        no worker outlives the window. Bounded by STOP_GRACE_S (shared by
        every job) plus up to 2 x KILL_WAIT_S for each job, the jobs stopped
        one after another."""
        self._poll_timer.stop()
        jobs = [job for job in (*self._retired, self._job) if job is not None]
        self._retired = []
        for job in jobs:
            job.cancel()
        deadline = time.monotonic() + batch.STOP_GRACE_S
        for job in jobs:
            job.stop(deadline - time.monotonic())

    # -- commands ----------------------------------------------------------------------------------

    def open_console(self) -> ConsolePanel | None:
        show = getattr(self.host, "show_console", None)
        return show() if callable(show) else None

    def open_batch(self) -> BatchDialog | None:
        opener = getattr(self.host, "batch_dialog", None)
        return opener() if callable(opener) else None
