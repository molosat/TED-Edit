"""Erosion and auto-paint (Phase 8 X10, M10 Decision 5): one controller owns
each generator kind's lifecycle.

Preview on starts a background job (``generators.erosion_job`` or
``paint_job``) over a read-only snapshot taken here, on the GUI thread. The
preview it delivers is shown only when it is the kind's latest request, for
the current map and exactly the current inputs (``_inputs`` delegates identity
and revision capture to ``generators.make_job_inputs``); a late, cancelled or
failed delivery shows nothing. Any change to the inputs (the map's own notifications, so the first stamp of a
stroke, a parameter, rule, seed, scope, mask filter or the pending polygon)
clears a shown preview at once and, while Preview is on, schedules one
recompute after DEBOUNCE_MS; the debounce waits while a stroke is open or the
scope polygon's lasso is being drawn. Apply commits the shown preview's own
arrays through the existing writes (``apply_shape``, ``_apply_plane``) as
one undo entry; a refusal changes nothing. A preview is view state: ending
it (Esc while a preview is shown, Cancel, a map or shell switch, the window
closed) never touches the document."""

from __future__ import annotations

import json
from dataclasses import asdict
from functools import partial
from typing import TYPE_CHECKING, Any
from collections.abc import Callable

import numpy as np
from PySide6.QtCore import SIGNAL, QTimer, Signal

from .. import erosion, generators, kernel, paint_rules
from ..paint_rules import PaintRule
from ..progress import Cancelled, Progress
from .base import ToolController
from .overlays import _image
from .requests import Request
from .schema import Applicability, Command

if TYPE_CHECKING:
    from . import Controllers
    from ..cinematic import CinematicDocument
    from ..document import MapDocument
    from ..erosion import ErosionParams
    from ..generators import ErosionPreview, JobInputs, PaintPreview, Snapshot
    from ..replay import ReplayDocument
    from ..ui.generator_windows import AutoPaintWindow, ErosionWindow
    from PySide6.QtCore import QSettings
    from PySide6.QtGui import QImage

KINDS = ("erosion", "autopaint")
LABELS = {"erosion": "Erosion", "autopaint": "Auto-paint"}
WHOLE_MAP = "Whole map"
SCOPES = {"erosion": (WHOLE_MAP, "Plateau polygon"), "autopaint": (WHOLE_MAP, "Fill texture polygon")}
DEBOUNCE_MS = 300
PROGRESS_MS = 100
SETTINGS_KEY = "generators/erosion"

OPEN_MAP = "Open an editable land map"
LAND_ONLY = "Erosion and auto-paint are for editable land maps"
NO_POLYGON = {"erosion": "Draw a Plateau with at least three corners first",
              "autopaint": "Draw a Fill texture polygon with at least three corners first"}
NO_LAYERS = "This map has no texture layers"
NO_RULES = "Add a rule first"
NO_PREVIEW = "No current preview: turn Preview on and wait for it"
STALE = "The map changed since the preview; it is being recomputed"
STROKE = "Finish the stroke first"
UNREADABLE_SETTINGS = "The saved erosion settings could not be read; using the defaults"
_UNSET = object()        # no job launched since Preview went on


def _editable_land(doc: MapDocument | None) -> bool:
    return (doc is not None and getattr(doc, "kind", None) == "land" and doc.heights is not None
            and bool(doc.editable))


def _available(c: GeneratorController) -> Applicability:
    ok = _editable_land(c.session.map_document)
    return Applicability.when(ok, LAND_ONLY, None if ok else LAND_ONLY)


def _run(job: Callable[..., Any], snapshot: Snapshot, inputs: JobInputs, progress: Progress,
         ) -> Cancelled | tuple[ErosionPreview | PaintPreview, QImage]:
    """The worker: the whole preview and its 2D image, or the exception the
    job raised (``Cancelled`` included), delivered as the failure."""
    try:
        preview = job(snapshot, inputs, progress)
        return preview, _image(preview.rgba)
    except Exception as exc:      # delivered as a failure with its reason
        return exc


def params_text(params: erosion.ErosionParams) -> str:
    return json.dumps(asdict(params), sort_keys=True)


def params_from_text(text: str) -> erosion.ErosionParams | None:
    """The stored parameters read strictly: None unless ``text`` is a JSON
    object with exactly the parameter keys (a missing or unknown key is a
    TypeError) and values ``erosion.refusal`` accepts."""
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    try:
        params = erosion.ErosionParams(**data)
    except TypeError:
        return None
    return None if erosion.refusal(params) else params


class GeneratorController(ToolController):
    id = "generators"
    title = "Generators"
    attribute = "generators"
    rail = None

    KINDS = KINDS
    DEBOUNCE_MS = DEBOUNCE_MS
    PROGRESS_MS = PROGRESS_MS
    SCOPES = SCOPES
    LABELS = LABELS

    preview_changed = Signal(str)            # the kind
    progress_changed = Signal(str, int, int)     # kind, done, total; (0, 0) when idle
    state_changed = Signal(str)              # the kind
    library_changed = Signal()
    refusal_changed = Signal(str)            # the kind: refusal(kind) moved (Preview on or off)

    COMMANDS = (
        Command("generators.erosion", "Erosion...", "open_erosion", availability=_available,
                target_document="none",
                tooltip="Erode the terrain (thermal or hydraulic) over the whole map or a Plateau polygon, "
                        "previewed before Apply"),
        Command("generators.autopaint", "Auto-paint...", "open_autopaint", availability=_available,
                target_document="none",
                tooltip="Paint texture slots by height, slope and mask rules over the whole map or a Fill "
                        "texture polygon, previewed before Apply"),
    )

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self._on = dict.fromkeys(KINDS, False)
        self._shown = dict.fromkeys(KINDS)
        self._images = dict.fromkeys(KINDS)
        self._requests = dict.fromkeys(KINDS)        # the latest Request, held until delivered
        self._progress = dict.fromkeys(KINDS)
        self._launched = dict.fromkeys(KINDS, _UNSET)    # the inputs the latest start read
        self._reported = dict.fromkeys(KINDS)        # (text, inputs) last reported
        self._states = dict.fromkeys(KINDS, "idle")
        self._sent = dict.fromkeys(KINDS, (0, 0))    # the progress last emitted
        self._reasons = dict.fromkeys(KINDS)         # refusal(kind) as last checked (None: unknown)
        self._failures = dict.fromkeys(KINDS, "")    # why the latest start or delivery failed
        self._unchecked = set()                      # kinds whose refusal check waits for the stroke's close
        self._layer_names = None                     # the watched map's slot names as last heard
        self._serial = 0
        self._timers = {}
        for kind, slot in (("erosion", self._erosion_debounced), ("autopaint", self._autopaint_debounced)):
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.setInterval(DEBOUNCE_MS)
            timer.timeout.connect(slot)
            self._timers[kind] = timer
        self._progress_timer = QTimer(self)
        self._progress_timer.setInterval(PROGRESS_MS)
        self._progress_timer.timeout.connect(self._poll_progress)
        self._scopes = {kind: WHOLE_MAP for kind in KINDS}
        self._rules: tuple = ()
        self._seed = 1
        self._loaded_name = ""
        self._library = None
        self._library_messages = ()
        self._settings_message = ""
        self._erosion = self._read_erosion()
        self._watched_map = None
        self._map_listener = self._map_notified

    def attached(self) -> None:
        hub = self.hub
        hub.height.changed.connect(self._height_changed)
        hub.texture.changed.connect(self._texture_changed)
        hub.session_controller.changed.connect(self._session_changed)
        hub.shape.preview_changed.connect(self._polygon_changed)
        self.session.document_replaced.connect(self._replaced)
        self.session.history_changed.connect(self._history_changed)
        self._watch_map(self.session.map_document)
        if self._settings_message:
            from ..ui.timers import call_later
            call_later(0, self, self._announce_settings)

    # -- parameters ------------------------------------------------------------------

    def _qsettings(self) -> QSettings | None:
        return getattr(self.host, "settings", None)

    def _read_erosion(self) -> ErosionParams:
        settings = self._qsettings()
        if settings is None:
            return erosion.DEFAULTS
        text = settings.value(SETTINGS_KEY)
        if text is None:
            return erosion.DEFAULTS
        params = params_from_text(text) if isinstance(text, str) else None
        if params is None:
            self._settings_message = UNREADABLE_SETTINGS
            return erosion.DEFAULTS
        return params

    def _announce_settings(self) -> None:
        message, self._settings_message = self._settings_message, ""
        if message:
            self.report("warning", message)

    def erosion_params(self) -> erosion.ErosionParams:
        return self._erosion

    def set_erosion_params(self, params: ErosionParams) -> bool:
        if not isinstance(params, erosion.ErosionParams):
            self.report("warning", "Erosion: not a set of erosion parameters")
            return False
        reason = erosion.refusal(params)
        if reason:
            self.report("warning", f"Erosion: {reason}")
            return False
        if params == self._erosion:
            return True
        self._erosion = params
        settings = self._qsettings()
        if settings is not None:
            settings.setValue(SETTINGS_KEY, params_text(params))
        self.state_changed.emit("erosion")
        self._refresh("erosion")
        return True

    def paint_rules(self) -> tuple:
        return self._rules

    def set_paint_rules(self, rules: list | tuple) -> bool:
        """Session-only (saved through the rule-set library). A rule that
        cannot run is kept and refused by ``refusal`` with its reason."""
        rules = tuple(rules)
        if not all(isinstance(rule, PaintRule) for rule in rules):
            self.report("warning", "Auto-paint: not a list of rules")
            return False
        if rules == self._rules and all(a is b for a, b in zip(rules, self._rules)):
            return True
        self._rules = rules
        self.state_changed.emit("autopaint")
        self._refresh("autopaint")
        return True

    def paint_seed(self) -> int:
        return self._seed

    def set_paint_seed(self, seed: int) -> bool:
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= paint_rules.MAX_SEED:
            self.report("warning", f"Seed must be a whole number between 0 and {paint_rules.MAX_SEED}")
            return False
        if seed == self._seed:
            return True
        self._seed = seed
        self.state_changed.emit("autopaint")
        self._refresh("autopaint")
        return True

    def reroll_seed(self) -> bool:
        from .spline_tool import reroll
        return self.set_paint_seed(reroll(self._seed))

    def scope(self, kind: str) -> str:
        return self._scopes[kind]

    def set_scope(self, kind: str, scope: str) -> bool:
        if scope not in SCOPES[kind]:
            self.report("warning", f"{LABELS[kind]}: the scope must be one of {', '.join(SCOPES[kind])}")
            return False
        if scope == self._scopes[kind]:
            return True
        self._scopes[kind] = scope
        self.state_changed.emit(kind)
        self._refresh(kind)
        return True

    # -- inputs and refusals -----------------------------------------------------------

    def _polygon(self, kind: str) -> tuple[tuple[float, float], ...] | None:
        if kind == "erosion":
            return self.hub.height.pending_plateau()
        return self.hub.texture.pending_polygon()

    def _inputs(self, kind: str) -> generators.JobInputs | None:
        """Exactly what ``kind``'s job reads besides the snapshot; None
        without an editable land map, or under a polygon scope with no
        pending polygon. The launch, the delivery check, the invalidation
        and Apply all call this; the Qt-free factory captures document
        identity and revision."""
        doc = self.session.map_document
        if not _editable_land(doc):
            return None
        scope = self._scopes[kind]
        polygon = None
        if scope != WHOLE_MAP:
            polygon = self._polygon(kind)
            if polygon is None:
                return None
        if kind == "erosion":
            filters, params = self.hub.height.filters(), self._erosion
        else:
            filters, params = self.hub.texture.filters(), (self._rules, self._seed)
        return generators.make_job_inputs(doc, kind, scope, polygon, filters, params)

    def _locked_slots(self, doc: MapDocument) -> frozenset:
        # A lock holds whether or not the slot has a texture name.
        names = doc.layer_names or ()
        return frozenset(slot for slot in range(len(names)) if self.hub.texture.locked(slot))

    def refusal(self, kind: str) -> str:
        """Why Preview and Apply are unavailable for ``kind`` ("" when they are)."""
        doc = self.session.map_document
        if not _editable_land(doc):
            return OPEN_MAP
        if self._inputs(kind) is None:
            return NO_POLYGON[kind]
        if kind == "erosion":
            return erosion.refusal(self._erosion)
        if doc.layers is None:
            return NO_LAYERS
        if not self._rules:
            return NO_RULES
        for number, rule in enumerate(self._rules, 1):
            reason = paint_rules.rule_refusal(rule)
            if reason:
                return f"Rule {number}: {reason}"
        try:
            paint_rules.resolve(self._rules, tuple(doc.layer_names or ()), self._locked_slots(doc))
        except paint_rules.RuleRefusal as exc:
            return str(exc)
        return ""

    # -- state -----------------------------------------------------------------------

    def preview_on(self, kind: str) -> bool:
        return self._on[kind]

    def preview(self, kind: str) -> ErosionPreview | PaintPreview | None:
        """The shown preview of ``kind`` (current for its inputs), else None."""
        return self._shown[kind]

    def image(self, kind: str) -> QImage | None:
        """The shown preview's 2D tint image (built on the worker), else None."""
        return self._images[kind]

    def state(self, kind: str) -> str:
        return self._states[kind]

    def failure(self, kind: str) -> str:
        """Why ``kind``'s latest start or delivery failed while its state is
        "failed", else ""."""
        return self._failures[kind]

    def _set_state(self, kind: str, state: str, failure: str = "") -> None:
        """One of "idle", "running", "done" and "failed" (with its reason:
        the one owner of ``failure``); the windows reread."""
        self._states[kind] = state
        self._failures[kind] = failure if state == "failed" else ""
        self.state_changed.emit(kind)

    def _clear(self, kind: str) -> None:
        had = self._shown[kind] is not None or self._images[kind] is not None
        self._shown[kind] = self._images[kind] = None
        if had:
            self.preview_changed.emit(kind)

    def _drop_request(self, kind: str) -> None:
        """Stop the running job (at its next iteration) and forget its request."""
        progress, self._progress[kind] = self._progress[kind], None
        if progress is not None:
            progress.cancel()
        self._requests[kind] = None

    def _report_once(self, kind: str, level: str, text: str, inputs: JobInputs | None) -> None:
        if self._reported[kind] == (text, inputs):
            return
        self._reported[kind] = (text, inputs)
        self.report(level, text)

    # -- the lifecycle ---------------------------------------------------------------

    def set_preview(self, kind: str, on: bool) -> bool:
        """On: start the job at once (no debounce), or report the refusal
        and stay off. Off: clear the shown preview, cancel the job and stop
        the debounce."""
        if not on:
            self._end(kind)
            return True
        reason = self.refusal(kind)
        if reason:
            self.report("warning", f"{LABELS[kind]}: {reason}")
            return False
        if self._on[kind] and (self._shown[kind] is not None or self._requests[kind] is not None):
            self._recheck(kind)
            return True
        self._on[kind] = True
        if self._busy():
            # A stroke or the scope's lasso is open: the debounce waits for its end.
            self._launched[kind] = _UNSET
            self._clear(kind)
            self._set_state(kind, "idle")
            self._timers[kind].start()
            return True
        return self._start(kind)

    def _recheck(self, kind: str) -> bool:
        """True when the shown preview is current. Otherwise its inputs
        moved without a notification reaching this controller (a
        ``redeliver`` moves the revision): invalidate now, so it is cleared
        and one recompute is debounced."""
        shown = self._shown[kind]
        if shown is None or shown.inputs == self._inputs(kind):
            return True
        self._launched[kind] = _UNSET
        self._refresh(kind)
        return False

    def _end(self, kind: str) -> bool:
        """Preview off: view state only, never a document change."""
        was = self._on[kind] or self._requests[kind] is not None or self._shown[kind] is not None
        self._on[kind] = False
        self._timers[kind].stop()
        self._drop_request(kind)
        self._launched[kind] = _UNSET
        self._clear(kind)
        self._set_state(kind, "idle")
        self._poll_progress()
        return was

    def _check_refusal(self, kind: str) -> None:
        """The one owner of "what moves Preview's availability": every
        trigger (and every setter) runs through ``_refresh``, which calls
        this first, Preview on or off. ``refusal_changed`` is emitted only
        when the reason text differs from the last one checked, so a stroke
        stamp that leaves it unchanged emits nothing. ``refusal`` reads no
        array: the map's flags, the pending polygon's corners, the family's
        filters, the parameters and, for auto-paint, the rules, the slot
        names and their locks (the lock read can parse the map).

        Two cases skip the check. While a stroke is open it waits for the
        stroke's close (``_history_changed``: history notifies at every
        close). With nothing following ``refusal_changed`` (no window open)
        and every Preview off, nobody reads it: the last reason is
        forgotten until a reader connects (``prime_refusals``)."""
        doc = self.session.map_document
        if doc is not None and doc.history.stroke is not None:
            self._unchecked.add(kind)
            return
        self._unchecked.discard(kind)
        if not any(self._on.values()) and not self.receivers(SIGNAL("refusal_changed(QString)")):
            self._reasons[kind] = None
            return
        reason = self.refusal(kind)
        if reason != self._reasons[kind]:
            self._reasons[kind] = reason
            self.refusal_changed.emit(kind)

    def prime_refusals(self) -> None:
        """A reader of ``refusal_changed`` connected (a window opening calls
        this): the reasons forgotten while nobody read them are checked
        again, quietly (the reader reads ``refusal`` itself as it opens). Not
        a ``connectNotify`` override: PySide then keeps the windows alive.
        Inside an open stroke they are marked unchecked: the stroke's close
        checks them."""
        doc = self.session.map_document
        in_stroke = doc is not None and doc.history.stroke is not None
        for kind in KINDS:
            if self._reasons[kind] is None:
                if in_stroke:
                    self._unchecked.add(kind)
                else:
                    self._reasons[kind] = self.refusal(kind)

    def _refresh(self, kind: str) -> None:
        """The one invalidation: when the inputs moved past the latest
        launch, clear the shown preview at once, cancel and drop the running
        job and, while Preview is on, debounce one recompute."""
        self._check_refusal(kind)
        if not self._on[kind]:
            return
        current = self._inputs(kind)
        launched = self._launched[kind]
        if launched is not _UNSET and launched == current:
            return
        self._launched[kind] = _UNSET
        self._clear(kind)
        if self._requests[kind] is not None or self._states[kind] == "failed":
            self._drop_request(kind)
            self._set_state(kind, "idle")       # a failure was for the old inputs
        self._reported[kind] = None
        self._timers[kind].start()

    def _erosion_debounced(self) -> None:
        self._debounced("erosion")

    def _autopaint_debounced(self) -> None:
        self._debounced("autopaint")

    def _busy(self) -> bool:
        """A stroke is open or the scope polygon's lasso is being drawn."""
        doc = self.session.map_document
        return (doc is not None and doc.history.stroke is not None) or bool(self.hub.shape.lasso)

    def _debounced(self, kind: str) -> None:
        if self._busy():
            self._timers[kind].start()       # wait for the stroke's release or the lasso's end
            return
        if self._on[kind]:
            self._start(kind)

    def _start(self, kind: str) -> bool:
        self._timers[kind].stop()
        self._drop_request(kind)
        inputs = self._inputs(kind)
        self._launched[kind] = inputs
        reason = self.refusal(kind)
        if reason:
            self._clear(kind)
            self._report_once(kind, "warning", f"{LABELS[kind]}: {reason}", inputs)
            self._set_state(kind, "failed", reason)
            return False
        doc = self.session.map_document
        snapshot = generators.take_snapshot(doc, self._locked_slots(doc))
        if kind == "erosion":
            job, total = generators.erosion_job, self._erosion.iterations
        else:
            job, total = generators.paint_job, len(self._rules)
        progress = Progress(total)
        self._serial += 1
        handler = self._erosion_delivered if kind == "erosion" else self._autopaint_delivered
        request = Request(handler, self._serial, doc, inputs)
        self._requests[kind], self._progress[kind] = request, progress
        self._clear(kind)
        self._set_state(kind, "running")
        operation = partial(_run, job, snapshot, inputs, progress)
        runner = getattr(self.host, "run_background", None)
        if callable(runner):
            if not self._progress_timer.isActive():
                self._progress_timer.start()
            runner(f"generators.{kind}", operation, request.deliver)
        else:
            request.deliver(operation())
        return True

    def _erosion_delivered(self, result: RuntimeError | Cancelled | tuple[ErosionPreview, QImage],
                           request: Request) -> bool:
        return self._delivered("erosion", result, request)

    def _autopaint_delivered(self, result: RuntimeError | Cancelled | tuple[PaintPreview, QImage],
                             request: Request) -> bool:
        return self._delivered("autopaint", result, request)

    def _delivered(self, kind: str, result: RuntimeError | Cancelled | tuple[ErosionPreview | PaintPreview, QImage],
                   request: Request) -> bool:
        if request is not self._requests[kind]:
            return False                      # stale: an older request, or the job was ended
        self._requests[kind] = self._progress[kind] = None
        self._poll_progress()
        doc = self.session.map_document
        if request.document is not doc:
            self._set_state(kind, "idle")
            return False
        if isinstance(result, Cancelled):
            self._set_state(kind, "idle")
            return False
        if self._busy():
            # A stroke or a lasso began after the request: its result may be
            # stale already. Wait for its end.
            self._set_state(kind, "idle")
            self._timers[kind].start()
            return False
        current = self._inputs(kind)
        if request.inputs != current:
            # The inputs moved without this controller hearing (a redeliver
            # moves the revision): never shown, recomputed.
            self._launched[kind] = _UNSET
            self._set_state(kind, "idle")
            if self._on[kind]:
                self._timers[kind].start()
            return False
        if isinstance(result, Exception):
            message = kernel.error_message(result)
        else:
            try:
                preview, image = result
            except (TypeError, ValueError):
                preview, image = None, None
            message = generators.preview_mismatch(kind, preview, doc)
            if not message and preview.inputs != current:
                message = "the result is for other inputs"
        if message:
            self._clear(kind)
            self._set_state(kind, "failed", message)
            self._report_once(kind, "error", f"{LABELS[kind]} preview failed: {message}", request.inputs)
            return False
        self._shown[kind], self._images[kind] = preview, image
        self._set_state(kind, "done")
        self.preview_changed.emit(kind)
        self.report("info", preview.summary)
        return True

    def _poll_progress(self) -> None:
        """Emit each kind's progress while its job runs, (0, 0) once when it
        is idle; stop when nothing runs."""
        running = False
        for kind in KINDS:
            progress = self._progress[kind]
            value = (progress.done, progress.total) if progress is not None else (0, 0)
            running = running or progress is not None
            if progress is not None or self._sent[kind] != value:
                self._sent[kind] = value
                self.progress_changed.emit(kind, *value)
        if not running:
            self._progress_timer.stop()

    def cancel(self, kind: str) -> bool:
        """Stop the job, turn Preview off and clear; the document is untouched."""
        had = self._end(kind)
        self.report("info", f"{LABELS[kind]} cancelled")
        return had

    def apply(self, kind: str) -> bool:
        """Commit the shown preview's own arrays as one undo entry, or
        refuse with nothing changed."""
        preview = self._shown[kind]
        if not self._on[kind] or preview is None:
            return self._refuse(kind, NO_PREVIEW)
        doc = self.session.map_document
        if not self._recheck(kind):
            return self._refuse(kind, STALE)
        if doc.history.stroke is not None:
            return self._refuse(kind, STROKE)
        reason = self.refusal(kind) or generators.preview_mismatch(kind, preview, doc)
        if reason:
            return self._refuse(kind, reason)
        if not preview.changed:
            return self._refuse(kind, preview.summary)
        hub = self.hub
        hub.end_stroke()
        height, width = doc.heights.shape
        rows, cols = slice(0, height), slice(0, width)
        label = LABELS[kind]
        try:
            if kind == "erosion":
                vertices = int(np.count_nonzero(doc.heights != preview.heights))
                if preview.passability is not None:
                    vertices += int(np.count_nonzero(doc.passability != preview.passability))
                # The views redraw the planes it writes (as a Ramp or Plateau commit).
                hub.pending_window = ((rows, cols), ("heights", "passability") if preview.passability is not None
                                      else "heights")
                total = generators.apply_preview(doc, preview, label=label)
                message = f"Erosion applied: {preview.changed:,} vertices, {total - vertices} objects reseated"
            else:
                hub.pending_window = (None, "layers")
                generators.apply_preview(doc, preview, label=label)
                message = f"Auto-paint applied: {preview.changed:,} vertices"
        except Exception as exc:
            self.report("error", f"{label} refused: {kernel.error_message(exc)}")
            return False
        finally:
            hub.pending_window = None
        self._end(kind)
        self.report("info", message)
        return True

    def _refuse(self, kind: str, reason: str) -> bool:
        self.report("warning", f"{LABELS[kind]}: {reason}")
        return False

    # -- ends --------------------------------------------------------------------------

    def escape(self) -> bool:
        """Esc: only while some kind's preview is shown, Preview off for
        every kind with Preview on, and True (the key is consumed). With
        nothing shown (mid-stroke, mid-lasso, a job running or failed, the
        debounce waiting) nothing happens and False lets Esc reach its other
        behaviours (ending a lasso, cancelling a pending Plateau)."""
        if all(self._shown[kind] is None for kind in KINDS):
            return False
        for kind in KINDS:
            if self._on[kind]:
                self._end(kind)
        return True

    def close_transients(self) -> None:
        super().close_transients()
        for kind in KINDS:
            if self._on[kind]:
                self._end(kind)
                self.report("info", f"{LABELS[kind]} preview ended (interface switch)")

    def window_closed(self, kind: str) -> None:
        """The generator window closed (verification criteria calls this from its release):
        Preview off and the job cancelled."""
        self._end(kind)

    def stop_runs(self) -> None:
        """The main window is closing: every job stops at its next
        iteration, quietly (nothing is delivered or reported)."""
        for kind in KINDS:
            self._timers[kind].stop()
            self._drop_request(kind)
        self._progress_timer.stop()

    def _replaced(self, kind: str, _document: CinematicDocument | MapDocument | ReplayDocument | None) -> None:
        if kind != "map":
            return
        for generator in KINDS:
            self._end(generator)
            self._reported[generator] = None
            self._check_refusal(generator)
        self._watch_map(self.session.map_document)
        self.availability_changed.emit()

    # -- triggers --------------------------------------------------------------------

    def _watch_map(self, document: MapDocument | None) -> None:
        """Listen to ``document``'s own notifications (and stop listening to
        the previous map's): the session holds a stroke's stamps back until
        release, but a shown preview must go at the first one."""
        old = self._watched_map
        if old is document:
            return
        callbacks = getattr(old, "callbacks", None)
        if callbacks is not None and self._map_listener in callbacks:
            callbacks.remove(self._map_listener)
        self._watched_map = None
        callbacks = getattr(document, "callbacks", None)
        if callbacks is not None:
            callbacks.append(self._map_listener)
            self._watched_map = document
        self._layer_names = tuple(getattr(document, "layer_names", None) or ())

    def _map_notified(self, document: MapDocument) -> None:
        """Every notification moves the revision, so both kinds' inputs. A
        change of the slot names (Layer materials) is told to the windows
        even when the refusal stays the same: their slot lists follow it."""
        if document is not self.session.map_document:
            return
        for kind in KINDS:
            self._refresh(kind)
        names = tuple(document.layer_names or ())
        if names != self._layer_names:
            self._layer_names = names
            self.state_changed.emit("autopaint")

    def _history_changed(self, kind: str, _document: MapDocument) -> None:
        """History notifies at every stroke close (a stroke that changed
        nothing included): the refusal checks the stroke held back run now."""
        doc = self.session.map_document
        if kind != "map" or not self._unchecked or doc is None or doc.history.stroke is not None:
            return
        for generator in KINDS:
            if generator in self._unchecked:
                self._check_refusal(generator)

    def _height_changed(self, _name: str) -> None:
        self._refresh("erosion")           # the height family's mask filters

    def _texture_changed(self, _name: str) -> None:
        self._refresh("autopaint")         # the texture family's mask filters (and its polygon mode)

    def _session_changed(self, name: str) -> None:
        if name == "tool":
            for kind in KINDS:
                self._refresh(kind)

    def _polygon_changed(self) -> None:
        for kind in KINDS:
            self._refresh(kind)

    # -- commands ----------------------------------------------------------------------

    def open_erosion(self) -> ErosionWindow:
        return self._open("erosion")

    def open_autopaint(self) -> AutoPaintWindow:
        return self._open("autopaint")

    def _open(self, kind: str) -> AutoPaintWindow | ErosionWindow | None:
        opener = getattr(self.host, "generator_window", None)
        return opener(kind) if callable(opener) else None

    # -- rule sets (Decision 6) ----------------------------------------------------------

    def rule_sets(self) -> paint_rules.Library:
        """The rule-set library as last read (never read here)."""
        return self._library if self._library is not None else paint_rules.Library()

    def load_library(self) -> None:
        """Read the library file (at idle, never inside a widget change)."""
        before = self.rule_sets()
        self._library, messages = paint_rules.load()
        if messages != self._library_messages:
            self._library_messages = messages
            for message in messages:
                self.report("warning", message)
        if self.rule_sets() != before:
            self.library_changed.emit()

    def _write(self, change: Callable[..., Any]) -> bool:
        try:
            updated = paint_rules.update(change)
        except paint_rules.LibraryReadOnly as exc:
            self._library, _ = paint_rules.load()
            self.report("warning", str(exc))
            self.library_changed.emit()
            return False
        except OSError as exc:
            self.report("warning", f"The rule-set library was not saved: {exc}")
            return False
        if updated is None:
            return False
        self._library = updated
        self.library_changed.emit()
        return True

    def save_rule_set(self) -> bool:
        """Save the rules and the seed under a name asked with ``prompts.text``."""
        rules, seed = self._rules, self._seed          # taken before the prompt
        for number, rule in enumerate(rules, 1):
            reason = paint_rules.rule_refusal(rule)
            if reason:
                return self._refuse("autopaint", f"Rule {number}: {reason}")
        library = self.rule_sets()
        if not library.writable:
            return self._refuse("autopaint", library.reason)
        name = self.prompts.text("Save rule set", "Name", self._loaded_name)
        if name is None or not name.strip():
            return False
        name = name.strip()
        rule_set = paint_rules.capture(name, rules, seed)
        if not self._write(lambda current: paint_rules.upsert(current, rule_set)):
            return False
        self._loaded_name = name
        self.report("info", f"Saved rule set {name}")
        return True

    def load_rule_set(self, name: str) -> bool:
        """Set the rules and the seed from the named set (the loaded rule
        objects themselves, so their unknown keys survive a re-save)."""
        rule_set = self.rule_sets().get(name)
        if rule_set is None:
            return self._refuse("autopaint", f"No rule set named {name}")
        self._loaded_name = rule_set.name
        changed = rule_set.seed != self._seed or not (len(rule_set.rules) == len(self._rules) and all(
            a is b for a, b in zip(rule_set.rules, self._rules)))
        self._rules, self._seed = rule_set.rules, rule_set.seed
        if changed:
            self.state_changed.emit("autopaint")
            self._refresh("autopaint")
        self.report("info", f"Loaded rule set {rule_set.name}")
        return True

    def delete_rule_set(self, name: str) -> bool:
        library = self.rule_sets()
        rule_set = library.get(name)
        if rule_set is None:
            return self._refuse("autopaint", f"No rule set named {name}")
        if not library.writable:
            return self._refuse("autopaint", library.reason)
        if not self.prompts.confirm("Delete rule set", f"Delete the rule set {rule_set.name}?",
                                    buttons=("Delete", "Cancel"), default="Cancel"):
            return False
        if not self._write(lambda current: paint_rules.removed(current, rule_set.name)):
            return False
        if self._loaded_name.casefold() == rule_set.name.casefold():
            self._loaded_name = ""
        self.report("info", f"Deleted rule set {rule_set.name}")
        return True
