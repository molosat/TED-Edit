"""The Gameplay panel's state (Phase 7 W6): the marker report and the
balance report.

The marker report is computed on demand from the current map and catalogue
and kept until either changes: a map edit (including Undo, Redo and settings
edits), a replaced map or a new catalogue. ``report_stale`` tells the
panels, which read it again at idle while they are shown and catch up when
shown.

The balance report runs as a background task (the host's run_background;
synchronously on a hub without one). Its inputs are prepared on the GUI
thread first (the marker report, copies of the passability plane and the
occupied cells), once the host has the map's obstacle footprints. A run is
cancellable. Its inputs (the map and its edit count, the catalogue, the
class and the footprints) are captured when it starts: a report whose
inputs have changed since, at delivery or later, is shown stale until it
runs again, never as current; a replaced map drops it.

Check map (map.check, F7) runs the lint rules one per idle turn on the GUI
thread (each reads the live document, so none runs on a worker). Its
inputs (the map and its edit count, the catalogue, the buried tolerance,
the map's file name, the mod folder and its lobby preview, the footprints,
the saves and the lighting bake's state) are compared at every step, so a
run never publishes a mix. A run whose inputs changed waits, saying so,
until they hold still for a full idle turn, then starts over on them; it
stops with its reason after MAX_CHECK_RESTARTS restarts or
MAX_SETTLE_TURNS turns of changing inputs. Findings whose inputs changed
later are shown stale. A replaced map drops them, and the option
check_on_save runs it after each save.
"""

from __future__ import annotations

from dataclasses import replace
import itertools
import threading
from typing import TYPE_CHECKING

from PySide6.QtCore import Signal

from .. import balance, drop_zones, gameplay, kernel, lint, space_guides, symmetry_check
from .base import ToolController
from .schema import Applicability, Command, CommitPolicy, Setting

if TYPE_CHECKING:
    from . import Controllers
    from ..balance import BalanceOverlay, BalanceReport
    from ..cinematic import CinematicDocument
    from ..document import MapDocument
    from ..drop_zones import ZoneOverlay
    from ..gameplay import MarkerReport, TypeTable
    from ..replay import ReplayDocument
    from ..space_guides import ArrivalOverlay
    from ..templates import TemplateProvider
    from pathlib import Path

CHECK_SETTLING = "Waiting for the edits to settle; the check starts over once the map stops changing"
MAX_CHECK_RESTARTS = 5     # a run's restarts on changed inputs before it stops
MAX_SETTLE_TURNS = 500     # idle turns of changing inputs a run waits through before it stops


def _positive_speed(_controller: GameplayController, value: float | None) -> str:
    return "" if value is None or value > 0 else "Speed must be above 0"


def _can_run(controller: GameplayController) -> Applicability:
    reason = controller.balance_refusal()
    return Applicability.when(not reason, reason)


def _running(controller: GameplayController) -> Applicability:
    return Applicability.when(controller.balance_state in ("waiting", "running"), "No balance report is running")


def _can_check(controller: GameplayController) -> Applicability:
    reason = controller.check_refusal()
    return Applicability.when(not reason, reason)


def _tolerance(_controller: GameplayController, value: float) -> str:
    return "" if value >= 0 else "The tolerance cannot be negative"


class Inputs:
    """A run's inputs, compared by value: the map (identity) and its edit
    count, the catalogue's objects (identity) and the run's own values."""

    def __init__(self, document: MapDocument, edits: int, catalogue: tuple,
                 values: tuple[float | str | None, ...]) -> None:
        self.document, self.edits, self.catalogue, self.values = document, edits, catalogue, values

    def same(self, other: Inputs | None) -> bool:
        return (other is not None and self.document is other.document and self.edits == other.edits
                and len(self.catalogue) == len(other.catalogue)
                and all(a is b for a, b in zip(self.catalogue, other.catalogue)) and self.values == other.values)


class GameplayController(ToolController):
    id = "gameplay"
    title = "Gameplay"
    attribute = "gameplay"
    report_stale = Signal()
    balance_changed = Signal()
    overlay_changed = Signal()
    check_changed = Signal()

    SETTINGS = (
        Setting("balance_class", str, balance.DEFAULT_CLASS, "Locomotor class", "Balance", 0,
                choices=tuple((cls, balance.CLASS_NAMES[cls]) for cls in balance.CLASSES),
                tooltip="The units the paths are for, by the measured passability matrix"),
        Setting("balance_speed", float, None, "Speed (units/s)", "Balance", 1, editor_id="optional_number",
                validation=_positive_speed,
                tooltip="Adds the time each distance takes at this speed (off: distances only)"),
        Setting("balance_paths", bool, False, "Show paths", "Balance", 2,
                tooltip="Draw the start-to-start paths and each start's path to its nearest pad in 2D and 3D"),
        Setting("check_on_save", bool, False, "Check map on save", "Check", 0,
                tooltip="Run Check map after each save"),
        Setting("check_buried_tolerance", float, lint.BURIED_TOLERANCE, "Buried tolerance (units)", "Check", 1,
                range=(0., 1000.), decimals=1, validation=_tolerance,
                tooltip="C2: how far below the ground plus Layer_Z_Adjust an object may sit"),
        Setting("symmetry_tolerance", float, symmetry_check.OBJECT_TOLERANCE, "Symmetry tolerance (units)", "Check", 2,
                range=(0., 1000.), decimals=1, validation=_tolerance,
                tooltip="C11: how far an object's mirrored counterpart may lie from its mirror image"),
        Setting("symmetry_height_tolerance", int, symmetry_check.HEIGHT_TOLERANCE,
                "Symmetry height tolerance (steps)", "Check", 3, range=(0, 1000), validation=_tolerance,
                tooltip="C11: how many raw height steps a vertex may differ from its mirror image"),
    )
    COMMANDS = (
        Command("gameplay.balance", "Run balance report", "run_balance", availability=_can_run,
                tooltip="Measure ground paths between the starts, pads and capture points (in the background)"),
        Command("gameplay.balance_cancel", "Cancel balance report", "cancel_balance", availability=_running,
                tooltip="Stop the running balance report"),
        Command("map.check", "Check map", "run_check", availability=_can_check,
                shortcut=("F7",), tooltip="Run the Check map rules C1-C12 and list the findings"),
    )

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self._edits = 0            # map edits and replacements seen
        self._report = None
        self._report_key = None
        self._types = None
        self._types_key = None
        self.report_reads = 0      # reports computed (tests read it)
        self.balance = None        # the BalanceReport shown
        self.balance_stale = False
        self.balance_state = "idle"
        self.balance_message = ""
        self._balance_run = None   # (run id, cancel event, document, Inputs or None) of the current run
        self._balance_inputs_shown = None   # the Inputs of the report shown
        self._footprints = 0       # obstacle footprint arrivals (an input of both runs)
        self._saves = 0            # map saves seen (an input of Check map)
        self.check_restarts = 0    # Check runs started over on changed inputs (tests read it)
        self._check_inputs_shown = None
        self._run_ids = itertools.count(1)
        self._overlay = None
        self._arrival = (None, None)   # (the marker report, its ArrivalOverlay)
        self._arrival_shown = None     # the overlay the last overlay_changed announced
        self._arrival_state = None     # the catalogue state the shown overlay was read under
        self._arrival_pending = False  # an idle push is scheduled
        self._arrival_failure = ""     # the last refresh failure reported ("" after a success)
        self._zones = (None, None)     # (the marker report, its drop_zones.ZoneOverlay)
        self._zones_shown = None       # the zone overlay the last overlay_changed announced
        self.findings = None       # the Check map findings shown (sorted)
        self.check_stale = False
        self.check_state = "idle"
        self.check_message = ""
        self._check_run = None     # _CheckRun of the current run

    def attached(self) -> None:
        self.session.document_edited.connect(self._document_edited)
        self.session.document_replaced.connect(self._document_replaced)
        self.hub.session_controller.map_configured.connect(self._map_configured)
        self.changed.connect(self._setting_changed)
        self.hub.session_controller.changed.connect(self._session_setting_changed)
        # The arrival lines and the reinforcement zones follow every report change and their
        # layers' toggles at idle.
        self.report_stale.connect(self._schedule_arrival)
        self.hub.view.changed.connect(self._view_setting_changed)

    # Inputs.
    def _document_edited(self, kind: str, document) -> None:
        if kind != "map":
            return
        if getattr(document, "saving", False):
            # A save changes no content the marker report or the balance
            # report reads, but it can change what Check map reads (a
            # recomputed lighting bake, C9; the file name, C10).
            self._saves += 1
            self.inputs_changed()
            return
        self._edits += 1
        self.report_stale.emit()
        self.inputs_changed()

    def _document_replaced(self, kind: str, _document: CinematicDocument | MapDocument | ReplayDocument | None) -> None:
        if kind != "map":
            return
        self._edits += 1
        self._report = self._report_key = None
        self._drop_arrival()               # never the old map's lines on the new one
        self.report_stale.emit()
        if self._balance_run is not None:
            self._balance_run[1].set()
        self._balance_run = None
        if self.balance is not None or self.balance_state != "idle":
            self.balance, self.balance_stale = None, False
            self.balance_state, self.balance_message = "idle", ""
            self._balance_changed()
        self._check_run = None
        if self.findings is not None or self.check_state != "idle":
            self.findings, self.check_stale = None, False
            self.check_state, self.check_message = "idle", ""
            self._check_changed()

    def _map_configured(self) -> None:
        # show_document announces the replacement before the window has
        # given the document its catalogue callbacks; read again after.
        self._edits += 1
        self.report_stale.emit()

    def catalogue_changed(self) -> None:
        """Names, templates or the XML catalogue arrived or changed (a game
        switch arrives here too, with the old game's catalogue gone)."""
        if ((self._arrival_shown is not None or self._zones_shown is not None)
                and not self._same(self._arrival_state, self._catalogue_state())):
            self._drop_arrival()           # read under another catalogue: dropped now, read again at idle
        if self._report_key is not None and not self._same(self._report_key[2], self._catalogue_state()):
            self.report_stale.emit()
        self.inputs_changed()
        if self.balance_state == "waiting":
            self._continue_balance()
        if self.check_state == "waiting":
            self._continue_check()
        self._schedule_arrival()

    def occupancy_arrived(self) -> None:
        """The host resolved obstacle footprints: a waiting run continues;
        a report measured without them is stale."""
        self._footprints += 1
        self.inputs_changed()
        if self.balance_state == "waiting":
            self._continue_balance()
        if self.check_state == "waiting":
            self._continue_check()

    def mod_folder_changed(self) -> None:
        """The host's mod folder changed (C10's lobby preview path)."""
        self.inputs_changed()

    def _setting_changed(self, name: str) -> None:
        if name == "balance_speed" and self.balance is not None:
            self.balance = balance.with_speed(self.balance, self.get("balance_speed"))
            self.balance_changed.emit()
        elif name == "balance_paths":
            self._push_overlay()
        elif name in ("balance_class", "check_buried_tolerance", "symmetry_tolerance", "symmetry_height_tolerance"):
            self.inputs_changed()
            self.request_refresh()

    def _session_setting_changed(self, name: str) -> None:
        if name == "mirror":       # C11 compares against the live mirror mode
            self.inputs_changed()

    def _balance_inputs(self) -> Inputs:
        return Inputs(self.session.map_document, self._edits, self._catalogue_state(),
                      (self.get("balance_class"), self._footprints))

    def _check_inputs(self) -> Inputs:
        """Everything a rule reads besides the content an edit changes: the
        tolerance (C2), the file name, the mod folder and whether the lobby
        preview exists there (C10), the footprints (C6), the saves, the
        lighting bake's state (C9), the live mirror mode and the two
        symmetry tolerances (C11), and the game camera table (C12, compared
        by value)."""
        doc = self.session.map_document
        path, mod = getattr(doc, "path", None), self._mod_root()
        return Inputs(doc, self._edits, self._catalogue_state(),
                      (self.get("check_buried_tolerance"), None if path is None else str(path),
                       None if mod is None else str(mod), self._preview_exists(doc, mod), self._footprints,
                       self._saves, bool(getattr(doc, "lighting_stale", False)),
                       self.hub.session_controller.mirror_mode(), self.get("symmetry_tolerance"),
                       self.get("symmetry_height_tolerance"), self.hub.tactical.table()))

    @staticmethod
    def _preview_exists(document: MapDocument | None, mod: Path | None) -> bool | None:
        if document is None or mod is None or getattr(document, "path", None) is None:
            return None
        from ..preview import preview_path
        try:
            return preview_path(document, mod).exists()
        except (ValueError, OSError):
            return None

    def inputs_changed(self) -> None:
        """An input of the balance report or of Check map may have changed:
        what is shown from older inputs becomes stale (a Check run in
        progress compares its inputs at its next step)."""
        if self.balance is not None and not self.balance_stale \
                and not self._balance_inputs().same(self._balance_inputs_shown):
            self.balance_stale = True
            self._balance_changed()
        if self.findings is not None and not self.check_stale \
                and not self._check_inputs().same(self._check_inputs_shown):
            self.check_stale = True
            self._check_changed()

    @property
    def provider(self) -> TemplateProvider | None:
        return getattr(getattr(self.hub, "objects", None), "provider", None)

    def _catalogue_state(self) -> tuple:
        provider = self.provider
        return (getattr(self.host, "game_data", None), provider,
                *(getattr(provider, name, None) for name in ("xml", "index", "game", "names")))

    @staticmethod
    def _same(a: tuple | None, b: tuple) -> bool:
        return a is not None and len(a) == len(b) and all(x is y for x, y in zip(a, b))

    def type_table(self, document: MapDocument) -> TypeTable:
        """The TypeTable of the current catalogue (each type read once)."""
        state = self._catalogue_state()
        kind = getattr(document, "kind", "land")
        if self._types is None or not self._same(self._types_key, state) or self._types.kind != kind:
            self._types = gameplay.TypeTable(self.provider, kind)
            self._types_key = state
        return self._types

    def marker_report(self) -> MarkerReport | None:
        """The marker report of the current map, None without one."""
        doc = self.session.map_document
        if doc is None:
            return None
        state = self._catalogue_state()
        key = self._report_key
        if key is not None and key[0] is doc and key[1] == self._edits and self._same(key[2], state):
            return self._report
        self._report = gameplay.marker_report(doc, self.provider, types=self.type_table(doc))
        self._report_key = (doc, self._edits, state)
        self.report_reads += 1
        return self._report

    # The arrival guide lines (M9 Decision 3).
    def _arrival_wanted(self) -> bool:
        doc = self.session.map_document
        return (doc is not None and getattr(doc, "kind", "land") == "space"
                and bool(self.hub.view.get("arrival_visible")))

    def arrival_overlay(self) -> ArrivalOverlay | None:
        """The arrival lines the views draw: ``space_guides.overlay`` of the
        current marker report while the map is space and the layer is on
        (None otherwise; nothing is computed then), kept per report object."""
        if not self._arrival_wanted():
            return None
        report = self.marker_report()
        if self._arrival[0] is not report:
            self._arrival = (report, space_guides.overlay(report))
        return self._arrival[1]

    def shown_arrival(self) -> ArrivalOverlay | None:
        """The arrival overlay the last overlay_changed announced: what the
        views draw (they never compute the report themselves)."""
        return self._arrival_shown

    # The reinforcement zones (in-game session 2: E4 drop rings, E12 no-arrival circles).
    def _zones_wanted(self) -> bool:
        return self.session.map_document is not None and bool(self.hub.view.get("drop_zones_visible"))

    def zones_overlay(self) -> ZoneOverlay | None:
        """The reinforcement zones the views draw: ``drop_zones.overlay`` of
        the current map while the layer is on (None otherwise; nothing is
        computed then), kept per marker report object (a report follows
        every edit and catalogue change)."""
        if not self._zones_wanted():
            return None
        report = self.marker_report()
        if self._zones[0] is not report:
            doc = self.session.map_document
            self._zones = (report, drop_zones.overlay(doc, self.type_table(doc)))
        return self._zones[1]

    def shown_zones(self) -> ZoneOverlay | None:
        """The zone overlay the last overlay_changed announced."""
        return self._zones_shown

    def _view_setting_changed(self, name: str) -> None:
        if name in ("arrival_visible", "drop_zones_visible"):
            self._schedule_arrival()

    def _schedule_arrival(self) -> None:
        """One idle push per turn after a report change, a catalogue change
        or the layer's toggle; none while the layer is off with nothing shown.
        Never held for a stroke."""
        if self._arrival_pending or (self._arrival_shown is None and self._zones_shown is None
                                     and not self._arrival_wanted() and not self._zones_wanted()):
            return
        self._arrival_pending = True
        from ..ui.timers import call_later
        call_later(0, self, self._push_arrival_idle)

    def _drop_arrival(self) -> None:
        """An invalidation (a replaced map, another catalogue or game): the
        shown lines go at once; the idle push reads the new inputs."""
        self._arrival = self._zones = (None, None)
        self._arrival_failure = ""         # a failure on the new inputs is reported again
        self._show_arrival(None, None)

    def _show_arrival(self, overlay: ArrivalOverlay | None, state: tuple | None,
                      zones: ZoneOverlay | None = None) -> None:
        self._arrival_state = state
        if overlay is not self._arrival_shown or zones is not self._zones_shown:
            self._arrival_shown, self._zones_shown = overlay, zones
            self.overlay_changed.emit()

    def _push_arrival_idle(self) -> None:
        """The idle push of the arrival lines and the reinforcement zones.
        A failed read shows none of that layer (never the previous ones) and
        reports why once per distinct failure; it never raises out of the
        idle callback."""
        self._arrival_pending = False
        state = self._catalogue_state()
        shown, failures = [], []
        for read, cache, label in ((self.arrival_overlay, "_arrival", "Arrival guide lines"),
                                   (self.zones_overlay, "_zones", "Reinforcement zones")):
            try:
                shown.append(read())
            except Exception as exc:
                setattr(self, cache, (None, None))
                shown.append(None)
                failures.append(f"{label} unavailable: {kernel.error_message(exc)}")
        message = "; ".join(failures)
        if message and message != self._arrival_failure:
            self.report("warning", message)
        self._arrival_failure = message
        self._show_arrival(shown[0], state if not failures else None, shown[1])

    # The balance report.
    def balance_refusal(self) -> str:
        """Why a balance report cannot run now ("" when it can)."""
        doc = self.session.map_document
        if doc is None:
            return "Open a map to run the balance report"
        if getattr(doc, "kind", "land") != "land" or getattr(doc, "passability", None) is None:
            return "The balance report needs a land map's passability grid"
        return ""

    def run_balance(self) -> bool:
        reason = self.balance_refusal()
        if reason:
            self._set_balance_state("failed", reason)
            self.report("warning", reason)
            return False
        self._cancel_run()
        doc = self.session.map_document
        self._balance_run = (next(self._run_ids), threading.Event(), doc, None)
        ensure = getattr(self.host, "ensure_occupancy", None)
        if callable(ensure) and not ensure():
            self._set_balance_state("waiting", "Reading obstacle footprints; the report runs when they arrive")
            return True
        return self._start_balance()

    def _continue_balance(self) -> None:
        run = self._balance_run
        if run is None or run[2] is not self.session.map_document:
            return
        ensure = getattr(self.host, "ensure_occupancy", None)
        if callable(ensure) and not ensure():
            return
        self._start_balance()

    def _start_balance(self) -> bool:
        run_id, event, doc, _ = self._balance_run
        self._balance_run = (run_id, event, doc, self._balance_inputs())     # captured at launch
        cls, speed = self.get("balance_class"), self.get("balance_speed")
        try:
            inputs = balance.prepare(doc, self.provider, cls, speed, types=self.type_table(doc), marker=self.marker_report())
        except Exception as exc:
            self._balance_run = None
            message = f"Balance report failed: {kernel.error_message(exc)}"
            self._set_balance_state("failed", message)
            self.report("error", message)
            return False
        notes = list(inputs.notes)
        host = self.host
        if host is not None and (getattr(host, "game_data", None) is None or getattr(self.provider, "xml", None) is None):
            notes.append("No game data: objects block no path (their footprints need the game XML and models)")
        inputs = replace(inputs, notes=tuple(notes))
        self._set_balance_state("running", f"Running the balance report ({balance.class_label(cls)})…")

        def operation() -> tuple[int, BalanceReport | None]:
            try:
                return run_id, balance.run(inputs, event.is_set)
            except balance.Cancelled:
                return run_id, None
            except Exception as exc:     # delivered as a failure with its reason
                return run_id, exc
        runner = getattr(host, "run_background", None)
        if callable(runner):
            runner("balance", operation, self._balance_delivered)
        else:
            self._balance_delivered(operation())
        return True

    def _balance_delivered(self, result: tuple[int, BalanceReport | None]) -> bool:
        """A finished run, on the GUI thread: dropped unless it is the current
        run on the current map; stale when the map changed since it started."""
        if isinstance(result, Exception):
            run_id, value = None, result
        else:
            run_id, value = result
        run = self._balance_run
        if run is None or (run_id is not None and run_id != run[0]):
            return False
        self._balance_run = None
        if run[2] is not self.session.map_document:
            return False
        if value is None:
            self._set_balance_state("cancelled", "Balance report cancelled")
            return False
        if isinstance(value, Exception):
            message = f"Balance report failed: {kernel.error_message(value)}"
            self._set_balance_state("failed", message)
            self.report("error", message)
            return False
        self.balance = balance.with_speed(value, self.get("balance_speed"))
        self._balance_inputs_shown = run[3]
        self.balance_stale = not run[3].same(self._balance_inputs())
        self.balance_state = "done"
        self.balance_message = self._done_message()
        self._balance_changed()
        return True

    def _done_message(self) -> str:
        report = self.balance
        text = f"Balance report: {balance.class_label(report.cls)}"
        if self.balance_stale:
            text += " (stale: the map, catalogue or class changed since it ran; run it again)"
        return text

    def cancel_balance(self) -> bool:
        if self.balance_state not in ("waiting", "running"):
            return False
        self._cancel_run()
        self._set_balance_state("cancelled", "Balance report cancelled")
        return True

    def stop_runs(self) -> None:
        """The window is closing: a running report stops at its next check,
        quietly (no state change, nothing delivered)."""
        self._cancel_run()
        self._check_run = None

    def _cancel_run(self) -> None:
        run, self._balance_run = self._balance_run, None
        if run is not None:
            run[1].set()

    def _set_balance_state(self, state: str, message: str) -> None:
        self.balance_state, self.balance_message = state, message
        self._balance_changed()

    def _balance_changed(self) -> None:
        if self.balance_state == "done" and self.balance is not None:
            self.balance_message = self._done_message()
        self.balance_changed.emit()
        self._push_overlay()
        self.request_refresh()

    def _push_overlay(self) -> None:
        overlay = None
        if self.get("balance_paths") and self.balance is not None and not self.balance_stale:
            overlay = balance.overlay(self.balance)
        if overlay is not self._overlay:
            self._overlay = overlay
            self.overlay_changed.emit()

    def balance_overlay(self) -> BalanceOverlay | None:
        """The paths the views draw (None when hidden, stale or absent)."""
        return self._overlay

    # Check map.
    def check_refusal(self) -> str:
        """Why Check map cannot run now ("" when it can)."""
        return "" if self.session.map_document is not None else "Open a map to check it"

    def run_check(self, reveal: bool = True) -> bool:
        """Start Check map (map.check); ``reveal`` shows the Check panel."""
        reason = self.check_refusal()
        if reason:
            self._set_check_state("failed", reason)
            self.report("warning", reason)
            return False
        doc = self.session.map_document
        self._check_run = _CheckRun(next(self._run_ids), doc)
        if reveal:
            show = getattr(self.host, "show_check_panel", None)
            if callable(show):
                show()
        ensure = getattr(self.host, "ensure_occupancy", None)
        if callable(ensure) and not ensure():
            self._set_check_state("waiting", "Reading obstacle footprints; the check runs when they arrive")
            return True
        return self._start_check()

    def saved(self) -> bool:
        """The host saved the map (perhaps under a new name, C10's input):
        Check map runs when the option is on."""
        self.inputs_changed()
        if self.get("check_on_save") and self.session.map_document is not None:
            return self.run_check(reveal=False)
        return False

    def _continue_check(self) -> None:
        run = self._check_run
        if run is None or run.document is not self.session.map_document or run.context is not None:
            return
        ensure = getattr(self.host, "ensure_occupancy", None)
        if callable(ensure) and not ensure():
            return
        self._start_check()

    def _start_check(self) -> bool:
        run = self._check_run
        doc = run.document
        run.inputs = self._check_inputs()
        try:
            run.context = lint.Context(doc, self.provider, types=self.type_table(doc), marker=self.marker_report(),
                                       mod_root=self._mod_root(), tolerance=self.get("check_buried_tolerance"),
                                       mirror=self.hub.session_controller.mirror_mode(),
                                       symmetry_tolerance=self.get("symmetry_tolerance"),
                                       symmetry_height_tolerance=self.get("symmetry_height_tolerance"),
                                       tactical_table=self.hub.tactical.table())
        except Exception as exc:
            self._check_run = None
            message = f"Check map failed: {kernel.error_message(exc)}"
            self._set_check_state("failed", message)
            self.report("error", message)
            return False
        run.rules = lint.ordered(lint.RULES)
        run.findings = []
        self._set_check_state("running", "Checking the map…")
        self._schedule_check_step(run)
        return True

    def _mod_root(self) -> Path | None:
        folder = getattr(self.host, "mod_folder", None)
        return folder() if callable(folder) else None

    def _schedule_check_step(self, run: _CheckRun) -> None:
        from ..ui.timers import call_later
        call_later(0, self, self._check_step, run)

    def _check_step(self, run: _CheckRun) -> None:
        """One rule of ``run`` per idle turn; a run another replaced, or
        whose map was replaced or closed, stops."""
        if run is not self._check_run:
            return
        if run.document is not self.session.map_document:
            self._check_run = None
            if self.check_state == "running":
                self._set_check_state("idle", "")
            return
        current = self._check_inputs()
        if not run.inputs.same(current):
            # Findings still shown from an earlier run are stale at once, also
            # for a change no event announced (the lobby preview's existence).
            self.inputs_changed()
            # An input changed since the run began. While they keep changing
            # the run waits and says so; once they have held still for a full
            # idle turn it starts over on them, a bounded number of times.
            if run.settling is None or not run.settling.same(current):
                run.settling = current
                run.settle_turns += 1
                if run.settle_turns > MAX_SETTLE_TURNS:
                    self._stop_check(f"Check map stopped: the map kept changing for {MAX_SETTLE_TURNS} idle turns; "
                                     "check again when the edits are done")
                    return
                if self.check_state != "settling":
                    self._set_check_state("settling", CHECK_SETTLING)
                self._schedule_check_step(run)
                return
            if run.restarts >= MAX_CHECK_RESTARTS:
                self._stop_check(f"Check map stopped: the map kept changing while it ran (started over "
                                 f"{MAX_CHECK_RESTARTS} times); check again when the edits are done")
                return
            run.restarts += 1
            run.settling, run.settle_turns = None, 0
            self.check_restarts += 1
            self._start_check()
            return
        if run.settling is not None:
            # The inputs went back to the run's own before they settled.
            run.settling, run.settle_turns = None, 0
            self._set_check_state("running", "Checking the map…")
        rule = run.rules.pop(0)
        run.findings.extend(lint.run_rule(run.context, rule))
        if run.rules:
            self._schedule_check_step(run)
            return
        self._check_run = None
        self.findings = tuple(sorted(run.findings, key=lint.sort_key))
        self._check_inputs_shown = run.inputs
        self.check_stale = False          # every step ran on these inputs
        self.check_state = "done"
        self._check_changed()
        self.report("info", f"Check map: {lint.summary(self.findings)}")

    def _stop_check(self, message: str) -> None:
        """End the current run without findings, with its reason; findings
        shown from an earlier run stay, stale when their inputs changed."""
        self._check_run = None
        self.inputs_changed()
        self._set_check_state("stopped", message)
        self.report("warning", message)

    def recheck_inputs(self) -> None:
        """Compare the shown reports' inputs again: the host calls it when the
        window is activated and the Check panel when it is shown, for the
        inputs that change outside the editor (C10's lobby preview; there is
        no file watcher). Cheap: one comparison, one file check."""
        self.inputs_changed()

    def _check_done_message(self) -> str:
        text = f"Check map: {lint.summary(self.findings)}"
        if self.check_stale:
            text += " (stale: the map or the check's settings changed since it ran; check again)"
        return text

    def _set_check_state(self, state: str, message: str) -> None:
        self.check_state, self.check_message = state, message
        self._check_changed()

    def _check_changed(self) -> None:
        if self.check_state == "done" and self.findings is not None:
            self.check_message = self._check_done_message()
        self.check_changed.emit()
        self.request_refresh()


class _CheckRun:
    """One Check map run: its map, the inputs its rules read, the rules
    left and the findings so far."""

    def __init__(self, run_id: int, document: MapDocument) -> None:
        self.run_id, self.document = run_id, document
        self.inputs = None
        self.context = None
        self.rules = []
        self.findings = []
        self.settling = None       # the changed inputs seen at the last step, until they hold still
        self.settle_turns = 0      # steps in a row that saw the inputs change
        self.restarts = 0
