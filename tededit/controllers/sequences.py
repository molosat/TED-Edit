"""Cinematics (.tec) and Events (.rec) (the design notes recorded test results).

The session owns the documents, playback frames, track slot and selected rows
(verification criteria). These controllers own the file flows, the edit commands and their
availability, the sidecar map and the actor-animation preview. Failures report
at the "notice" level: Legacy shows them in the dock's notice label, as before.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any
from pathlib import Path
from time import perf_counter
from collections.abc import Callable

from PySide6.QtCore import QObject, Qt, QTimer, Signal

from ..cinematic import POSITION_TRACK_IDS, TRACK_NAMES, CinematicDocument, rotate_z
from ..cinematic_actors import CinematicActors
from ..cinematic_eval import CinematicSample, evaluate, evaluate_position, path_polylines, resolve_position, track_keys
from ..replay import ReplayDocument, ReplayEntry, hard_point_crc
from ..replay_preview import PLAYER_COUNT, ReplayObjectState, ReplayPreview, evaluate_replay
from .base import ToolController
from .cinematic_tools import CinematicOverlays, DestinationDrag, Marker, MarkerDrag
from .schema import Applicability, Command, CommitPolicy, Parameter, Setting, StateSource

if TYPE_CHECKING:
    from . import Controllers
    from ..document import MapDocument

LOOK_THROUGH_EDIT = "Leave look-through to edit markers"
PATH_EXISTS = "A path exists: drag its markers"
MAX_TOTAL_FRAMES = 3600
SEED_MARKER_OFFSET_WORLD_UNITS = 50.

FRAME_SPAN = 100   # Start and End frames keep at least this span (inventory §16.1)


def _when(condition: bool, reason: str) -> Applicability:
    return Applicability.when(condition, reason)


FRAMES_PER_SECOND = 30.0
TICK_MS = 33


class PlaybackClock(QObject):
    """Time-based playback of one sequence document (Decision 7: I4, I5).

    ``play()`` from stopped starts at the controller's first frame, from
    paused resumes; frames advance by elapsed seconds times 30 through the
    session's playback position, so markers, actors and overlays follow; at
    the last frame the clock pauses there; ``stop()`` rewinds to the first
    frame. The clock reads the controller's frame range and nothing else:
    it never touches the map (K19, K25, K26). ``tick`` is the testable half;
    the 33 ms precise timer feeds it wall-clock time."""
    state_changed = Signal(str)

    def __init__(self, controller: CinematicsController | EventsController) -> None:
        super().__init__(controller)
        self.controller = controller
        self.state = "stopped"
        self._last = None
        self._remainder = 0.0
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(TICK_MS)
        self._timer.timeout.connect(self._timeout)

    def first_frame(self) -> int:
        return int(self.controller.first_frame())

    def last_frame(self) -> int:
        return int(self.controller.last_frame())

    def _set_state(self, state: str) -> None:
        if state != self.state:
            self.state = state
            self.state_changed.emit(state)
            self.controller.request_refresh()   # Play/Pause/Stop availability

    def play(self) -> bool:
        if self.state == "playing" or self.controller.document is None:
            return False
        if self.state == "stopped":
            self.controller.set("frame", self.first_frame())
        self._remainder = 0.0
        self._last = perf_counter()
        self._timer.start()
        self._set_state("playing")
        return True

    def pause(self) -> bool:
        if self.state != "playing":
            return False
        self._timer.stop()
        self._set_state("paused")
        return True

    def stop(self) -> bool:
        if self.state == "stopped":
            return False
        self._timer.stop()
        self._set_state("stopped")
        if self.controller.document is not None:
            self.controller.set("frame", self.first_frame())
        return True

    def tick(self, elapsed_s: float) -> bool:
        """Advance by ``elapsed_s`` of playback; False once the clock is not
        playing (it pauses itself at the last frame)."""
        if self.state != "playing":
            return False
        advance = max(0.0, float(elapsed_s)) * FRAMES_PER_SECOND + self._remainder
        whole = int(advance)
        self._remainder = advance - whole
        if whole <= 0:
            return True
        last = self.last_frame()
        frame = self.controller.get("frame") + whole
        if frame >= last:
            self.controller.set("frame", last)
            self._timer.stop()
            self._set_state("paused")
            return False
        self.controller.set("frame", frame)
        return True

    def _timeout(self) -> None:
        now = perf_counter()
        elapsed, self._last = now - (self._last if self._last is not None else now), now
        self.tick(elapsed)


def _playable(c: CinematicsController | EventsController) -> Applicability:
    return _when(c.document is not None and c.clock.state != "playing",
                 "Already playing" if c.document is not None else f"Open or create a {c.title.lower()} file")


def _pausable(c: CinematicsController | EventsController) -> Applicability:
    return _when(c.clock.state == "playing", "Not playing")


def _stoppable(c: CinematicsController) -> Applicability:
    # A capture starts from a stopped clock as a rule, and Stop cancels it (Decision 8).
    return _when(c.clock.state != "stopped" or getattr(c, "capture_job", None) is not None, "Already stopped")


class SequenceController(ToolController):
    updated = Signal()

    kind = ""
    folder_key = ""
    document_class = None
    unsaved_title = unsaved_text = ""
    open_title = save_title = open_pattern = save_pattern = suffix = ""

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self.sidecar = None
        self.store = None
        self._folder = None
        self.clock = PlaybackClock(self)

    def attached(self) -> None:
        if self.store is None:
            self.store = getattr(self.host, "settings", None)
        self.session.document_replaced.connect(self._replaced)
        self.session.document_edited.connect(self._edited)
        self.session.playback_changed.connect(self._played)

    @property
    def document(self) -> CinematicDocument | ReplayDocument | None:
        return self.session.document(self.kind)

    def first_frame(self):
        return 0

    def last_frame(self):
        return 0

    # Playback (Decision 7): the clock's own transitions, as commands.
    def play(self) -> bool:
        return self.clock.play()

    def pause(self) -> bool:
        return self.clock.pause()

    def stop(self) -> bool:
        return self.clock.stop()

    def _replaced(self, kind: str, document: CinematicDocument | MapDocument | ReplayDocument | None) -> None:
        if kind == self.kind:
            self.clock.stop()   # a replaced document starts over
            self.document_replaced(document)
            self.request_refresh()
            self.updated.emit()

    def _edited(self, kind: str, document) -> None:
        if kind == self.kind:
            self.document_edited()
            self.request_refresh()
            self.updated.emit()

    def _played(self, kind: str, frame: int) -> None:
        if kind == self.kind:
            self.frame_moved()
            self.changed.emit("frame")
            self.updated.emit()

    def document_replaced(self, document) -> None:
        pass

    def document_edited(self) -> None:
        pass

    def frame_moved(self) -> None:
        pass

    def get(self, name: str) -> int | str | None:
        if name == "frame":
            return self.session.playback[self.kind]
        return super().get(name)

    def set(self, name: str, value: int | str, *, force: bool = False) -> bool:
        if name == "frame":
            self.session.set_playback(self.kind, int(value))
            return True
        return super().set(name, value, force=force)

    def set_sidecar(self, document) -> None:
        self.sidecar = document
        self.hub.request_refresh(self)

    def set_document(self, document: CinematicDocument | ReplayDocument | None) -> None:
        self.session.set_document(self.kind, document)

    def folder(self) -> str:
        if self.store is not None and (last := self.store.value(self.folder_key)):
            return str(last)
        if self._folder:
            return str(self._folder)
        if self.sidecar is not None:
            return str(self.sidecar.path.parent)
        return ""

    def _remember(self, path: Path | str) -> None:
        self._folder = Path(path).parent
        if self.store is not None:
            self.store.setValue(self.folder_key, str(self._folder))

    def _operate(self, operation: Callable[..., Any]):
        try:
            result = operation()
        except Exception as exc:
            self.report("notice", str(exc))
            return None
        self.report("ok", "")
        return result

    def confirm_unsaved(self) -> bool:
        document = self.document
        if document is None or not document.dirty:
            return True
        answer = self.prompts.ask(self.unsaved_title, self.unsaved_text)
        return self.save() if answer == "Save" else answer == "Discard"

    def open(self, path: str | None = None) -> bool:
        if path is None:
            path = self.prompts.choose_open(self.open_title, self.folder(), self.open_pattern)
            if not path:
                return False
        if not self.confirm_unsaved():
            return False
        try:
            document = self.document_class.open(path)
        except Exception as exc:
            self.report("notice", str(exc))
            return False
        self._remember(path)
        self.set_document(document)
        return True

    def save(self) -> bool:
        document = self.document
        if document is None:
            return False
        return self.save_as() if document.path is None else self.save_path(document.path)

    def save_as(self, path: Path | None = None) -> bool:
        if self.document is None:
            return False
        if path is None:
            path = self.prompts.choose_save(self.save_title, self.folder(), self.save_pattern)
            if not path:
                return False
        if not Path(path).suffix:
            path = str(path) + self.suffix
        return self.save_path(path)

    def save_path(self, path: Path | str) -> bool:
        try:
            self.before_save()
            self.document.save(path)
        except Exception as exc:
            self.report("notice", str(exc))
            return False
        self._remember(path)
        self.after_save()
        return True

    def before_save(self) -> None:
        pass

    def after_save(self) -> None:
        pass

    def undo(self) -> bool:
        return bool(self.document is not None and self.document.undo())

    def redo(self) -> bool:
        return bool(self.document is not None and self.document.redo())


def _open(c: CinematicsController | EventsController) -> Applicability:
    return _when(c.document is not None, f"Open or create a {c.title.lower()} file")


def _undo(c: CinematicsController | EventsController) -> Applicability:
    return _when(c.document is not None and c.document.can_undo, "Nothing to undo")


def _redo(c: CinematicsController | EventsController) -> Applicability:
    return _when(c.document is not None and c.document.can_redo, "Nothing to redo")


def _file_commands(prefix: str, label: str) -> tuple[Command, Command, Command, Command]:
    path = (Parameter("path", str, label),)
    return (
        Command(f"{prefix}.new", "New", "new", target_document=prefix),
        Command(f"{prefix}.open", "Open", "open", target_document=prefix, parameters=path),
        Command(f"{prefix}.save", "Save", "save", target_document=prefix),
        Command(f"{prefix}.save_as", "Save As", "save_as", target_document=prefix, parameters=path),
    )


def _key_command(test: Callable[..., Any], reason: str) -> Callable[..., Any]:
    return lambda c: _when(test(c), reason)


def _position_key(c: CinematicsController) -> bool:
    return c.current_key() is not None and c.get("slot") in (0, 1)


class CinematicsController(SequenceController):
    notes_changed = Signal()
    gesture_cancelled = Signal()   # a marker drag was cancelled outside the router (frame, save, swap)
    capture_progress = Signal(int, int)   # frames written, frames in the run; (0, 0) once idle
    capture_finished = Signal(str)

    id = "cinematics"
    title = "Cinematic"
    attribute = "cinematics"
    rail = "Cinematics"
    session_tools = ("Cinematics",)
    kind = "cinematic"
    folder_key = "cinematicFolder"
    document_class = CinematicDocument
    unsaved_title, unsaved_text = "Unsaved cinematic", "Save cinematic changes?"
    open_title, open_pattern = "Open cinematic", "Cinematic cameras (*.tec *.TEC)"
    save_title, save_pattern, suffix = "Save cinematic", "Cinematic cameras (*.tec)", ".tec"

    SETTINGS = (
        Setting("slot", int, None, "Track", "Cinematic", 0, state_source=StateSource.SESSION,
                editor_id="track_slots", choices=tuple(TRACK_NAMES.items()), surface="bar"),
        Setting("frame", int, 0, "Frame", "Cinematic", 1, state_source=StateSource.SESSION, editor_id="timeline",
                surface="bar", local=True),
        Setting("keys", object, None, "Keys", "Cinematic", 2, state_source=StateSource.RECORDS,
                editor_id="cinematic_keys", applicability=_open),
        Setting("look_through", bool, False, "Look Through Camera (3D)", "Cinematic", 3, applicability=_open),
        Setting("preview_actor_animations", bool, True, "Preview actor animations", "Cinematic", 4),
        # Phase 5 (I17): the editor's Cinematic Options and Cinematic Frames groups.
        Setting("auto_key", bool, False, "Auto Key Frame", "Cinematic Options", 5, surface="bar"),
        Setting("preserve_z", bool, True, "Preserve Z", "Cinematic Options", 6, surface="bar"),
        Setting("total_frames", int, 600, "Total Frames", "Cinematic Frames", 7, range=(100, 3600),
                commit_policy=CommitPolicy.EDITING_FINISHED),
        Setting("start_frame", int, 0, "Start Frame", "Cinematic Frames", 8, range=(0, 3600),
                commit_policy=CommitPolicy.EDITING_FINISHED),
        Setting("end_frame", int, 600, "End Frame", "Cinematic Frames", 9, range=(100, 3600),
                commit_policy=CommitPolicy.EDITING_FINISHED),
        # Phase 5 Decision 8 (I9): TGA capture of the look-through view from Start to End.
        Setting("capture_width", int, 1024, "Capture Width", "Capture", 10, range=(320, 1600),
                commit_policy=CommitPolicy.EDITING_FINISHED),
        Setting("capture_height", int, 768, "Capture Height", "Capture", 11, range=(200, 1200),
                commit_policy=CommitPolicy.EDITING_FINISHED),
        Setting("capture_name", str, "Shot", "Capture Name", "Capture", 12, commit_policy=CommitPolicy.EDITING_FINISHED),
        Setting("capture_folder", str, "", "Capture Folder", "Capture", 13,
                commit_policy=CommitPolicy.EDITING_FINISHED,
                applicability=lambda c: _when(False, "Set through Choose Capture Folder")),   # display only
    )
    COMMANDS = (
        *_file_commands("cinematic", "Cinematic file"),
        Command("cinematic.add_key", "Add Key", "add_key", target_document="cinematic",
                availability=_key_command(lambda c: c.document is not None and c.get("slot") in TRACK_NAMES,
                                          "Open a cinematic and pick a track")),
        Command("cinematic.delete_key", "Delete Key", "delete_key", target_document="cinematic",
                availability=_key_command(lambda c: c.current_key() is not None, "Select a key")),
        Command("cinematic.undo", "Undo", "undo", target_document="cinematic", availability=_undo),
        Command("cinematic.redo", "Redo", "redo", target_document="cinematic", availability=_redo),
        Command("cinematic.link_key", "Link To Selected Object", "link_key", target_document="cinematic",
                availability=_key_command(lambda c: _position_key(c) and c.sidecar is not None
                                          and len(getattr(c.sidecar, "selection", ())) == 1,
                                          "Select a camera or target key and one object")),
        Command("cinematic.unlink_key", "Unlink", "unlink_key", target_document="cinematic",
                availability=_key_command(lambda c: _position_key(c) and c.current_key().index != -1,
                                          "Select a linked camera or target key")),
        # Phase 5 Decision 6 (I6, I7): the editor's V, C and T as viewport commands,
        # installed on the viewport shortcut owner so letters typed in a field never reach them.
        Command("cinematic.toggle_look_through", "Look Through Camera", "toggle_look_through",
                target_document="none", availability=_open,
                shortcut=("V",), scope="viewport"),
        Command("cinematic.camera_track", "Camera track", "camera_track", target_document="none",
                availability=_open, shortcut=("C",), scope="viewport"),
        Command("cinematic.target_track", "Target track", "target_track", target_document="none",
                availability=_open, shortcut=("T",), scope="viewport"),
        # Phase 5 Decision 7 (I4): time-based playback and key stepping on the current track.
        Command("cinematic.play", "Play", "play", target_document="none", availability=_playable),
        Command("cinematic.pause", "Pause", "pause", target_document="none", availability=_pausable),
        Command("cinematic.stop", "Stop", "stop", target_document="none", availability=_stoppable),
        Command("cinematic.previous_key", "Previous Key", "previous_key", target_document="none",
                availability=lambda c: _when(c.neighbour_key(-1) is not None, "No earlier key on this track")),
        Command("cinematic.next_key", "Next Key", "next_key", target_document="none",
                availability=lambda c: _when(c.neighbour_key(1) is not None, "No later key on this track")),
        # Phase 5 Decision 8 (I9): capture through the view's offscreen path (K40, K41).
        Command("cinematic.choose_capture_folder", "Choose Capture Folder", "choose_capture_folder",
                target_document="none", availability=_open),
        Command("cinematic.capture", "Capture", "capture", target_document="none",
                availability=lambda c: c.capture_availability()),
    )

    def first_frame(self) -> int | None:
        return self.get("start_frame")

    def last_frame(self) -> int | None:
        return self.get("end_frame")

    def neighbour_key(self, direction: float) -> int | None:
        """The frame of the nearest typed key on the current track before
        (direction -1) or after (+1) the current frame; None without one."""
        document, slot = self.document, self.get("slot")
        if document is None or slot not in TRACK_NAMES:
            return None
        frame = self.get("frame")
        frames = [key.frame for key in track_keys(document, slot)]
        candidates = [f for f in frames if (f < frame if direction < 0 else f > frame)]
        return (max(candidates) if direction < 0 else min(candidates)) if candidates else None

    def previous_key(self) -> bool:
        return self._step_key(-1)

    def next_key(self) -> bool:
        return self._step_key(1)

    def _step_key(self, direction: float) -> bool:
        frame = self.neighbour_key(direction)
        if frame is None:
            return False
        self.set("frame", frame)
        row = self.key_row_at(self.get("slot"), frame)
        if row is not None:
            self._select_row(row)
        return True

    # Capture (Decision 8). The job renders through the active 3D view's
    # offscreen path, one frame per idle turn, from Start to End.
    def capture_view(self):
        view = getattr(self.host, "terrain_view", None)
        return view if view is not None and callable(getattr(view, "capture_frame", None)) else None

    def capture_availability(self) -> Applicability:
        if self.document is None:
            return _when(False, f"Open or create a {self.title.lower()} file")
        if self.capture_job is not None:
            return _when(False, "A capture is running")
        if not self.get("capture_folder"):
            return _when(False, "Choose a capture folder")
        return _when(self.capture_view() is not None, "Capture needs the 3D view")

    def choose_capture_folder(self) -> bool:
        folder = self.prompts.choose_folder("Capture folder", self.get("capture_folder") or self.folder())
        if not folder:
            return False
        return self.set("capture_folder", str(folder))

    def capture(self) -> bool:
        state = self.capture_availability()
        if not state.enabled:
            self.report("notice", state.reason)
            return False
        from ..capture import CaptureJob   # the job uses the UI timer; keep the controller import light
        self.clock.pause()
        job = CaptureJob(self, self.capture_view(), self.get("capture_folder"), self.get("capture_name") or "Shot",
                         self.get("capture_width"), self.get("capture_height"),
                         self.get("start_frame"), self.get("end_frame"), parent=self)
        job.progress.connect(self._capture_progress)
        job.finished.connect(self._capture_finished)
        self.capture_job = job
        if not job.start():
            return False
        self.request_refresh()
        self.capture_progress.emit(0, job.total)
        return True

    def cancel_capture(self) -> bool:
        job = self.capture_job
        if job is None:
            return False
        job.cancel()
        return True

    def stop(self) -> bool:
        cancelled = self.cancel_capture()    # Decision 8: Stop cancels a running capture
        return super().stop() or cancelled

    def _capture_progress(self, done: int, total: int) -> None:
        self.capture_progress.emit(done, total)

    def _capture_finished(self, message: str) -> None:
        job, self.capture_job = self.capture_job, None
        if job is not None:
            job.deleteLater()
        self.report("notice" if message.startswith(("Cannot", "Wrote", "Capture cancelled")) else "info", message)
        self.capture_finished.emit(message)
        self.capture_progress.emit(0, 0)
        self.request_refresh()

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self.actor_provider = self.replay_document = self._actor_game_data = None
        self._actor_type_name = None
        self._actor_names = {}
        self._actor_results = {}
        self.actor_notes = []
        self.drag = None
        self._paths = {}   # slot -> polylines: the sampled paths, keyed on the document
        self._markers = None   # (key, markers): the last markers() result, keyed on what moves them
        self.capture_job = None   # the running CaptureJob (Decision 8)

    def attached(self) -> None:
        # Any document edit or replacement can move a path: a map edit moves a
        # linked object, a replay edit changes an actor attachment. Connected
        # first, so the updated signal an edit sends (_edited) draws new paths.
        self.session.document_edited.connect(self._invalidate_paths)
        self.session.document_replaced.connect(self._invalidate_paths)
        super().attached()
        self.session.record_changed.connect(self._record_changed)
        self.changed.connect(self._setting_changed)

    def _invalidate_paths(self, *_) -> None:
        self._paths = {}
        self._markers = None   # the resolver's inputs (objects, actors, attachments) may have moved

    def _record_changed(self, key: str, value: int | None) -> None:
        if key == "cinematic.slot":
            self.changed.emit("slot")
        elif key == "cinematic.row":
            self.request_refresh()
            self.updated.emit()   # the selected key's marker box follows the record
        elif key == "replay.row":
            self.updated.emit()   # the selected Move destination marker

    def _setting_changed(self, name: str) -> None:
        if name == "preview_actor_animations":
            self._invalidate_paths()
            self.begin_actor_preview()
        if name in ("look_through", "preview_actor_animations"):
            self.updated.emit()

    def get(self, name: str) -> int | str | None:
        if name == "slot":
            return self.session.record("cinematic.slot")
        return super().get(name)

    def set(self, name: str, value: int | str, *, force: bool = False) -> bool:
        if name == "slot":
            self.session.set_record("cinematic.slot", value)
            return True
        if name in ("total_frames", "start_frame", "end_frame"):
            return self._set_frame_range(name, value, force=force)
        return super().set(name, value, force=force)

    def _set_frame_range(self, name: str, value: Any, *, force: bool) -> bool:
        """Start, End and Total keep 0 <= Start <= End - 100 <= Total - 100 by
        clamping the other two (inventory §16.1: a 100-frame minimum span)."""
        setting = self._settings[name]
        error = setting.check(self, value)
        if error:
            self.report("warning", f"{setting.label}: {error}")
            return False
        value = setting.coerce(value)
        total, start, end = (self._values[key] for key in ("total_frames", "start_frame", "end_frame"))
        if name == "total_frames":
            total = value
            end = min(end, total)
            start = min(start, end - FRAME_SPAN)
        elif name == "start_frame":
            start = max(0, min(value, total - FRAME_SPAN))
            end = max(end, start + FRAME_SPAN)
        else:
            end = min(max(value, start + FRAME_SPAN), total)
            start = min(start, end - FRAME_SPAN)
            if end != value:
                self.report("info", "End frame keeps a 100-frame span")
        replay = self.session.replay_document
        if (name == "total_frames" and replay is not None and replay.frame_count != total
                and not self.hub.events.is_syncing_total):
            replay.set_frame_count(total)
        for key, new in (("total_frames", total), ("start_frame", start), ("end_frame", end)):
            if self._values[key] != new or (force and key == name):
                self._values[key] = new
                self.changed.emit(key)
        if self.document is not None:
            self.document.numeric_frame_limit = total
        return True

    def record_value(self, name: str):
        document, slot = self.document, self.get("slot")
        return document.slot(slot).records if document is not None and slot is not None else None

    def commit_record(self, name: str, value) -> bool:
        return False  # key edits go through edit_field

    def document_replaced(self, document: CinematicDocument | None) -> None:
        self.cancel_capture()     # a run renders the document it started with; a new one or none ends it
        self.cancel_marker_drag()
        self.begin_actor_preview()
        if document is None:
            self.set("look_through", False)

    def document_edited(self) -> None:
        self.begin_actor_preview()

    def frame_moved(self) -> None:
        self.cancel_marker_drag()   # a frame change cancels a drag in progress (§2.4)
        self.begin_actor_preview()

    def before_save(self) -> None:
        self.cancel_marker_drag()

    def close_transients(self) -> None:
        super().close_transients()
        self.cancel_marker_drag()

    # Marker editing (Phase 5 M1: I3, I8, I17). Markers are world positions.
    def key_row_at(self, slot: int, frame: int) -> int | None:
        """The index of the typed key at ``frame`` on ``slot``, else None."""
        document = self.document
        if document is None or slot not in TRACK_NAMES:
            return None
        for row, key in enumerate(document.slot(slot).records):
            if getattr(key, "frame", None) == frame:
                try:
                    document.key(slot, row)
                except ValueError:
                    return None
                return row
        return None

    def has_path(self) -> bool:
        """Whether either position track holds a typed key (seeding needs none)."""
        document = self.document
        return document is not None and any(m.kind == "key" for m in self.markers())

    def markers(self) -> tuple:
        """Pickable markers at the current frame: the evaluated camera and
        target, every typed Camera/Target key and the selected Move event's
        destination."""
        document = self.document
        if document is None:
            return ()
        frame, resolver = self.get("frame"), self.resolver
        events = getattr(self.hub, "events", None)
        replay = events.document if events is not None else None
        # Memoised (plan verification criteria): playback asks every tick; the key names what
        # moves a marker. Resolver inputs invalidate through _invalidate_paths.
        memo_key = (id(document), document.revision, frame, id(replay), getattr(replay, "revision", None),
                    events.selected_row() if events is not None else None)
        if self._markers is not None and self._markers[0] == memo_key:
            return self._markers[1]
        found = []
        for slot, kind in ((0, "camera"), (1, "target")):
            records = document.slot(slot).records
            for row, key in enumerate(records):
                try:
                    key = document.key(slot, row)
                except ValueError:
                    continue
                found.append(Marker("key", slot, row, tuple(map(float, resolve_position(key, resolver)))))
            position = evaluate_position(document, slot, frame, resolver)
            if position is not None:
                found.append(Marker(kind, slot, None, tuple(map(float, position))))
        entry = events.selected_entry() if events is not None else None
        if entry is not None and entry.type == "Move":
            found.append(Marker("event", -1, events.selected_row(), tuple(map(float, entry.position))))
        self._markers = (memo_key, tuple(found))
        return self._markers[1]

    def paths(self) -> tuple[tuple, tuple]:
        """The sampled camera and target paths, rebuilt only when a document
        changes (Decision 5), so playback never resamples them."""
        document = self.document
        if document is None:
            return ((), ())
        if not self._paths:
            self._paths = {slot: path_polylines(document, slot, resolver=self.resolver) for slot in (0, 1)}
        return self._paths[0], self._paths[1]

    def overlay_state(self) -> CinematicOverlays:
        document = self.document
        if document is None:
            return CinematicOverlays()
        markers = self.markers()
        camera_path, target_path = self.paths()
        current = {m.kind: m.position for m in markers if m.kind in ("camera", "target")}
        key = self.current_key()
        selected = (self.get("slot"), self.session.record("cinematic.row")) if key is not None and self.get("slot") in (0, 1) else None
        events = getattr(self.hub, "events", None)
        destination = getattr(events, "destination_drag", None)
        drag = (self.drag.position if self.drag is not None else
                destination.position if destination is not None else None)
        return CinematicOverlays(current.get("camera"), current.get("target"), camera_path, target_path,
                                 tuple((m.slot, m.row, m.position) for m in markers if m.kind == "key"),
                                 selected, drag, next((m.position for m in markers if m.kind == "event"), None))

    def _marker_edits_allowed(self) -> bool:
        if self.document is None:
            self.report("notice", f"Open or create a {self.title.lower()} file")
            return False
        if self.get("look_through"):
            self.report("notice", LOOK_THROUGH_EDIT)
            return False
        return True

    def seed_at(self, x: float, y: float, z: float) -> bool:
        """The first plain click with no path: a camera key at the hit + (0, 0, 50)
        and a target key at the hit + (0, 50, 0), at original seed frames -1/0, as one entry; the Camera track and its key are selected."""
        if not self._marker_edits_allowed():
            return False
        if self.has_path():
            self.report("notice", PATH_EXISTS)
            return False
        document = self.document
        row = self._operate(lambda: document.seed_path((x, y, z + SEED_MARKER_OFFSET_WORLD_UNITS),
            (x, y + SEED_MARKER_OFFSET_WORLD_UNITS, z)))
        if row is None:
            return False
        self.set("slot", 0)
        self._select_row(row)
        return True

    def begin_marker_drag(self, marker: Marker) -> bool:
        if not self._marker_edits_allowed():
            return False
        self.clock.pause()   # Decision 3: a press during playback pauses at this frame and drags; never refused
        self.cancel_marker_drag()
        document, slot = self.document, marker.slot
        if marker.kind == "key":
            try:
                key = document.key(slot, marker.row)
            except (IndexError, ValueError) as exc:
                self.report("notice", str(exc))
                return False
            row = marker.row
            self.set("slot", slot)
            self.set("frame", key.frame)
        else:
            row = self.key_row_at(slot, self.get("frame"))
            if row is None and not self.get("auto_key"):
                self.report("notice", f"No key at frame {self.get('frame')}: add one or turn on Auto Key Frame")
                return False
            self.set("slot", slot)
        if row is not None:
            self._select_row(row)
        linked = document.key(slot, row).index if row is not None else -1
        origin = tuple(map(float, marker.position))
        self.drag = MarkerDrag(slot, row, origin, origin, linked, origin[2])
        self.report("ok", "")
        return True

    def drag_marker_to(self, x: float, y: float, ground_z: float | None, *, dz: float | None = None) -> None:
        """Move the dragged marker: x, y from the ground hit with z kept at or
        above the terrain; Preserve Z keeps the key's z (Decision 3: max(key z,
        ground z), so a hill crossed on the way never ratchets z up); ``dz``
        moves only z and carries the key's z with it."""
        drag = self.drag
        if drag is None:
            return
        px, py, pz = drag.position
        if dz is not None:
            drag.base_z += float(dz)
            drag.position = (px, py, pz + float(dz))
            return
        if ground_z is None:          # off the terrain: x, y follow, z holds
            drag.position = (float(x), float(y), pz)
            return
        ground = float(ground_z)
        z = max(drag.base_z, ground) if self.get("preserve_z") else ground
        drag.position = (float(x), float(y), z)

    def cancel_marker_drag(self) -> None:
        if self.drag is not None:
            self.drag = None
            self.gesture_cancelled.emit()

    def end_marker_drag(self) -> bool:
        drag, self.drag = self.drag, None
        document = self.document
        if drag is None or document is None or drag.position == drag.origin:
            return False
        frame = self.get("frame")

        def operation() -> int:
            with document.transaction():
                row = drag.row if drag.row is not None else document.add_key(drag.slot, frame)
                key = document.key(drag.slot, row)
                offset = self._linked_offset(key, drag.position)
                if offset is not None:
                    document.set_key_field(drag.slot, row, "vector3", offset)
                else:
                    document.set_key_field(drag.slot, row, "position", drag.position)
                return row
        row = self._operate(operation)
        self._select_row(row)
        return row is not None

    def _linked_offset(self, key, drop: tuple[float, float, float]) -> tuple[float, float, float] | None:
        """For a linked key, the vector3 whose resolved position is ``drop``
        (the inverse of resolve_position); None for an unlinked key or when
        the linked object cannot be resolved."""
        if key.index == -1:
            return None
        try:
            result = self.resolver(key.index)
        except (KeyError, LookupError):
            result = None
        if result is None:
            return None
        position, heading = result[:2]
        if len(result) >= 3 and result[2] is not None:
            return tuple(a - b for a, b in zip(drop, result[2]))
        return rotate_z(tuple(a - b for a, b in zip(drop, position)), -heading)

    def link_object(self, objectid: int) -> bool:
        """Ctrl+LMB on an object (I8): link the selected Camera/Target key to it."""
        if not self._marker_edits_allowed():
            return False
        if not _position_key(self) or self.sidecar is None:
            self.report("notice", "Select a camera or target key and one object")
            return False
        try:
            obj = self.sidecar.object(objectid)
        except (KeyError, ValueError) as exc:
            self.report("notice", str(exc))
            return False
        document, slot, row = self.document, self.get("slot"), self.session.record("cinematic.row", -1)

        def operation() -> int:
            with document.transaction():
                if document.key(slot, row).index != -1:
                    document.unlink_key(slot, row)
                document.link_key(slot, row, obj.objectid, obj.position, obj.rotation[2])
                return row
        return self._operate(operation) is not None

    def set_sidecar(self, document: MapDocument | None) -> None:
        self.sidecar = document
        self._invalidate_paths()
        self.begin_actor_preview()
        self.hub.request_refresh(self)

    def new(self) -> None:
        if self.confirm_unsaved():
            self.set_document(CinematicDocument.new())

    def current_key(self):
        document, slot = self.document, self.get("slot")
        row = self.session.record("cinematic.row", -1)
        if document is None or slot not in TRACK_NAMES or row is None or row < 0:
            return None
        try:
            return document.key(slot, row)
        except (IndexError, ValueError):
            return None

    def _select_row(self, index: int | None) -> None:
        if index is not None:
            self.session.set_record("cinematic.row", index)

    def add_key(self) -> int | None:
        slot: int = self.get("slot")
        position: tuple[float, float, float] | None = (
            evaluate_position(self.document, slot, self.get("frame"), self.resolver)
            if slot in POSITION_TRACK_IDS else None)

        def insert_key() -> int:
            with self.document.transaction():
                row: int = self.document.add_key(slot, self.get("frame"))
                if slot in POSITION_TRACK_IDS:
                    self.document.set_key_field(slot, row, "transition", 0)
                    if position is not None:
                        self.document.set_key_field(slot, row, "position", position)
                return row

        index: int | None = self._operate(insert_key)
        self._select_row(index)
        return index

    def delete_key(self):
        row = self.session.record("cinematic.row", -1)
        return self._operate(lambda: self.document.delete_key(self.get("slot"), row))

    def edit_field(self, row: int, field: str, value: float | tuple[float, float, float],
                   axis: int | None = None) -> int | None:
        def operation() -> int | None:
            if axis is not None:
                vector = list(getattr(self.document.key(self.get("slot"), row), field))
                vector[axis] = value
                field_value = tuple(vector)
            else:
                field_value = value
            # Focus changes can finish an untouched cell after another row was
            # selected. Keep the M2 guard: a no-op must not reselect that cell.
            if getattr(self.document.key(self.get("slot"), row), field) == field_value:
                return None
            return self.document.set_key_field(self.get("slot"), row, field, field_value)
        index = self._operate(operation)
        if field == "frame":
            self._select_row(index)
        return index

    def link_key(self):
        obj = self.sidecar.object(next(iter(self.sidecar.selection)))
        row = self.session.record("cinematic.row", -1)
        return self._operate(lambda: self.document.link_key(self.get("slot"), row, obj.objectid,
                                                            obj.position, obj.rotation[2]))

    def unlink_key(self):
        row = self.session.record("cinematic.row", -1)
        return self._operate(lambda: self.document.unlink_key(self.get("slot"), row))

    # Actor-animation preview (formerly in the dock).
    def set_actor_context(self, game_data=None, replay_document: ReplayDocument | None = None,
                          type_name: Callable[..., Any] | None = None, names: dict | None = None,
                          actor_provider=None) -> None:
        if game_data is not self._actor_game_data or actor_provider is not None:
            self._actor_game_data = game_data
            self.actor_provider = actor_provider or (CinematicActors(game_data) if game_data is not None else None)
            self._invalidate_paths()
        # The window passes its type-name table each playback tick: compare
        # the same table by identity, not entry by entry (thousands of types).
        names = names or {}
        if replay_document is not self.replay_document or type_name != self._actor_type_name \
                or (names is not self._actor_names and names != self._actor_names):
            self._invalidate_paths()
        self.replay_document = replay_document
        self._actor_type_name = type_name
        self._actor_names = names
        self.begin_actor_preview()

    def begin_actor_preview(self) -> None:
        self._actor_results.clear()
        self.actor_notes.clear()
        self.notes_changed.emit()

    def _actor_note(self, text: str) -> None:
        if text and text not in self.actor_notes:
            self.actor_notes.append(text)
        self.notes_changed.emit()

    def resolver(self, objectid: int) -> tuple[float | tuple[float, float, float], ...] | None:
        if self.sidecar is None:
            return None
        try:
            obj = self.sidecar.object(objectid)
        except (KeyError, ValueError):
            return None
        ordinary = obj.position, obj.rotation[2]
        if not self.get("preview_actor_animations") or self.replay_document is None:
            return ordinary
        if objectid in self._actor_results:
            return self._actor_results[objectid]
        frame = self.get("frame")
        start = max((entry.frame for entry in self.replay_document.entries
                     if isinstance(entry, ReplayEntry) and entry.type == "Animation"
                     and objectid in entry.object_ids and entry.frame <= frame), default=None)
        if start is None:
            return ordinary
        provider = self.actor_provider
        if provider is None:
            self._actor_note("Actor attachment unavailable: no game data")
            return ordinary
        name = self._actor_type_name(obj) if self._actor_type_name else self._actor_names.get(obj.type_crc)
        if not name:
            self._actor_note(f"Actor attachment unavailable: type name for object {objectid} is missing")
            return ordinary
        attachment = provider.attachment_position(name, getattr(self.sidecar, "kind", "land") == "space",
                                                  frame - start, obj.position, obj.rotation[2])
        if provider.bone:
            self._actor_note(f"{provider.bone}: {provider.file}")
        elif provider.reason:
            self._actor_note(provider.reason)
        result = (*ordinary, attachment) if attachment is not None else ordinary
        self._actor_results[objectid] = result
        return result

    def preview_colour(self, field: str, rgb: tuple[float, float, float]) -> bool:
        result: bool = super().preview_colour(field, rgb)
        self.updated.emit()
        return result

    def end_colour_preview(self) -> None:
        super().end_colour_preview()
        self.updated.emit()

    def sample(self) -> CinematicSample | None:
        self.begin_actor_preview()
        sample: CinematicSample | None = evaluate(self.document, self.get("frame"), self.resolver) if self.document else None
        preview: tuple[float, float, float] | None = getattr(self.sidecar, "colour_overrides", {}).get("env.fog_color")
        if sample is not None and sample.fog is not None and preview is not None:
            sample = replace(sample, fog=replace(sample.fog, colour=preview))
        return sample

    # Decision 6: V, C and T. Plain setting writes; the registry gates them on an open cinematic.
    def toggle_look_through(self) -> bool:
        return self.set("look_through", not self.get("look_through"))

    def camera_track(self) -> bool:
        return self.set("slot", 0)

    def target_track(self) -> bool:
        return self.set("slot", 1)

    @property
    def actor_game_data(self) -> object | None:
        return self._actor_game_data

    def actor_type_name(self, type_crc: int) -> str:
        return self._actor_names.get(type_crc, "")


def _entry_selected(c: EventsController) -> bool:
    return c.selected_entry() is not None


class EventsController(SequenceController):
    id = "events"
    title = "Replay"
    attribute = "events"
    rail = "Events"
    kind = "replay"
    folder_key = "replayFolder"
    document_class = ReplayDocument
    unsaved_title, unsaved_text = "Unsaved replay", "Save replay changes?"
    open_title, open_pattern = "Open replay", "Game Recordings (*.rec)"
    save_title, save_pattern, suffix = "Save replay", "Game Recordings (*.rec)", ".rec"

    SETTINGS = (
        Setting("player_id", int, 0, "Player ID", "Events", 3,
                choices=tuple((player, str(player)) for player in range(PLAYER_COUNT)),
                tooltip="Only objects owned by this player can be picked for recording events"),
        Setting("frame", int, 0, "Frame", "Events", 0, state_source=StateSource.SESSION, editor_id="timeline",
                local=True, commit_policy=CommitPolicy.EDITING_FINISHED),
        Setting("total_frames", int, 600, "Total Frames", "Events", 1, state_source=StateSource.RECORDS,
                range=(100, 3600), applicability=_open, commit_policy=CommitPolicy.EDITING_FINISHED),
        Setting("entries", object, None, "Events", "Events", 2, state_source=StateSource.RECORDS,
                editor_id="replay_events", applicability=_open),
    )
    COMMANDS = (
        Command("replay.new", "New", "new", target_document="replay"),
        Command("replay.open", "Open", "open", target_document="replay",
                parameters=(Parameter("path", str, "Replay"),)),
        Command("replay.save", "Save", "save", target_document="replay", availability=_open),
        Command("replay.save_as", "Save As", "save_as", target_document="replay",
                parameters=(Parameter("path", str, "Replay"),), availability=_open),
        # Phase 5 Decision 7 (I5): replay playback to Total Frames; the map is never touched (K26).
        Command("replay.play", "Play", "play", target_document="none", availability=_playable),
        Command("replay.pause", "Pause", "pause", target_document="none", availability=_pausable),
        Command("replay.stop", "Stop", "stop", target_document="none",
                availability=lambda c: _when(c.document is not None and
                    (c.clock.state != "stopped" or c.get("frame") != 0), "Already stopped")),
        Command("replay.previous_frame", "Previous", "previous_frame", target_document="none",
                availability=lambda c: _when(c.document is not None and c.get("frame") > 0, "At first frame")),
        Command("replay.next_frame", "Next", "next_frame", target_document="none",
                availability=lambda c: _when(c.document is not None and c.get("frame") < c.last_frame(), "At last frame")),
        Command("replay.add_event", "Add Event", "add_event", target_document="replay", availability=_open),
        Command("replay.delete_event", "Delete Event", "delete_event", target_document="replay",
                availability=lambda c: _when(_entry_selected(c), "Select an event")),
        Command("replay.undo", "Undo", "undo", target_document="replay", availability=_undo),
        Command("replay.redo", "Redo", "redo", target_document="replay", availability=_redo),
        Command("replay.objects_from_selection", "Objects From Selection", "objects_from_selection",
                target_document="replay",
                availability=lambda c: _when(_entry_selected(c) and bool(c.selected_ids()),
                                             "Select an event and objects on the map")),
        Command("replay.target_from_selection", "Target From Selection", "target_from_selection",
                target_document="replay",
                availability=lambda c: _when(c.entry_type() == "Attack" and len(c.selected_ids()) == 1,
                                             "Select an Attack event and one object")),
        Command("replay.position_from_selection", "Position From Selection", "position_from_selection",
                target_document="replay",
                availability=lambda c: _when(c.entry_type() == "Move" and len(c.selected_ids()) == 1,
                                             "Select a Move event and one object")),
    )

    gesture_cancelled = Signal()

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self.destination_drag = None
        # Set while Total Frames writes the replay header, so the cinematic frame-range echo of that write is ignored.
        self._syncing_total: bool = False
        # True while the Events editor is shown; viewport picks then select events by Player ID.
        self.selection_active: bool = False

    @property
    def is_syncing_total(self) -> bool:
        return self._syncing_total

    def preview_state(self) -> ReplayPreview:
        initial_objects: list[ReplayObjectState] = [ReplayObjectState(
            actor.objectid, actor.owner, tuple(actor.position)) for actor in self.sidecar.objects] if self.sidecar else []
        return evaluate_replay(self.document, self.get("frame"), initial_objects)

    def stop(self) -> bool:
        if self.document is None:
            return False
        was_running: bool = self.clock.stop()
        was_displaced: bool = self.get("frame") != self.first_frame()
        if was_displaced:
            self.set("frame", self.first_frame())
        return was_running or was_displaced

    def previous_frame(self) -> bool:
        if self.document is None or self.get("frame") <= 0:
            return False
        self.clock.pause()
        return self.set("frame", self.get("frame") - 1)

    def next_frame(self) -> bool:
        if self.document is None or self.get("frame") >= self.last_frame():
            return False
        self.clock.pause()
        return self.set("frame", self.get("frame") + 1)

    def set_selection_active(self, active: bool) -> None:
        if self.selection_active and not active:
            # Pass 17: leaving Events clears its map selection.
            self.session.set_selection(())
        self.selection_active = active

    def select_object(self, object_id: int | None, *, additive: bool = False) -> None:
        if object_id is None or self.sidecar is None:
            return
        if self.sidecar.object(object_id).owner != self.get("player_id"):
            return
        self.hub.objects.select([object_id], mode="add" if additive else "replace")

    def first_frame(self) -> int:
        return 0

    def last_frame(self) -> int:
        return self.get("total_frames")

    def record_value(self, name: str) -> int | None:
        document = self.document
        if name == "total_frames":
            return document.frame_count if document is not None and document.frame_count is not None else 600
        return document.entries if document is not None else None

    def commit_record(self, name: str, value: int) -> bool:
        if name != "total_frames" or self.document is None:
            return False
        return self._operate(lambda: self.document.set_frame_count(value) or True) is not None

    def document_replaced(self, document: ReplayDocument | None) -> None:
        self.cancel_destination_drag()
        if document is not None and self.sidecar is not None:
            document.set_is_space(self.sidecar.kind == "space")
        if document is not None and document.frame_count:
            # Inventory §16: Load Game Replay sets the cinematic Total Frames
            # (and so End) to the replay's frame count (Decision 17).
            cinematics = getattr(self.hub, "cinematics", None)
            if cinematics is not None:
                self._syncing_total = True
                try:
                    cinematics.set("total_frames", max(FRAME_SPAN, min(MAX_TOTAL_FRAMES, int(document.frame_count))))
                finally:
                    self._syncing_total = False
        self.changed.emit("total_frames")

    def close_transients(self) -> None:
        super().close_transients()
        self.cancel_destination_drag()

    # The selected Move event's destination marker drag (I5).
    def begin_destination_drag(self, row: int) -> bool:
        self.cancel_destination_drag()
        document = self.document
        if document is None:
            self.report("notice", "Open or create a replay file")
            return False
        try:
            entry = document.entry(row)
        except (IndexError, ValueError) as exc:
            self.report("notice", str(exc))
            return False
        if entry.type != "Move":
            self.report("notice", "Only Move events have a destination")
            return False
        self.session.set_record("replay.row", row)
        origin = tuple(map(float, entry.position))
        self.destination_drag = DestinationDrag(row, origin, origin)
        self.report("ok", "")
        return True

    def drag_destination_to(self, x: float, y: float, z: float) -> None:
        if self.destination_drag is not None:
            self.destination_drag.position = (float(x), float(y), float(z))

    def cancel_destination_drag(self) -> None:
        if self.destination_drag is not None:
            self.destination_drag = None
            self.gesture_cancelled.emit()

    def end_destination_drag(self) -> bool:
        drag, self.destination_drag = self.destination_drag, None
        if drag is None or self.document is None or drag.position == drag.origin:
            return False
        index = self._operate(lambda: self.document.set_entry_field(drag.row, "position", drag.position))
        self._select_row(index)
        return index is not None

    def document_edited(self) -> None:
        count: int | None = self.document.frame_count if self.document is not None else None
        if count is not None:
            self._syncing_total = True
            try:
                self.hub.cinematics.set("total_frames", max(FRAME_SPAN, min(MAX_TOTAL_FRAMES, count)))
            finally:
                self._syncing_total = False
        self.changed.emit("total_frames")

    def set_sidecar(self, document) -> None:
        self.sidecar = document
        if self.document is not None:
            self.document.set_is_space(document is not None and document.kind == "space")
        self.request_refresh()

    def before_save(self) -> None:
        if self.sidecar is not None:
            self.document.set_map_path(self.sidecar.path.resolve())

    def after_save(self) -> None:
        self.report("ok", "")

    def new(self) -> None:
        if self.confirm_unsaved():
            path = str(self.sidecar.path.resolve()) if self.sidecar else ""
            self._operate(lambda: self.set_document(ReplayDocument.new(
                path, frame_count=self.hub.cinematics.get("total_frames"),
                is_space=self.sidecar is not None and self.sidecar.kind == "space")))

    def selected_row(self) -> int:
        row = self.session.record("replay.row", -1)
        return -1 if row is None else row

    def selected_entry(self) -> ReplayEntry | None:
        if self.document is not None:
            try:
                return self.document.entry(self.selected_row())
            except (ValueError, IndexError):
                pass
        return None

    def entry_type(self) -> str | None:
        entry = self.selected_entry()
        return entry.type if entry is not None else None

    def selected_ids(self) -> list:
        return sorted(getattr(self.sidecar, "selection", ()))

    def _select_row(self, index: int | None) -> None:
        if index is not None:
            self.session.set_record("replay.row", index)
            # Explicit edits select and seek their result, including when the
            # event moved during sorting. Bare record restoration never seeks.
            self.set("frame", self.document.entry(index).frame)

    def add_event(self, player: int | None = None) -> int | None:
        if self.document is None:
            return None
        if player is None:
            player = self.get("player_id")
        selected_ids: list[int] = self.selected_ids()
        positions: list[tuple[float, float, float]] = [self.sidecar.object(identity).position
            for identity in selected_ids]
        centroid: tuple[float, ...] = (tuple(sum(values) / len(positions) for values in zip(*positions))
            if positions else (0., 0., 0.))

        index: int | None = self._operate(lambda: self.document.add_entry(
            "Move", self.get("frame"), max(0, player), selected_ids, position=centroid))
        self._select_row(index)
        return index

    def delete_event(self):
        return self._operate(lambda: self.document.delete_entry(self.selected_row()))

    def edit_field(self, row: int, field: str, value: int | str) -> int:
        index = self._operate(lambda: self.document.set_entry_field(row, field, value))
        self._select_row(index)
        return index

    def set_hard_point_name(self, row, name: str):
        return self._operate(lambda: self.document.set_entry_field(row, "hard_point", hard_point_crc(name)))

    def objects_from_selection(self):
        return self.edit_field(self.selected_row(), "object_ids", self.selected_ids())

    def target_from_selection(self):
        return self.edit_field(self.selected_row(), "target", self.selected_ids()[0])

    def position_from_selection(self) -> int:
        row = self.selected_row()
        position = self.sidecar.object(self.selected_ids()[0]).position
        return self._operate(lambda: self.document.set_entry_field(row, "position", position))
