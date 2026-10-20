"""Cinematics (.tec) and Events (.rec) (the design notes recorded test results).

The session owns the documents, playback frames, track slot and selected rows
(verification criteria). These controllers own the file flows, the edit commands and their
availability, the sidecar map and the actor-animation preview. Failures report
at the "notice" level: Legacy shows them in the dock's notice label, as before.
"""

from pathlib import Path

from PySide6.QtCore import Signal

from ..cinematic import TRACK_NAMES, CinematicDocument
from ..cinematic_actors import CinematicActors
from ..cinematic_eval import evaluate
from ..replay import ReplayDocument, ReplayEntry, hard_point_crc
from .base import ToolController
from .schema import Applicability, Command, CommitPolicy, Parameter, Setting, StateSource


def _when(condition, reason):
    return Applicability.when(condition, reason)


class SequenceController(ToolController):
    updated = Signal()

    kind = ""
    folder_key = ""
    document_class = None
    unsaved_title = unsaved_text = ""
    open_title = save_title = open_pattern = save_pattern = suffix = ""

    def __init__(self, hub):
        super().__init__(hub)
        self.sidecar = None
        self.store = None
        self._folder = None

    def attached(self):
        if self.store is None:
            self.store = getattr(self.host, "settings", None)
        self.session.document_replaced.connect(self._replaced)
        self.session.document_edited.connect(self._edited)
        self.session.playback_changed.connect(self._played)

    @property
    def document(self):
        return self.session.document(self.kind)

    def _replaced(self, kind, document):
        if kind == self.kind:
            self.document_replaced(document)
            self.request_refresh()
            self.updated.emit()

    def _edited(self, kind, document):
        if kind == self.kind:
            self.document_edited()
            self.request_refresh()
            self.updated.emit()

    def _played(self, kind, frame):
        if kind == self.kind:
            self.frame_moved()
            self.changed.emit("frame")
            self.updated.emit()

    def document_replaced(self, document):
        pass

    def document_edited(self):
        pass

    def frame_moved(self):
        pass

    def get(self, name):
        if name == "frame":
            return self.session.playback[self.kind]
        return super().get(name)

    def set(self, name, value, *, force=False):
        if name == "frame":
            self.session.set_playback(self.kind, int(value))
            return True
        return super().set(name, value, force=force)

    def set_sidecar(self, document):
        self.sidecar = document
        self.hub.request_refresh(self)

    def set_document(self, document):
        self.session.set_document(self.kind, document)

    def folder(self):
        if self.store is not None and (last := self.store.value(self.folder_key)):
            return str(last)
        if self._folder:
            return str(self._folder)
        if self.sidecar is not None:
            return str(self.sidecar.path.parent)
        return ""

    def _remember(self, path):
        self._folder = Path(path).parent
        if self.store is not None:
            self.store.setValue(self.folder_key, str(self._folder))

    def _operate(self, operation):
        try:
            result = operation()
        except Exception as exc:
            self.report("notice", str(exc))
            return None
        self.report("ok", "")
        return result

    def confirm_unsaved(self):
        document = self.document
        if document is None or not document.dirty:
            return True
        answer = self.prompts.ask(self.unsaved_title, self.unsaved_text)
        return self.save() if answer == "Save" else answer == "Discard"

    def open(self, path=None):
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

    def save(self):
        document = self.document
        if document is None:
            return False
        return self.save_as() if document.path is None else self.save_path(document.path)

    def save_as(self, path=None):
        if self.document is None:
            return False
        if path is None:
            path = self.prompts.choose_save(self.save_title, self.folder(), self.save_pattern)
            if not path:
                return False
        if not Path(path).suffix:
            path = str(path) + self.suffix
        return self.save_path(path)

    def save_path(self, path):
        try:
            self.before_save()
            self.document.save(path)
        except Exception as exc:
            self.report("notice", str(exc))
            return False
        self._remember(path)
        self.after_save()
        return True

    def before_save(self):
        pass

    def after_save(self):
        pass

    def undo(self):
        return bool(self.document is not None and self.document.undo())

    def redo(self):
        return bool(self.document is not None and self.document.redo())


def _open(c):
    return _when(c.document is not None, f"Open or create a {c.title.lower()} file")


def _undo(c):
    return _when(c.document is not None and c.document.can_undo, "Nothing to undo")


def _redo(c):
    return _when(c.document is not None and c.document.can_redo, "Nothing to redo")


def _file_commands(prefix, label):
    path = (Parameter("path", str, label),)
    return (
        Command(f"{prefix}.new", "New", "new", target_document=prefix, transaction_boundary="file"),
        Command(f"{prefix}.open", "Open", "open", target_document=prefix, parameters=path, transaction_boundary="file"),
        Command(f"{prefix}.save", "Save", "save", target_document=prefix, transaction_boundary="file"),
        Command(f"{prefix}.save_as", "Save As", "save_as", target_document=prefix, parameters=path,
                transaction_boundary="file"),
    )


def _key_command(test, reason):
    return lambda c: _when(test(c), reason)


def _position_key(c):
    return c.current_key() is not None and c.get("slot") in (0, 1)


class CinematicsController(SequenceController):
    notes_changed = Signal()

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
                surface="bar"),
        Setting("keys", object, None, "Keys", "Cinematic", 2, state_source=StateSource.RECORDS,
                editor_id="cinematic_keys", applicability=_open),
        Setting("look_through", bool, False, "Look Through Camera (3D)", "Cinematic", 3, applicability=_open),
        Setting("preview_actor_animations", bool, True, "Preview actor animations", "Cinematic", 4),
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
    )

    def __init__(self, hub):
        super().__init__(hub)
        self.actor_provider = self.replay_document = self._actor_game_data = None
        self._actor_type_name = None
        self._actor_names = {}
        self._actor_results = {}
        self.actor_notes = []

    def attached(self):
        super().attached()
        self.session.record_changed.connect(self._record_changed)
        self.changed.connect(self._setting_changed)

    def _record_changed(self, key, value):
        if key == "cinematic.slot":
            self.changed.emit("slot")
        elif key == "cinematic.row":
            self.request_refresh()

    def _setting_changed(self, name):
        if name == "preview_actor_animations":
            self.begin_actor_preview()
        if name in ("look_through", "preview_actor_animations"):
            self.updated.emit()

    def get(self, name):
        if name == "slot":
            return self.session.record("cinematic.slot")
        return super().get(name)

    def set(self, name, value, *, force=False):
        if name == "slot":
            self.session.set_record("cinematic.slot", value)
            return True
        return super().set(name, value, force=force)

    def record_value(self, name):
        document, slot = self.document, self.get("slot")
        return document.slot(slot).records if document is not None and slot is not None else None

    def commit_record(self, name, value):
        return False  # key edits go through edit_field

    def document_replaced(self, document):
        self.begin_actor_preview()
        if document is None:
            self.set("look_through", False)

    def document_edited(self):
        self.begin_actor_preview()

    def frame_moved(self):
        self.begin_actor_preview()

    def set_sidecar(self, document):
        self.sidecar = document
        self.begin_actor_preview()
        self.hub.request_refresh(self)

    def new(self):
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

    def _select_row(self, index):
        if index is not None:
            self.session.set_record("cinematic.row", index)

    def add_key(self):
        index = self._operate(lambda: self.document.add_key(self.get("slot"), self.get("frame")))
        self._select_row(index)
        return index

    def delete_key(self):
        row = self.session.record("cinematic.row", -1)
        return self._operate(lambda: self.document.delete_key(self.get("slot"), row))

    def edit_field(self, row, field, value, axis=None):
        def operation():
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
    def set_actor_context(self, game_data=None, replay_document=None, type_name=None, names=None,
                          actor_provider=None):
        if game_data is not self._actor_game_data or actor_provider is not None:
            self._actor_game_data = game_data
            self.actor_provider = actor_provider or (CinematicActors(game_data) if game_data is not None else None)
        self.replay_document = replay_document
        self._actor_type_name = type_name
        self._actor_names = names or {}
        self.begin_actor_preview()

    def begin_actor_preview(self):
        self._actor_results.clear()
        self.actor_notes.clear()
        self.notes_changed.emit()

    def _actor_note(self, text):
        if text and text not in self.actor_notes:
            self.actor_notes.append(text)
        self.notes_changed.emit()

    def resolver(self, objectid):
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

    def sample(self):
        self.begin_actor_preview()
        return evaluate(self.document, self.get("frame"), self.resolver) if self.document else None


def _entry_selected(c):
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
        Setting("frame", int, 0, "Frame", "Events", 0, state_source=StateSource.SESSION, editor_id="timeline"),
        Setting("total_frames", int, 600, "Total Frames", "Events", 1, state_source=StateSource.RECORDS,
                range=(100, 3600), applicability=_open, commit_policy=CommitPolicy.EDITING_FINISHED),
        Setting("entries", object, None, "Events", "Events", 2, state_source=StateSource.RECORDS,
                editor_id="replay_events", applicability=_open),
    )
    COMMANDS = (
        Command("replay.new", "New", "new", target_document="replay", transaction_boundary="file"),
        Command("replay.open", "Open", "open", target_document="replay", parameters=(Parameter("path", str, "Replay"),),
                transaction_boundary="file"),
        Command("replay.save", "Save", "save", target_document="replay", availability=_open,
                transaction_boundary="file"),
        Command("replay.save_as", "Save As", "save_as", target_document="replay",
                parameters=(Parameter("path", str, "Replay"),), availability=_open, transaction_boundary="file"),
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

    def record_value(self, name):
        document = self.document
        if name == "total_frames":
            return document.frame_count if document is not None and document.frame_count is not None else 600
        return document.entries if document is not None else None

    def commit_record(self, name, value):
        if name != "total_frames" or self.document is None:
            return False
        return self._operate(lambda: self.document.set_frame_count(value) or True) is not None

    def document_replaced(self, document):
        if document is not None and self.sidecar is not None:
            document.set_is_space(self.sidecar.kind == "space")
        self.changed.emit("total_frames")

    def document_edited(self):
        self.changed.emit("total_frames")

    def set_sidecar(self, document):
        self.sidecar = document
        if self.document is not None:
            self.document.set_is_space(document is not None and document.kind == "space")
        self.request_refresh()

    def before_save(self):
        if self.sidecar is not None:
            self.document.set_map_path(self.sidecar.path.resolve())

    def after_save(self):
        self.report("ok", "")

    def new(self):
        if self.confirm_unsaved():
            path = str(self.sidecar.path.resolve()) if self.sidecar else ""
            self._operate(lambda: self.set_document(ReplayDocument.new(
                path, is_space=self.sidecar is not None and self.sidecar.kind == "space")))

    def selected_row(self):
        row = self.session.record("replay.row", -1)
        return -1 if row is None else row

    def selected_entry(self):
        if self.document is not None:
            try:
                return self.document.entry(self.selected_row())
            except (ValueError, IndexError):
                pass
        return None

    def entry_type(self):
        entry = self.selected_entry()
        return entry.type if entry is not None else None

    def selected_ids(self):
        return sorted(getattr(self.sidecar, "selection", ()))

    def _select_row(self, index):
        if index is not None:
            self.session.set_record("replay.row", index)
            # Explicit edits select and seek their result, including when the
            # event moved during sorting. Bare record restoration never seeks.
            self.set("frame", self.document.entry(index).frame)

    def add_event(self, player=None):
        if self.document is None:
            return None
        if player is None:
            entry = self.selected_entry()
            player = entry.player if entry is not None else 0
        # Default Move at the origin; selected IDs and current player/frame are retained.
        index = self._operate(lambda: self.document.add_entry("Move", self.get("frame"), max(0, player),
                                                              self.selected_ids()))
        self._select_row(index)
        return index

    def delete_event(self):
        return self._operate(lambda: self.document.delete_entry(self.selected_row()))

    def edit_field(self, row, field, value):
        index = self._operate(lambda: self.document.set_entry_field(row, field, value))
        self._select_row(index)
        return index

    def set_hard_point_name(self, row, name):
        return self._operate(lambda: self.document.set_entry_field(row, "hard_point", hard_point_crc(name)))

    def objects_from_selection(self):
        return self.edit_field(self.selected_row(), "object_ids", self.selected_ids())

    def target_from_selection(self):
        return self.edit_field(self.selected_row(), "target", self.selected_ids()[0])

    def position_from_selection(self):
        row = self.selected_row()
        position = self.sidecar.object(self.selected_ids()[0]).position
        return self._operate(lambda: self.document.set_entry_field(row, "position", position))
