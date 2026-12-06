"""Shell-independent owner of the map, cinematic and replay documents.

the design notes recorded test results: the session holds each document (and through it
the path, dirty state and undo history), the object selection in pick order,
the selected records of the record editors and the playback positions.
Docks, controllers and shells read and write these here; none of them owns a
document, so a shell can be rebuilt without losing anything.
"""

from dataclasses import dataclass

from PySide6.QtCore import QObject, Signal

KINDS = ("map", "cinematic", "replay")


def _history(kind, document):
    if document is None:
        return 0, 0, ()
    if kind == "map":
        history = getattr(document, "history", None)
        if history is None:
            return 0, 0, ()
        return len(history._undo), len(history._redo), tuple(history.labels)
    return len(getattr(document, "_undo", ())), len(getattr(document, "_redo", ())), ()


@dataclass(frozen=True)
class DocumentState:
    kind: str
    identity: int | None
    path: str | None
    dirty: bool
    undo_depth: int
    redo_depth: int
    undo_labels: tuple


@dataclass(frozen=True)
class SessionSnapshot:
    documents: tuple
    selection: tuple
    records: tuple
    playback: tuple
    target: str

    def document(self, kind):
        return next(state for state in self.documents if state.kind == kind)


class Session(QObject):
    # set_document (MainWindow opening or closing the map, the cinematic and replay editors, the sequences
    # controller); heard by every tool controller, MainWindow's budget readout, the minimap, the prefab panel,
    # the viewport mirror, the asset browser, slot usage, both editor docks, the settings and object editors,
    # and the shells (classic pane, toolbars and page editors; modern shell, context bar, history, outliner,
    # selection, right panel).
    document_replaced = Signal(str, object)
    # a document's own edit callback, installed by set_document; heard by the controllers first, then
    # MainWindow (budget readout, Undo/Redo actions), the minimap, the viewport mirror, the controls, docks,
    # slot usage, the classic pane, the history tab, the right panel and the shells' revision counter.
    document_edited = Signal(str, object)
    # a document history's callback (undo, redo, a dropped entry); heard by the checkpoints and
    # generators controllers, MainWindow's Undo/Redo actions, the history tab and the right panel.
    history_changed = Signal(str, object)
    # set_selection (ObjectsController picks, the sequences controller, MainWindow, the classic lazy dock
    # restoring a layout, set_document clearing it when the map is replaced); heard by MainWindow (views,
    # object status), the overlays controller, the object and page editors, the classic pane and status bar,
    # the context bar, the modern shell, the outliner and selection tabs, and the shells' revision counter.
    selection_changed = Signal(tuple)
    # set_record (the cinematic and replay editors, the sequences controller, bindings), and the classic
    # lazy dock re-emits it directly when it restores a layout; heard by the sequences controller, both
    # editor docks, the classic cinematic page and the shells' revision counter.
    record_changed = Signal(str, object)
    # set_playback (the cinematic and replay editors, the sequences controller, the interface switch, the
    # classic lazy dock); heard by the sequences controller, both editor docks, the classic pane and the
    # shells' revision counter.
    playback_changed = Signal(str, int)
    # set_target (after an edit, when the target document closes, a controller applying a pending edit, the history
    # tab picking a document, the classic lazy dock); heard by MainWindow's Undo/Redo actions and the history tab.
    target_changed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.documents = dict.fromkeys(KINDS)
        self._listeners = {}
        self._history_listeners = {}
        self.selection = ()
        self.records = {}
        self.playback = {"cinematic": 0, "replay": 0}
        self.target = "map"

    @property
    def map_document(self):
        return self.documents["map"]

    @property
    def cinematic_document(self):
        return self.documents["cinematic"]

    @property
    def replay_document(self):
        return self.documents["replay"]

    def document(self, kind):
        return self.documents[kind]

    def set_document(self, kind, document):
        if kind not in KINDS:
            raise ValueError(f"Unknown document kind: {kind}")
        old = self.documents[kind]
        listener = self._listeners.pop(kind, None)
        callbacks = getattr(old, "callbacks", None)
        if listener is not None and callbacks is not None and listener in callbacks:
            callbacks.remove(listener)
        listener = self._history_listeners.pop(kind, None)
        callbacks = getattr(getattr(old, "history", None), "callbacks", None)
        if listener is not None and callbacks is not None and listener in callbacks:
            callbacks.remove(listener)
        self.documents[kind] = document
        callbacks = getattr(document, "callbacks", None)
        if callbacks is not None:
            def listener(changed, kind=kind):
                # A brush stamp: the stroke's closing change brings the whole
                # edit (MapDocument._stroke_closed). Objects placed or moved
                # inside a stroke reach the controllers at once.
                change = getattr(changed, "change", None)
                if (change is not None and change.stroke_active and not change.objects
                        and not change.families and not change.settings_changed):
                    return
                # The last edited document is the one Undo and Redo act on, so a
                # pinned cinematic edit is undone before the map's last stroke.
                # A save is not an edit.
                if not getattr(changed, "saving", False):
                    self.set_target(kind)
                self.document_edited.emit(kind, changed)
            # First, so controllers see an edit before the views and docks do.
            callbacks.insert(0, listener)
            self._listeners[kind] = listener
        callbacks = getattr(getattr(document, "history", None), "callbacks", None)
        if callbacks is not None:
            def history_listener(changed, kind=kind):
                self.history_changed.emit(kind, changed)
            callbacks.append(history_listener)
            self._history_listeners[kind] = history_listener
        if kind == "map" and old is not document:
            self.set_selection(())
        if document is None and self.target == kind:
            self.set_target("map")
        self.document_replaced.emit(kind, document)

    def path(self, kind):
        return getattr(self.documents[kind], "path", None)

    def dirty(self, kind):
        document = self.documents[kind]
        return bool(document is not None and document.dirty)

    def dirty_kinds(self):
        return tuple(kind for kind in KINDS if self.dirty(kind))

    def can_undo(self, kind):
        document = self.documents[kind]
        return bool(document is not None and document.can_undo)

    def can_redo(self, kind):
        document = self.documents[kind]
        return bool(document is not None and document.can_redo)

    def undo(self, kind):
        return bool(self.can_undo(kind) and self.documents[kind].undo())

    def redo(self, kind):
        return bool(self.can_redo(kind) and self.documents[kind].redo())

    def history_entries(self, kind) -> tuple[list[str], int]:
        document = self.document(kind)
        if document is None: return [], 0
        if kind == "map":
            undo, redo = document.history.entries()
            return list(undo + redo), len(undo)
        cursor = len(document._undo)
        return [f"Edit {i+1}" for i in range(cursor+len(document._redo))], cursor

    def jump(self, kind, index) -> bool:
        if any(getattr(getattr(doc, "history", None), "stroke", None) is not None for doc in self.documents.values()):
            return False
        labels, cursor = self.history_entries(kind)
        if not 0 <= index <= len(labels) or self.document(kind) is None: return False
        while cursor > index:
            if not self.undo(kind): return False
            cursor -= 1
        while cursor < index:
            if not self.redo(kind): return False
            cursor += 1
        return True

    def set_selection(self, ids):
        ids = tuple(dict.fromkeys(ids))
        if self.map_document is not None:
            self.map_document.selection = set(ids)
        if ids != self.selection:
            self.selection = ids
            self.selection_changed.emit(ids)

    def reconcile_selection(self, valid_ids):
        valid = set(valid_ids)
        self.set_selection(oid for oid in self.selection if oid in valid)

    def record(self, key, default=None):
        return self.records.get(key, default)

    def set_record(self, key, value):
        if self.records.get(key, object()) != value:
            self.records[key] = value
            self.record_changed.emit(key, value)

    def set_playback(self, kind, frame):
        frame = int(frame)
        if self.playback.get(kind) != frame:
            self.playback[kind] = frame
            self.playback_changed.emit(kind, frame)

    def set_target(self, kind):
        if kind not in KINDS:
            raise ValueError(f"Unknown document kind: {kind}")
        if kind != self.target:
            self.target = kind
            self.target_changed.emit(kind)

    def snapshot(self):
        states = []
        for kind in KINDS:
            document = self.documents[kind]
            undo, redo, labels = _history(kind, document)
            path = getattr(document, "path", None)
            states.append(DocumentState(kind, None if document is None else id(document),
                                        None if path is None else str(path),
                                        self.dirty(kind), undo, redo, labels))
        return SessionSnapshot(tuple(states), self.selection, tuple(sorted(self.records.items())),
                               tuple(sorted(self.playback.items())), self.target)
