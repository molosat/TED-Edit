"""Cinematic Events page for standalone Game Recordings."""


from dataclasses import replace
from typing import TYPE_CHECKING, NamedTuple
from weakref import ref

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QShowEvent, QHideEvent
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDockWidget,
    QDoubleSpinBox, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QSpinBox, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget, QStyledItemDelegate)

from ..replay import EVENT_TYPES, OpaqueEntry, ReplayDocument, hard_point_crc, targetable_hardpoints
from ..replay_preview import ReplayPreview
from ..controllers import Controllers
from .bindings import (ForwardingDock, Links, PendingIdentity, dock_context, document_edit, read_pending, widget_row,
                       pending_value, display_matches, values_equal, PendingEdit, PendingInputError)
from .prompts import QtPrompts

if TYPE_CHECKING:
    from ..document import MapDocument
    from PySide6.QtCore import QSettings
    from ..session import Session
    from .bindings import Binder, _BindingScope


class PreviewInputs(NamedTuple):
    """What preview_state reads. The documents are weak references so a
    hidden page keeps no closed document alive."""
    replay: "ref[ReplayDocument] | None"
    replay_revision: int | None
    frame: int
    map_document: "ref[MapDocument] | None"
    map_revision: int | None


PREVIEW_HEADERS = ("Object", "Player", "Position", "State", "Target / hardpoint", "Animation frame")
MAX_REPLAY_FRAME = (1 << 26) - 1


class UIntSpinBox(QDoubleSpinBox):
    """Qt's signed QSpinBox cannot represent an unsigned object ID or CRC."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDecimals(0)
        self.setRange(0, 4294967295)
        self.setKeyboardTracking(False)

    def value(self):
        return int(super().value())


class PendingReplayDelegate(QStyledItemDelegate):
    def __init__(self, dock):
        super().__init__(dock.table)
        self.dock = dock
        self.active = None

    def createEditor(self, parent, option, index):
        editor = QLineEdit(parent)
        doc = self.dock.document
        self.active = (editor, doc, doc.entry(index.row()), index.column())
        return editor

    def destroyEditor(self, editor, index):
        if self.active is not None and self.active[0] is editor:
            self.active = None
        super().destroyEditor(editor, index)

    def prepare_pending(self, *, preserve_playback=True):
        if self.active is None:
            return []
        editor, doc, record, column = self.active
        if self.dock.document is not doc:
            raise PendingInputError(editor, "events.entries", "The pending edit's document was replaced")
        row = next(i for i, entry in enumerate(doc.entries) if entry is record)
        text = read_pending(editor, "events.entries").strip()
        if text == str(self.dock.entry_values(record)[column]):
            return []
        field = ("frame", "player", "type", "object_ids", "position", "position", "position", "target", "hard_point")[column]

        def read_value(entry):
            if field == "object_ids":
                return [int(v.strip(), 0) for v in text.split(",")] if text else []
            if field == "position":
                value = list(entry.position)
                value[column - 4] = float(text)
                return tuple(value)
            return text if field == "type" else int(text, 0)

        try:
            value = read_value(doc.entry(row))
        except Exception as exc:
            raise PendingInputError(editor, "events.entries", str(exc)) from exc
        current = getattr(doc.entry(row), field)
        if values_equal(value, current):
            return []

        def operation(d, index):
            if values_equal(value, getattr(d.entry(index), field)):
                return index
            return d.set_entry_field(index, field, value)

        edit = document_edit(
            editor, "events.entries", self.dock.controller, doc, "replay", operation,
            identity=PendingIdentity(doc, field, (("record", id(record)),)), value=value,
            row=row, record_key="replay.row", refresh=lambda: self.dock._selection_changed(restore=True))
        return [self.dock._pending_edit(edit) if preserve_playback else edit]

    def setModelData(self, editor, model, index):
        # Use the same validation/commit route during ordinary editing.
        try:
            edits = self.prepare_pending(preserve_playback=False)
            for edit in edits:
                edit.validate()
            for edit in edits:
                self.dock.controller._select_row(edit.commit())
        except Exception as exc:
            self.dock.notice.setText(str(exc))


class EventsDock(ForwardingDock):
    def __init__(self, parent: QWidget | None = None, settings: "QSettings | None" = None,
                 session: "Session | None" = None, controllers: Controllers | None = None,
                 binder: "Binder | _BindingScope | None" = None, *, compact: bool = False) -> None:
        super().__init__("Events", parent)
        self.setObjectName("eventsDock")
        if controllers is None and session is not None and getattr(parent, "controllers", None) is None:
            controllers = Controllers(session, prompts=QtPrompts(parent))
        controllers, binder = dock_context(parent, controllers, binder)
        self._mount(EventsEditor, None, settings=settings, controllers=controllers, binder=binder, compact=compact)

    # The position spins shadow QWidget.x/y on the dock, as they did before the
    # editor was shared; __getattr__ never sees names the class already has.
    x = property(lambda self: self.editor.x)
    y = property(lambda self: self.editor.y)


class EventsEditor(QWidget):
    """Replay file commands, event table and editors for the session's replay;
    shared by the Legacy dock and Modern Tool Details."""
    changed = Signal()
    frame_changed = Signal(int)

    def __init__(self, parent=None, settings=None, controllers=None, binder=None, *, compact=False):
        super().__init__(parent)
        self.setObjectName("eventsEditor")
        self.controllers, self.binder = dock_context(parent, controllers, binder)
        self.binder = self.binder.scope(self)
        self.controller = self.controllers.events
        if settings is not None:
            self.controller.store = settings
        self.settings = self.controller.store
        self.session = self.controllers.session
        self._links = Links()
        self._attached = None
        self._classic_initialized = False
        self._classic_stale: bool = False
        self._syncing_playback = False
        self._frame_edit_target = None
        self._new_event_player: int | None = None
        self._refreshing = False
        # The inputs the preview table last showed; None until it is first built.
        self._shown_preview_inputs: PreviewInputs | None = None
        layout = QVBoxLayout(self)
        # Compact (Modern Tool Details): rows become grids that fit the panel.
        columns = 2 if compact else None
        file_buttons = []
        for label, command_id in (("New", "replay.new"), ("Open", "replay.open"),
                                   ("Save", "replay.save"), ("Save As", "replay.save_as")):
            button = QPushButton(label)
            self.binder.bind_command(button, command_id)
            file_buttons.append(button)
            if label == "Open":
                self.open_button: QPushButton = button
            elif label == "Save":
                self.save_button = button
            elif label == "Save As":
                self.save_as_button = button
        layout.addLayout(widget_row(file_buttons, columns))
        self.filename = QLabel()
        self.map_path = QLabel()
        self.map_path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.filename)
        layout.addWidget(self.map_path)
        header = QHBoxLayout()
        header.addWidget(QLabel("Total Frames"))
        self.total_frames = QSpinBox()
        self.total_frames.setRange(100, 3600)
        self.total_frames.setKeyboardTracking(False)
        self.binder.bind(self.total_frames, "events.total_frames")
        header.addWidget(self.total_frames)
        layout.addLayout(header)
        preview_controls: QGridLayout = QGridLayout()
        preview_controls.addWidget(QLabel("Preview Frame"), 0, 0)
        self.seek_frame: QSpinBox = QSpinBox()
        self.seek_frame.setRange(0, MAX_REPLAY_FRAME)
        self.seek_frame.setKeyboardTracking(False)
        self.seek_frame.setToolTip("Replay frame shown in the viewport preview")
        # A transport control like Frame: it seeks the playback frame when an edit finishes and is never a pending
        # editor of its own, so a display that lags a controller update is not read back as user input.
        self.seek_frame.editingFinished.connect(self._on_seek_frame_editing_finished)
        preview_controls.addWidget(self.seek_frame, 0, 1)
        player_row: int = 1 if compact else 0
        player_column: int = 0 if compact else 2
        preview_controls.addWidget(QLabel("Player ID"), player_row, player_column)
        self.player_id: QComboBox = QComboBox()
        self.binder.bind(self.player_id, "events.player_id")
        preview_controls.addWidget(self.player_id, player_row, player_column + 1)
        layout.addLayout(preview_controls)
        # Phase 5 (I5): replay playback to Total Frames (Decision 7); its own row keeps the page's width.
        playback = []
        for name, label, command_id in (("play", "Play", "replay.play"), ("pause", "Pause", "replay.pause"),
                                        ("stop", "Stop", "replay.stop"),
                                        ("previous", "Previous", "replay.previous_frame"),
                                        ("next", "Next", "replay.next_frame")):
            button = QPushButton(label)
            self.binder.bind_command(button, command_id)
            setattr(self, f"{name}_button", button)
            playback.append(button)
        layout.addLayout(widget_row(playback, columns))
        self.table = QTableWidget(0, 9)
        self.pending_delegate = PendingReplayDelegate(self)
        self.table.setItemDelegate(self.pending_delegate)
        self.table.setHorizontalHeaderLabels(["Frame", "Player", "Type", "Objects", "X", "Y", "Z", "Target", "Hard point"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.table.itemChanged.connect(self._table_edited)
        if compact:
            self.table.setMinimumHeight(160)   # the outer panel scrolls; keep several events visible
        layout.addWidget(self.table)
        editors = QGridLayout()
        self.current_frame = QSpinBox()
        self.current_frame.setRange(0, (1 << 26) - 1)
        self.player = QComboBox()
        self.player.addItems([str(i) for i in range(12)])
        self.type_combo = QComboBox()
        self.type_combo.addItems(EVENT_TYPES)
        self.position_spins = []
        for axis in range(3):
            spin = QDoubleSpinBox()
            spin.setRange(-10000, 10000)
            spin.setDecimals(1)
            spin.setSingleStep(.1)
            spin.setKeyboardTracking(False)
            spin.editingFinished.connect(lambda a=axis: self._position_edited(a))
            self.position_spins.append(spin)
        self.x, self.y, self.z = self.position_spins
        self.target = UIntSpinBox()
        self.hard_point = UIntSpinBox()
        self.hard_point_choices: QComboBox = QComboBox()
        self.hard_point_choices.setAccessibleName("Targetable hardpoints")
        self.hard_point_name = QLineEdit()
        self.hard_point_name.setPlaceholderText("Hard point name; Enter sets CRC")
        widgets = [("Frame", self.current_frame), ("Player", self.player), ("Type", self.type_combo),
                   ("X", self.x), ("Y", self.y), ("Z", self.z), ("Target", self.target),
                   ("Targetable hardpoints", self.hard_point_choices), ("Hard point CRC", self.hard_point), ("Hard point name", self.hard_point_name)]
        per_row = 1 if compact else 3
        for i, (label, widget) in enumerate(widgets):
            widget.setToolTip(f"{label} of the selected event")
            editors.addWidget(QLabel(label), i // per_row, (i % per_row) * 2)
            editors.addWidget(widget, i // per_row, (i % per_row) * 2 + 1)
        layout.addLayout(editors)
        self.current_frame.setKeyboardTracking(False)
        self.current_frame.valueChanged.connect(self._frame_changed)
        self.current_frame.editingFinished.connect(self._finish_frame_edit)
        self.player.currentIndexChanged.connect(self._on_player_changed)
        self.type_combo.currentTextChanged.connect(lambda value: self._edit_selected("type", value))
        self.target.editingFinished.connect(lambda: self._edit_selected("target", self.target.value()))
        self.hard_point.editingFinished.connect(lambda: self._edit_selected("hard_point", self.hard_point.value()))
        self.hard_point_name.returnPressed.connect(self._name_crc)
        self.hard_point_choices.activated.connect(self._on_hardpoint_activated)
        action_buttons = []
        for attr, label, command_id in (("add_button", "Add Event", "replay.add_event"),
                ("delete_button", "Delete Event", "replay.delete_event"),
                ("undo_button", "Undo", "replay.undo"), ("redo_button", "Redo", "replay.redo")):
            button = QPushButton(label)
            setattr(self, attr, button)
            self.binder.bind_command(button, command_id, run=attr != "add_button")
            if attr == "add_button":
                button.clicked.connect(self.add_event)
            action_buttons.append(button)
        layout.addLayout(widget_row(action_buttons, columns))
        selection_buttons = []
        for attr, label, command_id in (("objects_button", "Objects From Selection", "replay.objects_from_selection"),
                ("target_button", "Target From Selection", "replay.target_from_selection"),
                ("position_button", "Position From Selection", "replay.position_from_selection")):
            button = QPushButton(label)
            setattr(self, attr, button)
            self.binder.bind_command(button, command_id)
            selection_buttons.append(button)
        layout.addLayout(widget_row(selection_buttons, 1 if compact else None))
        self.preview_table: QTableWidget = QTableWidget(0, len(PREVIEW_HEADERS))
        self.preview_table.setHorizontalHeaderLabels(PREVIEW_HEADERS)
        self.preview_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        layout.addWidget(QLabel("Recording preview state"))
        layout.addWidget(self.preview_table)
        self.preview_note: QLabel = QLabel("Move arrives immediately; Attack records intent without damage. "
            "Animation shows elapsed frames; Deploy/UnDeploy retain state. Unknown runtime IDs have no map position.")
        self.preview_note.setWordWrap(True)
        layout.addWidget(self.preview_note)
        self.compatibility_note = QLabel()
        layout.addWidget(self.compatibility_note)
        self.notice = QLabel()
        self.notice.setWordWrap(True)
        layout.addWidget(self.notice)
        self.binder.register_editor("events.frame", self.current_frame, prepare=self.prepare_frame_pending)
        self.binder.register_editor("events.entries", self.table, prepare=self.prepare_pending)
        self._links.connect(self.controller.updated, self._on_controller_updated)
        self._links.connect(self.controller.changed, self._on_controller_changed)
        self._links.connect(self.controller.status, self._status)
        self._links.connect(self.session.record_changed, self._record_changed)
        self._links.connect(self.session.document_replaced, self._on_replaced)
        self._links.connect(self.session.playback_changed, self._playback_changed)
        self._attach(self.session.replay_document, keep_position=True)
        self._classic_initialized = True
        self._on_controller_updated()

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self.controller.set_selection_active(True)
        self._refresh_preview_if_changed()

    def hideEvent(self, event: QHideEvent) -> None:
        super().hideEvent(event)
        self.controller.set_selection_active(False)

    def _on_player_changed(self, player: int) -> None:
        if not self._refreshing:
            # Explicit per-event player choices remain usable as the next Add default.
            self._new_event_player = player
            self._edit_selected("player", player)

    def _on_controller_changed(self, name: str) -> None:
        if name == "player_id":
            self._new_event_player = None

    def _on_controller_updated(self) -> None:
        # A hidden page skips the rebuild (about 75 ms for 2,000 map objects);
        # showEvent catches up once, so an edit made meanwhile still shows.
        if self.isVisible():
            self._refresh_preview_if_changed()

    def _read_preview_inputs(self) -> PreviewInputs:
        replay: ReplayDocument | None = self.controller.document
        map_document: MapDocument | None = self.controller.sidecar
        # Every content change bumps a document's revision (map notifications included).
        if replay is None:
            replay_inputs: tuple[ref[ReplayDocument] | None, int | None] = (None, None)
        else:
            replay_inputs = (ref(replay), replay.revision)
        if map_document is None:
            map_inputs: tuple[ref[MapDocument] | None, int | None] = (None, None)
        else:
            map_inputs = (ref(map_document), map_document.revision)
        return PreviewInputs(*replay_inputs, self.controller.get("frame"), *map_inputs)

    def _refresh_preview_if_changed(self) -> None:
        inputs: PreviewInputs = self._read_preview_inputs()
        if inputs == self._shown_preview_inputs:
            return
        self._shown_preview_inputs = inputs
        self._rebuild_preview_table()

    def _rebuild_preview_table(self) -> None:
        preview: ReplayPreview = self.controller.preview_state()
        self.preview_table.setToolTip(f"Opaque recording entries preserved without execution: {preview.opaque_entry_count}")
        self.preview_table.setRowCount(len(preview.objects))
        for row, actor in enumerate(preview.objects):
            status: str = actor.command if actor.is_alive else "Dead"
            if actor.is_deployed:
                status += " / Deployed"
            elapsed: str = (str(preview.frame - actor.animation_start_frame)
                if actor.animation_start_frame is not None else "")
            values: tuple[str, ...] = (str(actor.object_id), str(actor.player), str(actor.position), status,
                f"{actor.target_id} / {actor.hard_point}" if actor.target_id is not None else "", elapsed)
            for column, value in enumerate(values):
                self.preview_table.setItem(row, column, QTableWidgetItem(value))

    @property
    def frame(self):
        return self.session.playback["replay"]







    @property
    def document(self):
        return self.session.replay_document

    def _frame_has_pending_text(self):
        entry = self.selected_entry()
        current = self.session.playback["replay"]
        interpreted = self._frame_edit_target is not None and self._frame_edit_target[0] is self.document \
            and self._frame_edit_target[1] is entry
        if interpreted and entry is not None:
            current = entry.frame
        return ((interpreted or self.current_frame.lineEdit().isModified()
                 or not display_matches(self.current_frame, self.current_frame.value()))
                and not display_matches(self.current_frame, current))

    def _display_playback(self, frame):
        if self._classic_initialized and not self.binder.is_active():
            self._classic_stale = True
            return
        self._syncing_playback = True
        blocked = self.current_frame.blockSignals(True)
        seek_blocked: bool = self.seek_frame.blockSignals(True)
        try:
            self.current_frame.setValue(frame)
            self.seek_frame.setValue(frame)
        finally:
            self.current_frame.blockSignals(blocked)
            self.seek_frame.blockSignals(seek_blocked)
            self._syncing_playback = False

    def _playback_changed(self, kind, frame):
        if kind == "replay" and not self.current_frame.lineEdit().isModified() \
                and display_matches(self.current_frame, self.current_frame.value()) \
                and self._frame_edit_target is None:
            self._display_playback(frame)

    def _frame_changed(self, value):
        if self._syncing_playback or self._refreshing:
            return
        self._frame_edit_target = (self.document, self.selected_entry())
        self.session.set_playback("replay", value)
        self._display_playback(value)
        self.frame_changed.emit(value)

    def _on_seek_frame_editing_finished(self) -> None:
        frame: int = self.seek_frame.value()
        if self._syncing_playback or frame == self.session.playback["replay"]:
            return
        self.session.set_playback("replay", frame)
        self._display_playback(frame)

    def _finish_frame_edit(self):
        if self._syncing_playback or self._refreshing or not self.current_frame.isEnabled() \
                or not self.current_frame.hasAcceptableInput() or not self._frame_has_pending_text():
            return
        value = int(self.current_frame.valueFromText(self.current_frame.cleanText()))
        self._frame_edit_target = None
        self.session.set_playback("replay", value)
        self._display_playback(value)
        self._edit_selected("frame", value)  # harmless with an empty replay

    def release(self):
        if getattr(self, "_attached", None) is not None and self._document_changed in self._attached.callbacks:
            self._attached.callbacks.remove(self._document_changed)
        self._attached = None
        for name in ("_links", "binder"):
            resource = getattr(self, name, None)
            if resource is not None:
                resource.release()

    def set_document(self, document):
        self.session.set_document("replay", document)

    def _on_replaced(self, kind, document):
        if kind == "replay":
            self._attach(document, keep_position=False)

    def _attach(self, document, *, keep_position):
        if self._attached is not None and self._document_changed in self._attached.callbacks:
            self._attached.callbacks.remove(self._document_changed)
        self._attached = document
        if document is not None:
            document.callbacks.append(self._document_changed)
        if not keep_position:
            self.session.set_record("replay.row", -1)
            self.session.set_playback("replay", 0)
        self._frame_edit_target = None
        self._display_playback(self.session.playback["replay"])
        self.notice.clear()
        self._document_changed(restore=keep_position)







    def _document_changed(self, *_, restore=False):
        self.refresh(restore=restore or getattr(self, "_committing_pending", False))
        self.changed.emit()

    @staticmethod
    def entry_values(entry):
        return [entry.frame, entry.player, entry.type, ", ".join(map(str, entry.object_ids)),
                *(f"{v:.1f}" for v in entry.position), entry.target, entry.hard_point]


    def refresh(self, *_arguments: object, restore: bool = True) -> None:
        if not self.binder.is_active():
            self._classic_stale = True
            return
        was_stale: bool = self._classic_stale
        if was_stale:
            self._display_playback(self.session.playback["replay"])
        self._classic_stale = False
        if self._refreshing:
            return
        self._refreshing = True
        try:
            selected: int = (self.session.record("replay.row", -1) if was_stale or not self.table.rowCount()
                             else self.table.currentRow())
            self.table.setRowCount(0)
            doc = self.document
            self.filename.setText((doc.path.name if doc.path else "Untitled.rec") + (" *" if doc.dirty else "")
                                  if doc else "No replay open")
            self.map_path.setText(f"Map: {doc.map_path or ''}" if doc else "Map:")
            entries = doc.entries if doc else []
            self.table.setRowCount(len(entries))
            for row, entry in enumerate(entries):
                opaque = isinstance(entry, OpaqueEntry)
                values = (["", "", "Opaque", f"Chunk 0x{entry.chunk_id:X}", "", "", "", "", ""] if opaque else
                          self.entry_values(entry))
                for column, value in enumerate(values):
                    item = QTableWidgetItem(str(value))
                    enabled = not opaque and column < 9 and (column < 4 or
                        entry.type == "Move" and column in (4, 5, 6) or entry.type == "Attack" and column in (7, 8))
                    if not enabled:
                        item.setFlags(Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled)
                    self.table.setItem(row, column, item)
            if entries:
                self.table.selectRow(min(max(0, selected), len(entries) - 1))
            self.table.resizeColumnsToContents()
            notes = []
            if any(e.type in ("Deploy", "UnDeploy") for e in entries):
                notes.append("Petroglyph drops Deploy and UnDeploy when loading a replay.")
            if any(e.type == "Kill" for e in entries):
                notes.append("The game has no Kill event: Kill plays only in Petroglyph's editor and game replays skip it.")
            if doc and doc.is_game_recording:
                notes.append("Game recording: object IDs are the game's runtime IDs, not map objectids.")
            self.compatibility_note.setText("\n".join(notes))
        finally:
            self._refreshing = False
        self._selection_changed(restore=restore)

    def _selection_changed(self, *, restore=False):
        if self._refreshing:
            return
        self.session.set_record("replay.row", self.table.currentRow())
        self._refreshing = True
        try:
            entry = self.selected_entry()
            if self._frame_edit_target is not None and (self._frame_edit_target[0] is not self.document
                                                       or self._frame_edit_target[1] is not entry):
                self._frame_edit_target = None
            if entry:
                if not restore:  # an actual user row selection preserves today's seek behaviour
                    self._frame_edit_target = None
                    self.session.set_playback("replay", entry.frame)
                    self._display_playback(entry.frame)
                self.player.setCurrentIndex(entry.player if entry.player < 12 else -1)
                self.type_combo.setCurrentText(entry.type)
                for spin, value in zip(self.position_spins, entry.position):
                    spin.setValue(value)
                self.target.setValue(entry.target)
                self.hard_point.setValue(entry.hard_point)
            self.hard_point_name.clear()
        finally:
            self._refreshing = False
        self.update_buttons()
        self.frame_changed.emit(self.frame)

    def update_buttons(self):
        doc = self.document
        entry = self.selected_entry()
        ids = self.selected_ids()
        opaque = doc is not None and 0 <= self.table.currentRow() < len(doc.entries) and entry is None
        for widget in (self.current_frame, self.player, self.type_combo):
            widget.setEnabled(doc is not None and not opaque)
        self.seek_frame.setEnabled(doc is not None)
        move, attack = entry is not None and entry.type == "Move", entry is not None and entry.type == "Attack"
        for widget in self.position_spins:
            widget.setEnabled(move)
        self._refresh_hardpoint_choices()
        for widget in (self.target, self.hard_point, self.hard_point_name):
            widget.setEnabled(attack)
        self.controller.request_refresh()

    def _refresh_hardpoint_choices(self) -> None:
        self.hard_point_choices.clear()
        entry = self.selected_entry()
        map_document = self.controller.sidecar
        game_data = self.controllers.cinematics.actor_game_data
        if entry is None or entry.type != "Attack" or map_document is None or game_data is None:
            self.hard_point_choices.setEnabled(False)
            return
        try:
            target = map_document.object(entry.target)
            type_name: str = self.controllers.cinematics.actor_type_name(target.type_crc)
            names: tuple[str, ...] = targetable_hardpoints(game_data, type_name) if type_name else ()
        except (KeyError, ValueError, FileNotFoundError) as exc:
            self.notice.setText(f"Hardpoints unavailable: {exc}")
            names = ()
        for name in names:
            self.hard_point_choices.addItem(name, hard_point_crc(name))
        self.hard_point_choices.setCurrentIndex(self.hard_point_choices.findData(entry.hard_point))
        self.hard_point_choices.setEnabled(bool(names))

    def _on_hardpoint_activated(self, index: int) -> None:
        if index >= 0:
            self._edit_selected("hard_point", self.hard_point_choices.itemData(index))

    def _edit_selected(self, field, value):
        entry = self.selected_entry()
        if not self._refreshing and entry is not None and not values_equal(getattr(entry, field), value):
            return self.edit_field(self.table.currentRow(), field, value)


    def _table_edited(self, item):
        if self._refreshing:
            return
        def operation():
            column, row = item.column(), item.row()
            field = ("frame", "player", "type", "object_ids", "position", "position", "position", "target", "hard_point")[column]
            text = item.text().strip()
            if field == "object_ids":
                value = [int(v.strip(), 0) for v in text.split(",")] if text else []
            elif field == "position":
                value = list(self.document.entry(row).position)
                value[column - 4] = float(text)
            else:
                value = text if field == "type" else int(text, 0)
            index = self.document.set_entry_field(row, field, value)
            self.controller._select_row(index)
        self._operate(operation)

    def _position_edited(self, axis):
        entry = self.selected_entry()
        if entry and not self._refreshing:
            value = pending_value(self.position_spins[axis], "events.entries", entry.position[axis])
            position = list(entry.position)
            position[axis] = value
            if not values_equal(position, entry.position):
                self._edit_selected("position", position)

    @property
    def map_document(self):
        return self.controller.sidecar

    def selected_entry(self):
        return self.controller.selected_entry()

    def selected_ids(self):
        return self.controller.selected_ids()

    def set_map_document(self, document):
        self.controller.set_sidecar(document)

    def folder(self):
        return self.controller.folder()

    def confirm_unsaved(self):
        return self.controller.confirm_unsaved()

    def new_replay(self, *_):
        self.controller.new()

    def open_replay(self, path):
        return self.controller.open(path)

    def choose_open(self, *_):
        return self.controller.open()

    def save(self, *_):
        return self.controller.save()

    def save_path(self, path):
        return self.controller.save_path(path)

    def save_as(self, *_):
        return self.controller.save_as()

    def _operate(self, operation):
        return self.controller._operate(operation)

    def _run(self, command_id):
        if self.controllers.registry.state(command_id).enabled:
            return self.controllers.registry.run(command_id)
        return None

    def edit_field(self, row, field, value):
        if not self._refreshing:
            return self.controller.edit_field(row, field, value)

    def add_event(self, *_):
        if self.document is not None:
            self.controller.add_event(self._new_event_player)

    def delete_event(self, *_):
        return self._run("replay.delete_event")

    def undo(self, *_):
        self.controller.undo()

    def redo(self, *_):
        self.controller.redo()

    def objects_from_selection(self, *_):
        return self._run("replay.objects_from_selection")

    def target_from_selection(self, *_):
        return self._run("replay.target_from_selection")

    def position_from_selection(self, *_):
        return self._run("replay.position_from_selection")

    def _name_crc(self):
        if self.hard_point_name.isEnabled():
            self.controller.set_hard_point_name(self.table.currentRow(), self.hard_point_name.text())

    def _status(self, level, text):
        if level == "notice":
            self.refresh()
            self.notice.setText(text)
        elif level == "ok":
            self.notice.clear()
            self._selection_changed(restore=True)

    def _record_changed(self, key, value):
        if key == "replay.row" and value is not None and value >= 0 and value != self.table.currentRow() \
                and value < self.table.rowCount():
            blocked = self.table.blockSignals(True)
            try:
                self.table.selectRow(value)
            finally:
                self.table.blockSignals(blocked)
            self._selection_changed(restore=True)  # controller record restoration must not seek

    def _commit_prepared_frame(self, document, frame):
        if self.document is not document:
            raise ValueError("The pending playback document was replaced")
        self._frame_edit_target = None
        self.session.set_playback("replay", frame)
        self._display_playback(frame)

    def prepare_frame_pending(self):
        widget = self.current_frame
        if not widget.isEnabled():
            return []
        frame = read_pending(widget, "events.frame")  # validate even with no selected entry
        if not self._frame_has_pending_text():
            return []
        doc, row, entry = self.document, self.table.currentRow(), self.selected_entry()
        edits = [PendingEdit(widget, "events.frame", lambda: None,
                             lambda: self._commit_prepared_frame(doc, frame),
                             identity=PendingIdentity(None, "events.frame"), value=frame)]
        if entry is not None and frame != entry.frame:
            edits.append(document_edit(widget, "events.frame", self.controller, doc, "replay",
                                       lambda d, i: d.set_entry_field(i, "frame", frame),
                                       identity=PendingIdentity(doc, "frame", (("record", id(entry)),)), value=frame, row=row,
                                       record_key="replay.row"))
        return [self._pending_edit(edit) for edit in edits]

    def prepare_pending(self):
        doc, row = self.document, self.table.currentRow()
        edits = self.pending_delegate.prepare_pending()
        if doc is None or row < 0 or self.selected_entry() is None:
            return [self._pending_edit(edit) for edit in edits]
        entry = doc.entry(row)
        for widget, field in ((self.target, "target"), (self.hard_point, "hard_point")):
            if widget.isEnabled():
                value = pending_value(widget, "events.entries", getattr(entry, field))
                if not values_equal(value, getattr(entry, field)):
                    edits.append(document_edit(widget, "events.entries", self.controller, doc, "replay",
                                               lambda d, i, f=field, v=value: d.set_entry_field(i, f, v),
                                               identity=PendingIdentity(doc, field, (("record", id(entry)),)), value=value, row=row))
        if all(spin.isEnabled() for spin in self.position_spins):
            position = tuple(pending_value(spin, "events.entries", old)
                             for spin, old in zip(self.position_spins, entry.position))
            if not values_equal(position, entry.position):
                edits.append(document_edit(self.x, "events.entries", self.controller, doc, "replay",
                                           lambda d, i: d.set_entry_field(i, "position", position),
                                           identity=PendingIdentity(doc, "position", (("record", id(entry)),)), value=position, row=row,
                                           refresh=lambda: self._selection_changed(restore=True)))
        if self.hard_point_name.isEnabled() and self.hard_point_name.text():
            try:
                value = hard_point_crc(self.hard_point_name.text())
            except Exception as exc:
                raise PendingInputError(self.hard_point_name, "events.entries", str(exc)) from exc
            if value != entry.hard_point:
                edits.append(document_edit(self.hard_point_name, "events.entries", self.controller, doc, "replay",
                                           lambda d, i, v=value: d.set_entry_field(i, "hard_point", v),
                                           identity=PendingIdentity(doc, "hard_point", (("record", id(entry)),)), value=value, row=row))
        return [self._pending_edit(edit) for edit in edits]

    def _pending_edit(self, edit):
        commit = edit.commit

        def preserving_commit():
            previous = getattr(self, "_committing_pending", False)
            self._committing_pending = True
            try:
                return commit()
            finally:
                self._committing_pending = previous

        return replace(edit, commit=preserving_commit)
