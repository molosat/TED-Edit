"""Cinematic Events page for standalone Game Recordings."""


from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDockWidget,
    QDoubleSpinBox, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QSpinBox, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget)

from ..replay import EVENT_TYPES, OpaqueEntry
from ..controllers import Controllers
from .bindings import Links, dock_context
from .prompts import QtPrompts


class UIntSpinBox(QDoubleSpinBox):
    """Qt's signed QSpinBox cannot represent an unsigned object ID or CRC."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDecimals(0)
        self.setRange(0, 4294967295)
        self.setKeyboardTracking(False)

    def value(self):
        return int(super().value())


class EventsDock(QDockWidget):
    changed = Signal()
    frame_changed = Signal(int)

    def __init__(self, parent=None, settings=None, session=None, controllers=None, binder=None):
        super().__init__("Events", parent)
        self.setObjectName("eventsDock")
        if controllers is None and session is not None and getattr(parent, "controllers", None) is None:
            controllers = Controllers(session, prompts=QtPrompts(parent))
        self.controllers, self.binder = dock_context(parent, controllers, binder)
        self.binder = self.binder.scope(self)
        self.controller = self.controllers.events
        if settings is not None:
            self.controller.store = settings
        self.settings = self.controller.store
        self.session = self.controllers.session
        self._links = Links()
        self._attached = None
        self._syncing_playback = False
        self._frame_display_text = None
        self._frame_user_changed = False
        self._refreshing = False
        body = QWidget()
        layout = QVBoxLayout(body)
        file_row = QHBoxLayout()
        for label, command_id in (("New", "replay.new"), ("Open", "replay.open"),
                                   ("Save", "replay.save"), ("Save As", "replay.save_as")):
            button = QPushButton(label)
            self.binder.bind_command(button, command_id)
            file_row.addWidget(button)
            if label == "Save":
                self.save_button = button
            elif label == "Save As":
                self.save_as_button = button
        layout.addLayout(file_row)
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
        self.table = QTableWidget(0, 9)
        self.table.setHorizontalHeaderLabels(["Frame", "Player", "Type", "Objects", "X", "Y", "Z", "Target", "Hard point"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.table.itemChanged.connect(self._table_edited)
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
        self.hard_point_name = QLineEdit()
        self.hard_point_name.setPlaceholderText("Hard point name; Enter sets CRC")
        widgets = [("Frame", self.current_frame), ("Player", self.player), ("Type", self.type_combo),
                   ("X", self.x), ("Y", self.y), ("Z", self.z), ("Target", self.target),
                   ("Hard point", self.hard_point), ("Hard point name", self.hard_point_name)]
        for i, (label, widget) in enumerate(widgets):
            editors.addWidget(QLabel(label), i // 3, (i % 3) * 2)
            editors.addWidget(widget, i // 3, (i % 3) * 2 + 1)
        layout.addLayout(editors)
        self.current_frame.setKeyboardTracking(False)
        self.current_frame.valueChanged.connect(self._frame_changed)
        self.current_frame.editingFinished.connect(self._finish_frame_edit)
        self.player.currentIndexChanged.connect(lambda value: self._edit_selected("player", value))
        self.type_combo.currentTextChanged.connect(lambda value: self._edit_selected("type", value))
        self.target.editingFinished.connect(lambda: self._edit_selected("target", self.target.value()))
        self.hard_point.editingFinished.connect(lambda: self._edit_selected("hard_point", self.hard_point.value()))
        self.hard_point_name.returnPressed.connect(self._name_crc)
        action_row = QHBoxLayout()
        for attr, label, command_id in (("add_button", "Add Event", "replay.add_event"),
                ("delete_button", "Delete Event", "replay.delete_event"),
                ("undo_button", "Undo", "replay.undo"), ("redo_button", "Redo", "replay.redo")):
            button = QPushButton(label)
            setattr(self, attr, button)
            self.binder.bind_command(button, command_id, run=attr != "add_button")
            if attr == "add_button":
                button.clicked.connect(self.add_event)
            action_row.addWidget(button)
        layout.addLayout(action_row)
        selection_row = QHBoxLayout()
        for attr, label, command_id in (("objects_button", "Objects From Selection", "replay.objects_from_selection"),
                ("target_button", "Target From Selection", "replay.target_from_selection"),
                ("position_button", "Position From Selection", "replay.position_from_selection")):
            button = QPushButton(label)
            setattr(self, attr, button)
            self.binder.bind_command(button, command_id)
            selection_row.addWidget(button)
        layout.addLayout(selection_row)
        self.compatibility_note = QLabel()
        layout.addWidget(self.compatibility_note)
        self.notice = QLabel()
        self.notice.setWordWrap(True)
        layout.addWidget(self.notice)
        self.setWidget(body)
        self.binder.register_editor("events.frame", self.current_frame)  # verification criteria adds prepare=self.prepare_frame_pending
        self.binder.register_editor("events.entries", self.table)
        self._links.connect(self.controller.status, self._status)
        self._links.connect(self.session.record_changed, self._record_changed)
        self.session.document_replaced.connect(self._on_replaced)
        self.session.playback_changed.connect(self._playback_changed)
        self._attach(self.session.replay_document, keep_position=True)

    @property
    def frame(self):
        return self.session.playback["replay"]







    @property
    def document(self):
        return self.session.replay_document

    def _frame_has_pending_text(self):
        return (self._frame_user_changed or self._frame_display_text is not None
                and self.current_frame.lineEdit().text() != self._frame_display_text)

    def _display_playback(self, frame):
        self._syncing_playback = True
        blocked = self.current_frame.blockSignals(True)
        try:
            self.current_frame.setValue(frame)
            self._frame_display_text = self.current_frame.lineEdit().text()
        finally:
            self.current_frame.blockSignals(blocked)
            self._syncing_playback = False

    def _playback_changed(self, kind, frame):
        if kind == "replay" and not self._frame_has_pending_text():
            self._display_playback(frame)

    def _frame_changed(self, value):
        if self._syncing_playback or self._refreshing:
            return
        self._frame_user_changed = True  # spin step or interpreted user text; controller writes are blocked
        self.session.set_playback("replay", value)
        self._display_playback(value)
        self.frame_changed.emit(value)

    def _finish_frame_edit(self):
        if self._syncing_playback or self._refreshing or not self.current_frame.isEnabled() \
                or not self.current_frame.hasAcceptableInput() or not self._frame_has_pending_text():
            return
        value = int(self.current_frame.valueFromText(self.current_frame.cleanText()))
        self._frame_user_changed = False
        self.session.set_playback("replay", value)
        self._display_playback(value)
        self._edit_selected("frame", value)  # harmless with an empty replay

    def release(self):
        try:
            self.session.document_replaced.disconnect(self._on_replaced)
        except (RuntimeError, TypeError):
            pass
        try:
            self.session.playback_changed.disconnect(self._playback_changed)
        except (RuntimeError, TypeError):
            pass
        if self._attached is not None and self._document_changed in self._attached.callbacks:
            self._attached.callbacks.remove(self._document_changed)
        self._attached = None
        self._links.release()
        self.binder.release()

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
        self._frame_user_changed = False
        self._display_playback(self.session.playback["replay"])
        self.notice.clear()
        self._document_changed(restore=keep_position)







    def _document_changed(self, *_, restore=False):
        self.refresh(restore=restore)
        self.changed.emit()


    def refresh(self, *_, restore=True):
        if self._refreshing:
            return
        self._refreshing = True
        try:
            selected = self.table.currentRow() if self.table.rowCount() else self.session.record("replay.row", -1)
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
                          [entry.frame, entry.player, entry.type, ", ".join(map(str, entry.object_ids)),
                           *(f"{v:.1f}" for v in entry.position), entry.target, entry.hard_point])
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
            if entry:
                if not restore:  # an actual user row selection preserves today's seek behaviour
                    self._frame_user_changed = False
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
        move, attack = entry is not None and entry.type == "Move", entry is not None and entry.type == "Attack"
        for widget in self.position_spins:
            widget.setEnabled(move)
        for widget in (self.target, self.hard_point, self.hard_point_name):
            widget.setEnabled(attack)
        self.controller.refresh()

    def _edit_selected(self, field, value):
        if not self._refreshing and self.selected_entry() is not None:
            self.edit_field(self.table.currentRow(), field, value)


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
            position = list(entry.position)
            position[axis] = self.position_spins[axis].value()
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
            self.controller.edit_field(row, field, value)

    def add_event(self, *_):
        if self.document is not None:
            self.controller.add_event(self.player.currentIndex())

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

    def _record_changed(self, key, value):
        if key == "replay.row" and value is not None and value >= 0 and value != self.table.currentRow() \
                and value < self.table.rowCount():
            blocked = self.table.blockSignals(True)
            try:
                self.table.selectRow(value)
            finally:
                self.table.blockSignals(blocked)
            self._selection_changed(restore=True)  # controller record restoration must not seek
