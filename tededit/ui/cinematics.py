"""Cinematic track editor; table columns expose every typed wire field."""

from dataclasses import fields
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDockWidget,
    QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton,
    QSlider, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..cinematic import CinematicDocument, TRACK_NAMES, codec
from ..cinematic_eval import evaluate
from ..cinematic_actors import CinematicActors
from ..replay import ReplayEntry
from ..session import Session


class CinematicsDock(QDockWidget):
    changed = Signal()
    frame_changed = Signal(int)

    def __init__(self, parent=None, settings=None, session=None):
        super().__init__("Cinematics", parent)
        self.setObjectName("cinematicsDock")
        self.settings = settings
        self.session = session if session is not None else Session(self)
        self.map_document = None
        self._attached = None
        self._syncing_playback = False
        self._frame_display_text = None
        self.actor_provider = self.replay_document = self._actor_game_data = None
        self._actor_type_name = None
        self._actor_names = {}
        self._actor_results = {}
        self._actor_notes = []
        self._folder = None
        self._refreshing = self._editing_field = False
        body = QWidget()
        layout = QVBoxLayout(body)
        file_row = QHBoxLayout()
        for label, method in (("New", self.new_cinematic), ("Open", self.choose_open),
                              ("Save", self.save), ("Save As", self.save_as)):
            button = QPushButton(label)
            button.clicked.connect(method)
            file_row.addWidget(button)
        layout.addLayout(file_row)
        self.filename = QLabel("No cinematic open")
        layout.addWidget(self.filename)
        self.tracks = QComboBox()
        for slot, name in TRACK_NAMES.items():
            self.tracks.addItem(name, slot)
        self.tracks.currentIndexChanged.connect(self.refresh)
        layout.addWidget(self.tracks)
        self.table = QTableWidget()
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.itemSelectionChanged.connect(self.update_buttons)
        layout.addWidget(self.table)
        self.timeline = QSlider(Qt.Orientation.Horizontal)
        self.timeline.setRange(0, 600)
        self.current_frame = QSpinBox()
        self.current_frame.setRange(-2147483648, 2147483647)
        self.current_frame.setKeyboardTracking(False)
        self.timeline.valueChanged.connect(self.current_frame.setValue)
        self.current_frame.valueChanged.connect(self._seek)
        frame_row = QHBoxLayout()
        frame_row.addWidget(QLabel("Frame"))
        frame_row.addWidget(self.current_frame)
        frame_row.addWidget(self.timeline)
        layout.addLayout(frame_row)
        key_row = QHBoxLayout()
        self.add_button, self.delete_button = QPushButton("Add Key"), QPushButton("Delete Key")
        self.undo_button, self.redo_button = QPushButton("Undo"), QPushButton("Redo")
        for button, operation in ((self.add_button, self.add_key), (self.delete_button, self.delete_key),
                                  (self.undo_button, self.undo), (self.redo_button, self.redo)):
            button.clicked.connect(operation)
            key_row.addWidget(button)
        layout.addLayout(key_row)
        link_row = QHBoxLayout()
        self.link_button, self.unlink_button = QPushButton("Link To Selected Object"), QPushButton("Unlink")
        self.link_button.clicked.connect(self.link_key)
        self.unlink_button.clicked.connect(self.unlink_key)
        link_row.addWidget(self.link_button)
        link_row.addWidget(self.unlink_button)
        layout.addLayout(link_row)
        self.look_through = QCheckBox("Look Through Camera (3D)")
        self.look_through.toggled.connect(lambda *_: self.changed.emit())
        layout.addWidget(self.look_through)
        self.preview_actor_animations = QCheckBox("Preview actor animations")
        self.preview_actor_animations.setChecked(True)
        self.preview_actor_animations.toggled.connect(self._actor_preview_changed)
        layout.addWidget(self.preview_actor_animations)
        self.actor_note = QLabel()
        layout.addWidget(self.actor_note)
        self.notice = QLabel()
        self.notice.setWordWrap(True)
        layout.addWidget(self.notice)
        self.setWidget(body)
        self.session.document_replaced.connect(self._on_replaced)
        self.session.playback_changed.connect(self._playback_changed)
        self.tracks.currentIndexChanged.connect(self._slot_selected)
        self._attach(self.session.cinematic_document, keep_position=True)

    @property
    def slot_id(self):
        return self.tracks.currentData()

    @property
    def frame(self):
        return self.session.playback["cinematic"]

    def set_map_document(self, document):
        self.map_document = document
        self.begin_actor_preview()
        self.update_buttons()

    def set_actor_context(self, game_data=None, replay_document=None, type_name=None,
                          names=None, actor_provider=None):
        if game_data is not self._actor_game_data or actor_provider is not None:
            self._actor_game_data = game_data
            self.actor_provider = actor_provider or (CinematicActors(game_data) if game_data is not None else None)
        self.replay_document = replay_document
        self._actor_type_name = type_name
        self._actor_names = names or {}
        self.begin_actor_preview()

    def begin_actor_preview(self):
        self._actor_results.clear()
        self._actor_notes.clear()
        self.actor_note.clear()
        self.actor_note.setToolTip("")

    def _actor_preview_changed(self, *_):
        self.begin_actor_preview()
        self.changed.emit()

    def _actor_note(self, text):
        if text and text not in self._actor_notes:
            self._actor_notes.append(text)
        self.actor_note.setText("; ".join(self._actor_notes[:2]))
        self.actor_note.setToolTip("; ".join(self._actor_notes))

    def resolver(self, objectid):
        if self.map_document is None:
            return None
        try:
            obj = self.map_document.object(objectid)
        except (KeyError, ValueError):
            return None
        ordinary = obj.position, obj.rotation[2]
        if not self.preview_actor_animations.isChecked() or self.replay_document is None:
            return ordinary
        if objectid in self._actor_results:
            return self._actor_results[objectid]
        start = max((entry.frame for entry in self.replay_document.entries
                     if isinstance(entry, ReplayEntry) and entry.type == "Animation"
                     and objectid in entry.object_ids and entry.frame <= self.frame), default=None)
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
        attachment = provider.attachment_position(name, getattr(self.map_document, "kind", "land") == "space",
            self.frame-start, obj.position, obj.rotation[2])
        if provider.bone:
            self._actor_note(f"{provider.bone}: {provider.file}")
        elif provider.reason:
            self._actor_note(provider.reason)
        result = (*ordinary, attachment) if attachment is not None else ordinary
        self._actor_results[objectid] = result
        return result

    def sample(self):
        self.begin_actor_preview()
        return evaluate(self.document, self.frame, self.resolver) if self.document else None

    def folder(self):
        if self.settings is not None and (last := self.settings.value("cinematicFolder")):
            return str(last)
        if self._folder:
            return str(self._folder)
        if self.map_document is not None:
            return str(self.map_document.path.parent)
        return ""

    def _remember(self, path):
        self._folder = Path(path).parent
        if self.settings is not None:
            self.settings.setValue("cinematicFolder", str(self._folder))

    def confirm_unsaved(self):
        if self.document is None or not self.document.dirty:
            return True
        answer = QMessageBox.question(self, "Unsaved cinematic", "Save cinematic changes?",
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel)
        return self.save() if answer == QMessageBox.StandardButton.Save else answer == QMessageBox.StandardButton.Discard

    @property
    def document(self):
        return self.session.cinematic_document

    def _frame_has_pending_text(self):
        return (self._frame_display_text is not None
                and self.current_frame.lineEdit().text() != self._frame_display_text)

    def _display_playback(self, frame):
        self._syncing_playback = True
        blocked = self.current_frame.blockSignals(True)
        timeline_blocked = self.timeline.blockSignals(True)
        try:
            self.current_frame.setValue(frame)
            self.timeline.setRange(min(self.timeline.minimum(), frame), max(self.timeline.maximum(), frame))
            self.timeline.setValue(frame)
            self._frame_display_text = self.current_frame.lineEdit().text()
        finally:
            self.timeline.blockSignals(timeline_blocked)
            self.current_frame.blockSignals(blocked)
            self._syncing_playback = False

    def _playback_changed(self, kind, frame):
        if kind == "cinematic" and not self._frame_has_pending_text():
            self._display_playback(frame)

    def release(self):
        """Disconnect from the session and the document before this dock is retired."""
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

    def set_document(self, document):
        self.session.set_document("cinematic", document)

    def _on_replaced(self, kind, document):
        if kind == "cinematic":
            self._attach(document, keep_position=False)

    def _slot_selected(self, *_):
        self.session.set_record("cinematic.slot", self.tracks.currentData())

    def _attach(self, document, *, keep_position):
        if self._attached is not None and self._document_changed in self._attached.callbacks:
            self._attached.callbacks.remove(self._document_changed)
        self._attached = document
        slot = self.session.record("cinematic.slot") if keep_position else None
        self.tracks.blockSignals(True)
        self.tracks.clear()
        slots = [track.slot_id for track in document.tec.slots] if document else list(TRACK_NAMES)
        for value in slots:
            self.tracks.addItem(TRACK_NAMES.get(value, f"Unknown slot {value} (preserved)"), value)
        index = self.tracks.findData(slot) if slot is not None else -1
        self.tracks.setCurrentIndex(index if index >= 0 else 0)
        self.tracks.blockSignals(False)
        self.session.set_record("cinematic.slot", self.tracks.currentData())
        if document is not None:
            document.callbacks.append(self._document_changed)
        if not keep_position:
            self.session.set_record("cinematic.row", -1)
            self.session.set_playback("cinematic", 0)  # a new document, never reconstruction
        self._display_playback(self.session.playback["cinematic"])
        self._document_changed(document)

    def new_cinematic(self, *_):
        if self.confirm_unsaved():
            self.set_document(CinematicDocument.new())

    def open_cinematic(self, path):
        if not self.confirm_unsaved():
            return False
        try:
            document = CinematicDocument.open(path)
        except Exception as exc:
            self.notice.setText(str(exc))
            return False
        self._remember(path)
        self.set_document(document)
        return True

    def choose_open(self, *_):
        path, _ = QFileDialog.getOpenFileName(self, "Open cinematic", self.folder(), "Cinematic cameras (*.tec *.TEC)")
        if path:
            self.open_cinematic(path)

    def save(self, *_):
        if self.document is None:
            return False
        if self.document.path is None:
            return self.save_as()
        return self.save_path(self.document.path)

    def save_path(self, path):
        try:
            self.document.save(path)
            self._remember(path)
            return True
        except Exception as exc:
            self.notice.setText(str(exc))
            return False

    def save_as(self, *_):
        if self.document is None:
            return False
        path, _ = QFileDialog.getSaveFileName(self, "Save cinematic", self.folder(), "Cinematic cameras (*.tec)")
        if not path:
            return False
        if not Path(path).suffix:
            path += ".tec"
        return self.save_path(path)

    def _document_changed(self, *_):
        self.begin_actor_preview()
        self.refresh()
        self.changed.emit()

    def _seek(self, frame):
        if self._syncing_playback or self._refreshing:
            return
        self.session.set_playback("cinematic", frame)
        self._display_playback(frame)
        self.begin_actor_preview()
        self.frame_changed.emit(frame)

    def refresh(self, *_):
        if self._refreshing:
            return
        self._refreshing = True
        try:
            self._refresh_table()
        finally:
            self._refreshing = False
        self.session.set_record("cinematic.row", self.table.currentRow())

    def _refresh_table(self):
        selected = self.table.currentRow() if self.table.rowCount() else self.session.record("cinematic.row", -1)
        self.table.blockSignals(True)
        self.table.clear()
        self.table.setRowCount(0)
        self.table.setColumnCount(0)
        if self.document is not None:
            path = self.document.path
            self.filename.setText(f"{path.name if path else 'Untitled.tec'}{' *' if self.document.dirty else ''}")
            records = self.document.slot(self.slot_id).records
            expected = ({0: codec().PositionKey, 1: codec().PositionKey, 8: codec().PositionKey,
                         2: codec().ScalarKey, 3: codec().ScalarKey, 6: codec().ShakeKey}.get(self.slot_id))
            typed = next((key for key in records if expected and isinstance(key, expected)), None)
            if typed is None and self.slot_id in TRACK_NAMES:
                typed = (codec().ScalarKey() if self.slot_id in (2, 3) else codec().ShakeKey()
                         if self.slot_id == 6 else codec().PositionKey())
            self.columns = [(field.name, axis) for field in fields(typed) if not field.name.startswith("_")
                            for axis in (range(3) if isinstance(getattr(typed, field.name), tuple) else (None,))] if typed else []
            self.table.setColumnCount(max(1, len(self.columns)))
            self.table.setHorizontalHeaderLabels([name + ("." + "xyz"[axis] if axis is not None else "")
                                                  for name, axis in self.columns] or ["Preserved record"])
            self.table.setRowCount(len(records))
            for row, key in enumerate(records):
                try:
                    self.document.key(self.slot_id, row)
                except ValueError:
                    self.table.setItem(row, 0, QTableWidgetItem("Opaque record (preserved)"))
                    self.table.item(row, 0).setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                    continue
                for column, (name, axis) in enumerate(self.columns):
                    value = getattr(key, name)
                    if axis is not None:
                        value = value[axis]
                    widget = self._field_widget(row, name, axis, value)
                    self.table.setCellWidget(row, column, widget)
            keys = [key for slot in self.document.tec.slots for key in slot.records if hasattr(key, "frame")]
            self.timeline.setRange(min([0, self.frame] + [key.frame for key in keys]),
                min(2147483647, max([600, self.frame] + [key.frame+max(0, getattr(key, "duration", 0)) for key in keys])))
            self.table.resizeColumnsToContents()
            if records:
                self.table.selectRow(min(max(selected, 0), len(records)-1))
        else:
            self.filename.setText("No cinematic open")
            self.look_through.setChecked(False)
        self.table.blockSignals(False)
        self.update_buttons()

    def _field_widget(self, row, name, axis, value):
        if name == "transition":
            widget = QComboBox()
            widget.addItems(["Spline", "Linear", "Cut", "Rotate"])
            if value not in range(4):
                widget.addItem(f"Unknown ({value})")
                widget.setCurrentIndex(4)
            else:
                widget.setCurrentIndex(value)
            widget.currentIndexChanged.connect(lambda v, r=row, n=name: self.edit_field(r, n, v))
        else:
            widget = QSpinBox() if isinstance(value, int) else QDoubleSpinBox()
            if isinstance(widget, QDoubleSpinBox):
                widget.setDecimals(6)
                widget.setRange(-3.4028234e38, 3.4028234e38)
            else:
                widget.setRange(0, 255) if name == "flag" else widget.setRange(-2147483648, 2147483647)
            widget.setKeyboardTracking(False)
            widget.setValue(value)
            widget.editingFinished.connect(lambda w=widget, r=row, n=name, a=axis: self.edit_field(r, n, w.value(), a))
        widget.setAccessibleName(name + (f".{axis}" if axis is not None else ""))
        if name == "vector2":
            widget.setToolTip("Stored tangent; preview derives tangents from tension")
        if name in ("field_05", "field_07", "field_08"):
            widget.setToolTip("Stored but inert in the engine")
        return widget

    def _operate(self, operation):
        try:
            result = operation()
            self.notice.clear()
            return result
        except Exception as exc:
            self.notice.setText(str(exc))
            self.refresh()
            return None

    def edit_field(self, row, field, value, axis=None):
        if self._refreshing or self._editing_field:
            return
        self._editing_field = True
        try:
            self._edit_field(row, field, value, axis)
        finally:
            self._editing_field = False

    def _edit_field(self, row, field, value, axis=None):
        def operation():
            if axis is not None:
                vector = list(getattr(self.document.key(self.slot_id, row), field))
                vector[axis] = value
                field_value = tuple(vector)
            else:
                field_value = value
            # Qt emits editingFinished on focus changes even for untouched
            # cells. Such a notification must not reselect the old row.
            if getattr(self.document.key(self.slot_id, row), field) == field_value:
                return None
            return self.document.set_key_field(self.slot_id, row, field, field_value)
        index = self._operate(operation)
        if field == "frame" and index is not None:
            self.table.selectRow(index)

    def add_key(self, *_):
        index = self._operate(lambda: self.document.add_key(self.slot_id, self.frame))
        if index is not None:
            self.table.selectRow(index)

    def delete_key(self, *_):
        self._operate(lambda: self.document.delete_key(self.slot_id, self.table.currentRow()))

    def undo(self, *_):
        if self.document:
            self.document.undo()

    def redo(self, *_):
        if self.document:
            self.document.redo()

    def link_key(self, *_):
        if not self.link_button.isEnabled():
            return
        obj = self.map_document.object(next(iter(self.map_document.selection)))
        self._operate(lambda: self.document.link_key(self.slot_id, self.table.currentRow(),
                                                    obj.objectid, obj.position, obj.rotation[2]))

    def unlink_key(self, *_):
        if self.unlink_button.isEnabled():
            self._operate(lambda: self.document.unlink_key(self.slot_id, self.table.currentRow()))

    def update_buttons(self):
        if not self._refreshing:
            self.session.set_record("cinematic.row", self.table.currentRow())
        editable = self.document is not None and self.slot_id in TRACK_NAMES
        key = None
        if editable and self.table.currentRow() >= 0:
            try:
                key = self.document.key(self.slot_id, self.table.currentRow())
            except (IndexError, ValueError):
                pass
        self.add_button.setEnabled(editable)
        self.delete_button.setEnabled(key is not None)
        self.undo_button.setEnabled(self.document is not None and self.document.can_undo)
        self.redo_button.setEnabled(self.document is not None and self.document.can_redo)
        position_key = key is not None and self.slot_id in (0, 1)
        one_object = self.map_document is not None and len(getattr(self.map_document, "selection", ())) == 1
        self.link_button.setEnabled(position_key and one_object)
        self.unlink_button.setEnabled(position_key and key.index != -1)
        self.look_through.setEnabled(self.document is not None)
