"""Cinematic track editor; table columns expose every typed wire field."""

from dataclasses import fields
from functools import partial
from typing import TYPE_CHECKING, Any
from uuid import UUID

from PySide6.QtCore import Qt, QSignalBlocker, Signal
from PySide6.QtWidgets import (QAbstractButton, QAbstractItemView, QCheckBox, QComboBox, QDockWidget,
    QDoubleSpinBox, QFormLayout, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSizePolicy,
    QSlider, QSpinBox, QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..cinematic import CinematicDocument, FOG_TRACK_ID, TRACK_NAMES, codec
from ..cinematic_eval import evaluate_position
from ..controllers import Controllers
from .bindings import (ForwardingDock, Links, PendingIdentity, dock_context, document_edit, read_pending, widget_row,
                       pending_value, display_matches, values_equal, PendingEdit)
from .key_strip import EVENT_COLOUR, TRACK_COLOURS, KeyStrip
from .prompts import QtPrompts
from .classic.swatch_button import SwatchButton, RGB
from .controls import configure_modern_form, configure_record_list, write_record_list_row
from .theme import apply_theme

if TYPE_CHECKING:
    from PySide6.QtCore import QSettings
    from .bindings import Binder, _BindingScope

KeyField = tuple[str, int | None]
KeyEditor = QComboBox | QSpinBox | QDoubleSpinBox
TIMELINE_DEFAULT_END_FRAME = 600
COMPACT_BUTTON_COLUMNS = 2
TRANSITION_CHOICES = ("Spline", "Linear", "Cut", "Rotate")

# K36 / O11: the preview reproduces the engine's reading of a Cut roll key
# (cinematic_eval.evaluate_scalar), so the dock says so where the key is.
CUT_ROLL_WARNING = ("Cut roll key: the game holds this value as radians, not degrees "
                    "(engine quirk H36); the preview shows the same. Use Linear or Spline for a held angle.")


class CinematicsDock(ForwardingDock):
    def __init__(self, parent=None, settings=None, session=None, controllers=None, binder=None):
        super().__init__("Cinematics", parent)
        self.setObjectName("cinematicsDock")
        if controllers is None and session is not None and getattr(parent, "controllers", None) is None:
            controllers = Controllers(session, prompts=QtPrompts(parent))
        controllers, binder = dock_context(parent, controllers, binder)
        self._mount(CinematicsEditor, None, settings=settings, controllers=controllers, binder=binder)


class CinematicsEditor(QWidget):
    """Track slots, key table, timeline and key commands for the session's
    cinematic; shared by the Legacy dock and Modern Tool Details."""
    changed = Signal()
    frame_changed = Signal(int)

    def __init__(self, parent: QWidget | None = None, settings: "QSettings | None" = None,
                 controllers: Controllers | None = None, binder: "Binder | _BindingScope | None" = None,
                 *, compact: bool = False) -> None:
        super().__init__(parent)
        self.setObjectName("cinematicsEditor")
        self.controllers, self.binder = dock_context(parent, controllers, binder)
        self.binder = self.binder.scope(self)
        self.controller = self.controllers.cinematics
        if settings is not None:
            self.controller.store = settings
        self.settings = self.controller.store
        self.session = self.controllers.session
        self._links = Links()
        self._attached = None
        self._classic_initialized = False
        self._classic_stale: bool = False
        self._refreshing = self._editing_field = False
        self._syncing_playback = False
        self._compact: bool = compact
        self.empty_state: QWidget | None = None
        self.document_controls: QWidget | None = None
        self.selected_key_fields: dict[KeyField, KeyEditor] = {}
        self._selected_key_target: tuple[CinematicDocument, int, Any] | None = None
        layout: QVBoxLayout = QVBoxLayout()
        columns: int | None = COMPACT_BUTTON_COLUMNS if compact else None
        file_buttons = []
        for label, command_id in (("New", "cinematic.new"), ("Open", "cinematic.open"),
                                   ("Save", "cinematic.save"), ("Save As", "cinematic.save_as")):
            button = QPushButton(label)
            self.binder.bind_command(button, command_id)
            file_buttons.append(button)
        layout.addLayout(widget_row(file_buttons, columns))
        self.filename = QLabel("No cinematic open")
        layout.addWidget(self.filename)
        self.tracks = QComboBox()
        self.tracks.setToolTip("Track whose keys the table and strip show")
        for slot, name in TRACK_NAMES.items():
            self.tracks.addItem(name, slot)
        self.tracks.currentIndexChanged.connect(self.refresh)
        layout.addWidget(self.tracks)
        self.table = QTableWidget()
        self.columns, self._row_kinds = [], []   # the shown columns and each row's kind (typed or opaque)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.itemSelectionChanged.connect(self.update_buttons)
        # The cell editors are index widgets in the window's focus chain; the view's own Tab
        # navigation would wrap from the last cell to the first and trap keyboard focus.
        self.table.setTabKeyNavigation(False)
        layout.addWidget(self.table)
        self.timeline = QSlider(Qt.Orientation.Horizontal)
        self.timeline.setRange(0, TIMELINE_DEFAULT_END_FRAME)
        self.timeline.setToolTip("Current frame")
        self.current_frame = QSpinBox()
        self.current_frame.setToolTip("Current frame")
        self.current_frame.setRange(-2147483648, 2147483647)
        self.current_frame.setKeyboardTracking(False)
        self.timeline.valueChanged.connect(self.current_frame.setValue)
        self.current_frame.valueChanged.connect(self._seek)
        frame_row = QHBoxLayout()
        frame_row.addWidget(QLabel("Frame"))
        frame_row.addWidget(self.current_frame)
        frame_row.addWidget(self.timeline)
        layout.addLayout(frame_row)
        # Phase 5 (I2): the key-tick strip under the timeline; a click jumps.
        self.key_strip = KeyStrip()
        self.key_strip.setToolTip("Keys of the current track; click to jump to a frame")
        self.key_strip.frame_clicked.connect(self._seek)
        layout.addWidget(self.key_strip)
        # Phase 5 (I17): Cinematic Frames and Cinematic Options (inventory §16.1).
        self.total_frames, self.start_frame, self.end_frame = QSpinBox(), QSpinBox(), QSpinBox()
        frames = []
        for label, widget, key in (("Total", self.total_frames, "cinematics.total_frames"),
                                   ("Start", self.start_frame, "cinematics.start_frame"),
                                   ("End", self.end_frame, "cinematics.end_frame")):
            widget.setKeyboardTracking(False)
            widget.setAccessibleName(f"{label} frames")
            self.binder.bind(widget, key)
            frames += [QLabel(label), widget]
        layout.addLayout(widget_row(frames, columns))
        self.auto_key = QCheckBox("Auto Key Frame")
        self.binder.bind(self.auto_key, "cinematics.auto_key")
        self.preserve_z = QCheckBox("Preserve Z")
        self.binder.bind(self.preserve_z, "cinematics.preserve_z")
        layout.addLayout(widget_row((self.auto_key, self.preserve_z), 1 if compact else columns))
        self.distance = QLabel("Camera to target: 0.00")
        self.distance.setToolTip("Distance between the camera and the target at the current frame")
        layout.addWidget(self.distance)
        # Phase 5 (I4): time-based playback and key stepping on the current track (Decision 7).
        playback = []
        for name, label, command_id in (("play", "Play", "cinematic.play"), ("pause", "Pause", "cinematic.pause"),
                                        ("stop", "Stop", "cinematic.stop"),
                                        ("previous", "Previous Key", "cinematic.previous_key"),
                                        ("next", "Next Key", "cinematic.next_key")):
            button = QPushButton(label)
            self.binder.bind_command(button, command_id)
            setattr(self, f"{name}_button", button)
            playback.append(button)
        layout.addLayout(widget_row(playback, columns))
        # Phase 5 (I9): the Capture group (Decision 8); the folder comes from the dialog command only.
        self.capture_width, self.capture_height = QSpinBox(), QSpinBox()
        self.capture_name, self.capture_folder = QLineEdit(), QLineEdit()
        self.capture_folder.setPlaceholderText("Choose a capture folder")   # read-only through its applicability
        capture = []
        for label, widget, key in (("Width", self.capture_width, "cinematics.capture_width"),
                                   ("Height", self.capture_height, "cinematics.capture_height"),
                                   ("Name", self.capture_name, "cinematics.capture_name"),
                                   ("Folder", self.capture_folder, "cinematics.capture_folder")):
            if isinstance(widget, QSpinBox):
                widget.setKeyboardTracking(False)
            widget.setAccessibleName(f"Capture {label.lower()}")
            self.binder.bind(widget, key)
            capture += [QLabel(label), widget]
        layout.addLayout(widget_row(capture, columns))
        self.choose_folder_button, self.capture_button = QPushButton("Choose Folder"), QPushButton("Capture")
        self.binder.bind_command(self.choose_folder_button, "cinematic.choose_capture_folder")
        self.binder.bind_command(self.capture_button, "cinematic.capture")
        layout.addLayout(widget_row((self.choose_folder_button, self.capture_button), 1 if compact else columns))
        self.capture_progress = QLabel("")
        layout.addWidget(self.capture_progress)
        self._links.connect(self.controller.capture_progress, self._show_capture_progress)
        self._links.connect(self.controller.capture_finished, self.capture_progress.setText)
        self._fog_identity: tuple[int, int] | None = None
        self.fog_colour: SwatchButton = SwatchButton(self.controller, "env.fog_color", self,
            commit=self._commit_fog_colour, numeric=self._focus_fog_rgb)
        self.fog_colour.setAccessibleName("Fog Color")
        layout.addWidget(self.fog_colour)
        self.add_button, self.delete_button = QPushButton("Add Key"), QPushButton("Delete Key")
        self.undo_button, self.redo_button = QPushButton("Undo"), QPushButton("Redo")
        record_actions = widget_row((self.add_button, self.delete_button, self.undo_button, self.redo_button), columns)
        layout.addLayout(record_actions)
        self.link_button, self.unlink_button = QPushButton("Link To Selected Object"), QPushButton("Unlink")
        for button, command_id in ((self.add_button, "cinematic.add_key"), (self.delete_button, "cinematic.delete_key"),
                                   (self.undo_button, "cinematic.undo"), (self.redo_button, "cinematic.redo"),
                                   (self.link_button, "cinematic.link_key"),
                                   (self.unlink_button, "cinematic.unlink_key")):
            self.binder.bind_command(button, command_id)
        layout.addLayout(widget_row((self.link_button, self.unlink_button), 1 if compact else None))
        self.look_through = QCheckBox("Look Through Camera (3D)")
        self.binder.bind(self.look_through, "cinematics.look_through")
        self.look_through.toggled.connect(lambda *_: self.changed.emit())
        layout.addWidget(self.look_through)
        self.preview_actor_animations = QCheckBox("Preview actor animations")
        self.binder.bind(self.preview_actor_animations, "cinematics.preview_actor_animations")
        self.preview_actor_animations.toggled.connect(lambda *_: self.changed.emit())
        layout.addWidget(self.preview_actor_animations)
        self.actor_note = QLabel()
        layout.addWidget(self.actor_note)
        self.notice = QLabel()
        self.notice.setWordWrap(True)
        self.warning = QLabel()                 # K36 / O11: persistent while a Cut roll key is in the table
        self.warning.setWordWrap(True)
        self.warning.setToolTip("Why the preview of this track differs from a degrees reading")
        self.warning.hide()
        notice_row = QVBoxLayout()
        notice_row.setContentsMargins(0, 0, 0, 0)
        notice_row.addWidget(self.notice)
        notice_row.addWidget(self.warning)
        layout.addLayout(notice_row)
        if compact:
            self._build_compact_layout(layout, frame_row, record_actions)
        else:
            self.setLayout(layout)
        self.binder.register_editor("cinematics.slot", self.tracks)
        self.binder.register_editor("cinematics.frame", self.current_frame, prepare=self.prepare_frame_pending)
        self.binder.register_editor("cinematics.keys", self.table, prepare=self.prepare_pending)
        self._links.connect(self.controller.status, self._status)
        self._links.connect(self.controller.notes_changed, self._show_notes)
        self._links.connect(self.session.record_changed, self._record_changed)
        self._links.connect(self.session.document_replaced, self._on_replaced)
        self._links.connect(self.session.playback_changed, self._playback_changed)
        self.tracks.currentIndexChanged.connect(self._slot_selected)
        self._attach(self.session.cinematic_document, keep_position=True)
        self._classic_initialized = True

    def _build_compact_layout(self, layout: QVBoxLayout, frame_row: QHBoxLayout,
                              record_actions: QHBoxLayout | QGridLayout) -> None:
        outer: QVBoxLayout = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.empty_state = QWidget(self)
        empty_layout: QVBoxLayout = QVBoxLayout(self.empty_state)
        title: QLabel = QLabel("No cinematic open", self.empty_state)
        title.setProperty("role", "title")
        explanation: QLabel = QLabel(
            "Open a cinematic (.tec) or create one to edit camera tracks and keys.", self.empty_state)
        explanation.setWordWrap(True)
        empty_layout.addWidget(title)
        empty_layout.addWidget(explanation)
        for label, command_id in (("Open cinematic", "cinematic.open"), ("Create cinematic", "cinematic.new")):
            button: QPushButton = QPushButton(label, self.empty_state)
            self.binder.bind_command(button, command_id)
            empty_layout.addWidget(button)
        empty_layout.addStretch()
        self.document_controls = QWidget(self)
        self.document_controls.setLayout(layout)
        outer.addWidget(self.empty_state)
        outer.addWidget(self.document_controls)

        configure_record_list(self.table)
        self._key_forms: QStackedWidget = QStackedWidget(self)
        self._key_forms.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._key_fields_by_type: dict[type, tuple[QWidget, dict[KeyField, KeyEditor]]] = {}
        layout.removeItem(record_actions)
        layout.insertLayout(layout.indexOf(self.table) + 1, record_actions)
        layout.insertWidget(layout.indexOf(self.table) + 2, self._key_forms)
        frame_row.removeWidget(self.timeline)
        layout.insertWidget(layout.indexOf(self.key_strip), self.timeline)
        for label in (self.filename, self.actor_note):
            label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        for label in (self.filename, self.actor_note, self.distance):
            label.setWordWrap(True)
        short_labels: tuple[tuple[QAbstractButton, str], ...] = (
            (self.previous_button, "Prev"), (self.next_button, "Next"),
            (self.add_button, "Add"), (self.delete_button, "Delete"), (self.link_button, "Link selection"),
            (self.look_through, "Look through"), (self.preview_actor_animations, "Actor animations"),
        )
        for button, caption in short_labels:
            button.setAccessibleName(button.text())
            button.setText(caption)

    @property
    def slot_id(self):
        return self.tracks.currentData()

    @property
    def frame(self):
        return self.session.playback["cinematic"]











    @property
    def document(self):
        return self.session.cinematic_document

    def _frame_has_pending_text(self):
        return ((self.current_frame.lineEdit().isModified()
                 or not display_matches(self.current_frame, self.current_frame.value()))
                and not display_matches(self.current_frame, self.session.playback["cinematic"]))

    def _display_playback(self, frame):
        if self._classic_initialized and not self.binder.is_active():
            self._classic_stale = True
            return
        self._syncing_playback = True
        blocked = self.current_frame.blockSignals(True)
        timeline_blocked = self.timeline.blockSignals(True)
        try:
            self.current_frame.setValue(frame)
            self.timeline.setRange(min(self.timeline.minimum(), frame), max(self.timeline.maximum(), frame))
            self.timeline.setValue(frame)
            self.key_strip.set_range(self.timeline.minimum(), self.timeline.maximum())
            self.key_strip.set_frame(frame)
            self._show_distance()
        finally:
            self.timeline.blockSignals(timeline_blocked)
            self.current_frame.blockSignals(blocked)
            self._syncing_playback = False

    def _show_capture_progress(self, done, total):
        if total:
            self.capture_progress.setText(f"Capturing {done} / {total}")

    def _show_distance(self):
        """Inventory §16 Information: the camera-to-target distance at the
        current frame on the Camera and Target tracks, else 0.00 disabled."""
        document, slot = self.document, self.slot_id
        distance = None
        if document is not None and slot in (0, 1):
            camera = evaluate_position(document, 0, self.frame, self.resolver)
            target = evaluate_position(document, 1, self.frame, self.resolver)
            if camera is not None and target is not None:
                distance = sum((a - b) ** 2 for a, b in zip(camera, target)) ** 0.5
        self.distance.setText(f"Camera to target: {distance if distance is not None else 0.:3.2f}")
        self.distance.setEnabled(distance is not None)

    def _show_key_strip(self):
        document, slot = self.document, self.slot_id
        frames = ()
        if document is not None and slot is not None:
            try:
                records = document.slot(slot).records
            except ValueError:
                records = ()
            frames = tuple(key.frame for key in records if hasattr(key, "frame"))
        self.key_strip.set_range(self.timeline.minimum(), self.timeline.maximum())
        self.key_strip.set_keys(frames, TRACK_COLOURS.get(slot, EVENT_COLOUR))
        self.key_strip.set_frame(self.frame)

    def _playback_changed(self, kind, frame):
        if kind == "cinematic" and not self.current_frame.lineEdit().isModified() \
                and display_matches(self.current_frame, self.current_frame.value()):
            self._display_playback(frame)

    def release(self):
        """Disconnect from the session and the document before this editor is retired."""
        if getattr(self, "_attached", None) is not None and self._document_changed in self._attached.callbacks:
            self._attached.callbacks.remove(self._document_changed)
        self._attached = None
        for name in ("_links", "binder"):
            resource = getattr(self, name, None)
            if resource is not None:
                resource.release()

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







    def _document_changed(self, *_):
        self.refresh()
        self.changed.emit()

    def _seek(self, frame):
        if self._syncing_playback or self._refreshing:
            return
        self.session.set_playback("cinematic", frame)
        self._display_playback(frame)
        self.frame_changed.emit(frame)

    def refresh(self, *_arguments: object) -> None:
        if not self.binder.is_active():
            self._classic_stale = True
            return
        was_stale: bool = self._classic_stale
        if was_stale:
            self._display_playback(self.session.playback["cinematic"])
        self._classic_stale = False
        if self._refreshing:
            return
        self._refreshing = True
        try:
            self._refresh_table(use_session_selection=was_stale)
        finally:
            self._refreshing = False
        self.session.set_record("cinematic.row", self.table.currentRow())

    def _refresh_table(self, *, use_session_selection: bool = False) -> None:
        """Show the current slot's records. The cell widgets are kept across a
        change that leaves the columns and each row's kind (typed or opaque)
        as they were: values are written in place and only the rows beyond
        the old count are built, so an edit, an Auto Key Frame drop or an
        undo costs the rows it adds, not a rebuild of every spin box (the
        marker-drop budget, Decision 3). The widgets' callbacks carry a row
        position, so a kept widget at row i reports row i's key."""
        selected: int = (self.session.record("cinematic.row", -1) if use_session_selection or not self.table.rowCount()
                         else self.table.currentRow())
        if self._compact:
            self._refresh_compact_panel(selected, use_session_selection=use_session_selection)
            return
        self.table.blockSignals(True)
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
            columns = [(field.name, axis) for field in fields(typed) if not field.name.startswith("_")
                       for axis in (range(3) if isinstance(getattr(typed, field.name), tuple) else (None,))] if typed else []
            kinds = []
            for row in range(len(records)):
                try:
                    self.document.key(self.slot_id, row)
                except ValueError:
                    kinds.append(False)
                else:
                    kinds.append(True)
            kept = columns == self.columns and self.table.columnCount() == max(1, len(columns)) \
                and kinds[:self.table.rowCount()] == self._row_kinds[:len(kinds)]
            if not kept:
                self.table.clear()
                self.table.setRowCount(0)
                self.columns = columns
                self.table.setColumnCount(max(1, len(self.columns)))
                self.table.setHorizontalHeaderLabels([name + ("." + "xyz"[axis] if axis is not None else "")
                                                      for name, axis in self.columns] or ["Preserved record"])
            built = self.table.rowCount()
            self.table.setRowCount(len(records))
            self._row_kinds = kinds
            self._show_cut_roll_warning(any(self._cut_roll(key) for key in records))
            for row, key in enumerate(records):
                if not kinds[row]:
                    if row >= built:
                        self.table.setItem(row, 0, QTableWidgetItem("Opaque record (preserved)"))
                        self.table.item(row, 0).setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                    continue
                for column, (name, axis) in enumerate(self.columns):
                    value = getattr(key, name)
                    if axis is not None:
                        value = value[axis]
                    widget = self.table.cellWidget(row, column) if row < built else None
                    if widget is None or not self._set_cell_value(widget, name, axis, value):
                        self.table.setCellWidget(row, column, self._field_widget(row, name, axis, value))
            self._sync_timeline_range()
            if not kept or built != len(records):   # a spin box sizes to its range, so an in-place value never widens a column
                self.table.resizeColumnsToContents()
            if records:
                self.table.selectRow(min(max(selected, 0), len(records)-1))
        else:
            self.table.clear()
            self.table.setRowCount(0)
            self.table.setColumnCount(0)
            self.columns, self._row_kinds = [], []
            self.filename.setText("No cinematic open")
            self._show_cut_roll_warning(False)
        self.table.blockSignals(False)
        self._show_key_strip()
        self._show_distance()
        self.update_buttons()

    def _sync_timeline_range(self) -> None:
        keys: list[Any] = [key for slot in self.document.tec.slots for key in slot.records if hasattr(key, "frame")]
        self.timeline.setRange(min([0, self.frame] + [key.frame for key in keys]),
            min(self.current_frame.maximum(), max([TIMELINE_DEFAULT_END_FRAME, self.frame] + [
                key.frame + max(0, getattr(key, "duration", 0)) for key in keys])))

    def _refresh_compact_panel(self, selected: int, *, use_session_selection: bool) -> None:
        document: CinematicDocument | None = self.document
        self.empty_state.setVisible(document is None)
        self.document_controls.setVisible(document is not None)
        self.filename.setText(self._filename_text(document))
        records: list[Any] = document.slot(self.slot_id).records if document else []
        selected_key: Any = self._loaded_key()
        if selected_key is not None and not use_session_selection:
            identity: UUID = document.record_identity(selected_key)
            selected = next((row for row, key in enumerate(records)
                             if document.record_identity(key) == identity), selected)
        self._refresh_compact_table(records, selected)
        self._show_cut_roll_warning(any(self._cut_roll(key) for key in records))
        if document is not None:
            self._sync_timeline_range()
        self._show_key_strip()
        self._show_distance()
        self.update_buttons()

    def _refresh_compact_table(self, records: list[Any], selected: int) -> None:
        with QSignalBlocker(self.table):
            self.table.setRowCount(len(records))
            for row, key in enumerate(records):
                frame: int | None = getattr(key, "frame", None)
                summary: str = self._key_summary(key) if frame is not None else "Opaque record (preserved)"
                write_record_list_row(self.table, row, str(frame) if frame is not None else "", summary)
            if records:
                self.table.selectRow(min(max(selected, 0), len(records) - 1))

    @staticmethod
    def _filename_text(document: CinematicDocument | None) -> str:
        if document is None:
            return "No cinematic open"
        name: str = document.path.name if document.path else "Untitled.tec"
        return name + (" *" if document.dirty else "")

    def resume_from_session(self) -> None:
        slot: int | None = self.session.record("cinematic.slot")
        slot_index: int = self.tracks.findData(slot) if slot is not None else -1
        if slot_index >= 0:
            with QSignalBlocker(self.tracks):
                self.tracks.setCurrentIndex(slot_index)
        self._classic_stale = True
        self.refresh()

    def _loaded_key(self) -> Any:
        target: tuple[CinematicDocument, int, Any] | None = self._selected_key_target
        if target is None:
            return None
        document, slot, record = target
        return record if document is self.document and slot == self.slot_id else None

    @staticmethod
    def _key_summary(key: Any) -> str:
        if hasattr(key, "position"):
            position: str = ", ".join(f"{value:g}" for value in key.position)
            return f"Position · {position}"
        if hasattr(key, "value"):
            return f"Value · {key.value:g}"
        return f"Shake · {key.duration} frames"

    def _build_key_form(self, key: Any) -> tuple[QWidget, dict[KeyField, KeyEditor]]:
        page: QWidget = QWidget(self._key_forms)
        layout: QFormLayout = QFormLayout(page)
        configure_modern_form(layout, inset_px=0)
        layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        editors: dict[KeyField, KeyEditor] = {}
        for field in fields(key):
            if field.name.startswith("_"):
                continue
            value: int | float | tuple[float, ...] = getattr(key, field.name)
            for axis in (range(len(value)) if isinstance(value, tuple) else (None,)):
                editor: KeyEditor = self._field_widget(None, field.name, axis, value if axis is None else value[axis])
                editor.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
                label: str = field.name.replace("_", " ").capitalize()
                if axis is not None:
                    label = f"{label} {'XYZ'[axis]}"
                editor.setAccessibleName(label)
                if field.name == "frame":
                    editor.setObjectName("selectedKeyFrame")
                editors[field.name, axis] = editor
                layout.addRow(label, editor)
        self._key_forms.addWidget(page)
        apply_theme(page)
        return page, editors

    def _load_selected_key(self, key: Any) -> None:
        self._key_forms.setVisible(key is not None)
        if key is None:
            self._selected_key_target = None
            self.selected_key_fields = {}
            self.columns = []
            return
        document: CinematicDocument = self.document
        previous: Any = self._loaded_key()
        same_key: bool = previous is not None and document.record_identity(previous) == document.record_identity(key)
        key_type: type = type(key)
        if key_type not in self._key_fields_by_type:
            self._key_fields_by_type[key_type] = self._build_key_form(key)
        page, self.selected_key_fields = self._key_fields_by_type[key_type]
        self._key_forms.setCurrentWidget(page)
        self.columns = list(self.selected_key_fields)
        self._selected_key_target = (self.document, self.slot_id, key)
        for (name, axis), editor in self.selected_key_fields.items():
            value: int | float | tuple[float, ...] = getattr(key, name)
            field_value: int | float = value if axis is None else value[axis]
            if isinstance(editor, QComboBox):
                with QSignalBlocker(editor):
                    self._set_transition_value(editor, field_value)
            elif not (same_key and editor.lineEdit().isModified() and not display_matches(editor, field_value)):
                self._set_cell_value(editor, name, axis, field_value)
                editor.lineEdit().setModified(False)

    @staticmethod
    def _set_transition_value(editor: QComboBox, value: int) -> None:
        known_count: int = len(TRANSITION_CHOICES)
        if editor.count() > known_count:
            editor.removeItem(known_count)
        index: int = editor.findData(value)
        if index < 0:
            # Unknown transitions must round-trip unchanged until explicitly edited.
            editor.addItem(f"Unknown ({value})", value)
            index = known_count
        editor.setCurrentIndex(index)

    def _set_cell_value(self, widget, name, axis, value):
        """Write a key field into an existing cell widget; False when the
        widget cannot show the value (a transition outside Spline..Rotate, an
        int field shown by a double box), so the caller rebuilds the cell."""
        if isinstance(widget, QComboBox):
            index = widget.findData(value)
            if index < 0 or widget.count() != 4:
                return False
        elif isinstance(widget, QSpinBox) != isinstance(value, int):
            return False
        blocked = widget.blockSignals(True)
        try:
            if isinstance(widget, QComboBox):
                widget.setCurrentIndex(index)
            else:
                widget.setValue(value)
        finally:
            widget.blockSignals(blocked)
        widget.setToolTip(self._field_tooltip(name, axis, value))
        return True

    def _field_tooltip(self, name, axis, value):
        if name == "transition" and self.slot_id == 3 and value == 2:
            return CUT_ROLL_WARNING
        if name == "vector2":
            return "Stored tangent; preview derives tangents from tension"
        if name in ("field_05", "field_07", "field_08"):
            return "Stored but inert in the engine"
        return f"Key field {name}" + (f" ({axis})" if axis is not None else "")

    def _cut_roll(self, key):
        """A Roll-track key held with a Cut transition (K36 / O11)."""
        return self.slot_id == 3 and getattr(key, "transition", None) == 2

    def _show_cut_roll_warning(self, shown):
        self.warning.setText(CUT_ROLL_WARNING if shown else "")
        self.warning.setVisible(shown)

    def _field_widget(self, row: int | None, name: str, axis: int | None, value: int | float) -> KeyEditor:
        if name == "transition":
            widget = QComboBox()
            widget.addItems(TRANSITION_CHOICES)
            for index in range(len(TRANSITION_CHOICES)):
                widget.setItemData(index, index)
            self._set_transition_value(widget, value)
            widget.currentIndexChanged.connect(partial(self._finish_field_edit, widget, row, name, None))
        else:
            widget = QSpinBox() if isinstance(value, int) else QDoubleSpinBox()
            if isinstance(widget, QDoubleSpinBox):
                widget.setDecimals(6)
                widget.setRange(-3.4028234e38, 3.4028234e38)
            else:
                widget.setRange(0, 255) if name == "flag" else widget.setRange(-2147483648, 2147483647)
            widget.setKeyboardTracking(False)
            widget.setValue(value)
            widget.editingFinished.connect(partial(self._finish_field_edit, widget, row, name, axis))
        widget.setAccessibleName(name + (f".{axis}" if axis is not None else ""))
        widget.setToolTip(self._field_tooltip(name, axis, value))
        return widget

    def _finish_field_edit(self, widget: KeyEditor, row: int | None, name: str, axis: int | None,
                           _choice_index: int = -1) -> None:
        if self._refreshing or self._editing_field:
            return
        target: tuple[int, Any] | None = self._resolve_edit_target(widget, row, (name, axis))
        if target is None:
            return
        row, record = target
        current: Any = getattr(record, name)
        current = current[axis] if axis is not None else current
        value: int | float = pending_value(widget, "cinematics.keys", current, choices=isinstance(widget, QComboBox))
        if not values_equal(value, current):
            if isinstance(widget, (QSpinBox, QDoubleSpinBox)) and self._compact:
                widget.lineEdit().setModified(False)
            self.edit_field(row, name, value, axis)

    def _resolve_edit_target(self, widget: KeyEditor, row: int | None, field: KeyField) -> tuple[int, Any] | None:
        if row is not None:
            return row, self.document.key(self.slot_id, row)
        record: Any = self._selected_key_record()
        # The same form widgets serve multiple keys. Focus loss can finish an edit
        # after a selection or shell change, when the old form no longer owns it.
        if not self._has_loaded_key(record) or self.selected_key_fields.get(field) is not widget:
            return None
        return self.table.currentRow(), record

    def _has_loaded_key(self, record: Any) -> bool:
        return record is not None and self._loaded_key() is record

    def refresh_values(self):
        """Reload existing cells from the currently displayed document and slot."""
        if self._compact:
            self._load_selected_key(self._selected_key_record())
            return
        if self.document is None:
            return
        for row in range(self.table.rowCount()):
            for column, (name, axis) in enumerate(self.columns):
                widget = self.table.cellWidget(row, column)
                if widget is None:
                    continue
                value = getattr(self.document.key(self.slot_id, row), name)
                value = value[axis] if axis is not None else value
                if not self._set_cell_value(widget, name, axis, value):
                    self.table.setCellWidget(row, column, self._field_widget(row, name, axis, value))


    def edit_field(self, row, field, value, axis=None):
        if self._refreshing or self._editing_field:
            return
        self._editing_field = True
        try:
            return self._edit_field(row, field, value, axis)
        finally:
            self._editing_field = False

    @property
    def map_document(self):
        return self.controller.sidecar

    @property
    def actor_provider(self):
        return self.controller.actor_provider

    @property
    def replay_document(self):
        return self.controller.replay_document

    def set_map_document(self, document):
        self.controller.set_sidecar(document)

    def set_actor_context(self, *args, **kwargs):
        self.controller.set_actor_context(*args, **kwargs)

    def begin_actor_preview(self):
        self.controller.begin_actor_preview()

    def resolver(self, objectid):
        return self.controller.resolver(objectid)

    def sample(self):
        return self.controller.sample()

    def folder(self):
        return self.controller.folder()

    def confirm_unsaved(self):
        return self.controller.confirm_unsaved()

    def new_cinematic(self, *_):
        self.controller.new()

    def open_cinematic(self, path):
        return self.controller.open(path)

    def choose_open(self, *_):
        return self.controller.open()

    def save(self, *_):
        return self.controller.save()

    def save_path(self, path):
        return self.controller.save_path(path)

    def save_as(self, *_):
        return self.controller.save_as()

    def _run(self, command_id):
        if self.controllers.registry.state(command_id).enabled:
            return self.controllers.registry.run(command_id)
        return None

    def add_key(self, *_):
        return self._run("cinematic.add_key")

    def delete_key(self, *_):
        return self._run("cinematic.delete_key")

    def undo(self, *_):
        self.controller.undo()

    def redo(self, *_):
        self.controller.redo()

    def link_key(self, *_):
        return self._run("cinematic.link_key")

    def unlink_key(self, *_):
        return self._run("cinematic.unlink_key")

    def _status(self, level, text):
        if level == "notice":
            self.notice.setText(text)
            self.refresh()
        elif level == "ok":
            self.notice.clear()

    def _show_notes(self):
        notes = self.controller.actor_notes
        self.actor_note.setText("; ".join(notes[:2]))
        self.actor_note.setToolTip("; ".join(notes))

    def _record_changed(self, key, value):
        if key == "cinematic.slot" and value != self.tracks.currentData():
            index = self.tracks.findData(value)
            if index >= 0:
                self.tracks.setCurrentIndex(index)
        elif key == "cinematic.row" and value is not None and value >= 0 and value != self.table.currentRow() \
                and value < self.table.rowCount():
            self.table.selectRow(value)

    def _edit_field(self, row, field, value, axis=None):
        return self.controller.edit_field(row, field, value, axis)

    def _focus_fog_rgb(self) -> None:
        if self._compact:
            self.selected_key_fields["position", 0].setFocus()
            return
        dock: QDockWidget | None = self.window().findChild(QDockWidget, "cinematicsDock")
        if dock is not None and getattr(dock, "editor", None) is self:
            dock.show()
        column: int = self.columns.index(("position", 0))
        self.table.setCurrentCell(self.table.currentRow(), column)
        self.table.cellWidget(self.table.currentRow(), column).setFocus()

    def _commit_fog_colour(self, rgb: RGB) -> None:
        self.controller.edit_field(self.table.currentRow(), "position", rgb)

    def update_buttons(self) -> None:
        if not self._refreshing:
            self.session.set_record("cinematic.row", self.table.currentRow())
        key = self._selected_key_record()
        if self._compact:
            self._load_selected_key(key)
        identity: tuple[int, int] = (id(self.document), id(key))
        if identity != self._fog_identity:
            self.controller.cancel_colour_preview()
            self._fog_identity = identity
        is_fog: bool = self.slot_id == FOG_TRACK_ID and key is not None
        self.fog_colour.setVisible(self.slot_id == FOG_TRACK_ID)
        self.fog_colour.setEnabled(is_fog)
        if self.fog_colour.dialog is None:
            self.fog_colour.set_binding_value(key.position if is_fog else None)
        self.controller.request_refresh()

    def _selected_key_record(self) -> Any:
        if self.document is None or self.table.currentRow() < 0:
            return None
        try:
            return self.document.key(self.slot_id, self.table.currentRow())
        except (IndexError, ValueError):
            return None  # Preservation-only records have no selectable fields.

    def _commit_prepared_frame(self, document, frame):
        if self.document is not document:
            raise ValueError("The pending playback document was replaced")
        self.session.set_playback("cinematic", frame)
        self._display_playback(frame)

    def prepare_frame_pending(self):
        widget = self.current_frame
        if not widget.isEnabled():
            return []
        frame = read_pending(widget, "cinematics.frame")
        if not self._frame_has_pending_text():
            return []
        doc = self.document
        return [PendingEdit(widget, "cinematics.frame", lambda: None,
                            lambda: self._commit_prepared_frame(doc, frame),
                            identity=PendingIdentity(None, "cinematics.frame"), value=frame)]

    def prepare_pending(self) -> list[PendingEdit]:
        doc: CinematicDocument | None = self.document
        slot: int = self.slot_id
        edits: list[PendingEdit] = []
        if doc is None:
            return edits
        if self._compact and not self._has_loaded_key(self._selected_key_record()):
            return edits
        rows = (self.table.currentRow(),) if self._compact else range(self.table.rowCount())
        for row in rows:
            record = doc.key(slot, row)
            pending = {}
            for column, (name, axis) in enumerate(self.columns):
                widget = self.selected_key_fields[name, axis] if self._compact else self.table.cellWidget(row, column)
                if widget is None or not widget.isEnabled():
                    continue
                current = getattr(record, name)
                value = pending_value(widget, "cinematics.keys", current[axis] if axis is not None else current,
                                      choices=isinstance(widget, QComboBox))
                if values_equal(value, current[axis] if axis is not None else current):
                    continue
                if axis is not None:
                    vector = list(pending[name][1] if name in pending else current)
                    vector[axis] = value
                    value = tuple(vector)
                pending[name] = (pending[name][0] if name in pending else widget, value)

            for name, (widget, value) in pending.items():
                def operation(d, index, n=name, v=value, s=slot):
                    if values_equal(v, getattr(d.key(s, index), n)):
                        return index
                    return d.set_key_field(s, index, n, v)

                edits.append(document_edit(widget, "cinematics.keys", self.controller, doc, "cinematic",
                                           operation, identity=PendingIdentity(doc, name, (("record", id(record)), ("slot", slot))),
                                           value=value, row=row, slot=slot, record_key="cinematic.row",
                                           refresh=self.refresh_values))
        return edits
