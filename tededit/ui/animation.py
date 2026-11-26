"""Map-independent Animation tool shared by Legacy's toolbar and Modern's rail.
Owns playback and the lossless event table; map undo and map saves are untouched.
"""
from __future__ import annotations

from dataclasses import replace
from functools import partial
from hashlib import sha256
from pathlib import Path
from time import monotonic
from typing import Any
import tempfile

from PySide6.QtCore import Qt, QSignalBlocker, QTimer, QUrl
from PySide6.QtGui import QColor, QCloseEvent, QHideEvent, QMouseEvent, QPainter, QPaintEvent, QShowEvent
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QSlider, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from ..animation_assets import AnimationEffects, AnimationModel, list_animation_models, list_animation_slots
from ..animation_events import AnimationEventTable, EventLine, FrameEvent, FRAME_UNITS_PER_FRAME, TABLE_VIRTUAL_PATH
from ..d3d.objects import ObjectAssetCache, ObjectRequest, load_object_assets
from ..gamedata import GameData, type_crc
from ..kernel import import_kernel_module, KernelNotFound
from .animation_preview import AnimationPreview

TIMELINE_STEPS = 1000
PLAYBACK_INTERVAL_MS = 33
STRIP_HEIGHT_PX = 24
STRIP_MIN_WIDTH_PX = 250
EVENT_ROW_TOLERANCE_PX = 1
FRAME_DECIMAL_PLACES = 2
DIALOG_WIDTH_PX = 1040
DIALOG_HEIGHT_PX = 760
EVENT_TYPES = (("Sound Effect", "SOUND"), ("Surface Effect", "SURFACE"))
UNSAVED_EVENTS_TITLE = "Unsaved frame events"

# Original editor dialog 101 (Animation) control ids; `controls` keys and object names use them.
MODEL_TREE_CONTROL_ID = 1049
CURRENT_MODEL_CONTROL_ID = 1142
ANIMATION_LIST_CONTROL_ID = 1139
CURRENT_FRAME_CONTROL_ID = 1144
FRAME_SLIDER_CONTROL_ID = 1021
EVENT_STRIP_CONTROL_ID = 1146
PLAY_CONTROL_ID = 1117
PAUSE_CONTROL_ID = 1125
STOP_CONTROL_ID = 1143
BACK_CONTROL_ID = 1119
FORWARD_CONTROL_ID = 1118
NEW_KIND_CONTROL_ID = 1147
NEW_EFFECT_CONTROL_ID = 1140
NEW_JOINT_CONTROL_ID = 1141
ADD_CONTROL_ID = 1160
EVENT_COUNT_CONTROL_ID = 1145
SELECTED_EVENT_CONTROL_ID = 1148
SELECTED_KIND_CONTROL_ID = 1153
SELECTED_EFFECT_CONTROL_ID = 1152
SELECTED_JOINT_CONTROL_ID = 1154
REMOVE_CONTROL_ID = 1162
GENERATE_CONTROL_ID = 1161


class AnimationEventStrip(QWidget):
    def __init__(self, editor: AnimationDialog) -> None:
        super().__init__(editor)
        self.editor: AnimationDialog = editor
        self.setFixedHeight(STRIP_HEIGHT_PX)
        self.setMinimumWidth(STRIP_MIN_WIDTH_PX)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter: QPainter = QPainter(self)
        painter.fillRect(self.rect(), QColor("black"))
        painter.setPen(QColor("yellow"))
        for line in self.editor.animation_events():
            position: int = int(line.event.frame / self.editor.length_frames * (self.width() - 1))
            painter.drawLine(position, 0, position, self.height())
        painter.setPen(QColor("lime"))
        position: int = int(self.editor.frame / self.editor.length_frames * (self.width() - 1))
        painter.drawLine(position, 0, position, self.height())

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.editor.slider.setValue(round(event.position().x() / max(1, self.width() - 1) * TIMELINE_STEPS))


class AnimationDialog(QDialog):
    def __init__(self, parent: QWidget, game: GameData | None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Animation / Frame Events")
        self.setObjectName("animationTool")
        self.resize(DIALOG_WIDTH_PX, DIALOG_HEIGHT_PX)
        self.game: GameData | None = game
        self.table: AnimationEventTable = AnimationEventTable()
        self.source_path: Path | None = None
        self.model_choice: AnimationModel | None = None
        self.animation: Any = None
        self.loaded_assets: Any = None
        self.length_frames = 1.
        self.frame = 0.
        self.last_tick_seconds = 0.
        self.effects: AnimationEffects = AnimationEffects({}, [])
        self.joints: list[str] = []
        self.controls: dict[int, QWidget] = {}
        self.timer: QTimer = QTimer(self)
        self.timer.setInterval(PLAYBACK_INTERVAL_MS)
        self.audio_directory: tempfile.TemporaryDirectory[str] | None = None
        self.sound: Any = None
        self._build_controls()
        self._register_handlers()
        self._load_game()
        self._refresh_state()

    def _build_controls(self) -> None:
        layout: QVBoxLayout = QVBoxLayout(self)
        columns: QHBoxLayout = QHBoxLayout()
        layout.addLayout(columns)
        self.tree: QTreeWidget = QTreeWidget(self)
        self.tree.setHeaderLabel("Select Object / Definitions")
        self.controls[MODEL_TREE_CONTROL_ID] = self.tree
        columns.addWidget(self.tree)
        self.preview: AnimationPreview = AnimationPreview(self)
        columns.addWidget(self.preview, 1)
        fields: QFormLayout = QFormLayout()
        self.current_model: QLineEdit = QLineEdit("Invalid", self)
        self.current_model.setReadOnly(True)
        self.controls[CURRENT_MODEL_CONTROL_ID] = self.current_model
        fields.addRow("Current Model", self.current_model)
        self.animations: QComboBox = self._combo(ANIMATION_LIST_CONTROL_ID)
        fields.addRow("Current Animation", self.animations)
        self.current_frame: QLineEdit = QLineEdit("0.00", self)
        self.current_frame.setReadOnly(True)
        self.controls[CURRENT_FRAME_CONTROL_ID] = self.current_frame
        fields.addRow("Current Frame", self.current_frame)
        self.slider: QSlider = QSlider(Qt.Orientation.Horizontal, self)
        self.slider.setRange(0, TIMELINE_STEPS)
        self.controls[FRAME_SLIDER_CONTROL_ID] = self.slider
        fields.addRow(self.slider)
        self.strip: AnimationEventStrip = AnimationEventStrip(self)
        self.controls[EVENT_STRIP_CONTROL_ID] = self.strip
        fields.addRow(self.strip)
        transport: QHBoxLayout = QHBoxLayout()
        for identifier, caption in ((STOP_CONTROL_ID, "Stop"), (PAUSE_CONTROL_ID, "Pause"), (PLAY_CONTROL_ID, "Play"), (BACK_CONTROL_ID, "Back"), (FORWARD_CONTROL_ID, "Fwd")):
            transport.addWidget(self._button(identifier, caption))
        fields.addRow(transport)
        columns.addLayout(fields)
        events: QHBoxLayout = QHBoxLayout()
        layout.addLayout(events)
        for selected, title, ids in ((False, "New Event", (NEW_KIND_CONTROL_ID, NEW_EFFECT_CONTROL_ID, NEW_JOINT_CONTROL_ID)),
                                     (True, "Existing Events", (SELECTED_KIND_CONTROL_ID, SELECTED_EFFECT_CONTROL_ID, SELECTED_JOINT_CONTROL_ID))):
            group: QGroupBox = QGroupBox(title, self)
            form: QFormLayout = QFormLayout(group)
            events.addWidget(group)
            if selected:
                self.event_count: QLabel = QLabel("Invalid", group)
                self.controls[EVENT_COUNT_CONTROL_ID] = self.event_count
                form.addRow("Event Count", self.event_count)
                form.addRow("Selected Event", self._combo(SELECTED_EVENT_CONTROL_ID))
            kind, effect, joint = (self._combo(identifier) for identifier in ids)
            for label, value in EVENT_TYPES:
                kind.addItem(label, value)
            effect.setEditable(True)
            effect.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
            form.addRow("Type", kind)
            form.addRow("Effect Type", effect)
            form.addRow("Position Joint", joint)
            form.addRow(self._button(REMOVE_CONTROL_ID if selected else ADD_CONTROL_ID, "Remove" if selected else "Add"))
        self.show_all: QCheckBox = QCheckBox("Show events at every frame", self)
        layout.addWidget(self.show_all)
        actions: QHBoxLayout = QHBoxLayout()
        self.load_button: QPushButton = QPushButton("Load Frame Event File…", self)
        actions.addWidget(self.load_button)
        actions.addWidget(self._button(GENERATE_CONTROL_ID, "Generate Frame Event File"))
        self.audition_button: QPushButton = QPushButton("Audition selected sound", self)
        actions.addWidget(self.audition_button)
        layout.addLayout(actions)
        self.status: QLabel = QLabel(self)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

    def _combo(self, identifier: int) -> QComboBox:
        combo: QComboBox = QComboBox(self)
        combo.setObjectName(f"animation_{identifier}")
        self.controls[identifier] = combo
        return combo

    def _button(self, identifier: int, caption: str) -> QPushButton:
        button: QPushButton = QPushButton(caption, self)
        button.setObjectName(f"animation_{identifier}")
        self.controls[identifier] = button
        return button

    def _register_handlers(self) -> None:
        self.tree.currentItemChanged.connect(self._on_model_selected)
        self.animations.currentIndexChanged.connect(self._on_animation_selected)
        self.slider.valueChanged.connect(self._on_slider_changed)
        self.timer.timeout.connect(self._on_timer_elapsed)
        self.controls[PLAY_CONTROL_ID].clicked.connect(self.play)
        self.controls[PAUSE_CONTROL_ID].clicked.connect(self.pause)
        self.controls[STOP_CONTROL_ID].clicked.connect(self.stop)
        self.controls[BACK_CONTROL_ID].clicked.connect(partial(self.step, -1))
        self.controls[FORWARD_CONTROL_ID].clicked.connect(partial(self.step, 1))
        self.controls[ADD_CONTROL_ID].clicked.connect(self.add_event)
        self.controls[REMOVE_CONTROL_ID].clicked.connect(self.remove_event)
        self.controls[GENERATE_CONTROL_ID].clicked.connect(self.choose_save)
        self.controls[NEW_KIND_CONTROL_ID].currentIndexChanged.connect(self._on_new_kind_changed)
        self.controls[SELECTED_EVENT_CONTROL_ID].currentIndexChanged.connect(self._refresh_selected)
        self.controls[SELECTED_KIND_CONTROL_ID].currentIndexChanged.connect(self.edit_selected)
        self.controls[SELECTED_EFFECT_CONTROL_ID].currentTextChanged.connect(self.edit_selected)
        self.controls[SELECTED_JOINT_CONTROL_ID].currentTextChanged.connect(self.edit_selected)
        self.show_all.toggled.connect(self._refresh_events)
        self.load_button.clicked.connect(self.choose_load)
        self.audition_button.clicked.connect(self.audition_selected)

    def set_game(self, game: GameData | None) -> None:
        if self.game is game:
            return
        has_unsaved_events: bool = self.has_unsaved_events()
        self.stop()
        self.preview.release()
        self.loaded_assets = None
        self.animation = None
        self.model_choice = None
        self.game = game
        self.tree.clear()
        self.animations.clear()
        self.current_model.setText("Invalid")
        self.joints = []
        self.effects = AnimationEffects({}, [])
        if not has_unsaved_events:
            self.table = AnimationEventTable()
            self.source_path = None
        self._load_game(load_events=not has_unsaved_events)
        self._refresh_state()
        if has_unsaved_events:
            self.status.setText("Game model catalog changed; unsaved frame-event table retained. Load a file to replace it.")

    def _load_game(self, *, load_events: bool = True) -> None:
        if self.game is None:
            self.status.setText("Choose a game installation to browse models. Frame-event files can still be loaded and saved.")
            return
        try:
            self.effects = AnimationEffects.load(self.game)
            categories: dict[str, QTreeWidgetItem] = {}
            for model in list_animation_models(self.game):
                category: QTreeWidgetItem | None = categories.get(model.category)
                if category is None:
                    category = QTreeWidgetItem(self.tree, [model.category])
                    categories[model.category] = category
                item: QTreeWidgetItem = QTreeWidgetItem(category, [f"{model.name} ({model.kind})"])
                item.setData(0, Qt.ItemDataRole.UserRole, model)
            if load_events and self.game.exists(TABLE_VIRTUAL_PATH):
                self.table = AnimationEventTable(self.game.read(TABLE_VIRTUAL_PATH))
                self.source_path = self.game.loose_path(TABLE_VIRTUAL_PATH)
                self.status.setText("Loaded game AnimationSFXMaps.txt; edits affect the shared event table.")
            self._on_new_kind_changed()
        except (OSError, ValueError, KernelNotFound) as error:
            self.status.setText(f"Animation game data unavailable: {error}")

    def _on_model_selected(self, item: QTreeWidgetItem | None, previous: QTreeWidgetItem | None = None) -> None:
        if item is None or not isinstance(item.data(0, Qt.ItemDataRole.UserRole), AnimationModel):
            return
        self.stop()
        self.model_choice = item.data(0, Qt.ItemDataRole.UserRole)
        self.loaded_assets = None
        self.current_model.setText(self.model_choice.model)
        self.animations.clear()
        self.joints = []
        try:
            assert self.game is not None
            assets: Any = load_object_assets(self.game, ObjectRequest(self.model_choice.kind,
                                            (type_crc(self.model_choice.name),)), ObjectAssetCache())
            model: Any = assets.models[self.model_choice.model]
            self.joints = [bone.name for bone in model.bones]
            self.loaded_assets = assets
            try:
                self.preview.load_assets(self.game, assets)
            except (OSError, ValueError, RuntimeError) as error:
                self.status.setText(f"Preview unavailable: {error}")
                self.preview.release()
            with QSignalBlocker(self.animations):
                for path in list_animation_slots(self.game, self.model_choice):
                    self.animations.addItem(Path(path).stem, path)
            self._on_new_kind_changed()
            self._on_animation_selected()
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            self.status.setText(f"Model unavailable: {error}")
            self.preview.release()
        self._refresh_state()

    def _on_animation_selected(self, index: int = -1) -> None:
        self.stop()
        self.animation = None
        path: str | None = self.animations.currentData()
        try:
            if path and self.game is not None:
                self.animation = import_kernel_module("alamo_anim").parse_animation(self.game.read(path))
                if self.animation.frame_count < 1 or self.animation.fps <= 0:
                    raise ValueError("Animation has no playable frames")
                # The final frame duplicates the start in looping Alamo clips.
                self.length_frames = max(1., float(self.animation.frame_count - 1))
        except (OSError, ValueError, RuntimeError) as error:
            self.animation = None
            self.status.setText(f"Animation unavailable: {error}")
        self._set_frame(0.)
        self._refresh_state()

    def animation_events(self) -> list[EventLine]:
        return self.table.events_for(self.animations.currentText())

    def _on_slider_changed(self, position: int) -> None:
        self.pause()
        self._set_frame(self.length_frames * position / TIMELINE_STEPS)

    def _set_frame(self, frame: float) -> None:
        self.frame = min(self.length_frames, max(0., frame))
        with QSignalBlocker(self.slider):
            self.slider.setValue(round(self.frame / self.length_frames * TIMELINE_STEPS))
        self.current_frame.setText(f"{self.frame:.{FRAME_DECIMAL_PLACES}f}")
        self.strip.update()
        self._refresh_events()
        try:
            self.preview.show_frame(self.animation, self.frame)
        except (OSError, ValueError, RuntimeError) as error:
            self.status.setText(f"Preview unavailable: {error}")
            self.preview.release()

    def play(self) -> None:
        if self.animation is None:
            return
        if self.timer.isActive():
            return
        if self.frame == 0:
            for line in self.animation_events():
                if line.event.frame == 0:
                    self._audition_event(line.event)
        self.last_tick_seconds = monotonic()
        self.timer.start()
        self._refresh_state()

    def pause(self) -> None:
        self.timer.stop()
        self._refresh_state()

    def stop(self) -> None:
        self.pause()
        self._set_frame(0.)
        if self.sound is not None:
            self.sound.stop()

    def step(self, direction: int) -> None:
        self.pause()
        self._set_frame(self.frame + direction)

    def _on_timer_elapsed(self) -> None:
        now_seconds: float = monotonic()
        elapsed_seconds: float = now_seconds - self.last_tick_seconds
        self.last_tick_seconds = now_seconds
        self.advance(elapsed_seconds)

    def advance(self, elapsed_seconds: float) -> None:
        if self.animation is None or not self.timer.isActive():
            return
        distance_frames: float = max(0., elapsed_seconds) * self.animation.fps
        remaining_frames: float = distance_frames
        cursor_frame: float = self.frame
        # Walk each crossed interval so zero-frame events fire once at loop boundaries.
        while remaining_frames > 0:
            end_frame: float = min(self.length_frames, cursor_frame + remaining_frames)
            for line in self.animation_events():
                if cursor_frame < line.event.frame <= end_frame:
                    self._audition_event(line.event)
            remaining_frames -= end_frame - cursor_frame
            if end_frame >= self.length_frames:
                for line in self.animation_events():
                    if line.event.frame == 0:
                        self._audition_event(line.event)
                cursor_frame = 0.
            else:
                cursor_frame = end_frame
        self._set_frame(cursor_frame)

    def _on_new_kind_changed(self, index: int = -1) -> None:
        kind: str = self.controls[NEW_KIND_CONTROL_ID].currentData()
        effect: QComboBox = self.controls[NEW_EFFECT_CONTROL_ID]
        effect.clear()
        effect.addItems(sorted(self.effects.sounds) if kind == "SOUND" else self.effects.surfaces)
        if kind == "SOUND" and effect.findText("Preset_GUI") >= 0:
            effect.setCurrentText("Preset_GUI")
        joint: QComboBox = self.controls[NEW_JOINT_CONTROL_ID]
        joint.clear()
        if kind == "SURFACE":
            joint.addItems(self.joints)
        joint.setEnabled(kind == "SURFACE" and self.animation is not None and not self.timer.isActive())

    def _refresh_state(self) -> None:
        has_animation: bool = self.animation is not None
        stopped: bool = has_animation and not self.timer.isActive()
        self.animations.setEnabled(self.animations.count() > 0)
        for identifier in (FRAME_SLIDER_CONTROL_ID, PLAY_CONTROL_ID, PAUSE_CONTROL_ID, STOP_CONTROL_ID, BACK_CONTROL_ID, FORWARD_CONTROL_ID):
            self.controls[identifier].setEnabled(has_animation)
        for identifier in (NEW_KIND_CONTROL_ID, NEW_EFFECT_CONTROL_ID, ADD_CONTROL_ID):
            self.controls[identifier].setEnabled(stopped)
        self.controls[NEW_JOINT_CONTROL_ID].setEnabled(stopped and self.controls[NEW_KIND_CONTROL_ID].currentData() == "SURFACE")
        self._refresh_events()

    def _refresh_events(self, checked: bool = False) -> None:
        selected: EventLine | None = self.controls[SELECTED_EVENT_CONTROL_ID].currentData()
        events: list[EventLine] = self.animation_events() if self.animation is not None else []
        self.event_count.setText(str(len(events)) if self.animation is not None else "Invalid")
        # The original editor empties the event picker while playback runs.
        shown_rows: list[tuple[int, EventLine]] = [] if self.timer.isActive() else [
            (index, line) for index, line in enumerate(events) if self._is_event_row_shown(line)]
        picker: QComboBox = self.controls[SELECTED_EVENT_CONTROL_ID]
        with QSignalBlocker(picker):
            picker.clear()
            for index, line in shown_rows:
                picker.addItem(f"Event {index}: {line.event.frame:.{FRAME_DECIMAL_PLACES}f} {line.event.effect}", line)
            selected_rows: list[int] = [row for row in range(picker.count()) if picker.itemData(row) is selected]
            if selected_rows:
                picker.setCurrentIndex(selected_rows[0])
        picker.setEnabled(picker.count() > 0)
        self._refresh_selected()

    def _is_event_row_shown(self, line: EventLine) -> bool:
        strip_distance_px: float = abs(line.event.frame - self.frame) / self.length_frames * self.strip.width()
        return self.show_all.isChecked() or strip_distance_px <= EVENT_ROW_TOLERANCE_PX

    def _fill_effect_fields(self, line: EventLine | None) -> None:
        kind, effect, joint = (self.controls[identifier] for identifier in (SELECTED_KIND_CONTROL_ID, SELECTED_EFFECT_CONTROL_ID, SELECTED_JOINT_CONTROL_ID))
        with QSignalBlocker(kind), QSignalBlocker(effect), QSignalBlocker(joint):
            effect.clear()
            joint.clear()
            if line is None:
                kind.setCurrentIndex(-1)
                return
            event: FrameEvent = line.event
            kind.setCurrentIndex(kind.findData(event.kind))
            effect.addItems(sorted(self.effects.sounds) if event.kind == "SOUND" else self.effects.surfaces)
            effect.setCurrentText(event.effect)
            if event.kind == "SURFACE":
                joint.addItems(list(dict.fromkeys([event.joint, *self.joints])))
                joint.setCurrentText(event.joint)

    def _refresh_selected(self, index: int = -1) -> None:
        line: EventLine | None = self.controls[SELECTED_EVENT_CONTROL_ID].currentData()
        self._fill_effect_fields(line)
        for identifier in (SELECTED_KIND_CONTROL_ID, SELECTED_EFFECT_CONTROL_ID, REMOVE_CONTROL_ID):
            self.controls[identifier].setEnabled(line is not None and not self.timer.isActive())
        self.controls[SELECTED_JOINT_CONTROL_ID].setEnabled(line is not None and line.event.kind == "SURFACE")
        self.audition_button.setEnabled(line is not None and line.event.kind == "SOUND")

    def edit_selected(self, value: Any = None) -> None:
        line: EventLine | None = self.controls[SELECTED_EVENT_CONTROL_ID].currentData()
        if line is None or self.timer.isActive():
            return
        kind: str = self.controls[SELECTED_KIND_CONTROL_ID].currentData()
        kind_changed: bool = kind != line.event.kind
        effect: str = self.controls[SELECTED_EFFECT_CONTROL_ID].currentText()
        joint: str = self.controls[SELECTED_JOINT_CONTROL_ID].currentText() if kind == "SURFACE" else ""
        if kind_changed:
            choices: list[str] = sorted(self.effects.sounds) if kind == "SOUND" else self.effects.surfaces
            effect = choices[0] if choices else line.event.effect
            joint = self.joints[0] if kind == "SURFACE" and self.joints else ""
        edited: FrameEvent = replace(line.event, kind=kind, effect=effect, joint=joint)
        try:
            edited.encode(self.table.newline)
        except (ValueError, UnicodeError) as error:
            self.status.setText(str(error))
            return
        line.event = edited
        if kind_changed:
            self._refresh_selected()
        self.strip.update()

    def add_event(self) -> None:
        if self.animation is None or self.timer.isActive():
            return
        kind: str = self.controls[NEW_KIND_CONTROL_ID].currentData()
        event: FrameEvent = FrameEvent(self.animations.currentText(), int(self.frame * FRAME_UNITS_PER_FRAME),
                                      kind, self.controls[NEW_EFFECT_CONTROL_ID].currentText(),
                                      self.controls[NEW_JOINT_CONTROL_ID].currentText() if kind == "SURFACE" else "")
        try:
            self.table.add(event)
        except (ValueError, UnicodeError) as error:
            self.status.setText(str(error))
            return
        self._refresh_events()
        self.controls[SELECTED_EVENT_CONTROL_ID].setCurrentIndex(self.controls[SELECTED_EVENT_CONTROL_ID].count() - 1)
        self.strip.update()

    def remove_event(self) -> None:
        line: EventLine | None = self.controls[SELECTED_EVENT_CONTROL_ID].currentData()
        if line is not None and not self.timer.isActive():
            line.removed = True
            self._refresh_events()
            self.strip.update()

    def _audition_event(self, event: FrameEvent) -> None:
        if event.kind != "SOUND" or self.game is None:
            return
        try:
            self._play_sound_bytes(self.effects.read_sample(self.game, event.effect))
        except (OSError, ValueError, RuntimeError) as error:
            self.status.setText(f"Sound unavailable: {error}")

    def _play_sound_bytes(self, sample: bytes) -> None:
        from PySide6.QtMultimedia import QSoundEffect
        if self.audio_directory is None:
            self.audio_directory = tempfile.TemporaryDirectory(prefix="tededit-animation-")
        if self.sound is None:
            self.sound = QSoundEffect(self)
        self.sound.stop()
        # QSoundEffect caches its decoded source, so each sample needs its own URL.
        path: Path = Path(self.audio_directory.name) / (sha256(sample).hexdigest() + ".wav")
        if not path.exists():
            path.write_bytes(sample)
        self.sound.setSource(QUrl.fromLocalFile(str(path)))
        self.sound.play()

    def audition_selected(self) -> None:
        line: EventLine | None = self.controls[SELECTED_EVENT_CONTROL_ID].currentData()
        if line is not None:
            self._audition_event(line.event)

    def load_file(self, path: Path) -> None:
        table: AnimationEventTable = AnimationEventTable(path.read_bytes())
        self.pause()
        self.table, self.source_path = table, path
        self._refresh_events()
        self.strip.update()
        self.status.setText(f"Loaded {path}")

    def save_file(self, path: Path) -> None:
        self.table.save(path, source_path=self.source_path)
        self.source_path = path
        self._refresh_events()
        self.status.setText(f"Saved {path}; untouched records preserved")

    def choose_load(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(self, "Load Frame Event File", str(self.source_path or ""), "Text files (*.txt);;All files (*)")
        if path:
            try:
                self.load_file(Path(path))
            except OSError as error:
                self.status.setText(f"Load failed: {error}")

    def has_unsaved_events(self) -> bool:
        return self.table.to_bytes() != self.table.source_bytes

    def confirm_unsaved(self) -> bool:
        """Ask Save / Discard / Cancel like the Events and Cinematics prompts;
        False (Cancel, or a save that did not happen) keeps the caller open."""
        if not self.has_unsaved_events():
            return True
        buttons: QMessageBox.StandardButton = (QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard
                                               | QMessageBox.StandardButton.Cancel)
        answer: QMessageBox.StandardButton = QMessageBox.question(
            self, UNSAVED_EVENTS_TITLE, "Save frame-event changes?", buttons, QMessageBox.StandardButton.Cancel)
        if answer == QMessageBox.StandardButton.Save:
            return self.choose_save()
        return answer == QMessageBox.StandardButton.Discard

    def choose_save(self) -> bool:
        default: Path = self.source_path or (self.game.root / "Data/XML/AnimationSFXMaps.txt" if self.game else Path("AnimationSFXMaps.txt"))
        path, _filter = QFileDialog.getSaveFileName(self, "Generate Frame Event File", str(default), "Text files (*.txt);;All files (*)")
        if not path:
            return False
        try:
            self.save_file(Path(path))
        except (OSError, ValueError, UnicodeError) as error:
            self.status.setText(f"Save failed: {error}")
            return False
        return True

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        if self.loaded_assets is None or self.preview.scene is not None:
            return
        try:
            assert self.game is not None
            self.preview.load_assets(self.game, self.loaded_assets)
            self._set_frame(self.frame)
        except (OSError, ValueError, RuntimeError) as error:
            self.status.setText(f"Preview unavailable: {error}")
            self.preview.release()

    def hideEvent(self, event: QHideEvent) -> None:
        self.pause()
        if self.sound is not None:
            self.sound.stop()
        super().hideEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:
        self.pause()
        self.preview.release()
        if self.sound is not None:
            self.sound.stop()
            self.sound.setSource(QUrl())
        if self.audio_directory is not None:
            self.audio_directory.cleanup()
            self.audio_directory = None
        super().closeEvent(event)
