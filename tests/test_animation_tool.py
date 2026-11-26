"""Animation table byte preservation and real shell controls using synthetic game assets.
The optional shipped-table check reads the install and writes only pytest's tmp_path.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMenu, QMessageBox, QTreeWidgetItem

from tededit.animation_assets import AnimationEffects, list_animation_models, list_animation_slots
from tededit.animation_events import AnimationEventTable, FrameEvent, TABLE_VIRTUAL_PATH
from tededit.gamedata import GameData, find_game_roots
from tededit.kernel import import_kernel_module
from tededit.ui.animation import AnimationDialog, TIMELINE_STEPS, UNSAVED_EVENTS_TITLE
from tededit.ui.animation_preview import AnimationScene
from tededit.ui.main_window import MainWindow
from test_ui_shells import app, fake_3d, make_window  # noqa: F401
from test_ui_interface_switch import switch
from test_d3d_members import idle_ala
from test_d3d_objects import building_alo, ObjectRenderer, assets_for, camera, library

SYNTHETIC_TABLE = (b"; opaque \x81 header\r\n"
    b"sound\tw_house_idle_00\t100\tBeep\r\n"
    b"SURFACE\tw_house_idle_00\t200\tFootprint\tBody\r\n\r\n"
    b"SOUND\tother_idle_00\t38\tUntouched\r\nUNKNOWN opaque record\r\n")


@pytest.fixture
def animation_game(tmp_path: Path) -> GameData:
    files: dict[str, bytes] = {
        "DATA/XML/OBJECTS.XML": b'<Objects><Prop Name="ACTOR"><Land_Model_Name>W_HOUSE.ALO</Land_Model_Name></Prop>'
            b'<Prop Name="VARIANT"><Variant_Of_Existing_Type>ACTOR</Variant_Of_Existing_Type></Prop></Objects>',
        "DATA/ART/MODELS/W_HOUSE.ALO": building_alo(),
        "DATA/ART/MODELS/W_HOUSE_IDLE_00.ALA": idle_ala(),
        "DATA/ART/MODELS/W_HOUSE_MOVE_00.ALA": idle_ala(frames=7),
        "DATA/XML/SFXEVENTFILES.XML": b'<Files><File>SFX.XML</File></Files>',
        "DATA/XML/SFX.XML": b'<SFXEvents><SFXEvent Name="Preset_GUI"><Is_Preset>Yes</Is_Preset></SFXEvent>'
            b'<SFXEvent Name="Beep"><Samples>missing.wav tone.wav</Samples></SFXEvent>'
            b'<SFXEvent Name="Other"><Samples>tone.wav</Samples></SFXEvent></SFXEvents>',
        "DATA/XML/SURFACEFX.XML": b'<SurfaceEffects><SurfaceFX name="Footprint"/><SurfaceFX name="Dust"/></SurfaceEffects>',
        "DATA/AUDIO/SFX/TONE.WAV": b'RIFF synthetic sample',
        TABLE_VIRTUAL_PATH: SYNTHETIC_TABLE,
    }
    for name, raw in files.items():
        path: Path = tmp_path / 'game' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return GameData(tmp_path / 'game', cache_root=tmp_path / 'cache')


@pytest.mark.parametrize('raw', [b'', SYNTHETIC_TABLE, b'\xef\xbb\xbfSOUND a 0 fx\nSURFACE a 123 fx Bone\n',
    b'\xff\xfeopaque\r\nSOUND\ta\tbad\tfx\nSOUND a 0 fx extra\nSURFACE a 0 fx\n', b'SOUND a 19 fx', b'SOUND a 19 \x81'])
def test_animation_table_roundtrip(raw: bytes, tmp_path: Path) -> None:
    table: AnimationEventTable = AnimationEventTable(raw)
    assert table.to_bytes() == raw
    output: Path = tmp_path / 'AnimationSFXMaps.txt'
    table.save(output)
    assert output.read_bytes() == raw
    assert AnimationEventTable(output.read_bytes()).to_bytes() == raw


def test_animation_table_edit_preserves_other_bytes(tmp_path: Path) -> None:
    table: AnimationEventTable = AnimationEventTable(SYNTHETIC_TABLE)
    record = table.events_for('W_HOUSE_IDLE_00')[0]
    record.event = replace(record.event, effect='Other')
    table.events_for('W_HOUSE_IDLE_00')[1].removed = True
    table.add(FrameEvent('W_HOUSE_IDLE_00', 123, 'SURFACE', 'Dust', 'Body'))
    expected: bytes = (b'; opaque \x81 header\r\nSOUND\tw_house_idle_00\t100\tOther\r\n\r\n'
        b'SOUND\tother_idle_00\t38\tUntouched\r\nUNKNOWN opaque record\r\n'
        b'SURFACE\tW_HOUSE_IDLE_00\t123\tDust\tBody\r\n')
    path: Path = tmp_path / 'events.txt'
    table.save(path)
    assert path.read_bytes() == expected
    assert AnimationEventTable(expected).to_bytes() == expected


def test_animation_table_external_change_and_unterminated_append(tmp_path: Path) -> None:
    path: Path = tmp_path / 'events.txt'
    original: bytes = b'SOUND a 0 fx'
    path.write_bytes(original)
    table: AnimationEventTable = AnimationEventTable(original)
    table.add(FrameEvent('a', 123, 'SOUND', 'New'))
    assert table.to_bytes() == original + b'\r\nSOUND\ta\t123\tNew\r\n'
    path.write_bytes(b'external edit')
    with pytest.raises(OSError, match='changed on disk'):
        table.save(path, source_path=path)
    assert path.read_bytes() == b'external edit'


def test_shipped_animation_table_roundtrip(tmp_path: Path) -> None:
    roots: list[Path] = find_game_roots()
    for root in roots:
        game: GameData = GameData(root, cache_root=tmp_path / 'cache')
        if not game.exists(TABLE_VIRTUAL_PATH):
            continue
        raw: bytes = game.read(TABLE_VIRTUAL_PATH)
        table: AnimationEventTable = AnimationEventTable(raw)
        assert sum(line.event is not None for line in table.lines) > 0
        assert all(line.event is not None for line in table.lines if line.raw.strip())
        assert table.to_bytes() == raw
        output: Path = tmp_path / 'AnimationSFXMaps.txt'
        table.save(output)
        assert output.read_bytes() == raw
        edited = next(line for line in table.lines if line.event is not None)
        edited.event = replace(edited.event, effect='TED_EDIT_TEST')
        expected: bytes = b''.join(line.raw if line is not edited else edited.event.encode(b'\r\n') for line in table.lines)
        table.save(output)
        assert output.read_bytes() == expected
        return
    pytest.skip('Shipped AnimationSFXMaps.txt is absent')


def test_animation_game_catalog_and_samples(animation_game: GameData) -> None:
    models = list_animation_models(animation_game)
    assert [model.name for model in models] == ['ACTOR', 'VARIANT']
    assert models[1].model == 'W_HOUSE.ALO'
    assert len(list_animation_slots(animation_game, models[0])) == 2
    effects: AnimationEffects = AnimationEffects.load(animation_game)
    assert effects.surfaces == ['Dust', 'Footprint']
    assert effects.read_sample(animation_game, 'beep') == b'RIFF synthetic sample'
    with pytest.raises(ValueError, match='Preset'):
        effects.read_sample(animation_game, 'Preset_GUI')


def open_animation(window: MainWindow, app: QApplication, shell: str) -> AnimationDialog:
    if shell == 'modern':
        assert switch(window, app, 'modern')[0]
        QTest.mouseClick(window.shell.rail_buttons['Animation'], Qt.MouseButton.LeftButton)
    else:
        menu: QMenu = window.shell.classic_menus.ted_edit_menus['tools']
        assert window.animation_action in menu.actions()
        window.animation_action.trigger()
    app.processEvents()
    dialog: AnimationDialog = window.animation_dialog
    assert dialog.isVisible()
    return dialog


def select_model(dialog: AnimationDialog, app: QApplication) -> None:
    category: QTreeWidgetItem = dialog.tree.topLevelItem(0)
    category.setExpanded(True)
    leaf: QTreeWidgetItem = category.child(0)
    QTest.mouseClick(dialog.tree.viewport(), Qt.MouseButton.LeftButton,
                     pos=dialog.tree.visualItemRect(leaf).center())
    app.processEvents()
    assert dialog.current_model.text() == 'W_HOUSE.ALO'
    assert dialog.animations.currentText() == 'W_HOUSE_IDLE_00'
    assert dialog.animation is not None, dialog.status.text()


@pytest.mark.parametrize('shell', ['legacy', 'modern'])
def test_animation_controls_both_shells(make_window: Callable[[], MainWindow], app: QApplication,
    animation_game: GameData, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, shell: str) -> None:
    window: MainWindow = make_window()
    window.game_data = animation_game
    dialog: AnimationDialog = open_animation(window, app, shell)
    assert not dialog.controls[1160].isEnabled()
    frames: list[float] = []
    monkeypatch.setattr(dialog.preview, 'show_frame', lambda animation, frame: frames.append(frame))
    select_model(dialog, app)
    assert not dialog.controls[1141].isEnabled()
    dialog.slider.setValue(400)
    assert dialog.frame == pytest.approx(1.2)
    dialog.controls[1140].setCurrentText('Beep')
    QTest.mouseClick(dialog.controls[1160], Qt.MouseButton.LeftButton)
    assert dialog.table.events_for('W_HOUSE_IDLE_00')[-1].event == FrameEvent('W_HOUSE_IDLE_00', 120, 'SOUND', 'Beep')
    dialog.controls[1152].setCurrentText('Other')
    assert dialog.controls[1148].currentData().event.effect == 'Other'
    dialog.controls[1153].setCurrentIndex(1)
    assert dialog.controls[1154].isEnabled()
    dialog.controls[1152].setCurrentText('Footprint')
    dialog.controls[1154].setCurrentText('Body')
    assert dialog.controls[1148].currentData().event == FrameEvent('W_HOUSE_IDLE_00', 120, 'SURFACE', 'Footprint', 'Body')
    QTest.mouseClick(dialog.controls[1162], Qt.MouseButton.LeftButton)
    assert len(dialog.table.events_for('W_HOUSE_IDLE_00')) == 2
    dialog.controls[1147].setCurrentIndex(1)
    assert dialog.controls[1141].isEnabled()
    dialog.controls[1140].setCurrentText('Dust')
    dialog.controls[1141].setCurrentText('Body')
    QTest.mouseClick(dialog.controls[1160], Qt.MouseButton.LeftButton)
    assert dialog.table.events_for('W_HOUSE_IDLE_00')[-1].event == FrameEvent('W_HOUSE_IDLE_00', 120, 'SURFACE', 'Dust', 'Body')
    dialog.controls[1147].setCurrentIndex(0)
    assert not dialog.controls[1141].isEnabled() and dialog.controls[1141].count() == 0
    dialog.controls[1140].setCurrentText('Beep')
    QTest.mouseClick(dialog.controls[1160], Qt.MouseButton.LeftButton)
    auditioned: list[bytes] = []
    monkeypatch.setattr(dialog, '_play_sound_bytes', auditioned.append)
    QTest.mouseClick(dialog.audition_button, Qt.MouseButton.LeftButton)
    assert auditioned == [b'RIFF synthetic sample']
    QTest.mouseClick(dialog.show_all, Qt.MouseButton.LeftButton, pos=QPoint(5, dialog.show_all.height() // 2))
    dialog.controls[1148].setCurrentIndex(0)
    assert dialog.controls[1148].currentData().event.frame_units == 100
    dialog.controls[1152].setCurrentText('Other')
    assert dialog.event_count.text() == '4'
    output: Path = tmp_path / 'saved.txt'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *args: (str(output), ''))
    QTest.mouseClick(dialog.controls[1161], Qt.MouseButton.LeftButton)
    expected: bytes = SYNTHETIC_TABLE.replace(b'sound\tw_house_idle_00\t100\tBeep',
        b'SOUND\tw_house_idle_00\t100\tOther') + b'SURFACE\tW_HOUSE_IDLE_00\t120\tDust\tBody\r\nSOUND\tW_HOUSE_IDLE_00\t120\tBeep\r\n'
    assert output.read_bytes() == expected
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *args: (str(output), ''))
    QTest.mouseClick(dialog.load_button, Qt.MouseButton.LeftButton)
    assert dialog.table.to_bytes() == expected
    assert animation_game.read(TABLE_VIRTUAL_PATH) == SYNTHETIC_TABLE
    assert frames[-1] == pytest.approx(1.2)
    dialog.close()


@pytest.mark.parametrize('shell', ['legacy', 'modern'])
def test_animation_transport_both_shells(make_window: Callable[[], MainWindow], app: QApplication,
    animation_game: GameData, monkeypatch: pytest.MonkeyPatch, shell: str) -> None:
    window: MainWindow = make_window()
    window.game_data = animation_game
    dialog: AnimationDialog = open_animation(window, app, shell)
    select_model(dialog, app)
    samples: list[bytes] = []
    monkeypatch.setattr(dialog, '_play_sound_bytes', samples.append)
    dialog.slider.setValue(200)
    QTest.mouseClick(dialog.controls[1117], Qt.MouseButton.LeftButton)
    assert dialog.timer.isActive() and not dialog.controls[1160].isEnabled()
    assert not dialog.controls[1148].isEnabled()
    dialog.advance(.05)
    assert dialog.frame == pytest.approx(2.1) and samples == [b'RIFF synthetic sample']
    QTest.mouseClick(dialog.controls[1125], Qt.MouseButton.LeftButton)
    assert not dialog.timer.isActive() and dialog.frame == pytest.approx(2.1)
    dialog.advance(1.)
    assert dialog.frame == pytest.approx(2.1)
    QTest.mouseClick(dialog.controls[1117], Qt.MouseButton.LeftButton)
    dialog.advance(.05)
    assert dialog.frame == pytest.approx(.6)
    dialog.slider.setValue(500)
    assert not dialog.timer.isActive() and dialog.frame == pytest.approx(1.5)
    QTest.mouseClick(dialog.controls[1118], Qt.MouseButton.LeftButton)
    assert dialog.frame == pytest.approx(2.5)
    QTest.mouseClick(dialog.controls[1119], Qt.MouseButton.LeftButton)
    assert dialog.frame == pytest.approx(1.5)
    QTest.mouseClick(dialog.strip, Qt.MouseButton.LeftButton, pos=QPoint(1, dialog.strip.height() // 2))
    assert dialog.frame == pytest.approx(round(TIMELINE_STEPS / (dialog.strip.width() - 1)) * 3. / TIMELINE_STEPS)
    dialog.animations.setCurrentIndex(1)
    assert dialog.length_frames == 6.
    dialog.slider.setValue(500)
    QTest.mouseClick(dialog.controls[1143], Qt.MouseButton.LeftButton)
    assert dialog.frame == 0. and dialog.slider.value() == 0
    assert window.session.map_document is None
    dialog.close()


def test_animation_renderer_poses_rigid_and_skinned_parts() -> None:
    renderer: Any = ObjectRenderer()
    scene: AnimationScene = AnimationScene(renderer, library())
    scene.set_assets(replace(assets_for(names=('HOUSE',)), factions=(), colour_override=(1., 1., 1., 1.)))
    scene.animation = import_kernel_module('alamo_anim').parse_animation(idle_ala())
    scene.frame = 0.
    scene.sync(camera(), 640, 480, budget=None)
    initial: list[np.ndarray] = [draw.world.copy() for draws in scene._draws.values() for draw in draws]
    initial_skin: np.ndarray = next(value.copy() for draws in scene._draws.values() for draw in draws
                                    for name, value in draw.overrides if name == "SKINMATRIXARRAY")
    scene.frame = 1.
    scene._place(force=True)
    scene.sync(camera(), 640, 480, budget=None)
    changed: list[Any] = [draw for draws in scene._draws.values() for draw in draws]
    assert any(not np.array_equal(before, after.world) for before, after in zip(initial, changed))
    assert any(not np.array_equal(initial_skin, value) for draw in changed
               for name, value in draw.overrides if name == "SKINMATRIXARRAY")
    assert scene.opaque_draws and scene.transparent_draws
    scene.clear()


def test_animation_reopens_and_rebinds_without_losing_edits(make_window: Callable[[], MainWindow], app: QApplication,
    animation_game: GameData, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    window: MainWindow = make_window()
    dialog: AnimationDialog = open_animation(window, app, 'legacy')
    assert dialog.tree.topLevelItemCount() == 0
    dialog.close()
    window.game_data = animation_game
    dialog = open_animation(window, app, 'legacy')
    select_model(dialog, app)
    dialog.slider.setValue(500)
    dialog.controls[1140].setCurrentText('Beep')
    QTest.mouseClick(dialog.controls[1160], Qt.MouseButton.LeftButton)
    before: bytes = dialog.table.to_bytes()
    source: Path | None = dialog.source_path
    dialog.close()
    restored: list[Any] = []
    monkeypatch.setattr(dialog.preview, 'load_assets', lambda game, assets: restored.append(assets))
    monkeypatch.setattr(dialog.preview, 'show_frame', lambda animation, frame: None)
    assert open_animation(window, app, 'legacy') is dialog
    assert restored == [dialog.loaded_assets] and dialog.frame == 1.5
    assert dialog.table.to_bytes() == before
    dialog.close()
    # A different GameData view may have a different table. Dirty work stays attached
    # to its original source until the user explicitly loads a replacement.
    window.game_data = GameData(animation_game.root, cache_root=tmp_path / 'second-cache')
    dialog = open_animation(window, app, 'legacy')
    assert dialog.game is window.game_data and dialog.tree.topLevelItemCount() > 0
    assert dialog.table.to_bytes() == before and dialog.source_path == source
    assert 'unsaved' in dialog.status.text()
    dialog.close()


def test_animation_audio_uses_sample_specific_sources(make_window: Callable[[], MainWindow], app: QApplication) -> None:
    from PySide6.QtCore import QUrl

    class FakeSound:
        def __init__(self) -> None:
            self.sources: list[QUrl] = []
            self.played = 0

        def stop(self) -> None:
            return

        def setSource(self, source: QUrl) -> None:
            self.sources.append(source)

        def play(self) -> None:
            self.played += 1

    dialog: AnimationDialog = open_animation(make_window(), app, 'legacy')
    sound: FakeSound = FakeSound()
    dialog.sound = sound
    dialog._play_sound_bytes(b'first sample')
    dialog._play_sound_bytes(b'second sample')
    assert sound.sources[0] != sound.sources[1]
    assert Path(sound.sources[0].toLocalFile()).read_bytes() == b'first sample'
    assert Path(sound.sources[1].toLocalFile()).read_bytes() == b'second sample'
    dialog._play_sound_bytes(b'first sample')
    assert sound.sources[0] == sound.sources[2] and sound.played == 3
    audio_folder: Path = Path(dialog.audio_directory.name)
    dialog.close()
    assert not audio_folder.exists()


def test_animation_preview_release_clears_input_state(app: QApplication) -> None:
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QWidget
    from tededit.ui.animation_preview import AnimationPreview

    parent: QWidget = QWidget()
    preview: AnimationPreview = AnimationPreview(parent)
    preview.camera = camera()
    preview.drag_position = QPointF(1., 1.)
    preview.release()
    assert preview.camera is None and preview.drag_position is None
    QTest.mouseMove(preview, QPoint(20, 20))
    wheel: QWheelEvent = QWheelEvent(QPointF(1, 1), QPointF(1, 1), QPoint(), QPoint(0, 120),
        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(preview, wheel)
    parent.deleteLater()


def test_animation_clean_rebind_clears_old_table(make_window: Callable[[], MainWindow], app: QApplication,
    animation_game: GameData, tmp_path: Path) -> None:
    window: MainWindow = make_window()
    window.game_data = animation_game
    dialog: AnimationDialog = open_animation(window, app, 'legacy')
    assert dialog.source_path is not None and dialog.table.to_bytes() == SYNTHETIC_TABLE
    dialog.set_game(None)
    assert dialog.source_path is None and dialog.table.to_bytes() == b''
    dialog.set_game(animation_game)
    assert dialog.table.to_bytes() == SYNTHETIC_TABLE
    empty_game: Path = tmp_path / 'empty-game'
    (empty_game / 'Data').mkdir(parents=True)
    dialog.set_game(GameData(empty_game, cache_root=tmp_path / 'empty-cache'))
    assert dialog.source_path is None and dialog.table.to_bytes() == b''
    dialog.close()


def test_animation_unavailable_model_does_not_restore_old_assets(make_window: Callable[[], MainWindow],
    app: QApplication, animation_game: GameData, monkeypatch: pytest.MonkeyPatch) -> None:
    from tededit.animation_assets import AnimationModel

    window: MainWindow = make_window()
    window.game_data = animation_game
    dialog: AnimationDialog = open_animation(window, app, 'legacy')
    select_model(dialog, app)
    assert dialog.loaded_assets is not None
    broken: QTreeWidgetItem = QTreeWidgetItem(dialog.tree.topLevelItem(0), ['Missing model'])
    broken.setData(0, Qt.ItemDataRole.UserRole, AnimationModel('MISSING', 'Prop', 'MISSING.ALO', 'MISSING', 'land'))
    dialog.tree.setCurrentItem(broken)
    assert dialog.loaded_assets is None and dialog.animation is None
    assert not dialog.controls[1160].isEnabled()
    dialog.close()
    loaded: list[Any] = []
    monkeypatch.setattr(dialog.preview, 'load_assets', lambda game, assets: loaded.append(assets))
    open_animation(window, app, 'legacy')
    assert loaded == []
    dialog.close()


def test_animation_timer_crosses_loops_and_zero_events(make_window: Callable[[], MainWindow], app: QApplication,
    animation_game: GameData, monkeypatch: pytest.MonkeyPatch) -> None:
    import tededit.ui.animation as animation_module

    window: MainWindow = make_window()
    window.game_data = animation_game
    dialog: AnimationDialog = open_animation(window, app, 'legacy')
    select_model(dialog, app)
    dialog.table.add(FrameEvent('W_HOUSE_IDLE_00', 0, 'SOUND', 'Beep'))
    samples: list[bytes] = []
    monkeypatch.setattr(dialog, '_play_sound_bytes', samples.append)
    clock_seconds: list[float] = [0.]
    monkeypatch.setattr(animation_module, 'monotonic', lambda: clock_seconds[0])
    QTest.mouseClick(dialog.controls[1117], Qt.MouseButton.LeftButton)
    assert len(samples) == 1
    clock_seconds[0] += .2
    dialog.timer.timeout.emit()
    assert dialog.frame == pytest.approx(0., abs=1e-10)
    # Initial zero, then each loop's frame-one event and wrapped zero.
    assert len(samples) == 5
    QTest.mouseClick(dialog.controls[1125], Qt.MouseButton.LeftButton)
    assert not dialog.timer.isActive()
    dialog.close()


@pytest.mark.parametrize('answer', [QMessageBox.StandardButton.Save, QMessageBox.StandardButton.Discard,
                                    QMessageBox.StandardButton.Cancel])
def test_closing_window_asks_about_unsaved_frame_events(make_window: Callable[[], MainWindow], app: QApplication,
    animation_game: GameData, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    answer: QMessageBox.StandardButton) -> None:
    window: MainWindow = make_window()
    window.game_data = animation_game
    dialog: AnimationDialog = open_animation(window, app, 'legacy')
    select_model(dialog, app)
    QTest.mouseClick(dialog.show_all, Qt.MouseButton.LeftButton, pos=QPoint(5, dialog.show_all.height() // 2))
    dialog.controls[1148].setCurrentIndex(0)
    dialog.controls[1152].setCurrentText('Other')
    edited: bytes = dialog.table.to_bytes()
    assert edited != SYNTHETIC_TABLE
    titles: list[str] = []

    def question(*args: Any) -> QMessageBox.StandardButton:
        titles.append(args[1])
        return answer
    monkeypatch.setattr(QMessageBox, 'question', question)
    output: Path = tmp_path / 'saved.txt'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *args: (str(output), ''))
    is_closed: bool = window.close()
    assert titles == [UNSAVED_EVENTS_TITLE]
    assert is_closed == (answer != QMessageBox.StandardButton.Cancel)
    if answer == QMessageBox.StandardButton.Cancel:
        assert window.isVisible() and dialog.table.to_bytes() == edited
        dialog.close()
    assert output.exists() == (answer == QMessageBox.StandardButton.Save)
    if answer == QMessageBox.StandardButton.Save:
        assert output.read_bytes() == edited
    assert animation_game.read(TABLE_VIRTUAL_PATH) == SYNTHETIC_TABLE
