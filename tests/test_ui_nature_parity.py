"""Drive dialog 134 and Modern Nature controls with generated maps and game XML.
Settings and profile paths come from conftest's isolated fixtures.
"""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
from pathlib import Path
import struct
from typing import Any

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QFileDialog, QPushButton

from tededit import fields, kernel
from tededit.controllers.environment import EnvironmentController, FILL_ANGLE_FIELDS
from tededit.document import MapDocument
from tededit.gamedata import GameData, load_environment_choices
from tededit.ui.classic.field_row import ClassicField
from tededit.ui.main_window import MainWindow
from tededit.ui.settings_dock import FieldEditor
from test_environments import environment_map, settings_map  # noqa: F401
from test_ui_interface_switch import switch
from test_ui_shells import app, fake_3d, make_window  # noqa: F401

ENVIRONMENT_RECORD_PATH = (("c", 1), ("c", 0x100), ("c", 4), ("c", 6))
SUN_Z_DEGREES = 300.0
SUN_TILT_DEGREES = 35.0
MANUAL_FILL_DEGREES = 45.0
CHUNK_HEADER_SIZE_BYTES = 8
FLOAT_TOLERANCE_DEGREES = 0.0001


@dataclass
class NatureControls:
    current: QComboBox
    force_fill: QCheckBox
    mirror: QPushButton
    save: QPushButton
    editors: dict[str, FieldEditor]
    choices: dict[str, QComboBox]


def open_nature(window: MainWindow, application: QApplication, shell: str) -> NatureControls:
    if shell == "modern" and window.shell.name != "modern":
        assert switch(window, application, "modern")[0]
    if shell == "legacy":
        assert window.shell.tool_pane.select_page("environment")
        application.processEvents()
        page: Any = window.shell.tool_pane.pages["environment"]
        rows: list[ClassicField] = page.findChildren(ClassicField)
        return NatureControls(page.controls["environment.environment"][0],
                              page.controls["environment.force_fill"][0],
                              page.controls["environment.mirror_sun"][0],
                              page.controls["environment.save"][0],
                              {row.name: row.editor for row in rows if row.editor is not None},
                              {row.name: row.choice for row in rows if row.choice is not None})
    assert window.shell.activate_entry("Environment")
    application.processEvents()
    editor: Any = window.shell.right_panel.controls["environment.fields"]
    return NatureControls(editor.environment_current, editor.force_fill,
                          editor.environment_buttons["mirror_sun"], editor.environment_buttons["save"],
                          editor.editors, {name: item.combo for name, item in editor.editors.items()
                                           if item.is_resource_choice})


def edit_angle(editor: FieldEditor, value_degrees: float, application: QApplication) -> None:
    spin: Any = editor.spins[0]
    spin.lineEdit().setFocus()
    spin.lineEdit().selectAll()
    QTest.keyClicks(spin.lineEdit(), str(value_degrees))
    QTest.keyClick(spin.lineEdit(), Qt.Key.Key_Return)
    application.processEvents()


def replace_minis(raw: bytes, index: int, replacements: dict[int, bytes]) -> bytes:
    tree: Any = kernel.import_kernel_module("ted_format").parse(raw)
    record: Any = tree.find_all(ENVIRONMENT_RECORD_PATH)[index]
    for mini in record.body.minis:
        mini.payload = replacements.get(mini.mini_id, mini.payload)
    return tree.to_bytes(use_cache=False)


def assert_saved(document: MapDocument, expected: bytes) -> None:
    assert document.preview_bytes == expected
    assert document.save().written
    assert document.path.read_bytes() == expected
    assert MapDocument(document.path).preview_bytes == expected


@pytest.mark.parametrize("shell", ("legacy", "modern"))
def test_force_fill_real_controls_and_saved_bytes(
    make_window: Callable[[], MainWindow], environment_map: tuple[MapDocument, bytes],
    app: QApplication, shell: str,
) -> None:
    window: MainWindow = make_window()
    document, raw = environment_map
    window.show_document(document)
    controls: NatureControls = open_nature(window, app, shell)
    assert controls.force_fill.isChecked() and not controls.mirror.isEnabled()
    assert all(not controls.editors[name].isEnabled() for name in FILL_ANGLE_FIELDS)
    edit_angle(controls.editors["env.sun_z"], SUN_Z_DEGREES, app)
    assert len(document.history.labels) == 1
    edit_angle(controls.editors["env.sun_tilt"], SUN_TILT_DEGREES, app)
    assert len(document.history.labels) == 2
    for number, expected_z in ((1, 60.0), (2, 180.0)):
        assert fields.read_value(document, f"env.fill{number}_z", {"env": 0}) == pytest.approx(
            expected_z, abs=FLOAT_TOLERANCE_DEGREES)
        assert fields.read_value(document, f"env.fill{number}_tilt", {"env": 0}) == pytest.approx(
            -SUN_TILT_DEGREES, abs=FLOAT_TOLERANCE_DEGREES)
    # Independent radians packing checks the actual file payloads, not a shared writer's output.
    expected: bytes = replace_minis(raw, 0, {
        0x08: struct.pack("<f", math.radians(SUN_Z_DEGREES)),
        0x0B: struct.pack("<f", math.radians(SUN_TILT_DEGREES)),
        0x09: bytes.fromhex("8d0a863f"),
        0x0A: bytes.fromhex("d80f4940"),
        0x0C: bytes.fromhex("a9611cbf"),
        0x0D: bytes.fromhex("a9611cbf"),
    })
    assert_saved(document, expected)
    assert document.undo() and document.undo() and document.preview_bytes == raw
    assert document.redo() and document.redo() and document.preview_bytes == expected
    before: bytes = document.preview_bytes
    labels: tuple[str, ...] = document.history.labels
    controls.force_fill.click()
    app.processEvents()
    assert document.preview_bytes == before and document.history.labels == labels
    assert controls.mirror.isEnabled()
    assert all(controls.editors[name].isEnabled() for name in FILL_ANGLE_FIELDS)
    edit_angle(controls.editors["env.sun_z"], MANUAL_FILL_DEGREES, app)
    assert fields.read_value(document, "env.fill1_z", {"env": 0}) == pytest.approx(60.0)
    for name in sorted(FILL_ANGLE_FIELDS):
        edit_angle(controls.editors[name], MANUAL_FILL_DEGREES, app)
        assert fields.read_value(document, name, {"env": 0}) == pytest.approx(MANUAL_FILL_DEGREES)
    before = document.preview_bytes
    controls.mirror.click()
    app.processEvents()
    assert document.history.labels[-1] == "Mirror Sun"
    assert fields.read_value(document, "env.fill1_z", {"env": 0}) == pytest.approx(225.0)
    assert fields.read_value(document, "env.fill2_z", {"env": 0}) == pytest.approx(MANUAL_FILL_DEGREES)
    assert fields.read_value(document, "env.fill1_tilt", {"env": 0}) == pytest.approx(-SUN_TILT_DEGREES)
    mirrored: bytes = document.preview_bytes
    assert_saved(document, mirrored)
    assert document.undo() and document.preview_bytes == before
    controls.force_fill.click()
    app.processEvents()
    assert controls.force_fill.isChecked() and not controls.mirror.isEnabled()
    assert document.history.labels[-1] == "Align fill lights"
    # Alignment belongs to the controller session and survives a shell rebuild.
    controls.force_fill.click()
    assert switch(window, app, "modern" if shell == "legacy" else "legacy")[0]
    assert not window.controllers.environment.get("force_fill")
    assert EnvironmentController(window.controllers).get("force_fill")


@pytest.mark.parametrize("shell", ("legacy", "modern"))
def test_current_rename_target_and_tee_bytes(
    make_window: Callable[[], MainWindow], environment_map: tuple[MapDocument, bytes], app: QApplication,
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, shell: str,
) -> None:
    window: MainWindow = make_window()
    document, raw = environment_map
    window.show_document(document)
    controls: NatureControls = open_nature(window, app, shell)
    controls.current.setCurrentIndex(1)
    app.processEvents()
    assert document.current_environment() == 1
    controls.current.lineEdit().setFocus()
    controls.current.lineEdit().selectAll()
    QTest.keyClicks(controls.current.lineEdit(), "Evening")
    app.processEvents()
    assert fields.read_value(document, "env.name", {"env": 1}) == "Evening"
    assert fields.read_value(document, "env.name", {"env": 0}) == "Synthetic 0"
    assert controls.current.currentData() == 1
    expected: bytes = replace_minis(kernel.import_kernel_module("ted_envsets").select_env(raw, 1),
                                    1, {0x14: b"Evening\0"})
    assert document.preview_bytes == expected
    edit_angle(controls.editors["env.sun_intensity"], 0.375, app)
    assert fields.read_value(document, "env.sun_intensity", {"env": 1}) == 0.375
    assert fields.read_value(document, "env.sun_intensity", {"env": 0}) == 0.25
    expected = replace_minis(expected, 1, {0x05: struct.pack("<f", 0.375)})
    assert_saved(document, expected)
    destination: Path = tmp_path / f"{shell}.tee"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args, **kwargs: (str(destination), ""))
    controls.save.click()
    tree: Any = kernel.import_kernel_module("ted_format").parse(expected)
    listing: Any = tree.find_all(ENVIRONMENT_RECORD_PATH[:-1])[0]
    assert destination.read_bytes() == expected[listing.src_span.offset + CHUNK_HEADER_SIZE_BYTES:
                                                listing.src_span.offset + listing.src_span.length]
    controls.current.lineEdit().selectAll()
    QTest.keyClick(controls.current.lineEdit(), Qt.Key.Key_Backspace)
    app.processEvents()
    assert fields.read_value(document, "env.name", {"env": 1}) == "Environment 2"
    assert document.undo() and fields.read_value(document, "env.name", {"env": 1}) == "Evening"
    assert controls.current.currentText() == "Evening"


@pytest.mark.parametrize("shell", ("legacy", "modern"))
def test_alignment_failure_rolls_back_sun_and_all_fills(
    make_window: Callable[[], MainWindow], environment_map: tuple[MapDocument, bytes], app: QApplication,
    monkeypatch: pytest.MonkeyPatch, shell: str,
) -> None:
    window: MainWindow = make_window()
    document, raw = environment_map
    window.show_document(document)
    controls: NatureControls = open_nature(window, app, shell)
    original_set_field: Callable[..., bool] = document.set_field

    def refuse_second_fill(name: str, target: dict[str, int] | None, value: object) -> bool:
        if name == "env.fill2_z":
            raise kernel.WriteRefusal("test-refusal", "Second fill is unavailable")
        return original_set_field(name, target, value)

    monkeypatch.setattr(document, "set_field", refuse_second_fill)
    edit_angle(controls.editors["env.sun_z"], SUN_Z_DEGREES, app)
    assert document.preview_bytes == raw and not document.dirty
    assert document.history.labels == () and document.history.stroke is None


@pytest.mark.parametrize("kind", ("land", "space"))
def test_name_writer_verifies_payload_and_preserves_redo(kind: str) -> None:
    document: MapDocument = MapDocument.new(kind)
    raw: bytes = document.preview_bytes
    assert document.set_field("env.name", {"env": 0}, "Night sky")
    assert document.preview_bytes == replace_minis(raw, 0, {0x14: b"Night sky\0"})
    assert document.undo() and document.preview_bytes == raw and document.history.can_redo
    before: Any = document._object_snapshot()
    invalid_names: tuple[object, ...] = ("", "bad\0name", "non-ascii \u2603", "x" * 255, None)
    for name in invalid_names:
        with pytest.raises((ValueError, kernel.WriteRefusal)):
            document.set_field("env.name", {"env": 0}, name)
        assert document._object_snapshot() == before and document.history.can_redo
    assert document.redo()
    assert fields.read_value(document, "env.name", {"env": 0}) == "Night sky"


def test_modern_bar_current_renames_and_nature_follows(
    make_window: Callable[[], MainWindow], environment_map: tuple[MapDocument, bytes], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = environment_map[0]
    window.show_document(document)
    controls: NatureControls = open_nature(window, app, "modern")
    bar_current: QComboBox = window.shell.context_bar.controls["environment.environment"]
    bar_current.setCurrentIndex(1)
    app.processEvents()
    bar_current.lineEdit().selectAll()
    QTest.keyClicks(bar_current.lineEdit(), "Bar sky")
    app.processEvents()
    assert controls.current.currentText() == "Bar sky"
    assert fields.read_value(document, "env.name", {"env": 1}) == "Bar sky"
    edit_angle(controls.editors["env.sun_intensity"], 0.375, app)
    assert fields.read_value(document, "env.sun_intensity", {"env": 1}) == 0.375


@pytest.mark.parametrize("shell", ("legacy", "modern"))
def test_new_space_current_alignment_and_mirror_without_land_mirrors(
    make_window: Callable[[], MainWindow], app: QApplication, tmp_path: Path, shell: str,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = MapDocument.new("space")
    window.show_document(document)
    controls: NatureControls = open_nature(window, app, shell)
    assert controls.current.isEnabled() and controls.current.currentData() == 0
    controls.current.lineEdit().selectAll()
    QTest.keyClicks(controls.current.lineEdit(), "Void")
    assert fields.read_value(document, "env.name", {"env": 0}) == "Void"
    edit_angle(controls.editors["env.sun_z"], SUN_Z_DEGREES, app)
    edit_angle(controls.editors["env.sun_tilt"], SUN_TILT_DEGREES, app)
    controls.force_fill.click()
    app.processEvents()
    assert controls.mirror.isEnabled()
    before_mirror: bytes = document.preview_bytes
    controls.mirror.click()
    app.processEvents()
    assert document.history.labels[-1] == "Mirror Sun"
    assert fields.read_value(document, "env.fill1_z", {"env": 0}) == pytest.approx(120.0)
    assert fields.read_value(document, "env.fill1_tilt", {"env": 0}) == pytest.approx(-SUN_TILT_DEGREES)
    expected: bytes = replace_minis(before_mirror, 0, {
        0x09: bytes.fromhex("8f0a0640"),
        0x0C: bytes.fromhex("a9611cbf"),
    })
    assert document.preview_bytes == expected
    destination: Path = tmp_path / f"new-space-{shell}.ted"
    assert document.save(destination).written
    assert destination.read_bytes() == expected
    assert MapDocument(destination).preview_bytes == expected


@pytest.mark.parametrize("marker_payload", (b"bad", b"\x25\x04\x01\0\0\0"))
def test_single_space_fallback_refuses_malformed_current_marker(
    make_window: Callable[[], MainWindow], app: QApplication, marker_payload: bytes,
) -> None:
    document: MapDocument = MapDocument.new("space")
    tree: Any = kernel.import_kernel_module("ted_format").parse(document.preview_bytes)
    tree.find_all(ENVIRONMENT_RECORD_PATH[:2] + (("c", 8),))[0].body.payload = marker_payload
    document = MapDocument.from_bytes(tree.to_bytes(use_cache=False))
    window: MainWindow = make_window()
    window.show_document(document)
    controls: NatureControls = open_nature(window, app, "legacy")
    assert not controls.current.isEnabled()
    assert window.controllers.environment.get("environment") is None


@pytest.fixture
def nature_game(tmp_path: Path) -> GameData:
    root: Path = tmp_path / "game"
    xml: Path = root / "Data" / "XML"
    xml.mkdir(parents=True)
    (xml / "GameObjectFiles.xml").write_text(
        "<Files><File>Skies.xml</File><File>Duplicates.xml</File></Files>", encoding="ascii")
    (xml / "Skies.xml").write_text(
        '<Types><LandPrimarySkydome Name="land_day"/><LandSecondarySkydome Name="land_cloud"/>'
        '<SpacePrimarySkydome Name="space_stars"/><SpaceSecondarySkydome Name="space_nebula"/>'
        '<Prop Name="not_a_sky"/></Types>', encoding="ascii")
    (xml / "Duplicates.xml").write_text(
        '<Types><SpacePrimarySkydome Name="land_day"/></Types>', encoding="ascii")
    (xml / "Unlisted.xml").write_text('<Types><LandPrimarySkydome Name="unlisted"/></Types>', encoding="ascii")
    (xml / "WeatherScenarios.xml").write_text(
        '<WeatherScenarios><Weather_Scenario Name="ash_random"/>'
        '<Weather_Scenario name="rain"/></WeatherScenarios>', encoding="ascii")
    return GameData(root)


@pytest.mark.parametrize("shell", ("legacy", "modern"))
@pytest.mark.parametrize("kind", ("land", "space"))
def test_game_choices_controls_current_target_and_saved_bytes(
    make_window: Callable[[], MainWindow], environment_map: tuple[MapDocument, bytes], app: QApplication,
    nature_game: GameData, shell: str, kind: str,
) -> None:
    window: MainWindow = make_window()
    document, raw = environment_map
    if kind == "space":
        header: Any = kernel.import_kernel_module("ted_format").parse(raw)
        header.find_all((("c", 0), ("m", 1)))[0].payload = struct.pack("<I", 2)
        document.path.write_bytes(header.to_bytes(use_cache=False))
        document = MapDocument(document.path)
    window.show_document(document)
    controls: NatureControls = open_nature(window, app, shell)
    before: bytes = document.preview_bytes
    catalog: dict[tuple[str, str], tuple[str, ...]] = load_environment_choices(nature_game)
    assert catalog["space", "env.skydome_primary"] == ("SPACE_STARS",)
    window._task_finished(("environment_choices", window._game_generation), catalog)
    app.processEvents()
    assert document.preview_bytes == before and document.history.labels == ()
    controls.current.setCurrentIndex(1)
    app.processEvents()
    expected: bytes = document.preview_bytes
    choices: tuple[tuple[str, str, int], ...] = (
        ("env.skydome_primary", "LAND_DAY" if kind == "land" else "SPACE_STARS", 0x19),
        ("env.skydome_secondary", "LAND_CLOUD" if kind == "land" else "SPACE_NEBULA", 0x1A),
    )
    if kind == "land":
        choices += (("env.weather_scenario", "ASH_RANDOM", 0x29),)
    for name, selected, mini_id in choices:
        combo: QComboBox = controls.choices[name]
        assert combo.findData("UNLISTED") == -1 and combo.findData("NOT_A_SKY") == -1
        assert combo.findData("FIXTURE") >= 0
        index: int = combo.findData(selected)
        assert index > 0
        combo.setCurrentIndex(index)
        combo.activated.emit(index)
        app.processEvents()
        assert fields.read_value(document, name, {"env": 1}) == selected
        assert fields.read_value(document, name, {"env": 0}) == "FIXTURE"
        expected = replace_minis(expected, 1, {mini_id: selected.encode("ascii") + b"\0"})
    assert_saved(document, expected)
    # A late completion from a prior installation cannot repopulate its choices.
    window._task_finished(("environment_choices", window._game_generation - 1), {})
    assert window.controllers.environment.resource_choices("env.skydome_primary")
    window.controllers.environment.set_resource_choices({})
    app.processEvents()
    assert controls.choices["env.skydome_primary"].findData(choices[0][1]) >= 0
    assert controls.choices["env.skydome_primary"].findData("UNLISTED") == -1
    # Empty choices still admit a typed mod name when it is absent from the loaded catalog.
    primary: QComboBox = controls.choices["env.skydome_primary"]
    primary.setCurrentIndex(0)
    primary.activated.emit(0)
    app.processEvents()
    assert fields.read_value(document, "env.skydome_primary", {"env": 1}) is None
    primary.lineEdit().setFocus()
    QTest.keyClicks(primary.lineEdit(), "CUSTOM_SKY")
    QTest.keyClick(primary.lineEdit(), Qt.Key.Key_Return)
    app.processEvents()
    assert fields.read_value(document, "env.skydome_primary", {"env": 1}) == "CUSTOM_SKY"
    assert_saved(document, replace_minis(expected, 1, {0x19: b"CUSTOM_SKY\0"}))


def test_environment_catalog_respects_mod_overrides(nature_game: GameData, tmp_path: Path) -> None:
    mod: Path = tmp_path / "mod"
    xml: Path = mod / "Data" / "XML"
    xml.mkdir(parents=True)
    (xml / "Skies.xml").write_text('<Types><LandPrimarySkydome Name="mod_sky"/></Types>', encoding="ascii")
    (xml / "WeatherScenarios.xml").write_text(
        '<WeatherScenarios><Weather_Scenario Name="mod_rain"/></WeatherScenarios>', encoding="ascii")
    choices: dict[tuple[str, str], tuple[str, ...]] = load_environment_choices(GameData(nature_game.root, mods=[mod]))
    assert choices["land", "env.skydome_primary"] == ("MOD_SKY",)
    assert choices["land", "env.weather_scenario"] == ("MOD_RAIN",)
    assert choices["space", "env.skydome_primary"] == ("LAND_DAY",)


def test_install_delivery_schedules_catalog_worker_and_reload_clears_choices(
    make_window: Callable[[], MainWindow], environment_map: tuple[MapDocument, bytes], app: QApplication,
    nature_game: GameData, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window: MainWindow = make_window()
    window.show_document(environment_map[0])
    controls: NatureControls = open_nature(window, app, "legacy")
    jobs: dict[str, tuple[tuple[object, ...], Callable[[], object]]] = {}

    def queue_task(key: tuple[object, ...], operation: Callable[[], object]) -> None:
        jobs[key[0]] = key, operation

    monkeypatch.setattr(window, "_start_task", queue_task)
    window._task_finished(("names", window._game_generation), (nature_game, {}))
    key, operation = jobs["environment_choices"]
    with ThreadPoolExecutor(max_workers=1) as worker:
        choices: object = worker.submit(operation).result()
    window._task_finished(key, choices)
    app.processEvents()
    assert controls.choices["env.skydome_primary"].findData("LAND_DAY") > 0
    window.set_game_folder(None)
    app.processEvents()
    assert controls.choices["env.skydome_primary"].findData("LAND_DAY") == -1
    assert not window.controllers.environment.resource_choices("env.skydome_primary")
