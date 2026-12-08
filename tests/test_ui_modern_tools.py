"""Decals, Tracks and AI Zones in the Modern shell (Phase 4 verification criteria, H1, H10, H13, H18-H20)."""
import pytest
from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QApplication, QGroupBox, QLineEdit, QPushButton, QScrollArea, QWidget

from editing_helpers import app, fake_3d, make_window  # noqa: F401
from test_features import feature_map, fx, settings_map  # noqa: F401
from test_ui_interface_switch import switch
from tededit.controllers.features import LAND_ONLY
from tededit.document import MapDocument
from tededit.ui.main_window import MainWindow
from tededit.ui.shells.modern import ENTRY_CONTROLLERS
from tededit.ui.shells.right_panel import SETTING_COMMANDS

ENTRIES = {"Decals": "decals", "Tracks": "tracks", "AI Zones": "zones"}


@pytest.mark.parametrize("entry, family, operation, active", [
    ("Height", "height", "operation", "radius"),
    ("Texture", "texture", "mode", "slot"),
    ("Passability", "passability", "mode", "code"),
])
def test_common_brush_and_mask_summary(
    modern_features: MainWindow, app: QApplication, entry: str, family: str, operation: str, active: str,
) -> None:
    shell = modern_features.shell
    assert shell.activate_entry(entry)
    panel = shell.right_panel
    panel.focus_details(family)
    page, controls = panel.pages[family]
    summary = page.findChild(QPushButton, "maskDisclosure")
    assert summary is not None and "No restrictions" in summary.text()
    assert not controls[f"{family}.mask_height_min"].isVisible()
    app.processEvents()
    operation_y_px: int = controls[f"{family}.{operation}"].mapTo(page, QPoint()).y()
    active_y_px: int = controls[f"{family}.{active}"].mapTo(page, QPoint()).y()
    if family == "height":
        assert active_y_px < operation_y_px
    else:
        assert operation_y_px <= active_y_px
    controller = modern_features.controllers.registry.controller(family)
    controller.set("mask_invert", True)
    assert "No restrictions" in summary.text()
    controller.set("mask_height_min", 0.0)
    assert "1 active filter" in summary.text()
    panel.focus_details(family, f"{family}.mask_height_min")
    assert summary.isChecked() and controls[f"{family}.mask_height_min"].isVisible()
    controller.set("mask_invert", False)
    assert "1 active filter" in summary.text()
    controller.set("mask_height_min", None)
    assert "No restrictions" in summary.text()


def test_specialist_rows_follow_record(modern_features: MainWindow, app: QApplication) -> None:
    shell = modern_features.shell
    panel = shell.right_panel
    assert shell.activate_entry("Water")
    water = modern_features.controllers.water
    assert water.set("render_mode", "Lava")
    assert panel.labels["water"]["water.bump_high"].text() == "Lava Texture"
    assert not panel.controls["water.color_2"].isVisible()
    water_page = panel.pages["water"][0]
    assert [group.title() for group in water_page.findChildren(QGroupBox)][:2] == ["Surface", "Edge effects"]
    assert shell.activate_entry("Tracks")
    track_page = panel.pages["tracks"][0]
    motion = next(group for group in track_page.findChildren(QGroupBox) if group.title() == "Texture motion")
    for channel in ("u_scroll", "v_scroll"):
        assert motion.isAncestorOf(panel.controls[f"tracks.{channel}"])
    assert shell.activate_entry("Decals")
    panel.focus_details("decals")
    app.processEvents()
    decal_page = panel.pages["decals"][0]
    assert panel.controls["decals.picker"].mapTo(decal_page, QPoint()).y() < panel.controls["decals.angle"].mapTo(decal_page, QPoint()).y()
    assert shell.activate_entry("AI Zones")
    modern_features.controllers.zones.select_record(0)
    assert panel.labels["zones"]["zones.name"].text() == "Name"
    for key in ("identity", "counts", "connections"):
        readout = panel.controls[f"zones.{key}"]
        assert isinstance(readout, QLineEdit) and readout.isReadOnly() and readout.isEnabled()
        assert readout.text()
        readout.selectAll()
        assert readout.selectedText() == readout.text()


@pytest.fixture
def modern_features(make_window, app, feature_map):
    window = make_window()
    document, _ = feature_map
    window.show_document(document)
    assert switch(window, app, "modern")[0]
    app.processEvents()
    return window


def test_feature_rail_entries_live(modern_features, app):
    window = modern_features
    shell = window.shell
    assert ENTRY_CONTROLLERS["AI Zones"] == "zones"
    for entry, controller_id in ENTRIES.items():
        assert not shell.rail_buttons[entry].deferred
        assert shell.activate_entry(entry)
        app.processEvents()
        assert window.controllers.tool() == entry and shell.entry == entry
        assert not shell.context_message.isVisibleTo(shell.context_bar)
        assert shell.interface_toggle.isVisibleTo(shell.context_bar)      # one click to Legacy on every page
        bar, panel = shell.context_bar, shell.right_panel
        assert bar.controller_id == controller_id and bar.pages[controller_id][0].isVisibleTo(bar)
        assert panel.controller_id == controller_id
        assert f"{controller_id}.record" in panel.controls          # the record list heads Tool Details
    # Selecting from the Tool Details record list selects the zone everywhere.
    shell.activate_entry("AI Zones")
    window.controllers.zones.select_record(-1)
    record = shell.right_panel.controls["zones.record"]
    assert record.combo.currentIndex() == -1
    record.combo.activated.emit(0)
    assert window.controllers.zones.record == 0 and record.combo.currentIndex() == 0


def test_feature_bars_fit_at_1024(modern_features, app):
    window = modern_features
    window.resize(1024, 768)
    for entry, controller_id in ENTRIES.items():
        assert window.shell.activate_entry(entry)
        if controller_id == "tracks":     # Finish and Cancel show while a track is pending
            assert window.controllers.tracks.start_at(10., 10.)
        app.processEvents()
        bar = window.shell.context_bar
        bar._fit_to_width()
        assert not bar.findChildren(QScrollArea)
        page = bar.pages[controller_id][0]
        assert all(bar.rect().contains(holder.geometry().translated(page.pos()))
                   for _, holder in bar.pages[controller_id][2] if holder.isVisible())
        if controller_id == "tracks":
            commands = bar.command_rows["tracks"][0]
            assert commands.isVisible() and bar.rect().contains(commands.geometry().translated(page.pos()))
    window.controllers.tracks.execute("cancel_track")
    app.processEvents()
    assert not window.shell.context_bar.command_rows["tracks"][0].isVisible()


def test_zone_mode_segment_matches_legacy_toggles(modern_features, app):
    window = modern_features
    zones = window.controllers.zones
    assert window.shell.activate_entry("AI Zones")
    zones.select_record(0)
    app.processEvents()
    segments = window.shell.context_bar.controls["zones.zone_mode"]
    labels = [button.text() for button in segments.buttons]
    assert labels == ["None", "Paint", "Erase", "Connect", "Set centre"]
    segments.buttons[labels.index("Paint")].click()
    assert zones.get("zone_mode") == "paint_cells"
    assert switch(window, app, "legacy")[0]
    commands = window.features_dock.commands["zones"]
    assert commands["Paint cells"].isChecked() and not commands["Erase cells"].isChecked()
    commands["Erase cells"].click()
    assert zones.get("zone_mode") == "erase_cells"
    assert switch(window, app, "modern")[0]
    segments = window.shell.context_bar.controls["zones.zone_mode"]
    assert [button.isChecked() for button in segments.buttons] == [False, False, True, False, False]
    segments.buttons[0].click()
    assert zones.get("zone_mode") == ""


def test_feature_commands_reachable(modern_features, app, monkeypatch):
    window = modern_features
    shell = window.shell
    registry = window.controllers.registry
    calls = []
    monkeypatch.setattr(window.command_dispatcher, "dispatch", lambda cid, **kw: calls.append(cid))
    for entry, controller_id in ENTRIES.items():
        assert shell.activate_entry(entry)
        app.processEvents()
        panel = shell.right_panel
        by_setting = {cid for key in shell.context_bar.controls for cid in SETTING_COMMANDS.get(key, ())}
        bar_buttons = {button.objectName() for button in shell.context_bar.findChildren(QPushButton)}
        for cid, (controller, _command) in registry.commands():
            if controller.id != controller_id:
                continue
            button = panel.pages[controller_id][0].findChild(QWidget, cid)
            if button is None:
                assert cid in by_setting or cid in bar_buttons, cid
                continue
            assert button in shell.binder.triggers[cid]
            button.clicked.emit()
            assert calls[-1] == cid
    assert {"tracks.finish_track", "tracks.cancel_track"} <= {     # the Tracks page, parked while another is shown
        b.objectName() for page, *_ in shell.context_bar.pages.values() for b in page.findChildren(QPushButton)}
    assert by_setting >= {"zones.paint_cells", "zones.erase_cells", "zones.connect", "zones.set_centre"}


def test_space_map_feature_entries_show_reason(make_window, app):
    window = make_window()
    window.show_document(MapDocument.from_bytes(fx.space_map(), "space.ted"))
    assert switch(window, app, "modern")[0]
    shell = window.shell
    before = window.controllers.tool()
    for entry in ENTRIES:
        assert not shell.activate_entry(entry)
        assert shell.context_message.text() == LAND_ONLY
        assert shell.context_message.isVisibleTo(shell.context_bar)
        assert shell.interface_toggle.isVisibleTo(shell.context_bar)
        assert shell.rail_buttons[entry].isChecked() and window.controllers.tool() == before
    assert shell.activate_entry("Objects")
    assert not shell.context_message.isVisibleTo(shell.context_bar)


def test_decal_cell_opens_picker_and_names_missing_atlas(modern_features, app):
    from tededit.controllers.features import ATLAS_MISSING
    window = modern_features
    shell = window.shell
    assert shell.activate_entry("Decals")
    decals = window.controllers.decals
    cell = shell.context_bar.controls["decals.picker"]
    assert decals.atlas() is None and cell.toolTip() == ATLAS_MISSING   # the fixture install has no atlas
    decals.set("column", 2)
    decals.set("row", 1)
    assert cell.text() == "Decal 2,1"
    cell.click()
    app.processEvents()
    panel = shell.right_panel
    picker = panel.controls["decals.picker"]
    assert panel.current_tab() == "Tool Details" and picker.isVisibleTo(panel)
    picker.choose(3, 3)                                  # the picker still works without an atlas
    assert (decals.get("column"), decals.get("row")) == (3, 3) and cell.text() == "Decal 3,3"


def test_theme_leak_tools(modern_features, app):
    """Every Phase 4 bar and Tool Details page (Events included) is themed."""
    from tededit.ui.theme import unthemed_widgets
    window = modern_features
    shell = window.shell
    window.controllers.registry.run("cinematic.new")
    for entry, page in (("Decals", "decals"), ("Tracks", "tracks"), ("AI Zones", "zones"),
                        ("Cinematics", "cinematics"), ("Cinematics", "events"), ("Environment", "environment")):
        assert shell.activate_entry(entry)
        shell.right_panel.focus_details(page)
        app.processEvents()
        assert shell.right_panel.controller_id == page
    for page, _controls in shell.right_panel.pages.values():
        assert not unthemed_widgets(page), page
    leaks = [w for root in shell.theme_roots() for w in unthemed_widgets(root)]
    assert not leaks, leaks[:5]
    window.controllers.cinematics.prompts.ask = lambda *args, **kwargs: "Discard"


def test_zone_connect_ranks_connection_type_and_shows_connect_hint(
    modern_features: MainWindow, app: QApplication,
) -> None:
    window = modern_features
    shell = window.shell
    assert shell.activate_entry("AI Zones")
    zones = window.controllers.zones
    zones.select_record(0)
    assert zones.set("zone_mode", "connect")
    app.processEvents()
    bar = shell.context_bar
    assert bar._ranked_keys()[:2] == ("zones.zone_mode", "zones.connection_type")
    assert shell.hint_pill.isVisible()
    assert shell.hint_pill.text.text() == "Click another zone to toggle the selected connection type"
