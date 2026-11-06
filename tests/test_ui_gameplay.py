"""The Gameplay panel in both shells (Phase 7 W6, verification criteria)."""
import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QByteArray, Qt

from tededit import gameplay
from tededit.ui.gameplay_panel import GameplayDock, GameplayPanel
from editing_helpers import app, fake_3d, make_window  # noqa: F401
from gameplay_helpers import catalogue, gameplay_map, record
from test_ui_interface_switch import switch

OBJECTS = (
    lambda: record(1, "Team_00_Base_Position_Marker", (100, 100, 0), owner=0),
    lambda: record(2, "Team_01_Base_Position_Marker", (500, 500, 0), owner=1),
    lambda: record(3, "Team_01_Spawn_Point_Marker", (520, 500, 0), owner=1),
    lambda: record(4, "Skirmish_Build_Pad", (300, 300, 0), owner=2, pad=True),
    lambda: record(5, "Garrison_Bunker_Capturable", (320, 300, 0), owner=1),
    lambda: record(6, "Prop_Rock", (200, 200, 0)),
)


@pytest.fixture(params=["legacy", "modern"])
def shell(request):
    return request.param


def open_gameplay(window, app, document, shell):
    window.show_document(document)
    window.template_provider.xml = catalogue()
    window._refresh_templates()
    app.processEvents()
    if shell == "modern":
        assert switch(window, app, "modern")[0]
    return show_panel(window, app)


def show_panel(window, app):
    if window.shell.name == "modern":
        panel = window.shell.right_panel
        panel.tabs.setCurrentWidget(panel.gameplay)
        app.processEvents()
        return panel.gameplay
    window.gameplay_dock.show()
    app.processEvents()
    return window.gameplay_dock.panel


@pytest.fixture
def gameplay_window(make_window, app, shell):
    window = make_window()
    document = gameplay_map([make() for make in OBJECTS], num_players=2)
    return window, open_gameplay(window, app, document, shell)


def groups(panel):
    model = panel.model
    out = {}
    for row in range(model.rowCount()):
        group = model.item(row, 0)
        out[group.text()] = [tuple(group.child(r, c).text() for c in range(5)) for r in range(group.rowCount())]
    return out


def test_panel_lists_rows_by_player_with_counts(gameplay_window):
    window, panel = gameplay_window
    assert isinstance(panel, GameplayPanel) and panel.isVisible()
    shown = groups(panel)
    assert list(shown) == ["Team 00 (1)", "Team 01 (2)", "Owner 1 (Empire) (1)", "Owner 2 (Neutral) (1)"]
    assert shown["Team 01 (2)"] == [("Start", "TEAM_01_BASE_POSITION_MARKER", "2", "1 (Empire)", "500, 500"),
                                    ("Team family", "TEAM_01_SPAWN_POINT_MARKER", "3", "1 (Empire)", "520, 500")]
    assert shown["Owner 2 (Neutral) (1)"][0][:3] == ("Build pad", "SKIRMISH_BUILD_PAD", "4")
    assert shown["Owner 1 (Empire) (1)"][0][0] == "Capture point"
    header = panel.header.text()
    assert "Players (num_players): 2" in header and "consecutive Team base markers: 2" in header
    # Only the G1 owner warnings (the base markers and Team_01's spawn marker are faction-owned).
    assert panel.warnings.count() == 3 and panel.warnings_label.text() == "Warnings (3)"
    codes = [panel.warnings.item(i).data(Qt.UserRole + 1) for i in range(panel.warnings.count())]
    assert sorted(codes) == ["team-owner", "team-owner", "team-spawn-owner"]
    assert any("no starting units" in t and t.endswith(f"[{gameplay.OWNER_SPLIT}]") for t in panel.warning_texts())
    assert window.gameplay_dock is None if window.shell.name == "modern" else isinstance(window.gameplay_dock.ensure_built(),
                                                                                          GameplayDock)


def row_index(panel, objectid):
    model = panel.model
    item = model.items[objectid]
    return panel.tree.model().indexFromItem(item)


def test_double_click_centres_and_selects(gameplay_window, app):
    window, panel = gameplay_window
    index = row_index(panel, 4)
    panel.tree.doubleClicked.emit(index.siblingAtColumn(2))
    app.processEvents()
    assert window.controllers.objects.selected_ids() == (4,)
    assert window.controllers.camera.current().target[:2] == pytest.approx((300, 300))
    if window.shell.name == "legacy":
        centre = window.view.mapToScene(window.view.viewport().rect().center())
        assert (centre.x(), -centre.y()) == pytest.approx((15, 15), abs=0.6)


def test_warnings_shown_with_confidence(make_window, app, shell):
    window = make_window()
    document = gameplay_map([
        record(1, "Team_00_Base_Position_Marker", (100, 100, 0)),
        record(2, "Team_02_Base_Position_Marker", (300, 300, 0)),
        record(3, "Skirmish_Build_Pad", (5, 300, 0), owner=7, pad=True),
    ], num_players=3)
    panel = open_gameplay(window, app, document, shell)
    texts = panel.warning_texts()
    assert any("Team_01 has none" in t and t.endswith("[OBSERVED]") for t in texts)
    assert any("num_players is 3" in t and "lists it as (3)" in t and t.endswith("[OBSERVED (E3)]") for t in texts)
    assert any("owned past" in t for t in texts) and any("outside the playable bounds" in t for t in texts)
    item = next(panel.warnings.item(i) for i in range(panel.warnings.count())
                if panel.warnings.item(i).data(Qt.UserRole + 1) == "start-gap")
    panel.warnings.itemDoubleClicked.emit(item)
    assert window.controllers.objects.selected_ids() == (2,)
    assert window.controllers.camera.current().target[:2] == pytest.approx((300, 300))


def test_updates_incrementally_on_objects_changed(gameplay_window, app):
    window, panel = gameplay_window
    model = panel.model
    rebuilds, reads = model.rebuilds, window.controllers.gameplay.report_reads
    doc = window.document
    doc.move_objects({4: (340., 300.)})
    app.processEvents()
    assert model.rebuilds == rebuilds and model.row_updates == 2       # one row out, one in
    assert groups(panel)["Owner 2 (Neutral) (1)"][0][4] == "340, 300"
    doc.delete_objects([3])
    app.processEvents()
    assert "Team 01 (1)" in groups(panel) and model.rebuilds == rebuilds
    doc.undo()
    app.processEvents()
    assert "Team 01 (2)" in groups(panel) and model.rebuilds == rebuilds
    # A prop moved: no gameplay row changes, nothing touched.
    updates = model.row_updates
    doc.move_objects({6: (210., 200.)})
    app.processEvents()
    assert model.row_updates == updates and model.rebuilds == rebuilds
    assert window.controllers.gameplay.report_reads == reads + 4     # one read per edit, at idle


def test_hidden_panel_does_no_work_and_catches_up(gameplay_window, app):
    window, panel = gameplay_window
    controller = window.controllers.gameplay
    if window.shell.name == "modern":
        window.shell.right_panel.tabs.setCurrentWidget(window.shell.right_panel.history)
    else:
        window.gameplay_dock.hide()
    app.processEvents()
    reads = controller.report_reads
    for x in range(5):
        window.document.move_objects({4: (300. + x, 300.)})
    app.processEvents()
    assert controller.report_reads == reads
    show_panel(window, app)
    assert controller.report_reads == reads + 1
    assert groups(panel)["Owner 2 (Neutral) (1)"][0][4] == "304, 300"


def test_follows_map_switch_and_catalogue(gameplay_window, app):
    window, panel = gameplay_window
    other = gameplay_map([record(9, "Team_00_Base_Position_Marker", (40, 40, 0))], num_players=1, path="other.ted")
    window.show_document(other)
    app.processEvents()
    panel = show_panel(window, app)
    assert list(groups(panel)) == ["Team 00 (1)"]
    assert "Players (num_players): 1" in panel.header.text()
    # The catalogue going away: only the name and pad rules remain, and the notes say so.
    window.template_provider.xml = None
    window._refresh_templates()
    app.processEvents()
    assert "No game XML" in panel.notes.text()


def test_layout_restores_by_object_name(make_window, app, shell):
    window = make_window()
    panel = open_gameplay(window, app, gameplay_map([make() for make in OBJECTS]), shell)
    assert panel.objectName() == "gameplayPanel"
    if shell == "legacy":
        assert window.gameplay_dock.objectName() == "gameplayDock"
        saved = window.shell.save_layout()
        window.gameplay_dock.hide()
        assert window.shell.restore_layout(QByteArray(saved))
        assert window.gameplay_dock.isVisible()
    else:
        tabs = window.shell.right_panel.tabs
        gameplay_panel = window.shell.right_panel.gameplay
        saved = window.shell.save_layout()
        index = tabs.currentIndex()
        # Review fix (M5): a tab inserted before it moves its index; the
        # name still finds it, where the index alone would pick its neighbour.
        from PySide6.QtWidgets import QWidget
        extra = QWidget(tabs)
        extra.setObjectName("insertedTab")
        tabs.insertTab(0, extra, "Inserted")
        tabs.setCurrentIndex(0)
        assert tabs.widget(index) is not gameplay_panel
        assert window.shell.restore_layout(saved)
        assert tabs.currentWidget() is gameplay_panel and tabs.currentIndex() == index + 1
        tabs.removeTab(0)
        extra.deleteLater()


def test_modern_restores_an_index_only_layout(make_window, app):
    """A layout saved before tab names (index only) still restores its index."""
    import json
    window = make_window()
    open_gameplay(window, app, gameplay_map([make() for make in OBJECTS]), "modern")
    tabs = window.shell.right_panel.tabs
    tabs.setCurrentWidget(window.shell.right_panel.history)
    app.processEvents()
    layout = json.loads(bytes(window.shell.save_layout()).decode("utf-8"))
    layout.pop("tab_name")
    index = layout["tab"]
    tabs.setCurrentIndex(0)
    assert window.shell.restore_layout(QByteArray(json.dumps(layout).encode("utf-8")))
    assert tabs.currentIndex() == index and tabs.currentWidget() is window.shell.right_panel.history
    # An index past the tabs is refused as before.
    layout["tab"] = tabs.count()
    assert not window.shell.restore_layout(QByteArray(json.dumps(layout).encode("utf-8")))


def test_legacy_dock_hidden_by_default(make_window, app):
    window = make_window()
    assert window.gameplay_dock is not None and not window.gameplay_dock.isVisible()
    assert window.gameplay_dock.toggleViewAction() in window.shell.classic_menus.panels_menu.actions()   # View > Panels
