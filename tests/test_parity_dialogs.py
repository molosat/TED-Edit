"""Phase 5 M3 verification criteria: Map Properties (J1), Compute Terrain Shadows (J7) and
Remove All Teams closed as N/A with its K3 test (J8); Decisions 9 and 10."""

import os
from collections.abc import Callable

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QWidget

from tededit import brushes, kernel
from tededit.brushes import Brush
from tededit.controllers import Controllers
from tededit.controllers.base import Prompts
from tededit.document import MapDocument
from tededit.session import Session
from tededit.ui.main_window import MainWindow
from tededit.ui.settings_dock import EnvironmentEditor
from editing_helpers import app, fake_3d, fake_provider, make_window, make_map, object_map, settings_map  # noqa: F401
from test_map_transform import canvas_map  # noqa: F401
from test_ui_interface_switch import switch
from test_viewport_objects import rig, mode, move  # noqa: F401


def make_hub(doc):
    hub = Controllers(Session(), prompts=Prompts())
    hub.session.set_document("map", doc)
    return hub


def statuses(controller):
    entries = []
    controller.status.connect(lambda level, text: entries.append((level, text)))
    return entries


def test_ctrl_m_shows_map_settings_in_both_shells(
        make_window: Callable[[], MainWindow], app: QApplication) -> None:
    window = make_window()
    window.show_document(object_map())
    registry = window.controllers.registry
    _, command = registry.command("map.properties")
    assert command.shortcut == ("Ctrl+M",) and command.legacy_alias == "Map Properties"
    assert window.command_actions["map.properties"].shortcut().toString() == "Ctrl+M"
    dock = window.settings_dock
    dock.hide()
    assert registry.run("map.properties")
    app.processEvents()
    assert dock.isVisible() and dock.tabs.tabText(dock.tabs.currentIndex()) == "Map"
    assert switch(window, app, "modern") == (True, "")
    assert registry.run("map.properties")
    app.processEvents()
    assert window.controllers.tool() == "Environment"
    panel = window.shell.right_panel
    assert panel.controller_id == "environment" and panel.tabs.currentWidget() is panel.details
    editor: EnvironmentEditor = panel.controls["environment.fields"]
    assert editor.isVisibleTo(panel) and editor.tabs is None
    map_group: QWidget = editor.groups["Map"]
    assert not map_group.visibleRegion().isEmpty()


def test_map_properties_refuses_inverted_bounds(settings_map):
    doc, _raw = settings_map
    hub = make_hub(doc)
    env = hub.environment
    notices = statuses(env)
    before = (doc.preview_bytes, doc.history.labels, doc.dirty)
    assert env.get("fields").get("map.playable_min").value[:2] == (20.0, 20.0)
    assert env.get("fields").get("map.playable_max").value[:2] == (760.0, 560.0)
    assert not env.commit_field("map.playable_max", None, (10.0, 560.0, 0.0))     # x below min.x
    assert notices[-1][0] == "notice" and "Playable bounds would be inverted" in notices[-1][1]
    assert not env.commit_field("map.playable_min", None, (20.0, 600.0, 0.0))     # y above max.y
    assert "Playable bounds would be inverted" in notices[-1][1]
    assert (doc.preview_bytes, doc.history.labels, doc.dirty) == before
    # Equal corners stay allowed, and z is free.
    assert env.commit_field("map.playable_max", None, (20.0, 20.0, 5.0))
    assert env.commit_field("map.playable_min", None, (-1.0, -2.0, 0.0))
    assert doc.history.labels[-1] == "Set map.playable_min" and doc.dirty


def test_compute_shadows_is_one_undoable_entry_and_the_next_save_bakes(make_map, tmp_path):
    doc, raw = make_map(5, 5, lighting=True)
    hub = make_hub(doc)
    registry, session = hub.registry, hub.session_controller
    _, command = registry.command("map.compute_shadows")
    assert command.shortcut == ("Ctrl+E",) and command.legacy_alias == "Compute Terrain Shadows"
    brushes.raise_height(doc, Brush(radius=35, strength=25), (40, 40))
    assert doc.lighting_stale and not session.get("recompute_lighting")
    stale_light, labels = doc.light.copy(), doc.history.labels
    # The reference is TED-Edit's own save-time recompute of the same edit.
    reference = MapDocument(doc.path)
    brushes.raise_height(reference, Brush(radius=35, strength=25), (40, 40))
    assert reference.save(tmp_path / "reference.ted", recompute_lighting=True).lighting_recomputed
    expected = kernel.load_map(tmp_path / "reference.ted").light
    assert not np.array_equal(expected, stale_light)
    seen = statuses(session)
    assert registry.run("map.compute_shadows")
    assert doc.history.labels == labels + ("Compute Terrain Shadows",) and doc.dirty
    assert not doc.lighting_stale and session.get("recompute_lighting")
    np.testing.assert_array_equal(doc.light, expected)
    assert seen[-1] == ("info", "Lighting recomputed; it is written at the next save")
    assert doc.path.read_bytes() == raw                       # nothing is written now
    assert doc.undo()
    np.testing.assert_array_equal(doc.light, stale_light)
    assert doc.lighting_stale and doc.history.labels == labels
    assert doc.redo() and not doc.lighting_stale
    np.testing.assert_array_equal(doc.light, expected)
    result = doc.save(recompute_lighting=session.get("recompute_lighting"))
    assert result.lighting_recomputed and not doc.lighting_stale
    assert doc.path.read_bytes() == (tmp_path / "reference.ted").read_bytes()
    # Space maps have no lighting to compute.
    space = make_hub(object_map(kind="space"))
    state = space.registry.state("map.compute_shadows")
    assert not state.enabled and state.reason == "Space maps have no editable terrain or lighting"


def categorised(window, monkeypatch):
    """A provider whose categories differ by type, on a Legacy window."""
    provider = fake_provider(window.document)
    monkeypatch.setattr(provider, "category", lambda choice: "Props" if choice.name == "PROP_A" else "Buildings")
    window.template_provider = provider
    window.controllers.objects.provider = provider
    window.set_type_names(provider.names)
    return provider


def test_objects_dock_category_column_filter_and_centre(make_window, app, monkeypatch):
    """G20 in Legacy: a Category column, a filter over categories and a
    double-click that centres the camera; hidden objects stay put (K20)."""
    window = make_window()
    window.show_document(object_map())
    categorised(window, monkeypatch)
    dock = window.objects_dock
    table = dock.table
    headers = [table.horizontalHeaderItem(i).text() for i in range(table.columnCount())]
    assert headers == ["objectid", "Type", "x", "y", "z", "team", "Category", "Layer"]
    column = headers.index("Category")
    rows = {table.item(row, 0).data(Qt.UserRole): row for row in range(table.rowCount())}
    assert table.item(rows[11], column).text() == "Props" and table.item(rows[14], column).text() == "Buildings"
    dock.filter.setText("build")
    assert table.isRowHidden(rows[11]) and not table.isRowHidden(rows[14])
    dock.filter.setText("prop_a")
    assert not table.isRowHidden(rows[11]) and table.isRowHidden(rows[14])
    dock.filter.setText("")
    centres = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(window.controllers.camera, "centre_on", lambda x, y: centres.append((x, y)))
        table.doubleClicked.emit(table.model().index(rows[14], 1))
        assert centres == [window.document.object(14).position[:2]]
        assert window.session.selection == (14,)
        window.controllers.view.set("faction_filter", frozenset({0}))     # owner 1 (even ids) is hidden
        table.doubleClicked.emit(table.model().index(rows[14], 1))
        assert centres == [window.document.object(14).position[:2]]       # no second centring
        assert window.session.selection != (14,)
        table.doubleClicked.emit(table.model().index(rows[13], 1))
        assert centres[-1] == window.document.object(13).position[:2]
    # The real path moves the camera target on an unfiltered map.
    window.controllers.view.set("faction_filter", frozenset())
    table.doubleClicked.emit(table.model().index(rows[14], 1))
    assert window.controllers.camera.current().target[:2] == pytest.approx(window.document.object(14).position[:2])


def test_modern_outliner_already_has_g20(make_window, app, monkeypatch):
    """Modern's Outliner delivered the category tree and centring in Phase 4
    (test_ui_right_tabs.py::test_outliner_groups_and_select); its double-click
    is the same camera path."""
    from test_ui_right_tabs import test_outliner_groups_and_select  # noqa: F401  (the cited test exists)
    window = make_window()
    window.show_document(object_map())
    categorised(window, monkeypatch)
    assert switch(window, app, "modern") == (True, "")
    panel = window.shell.right_panel
    panel.tabs.setCurrentWidget(panel.outliner)
    tab = panel.outliner
    item = tab.rows[14]
    assert item.parent().text().startswith("PROP_B") and item.parent().parent().text().startswith("Buildings")
    centres = []
    monkeypatch.setattr(window.controllers.camera, "centre_on", lambda x, y: centres.append((x, y)))
    tab.tree.doubleClicked.emit(tab.proxy.mapFromSource(item.index()))
    assert centres == [window.document.object(14).position[:2]]


def test_save_never_removes_teams(canvas_map):
    """K3: Save removes nothing and keeps the selection; there is no team command (Decision 10)."""
    doc, raw = canvas_map()
    hub = make_hub(doc)
    fmt = kernel.import_kernel_module("ted_format")

    def team_bytes(data):
        spans = [node.src_span for node in fmt.parse(data).find_all((("c", 2),))]
        assert spans
        return tuple(data[span.offset:span.offset + span.length] for span in spans)

    teams = team_bytes(raw)
    hub.objects.select([11, 12])
    assert tuple(hub.session.selection) == (11, 12)
    assert doc.move_object(11, 170., 160.)
    assert doc.save().written
    assert team_bytes(doc.path.read_bytes()) == teams
    assert tuple(hub.session.selection) == (11, 12)
    assert not any("team" in command_id for command_id, _ in hub.registry.commands())


def test_eyedropper_cursor_is_drawn(rig):
    """A14 artwork: the Eyedropper mode cursor is painted in code (a 16 x 16
    pixmap), not a stock shape; over empty ground the same pixmap carries a
    slash instead of Qt's ForbiddenCursor."""
    from PySide6.QtGui import QCursor
    from tededit.ui.viewport_input import eyedropper_cursor
    doc, hub, surface, router = rig
    r = rig
    mode(r, "Eyedropper"); move(r, 20, 20, buttons=Qt.NoButton)
    empty = surface.cursor
    assert isinstance(empty, QCursor) and empty.shape() == Qt.CursorShape.BitmapCursor
    assert empty.pixmap().size().toTuple() == (16, 16) and empty is eyedropper_cursor(empty=True)
    surface.hit = 14; move(r, 20, 20, buttons=Qt.NoButton)
    over = surface.cursor
    assert over is eyedropper_cursor(empty=False) and over.pixmap().size().toTuple() == (16, 16)
    assert over.pixmap().toImage() != empty.pixmap().toImage()        # the slash
    assert over.pixmap().toImage().pixelColor(14, 1).alpha() == empty.pixmap().toImage().pixelColor(14, 1).alpha()
    mode(r, "Select"); surface.hit = None; move(r, 20, 20, buttons=Qt.NoButton)
    assert surface.cursor == Qt.ArrowCursor


def test_cut_roll_key_shows_warning(make_window, app):
    """K36 / O11: a Roll key whose transition is Cut is read by the engine as
    radians; the dock says so in its notice row and on that key's transition."""
    from tededit.cinematic import CinematicDocument, codec
    from tededit.ui.cinematics import CUT_ROLL_WARNING
    window = make_window()
    window.show_document(object_map())
    dock = window.cinematics_dock
    dock.new_cinematic()
    k = codec()
    dock.set_document(CinematicDocument(k.new_tec(
        roll=[k.ScalarKey(value=0., transition=2), k.ScalarKey(frame=100, value=90., transition=1)])))
    dock.tracks.setCurrentIndex(dock.tracks.findData(3))
    app.processEvents()
    assert dock.slot_id == 3 and dock.table.rowCount() == 2
    column = dock.columns.index(("transition", None))
    assert dock.warning.text() == CUT_ROLL_WARNING and "radians" in CUT_ROLL_WARNING
    assert dock.table.cellWidget(0, column).toolTip() == CUT_ROLL_WARNING
    assert dock.table.cellWidget(1, column).toolTip() != CUT_ROLL_WARNING
    dock.table.cellWidget(0, column).setCurrentIndex(1)                # Linear
    app.processEvents()
    assert dock.document.key(3, 0).transition == 1
    assert dock.warning.text() == "" and dock.table.cellWidget(0, column).toolTip() != CUT_ROLL_WARNING
    dock.tracks.setCurrentIndex(dock.tracks.findData(0))
    app.processEvents()
    assert dock.warning.text() == ""
    dock.set_document(None)
