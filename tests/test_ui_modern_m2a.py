"""Offscreen acceptance for Modern M2 items 14-17; uses isolated test profiles.
Document bytes and histories remain authoritative over formatted display text.
"""

from collections.abc import Callable

import pytest
from PySide6.QtCore import QLocale
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QFormLayout, QGroupBox, QLabel, QLayout, QListWidget, QScrollArea, QTableView, QTabWidget, QWidget

from editing_helpers import app, fake_3d, make_window, object_map  # noqa: F401
from test_features import feature_map, settings_map, zone_geometry_map  # noqa: F401
from test_materialsets import material_map  # noqa: F401
from test_ui_interface_switch import switch
from tededit.document import MapDocument
from tededit.controllers.terrain import WaterController
from tededit.ui.feature_editors import ZoneHints
from tededit.ui.shells.right_panel import RightPanel
from tededit.ui.shells.detail_scroll import DetailContentHeight
from tededit.ui.shells.selection_tab import SelectionTab
from tededit.ui.main_window import MainWindow
from tededit.ui.settings_dock import EnvironmentEditor, FieldEditor
from tededit.ui.controls import MaterialBundle
from tededit.ui.theme import unthemed_widgets

RAW_SHININESS = 64.2399978638
RAW_CENTRE = (2.4271240234375, 33.931663513183594, 0.0)
FIRST_OBJECT_ID = 11
LONG_TABLE_ROWS = 40
REFILL_ROW_COUNT = 3000
MAX_REFILL_SIZING_PASSES = 4


def test_empty_selection_hides_form_and_restores_it(
        make_window: Callable[[], MainWindow], app: QApplication) -> None:
    window: MainWindow = make_window()
    document: MapDocument = object_map()
    window.show_document(document)
    assert switch(window, app, "modern")[0]
    selection: SelectionTab = window.shell.right_panel.selection
    window.shell.right_panel.tabs.setCurrentWidget(selection)
    app.processEvents()
    assert not selection.scroll.isVisible()
    assert not selection.count.isVisible()
    assert selection.primary_type.text() == "Select an object to view its properties."
    window.controllers.objects.select([FIRST_OBJECT_ID])
    app.processEvents()
    assert selection.scroll.isVisible() and selection.editor.isVisible()
    assert selection.count.text() == "1 object selected"
    window.controllers.objects.select([])
    app.processEvents()
    assert not selection.scroll.isVisible()
    assert not document.dirty and not document.history.labels


def test_material_and_environment_rounding_never_commits_display_values(
        make_window: Callable[[], MainWindow], app: QApplication,
        material_map: tuple[MapDocument, bytes]) -> None:
    source: MapDocument = material_map[0]
    source.set_field("terrain.layer_shininess", {"slot": 0}, RAW_SHININESS)
    document: MapDocument = MapDocument.from_bytes(source.preview_bytes, source.path)
    raw: bytes = document.preview_bytes
    window: MainWindow = make_window()
    window.show_document(document)
    assert switch(window, app, "modern")[0]
    panel: RightPanel = window.shell.right_panel
    panel.focus_details("texture")
    bundle: MaterialBundle = panel.controls["texture.layer_material"]
    material: FieldEditor = bundle.editors["terrain.layer_shininess"]
    rounded_shininess = "64.24"
    assert material.spins[0].text() == rounded_shininess
    assert bundle.prepare_pending() == []
    material.spins[0].editingFinished.emit()
    panel.focus_details("environment")
    environment: EnvironmentEditor = panel.controls["environment.fields"]
    app.processEvents()
    assert environment.editors["terrain.layer_shininess"].spins[0].text() == rounded_shininess
    assert environment.prepare_pending() == []
    assert environment.prepare_material_pending() == []
    editor: FieldEditor
    spin: QAbstractSpinBox
    for editor in environment.editors.values():
        for spin in editor.spins:
            spin.editingFinished.emit()
    assert switch(window, app, "legacy")[0]
    assert document.preview_bytes == raw
    assert not document.dirty and not document.history.labels
    legacy: FieldEditor = window.settings_dock.editors["terrain.layer_shininess"]
    assert legacy.spins[0].text() != rounded_shininess


def test_zone_geometry_and_connections_use_display_names(
        make_window: Callable[[], MainWindow], app: QApplication,
        zone_geometry_map: tuple[MapDocument, bytes]) -> None:
    source: MapDocument = zone_geometry_map[0]
    source.set_zone_centre(0, RAW_CENTRE)
    document: MapDocument = MapDocument.from_bytes(source.preview_bytes, source.path)
    raw: bytes = document.preview_bytes
    window: MainWindow = make_window()
    window.show_document(document)
    assert switch(window, app, "modern")[0]
    window.controllers.zones.select_record(0)
    panel: RightPanel = window.shell.right_panel
    panel.focus_details("zones")
    app.processEvents()
    assert panel.controls["zones.centre"].text() == "X: 2.427, Y: 33.932, Z: 0"
    assert "1: Beta" in panel.controls["zones.connections"].text()
    assert "(5678, 32)" not in panel.controls["zones.connections"].text()
    hints: ZoneHints = panel.controls["zones.hints"]
    assert hints.itemDelegateForColumn(1).displayText(str(RAW_SHININESS), QLocale()) == "64.24"
    window.controllers.zones.select_record(1)
    app.processEvents()
    assert "0: Alpha" in panel.controls["zones.connections"].text()
    assert switch(window, app, "legacy")[0]
    assert document.preview_bytes == raw
    assert not document.dirty and not document.history.labels


@pytest.mark.parametrize("mode", ("None", "Water", "Lava", "Ice"))
def test_unused_water_rows_are_hidden_only_in_modern(
        make_window: Callable[[], MainWindow], app: QApplication,
        settings_map: tuple[MapDocument, bytes], mode: str) -> None:
    source: MapDocument = settings_map[0]
    source.set_field("terrain.water_render_mode", None, mode)
    document: MapDocument = MapDocument.from_bytes(source.preview_bytes, source.path)
    raw: bytes = document.preview_bytes
    window: MainWindow = make_window()
    window.show_document(document)
    assert switch(window, app, "modern")[0]
    panel: RightPanel = window.shell.right_panel
    panel.focus_details("water")
    water: WaterController = window.controllers.water
    app.processEvents()
    key: str
    control: QWidget
    for key, control in panel.controls.items():
        name: str = key.split(".", 1)[1]
        assert control.isVisibleTo(panel) == (not water.is_unused(name))
    panel.focus_details("environment")
    environment: EnvironmentEditor = panel.controls["environment.fields"]
    app.processEvents()
    name: str
    label: QLabel
    for name, label in environment.water_labels.items():
        assert label.isVisibleTo(environment) == (not water.is_unused(name))
    assert switch(window, app, "legacy")[0]
    for name, label in window.settings_dock.water_labels.items():
        assert not label.isHidden()
    assert document.preview_bytes == raw
    assert not document.dirty and not document.history.labels


def test_details_headings_are_single_and_environment_is_flat(
        make_window: Callable[[], MainWindow], app: QApplication,
        feature_map: tuple[MapDocument, bytes]) -> None:
    document: MapDocument = feature_map[0]
    window: MainWindow = make_window()
    window.show_document(document)
    assert switch(window, app, "modern")[0]
    panel: RightPanel = window.shell.right_panel
    controller_id: str
    group: QGroupBox
    for controller_id in ("height", "texture", "tracks", "zones", "environment"):
        panel.focus_details(controller_id)
        app.processEvents()
        page: QWidget = panel.pages[controller_id][0]
        assert not panel.target_label.isVisibleTo(panel)
        for group in page.findChildren(QGroupBox):
            form: QLayout | None = group.layout()
            if isinstance(form, QFormLayout):
                captions: list[str] = [label.text().casefold() for label in group.findChildren(QLabel)
                                        if label.parentWidget() is group]
                assert group.title().casefold() not in captions
        assert not unthemed_widgets(page)
    environment: EnvironmentEditor = panel.controls["environment.fields"]
    assert not environment.findChildren(QTabWidget)
    assert not environment.findChildren(QScrollArea)
    assert environment.show_group("Map")
    assert not environment.show_group("Nonexistent")


def test_details_long_tables_share_the_outer_vertical_scroll(
        make_window: Callable[[], MainWindow], app: QApplication,
        feature_map: tuple[MapDocument, bytes]) -> None:
    document: MapDocument = feature_map[0]
    window: MainWindow = make_window()
    window.show_document(document)
    assert switch(window, app, "modern")[0]
    panel: RightPanel = window.shell.right_panel
    controller_id: str
    for controller_id in ("texture", "zones"):
        panel.focus_details(controller_id)
        app.processEvents()
        page: QWidget = panel.pages[controller_id][0]
        assert not page.findChildren(QScrollArea)
        tables: list[QTableView] = page.findChildren(QTableView)
        assert tables
        table: QTableView = tables[0]
        table.setRowCount(LONG_TABLE_ROWS)
        app.processEvents()
        assert table.verticalScrollBar().maximum() == 0
        assert not table.verticalScrollBar().isVisible()
        assert panel.scroll.verticalScrollBar().maximum() > 0
        table.setRowCount(0)
        app.processEvents()
        assert table.verticalScrollBar().maximum() == 0


def test_details_list_height_follows_added_and_removed_rows(app: QApplication) -> None:
    page: QWidget = QWidget()
    rows: QListWidget = QListWidget(page)
    DetailContentHeight.fit_descendants(page)
    empty_height_px: int = rows.height()
    rows.addItems([f"Record {index}" for index in range(LONG_TABLE_ROWS)])
    app.processEvents()
    assert rows.height() > empty_height_px
    assert rows.verticalScrollBar().maximum() == 0
    rows.clear()
    app.processEvents()
    assert rows.height() == empty_height_px
    page.deleteLater()


def test_detail_refills_coalesce_sizing_passes(app: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from PySide6.QtGui import QStandardItem, QStandardItemModel
    from tededit.ui.path_list import PathList

    controller: SimpleNamespace = SimpleNamespace(path_texts=lambda: [str(row) for row in range(REFILL_ROW_COUNT)],
                                 selected_index=lambda: None)
    paths: PathList = PathList(controller)
    table: QTableView = QTableView()
    model: QStandardItemModel = QStandardItemModel(table)
    table.setModel(model)
    passes = 0
    row_queries = 0
    row_height_px = 0
    original_set_height: Callable[[QWidget, int], None] = QWidget.setFixedHeight
    original_row_hint: Callable[[QListWidget, int], int] = QListWidget.sizeHintForRow

    def count_height(view: QWidget, height: int) -> None:
        nonlocal passes
        passes += 1
        original_set_height(view, height)

    def count_row_hint(view: QListWidget, row: int) -> int:
        nonlocal row_queries, row_height_px
        row_queries += 1
        # All test rows have the same height; count requests without repeating
        # delegate layout in the quadratic implementation this guards against.
        if row_queries == 1:
            row_height_px = original_row_hint(view, row)
        return row_height_px

    monkeypatch.setattr(QWidget, "setFixedHeight", count_height)
    monkeypatch.setattr(QListWidget, "sizeHintForRow", count_row_hint)
    DetailContentHeight(paths.rows)
    DetailContentHeight(table)
    paths._fill()
    for row in range(REFILL_ROW_COUNT):
        model.appendRow(QStandardItem(str(row)))
    app.processEvents()
    app.processEvents()
    assert passes <= MAX_REFILL_SIZING_PASSES
    assert row_queries <= MAX_REFILL_SIZING_PASSES
    assert paths.rows.height() >= paths.rows.sizeHintForRow(0) * REFILL_ROW_COUNT
    assert table.height() >= table.verticalHeader().length()
    paths.close()
    table.close()
