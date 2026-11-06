"""Offscreen placement mouse gestures and previews."""
import os
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
import pytest
pytest.importorskip('PySide6')
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from tededit.document import MapDocument
from tededit.ui.main_window import MainWindow
from test_ui_editor import app, window
from test_ui_objects import show_objects, click
from test_objects import object_map
from tededit.placement_tools import facing_angle


def setup_place(window: MainWindow, app: QApplication, object_map: tuple[MapDocument, bytes]) -> MapDocument:
    doc: MapDocument = show_objects(window, app, object_map)
    window.placement_dock.search.setText('PROP_A')
    # Filtering no longer arms a different type; the gesture fixture must choose its row.
    window.placement_dock.types.setCurrentIndex(0)
    window.tools_dock.set_tool('Place')
    app.processEvents()
    return doc


def gesture(window, app, start=(2,2), end=(5,3), line=False, cancel=False):
    view = window.view
    first = view.mapFromScene(view.grid_to_scene(*start))
    last = view.mapFromScene(view.grid_to_scene(*end))
    mods = Qt.KeyboardModifier.ControlModifier if line else Qt.KeyboardModifier.NoModifier
    QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, mods, first)
    event = QMouseEvent(QMouseEvent.Type.MouseMove, QPointF(last), QPointF(last),
                       Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, mods)
    app.sendEvent(view.viewport(), event)
    if view.object_tool == "Place":
        assert view._placement_preview is not None
    if cancel:
        QTest.keyClick(view, Qt.Key.Key_Escape)
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, mods, last)
    assert view._placement_preview is None


def test_click_with_snap(window, app, object_map):
    doc = setup_place(window, app, object_map)
    window.placement_dock.cell_snap.setChecked(True)
    click(window, 2.75, 2.75)
    assert doc.object(13).position == pytest.approx((60,60,225))
    assert doc.history.labels == ('Place object',)
    assert 'Placed 1 objects' in window.statusBar().currentMessage()


def test_drag_rotate_and_escape(window, app, object_map):
    doc = setup_place(window, app, object_map)
    initial = doc.objects
    gesture(window, app, cancel=True)
    assert doc.objects == initial and not doc.history.labels
    gesture(window, app, end=(5,2))
    assert doc.object(13).position[:2] == pytest.approx((40,40), abs=1.5)
    assert doc.object(13).rotation == pytest.approx((0,0,270), abs=.1)
    assert doc.history.labels == ('Place object',)
    window.undo()
    assert doc.objects == initial


def test_ctrl_line_preview_count_spacing_and_undo(window, app, object_map):
    doc = setup_place(window, app, object_map)
    initial = doc.objects
    window.placement_dock.spacing.setValue(10)
    gesture(window, app, end=(5.1,2), line=True)
    placed = doc.objects[2:]
    assert len(placed) == 3
    assert placed[1].position[0] - placed[0].position[0] == pytest.approx(30)
    assert placed[2].position[0] - placed[1].position[0] == pytest.approx(30)
    assert all(obj.rotation == pytest.approx((0,0,270), abs=.1) for obj in placed)
    assert doc.history.labels == ('Place line',)
    assert 'Placed 3 objects' in window.statusBar().currentMessage()
    assert 'Spacing + 20' in window.statusBar().currentMessage()
    window.undo()
    assert doc.objects == initial


def test_snap_drag_non_team_and_team(window, app, object_map):
    doc = show_objects(window, app, object_map)
    window.placement_dock.cell_snap.setChecked(True)
    gesture(window, app, start=(1,1), end=(5.75,5.75))
    assert doc.object(11).position == pytest.approx((120,120,450))
    gesture(window, app, start=(4,4), end=(4.75,4.75))
    assert doc.object(12).position[:2] == pytest.approx((95,95), abs=1.5)


def test_model_extent_variant_and_unscaled_spacing(window, app, object_map):
    import struct
    from types import SimpleNamespace
    from tededit import kernel
    from tededit.templates import XmlCatalogue
    doc = setup_place(window, app, object_map)
    synth = kernel.import_kernel_module('ted_object_synth')
    xml = b"""<Objects><Prop Name="BASE"><Land_Model_Name>crate</Land_Model_Name>
        <Space_Model_Name>ship.alo</Space_Model_Name><Scale_Factor>10</Scale_Factor></Prop>
        <Prop Name="PROP_A"><Variant_Of_Existing_Type>BASE</Variant_Of_Existing_Type></Prop></Objects>"""
    definitions = synth.load_definitions(lambda path: xml, lambda: ['DATA/XML/test.xml'], registry=None)
    window.template_provider.xml = XmlCatalogue(definitions, [], ('PROP_A',), {'land':(), 'space':()})
    reads = []
    def read(path):
        reads.append(path)
        body = struct.pack('<I6f', 1, -12, 0, 0, 32.78, 1, 1)
        return struct.pack('<II', 0x402, len(body)) + body
    window.game_data = SimpleNamespace(read=read)
    window.placement_dock.spacing.setValue(5)
    points, angle, fallback = window._placement_geometry(2,2,7,2,True)
    assert not fallback and angle == 270
    assert len(points) == 3
    assert points[1][0] - points[0][0] == pytest.approx(49.78)
    assert reads == ['DATA/ART/MODELS/crate.alo']
    # Same resolver chooses the space model through the variant chain.
    previous = window.document
    window.document = SimpleNamespace(kind='space')
    try:
        window._placement_geometry(2,2,7,2,True)
    finally:
        window.document = previous
    assert reads[-1] == 'DATA/ART/MODELS/ship.alo'


@pytest.mark.parametrize('heading,expected', [
    (0, {(4, 5), (5, 5), (6, 5)}),
    (45, {(4, 4), (5, 4), (5, 5), (6, 5)})])
def test_xml_obstacle_dims_inheritance_and_units(window, app, object_map, heading, expected):
    from types import SimpleNamespace
    from tededit import kernel
    from tededit.templates import XmlCatalogue
    from tededit.placement_tools import footprint_cells
    doc = setup_place(window, app, object_map)
    synth = kernel.import_kernel_module('ted_object_synth')
    xml = b"""<Objects><Prop Name="BASE"><Behavior>LAND_OBSTACLE</Behavior>
        <Obstacle_Width>40</Obstacle_Width><Obstacle_Height>20</Obstacle_Height>
        <Obstacle_X_Offset>-20</Obstacle_X_Offset><Obstacle_Y_Offset>-10</Obstacle_Y_Offset>
        <Scale_Factor>10</Scale_Factor></Prop>
        <Prop Name="PROP_A"><Variant_Of_Existing_Type>BASE</Variant_Of_Existing_Type></Prop>
        <Unit Name="UNIT"><Variant_Of_Existing_Type>BASE</Variant_Of_Existing_Type>
        <Behavior>SELECTABLE, LAND_UNIT</Behavior></Unit></Objects>"""
    definitions = synth.load_definitions(lambda path: xml, lambda: ['DATA/XML/test.xml'], registry=None)
    window.template_provider.xml = XmlCatalogue(definitions, [], ('PROP_A', 'UNIT'), {'land':(), 'space':()})
    def read(path):
        pytest.fail('Explicit obstacle dimensions must not read or scale the model')
    window.game_data = SimpleNamespace(read=read)
    crc = kernel.import_kernel_module('crc').eaw_crc32
    dims = doc.obstacle_footprint(crc('PROP_A'))
    assert dims == (40, 20, -20, -10)
    assert footprint_cells(100, 100, heading, *dims) == expected
    assert doc.obstacle_footprint(crc('UNIT')) is None
    doc.rotate_objects({11: heading})
    doc.move_objects({11: (100, 100)})
    assert doc.obstacle_cells() == expected
    window.game_data = None
    assert doc.obstacle_footprint(crc('PROP_A')) is None


def test_xml_obstacle_alo_fallback_cache(window, app, object_map):
    import struct
    from types import SimpleNamespace
    from tededit import kernel
    from tededit.templates import XmlCatalogue
    doc = setup_place(window, app, object_map)
    synth = kernel.import_kernel_module('ted_object_synth')
    xml = b"""<Objects><Prop Name="BASE"><LandBehavior>LAND_OBSTACLE</LandBehavior>
        <Obstacle_Width>99</Obstacle_Width><Obstacle_Height>0</Obstacle_Height>
        <Land_Model_Name>crate</Land_Model_Name><Scale_Factor>2</Scale_Factor></Prop>
        <Prop Name="PROP_A"><Variant_Of_Existing_Type>BASE</Variant_Of_Existing_Type></Prop></Objects>"""
    definitions = synth.load_definitions(lambda path: xml, lambda: ['DATA/XML/test.xml'], registry=None)
    window.template_provider.xml = XmlCatalogue(definitions, [], ('PROP_A',), {'land':(), 'space':()})
    reads = []
    def read(path):
        reads.append(path)
        body = struct.pack('<I6f', 1, -100, -100, 0, 40, 10, 1)
        return struct.pack('<II', 0x402, len(body)) + body
    window.game_data = SimpleNamespace(read=read)
    assert doc.obstacle_footprint(doc.object(11).type_crc) == (40, 160, -20, -80)
    assert doc.obstacle_footprint(doc.object(11).type_crc) == (40, 160, -20, -80)
    assert reads == ['DATA/ART/MODELS/crate.alo']


def test_obstacle_line_preview_matches_placement(window, app, object_map, monkeypatch):
    doc = setup_place(window, app, object_map)
    doc.obstacle_footprint = lambda crc: (10, 10, 0, 0)
    window.placement_dock.cell_snap.setChecked(True)
    monkeypatch.setattr(window, '_placement_geometry', lambda *args: ([(60,60), (60,60)], 45, False))
    previews = []
    monkeypatch.setattr(window.view, 'preview_placement', lambda positions, heading: previews.append(positions))
    window._preview_placement(3,3,3,3,True)
    assert [point[:2] for point in previews[0]] == [(60,60), (40,40)]
    window._place_gesture(3,3,3,3,True)
    assert [obj.position for obj in doc.objects[2:]] == previews[0]
