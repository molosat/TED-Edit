"""Real Qt mouse, wheel and key events through Legacy's 2D map view."""
import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent, QWheelEvent

from editing_helpers import app, object_map, fake_provider
from test_features import feature_map, settings_map
from test_ui_shells import make_window, fake_3d
from tededit.ui.viewport_input import ObjectOverlays


@pytest.fixture
def rig(make_window, app):
    window = make_window(); doc = object_map(); window.show_document(doc)
    hub = window.controllers; window.template_provider = fake_provider(doc)
    hub.objects.set("placement_type", hub.objects.provider.choices()[0])
    hub.session_controller.set("tool", "Select"); window.view.fit(); app.processEvents()
    return window, doc, hub, window.view


def pixel(view, x, y): return view.mapFromScene(view.grid_to_scene(x/20, y/20))


def event(rig, kind, x, y, mods=Qt.NoModifier):
    view = rig[3]; pos = QPointF(pixel(view, x, y))
    button = Qt.NoButton if kind == QMouseEvent.Type.MouseMove else Qt.LeftButton
    buttons = Qt.NoButton if kind == QMouseEvent.Type.MouseButtonRelease else Qt.LeftButton
    QApplication = __import__("PySide6.QtWidgets", fromlist=["QApplication"]).QApplication
    QApplication.sendEvent(view.viewport(), QMouseEvent(kind, pos, pos, button, buttons, mods))


def click(rig, x, y, mods=Qt.NoModifier):
    event(rig, QMouseEvent.Type.MouseButtonPress, x, y, mods)
    event(rig, QMouseEvent.Type.MouseButtonRelease, x, y, mods)


def key(rig, value):
    from PySide6.QtWidgets import QApplication
    QApplication.sendEvent(rig[3], QKeyEvent(QKeyEvent.Type.KeyPress, value, Qt.NoModifier))
    QApplication.sendEvent(rig[3], QKeyEvent(QKeyEvent.Type.KeyRelease, value, Qt.NoModifier))


def wheel(rig):
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QApplication
    QApplication.sendEvent(rig[3].viewport(), QWheelEvent(QPointF(200, 200), QPointF(200, 200), QPoint(), QPoint(0, 120),
        Qt.NoButton, Qt.ShiftModifier, Qt.NoScrollPhase, False))


def test_2d_marquee_and_ctrl_toggle(rig):
    window, doc, hub, view = rig
    click(rig, 40, 60); click(rig, 60, 60, Qt.ControlModifier); click(rig, 40, 60, Qt.ControlModifier)
    assert hub.session.selection == (12,)
    click(rig, 80, 60, Qt.ShiftModifier)
    assert hub.session.selection == (12, 13) and len(doc.objects) == 6
    hub.view.set("faction_filter", frozenset({0}))
    event(rig, QMouseEvent.Type.MouseButtonPress, 20, 40)
    event(rig, QMouseEvent.Type.MouseMove, 100, 80)
    assert view._object_overlays.marquee is not None
    event(rig, QMouseEvent.Type.MouseButtonRelease, 100, 80)
    assert hub.session.selection == (11, 13)
    assert view._object_overlays.marquee is None and not doc.history.labels


def test_2d_double_click_type(rig):
    window, doc, hub, view = rig
    hub.view.set("faction_filter", frozenset({0}))
    event(rig, QMouseEvent.Type.MouseButtonDblClick, 40, 60)
    assert hub.session.selection == (13, 11)


def test_2d_eyedropper(rig):
    window, doc, hub, view = rig
    hub.objects.set("mode", "Eyedropper"); click(rig, 100, 60, Qt.ControlModifier)
    assert hub.objects.get("mode") == "Eyedropper"
    click(rig, 100, 60)
    assert hub.objects.get("mode") == "Select"
    assert hub.objects.get("placement_type").type_crc == doc.object(14).type_crc
    assert not doc.history.labels


def test_2d_ruler_status(rig):
    window, doc, hub, view = rig
    hub.objects.set("mode", "Ruler"); before = doc.preview_bytes
    click(rig, 200, 200); event(rig, QMouseEvent.Type.MouseMove, 260, 280)
    assert window.statusBar().currentMessage() == hub.objects.ruler_text()
    click(rig, 260, 280)
    start, end = hub.objects.ruler.start, hub.objects.ruler.end
    assert np.linalg.norm(np.subtract(start, end)) == pytest.approx(100, abs=2)
    assert window.statusBar().currentMessage() == hub.objects.ruler_text()
    assert doc.preview_bytes == before and not doc.history.labels


def test_2d_scatter_one_entry(rig, monkeypatch):
    import tededit.ui.viewport_input as module
    import tededit.controllers.objects as objects
    window, doc, hub, view = rig
    clock = [0.]; monkeypatch.setattr(module, "monotonic", lambda: clock[0])
    monkeypatch.setattr(objects, "monotonic", lambda: clock[0])
    monkeypatch.setattr("tededit.ui.viewport_input.monotonic", lambda: clock[0])
    hub.objects.set("mode", "Scatter")
    before = doc.preview_bytes
    calls = []
    place = doc.place_objects
    def commit(*args, **kwargs):
        calls.append(True)
        return place(*args, **kwargs)
    monkeypatch.setattr(doc, "place_objects", commit)
    event(rig, QMouseEvent.Type.MouseButtonPress, 320, 320)
    assert view.object_input.scatter_timer.isActive()
    for count, clock[0] in enumerate((.8, 1.6), 2):
        view.object_input._scatter_tick()
        assert doc.preview_bytes == before and len(doc.objects) == 6 and not calls
        assert len(view._object_overlays.scatter_ghosts) == count
        assert view._object_overlays.scatter_ghosts == hub.objects.scatter_ghosts
    event(rig, QMouseEvent.Type.MouseButtonRelease, 320, 320)
    assert len(doc.objects) == 9 and doc.history.labels == ("Scatter objects",)
    assert len(calls) == 1 and not view._object_overlays.scatter_ghosts
    assert not view.object_input.scatter_timer.isActive()


@pytest.mark.parametrize("cancel", ["escape", "focus", "mode", "tool", "swap", "save", "replace"])
def test_scatter_cancel_discards_previews(rig, monkeypatch, tmp_path, cancel):
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QFocusEvent
    from PySide6.QtWidgets import QApplication
    from tededit.document import MapDocument
    window, doc, hub, view = rig
    clock = [0.]
    monkeypatch.setattr("tededit.controllers.objects.monotonic", lambda: clock[0])
    monkeypatch.setattr("tededit.ui.viewport_input.monotonic", lambda: clock[0])
    # Preserve existing undo and redo entries, as well as clean map bytes.
    hub.objects.select((11,)); hub.objects.set_field("angle_z", 90.)
    hub.objects.set_field("angle_z", 180.); doc.undo()
    state = (doc.preview_bytes, doc.history.entries(), tuple(doc.pending_operations))
    hub.objects.set("mode", "Scatter")
    event(rig, QMouseEvent.Type.MouseButtonPress, 320, 320)
    clock[0] = 1.6; view.object_input._scatter_tick()
    assert len(view._object_overlays.scatter_ghosts) == 3
    assert doc.preview_bytes == state[0] and doc.history.entries() == state[1]
    if cancel == "escape": key(rig, Qt.Key_Escape)
    elif cancel == "focus":
        QApplication.sendEvent(view, QFocusEvent(QEvent.Type.FocusOut))
    elif cancel == "mode": hub.objects.set("mode", "Place")
    elif cancel == "tool": assert hub.session_controller.set("tool", "Raise")
    elif cancel == "swap":
        from test_thumbnail_worker import wait_until
        assert window.interface_switcher.request("modern")
        wait_until(lambda: window.interface_switcher.pending is None)
        assert window.shell.name == "modern"
    elif cancel == "save":
        assert window.save_map(path=tmp_path / "cancelled.ted")
        assert len(MapDocument(tmp_path / "cancelled.ted").objects) == 6
    else: window.show_document(object_map())
    assert (doc.preview_bytes, doc.history.entries(), tuple(doc.pending_operations)) == state
    assert hub.objects.scatter is None and not hub.objects.scatter_ghosts
    assert not view.object_input.active() and not view.object_input.scatter_timer.isActive()
    assert view._object_overlays == ObjectOverlays()
    event(rig, QMouseEvent.Type.MouseButtonRelease, 320, 320)
    assert len(doc.objects) == 6 and doc.history.entries() == state[1]


def test_scatter_ghosts_never_pickable_or_saved(rig, monkeypatch, tmp_path):
    from tededit.document import MapDocument
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtCore import QRectF
    window, doc, hub, view = rig
    monkeypatch.setattr("tededit.controllers.objects.monotonic", lambda: 0.)
    hub.objects.select((11,)); hub.objects.set_field("angle_z", 90.)
    before = doc.preview_bytes; entries = doc.history.entries()
    hub.objects.set("mode", "Scatter")
    event(rig, QMouseEvent.Type.MouseButtonPress, 320, 320)
    assert view._object_overlays.scatter_ghosts
    assert len(view.markers) == len(doc.objects) == 6
    for _, point, heading in view._object_overlays.scatter_ghosts:
        assert view.pick_object_at(QPointF(pixel(view, *point[:2]))) is None
    # Exercise the actual foreground painter without adding scene pick items.
    image = QImage(640, 640, QImage.Format.Format_ARGB32)
    image.fill(Qt.transparent); painter = QPainter(image)
    view.drawForeground(painter, QRectF(0, 0, 640, 640)); painter.end()
    doc.save(tmp_path / "preview.ted")
    assert len(MapDocument(tmp_path / "preview.ted").objects) == 6
    assert doc.preview_bytes == before and doc.history.entries() == entries
    key(rig, Qt.Key_Escape)
    assert not view._object_overlays.scatter_ghosts


def test_2d_place_preview_ghost_marker(rig):
    window, doc, hub, view = rig
    choices = hub.objects.provider.choices(); hub.objects.set("add_list", tuple(choices[:2]))
    hub.objects.set("mode", "Place"); before = doc.preview_bytes
    event(rig, QMouseEvent.Type.MouseMove, 300, 300)
    assert view._object_overlays.ghost is not None
    assert doc.preview_bytes == before and not doc.history.labels
    rotation = doc.object(11).rotation
    wheel(rig)
    assert hub.objects.get("placement_type") == choices[1] and doc.object(11).rotation == rotation


def test_2d_drag_facing_one_entry(rig):
    window, doc, hub, view = rig
    hub.objects.set("mode", "Place")
    event(rig, QMouseEvent.Type.MouseButtonPress, 200, 200)
    event(rig, QMouseEvent.Type.MouseMove, 500, 200)
    assert len(doc.objects) == 6
    event(rig, QMouseEvent.Type.MouseButtonRelease, 500, 200)
    assert len(doc.objects) == 7 and doc.history.labels == ("Place object",), window.statusBar().currentMessage()
    assert doc.object(hub.objects.primary()).rotation[2] == pytest.approx(270, abs=1)


def test_2d_ctrl_line_preview_and_commit(rig):
    window, doc, hub, view = rig
    hub.objects.set("mode", "Place"); before = doc.preview_bytes
    event(rig, QMouseEvent.Type.MouseButtonPress, 200, 200, Qt.ControlModifier)
    event(rig, QMouseEvent.Type.MouseMove, 300, 200, Qt.ControlModifier)
    assert len(view._object_overlays.line_preview) >= 5
    expected = len(view._object_overlays.line_preview)
    assert doc.preview_bytes == before and not doc.history.labels
    event(rig, QMouseEvent.Type.MouseButtonRelease, 300, 200, Qt.ControlModifier)
    assert len(doc.objects) == 6+expected and doc.history.labels == ("Place line",)


def test_2d_escape_cancels_placement(rig):
    window, doc, hub, view = rig
    hub.objects.set("mode", "Place"); before = doc.preview_bytes
    event(rig, QMouseEvent.Type.MouseButtonPress, 200, 200)
    event(rig, QMouseEvent.Type.MouseMove, 500, 200)
    key(rig, Qt.Key_Escape)
    event(rig, QMouseEvent.Type.MouseButtonRelease, 500, 200)
    assert view._object_overlays == ObjectOverlays()
    assert doc.preview_bytes == before and not doc.history.labels


def test_2d_q_e_rotate(rig):
    window, doc, hub, view = rig
    hub.objects.select((11,)); before = doc.object(11).rotation[2]
    key(rig, Qt.Key_Q); assert doc.object(11).rotation[2] == pytest.approx(before-5)
    key(rig, Qt.Key_E); assert doc.object(11).rotation[2] == pytest.approx(before)
    wheel(rig); assert doc.object(11).rotation[2] == pytest.approx(before)
    assert len(doc.history.labels) == 2


def test_hidden_foreground_does_not_block_visible_behind(rig):
    window, doc, hub, view = rig
    doc.move_object(12, 40, 60, keep_z=True)
    hub.view.set("faction_filter", frozenset({0}))
    assert not view.markers[1].isVisible()
    assert view._nearest_marker(pixel(view, 40, 60)).data(1).objectid == 11
    click(rig, 40, 60)
    assert hub.session.selection == (11,)


@pytest.mark.parametrize("gesture", ["place", "line", "scatter", "drag"])
@pytest.mark.parametrize("outside", [False, True])
def test_2d_release_through_mouse_grabber_closes_gestures(rig, monkeypatch, gesture, outside):
    from PySide6.QtWidgets import QApplication, QWidget
    import tededit.controllers.objects as objects
    window, doc, hub, view = rig
    clock = [0.]
    monkeypatch.setattr(objects, "monotonic", lambda: clock[0])
    monkeypatch.setattr("tededit.ui.viewport_input.monotonic", lambda: clock[0])
    mode = {"place": "Place", "line": "Place", "scatter": "Scatter", "drag": "Select"}[gesture]
    hub.objects.set("mode", mode)
    mods = Qt.ControlModifier if gesture == "line" else Qt.NoModifier
    start = (40, 60) if gesture == "drag" else (240, 240)
    end = (100, 100) if gesture == "drag" else (340, 240)
    if gesture == "drag": hub.objects.select((11,))
    event(rig, QMouseEvent.Type.MouseButtonPress, *start, mods)
    target = QWidget.mouseGrabber()
    assert target is view.viewport()
    pos = QPointF(pixel(view, *end))
    QApplication.sendEvent(target, QMouseEvent(QMouseEvent.Type.MouseMove, pos, pos,
        Qt.NoButton, Qt.LeftButton, mods))
    if gesture == "scatter":
        assert view.object_input.scatter_timer.isActive()
        clock[0] = .8
        view.object_input._scatter_tick()
    line_count = len(view._object_overlays.line_preview)
    pos = QPointF(-30, -30) if outside else pos
    release_event = QMouseEvent(QMouseEvent.Type.MouseButtonRelease, pos, pos,
        Qt.LeftButton, Qt.NoButton, mods)
    QApplication.sendEvent(QWidget.mouseGrabber(), release_event)
    expected = {"place": "Place object", "line": "Place line",
                "scatter": "Scatter objects", "drag": "Move objects"}[gesture]
    assert doc.history.labels == (expected,)
    assert len(doc.objects) == (6 + line_count if gesture == "line" else
                                7 if gesture == "place" else 8 if gesture == "scatter" else 6)
    if gesture == "drag": assert doc.object(11).position[:2] != start
    state = (doc.preview_bytes, doc.history.entries())
    QApplication.sendEvent(target, release_event)
    assert (doc.preview_bytes, doc.history.entries()) == state
    router = view.object_input
    assert QWidget.mouseGrabber() is None
    assert not router.active() and not router.scatter_timer.isActive()
    assert not router.hold_timer.isActive() and not router.arrow_timer.isActive()
    assert doc.history.stroke is None and hub.objects.scatter is None
    assert hub.objects._drag_origin is None and hub.objects.placement.pressed is None
    assert view._object_overlays == ObjectOverlays() and not view._drag_preview


@pytest.mark.parametrize("kind", ["land", "space"])
@pytest.mark.parametrize("snap", [False, True])
@pytest.mark.parametrize("alt", [False, True])
def test_drag_preview_matches_commit(rig, monkeypatch, space_object_fields, kind, snap, alt):
    import inspect
    from tededit import kernel
    window, _, hub, view = rig
    doc = object_map(kind)
    if kind == "land":
        # A sloping terrain, an obstacle at the intended primary cell, and a
        # second selected member that will cross the terrain edge.
        yy, xx = np.indices(doc.heights.shape)
        doc.heights[:] = xx*27 + yy*13
        doc.passability[4, 5] = 2
        doc.move_object(11, 630, 620, keep_z=True)
        monkeypatch.setattr(doc, "playable_bounds", lambda: ((20., 20.), (620., 620.)))
    window.show_document(doc)
    if kind == "land": doc.obstacle_footprint = lambda crc: (1, 1, 0, 0)
    window.template_provider = fake_provider(doc)
    hub.objects.set("cell_snap", snap)
    hub.objects.select((11, 12))
    view.fit()
    if kind == "space":
        # Keep nearby markers and the drag threshold distinguishable despite
        # the space map's much larger default extent.
        view.resetTransform(); view.scale(8, 8)
        view.centerOn(view.grid_to_scene(16, 16))
    start, end = (60, 60), (100, 80)
    mods = Qt.AltModifier if alt else Qt.NoModifier
    # 2D Alt+press is reserved for camera centring; Alt during drag keeps Z.
    event(rig, QMouseEvent.Type.MouseButtonPress, *start)
    before = doc.preview_bytes
    calls = []
    def kernel_call(*args, **kwargs):
        calls.append(True)
        raise AssertionError("mouse motion called the kernel")
    with monkeypatch.context() as motion:
        for name, value in vars(kernel).items():
            if inspect.isfunction(value) and value.__module__ == kernel.__name__:
                motion.setattr(kernel, name, kernel_call)
        motion.setattr(view, "sync_objects", kernel_call)
        event(rig, QMouseEvent.Type.MouseMove, *end, mods)
    assert not calls and doc.preview_bytes == before
    preview = dict(view._drag_preview)
    assert set(preview) == {11, 12}
    if kind == "land":
        if not snap: assert preview[11][0] == 640.
        if snap: assert preview[12][:2] != (100., 80.)
        if alt and not snap: assert preview[12][2] == 5.
        else: assert preview[12][2] == pytest.approx(view.ground_height_at(*preview[12][:2]))
    else:
        assert preview[12][2] == 5.
    event(rig, QMouseEvent.Type.MouseButtonRelease, *end, mods)
    assert preview == {oid: doc.object(oid).position for oid in preview}
    assert not view._drag_preview and doc.history.labels[-1] == "Move objects"


def test_2d_multi_move_drag_stages_kernel_once(rig, monkeypatch):
    from tededit import kernel
    window, doc, hub, view = rig
    hub.objects.select((11, 12))
    stage, calls = kernel.stage_object_operations, []
    def counted(*args, **kwargs):
        calls.append(True)
        return stage(*args, **kwargs)
    monkeypatch.setattr(kernel, "stage_object_operations", counted)
    before = doc.preview_bytes
    event(rig, QMouseEvent.Type.MouseButtonPress, 60, 60)
    for step in range(1, 9):
        event(rig, QMouseEvent.Type.MouseMove, 60 + 10*step, 60 + 6*step)
        assert not calls and doc.preview_bytes == before
    preview = dict(view._drag_preview)
    assert set(preview) == {11, 12}
    event(rig, QMouseEvent.Type.MouseButtonRelease, 140, 108)
    assert len(calls) == 1
    assert {oid: doc.object(oid).position for oid in preview} == preview
    assert doc.history.labels == ("Move objects",)


@pytest.mark.parametrize("cancel", ["escape", "focus"])
def test_2d_drag_cancel_keeps_bytes_and_undo(rig, monkeypatch, cancel):
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QFocusEvent
    from PySide6.QtWidgets import QApplication
    from tededit import kernel
    window, doc, hub, view = rig
    # An undo and a redo entry must both survive the cancelled drag.
    hub.objects.select((11, 12)); hub.objects.set_field("angle_z", 90.)
    hub.objects.set_field("angle_z", 180.); doc.undo()
    state = (doc.preview_bytes, doc.history.entries(), tuple(doc.pending_operations))
    markers = [marker.pos() for marker in view.markers]
    stage, calls = kernel.stage_object_operations, []
    def counted(*args, **kwargs):
        calls.append(True)
        return stage(*args, **kwargs)
    monkeypatch.setattr(kernel, "stage_object_operations", counted)
    event(rig, QMouseEvent.Type.MouseButtonPress, 60, 60)
    for step in range(1, 5):
        event(rig, QMouseEvent.Type.MouseMove, 60 + 10*step, 60 + 6*step)
    assert view._drag_preview
    if cancel == "escape": key(rig, Qt.Key_Escape)
    else: QApplication.sendEvent(view, QFocusEvent(QEvent.Type.FocusOut))
    assert not view._drag_preview and [marker.pos() for marker in view.markers] == markers
    event(rig, QMouseEvent.Type.MouseButtonRelease, 100, 84)
    assert not calls
    assert (doc.preview_bytes, doc.history.entries(), tuple(doc.pending_operations)) == state
    assert doc.history.stroke is None and hub.objects._drag_origin is None
    assert doc.redo()


def test_2d_ground_sampler_follows_height_edits(make_window, app, feature_map):
    from tededit import brushes
    from tededit.brushes import Brush
    from tededit.terrain import sample_height
    window = make_window(); doc, _ = feature_map
    window.show_document(doc)
    view = window.view; hub = window.controllers
    hub.session_controller.set("tool", "Select")
    view.fit(); app.processEvents()
    items = {family: tuple(values) for family, values in view.feature_items.items()}
    assert any(items.values())

    def check():
        expected = sample_height(doc.to_model().heights, 40, 40)
        assert view.ground_height_at(40, 40) == pytest.approx(expected)
        point = view.pick_ground(QPointF(pixel(view, 40, 40)))
        assert point[2] == pytest.approx(sample_height(doc.to_model().heights, *point[:2]))
        assert all(tuple(view.feature_items[family]) == original for family, original in items.items())

    doc.begin_stroke("Raise terrain")
    brushes.set_height(doc, Brush(radius=200, falloff="constant", strength=1), (20, 20), 50)
    doc.end_stroke()
    assert view.ground_height_at(40, 40) == pytest.approx(50)
    check()
    window.undo(); check()
    assert view.ground_height_at(40, 40) == 0
    window.redo(); check()
    assert view.ground_height_at(40, 40) == pytest.approx(50)
    hub.objects.select((11,))
    test_rig = window, doc, hub, view
    event(test_rig, QMouseEvent.Type.MouseButtonPress, 20, 20)
    event(test_rig, QMouseEvent.Type.MouseMove, 40, 40)
    preview = dict(view._drag_preview)
    assert preview[11][2] == pytest.approx(50)
    event(test_rig, QMouseEvent.Type.MouseButtonRelease, 40, 40)
    assert preview[11] == doc.object(11).position
    check()
    hub.objects.set("mode", "Ruler")
    click(test_rig, 20, 20)
    event(test_rig, QMouseEvent.Type.MouseMove, 40, 40)
    assert all(point[2] == pytest.approx(50) for point in view._object_overlays.ruler)


@pytest.mark.parametrize("navigation", ["rmb", "mmb", "alt_centre"])
@pytest.mark.parametrize("gesture", ["scatter", "place", "line", "drag"])
def test_2d_pan_cancels_scatter_and_placement(rig, monkeypatch, navigation, gesture):
    from PySide6.QtWidgets import QApplication, QWidget
    window, doc, hub, view = rig
    clock = [0.]
    monkeypatch.setattr("tededit.controllers.objects.monotonic", lambda: clock[0])
    monkeypatch.setattr("tededit.ui.viewport_input.monotonic", lambda: clock[0])
    hub.objects.select((11,)); hub.objects.set_field("angle_z", 90.)
    hub.objects.set_field("angle_z", 180.); doc.undo()
    before = (doc.preview_bytes, doc.history.entries(), tuple(doc.pending_operations), doc.dirty)
    hub.objects.set("mode", "Scatter" if gesture == "scatter" else "Select" if gesture == "drag" else "Place")
    mods = Qt.ControlModifier if gesture == "line" else Qt.NoModifier
    start = (40, 60) if gesture == "drag" else (240, 240)
    event(rig, QMouseEvent.Type.MouseButtonPress, *start, mods)
    event(rig, QMouseEvent.Type.MouseMove, 340, 240, mods)
    assert view.object_input.active() and QWidget.mouseGrabber() is view.viewport()
    if gesture == "scatter":
        assert view._object_overlays.scatter_ghosts and view.object_input.scatter_timer.isActive()
    elif gesture == "line": assert view._object_overlays.line_preview
    elif gesture == "place": assert view._object_overlays.ghost
    else: assert view._drag_preview
    button = {"rmb": Qt.RightButton, "mmb": Qt.MiddleButton, "alt_centre": Qt.LeftButton}[navigation]
    nav_mods = Qt.AltModifier if navigation == "alt_centre" else Qt.NoModifier
    pos = QPointF(pixel(view, 400, 400))
    QApplication.sendEvent(view.viewport(), QMouseEvent(QMouseEvent.Type.MouseButtonPress,
        pos, pos, button, button | Qt.LeftButton, nav_mods))
    assert QWidget.mouseGrabber() is None
    assert not view.object_input.active() and not view.object_input.scatter_timer.isActive()
    assert not view.object_input.hold_timer.isActive() and not view.object_input.arrow_timer.isActive()
    assert hub.objects.scatter is None and hub.objects.placement.pressed is None
    assert hub.objects._drag_origin is None and not view._drag_preview
    assert view._object_overlays == ObjectOverlays()
    clock[0] = 10.; view.object_input._scatter_tick()
    # A move during the navigation reports both held buttons (a lost owner
    # button would end the navigation: a review).
    moved = QPointF(pixel(view, 410, 400))
    QApplication.sendEvent(view.viewport(), QMouseEvent(QMouseEvent.Type.MouseMove,
        moved, moved, Qt.NoButton, button | Qt.LeftButton, Qt.NoModifier))
    QApplication.sendEvent(view.viewport(), QMouseEvent(QMouseEvent.Type.MouseButtonRelease,
        pos, pos, button, Qt.LeftButton, nav_mods))
    event(rig, QMouseEvent.Type.MouseButtonRelease, 410, 400)
    assert view._object_overlays == ObjectOverlays()
    assert not view.object_input.scatter_timer.isActive() and not view.object_input.active()
    assert len(doc.objects) == 6 and doc.history.stroke is None
    assert (doc.preview_bytes, doc.history.entries(), tuple(doc.pending_operations), doc.dirty) == before


@pytest.mark.parametrize("navigation", ["rmb", "mmb", "alt_centre"])
def test_2d_idle_navigation_keeps_finished_ruler(rig, navigation):
    """Navigation cancels only an active gesture; a finished ruler survives it."""
    from PySide6.QtWidgets import QApplication
    window, doc, hub, view = rig
    hub.objects.set("mode", "Ruler")
    hub.objects.ruler_click((0, 0, 0)); hub.objects.ruler_hover((60, 80, 0)); hub.objects.ruler_click((60, 80, 0))
    text = hub.objects.ruler_text()
    assert text and not view.object_input.active()
    button = {"rmb": Qt.RightButton, "mmb": Qt.MiddleButton, "alt_centre": Qt.LeftButton}[navigation]
    mods = Qt.AltModifier if navigation == "alt_centre" else Qt.NoModifier
    pos = QPointF(pixel(view, 400, 400))
    QApplication.sendEvent(view.viewport(), QMouseEvent(QMouseEvent.Type.MouseButtonPress, pos, pos, button, button, mods))
    QApplication.sendEvent(view.viewport(), QMouseEvent(QMouseEvent.Type.MouseButtonRelease, pos, pos, button, Qt.NoButton, mods))
    assert hub.objects.ruler_text() == text and hub.objects.get("mode") == "Ruler"



@pytest.fixture
def edge_rig(rig, request, monkeypatch, space_object_fields):
    window, _, hub, view = rig
    doc = object_map(request.param)
    if doc.kind == "land":
        yy, xx = np.indices(doc.heights.shape)
        doc.heights[:] = xx*27 + yy*13
        bounds = ((0., 0.), (640., 640.))
    else:
        # A playable rectangle narrower than the space map's outer extent.
        bounds = ((-200., -160.), (600., 480.))
        monkeypatch.setattr(doc, "playable_bounds", lambda: bounds)
    window.show_document(doc)
    window.template_provider = fake_provider(doc)
    hub.objects.set("placement_type", hub.objects.provider.choices()[0])
    view.fit()
    # Use exact integer pixels and leave the playable edge in the viewport.
    view.resetTransform(); view.scale(10, 10)
    view.centerOn(view.grid_to_scene(15, 15))
    return (window, doc, hub, view), bounds


@pytest.mark.parametrize("edge_rig", ["land", "space"], indirect=True)
@pytest.mark.parametrize("start, edge", [
    ((44, 60), "east"), ((40, 60), "west"), ((44, 64), "corner"),
], ids=["off_centre_east", "group_west", "group_corner"])
@pytest.mark.parametrize("outside_move", [False, True], ids=["release_only", "move_and_release"])
def test_2d_drag_release_outside_map_clamps_to_edge(edge_rig, monkeypatch, start, edge, outside_move):
    import inspect
    from tededit import kernel
    rig, (lo, hi) = edge_rig
    window, doc, hub, view = rig
    hub.objects.select((11, 12))
    before = doc.preview_bytes
    stage, calls = kernel.stage_object_operations, []
    def counted(*args, **kwargs):
        calls.append(True)
        return stage(*args, **kwargs)
    monkeypatch.setattr(kernel, "stage_object_operations", counted)
    previews, show_preview = [], view.set_object_drag_preview
    def record_preview(positions):
        if positions: previews.append(dict(positions))
        show_preview(positions)
    monkeypatch.setattr(view, "set_object_drag_preview", record_preview)
    event(rig, QMouseEvent.Type.MouseButtonPress, *start)
    end = ((lo[0]-120, 200) if edge == "west" else
           (hi[0]+120, hi[1]+100 if edge == "corner" else 200))
    # Pre-M3 moved each original position by the raw pointer displacement,
    # then the kernel clamped each member independently and sampled its Z.
    expected = {}
    for oid in (11, 12):
        obj = doc.object(oid)
        x = max(lo[0], min(obj.position[0]+end[0]-start[0], hi[0]))
        y = max(lo[1], min(obj.position[1]+end[1]-start[1], hi[1]))
        z = view.ground_height_at(x, y) if doc.kind == "land" else obj.position[2]
        expected[oid] = tuple(float(np.float32(v)) for v in (x, y, z))
    assert {p[0] for p in expected.values()} == {lo[0] if edge == "west" else hi[0]}
    if edge == "corner": assert {p[1] for p in expected.values()} == {hi[1]}
    def no_kernel(*args, **kwargs):
        raise AssertionError("drag motion called the kernel or rebuilt objects")
    with monkeypatch.context() as motion:
        for name, value in vars(kernel).items():
            if inspect.isfunction(value) and value.__module__ == kernel.__name__:
                motion.setattr(kernel, name, no_kernel)
        motion.setattr(view, "sync_objects", no_kernel)
        event(rig, QMouseEvent.Type.MouseMove, 200, 160)
        if outside_move:
            event(rig, QMouseEvent.Type.MouseMove, *end)
            assert view._drag_preview == expected
    assert not calls and doc.preview_bytes == before
    last_preview = dict(view._drag_preview)
    event(rig, QMouseEvent.Type.MouseButtonRelease, *end)
    committed = {oid: doc.object(oid).position for oid in (11, 12)}
    assert committed == previews[-1] == expected
    if outside_move: assert committed == last_preview
    assert calls == [True] and doc.history.labels == ("Move objects",)
    assert not view._drag_preview and not view.object_input.active()


@pytest.mark.parametrize("edge_rig", ["land", "space"], indirect=True)
def test_2d_drag_starts_on_edge_object(edge_rig):
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QApplication
    rig, (lo, hi) = edge_rig
    window, doc, hub, view = rig
    doc.move_object(11, hi[0], 200, keep_z=True)
    from tededit.document import MapDocument
    doc = MapDocument.from_bytes(doc.preview_bytes, doc.path)
    if doc.kind == "space": doc.playable_bounds = lambda: (lo, hi)
    window.show_document(doc)
    view.resetTransform(); view.scale(10, 10)
    view.centerOn(view.grid_to_scene(15, 15))
    rig = window, doc, hub, view
    # The marker's outer pixels lie beyond the ground, within pick tolerance.
    pos = QPointF(pixel(view, hi[0], 200) + QPoint(6, 0))
    assert view.pick_object_at(pos) == 11 and view.pick_ground(pos) is None
    QApplication.sendEvent(view.viewport(), QMouseEvent(QMouseEvent.Type.MouseButtonPress,
        pos, pos, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
    assert hub.objects._drag_origin is not None
    assert view.object_input._ground_start[:2] == (hi[0]+12, 200.)
    event(rig, QMouseEvent.Type.MouseMove, hi[0]-160, 240)
    preview = dict(view._drag_preview)
    event(rig, QMouseEvent.Type.MouseButtonRelease, hi[0]-160, 240)
    assert doc.object(11).position == preview[11]
    assert doc.object(11).position[:2] == pytest.approx((hi[0]-172, 240))
    assert doc.history.labels == ("Move objects",)


@pytest.mark.parametrize("edge_rig", ["land", "space"], indirect=True)
def test_2d_hover_outside_map_has_no_ground(edge_rig):
    rig, (lo, hi) = edge_rig
    window, doc, hub, view = rig
    doc.move_object(11, hi[0], 200, keep_z=True)
    before = (doc.preview_bytes, doc.history.entries(), tuple(doc.pending_operations))
    points = ((hi[0]+8, 200), (hi[0]+80, 200), (hi[0]+80, hi[1]+80), (lo[0]-80, lo[1]-80))
    assert view.pick_object_at(QPointF(pixel(view, *points[0]))) == 11
    for point in points:
        pos = QPointF(pixel(view, *point))
        assert view.pick_ground(pos) is None
        hub.objects.set("mode", "Select")
        event(rig, QMouseEvent.Type.MouseMove, *point)
        assert view.object_input._ground_last is None
        hub.objects.set("mode", "Place")
        event(rig, QMouseEvent.Type.MouseMove, *point)
        assert view.object_input._ground_last is None and view._object_overlays.ghost is None
        click(rig, *point)
        assert len(doc.objects) == 6 and not view.object_input.active()
    assert (doc.preview_bytes, doc.history.entries(), tuple(doc.pending_operations)) == before
