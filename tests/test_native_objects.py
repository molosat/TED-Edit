"""Phase 3 real-window object editing on Direct3D9 and OpenGL (verification criteria).

Run only native suites, without QT_QPA_PLATFORM. Each test drives a real
window with real Qt input and asserts the document and its undo history. Set
TEDEDIT_REAL_MAP to the approximately 5 MB land map for the thumbnail
heartbeat and full-catalogue timing gates. Results contain numbers and
renderer names only; the lead records them in the spike document.
"""
import json
import math
import os
from pathlib import Path
import struct
from collections.abc import Callable
from dataclasses import replace
from functools import cache
from time import perf_counter

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QColor, QImage, QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from tededit import kernel
from tededit.alo import AloModel, model_box
from tededit.brush_outline import OUTLINE_LIFT
from tededit.controllers.bounds import BoundsOverlay
from tededit.controllers.object_tools import SplineOverlay
from tededit.controllers.view import OUTSIDE_DIM_SETTING
from tededit.document import MapDocument
from tededit.d3d.camera import EditorCamera
from tededit.d3d.objects import ObjectAssets, ObjectType, model_key, object_box, object_matrix
from tededit.d3d.overlays import pick_terrain, selection_size, view_ray
from tededit.model import ObjectInfo
from tededit.overlay_shapes import WorldBounds
from tededit.overlay_style import ALPHA_MAX, HALF_RATIO, MODERN_STYLE
from tededit.terrain import HeightfieldGeometry
from native_view_probes import percentile
from tededit.ui.main_window import MainWindow
from tededit.ui.terrain3d import Terrain3DView
from tededit.ui.d3d_view import D3DTerrainView
from tededit.ui.viewport_input import FeatureOverlays, ObjectOverlays
from test_document_save import fx
from test_native_d3d_lifecycle import make_map  # noqa: F401
from test_native_ui_modern import (
    app,  # noqa: F401
    game_root,  # noqa: F401
    make_window,  # noqa: F401
    presents_again,
    qualify_d3d_scene,
    switch,
    wait_for,
)
from test_native_editing import (map_bytes, pixel_for, screen_image, assert_overlay_pixels)

pytestmark = pytest.mark.native_windows
RENDERERS = (os.environ["TEDEDIT_NATIVE_RENDERER"],) if os.environ.get("TEDEDIT_NATIVE_RENDERER") else (
    "Direct3D9", "OpenGL")
RESULTS = {}
CPU_CALIBRATION_WINDOWS = 5
CPU_CALIBRATION_WINDOW_SECONDS = 0.02
MILLISECONDS_PER_SECOND = 1000.0
TYPE = "Prop_Gnarl_Tree01a"  # a real FoC prop with a model box, so both renderers pick it
SIZE = 65                     # cells; the map is SIZE*20 world units square
CENTRE = (SIZE*10, SIZE*10)
# Known objects: A and B form the marquee cluster, C stands apart. B belongs
# to faction 1, so the faction filter can hide it.
LAYOUT = {11: (480., 650., 0.), 12: (650., 650., 0.), 13: (1000., 650., 0.)}
OWNERS = {12: 1}
L, N = Qt.LeftButton, Qt.NoButton
GAMEPLAY_DRAFT_BOUNDS: WorldBounds = ((400.0, 520.0), (850.0, 780.0))
GAMEPLAY_DRAFT_EDGE_WORLD = (660.0, 520.0, 0.0)
GAMEPLAY_ACTIVE_EDGE_WORLD = (850.0, 650.0, 0.0)
GAMEPLAY_OUTSIDE_WORLD = LAYOUT[13]
GAMEPLAY_RANGE_RADIUS_WORLD = 100.0
GAMEPLAY_RANGE_PROBE_WORLD = (LAYOUT[11][0], LAYOUT[11][1] + GAMEPLAY_RANGE_RADIUS_WORLD, 0.0)
GAMEPLAY_OBJECT_PROBE_RADIUS_PX = 4


@pytest.fixture(scope="module", autouse=True)
def report_objects():
    yield
    print("\nPHASE3_NATIVE_RESULTS " + json.dumps(RESULTS, indent=2))


@pytest.fixture(params=RENDERERS)
def renderer(request):
    return request.param


def object_record(objectid, type_crc, position, owner=0):
    """A real 0x44C record with every verified Selected Object mini."""
    record = fx.modern_object_record(objectid, type_crc, position, (0, 0, 0))
    tree, node = kernel.import_kernel_module("ted_templates").parse_record(record)
    minis = kernel._modules().objects._transform_minis(node)
    payload = b"".join(fx.mini(m.mini_id, bytes(m.payload)) for m in minis)
    extra = (fx.mini(2, struct.pack("<I", owner)) + fx.mini(3, struct.pack("<f", 1.0))
             + fx.mini(0x0B, b"\0") + fx.mini(0x28, b"\1")
             + fx.mini(0x29, b"\0") + fx.mini(0x34, b"\0"))
    return fx.chunk(0x44C,
        fx.chunk(0x454, fx.mini(0, b"\0"*8) + fx.mini(1, b"\0"*8))
        + fx.chunk(0x459, fx.chunk(0x4B0, payload+extra), container_bit=True), container_bit=True)


@pytest.fixture
def object_map(tmp_path):
    crc = kernel.import_kernel_module("crc").eaw_crc32(TYPE)
    records = [object_record(oid, crc, position, OWNERS.get(oid, 0)) for oid, position in LAYOUT.items()]
    cells = [0]*(SIZE*SIZE)
    raw = fx.land_map(*records, grid=fx.height_grid(SIZE, SIZE, cells=cells,
        layers=fx.layer_list(fx.retail_like_names())), extra_terrain=fx.passability_chunk([1]*(SIZE*SIZE)))
    path = tmp_path/"native-objects.ted"
    path.write_bytes(raw)
    return path


@pytest.fixture
def object_window(make_window, renderer, game_root, object_map):
    """A Modern window on the object map, game data loaded, Objects active."""
    return open_object_window(make_window, renderer, game_root, object_map, set(LAYOUT))


def open_object_window(make_window, renderer, game_root, path, ids):
    from tededit.ui import main_window
    # make_window only names the game for Direct3D9; OpenGL needs the type
    # names and templates too.
    main_window.QSettings("tededit", "tededit").setValue("gameFolder", str(game_root))
    window = make_window(renderer)
    assert window.open_map(path)
    window.view_host.show_workspace("3d")
    assert wait_for(lambda: window.terrain_view is not None or window.renderer_failure)
    view = window.terrain_view
    if view is None:
        pytest.skip(f"{renderer} unavailable: {window.renderer_failure}")
    if renderer == "Direct3D9":
        from tededit.ui.d3d_view import D3DTerrainView
        if not isinstance(view, D3DTerrainView):
            pytest.skip("Direct3D9 unavailable: application selected OpenGL fallback")
        qualify_d3d_scene(window)
    else:
        if not hasattr(view, "context") or not wait_for(lambda: view.context() is not None, 3000):
            pytest.skip(f"OpenGL 3.3 context unavailable: {window.renderer_failure}")
        if not view.context().isValid():
            pytest.skip("OpenGL 3.3 context is invalid")
    assert wait_for(lambda: not [k for k in window._tasks if k[0] in ("names", "templates", "xml")], 120000)
    objects = window.controllers.objects
    assert objects.provider is not None
    assert switch(window, "modern") == (True, "")
    window.shell.hint.close_hint()
    window.shell.activate_entry("Objects")
    window.shell.hint.close_hint()
    view = window.terrain_view
    view.camera = EditorCamera((*CENTRE, 0), 80, 0, 1400)
    window.activateWindow(); view.setFocus(); QApplication.processEvents()
    assert presents_again(view), f"{renderer}: view did not present"
    if renderer == "Direct3D9":
        # Real model boxes, not the position fallback, so a click picks.
        assert wait_for(lambda: view._objects is not None and all(
            np.any(box[1] > 0) for box in view._objects.object_boxes(ids).values())
            and len(view._objects.object_boxes(ids)) == len(ids), 60000)
    choice = next((c for c in objects.provider.choices() if c.name.upper() == TYPE.upper()), None)
    assert choice is not None, f"{TYPE} is not a placement choice"
    objects.set("placement_type", choice)
    return window, view


def send(view, kind, point, button, buttons, modifiers=Qt.NoModifier):
    point = QPointF(point)
    QApplication.sendEvent(view, QMouseEvent(kind, point, QPointF(view.mapToGlobal(point.toPoint())),
                                             button, buttons, modifiers))


def click(view, point, modifiers=Qt.NoModifier):
    send(view, QEvent.MouseButtonPress, point, L, L, modifiers)
    send(view, QEvent.MouseButtonRelease, point, L, N, modifiers)
    QApplication.processEvents()


def drag(view, start, end, steps=6, modifiers=Qt.NoModifier, hold=None):
    send(view, QEvent.MouseButtonPress, start, L, L, modifiers)
    for i in range(1, steps+1):
        point = QPointF(start) + (QPointF(end) - QPointF(start))*i/steps
        send(view, QEvent.MouseMove, point, N, L, modifiers)
        QApplication.processEvents()
    if hold is not None:
        hold()
    send(view, QEvent.MouseButtonRelease, end, L, N, modifiers)
    QApplication.processEvents()


def hover(view, point):
    send(view, QEvent.MouseMove, point, N, N)
    QApplication.processEvents()


def mode(window, value):
    window.controllers.objects.set("mode", value)
    window.shell.hint.close_hint()
    QApplication.processEvents()


def selection(window):
    return set(window.controllers.session.selection)


def position(doc, oid):
    return next(o.position for o in doc.objects if o.objectid == oid)


def empty_ground(view, *avoid):
    """A viewport pixel on terrain, clear of every object."""
    for dy in (-200, 200, -260, 260):
        point = view.rect().center() + QPoint(0, dy)
        if view.pick_object_at(QPointF(point)) is None and view.pick_ground(QPointF(point)) is not None:
            return point
    pytest.fail("no empty ground pixel")


def test_click_selects_and_ctrl_toggles(object_window):
    window, view = object_window
    doc = window.document
    before = map_bytes(doc), doc.history.labels
    a, b = pixel_for(view, LAYOUT[11]), pixel_for(view, LAYOUT[12])
    assert view.pick_object_at(QPointF(a)) == 11 and view.pick_object_at(QPointF(b)) == 12
    click(view, a)
    assert selection(window) == {11}
    click(view, b, Qt.ControlModifier)
    assert selection(window) == {11, 12}
    click(view, a, Qt.ControlModifier)
    assert selection(window) == {12}
    assert (map_bytes(doc), doc.history.labels) == before


def test_drag_moves_as_one_entry(object_window):
    window, view = object_window
    doc = window.document
    before, labels = map_bytes(doc), doc.history.labels
    start = pixel_for(view, LAYOUT[11])
    click(view, start)
    drag(view, start, start + QPoint(0, 60))
    moved = position(doc, 11)
    assert math.dist(moved[:2], LAYOUT[11][:2]) > 20
    assert position(doc, 12) == pytest.approx(LAYOUT[12])
    assert len(doc.history.labels) == len(labels)+1 and map_bytes(doc) != before
    assert doc.undo() and map_bytes(doc) == before and doc.history.labels == labels
    assert position(doc, 11) == pytest.approx(LAYOUT[11])


def marquee_rect(view):
    """A drag from empty ground below A to above-right of B. The router
    selects by each object's projected base, and a model box never reaches
    below its base on screen, so the start never picks an object."""
    a, b, c = (pixel_for(view, LAYOUT[oid]) for oid in (11, 12, 13))
    margin = 40
    start = next((QPoint(a.x()-margin, a.y()+d) for d in range(20, 320, 20)
                  if view.pick_object_at(QPointF(QPoint(a.x()-margin, a.y()+d))) is None), None)
    assert start is not None, "no empty ground below A"
    end = QPoint(b.x()+margin, min(a.y(), b.y())-15)
    assert end.x() < c.x()-20, "C must stay outside the marquee"
    return start, end


def test_marquee_selects_exactly_the_visible_cluster(object_window):
    window, view = object_window
    doc = window.document
    before = map_bytes(doc), doc.history.labels
    top_left, bottom_right = marquee_rect(view)
    drag(view, top_left, bottom_right)
    assert selection(window) == {11, 12}
    # The faction filter hides B: the same rectangle selects only A.
    window.controllers.objects.select(())
    window.controllers.view.set("faction_filter", frozenset({0}))
    assert wait_for(lambda: 12 in view.hidden_objects)
    drag(view, top_left, bottom_right)
    assert selection(window) == {11}
    window.controllers.view.set("faction_filter", frozenset())
    assert (map_bytes(doc), doc.history.labels) == before


def test_place_ghost_click_and_save_reopen(object_window, tmp_path):
    window, view = object_window
    doc = window.document
    before, labels = map_bytes(doc), doc.history.labels
    mode(window, "Place")
    point = empty_ground(view)
    hover(view, point)
    assert wait_for(lambda: view._object_overlays.ghost is not None)
    if window.settings.value("terrainRenderer") == "Direct3D9":
        view.request_frame(); assert presents_again(view)
        assert view.ghost_draws
    assert (map_bytes(doc), doc.history.labels) == (before, labels)
    ids = {o.objectid for o in doc.objects}
    click(view, point)
    new = [o for o in doc.objects if o.objectid not in ids]
    assert len(new) == 1 and len(doc.history.labels) == len(labels)+1
    target = tmp_path/"placed.ted"
    doc.save(target)
    reopened = MapDocument.from_bytes(target.read_bytes(), target)
    assert {o.objectid for o in reopened.objects} == ids | {new[0].objectid}
    assert {o.objectid: o.position for o in reopened.objects if o.objectid in ids} == pytest.approx(
        {oid: LAYOUT[oid] for oid in ids}) or all(
        position(reopened, oid) == pytest.approx(LAYOUT[oid]) for oid in ids)
    assert next(o for o in reopened.objects if o.objectid == new[0].objectid).type_crc == new[0].type_crc
    RESULTS.setdefault(window.settings.value("terrainRenderer"), {})["placed_saved"] = True


def test_place_at_view_centre_after_overhead(object_window):
    window, view = object_window
    doc = window.document
    labels = doc.history.labels
    QTest.keyClick(view, Qt.Key_D, Qt.ControlModifier)
    assert window.controllers.camera.get("mode") == "Overhead"
    QApplication.processEvents()
    ids = {o.objectid for o in doc.objects}
    assert window.command_dispatcher.dispatch("objects.place_at_centre"), window.statusBar().currentMessage()
    new = [o for o in doc.objects if o.objectid not in ids]
    assert len(new) == 1 and len(doc.history.labels) == len(labels)+1
    assert math.dist(new[0].position[:2], CENTRE) <= 20, new[0].position


@pytest.mark.native_timing
def test_scatter_hold_places_as_one_entry(object_window):
    window, view = object_window
    doc = window.document
    labels = doc.history.labels
    mode(window, "Scatter")
    window.controllers.objects.set("scatter_rate", 2.0)
    window.controllers.objects.set("scatter_radius", 60.0)
    point = empty_ground(view)
    count = len(doc.objects)
    started = perf_counter()
    send(view, QEvent.MouseButtonPress, point, L, L)
    wait_for(lambda: False, 2000)
    held = perf_counter()-started
    send(view, QEvent.MouseButtonRelease, point, L, N)
    QApplication.processEvents()
    placed = len(doc.objects)-count
    RESULTS.setdefault(window.settings.value("terrainRenderer"), {})["scatter_hold"] = dict(
        held_ms=round(held*1000), placed=placed)
    assert 4 <= placed <= 5, (placed, held)
    assert len(doc.history.labels) == len(labels)+1


def test_ruler_text_for_two_known_points(object_window):
    window, view = object_window
    doc = window.document
    before = map_bytes(doc), doc.history.labels
    mode(window, "Ruler")
    a, b = pixel_for(view, (CENTRE[0]-100, CENTRE[1]-150, 0)), pixel_for(view, (CENTRE[0]+100, CENTRE[1]-150, 0))
    start, end = view.pick_ground(QPointF(a)), view.pick_ground(QPointF(b))
    click(view, a); click(view, b)
    distance, planar = math.dist(start, end), math.dist(start[:2], end[:2])
    assert window.controllers.objects.ruler_text() == (
        f"Ruler: {distance:.2f} (2D {planar:.2f}) · {distance/20:.2f} cells")
    assert planar == pytest.approx(200, abs=8)
    assert (map_bytes(doc), doc.history.labels) == before


# --- Phase 6 M2: company members (lead-run; Direct3D9 draws the members) ---
COMPANY = "Rebel_Infantry_Squad"   # Company_Units SQUAD_REBEL_TROOPER (pass54 section 1)
COMPANY_ID, COMPANY_AT = 14, (650., 950., 0.)
MEMBER_SPAWN_BUDGET_MS = 150        # plan Decision 13: thread CPU at open on the real map


@pytest.fixture
def company_map(tmp_path):
    crc = kernel.import_kernel_module("crc").eaw_crc32
    records = [object_record(oid, crc(TYPE), position, OWNERS.get(oid, 0)) for oid, position in LAYOUT.items()]
    records.append(object_record(COMPANY_ID, crc(COMPANY), COMPANY_AT, 1))
    cells = [0]*(SIZE*SIZE)
    raw = fx.land_map(*records, grid=fx.height_grid(SIZE, SIZE, cells=cells,
        layers=fx.layer_list(fx.retail_like_names())), extra_terrain=fx.passability_chunk([1]*(SIZE*SIZE)))
    path = tmp_path/"native-company.ted"
    path.write_bytes(raw)
    return path


@pytest.fixture
def company_window(make_window, game_root, company_map):
    """The object map plus one company, on Direct3D9 (the members' renderer)."""
    if "Direct3D9" not in RENDERERS:
        pytest.skip("members are drawn by the Direct3D9 view only")
    return open_object_window(make_window, "Direct3D9", game_root, company_map, set(LAYOUT) | {COMPANY_ID})


def test_members_drawn_and_pickable(company_window):
    """The company's members spawn on the editor's rings and draw; the status
    names them; a pick on a member selects the company (G19) and Ctrl+click
    removes it; members are never ids of their own."""
    window, view = company_window
    doc = window.document
    before = map_bytes(doc), doc.history.labels
    scene = view._objects
    assert wait_for(lambda: scene.members.get(COMPANY_ID), 60000), scene.status
    members = scene.members[COMPANY_ID]
    assert view.member_anchors() == [(COMPANY_ID, m.position) for m in members]
    assert any(line == f"{len(members)} members of 1 companies" for line in scene.status), scene.status
    assert not [line for line in scene.status if line.startswith(f"{COMPANY_ID} ")], scene.status
    assert presents_again(view)
    # The member farthest from the company's own box: the pick reaches a member, not the company.
    member = max(members, key=lambda m: math.dist(m.position[:2], COMPANY_AT[:2]))
    at_member = pixel_for(view, member.position)
    assert view.pick_object_at(QPointF(at_member)) == COMPANY_ID
    click(view, at_member)
    assert selection(window) == {COMPANY_ID}
    click(view, at_member, Qt.ControlModifier)
    assert selection(window) == set()
    assert {o.objectid for o in doc.objects} == set(LAYOUT) | {COMPANY_ID}
    assert (map_bytes(doc), doc.history.labels) == before
    RESULTS.setdefault("Direct3D9", {})["members"] = dict(
        company=COMPANY, members=len(members), frames=sorted({m.frame for m in members}),
        ring=[round(math.dist(m.position[:2], COMPANY_AT[:2]), 2) for m in members])


@pytest.mark.native_timing
def test_member_spawn_budget_on_real_map(make_window, game_root, tmp_path):
    """Spawning every company's members on the real map costs at most
    MEMBER_SPAWN_BUDGET_MS of GUI-thread CPU (plan Decision 13); the
    counts and the time are recorded."""
    from tededit.ui import main_window
    from tededit.ui.d3d_view import D3DTerrainView
    if "Direct3D9" not in RENDERERS:
        pytest.skip("members are drawn by the Direct3D9 view only")
    main_window.QSettings("tededit", "tededit").setValue("gameFolder", str(game_root))
    window, view, opened = real_window(make_window, "Direct3D9", tmp_path)
    window.thumbnail_manager.stop()
    if not isinstance(view, D3DTerrainView):
        pytest.skip("Direct3D9 unavailable: application selected OpenGL fallback")
    qualify_d3d_scene(window)
    scene = view._objects
    assert wait_for(lambda: scene is not None and scene.pending == 0, 120000)
    rate = _cycles_per_ms()
    companies = {oid for oid, obj in scene._objects.items() if oid >= 0 and scene._is_company(obj)}
    cycles, started = _thread_cycles(), perf_counter()
    scene._rebuild_members()
    wall, cpu = (perf_counter()-started)*1000, (_thread_cycles()-cycles)/rate
    members = sum(len(m) for m in scene.members.values())
    RESULTS.setdefault("Direct3D9", {})["member_spawn"] = dict(
        open_map_ms=round(opened), companies=len(companies), spawned=len(scene.members), members=members,
        reports=len([line for lines in scene._member_reports.values() for line in lines]),
        spawn_wall_ms=round(wall, 1), spawn_cpu_ms=round(cpu, 1))
    assert cpu <= MEMBER_SPAWN_BUDGET_MS, RESULTS["Direct3D9"]["member_spawn"]


def frame_image(window, view):
    """The 3D view's pixels: OpenGL's framebuffer, or the screen for D3D9."""
    view.request_frame(); assert presents_again(view)
    if window.settings.value("terrainRenderer") == "OpenGL":
        image = view.grabFramebuffer()
        ratio = view.devicePixelRatioF()
    else:
        image = screen_image(view)
        ratio = image.width()/max(1, view.width())
    image = image.convertToFormat(QImage.Format_RGBA8888)
    pixels = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine()//4, 4)
    return pixels[:, :image.width(), :3].astype(int), ratio


def near(pixels, ratio, point, radius, predicate):
    x, y = round(point.x()*ratio), round(point.y()*ratio)
    r = round(radius*ratio)
    patch = pixels[max(0, y-r):y+r+1, max(0, x-r):x+r+1]
    return int(predicate(patch).sum())


def yellow(p):
    return (p[..., 0] > 180) & (p[..., 1] > 180) & (p[..., 2] < 90)


SPLINE_POINTS_WORLD = ((350.0, 800.0, 2.0), (500.0, 800.0, 2.0), (650.0, 800.0, 2.0),
                       (800.0, 800.0, 2.0), (950.0, 800.0, 2.0))
SPLINE_CURVE_SAMPLE_WORLD = (575.0, 800.0, 2.0)
SPLINE_ACTIVE_POINT_INDEX = 2
SPLINE_PROBE_RADIUS_PX = 5
SPLINE_MIN_WHITE_CHANNEL = 245
SPLINE_MIN_CORE_CONTRAST_RGB_LEVELS = 20
SPLINE_OUTLINE_TOLERANCE_RGB_LEVELS = 4
SPLINE_AMBER_RGB = np.array([255, 176, 32])
MARQUEE_PROBE_RADIUS_PX = 2
PLACEMENT_MARKER_PROBE_RADIUS_PX = 14
PLACEMENT_MARKER_MIN_CHANNEL = round(ALPHA_MAX * MODERN_STYLE.ghost_opacity_ratio) - 1
SPLINE_COLOUR_TOLERANCE = 5
DIM_VIEW_CAMERA = EditorCamera((650.0, 420.0, 0.0), 18.0, 0.0, 1250.0)
DIM_PLAYABLE_BOUNDS = ((280.0, 240.0), (1000.0, 990.0))
DIM_INSIDE_WORLD = (600.0, 540.0, 0.0)
DIM_OUTSIDE_WORLD = (190.0, 540.0, 0.0)
DIM_SKY_ROW = 10
DIM_COLOUR_TOLERANCE = 3
SELECTION_PROBE_RADIUS_PX = 2
SELECTION_ASSETS_TIMEOUT_MS = 60000
MAP_BOUNDS_CHUNK_ID = 0x103
PLAYABLE_MIN_MINI_ID = 0x05
PLAYABLE_MAX_MINI_ID = 0x06



def test_native_modern_spline_overlay_pixels(object_window: tuple[MainWindow, D3DTerrainView | Terrain3DView]) -> None:
    window, view = object_window
    assert window.shell.name == "modern"
    plain, _ratio = frame_image(window, view)
    spline = SplineOverlay(SPLINE_POINTS_WORLD, SPLINE_POINTS_WORLD, active_index=SPLINE_ACTIVE_POINT_INDEX)
    view.set_object_overlays(ObjectOverlays(spline=spline))
    marked, ratio = frame_image(window, view)
    curve = pixel_for(view, SPLINE_CURVE_SAMPLE_WORLD)
    active = pixel_for(view, SPLINE_POINTS_WORLD[SPLINE_ACTIVE_POINT_INDEX])
    assert near(marked, ratio, curve, SPLINE_PROBE_RADIUS_PX,
                lambda pixels: np.all(pixels >= SPLINE_MIN_WHITE_CHANNEL, axis=-1))
    curve_x_px: int = round(curve.x() * ratio)
    curve_y_px: int = round(curve.y() * ratio)
    radius_px: int = round(SPLINE_PROBE_RADIUS_PX * ratio)
    curve_rows: slice = slice(max(0, curve_y_px - radius_px), curve_y_px + radius_px + 1)
    curve_columns: slice = slice(max(0, curve_x_px - radius_px), curve_x_px + radius_px + 1)
    outline: QColor = QColor.fromRgba(MODERN_STYLE.outline_argb)
    outline_rgb: np.ndarray = np.array(outline.getRgb()[:3])
    outline_opacity: float = outline.alphaF()
    plain_curve: np.ndarray = plain[curve_rows, curve_columns]
    marked_curve: np.ndarray = marked[curve_rows, curve_columns]
    expected_outline: np.ndarray = (
        (1 - outline_opacity) * plain_curve + outline_opacity * outline_rgb
    )
    matches_outline: np.ndarray = np.all(
        abs(marked_curve - expected_outline) <= SPLINE_OUTLINE_TOLERANCE_RGB_LEVELS, axis=-1
    )
    darker_than_core: np.ndarray = np.all(
        marked_curve <= SPLINE_MIN_WHITE_CHANNEL - SPLINE_MIN_CORE_CONTRAST_RGB_LEVELS, axis=-1
    )
    assert (matches_outline & darker_than_core).any(), "No pixels near the curve match the expected outline blend"
    assert near(marked, ratio, active, SPLINE_PROBE_RADIUS_PX,
                lambda pixels: np.all(abs(pixels - SPLINE_AMBER_RGB) < SPLINE_COLOUR_TOLERANCE, axis=-1))


def test_native_outside_bounds_dims_terrain_without_dimming_sky(
    make_window: Callable[[str], MainWindow],  # noqa: F811
    renderer: str,
    game_root: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    lower, upper = DIM_PLAYABLE_BOUNDS
    bounds_minis: bytes = fx.mini(
        PLAYABLE_MIN_MINI_ID, struct.pack("<3f", *lower, 0.0)
    ) + fx.mini(PLAYABLE_MAX_MINI_ID, struct.pack("<3f", *upper, 0.0))
    extra_terrain: bytes = fx.chunk(
        MAP_BOUNDS_CHUNK_ID, bounds_minis
    ) + fx.passability_chunk([1] * (SIZE * SIZE))
    grid: bytes = fx.height_grid(
        SIZE, SIZE, layers=fx.layer_list(fx.retail_like_names())
    )
    map_path: Path = tmp_path / "outside-dim.ted"
    map_path.write_bytes(fx.land_map(grid=grid, extra_terrain=extra_terrain))
    window, view = open_object_window(make_window, renderer, game_root, map_path, set())
    assert window.document.playable_bounds() == DIM_PLAYABLE_BOUNDS
    view.camera = DIM_VIEW_CAMERA
    view.set_show_objects(False)
    plain, ratio = frame_image(window, view)
    assert window.controllers.view.set(OUTSIDE_DIM_SETTING, True)
    dimmed, _ratio = frame_image(window, view)
    outside: QPoint = pixel_for(view, DIM_OUTSIDE_WORLD)
    inside: QPoint = pixel_for(view, DIM_INSIDE_WORLD)
    width, height = view.view_size()
    sky_ray = view_ray(
        view.effective_camera, width, height, width / 2, DIM_SKY_ROW / ratio
    )
    assert sky_ray is not None
    assert pick_terrain(HeightfieldGeometry(window.model.heights), *sky_ray) is None
    outside_pixel = (round(outside.y() * ratio), round(outside.x() * ratio))
    inside_pixel = (round(inside.y() * ratio), round(inside.x() * ratio))
    assert plain[outside_pixel].max() > SPLINE_MIN_CORE_CONTRAST_RGB_LEVELS
    np.testing.assert_allclose(
        dimmed[outside_pixel],
        plain[outside_pixel] * (1 - MODERN_STYLE.outside_dim_ratio),
        atol=DIM_COLOUR_TOLERANCE,
    )
    np.testing.assert_array_equal(dimmed[inside_pixel], plain[inside_pixel])
    np.testing.assert_array_equal(dimmed[DIM_SKY_ROW], plain[DIM_SKY_ROW])


def _opengl_selection_ring_probe(view: Terrain3DView, selected: ObjectInfo) -> QPoint:
    assets: ObjectAssets | None = view._selection_assets
    assert assets is not None, "OpenGL selection assets did not load"
    object_type: ObjectType | None = assets.types.get(selected.type_crc)
    assert object_type is not None, f"Missing object type for {selected.objectid}"
    model: AloModel | None = assets.models.get(model_key(object_type))
    assert model is not None, f"Missing model for {object_type.name}"
    bounds: tuple[np.ndarray, np.ndarray] | None = model_box(model)
    assert bounds is not None, f"Expected model bounds for {object_type.name}"
    placement: np.ndarray = object_matrix(selected.position, selected.rotation, object_type.scale)
    centre, extents = object_box(bounds, placement)
    radius_world: float = float(selection_size(extents, object_type.select_box)) * HALF_RATIO
    return pixel_for(view, (centre[0] + radius_world, centre[1], OUTLINE_LIFT))


def _is_amber(pixels: np.ndarray) -> np.ndarray:
    return (np.abs(pixels - SPLINE_AMBER_RGB) <= SPLINE_COLOUR_TOLERANCE).all(axis=-1)


def test_native_bounds_marks_and_range_rings(
    object_window: tuple[MainWindow, D3DTerrainView | Terrain3DView],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, view = object_window
    plain, ratio = frame_image(window, view)
    for obj in window.document.objects:
        window._range_radii[window._range_key(obj.type_crc)] = GAMEPLAY_RANGE_RADIUS_WORLD
    if isinstance(view, D3DTerrainView):
        assets: ObjectAssets | None = view._object_assets
        assert assets is not None
        for type_crc in {obj.type_crc for obj in window.document.objects}:
            object_type: ObjectType | None = assets.types.get(type_crc)
            assert object_type is not None, f"Missing object type {type_crc} for the range ring"
            monkeypatch.setitem(assets.types, type_crc, replace(object_type, range_radius=GAMEPLAY_RANGE_RADIUS_WORLD))
    assert window.controllers.view.set("ranges_visible", True)
    view.set_feature_overlays(FeatureOverlays(bounds=BoundsOverlay(
        GAMEPLAY_DRAFT_BOUNDS, GAMEPLAY_DRAFT_BOUNDS, "right", (GAMEPLAY_OUTSIDE_WORLD[:2],),
    )))
    rings = view._range_rings() if isinstance(view, D3DTerrainView) else view._range_rings
    assert (LAYOUT[11], GAMEPLAY_RANGE_RADIUS_WORLD) in rings
    marked, _ratio = frame_image(window, view)
    red: np.ndarray = np.asarray(QColor.fromRgba(MODERN_STYLE.error_argb).getRgb()[:-1])
    white: np.ndarray = np.asarray(QColor.fromRgba(MODERN_STYLE.neutral_argb).getRgb()[:-1])
    for probe, rgb in (
        (GAMEPLAY_DRAFT_EDGE_WORLD, white), (GAMEPLAY_ACTIVE_EDGE_WORLD, SPLINE_AMBER_RGB),
        (GAMEPLAY_OUTSIDE_WORLD, red), (GAMEPLAY_RANGE_PROBE_WORLD, white),
    ):
        point: QPoint = pixel_for(view, probe)

        def matches(pixels: np.ndarray) -> np.ndarray:
            return (np.abs(pixels - rgb) <= SPLINE_COLOUR_TOLERANCE).all(axis=-1)

        assert near(marked, ratio, point, GAMEPLAY_OBJECT_PROBE_RADIUS_PX, matches) > near(
            plain, ratio, point, GAMEPLAY_OBJECT_PROBE_RADIUS_PX, matches,
        )


def test_native_object_overlay_pixels(
    object_window: tuple[MainWindow, D3DTerrainView | Terrain3DView],
) -> None:
    window, view = object_window
    renderer = window.settings.value("terrainRenderer")
    doc = window.document
    before = map_bytes(doc), doc.history.labels
    top_left, bottom_right = marquee_rect(view)
    plain, ratio = frame_image(window, view)
    # Marquee: hold the drag open and read the frame.
    send(view, QEvent.MouseButtonPress, top_left, L, L)
    for i in range(1, 7):
        send(view, QEvent.MouseMove, QPointF(top_left)+(QPointF(bottom_right)-QPointF(top_left))*i/6, N, L)
        QApplication.processEvents()
    assert view._object_overlays.marquee is not None
    marked, _ = frame_image(window, view)
    send(view, QEvent.MouseButtonRelease, bottom_right, L, N)
    QApplication.processEvents()
    results = RESULTS.setdefault(renderer, {})
    edge = QPoint(round((top_left.x() + bottom_right.x()) * HALF_RATIO), bottom_right.y())
    results["frame_mean_rgb"] = [round(float(v), 1) for v in plain.mean(axis=(0, 1))]
    results["marquee_edge_pixels"] = near(marked, ratio, edge, MARQUEE_PROBE_RADIUS_PX, _is_amber)
    assert results["marquee_edge_pixels"] > 0, results
    assert near(plain, ratio, edge, MARQUEE_PROBE_RADIUS_PX, _is_amber) == 0
    if isinstance(view, Terrain3DView):
        assert selection(window) == {11, 12}
        assert wait_for(lambda: view._selection_assets is not None, SELECTION_ASSETS_TIMEOUT_MS)
        selected_object: ObjectInfo = next(
            entry for entry in window.model.objects if entry.objectid == 11
        )
        ring_edge: QPoint = _opengl_selection_ring_probe(view, selected_object)
        selected, _ = frame_image(window, view)
        results["selection_pixels"] = near(selected, ratio, ring_edge, SELECTION_PROBE_RADIUS_PX, _is_amber)
        assert results["selection_pixels"] > 0
        assert near(plain, ratio, ring_edge, SELECTION_PROBE_RADIUS_PX, _is_amber) == 0
    # Ghost: Place mode hover.
    mode(window, "Place")
    point = empty_ground(view)
    before_ghost, _ = frame_image(window, view)
    hover(view, point)
    assert wait_for(lambda: view._object_overlays.ghost is not None)
    ghosted, _ = frame_image(window, view)
    if renderer == "Direct3D9":
        results["ghost_draws"] = len(view.ghost_draws)
        assert view.ghost_draws
    else:
        ghost: QPoint = pixel_for(view, view._object_overlays.ghost[1])
        is_pale: np.ndarray = (ghosted >= PLACEMENT_MARKER_MIN_CHANNEL).all(axis=-1)
        is_brighter: np.ndarray = (ghosted > before_ghost).any(axis=-1)
        marker_pixels: np.ndarray = is_pale & is_brighter
        results["ghost_marker_pixels"] = near(marker_pixels, ratio, ghost, PLACEMENT_MARKER_PROBE_RADIUS_PX, np.asarray)
        assert results["ghost_marker_pixels"] > 0
    mode(window, "Select")
    assert (map_bytes(doc), doc.history.labels) == before


def test_overlay_placement_with_browser_expanded(object_window):
    window, view = object_window
    shell = window.shell
    shell.browser.set_collapsed(False)
    assert wait_for(lambda: shell.browser.view.isVisible())
    for index in range(3):
        window.controllers.objects.report("warning", f"Native warning {index+1}")
    QApplication.processEvents()
    assert_overlay_pixels(window, view)


def real_map():
    path = os.environ.get("TEDEDIT_REAL_MAP")
    if not path or not Path(path).is_file():
        pytest.skip("Set TEDEDIT_REAL_MAP to the real approximately 5 MB land map for this gate")
    return Path(path)


def real_window(make_window, renderer, tmp_path):
    from shutil import copyfile
    path = tmp_path/"real.ted"
    copyfile(real_map(), path)
    window = make_window(renderer)
    started = perf_counter()
    assert window.open_map(path)
    opened = (perf_counter()-started)*1000
    window.view_host.show_workspace("3d")
    assert wait_for(lambda: window.terrain_view is not None or window.renderer_failure, 60000)
    if window.terrain_view is None:
        pytest.skip(f"{renderer} unavailable: {window.renderer_failure}")
    assert wait_for(lambda: not [k for k in window._tasks if k[0] in ("names", "templates", "xml")], 180000)
    assert switch(window, "modern") == (True, "")
    window.shell.hint.close_hint()
    window.shell.activate_entry("Objects"); window.shell.hint.close_hint()
    window.shell.browser.set_collapsed(False)
    assert presents_again(window.terrain_view)
    return window, window.terrain_view, opened


THUMBNAIL_GUI_WORK = {
    "tededit.thumbnails.manager.ThumbnailManager": ("accept_fingerprints", "_accept_next", "_next", "_spawn",
        "_send_job", "_read_stdout", "_poll_output", "_consume", "_publish", "_read_stderr", "_finished",
        "_process_error", "_timed_out", "_worker_failed", "_failure", "save_failures", "_save_failures_later",
        "prioritize"),
    "tededit.ui.asset_browser.AssetBrowser": ("card_ready", "card_failed", "progress_changed",
        "_scheduled_flush", "flush", "_send_priority"),
    "tededit.ui.asset_browser.AssetModel": ("load_image", "update_card"),
}

# The kernel entry points an object edit waits on (shared with the Qt-free
# preview guards).
from preview_guard import KERNEL_WORK  # noqa: E402


def _thread_cycles(_api=[]):
    # PyDLL keeps the GIL across the call: a windll call would release it and
    # add the very GIL waits this measurement leaves out.
    import ctypes
    if not _api:
        kernel32 = ctypes.PyDLL("kernel32")
        kernel32.GetCurrentThread.restype = ctypes.c_void_p
        kernel32.QueryThreadCycleTime.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
        _api.extend((kernel32.GetCurrentThread, kernel32.QueryThreadCycleTime))
    current, query = _api
    count = ctypes.c_uint64()
    query(current(), ctypes.byref(count))
    return count.value


@cache
def _cycles_per_ms() -> float:
    # Windows' thread_time() counts in 15.6 ms scheduler ticks. Take the fastest
    # cycle rate across busy waits because preemption lowers the observed rate.
    rates: list[float] = []
    for _ in range(CPU_CALIBRATION_WINDOWS):
        cycles: int = _thread_cycles()
        started_seconds: float = perf_counter()
        while perf_counter() < started_seconds + CPU_CALIBRATION_WINDOW_SECONDS:
            pass
        elapsed_ms: float = (perf_counter() - started_seconds) * MILLISECONDS_PER_SECOND
        rates.append((_thread_cycles() - cycles) / elapsed_ms)
    return max(rates)


@cache
def cpu_ms() -> Callable[[], float]:
    """A thread-CPU clock in ms for the GUI thread."""
    rate: float = _cycles_per_ms()
    return lambda: _thread_cycles() / rate


def outermost_spans(monkeypatch, targets):
    """Patch each named callable to record (name, wall ms, start, thread CPU
    ms) for its outermost
    GUI-thread call; nested calls among the targets are counted once, by the
    outer one. Background-task calls are not GUI time and are skipped."""
    import functools
    import importlib
    import threading
    spans, depth, rate = [], [0], _cycles_per_ms()
    for path, names in targets.items():
        try:
            owner, label = importlib.import_module(path), path.rpartition(".")[2]
        except ImportError:
            module, _, label = path.rpartition(".")
            owner = getattr(importlib.import_module(module), label)
        for name in names:
            original = getattr(owner, name, None)
            if original is None:
                continue
            @functools.wraps(original)
            def timed(*args, __original=original, __name=f"{label}.{name}", **kwargs):
                if threading.current_thread() is not threading.main_thread():
                    return __original(*args, **kwargs)
                depth[0] += 1
                started, cycles = perf_counter(), _thread_cycles()
                try:
                    return __original(*args, **kwargs)
                finally:
                    depth[0] -= 1
                    if depth[0] == 0:
                        spans.append((__name, (perf_counter()-started)*1000, started,
                                      (_thread_cycles()-cycles)/rate))
            monkeypatch.setattr(owner, name, timed)
    return spans


def attribute_thumbnail_work(monkeypatch):
    """Time each outermost GUI-thread thumbnail call (manager slots, failure
    bookkeeping, browser handlers and lazy card images), as Phase 2
    attributed minimap work."""
    return outermost_spans(monkeypatch, THUMBNAIL_GUI_WORK)


@pytest.mark.native_timing
def test_real_map_thumbnail_heartbeat(make_window, renderer, game_root, tmp_path, monkeypatch):
    """With the thumbnail worker indexing and rendering on a cold cache, no
    GUI-thread thumbnail call does more than the Phase 2 16 ms attributable
    gate of work. A call's work is its thread CPU time: its wall time also
    holds GIL waits on other Python threads (the Direct3D9 view's particle
    stepping thread), so wall time is bounded at three frames, which still
    catches a call that blocks. The raw heartbeat (which includes the 3D
    view's own animated frames) and the time to the first 100 cards are
    recorded."""
    from PySide6.QtCore import QTimer
    from tededit.ui import main_window
    spans = attribute_thumbnail_work(monkeypatch)
    main_window.QSettings("tededit", "tededit").setValue("gameFolder", str(game_root))
    window, view, _ = real_window(make_window, renderer, tmp_path)
    # Let the expanded browser build its catalogue first: that one-off build
    # follows the game's types, not thumbnail work.
    browser = window.shell.browser
    assert wait_for(lambda: not browser._flush_scheduled and not browser._catalogue_dirty, 30000)
    QApplication.processEvents()
    spans.clear()
    manager = window.thumbnail_manager
    ready = []
    started = perf_counter()
    manager.card_ready.connect(lambda *args: ready.append(perf_counter()))
    gaps, last = [], [perf_counter()]
    heartbeat = QTimer(window); heartbeat.setInterval(5)
    def beat():
        now = perf_counter(); gaps.append((now-last[0])*1000); last[0] = now
    heartbeat.timeout.connect(beat); heartbeat.start()
    try:
        reached = wait_for(lambda: len(ready) >= 100, 600000)
    finally:
        heartbeat.stop()
    worst = sorted(spans, key=lambda span: -span[1])[:5]
    busiest = max(spans, key=lambda span: span[3], default=None)
    results = RESULTS.setdefault(renderer, {})
    results["thumbnails"] = dict(
        first_card_ms=round((ready[0]-started)*1000) if ready else None,
        first_100_ms=round((ready[99]-started)*1000) if reached else None, cards=len(ready),
        attributed_calls=len(spans), attributed_max_ms=round(worst[0][1], 1) if worst else 0,
        attributed_worst=[(span[0], round(span[1], 1), round(span[3], 1)) for span in worst],
        attributed_cpu_max_ms=round(busiest[3], 1) if busiest else 0,
        attributed_cpu_max_call=busiest[0] if busiest else None,
        heartbeat_max_ms=round(max(gaps, default=0), 1),
        heartbeat_p95_ms=round(percentile(gaps, .95), 1) if gaps else None)
    assert len(ready) >= 20, f"too few cards to measure: {results['thumbnails']}"
    assert busiest is None or busiest[3] <= 16, results["thumbnails"]
    assert not worst or worst[0][1] <= 50, results["thumbnails"]


@pytest.mark.native_timing
def test_native_object_edit_timings_full_catalogue(make_window, renderer, game_root, tmp_path, monkeypatch):
    """verification criteria's retained and new object timings on the real map and full
    catalogue, against verification criteria's baseline. The thumbnail worker is
    stopped first: its cold-cache GUI cost is measured by the heartbeat test
    and tracked as its own follow-up, and here it would charge every edit."""
    from tededit.ui import main_window
    kernel_spans = outermost_spans(monkeypatch, KERNEL_WORK)
    scatter_spans = outermost_spans(monkeypatch, {"tededit.controllers.objects.ObjectsController":
                                                  ("begin_scatter", "tick_scatter", "end_scatter")})
    main_window.QSettings("tededit", "tededit").setValue("gameFolder", str(game_root))
    window, view, opened = real_window(make_window, renderer, tmp_path)
    window.thumbnail_manager.stop()
    doc, objects = window.document, window.controllers.objects
    results = RESULTS.setdefault(renderer, {})
    results["open_map_ms"] = round(opened)

    def settle():
        assert wait_for(lambda: not [k for k in window._tasks if k[0] not in ("thumbnails", "thumbnail_sources")],
                        60000)

    def timed(action, runs):
        samples, in_kernel = [], []
        for i in range(runs):
            entries, mark = len(doc.history.labels), len(kernel_spans)
            started = perf_counter(); action(i); QApplication.processEvents()
            samples.append((perf_counter()-started)*1000)
            in_kernel.append(sum(span[1] for span in kernel_spans[mark:]))
            assert len(doc.history.labels) == entries+1, "each edit is one history entry"
            settle()
        gui = [total-kernel for total, kernel in zip(samples, in_kernel)]
        return dict(median=round(percentile(samples, .5)), p95=round(percentile(samples, .95)),
                    kernel_median=round(percentile(in_kernel, .5)), gui_median=round(percentile(gui, .5)))

    def pickable():
        candidates = [o for o in doc.objects if o.objectid not in view.hidden_objects]
        points = view.project(np.array([o.position for o in candidates], dtype=float))
        for o, (x, y) in zip(candidates, points):
            if x == x and 80 < x < view.width()-80 and 80 < y < view.height()-80:
                point = QPointF(float(x), float(y))
                if view.pick_object_at(point) == o.objectid:
                    return o.objectid, point
        pytest.fail("no pickable object in view")

    mode(window, "Select")
    def drag_3d(i):
        oid, point = pickable(); objects.select([oid]); sign = 1 if i % 2 == 0 else -1
        send(view, QEvent.MouseButtonPress, point, L, L)
        send(view, QEvent.MouseMove, point+QPointF(6*sign, 4*sign), N, L)
        send(view, QEvent.MouseButtonRelease, point+QPointF(9*sign, 6*sign), L, N)
    results["drag_3d_ms"] = timed(drag_3d, 7)

    mode(window, "Scatter"); objects.set("scatter_rate", 2.0)
    count, point = len(doc.objects), empty_ground(view)
    entries, busy_mark, kernel_mark = len(doc.history.labels), len(scatter_spans), len(kernel_spans)
    started = perf_counter()
    send(view, QEvent.MouseButtonPress, point, L, L)
    wait_for(lambda: False, 2000)
    send(view, QEvent.MouseButtonRelease, point, L, N); QApplication.processEvents()
    total = (perf_counter()-started)*1000
    placed = len(doc.objects)-count
    assert placed >= 1 and len(doc.history.labels) == entries+1
    # GUI time is the scatter handlers' own busy time (press, ticks, release
    # commit) less the kernel calls made inside them.
    busy = scatter_spans[busy_mark:]
    def inside(span):
        return any(outer[2] <= span[2] and span[2]+span[1]/1000 <= outer[2]+outer[1]/1000+1e-6
                   for outer in busy)
    busy_ms = sum(span[1] for span in busy)
    kernel_ms = sum(span[1] for span in kernel_spans[kernel_mark:] if inside(span))
    results["scatter"] = dict(placed=placed, total_ms=round(total), busy_ms=round(busy_ms),
                              kernel_ms=round(kernel_ms), gui_ms_per_object=round((busy_ms-kernel_ms)/placed),
                              release_overrun_ms_per_object=round((total-2000)/placed))
    settle()

    mode(window, "Select")
    ids = [o.objectid for o in doc.objects if o.objectid not in view.hidden_objects][:50]
    def multi_edit(i):
        objects.select(ids); assert objects.set_field("enable_level", (1, 2, 1)[i])
    results["multi_edit_ms"] = timed(multi_edit, 3)
    started = perf_counter(); doc.save(tmp_path/"timed.ted")
    results["multi_edit_save_ms"] = round((perf_counter()-started)*1000)
    reopened = MapDocument.from_bytes((tmp_path/"timed.ted").read_bytes(), tmp_path/"timed.ted")
    assert len(reopened.objects) == len(doc.objects)

    # Retained operations in the Legacy shell, as verification criteria measured them.
    # Clear the 50-object selection: a press on a selected marker drags the
    # whole selection, which is not the retained single-object drag.
    objects.select(())
    assert switch(window, "legacy") == (True, "")
    window.view_host.show_workspace("2d"); QApplication.processEvents()
    two_d = window.view; viewport = two_d.viewport()
    def drag_2d(i):
        marker = next(m for m in two_d.markers if m.isVisible()
                      and 60 < two_d.mapFromScene(m.pos()).x() < viewport.width()-60
                      and 60 < two_d.mapFromScene(m.pos()).y() < viewport.height()-60)
        point = QPointF(two_d.mapFromScene(marker.pos())); sign = 1 if i % 2 == 0 else -1
        send(viewport, QEvent.MouseButtonPress, point, L, L)
        send(viewport, QEvent.MouseMove, point+QPointF(3*sign, 2*sign), N, L)
        send(viewport, QEvent.MouseButtonRelease, point+QPointF(24*sign, 16*sign), L, N)
    results["drag_2d_ms"] = timed(drag_2d, 7)
    heading_id = doc.objects[5].objectid
    def heading(i):
        objects.select([heading_id]); assert objects.set_field("angle_z", (45., 90.)[i % 2])
    results["heading_ms"] = timed(heading, 5)
    started = perf_counter(); doc.save(tmp_path/"timed-retained.ted")
    results["save_ms"] = round((perf_counter()-started)*1000)

    def retained(value, baseline):
        return not (value > baseline*1.2 and value > baseline+50)
    results["gates"] = gates = {
        "drag_2d": retained(results["drag_2d_ms"]["median"], 2526),
        "heading": retained(results["heading_ms"]["gui_median"], 849),
        "save": results["save_ms"] <= 4176,
        "drag_3d": results["drag_3d_ms"]["median"] <= 2576,
        "multi_edit_save": results["multi_edit_save_ms"] <= 4176,
        "scatter": results["scatter"]["gui_ms_per_object"] <= 100,
        "multi_edit": results["multi_edit_ms"]["gui_median"] <= 1500}
    # Scatter, the multi-edit and the heading edit mostly wait on the kernel
    # (per-object populate, plan_ops re-walks, one apply_edits call), whose
    # cost moves with the format kernel source: the baseline commit the reference revision itself
    # takes about 1070 ms per heading edit on the current kernel, against the
    # 849 ms recorded on an older one. Those rows gate their GUI share, the
    # time outside tededit.kernel's entry points, so a TED-Edit regression
    # still fails; totals and kernel shares are recorded beside them
    # (spike record, Phase 3 native results).
    assert all(gates.values()), results


# perf/object-edits: every object edit's shared cost, against the pre-change
# paths restored in the same run.
EDIT_RUNS = 7
EDIT_RATIO = 0.75     # the current median at most this share of the pre-change one


def pre_change_paths(patch):
    """Restore, on ``patch`` (a MonkeyPatch context), the paths
    perf/object-edits replaced: staging through ted_edit.apply_edits, no
    freeze on publishing a parse, a kernel behaviour read (fresh object
    index) per call, a world-height grid per terrain-following point, a
    water decode per record change and a full Objects-dock refilter."""
    from dataclasses import replace
    from tededit import collector, fields
    from tededit.controllers.terrain import WaterController
    from tededit.ui.docks import ObjectsDock
    edit = kernel.import_kernel_module("ted_edit")
    patch.setattr(kernel, "_apply_object_edits",
                  lambda before, tree, edits, kind: (edit.apply_edits(before, edits, kind=kind)[0], None))
    patch.setattr(collector, "retain", lambda: None)
    readers = {"marker_hint": "ted_marker_hints", "starting_object": "ted_build_pads"}
    patch.setattr(MapDocument, "_behaviour_read", lambda doc, name, objectid: getattr(
        kernel.import_kernel_module(readers[name]), name)(fields.view(doc).ted, objectid))
    patch.setattr(kernel, "_current_height_grid", lambda grid, heights, scale: replace(
        grid, heights=tuple(float(v)*scale for v in heights.ravel())))
    capture = WaterController._capture_records
    def decode_always(self):
        self._record_signature = None
        capture(self)
    patch.setattr(WaterController, "_capture_records", decode_always)
    refilter = ObjectsDock._filter_some_rows
    patch.setattr(ObjectsDock, "_filter_some_rows",
                  lambda self, rows: refilter(self, range(self.table.rowCount())))


@pytest.mark.native_timing
def test_native_object_edit_cost_on_real_map(make_window, game_root, tmp_path, monkeypatch):
    """A move of 77 objects, a placement of 14, a delete of 20 and a 1-field
    edit on the real map in Modern's 3D view: each edit's GUI-thread CPU with
    the layouts and the window's repaint (the 3D frame reported apart),
    against the same edit through the pre-change paths in the same run.
    Runs alternate (current, pre-change), each after quiet(window) and an
    untimed warm-up of both; every edit is undone untimed. The staging is
    reported as a span. Each current median is at most EDIT_RATIO of its
    pre-change median."""
    from test_native_phase7 import quiet, settle_ui
    from test_native_tools import tools_window
    window, view = tools_window(make_window, "Direct3D9", game_root, tmp_path)
    doc, objects = window.document, window.controllers.objects
    provider = objects.provider
    assert provider is not None and len(doc.objects) > 300
    spans = outermost_spans(monkeypatch, {"tededit.kernel": ("stage_object_operations",)})
    clock = cpu_ms()
    ids = [o.objectid for o in doc.objects if o.objectid not in view.hidden_objects]
    moved, deleted, field_id = ids[:77], ids[200:220], ids[5]
    choice = next(c for c in provider.choices() if provider.enabled(c) and c.source != "map")
    x0, y0 = doc.object(ids[100]).position[:2]
    points = [(x0 + 30 + 25 * (k % 7), y0 + 30 + 25 * (k // 7)) for k in range(14)]
    kinds = {
        "move_77": (moved, lambda i: doc.move_objects({oid: (doc.object(oid).position[0] + (1, -1)[i % 2],
                                                             doc.object(oid).position[1]) for oid in moved})),
        "place_14": (moved, lambda i: doc.place_objects(provider, choice, points)),
        "delete_20": (moved, lambda i: doc.delete_objects(deleted)),
        # Always a change: each edit is undone, so the health is the map's.
        "field_1": ([field_id], lambda i: doc.set_object_fields(
            [field_id], "health", 50. if doc.field_values([field_id], "health") != 50. else 75.)),
    }

    def timed(selected, action, i):
        objects.select(selected)
        quiet(window)
        entries, mark = len(doc.history.labels), len(spans)
        started = clock()
        action(i)
        settle_ui(window, view, frame=False)   # the views' layout and repaint
        done = clock()
        view.render()                          # the 3D frame: object instances and present
        frame = clock() - done
        assert len(doc.history.labels) == entries + 1
        staging = sum(span[3] for span in spans[mark:])
        QApplication.processEvents()
        window.undo()
        return done - started, staging, frame

    results = RESULTS.setdefault("object_edit_cost", {})
    for name, (selected, action) in kinds.items():
        series = {"current": [], "pre_change": []}
        for i in range(EDIT_RUNS + 1):
            for label in ("current", "pre_change"):
                with monkeypatch.context() as patch:
                    if label == "pre_change":
                        pre_change_paths(patch)
                    sample = timed(selected, action, i)
                if i:                          # run 0 is the untimed warm-up of each
                    series[label].append(sample)
        row = {}
        for label, samples in series.items():
            total = [s[0] for s in samples]
            row[label] = dict(median=round(percentile(total, .5), 1), cpu=[round(v, 1) for v in total],
                              staging=[round(s[1], 1) for s in samples], frame=[round(s[2], 1) for s in samples])
        row["ratio"] = round(row["current"]["median"] / row["pre_change"]["median"], 2)
        results[name] = row
        print(f"OBJECT_EDIT_COST {name} {json.dumps(row)}", flush=True)
    quiet(window)
    assert all(row["ratio"] <= EDIT_RATIO for row in results.values()), results
