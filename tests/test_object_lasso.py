"""Phase 8 M3 verification criteria: the object lasso, a Select shape beside the marquee
(X3, G34), in the shared router and drawn in 2D, D3D and GL."""
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QMouseEvent

from tededit.d3d import overlays
from tededit.shaping import inside_polygon
from tededit.ui.viewport_input import LASSO_POINTS, ObjectOverlays
from editing_helpers import app, object_map  # noqa: F401
from test_viewport_objects import ObjectSurface, rig, press, move, release  # noqa: F401
from test_ui_shells import make_window, fake_3d  # noqa: F401


def lasso(rig):
    rig[1].objects.set("select_shape", "Lasso")


def drag(rig, points, mods=Qt.NoModifier, *, finish=True):
    """Press at the first point, move along every edge in 5 px steps, and
    release at the last point."""
    press(rig, *points[0], mods)
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        steps = max(1, int(max(abs(x1 - x0), abs(y1 - y0)) / 5))
        for k in range(1, steps + 1):
            move(rig, x0 + (x1 - x0) * k / steps, y0 + (y1 - y0) * k / steps, mods)
    if finish:
        release(rig, *points[-1], mods)


def expected(doc, outline, visible=lambda oid: True):
    xy = np.array([o.position[:2] for o in doc.objects], dtype=float)
    hits = inside_polygon(list(outline), xy[:, 0], xy[:, 1])
    return [o.objectid for o, hit in zip(doc.objects, hits) if hit and visible(o.objectid)]


TRIANGLE = [(20, 40), (120, 40), (70, 100), (20, 40)]


@pytest.mark.parametrize("additive", [False, True])
def test_lasso_selects_inside_the_outline(rig, additive):
    doc, hub, surface, router = rig
    lasso(rig)
    hub.objects.select((16,))
    mods = Qt.ControlModifier if additive else Qt.NoModifier
    drag(rig, TRIANGLE, mods, finish=False)
    assert len(surface.overlays.lasso) >= 3 and surface.overlays.marquee is None
    outline = list(router._lasso)
    release(rig, *TRIANGLE[-1], mods)
    inside = expected(doc, outline)
    assert inside == [11, 12, 13, 14]
    assert hub.session.selection == tuple(([16] if additive else []) + inside)
    assert surface.overlays.lasso == () and not surface.captured
    assert not doc.history.labels


def test_lasso_self_intersecting_and_degenerate(rig):
    doc, hub, surface, router = rig
    lasso(rig)
    bowtie = [(20, 40), (150, 80), (150, 40), (20, 80), (20, 40)]
    drag(rig, bowtie, finish=False)
    outline = list(router._lasso)
    release(rig, *bowtie[-1])
    assert hub.session.selection == tuple(expected(doc, outline))
    for line in ([(30, 40), (80, 40)], [(30, 40), (130, 40), (30, 40)]):
        hub.objects.select((11,))
        drag(rig, line)
        assert hub.session.selection == ()
        assert hub.objects.lasso_polygon() is None
    # Two points only: one move past the press.
    hub.objects.select((11,))
    press(rig, 30, 40); move(rig, 80, 40); release(rig, 80, 40)
    assert hub.session.selection == () and hub.objects.lasso_polygon() is None


def test_lasso_release_outside_and_focus_loss(rig):
    doc, hub, surface, router = rig
    lasso(rig)
    drag(rig, [(20, 40), (120, 40), (120, 100)], finish=False)
    move(rig, -50, 100)
    outline = list(router._lasso)
    release(rig, -50, 100)
    assert outline[-1] == (0, 100)
    assert hub.session.selection == tuple(expected(doc, outline))
    assert surface.overlays.lasso == ()
    original = hub.session.selection
    drag(rig, TRIANGLE, finish=False)
    router.focus_out()
    assert hub.session.selection == original
    assert surface.overlays == ObjectOverlays() and not surface.captured


def test_shape_change_mid_drag_keeps_the_gesture(rig):
    doc, hub, surface, router = rig
    lasso(rig)
    drag(rig, TRIANGLE, finish=False)
    hub.objects.set("select_shape", "Marquee")
    outline = list(router._lasso)
    release(rig, *TRIANGLE[-1])
    assert hub.session.selection == tuple(expected(doc, outline))


def test_lasso_takes_company_members(rig):
    doc, hub, surface, router = rig
    lasso(rig)
    surface.members = ((15, (60, 55, 0)), (15, (65, 55, 0)))
    drag(rig, TRIANGLE)
    assert hub.session.selection.count(15) == 1
    assert 15 in hub.session.selection


def test_non_finite_projections_are_never_inside(rig, monkeypatch):
    doc, hub, surface, router = rig
    lasso(rig)
    ids = [o.objectid for o in doc.objects]

    def project(points):
        xy = np.asarray(points, dtype=float)[:, :2].copy()
        if len(xy) == len(ids):
            xy[ids.index(12)] = np.nan
        return xy

    monkeypatch.setattr(surface, "project", project)
    drag(rig, TRIANGLE)
    assert 12 not in hub.session.selection and 11 in hub.session.selection


def test_lasso_points_are_capped(rig):
    doc, hub, surface, router = rig
    lasso(rig)
    press(rig, 10, 10)
    for k in range(2000):
        move(rig, 10 + 5 * (k % 100), 10 + 5 * (k // 100))
    points = list(router._lasso)
    assert len(points) <= LASSO_POINTS and points[0] == (10, 10)
    release(rig, 10, 10)


def test_lasso_polygon_recorded_in_world(rig):
    doc, hub, surface, router = rig
    lasso(rig)
    drag(rig, TRIANGLE, finish=False)
    outline = list(router._lasso)
    release(rig, *TRIANGLE[-1])
    assert hub.objects.lasso_polygon() == tuple((float(x), float(y)) for x, y in outline)
    hub.session.set_document("map", object_map())
    assert hub.objects.lasso_polygon() is None


def test_lasso_draws_in_every_view(make_window, app, monkeypatch):
    from test_ui_objects_2d import event
    from test_d3d_overlays import overlay_scene, CAMERA
    from tededit.ui.terrain3d import Terrain3DView
    window = make_window()
    doc = object_map()
    window.show_document(doc)
    hub = window.controllers
    hub.session_controller.set("tool", "Select")
    window.view.fit()
    app.processEvents()
    hub.objects.set("select_shape", "Lasso")
    rig2d = (window, doc, hub, window.view)
    event(rig2d, QMouseEvent.Type.MouseButtonPress, 20, 40)
    for x, y in ((60, 40), (120, 40), (100, 70), (70, 100), (40, 70)):
        event(rig2d, QMouseEvent.Type.MouseMove, x, y)
    assert len(window.view._object_overlays.lasso) >= 3
    event(rig2d, QMouseEvent.Type.MouseButtonRelease, 20, 40)
    assert window.view._object_overlays.lasso == ()
    assert hub.session.selection
    # D3D: the closed outline, magenta, on the near plane.
    rows = overlays.lasso_lines(((0, 0), (10, 0), (10, 10)))
    assert len(rows) == 6
    assert rows[:, :2].tolist() == [[0, 0], [10, 0], [10, 0], [10, 10], [10, 10], [0, 0]]
    assert set(rows[:, 3].copy().view(np.uint32).tolist()) == {0xFFFF00FF}
    scene, renderer, _ = overlay_scene(monkeypatch)
    scene.set_object_overlays(ObjectOverlays(lasso=((10, 10), (100, 10), (50, 90))))
    scene.sync(CAMERA, 800, 600)
    assert len(scene.object_draws) == 1 and not scene._object_failures
    scene.clear()
    # GL: the same outline, closed.
    view = Terrain3DView()
    try:
        view.set_model(doc.to_model())
        captured = []
        monkeypatch.setattr(view, "_draw_object_lines", lambda vertices, mvp: captured.append(vertices.copy()))
        view.set_object_overlays(ObjectOverlays(lasso=((10, 10), (100, 10), (50, 90))))
        view._draw_object_overlays(view._mvp())
        assert len(captured[-1]) == 6 and np.all(captured[-1][:, 3:] == (1, 0, 1))
    finally:
        view.cleanup(); view.deleteLater(); app.processEvents()


def test_marquee_unchanged():
    assert ObjectOverlays().lasso == ()
