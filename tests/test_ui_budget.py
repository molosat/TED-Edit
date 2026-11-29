"""The budget readout in both shells (Phase 8 X6, Decision 11)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")

from tededit import budget
from editing_helpers import app, fake_3d, fake_provider, make_window, object_map  # noqa: F401
from test_mirror_strokes import stroke
from test_ui_interface_switch import switch


@pytest.fixture(params=["legacy", "modern"])
def shell(request):
    return request.param


@pytest.fixture
def budget_window(make_window, app, shell, monkeypatch):
    window = make_window()
    scheduled = []
    monkeypatch.setattr(window, "schedule_budget", lambda: scheduled.append(True))
    window.scheduled_budget = scheduled
    if shell == "modern":
        assert switch(window, app, "modern")[0]
    return window


def segment(window):
    if window.shell.name == "modern":
        status = window.shell.status
        assert status.toolTip() == ""          # the tooltip is the budget segment's, not the strip's (M6 minor)
        return status.segment("budget"), status.segment_tooltip("budget")
    return window.budget_status.text(), window.budget_status.toolTip()


def test_segment_in_both_shells(budget_window, app):
    window = budget_window
    window.update_budget()
    assert segment(window) == ("", "")
    doc = object_map()
    window.show_document(doc)
    assert window.scheduled_budget          # the idle update was asked for
    window.update_budget()                  # the idle callback
    shown = window.budget()
    assert shown.text.startswith("6 objects") and "? lights" in shown.text
    assert segment(window) == (shown.text, shown.tooltip)
    assert window.budget_status.text() == shown.text


def test_modern_budget_tooltip_covers_only_its_segment(make_window, app, monkeypatch):
    """M6 deferred minor: Modern's budget tooltip shows over the budget
    segment only, not over the whole status strip."""
    from PySide6.QtCore import QEvent, QPoint
    from PySide6.QtGui import QHelpEvent
    from PySide6.QtWidgets import QToolTip
    window = make_window()
    assert switch(window, app, "modern")[0]
    window.show_document(object_map())
    window.update_budget()
    app.processEvents()
    status, shown = window.shell.status, window.budget()
    assert shown.tooltip and status.toolTip() == ""
    budget_rect = status.segment_rect("budget")
    assert budget_rect is not None and not budget_rect.isEmpty()
    assert status.tooltip_at(budget_rect.center()) == shown.tooltip
    selection_rect = status.segment_rect("selection")
    assert selection_rect is not None and not selection_rect.intersects(budget_rect)
    assert status.tooltip_at(selection_rect.center()) == ""
    assert status.tooltip_at(QPoint(status.width() - 2, status.height() // 2)) == ""
    seen, tip = [], {"text": "", "visible": False}     # the one global tooltip, faked

    def show_text(*args):
        seen.append(args[1:])
        tip.update(text=args[1], visible=True)

    def hide_text():
        seen.append(None)
        tip["visible"] = False
    monkeypatch.setattr(QToolTip, "showText", show_text)
    monkeypatch.setattr(QToolTip, "hideText", hide_text)
    monkeypatch.setattr(QToolTip, "isVisible", lambda: tip["visible"])
    monkeypatch.setattr(QToolTip, "text", lambda: tip["text"])

    def hover(point):
        assert status.event(QHelpEvent(QEvent.Type.ToolTip, point, status.mapToGlobal(point)))
    for point in (budget_rect.center(), selection_rect.center()):
        hover(point)
    # The tip is tied to the segment's rectangle (Qt hides it when the pointer leaves).
    assert seen == [(shown.tooltip, status, budget_rect), None]
    # A geometry change (resize, theme) hides a shown tip: its rectangle is stale.
    from PySide6.QtCore import QSize
    from PySide6.QtGui import QResizeEvent
    for change in ("resize", "theme"):
        seen.clear()
        hover(budget_rect.center())
        if change == "resize":
            status.event(QResizeEvent(QSize(status.width() - 40, status.height()), status.size()))
        else:
            variant = status.property("tedThemeVariant") or "dark"
            status.setProperty("tedThemeVariant", "light" if variant == "dark" else "dark")
        assert seen == [(shown.tooltip, status, budget_rect), None], change
    seen.clear()
    status.event(QResizeEvent(status.size(), status.size()))      # nothing shown: nothing hidden
    assert seen == []
    # Another dynamic property is not the theme: a shown tip stays.
    hover(status.segment_rect("budget").center())
    seen.clear()
    status.setProperty("unrelatedProperty", 1)
    assert seen == []
    # A segment before the budget changes its text: the budget rect moves, the tip goes.
    budget_at = status.segment_rect("budget")
    status.set_segment("render", status.segment("render") + " 123.4 ms")
    assert status.segment_rect("budget") != budget_at
    assert seen == [None]
    # A change after the budget leaves its rect, and a later tip, alone.
    seen.clear()
    hover(status.segment_rect("budget").center())
    status.set_segment("message", "something else")
    assert seen == [(shown.tooltip, status, status.segment_rect("budget"))]
    # Nothing shown: a segment change compares nothing and hides nothing.
    status.set_segment("render", "")
    seen.clear()
    status.set_segment("render", "frame 9.9 ms")
    assert seen == []

    def wider():
        status.set_segment("render", status.segment("render") + " 1.0 ms")

    # Another widget's tooltip shows after ours: a segment change leaves it alone.
    hover(status.segment_rect("budget").center())
    tip.update(text="another widget's tip", visible=True)
    seen.clear()
    wider()
    assert seen == [] and status._tip is None and tip["visible"]
    # Qt dismissed ours on its own: stale, cleared, nothing hidden.
    hover(status.segment_rect("budget").center())
    tip["visible"] = False
    seen.clear()
    wider()
    assert seen == [] and status._tip is None
    # Leave and Hide clear the state; nothing is hidden afterwards.
    for kind in (QEvent.Type.Leave, QEvent.Type.Hide):
        hover(status.segment_rect("budget").center())
        assert status._tip is not None
        status.event(QEvent(kind))
        assert status._tip is None, kind
        tip.update(text="another widget's tip", visible=True)
        seen.clear()
        wider()
        status.event(QResizeEvent(status.size(), status.size()))
        assert seen == [], kind


def test_updates_once_per_edit_not_per_stamp(budget_window, app, tmp_path, monkeypatch):
    from editing_helpers import make_editable_map
    import numpy as np
    window = budget_window
    doc = make_editable_map(tmp_path, np.zeros((33, 33), np.int16))
    window.show_document(doc)
    window.update_budget()
    window.scheduled_budget.clear()
    hub = window.controllers
    hub.session_controller.set("tool", "Raise")
    hub.height.set("radius", 60.0)
    hub.strokes.begin(6, 9)
    for x in range(7, 11):
        hub.strokes.move(x, 9)
    assert window.scheduled_budget == []    # no update during the stroke's stamps
    hub.end_stroke()
    assert window.scheduled_budget == []    # a height stroke changes no count
    calls = []
    real = budget.count
    monkeypatch.setattr(budget, "count", lambda *a: calls.append(a) or real(*a))
    objects = object_map()
    window.show_document(objects)
    window.template_provider = fake_provider(objects)
    hub.objects.provider = window.template_provider
    window.scheduled_budget.clear()
    hub.session_controller.set("tool", "Select")
    hub.objects.select((11,))
    hub.registry.run("objects.delete")
    assert len(objects.objects) == 5, window.statusBar().currentMessage()
    assert len(window.scheduled_budget) == 1
    window.update_budget()
    assert window.budget().text.startswith("5 objects")
    assert hub.registry.run("edit.undo")
    assert len(window.scheduled_budget) == 2
    window.update_budget()
    assert window.budget().text.startswith("6 objects") and len(calls) == 2


class _AssetView:
    """The 3D view's object-asset sink (the delivery's only use of it)."""

    def __init__(self):
        self.assets = []

    def set_object_assets(self, result):
        self.assets.append(result)


def test_lights_follow_object_assets(make_window, app, shell, monkeypatch):
    """the object-asset delivery itself schedules the
    budget (the real idle schedule, no manual update), so the lights
    follow the models it loaded."""
    window = make_window()
    if shell == "modern":
        assert switch(window, app, "modern")[0]
    doc = object_map()
    window.show_document(doc)
    app.processEvents()
    assert "? lights" in window.budget().text
    crcs = {o.type_crc for o in doc.objects}
    # The cache the asset load fills; nothing reads it until the delivery.
    monkeypatch.setattr(window, "cached_light_counts", lambda types: ({crc: 1 for crc in crcs}, 0))
    app.processEvents()
    assert "? lights" in window.budget().text
    view = _AssetView()
    monkeypatch.setattr(window, "terrain_view", view)
    key = ("object_assets", window._game_generation, window._map_generation, "request", False)
    window._object_assets_requested = key
    window._task_finished(key, "assets")      # the worker's result, through the window's delivery
    assert view.assets == ["assets"]
    app.processEvents()                       # the idle update the delivery scheduled
    assert window.budget().text.endswith("6 lights")
    assert segment(window)[0].endswith("6 lights")


def test_real_schedule_coalesces(make_window, app, monkeypatch):
    window = make_window()
    window.show_document(object_map())
    app.processEvents()
    calls = []
    real = budget.count
    monkeypatch.setattr(budget, "count", lambda *a: calls.append(a) or real(*a))
    window.schedule_budget()
    window.schedule_budget()
    assert window._budget_scheduled and calls == []
    app.processEvents()
    assert len(calls) == 1 and not window._budget_scheduled


def test_game_change_schedules_the_budget(budget_window, app):
    """Review M5: a new game folder drops the object models the lights came
    from, so the readout updates (to "?") rather than keep the old count."""
    window = budget_window
    window.show_document(object_map())
    window.scheduled_budget.clear()
    window.set_game_folder(None)
    assert window.scheduled_budget
    window.update_budget()
    assert "? lights" in window.budget().text
