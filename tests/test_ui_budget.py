"""The budget readout in both shells (Phase 8 X6, Decision 11)."""

import os
from collections.abc import Callable

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from tededit import budget
from tededit.budget import Budget
from tededit.document import MapDocument
from tededit.ui.main_window import MainWindow
from tededit.ui.theme.tokens import STATUS_CURSOR_WIDTH_PX, STATUS_HEIGHT
from editing_helpers import app, fake_3d, fake_provider, make_window, object_map  # noqa: F401
from test_mirror_strokes import stroke
from test_ui_interface_switch import switch


NARROW_STATUS_WIDTH_PX = 330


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


def test_statistics_keeps_warning_and_cached_metrics(
    make_window: Callable[[], MainWindow], app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = make_window()
    assert switch(window, app, "modern")[0]
    window.show_document(object_map())
    app.processEvents()
    window.update_budget()
    shell = window.shell
    status = shell.status
    shown = window.budget()
    assert status.toolTip() == "" and status.segment_rect("budget") is None

    def reject_budget_read(document: MapDocument, lights: object) -> Budget:
        pytest.fail("Showing Statistics or moving the cursor read the map budget again")

    count_budget = budget.count
    monkeypatch.setattr(budget, "count", reject_budget_read)
    window._show_render_stats("120 draws · 8.5 ms")
    objects = window.controllers.objects
    objects.report("warning", "Object edit refused")
    window.statusBar().showMessage("Routine action completed")
    assert shell._message_timer.isActive() and status.segment("message") == "Routine action completed"
    assert objects.preview_positions(((0.0, 0.0),), 0.0, False)
    window.update_readout(1.0, 1.0)
    assert status.segment_rect("cursor").width() == STATUS_CURSOR_WIDTH_PX
    window.view.start_track_placement()
    window.update_readout(2.0, 1.0)
    shell._message_timer.timeout.emit()
    assert status.segment("message") == ""
    assert status.segment("warning") == "Object edit refused"
    window.controllers.objects.select((window.document.objects[0].objectid,))
    status.resize(NARROW_STATUS_WIDTH_PX, STATUS_HEIGHT)
    assert status.segment_rect("cursor") is None
    assert status.segment_rect("warning").right() < status.segment_rect("track").left()

    status.statistics_button.setFocus()
    QTest.keyClick(status.statistics_button, Qt.Key_Space)
    popup = status.statistics_popup
    assert popup.isVisible()
    assert status.statistics_rows["renderer"].text()
    assert "8.5 ms" in status.statistics_rows["render"].text()
    assert "6 objects" in status.statistics_rows["budget"].text()
    assert "Light count unavailable" in status.statistics_rows["budget"].text()
    assert status.statistics_rows["budget"].toolTip() == shown.tooltip
    assert not status.statistics_rows["renderer"].toolTip()
    assert "grid 2 1" in status.statistics_rows["cursor_details"].text()
    QTest.keyClick(popup, Qt.Key_Escape)
    assert not popup.isVisible() and status.segment("warning") == "Object edit refused"
    assert status.segment_rect("track") is not None
    window.view.clear_track_placement()
    window.controllers.height.report("error", "A new error")
    assert status.segment("warning") == "A new error"
    monkeypatch.setattr(budget, "count", count_budget)
    assert switch(window, app, "legacy")[0]
    window.show_document(object_map())
    assert switch(window, app, "modern")[0]
    assert window.shell.status.segment("warning") == ""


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
