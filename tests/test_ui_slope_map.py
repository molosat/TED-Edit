"""The slope heat map layer in both shells (X2): background compute, stale
results, the 2D item and the 3D overlay."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication
from tededit.document import MapDocument
from tededit.ui.main_window import MainWindow

from tededit import brushes
from tededit.brushes import Brush
from editing_helpers import (app, bumpy_map, fake_3d, make_editable_map, make_map, make_window,  # noqa: F401
                             object_map, flat_map, read_only_map)
from test_ui_shaping import shape_window, shell  # noqa: F401


@pytest.fixture
def jobs(shape_window, monkeypatch):
    found = []

    def record(name, operation, deliver):
        found.append((name, operation, deliver))
        return name
    monkeypatch.setattr(shape_window, "run_background", record)
    return found


def deliver(job):
    _name, operation, deliver = job
    return deliver(operation())


def turn_on(window, jobs):
    assert window.controllers.view.set("slope_visible", True)
    assert [name for name, *_ in jobs] == ["slope"]
    return jobs.pop()


def test_layer_is_off_by_default_and_listed(
    shape_window: MainWindow, bumpy_map: MapDocument, shell: str, app: QApplication,
) -> None:
    window = shape_window
    assert window.controllers.view.get("slope_visible") is False
    if shell == "legacy":
        dock = window.layers_dock
        dock.show()
        app.processEvents()
        assert "slope" in dock.checkboxes and not dock.checkboxes["slope"].isChecked()
        assert not dock.sliders["slope"].isVisibleTo(dock)
    else:
        right = window.shell.right_panel
        right.tabs.setCurrentWidget(right.layers)
        app.processEvents()
        assert "view.slope_visible" in right.layer_controls
    assert "view.slope_visible" in window.shell.reachable()


def test_turning_on_computes_in_the_background(shape_window, bumpy_map, jobs, app):
    window = shape_window
    job = turn_on(window, jobs)
    assert window.view._slope_item is None
    assert window.controllers.overlays.slope() is None
    assert deliver(job)
    slope = window.controllers.overlays.slope()
    item = window.view._slope_item
    assert item is not None and item.isVisible()
    assert (item.pixmap().width(), item.pixmap().height()) == (bumpy_map.width, bumpy_map.height)
    assert window.terrain_view._slope_overlay is slope
    window.flush_chrome()
    assert slope.summary in window.statusBar().currentMessage()
    window.controllers.view.set("slope_visible", False)
    assert window.view._slope_item is None and window.terrain_view._slope_overlay is None


def test_edits_recompute_once_after_a_stroke(shape_window, bumpy_map, jobs):
    window = shape_window
    hub = window.controllers
    deliver(turn_on(window, jobs))
    timer = hub.overlays._timer
    hub.session_controller.set("tool", "Raise")
    assert hub.strokes.begin(10, 10)
    for x in range(11, 15):
        hub.strokes.move(x, 10)
    assert bumpy_map.history.stroke is not None
    assert not timer.isActive() and jobs == []
    hub.end_stroke()
    assert timer.isActive() and jobs == []
    timer.stop()
    timer.timeout.emit()
    assert [name for name, *_ in jobs] == ["slope"]


def test_stale_results_are_dropped(shape_window, bumpy_map, jobs, tmp_path):
    window = shape_window
    hub = window.controllers
    overlays = hub.overlays
    first = turn_on(window, jobs)
    # An edit makes a running result stale.
    brushes.paint_passability(bumpy_map, Brush(radius=30), (200, 200), 0x20)
    assert not deliver(first) and overlays.slope() is None
    overlays._timer.stop()
    overlays._timer.timeout.emit()
    second = jobs.pop()
    assert deliver(second) and overlays.slope() is not None
    shown = overlays.slope()
    # Turning the layer off before the delivery: no item, no overlay.
    overlays.request_slope()
    third = jobs.pop()
    hub.view.set("slope_visible", False)
    assert not deliver(third)
    assert window.view._slope_item is None and window.terrain_view._slope_overlay is None
    # Another map: the old map's result is dropped and the views are cleared.
    hub.view.set("slope_visible", True)
    fourth = jobs.pop()
    other = make_editable_map(tmp_path, np.zeros((17, 17), np.int16))
    window.show_document(other)
    assert window.view._slope_item is None and window.terrain_view._slope_overlay is None
    assert not deliver(fourth)
    assert window.view._slope_item is None and overlays.slope() is None
    assert shown is not overlays.slope()
    fifth = jobs.pop()       # the new map, recomputed because the layer is on
    assert deliver(fifth)
    assert window.view._slope_item.pixmap().width() == 17


def test_a_result_delivered_during_a_stroke_is_rejected(shape_window, bumpy_map, jobs):
    """A computation started before a stroke read the pre-stroke planes: its
    result arriving mid-stroke is stale (the stroke's stamps never reach the
    controllers), so it is dropped and one recompute follows the stroke."""
    window = shape_window
    hub = window.controllers
    overlays = hub.overlays
    job = turn_on(window, jobs)
    hub.session_controller.set("tool", "Raise")
    assert hub.strokes.begin(10, 10)
    for x in range(11, 15):
        hub.strokes.move(x, 10)
    assert bumpy_map.history.stroke is not None
    assert not deliver(job)
    assert overlays.slope() is None and window.view._slope_item is None
    assert getattr(window.terrain_view, "_slope_overlay", None) is None
    timer = overlays._timer
    assert timer.isActive()
    timer.stop()
    timer.timeout.emit()            # still mid-stroke: waits for its end
    assert jobs == [] and timer.isActive()
    hub.end_stroke()
    timer.stop()
    timer.timeout.emit()
    assert [name for name, *_ in jobs] == ["slope"]
    assert deliver(jobs.pop()) and overlays.slope() is not None


def test_space_map_disables_the_layer(make_window, app):
    window = make_window()
    window.show_document(object_map("space"))
    app.processEvents()
    state = window.controllers.view.layer_applicability("slope", slider=False)
    assert not state.enabled
    window.controllers.view.set("slope_visible", True)
    assert window.controllers.overlays.slope() is None


def test_an_older_requests_worker_failure_is_stale(shape_window, bumpy_map, jobs):
    """request A, then B; B's result is shown; A's
    worker failure arriving last is stale: B's result stays, no error."""
    window = shape_window
    overlays = window.controllers.overlays
    found = []
    overlays.status.connect(lambda level, text: found.append((level, text)))
    first = turn_on(window, jobs)
    assert overlays.request_slope()
    assert deliver(jobs.pop())
    shown = overlays.slope()
    assert shown is not None
    _name, _operation, delivered = first
    assert not delivered(RuntimeError("worker failed"))
    assert overlays.slope() is shown and window.view._slope_item is not None
    assert not [entry for entry in found if entry[0] == "error"]
    assert not overlays._timer.isActive() and not jobs
