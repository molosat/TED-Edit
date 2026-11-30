"""The balance report in the Gameplay panel, both shells (Phase 7 W6, verification criteria):
a background run through the window's task runner, cancellable, stale after
an edit, dropped on a map switch, with its paths drawn in 2D and 3D."""
import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import threading
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QEventLoop, QTimer, Qt

from tededit import balance
from tededit.d3d import overlays as ov
from tededit.terrain import HeightfieldGeometry
from tededit.ui.gameplay_panel import BALANCE_STALE_LINE as STALE_LINE
from tededit.ui.viewport_input import FeatureOverlays
from editing_helpers import app, fake_3d, flat_map, hub, make_map, make_window  # noqa: F401
from gameplay_helpers import catalogue, gameplay_map, record
from test_ui_gameplay import open_gameplay, show_panel

OBJECTS = (
    lambda: record(1, "Team_00_Base_Position_Marker", (100, 100, 0), owner=0),
    lambda: record(2, "Team_01_Base_Position_Marker", (500, 500, 0), owner=1),
    lambda: record(3, "Skirmish_Build_Pad", (300, 300, 0), owner=2, pad=True),
    lambda: record(4, "Skirmish_Build_Pad", (120, 500, 0), owner=2, pad=True),
    lambda: record(5, "Garrison_Bunker_Capturable", (500, 120, 0), owner=1),
)


@pytest.fixture(params=["legacy", "modern"])
def shell(request):
    return request.param


@pytest.fixture
def balance_window(make_window, app, shell):
    window = make_window()
    panel = open_gameplay(window, app, gameplay_map([make() for make in OBJECTS]), shell)
    return window, panel


def run_until(condition, timeout=10000):
    """A real event loop (worker results arrive as queued signals)."""
    loop, timer, deadline = QEventLoop(), QTimer(), QTimer()
    timer.timeout.connect(lambda: condition() and loop.quit())
    deadline.setSingleShot(True)
    deadline.timeout.connect(loop.quit)
    timer.start(10)
    deadline.start(timeout)
    loop.exec()
    timer.stop()
    deadline.stop()
    assert condition(), "timed out"


def run_report(window, panel):
    controller = window.controllers.gameplay
    panel.balance_buttons["gameplay.balance"].click()
    run_until(lambda: controller.balance_state in ("done", "failed", "cancelled"))
    assert controller.balance_state == "done", controller.balance_message
    return controller.balance


def table(panel):
    model = panel.balance_table.model()
    return [[model.index(r, c).data() for c in range(model.columnCount())] for r in range(model.rowCount())]


def double_click(view, row, column):
    view.doubleClicked.emit(view.model().index(row, column))


def test_run_in_background_and_deliver_table(balance_window, monkeypatch):
    window, panel = balance_window
    controller = window.controllers.gameplay
    threads = []
    real = balance.run

    def recorded(inputs, cancelled):
        threads.append(threading.current_thread())
        return real(inputs, cancelled)
    monkeypatch.setattr(balance, "run", recorded)
    assert panel.balance_buttons["gameplay.balance"].isEnabled()
    assert not panel.balance_buttons["gameplay.balance_cancel"].isEnabled()
    panel.balance_buttons["gameplay.balance"].click()
    # Nothing ran on the GUI thread: the run waits for the task runner.
    assert controller.balance_state == "running" and controller.balance is None and threads == []
    assert panel.balance_buttons["gameplay.balance_cancel"].isEnabled()
    run_until(lambda: controller.balance_state == "done")
    assert threads and threads[0] is not threading.main_thread()
    report = controller.balance
    assert [row.team for row in report.table] == [0, 1] and report.unreachable == ()
    rows = table(panel)
    assert [row[0] for row in rows] == ["Team 00", "Team 01"]
    assert rows[0][1].endswith("to pad 3") and rows[1][3].endswith("to Team 00")
    # The distance shown is the path length the report measured.
    assert rows[0][3] == f"{report.table[0].nearest_enemy:.0f} to Team 01"
    assert "Ground vehicle (ground-vehicle)" in panel.balance_status.text()
    assert not panel.balance_buttons["gameplay.balance_cancel"].isEnabled()
    # A Speed adds seconds without running again.
    controller.set("balance_speed", 50.)
    assert table(panel)[0][3].endswith(f"({report.table[0].nearest_enemy / 50:.1f} s) to Team 01")
    assert any(line.startswith("Seconds at 50 units/s") for line in panel.balance_labels.text().splitlines())
    controller.set("balance_speed", None)
    assert not any("Seconds at" in line for line in panel.balance_labels.text().splitlines())
    # Double-click a pad cell: centres on and selects the pad.
    double_click(panel.balance_table, 0, 1)
    assert window.controllers.objects.selected_ids() == (3,)


def test_labels_name_class_and_matrix(balance_window):
    window, panel = balance_window
    controller = window.controllers.gameplay
    controller.set("balance_class", "hover")
    run_report(window, panel)
    text = panel.balance_labels.text()
    assert "Hover (hover)" in text and balance.MATRIX_NOTE in text
    assert "Distances in world units" in text
    # No game data in the test window: the report says objects block nothing.
    assert "No game data" in text
    assert balance.MATRIX_NOTE in panel.balance_controls["gameplay.balance_class"].toolTip()


def test_edit_marks_stale(balance_window, app, monkeypatch):
    window, panel = balance_window
    controller = window.controllers.gameplay
    controller.set("balance_paths", True)
    run_report(window, panel)
    assert controller.balance_overlay() is not None and not controller.balance_stale
    window.document.move_objects({3: (340., 300.)})
    app.processEvents()
    assert controller.balance_stale
    assert panel.balance_labels.text().splitlines()[0] == STALE_LINE
    assert "stale" in panel.balance_status.text()
    assert controller.balance_overlay() is None       # stale paths are not drawn
    # Undo is an edit too: the report stays stale until it runs again.
    window.document.undo()
    app.processEvents()
    assert controller.balance_stale
    run_report(window, panel)
    assert not controller.balance_stale and controller.balance_overlay() is not None
    # A run that finishes after an edit arrives stale.
    gate = threading.Event()
    real = balance.run
    monkeypatch.setattr(balance, "run", lambda inputs, cancelled: gate.wait(5) and real(inputs, cancelled))
    panel.balance_buttons["gameplay.balance"].click()
    window.document.move_objects({3: (320., 300.)})
    app.processEvents()
    gate.set()
    run_until(lambda: controller.balance_state == "done")
    assert controller.balance_stale and controller.balance_overlay() is None


INPUTS = ("edit", "catalogue", "class", "footprints")


def change_input(window, app, which):
    """Change one balance input as a user or the window would."""
    controller = window.controllers.gameplay
    if which == "edit":
        x = window.document.object(3).position[0]
        window.document.move_objects({3: (330. if x != 330. else 340., 300.)})
    elif which == "catalogue":
        window.template_provider.xml = catalogue()          # a new catalogue arrives
        window._refresh_templates()
    elif which == "class":
        controller.set("balance_class", "hover")
    else:
        controller.occupancy_arrived()                      # obstacle footprints arrived
    app.processEvents()


@pytest.mark.parametrize("which", INPUTS)
def test_obsolete_inputs_are_never_shown_fresh(balance_window, app, monkeypatch, which):
    """Review fix (M5): every input of a run (the map's edits, the
    catalogue, the class, the footprints) is captured at launch and checked
    at delivery and afterwards; a report whose inputs changed is shown
    stale, never fresh, until it runs again."""
    window, panel = balance_window
    controller = window.controllers.gameplay
    controller.set("balance_paths", True)
    run_report(window, panel)
    assert not controller.balance_stale
    change_input(window, app, which)
    assert controller.balance_stale and controller.balance_overlay() is None
    assert panel.balance_labels.text().splitlines()[0] == STALE_LINE
    run_report(window, panel)
    assert not controller.balance_stale
    # Changed while the run is in flight: delivered stale.
    gate = threading.Event()
    real = balance.run
    monkeypatch.setattr(balance, "run", lambda inputs, cancelled: gate.wait(5) and real(inputs, cancelled))
    if which == "class":
        controller.set("balance_class", "ground-vehicle")
    panel.balance_buttons["gameplay.balance"].click()
    change_input(window, app, which if which != "class" else "class")
    gate.set()
    run_until(lambda: controller.balance_state == "done")
    assert controller.balance_stale and controller.balance_overlay() is None
    assert "stale" in panel.balance_status.text()


def cell_texts(view):
    model = view.model()
    return {(model.headerData(r, Qt.Vertical), model.headerData(c, Qt.Horizontal)): model.index(r, c).data()
            for r in range(model.rowCount()) for c in range(model.columnCount())}


def test_detail_tables_show_every_distance(balance_window, app):
    """Review fix (M5): W6's start-to-start distances and the distance from
    each start to every pad and capture point, labelled with the class and
    the Speed, in both shells."""
    window, panel = balance_window
    controller = window.controllers.gameplay
    report = run_report(window, panel)
    pairs = cell_texts(panel.balance_pairs)
    assert pairs[("Team 00", "Team 01")] == f"{report.start_pairs[(0, 1)]:.0f}"
    assert pairs[("Team 01", "Team 00")] == pairs[("Team 00", "Team 01")]
    assert pairs[("Team 00", "Team 00")] == "-"
    targets = cell_texts(panel.balance_targets)
    assert set(targets) == {(f"{kind} {oid}", f"Team {team:02d}") for oid, kind in
                            ((3, "Build pad"), (4, "Build pad"), (5, "Capture point")) for team in (0, 1)}
    for (team, oid), distance in report.targets.items():
        label = {3: "Build pad 3", 4: "Build pad 4", 5: "Capture point 5"}[oid]
        assert targets[(label, f"Team {team:02d}")] == f"{distance:.0f}"
    detail = panel.balance_detail_label.text()
    assert balance.class_label(report.cls) in detail and "units" in detail
    controller.set("balance_speed", 50.)
    targets = cell_texts(panel.balance_targets)
    assert targets[("Build pad 3", "Team 00")] == f"{report.targets[(0, 3)]:.0f} ({report.targets[(0, 3)] / 50:.1f} s)"
    assert "Seconds at 50 units/s" in panel.balance_detail_label.text()
    model = panel.balance_targets.model()
    row = next(r for r in range(model.rowCount()) if model.headerData(r, Qt.Vertical) == "Capture point 5")
    double_click(panel.balance_targets, row, 0)
    assert window.controllers.objects.selected_ids() == (5,)


def test_delivery_resets_each_table_once_without_items(balance_window, app):
    """Native M5 gate: the tables are views over the report. A delivery is
    one model reset per table, no per-cell items or row inserts; a cleared
    report empties them the same way."""
    from tededit.ui.gameplay_panel import ReportTableModel
    window, panel = balance_window
    controller = window.controllers.gameplay
    report = run_report(window, panel)
    views = (panel.balance_table, panel.balance_pairs, panel.balance_targets)
    assert all(type(view).__name__ == "QTableView" and isinstance(view.model(), ReportTableModel) for view in views)
    signals = []
    for view in views:
        model = view.model()
        model.modelReset.connect(lambda name=view.objectName(): signals.append(("reset", name)))
        for name in ("dataChanged", "rowsInserted", "columnsInserted", "headerDataChanged"):
            getattr(model, name).connect(lambda *_args, name=name: signals.append((name,)))
    run_id = 1000
    controller._balance_run = (run_id, threading.Event(), window.document, controller._balance_inputs())
    assert controller._balance_delivered((run_id, report))
    assert sorted(signals) == [("reset", "balancePairs"), ("reset", "balanceTable"), ("reset", "balanceTargets")]
    assert table(panel)[0][0] == "Team 00" and cell_texts(panel.balance_pairs)
    signals.clear()
    controller._document_replaced("map", None)          # a replaced map drops the report
    assert len(signals) == 3 and all(view.model().rowCount() == 0 for view in views)
    assert panel.balance_pairs.model().columnCount() == 0 and panel.balance_table.model().columnCount() == 4


def test_speed_is_not_an_input_of_the_search(balance_window):
    window, panel = balance_window
    controller = window.controllers.gameplay
    run_report(window, panel)
    controller.set("balance_speed", 40.)
    assert not controller.balance_stale and controller.balance.speed == 40.


def test_catalogue_arrival_adds_the_capture_point_it_names(make_window, app, shell, monkeypatch):
    """The reproduction: without the game XML the bunker is no target; the
    XML arriving makes the earlier report stale, and a run after it counts
    the capture point."""
    window = make_window()
    panel = open_gameplay(window, app, gameplay_map([make() for make in OBJECTS]), shell)
    window.template_provider.xml = None
    window._refresh_templates()
    app.processEvents()
    controller = window.controllers.gameplay
    report = run_report(window, panel)
    assert 5 not in report.kinds and not controller.balance_stale
    window.template_provider.xml = catalogue()
    window._refresh_templates()
    app.processEvents()
    assert controller.balance_stale
    assert 5 in run_report(window, panel).kinds and not controller.balance_stale


def test_cancel(balance_window, monkeypatch):
    window, panel = balance_window
    controller = window.controllers.gameplay
    started, finished = threading.Event(), threading.Event()

    def slow(inputs, cancelled):
        started.set()
        try:
            while not cancelled():
                time.sleep(0.005)
            raise balance.Cancelled
        finally:
            finished.set()
    monkeypatch.setattr(balance, "run", slow)
    panel.balance_buttons["gameplay.balance"].click()
    run_until(started.is_set)
    panel.balance_buttons["gameplay.balance_cancel"].click()
    assert controller.balance_state == "cancelled" and panel.balance_status.text() == "Balance report cancelled"
    run_until(lambda: finished.is_set() and not window._tasks)
    assert controller.balance is None and controller.balance_state == "cancelled"
    assert panel.balance_buttons["gameplay.balance"].isEnabled()
    assert not panel.balance_buttons["gameplay.balance_cancel"].isEnabled()


def test_refusal_is_visible(make_window, app):
    window = make_window()
    controller = window.controllers.gameplay
    assert controller.balance_refusal() == "Open a map to run the balance report"
    assert controller.run_balance() is False
    assert controller.balance_state == "failed" and "Open a map" in controller.balance_message


def test_map_switch_and_close_drop_the_run(balance_window, app, monkeypatch):
    window, panel = balance_window
    controller = window.controllers.gameplay
    run_report(window, panel)
    window.show_document(gameplay_map([record(9, "Team_00_Base_Position_Marker", (40, 40, 0))], path="other.ted"))
    app.processEvents()
    panel = show_panel(window, app)
    assert controller.balance is None and controller.balance_state == "idle" and panel.balance_table.model().rowCount() == 0
    # A run in flight when the map is replaced never delivers to the new map.
    gate = threading.Event()
    real = balance.run
    monkeypatch.setattr(balance, "run", lambda inputs, cancelled: gate.wait(5) and real(inputs, cancelled))
    panel.balance_buttons["gameplay.balance"].click()
    window.show_document(gameplay_map([make() for make in OBJECTS], path="third.ted"))
    app.processEvents()
    gate.set()
    run_until(lambda: not window._tasks)
    app.processEvents()
    assert controller.balance is None and controller.balance_state == "idle"
    # Closing with a run in flight: it stops at its next check, nothing raises.
    monkeypatch.setattr(balance, "run", lambda inputs, cancelled: gate.wait(5) and real(inputs, cancelled))
    gate.clear()
    panel.balance_buttons["gameplay.balance"].click()
    window._detach_tasks()
    gate.set()
    app.processEvents()


@pytest.fixture
def d3d_balance_window(make_window, app, shell, monkeypatch):
    """The 3D view is the real Direct3D view with only GPU work replaced."""
    from tededit.ui import d3d_view, main_window
    from editing_helpers import TerrainPickingD3DView
    from test_d3d_view_lifecycle import FakeRenderer
    monkeypatch.setattr(d3d_view, "Renderer", FakeRenderer)
    monkeypatch.setattr(main_window, "create_terrain_view", TerrainPickingD3DView)
    window = make_window()
    monkeypatch.setattr(window, "_check_terrain_context", lambda: None)
    panel = open_gameplay(window, app, gameplay_map([make() for make in OBJECTS]), shell)
    window.view_host.show_workspace("3d")
    app.processEvents()
    assert window.terrain_view is not None, window.renderer_failure
    panel = show_panel(window, app)
    yield window, panel
    window._retire_terrain_input()
    if window.terrain_view is not None:
        window.terrain_view.cleanup()


def test_overlay_paths_in_2d_and_3d(d3d_balance_window, app, monkeypatch):
    from test_d3d_overlays import overlay_scene
    window, panel = d3d_balance_window
    controller = window.controllers.gameplay
    run_report(window, panel)
    assert controller.balance_overlay() is None                 # Show paths is off by default
    controller.set("balance_paths", True)
    paths = controller.balance_overlay()
    assert paths is not None and len(paths.starts) == 1 and len(paths.pads) == 2
    # Both views hold the overlay; the 2D view builds its painter path once.
    assert window.view._feature_overlays.balance is paths
    assert window.terrain_view._feature_overlays.balance is paths
    window.view_host.show_workspace("2d")
    app.processEvents()
    window.view.viewport().repaint()
    if window.shell.name == "modern":
        from tededit.overlay_shapes import Polyline

        guides: tuple[Polyline, ...] = window.view._feature_tool_shapes
        assert len(guides) == len(paths.starts) + len(paths.pads)
        assert all(isinstance(guide, Polyline) for guide in guides)
        window.view.viewport().repaint()
        assert window.view._feature_tool_shapes is guides
    else:
        cached = window.view._balance_paths
        assert cached[0] is paths and cached[1].elementCount() > 1 and cached[2].elementCount() > 1
        window.view.viewport().repaint()
        assert window.view._balance_paths is cached
    # 3D rows: draped, in the path colours.
    heights = np.zeros((33, 33), np.float32)
    rows = ov.feature_overlay_lines(FeatureOverlays(balance=paths), HeightfieldGeometry(heights))
    colours = set(rows[:, 3].view(np.uint32).tolist())
    assert colours == {ov.PATH_START, ov.PATH_PAD}
    np.testing.assert_allclose(rows[:, 2], ov.FEATURE_LIFT, atol=1e-3)
    # Direct3D: the line mesh is built once for the overlay, not per frame,
    # and a capture frame (editing False) carries no feature lines.
    scene, renderer, _ = overlay_scene(monkeypatch)
    scene.set_feature_overlays(FeatureOverlays(balance=paths))
    scene._sync_feature_lines()
    meshes = list(scene._feature_meshes)
    scene._sync_feature_lines()
    assert scene._feature_meshes == meshes and meshes
    # Hiding the paths clears both views.
    controller.set("balance_paths", False)
    assert controller.balance_overlay() is None
    assert window.view._feature_overlays.balance is None and window.terrain_view._feature_overlays.balance is None


def test_gl_capture_submits_no_balance_paths(app, hub, flat_map, monkeypatch):
    from tededit.d3d.camera import EditorCamera
    from tededit.ui.terrain3d import Terrain3DView
    from test_terrain3d_editing import recorded_frame
    view = Terrain3DView()
    view.resize(800, 600)
    view.set_model(flat_map.to_model())
    view.set_document(flat_map)
    view.camera = EditorCamera((320, 320, 0), 80, 0, 900)
    try:
        path = np.array(((100., 100.), (300., 300.), (500., 300.)))
        view.set_feature_overlays(FeatureOverlays(balance=balance.BalanceOverlay((path,), ())))
        assert len(view.feature_overlay_vertices())
        calls = recorded_frame(view, monkeypatch, capture=True)
        assert not any(name == "glDrawArrays" for name, _ in calls)
    finally:
        view.cleanup()
        view.deleteLater()
        app.processEvents()


def test_delivery_gui_work_under_4ms(balance_window, app):
    window, panel = balance_window
    controller = window.controllers.gameplay
    controller.set("balance_paths", True)
    report = run_report(window, panel)
    doc = window.document
    deliveries = 50
    spent = wall = 0.
    for serial in range(deliveries):
        run_id = 1000 + serial
        controller._balance_run = (run_id, threading.Event(), doc, controller._balance_inputs())
        start, clock = time.thread_time(), time.perf_counter()
        assert controller._balance_delivered((run_id, report))
        spent += time.thread_time() - start
        wall += time.perf_counter() - clock
    # Thread CPU ticks coarsely on Windows: the mean over many deliveries.
    per, per_wall = spent / deliveries, wall / deliveries
    print(f"balance delivery: {per * 1000:.2f} ms thread CPU, {per_wall * 1000:.2f} ms wall per delivery "
          f"({deliveries} deliveries, panel table and overlay push included)")
    assert per <= 0.004
