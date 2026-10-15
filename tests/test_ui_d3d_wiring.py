"""The main window drives the D3D view's overlays and picking (pass48)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")

from test_objects import object_map
from test_ui_editor import app, window
from test_ui_objects import show_objects


class RecordingView:
    """Records every call the window makes on the terrain view."""

    terrain_overlay_active = False

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *args, **kwargs: self.calls.append((name, args))

    def last(self, name):
        return [c[1] for c in self.calls if c[0] == name][-1]


def test_window_pushes_tool_brush_and_selection_and_takes_picks(window, app, object_map):
    show_objects(window, app, object_map)
    view = RecordingView()
    window.terrain_view = view
    window.tools_dock.set_tool("Raise")
    assert view.last("set_tool") == ("Raise",)
    assert view.last("set_brush")[0] is not None
    window.tools_dock.set_tool("Select")
    assert view.last("set_tool") == ("Select",) and view.last("set_brush") == (None,)
    # A click in the 3D view selects; Ctrl or Shift toggles into the selection.
    window._terrain_objects_picked([11], False)
    assert window._selection_order == [11] and view.last("set_selection") == ([11],)
    window._terrain_objects_picked([12], True)
    assert window._selection_order == [11, 12]
    window._terrain_objects_picked([11], True)
    assert window._selection_order == [12] and view.last("set_selection") == ([12],)
    window._terrain_objects_picked([], False)
    assert window._selection_order == []
    # Track picks reach the Features dock and the view's Tracks display.
    window._feature_dock_selected("tracks", 0, 1)
    assert view.last("set_track_selection") == (0, 1)
    window.terrain_view = None


def test_obstacle_footprints_resolve_off_the_gui_thread(window, app, object_map, monkeypatch, tmp_path):
    from types import SimpleNamespace
    from tededit import placement_tools
    doc = show_objects(window, app, object_map)
    view = RecordingView()
    view.terrain_overlay_active = True
    window.terrain_view = view
    window.game_data = SimpleNamespace(root=tmp_path)
    window.template_provider.xml = SimpleNamespace(definitions={})
    resolved = []

    def footprint(data, catalogue, names, type_crc):
        resolved.append(type_crc)
        return (40., 40., 0., 0.)
    monkeypatch.setattr(placement_tools, "obstacle_footprint", footprint)
    # The runtime occupancy resolves in the same task (pass52).
    monkeypatch.setattr(placement_tools, "occupancy",
                        lambda data, catalogue, names, type_crc: ((40., 40., 0., 0.), None))
    monkeypatch.setattr("tededit.gamedata.GameData", lambda root, **kw: SimpleNamespace(root=root))
    tasks = []
    monkeypatch.setattr(window, "_start_task", lambda key, operation: tasks.append((key, operation)))
    window._push_obstacles()
    # Nothing resolves on the GUI thread: no obstacles yet, one task queued.
    assert resolved == [] and view.last("set_obstacles") == (set(), {}) and len(tasks) == 1
    key, operation = tasks[0]
    window._task_finished(key, operation())
    assert sorted(resolved) == sorted({obj.type_crc for obj in doc.objects})
    assert len(view.last("set_obstacles")[0]) > 0
    # Cached now: a second push starts no task.
    window._push_obstacles()
    assert len(tasks) == 1
    window.terrain_view = None


def test_a_failed_footprint_task_is_not_requeued(window, app, object_map, monkeypatch, tmp_path):
    from types import SimpleNamespace
    show_objects(window, app, object_map)
    view = RecordingView()
    view.terrain_overlay_active = True
    window.terrain_view = view
    window.game_data = SimpleNamespace(root=tmp_path)
    window.template_provider.xml = SimpleNamespace(definitions={})
    tasks = []
    monkeypatch.setattr(window, "_start_task", lambda key, operation: tasks.append(key))
    window._push_obstacles()
    window._task_finished(tasks[0], RuntimeError("archive unreadable"))
    window._push_obstacles()
    assert len(tasks) == 1 and "unavailable" in window.statusBar().currentMessage()
    window.terrain_view = None
