"""Exercise bookmark commands, navigation and window shortcuts offscreen."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLineEdit, QMenu

from tededit import sidecar
from tededit.camera_bookmarks import BOOKMARKS_FORMAT, Bookmark, Pose3D, bookmark_in, with_bookmark
from tededit.controllers.schema import Applicability, Registry
from tededit.d3d.camera import EditorCamera
from tededit.document import MapDocument
from tededit.raster import world_to_grid
from tededit.ui.main_window import MainWindow
from tededit.ui.map_view import MapView
from tededit.ui.view_host import WORKSPACE_2D, WORKSPACE_3D

from test_camera_bookmarks import UNSAFE_2D_SCALE_RATIO
from test_ui_interface_switch import switch
from test_ui_shells import FakeTerrainView, app, fake_3d, make_map, make_window  # noqa: F401 (fixtures)

BOOKMARK_MAP_CELLS = 64


@pytest.fixture
def bookmark_window(make_window: Callable[[], MainWindow], make_map: Callable[..., tuple[MapDocument, bytes]]) -> MainWindow:
    window: MainWindow = make_window()
    document: MapDocument
    document, _ = make_map(BOOKMARK_MAP_CELLS, BOOKMARK_MAP_CELLS, lighting=True)
    assert window.open_map(document.path)
    return window


def test_save_then_go_restores_the_2d_view(bookmark_window: MainWindow) -> None:
    view: MapView = bookmark_window.view
    registry: Registry = bookmark_window.controllers.registry
    view.show_pose(1000.0, 600.0, 0.4)
    registry.run("view.bookmark_save_2")
    view.show_pose(200.0, 200.0, 1.5)
    registry.run("view.bookmark_go_2")
    assert view.view_pose() == pytest.approx((1000.0, 600.0, 0.4), rel=1e-3)


def test_saving_and_clearing_are_undo_steps(bookmark_window: MainWindow) -> None:
    document: MapDocument = bookmark_window.document
    registry: Registry = bookmark_window.controllers.registry
    depth: int = len(document.history.labels)
    registry.run("view.bookmark_save_1")
    assert document.history.labels[-1] == "Save bookmark 1" and document.sidecar_dirty
    assert len(document.history.labels) == depth + 1 and not document.map_dirty
    assert document.sidecar.bookmarks[0].pose_3d is None
    registry.run("view.bookmark_clear_1")
    assert document.history.labels[-1] == "Clear bookmark 1"
    assert len(document.history.labels) == depth + 2 and not document.sidecar.bookmarks
    document.undo()
    assert bookmark_in(document.sidecar, 1) is not None


def test_empty_slot_go_is_unavailable_with_reason(bookmark_window: MainWindow) -> None:
    state: Applicability = bookmark_window.controllers.registry.state("view.bookmark_go_5")
    assert not state.enabled and "empty" in state.reason.lower()


@pytest.mark.parametrize("scale_ratio", [UNSAFE_2D_SCALE_RATIO, float("inf")])
def test_bookmark_save_refuses_an_invalid_camera_scale(
    bookmark_window: MainWindow, monkeypatch: pytest.MonkeyPatch, scale_ratio: float,
) -> None:
    document: MapDocument = bookmark_window.document
    registry: Registry = bookmark_window.controllers.registry
    assert registry.run("view.bookmark_save_1")
    saved: Bookmark | None = bookmark_in(document.sidecar, 1)
    undo_depth: int = len(document.history.labels)
    monkeypatch.setattr(bookmark_window, "current_bookmark", lambda slot: Bookmark(slot, (0.0, 0.0), scale_ratio, None))
    assert not registry.run("view.bookmark_save_1")
    assert bookmark_in(document.sidecar, 1) == saved
    assert len(document.history.labels) == undo_depth


def test_centre_outside_the_map_clamps(bookmark_window: MainWindow) -> None:
    view: MapView = bookmark_window.view
    view.show_pose(-99999.0, -99999.0, 1.0)
    x_world: float
    y_world: float
    x_world, y_world, _scale = view.view_pose()
    assert view.scene().sceneRect().contains(view.grid_to_scene(*world_to_grid(x_world, y_world)))


def test_newer_bookmarks_disable_commands(bookmark_window: MainWindow) -> None:
    raw_section: dict[str, object] = {"format": BOOKMARKS_FORMAT + 1, "items": []}
    value: sidecar.Sidecar = sidecar.from_json({"format": sidecar.FORMAT, "bookmarks": raw_section})[0]
    document: MapDocument = bookmark_window.document
    document.set_sidecar(value, label="Load newer bookmarks")
    registry: Registry = bookmark_window.controllers.registry
    for operation in ("save", "go", "clear"):
        command_id = f"view.bookmark_{operation}_1"
        state: Applicability = registry.state(command_id)
        assert not state.enabled and "bookmarks" in state.reason.lower()
        registry.run(command_id)
    assert sidecar.to_json(document.sidecar)["bookmarks"] == raw_section


def test_unreadable_sidecar_disables_saving(bookmark_window: MainWindow) -> None:
    path: Path = sidecar.path_for(bookmark_window.document.path)
    path.write_text("{", encoding="utf-8")
    assert bookmark_window.open_map(bookmark_window.document.path)
    state: Applicability = bookmark_window.controllers.registry.state("view.bookmark_save_1")
    assert not state.enabled and "sidecar" in state.reason.lower()


def test_shortcuts_work_in_2d_and_leave_text_fields_alone(bookmark_window: MainWindow, app: QApplication) -> None:
    window: MainWindow = bookmark_window
    view: MapView = window.view
    document: MapDocument = window.document
    view.show_pose(1000.0, 600.0, 0.4)
    window.activateWindow()
    view.setFocus()
    app.processEvents()
    QTest.keyClick(view, Qt.Key.Key_1, Qt.KeyboardModifier.ControlModifier)
    app.processEvents()
    assert bookmark_in(document.sidecar, 1) is not None

    view.show_pose(200.0, 200.0, 1.5)
    editor: QLineEdit = QLineEdit(window)
    editor.show()
    editor.setFocus()
    app.processEvents()
    assert editor.hasFocus()
    QTest.keyClick(editor, Qt.Key.Key_2, Qt.KeyboardModifier.ControlModifier)
    QTest.keyClick(editor, Qt.Key.Key_1, Qt.KeyboardModifier.AltModifier)
    assert bookmark_in(document.sidecar, 2) is None
    assert view.view_pose() == pytest.approx((200.0, 200.0, 1.5), rel=1e-3)

    view.setFocus()
    QTest.keyClick(view, Qt.Key.Key_1, Qt.KeyboardModifier.AltModifier)
    assert view.view_pose() == pytest.approx((1000.0, 600.0, 0.4), rel=1e-3)


def test_recall_restores_both_views_when_one_is_hidden(bookmark_window: MainWindow, app: QApplication) -> None:
    window: MainWindow = bookmark_window
    view: MapView = window.view
    registry: Registry = window.controllers.registry
    window.view_host.show_workspace(WORKSPACE_3D)
    terrain: FakeTerrainView = window.terrain_view
    camera: EditorCamera = EditorCamera((1200.0, 800.0, 40.0), 50.0, 30.0, 900.0)
    terrain.camera = camera
    view.show_pose(1000.0, 600.0, 0.4)
    registry.run("view.bookmark_save_3")
    assert window.document.sidecar.bookmarks[0].pose_3d == Pose3D((1200.0, 800.0, 40.0), 50.0, 30.0, 900.0)

    terrain.camera = replace(camera, pitch_deg=70.0, yaw_deg=-50.0, distance=1200.0)
    view.show_pose(200.0, 200.0, 1.5)
    window.view_host.show_workspace(WORKSPACE_2D)
    registry.run("view.bookmark_go_3")
    assert view.view_pose() == pytest.approx((1000.0, 600.0, 0.4), rel=1e-3)
    window.view_host.show_workspace(WORKSPACE_3D)
    app.processEvents()
    assert terrain.camera.target == pytest.approx(camera.target)
    assert terrain.camera.pitch_deg == camera.pitch_deg
    assert terrain.camera.yaw_deg == camera.yaw_deg
    assert terrain.camera.distance == camera.distance

    view.show_pose(200.0, 200.0, 1.5)
    registry.run("view.bookmark_go_3")
    window.view_host.show_workspace(WORKSPACE_2D)
    app.processEvents()
    assert view.view_pose() == pytest.approx((1000.0, 600.0, 0.4), rel=1e-3)


def test_recalling_without_a_3d_view_keeps_the_pose_for_its_first_show(bookmark_window: MainWindow) -> None:
    window: MainWindow = bookmark_window
    document: MapDocument = window.document
    pose: Pose3D = Pose3D((1200.0, 800.0, 40.0), 50.0, 30.0, 900.0)
    document.set_sidecar(with_bookmark(document.sidecar, Bookmark(3, None, None, pose)), label="Load bookmark")
    window.view.show_pose(200.0, 200.0, 1.5)
    assert window.terrain_view is None
    window.controllers.registry.run("view.bookmark_go_3")
    assert window.terrain_view is None
    assert window.view.view_pose() == pytest.approx((200.0, 200.0, 1.5), rel=1e-3)
    window.view_host.show_workspace(WORKSPACE_3D)
    assert window.terrain_view.camera.target == pytest.approx(pose.target)
    assert window.terrain_view.camera.pitch_deg == pose.pitch_deg


def test_both_shells_show_the_bookmark_menu_and_filled_slots(bookmark_window: MainWindow, app: QApplication) -> None:
    window: MainWindow = bookmark_window
    menu: QMenu = window.bookmarks_menu
    slot_menu: QMenu = menu.actions()[0].menu()
    assert menu.menuAction() in window.view_menu.actions()
    assert [action.text() for action in slot_menu.actions()] == ["Go to", "Save here", "Clear"]
    assert not slot_menu.actions()[0].isEnabled()
    slot_menu.actions()[1].trigger()
    window.flush_chrome()
    menu.aboutToShow.emit()
    assert slot_menu.title() == "1 (saved)" and slot_menu.actions()[0].isEnabled()

    assert switch(window, app, "modern")[0]
    assert menu.menuAction() in window.view_menu.actions()
    slot_menu.actions()[-1].trigger()
    window.flush_chrome()
    menu.aboutToShow.emit()
    assert slot_menu.title() == "1" and not slot_menu.actions()[0].isEnabled()
