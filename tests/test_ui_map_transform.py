"""Transform menu gates, dialog values and document callbacks offscreen."""

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QDialog, QLabel

from tededit import kernel
from tededit.document import MapDocument
from tededit.ui import main_window
from tededit.ui.transform_dialogs import RotateMapDialog, ShiftMapDialog, ResizeMapDialog
from test_ui_editor import app, window
from test_map_transform import transform_map, canvas_map, make_map, fx


def test_menu_enabled_only_on_editable_land(window, transform_map):
    actions = (window.shift_map_action, window.rotate_map_action, window.resize_map_action)
    assert all(not action.isEnabled() for action in actions)
    tools = next(action.menu() for action in window.menuBar().actions() if action.text() == "&Tools")
    assert window.rotate_map_action in tools.actions()
    assert {window.shift_map_action, window.resize_map_action} <= set(
        window.shell.classic_menus.ted_edit_menus["tools"].actions())
    doc, _ = transform_map
    window.show_document(doc)
    assert all(action.isEnabled() for action in actions)
    window.show_model(doc.to_model())
    assert all(not action.isEnabled() for action in actions)
    window.show_document(MapDocument.from_bytes(fx.space_map(), "space.ted"))
    assert not window.shift_map_action.isEnabled() and not window.rotate_map_action.isEnabled()
    assert window.resize_map_action.isEnabled()
    doc.heights = None
    window.show_document(doc)
    assert all(not action.isEnabled() for action in actions)


def test_dialog_ranges_defaults_and_caveats(app):
    shift = ShiftMapDialog(16)
    assert (shift.dx.minimum(), shift.dx.maximum(), shift.dy.minimum(), shift.dy.maximum()) == (-16, 16, -16, 16)
    assert not shift.move_tracks.isChecked() and not shift.move_decals.isChecked()
    assert "Petroglyph" in " ".join(label.text() for label in shift.findChildren(QLabel))
    rotate = RotateMapDialog()
    assert 0 < rotate.angle.minimum() < rotate.angle.maximum() < 360
    assert rotate.angle.singleStep() == .5
    warning = " ".join(label.text() for label in rotate.findChildren(QLabel))
    for word in ("lossy", "resampled", "passability", "deleted", "re-baked", "Undo"):
        assert word in warning
    resize = ResizeMapDialog(63, 32)
    for spin in (resize.width_patches, resize.height_patches):
        assert (spin.minimum(), spin.maximum()) == (1, 20)
    assert (resize.width_patches.value(), resize.height_patches.value()) == (2, 1)
    assert "63 × 32 vertices" in resize.result_size.text()
    assert "1260 × 640 world units" in resize.result_size.text()
    resize.height_patches.setValue(3)
    assert "63 × 94 vertices" in resize.result_size.text()
    assert "1260 × 1880 world units" in resize.result_size.text()
    notes = " ".join(label.text() for label in resize.findChildren(QLabel))
    for text in ("Current size: 2 × 1 patches", "bottom-left", "Petroglyph", "Objects", "AI zones", "outside", "Undo"):
        assert text in notes


def test_shift_dialog_calls_document_and_refreshes(window, transform_map, monkeypatch):
    doc, _ = transform_map
    window.show_document(doc)
    calls = []
    original = doc.shift_map
    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)
    def accept(dialog):
        dialog.dx.setValue(3)
        dialog.dy.setValue(-2)
        dialog.move_tracks.setChecked(True)
        dialog.move_decals.setChecked(True)
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(doc, "shift_map", spy)
    monkeypatch.setattr(main_window.ShiftMapDialog, "exec", accept)
    window.shift_map_action.trigger()
    window.flush_chrome()
    # The protect-region confirm (Phase 8 X1) rides along on every transform.
    assert [(args, {k: v for k, v in kwargs.items() if k != "confirm"}) for args, kwargs in calls]         == [((3, -2), {"move_tracks": True, "move_decals": True})]
    assert callable(calls[0][1]["confirm"])
    assert window.model.objects == doc.objects and window.model.tracks == doc.tracks
    assert window.undo_action.isEnabled() and window.statusBar().currentMessage() == "Map shifted"


def test_rotate_dialog_calls_document_and_reports_deletions(window, transform_map, monkeypatch):
    doc, _ = transform_map
    window.show_document(doc)
    calls = []
    original = doc.rotate_map
    def spy(angle, **kwargs):
        calls.append(angle)
        return original(angle, **kwargs)
    monkeypatch.setattr(doc, "rotate_map", spy)
    monkeypatch.setattr(main_window.RotateMapDialog, "exec", lambda dialog: QDialog.DialogCode.Accepted)
    window.rotate_map_action.trigger()
    window.flush_chrome()
    assert calls == [90.]
    assert "1 object deleted" in window.statusBar().currentMessage()
    assert window.model.objects == doc.objects
    assert window.undo_action.isEnabled()


@pytest.mark.parametrize("kind", ["shift", "rotate", "resize"])
def test_cancel_and_refusal_change_nothing(window, transform_map, monkeypatch, kind):
    doc, raw = transform_map
    window.show_document(doc)
    dialog = getattr(main_window, kind.title() + "MapDialog")
    action = getattr(window, kind + "_map_action")
    monkeypatch.setattr(dialog, "exec", lambda dialog: QDialog.DialogCode.Rejected)
    action.trigger()
    assert doc.preview_bytes == raw and not doc.can_undo
    monkeypatch.setattr(dialog, "exec", lambda dialog: QDialog.DialogCode.Accepted)
    def refuse(*args, **kwargs):
        raise kernel.WriteRefusal(kind + "-refused", "Synthetic refusal")
    monkeypatch.setattr(doc, kind + "_map", refuse)
    action.trigger()
    assert kind + "-refused" in window.statusBar().currentMessage()
    assert doc.preview_bytes == raw and not doc.can_undo and not doc.dirty


def test_resize_dialog_calls_document_and_rebuilds_views(window, canvas_map, monkeypatch, app):
    from test_ui_gamedata import FakeTerrain
    from tededit.terrain import build_mesh

    doc, raw = canvas_map()
    window.show_document(doc)
    monkeypatch.setattr(main_window, "create_terrain_view", FakeTerrain)
    window.view_host.show_workspace("3d")
    terrain = window.terrain_view
    calls = []
    original = doc.resize_map
    def spy(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)
    def accept(dialog):
        dialog.width_patches.setValue(3)
        dialog.height_patches.setValue(1)
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(doc, "resize_map", spy)
    monkeypatch.setattr(main_window.ResizeMapDialog, "exec", accept)
    generation = window._map_generation
    window.resize_map_action.trigger()
    app.processEvents()
    assert calls == [(3, 1)]
    assert window.model.heights.shape == (32, 94)
    assert window._map_generation > generation
    assert window.view._raster.pixmap().size().toTuple() == (94, 32)
    assert window.view._zone_grid == (94, 32)
    assert window.view._raster.pos().y() == -32 + .5
    assert all(raster.shape == (32, 94, 4) for raster in window._rasters.values())
    assert terrain.models[-1].heights.shape == (32, 94)
    assert len(build_mesh(terrain.models[-1]).vertices) == 32 * 94
    assert window.undo_action.isEnabled() and window.statusBar().currentMessage() == "Map resized"
    window.undo_action.trigger()
    assert doc.preview_bytes == raw and window.model.heights.shape == (63, 63)
    assert window.view._raster.pixmap().size().toTuple() == (63, 63)
    assert terrain.models[-1].heights.shape == (63, 63)
    window.flush_chrome()
    window.redo_action.trigger()
    assert terrain.models[-1].heights.shape == (32, 94)
    window.view_host.show_workspace("2d")
    # A hidden 3D view refreshes when selected again.
    assert doc.resize_map(1, 1) and window._terrain_dirty
    window.view_host.show_workspace("3d")
    assert terrain.models[-1].heights.shape == (32, 32)


def test_resize_dialog_same_size_reports_unchanged(window, canvas_map, monkeypatch):
    doc, raw = canvas_map()
    window.show_document(doc)
    monkeypatch.setattr(main_window.ResizeMapDialog, "exec", lambda dialog: QDialog.DialogCode.Accepted)
    window.resize_map_action.trigger()
    assert doc.preview_bytes == raw and not doc.can_undo
    assert window.statusBar().currentMessage() == "Map unchanged"
