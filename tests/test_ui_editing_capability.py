"""Capability readiness is checked at presentation, including Legacy retries."""
import numpy as np
import pytest

from tededit.ui import main_window
from tededit.ui.recovery import RendererRecovery, DELIVERED_EDITING
from test_ui_shells import app, fake_3d, make_map, make_window, map_window, FakeTerrainView, run_until
from test_ui_recovery import settle
from test_ui_interface_switch import switch


class LimitedView(FakeTerrainView):
    def editing_capabilities(self):
        return frozenset({"pick_terrain"})


class MissingDragView(FakeTerrainView):
    def editing_capabilities(self):
        return DELIVERED_EDITING - {"drag_objects"}


class InitializingView(FakeTerrainView):
    ready = False
    def editing_capabilities(self):
        return DELIVERED_EDITING if self.ready else frozenset()
    def expect_first_present(self):
        self.ready = True
        super().expect_first_present()


def test_recovery_requires_object_capabilities(map_window, app, monkeypatch):
    window = map_window
    document = window.document
    window.settings.setValue("interface", "modern")
    before = (document.preview_bytes, document.dirty, tuple(document.history.labels))
    monkeypatch.setattr(main_window, "create_terrain_view", MissingDragView)
    assert "drag_objects" in RendererRecovery.check_editing(MissingDragView.__new__(MissingDragView))
    window.apply_saved_interface()
    settle(window, app)
    assert window.shell.name == "legacy" and window.view_host.current_workspace() == "2d"
    assert window.session.map_document is document
    assert window.settings.value("interface") == "modern"
    assert before == (document.preview_bytes, document.dirty, tuple(document.history.labels))


class MissingZoneView(FakeTerrainView):
    def editing_capabilities(self):
        return DELIVERED_EDITING - {"zone_overlays"}


def test_recovery_refuses_view_missing_zone_overlays(map_window, app, monkeypatch):
    window = map_window
    window.settings.setValue("interface", "modern")
    monkeypatch.setattr(main_window, "create_terrain_view", MissingZoneView)
    assert RendererRecovery.check_editing(MissingZoneView.__new__(MissingZoneView)) == (
        "The 3D view cannot edit: missing zone_overlays")
    window.apply_saved_interface()
    settle(window, app)
    assert window.shell.name == "legacy" and window.view_host.current_workspace() == "2d"


def test_check_editing_lists_missing_support():
    assert RendererRecovery.check_editing(LimitedView.__new__(LimitedView)) == (
        "The 3D view cannot edit: missing " + ", ".join(sorted(DELIVERED_EDITING - {"pick_terrain"})))


@pytest.mark.parametrize("stage", ["startup", "swap", "replacement", "retry"])
def test_missing_editing_preserves_session_and_preference(map_window, app, monkeypatch, stage):
    from tededit.cinematic import CinematicDocument
    from tededit.replay import ReplayDocument
    from test_ui_recovery import edited
    window = map_window
    document = window.document
    # Brush edits are deferred in preview_bytes; stage through the real save
    # gates without saving or changing history.
    pre_edit_bytes = document.autosave_job()()
    edited(window)
    cinematic = CinematicDocument.new(); cinematic.add_key(0, 10)
    replay = ReplayDocument.new(str(window.document.path)); replay.add_entry("Move", 5, 0, [])
    window.session.set_document("cinematic", cinematic)
    window.session.set_document("replay", replay)
    window.settings.setValue("interface", "modern")
    before = tuple((window.session.document(kind),
        getattr(window.session.document(kind), "history", None),
        getattr(window.session.document(kind), "path", None)) for kind in ("map", "cinematic", "replay"))
    map_bytes = document.autosave_job()()
    planes = {name: None if (plane := getattr(document, name)) is None else plane.copy()
              for name in ("heights", "layers", "passability")}
    labels = tuple(document.history.labels)
    state = tuple((doc.dirty, doc.can_undo, doc.can_redo) for doc, _, _ in before)
    cinematic_bytes, replay_bytes = cinematic.tec.to_bytes(), replay.to_bytes()
    assert map_bytes != pre_edit_bytes and labels and document.dirty
    if stage == "replacement":
        assert switch(window, app, "modern") == (True, "")
    monkeypatch.setattr(main_window, "create_terrain_view", LimitedView)
    if stage == "startup":
        window.apply_saved_interface()
    elif stage == "swap":
        switch(window, app, "modern")
    elif stage == "replacement":
        window.set_terrain_renderer("OpenGL")
    else:
        window.renderer_failure = "failed before retry"
        window.renderer_recovery.retry()
    settle(window, app)
    run_until(app, lambda: not window.renderer_recovery.retry_pending)
    assert window.shell.name == "legacy" and window.view_host.current_workspace() == "2d"
    assert "brush_ring" in window.renderer_failure and "stroke" in window.renderer_failure
    assert window.settings.value("interface") == "modern"
    for kind, (doc, history, path) in zip(("map", "cinematic", "replay"), before):
        current = window.session.document(kind)
        assert current is doc
        assert getattr(current, "history", None) is history
        assert getattr(current, "path", None) == path
    assert document.autosave_job()() == map_bytes
    for name, plane in planes.items():
        if plane is None:
            assert getattr(document, name) is None
        else:
            np.testing.assert_array_equal(getattr(document, name), plane, err_msg=name)
    assert tuple(document.history.labels) == labels
    assert tuple((doc.dirty, doc.can_undo, doc.can_redo) for doc, _, _ in before) == state
    assert cinematic.tec.to_bytes() == cinematic_bytes
    assert replay.to_bytes() == replay_bytes
    assert "3D view restored" not in window.statusBar().currentMessage()
    assert document.undo()
    assert document.autosave_job()() == pre_edit_bytes
    assert document.redo()
    assert document.autosave_job()() == map_bytes


def test_retry_capabilities_become_ready_after_initialization(map_window, app, monkeypatch):
    InitializingView.ready = False
    window = map_window
    window.renderer_failure = "old reason"
    monkeypatch.setattr(main_window, "create_terrain_view", InitializingView)
    assert window.renderer_recovery.retry()
    run_until(app, lambda: not window.renderer_recovery.retry_pending)
    assert window.view_host.current_workspace() == "3d" and not window.renderer_failure
