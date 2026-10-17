"""Capability readiness is checked at presentation, including Legacy retries."""
import pytest

from tededit.ui import main_window
from tededit.ui.recovery import RendererRecovery, DELIVERED_EDITING
from test_ui_shells import app, fake_3d, make_map, make_window, map_window, FakeTerrainView, run_until
from test_ui_recovery import settle
from test_ui_interface_switch import switch


class LimitedView(FakeTerrainView):
    def editing_capabilities(self):
        return frozenset({"pick_terrain"})


def test_check_editing_lists_missing_support():
    assert RendererRecovery.check_editing(LimitedView.__new__(LimitedView)) == (
        "The 3D view cannot edit: missing brush_ring, stroke")


@pytest.mark.parametrize("stage", ["startup", "swap", "replacement", "retry"])
def test_missing_editing_preserves_session_and_preference(map_window, app, monkeypatch, stage):
    from tededit.cinematic import CinematicDocument
    from tededit.replay import ReplayDocument
    from test_ui_recovery import edited
    window = map_window
    edited(window)
    cinematic = CinematicDocument.new(); cinematic.add_key(0, 10)
    replay = ReplayDocument.new(str(window.document.path)); replay.add_entry("Move", 5, 0, [])
    window.session.set_document("cinematic", cinematic)
    window.session.set_document("replay", replay)
    window.settings.setValue("interface", "modern")
    before = tuple((window.session.document(kind),
        getattr(window.session.document(kind), "history", None),
        getattr(window.session.document(kind), "path", None)) for kind in ("map", "cinematic", "replay"))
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
    assert window.shell.name == "legacy" and window.view_host.current_workspace() == 0
    assert "brush_ring" in window.renderer_failure and "stroke" in window.renderer_failure
    assert window.settings.value("interface") == "modern"
    assert tuple((window.session.document(kind), getattr(window.session.document(kind), "history", None),
        getattr(window.session.document(kind), "path", None)) for kind in ("map", "cinematic", "replay")) == before
    assert "3D view restored" not in window.statusBar().currentMessage()


def test_retry_capabilities_become_ready_after_initialization(map_window, app, monkeypatch):
    class InitializingView(FakeTerrainView):
        ready = False
        def editing_capabilities(self):
            return DELIVERED_EDITING if self.ready else frozenset()
        def expect_first_present(self):
            self.ready = True
            super().expect_first_present()
    window = map_window
    window.renderer_failure = "old reason"
    monkeypatch.setattr(main_window, "create_terrain_view", InitializingView)
    assert window.renderer_recovery.retry()
    run_until(app, lambda: not window.renderer_recovery.retry_pending)
    assert window.view_host.current_workspace() == 1 and not window.renderer_failure
