"""Verify persistence and menu wiring for the outside-bounds layer."""

# ruff: noqa: F811

from collections.abc import Callable

import pytest
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication
from test_ui_interface_switch import switch
from test_ui_shells import (  # noqa: F401
    FakeTerrainView,
    app,
    fake_3d,
    make_map,
    make_window,
    map_window,
)

from tededit.overlay_shapes import WorldBounds
from tededit.overlay_style import MODERN_STYLE
from tededit.ui.main_window import MainWindow

OUTSIDE_DIM = "outside_dim_visible"
OUTSIDE_DIM_SETTINGS_KEY = "view/outside_dim_visible"
PLAYABLE_BOUNDS: WorldBounds = ((80.0, 80.0), (160.0, 160.0))


def test_outside_dim_layer_defaults_off_and_persists(
    map_window: MainWindow, make_window: Callable[[], MainWindow]
) -> None:
    controller = map_window.controllers.view
    assert controller.get(OUTSIDE_DIM) is False
    assert controller.state("outside_dim") == (False, MODERN_STYLE.outside_dim_ratio)
    assert controller.set(OUTSIDE_DIM, True)
    assert map_window.settings.value(OUTSIDE_DIM_SETTINGS_KEY, type=bool)
    assert make_window().controllers.view.get(OUTSIDE_DIM) is True


def test_outside_dim_view_and_layers_menus_share_state(
    map_window: MainWindow, app: QApplication
) -> None:
    assert switch(map_window, app, "modern") == (True, "")
    view_action: QAction = map_window.outside_dim_action
    layers_action: QAction = map_window.shell.layer_menu.items["outside_dim"]
    assert view_action in map_window.view_menu.actions()
    assert view_action.isEnabled() and layers_action.isEnabled()
    layers_action.trigger()
    assert view_action.isChecked()
    view_action.trigger()
    assert not layers_action.isChecked()
    assert map_window.controllers.view.get(OUTSIDE_DIM) is False


def test_new_terrain_view_receives_current_bounds_and_dim_state(
    map_window: MainWindow,
    fake_3d: type[FakeTerrainView],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shown_bounds: list[WorldBounds | None] = []
    dim_states: list[bool] = []

    def set_bounds(_view: FakeTerrainView, bounds: WorldBounds | None) -> None:
        shown_bounds.append(bounds)

    def set_dim(_view: FakeTerrainView, visible: bool) -> None:
        dim_states.append(visible)

    monkeypatch.setattr(fake_3d, "set_playable_bounds", set_bounds, raising=False)
    monkeypatch.setattr(fake_3d, "set_outside_dim_visible", set_dim, raising=False)
    monkeypatch.setattr(map_window.document, "playable_bounds", lambda: PLAYABLE_BOUNDS)
    assert map_window.controllers.view.set(OUTSIDE_DIM, True)
    map_window.view_host.show_workspace("3d")
    assert shown_bounds[-1] == PLAYABLE_BOUNDS
    assert dim_states[-1] is True
