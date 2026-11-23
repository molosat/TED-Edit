"""Native check of the journey step API's real input (tests/journeys/real_input.py, steps.py):
real SendInput clicks through a command's menu chain on a real window. Native only: run
without QT_QPA_PLATFORM through tools/run_natives.py (docs/testing-natives.md). Moves the
real cursor and needs the window in the foreground on an awake display."""

from __future__ import annotations

import sys
import winreg
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from PySide6.QtCore import QRect

pytestmark = pytest.mark.native_windows

if sys.platform != "win32":
    pytest.skip("Windows only", allow_module_level=True)

from test_document_save import make_map  # noqa: F401  (fixture)
from test_native_ui_modern import app, make_window, wait_for  # noqa: F401  (fixtures)

from tededit.document import MapDocument
from tededit.ui.main_window import MainWindow
from tests.journeys.controls import (
    CommandRoute,
    find_command_route,
    global_rect,
    resolve_command,
)
from tests.journeys.real_input import bring_window_to_foreground
from tests.journeys.steps import click_command, is_window_foreground

TEDEDIT_REGISTRY_KEY = r"Software\tededit"
FIXTURE_MAP_CELLS = 14
INTERFACE_SWAP_TIMEOUT_MS = 20000


def read_registry_tree(path: str) -> dict[str, object]:
    """Every value under HKCU\\``path``, keyed by subkey path and value name; empty if absent."""
    try:
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, path)
    except FileNotFoundError:
        return {}
    tree: dict[str, object] = {}
    with key:
        subkey_count, value_count, _modified = winreg.QueryInfoKey(key)
        for index in range(value_count):
            name, value, _kind = winreg.EnumValue(key, index)
            tree[f"{path}\\{name}"] = value
        for index in range(subkey_count):
            tree.update(read_registry_tree(f"{path}\\{winreg.EnumKey(key, index)}"))
    return tree


@pytest.fixture
def registry_unchanged() -> Iterator[None]:
    before: dict[str, object] = read_registry_tree(TEDEDIT_REGISTRY_KEY)
    yield
    assert read_registry_tree(TEDEDIT_REGISTRY_KEY) == before, "the test wrote to the user's tededit registry key"


def is_shell_settled(window: MainWindow, name: str) -> bool:
    return window.shell.name == name and window.interface_switcher.pending is None


def test_real_click_triggers_command(registry_unchanged: None,
                                     make_window: Callable[..., MainWindow],  # noqa: F811
                                     make_map: Callable[..., tuple[MapDocument, bytes]]) -> None:  # noqa: F811
    window: MainWindow = make_window("OpenGL")
    document, _raw = make_map(FIXTURE_MAP_CELLS, FIXTURE_MAP_CELLS, lighting=True)
    assert window.open_map(Path(document.path))
    window.apply_saved_interface()
    assert wait_for(lambda: is_shell_settled(window, "modern"), INTERFACE_SWAP_TIMEOUT_MS), "Modern never mounted"
    bring_window_to_foreground(window)
    if not is_window_foreground(window):
        pytest.fail("the window could not be brought to the foreground for real input")

    # Modern has no button for interface.legacy (its toggle switch is wired by code), so
    # the route is a menu chain and the first click is a menu-bar entry.
    route: CommandRoute = find_command_route(window, "interface.legacy")
    assert route.button is None and len(route.menus) >= 1, route
    first_click: QRect = resolve_command(window, "interface.legacy")
    assert global_rect(window.menuBar()).contains(first_click), first_click
    click_command(window, "interface.legacy")

    menu_path: str = " > ".join(menu.title().replace("&", "") for menu in route.menus)
    assert wait_for(lambda: is_shell_settled(window, "legacy"), INTERFACE_SWAP_TIMEOUT_MS), (
        f"clicking {menu_path} > {route.action.text()} did not switch to Legacy")
