"""D10 / Decision 14: the light variant is applied live to every Modern root,
persisted as themeVariant and never touches Legacy (Phase 5 M4 verification criteria)."""

import os
from time import perf_counter

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QDockWidget, QWidget

from tededit.ui.theme import THEME_PROPERTY, default_variant, set_default_variant, unthemed_widgets
from tededit.ui.theme import tokens as tk
from tededit.ui.theme.widgets import _tokens
from editing_helpers import app, fake_3d, make_window, settings_map  # noqa: F401
from test_ui_interface_switch import switch


@pytest.fixture(autouse=True)
def dark_default():
    """The process-wide default variant is the current Modern shell's; a
    window left open in light must not theme the next test's trees."""
    yield
    set_default_variant("dark")
    assert default_variant() == "dark"


def variants(root, exempt=()):
    """The variants in root's tree, leaving out the window's views (exempt)
    unless the root itself lives inside one (the overlay groups)."""
    skipped = set()
    for widget in exempt:
        skipped.add(widget)
        skipped.update(widget.findChildren(QWidget))
    if root in skipped:
        skipped = set()
    return {w.property("tedThemeVariant") for w in (root, *root.findChildren(QWidget))
            if w not in skipped and not w.objectName().startswith("qt_")}


def modern_roots(window):
    roots = list(window.shell.theme_roots())
    palette = getattr(window, "command_palette", None)
    if palette is not None:
        roots.append(palette)
    return roots


def busy_modern(window, app):
    """Modern with the Cinematics page pinned, the Environment page prebuilt
    and hidden, a hint and a toast open and the palette built."""
    assert switch(window, app, "modern") == (True, "")
    shell = window.shell
    panel = shell.right_panel
    assert shell.activate_entry("Cinematics")
    panel.focus_details("cinematics")
    panel.pin(True)
    if "environment" not in panel.pages:
        panel._build_page("environment").hide()
    assert "environment" in panel.pages and not panel.pages["environment"][0].isVisible()
    shell.hint.book.reset()
    assert shell.hint.activate("Cinematics") and shell.hint.isVisible()
    shell.toasts.show_status("warning", "A toast")
    assert shell.toasts.messages == ("A toast",)
    window.open_palette()
    assert window.command_palette.isVisible()
    app.processEvents()
    return shell


def test_variant_switch_rethemes_every_root_and_leaves_legacy_alone(make_window, app, settings_map):
    window = make_window()
    doc, _raw = settings_map
    window.show_document(doc)
    docks = window.findChildren(QDockWidget)
    assert docks and all(dock.property(THEME_PROPERTY) is None for dock in docks)
    shell = busy_modern(window, app)
    session = window.controllers.session_controller
    exempt = window.view_host.view_widgets()
    assert session.get("theme") == "dark"
    for root in modern_roots(window):
        assert variants(root, exempt) == {"dark"}, (root.objectName(), variants(root, exempt))
    assert session.set("theme", "light")
    app.processEvents()
    assert shell.variant == "light"
    for root in modern_roots(window):
        assert variants(root, exempt) == {"light"}, root.objectName()
        assert unthemed_widgets(root, exempt) == [], root.objectName()
    assert _tokens(shell.rail_buttons["Height"]).palette is tk.LIGHT
    assert _tokens(shell.status).palette is tk.LIGHT
    assert shell.root.property("tedThemeSheet") == "light" and shell.hint.property("tedThemeSheet") == "light"
    assert window.settings.value("themeVariant") == "light"
    assert shell.name == "modern" and shell is window.shell               # a window action, never a swap
    assert all(dock.property(THEME_PROPERTY) is None for dock in docks)   # Legacy untouched
    # A page built after the switch is light too.
    assert shell.activate_entry("Decals")
    panel = shell.right_panel
    panel.pin(False)
    panel.focus_details("decals")
    app.processEvents()
    assert variants(panel.pages["decals"][0]) == {"light"}
    assert session.set("theme", "dark")
    app.processEvents()
    assert all(variants(root, exempt) == {"dark"} for root in modern_roots(window))
    assert _tokens(shell.rail_buttons["Height"]).palette is tk.DARK


def test_variant_persists_and_restores(make_window, app, settings_map):
    window = make_window()
    doc, _raw = settings_map
    window.show_document(doc)
    session = window.controllers.session_controller
    assert window.command_actions["theme.light"].isEnabled() and not window.command_actions["theme.dark"].isEnabled()
    window.command_actions["theme.light"].trigger()                 # View > Theme > Light, from Legacy too
    app.processEvents()
    assert session.get("theme") == "light" and window.settings.value("themeVariant") == "light"
    assert not window.command_actions["theme.light"].isEnabled() and window.command_actions["theme.dark"].isEnabled()
    assert switch(window, app, "modern") == (True, "")
    assert window.shell.variant == "light"                           # built light from the setting
    exempt = window.view_host.view_widgets()
    assert all(variants(root, exempt) == {"light"} for root in modern_roots(window))
    window.settings.sync()
    second = make_window()                                           # the next launch: the same settings scope
    assert second.controllers.session_controller.get("theme") == "light"
    second.show_document(doc)
    assert switch(second, app, "modern") == (True, "")
    assert second.shell.variant == "light"
    assert second.controllers.session_controller.set("theme", "dark")
    assert second.settings.value("themeVariant") == "dark"


def test_variant_switch_budget(make_window, app, settings_map):
    """Informational offscreen (Decision 18: 300 ms on the real map, natively in M5)."""
    window = make_window()
    doc, _raw = settings_map
    window.show_document(doc)
    busy_modern(window, app)
    session = window.controllers.session_controller
    start = perf_counter()
    assert session.set("theme", "light")
    app.processEvents()
    elapsed = (perf_counter() - start) * 1000.
    print(f"theme switch: {elapsed:.0f} ms offscreen")
    assert elapsed < 5000.


def test_palette_built_in_legacy_follows_the_theme(make_window, app, settings_map):
    """Light theme, Modern, Legacy, Ctrl+K (the palette is built under no
    themed parent), Modern again: the palette is light, and so is a palette
    built in Legacy after a theme change made there."""
    window = make_window()
    doc, _raw = settings_map
    window.show_document(doc)
    session = window.controllers.session_controller
    assert session.set("theme", "light")
    assert switch(window, app, "modern") == (True, "")
    assert switch(window, app, "legacy") == (True, "")
    assert default_variant() == "light"
    assert window.controllers.registry.run("palette.open")           # Ctrl+K from Legacy
    palette = window.command_palette
    assert variants(palette) == {"light"}
    palette.close()
    assert switch(window, app, "modern") == (True, "")
    assert window.shell.variant == "light" and variants(palette) == {"light"}
    assert switch(window, app, "legacy") == (True, "")
    assert session.set("theme", "dark")                              # changed from Legacy
    assert default_variant() == "dark"
    window.command_palette.deleteLater()
    window.command_palette = None
    app.processEvents()
    assert window.controllers.registry.run("palette.open")
    palette = window.command_palette
    assert variants(palette) == {"dark"}
    palette.close()
    assert switch(window, app, "modern") == (True, "")
    assert window.shell.variant == "dark" and variants(palette) == {"dark"}
    window.close()
    assert default_variant() == "dark"
