"""D10 / Decision 14: the light variant is applied live to every Modern root,
persisted as themeVariant and never touches Legacy (Phase 5 M4 verification criteria)."""

import os
from collections import Counter
from time import perf_counter, sleep

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QDockWidget, QWidget

from tededit.ui.shells.right_panel import PREBUILT
from tededit.ui.theme import THEME_PROPERTY, default_variant, set_default_variant, unthemed_widgets
from tededit.ui.theme import tokens as tk
from tededit.ui.theme.widgets import _tokens
from editing_helpers import app, fake_3d, make_window, settings_map  # noqa: F401
from test_ui_interface_switch import switch

# Sheet roots a busy switch re-sheets: the shell trees, the chrome parts, the
# hint, the thumbnail pill and the overlay groups (no hidden tree among them);
# the layer chip grid is gone from the view and the
# shared menu bar takes the variant's sheet instead (item 21).
SWITCH_SHEET_ROOTS = 13


@pytest.fixture(autouse=True)
def dark_default():
    """The process-wide default variant is the current Modern shell's; a
    window left open in light must not theme the next test's trees."""
    yield
    set_default_variant("dark")
    assert default_variant() == "dark"


def sheets(root):
    """The variants of the sheets in root's tree (None-carrying widgets inherit)."""
    return {w.property("tedThemeSheet") for w in (root, *root.findChildren(QWidget))
            if w.property("tedThemeSheet") is not None}


def luminance(widget):
    """The mean luminance of the widget's own pixels (its grab, offscreen too)."""
    import numpy as np
    from PySide6.QtGui import QImage
    image = widget.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    pixels = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine() // 4, 4)
    rgb = pixels[:, :image.width(), :3].astype(float)
    return float((rgb[..., 0] * .299 + rgb[..., 1] * .587 + rgb[..., 2] * .114).mean())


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
            if w not in skipped and (w is root or not w.objectName().startswith("qt_"))}   # a qt_ root: the splitter handle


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
    environment = panel.pages["environment"][0]
    assert not environment.isVisible() and environment.parentWidget() is panel.stack   # hidden pages stay in the stack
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
    # Legacy's docks carry the Classic mark (the recorded test results), never the Modern theme.
    assert docks and all(dock.property(THEME_PROPERTY) == "classic" for dock in docks)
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
    # The stable host's panel splitter handle is sheeted on its own between
    # the view and the panel (review of an earlier PR, finding 3): it follows too.
    handle = window.view_host.frame.panel_splitter.handle(1)
    assert handle in shell.theme_roots() and handle.property("tedThemeVariant") == "light"
    assert handle.property("tedThemeSheet") == "light"
    assert _tokens(shell.rail_buttons["Height"]).palette is tk.LIGHT
    assert _tokens(shell.status).palette is tk.LIGHT
    assert shell.root.property("tedThemeSheet") == "light" and shell.hint.property("tedThemeSheet") == "light"
    assert window.settings.value("themeVariant") == "light"
    assert shell.name == "modern" and shell is window.shell               # a window action, never a swap
    assert all(dock.property(THEME_PROPERTY) == "classic" for dock in docks)   # Legacy untouched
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
    assert handle.property("tedThemeSheet") == "dark"
    assert _tokens(shell.rail_buttons["Height"]).palette is tk.DARK


def prebuilt(panel):
    return all(cid in panel.pages and not any(getattr(c, "_deferred", False) for c in panel.pages[cid][1].values())
               for cid in PREBUILT)


def settle_prebuild(panel):
    """Finish the right panel's idle prebuild now. Its timer fires
    PREBUILD_DELAY_MS after the switch to Modern, so in a slow run it lands
    inside a later measurement and builds the Events page there: a first
    theming of a new tree, whose combo popups (windows) get their own style
    by design. That is lazy creation, not the variant switch."""
    panel._prebuild_timer.stop()
    for _ in range(4 * len(PREBUILT)):
        if prebuilt(panel):
            break
        panel.prebuild()
    assert prebuilt(panel), sorted(panel.pages)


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


def test_variant_switch_sheets_each_visible_root_once_and_skips_hidden_trees(make_window, app, settings_map,
                                                                             monkeypatch):
    """The switch is the sheet passes and nothing else: no setStyle (the
    variants share every metric; the colours come from the sheet, the root
    palettes and the properties), one setStyleSheet per visible sheet root,
    none on a parked page, a closed palette or a closed dialog, which stay
    tagged with the old variant until shown."""
    window = make_window()
    doc, _raw = settings_map
    window.show_document(doc)
    shell = busy_modern(window, app)
    assert window.controllers.registry.run("settings.thumbnails")
    dialog = window.thumbnail_settings_dialog
    dialog.close()
    window.command_palette.close()
    app.processEvents()
    panel = shell.right_panel
    settle_prebuild(panel)   # every PREBUILT page built (hidden), so the switch parks them all
    app.processEvents()
    environment = panel.pages["environment"][0]
    styled, sheets = Counter(), Counter()
    set_style, set_sheet = QWidget.setStyle, QWidget.setStyleSheet

    def style(widget, value):
        styled[widget] += 1
        return set_style(widget, value)

    def sheet(widget, value):
        sheets[widget] += 1
        return set_sheet(widget, value)

    monkeypatch.setattr(QWidget, "setStyle", style)
    monkeypatch.setattr(QWidget, "setStyleSheet", sheet)
    session = window.controllers.session_controller
    assert session.set("theme", "light")
    parked = environment.parentWidget() is panel.parked and variants(environment) == {"dark"}   # out of the pass
    app.processEvents()
    assert shell.variant == "light"
    assert not styled, [w.objectName() for w in styled]
    repeated = {w.objectName(): n for w, n in sheets.items() if n != 1}
    assert not repeated, repeated
    # The stable host's storage root and the idle thumbnail pill are sheeted
    # hidden: they are the trees things get parked under, and near-empty.
    hidden = {w: len(w.findChildren(QWidget)) for w in sheets if not w.isVisible()}
    assert set(hidden) <= {shell.root, shell.thumbnail_pill}, [w.objectName() for w in hidden]
    assert all(count <= 2 for count in hidden.values()), {w.objectName(): n for w, n in hidden.items()}
    assert len(sheets) <= SWITCH_SHEET_ROOTS, sorted(w.objectName() for w in sheets)
    exempt = window.view_host.view_widgets()
    for root in shell.theme_roots():
        assert variants(root, exempt) == {"light"}, root.objectName()
    assert parked
    assert variants(window.command_palette) == {"dark"} and variants(dialog) == {"dark"}
    assert environment not in sheets and window.command_palette not in sheets and dialog not in sheets
    deadline = perf_counter() + 5            # back under the stack after the switch, in the new variant
    while environment.parentWidget() is not panel.stack and perf_counter() < deadline:
        app.processEvents()
        sleep(.01)
    assert environment.parentWidget() is panel.stack and environment.isHidden()
    assert variants(environment) == {"light"} and environment not in sheets


def test_deferred_trees_show_the_new_variant_when_first_shown(make_window, app, settings_map):
    """After a switch made while they were hidden, the prebuilt Environment
    page, the palette and the Thumbnails dialog each come up in the new
    variant on their next show, with nothing in them left unthemed."""
    window = make_window()
    doc, _raw = settings_map
    window.show_document(doc)
    shell = busy_modern(window, app)
    assert window.controllers.registry.run("settings.thumbnails")
    dialog = window.thumbnail_settings_dialog
    dialog.close()
    window.command_palette.close()
    app.processEvents()
    panel = shell.right_panel
    environment = panel.pages["environment"][0]
    session = window.controllers.session_controller
    assert session.set("theme", "light")
    assert environment.parentWidget() is panel.parked and variants(environment) == {"dark"}
    panel.focus_details("environment")               # shown before the idle reattach: it attaches now
    app.processEvents()
    assert environment.isVisible() and environment.parentWidget() is panel.stack
    assert variants(environment) == {"light"} and unthemed_widgets(environment) == []
    assert environment.property("tedThemeSheet") is None                  # the panel's sheet, inherited
    cinematics = panel.pages["cinematics"][0]
    assert cinematics.parentWidget() is panel.stack and variants(cinematics) == {"light"}   # was shown at the switch
    assert window.open_palette()
    assert window.command_palette.isVisible() and variants(window.command_palette) == {"light"}
    assert unthemed_widgets(window.command_palette) == []
    window.command_palette.close()
    assert window.controllers.registry.run("settings.thumbnails")
    assert dialog.isVisible() and variants(dialog) == {"light"} and dialog.property("tedThemeSheet") == "light"
    dialog.close()
    assert session.set("theme", "dark")                                   # and back, pages swapping again
    app.processEvents()
    panel.focus_details("cinematics")
    app.processEvents()
    assert variants(cinematics) == {"dark"} and unthemed_widgets(cinematics) == []
    assert variants(environment) == {"dark"}                              # was visible at the switch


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


def test_thumbnail_settings_dialog_follows_the_theme(make_window, app, settings_map):
    """Settings > Thumbnails is a Modern-themed window the main window owns
   : opened dark, it turns light with the shell; opened
    from Legacy after a change to light, it is light when Modern returns."""
    window = make_window()
    doc, _raw = settings_map
    window.show_document(doc)
    session = window.controllers.session_controller
    assert switch(window, app, "modern") == (True, "")
    assert window.controllers.registry.run("settings.thumbnails")
    dialog = window.thumbnail_settings_dialog
    assert dialog.isVisible() and variants(dialog) == {"dark"}
    # The page sheets itself at construction under the then-unthemed dialog
    # (review of an earlier PR, finding 1): the switch must re-sheet it too, or it
    # keeps painting dark under light properties.
    assert sheets(dialog) == {"dark"} and window.thumbnail_settings_page.property("tedThemeSheet") == "dark"
    dark_luminance = luminance(dialog)
    assert session.set("theme", "light")
    app.processEvents()
    assert variants(dialog) == {"light"} and dialog.property("tedThemeSheet") == "light"
    assert sheets(dialog) == {"light"}, [(w.objectName() or type(w).__name__, w.property("tedThemeSheet"))
                                        for w in (dialog, *dialog.findChildren(QWidget)) if w.property("tedThemeSheet")]
    light_luminance = luminance(dialog)
    assert light_luminance > 160. > 90. > dark_luminance, (dark_luminance, light_luminance)
    dialog.close()
    assert switch(window, app, "legacy") == (True, "")
    assert session.set("theme", "dark")
    assert window.controllers.registry.run("settings.thumbnails")    # the same dialog, re-shown in Legacy
    assert variants(dialog) == {"dark"}
    assert session.set("theme", "light")                               # changed from Legacy, dialog open
    assert variants(dialog) == {"dark"}                                # Legacy applies nothing...
    assert switch(window, app, "modern") == (True, "")
    assert variants(dialog) == {"light"}                               # ...Modern's mount catches up
    dialog.close()


def test_last_theme_switch_before_a_close_persists(make_window, app, settings_map):
    """The window writes themeVariant on every session.theme change, so the
    last switch before a close is what the next launch reads: light then dark
    persists dark, and nothing at the close writes anything else."""
    from PySide6.QtCore import QSettings
    from tededit.ui import main_window
    writes = []
    original = QSettings.setValue

    def recorded(self, key, value):
        if key == "themeVariant":
            writes.append(value)
        return original(self, key, value)
    window = make_window()
    doc, _raw = settings_map
    window.show_document(doc)
    assert switch(window, app, "modern") == (True, "")
    session = window.controllers.session_controller
    patch = pytest.MonkeyPatch()
    patch.setattr(QSettings, "setValue", recorded)
    try:
        assert session.set("theme", "light")
        app.processEvents()
        assert session.set("theme", "dark")
        app.processEvents()
        assert writes == ["light", "dark"] and window.settings.value("themeVariant") == "dark"
        assert window.close()
        app.processEvents()
        window.deleteLater()
        app.processEvents()
        assert writes == ["light", "dark"]                                 # the close wrote nothing
        assert main_window.QSettings("tededit", "tededit").value("themeVariant") == "dark"
        second = make_window()                                             # the next launch reads dark
        assert second.controllers.session_controller.get("theme") == "dark"
        assert second.controllers.session_controller.set("theme", "light")
        assert second.close()
        app.processEvents()
        assert main_window.QSettings("tededit", "tededit").value("themeVariant") == "light"
    finally:
        patch.undo()


def test_closing_one_of_two_windows_keeps_the_default(make_window, app, settings_map):
    """The default variant belongs to the live session: closing a second
    window leaves the survivor's variant; the last close resets to dark."""
    first = make_window()
    second = make_window()
    doc, _raw = settings_map
    first.show_document(doc)
    assert first.controllers.session_controller.set("theme", "light")
    assert default_variant() == "light"
    assert second.close() and default_variant() == "light"
    assert first.close() and default_variant() == "dark"


def test_tool_details_swaps_never_reparent_a_page(make_window, app, settings_map, monkeypatch):
    """A page swap is a hide and a show: no page leaves the stack, so a
    reopen never pays a re-polish (the Phase 4 reopen budget, 30 ms natively).
    Only a theme switch parks the hidden pages, and they come back at idle."""
    window = make_window()
    doc, _raw = settings_map
    window.show_document(doc)
    shell = busy_modern(window, app)
    window.command_palette.close()
    panel = shell.right_panel
    panel.pin(False)
    moved = []
    set_parent = QWidget.setParent

    def reparent(widget, *args):
        if widget in [page for page, _controls in panel.pages.values()]:
            moved.append(widget)
        return set_parent(widget, *args)

    monkeypatch.setattr(QWidget, "setParent", reparent)
    for page in ("environment", "cinematics", "environment", "cinematics"):
        panel.focus_details(page)
        app.processEvents()
    assert moved == []
    assert all(page.parentWidget() is panel.stack for page, _controls in panel.pages.values())
    for _bar_page, *_ in shell.context_bar.pages.values():
        assert _bar_page.parentWidget() is shell.context_bar


def test_pages_parked_before_a_swap_to_legacy_come_back_after_it(make_window, app, settings_map):
    """A theme switch then a swap to Legacy inside the reattach delay: the
    parked Tool Details and context-bar pages come back after Modern is
    mounted again, in the new variant, not on their next show."""
    window = make_window()
    doc, _raw = settings_map
    window.show_document(doc)
    shell = busy_modern(window, app)
    window.command_palette.close()
    assert shell.activate_entry("Height") and shell.activate_entry("Cinematics")
    app.processEvents()
    panel, bar = shell.right_panel, shell.context_bar
    environment = panel.pages["environment"][0]
    height = bar.pages["height"][0]
    assert height.isHidden() and height.parentWidget() is bar
    assert window.controllers.session_controller.set("theme", "light")
    assert environment.parentWidget() is panel.parked and height.parentWidget() is bar.parked
    assert switch(window, app, "legacy") == (True, "")
    assert switch(window, app, "modern") == (True, "")
    assert window.shell is shell
    deadline = perf_counter() + 5
    while (environment.parentWidget() is not panel.stack or height.parentWidget() is not bar) \
            and perf_counter() < deadline:
        app.processEvents()
        sleep(.01)
    assert environment.parentWidget() is panel.stack and environment.isHidden()
    assert height.parentWidget() is bar and height.isHidden()
    assert variants(environment) == {"light"} and variants(height) == {"light"}
