"""Legacy Classic M1: the Classic style on Legacy's trees and the shared chrome
(the recorded test results, LC-K2, LC-K2a, LC-K3)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import SIGNAL, QCoreApplication, QEvent, Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QCompleter, QDialog, QDoubleSpinBox, QGroupBox,
                               QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox, QPushButton, QSpinBox, QStyleFactory,
                               QTabBar, QVBoxLayout, QWidget)

from tededit.ui import object_menu
from tededit.ui.classic.status import PANES, ClassicStatusBar
from tededit.ui.shells.legacy import LegacyShell, top_levels
from tededit.ui.shells.modern import ModernShell
from tededit.ui.classic import style as style_module
from tededit.ui.classic.style import (LEGACY_OWNER, OWNER_PROPERTY, PRIOR_PROPERTY, THEME_PROPERTY, apply_classic,
                                      classic_palette,
                                      has_classic_style, classic_widgets, is_classic, remove_classic,
                                      unclassic_widgets)
from test_ui_interface_switch import switch
from test_ui_shells import FakeTerrainView, app, fake_3d, make_window, make_map, map_window  # noqa: F401

PANE_NAMES = [name for name, _chars in PANES]
CHANGED_HIGHLIGHT = "#ff00a1"     # a system highlight no Windows scheme uses
TALL_CORNER_FONT_PX = 60          # a label this large is taller than the menu bar's own row
DIRECT_CHILDREN = Qt.FindChildOption.FindDirectChildrenOnly
ROLES = (QPalette.ColorRole.Window, QPalette.ColorRole.Base, QPalette.ColorRole.Text, QPalette.ColorRole.Button)


def colours(widget):
    return tuple(widget.palette().color(role).name() for role in ROLES)


def classic_colours():
    return tuple(classic_palette().color(role).name() for role in ROLES)


def test_classic_palette_is_light_whatever_the_os_scheme(app):
    # windowsvista's standardPalette() turns dark under the Windows dark scheme
    # (seen in the M1 live captures); the Classic palette is set explicitly.
    assert classic_colours() == ("#f0f0f0", "#ffffff", "#000000", "#f0f0f0")


def app_colours(widget=None):
    palette = QApplication.palette(widget) if widget is not None else QApplication.palette()
    return tuple(palette.color(role).name() for role in ROLES)


def first(root, kind):
    widget = next((w for w in root.findChildren(kind) if not w.objectName().startswith("qt_")), None)
    assert widget is not None, kind.__name__
    return widget


def shared_chrome(window: QMainWindow) -> tuple[QWidget, ...]:
    """The menu bar, the status bar and the menu bar's menus (the window owns
    them; the status bar is Legacy's, so legacy_parts exempts it from the plain checks)."""
    bar_menus = [action.menu() for action in window.menuBar().actions() if action.menu() is not None]
    return (window.menuBar(), window.statusBar(), *bar_menus)


def legacy_parts(window: QMainWindow) -> tuple[QWidget, ...]:
    """Legacy's own widgets inside the window's chrome, Classic under every
    shell: the status bar with its panes (Modern hides it), the profile combo
    and the view host's tab bar (Modern hides it)."""
    return tuple(widget for widget in window.findChildren(QWidget)
                 if widget.property(OWNER_PROPERTY) == LEGACY_OWNER)


def is_chrome_plain(window: QMainWindow) -> bool:
    return all(unclassic_widgets(root, legacy_parts(window)) == [] for root in shared_chrome(window))


def closed_popups(root: QWidget) -> tuple[QWidget, ...]:
    """The hidden separate windows in root's tree (its combo popups): Classic
    leaves them for their show, as it leaves the chrome's closed menus."""
    return tuple(widget for widget in root.findChildren(QWidget) if widget.isWindow() and not widget.isVisible())


def chrome_exempt(window: QMainWindow) -> tuple[QWidget, ...]:
    """What a Classic check of the shared chrome leaves out: the views, and the
    closed menus (styled as they open, see test_menu_and_dialog_get_the_light_palette)."""
    closed_menus = [menu for menu in window.findChildren(QMenu) if not menu.isVisible()]   # the window owns them
    return (window.view_host._viewport_stack, *closed_menus)


def test_legacy_tree_and_chrome_are_classic(make_window, app):
    window = make_window()
    docks = [dock for dock in window.shell.docks.values()]
    controls = {kind.__name__: next(w for dock in docks for w in dock.findChildren(kind))
                for kind in (QDoubleSpinBox, QComboBox, QCheckBox, QGroupBox)}
    for name, widget in controls.items():
        assert has_classic_style(widget), name
    window.file_menu.aboutToShow.emit()                 # a menu takes Classic as it opens
    assert has_classic_style(window.file_menu)
    pane = window.statusBar().findChild(QLabel, "classicStatsPane")
    assert has_classic_style(pane) and has_classic_style(window.statusBar())
    assert has_classic_style(window.view_host.tabs.tabBar())
    box = QMessageBox(QMessageBox.Icon.Information, "Classic", "Shown under Legacy", QMessageBox.StandardButton.Ok,
                      window)
    box.show()
    app.processEvents()
    assert has_classic_style(first(box, QPushButton))
    box.close()
    for dock in docks:
        assert classic_widgets(dock) == [], dock.objectName()


def test_lazily_built_children_get_the_style(make_window, app):
    window = make_window()
    dock = window.shell.docks["tools"]
    dock.show()
    body = dock.widget()
    spin = QSpinBox(body)
    spin.show()
    app.processEvents()
    assert has_classic_style(spin) and is_classic(spin)
    group = QGroupBox("Later", body)
    inner = QComboBox(group)
    group.show()
    app.processEvents()
    assert has_classic_style(group) and has_classic_style(inner)
    menu = QMenu(body)
    menu.addAction("Item")
    menu.popup(body.mapToGlobal(body.rect().center()))
    app.processEvents()
    assert has_classic_style(menu) and colours(menu) == classic_colours()
    menu.close()


def test_child_built_and_polished_while_parked_gets_the_style(make_window, app):
    """Nothing watches Legacy's trees while it is away; the next mount styles
    what was built and polished meanwhile."""
    window = make_window()
    dock = window.shell.docks["tools"]
    assert switch(window, app, "modern") == (True, "")
    spin = QSpinBox(dock.widget())
    app.processEvents()                                  # polished while Legacy is parked
    spin.ensurePolished()
    assert not is_classic(spin)
    assert switch(window, app, "legacy") == (True, "")
    assert has_classic_style(spin) and is_classic(spin)


def test_windows_and_chrome_children_shown_late_in_a_swap_get_the_style(make_window, app, monkeypatch):
    """Nothing watches during a swap: what its last steps open (a dialog, a
    QMenu(window), a status bar child) is styled when it finishes. The status
    bar is Legacy's, so its child keeps Classic under Modern."""
    window = make_window()
    assert switch(window, app, "modern") == (True, "")
    late: dict[str, QWidget] = {}
    layout_ready = LegacyShell.layout_ready

    def layout_ready_and_open(shell: LegacyShell) -> None:
        layout_ready(shell)
        late["dialog"] = QDialog(window)
        late["dialog"].show()
        late["menu"] = QMenu(window)
        late["menu"].addAction("Item")
        late["menu"].popup(window.mapToGlobal(window.rect().center()))
        late["status child"] = QLabel("late", window.statusBar())
        window.statusBar().addWidget(late["status child"])
    monkeypatch.setattr(LegacyShell, "layout_ready", layout_ready_and_open)
    assert switch(window, app, "legacy") == (True, "")
    assert {name: has_classic_style(widget) for name, widget in late.items()} == dict.fromkeys(late, True)
    late["menu"].close()
    late["dialog"].close()
    monkeypatch.setattr(LegacyShell, "layout_ready", layout_ready)
    assert switch(window, app, "modern") == (True, "")
    assert {name: is_classic(widget) for name, widget in late.items()} == {
        "dialog": False, "menu": False, "status child": True}


def test_catch_up_skips_modern_trees_and_restyles_other_styles(make_window, app):
    """The catch-up at the end of a swap never enters a Modern tree, and a
    widget built meanwhile with another explicit style still takes Classic."""
    window = make_window()
    body = window.shell.docks["tools"].widget()
    assert switch(window, app, "modern") == (True, "")
    modern_host = QWidget(body)
    modern_host.setProperty(THEME_PROPERTY, "modern")
    modern_child = QSpinBox(modern_host)
    fusion = QStyleFactory.create("Fusion")
    fusion_spin = QSpinBox(body)
    fusion_spin.setStyle(fusion)
    for widget in (modern_child, fusion_spin):
        widget.ensurePolished()
    assert switch(window, app, "legacy") == (True, "")
    assert not is_classic(modern_child) and modern_child.property(PRIOR_PROPERTY) is None
    assert has_classic_style(fusion_spin) and is_classic(fusion_spin)
    assert switch(window, app, "modern") == (True, "")
    assert has_classic_style(fusion_spin)               # Legacy's dock keeps Classic while parked


def test_palette_change_reaches_the_widgets_kept_classic(make_window, app, monkeypatch):
    """A system highlight change while Legacy is away reaches its docks and
    the parts it keeps in the shared chrome at the next mount."""
    window = make_window()
    for name in ("cinematics", "events"):            # tabified: QMainWindow adds a tab strip
        window.shell.docks[name].show()
    app.processEvents()
    # The strip that existed before the swap: a remount can add new ones.
    strip = next(bar for bar in window.findChildren(QTabBar, options=DIRECT_CHILDREN) if bar.isVisible())
    assert switch(window, app, "modern") == (True, "")
    build = style_module._build_classic_palette
    monkeypatch.setattr(style_module, "_palette", style_module._palette)   # restored after the test

    def build_with_new_highlight() -> QPalette:
        palette = build()
        palette.setColor(QPalette.ColorRole.Highlight, QColor(CHANGED_HIGHLIGHT))
        return palette
    monkeypatch.setattr(style_module, "_build_classic_palette", build_with_new_highlight)
    assert switch(window, app, "legacy") == (True, "")
    shell = window.shell
    strip = next(bar for bar in window.findChildren(QTabBar, options=DIRECT_CHILDREN) if bar.isVisible())
    kept = {"dock": shell.docks["tools"], "combo": shell.profile_combo,
            "tab bar": window.view_host.tabs.tabBar(), "pane": shell.status.panes["classicStatsPane"],
            "menu bar": window.menuBar(),
            "dock tab strip": strip}
    highlights = {name: widget.palette().color(QPalette.ColorRole.Highlight).name() for name, widget in kept.items()}
    assert highlights == dict.fromkeys(kept, CHANGED_HIGHLIGHT)


def test_corner_fit_follows_the_other_corner(make_window, app):
    """A taller top-left corner makes the bar taller, so the combo's fit
    changes; a fit cached before it must not be reused."""
    window = make_window()
    shell = window.shell
    limit_before = shell.profile_combo.limit
    assert switch(window, app, "modern") == (True, "")
    tall = QLabel("Tall")
    font = tall.font()
    font.setPixelSize(TALL_CORNER_FONT_PX)
    tall.setFont(font)
    window.menuBar().setCornerWidget(tall, Qt.Corner.TopLeftCorner)
    assert switch(window, app, "legacy") == (True, "")
    cached_limit = shell.profile_combo.limit
    shell._hide_profile_corner()
    assert not shell.profile_combo.isVisible()
    assert shell.profile_combo.limit == limit_before
    assert cached_limit == shell.profile_combo.limit


def test_corner_refit_keeps_the_open_menu_navigable(make_window, app, monkeypatch):
    """A rolled back switch reclaims the corner (reclaim_chrome). Setting the
    corner again drops the bar's active menu, after which Right no longer
    moves to the next menu: a refit only resizes the combo, and a rollback
    that remounted Legacy gives the open menu its place back."""
    window = make_window()
    bar = window.menuBar()
    view, tools = window.view_menu.menuAction(), window.tools_menu.menuAction()
    layout_ready = ModernShell.layout_ready

    def layout_ready_then_fail(shell: ModernShell) -> None:
        layout_ready(shell)
        raise RuntimeError("forced rollback after Modern's layout")
    # The cached fit, a fresh measurement, then a rollback that unmounts and remounts Legacy.
    for case in ("cached fit", "fresh fit", "remount"):
        bar.setActiveAction(view)
        app.processEvents()
        if case == "fresh fit":
            window.shell._hide_profile_corner()
        if case == "remount":
            monkeypatch.setattr(ModernShell, "layout_ready", layout_ready_then_fail)
        else:
            window.interface_switcher.faults["binding"] = "forced rollback"
        assert not switch(window, app, "modern")[0]
        monkeypatch.setattr(ModernShell, "layout_ready", layout_ready)
        assert bar.activeAction() is view, case
        QTest.keyClick(window.view_menu, Qt.Key.Key_Right)
        app.processEvents()
        assert bar.activeAction() is tools
        tools.menu().hide()
        app.processEvents()


def test_legacy_submenu_open_across_a_swap_closes(make_window, app):
    window = make_window()
    heat = window.shell.classic_menus.heat_menu
    heat.popup(window.mapToGlobal(window.rect().center()))
    app.processEvents()
    assert heat.isVisible()
    assert switch(window, app, "modern") == (True, "")
    assert not heat.isVisible() and not is_classic(heat)


def test_late_child_of_a_window_already_classic_gets_the_style(make_window, app, monkeypatch):
    window = make_window()
    dialog = QDialog(window)
    dialog.show()
    app.processEvents()
    assert is_classic(dialog)
    late: list[QWidget] = []
    layout_ready = LegacyShell.layout_ready

    def layout_ready_and_add(shell: LegacyShell) -> None:
        layout_ready(shell)
        late.append(QSpinBox(dialog))
        late[0].show()
    assert switch(window, app, "modern") == (True, "")
    monkeypatch.setattr(LegacyShell, "layout_ready", layout_ready_and_add)
    dialog.show()
    assert switch(window, app, "legacy") == (True, "")
    assert has_classic_style(late[0])
    dialog.close()


def test_late_child_of_a_hidden_nested_dialog_gets_the_style(make_window, app, monkeypatch):
    """A scan never enters a hidden window, so a hidden dialog inside another
    gets its own catch-up scan."""
    window = make_window()
    outer = QDialog(window)
    inner = QDialog(outer)
    late: list[QWidget] = []                  # the spin box the patched layout_ready adds
    layout_ready = LegacyShell.layout_ready

    def layout_ready_and_add(shell: LegacyShell) -> None:
        layout_ready(shell)
        late.append(QSpinBox(inner))
        late[0].ensurePolished()
    assert switch(window, app, "modern") == (True, "")
    monkeypatch.setattr(LegacyShell, "layout_ready", layout_ready_and_add)
    assert switch(window, app, "legacy") == (True, "")
    assert is_classic(outer) and is_classic(inner) and not inner.isVisible()
    assert has_classic_style(late[0])


def test_dialogs_made_inside_a_dialog_late_in_a_swap_get_the_style(make_window, app, monkeypatch):
    """A dialog that existed before the swap; during Legacy's layout_ready a
    hidden dialog is made inside it and a shown one inside that: all three
    are the main window's own and end the swap Classic."""
    window = make_window()
    outer = QDialog(window)
    late: dict[str, QDialog] = {}                # the dialogs the patched layout_ready makes
    layout_ready = LegacyShell.layout_ready

    def layout_ready_and_open(shell: LegacyShell) -> None:
        layout_ready(shell)
        late["hidden"] = QDialog(outer)
        late["shown"] = QDialog(late["hidden"])
        late["shown"].show()
    assert switch(window, app, "modern") == (True, "")
    monkeypatch.setattr(LegacyShell, "layout_ready", layout_ready_and_open)
    assert switch(window, app, "legacy") == (True, "")
    dialogs = {"outer": outer, **late}
    assert {name: has_classic_style(dialog) for name, dialog in dialogs.items()} == dict.fromkeys(dialogs, True)
    late["shown"].close()


def test_control_added_to_a_closed_classic_menu_waits_for_its_show(make_window, app, monkeypatch):
    """A closed menu, even one already Classic, is styled as it opens (§5.2):
    the end-of-swap catch-up does not reach into it."""
    window = make_window()
    body = window.shell.docks["tools"].widget()
    window.shell.docks["tools"].show()
    menu = QMenu(body)
    menu.addAction("Item")
    menu.popup(body.mapToGlobal(body.rect().center()))
    app.processEvents()
    menu.close()
    app.processEvents()
    assert is_classic(menu) and not menu.isVisible()
    late: list[QWidget] = []                     # the control the patched layout_ready adds
    layout_ready = LegacyShell.layout_ready

    def layout_ready_and_add(shell: LegacyShell) -> None:
        layout_ready(shell)
        late.append(QSpinBox(menu))
        late[0].ensurePolished()
    assert switch(window, app, "modern") == (True, "")
    monkeypatch.setattr(LegacyShell, "layout_ready", layout_ready_and_add)
    assert switch(window, app, "legacy") == (True, "")
    assert not is_classic(late[0])
    menu.popup(body.mapToGlobal(body.rect().center()))
    app.processEvents()
    assert has_classic_style(late[0])
    menu.close()


def test_dialog_queued_for_modern_in_a_theme_batch_takes_no_classic(make_window, app, monkeypatch):
    """A dialog that a theme batch has queued for Modern is a Modern tree from
    the moment apply_theme is called: what is built and polished inside it
    before the batch ends must not take Classic (Modern would not undo it)."""
    from tededit.ui.theme import apply_theme, theme_batch
    window = make_window()
    assert top_levels(window).is_watching
    styled: list[str] = []
    style_widget = style_module._style_widget

    def record_and_style(widget: QWidget, palette: bool) -> None:
        styled.append(f"{type(widget).__name__} {widget.objectName()}")
        style_widget(widget, palette)
    monkeypatch.setattr(style_module, "_style_widget", record_and_style)
    outer = QDialog(window)
    with theme_batch():
        apply_theme(outer)
        inner = QDialog(outer)
        QSpinBox(inner)
        inner.ensurePolished()
    inner.show()
    app.processEvents()
    assert styled == []
    inner.close()


def test_control_under_a_classic_dialog_queued_for_modern_takes_no_classic(make_window, app):
    """The filter's owner route checks the owner's whole tree: a Classic
    child of a dialog a theme batch has queued for Modern passes nothing on."""
    from tededit.ui.theme import apply_theme, theme_batch
    window = make_window()
    dialog = QDialog(window)
    holder = QWidget(dialog)
    dialog.show()
    app.processEvents()
    assert is_classic(dialog) and is_classic(holder)
    with theme_batch():
        apply_theme(dialog)
        late = QSpinBox(holder)
        late.ensurePolished()
        assert not is_classic(late)
    dialog.close()


def test_hidden_menu_in_a_dialog_made_late_in_a_swap_waits_for_its_show(make_window, app, monkeypatch):
    """The catch-up styles a dialog it discovers, but not the closed menu in it:
    every Classic path leaves a hidden popup for its show."""
    window = make_window()
    outer = QDialog(window)
    late: dict[str, QWidget] = {}                # what the patched layout_ready makes
    layout_ready = LegacyShell.layout_ready

    def layout_ready_and_make(shell: LegacyShell) -> None:
        layout_ready(shell)
        late["dialog"] = QDialog(outer)
        late["menu"] = QMenu(late["dialog"])
        late["menu"].addAction("Item")
    assert switch(window, app, "modern") == (True, "")
    monkeypatch.setattr(LegacyShell, "layout_ready", layout_ready_and_make)
    assert switch(window, app, "legacy") == (True, "")
    assert is_classic(late["dialog"]) and not is_classic(late["menu"])


def test_catch_up_leaves_hidden_nested_popups_for_their_show(make_window, app):
    """A widget built while nothing watched takes Classic at the end of the
    swap, but a hidden menu inside it waits until it opens (§5.2)."""
    window = make_window()
    body = window.shell.docks["tools"].widget()
    assert switch(window, app, "modern") == (True, "")
    holder = QWidget(body)
    menu = QMenu(holder)
    menu.addAction("Item")
    assert switch(window, app, "legacy") == (True, "")
    assert is_classic(holder) and not is_classic(menu)
    menu.popup(holder.mapToGlobal(holder.rect().center()))
    app.processEvents()
    assert has_classic_style(menu)
    menu.close()


def test_modern_prebuild_under_legacy_takes_no_classic(make_window, app, monkeypatch):
    """The idle prebuild builds Modern's chrome while Legacy is mounted and
    watching; its combos' lists and buttons' menus are popups whose Modern
    tree is not themed yet, and none of them may take Classic (Modern's
    theme would cover it afterwards, so the test records every Classic step)."""
    window = make_window()
    assert window.shell.name == "legacy" and top_levels(window).is_watching
    earlier = window.interface_switcher.parked.pop("modern", None)    # an idle turn may have built it already
    if earlier is not None:
        earlier.retire()
    styled: list[str] = []
    style_widget = style_module._style_widget

    def record_and_style(widget: QWidget, palette: bool) -> None:
        styled.append(f"{type(widget).__name__} {widget.objectName()}")
        style_widget(widget, palette)
    monkeypatch.setattr(style_module, "_style_widget", record_and_style)
    window._prebuild_modern()
    app.processEvents()
    assert "modern" in window.interface_switcher.parked
    assert styled == []


def test_line_edit_context_menu_gets_the_style(make_window, app):
    window = make_window()
    dock = window.shell.docks["objects"]
    dock.show()
    menu = dock.filter.createStandardContextMenu()       # Qt parents it to the line edit
    menu.popup(dock.mapToGlobal(dock.rect().center()))
    app.processEvents()
    assert has_classic_style(menu) and colours(menu) == classic_colours()
    menu.close()
    menu.deleteLater()


def test_menu_polished_under_modern_gets_the_style_when_opened_under_legacy(make_window, app):
    window = make_window()
    assert switch(window, app, "modern") == (True, "")
    menu = QMenu(window)
    menu.addAction("Item")
    menu.ensurePolished()
    assert switch(window, app, "legacy") == (True, "")
    menu.popup(window.mapToGlobal(window.rect().center()))
    app.processEvents()
    assert has_classic_style(menu) and colours(menu) == classic_colours()
    menu.close()
    assert switch(window, app, "modern") == (True, "")
    assert not is_classic(menu) and not menu.testAttribute(Qt.WidgetAttribute.WA_SetPalette)


def test_completer_popup_gets_the_style(make_window, app):
    """A completer's popup (as the Tools dock's slot search has) is a window
    Qt ties to the line edit only by its transient parent."""
    window = make_window()
    dock = window.shell.docks["tools"]
    dock.show()
    search = QLineEdit(dock.widget())
    search.setCompleter(QCompleter(["Slot 1 grass", "Slot 2 rock"], search))
    search.show()
    app.processEvents()
    search.completer().complete()
    app.processEvents()
    popup = search.completer().popup()
    assert popup.isVisible() and has_classic_style(popup)
    assert colours(popup) == ("#ffffff", *classic_colours()[1:])
    popup.hide()
    search.deleteLater()


def test_open_windows_are_styled_after_the_swap_not_during_it(make_window, app, monkeypatch):
    """Legacy's mount leaves the main window's open windows to the scan at the
    end of the swap (outside its timing); they are Classic once it ends."""
    window = make_window()
    assert switch(window, app, "modern") == (True, "")
    dialog = QDialog(window)
    QVBoxLayout(dialog).addWidget(QPushButton("OK"))
    dialog.show()
    app.processEvents()
    seen_during_swap: list[bool] = []
    layout_ready = LegacyShell.layout_ready

    def layout_ready_and_look(shell: LegacyShell) -> None:
        layout_ready(shell)
        seen_during_swap.append(is_classic(dialog))
    monkeypatch.setattr(LegacyShell, "layout_ready", layout_ready_and_look)
    assert switch(window, app, "legacy") == (True, "")
    assert seen_during_swap == [False]
    assert is_classic(dialog) and classic_widgets(dialog) == []
    dialog.close()


def test_status_bar_is_styled_once_not_per_swap(make_window, app, monkeypatch):
    """The status bar is Legacy's (Modern hides it): a swap neither restyles
    nor unstyles it."""
    window = make_window()
    restyled: list[QWidget] = []
    original_style_widget = style_module._style_widget
    original_unstyle_widget = style_module._unstyle_widget

    def style_widget(widget: QWidget, palette: bool) -> None:
        if widget is status_bar or status_bar.isAncestorOf(widget):
            restyled.append(widget)
        original_style_widget(widget, palette)

    def unstyle_widget(widget: QWidget) -> None:
        if widget is status_bar or status_bar.isAncestorOf(widget):
            restyled.append(widget)
        original_unstyle_widget(widget)
    monkeypatch.setattr(style_module, "_style_widget", style_widget)
    monkeypatch.setattr(style_module, "_unstyle_widget", unstyle_widget)
    status_bar = window.statusBar()
    for destination in ("modern", "legacy", "modern", "legacy"):
        assert switch(window, app, destination) == (True, "")
        assert has_classic_style(status_bar)
    assert restyled == []


def test_widget_watch_runs_only_under_legacy_and_never_during_a_swap(make_window, app, monkeypatch):
    window = make_window()
    watcher = top_levels(window)
    assert watcher.is_watching
    seen: list[tuple[str, bool]] = []
    bind, mount = ModernShell.bind, LegacyShell.mount

    def bind_and_look(shell: ModernShell) -> None:          # the first step that touches widgets, still under Legacy
        seen.append(("modern bind", watcher.is_watching))
        bind(shell)

    def mount_and_look(shell: LegacyShell) -> None:
        mount(shell)
        seen.append(("legacy mount", watcher.is_watching))
    monkeypatch.setattr(ModernShell, "bind", bind_and_look)
    monkeypatch.setattr(LegacyShell, "mount", mount_and_look)
    assert switch(window, app, "modern") == (True, "")
    assert not watcher.is_watching
    assert switch(window, app, "legacy") == (True, "")
    assert seen == [("modern bind", False), ("legacy mount", False)] and watcher.is_watching


def test_close_stops_legacy_live_hooks(make_window, app):
    window = make_window()
    status = window.shell.status
    assert status._lock_timer.isActive() and top_levels(window).is_watching
    assert window.close()
    assert not status._lock_timer.isActive() and not top_levels(window).is_watching


def test_owned_popup_gets_the_light_palette(make_window, app, monkeypatch):
    window = make_window()
    seen = []

    def shown(menu, _pos):
        menu.show()
        QApplication.processEvents()
        seen.append((has_classic_style(menu), colours(menu)))
        menu.close()

    monkeypatch.setattr(object_menu, "exec_menu", shown)
    dock = window.shell.docks["objects"]
    dock.show()
    dock._context_menu(dock.table.rect().center())
    assert seen == [(True, classic_colours())]


def test_exempt_subtrees_untouched(make_window, map_window, app):
    window = map_window
    window.view_host.show_workspace("3d")
    app.processEvents()
    stack = window.view_host._viewport_stack
    for widget in (stack, *stack.findChildren(QWidget)):
        assert not is_classic(widget), widget
        assert not has_classic_style(widget), widget
    assert window.terrain_view is not None and not has_classic_style(window.terrain_view)
    window.open_thumbnail_settings()
    app.processEvents()
    dialog = window.thumbnail_settings_dialog
    assert dialog.property(THEME_PROPERTY) == "modern" and not has_classic_style(dialog)
    dialog.close()


def test_remove_restores_each_widgets_prior_style_and_palette(app):
    root = QWidget()
    layout = QVBoxLayout(root)
    plain, own_style, own_palette = QCheckBox("plain"), QCheckBox("styled"), QCheckBox("coloured")
    fusion = QStyleFactory.create("Fusion")
    own_style.setStyle(fusion)
    palette = QPalette(own_palette.palette())
    palette.setColor(QPalette.ColorRole.Window, Qt.GlobalColor.red)
    own_palette.setPalette(palette)
    for widget in (plain, own_style, own_palette):
        layout.addWidget(widget)
    root.show()
    app.processEvents()
    before = {widget: (widget.testAttribute(Qt.WidgetAttribute.WA_SetStyle), widget.style(),
                       widget.testAttribute(Qt.WidgetAttribute.WA_SetPalette), colours(widget))
              for widget in (root, plain, own_style, own_palette)}
    apply_classic(root)
    assert all(has_classic_style(widget) for widget in before)
    assert colours(root) == classic_colours()
    remove_classic(root)
    after = {widget: (widget.testAttribute(Qt.WidgetAttribute.WA_SetStyle), widget.style(),
                      widget.testAttribute(Qt.WidgetAttribute.WA_SetPalette), colours(widget))
             for widget in before}
    assert after == before
    assert unclassic_widgets(root) == [] and all(widget.property(THEME_PROPERTY) is None for widget in before)
    root.deleteLater()


def test_open_modeless_window_reconciled_across_swap_and_rollback(map_window, app):
    window = map_window
    erosion = window.generator_window("erosion")
    app.processEvents()
    assert erosion.isVisible() and is_classic(erosion) and colours(erosion) == classic_colours()
    assert switch(window, app, "modern") == (True, "")
    assert erosion.isVisible() and not is_classic(erosion) and unclassic_widgets(erosion) == []
    assert switch(window, app, "legacy") == (True, "")
    assert is_classic(erosion) and classic_widgets(erosion, closed_popups(erosion)) == []
    window.interface_switcher.faults["layout"] = "forced rollback"
    ok, message = switch(window, app, "modern")
    assert not ok and window.shell.name == "legacy"
    assert is_classic(erosion) and classic_widgets(erosion, closed_popups(erosion)) == []
    assert switch(window, app, "modern") == (True, "")
    window.interface_switcher.faults["layout"] = "forced rollback"
    ok, message = switch(window, app, "legacy")
    assert not ok and window.shell.name == "modern"
    assert not is_classic(erosion) and unclassic_widgets(erosion) == []
    assert switch(window, app, "legacy") == (True, "")
    combo = erosion.findChild(QComboBox)
    combo.showPopup()
    app.processEvents()
    assert classic_widgets(combo.view().window()) == []
    combo.hidePopup()
    assert switch(window, app, "modern") == (True, "")
    assert unclassic_widgets(combo.view().window()) == []
    erosion.close()


def test_shared_actions_never_gain_icons(make_window, app):
    window = make_window()

    def icons():
        return [command for command, action in window.command_actions.items() if not action.icon().isNull()]

    assert icons() == []
    assert switch(window, app, "modern") == (True, "")
    assert icons() == []
    assert switch(window, app, "legacy") == (True, "")
    assert icons() == []
    assert switch(window, app, "modern") == (True, "")
    assert icons() == []


def test_menu_and_dialog_get_the_light_palette(make_window, app):
    window = make_window()
    window.file_menu.popup(window.mapToGlobal(window.rect().center()))
    app.processEvents()
    assert colours(window.file_menu) == classic_colours()
    window.file_menu.close()
    box = QMessageBox(QMessageBox.Icon.Question, "Classic", "Opened under Legacy", QMessageBox.StandardButton.Ok,
                      window)
    box.setWindowModality(Qt.WindowModality.NonModal)    # the switcher refuses while a modal dialog is open
    box.show()
    app.processEvents()
    assert colours(box) == classic_colours()
    assert switch(window, app, "modern") == (True, "")
    assert colours(window.file_menu) == app_colours(window.file_menu)
    assert colours(box) == app_colours(box)
    assert not window.file_menu.testAttribute(Qt.WidgetAttribute.WA_SetPalette)
    box.close()


def test_floating_legacy_dock_skipped_by_reconciliation(make_window, app):
    window = make_window()
    layers = window.shell.docks["layers"]
    layers.show()
    layers.setFloating(True)
    app.processEvents()
    assert layers.isWindow() and is_classic(layers) and classic_widgets(layers) == []
    assert switch(window, app, "modern") == (True, "")
    assert is_classic(layers) and classic_widgets(layers) == []
    assert switch(window, app, "legacy") == (True, "")
    assert is_classic(layers) and classic_widgets(layers) == []
    assert has_classic_style(layers)


def test_modern_tree_never_classic(make_window, app):
    window = make_window()
    assert switch(window, app, "modern") == (True, "")
    for root in window.shell.theme_roots():
        assert unclassic_widgets(root) == [], root.objectName()
        assert all(widget.property(THEME_PROPERTY) != "classic"
                   for widget in (root, *root.findChildren(QWidget)))
    assert switch(window, app, "legacy") == (True, "")
    parked = window.interface_switcher.parked.get("modern")
    for root in (parked.theme_roots() if parked is not None else ()):
        assert unclassic_widgets(root) == [], root.objectName()


def test_shared_chrome_follows_the_active_shell(make_window, app):
    window = make_window()
    for _ in range(2):
        assert all(classic_widgets(root, chrome_exempt(window)) == [] for root in shared_chrome(window))
        # The main window's face (behind the docks) is Classic under Legacy only.
        assert colours(window) == classic_colours()
        assert switch(window, app, "modern") == (True, "")
        assert is_chrome_plain(window)
        assert unclassic_widgets(window.view_host.frame, legacy_parts(window)) == []
        bar = window.view_host.tabs.tabBar()
        assert bar.isHidden() and has_classic_style(bar)          # Legacy's own; Modern hides it
        status_bar = window.statusBar()
        assert status_bar.isHidden() and classic_widgets(status_bar) == []    # likewise
        assert not window.testAttribute(Qt.WidgetAttribute.WA_SetPalette)
        assert switch(window, app, "legacy") == (True, "")


def test_dialog_shown_under_each_shell(make_window, app):
    window = make_window()
    early = QDialog(window)
    QVBoxLayout(early).addWidget(QPushButton("OK"))
    early.show()
    app.processEvents()
    assert is_classic(early) and classic_widgets(early) == []
    early.hide()
    assert switch(window, app, "modern") == (True, "")
    assert not is_classic(early)
    later = QDialog(window)
    QVBoxLayout(later).addWidget(QComboBox())
    later.show()
    early.show()
    app.processEvents()
    assert unclassic_widgets(later) == [] and unclassic_widgets(early) == []
    later.hide()
    early.hide()
    assert switch(window, app, "legacy") == (True, "")
    later.show()
    app.processEvents()
    assert is_classic(later) and is_classic(early) and colours(later) == classic_colours()
    later.close()
    early.close()


@pytest.mark.parametrize("stage", ["binding", "layout"])
def test_swap_and_rollback_restore_styles(make_window, app, stage):
    window = make_window()
    window.interface_switcher.faults[stage] = "forced rollback"
    assert not switch(window, app, "modern")[0] and window.shell.name == "legacy"
    assert all(classic_widgets(root, chrome_exempt(window)) == [] for root in shared_chrome(window))
    assert switch(window, app, "modern") == (True, "")
    window.interface_switcher.faults[stage] = "forced rollback"
    assert not switch(window, app, "legacy")[0] and window.shell.name == "modern"
    assert is_chrome_plain(window)


def test_application_style_and_palette_never_change(make_window, app):
    style, name, palette = app.style(), app.style().name(), app_colours()
    sheet = app.styleSheet()
    window = make_window()
    for destination in ("modern", "legacy", "modern", "legacy"):
        assert switch(window, app, destination) == (True, "")
        assert app.style() is style and app.style().name() == name
        assert app_colours() == palette and app.styleSheet() == sheet


def test_render_widget_never_restyled(map_window, app, fake_3d):
    window = map_window
    window.view_host.show_workspace("3d")
    app.processEvents()
    view = window.terrain_view
    assert isinstance(view, FakeTerrainView)
    changes = []

    class Watch(QWidget):
        def eventFilter(self, watched, event):
            if event.type() in (QEvent.Type.StyleChange, QEvent.Type.Polish):
                changes.append(event.type())
            return False

    watch = Watch()
    view.installEventFilter(watch)
    for destination in ("modern", "legacy", "modern", "legacy"):
        assert switch(window, app, destination) == (True, "")
        assert not has_classic_style(view) and view.property(THEME_PROPERTY) is None
    view.removeEventFilter(watch)
    assert QEvent.Type.StyleChange not in changes


# -- rollback after the destination mounted ------------------------------------------
#
# The destination's layout_ready raises after it ran: the shell is mounted and
# laid out, so Classic has really been applied or removed before the rollback
# undoes it. (A 3D "initialization" fault would also do, but a failed Legacy 3D
# start hands over to the renderer recovery, which reopens Legacy on its 2D Map.)


def fail_after_layout_ready(monkeypatch, shell_class):
    original = shell_class.layout_ready

    def layout_ready(shell):
        original(shell)
        raise RuntimeError("rollback after the destination mounted")
    monkeypatch.setattr(shell_class, "layout_ready", layout_ready)


def menu_tree(window):
    bar = window.menuBar()
    return [(action.text(), [entry.text() for entry in action.menu().actions()])
            for action in bar.actions() if action.menu() is not None and action.isVisible()]


def chrome_state(window):
    """What a mounted shell decides about the shared chrome, read from the widgets."""
    bar = window.statusBar()
    return {
        "classic chrome": all(classic_widgets(root, chrome_exempt(window)) == [] for root in shared_chrome(window)),
        "plain chrome": is_chrome_plain(window),
        "window palette set": window.testAttribute(Qt.WidgetAttribute.WA_SetPalette),
        "window colours": colours(window),
        "menus": menu_tree(window),
        "title": window.windowTitle(),
        "panes shown": [bar.findChild(QLabel, name).isVisibleTo(bar) for name in PANE_NAMES],
    }


def filters_live(window: QMainWindow) -> tuple[bool, bool]:
    """Whether Legacy's live hooks still run: the lock panes' poll and
    TopLevels (a new dialog is styled when shown)."""
    polling = any(status._lock_timer.isActive() for status in window.findChildren(ClassicStatusBar))
    dialog = QDialog(window)
    dialog.show()
    QApplication.processEvents()
    styled = is_classic(dialog)
    dialog.close()
    dialog.deleteLater()
    return polling, styled


def test_rollback_to_legacy_after_modern_mounted(make_window, app, monkeypatch):
    window = make_window()
    app.processEvents()
    before = chrome_state(window)
    assert before["classic chrome"] and before["window palette set"]
    assert before["window colours"] == classic_colours() and all(before["panes shown"])
    with monkeypatch.context() as patch:
        fail_after_layout_ready(patch, ModernShell)
        ok, message = switch(window, app, "modern")
    assert not ok and "destination mounted" in message and window.shell.name == "legacy"
    app.processEvents()
    assert chrome_state(window) == before
    assert window.shell.status.mounted and window.shell.classic_menus is not None
    assert filters_live(window) == (True, True)


def test_rollback_to_modern_after_legacy_mounted(make_window, app, monkeypatch):
    window = make_window()
    assert switch(window, app, "modern") == (True, "")
    app.processEvents()
    before = chrome_state(window)
    assert before["plain chrome"] and not before["window palette set"] and not any(before["panes shown"])
    legacy = window.interface_switcher.parked["legacy"]
    with monkeypatch.context() as patch:
        fail_after_layout_ready(patch, LegacyShell)
        ok, message = switch(window, app, "legacy", workspace="2d")
    assert not ok and "destination mounted" in message and window.shell.name == "modern"
    app.processEvents()
    assert chrome_state(window) == before
    assert not legacy.status.mounted        # the failed destination is retired, its panes unmounted
    assert filters_live(window) == (False, False)


def test_open_modeless_window_after_mount_rollbacks(map_window, app, monkeypatch):
    window = map_window
    erosion = window.generator_window("erosion")
    app.processEvents()
    assert is_classic(erosion) and classic_widgets(erosion, closed_popups(erosion)) == []
    assert colours(erosion) == classic_colours()
    with monkeypatch.context() as patch:
        fail_after_layout_ready(patch, ModernShell)
        assert not switch(window, app, "modern")[0] and window.shell.name == "legacy"
    assert is_classic(erosion) and classic_widgets(erosion, closed_popups(erosion)) == []
    assert colours(erosion) == classic_colours()
    assert switch(window, app, "modern") == (True, "")
    assert not is_classic(erosion) and unclassic_widgets(erosion) == []
    assert not erosion.testAttribute(Qt.WidgetAttribute.WA_SetPalette)
    with monkeypatch.context() as patch:
        fail_after_layout_ready(patch, LegacyShell)
        assert not switch(window, app, "legacy", workspace="2d")[0] and window.shell.name == "modern"
    assert not is_classic(erosion) and unclassic_widgets(erosion) == []
    assert not erosion.testAttribute(Qt.WidgetAttribute.WA_SetPalette)
    erosion.close()


def test_window_across_swaps_keeps_one_destroyed_connection(make_window, app):
    window = make_window()
    dialog = QDialog(window)
    dialog.setModal(False)
    dialog.show()
    app.processEvents()
    baseline = None
    for _ in range(3):
        assert switch(window, app, "modern") == (True, "")
        assert switch(window, app, "legacy") == (True, "")
        assert is_classic(dialog)
        count = dialog.receivers(SIGNAL("destroyed(QObject*)"))
        baseline = count if baseline is None else baseline
        assert count == baseline           # restyling did not connect again
    dialog.close()


def test_top_levels_forget_destroyed_windows(make_window, app):
    window = make_window()
    reconciler = top_levels(window)
    dialog = QDialog(window)
    dialog.show()
    app.processEvents()
    assert dialog in reconciler.tracked()
    count = len(reconciler._styled)
    dialog.close()
    dialog.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert len(reconciler._styled) == count - 1
