"""Phase 5 native gates for the theme, the chrome and the parity shortcuts
(plan verification criteria; Decisions 9, 14, 15 and 18) on the real map.

Run only native suites, without QT_QPA_PLATFORM, one native file per process
on a quiet machine, with TEDEDIT_REAL_MAP set to the approximately
5 MB land map. Results contain numbers only; the lead records them in the
spike document ("Phase 5 native results"). Windows keep their settings in
the conftest's temporary ini store, never the user's registry key; this
module only reads that key, to show a run leaves it as found.
"""
import gc
import json
import traceback
import re
from time import perf_counter

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QScrollBar, QWidget

from tededit.ui.map_properties_dialog import MapPropertiesDialog
from tededit.ui.shells.modern import BANNER_HEIGHT, BANNER_SEEN_KEY, FirstRunBanner
from test_native_ui_modern import app, game_root, make_window, switch, wait_for, presents_again  # noqa: F401
from test_native_tools import RENDERERS, settled, tools_window, use_tool  # noqa: F401
from test_native_phase7 import quiet

pytestmark = pytest.mark.native_windows
RESULTS = {}
THEME_KEY = "themeVariant"
REGISTRY_PATH = r"Software\tededit\tededit"      # QSettings("tededit", "tededit") under HKEY_CURRENT_USER


def registry_theme_variant():
    """The real scope's themeVariant read straight from the registry (None when absent)."""
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, REGISTRY_PATH) as key:
            return winreg.QueryValueEx(key, THEME_KEY)[0]
    except FileNotFoundError:
        return None


@pytest.fixture(scope="module", autouse=True)
def real_theme_variant():
    """The real scope's themeVariant, read through winreg before any window
    exists and again after the module's last window is gone (deleted,
    collected, events drained), and asserted unchanged. Read only: windows
    write to the conftest's temporary store, so a change here means some
    path reached the user's registry key (or a TED-Edit the user ran
    meanwhile changed the theme). The printed results carry both reads."""
    found = registry_theme_variant()
    record = RESULTS.setdefault("theme_variant_registry", {"found": found})
    yield found
    QApplication.processEvents()
    gc.collect()                               # a window's Python wrapper, and its QSettings, go now
    QApplication.processEvents()
    record["after"] = registry_theme_variant()
    assert record["after"] == found, record


@pytest.fixture(scope="module", autouse=True)
def theme_variant_writes():
    """Every themeVariant write in this module's run, with the store it went
    to and its caller, in the printed results: a run left the real scope at
    light, then at dark, after the theme test had restored it, and offscreen
    the sequence writes light, dark and nothing after; the registry backend
    writes through (a probe showed no per-instance cache), so the store and
    the caller of each write say where a leftover comes from."""
    from PySide6.QtCore import QSettings
    original = QSettings.setValue
    writes = RESULTS.setdefault("theme_variant_writes", [])

    def recorded(self, key, value):
        if key == THEME_KEY:
            frames = traceback.extract_stack()[-6:-1]
            writes.append([str(value), self.fileName(), [f"{f.name}:{f.lineno}" for f in frames]])
        return original(self, key, value)
    patch = pytest.MonkeyPatch()
    patch.setattr(QSettings, "setValue", recorded)
    try:
        yield writes
    finally:
        patch.undo()

THEME_SWITCH_MS = 300                 # Decision 18, every page prebuilt
LIGHT_LUMINANCE, DARK_LUMINANCE = 160., 90.
RENDER_POLL_MS = 250                  # D11: within one poll


@pytest.fixture(scope="module", autouse=True)
def report_phase5():
    yield
    print("\nPHASE5_NATIVE_CHROME " + json.dumps(RESULTS, indent=2))


@pytest.fixture(params=RENDERERS)
def renderer(request):
    return request.param


def luminance(widget):
    """The mean luminance of a widget's own pixels (its grab, not the screen)."""
    image = widget.grab().toImage().convertToFormat(QImage.Format_RGBA8888)
    pixels = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine() // 4, 4)
    rgb = pixels[:, :image.width(), :3].astype(float)
    return float((rgb[..., 0] * .299 + rgb[..., 1] * .587 + rgb[..., 2] * .114).mean())


def busy_modern(window):
    """Every page prebuilt: the Cinematics page pinned, the Environment page
    built and hidden, a hint and a toast open and the palette built."""
    shell = window.shell
    panel = shell.right_panel
    use_tool(window, "Cinematics")
    panel.focus_details("cinematics")
    panel.pin(True)
    if "environment" not in panel.pages:
        panel._build_page("environment").hide()
    shell.hint.book.reset()
    assert shell.hint.activate("Cinematics") and shell.hint.isVisible()
    shell.toasts.show_status("warning", "A toast")
    window.open_palette()
    assert window.command_palette.isVisible()
    QApplication.processEvents()
    return shell


@pytest.mark.native_timing
def test_native_theme_switch_budget_and_light_pixels(make_window, renderer, game_root, tmp_path):
    """D10 on each renderer: the switch to light with every page prebuilt
    within Decision 18's 300 ms, and the rail, the context bar and the panel
    actually paint light, then dark again."""
    window, view = tools_window(make_window, renderer, game_root, tmp_path)
    shell = busy_modern(window)
    session = window.controllers.session_controller
    results = RESULTS.setdefault(f"m5_{renderer}", {})
    chrome = {"rail": shell.rail, "bar": shell.context_bar, "panel": shell.right_panel}
    dark = {name: round(luminance(widget), 1) for name, widget in chrome.items()}
    saved = session.get("theme")
    try:
        # The switch as one span, as the other UI-action gates time it: the set,
        # the layouts it posts and a synchronous repaint of the window and
        # every visible top-level window (the palette, the hint). A free-running processEvents here also ran the 3D
        # view's timer-driven frames and particle ticks (45-130 ms of the
        # old 200-300 ms reading, varying run to run); it now runs after the
        # span. quiet first: the window's settle timer and background tasks
        # done, so neither lands inside the span.
        quiet(window)
        started = perf_counter()
        assert session.set("theme", "light")                  # apply_variant runs inside the set
        applied = (perf_counter() - started) * 1000
        QApplication.sendPostedEvents(None, QEvent.LayoutRequest)
        for top in QApplication.topLevelWidgets():             # the repaint in the new variant: the window,
            if top.isVisible():                                # the palette and the hint's own ToolTip window
                top.repaint()
        elapsed = (perf_counter() - started) * 1000
        QApplication.processEvents()
        light = {name: round(luminance(widget), 1) for name, widget in chrome.items()}
        assert shell.variant == "light" and window.command_palette.property("tedThemeVariant") == "light"
        assert session.set("theme", "dark")
        QApplication.processEvents()
        again = {name: round(luminance(widget), 1) for name, widget in chrome.items()}
    finally:
        session.set("theme", saved)        # the session as found; real_theme_variant checks the registry
        window.command_palette.close()
    results["theme_switch_ms"] = round(elapsed)
    results["theme_switch_apply_ms"] = round(applied)          # the walk and the sheet passes; the rest is the repaint
    results["chrome_luminance"] = {"dark": dark, "light": light, "dark_again": again}
    for name in chrome:
        assert light[name] > LIGHT_LUMINANCE > DARK_LUMINANCE > dark[name], results
        assert again[name] < DARK_LUMINANCE, results
    results.setdefault("gates", {})["theme_switch"] = elapsed <= THEME_SWITCH_MS
    assert results["gates"]["theme_switch"], results


@pytest.mark.native_timing
def test_native_shortcuts_and_status_readouts(make_window, renderer, game_root, tmp_path, monkeypatch):
    """J1, J7, D11 and D16 on a real window: Ctrl+M opens Map Properties,
    Ctrl+E bakes the lighting as one undoable entry that undo returns, the
    render readout shows the presented frame's draw calls within one poll in
    both shells, and Shift and Ctrl read while held with viewport focus."""
    from test_native_editing import map_bytes
    window, view = tools_window(make_window, renderer, game_root, tmp_path)
    hub, shell = window.controllers, window.shell
    doc = window.document
    results = RESULTS.setdefault(f"m5_{renderer}", {})
    original, labels = map_bytes(doc), doc.history.labels
    use_tool(window, "Height")
    assert QApplication.focusWidget() is view
    # J1: Ctrl+M opens the original editor's Map Properties dialog; a stub exec keeps the gate out of a modal loop.
    opened_dialogs: list[MapPropertiesDialog] = []
    monkeypatch.setattr(MapPropertiesDialog, "exec",
                        lambda dialog: opened_dialogs.append(dialog) or QDialog.DialogCode.Rejected)
    QTest.keyClick(view, Qt.Key_M, Qt.ControlModifier)
    QApplication.processEvents()
    assert len(opened_dialogs) == 1
    assert map_bytes(doc) == original and doc.history.labels == labels

    view.setFocus(); QApplication.processEvents()
    assert hub.registry.state("map.compute_shadows").enabled, hub.registry.state("map.compute_shadows").reason
    started = perf_counter()
    QTest.keyClick(view, Qt.Key_E, Qt.ControlModifier)
    settled(window)
    results["compute_shadows_ms"] = round((perf_counter() - started) * 1000)
    assert tuple(doc.history.labels) == tuple(labels) + ("Compute Terrain Shadows",), doc.history.labels[len(labels):]
    assert "Lighting recomputed" in window.statusBar().currentMessage()
    assert doc.undo(); settled(window)
    assert map_bytes(doc) == original and doc.history.labels == labels

    # D11: the readout follows a presented frame within one poll.
    assert presents_again(view)
    started = perf_counter()
    assert wait_for(lambda: shell.status.segment("render") != "", RENDER_POLL_MS * 2)
    results["render_readout_after_present_ms"] = round((perf_counter() - started) * 1000)
    text = shell.status.segment("render")
    match = re.fullmatch(r"(\d+) draws · ([\d.]+) ms", text)
    assert match and int(match.group(1)) > 0, text
    results["render_readout"] = text
    assert results["render_readout_after_present_ms"] <= RENDER_POLL_MS * 2

    # D16: modifiers while held with viewport focus.
    view.setFocus(); QApplication.processEvents()
    QTest.keyPress(view, Qt.Key_Shift, Qt.ShiftModifier)
    QApplication.processEvents()
    assert shell.status.segment("modifiers") == "SHIFT"
    QTest.keyPress(view, Qt.Key_Control, Qt.ShiftModifier | Qt.ControlModifier)
    QApplication.processEvents()
    assert shell.status.segment("modifiers") == "SHIFT CTRL"
    QTest.keyRelease(view, Qt.Key_Shift, Qt.ControlModifier)
    QTest.keyRelease(view, Qt.Key_Control, Qt.NoModifier)
    QApplication.processEvents()
    assert shell.status.segment("modifiers") == ""

    # The Legacy status bar reads the same view.
    assert switch(window, "legacy") == (True, "")
    window.view_host.show_workspace("3d")
    QApplication.processEvents()
    view = window.terrain_view
    assert presents_again(view)
    assert wait_for(lambda: window.render_status.text() != "", RENDER_POLL_MS * 2)
    match = re.fullmatch(r"(\d+) draws · ([\d.]+) ms", window.render_status.text())
    assert match and int(match.group(1)) > 0, window.render_status.text()
    results["legacy_render_readout"] = window.render_status.text()
    assert switch(window, "modern") == (True, "")


def bar_fits(shell):
    bar = shell.context_bar
    QApplication.processEvents()
    bar._fit_to_width()
    QApplication.processEvents()
    assert not [w for w in bar.findChildren(QScrollBar) if w.window() is bar.window()]
    for widget in bar.findChildren(QWidget):
        if widget.isVisibleTo(bar) and not widget.isWindow():
            assert widget.mapTo(bar, QPoint(widget.width(), 0)).x() <= bar.width(), widget.objectName()
    assert shell.banner.mapTo(shell.top, QPoint()).y() + shell.banner.height() <= bar.mapTo(shell.top, QPoint()).y()


def test_native_first_run_banner_on_a_fresh_scope(make_window, game_root, tmp_path):
    """D9 on a real window in the window's settings scope: with modern/bannerSeen
    unset the first Modern mount shows the 28 px banner above a bar that still
    fits, Close hides it and records it, and Reset hints brings it back."""
    from tededit.ui import main_window
    settings = main_window.QSettings("tededit", "tededit")
    saved = settings.value(BANNER_SEEN_KEY) if settings.contains(BANNER_SEEN_KEY) else None
    settings.remove(BANNER_SEEN_KEY)
    settings.sync()
    try:
        window, view = tools_window(make_window, "Direct3D9", game_root, tmp_path)
        shell = window.shell
        banner = shell.banner
        assert isinstance(banner, FirstRunBanner) and banner.isVisible() and banner.height() == BANNER_HEIGHT
        assert banner.property("tedThemeVariant") == shell.variant
        for tool in ("Height", "Texture", "Objects"):
            use_tool(window, tool)
            bar_fits(shell)
        banner.close_button.click()
        QApplication.processEvents()
        assert not banner.isVisible() and window.settings.value(BANNER_SEEN_KEY, type=bool) is True
        assert switch(window, "legacy") == (True, "") and switch(window, "modern") == (True, "")
        assert not window.shell.banner.isVisible()
        assert window.controllers.registry.run("hints.reset")
        QApplication.processEvents()
        assert window.shell.banner.isVisible() and not window.settings.contains(BANNER_SEEN_KEY)
        window.shell.banner.close_button.click()
        RESULTS.setdefault("m5_Direct3D9", {})["first_run_banner"] = True
    finally:
        if saved is None:
            settings.remove(BANNER_SEEN_KEY)
        else:
            settings.setValue(BANNER_SEEN_KEY, saved)
        settings.sync()
