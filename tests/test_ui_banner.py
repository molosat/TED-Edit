"""D9 / Decision 15: the one-line first-run banner above the context bar
(Phase 5 M4 verification criteria)."""

import os
import subprocess
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QScrollBar, QWidget

from tededit.ui.shells.modern import BANNER_TEXT, FirstRunBanner
from editing_helpers import app, fake_3d, make_window, land_map, settings_map  # noqa: F401
from test_ui_interface_switch import switch

SEEN_KEY = "modern/bannerSeen"


def test_banner_shows_once_and_resets(make_window, app, settings_map):
    window = make_window()                                   # a fresh settings scope (conftest)
    doc, _raw = settings_map
    window.show_document(doc)
    assert not window.settings.contains(SEEN_KEY)
    assert switch(window, app, "modern") == (True, "")
    shell = window.shell
    banner = shell.banner
    assert isinstance(banner, FirstRunBanner) and banner.isVisible()
    assert banner.message.text() == BANNER_TEXT == "New interface. Switch to Legacy any time with Ctrl+Shift+L"
    assert banner.height() == 28 and banner.property("tedThemeVariant") == shell.variant
    assert banner.mapTo(shell.top, QPoint()).y() < shell.context_bar.mapTo(shell.top, QPoint()).y()
    banner.close_button.click()
    app.processEvents()
    assert not banner.isVisible() and window.settings.value(SEEN_KEY, type=bool) is True
    # A swap away and back does not bring it back.
    assert switch(window, app, "legacy") == (True, "") and switch(window, app, "modern") == (True, "")
    assert not window.shell.banner.isVisible()
    # The next launch in the same scope: not shown.
    window.settings.sync()
    second = make_window()
    second.show_document(doc)
    assert switch(second, app, "modern") == (True, "")
    assert not second.shell.banner.isVisible()
    # Reset hints brings it back, now and on the next launch.
    assert second.controllers.registry.run("hints.reset")
    app.processEvents()
    assert second.shell.banner.isVisible() and not second.settings.contains(SEEN_KEY)
    # Legacy never shows it.
    assert switch(second, app, "legacy") == (True, "")
    assert not any(isinstance(w, FirstRunBanner) and w.isVisible() for w in second.findChildren(QWidget))


def _assert_bar_fits(shell, app):
    bar = shell.context_bar
    app.processEvents()
    bar._fit_to_width()
    app.processEvents()
    assert shell.banner.isVisible() and shell.banner.height() == 28
    assert bar.height() == 44
    assert not [w for w in bar.findChildren(QScrollBar) if w.window() is bar.window()]
    for widget in bar.findChildren(QWidget):
        if widget.isVisibleTo(bar) and not widget.isWindow():
            assert widget.mapTo(bar, QPoint(widget.width(), 0)).x() <= bar.width(), widget.objectName()
    assert shell.banner.mapTo(shell.top, QPoint()).y() + shell.banner.height() <= bar.mapTo(shell.top, QPoint()).y()


def test_banner_fits_minimum_window(make_window, app, land_map):
    window = make_window()
    window.show_document(land_map)
    assert switch(window, app, "modern") == (True, "")
    window.resize(1024, 768)
    app.processEvents()
    assert (window.width(), window.height()) == (1024, 768)
    shell = window.shell
    for tool in ("Height", "Texture", "Objects"):
        shell.activate_entry(tool)
        _assert_bar_fits(shell, app)


@pytest.mark.skipif(os.environ.get("TEDEDIT_SCALING_CHILD") != "1", reason="run by fresh DPI subprocess")
def test_banner_fits_minimum_window_child(make_window, app, land_map):
    window = make_window()
    window.show_document(land_map)
    assert switch(window, app, "modern")[0]
    window.resize(1024, 768)
    app.processEvents()
    assert window.devicePixelRatioF() == pytest.approx(2.)
    shell = window.shell
    for tool in ("Height", "Texture"):
        shell.activate_entry(tool)
        _assert_bar_fits(shell, app)


def test_banner_fits_minimum_window_at_200_percent(tmp_path):
    env = dict(os.environ, QT_SCALE_FACTOR="2", QT_FONT_DPI="96", TEDEDIT_SCALING_CHILD="1",
               PYTHONIOENCODING="utf-8")
    bootstrap = ("import os,pytest,sys; original=os.mkdir; "
                 "os.mkdir=lambda path,mode=511,**kw: original(path,511,**kw); "
                 "raise SystemExit(pytest.main(sys.argv[1:]))")
    result = subprocess.run([sys.executable, "-c", bootstrap, "-q", "-rs", "-p", "no:cacheprovider",
                             __file__ + "::test_banner_fits_minimum_window_child", "--basetemp", str(tmp_path / "dpi")],
                            env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
