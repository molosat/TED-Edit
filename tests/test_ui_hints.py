"""Veteran hint quotas persist, reset, and never run document work."""
from PySide6.QtCore import QSettings
from PySide6.QtTest import QTest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame

from tededit.ui.hints import HINTS, HintBook, HintBubble
from editing_helpers import app, fake_3d, make_window, flat_map, legacy_window  # noqa: F401
from test_ui_session import run_until


def test_hint_first_three_activations_then_hidden(app, tmp_path):
    settings = QSettings(str(tmp_path / "hints.ini"), QSettings.IniFormat)
    book = HintBook(settings); parent = QFrame(); parent.resize(900, 44); parent.show()
    bubble = HintBubble(book, parent)
    for _ in range(3):
        assert bubble.activate("Height") and bubble.isVisible()
        QTest.mouseClick(bubble.got_it, Qt.LeftButton)
        assert not bubble.isVisible()
    assert not bubble.activate("Height") and not bubble.isVisible()
    assert HintBook(settings).should_show("Height") is False
    assert settings.value("hints/Height/count", type=int) == 3
    parent.close()


def test_dont_show_again_suppresses_immediately_and_reset_restores(app, tmp_path):
    settings = QSettings(str(tmp_path / "hints.ini"), QSettings.IniFormat)
    book = HintBook(settings); parent = QFrame(); parent.show(); bubble = HintBubble(book, parent)
    assert bubble.activate("Texture")
    QTest.mouseClick(bubble.dont_show_again, Qt.LeftButton)
    assert not bubble.activate("Texture")
    assert settings.value("hints/Texture/dismissed", type=bool)
    book.reset()
    assert bubble.activate("Texture") and settings.value("hints/Texture/count", type=int) == 1
    parent.close()


TOOLS = ("Height", "Texture", "Passability", "Water", "Objects", "Decals", "Tracks", "AI Zones", "Cinematics",
         "Environment")


def test_hints_cover_delivered_tools_and_theme(app, tmp_path):
    from tededit.ui.theme import unthemed_widgets
    assert set(HINTS) == set(TOOLS)   # every rail entry since Phase 4 M3
    assert HINTS["AI Zones"] == ("Looking for the AI Data pane? Brush and mode are in the bar; zones, hints and "
        "generation are in Tool Details. Shift+drag paints, Shift+middle-drag erases, Ctrl+click creates or moves a centre.")
    assert HINTS["Height"] == ("Looking for the Height pane? Brush settings are in this bar; "
        "Height Map (Min, Max, Recompute, PNG) is in Tool Details (More ▾). "
        "Search any command with Ctrl+K.")
    parent = QFrame(); bubble = HintBubble(HintBook(QSettings(str(tmp_path / "hints.ini"), QSettings.IniFormat)), parent)
    assert not unthemed_widgets(bubble)
    assert bubble.activate("Objects") and bubble.message.text().startswith("Looking for the Object pane?")
    assert not bubble.activate("Settings")   # Settings has no veteran pane to point at


def test_hints_reset_command_and_legacy_never_shows(legacy_window, app):
    window = legacy_window
    book = HintBook(window.settings); book.dismiss("Height")
    window.controllers.session_controller.choose_height(); app.processEvents()
    # Only the idle-prebuilt Modern shell's bubble exists, and it stays parked.
    assert not [bubble for bubble in window.findChildren(HintBubble) if bubble.isVisible()]
    assert window.controllers.registry.run("hints.reset")
    assert book.should_show("Height")


def test_hint_activation_does_not_touch_kernel_or_document(app, tmp_path, flat_map, monkeypatch):
    from tededit import kernel
    from tededit.document import MapDocument
    calls = []
    def forbidden(*args, **kwargs):
        calls.append(True); raise AssertionError("hint touched map")
    monkeypatch.setattr(kernel, "parse_readonly", forbidden)
    monkeypatch.setattr(kernel.import_kernel_module("ted_format"), "parse", forbidden)
    monkeypatch.setattr(type(flat_map.tree), "to_bytes", forbidden)
    monkeypatch.setattr(kernel, "stage_document", forbidden)
    monkeypatch.setattr(kernel, "stage_object_operations", forbidden)
    monkeypatch.setattr(kernel, "env_count", forbidden)
    monkeypatch.setattr(kernel, "current_env", forbidden)
    monkeypatch.setattr(MapDocument, "preview_bytes", property(forbidden))
    parent = QFrame(); bubble = HintBubble(HintBook(QSettings(str(tmp_path / "hints.ini"), QSettings.IniFormat)), parent)
    for tool in HINTS:
        bubble.activate(tool); bubble.close_hint()
    assert calls == []


def test_modern_rail_hint_quota_dismiss_reset_and_legacy_parking(legacy_window, app):
    window = legacy_window
    assert window.request_interface("modern")
    run_until(app, lambda: window.interface_switcher.pending is None)
    shell = window.shell
    window.controllers.registry.run("hints.reset")
    for _ in range(3):
        QTest.mouseClick(shell.rail_buttons["Height"], Qt.LeftButton)
        assert shell.hint.isVisible()
        QTest.mouseClick(shell.hint.got_it, Qt.LeftButton)
    QTest.mouseClick(shell.rail_buttons["Height"], Qt.LeftButton)
    assert not shell.hint.isVisible()
    assert window.controllers.registry.run("hints.reset")
    QTest.mouseClick(shell.rail_buttons["Height"], Qt.LeftButton)
    assert shell.hint.isVisible()
    QTest.mouseClick(shell.hint.dont_show_again, Qt.LeftButton)
    QTest.mouseClick(shell.rail_buttons["Height"], Qt.LeftButton)
    assert not shell.hint.isVisible()
    QTest.mouseClick(shell.rail_buttons["Texture"], Qt.LeftButton)
    assert shell.hint.isVisible()
    assert window.request_interface("legacy")
    run_until(app, lambda: window.interface_switcher.pending is None)
    assert not shell.hint.isVisible()
    window.controllers.session_controller.choose_height()
    assert not shell.hint.isVisible()


def test_hint_shows_three_times_per_tool(app, tmp_path):
    settings = QSettings(str(tmp_path / "hints.ini"), QSettings.IniFormat)
    parent = QFrame(); parent.show(); bubble = HintBubble(HintBook(settings), parent)
    for tool in TOOLS:
        for _ in range(3):
            assert bubble.activate(tool) and bubble.message.text() == HINTS[tool]
            bubble.close_hint()
        assert not bubble.activate(tool), tool
    parent.close()


def test_dont_show_again_and_reset(app, tmp_path):
    settings = QSettings(str(tmp_path / "hints.ini"), QSettings.IniFormat)
    book = HintBook(settings); parent = QFrame(); parent.show(); bubble = HintBubble(book, parent)
    for tool in ("Decals", "Tracks", "AI Zones", "Cinematics", "Environment", "Objects"):
        assert bubble.activate(tool)
        QTest.mouseClick(bubble.dont_show_again, Qt.LeftButton)
        assert not bubble.activate(tool) and settings.value(f"hints/{tool}/dismissed", type=bool)
    book.reset()
    assert all(book.should_show(tool) for tool in TOOLS)
    parent.close()


def test_key_hint_strip_names_feature_gestures(app):
    from tededit.controllers import Controllers
    from tededit.session import Session
    from tededit.ui.shells.chips import KeyHintStrip
    hub = Controllers(Session())
    strip = KeyHintStrip(hub)
    expected = {"AI Zones": ("Shift+drag Paint", "Shift+MMB Erase", "Ctrl+click Create/centre"),
                "Tracks": ("Ctrl+Shift+click New track", "Shift+click Add point"),
                "Decals": ("Shift+click Place decal",)}
    for tool, labels in expected.items():
        hub.session_controller._values["tool"] = tool   # no map: the strip only reads the tool
        strip.refresh()
        text = strip.label.text()
        assert all(label in text for label in labels), (tool, text)
        others = {label for other, group in expected.items() if other != tool for label in group}
        assert not [label for label in others if label in text], (tool, text)
    strip.deleteLater()
