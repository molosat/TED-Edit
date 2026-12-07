"""Modern browser priority, cinematic empty state and readable status acceptance.
Legacy shares the cinematic editor but retains its original empty presentation.
"""
from collections.abc import Callable
import logging

import pytest
from PySide6.QtCore import QModelIndex, QRect, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication, QListView, QPushButton

from tededit.templates import TemplateChoice, TemplateProvider
from tededit.ui.asset_browser import AssetBrowser, AssetCard
from tededit.ui.cinematics import CinematicsEditor
from tededit.ui.main_window import MainWindow
from tededit.ui.theme import unthemed_widgets
from tededit.ui.theme.tokens import STATUS_SEGMENT_GAP_PX, Tokens, tokens
from tededit.ui.theme.widgets import StatusStrip
from tededit.ui.shells.modern import ModernShell
from test_ui_modern_objects import modern_objects, app, fake_3d, make_window  # noqa: F401
from test_ui_interface_switch import switch
from test_ui_session import run_until

CATALOGUE_CARD_COUNT = 300
LARGE_CATALOGUE_CARD_COUNT = 3000
MAX_PRIORITY_RECT_QUERIES = 100
PRIORITY_DATA_QUERY_ALLOWANCE = 2
PRIORITY_CARD_SPACING_PX = 3
PARTIAL_ROW_SCROLL_OFFSET_PX = 7
SCROLLED_CARD_ROW = 180
WIDE_WINDOW_WIDTH_PX = 2500
WINDOW_HEIGHT_PX = 900


def wait_for_priority(browser: AssetBrowser) -> None:
    # Wait for the debounced send itself: a fixed wait misses it when a loaded machine runs the timer late.
    run_until(QApplication.instance(), lambda: not browser._priority_scheduled)


def test_category_chips_fit_content(modern_objects: MainWindow, app: QApplication) -> None:
    modern_objects.resize(WIDE_WINDOW_WIDTH_PX, WINDOW_HEIGHT_PX)
    app.processEvents()
    browser: AssetBrowser = modern_objects.shell.browser
    for button in browser.chips.values():
        if button.isVisible():
            assert button.width() == button.sizeHint().width()
    assert browser.chips["Uncategorised"].width() < browser.chips["Building props & ruins"].width()


def test_badges_distinguish_sources(modern_objects: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    browser: AssetBrowser = modern_objects.shell.browser
    provider: TemplateProvider = modern_objects.controllers.objects.provider
    choices: list[TemplateChoice] = [TemplateChoice(name, "xml") for name in ("BASE", "EXPANSION", "MOD")]
    origins: dict[str, str] = {"BASE": "Expansion", "EXPANSION": "Expansion", "MOD": "MyMod"}
    monkeypatch.setattr(provider, "choices", lambda: choices)
    monkeypatch.setattr(provider, "definition_source", origins.get)
    browser.refresh_catalogue()
    cards: dict[str, AssetCard] = {card.name: card for card in browser.model.cards if card.choice is not None}
    assert browser.badge_text(cards["EXPANSION"]) == ""
    assert browser.badge_text(cards["MOD"]) == "MyMod"
    origins["BASE"] = "Base game"
    browser.refresh_catalogue()
    cards = {card.name: card for card in browser.model.cards if card.choice is not None}
    assert browser.badge_text(cards["BASE"]) == ""
    assert browser.badge_text(cards["EXPANSION"]) == "Expansion"
    row: int = browser.model.rows[("BASE", "land")]
    assert "Defined by: Base game" in browser.model.index(row).data(Qt.ToolTipRole)


@pytest.mark.parametrize("list_mode", (False, True))
def test_scroll_and_category_prioritise_visible_cards(
    modern_objects: MainWindow, app: QApplication, monkeypatch: pytest.MonkeyPatch, list_mode: bool,
) -> None:
    browser: AssetBrowser = modern_objects.shell.browser
    cards: list[AssetCard] = [
        AssetCard(f"PROP_{row}", "land", TemplateChoice(f"PROP_{row}", "xml"), chip="Uncategorised")
        for row in range(CATALOGUE_CARD_COUNT)
    ]
    cards += [AssetCard("UNIT", "land", TemplateChoice("UNIT", "xml"), chip="Units")]
    browser.model.replace(cards)
    browser._catalogue_dirty = False
    browser.set_chip("Uncategorised")
    if list_mode:
        browser.toggle_mode()
    app.processEvents()
    # Preserve the real manager rank so this checks what its queue consumes.
    browser.view.scrollTo(browser.proxy.index(SCROLLED_CARD_ROW, 0), QListView.PositionAtTop)
    wait_for_priority(browser)
    visible: list[AssetCard] = [
        browser.proxy.index(row, 0).data(Qt.UserRole)
        for row in range(browser.proxy.rowCount())
        if browser.view.visualRect(browser.proxy.index(row, 0)).intersects(browser.view.viewport().rect())
    ]
    assert visible and visible[0] is not cards[0]
    rank: dict[tuple[str, str], int] = modern_objects.thumbnail_manager._rank
    assert [key for key in rank][:len(visible)] == [(card.name, card.kind) for card in visible]
    browser.set_chip("Units")
    wait_for_priority(browser)
    assert next(iter(modern_objects.thumbnail_manager._rank)) == ("UNIT", "land")


def test_modern_cinematic_empty_actions_and_document_transition(
    modern_objects: MainWindow, app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    shell: ModernShell = modern_objects.shell
    shell.activate_entry("Cinematics")
    shell.right_panel.focus_details("cinematics", "cinematics.keys")
    app.processEvents()
    editor: CinematicsEditor = shell.right_panel.findChild(CinematicsEditor)
    assert editor.empty_state.isVisible()
    assert not editor.table.isVisible() and not editor.timeline.isVisible() and not editor.key_strip.isVisible()
    assert not unthemed_widgets(editor)
    buttons: dict[str, QPushButton] = {button.text(): button for button in editor.empty_state.findChildren(QPushButton)}
    dispatched: list[str] = []

    def dispatch(command_id: str, **options: object) -> bool:
        dispatched.append(command_id)
        return True

    with monkeypatch.context() as patched:
        patched.setattr(modern_objects.controllers.registry, "run", dispatch)
        buttons["Open cinematic"].click()
    assert dispatched == ["cinematic.open"]
    buttons["Create cinematic"].click()
    app.processEvents()
    assert editor.document is modern_objects.session.cinematic_document
    assert editor.document is not None
    assert not editor.empty_state.isVisible()
    assert editor.table.isVisible() and editor.timeline.isVisible() and editor.key_strip.isVisible()
    editor.set_document(None)
    assert editor.empty_state.isVisible() and not editor.key_strip.isVisible()


def test_legacy_cinematic_empty_presentation_unchanged(modern_objects: MainWindow, app: QApplication) -> None:
    assert switch(modern_objects, app, "legacy")[0]
    # Legacy Classic M2 builds the Cinematics dock lazily; build it as a first visit would.
    editor: CinematicsEditor = modern_objects.cinematics_dock.ensure_built().editor
    assert editor.empty_state is None and editor.document_controls is None
    assert editor.filename.text() == "No cinematic open"
    assert not editor.timeline.isHidden() and not editor.key_strip.isHidden()


def test_status_single_count_internal_notices_and_expiry(modern_objects: MainWindow) -> None:
    modern_objects.update_budget()
    shell: ModernShell = modern_objects.shell
    status: StatusStrip = shell.status
    assert "objects" not in status.segments
    assert status.segment("budget").count("objects") == 1
    for notice in ("Track placement cleared", "Modern interface (221 ms)", "Legacy interface (123 ms)"):
        modern_objects.statusBar().showMessage(notice)
        assert status.segment("message") == ""
    modern_objects.statusBar().showMessage("Saved cinematic")
    assert status.segment("message") == "Saved cinematic"
    assert shell._message_timer.isActive()
    shell._message_timer.timeout.emit()
    assert status.segment("message") == ""
    modern_objects.statusBar().showMessage("Save refused: map check failed")
    assert status.segment("message") == "Save refused: map check failed"


def test_modern_swap_timing_logged_legacy_report_preserved(
    modern_objects: MainWindow, app: QApplication, caplog: pytest.LogCaptureFixture,
) -> None:
    assert switch(modern_objects, app, "legacy")[0]
    assert modern_objects.statusBar().currentMessage().startswith("Legacy interface (")
    with caplog.at_level(logging.INFO, logger="tededit.ui.interface_switch"):
        assert switch(modern_objects, app, "modern")[0]
    assert "Modern interface (" in caplog.text
    assert modern_objects.shell.status.segment("message") == ""


@pytest.mark.parametrize("variant", ("dark", "light"))
def test_status_uses_body_text_and_theme_separators(
    modern_objects: MainWindow, variant: str,
) -> None:
    modern_objects.controllers.session_controller.set("theme", variant)
    status: StatusStrip = modern_objects.shell.status
    status.set_segment("message", "Ready")
    status.set_segment("selection", "1 selected")
    theme: Tokens = tokens(variant)
    assert status._font()[1].pixelSize() == theme.type_scale["body"]
    image: QImage = status.grab().toImage()
    second: QRect = status.segment_rect("selection")
    separator_x: int = second.left() - STATUS_SEGMENT_GAP_PX // 2
    assert image.pixelColor(separator_x, status.height() // 2) == QColor(theme.palette.border)
    rect: QRect = status.segment_rect("message")
    assert any(
        image.pixelColor(x, y) == QColor(theme.palette.text)
        for x in range(rect.left(), rect.right()) for y in range(rect.top(), rect.bottom())
    )


@pytest.mark.parametrize("level", ("warning", "error"))
def test_controller_error_status_survives_routine_expiry(modern_objects: MainWindow, level: str) -> None:
    shell: ModernShell = modern_objects.shell
    modern_objects.controllers.session_controller.report("info", "Routine action completed")
    assert shell._message_timer.isActive()
    shell._message_timer.timeout.emit()
    assert shell.status.segment("message") == ""
    modern_objects.controllers.session_controller.report("info", "Action could not complete")
    modern_objects.controllers.session_controller.report(level, "Action could not complete")
    assert not shell._message_timer.isActive()
    shell._message_timer.timeout.emit()
    assert shell.status.segment("warning") == "Action could not complete"
    modern_objects.controllers.session_controller.report("info", "Another action completed")
    assert shell.status.segment("warning") == "Action could not complete"
    assert shell._message_timer.isActive()
    shell._message_timer.timeout.emit()
    assert shell.status.segment("message") == ""


def test_collapsed_category_still_prioritises_filter(modern_objects: MainWindow) -> None:
    browser: AssetBrowser = modern_objects.shell.browser
    cards: list[AssetCard] = [
        AssetCard("PROP", "land", TemplateChoice("PROP", "xml"), chip="Uncategorised"),
        AssetCard("UNIT", "land", TemplateChoice("UNIT", "xml"), chip="Units"),
    ]
    browser.model.replace(cards)
    browser._catalogue_dirty = False
    browser.set_collapsed(True)
    browser.set_chip("Units")
    wait_for_priority(browser)
    assert list(modern_objects.thumbnail_manager._rank) == [("UNIT", "land"), ("PROP", "land")]


@pytest.mark.parametrize("list_mode", (False, True))
def test_large_catalogue_bounds_visible_model_and_geometry_queries(
    modern_objects: MainWindow, app: QApplication, monkeypatch: pytest.MonkeyPatch, list_mode: bool,
) -> None:
    browser: AssetBrowser = modern_objects.shell.browser
    cards: list[AssetCard] = [
        AssetCard(f"PROP_{row}", "land", TemplateChoice(f"PROP_{row}", "xml"), chip="Uncategorised")
        for row in range(LARGE_CATALOGUE_CARD_COUNT)
    ]
    browser.model.replace(cards)
    browser._catalogue_dirty = False
    browser.set_chip("Uncategorised")
    if list_mode:
        browser.toggle_mode()
    browser.view.setSpacing(PRIORITY_CARD_SPACING_PX)
    app.processEvents()
    browser.view.scrollTo(browser.proxy.index(SCROLLED_CARD_ROW, 0), QListView.PositionAtTop)
    browser.view.verticalScrollBar().setValue(browser.view.verticalScrollBar().value() + PARTIAL_ROW_SCROLL_OFFSET_PX)
    wait_for_priority(browser)
    visible: list[tuple[str, str]] = [
        (card.name, card.kind)
        for row in range(browser.proxy.rowCount())
        if browser.view.visualRect(browser.proxy.index(row, 0)).intersects(browser.view.viewport().rect())
        for card in [browser.proxy.index(row, 0).data(Qt.UserRole)]
    ]
    queries = 0
    data_queries = 0
    original_visual_rect: Callable[[QModelIndex], QRect] = browser.view.visualRect
    original_data: Callable[[QModelIndex, int], object] = browser.proxy.data

    def count_data(index: QModelIndex, role: int = Qt.DisplayRole) -> object:
        nonlocal data_queries
        data_queries += 1
        return original_data(index, role)

    def count_rect(index: QModelIndex) -> QRect:
        nonlocal queries
        queries += 1
        return original_visual_rect(index)

    monkeypatch.setattr(browser.view, "visualRect", count_rect)
    monkeypatch.setattr(browser.proxy, "data", count_data)
    browser._send_priority()
    assert visible and visible[0] != (cards[0].name, cards[0].kind)
    assert list(modern_objects.thumbnail_manager._rank)[:len(visible)] == visible
    assert queries < MAX_PRIORITY_RECT_QUERIES
    assert data_queries <= len(visible) + PRIORITY_DATA_QUERY_ALLOWANCE
