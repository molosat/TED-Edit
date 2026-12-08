"""Virtual browser, asynchronous cards and nonmutating preview workflows."""
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import gc

import pytest
import shiboken6
from PySide6.QtCore import QCoreApplication, QEvent, QModelIndex, QRect, QThreadPool, Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QApplication, QListView, QMenu, QWidget

from test_ui_modern_objects import modern_objects, app, fake_3d, make_window
from test_thumbnail_worker import wait_until
from test_thumbnail_identity import Install
from test_ui_interface_switch import switch
from test_settings import settings_map
from editing_helpers import fake_provider, object_map
from tededit.gamedata import GameData
from tededit.templates import TemplateChoice, XmlCatalogue
from tededit.thumbnails.identity import index_stamp, policy
from tededit.thumbnails.manager import ThumbnailManager
from tededit.ui import background
from tededit.ui.asset_browser import GRID_THUMBNAIL_SIZE_PX, AssetBrowser, AssetCard, AssetPreview, _TextureJob
from tededit.ui.main_window import MainWindow


def test_asset_states_and_filter_reset(make_window: Callable[[], MainWindow], app: QApplication) -> None:
    window = make_window()
    assert switch(window, app, "modern")[0]
    browser: AssetBrowser = window.shell.browser
    browser.set_collapsed(False)
    assert browser.empty_text.isVisible() and browser.empty_text.text() == "Open a map to browse assets"
    assert not browser.clear_search.isVisible() and not browser.view.isVisible()

    document = object_map()
    window.show_document(document)
    window.template_provider = fake_provider(document)
    browser.refresh_catalogue()
    browser.set_chip("Units")
    browser.search.setText("no such asset")
    assert browser.empty_text.isVisible() and browser.empty_text.text() == "No matches"
    assert browser.clear_search.isVisible()
    browser.clear_search.click()
    assert browser.search.text() == "" and browser.view.isVisible() and browser.proxy.rowCount() > 0
    assert browser.chips["Uncategorised"].isChecked() and not browser.chips["Units"].isChecked()
    assert browser.grid_button.isChecked() and not browser.list_button.isChecked()
    browser.list_button.click()
    assert browser.list_mode and browser.list_button.isChecked() and not browser.grid_button.isChecked()
    browser.grid_button.click()
    assert not browser.list_mode and browser.grid_button.isChecked()

    card: AssetCard = next(card for card in browser.model.cards if card.name == "PROP_A")
    index: QModelIndex = browser.proxy.mapFromSource(browser.model.index(browser.model.rows[(card.name, card.kind)]))
    assert isinstance(card.choice, TemplateChoice) and card.choice.type_crc is not None
    browser.card_failed(card.name, card.kind, "Missing model")
    browser.open_preview(index)
    assert card.name in browser.preview.description.text()
    assert "Preview unavailable" in browser.preview.description.text()
    assert "Missing model" in browser.preview.description.text()
    menu: QMenu = browser.card_menu(card)
    next(action for action in menu.actions() if action.text() == "Copy asset ID").trigger()
    raw_id: str = f"0x{card.choice.type_crc:08X}"
    assert app.clipboard().text() == raw_id
    browser.preview.close()
    window.template_provider.names.pop(card.choice.type_crc)
    browser.refresh_catalogue()
    assert (raw_id, card.kind) in browser.model.rows


def first(browser, texture=False):
    browser.set_chip("Textures" if texture else "Uncategorised")
    return browser.proxy.index(0, 0)


def test_cards_fill_while_usable(modern_objects, tmp_path):
    window = modern_objects
    browser = window.shell.browser
    install = Install(tmp_path / "game")
    provider = window.controllers.objects.provider
    provider.choices = lambda: [TemplateChoice(n, "xml") for n in ("A", "B")]
    browser.refresh_catalogue()
    cards = tuple(browser.model.cards)
    window.thumbnail_manager.start(*install.sources(), [("A", "land"), ("B", "land")])
    browser.search.setText("A")
    wait_until(lambda: window.thumbnail_manager.path("B", "land") is not None)
    assert browser.search.text() == "A"
    assert tuple(browser.model.cards) == cards
    assert browser.model.cards[0].path
    assert browser.proxy.rowCount() == 1


def test_chip_and_search_filter(modern_objects, monkeypatch, record_property):
    browser = modern_objects.shell.browser
    provider = modern_objects.controllers.objects.provider
    provider.choices = lambda: [TemplateChoice(f"TYPE_{i:04}", "xml") for i in range(3000)]
    provider.chip = lambda choice: "Markers" if choice.name.endswith("0") else "Uncategorised"
    provider.category = lambda choice: "Marker" if choice.name.endswith("0") else "Prop"
    browser.refresh_catalogue()
    monkeypatch.setattr(browser.model, "load_image", lambda card: pytest.fail("Filtering loaded a card"))
    start = perf_counter()
    browser.search.setText("TYPE_1")
    assert browser.proxy.rowCount() == 900
    browser.set_chip("Markers")
    assert browser.proxy.rowCount() == 100
    elapsed = perf_counter() - start
    record_property("filter_ms", elapsed * 1000)
    assert elapsed < .05
    assert isinstance(browser.view, QListView)
    assert len(browser.findChildren(AssetPreview)) == 1
    assert browser.chips["Decals"].isEnabled() and browser.chips["Tracks"].isEnabled()   # live since Phase 4 M3


def test_click_selects_without_document_change(modern_objects):
    window = modern_objects
    browser = window.shell.browser
    before = window.document.preview_bytes, window.document.history.labels
    index = first(browser)
    browser.select_card(index)
    assert window.controllers.objects.get("placement_type") == index.data(Qt.UserRole).choice
    assert window.shell.context_bar.controller_id == "objects"
    assert (window.document.preview_bytes, window.document.history.labels) == before


@pytest.mark.parametrize("texture", (False, True))
def test_double_click_never_edits(modern_objects, texture):
    browser = modern_objects.shell.browser
    before = modern_objects.document.preview_bytes, modern_objects.document.history.labels
    browser.open_preview(first(browser, texture))
    assert browser.preview.isVisible()
    assert (modern_objects.document.preview_bytes, modern_objects.document.history.labels) == before


@pytest.mark.parametrize("hit", ((120., 120., 0.), None))
def test_place_at_centre_from_card(modern_objects, monkeypatch, hit):
    browser = modern_objects.shell.browser
    monkeypatch.setattr(modern_objects, "view_centre_point", lambda: hit)
    monkeypatch.setattr(modern_objects, "view_centre_hit", lambda: hit is not None)
    assert browser.place_at_centre(first(browser)) is (hit is not None), modern_objects.statusBar().currentMessage()
    assert len(modern_objects.document.history.labels) == (1 if hit else 0)
    if hit is None:
        assert "centre" in modern_objects.statusBar().currentMessage()


def test_assign_texture_one_entry(modern_objects, settings_map):
    modern_objects.show_document(settings_map[0])
    browser = modern_objects.shell.browser
    index = first(browser, True)
    browser.open_preview(index)
    preview = browser.preview
    before = modern_objects.document.preview_bytes
    preview.layer_picker.setCurrentIndex(1)
    assert preview.assign_texture(), (modern_objects.statusBar().currentMessage(), preview.card,
        preview.layer_picker.count(), preview.layer_picker.currentData(), modern_objects.controllers.tool(),
        modern_objects.controllers.texture.get("slot"), modern_objects.document.settings_editable)
    doc = modern_objects.document
    assert doc.layer_names[1] == index.data(Qt.UserRole).name
    assert len(doc.history.labels) == 1 and doc.preview_bytes != before
    assert doc.undo() and doc.preview_bytes == before


def test_assign_texture_refusal_reports_reason(modern_objects):
    browser = modern_objects.shell.browser
    browser.open_preview(first(browser, True))
    browser.preview.layer_picker.setCurrentIndex(1)
    before = modern_objects.document.preview_bytes, modern_objects.document.history.labels
    assert not browser.preview.assign_texture()
    assert "Texture assignment refused" in modern_objects.statusBar().currentMessage()
    assert (modern_objects.document.preview_bytes, modern_objects.document.history.labels) == before


def test_failed_card_generic_icon_and_reason(modern_objects):
    browser = modern_objects.shell.browser
    card = browser.model.cards[0]
    modern_objects.thumbnail_manager.card_failed.emit(card.name, card.kind, "crashed")
    index = browser.model.index(0, 0)
    assert "crashed" in index.data(Qt.ToolTipRole)
    assert not index.data(Qt.DecorationRole).isNull()


def test_palette_object_type_selects_card(modern_objects):
    window = modern_objects
    window.open_palette()
    palette = window.command_palette
    palette.query.setText("PROP_A")
    entries = [palette.results.item(i).data(Qt.UserRole) for i in range(palette.results.count())]
    entry = next(e for e in entries if e.kind == "object")
    assert palette.run_entry(entry)
    assert window.controllers.objects.get("placement_type").name == "PROP_A"
    assert window.shell.browser.view.currentIndex().data(Qt.UserRole).name == "PROP_A"


def test_browser_collapse_persists(modern_objects):
    shell = modern_objects.shell
    shell.browser.set_collapsed(True)
    layout = shell.save_layout()
    shell.browser.set_collapsed(False)
    assert shell.restore_layout(layout) and shell.browser.collapsed


def test_preview_open_close_and_shell_swap_bounded(modern_objects, app):
    window = modern_objects
    browser = window.shell.browser
    preview = browser.preview
    from tededit.gamedata import GameData
    gc.collect()
    window_refs = sum(isinstance(o, type(window)) for o in gc.get_objects())
    game_refs = sum(isinstance(o, GameData) for o in gc.get_objects())
    for _ in range(20):
        browser.open_preview(first(browser))
        assert preview.timer.isActive()
        preview.hide()
        assert not preview.timer.isActive()
    for _ in range(3):
        assert switch(window, app, "legacy")[0]
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        assert not shiboken6.isValid(preview)
        assert switch(window, app, "modern")[0]
        browser = window.shell.browser
        # Mounting creates no dialog; the first preview does.
        assert browser.preview is None and not browser.findChildren(AssetPreview)
        browser.open_preview(first(browser))
        preview = browser.preview
        assert len(browser.findChildren(AssetPreview)) == 1
        preview.hide()
    gc.collect()
    assert sum(isinstance(o, type(window)) for o in gc.get_objects()) <= window_refs
    assert sum(isinstance(o, GameData) for o in gc.get_objects()) <= game_refs


def test_settings_retry_and_rebuild(modern_objects, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    from tededit.thumbnails.cache import ThumbnailCache
    window = modern_objects
    manager = window.thumbnail_manager
    manager.cache = ThumbnailCache(tmp_path / "cards")
    install = Install(tmp_path / "game")
    monkeypatch.setenv("TEDEDIT_THUMBNAIL_FAULT", "crash:B")
    manager.start(*install.sources(), [("A", "land"), ("B", "land")])
    wait_until(lambda: manager.path("A", "land") and ("B", "land") in manager.cache.failures())
    assert window.command_dispatcher.dispatch("settings.thumbnails")
    page = window.thumbnail_settings_page
    assert page.failures.count() == 1 and "crashed" in page.failures.item(0).text()
    monkeypatch.delenv("TEDEDIT_THUMBNAIL_FAULT")
    page.failures.setCurrentRow(0)
    page.retry_selected()
    wait_until(lambda: manager.path("B", "land") is not None)
    assert page.failures.count() == 0
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Yes)
    monkeypatch.setenv("TEDEDIT_THUMBNAIL_FAULT", "crash:B")
    page.rebuild()
    wait_until(lambda: manager.path("A", "land") and ("B", "land") in manager.cache.failures())
    old = manager.path("A", "land").stat().st_mtime_ns
    monkeypatch.delenv("TEDEDIT_THUMBNAIL_FAULT")
    page.rebuild()
    wait_until(lambda: manager.path("B", "land") and manager.path("A", "land")
               and manager.path("A", "land").stat().st_mtime_ns != old)
    assert not manager.cache.failures()
    assert {"settings.thumbnails", "thumbnails.rebuild", "thumbnails.retry_failed"} <= window.shell.reachable()


def test_rebuild_cancel_keeps_cache(modern_objects, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    window = modern_objects
    calls = []
    monkeypatch.setattr(window.thumbnail_manager, "rebuild", lambda: calls.append(True))
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.No)
    assert not window.command_dispatcher.dispatch("thumbnails.rebuild")
    assert not calls


def test_rebuild_keeps_filter_selection_and_card_identity(modern_objects, tmp_path):
    browser = modern_objects.shell.browser
    browser.search.setText("PROP_A")
    browser.select_card(first(browser))
    index = browser.proxy.index(0, 0)
    browser.view.setCurrentIndex(index)
    card = index.data(Qt.UserRole)
    modern_objects.thumbnail_manager.card_ready.emit(card.name, card.kind, str(tmp_path / "old.png"))
    modern_objects.thumbnail_manager.progress.emit(0, 100)
    assert card.path == ""
    assert browser.search.text() == "PROP_A" and browser.proxy.chip == "Uncategorised"
    assert browser.view.currentIndex().data(Qt.UserRole) is card
    modern_objects.thumbnail_manager.card_ready.emit(card.name, card.kind, str(tmp_path / "new.png"))
    assert browser.view.currentIndex().data(Qt.UserRole) is card and card.path.endswith("new.png")


def test_collapsed_browser_rebuild_clears_open_preview(modern_objects, tmp_path, app):
    """A rebuild with Assets collapsed must not leave the preview on a stale image."""
    from PySide6.QtGui import QColor, QPixmap
    browser = modern_objects.shell.browser
    browser.search.setText("PROP_A")
    index = first(browser)
    browser.view.setCurrentIndex(index)
    card = index.data(Qt.UserRole)
    image = QPixmap(8, 8)
    image.fill(Qt.red)
    old = tmp_path / "old.png"
    assert image.save(str(old))
    modern_objects.thumbnail_manager.card_ready.emit(card.name, card.kind, str(old))
    browser.open_preview(index)
    app.processEvents()
    red = QColor(Qt.red).rgb()
    assert browser.preview.image.pixmap().toImage().pixel(128, 128) == red
    browser.set_collapsed(True)
    app.processEvents()
    assert browser.preview.isVisible() and not browser.view.isVisible()
    modern_objects.thumbnail_manager.progress.emit(0, 100)
    assert card.path == ""
    assert browser.preview.image.pixmap().toImage().pixel(128, 128) != red


class _RefreshingMenu(QMenu):
    """Stands in for a modal menu: the catalogue changes while it is open."""
    browser = None
    search = ""

    def exec(self, *args):
        type(self).browser.search.setText(type(self).search)
        self.actions()[0].trigger()


def test_context_menu_places_its_card_after_refresh(modern_objects, monkeypatch):
    """A catalogue refresh while the menu is open must not retarget Place at view centre."""
    from tededit.ui import asset_browser
    browser = modern_objects.shell.browser
    browser.set_chip("Uncategorised")
    assert browser.proxy.rowCount() >= 2
    index = browser.proxy.index(0, 0)
    card = index.data(Qt.UserRole)
    other = browser.proxy.index(1, 0).data(Qt.UserRole)
    dispatched = []
    monkeypatch.setattr(modern_objects.command_dispatcher, "dispatch",
                        lambda command, **kwargs: dispatched.append(command) or True)
    monkeypatch.setattr(_RefreshingMenu, "browser", browser)
    monkeypatch.setattr(_RefreshingMenu, "search", other.name)
    monkeypatch.setattr(asset_browser, "QMenu", _RefreshingMenu)
    browser.context_menu(browser.view.visualRect(index).center())
    assert browser.proxy.index(0, 0).data(Qt.UserRole) is other
    assert dispatched == ["objects.place_at_centre"]
    assert modern_objects.controllers.objects.get("placement_type") == card.choice


def test_catalogue_refresh_preserves_search_chip_and_selection(modern_objects):
    browser = modern_objects.shell.browser
    browser.search.setText("PROP_A")
    index = first(browser)
    browser.view.setCurrentIndex(index)
    browser.select_card(index)
    browser.refresh_catalogue()
    assert browser.search.text() == "PROP_A" and browser.proxy.chip == "Uncategorised"
    assert browser.view.currentIndex().data(Qt.UserRole).name == "PROP_A"


def test_real_reindex_restores_xml_selection_and_preview(modern_objects, tmp_path, monkeypatch, app):
    from tededit.ui import main_window
    window = modern_objects
    browser = window.shell.browser
    install = Install(tmp_path / "game")
    jobs = {}
    monkeypatch.setattr(window, "_start_task", lambda key, operation: jobs.update({key: operation}))
    # Keep A XML-only, so clearing the XML catalogue actually removes its card.
    monkeypatch.setattr(main_window, "build_object_templates", lambda *args, **kwargs: {})
    (install.root / "Data/XML/FactionFiles.xml").write_text("<Files/>\n", encoding="utf-8", newline="\n")

    def deliver(stage):
        key = (stage, window._game_generation)
        window._task_finished(key, jobs.pop(key)())
        app.processEvents()

    window.set_game_folder(install.root)
    for stage in ("names", "templates", "xml"):
        deliver(stage)
    assert browser.focus_card("A")
    browser.search.setText("A")
    index = browser.view.currentIndex()
    old_card = index.data(Qt.UserRole)
    assert old_card.choice.source == "xml"
    browser.open_preview(index)
    window.set_game_folder(install.root)
    app.processEvents()
    assert ("A", "land") not in browser.model.rows
    assert not browser.view.currentIndex().isValid()
    assert browser.preview.card is None and browser.preview.image.pixmap().isNull()
    for stage in ("names", "templates"):
        deliver(stage)
        assert ("A", "land") not in browser.model.rows
    deliver("xml")
    new_card = browser.view.currentIndex().data(Qt.UserRole)
    assert new_card is not old_card and new_card.name == "A"
    assert browser.preview.card is new_card
    assert browser.search.text() == "A" and browser.proxy.chip == "Other props"
    # Publish real worker output after the replacement catalogue has arrived.
    manager = window.thumbnail_manager
    manager.task_starter = None
    manager.start(*install.sources(), [("A", "land")])
    wait_until(lambda: manager.path("A", "land") is not None)
    assert new_card.path == str(manager.path("A", "land"))
    assert not old_card.path
    assert browser.preview.card is new_card
    from PySide6.QtGui import QImage
    path = manager.path("A", "land")
    still = path.with_name(f"{path.stem}-{browser.preview.yaw}.png")
    expected = QImage(str(still)).scaled(256, 256, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    assert browser.preview.image.pixmap().toImage() == expected.convertToFormat(QImage.Format_RGB32)


def test_only_painted_cards_load_images_and_list_mode(modern_objects, monkeypatch, app):
    browser = modern_objects.shell.browser
    provider = modern_objects.template_provider
    monkeypatch.setattr(provider, "choices", lambda: [TemplateChoice(f"TYPE_{i:04}", "xml") for i in range(3000)])
    browser.refresh_catalogue()
    loaded = set()
    load = browser.model.load_image
    monkeypatch.setattr(browser.model, "load_image", lambda card: (loaded.add(card.name), load(card))[1])
    app.processEvents()
    browser.view.viewport().repaint()
    assert 0 < len(loaded) < 50
    assert browser.model.rowCount() == 3064 + 16   # + the 16 decal atlas cells (Phase 4 M3)
    browser.toggle_mode()
    assert browser.list_mode and browser.view.viewMode() == QListView.ListMode
    assert browser.view.itemDelegate().sizeHint(None, browser.proxy.index(0, 0)).height() == 30


def test_browser_uses_map_kind_and_ignores_other_kind_signals(modern_objects, app):
    from editing_helpers import object_map
    window = modern_objects
    window.show_document(object_map("space"))
    app.processEvents()  # the visible browser refreshes once per event-loop turn
    browser = window.shell.browser
    card = browser.proxy.index(0, 0).data(Qt.UserRole)
    assert card.kind == "space"
    window.thumbnail_manager.card_failed.emit(card.name, "land", "old land failure")
    assert not card.failure
    window.thumbnail_manager.card_failed.emit(card.name, "space", "space failure")
    assert card.failure == "space failure"


def test_texture_scroll_decodes_from_indexed_sources_without_kernel(modern_objects, tmp_path, monkeypatch):
    from tededit import gamedata
    from test_dds import dds, colour_block
    install = Install(tmp_path / "game")
    install.pack([("DATA/ART/TEXTURES/WARM_TEXTURE.DDS", dds(colour_block()))])
    data = install.sources()[0]
    data.cache_ui_catalogs()
    window = modern_objects
    window.game_data = data
    browser = window.shell.browser
    browser.refresh_catalogue()
    calls = []
    def refuse(*_):
        calls.append(True)
        raise RuntimeError("Scroll called the kernel")
    monkeypatch.setattr(gamedata, "import_kernel_module", refuse)
    browser.search.setText("WARM_TEXTURE")
    browser.set_chip("Textures")
    card = browser.proxy.index(0, 0).data(Qt.UserRole)
    browser.model.load_image(card)
    wait_until(lambda: card.failure or (id(card), "") in browser.model.images)
    assert not calls and not card.failure
    assert browser.model.images[(id(card), "")].size().width() == 192


@pytest.mark.parametrize("can_decode", (True, False), ids=("loaded", "failed"))
def test_texture_preview_reports_loading_until_worker_finishes(
    modern_objects: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, can_decode: bool,
) -> None:
    from test_dds import colour_block, dds

    install: Install = Install(tmp_path / "game")
    texture_bytes: bytes = dds(colour_block()) if can_decode else b"Invalid DDS"
    install.pack([("DATA/ART/TEXTURES/PREVIEW_TEXTURE.DDS", texture_bytes)])
    game_data: GameData = install.sources()[0]
    game_data.cache_ui_catalogs()
    modern_objects.game_data = game_data
    browser: AssetBrowser = modern_objects.shell.browser
    browser.refresh_catalogue()
    card: AssetCard = next(card for card in browser.model.cards if card.name == "preview_texture")
    index: QModelIndex = browser.model.index(browser.model.rows[(card.name, card.kind)])
    jobs: list[_TextureJob] = []
    with monkeypatch.context() as patch:
        patch.setattr(QThreadPool.globalInstance(), "start", jobs.append)
        browser.open_preview(index)
    assert len(jobs) == 1
    job: _TextureJob = jobs[0]
    preview: AssetPreview = browser.preview
    assert "Loading preview" in preview.description.text()
    assert "Preview unavailable" not in preview.description.text()
    placeholder: QImage = preview.image.pixmap().toImage()

    QThreadPool.globalInstance().start(job)
    wait_until(lambda: "Loading preview" not in preview.description.text())
    assert ("Preview unavailable" in preview.description.text()) is not can_decode
    if can_decode:
        assert browser.model.load_image(card) is not browser.model.generic
        assert preview.image.pixmap().toImage() != placeholder
    else:
        assert card.failure and card.failure in preview.description.text()


def test_card_flood_updates_rows_not_model(modern_objects, monkeypatch, app, tmp_path):
    browser = modern_objects.shell.browser
    provider = modern_objects.template_provider
    monkeypatch.setattr(provider, "choices", lambda: [TemplateChoice(f"TYPE_{i:04}", "xml") for i in range(3000)])
    browser.refresh_catalogue()
    app.processEvents()
    browser.view.viewport().repaint()
    resets, changes, loaded = [], [], []
    browser.model.modelAboutToBeReset.connect(lambda: resets.append(True))
    browser.model.dataChanged.connect(lambda *args: changes.append(args))
    load = browser.model.load_image
    monkeypatch.setattr(browser.model, "load_image", lambda card: (loaded.append(card.name), load(card))[1])
    manager = modern_objects.thumbnail_manager
    kind = modern_objects.document.kind
    for i in range(500):
        manager.card_ready.emit(f"TYPE_{i:04}", kind, str(tmp_path / f"{i}.png"))
    assert changes == []  # one repaint per event-loop turn, not one per card
    app.processEvents()
    browser.view.viewport().repaint()
    rect = browser.view.viewport().rect()
    shown = {browser.proxy.index(row, 0).data(Qt.UserRole).name for row in range(browser.proxy.rowCount())
             if browser.view.visualRect(browser.proxy.index(row, 0)).intersects(rect)}
    assert resets == []
    assert len(changes) == 1  # the 500 cards are adjacent rows
    assert loaded and set(loaded) <= shown and len(shown) < 50
    assert all(browser.model.cards[i].path.endswith(f"{i}.png") for i in range(500))
    # Collapsed, a flood repaints nothing; expanding paints the visible cards.
    browser.set_collapsed(True)
    changes.clear()
    loaded.clear()
    for i in range(500):
        manager.card_failed.emit(f"TYPE_{i:04}", kind, "failed")
    app.processEvents()
    assert changes == [] and loaded == [] and resets == []
    assert browser.model.cards[0].failure == "failed"
    browser.set_collapsed(False)
    wait_until(lambda: bool(loaded))
    assert len(changes) == 1 and set(loaded) <= shown and resets == []


def test_collapsed_browser_still_reconciles_open_preview(modern_objects, tmp_path, monkeypatch, app):
    """A preview stays open when Assets is collapsed; replacements must reach it."""
    from tededit.ui import main_window
    window = modern_objects
    browser = window.shell.browser
    install = Install(tmp_path / "game")
    jobs = {}
    monkeypatch.setattr(window, "_start_task", lambda key, operation: jobs.update({key: operation}))
    monkeypatch.setattr(main_window, "build_object_templates", lambda *args, **kwargs: {})
    (install.root / "Data/XML/FactionFiles.xml").write_text("<Files/>\n", encoding="utf-8", newline="\n")

    def deliver(stage):
        key = (stage, window._game_generation)
        window._task_finished(key, jobs.pop(key)())
        app.processEvents()

    window.set_game_folder(install.root)
    for stage in ("names", "templates", "xml"):
        deliver(stage)
    assert browser.focus_card("A")
    index = browser.view.currentIndex()
    old_card = index.data(Qt.UserRole)
    browser.open_preview(index)
    browser.set_collapsed(True)
    app.processEvents()
    assert browser.preview.isVisible() and not browser.view.isVisible()
    window.set_game_folder(install.root)
    app.processEvents()
    assert browser.preview.card is None
    for stage in ("names", "templates", "xml"):
        deliver(stage)
    assert browser.preview.card is not None and browser.preview.card is not old_card
    assert browser.preview.card.name == "A"



def test_cards_in_view_are_thumbnailed_first(modern_objects, monkeypatch):
    from PySide6.QtCore import QPoint
    browser = modern_objects.shell.browser
    provider = modern_objects.controllers.objects.provider
    provider.choices = lambda: [TemplateChoice(f"TYPE_{i:04}", "xml") for i in range(600)]
    provider.chip = lambda choice: "Markers" if choice.name.endswith("0") else "Uncategorised"
    sent = []
    monkeypatch.setattr(modern_objects.thumbnail_manager, "prioritize", lambda choices: sent.append(list(choices)))
    browser.refresh_catalogue()
    wait_until(lambda: sent)
    cards = [(c.name, c.kind) for c in browser.model.cards if c.choice is not None]
    props = [(c.name, c.kind) for c in browser.model.cards if c.chip == "Uncategorised"]
    # The shown chip first, in display order, then every other placeable card.
    assert sent[-1][:len(props)] == props and sorted(set(sent[-1])) == sorted(cards)
    scroll = browser.view.verticalScrollBar()
    assert scroll.maximum() > 0
    scroll.setValue(scroll.maximum() // 2)
    top = browser.view.indexAt(QPoint(4, 4)).data(Qt.UserRole)
    assert top.name != props[0][0]
    wait_until(lambda: len(sent) == 2)
    assert sent[-1][0] == (top.name, top.kind)
    browser.set_chip("Markers")
    wait_until(lambda: len(sent) == 3)
    assert sent[-1][0][0].endswith("0")


# Phase 4 verification criteria: decal and track cards (§3.2).
from test_ui_modern_tools import modern_features  # noqa: E402,F401
from test_features import feature_map  # noqa: E402,F401


def feature_cards(browser, chip):
    browser.flush()
    browser.set_chip(chip)
    return [browser.proxy.index(row, 0) for row in range(browser.proxy.rowCount())]


def test_decal_and_track_chips_set_pending_only(modern_features, app):
    window = modern_features
    browser, hub, doc = window.shell.browser, window.controllers, window.document
    before = (doc.preview_bytes, doc.history.labels)
    decals = feature_cards(browser, "Decals")
    assert [index.data() for index in decals][:5] == ["Decal 0,0", "Decal 1,0", "Decal 2,0", "Decal 3,0", "Decal 0,1"]
    assert len(decals) == 16 and browser.chips["Decals"].isChecked()
    browser.view.clicked.emit(decals[6])                      # column 2, row 1
    assert (hub.decals.get("column"), hub.decals.get("row")) == (2, 1)
    assert hub.tool() == "Decals" and window.shell.right_panel.controller_id == "decals"
    tracks = feature_cards(browser, "Tracks")
    assert [index.data() for index in tracks] == hub.tracks.texture_names() and tracks
    browser.view.clicked.emit(tracks[0])
    assert hub.tracks.get("texture") == hub.tracks.texture_names()[0] and hub.tool() == "Tracks"
    assert (doc.preview_bytes, doc.history.labels) == before   # choosing never edits


def test_browser_cards_without_atlas_or_textures(modern_features, app):
    import numpy as np
    from tededit.controllers.features import ATLAS_MISSING
    window = modern_features
    browser, hub = window.shell.browser, window.controllers
    assert hub.decals.atlas() is None and not hub.tracks.texture_images
    decals = feature_cards(browser, "Decals")
    generic = browser.model.generic.cacheKey()
    assert all(browser.model.load_image(index.data(Qt.UserRole)).cacheKey() == generic for index in decals)
    assert ATLAS_MISSING in decals[0].data(Qt.ToolTipRole)
    browser.view.clicked.emit(decals[15])                     # the choice still works without an atlas
    assert (hub.decals.get("column"), hub.decals.get("row")) == (3, 3)
    tracks = feature_cards(browser, "Tracks")
    assert browser.model.load_image(tracks[0].data(Qt.UserRole)).cacheKey() == generic
    atlas = np.zeros((64, 64, 4), np.uint8)
    atlas[:16, :16] = (255, 0, 0, 255)
    hub.decals.set_atlas(atlas)
    name = hub.tracks.texture_names()[0]
    hub.tracks.set_texture_images({name.lower(): np.full((8, 8, 4), 200, np.uint8)})
    decals = feature_cards(browser, "Decals")
    image = browser.model.load_image(decals[0].data(Qt.UserRole)).toImage()
    assert image.pixelColor(0, 0).red() == 255 and not decals[0].data(Qt.UserRole).failure
    tracks = feature_cards(browser, "Tracks")
    assert browser.model.load_image(tracks[0].data(Qt.UserRole)).cacheKey() != generic


def test_feature_card_double_click_never_edits(modern_features, app):
    window = modern_features
    browser, doc = window.shell.browser, window.document
    before = (doc.preview_bytes, doc.history.labels, tuple(doc.pending_operations))
    for chip in ("Decals", "Tracks"):
        index = feature_cards(browser, chip)[0]
        browser.view.clicked.emit(index)
        browser.view.doubleClicked.emit(index)
        app.processEvents()
        assert browser.preview.isVisible() and browser.preview.card is index.data(Qt.UserRole)
        assert not browser.preview.assign.isVisible()
        browser.preview.hide()
    assert (doc.preview_bytes, doc.history.labels, tuple(doc.pending_operations)) == before


def test_decal_card_places_at_view_centre(modern_features, app, monkeypatch):
    window = modern_features
    browser = window.shell.browser
    calls = []
    monkeypatch.setattr(window.command_dispatcher, "dispatch", lambda cid, **kw: calls.append(cid) or True)
    card = feature_cards(browser, "Decals")[5].data(Qt.UserRole)
    assert browser._place_card(card) and calls == ["decals.place_centre"]
    assert (window.controllers.decals.get("column"), window.controllers.decals.get("row")) == (1, 1)
    track = feature_cards(browser, "Tracks")[0].data(Qt.UserRole)
    assert not browser._place_card(track) and calls == ["decals.place_centre"]


def test_last_session_cards_show_until_outdated(modern_objects: MainWindow, monkeypatch: pytest.MonkeyPatch,
                                                tmp_path: Path) -> None:
    browser: AssetBrowser = modern_objects.shell.browser
    manager: ThumbnailManager = modern_objects.thumbnail_manager
    card: AssetCard = next(card for card in browser.model.cards if card.choice is not None)
    last_session_card: Path = tmp_path / "last-session.png"
    image: QImage = QImage(1, 1, QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.magenta)
    assert image.save(str(last_session_card))
    monkeypatch.setattr(manager, "shown_path", lambda name, kind: last_session_card
                        if (name, kind) == (card.name, card.kind) else None)
    manager.last_session_cards_loaded.emit()
    assert card.path == str(last_session_card)
    browser.open_preview(browser.model.index(browser.model.rows[(card.name, card.kind)]))
    preview: AssetPreview = browser.preview
    preview.timer.stop()
    assert preview.image.pixmap().toImage().pixelColor(0, 0) == Qt.GlobalColor.magenta
    manager.card_outdated.emit(card.name, card.kind)
    assert card.path == "" and not card.failure
    assert preview.image.pixmap().toImage().pixelColor(0, 0) != Qt.GlobalColor.magenta


def test_visible_warm_thumbnail_is_reported_only_when_its_pixmap_is_painted(
        modern_objects: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    browser: AssetBrowser = modern_objects.shell.browser
    manager: ThumbnailManager = modern_objects.thumbnail_manager
    card: AssetCard = first(browser).data(Qt.ItemDataRole.UserRole)
    image_path: Path = tmp_path / "warm.png"
    image: QImage = QImage(1, 1, QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.magenta)
    assert image.save(str(image_path))
    painted: list[tuple[str, str, str]] = []

    def on_type_thumbnail_painted(name: str, kind: str, path: str) -> None:
        painted.append((name, kind, path))

    browser.type_thumbnail_painted.connect(on_type_thumbnail_painted)
    monkeypatch.setattr(manager, "shown_path", lambda name, kind: image_path if name == card.name else None)
    with monkeypatch.context() as placeholder:
        placeholder.setattr(browser.model, "load_image", lambda card: browser.model.generic)
        manager.last_session_cards_loaded.emit()
        assert card.path == str(image_path)
        browser.view.viewport().repaint()
        assert not painted

    browser.view.viewport().update()
    wait_until(lambda: bool(painted))
    assert painted[0] == (card.name, card.kind, str(image_path))
    assert manager.path(card.name, card.kind) is None


def test_label_repaint_does_not_report_a_warm_thumbnail(
        modern_objects: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    browser: AssetBrowser = modern_objects.shell.browser
    index: QModelIndex = first(browser)
    card: AssetCard = index.data(Qt.ItemDataRole.UserRole)
    card.path = "warm.png"
    image: QPixmap = QPixmap(GRID_THUMBNAIL_SIZE_PX, GRID_THUMBNAIL_SIZE_PX)
    image.fill(Qt.GlobalColor.magenta)
    painted: list[tuple[str, str, str]] = []

    def _on_browser_type_thumbnail_painted(name: str, kind: str, path: str) -> None:
        painted.append((name, kind, path))

    browser.type_thumbnail_painted.connect(_on_browser_type_thumbnail_painted)
    viewport: QWidget = browser.view.viewport()
    with monkeypatch.context() as placeholder:
        placeholder.setattr(browser.model, "load_image", lambda card: browser.model.generic)
        viewport.repaint()
    card_rect: QRect = browser.view.visualRect(index)
    label: QRect = card_rect.adjusted(0, card_rect.height() - 1, 0, 0)
    assert viewport.rect().contains(label)
    monkeypatch.setattr(browser.model, "load_image", lambda card: image)
    viewport.repaint(label)
    assert not painted
    viewport.repaint(card_rect)
    assert (card.name, card.kind, card.path) in painted


def test_native_page_counts_only_cards_with_a_visible_thumbnail(modern_objects: MainWindow) -> None:
    from test_native_thumbnails import visible_type_cards

    browser: AssetBrowser = modern_objects.shell.browser
    index: QModelIndex = first(browser)
    browser.view.setFrameShape(QListView.Shape.NoFrame)
    browser.view.setFixedHeight(1)
    QCoreApplication.processEvents()
    viewport_rect: QRect = browser.view.viewport().rect()
    assert browser.view.visualRect(index).intersects(viewport_rect)
    assert visible_type_cards(modern_objects) == []
    browser.view.setFixedHeight(GRID_THUMBNAIL_SIZE_PX)
    QCoreApplication.processEvents()
    assert index.data(Qt.ItemDataRole.UserRole) in visible_type_cards(modern_objects)


@pytest.mark.parametrize("stage", ["xml", "thumbnail_sources", "start"])
def test_thumbnail_preparation_failure_withdraws_warm_cards(
        modern_objects: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str) -> None:
    window: MainWindow = modern_objects
    browser: AssetBrowser = window.shell.browser
    manager: ThumbnailManager = window.thumbnail_manager
    card: AssetCard = next(card for card in browser.model.cards if card.choice is not None)
    choice: tuple[str, str] = (card.name, card.kind)
    install: Install = Install(tmp_path / "game")
    sources: tuple[GameData, GameData] = install.sources()
    assets, xml = sources
    window.game_data = assets
    manager.cache.write_index(index_stamp(policy(assets), "fake-1"), {choice: install.key().digest})
    manager.load_last_session_cards(assets)
    assert card.path and manager.path(*choice) is None
    failure: RuntimeError = RuntimeError("synthetic thumbnail preparation failure")
    if stage == "xml":
        window._apply_task_result(("xml", window.game_generation), failure)
    else:
        key: tuple[str, int, int] = ("thumbnail_sources", window.game_generation, manager.generation)
        if stage == "start":
            def fail_start(*sources: object) -> None:
                raise failure

            monkeypatch.setattr(manager, "start", fail_start)
            monkeypatch.setattr(window, "_map_loading", lambda: False)
            window._apply_task_result(key, (assets, xml, [choice]))
        else:
            window._apply_task_result(key, failure)
    browser.sync_catalogue()
    assert str(failure) in window.statusBar().currentMessage()
    assert manager.shown_path(*choice) is None
    assert not browser.model.cards[browser.model.rows[choice]].path


def test_thumbnails_include_game_templates_the_catalogue_does_not_offer(
        modern_objects: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    """The browser shows the game's template index beside the catalogue (DAY_CLEAR_SKY, a
    skydome the Add Object catalogue leaves out): its card must get a render job, or it
    stays blank with no image and no failure."""
    window: MainWindow = modern_objects
    window.game_data = SimpleNamespace(root=Path("game"), mods=(), cache_root=None)
    window.template_provider.game = {"land": SimpleNamespace(templates=("DAY_CLEAR_SKY", "A"))}
    catalogue: XmlCatalogue = XmlCatalogue({}, [], ("A",), {"land": ("A",), "space": ()})
    operations: list[Callable[[], tuple[object, object, list[tuple[str, str]]]]] = []
    monkeypatch.setattr(window, "_start_task", lambda key, operation: operations.append(operation))
    monkeypatch.setattr(background, "thumbnail_sources", lambda *args: (None, None))
    window._start_thumbnails(catalogue)
    _assets, _xml, choices = operations[-1]()
    assert choices == [("A", "land"), ("DAY_CLEAR_SKY", "land")]


def test_game_folder_switch_rebuild_waits_for_new_sources(
        modern_objects: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    window: MainWindow = modern_objects
    manager: ThumbnailManager = window.thumbnail_manager
    old_install: Install = Install(tmp_path / "old-game")
    new_install: Install = Install(tmp_path / "new-game")
    choice: tuple[str, str] = ("A", "land")
    manager.start(*old_install.sources(), [choice])
    wait_until(lambda: manager.path(*choice) is not None)

    requested: list[tuple[object, ...]] = []

    def record_task(key: tuple[object, ...], operation: object) -> None:
        requested.append(key)

    monkeypatch.setattr(window, "_start_task", record_task)
    window.set_game_folder(new_install.root)
    assert manager.path(*choice) is None and manager.shown_path(*choice) is None

    sources: tuple[GameData, GameData] = new_install.sources()
    assets, xml = sources
    window.game_data = assets
    manager.load_last_session_cards(assets)
    catalogue = XmlCatalogue({}, [], (choice[0],), {"land": (choice[0],), "space": ()})
    window._start_thumbnails(catalogue)
    source_key: tuple[object, ...] = requested[-1]
    assert source_key[0] == "thumbnail_sources"
    manager.rebuild()
    assert manager.asset_policy is None and requested[-1] == source_key

    monkeypatch.setattr(window, "_map_loading", lambda: False)
    window._apply_task_result(source_key, (assets, xml, [choice]))
    assert requested[-1][0] == "thumbnails"
    assert manager.asset_policy == policy(assets)
