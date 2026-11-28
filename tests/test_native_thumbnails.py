"""Native gates for the real Direct3D 9 thumbnail backend: cards rendered by the
worker child (tededit/thumbnails/worker.py, D3DBackend), not the fake backend
every other test uses. Does not test the manager's protocol, policy or cache
(tests/test_thumbnail_worker.py does, offscreen, on the fake backend).
Run as the other natives: py -3.12 tools/run_natives.py tests/test_native_thumbnails.py"""

import json
import os
from collections.abc import Callable, Iterator
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import pytest
from PySide6.QtCore import QModelIndex, QRect, Qt, QTimer
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication
from asset_browser_helpers import PaintObservedBrowser
from test_native_ui_modern import app, game_root, make_window, wait_for  # noqa: F401  (fixtures)

from tededit.gamedata import GameData
from tededit.templates import XmlCatalogue
from tededit.thumbnails.cache import INDEX_FILE_NAME, ThumbnailCache
from tededit.thumbnails.manager import ThumbnailManager
from tededit.ui.asset_browser import AssetBrowser, AssetCard, calculate_thumbnail_rect
from tededit.ui.background import build_xml_catalogue
from tededit.ui.main_window import MainWindow
from tededit.ui.shells import modern

pytestmark = pytest.mark.native_windows

RESULTS: dict[str, dict[str, object]] = {}
MILLISECONDS_PER_SECOND = 1000.0
REAL_BACKEND = "d3d"
REAL_TYPE_COUNT = 20
# Twenty cold types (each a card plus its turntable stills) on the real backend.
REAL_TYPES_TIMEOUT_MS = 450000
# The window gate (test_first_real_card_and_heartbeat): an editor started on a cold
# thumbnail cache and cold game data (the timing tier), no map open, as a user's first
# start. Measured on master's editor code in Modern, 2026-11-25, four runs: first card
# 12.6-13.8 s; longest stall from the first card to the twentieth 20.3-29.8 ms (the
# stalls before the first card, game data and catalogue loading, were 126-169 ms).
FIRST_CARD_BUDGET_MS = 20000.0         # window built to the first real card
HEARTBEAT_GAP_BUDGET_MS = 60.0         # the GUI thread's longest stall while the cards render
HEARTBEAT_INTERVAL_MS = 5
CARDS_WHILE_RENDERING_COUNT = 20       # the gated heartbeat runs from the first card to this many
REPORTED_ENTRY_COUNT = 5               # worst stalls and failures kept in the results
NO_MODEL_REASON = "No model for this type"
CARDS_TIMEOUT_MS = 180000
SETTLE_TIMEOUT_MS = 10000
# The warm-start gate (test_warm_start_first_visible_card): a returning user, every card
# of the first page already cached and indexed, the real map opened as at startup.
# Measured 2026-11-27 on a quiet machine with TEDEDIT_REAL_MAP: without the last-session
# index (as master 8cbcde67) the first card came 6.5-7.2 s after the window was built,
# waiting for the XML catalogue and then the map load; with it 1.7-2.6 s (five runs).
WARM_FIRST_CARD_BUDGET_MS = 4000.0     # window built to the first visible card with an image
OPEN_MAP_TIMEOUT_MS = 60000


@pytest.fixture(scope="module", autouse=True)
def report() -> Iterator[None]:
    yield
    print("\nTHUMBNAIL_NATIVE_RESULTS " + json.dumps(RESULTS, indent=2))


def is_real_render(path: Path) -> bool:
    """A Direct3D 9 card: the model drawn on render_capture's uniform clear colour, so
    all four corners hold that colour and the model adds others. The fake backend's
    card is a gradient whose corners all differ (worker.fake_png)."""
    image = QImage(str(path))
    assert not image.isNull(), f"unreadable card {path}"
    last_x, last_y = image.width() - 1, image.height() - 1
    corners: set[int] = {image.pixel(x, y) for x in (0, last_x) for y in (0, last_y)}
    colours: set[int] = {image.pixel(x, y) for y in range(image.height()) for x in range(image.width())}
    return len(corners) == 1 and len(colours) > 1


def test_d3d_twenty_real_types(app: QApplication, game_root: Path, tmp_path: Path) -> None:  # noqa: F811
    """The first twenty offered land types each render a real card, none failing."""
    catalogue: XmlCatalogue = build_xml_catalogue(game_root)
    choices: list[tuple[str, str]] = [(name, "land") for name in catalogue.offered["land"][:REAL_TYPE_COUNT]]
    assert len(choices) == REAL_TYPE_COUNT
    manager: ThumbnailManager = ThumbnailManager(ThumbnailCache(tmp_path / "cards"), REAL_BACKEND)
    ready: list[Path] = []
    failed: list[tuple[str, str, str]] = []
    manager.card_ready.connect(lambda name, kind, path: ready.append(Path(path)))
    manager.card_failed.connect(lambda name, kind, reason: failed.append((name, kind, reason)))
    try:
        manager.start(GameData(game_root, cache_root=tmp_path / "hashes"),
                      GameData(game_root, patches=False, cache_root=tmp_path / "hashes"), choices)
        assert wait_for(lambda: len(ready) + len(failed) == REAL_TYPE_COUNT, REAL_TYPES_TIMEOUT_MS), \
            f"{len(ready)} cards and {len(failed)} failures of {REAL_TYPE_COUNT}"
        assert not failed, failed
        not_rendered: list[Path] = [path for path in ready if not is_real_render(path)]
        assert not not_rendered, f"not Direct3D 9 renders: {not_rendered}"
    finally:
        manager.stop()
        assert wait_for(lambda: not manager._retiring, SETTLE_TIMEOUT_MS)
        app.processEvents()


@pytest.mark.native_timing
def test_first_real_card_and_heartbeat(make_window: Callable[..., MainWindow],  # noqa: F811
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """A user's first start: the editor on the real backend and a cold thumbnail cache.
    The first real card arrives within FIRST_CARD_BUDGET_MS of the window being built,
    and from then until CARDS_WHILE_RENDERING_COUNT cards have arrived the GUI thread never
    stalls longer than HEARTBEAT_GAP_BUDGET_MS (a HEARTBEAT_INTERVAL_MS timer's longest gap). The
    stalls before the first card (game data and catalogue loading) are recorded only."""
    monkeypatch.setenv("TEDEDIT_THUMBNAIL_BACKEND", REAL_BACKEND)   # main_window reads it at construction
    started_seconds: float = perf_counter()
    window: MainWindow = make_window("Direct3D9")
    manager: ThumbnailManager = window.thumbnail_manager
    assert manager.backend == REAL_BACKEND
    # Unattended: an unsaved-changes prompt at teardown answers Discard instead of blocking.
    window.controllers.cinematics.prompts.ask = lambda *args, **kwargs: "Discard"
    cards: list[tuple[float, Path]] = []
    render_failures: list[tuple[str, str, str]] = []
    no_model_types: list[str] = []
    manager.card_ready.connect(lambda name, kind, path: cards.append((perf_counter(), Path(path))))
    manager.card_failed.connect(lambda name, kind, reason: record_failure(name, kind, reason))
    beats: list[tuple[float, float]] = []      # (beat time in seconds, gap since the previous beat in ms)
    last_beat_seconds: float = perf_counter()

    def record_failure(name: str, kind: str, reason: str) -> None:
        # The identity step (tededit/thumbnails/identity.py) refuses a type without a model of
        # its own (a squad or company) before any render; any other failure is the backend's.
        if reason == NO_MODEL_REASON:
            no_model_types.append(name)
        else:
            render_failures.append((name, kind, reason))

    def record_beat() -> None:
        nonlocal last_beat_seconds
        now_seconds: float = perf_counter()
        beats.append((now_seconds, (now_seconds - last_beat_seconds) * MILLISECONDS_PER_SECOND))
        last_beat_seconds = now_seconds

    heartbeat = QTimer(window)
    heartbeat.setInterval(HEARTBEAT_INTERVAL_MS)
    heartbeat.timeout.connect(record_beat)
    heartbeat.start()
    try:
        wait_for(lambda: len(cards) >= CARDS_WHILE_RENDERING_COUNT or bool(render_failures), CARDS_TIMEOUT_MS)
    finally:
        heartbeat.stop()
        manager.stop()
    first_card_seconds: float = cards[0][0] if cards else float("inf")
    startup_gaps_ms: list[float] = [gap_ms for beat_seconds, gap_ms in beats if beat_seconds < first_card_seconds]
    rendering_beats: list[tuple[float, float]] = [beat for beat in beats if beat[0] >= first_card_seconds]
    worst_rendering_beats: list[tuple[float, float]] = sorted(
        rendering_beats, key=lambda beat: beat[1], reverse=True)[:REPORTED_ENTRY_COUNT]
    measured: dict[str, object] = dict(
        first_card_ms=round((first_card_seconds - started_seconds) * MILLISECONDS_PER_SECOND) if cards else None,
        cards=len(cards), no_model_types=len(no_model_types), render_failures=render_failures[:REPORTED_ENTRY_COUNT],
        startup_heartbeat_max_ms=round(max(startup_gaps_ms, default=0.0), 1),
        heartbeat_max_ms=round(max((gap_ms for _, gap_ms in rendering_beats), default=0.0), 1),
        # (gap ms, ms after the first card): where in the rendering the worst stalls fell
        heartbeat_worst=[(round(gap_ms, 1), round((beat_seconds - first_card_seconds) * MILLISECONDS_PER_SECOND))
                         for beat_seconds, gap_ms in worst_rendering_beats])
    RESULTS["first_real_card"] = measured
    assert not render_failures, measured
    assert len(cards) >= CARDS_WHILE_RENDERING_COUNT, f"fewer than {CARDS_WHILE_RENDERING_COUNT} cards: {measured}"
    assert is_real_render(cards[0][1]), f"the first card is not a Direct3D 9 render: {cards[0][1]}"
    assert measured["first_card_ms"] <= FIRST_CARD_BUDGET_MS, measured
    assert measured["heartbeat_max_ms"] <= HEARTBEAT_GAP_BUDGET_MS, measured


def real_map_copy(tmp_path: Path) -> Path:
    source: str | None = os.environ.get("TEDEDIT_REAL_MAP")
    if not source or not Path(source).is_file():
        pytest.skip("Set TEDEDIT_REAL_MAP to the real approximately 5 MB land map for this gate")
    path: Path = tmp_path / Path(source).name
    copyfile(source, path)
    return path


def visible_type_cards(window: MainWindow) -> list[AssetCard]:
    """The object-type cards whose image bounds intersect the viewport."""
    browser: AssetBrowser | None = getattr(window.shell, "browser", None)
    if browser is None or not browser.view.isVisible():
        return []
    viewport: QRect = browser.view.viewport().rect()
    cards: list[AssetCard] = []
    for row in range(browser.proxy.rowCount()):
        index: QModelIndex = browser.proxy.index(row, 0)
        card_rect: QRect = browser.view.visualRect(index)
        if card_rect.isEmpty():
            continue
        image_rect: QRect = calculate_thumbnail_rect(card_rect, browser.list_mode)
        if image_rect.top() > viewport.bottom():
            break
        card: AssetCard | None = index.data(Qt.ItemDataRole.UserRole)
        if card is not None and card.choice is not None and image_rect.intersects(viewport):
            cards.append(card)
    return cards


def is_first_page_done(window: MainWindow, browser: PaintObservedBrowser) -> bool:
    cards: list[AssetCard] = visible_type_cards(window)
    return bool(cards) and all(
        card.failure or browser.painted_paths.get((card.name, card.kind)) == card.path for card in cards)


def open_real_map(window: MainWindow, path: Path) -> None:
    # Unattended: an unsaved-changes prompt at close answers Discard instead of blocking.
    window.controllers.cinematics.prompts.ask = lambda *args, **kwargs: "Discard"
    assert window.open_map(path)
    assert wait_for(lambda: window.terrain_view is not None or window.renderer_failure, OPEN_MAP_TIMEOUT_MS)
    if window.terrain_view is None:
        pytest.skip(f"Direct3D9 unavailable: {window.renderer_failure}")


@pytest.mark.native_timing
def test_warm_start_first_visible_card(make_window: Callable[..., MainWindow],  # noqa: F811
                                       monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A returning user: a first window renders the asset browser's first page on the real
    backend and closes (saving the card index); a second window on the same profile shows
    a card image within WARM_FIRST_CARD_BUDGET_MS of being built, before the XML catalogue
    and the map load let fingerprinting start."""
    monkeypatch.setenv("TEDEDIT_THUMBNAIL_BACKEND", REAL_BACKEND)   # main_window reads it at construction
    # make_window runs the Qt event loop during mounting. Observe from the browser's construction.
    monkeypatch.setattr(modern, "AssetBrowser", PaintObservedBrowser)
    map_path: Path = real_map_copy(tmp_path)
    first: MainWindow = make_window("Direct3D9")
    first_browser: PaintObservedBrowser = first.shell.browser
    open_real_map(first, map_path)
    assert wait_for(lambda: is_first_page_done(first, first_browser), CARDS_TIMEOUT_MS), (
        "the first window never drew its first page")
    page: list[str] = [card.name for card in visible_type_cards(first)]
    cache: ThumbnailCache = first.thumbnail_manager.cache
    first.close()
    assert wait_for(lambda: not first.thumbnail_manager._retiring, SETTLE_TIMEOUT_MS)
    assert cache.wait_for_index(SETTLE_TIMEOUT_MS / MILLISECONDS_PER_SECOND), "card index save did not finish"
    assert (cache.root / INDEX_FILE_NAME).is_file(), "closing the window saved no card index"

    started_seconds: float = perf_counter()
    second: MainWindow = make_window("Direct3D9")
    second_browser: PaintObservedBrowser = second.shell.browser
    try:
        open_real_map(second, map_path)
        page_finished: bool = wait_for(lambda: is_first_page_done(second, second_browser), CARDS_TIMEOUT_MS)
        first_page_seconds: float | None = perf_counter() if page_finished else None
    finally:
        second.thumbnail_manager.stop()
    shown: list[AssetCard] = [card for card in visible_type_cards(second) if card.path]
    first_card_seconds: float | None = second_browser.first_paint_seconds
    measured: dict[str, object] = dict(
        first_card_ms=round((first_card_seconds - started_seconds) * MILLISECONDS_PER_SECOND)
        if first_card_seconds is not None else None,
        first_page_ms=round((first_page_seconds - started_seconds) * MILLISECONDS_PER_SECOND)
        if first_page_seconds is not None else None,
        first_window_page=len(page), second_window_images=len(shown))
    RESULTS["warm_start_first_card"] = measured
    assert page_finished, measured
    assert first_card_seconds is not None, measured
    assert second_browser.first_paint_confirmed_path is None, (
        f"the first painted card was already confirmed: {measured}")
    assert all(Path(card.path).is_file() for card in shown), measured
    assert measured["first_card_ms"] <= WARM_FIRST_CARD_BUDGET_MS, measured
