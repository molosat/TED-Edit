"""The last session's card index (ThumbnailCache.read_index / write_index and the
manager's shown_path): written as cards publish, shown before fingerprinting, ignored
under another renderer or install, replaced by the confirm pass. Fake backend only;
the warm-start timing gate is in tests/test_native_thumbnails.py."""
from collections.abc import Callable, Iterator
import json
from pathlib import Path
from threading import Event, Thread, Timer, get_ident
from time import perf_counter
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtTest import QTest

from tededit.thumbnails import cache as cache_module
from tededit.thumbnails import manager as manager_module
from tededit.thumbnails.cache import FAILURES_FILE_NAME, INDEX_FILE_NAME, IndexDigests, ThumbnailCache
from tededit.thumbnails.identity import ThumbnailIndexStamp, ThumbnailKey, index_stamp, policy
from tededit.thumbnails.manager import ThumbnailManager
from test_alo import sky_alo
from test_thumbnail_identity import Install, write
from test_thumbnail_worker import Recorder, run, setup, wait_until  # noqa: F401  (setup is a fixture)

if TYPE_CHECKING:
    from tededit.gamedata import GameData

# The setup fixture's (install, manager, recorder).
Session = tuple[Install, ThumbnailManager, Recorder]
CHOICE: tuple[str, str] = ('A', 'land')
# The shared fixture's 2 s worker timeout can fail a first worker start on a busy
# machine; these tests are about the index, not worker timeouts.
WORKER_TIMEOUT_S = 20.0
WRITER_TIMEOUT_S = 5.0
SLOW_WRITE_SECONDS = 0.35
SHUTDOWN_TEST_BUDGET_SECONDS = 0.05
SHUTDOWN_TEST_LIMIT_SECONDS = 0.15
SHUTDOWN_MANAGER_COUNT = 4
TIMER_TEST_DELAY_MS = 1000
TIMER_TEST_RESTART_MS = 500
TIMER_TEST_OBSERVE_MS = 700
SMALL_INDEX_LIMIT_BYTES = 256
DEEP_JSON_NESTING = 8_000


@pytest.fixture
def first_session(setup: Session) -> Session:
    setup[1].timeout_s = WORKER_TIMEOUT_S
    return setup


def next_session(manager: ThumbnailManager) -> tuple[ThumbnailManager, Recorder]:
    """A new manager on ``manager``'s cache folder, as the next start of the editor
    builds one; ``manager`` stops first, which saves its index."""
    manager.stop()
    successor: ThumbnailManager = ThumbnailManager(ThumbnailCache(manager.cache.root), 'fake',
                                                   timeout_s=WORKER_TIMEOUT_S)
    record: Recorder = Recorder()
    successor.card_ready.connect(record.card_ready)
    successor.card_failed.connect(record.card_failed)
    successor.progress.connect(record.progress)
    return successor, record


def saved_index(manager: ThumbnailManager) -> dict[str, object]:
    return json.loads((manager.cache.root / INDEX_FILE_NAME).read_text(encoding='utf-8'))


def test_rendered_card_is_saved_to_the_index(first_session: Session) -> None:
    install, manager, record = first_session
    run(install, manager, record)
    manager.stop()
    assert manager.cache.wait_for_index(WRITER_TIMEOUT_S)
    index: dict[str, object] = saved_index(manager)
    assert index['cards'] == [['A', 'land', install.key().digest]]
    assert index['stamp'] == dict(renderer='fake-1', game=str(install.root.resolve()), mods=[])


def test_index_cards_show_before_fingerprinting(first_session: Session) -> None:
    install, manager, record = first_session
    run(install, manager, record)
    card: Path = manager.path(*CHOICE)
    successor, _ = next_session(manager)
    loaded: list[bool] = []
    successor.last_session_cards_loaded.connect(lambda: loaded.append(True))
    try:
        successor.load_last_session_cards(install.sources()[0])
        assert loaded == [True]
        assert successor.shown_path(*CHOICE) == card
        assert successor.path(*CHOICE) is None, 'path() answers only for confirmed cards'
    finally:
        successor.stop()


@pytest.mark.parametrize('change', ['renderer', 'game', 'mods'])
def test_index_from_another_renderer_or_install_is_ignored(first_session: Session, monkeypatch: pytest.MonkeyPatch,
                                                           tmp_path: Path, change: str) -> None:
    install, manager, record = first_session
    run(install, manager, record)
    successor, _ = next_session(manager)
    if change == 'renderer':
        # A rebuilt tedrender.dll changes renderer_version (its size and mtime).
        monkeypatch.setattr(manager_module, 'renderer_version', lambda backend: 'fake-2')
    elif change == 'game':
        install = Install(tmp_path / 'other-game')
    else:
        mod: Path = tmp_path / 'mod'
        write(mod, 'Data/XML/readme.txt', b'')
        install.mods = [mod]
    try:
        successor.load_last_session_cards(install.sources()[0])
        assert successor.shown_path(*CHOICE) is None
    finally:
        successor.stop()


def test_loading_another_install_retires_the_confirmed_paths_and_render_policy(
        first_session: Session, tmp_path: Path) -> None:
    install, manager, record = first_session
    run(install, manager, record)
    other: Install = Install(tmp_path / 'other-game')
    manager.load_last_session_cards(other.sources()[0])
    assert manager.path(*CHOICE) is None and manager.shown_path(*CHOICE) is None
    manager.rebuild()
    assert manager.asset_policy is None and manager.xml_policy is None
    assert manager.process is None and not manager._fingerprint_requests


@pytest.mark.parametrize('action', ['stop', 'reset_install'])
def test_install_withdrawal_listener_cancels_a_warm_load(
        first_session: Session, tmp_path: Path, action: str) -> None:
    install, manager, _ = first_session
    assets: GameData = install.sources()[0]
    digest: str = install.key().digest
    manager.cache.write_index(index_stamp(policy(assets), 'fake-1'), {CHOICE: digest})
    manager.load_last_session_cards(assets)
    assert manager.shown_path(*CHOICE) == manager.cache.card_path(digest)

    other_assets: GameData = Install(tmp_path / 'other-game').sources()[0]
    manager.cache.write_index(index_stamp(policy(other_assets), 'fake-1'), {CHOICE: digest})
    withdrawn: list[tuple[str, str]] = []

    def _on_manager_card_outdated(name: str, kind: str) -> None:
        withdrawn.append((name, kind))
        getattr(manager, action)()

    manager.card_outdated.connect(_on_manager_card_outdated)
    manager.load_last_session_cards(other_assets)
    assert withdrawn == [CHOICE]
    assert manager.shown_path(*CHOICE) is None


def test_start_with_a_new_renderer_drops_cards_loaded_before_the_change(
        first_session: Session, monkeypatch: pytest.MonkeyPatch) -> None:
    install, manager, record = first_session
    run(install, manager, record)
    successor, _ = next_session(manager)
    try:
        successor.load_last_session_cards(install.sources()[0])
        assert successor.shown_path(*CHOICE) is not None
        monkeypatch.setattr(manager_module, 'renderer_version', lambda backend: 'fake-2')
        successor.set_paused(True)
        successor.start(*install.sources(), [CHOICE])
        assert successor.shown_path(*CHOICE) is None
    finally:
        successor.stop()


@pytest.mark.parametrize('action', ['stop', 'reset_install', 'retry'])
def test_renderer_withdrawal_listener_owns_the_request(
        first_session: Session, monkeypatch: pytest.MonkeyPatch, action: str) -> None:
    install, manager, record = first_session
    sources: tuple[GameData, GameData] = install.sources()
    assets, xml = sources
    manager.cache.write_index(index_stamp(policy(assets), 'fake-1'), {CHOICE: install.key().digest})
    manager.load_last_session_cards(assets)
    manager.set_paused(True)
    monkeypatch.setattr(manager_module, 'renderer_version', lambda backend: 'fake-2')
    withdrawn: list[tuple[str, str]] = []

    def on_card_outdated(name: str, kind: str) -> None:
        withdrawn.append((name, kind))
        if action == 'retry':
            manager.retry([CHOICE])
        elif action == 'stop':
            manager.stop()
        else:
            manager.reset_install()

    manager.card_outdated.connect(on_card_outdated)
    manager.start(assets, xml, [CHOICE])
    assert withdrawn == [CHOICE]
    assert manager._stopped == (action != 'retry')
    if action == 'retry':
        assert record.progresses == [(0, 1)]
    else:
        assert manager._held_batches is None


def test_fingerprints_and_index_use_the_same_renderer_stamp(
        first_session: Session, monkeypatch: pytest.MonkeyPatch) -> None:
    install, manager, record = first_session
    versions: Iterator[str] = iter(('fake-1', 'fake-2'))
    monkeypatch.setattr(manager_module, 'renderer_version', lambda backend: next(versions))
    run(install, manager, record)
    manager.stop()
    assert manager.cache.wait_for_index(WRITER_TIMEOUT_S)
    index: dict[str, object] = saved_index(manager)
    assert index['stamp'] == index_stamp(policy(install.sources()[0]), 'fake-1')
    assert index['cards'] == [['A', 'land', install.key(renderer_version='fake-1').digest]]


def test_confirm_pass_replaces_a_changed_card(first_session: Session) -> None:
    install, manager, record = first_session
    run(install, manager, record)
    old_card: Path = manager.path(*CHOICE)
    old_image: bytes = old_card.read_bytes()
    write(install.root, 'Data/Art/Models/a.alo', sky_alo(dome_lift=53))
    successor, successor_record = next_session(manager)
    events: list[str] = []
    successor.card_outdated.connect(lambda name, kind: events.append('outdated'))
    successor.card_ready.connect(lambda name, kind, path: events.append('ready'))
    try:
        successor.load_last_session_cards(install.sources()[0])
        assert successor.shown_path(*CHOICE) == old_card
        successor.start(*install.sources(), [CHOICE])
        wait_until(lambda: successor_record.ready)
        assert events == ['outdated', 'ready'], 'the stale card is blanked before the new one renders'
        new_card: Path = successor.shown_path(*CHOICE)
        assert new_card != old_card and new_card.read_bytes() != old_image
        successor.stop()
        assert successor.cache.wait_for_index(WRITER_TIMEOUT_S)
        assert saved_index(successor)['cards'] == [['A', 'land', install.key().digest]]
    finally:
        successor.stop()


def test_closing_after_a_mismatch_cannot_restore_the_old_card(first_session: Session) -> None:
    install, manager, record = first_session
    run(install, manager, record)
    write(install.root, 'Data/Art/Models/a.alo', sky_alo(dome_lift=53))
    successor, _ = next_session(manager)

    def pause_before_render(name: str, kind: str) -> None:
        successor.set_paused(True)

    successor.card_outdated.connect(pause_before_render)
    try:
        successor.load_last_session_cards(install.sources()[0])
        assert successor.shown_path(*CHOICE) is not None
        successor.start(*install.sources(), [CHOICE])
        wait_until(lambda: successor.shown_path(*CHOICE) is None)
        assert successor.process is None
        reopened, _ = next_session(successor)
        try:
            reopened.load_last_session_cards(install.sources()[0])
            assert reopened.shown_path(*CHOICE) is None
        finally:
            reopened.stop()
    finally:
        successor.stop()


def test_confirm_pass_keeps_an_unchanged_card_without_rendering(first_session: Session) -> None:
    install, manager, record = first_session
    run(install, manager, record)
    card: Path = manager.path(*CHOICE)
    successor, successor_record = next_session(manager)
    outdated: list[str] = []
    successor.card_outdated.connect(lambda name, kind: outdated.append(name))
    try:
        successor.load_last_session_cards(install.sources()[0])
        run(install, successor, successor_record)
        assert not outdated and successor.process is None
        assert successor.shown_path(*CHOICE) == successor.path(*CHOICE) == card
    finally:
        successor.stop()


def test_type_failing_now_drops_its_index_card(first_session: Session) -> None:
    install, manager, record = first_session
    run(install, manager, record)
    install.set_xml(b'<Root><Prop Name="A"></Prop></Root>')
    successor, successor_record = next_session(manager)
    try:
        successor.load_last_session_cards(install.sources()[0])
        run(install, successor, successor_record)
        assert successor_record.failed and successor.shown_path(*CHOICE) is None
        successor.stop()
        assert successor.cache.wait_for_index(WRITER_TIMEOUT_S)
        assert saved_index(successor)['cards'] == []
    finally:
        successor.stop()


def test_types_not_offered_lose_their_index_card(first_session: Session) -> None:
    install, manager, record = first_session
    run(install, manager, record, [CHOICE, ('B', 'land')])
    successor, successor_record = next_session(manager)
    try:
        successor.load_last_session_cards(install.sources()[0])
        assert successor.shown_path('B', 'land') is not None
        run(install, successor, successor_record)
        assert successor.shown_path('B', 'land') is None, 'no fingerprint will ever confirm it'
        reopened, _ = next_session(successor)
        try:
            reopened.load_last_session_cards(install.sources()[0])
            assert reopened.shown_path('B', 'land') is None
            assert reopened.shown_path(*CHOICE) is not None
        finally:
            reopened.stop()
    finally:
        successor.stop()


@pytest.mark.parametrize('content', [
    b'not json', b'[]', b'{"format": 1}',
    b'[' * DEEP_JSON_NESTING + b']' * DEEP_JSON_NESTING,
], ids=['garbage', 'list', 'no stamp', 'excessive nesting'])
def test_corrupt_index_is_no_index(first_session: Session, content: bytes) -> None:
    install, manager, record = first_session
    (manager.cache.root).mkdir(parents=True, exist_ok=True)
    (manager.cache.root / INDEX_FILE_NAME).write_bytes(content)
    manager.load_last_session_cards(install.sources()[0])
    assert manager.shown_path(*CHOICE) is None
    run(install, manager, record)
    manager.stop()
    assert manager.cache.wait_for_index(WRITER_TIMEOUT_S)
    assert saved_index(manager)['cards'] == [['A', 'land', install.key().digest]]


def test_index_skips_malformed_rows_in_a_matching_index(first_session: Session) -> None:
    install, manager, record = first_session
    run(install, manager, record)
    successor, _ = next_session(manager)
    assert manager.cache.wait_for_index(WRITER_TIMEOUT_S)
    index: dict[str, object] = saved_index(manager)
    index['cards'] = [['SHORT', 'land'], [0, 'land', install.key().digest],
                      ['A', 'land', install.key().digest]]
    (manager.cache.root / INDEX_FILE_NAME).write_text(json.dumps(index), encoding='utf-8')
    try:
        successor.load_last_session_cards(install.sources()[0])
        assert successor.shown_path('SHORT', 'land') is None
        assert successor.shown_path(*CHOICE) == manager.path(*CHOICE)
        assert successor.cache.read_index(index_stamp(policy(install.sources()[0]), 'fake-1')) == {
            CHOICE: install.key().digest}
    finally:
        successor.stop()


def test_index_bigger_than_the_read_limit_is_ignored(first_session: Session, monkeypatch: pytest.MonkeyPatch) -> None:
    install, manager, _ = first_session
    stamp: ThumbnailIndexStamp = index_stamp(policy(install.sources()[0]), 'fake-1')
    manager.cache.write_index(stamp, {CHOICE: install.key().digest})
    assert manager.cache.read_index(stamp)
    monkeypatch.setattr(cache_module, 'INDEX_READ_LIMIT_BYTES', SMALL_INDEX_LIMIT_BYTES, raising=False)
    with (manager.cache.root / INDEX_FILE_NAME).open('ab') as stream:
        stream.write(b' ' * SMALL_INDEX_LIMIT_BYTES)
    assert manager.cache.read_index(stamp) == {}


def test_index_digest_never_leaves_the_cache_folder(first_session: Session) -> None:
    install, manager, record = first_session
    run(install, manager, record)
    manager.stop()
    assert manager.cache.wait_for_index(WRITER_TIMEOUT_S)
    index: dict[str, object] = saved_index(manager)
    index['cards'] = [['A', 'land', '../../outside'], ['B', 'land', 'F' * 64]]
    (manager.cache.root / INDEX_FILE_NAME).write_text(json.dumps(index), encoding='utf-8')
    successor, _ = next_session(manager)
    try:
        successor.load_last_session_cards(install.sources()[0])
        assert successor.shown_path(*CHOICE) is None and successor.shown_path('B', 'land') is None
    finally:
        successor.stop()


def test_missing_card_file_is_harmless(first_session: Session) -> None:
    install, manager, record = first_session
    run(install, manager, record)
    manager.path(*CHOICE).unlink()
    successor, successor_record = next_session(manager)
    try:
        successor.load_last_session_cards(install.sources()[0])
        run(install, successor, successor_record)
        assert successor.path(*CHOICE).is_file()
    finally:
        successor.stop()


def test_rebuild_forgets_the_index(first_session: Session) -> None:
    install, manager, record = first_session
    run(install, manager, record)
    manager.stop()
    manager.load_last_session_cards(install.sources()[0])
    manager.rebuild()
    assert manager.shown_path(*CHOICE) is None
    assert manager.cache.wait_for_index(WRITER_TIMEOUT_S)
    assert not (manager.cache.root / INDEX_FILE_NAME).exists()


@pytest.mark.parametrize('boundary', ['stop', 'rebuild'])
def test_previous_index_timer_cannot_flush_the_next_request_early(
        first_session: Session, monkeypatch: pytest.MonkeyPatch, boundary: str) -> None:
    install, manager, _ = first_session
    monkeypatch.setattr(manager_module, 'INDEX_SAVE_DELAY_MS', TIMER_TEST_DELAY_MS)
    successor, _ = next_session(manager)
    successor.set_paused(True)
    try:
        successor.start(*install.sources(), [CHOICE, ('B', 'land')])
        successor._remember_card(install.key())
        QTest.qWait(TIMER_TEST_RESTART_MS)
        if boundary == 'stop':
            successor.start(*install.sources(), [CHOICE, ('B', 'land')])
        else:
            successor.rebuild()
        assert successor.cache.wait_for_index(WRITER_TIMEOUT_S)
        index_path: Path = successor.cache.root / INDEX_FILE_NAME
        previous_index: bytes | None = index_path.read_bytes() if index_path.exists() else None
        successor._remember_card(install.key('B'))
        QTest.qWait(TIMER_TEST_OBSERVE_MS)
        assert (index_path.read_bytes() if index_path.exists() else None) == previous_index
        wait_until(lambda: index_path.exists() and index_path.read_bytes() != previous_index)
    finally:
        successor.stop()


@pytest.mark.parametrize('boundary', ['stop', 'rebuild'])
def test_request_changes_enqueue_the_latest_index_update(
        first_session: Session, monkeypatch: pytest.MonkeyPatch, boundary: str) -> None:
    install, manager, _ = first_session
    first_write_started: Event = Event()
    release_first_write: Event = Event()
    atomic_write: Callable[[Path, bytes], None] = manager.cache._atomic
    gui_thread: int = get_ident()
    serialization_threads: list[int] = []
    write_threads: list[int] = []
    snapshots: list[list[list[str]]] = []

    def serialize_index(index: object, *, ensure_ascii: bool) -> str:
        serialization_threads.append(get_ident())
        return json.dumps(index, ensure_ascii=ensure_ascii)

    def watch_index_write(path: Path, payload: bytes) -> None:
        if path.name == INDEX_FILE_NAME:
            thread: int = get_ident()
            write_threads.append(thread)
            snapshots.append(json.loads(payload)['cards'])
            if len(write_threads) == 1:
                first_write_started.set()
                if thread != gui_thread:
                    assert release_first_write.wait(WRITER_TIMEOUT_S)
        atomic_write(path, payload)

    monkeypatch.setattr(manager.cache, '_atomic', watch_index_write)
    monkeypatch.setattr(cache_module, 'json', SimpleNamespace(loads=json.loads, dumps=serialize_index))
    manager.set_paused(True)
    try:
        manager.start(*install.sources(), [CHOICE, ('B', 'land')])
        first_digest: str = install.key().digest
        second_digest: str = install.key('B').digest
        manager._remember_card(install.key())
        manager._save_index()
        wait_until(first_write_started.is_set)
        assert len(write_threads) == 1 and write_threads[0] != gui_thread
        manager._remember_card(install.key('B'))
        manager._save_index()
        if boundary == 'stop':
            manager.stop()
        else:
            manager.rebuild()
        release_first_write.set()
        assert manager.cache.wait_for_index(WRITER_TIMEOUT_S)
        if boundary == 'stop':
            assert saved_index(manager)['cards'] == [['A', 'land', first_digest], ['B', 'land', second_digest]]
        else:
            assert not (manager.cache.root / INDEX_FILE_NAME).exists()
        assert serialization_threads == write_threads
        first_snapshot: list[list[str]] = [['A', 'land', first_digest]]
        latest_snapshot: list[list[str]] = [*first_snapshot, ['B', 'land', second_digest]]
        assert snapshots == ([first_snapshot, latest_snapshot] if boundary == 'stop' else [first_snapshot])
        assert len(set(write_threads)) == 1
        assert all(thread != gui_thread for thread in write_threads)
    finally:
        release_first_write.set()
        manager.stop()


def test_caches_sharing_a_root_cannot_restore_an_older_index(
        first_session: Session, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    install, manager, _ = first_session
    first: ThumbnailCache = manager.cache
    (tmp_path / 'alias').mkdir()
    second: ThumbnailCache = ThumbnailCache(tmp_path / 'alias' / '..' / first.root.name)
    stamp: ThumbnailIndexStamp = index_stamp(policy(install.sources()[0]), 'fake-1')
    first_write_started: Event = Event()
    release_first_write: Event = Event()
    second_write_started: Event = Event()
    first_atomic: Callable[[Path, bytes], None] = first._atomic
    second_atomic: Callable[[Path, bytes], None] = second._atomic

    def block_first_write(path: Path, payload: bytes) -> None:
        first_write_started.set()
        assert release_first_write.wait(WRITER_TIMEOUT_S)
        first_atomic(path, payload)

    def record_second_write(path: Path, payload: bytes) -> None:
        second_write_started.set()
        second_atomic(path, payload)

    monkeypatch.setattr(first, '_atomic', block_first_write)
    monkeypatch.setattr(second, '_atomic', record_second_write)
    first.queue_index_save(stamp, {CHOICE: install.key().digest})
    try:
        assert first_write_started.wait(WRITER_TIMEOUT_S)
        second.queue_index_save(stamp, {})
        assert not second_write_started.wait(SLOW_WRITE_SECONDS), 'the newer save overtook the older save'
    finally:
        release_first_write.set()
    assert second.wait_for_index(WRITER_TIMEOUT_S)
    assert second_write_started.is_set() and saved_index(manager)['cards'] == []


@pytest.mark.parametrize('boundary', ['retry', 'shutdown'])
@pytest.mark.parametrize('filename', [INDEX_FILE_NAME, FAILURES_FILE_NAME])
def test_slow_cache_save_does_not_delay_retry_or_exceed_shutdown_budget(
        first_session: Session, monkeypatch: pytest.MonkeyPatch, boundary: str, filename: str) -> None:
    install, manager, _ = first_session
    write_started: Event = Event()
    release_write: Event = Event()
    atomic_write: Callable[[Path, bytes], None] = manager.cache._atomic

    def block_cache_write(path: Path, payload: bytes) -> None:
        if path.name == filename:
            write_started.set()
            assert release_write.wait(WRITER_TIMEOUT_S)
        atomic_write(path, payload)

    monkeypatch.setattr(manager.cache, '_atomic', block_cache_write)
    monkeypatch.setattr(manager_module, 'SHUTDOWN_TIMEOUT_SECONDS', SHUTDOWN_TEST_BUDGET_SECONDS)
    manager.set_paused(True)
    manager.start(*install.sources(), [CHOICE])
    manager._remember_card(install.key())
    manager._save_index()
    reason: str = 'synthetic failure'
    manager.cache.fail(ThumbnailKey(*CHOICE, install.key().digest), reason, defer=True)
    manager.cache.save_failures(background=True)
    release_timer: Timer = Timer(SLOW_WRITE_SECONDS, release_write.set)
    try:
        assert write_started.wait(WRITER_TIMEOUT_S)
        release_timer.start()
        if boundary == 'retry':
            manager.retry([CHOICE])
        else:
            manager.shutdown()
        assert not release_write.is_set(), f'{boundary} waited for the blocked {filename} write'
    finally:
        release_write.set()
        release_timer.cancel()
    assert manager.cache.wait_for_index(WRITER_TIMEOUT_S)
    assert manager.cache.wait_for_failures(WRITER_TIMEOUT_S)
    assert (manager.cache.root / INDEX_FILE_NAME).is_file()
    failures: list[list[str]] = json.loads((manager.cache.root / FAILURES_FILE_NAME).read_text(encoding='utf-8'))
    assert failures == ([] if boundary == 'retry' else [[*CHOICE, install.key().digest, reason]])


def test_application_quit_drains_shared_writer_with_one_deadline(
        first_session: Session, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    install, manager, _ = first_session
    managers: list[ThumbnailManager] = [manager, *(
        ThumbnailManager(ThumbnailCache(manager.cache.root), 'fake')
        for _ in range(SHUTDOWN_MANAGER_COUNT - 1))]
    deleted_manager: ThumbnailManager = ThumbnailManager(ThumbnailCache(manager.cache.root), 'fake')
    deleted_manager.deleteLater()
    QCoreApplication.sendPostedEvents(deleted_manager, QEvent.Type.DeferredDelete)
    write_started: Event = Event()
    release_write: Event = Event()
    write_index: Callable[[ThumbnailIndexStamp, IndexDigests], None] = manager.cache.write_index

    def block_index_write(stamp: ThumbnailIndexStamp, digests: IndexDigests) -> None:
        write_started.set()
        assert release_write.wait(WRITER_TIMEOUT_S)
        write_index(stamp, digests)

    monkeypatch.setattr(manager.cache, 'write_index', block_index_write)
    monkeypatch.setattr(manager_module, 'SHUTDOWN_TIMEOUT_SECONDS', SHUTDOWN_TEST_BUDGET_SECONDS)
    for window_manager in managers:
        window_manager.set_paused(True)
        window_manager.start(*install.sources(), [CHOICE])
    manager._remember_card(install.key())
    manager._save_index()
    try:
        assert write_started.wait(WRITER_TIMEOUT_S)
        app: QCoreApplication = QCoreApplication.instance()
        started_seconds: float = perf_counter()
        app.aboutToQuit.emit()
        elapsed_seconds: float = perf_counter() - started_seconds
        assert elapsed_seconds < SHUTDOWN_TEST_LIMIT_SECONDS, elapsed_seconds
        assert all(window_manager._stopped for window_manager in managers)
        assert caplog.text.count('Thumbnail cache writer still running at application shutdown') == 1
    finally:
        release_write.set()
        assert manager.cache.wait_for_index(WRITER_TIMEOUT_S)


def test_a_failed_writer_launch_can_retry_the_pending_index(
        first_session: Session, monkeypatch: pytest.MonkeyPatch) -> None:
    install, manager, _ = first_session
    stamp: ThumbnailIndexStamp = index_stamp(policy(install.sources()[0]), 'fake-1')
    digest: str = install.key().digest

    def fail_to_start(_thread: Thread) -> None:
        raise RuntimeError('synthetic thread launch failure')

    with monkeypatch.context() as launch:
        launch.setattr(cache_module.Thread, 'start', fail_to_start)
        manager.cache.queue_index_save(stamp, {CHOICE: digest})
    manager.stop()
    assert manager.cache.wait_for_index(WRITER_TIMEOUT_S)
    assert saved_index(manager)['cards'] == [[*CHOICE, digest]]


@pytest.mark.parametrize('save_before_stop', [True, False], ids=['already-failed', 'submitted-at-stop'])
def test_stop_retries_a_failed_index_invalidation(
        first_session: Session, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
        save_before_stop: bool) -> None:
    install, manager, _ = first_session
    sources: tuple[GameData, GameData] = install.sources()
    assets, xml = sources
    stamp: ThumbnailIndexStamp = index_stamp(policy(assets), 'fake-1')
    manager.cache.write_index(stamp, {CHOICE: install.key().digest})
    attempts: list[Path] = []
    atomic_write: Callable[[Path, bytes], None] = manager.cache._atomic

    def fail_first_index_write(path: Path, payload: bytes) -> None:
        attempts.append(path)
        if len(attempts) == 1:
            raise PermissionError('index temporarily locked')
        atomic_write(path, payload)

    monkeypatch.setattr(manager.cache, '_atomic', fail_first_index_write)
    manager.set_paused(True)
    manager.start(assets, xml, [])
    if save_before_stop:
        manager._save_index()
        assert manager.cache.wait_for_index(WRITER_TIMEOUT_S)
        assert saved_index(manager)['cards'] == [['A', 'land', install.key().digest]]
        assert manager.cache.read_index(stamp) == {}, 'a new window must see the pending invalidation'
    manager.stop()
    assert manager.cache.wait_for_index(WRITER_TIMEOUT_S)
    assert 'Thumbnail cache could not save index.json' in caplog.text
    assert saved_index(manager)['cards'] == []
    assert len(attempts) == 2
