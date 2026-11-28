"""GUI-thread cost of thumbnail bookkeeping (Phase 3 M5, verification criteria heartbeat).

On the real game the failure record holds hundreds of entries and the
browser asks for thousands of card paths. Neither may touch the disk per card.
"""
from collections.abc import Callable
import json
from pathlib import Path
from threading import Event, current_thread, main_thread

import pytest
from PySide6.QtCore import QProcess

from tededit.thumbnails.cache import FAILURES_FILE_NAME, INDEX_FILE_NAME, FailureRecords, ThumbnailCache, YAWS
from tededit.thumbnails.identity import ThumbnailIndexStamp, ThumbnailKey
from tededit.thumbnails.manager import ThumbnailManager
from test_thumbnail_identity import Install
from test_thumbnail_worker import Recorder, setup, run, wait_until  # noqa: F401


WRITE_TIMEOUT_SECONDS = 5.0
DEEP_JSON_NESTING = 8_000


def key(name, digest=None):
    return ThumbnailKey(name, "land", digest or f"{name.lower():0<64}"[:64])


def stage(root: Path, k):
    root.mkdir(parents=True, exist_ok=True)
    for name in [f"{k.digest}-{yaw}.png" for yaw in YAWS] + [f"{k.digest}.png"]:
        (root / name).write_bytes(b"png")
    return root


@pytest.fixture
def reads(monkeypatch):
    """Counts reads of any failures.json."""
    counted, original = [], Path.read_text
    def read_text(self, *args, **kwargs):
        if self.name == "failures.json":
            counted.append(self)
        return original(self, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", read_text)
    return counted


def test_promote_skips_failure_file_when_card_never_failed(tmp_path, reads, monkeypatch):
    cache = ThumbnailCache(tmp_path / "cards")
    cache.fail(key("Broken"), "No model")
    saves = []
    monkeypatch.setattr(cache, "_atomic", lambda path, data, original=cache._atomic: (
        saves.append(path.name), original(path, data)))
    reads.clear()
    for name in ("A", "B", "C"):
        assert cache.promote(key(name), stage(tmp_path / "staging" / name, key(name)))
    assert reads == [] and "failures.json" not in saves
    assert cache.failures() == {("Broken", "land"): "No model"}


def test_deferred_failures_save_once_and_merge_other_writers(tmp_path, monkeypatch):
    first, second = ThumbnailCache(tmp_path / "cards"), ThumbnailCache(tmp_path / "cards")
    saves = []
    monkeypatch.setattr(first, "_save_failures", lambda failures, original=first._save_failures: (
        saves.append(len(failures)), original(failures)))
    for name in ("A", "B", "C"):
        first.fail(key(name), f"{name} failed", defer=True)
    assert saves == [] and ThumbnailCache(tmp_path / "cards").failures() == {}
    second.fail(key("Other"), "elsewhere")
    first.save_failures()
    assert saves == [4]
    assert set(ThumbnailCache(tmp_path / "cards").failures()) == {
        ("A", "land"), ("B", "land"), ("C", "land"), ("Other", "land")}
    first.save_failures()
    assert saves == [4]


def test_forget_of_a_known_failure_still_persists(tmp_path):
    cache = ThumbnailCache(tmp_path / "cards")
    cache.fail(key("A"), "No model")
    assert cache.promote(key("A"), stage(tmp_path / "staging", key("A")))
    assert ThumbnailCache(tmp_path / "cards").failures() == {}


def test_cold_deferred_failure_then_promotion_is_forgotten(tmp_path):
    """A deferred failure on a fresh instance lands in the memo, so the
    promotion that follows forgets it instead of saving it as failed."""
    cache = ThumbnailCache(tmp_path / "cards")
    cache.fail(key("A"), "No model", defer=True)
    assert cache.promote(key("A"), stage(tmp_path / "staging", key("A")))
    cache.save_failures()
    assert cache.failures() == {}
    assert ThumbnailCache(tmp_path / "cards").failures() == {}


def test_manager_path_is_memoised_after_ready(setup, monkeypatch):
    install, manager, record = setup
    run(install, manager, record)
    published = manager.path("A", "land")
    assert published is not None and published.is_file()
    monkeypatch.setattr(manager.cache, "get", lambda key: pytest.fail("path() stat the cache again"))
    assert manager.path("A", "land") == published
    assert manager.path("Missing", "land") is None


def test_manager_rebuild_forgets_memoised_paths(setup):
    install, manager, record = setup
    run(install, manager, record)
    assert manager.path("A", "land") is not None
    manager.rebuild()
    assert manager.path("A", "land") is None


def test_manager_batches_failure_saves_and_queues_them_on_stop(
        setup: tuple[Install, ThumbnailManager, Recorder], monkeypatch: pytest.MonkeyPatch) -> None:
    install, manager, record = setup
    saves = []
    original = manager.cache._save_failures
    monkeypatch.setattr(manager.cache, "_save_failures", lambda failures: (saves.append(len(failures)),
                                                                            original(failures)))
    monkeypatch.setenv("TEDEDIT_THUMBNAIL_FAULT", "crash:A")
    run(install, manager, record, [("A", "land"), ("Missing1", "land"), ("Missing2", "land")])
    assert len(record.failed) == 3
    manager.stop()
    assert manager.cache.wait_for_failures(WRITE_TIMEOUT_SECONDS)
    assert len(saves) <= 2, saves
    assert set(ThumbnailCache(manager.cache.root).failures()) == {
        ("A", "land"), ("Missing1", "land"), ("Missing2", "land")}


def test_shutdown_saves_both_metadata_files_after_a_write_error(
    setup: tuple[Install, ThumbnailManager, Recorder],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install, manager, _ = setup
    card: ThumbnailKey = install.key()
    failed_card: ThumbnailKey = key("Broken")
    shutdown_writes_queued: Event = Event()
    has_failed = False
    atomic_write: Callable[[Path, bytes], None] = manager.cache._atomic
    finish_shutdown: Callable[[float], None] = manager._finish_shutdown

    def fail_first_write(path: Path, payload: bytes) -> None:
        nonlocal has_failed
        if not has_failed:
            # Wait until stop has queued both files and granted their retries.
            assert shutdown_writes_queued.wait(WRITE_TIMEOUT_SECONDS)
            has_failed = True
            raise RecursionError("synthetic cache write failure")
        atomic_write(path, payload)

    def release_first_write(deadline_seconds: float) -> None:
        shutdown_writes_queued.set()
        finish_shutdown(deadline_seconds)

    monkeypatch.setattr(manager.cache, "_atomic", fail_first_write)
    monkeypatch.setattr(manager, "_finish_shutdown", release_first_write)
    manager.set_paused(True)
    manager.start(*install.sources(), [])
    manager._remember_card(card)
    manager.cache.fail(failed_card, "No model", defer=True)

    manager.shutdown()

    assert has_failed
    index_path: Path = manager.cache.root / INDEX_FILE_NAME
    failures_path: Path = manager.cache.root / FAILURES_FILE_NAME
    assert json.loads(index_path.read_text(encoding="utf-8"))["cards"] == [
        [card.type_name, card.kind, card.digest]
    ]
    assert json.loads(failures_path.read_text(encoding="utf-8")) == [
        [failed_card.type_name, failed_card.kind, failed_card.digest, "No model"]
    ]


def test_stop_cancels_a_running_fingerprint_job(setup, monkeypatch):
    """A closed window's fingerprint job must not keep reading the whole game
    (and holding its archives) after the manager stops."""
    from tededit.thumbnails import identity
    install, manager, record = setup
    jobs, seen = [], []
    manager.task_starter = lambda generation, operation: jobs.append(operation)
    original = identity._fingerprint
    def counting(*args, **kwargs):
        seen.append(args[2])
        if len(seen) == 1:
            manager.stop()          # the window closes while the job runs
        return original(*args, **kwargs)
    monkeypatch.setattr(identity, "_fingerprint", counting)
    manager.start(*install.sources(), [("A", "land"), ("B", "land"), ("C", "land")])
    assert len(jobs) == 1
    jobs[0]()
    assert seen == ["A"]


def test_fingerprint_cancelled_during_setup_skips_catalogue_parse(monkeypatch):
    from tededit.thumbnails import identity
    monkeypatch.setattr(identity, "from_policy", lambda policy, cache_root: object())
    monkeypatch.setattr(identity, "import_kernel_module",
                        lambda name: pytest.fail("parsed the XML catalogue after cancel"))
    assert identity.fingerprint_choices({}, {}, [("A", "land")], 1, None, cancelled=lambda: True) == []


def test_background_failure_saves_merge_in_order_across_caches(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first: ThumbnailCache = ThumbnailCache(tmp_path / "cards")
    second: ThumbnailCache = ThumbnailCache(first.root)
    first_write_started: Event = Event()
    release_first_write: Event = Event()
    second_write_started: Event = Event()
    first_save: Callable[[FailureRecords], None] = first._save_failures
    second_save: Callable[[FailureRecords], None] = second._save_failures

    def block_first_write(records: FailureRecords) -> None:
        first_write_started.set()
        assert release_first_write.wait(WRITE_TIMEOUT_SECONDS)
        first_save(records)

    def record_second_write(records: FailureRecords) -> None:
        assert current_thread() is not main_thread()
        second_write_started.set()
        second_save(records)

    monkeypatch.setattr(first, "_save_failures", block_first_write)
    monkeypatch.setattr(second, "_save_failures", record_second_write)
    first.fail(key("A"), "No model", defer=True)
    first.save_failures(background=True)
    try:
        assert first_write_started.wait(WRITE_TIMEOUT_SECONDS)
        second.fail(key("B"), "Crashed", defer=True)
        second.forget_failure("A", "land", defer=True)
        second.save_failures(background=True)
        assert second.failures() == {("B", "land"): "Crashed"}
        assert not second_write_started.is_set()
    finally:
        release_first_write.set()
    assert second.wait_for_failures(WRITE_TIMEOUT_SECONDS)
    assert second_write_started.is_set()
    assert first._read_failures() == {("B", "land"): (key("B").digest, "Crashed")}


@pytest.mark.parametrize("background", [False, True])
def test_failed_failures_write_keeps_changes_and_never_raises(tmp_path, monkeypatch, background):
    """A transient write failure (an indexer holding failures.json) must not
    surface in stop(), clear() or a catalogue refresh, and the next save
    writes the changes it lost; newer changes win."""
    cache = ThumbnailCache(tmp_path / "cards")
    original, attempts = cache._save_failures, []
    def flaky(failures):
        attempts.append(dict(failures))
        if len(attempts) == 1:
            raise PermissionError("failures.json is in use")
        original(failures)
    monkeypatch.setattr(cache, "_save_failures", flaky)
    cache.fail(key("A"), "No model", defer=True)
    cache.fail(key("B"), "No model", defer=True)
    cache.save_failures(background=background)
    assert cache.wait_for_failures(WRITE_TIMEOUT_SECONDS)
    cache.fail(key("B"), "Crashed", defer=True)
    assert cache.failures() == {("A", "land"): "No model", ("B", "land"): "Crashed"}
    cache.save_failures()
    assert ThumbnailCache(tmp_path / "cards").failures() == {("A", "land"): "No model", ("B", "land"): "Crashed"}
    cache.clear()


def test_failed_write_never_resurrects_a_record_a_later_write_replaced(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache: ThumbnailCache = ThumbnailCache(tmp_path / "cards")
    save_failures: Callable[[FailureRecords], None] = cache._save_failures
    attempts: list[FailureRecords] = []
    first_key: ThumbnailKey = key("A")
    replacement_key: ThumbnailKey = key("A", key("B").digest)

    def fail_first_save(records: FailureRecords) -> None:
        attempts.append(records)
        if len(attempts) == 1:
            raise PermissionError("failures.json is in use")
        save_failures(records)

    monkeypatch.setattr(cache, "_save_failures", fail_first_save)
    cache.fail(first_key, "first", defer=True)
    cache.save_failures(background=True)
    assert cache.wait_for_failures(WRITE_TIMEOUT_SECONDS)
    assert attempts == [{("A", "land"): (first_key.digest, "first")}]
    cache.fail(replacement_key, "second", defer=True)
    cache.save_failures(background=True)
    assert cache.wait_for_failures(WRITE_TIMEOUT_SECONDS)
    failures_path: Path = cache.root / FAILURES_FILE_NAME
    assert json.loads(failures_path.read_text(encoding="utf-8")) == [["A", "land", replacement_key.digest, "second"]]


def test_deeply_nested_failures_file_is_replaced(tmp_path: Path) -> None:
    cache: ThumbnailCache = ThumbnailCache(tmp_path)
    failed_key: ThumbnailKey = key("A")
    cache.fail(failed_key, "No model", defer=True)
    failures_path: Path = cache.root / FAILURES_FILE_NAME
    failures_path.write_text("[" * DEEP_JSON_NESTING + "]" * DEEP_JSON_NESTING, encoding="utf-8")

    cache.save_failures(background=True)

    assert cache.wait_for_failures(WRITE_TIMEOUT_SECONDS)
    assert json.loads(failures_path.read_text(encoding="utf-8")) == [["A", "land", failed_key.digest, "No model"]]


def test_unexpected_write_error_keeps_pending_updates_for_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    cache: ThumbnailCache = ThumbnailCache(tmp_path)
    failed_key: ThumbnailKey = key("A")

    def fail_save(_records: FailureRecords) -> None:
        raise RuntimeError("synthetic cache writer failure")

    with monkeypatch.context() as failing_write:
        failing_write.setattr(cache, "_save_failures", fail_save)
        cache.fail(failed_key, "No model", defer=True)
        cache.save_failures(background=True)
        assert cache.wait_for_writes(WRITE_TIMEOUT_SECONDS)

    assert "synthetic cache writer failure" in caplog.text
    assert not (cache.root / FAILURES_FILE_NAME).exists()
    assert cache.wait_for_failures(0)
    assert cache.wait_for_writes(0)
    stamp: ThumbnailIndexStamp = ThumbnailIndexStamp(renderer="fake", game="test", mods=[])
    cache.queue_index_save(stamp, {})
    cache.retry_pending_saves()
    assert cache.wait_for_writes(WRITE_TIMEOUT_SECONDS)
    assert (cache.root / INDEX_FILE_NAME).is_file()
    failures_path: Path = cache.root / FAILURES_FILE_NAME
    assert json.loads(failures_path.read_text(encoding="utf-8")) == [["A", "land", failed_key.digest, "No model"]]


def test_a_held_failures_file_fails_the_write_instead_of_truncating_it(tmp_path, monkeypatch):
    cache = ThumbnailCache(tmp_path / "cards")
    for name in ("A", "B", "C"):
        cache.fail(key(name), "No model", defer=True)
    cache.save_failures()
    original = Path.read_text
    held = [True]
    def read_text(self, *args, **kwargs):
        if self.name == "failures.json" and held[0]:
            raise PermissionError("held by an indexer")
        return original(self, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", read_text)
    cache.fail(key("D"), "No model", defer=True)
    cache.save_failures(background=True)
    assert cache.wait_for_failures(WRITE_TIMEOUT_SECONDS)
    held[0] = False
    assert set(cache._read_failures()) == {("A", "land"), ("B", "land"), ("C", "land")}
    cache.save_failures()
    assert set(ThumbnailCache(tmp_path / "cards").failures()) == {
        ("A", "land"), ("B", "land"), ("C", "land"), ("D", "land")}
