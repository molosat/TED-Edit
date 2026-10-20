"""GUI-thread cost of thumbnail bookkeeping (Phase 3 M5, verification criteria heartbeat).

On the real game the failure record holds hundreds of entries and the
browser asks for thousands of card paths. Neither may touch the disk per card.
"""
from pathlib import Path

import pytest
from PySide6.QtCore import QProcess

from tededit.thumbnails.cache import ThumbnailCache, YAWS
from tededit.thumbnails.identity import ThumbnailKey
from test_thumbnail_worker import setup, run, wait_until  # noqa: F401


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


def test_manager_batches_failure_saves_and_flushes_on_stop(setup, monkeypatch):
    install, manager, record = setup
    saves = []
    original = manager.cache._save_failures
    monkeypatch.setattr(manager.cache, "_save_failures", lambda failures: (saves.append(len(failures)),
                                                                            original(failures)))
    monkeypatch.setenv("TEDEDIT_THUMBNAIL_FAULT", "crash:A")
    run(install, manager, record, [("A", "land"), ("Missing1", "land"), ("Missing2", "land")])
    assert len(record.failed) == 3
    manager.stop()
    assert len(saves) <= 2, saves
    assert set(ThumbnailCache(manager.cache.root).failures()) == {
        ("A", "land"), ("Missing1", "land"), ("Missing2", "land")}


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


def test_background_failure_saves_keep_order_and_flush(tmp_path, monkeypatch):
    """Deferred saves leave the GUI thread but land in submission order, and
    any read or foreground save sees them first."""
    import threading
    cache = ThumbnailCache(tmp_path / "cards")
    threads = []
    original = cache._save_failures
    monkeypatch.setattr(cache, "_save_failures", lambda failures: (
        threads.append(threading.current_thread() is threading.main_thread()), original(failures)))
    cache.fail(key("A"), "No model", defer=True)
    cache.save_failures(background=True)
    cache.forget_failure("A", "land", defer=True)
    cache.fail(key("B"), "No model", defer=True)
    cache.save_failures(background=True)
    assert cache.failures() == {("B", "land"): "No model"}
    assert threads == [False, False] and cache._writer is None
    assert ThumbnailCache(tmp_path / "cards").failures() == {("B", "land"): "No model"}
    cache.fail(key("C"), "No model", defer=True)
    cache.save_failures(background=True)
    cache.save_failures()
    assert cache._writer is None and threads[-1] is False
    cache.forget_failure("C", "land")
    assert threads[-1] is True
    assert ThumbnailCache(tmp_path / "cards").failures() == {("B", "land"): "No model"}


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
    cache.flush()
    cache.fail(key("B"), "Crashed", defer=True)
    assert set(cache._unsaved) == {("A", "land"), ("B", "land")}
    assert cache._unsaved[("B", "land")][1] == "Crashed"
    cache.save_failures()
    assert ThumbnailCache(tmp_path / "cards").failures() == {("A", "land"): "No model", ("B", "land"): "Crashed"}
    cache.clear()


def test_failed_write_never_resurrects_a_record_a_later_write_replaced(tmp_path, monkeypatch):
    cache = ThumbnailCache(tmp_path / "cards")
    original, attempts = cache._save_failures, []
    def flaky(failures):
        attempts.append(dict(failures))
        if len(attempts) == 1:
            raise PermissionError("failures.json is in use")
        original(failures)
    monkeypatch.setattr(cache, "_save_failures", flaky)
    cache.fail(key("A", "1"*64), "first", defer=True)
    cache.save_failures(background=True)
    cache.fail(key("A", "2"*64), "second", defer=True)
    cache.save_failures(background=True)
    cache.flush()
    assert cache._unsaved == {}
    assert ThumbnailCache(tmp_path / "cards").failures() == {("A", "land"): "second"}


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
    cache.flush()
    held[0] = False
    assert set(ThumbnailCache(tmp_path / "cards").failures()) == {("A", "land"), ("B", "land"), ("C", "land")}
    cache.save_failures()
    assert set(ThumbnailCache(tmp_path / "cards").failures()) == {
        ("A", "land"), ("B", "land"), ("C", "land"), ("D", "land")}
