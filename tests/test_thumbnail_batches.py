"""Fingerprints arrive in batches: cards render while the rest still index."""
from typing import Any, Callable

import pytest
from PySide6.QtCore import QObject

from tededit.thumbnails import identity
from tededit.thumbnails.manager import ThumbnailManager
from test_thumbnail_worker import setup, wait_until  # noqa: F401  (fixture)

THREE = [('A', 'land'), ('B', 'land'), ('C', 'land')]


@pytest.fixture
def batches(setup, monkeypatch):
    """One type per batch; the test runs each captured batch by hand."""
    install, manager, record = setup
    install.set_xml(b'<Root>' + b''.join(
        b'<Prop Name="%s"><Land_Model_Name>%s.alo</Land_Model_Name></Prop>' % (name, name.lower())
        for name in (b'A', b'B', b'C')) + b'</Root>')
    monkeypatch.setattr(manager, 'BATCH_LIMIT', 1)
    requests = []
    manager.task_starter = lambda batch_id, operation: requests.append((batch_id, operation))
    return install, manager, record, requests


class _WorkerReplacedOnce(QObject):
    """Bumps the worker generation from inside the first card_ready, as a
    render worker replaced synchronously would."""
    def __init__(self, manager):
        super().__init__()
        self.manager, self.bumped = manager, False

    def card_ready(self, *_):
        if not self.bumped:
            self.bumped = True
            self.manager.generation += 1


def deliver(manager, requests):
    batch_id, operation = requests.pop(0)
    manager.accept_fingerprints(batch_id, operation())


def batch_choices(operation):
    return operation.args[1]


def test_first_card_renders_before_later_batches_run(batches):
    install, manager, record, requests = batches
    manager.start(*install.sources(), THREE)
    assert [batch_choices(op) for _, op in requests] == [(('A', 'land'),)]
    deliver(manager, requests)
    # The next batch is queued before the delivered one is even accepted.
    assert [batch_choices(op) for _, op in requests] == [(('B', 'land'),)]
    wait_until(lambda: manager.path('A', 'land') is not None)
    assert [name for name, _, _ in record.ready] == ['A']
    assert record.progresses[-1] == (1, 3)
    while requests:
        deliver(manager, requests)
    wait_until(lambda: manager._done == manager._total == 3)
    assert sorted(name for name, _, _ in record.ready) == ['A', 'B', 'C']
    assert not record.failed


def test_catalogue_is_parsed_once_per_request(batches, monkeypatch):
    install, manager, record, requests = batches
    built = []
    original = identity.from_policy
    monkeypatch.setattr(identity, 'from_policy', lambda *a, **k: built.append(a) or original(*a, **k))
    manager.start(*install.sources(), THREE)
    while requests:
        deliver(manager, requests)
    wait_until(lambda: manager._done == manager._total == 3)
    assert len(built) == 2  # the asset and XML resolvers, shared by all three batches


def test_time_budget_returns_unfinished_choices(batches, monkeypatch):
    install, manager, record, requests = batches
    monkeypatch.setattr(manager, 'BATCH_LIMIT', 256)
    monkeypatch.setattr(manager, 'BATCH_BUDGETS_S', (0.,))
    manager.start(*install.sources(), THREE)
    sent = []
    while requests:
        sent.append(batch_choices(requests[0][1]))
        deliver(manager, requests)
    # A spent budget still fingerprints one type; the rest go back in order.
    assert sent == [tuple(THREE), tuple(THREE[1:]), tuple(THREE[2:])]
    wait_until(lambda: manager._done == manager._total == 3)
    assert sorted(name for name, _, _ in record.ready) == ['A', 'B', 'C']


def test_stop_mid_stream_cancels_the_running_batch_and_drops_late_ones(batches, monkeypatch):
    install, manager, record, requests = batches
    monkeypatch.setattr(manager, 'BATCH_LIMIT', 2)
    manager.start(*install.sources(), THREE)
    deliver(manager, requests)
    wait_until(lambda: len(record.ready) == 2)
    batch_id, operation = requests.pop()
    seen = []
    original = identity._fingerprint
    monkeypatch.setattr(identity, '_fingerprint', lambda *a, **k: seen.append(a[2]) or original(*a, **k))
    manager.stop()
    _, rows = operation()
    assert seen == [] and rows == []
    manager.accept_fingerprints(batch_id, (operation.args[0], [('C', 'land', install.key('C'), '')]))
    wait_until(lambda: manager._done == 2)
    assert [name for name, _, _ in record.ready] == ['A', 'B'] and not requests
    assert manager.path('C', 'land') is None


@pytest.mark.parametrize('change', ['retry', 'rebuild', 'reindex', 'start'])
def test_new_generation_mid_stream_drops_the_old_stream(batches, change):
    install, manager, record, requests = batches
    manager.start(*install.sources(), THREE)
    deliver(manager, requests)
    wait_until(lambda: manager.path('A', 'land') is not None)
    stale_id, stale = requests.pop()
    if change == 'retry':
        manager.retry([('A', 'land')])
        # The retried card first, then everything the old stream had not finished.
        expected = THREE
    elif change == 'rebuild':
        manager.rebuild()
        expected = THREE
    elif change == 'reindex':
        manager.reindex(*install.sources())
        expected = THREE
    else:
        manager.start(*install.sources(), [('C', 'land')])
        expected = [('C', 'land')]
    manager.accept_fingerprints(stale_id, stale())
    assert manager._total == len(expected)
    sent = []
    while requests:
        sent.append(batch_choices(requests[0][1])[0])
        deliver(manager, requests)
    assert sent == expected
    wait_until(lambda: manager._done == manager._total)
    assert all(manager.path(name, 'land') is not None for name, _ in expected)
    assert not record.failed


def test_retry_keeps_unsent_choices_of_the_stream(batches):
    install, manager, record, requests = batches
    manager.start(*install.sources(), THREE)
    deliver(manager, requests)
    manager.retry([('C', 'land')])
    assert manager._total == 3
    assert [batch_choices(op) for _, op in requests[-1:]] == [(('C', 'land'),)]


def test_worker_failure_mid_stream_keeps_the_stream(batches, monkeypatch):
    """A crashed render worker restarts under a new generation; fingerprint
    batches still in flight must not be mistaken for a cancelled request."""
    install, manager, record, requests = batches
    monkeypatch.setenv('TEDEDIT_THUMBNAIL_FAULT', 'crash:A')
    manager.start(*install.sources(), THREE)
    deliver(manager, requests)
    generation = manager.generation
    wait_until(lambda: record.failed)
    assert manager.generation != generation
    while requests:
        deliver(manager, requests)
    wait_until(lambda: manager._done == manager._total == 3)
    assert [name for name, _, _ in record.failed] == ['A']
    assert sorted(name for name, _, _ in record.ready) == ['B', 'C']


def test_resolver_failure_fails_the_rest_of_the_request(batches):
    install, manager, record, requests = batches
    manager.start(*install.sources(), THREE)
    deliver(manager, requests)
    batch_id, _ = requests.pop()
    manager.accept_fingerprints(batch_id, RuntimeError('kernel missing'))
    wait_until(lambda: manager._done == manager._total == 3)
    assert not requests
    assert sorted((name, reason) for name, _, reason in record.failed) == [
        ('B', 'kernel missing'), ('C', 'kernel missing')]


def test_prioritized_choices_index_and_render_first(batches):
    install, manager, record, requests = batches
    manager.prioritize([('C', 'land'), ('B', 'land')])
    manager.start(*install.sources(), THREE)
    assert [batch_choices(op) for _, op in requests] == [(('C', 'land'),)]
    # The browser scrolls while the first batch runs: A comes into view.
    manager.prioritize([('A', 'land')])
    sent = []
    while requests:
        sent.append(batch_choices(requests[0][1])[0])
        deliver(manager, requests)
    assert sent == [('C', 'land'), ('A', 'land'), ('B', 'land')]
    wait_until(lambda: manager._done == manager._total == 3)
    assert sorted(name for name, _, _ in record.ready) == ['A', 'B', 'C']


def test_prioritize_reorders_the_render_queue(batches, monkeypatch):
    install, manager, record, requests = batches
    monkeypatch.setattr(manager, 'BATCH_LIMIT', 3)
    original = ThumbnailManager._next
    monkeypatch.setattr(ThumbnailManager, '_next', lambda self: None)  # hold the queue while it fills
    manager.start(*install.sources(), THREE)
    deliver(manager, requests)
    wait_until(lambda: len(manager._queue) == 3)
    manager.prioritize([('B', 'land'), ('C', 'land')])
    monkeypatch.setattr(ThumbnailManager, '_next', original)
    manager._next()
    assert manager._current.type_name == 'B'
    wait_until(lambda: manager._done == manager._total == 3)
    assert [name for name, _, _ in record.ready] == ['B', 'C', 'A']


def test_worker_generation_bump_during_acceptance_keeps_accepting(batches, monkeypatch):
    """Only a new request stops acceptance: a replaced render worker must not
    strand the rest of the last batch's rows."""
    install, manager, record, requests = batches
    monkeypatch.setattr(manager, 'BATCH_LIMIT', 3)
    manager.start(*install.sources(), THREE)
    deliver(manager, requests)
    wait_until(lambda: manager._done == manager._total == 3)
    bump = _WorkerReplacedOnce(manager)
    manager.card_ready.connect(bump.card_ready)
    manager.start(*install.sources(), THREE)  # every card is now cached
    deliver(manager, requests)
    assert not requests
    wait_until(lambda: manager._done == manager._total == 3)
    assert bump.bumped and not manager._pending_fingerprints


def test_retry_puts_retried_choices_ahead_of_the_browser_order(batches):
    install, manager, record, requests = batches
    manager.prioritize([('B', 'land'), ('C', 'land'), ('A', 'land')])
    manager.start(*install.sources(), THREE)
    deliver(manager, requests)  # B; C is now in flight and A unsent
    manager.retry([('A', 'land')])
    sent = []
    while requests:
        batch_id, operation = requests[-1]
        sent.append(batch_choices(operation)[0])
        requests.clear()
        manager.accept_fingerprints(batch_id, operation())
    assert sent == [('A', 'land'), ('B', 'land'), ('C', 'land')]
    wait_until(lambda: manager._done == manager._total == 3)


def count_fingerprints(monkeypatch: pytest.MonkeyPatch,
                       after_each: Callable[[int], object] = lambda count: None) -> list[str]:
    """The fingerprinted type names, in order; ``after_each`` sees the running count."""
    seen: list[str] = []
    original = identity._fingerprint

    def counted(*args: Any, **kwargs: Any) -> identity.ThumbnailKey | None:
        key = original(*args, **kwargs)
        seen.append(args[2])
        after_each(len(seen))
        return key
    monkeypatch.setattr(identity, '_fingerprint', counted)
    return seen


def test_a_pause_mid_batch_returns_the_batch_prefix(batches: tuple[Any, ...], monkeypatch: pytest.MonkeyPatch) -> None:
    install, manager, record, requests = batches
    monkeypatch.setattr(manager, 'BATCH_LIMIT', 3)
    seen = count_fingerprints(monkeypatch, lambda count: count == 2 and manager.set_paused(True))
    manager.start(*install.sources(), THREE)
    batch_id, operation = requests.pop()
    _, rows = operation()
    assert [row[:2] for row in rows] == THREE[:2] and seen == ['A', 'B']
    # The unfinished choice goes back; no batch starts while the pause holds.
    manager.accept_fingerprints(batch_id, (operation.args[0], rows))
    assert not requests and manager._unfingerprinted == THREE[2:]
    manager.set_paused(False)
    assert [batch_choices(op) for _, op in requests] == [tuple(THREE[2:])]


def test_a_paused_manager_starts_no_batch_and_sends_no_job(batches: tuple[Any, ...],
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    install, manager, record, requests = batches
    seen = count_fingerprints(monkeypatch)
    manager.start(*install.sources(), THREE)
    batch_id, operation = requests.pop()
    finished_before_the_pause = operation()
    manager.set_paused(True)
    manager.accept_fingerprints(batch_id, finished_before_the_pause)
    wait_until(lambda: len(manager._queue) == 1)
    assert not requests and manager._current is None and manager.process is None
    manager.set_paused(False)
    assert manager._current.type_name == 'A'
    sent = []
    while requests:
        sent.append(batch_choices(requests[0][1]))
        deliver(manager, requests)
    # Resumed in rank order, and nothing fingerprinted twice.
    assert sent == [(('B', 'land'),), (('C', 'land'),)]
    assert seen == ['A', 'B', 'C']
    wait_until(lambda: manager._done == manager._total == 3)


def test_a_batch_queued_before_a_pause_does_no_work_during_it(batches: tuple[Any, ...],
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    install, manager, record, requests = batches
    built: list[object] = []
    original = identity.from_policy
    monkeypatch.setattr(identity, 'from_policy', lambda *a, **k: built.append(a) or original(*a, **k))
    manager.start(*install.sources(), THREE)
    manager.set_paused(True)
    batch_id, operation = requests.pop()
    _, rows = operation()
    assert rows == [] and built == []
    manager.accept_fingerprints(batch_id, (operation.args[0], rows))
    assert not requests and manager._unfingerprinted == THREE
    manager.set_paused(False)
    assert [batch_choices(op) for _, op in requests] == [(('A', 'land'),)]


def test_a_pause_holds_a_new_request_until_resumed(batches: tuple[Any, ...]) -> None:
    install, manager, record, requests = batches
    manager.set_paused(True)
    manager.start(*install.sources(), THREE)
    assert not requests
    manager.set_paused(False)
    assert [batch_choices(op) for _, op in requests] == [(('A', 'land'),)]
