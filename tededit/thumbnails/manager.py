"""Asynchronous fingerprinting, one-job-at-a-time workers and safe publication."""
from functools import partial
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import threading
import time
from uuid import uuid4

from PySide6.QtCore import QCoreApplication, QGenericArgument, QObject, QProcess, QProcessEnvironment, QThreadPool, QTimer, Signal

from ..ui.background import Task
from ..ui.timers import call_later
from .identity import FingerprintBatches, ThumbnailKey, policy
from .worker import renderer_version


def _terminate_native_process(pid):
    """Best-effort termination without QProcess destruction or another wait."""
    if not pid:
        return
    if sys.platform == 'win32':
        import ctypes
        from ctypes import wintypes
        api = ctypes.WinDLL('kernel32', use_last_error=True)
        api.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        api.OpenProcess.restype = wintypes.HANDLE
        api.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)
        api.TerminateProcess.restype = wintypes.BOOL
        api.CloseHandle.argtypes = (wintypes.HANDLE,)
        api.CloseHandle.restype = wintypes.BOOL
        handle = api.OpenProcess(0x0001, False, pid)  # PROCESS_TERMINATE
        if handle:
            try:
                api.TerminateProcess(handle, 1)
            finally:
                api.CloseHandle(handle)
    else:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def fingerprint_batch(batches, choices, budget_s):
    """One pool-thread batch. The result carries the shared resolvers and the
    parsed XML catalogue on to the request's next batch."""
    return batches, batches.run(choices, budget_s)


class ThumbnailManager(QObject):
    # Types are fingerprinted in batches so cards render while indexing
    # continues: at most BATCH_LIMIT types, ending once a batch has spent its
    # time budget. Budgets grow, so the first cards come quickly and later
    # batches pay less per-task overhead.
    BATCH_LIMIT = 256
    BATCH_BUDGETS_S = (.25, .5, 1., 2., 4.)

    card_ready = Signal(str, str, str)
    card_failed = Signal(str, str, str)
    progress = Signal(int, int)
    status = Signal(str, str)

    def __init__(self, cache, backend: str, timeout_s: float = 20.):
        super().__init__()
        self.cache, self.backend, self.timeout_s = cache, backend, timeout_s
        self.process = None
        self.run_id = uuid4().hex
        self._retiring = set()
        self._reported_survivors = False
        self.generation = 0
        self.asset_policy = self.xml_policy = None
        self.task_starter = None
        self._tasks = {}
        # In-flight fingerprint batches by batch id; ids never repeat. A
        # request is one start, retry or rebuild: its choices not yet sent in
        # a batch wait in _unfingerprinted, in priority order.
        self._fingerprint_requests = {}
        self._fingerprint_cancels = []
        self._batch_ids = 0
        # set_paused: while set, running batches return early, no batch starts
        # and no render job is sent. It outlives requests (start, stop, retry).
        self._paused = threading.Event()
        # The request's shared resolvers, kept while a pause holds its next batch.
        self._held_batches: FingerprintBatches | None = None
        self._request = 0
        self._batch_count = 0
        self._unfingerprinted = []
        self._known_failures = None
        self._accept_scheduled = False
        # The asset browser's display order (prioritize); unranked choices
        # keep their offered order after the ranked ones.
        self._rank = {}
        self._queue_ranked = True
        self._choices, self._queue = [], []
        self._keys = {}
        # Published card paths by choice, with the key they were published
        # for: path() answers the browser without touching the disk.
        self._ready = {}
        self._failures_dirty = False
        self._pending_fingerprints = []
        self._current = None
        self._buffer = b''
        self.diagnostics = ''
        self._file_transport = False
        self._output_offset = self._error_offset = 0
        self._poll = QTimer(self)
        self._poll.setInterval(10)
        self._poll.timeout.connect(self._poll_output)
        self._done = self._total = 0
        self._stopped = True
        self._hash_root = cache.root / 'hashes'
        self._timeout = QTimer(self)
        self._timeout.setSingleShot(True)
        self._timeout.timeout.connect(self._timed_out)
        app = QCoreApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.shutdown)

    def start(self, gamedata, xml_gamedata, choices: list[tuple[str, str]]):
        self.stop()
        self._remove_old_staging()
        self._stopped = False
        self.asset_policy, self.xml_policy = policy(gamedata), policy(xml_gamedata)
        self._hash_root = gamedata.cache_root
        self._choices = list(dict.fromkeys(choices))
        self._keys = {}
        self._fingerprint(self._choices)

    def prioritize(self, choices):
        """Fingerprint and render these choices first, in this order."""
        self._rank = {choice: i for i, choice in enumerate(dict.fromkeys(choices))}
        self._unfingerprinted.sort(key=self._rank_of)
        self._queue_ranked = not self._rank

    def _rank_of(self, choice):
        return self._rank.get(choice, len(self._rank))

    def _key_rank(self, key):
        return self._rank_of((key.type_name, key.kind))

    def _fingerprint(self, choices, first=()):
        """Start a request: ``first`` (a retry's own choices) ahead of the browser's order."""
        self._request += 1
        first = set(first)
        request, choices = self._request, sorted(
            choices, key=lambda choice: (choice not in first, self._rank_of(choice)))
        cancel = threading.Event()
        self._fingerprint_cancels.append(cancel)
        batches = FingerprintBatches(self.asset_policy, self.xml_policy, renderer_version(self.backend),
                                     self._hash_root, cancel.is_set, self._paused.is_set)
        self._unfingerprinted, self._batch_count = choices, 0
        self._known_failures = None
        self._done, self._total = 0, len(choices)
        self.progress.emit(0, self._total)
        if self._stopped or request != self._request:
            return
        self._next_batch(batches)

    def set_paused(self, paused: bool) -> None:
        """Hold fingerprinting and render jobs while the user works in a view
        (MainWindow, around a stroke): both hold the GIL or the GUI thread.
        The job already in the worker finishes."""
        if paused:
            self._paused.set()
            return
        self._paused.clear()
        held, self._held_batches = self._held_batches, None
        if held is not None:
            self._next_batch(held)
        self._next()

    def _next_batch(self, batches):
        if self._paused.is_set():
            self._held_batches = batches
            return
        batch = tuple(self._unfingerprinted[:self.BATCH_LIMIT])
        if not batch:
            return
        del self._unfingerprinted[:len(batch)]
        budget = self.BATCH_BUDGETS_S[min(self._batch_count, len(self.BATCH_BUDGETS_S) - 1)]
        self._batch_count += 1
        self._batch_ids += 1
        batch_id = self._batch_ids
        self._fingerprint_requests[batch_id] = batch
        operation = partial(fingerprint_batch, batches, batch, budget)
        if self.task_starter is not None:
            # MainWindow routes this through its existing _start_task lifecycle.
            self.task_starter(batch_id, operation)
        else:
            task = Task(batch_id, operation)
            self._tasks[batch_id] = task
            task.signals.finished.connect(self._fingerprints_finished)
            QThreadPool.globalInstance().start(task)

    def _fingerprints_finished(self, batch_id, result):
        self._tasks.pop(batch_id, None)
        self.accept_fingerprints(batch_id, result)

    def accept_fingerprints(self, batch_id, result):
        choices = self._fingerprint_requests.pop(batch_id, None)
        if self._stopped or choices is None:
            return
        if isinstance(result, Exception):
            # The resolvers failed: nothing left in this request can be fingerprinted.
            rows = [(name, kind, None, str(result)) for name, kind in choices + tuple(self._unfingerprinted)]
            self._unfingerprinted = []
        else:
            batches, rows = result
            requested = set(choices)
            rows = [row for row in rows if row[:2] in requested]
            # Choices past the batch's time budget go back, ahead of unranked work.
            finished = {row[:2] for row in rows}
            self._unfingerprinted[:0] = [choice for choice in choices if choice not in finished]
            if self._rank:
                self._unfingerprinted.sort(key=self._rank_of)
            # The pool fingerprints the next batch while this one is accepted.
            self._next_batch(batches)
        if self._known_failures is None:
            self._known_failures = self.cache._failure_records()
        # Popped from the end: earlier batches' rows are accepted first.
        self._pending_fingerprints[:0] = reversed(rows)
        if not self._accept_scheduled:
            self._accept_scheduled = True
            call_later(0, self, self._accept_next)

    def _accept_next(self):
        self._accept_scheduled = False
        if self._stopped:
            return
        # A slot that stops or restarts the manager starts a new request. A
        # replaced render worker only bumps the generation; acceptance goes on.
        request = self._request
        # Short slices: each runs on the GUI thread, often contending for the
        # GIL with background indexing.
        deadline = time.perf_counter() + .004
        while self._pending_fingerprints and time.perf_counter() < deadline:
            name, kind, key, reason = self._pending_fingerprints.pop()
            if key is None:
                self._failure(ThumbnailKey(name, kind, ''), reason)
                if request != self._request or self._stopped:
                    return
                continue
            self._keys[(name, kind)] = key
            cached = self.cache.get(key)
            if cached is not None:
                self._ready[(name, kind)] = (key, cached)
                self.card_ready.emit(name, kind, str(cached))
                if request != self._request or self._stopped:
                    return
                self._advance()
            elif self._known_failures.get((name, kind), (None,))[0] == key.digest:
                self.card_failed.emit(name, kind, self._known_failures[(name, kind)][1])
                if request != self._request or self._stopped:
                    return
                self._advance()
            else:
                self._queue.append(key)
                self._queue_ranked = not self._rank
        call_later(0, self, self._next)
        if self._pending_fingerprints and not self._accept_scheduled:
            self._accept_scheduled = True
            call_later(0, self, self._accept_next)

    def retry(self, choices):
        choices = list(dict.fromkeys(choices))
        pending = [(k.type_name, k.kind) for k in self._queue]
        pending += [(n, k) for n, k, _, _ in reversed(self._pending_fingerprints)]
        for batch in self._fingerprint_requests.values():
            pending += batch
        pending += self._unfingerprinted
        if self._current is not None:
            pending.append((self._current.type_name, self._current.kind))
        self._cancel()
        self._stopped = False
        for name, kind in choices:
            self.cache.forget_failure(name, kind, defer=True)
            if (name, kind) not in self._choices:
                self._choices.append((name, kind))
        self.cache.save_failures()
        self._fingerprint(list(dict.fromkeys(choices + pending)), first=choices)

    def rebuild(self):
        self._cancel()
        self.cache.clear()
        self._keys, self._ready = {}, {}
        if self.asset_policy is not None:
            self._stopped = False
            self._fingerprint(self._choices)

    def reindex(self, gamedata, xml_gamedata):
        self.start(gamedata, xml_gamedata, self._choices)

    def stop(self):
        self._stopped = True
        self._cancel()

    def _cancel(self):
        self.save_failures()
        for cancel in self._fingerprint_cancels:
            cancel.set()
        self._fingerprint_cancels.clear()
        self.generation += 1
        self._request += 1
        self._fingerprint_requests.clear()
        self._held_batches = None
        self._unfingerprinted = []
        self._queue.clear()
        self._pending_fingerprints.clear()
        self._current = None
        self._kill()
        self._discard_staging()

    def _staging_path(self):
        return self.cache.root / 'staging' / f'{self.run_id}-{self.generation}'

    def _remove_old_staging(self):
        cutoff = time.time() - 24 * 60 * 60
        for path in (self.cache.root / 'staging').glob('*'):
            if path.is_dir() and path.stat().st_mtime < cutoff:
                shutil.rmtree(path, ignore_errors=True)

    def _discard_staging(self):
        # Windows keeps redirected channels open until the process exits.
        retiring = {p.property('staging') for p in self._retiring}
        for path in (self.cache.root / 'staging').glob(f'{self.run_id}-*'):
            if str(path) not in retiring:
                shutil.rmtree(path, ignore_errors=True)

    def _kill(self):
        self._timeout.stop()
        self._poll.stop()
        process, self.process = self.process, None
        self._buffer = b''
        if process is None:
            return
        for signal, slot in (
                (process.readyReadStandardOutput, self._read_stdout),
                (process.readyReadStandardError, self._read_stderr),
                (process.finished, self._finished),
                (process.errorOccurred, self._process_error),
                (process.started, self._send_job)):
            signal.disconnect(slot)
        self._retiring.add(process)
        process.finished.connect(self._retired)
        process.stateChanged.connect(self._retiring_state_changed)
        process.started.connect(self._kill_retiring_started)
        if process.state() == QProcess.ProcessState.NotRunning:
            self._dispose_retired(process)
        else:
            process.kill()

    def _retired(self, *_):
        self._dispose_retired(self.sender())

    def _retiring_state_changed(self, state):
        # FailedToStart can transition to NotRunning without emitting finished.
        if state == QProcess.ProcessState.NotRunning:
            self._dispose_retired(self.sender())

    def _kill_retiring_started(self):
        # A kill while Starting may precede creation of the native process.
        self.sender().kill()

    def _dispose_retired(self, process):
        if process not in self._retiring:
            return
        self._retiring.remove(process)
        shutil.rmtree(process.property('staging'), ignore_errors=True)
        process.deleteLater()

    def shutdown(self):
        """Only application shutdown may wait, with one shared two-second budget."""
        self.stop()
        deadline = time.monotonic() + 2.
        for process in tuple(self._retiring):
            remaining = max(0, int((deadline - time.monotonic()) * 1000))
            if process.state() != QProcess.ProcessState.NotRunning and remaining:
                process.waitForFinished(remaining)
            if process in self._retiring and process.state() == QProcess.ProcessState.NotRunning:
                self._dispose_retired(process)
        if self._retiring:
            if not self._reported_survivors:
                self._reported_survivors = True
                self.status.emit('warning', 'Thumbnail worker still running at application shutdown')
            for process in tuple(self._retiring):
                process.finished.disconnect(self._retired)
                process.stateChanged.disconnect(self._retiring_state_changed)
                process.started.disconnect(self._kill_retiring_started)
                _terminate_native_process(process.processId())
                # newInstance constructs a C++-owned, parentless QObject. Leak
                # it intentionally: neither it nor its QProcess child is owned
                # by Python, so interpreter teardown cannot call the blocking
                # QProcess destructor even if native termination failed.
                owner = QObject.staticMetaObject.newInstance(QGenericArgument())
                process.setParent(owner)
            self._retiring.clear()

    def _spawn(self):
        process = self.process = QProcess(self)
        process.setProperty('staging', str(self._staging_path()))
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert('TEDEDIT_THUMBNAIL_BACKEND', self.backend)
        if self._file_transport:
            # QProcess remains responsible for process lifetime. Redirected Qt
            # file channels avoid named pipes on restricted Windows hosts.
            environment.insert('TEDEDIT_THUMBNAIL_TAIL_INPUT', '1')
            staging = self._staging_path()
            staging.mkdir(parents=True, exist_ok=True)
            self._input_file, self._output_file, self._error_file = (
                staging / name for name in ('.stdin', '.stdout', '.stderr'))
            self._input_file.write_text('', encoding='utf-8')
            self._output_offset = self._error_offset = 0
            process.setStandardInputFile(str(self._input_file))
            process.setStandardOutputFile(str(self._output_file))
            process.setStandardErrorFile(str(self._error_file))
            self._poll.start()
        process.setProcessEnvironment(environment)
        process.readyReadStandardOutput.connect(self._read_stdout)
        process.readyReadStandardError.connect(self._read_stderr)
        process.finished.connect(self._finished)
        process.errorOccurred.connect(self._process_error)
        process.started.connect(self._send_job)
        arguments = ['--thumbnail-worker'] if getattr(sys, 'frozen', False) else [
            '-m', 'tededit.thumbnails.worker']
        process.start(sys.executable, arguments)

    def _next(self):
        if self._paused.is_set() or self._stopped or self._current is not None or not self._queue:
            return
        if not self._queue_ranked:
            self._queue.sort(key=self._key_rank)
            self._queue_ranked = True
        self._current = self._queue.pop(0)
        self._timeout.start(max(1, int(self.timeout_s * 1000)))
        if self.process is None:
            self._spawn()
        elif self.process.state() == QProcess.ProcessState.Running:
            self._send_job()

    def _send_job(self):
        if self._current is None or self.process is None:
            return
        key = self._current
        job = dict(type=key.type_name, kind=key.kind, digest=key.digest, generation=self.generation,
                   out=str(self._staging_path()),
                   asset_policy=self.asset_policy, xml_policy=self.xml_policy,
                   cache_root=str(self._hash_root), size=192, stills=256)
        line = (json.dumps(job, ensure_ascii=True) + '\n').encode('utf-8')
        if self._file_transport:
            with self._input_file.open('ab') as stream:
                stream.write(line)
        else:
            self.process.write(line)

    def _read_stdout(self):
        if self.process is None:
            return
        self._consume(bytes(self.process.readAllStandardOutput()))

    def _poll_output(self):
        if self.process is None:
            return
        try:
            with self._output_file.open('rb') as stream:
                stream.seek(self._output_offset)
                output = stream.read(65536)
                self._output_offset = stream.tell()
            with self._error_file.open('rb') as stream:
                size = stream.seek(0, 2)
                if size > 1024 * 1024:
                    stream.seek(max(self._error_offset, size - 4096))
                else:
                    stream.seek(self._error_offset)
                self._diagnose(stream.read(65536))
                self._error_offset = stream.tell()
        except FileNotFoundError:
            return
        self._consume(output)

    def _consume(self, output):
        self._buffer += output
        if len(self._buffer) > 65536:
            self._worker_failed('bad output')
            return
        while b'\n' in self._buffer:
            line, self._buffer = self._buffer.split(b'\n', 1)
            try:
                result = json.loads(line)
                if not isinstance(result, dict) or not isinstance(result.get('ok'), bool):
                    raise ValueError('Bad result')
            except (ValueError, UnicodeError):
                self._worker_failed('bad output')
                return
            self._publish(result)

    def _publish(self, result):
        key = self._current
        generation = self.generation
        if self._stopped or result.get('generation') != self.generation:
            return
        if key is None or any(result.get(field) != value for field, value in (
                ('type', key.type_name), ('kind', key.kind), ('digest', key.digest))):
            self._worker_failed('bad output')
            return
        if self._keys.get((key.type_name, key.kind)) != key:
            return
        self._timeout.stop()
        staging = self._staging_path()
        if result['ok']:
            try:
                path = self.cache.promote(key, staging)
            except (OSError, ValueError) as exc:
                self._failure(key, str(exc))
            else:
                self._ready[(key.type_name, key.kind)] = (key, path)
                self.card_ready.emit(key.type_name, key.kind, str(path))
                if generation != self.generation or self._stopped:
                    return
                self._advance()
        else:
            self._failure(key, str(result.get('reason', 'Thumbnail failed')))
        if generation != self.generation or self._stopped:
            return
        self._current = None
        call_later(0, self, self._next)

    def _read_stderr(self):
        if self.process is not None:
            self._diagnose(bytes(self.process.readAllStandardError()))

    def _diagnose(self, raw):
        self.diagnostics = (self.diagnostics.encode('utf-8') + raw)[-4096:].decode('utf-8', errors='ignore')

    def _finished(self, *_):
        if self._current is not None:
            self._worker_failed('crashed')
        else:
            self._kill()

    def _process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            if not self._file_transport and self.process is not None and 'pipe:' in self.process.errorString():
                self._kill()
                self._file_transport = True
                self.generation += 1
                self._timeout.start(max(1, int(self.timeout_s * 1000)))
                self._spawn()
                return
            self._worker_failed('crashed')

    def _timed_out(self):
        self._worker_failed(f'timed out after {self.timeout_s:g} s')

    def _worker_failed(self, reason):
        generation = self.generation
        key, self._current = self._current, None
        self._kill()
        self._discard_staging()
        if key is not None and not self._stopped:
            self._failure(key, reason)
            if generation != self.generation or self._stopped:
                return
            self.generation += 1  # Every replacement worker has a fresh run identity.
            call_later(0, self, self._next)

    def _failure(self, key, reason):
        request = self._request
        self._ready.pop((key.type_name, key.kind), None)
        # Hundreds of types fail on a real game: save the record once per burst.
        self.cache.fail(key, reason, defer=True)
        if not self._failures_dirty:
            self._failures_dirty = True
            call_later(250, self, self._save_failures_later)
        self.card_failed.emit(key.type_name, key.kind, reason)
        if request == self._request and not self._stopped:
            self._advance()

    def _advance(self):
        self._done += 1
        self.progress.emit(self._done, self._total)

    def save_failures(self):
        self._failures_dirty = False
        self.cache.save_failures()

    def _save_failures_later(self):
        self._failures_dirty = False
        self.cache.save_failures(background=True)

    def path(self, type_name, kind) -> Path | None:
        key = self._keys.get((type_name, kind))
        ready = self._ready.get((type_name, kind))
        return ready[1] if key is not None and ready is not None and ready[0] == key else None
