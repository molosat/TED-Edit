"""Real child-process isolation, policy, publication and Qt lifetime checks."""
import hashlib
import os
import runpy
import subprocess
import sys
from pathlib import Path
import time
from threading import Event, Thread
from types import SimpleNamespace

import pytest
import shiboken6
from PySide6.QtCore import QEventLoop, QObject, QProcess, QTimer
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from tededit.thumbnails.cache import ThumbnailCache
from tededit.thumbnails.identity import policy
from tededit.thumbnails.manager import ThumbnailManager
from tededit.thumbnails.worker import fake_png, load_job_assets
from test_thumbnail_identity import Install, write
from test_alo import sky_alo


class Recorder(QObject):
    def __init__(self):
        super().__init__()
        self.ready, self.failed, self.progresses, self.gaps = [], [], [], []
        self.last = time.perf_counter()
        self.rebuild_manager = None
        self.timer = QTimer(self)
        self.timer.setInterval(5)
        self.timer.timeout.connect(self.beat)

    def beat(self):
        now = time.perf_counter()
        self.gaps.append(now - self.last)
        self.last = now

    def card_ready(self, name, kind, path):
        self.ready.append((name, kind, Path(path)))
        if self.rebuild_manager is not None:
            manager, self.rebuild_manager = self.rebuild_manager, None
            manager.rebuild()

    def card_failed(self, name, kind, reason):
        self.failed.append((name, kind, reason))

    def progress(self, done, total):
        self.progresses.append((done, total))


class StatusRecorder(QObject):
    def __init__(self):
        super().__init__()
        self.messages = []

    def status(self, level, text):
        self.messages.append((level, text))


class _StartFromProgress(QObject):
    def __init__(self, manager, sources, choices):
        super().__init__()
        self.manager, self.sources, self.choices = manager, sources, choices
        self.started = False

    def progress(self, done, total):
        if not self.started:
            self.started = True
            self.manager.start(*self.sources, self.choices)


class _ShutdownSurvivor(QProcess):
    def __init__(self, parent, clock, waits):
        super().__init__(parent)
        self.clock, self.waits = clock, waits

    def state(self):
        return QProcess.ProcessState.Running

    def waitForFinished(self, milliseconds):
        self.waits.append(milliseconds)
        self.clock[0] += milliseconds / 1000
        return False


class _PredicateWaiter(QObject):
    """Let Qt sleep between bound Python callbacks, releasing the GIL."""
    def __init__(self, predicate, timeout):
        super().__init__()
        self.predicate = predicate
        self.deadline = time.monotonic() + timeout / 1000
        self.loop = QEventLoop(self)
        self.timer = QTimer(self)
        self.timer.setInterval(20)
        self.timer.timeout.connect(self.check)
        self.done = False
        self.error = None

    def check(self):
        try:
            self.done = bool(self.predicate())
        except BaseException as exc:
            self.error = exc
        if self.done or self.error is not None or time.monotonic() >= self.deadline:
            self.loop.quit()

    def wait(self):
        self.check()
        if not self.done and self.error is None and time.monotonic() < self.deadline:
            self.timer.start()
            self.loop.exec()
            self.timer.stop()
        if self.error is not None:
            raise self.error
        assert self.done, 'Timed out waiting for thumbnail result'


def wait_until(predicate, timeout=15000):
    _PredicateWaiter(predicate, timeout).wait()


def process_stopped(process):
    return not shiboken6.isValid(process) or process.state() == QProcess.ProcessState.NotRunning


@pytest.fixture
def setup(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'user'))
    install = Install(tmp_path / 'game')
    manager = ThumbnailManager(ThumbnailCache(tmp_path / 'cards'), 'fake', timeout_s=2)
    record = Recorder()
    manager.card_ready.connect(record.card_ready)
    manager.card_failed.connect(record.card_failed)
    manager.progress.connect(record.progress)
    yield install, manager, record
    record.timer.stop()
    manager.stop()
    wait_until(lambda: not manager._retiring)
    assert manager.process is None
    app.processEvents()


def run(install, manager, record, choices=None):
    count = len(record.progresses)
    choices = choices or [('A', 'land')]
    manager.start(*install.sources(), choices)
    wait_until(lambda: len(record.progresses) > count and record.progresses[-1] == (len(choices), len(choices)))


def expected(install, manager, name='A'):
    data, xml = install.sources()
    job = dict(type=name, kind='land', asset_policy=policy(data), xml_policy=policy(xml),
               cache_root=str(install.cache))
    assets = load_job_assets(job)
    return fake_png(assets, name, 192, 0, data)


def test_worker_launch_uses_running_interpreter(setup, monkeypatch):
    _, manager, _ = setup
    launches = []
    monkeypatch.setattr(QProcess, 'start', lambda self, program, arguments: launches.append((program, arguments)))
    monkeypatch.setattr(sys, 'frozen', False, raising=False)
    manager._spawn()
    assert launches.pop() == (sys.executable, ['-m', 'tededit.thumbnails.worker'])
    manager.stop()
    monkeypatch.setattr(sys, 'frozen', True)
    manager._spawn()
    assert launches.pop() == (sys.executable, ['--thumbnail-worker'])


def test_entrypoint_dispatches_worker_mode(monkeypatch):
    from tededit import __main__ as gui
    from tededit.thumbnails import worker
    calls = []
    monkeypatch.setattr(sys, 'argv', ['TED-Edit', '--thumbnail-worker'])
    monkeypatch.setattr(worker, 'main', lambda: calls.append('worker') or 23)
    monkeypatch.setattr(gui, 'main', lambda: pytest.fail('Worker mode started the GUI'))
    with pytest.raises(SystemExit) as exited:
        runpy.run_path(str(Path(__file__).resolve().parents[1] / 'packaging/entrypoint.py'), run_name='__main__')
    assert exited.value.code == 23 and calls == ['worker']


@pytest.mark.skipif(sys.platform != 'win32', reason='Windowed Windows standard handles')
def test_worker_restores_redirected_streams(setup, tmp_path):
    _, manager, _ = setup
    # pythonw reproduces the missing streams of the windowed PyInstaller build.
    script = tmp_path / 'worker_streams.py'
    script.write_text(
        "import sys\n"
        "from tededit.thumbnails.worker import _restore_standard_streams\n"
        "sys.stdin = sys.stdout = sys.stderr = None\n"
        "_restore_standard_streams()\n"
        "print(sys.stdin.readline().strip(), flush=True)\n"
        "print('diagnostic', file=sys.stderr, flush=True)\n", encoding='utf-8')
    source, output, error = (tmp_path / name for name in ('stdin', 'stdout', 'stderr'))
    source.write_text('worker protocol\n', encoding='utf-8')
    process = QProcess(manager)
    process.setStandardInputFile(str(source))
    process.setStandardOutputFile(str(output))
    process.setStandardErrorFile(str(error))
    process.start(str(Path(sys.executable).with_name('pythonw.exe')), [str(script)])
    wait_until(lambda: process.state() == QProcess.ProcessState.NotRunning)
    assert process.exitCode() == 0
    assert output.read_text(encoding='utf-8').strip() == 'worker protocol'
    assert error.read_text(encoding='utf-8').strip() == 'diagnostic'


def test_shutdown_wait_is_bounded_and_reports_survivors_once(setup, monkeypatch):
    from tededit.thumbnails import manager as module
    _, manager, _ = setup
    clock = [0.]
    waits = []
    status = StatusRecorder()
    manager.status.connect(status.status)

    survivors = [_ShutdownSurvivor(manager, clock, waits) for _ in range(2)]
    for process in survivors:
        process.setProperty('staging', str(manager._staging_path()))
        manager._retiring.add(process)
        process.finished.connect(manager._retired)
        process.stateChanged.connect(manager._retiring_state_changed)
        process.started.connect(manager._kill_retiring_started)
    monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    try:
        manager.shutdown()
        manager.shutdown()
        assert waits and 0 < sum(waits) <= 2000 and all(0 <= value <= 2000 for value in waits)
        assert len(status.messages) == 1 and status.messages[0][0] == 'warning'
        assert not manager._retiring
        assert all(p.parent() is not manager and p.parent() is not None for p in survivors)
        assert all(not shiboken6.ownedByPython(p) and not shiboken6.ownedByPython(p.parent())
                   for p in survivors)
    finally:
        for process in survivors:
            shiboken6.delete(process.parent())


def test_shutdown_survivor_never_blocks_interpreter_exit(setup, tmp_path):
    from tededit.thumbnails.manager import _terminate_native_process
    script = '''
import sys
import time
from pathlib import Path
sys.path.insert(0, 'tests')
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QProcess
from tededit.thumbnails import manager as module
from tededit.thumbnails.cache import ThumbnailCache
from test_thumbnail_worker import Install, StatusRecorder, wait_until

app = QApplication([])
root = Path(sys.argv[1])
install = Install(root / 'game')
manager = module.ThumbnailManager(ThumbnailCache(root / 'cards'), 'fake', timeout_s=30)
status = StatusRecorder()
manager.status.connect(status.status)
manager.start(*install.sources(), [('A', 'land')])
wait_until(lambda: manager.process is not None and
           manager.process.state() == QProcess.ProcessState.Running)
print('WORKER', manager.process.processId(), flush=True)
QProcess.kill = lambda self: None
module._terminate_native_process = lambda pid: None
print('SHUTDOWN', time.monotonic(), flush=True)
manager.shutdown()
manager.shutdown()
assert len(status.messages) == 1 and status.messages[0][0] == 'warning'
print('WARNING', status.messages[0][1], flush=True)
del manager
del app
'''
    log = tmp_path / 'shutdown-child.log'
    environment = dict(os.environ, TEDEDIT_THUMBNAIL_FAULT='hang:A')
    with log.open('w', encoding='utf-8') as stream:
        child = subprocess.Popen([sys.executable, '-u', '-c', script, str(tmp_path)],
                                 cwd=Path(__file__).resolve().parents[1], env=environment,
                                 stdout=stream, stderr=subprocess.STDOUT)
        try:
            wait_until(lambda: 'SHUTDOWN ' in log.read_text(encoding='utf-8') or
                       child.poll() is not None)
            output = log.read_text(encoding='utf-8')
            assert 'SHUTDOWN ' in output, output
            started = float(next(line.split()[1] for line in output.splitlines()
                                 if line.startswith('SHUTDOWN ')))
            child.wait(timeout=max(.01, 6 - (time.monotonic() - started)))
            output = log.read_text(encoding='utf-8')
            assert child.returncode == 0, output
            assert time.monotonic() - started < 6
            assert output.count('WARNING Thumbnail worker still running at application shutdown') == 1
            # A Python-owned QProcess would be destroyed (and its worker killed) at exit.
            worker = int(next(line.split()[1] for line in output.splitlines()
                              if line.startswith('WORKER ')))
            assert _pid_running(worker), output
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=3)
            output = log.read_text(encoding='utf-8')
            for line in output.splitlines():
                if line.startswith('WORKER '):
                    pid = int(line.split()[1])
                    _terminate_native_process(pid)
                    wait_until(lambda: not _pid_running(pid), timeout=3000)


def test_start_removes_only_staging_older_than_one_day(setup):
    install, manager, _ = setup
    root = manager.cache.root / 'staging'
    stale, fresh = root / ('a' * 32 + '-1'), root / ('b' * 32 + '-1')
    for path in (stale, fresh):
        path.mkdir(parents=True)
        (path / 'card.png').write_bytes(b'card')
    old = time.time() - 25 * 60 * 60
    os.utime(stale, (old, old))
    manager.start(*install.sources(), [])
    assert not stale.exists() and (fresh / 'card.png').read_bytes() == b'card'
    wait_until(lambda: not manager._tasks)


def test_diagnostics_bound_counts_utf8_bytes(setup):
    _, manager, _ = setup
    manager._diagnose(('colour \N{SNOWMAN}' * 10000).encode('utf-8'))
    assert len(manager.diagnostics.encode('utf-8')) <= 4096
    assert manager.diagnostics.endswith('colour \N{SNOWMAN}')


def test_wait_until_releases_gil_for_background_tasks(setup):
    done = Event()
    def background():
        time.sleep(.05)
        done.set()
    thread = Thread(target=background)
    thread.start()
    try:
        wait_until(done.is_set, timeout=1000)
    finally:
        thread.join(timeout=1)


def _pid_running(pid):
    if sys.platform == 'win32':
        import ctypes
        from ctypes import wintypes
        api = ctypes.WinDLL('kernel32', use_last_error=True)
        api.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        api.OpenProcess.restype = wintypes.HANDLE
        api.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        api.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = api.OpenProcess(0x100000, False, pid)  # SYNCHRONIZE
        if not handle:
            return False
        try:
            return api.WaitForSingleObject(handle, 0) == 258  # WAIT_TIMEOUT
        finally:
            api.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_teardown_never_blocks_gui(setup, monkeypatch):
    install, manager, record = setup
    manager.timeout_s = 1.5
    processes, pids = [], []
    original = manager._spawn

    def spawn():
        original()
        processes.append(manager.process)

    def running():
        if manager.process is None or manager.process.state() != QProcess.ProcessState.Running:
            return False
        pids.append(manager.process.processId())
        return True

    def never_wait(*args):
        pytest.fail('GUI teardown waited for a worker')

    monkeypatch.setattr(manager, '_spawn', spawn)
    monkeypatch.setattr(QProcess, 'waitForFinished', never_wait)
    monkeypatch.setenv('TEDEDIT_THUMBNAIL_FAULT', 'hang:A')
    record.timer.setInterval(50)
    record.timer.start()
    manager.start(*install.sources(), [('A', 'land'), ('B', 'land')])
    wait_until(running)
    wait_until(lambda: len(record.failed) == 1 and len(record.ready) == 1)
    assert record.failed[0][2] == 'timed out after 1.5 s'
    assert running()
    manager.stop()
    manager.retry([('A', 'land')])
    wait_until(running)
    manager.stop()
    manager.retry([('A', 'land')])
    wait_until(running)
    manager.rebuild()
    wait_until(running)
    monkeypatch.delenv('TEDEDIT_THUMBNAIL_FAULT')
    manager.reindex(*install.sources())
    wait_until(lambda: manager.path('A', 'land') is not None)
    assert running()
    manager.stop()
    wait_until(lambda: not manager._retiring)
    record.timer.stop()
    assert record.gaps and max(record.gaps) < .2
    assert processes and all(process_stopped(p) for p in processes)
    assert pids and all(not _pid_running(pid) for pid in pids)


def test_two_managers_share_cache_without_clobbering(setup, monkeypatch):
    install, first, record = setup
    run(install, first, record)
    published = first.path('A', 'land')
    second = ThumbnailManager(ThumbnailCache(first.cache.root), 'fake', timeout_s=10)
    other = Recorder()
    second.card_ready.connect(other.card_ready)
    second.card_failed.connect(other.card_failed)
    first._file_transport = second._file_transport = True
    try:
        monkeypatch.setenv('TEDEDIT_THUMBNAIL_FAULT', 'hang:Child')
        first.start(*install.sources(), [('Child', 'land')])
        wait_until(lambda: first.process is not None and first.process.state() == QProcess.ProcessState.Running)
        monkeypatch.setenv('TEDEDIT_THUMBNAIL_FAULT', 'hang:B')
        second.start(*install.sources(), [('B', 'land')])
        wait_until(lambda: second.process is not None and second.process.state() == QProcess.ProcessState.Running)
        staging = second._staging_path()
        assert first.run_id != second.run_id and staging != first._staging_path()
        assert second._input_file.parent == staging and second._input_file.exists()
        first.stop()
        wait_until(lambda: not first._retiring)
        assert staging.is_dir() and published.is_file()
        assert second.process.state() == QProcess.ProcessState.Running
        monkeypatch.delenv('TEDEDIT_THUMBNAIL_FAULT')
        second.reindex(*install.sources())
        first.start(*install.sources(), [('Child', 'land')])
        wait_until(lambda: len(other.ready) == 1 and len(record.ready) == 2)
        assert not record.failed and not other.failed
        assert published.is_file() and second.path('B', 'land').is_file()
        first.stop()
        assert second.path('B', 'land').is_file()
    finally:
        second.stop()
        wait_until(lambda: not second._retiring)


def test_noisy_worker_stderr_is_bounded(setup, monkeypatch):
    install, manager, record = setup
    manager._file_transport = True
    manager.timeout_s = 10
    monkeypatch.setenv('TEDEDIT_THUMBNAIL_FAULT', 'noisy:A')
    lengths = []
    original = manager._poll_output

    def poll(self):
        original()
        lengths.append(len(manager.diagnostics.encode('utf-8')))

    # The QTimer stays connected to a bound manager method.
    manager._poll.timeout.disconnect(manager._poll_output)
    monkeypatch.setattr(ThumbnailManager, '_poll_output', poll)
    manager._poll.timeout.connect(manager._poll_output)
    record.timer.setInterval(50)
    record.timer.start()
    run(install, manager, record)
    record.timer.stop()
    assert len(record.ready) == 1 and not record.failed
    assert manager._error_file.stat().st_size == 20 * 1024 * 1024
    assert lengths and max(lengths) <= 4096
    assert manager._error_offset == manager._error_file.stat().st_size
    assert record.gaps and max(record.gaps) < .2


def test_whole_list_renders_in_background(setup):
    install, manager, record = setup
    names = [f'Name{i}' for i in range(30)]
    install.set_xml(b'<Root>' + b''.join(
        f'<Prop Name="{n}"><Land_Model_Name>a.alo</Land_Model_Name></Prop>'.encode() for n in names) + b'</Root>')
    record.timer.start()
    run(install, manager, record, [(n, 'land') for n in names])
    record.timer.stop()
    assert len(record.ready) == 30 and not record.failed, (record.failed, manager.diagnostics)
    assert record.progresses[-1] == (30, 30)
    assert record.gaps and max(record.gaps) < .050
    for _, _, path in record.ready:
        assert QImage(str(path)).size().width() == 192
        assert all(QImage(str(path.with_name(path.stem + f'-{yaw}.png'))).width() == 256 for yaw in (0, 90, 180, 270))


def test_worker_crash_hang_and_garbage_are_isolated(setup, monkeypatch):
    install, manager, record = setup
    install.set_xml(install.xml.replace(b'</Root>', b''.join(
        f'<Prop Name="Good{i}"><Land_Model_Name>a.alo</Land_Model_Name></Prop>'.encode()
        for i in range(3)) + b'</Root>'))
    for fault, name, reason in [('crash', 'A', 'crashed'), ('hang', 'B', 'timed out after 2 s'),
                                 ('garbage', 'Child', 'bad output')]:
        monkeypatch.setenv('TEDEDIT_THUMBNAIL_FAULT', fault + ':' + name)
        # Each faulty model is followed by a good one on a fresh worker.
        good = 'Good' + str(len(record.failed))
        manager.stop()
        for path in manager.cache.root.glob('*.png'):
            path.unlink()
        run(install, manager, record, [(name, 'land'), (good, 'land')])
        assert record.failed[-1] == (name, 'land', reason)
        assert record.ready[-1][0] == good
    assert len(record.failed) == 3
    assert manager.cache.failures() == {(name, kind): reason for name, kind, reason in record.failed}


def test_retry_and_rebuild(setup, monkeypatch):
    install, manager, record = setup
    monkeypatch.setenv('TEDEDIT_THUMBNAIL_FAULT', 'crash:A')
    run(install, manager, record, [('A', 'land'), ('B', 'land')])
    assert len(record.failed) == 1
    monkeypatch.delenv('TEDEDIT_THUMBNAIL_FAULT')
    manager.retry([('A', 'land')])
    wait_until(lambda: manager.path('A', 'land') is not None)
    assert not manager.cache.failures()
    paths = {n: manager.path(n, 'land') for n in ('A', 'B')}
    mtimes = {n: p.stat().st_mtime_ns for n, p in paths.items()}
    ready = len(record.ready)
    manager.rebuild()
    wait_until(lambda: len(record.ready) == ready + 2)
    assert all(p.stat().st_mtime_ns != mtimes[n] for n, p in paths.items())


def test_reentrant_start_from_progress_never_queues_old_choices(setup, monkeypatch):
    from tededit.thumbnails import manager as module
    install, manager, record = setup
    install.set_xml(b'<Root><Prop Name="OLD"><Land_Model_Name>a.alo</Land_Model_Name></Prop>'
                    b'<Prop Name="NEW"><Land_Model_Name>b.alo</Land_Model_Name></Prop></Root>')
    fingerprinted, queued = [], []
    original_fingerprint, original_next = module.fingerprint_batch, ThumbnailManager._next

    def fingerprint(batches, choices, *args):
        fingerprinted.extend(choices)
        return original_fingerprint(batches, choices, *args)

    def next_job(self):
        queued.extend((key.type_name, key.kind) for key in self._queue)
        original_next(self)

    monkeypatch.setattr(module, 'fingerprint_batch', fingerprint)
    monkeypatch.setattr(ThumbnailManager, '_next', next_job)
    restart = _StartFromProgress(manager, install.sources(), [('NEW', 'land')])
    manager.progress.connect(restart.progress)
    manager.start(*install.sources(), [('OLD', 'land')])
    wait_until(lambda: not manager._tasks and manager._done == manager._total == 1)
    assert fingerprinted == [('NEW', 'land')]
    assert queued == [('NEW', 'land')]
    assert [name for name, _, _ in record.ready] == ['NEW']
    assert not record.failed and not manager.cache.failures()
    assert manager.path('OLD', 'land') is None
    assert manager.path('NEW', 'land').read_bytes() == expected(install, manager, 'NEW')


@pytest.mark.parametrize('foreign_kind', ['land', 'space'])
def test_fingerprints_reject_choices_outside_request(setup, foreign_kind):
    install, manager, record = setup
    requests = []
    manager.task_starter = lambda generation, operation: requests.append((generation, operation))
    manager.start(*install.sources(), [('A', 'land')])
    generation, operation = requests.pop()
    batches, rows = operation()
    foreign_name = 'B' if foreign_kind == 'land' else 'A'
    rows.append((foreign_name, foreign_kind, None, 'foreign failure'))
    manager.accept_fingerprints(generation, (batches, rows))
    # A second delivery for an already-consumed request is also discarded.
    manager.accept_fingerprints(generation, (batches, [(foreign_name, foreign_kind, None, 'duplicate failure')]))
    wait_until(lambda: manager._done == manager._total == 1)
    assert [name for name, _, _ in record.ready] == ['A']
    assert not record.failed and not manager.cache.failures()


def test_retry_during_fingerprinting_keeps_unfinished_cards(setup, monkeypatch):
    from tededit.thumbnails import manager as module
    install, manager, record = setup
    entered, release = Event(), Event()
    original = module.fingerprint_batch
    calls = []

    def fingerprint(batches, choices, *args):
        calls.append(tuple(choices))
        if not entered.is_set():
            entered.set()
            assert release.wait(10), 'Fingerprint request was never released'
        return original(batches, choices, *args)

    monkeypatch.setattr(module, 'fingerprint_batch', fingerprint)
    try:
        manager.start(*install.sources(), [('A', 'land'), ('B', 'land')])
        wait_until(entered.is_set)
        manager.retry([('A', 'land')])
    finally:
        release.set()
    wait_until(lambda: not manager._tasks and manager._done == manager._total and manager._done > 0)
    assert calls == [(('A', 'land'), ('B', 'land'))] * 2
    assert sorted(name for name, _, _ in record.ready) == ['A', 'B']
    assert not record.failed and not manager.cache.failures()
    assert all(manager.path(name, 'land').read_bytes() == expected(install, manager, name)
               for name in ('A', 'B'))


def test_reindex_mid_run_discards_stale_results(setup, monkeypatch):
    install, manager, record = setup
    old = install.key()
    monkeypatch.setenv('TEDEDIT_THUMBNAIL_FAULT', 'hang:A')
    manager.start(*install.sources(), [('A', 'land')])
    wait_until(lambda: manager.process is not None and manager.process.state() == QProcess.ProcessState.Running)
    old_process = manager.process
    write(install.root, 'Data/Art/Models/a.alo', sky_alo(dome_lift=88))
    monkeypatch.delenv('TEDEDIT_THUMBNAIL_FAULT')
    manager.reindex(*install.sources())
    wait_until(lambda: len(record.ready) == 1)
    assert not shiboken6.isValid(old_process) or old_process.state() == QProcess.ProcessState.NotRunning
    assert manager.cache.get(old) is None
    assert manager.path('A', 'land').read_bytes() == expected(install, manager)
    assert not record.failed


def test_rebuild_discards_in_flight_same_digest(setup, monkeypatch):
    install, manager, record = setup
    monkeypatch.setenv('TEDEDIT_THUMBNAIL_FAULT', 'hang:A')
    manager.start(*install.sources(), [('A', 'land')])
    wait_until(lambda: manager.process is not None and manager.process.state() == QProcess.ProcessState.Running)
    generation, old_process = manager.generation, manager.process
    staging = manager._staging_path()
    staging.mkdir(parents=True, exist_ok=True)
    (staging / (install.key().digest + '.png')).write_bytes(b'old same digest')
    monkeypatch.delenv('TEDEDIT_THUMBNAIL_FAULT')
    manager.rebuild()
    wait_until(lambda: len(record.ready) == 1)
    assert manager.generation != generation
    assert not shiboken6.isValid(old_process) or old_process.state() == QProcess.ProcessState.NotRunning
    assert not staging.exists() and not record.failed
    assert manager.path('A', 'land').read_bytes() == expected(install, manager)


@pytest.mark.parametrize('field', ['model', 'scale'])
def test_retail_patch_xml_ignored_under_live_policy(setup, field):
    install, manager, record = setup
    run(install, manager, record)
    before, image = install.key(), manager.path('A', 'land').read_bytes()
    replacement = install.xml.replace(b'a.alo', b'c.alo') if field == 'model' else install.xml.replace(b'>1<', b'>7<')
    install.pack([('DATA/XML/TYPES.XML', replacement)])
    manager.reindex(*install.sources())
    wait_until(lambda: len(record.ready) == 2)
    assert install.key() == before
    assert manager.path('A', 'land').read_bytes() == image == expected(install, manager)
    assert manager.asset_policy == policy(install.sources()[0])
    assert manager.xml_policy == policy(install.sources()[1])
    assert manager.xml_policy['patches'] is False
    assets = load_job_assets(dict(type='A', kind='land', asset_policy=manager.asset_policy,
                                 xml_policy=manager.xml_policy, cache_root=str(install.cache)))
    assert next(iter(assets.types.values())).scale == 1
    assert next(iter(assets.types.values())).model == 'a.alo'


@pytest.mark.parametrize('field', ['model', 'scale'])
def test_mod_xml_override_changes_model_or_scale_invalidates(setup, field):
    install, manager, record = setup
    mod = install.root.parent / 'mod'
    install.set_xml(install.xml, mod)
    install.mods = [mod]
    write(install.root, 'Data/Art/Models/c.alo', sky_alo(dome_lift=90))
    run(install, manager, record)
    before, image = install.key(), manager.path('A', 'land').read_bytes()
    replacement = install.xml.replace(b'a.alo', b'c.alo') if field == 'model' else install.xml.replace(b'>1<', b'>7<')
    install.set_xml(replacement, mod)
    manager.reindex(*install.sources())
    wait_until(lambda: len(record.ready) == 2)
    assert install.key() != before
    assert manager.path('A', 'land').read_bytes() != image
    assert manager.path('A', 'land').read_bytes() == expected(install, manager)
    assert manager.asset_policy['mods'] == manager.xml_policy['mods'] == [str(mod.resolve())]
    assets = load_job_assets(dict(type='A', kind='land', asset_policy=manager.asset_policy,
                                 xml_policy=manager.xml_policy, cache_root=str(install.cache)))
    otype = next(iter(assets.types.values()))
    assert otype.model == ('c.alo' if field == 'model' else 'a.alo')
    assert otype.scale == (1 if field == 'model' else 7)


@pytest.mark.parametrize('asset', ['model', 'texture'])
def test_retail_patch_asset_changes_invalidate(setup, asset):
    install, manager, record = setup
    path = 'Data/Art/Models/a.alo' if asset == 'model' else 'Data/Art/Textures/W_Sky.dds'
    (install.root / path).unlink()
    name = path.upper()
    install.pack([(name, sky_alo() if asset == 'model' else b'old')])
    run(install, manager, record)
    before, image = install.key(), manager.path('A', 'land').read_bytes()
    install.pack([(name, sky_alo(dome_lift=99) if asset == 'model' else b'new')])
    manager.reindex(*install.sources())
    wait_until(lambda: len(record.ready) == 2)
    assert install.key() != before and manager.path('A', 'land').read_bytes() != image
    assert manager.path('A', 'land').read_bytes() == expected(install, manager)


def test_warm_memo_same_size_meg_replacement_invalidates(setup):
    install, manager, record = setup
    (install.root / 'Data/Art/Models/a.alo').unlink()
    path = install.pack([('DATA/ART/MODELS/A.ALO', sky_alo())])
    data, xml = install.sources()
    old_hash = data.content_hash('DATA/ART/MODELS/A.ALO')
    before = install.key()
    run(install, manager, record)
    image = manager.path('A', 'land').read_bytes()
    stat = path.stat()
    raw = sky_alo(dome_lift=37)
    install.pack([('DATA/ART/MODELS/A.ALO', raw)])
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000000))
    assert stat.st_size == path.stat().st_size
    assert data.content_hash('DATA/ART/MODELS/A.ALO') == hashlib.sha256(raw).hexdigest() != old_hash
    manager.reindex(data, xml)
    wait_until(lambda: len(record.ready) == 2)
    assert install.key() != before and manager.path('A', 'land').read_bytes() != image
    assert manager.path('A', 'land').read_bytes() == expected(install, manager)


def test_cache_hit_skips_worker(setup):
    install, manager, record = setup
    run(install, manager, record)
    manager.stop()
    run(install, manager, record)
    assert manager.process is None


def test_reindex_invalidates_failed_digest(setup, monkeypatch):
    install, manager, record = setup
    monkeypatch.setenv('TEDEDIT_THUMBNAIL_FAULT', 'crash:A')
    run(install, manager, record)
    assert len(record.failed) == 1
    monkeypatch.delenv('TEDEDIT_THUMBNAIL_FAULT')
    write(install.root, 'Data/Art/Models/a.alo', sky_alo(dome_lift=41))
    manager.reindex(*install.sources())
    wait_until(lambda: len(record.ready) == 1)
    assert manager.path('A', 'land').read_bytes() == expected(install, manager)
    assert not manager.cache.failures()


def test_rebuild_from_ready_signal_drops_old_progress(setup):
    install, manager, record = setup
    record.rebuild_manager = manager
    manager.start(*install.sources(), [('A', 'land')])
    wait_until(lambda: len(record.ready) == 2)
    assert record.progresses[-1] == (1, 1)
    assert all(done <= total for done, total in record.progresses)


def test_stop_on_close_leaves_no_process(setup, monkeypatch):
    install, manager, record = setup
    from tededit.ui import main_window
    monkeypatch.setattr(main_window, 'find_game_roots', lambda: [])
    window = main_window.MainWindow()
    manager = window.thumbnail_manager
    monkeypatch.setenv('TEDEDIT_THUMBNAIL_FAULT', 'hang:A')
    manager.start(*install.sources(), [('A', 'land')])
    wait_until(lambda: manager.process is not None and manager.process.state() == QProcess.ProcessState.Running)
    process = manager.process
    window.close()
    wait_until(lambda: process_stopped(process))
    assert not record.ready and not record.failed


def test_main_window_fingerprints_via_start_task_after_xml(setup, monkeypatch):
    from PySide6.QtCore import QThread
    from tededit.ui import main_window
    from tededit.templates import XmlCatalogue
    from tededit.thumbnails import manager as manager_module
    install, _, record = setup
    monkeypatch.setattr(main_window, 'find_game_roots', lambda: [])
    original = manager_module.fingerprint_batch
    threads = []
    def fingerprint(*args):
        threads.append(QThread.currentThread())
        return original(*args)
    monkeypatch.setattr(manager_module, 'fingerprint_batch', fingerprint)
    window = main_window.MainWindow()
    window.game_data = install.sources()[0]
    window.thumbnail_manager.card_ready.connect(record.card_ready)
    try:
        catalogue = XmlCatalogue({}, [], ('A',), {'land': ('A',), 'space': ('A',)})
        window._apply_task_result(('xml', window._game_generation), catalogue)
        wait_until(lambda: len(record.ready) == 2)
        assert threads and all(thread != QApplication.instance().thread() for thread in threads)
        assert window.thumbnail_manager.xml_policy['patches'] is False
        process = window.thumbnail_manager.process
        window.set_game_folder(None)
        wait_until(lambda: process_stopped(process))
    finally:
        window.close()


@pytest.mark.native_windows
def test_d3d_twenty_real_types(tmp_path):
    from tededit.gamedata import GameData, find_game_roots
    from tededit.ui.background import build_xml_catalogue
    roots = find_game_roots()
    if not roots:
        pytest.skip('No installed game')
    app = QApplication.instance() or QApplication([])
    catalogue = build_xml_catalogue(roots[0])
    choices = [(n, 'land') for n in catalogue.offered['land'][:20]]
    assert len(choices) == 20
    manager = ThumbnailManager(ThumbnailCache(tmp_path / 'cards'), 'd3d')
    record = Recorder()
    manager.card_ready.connect(record.card_ready)
    manager.card_failed.connect(record.card_failed)
    try:
        manager.start(GameData(roots[0], cache_root=tmp_path / 'hashes'),
                      GameData(roots[0], patches=False, cache_root=tmp_path / 'hashes'), choices)
        wait_until(lambda: len(record.ready) + len(record.failed) == 20, timeout=450000)
        assert not record.failed
        for _, _, path in record.ready:
            image = QImage(str(path))
            assert len({image.pixel(x, y) for y in range(image.height()) for x in range(image.width())}) > 1
    finally:
        manager.stop()
        wait_until(lambda: not manager._retiring)
        app.processEvents()


def test_thumbnail_start_failure_never_breaks_game_load(monkeypatch):
    # A failing thumbnail start is reported in the status bar; the task
    # delivery that applies game-data results must not see the exception.
    from types import SimpleNamespace
    from tededit.ui.main_window import MainWindow
    shown = []
    def boom(*a): raise RuntimeError('synthetic thumbnail start failure')
    window = SimpleNamespace(_update_progress=lambda *a: None, _game_generation=0, game_data=object(),
                             thumbnail_manager=SimpleNamespace(generation=3, start=boom, stop=lambda: shown.append('stop')),
                             statusBar=lambda: SimpleNamespace(showMessage=shown.append),
                             _map_loading=lambda: False, _thumbnails_parked=None,
                             _thumbnail_resume_timer=SimpleNamespace(stop=lambda: None))
    window._launch_thumbnails = lambda generation, sources: MainWindow._launch_thumbnails(window, generation, sources)
    MainWindow._apply_task_result(window, ('thumbnail_sources', 0, 3), (object(), object(), []))
    assert shown == ['stop', 'Thumbnails unavailable. synthetic thumbnail start failure']


@pytest.mark.parametrize('preset, expected', [(None, 'fake'), ('d3d', 'd3d')])
def test_suite_defaults_windows_to_the_fake_thumbnail_backend(preset, expected):
    """Without TEDEDIT_THUMBNAIL_BACKEND the windows tests build used to start
    the D3D9 worker, which refuses every job under the offscreen platform (and
    without tedrender.dll), so every test waiting for a card timed out after 15 s.
    tests/conftest.py now defaults it to fake and keeps a value already set."""
    environment = dict(os.environ)
    environment.pop('TEDEDIT_THUMBNAIL_BACKEND', None)
    if preset is not None:
        environment['TEDEDIT_THUMBNAIL_BACKEND'] = preset
    tests = Path(__file__).resolve().parent
    environment['PYTHONPATH'] = os.pathsep.join(filter(None, (str(tests.parent), str(tests))))
    child = subprocess.run(
        [sys.executable, '-c', 'import os, conftest; print(os.environ["TEDEDIT_THUMBNAIL_BACKEND"])'],
        cwd=tests.parent, env=environment, capture_output=True, text=True, timeout=120)
    assert child.returncode == 0, child.stderr
    assert child.stdout.strip() == expected
