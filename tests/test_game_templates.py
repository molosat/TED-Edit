"""Game template indexing, cache gates and placement integration."""

import json
import base64
import hashlib
import os
import runpy
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tededit import gamedata, game_templates, kernel
from tededit.document import MapDocument
from tededit.templates import TemplateChoice, TemplateProvider
from test_objects import NAMES, crc, fx, object_map, space_map


class FakeGameData:
    def __init__(self, maps):
        self.maps = maps
        self.reads = []

    def list(self, pattern):
        assert pattern == "DATA/ART/MAPS/*.TED"
        return list(self.maps)

    def read(self, path):
        self.reads.append(path)
        return self.maps[path]

    def _cache_key(self):
        return "fake-install"


@pytest.fixture
def data(object_map, space_map, tmp_path, monkeypatch):
    monkeypatch.setattr(gamedata, "_cache_dir", lambda: tmp_path / "cache")
    later = fx.land_map(
        fx.modern_object_record(21, crc("PROP_A"), (30, 30, 0), (0, 0, 90)),
        fx.modern_object_record(22, crc("DEFENDING FORCES POSITION"), (40, 40, 0), (0, 0, 0)))
    return FakeGameData({"DATA/ART/MAPS/B.TED": later,
                         "DATA/ART/MAPS/A.TED": object_map[1],
                         "DATA/ART/MAPS/S.TED": space_map[1]})


def test_build_first_record_kind_team_and_unnamed(data):
    records, stats = game_templates.build(data, NAMES)
    assert data.reads == sorted(data.maps)
    assert stats == dict(maps_scanned=3, maps_skipped=0, records_refused=0)
    assert set(records) == {"land", "space"}
    for entries in records.values():
        assert set(entries) == set(NAMES.values())
        assert entries["PROP_A"][1] is False
        assert entries["DEFENDING FORCES POSITION"][1] is True
    t = kernel.import_kernel_module("ted_templates")
    pre = kernel._modules().populate.preflight(kernel._modules().format.parse(data.maps[data.reads[0]]))
    span = pre.object_list.body.children[0].src_span
    assert records["land"]["PROP_A"][0] == t.normalize_record(t.upgrade_legacy_record(
        data.maps[data.reads[0]][span.offset:span.offset + span.length]))
    records, _ = game_templates.build(data, {crc("PROP_A"): "prop_a"})
    assert all(set(entries) == {"PROP_A"} for entries in records.values())


def test_skipped_maps_and_refused_records(data, monkeypatch):
    data.maps["DATA/ART/MAPS/INVALID.TED"] = b"invalid"
    t = kernel.import_kernel_module("ted_templates")
    original = t.upgrade_legacy_record
    calls = []
    def refuse_once(raw):
        calls.append(raw)
        if len(calls) == 1:
            raise t.TemplateIndexError("legacy-upgrade", "test refusal")
        return original(raw)
    monkeypatch.setattr(t, "upgrade_legacy_record", refuse_once)
    records, stats = game_templates.build(data, NAMES)
    assert stats == dict(maps_scanned=4, maps_skipped=1, records_refused=1)
    assert "PROP_A" in records["land"]  # A later record is accepted.


@pytest.mark.parametrize("corruption", ["checksum", "record", "name", "team"])
def test_cache_round_trip_and_corruption(data, monkeypatch, corruption):
    original = game_templates.build
    first = game_templates.load_or_build(data, NAMES)
    data.reads.clear()
    second = game_templates.load_or_build(data, NAMES)
    assert first == second and data.reads == []
    path = gamedata._cache_dir() / "templates-fake-install-v1.json"
    saved = json.loads(path.read_text())
    entry = saved["land"]["PROP_A"]
    if corruption == "checksum":
        entry["sha256"] = "corrupted"
    elif corruption == "record":
        entry["record_b64"] = base64.b64encode(b"invalid").decode("ascii")
        entry["sha256"] = hashlib.sha256(b"invalid").hexdigest()
    elif corruption == "name":
        saved["land"]["prop_a"] = saved["land"].pop("PROP_A")
    else:
        entry["team_entry"] = "false"
    path.write_text(json.dumps(saved))
    calls = []
    def rebuild(*args):
        calls.append(True)
        return original(*args)
    monkeypatch.setattr(game_templates, "build", rebuild)
    assert game_templates.load_or_build(data, NAMES) == first
    assert calls == [True] and data.reads


def test_unwritable_cache_is_optional(data, tmp_path, monkeypatch):
    blocked = tmp_path / "file"
    blocked.write_bytes(b"not a directory")
    monkeypatch.setattr(gamedata, "_cache_dir", lambda: blocked)
    assert set(game_templates.load_or_build(data, NAMES)) == {"land", "space"}


def test_provider_kind_duplicates_crc_and_placement(data, object_map):
    provider = TemplateProvider(object_map[0], NAMES)
    provider.game = game_templates.load_or_build(data, NAMES)
    space_only = FakeGameData({"DATA/ART/MAPS/SPACE.TED": fx.space_map(
        fx.modern_object_record(31, crc("SPACE_ONLY"), (0, 0, 0), (0, 0, 0)))})
    records, _ = game_templates.build(space_only, {crc("SPACE_ONLY"): "SPACE_ONLY"})
    t = kernel.import_kernel_module("ted_templates")
    raw, team = records["space"]["SPACE_ONLY"]
    provider.game["space"].templates["SPACE_ONLY"] = t.Template("SPACE_ONLY", "space", raw, team)
    assert all(c.source != "game" for c in provider.choices())
    empty = MapDocument.from_bytes(fx.land_map(fx.modern_object_record(
        1, crc("SEED"), (10, 10, 0), (0, 0, 0))))
    provider.document = empty
    choices = provider.choices()
    assert {c.name for c in choices if c.source == "game"} == set(NAMES.values())
    assert all(provider.enabled(c) for c in choices)
    choice = TemplateChoice("PROP_A", "game")
    index, template = provider.resolve(choice)
    assert template.kind == "land" and index is provider.game["land"]
    oid = empty.place_object(provider, choice, 20, 20)
    assert len(empty.objects) == 2 and empty.object(oid).type_crc == crc("PROP_A")
    assert TemplateChoice("PROP_A", "game") not in provider.choices()
    provider.index = index
    assert all(c.source != "game" for c in provider.choices())
    provider.index = None
    provider.names = {}
    assert provider.type_name(empty.object(oid)) == "PROP_A"
    provider.document = MapDocument.from_bytes(fx.space_map())
    assert provider.resolve(choice)[1].kind == "space"
    assert TemplateChoice("SPACE_ONLY", "game") in provider.choices()
    provider.document = None
    assert provider.choices() == []
    provider.document = SimpleNamespace(objects=(), kind=None)
    assert provider.choices() == []


def test_a_capture_point_harvested_without_its_team_entry_places_with_one(tmp_path, monkeypatch):
    # Shipped maps disagree on whether a capture point carries a team entry; the first one read
    # must not decide it for every map the editor places it on (the save check refuses that).
    monkeypatch.setattr(gamedata, "_cache_dir", lambda: tmp_path / "cache")
    names: dict[int, str] = {crc("REINFORCEMENT_POINT"): "REINFORCEMENT_POINT"}
    entry_less = FakeGameData({"DATA/ART/MAPS/R.TED": fx.land_map(fx.modern_object_record(
        41, crc("REINFORCEMENT_POINT"), (30, 30, 0), (0, 0, 0)))})
    document: MapDocument = MapDocument.from_bytes(fx.land_map(fx.modern_object_record(
        1, crc("SEED"), (10, 10, 0), (0, 0, 0))))
    provider = TemplateProvider(document, names)
    provider.game = game_templates.load_or_build(entry_less, names)
    objectid: int = document.place_object(provider, TemplateChoice("REINFORCEMENT_POINT", "game"), 20, 20)
    assert document.object(objectid).has_team_entry


def test_background_job_owns_gamedata(monkeypatch):
    pytest.importorskip("PySide6")
    from tededit.ui import background
    instances = []
    def make(root):
        instance = SimpleNamespace(root=root)
        instances.append(instance)
        return instance
    calls = []
    def load(data, names, builder=None):
        calls.append((data, names, builder))
        return {}
    monkeypatch.setattr(background, "GameData", make)
    monkeypatch.setattr(game_templates, "load_or_build", load)
    assert background.build_object_templates("root", NAMES) == {}
    assert background.build_object_templates("root", NAMES) == {}
    assert instances[0] is not instances[1]
    # A cache miss scans the maps in worker processes (in process only if they fail), never on the GIL.
    assert calls == [(instances[0], NAMES, game_templates.build_out_of_process),
                     (instances[1], NAMES, game_templates.build_out_of_process)]


def test_legacy_from_map_copy_duplicate_and_place():
    raw = fx.land_map(fx.modern_object_record(
        11, crc("PROP_A"), (20, 20, 0), (0, 0, 0),
        ptr_454=(b"\0" * 4, b"\0" * 4), ptr_4b0=b"\0" * 4))
    doc = MapDocument.from_bytes(raw)
    provider = TemplateProvider(doc, NAMES)
    index, template = provider.from_map(11)
    assert template.type_name == "PROP_A"
    # Cover both clipboard paths, including copy before names/template resolution.
    unresolved = doc.copy_objects([11])
    resolved = doc.copy_objects([11], provider=provider)
    assert unresolved[0].record_bytes == resolved[0].template.record_bytes
    ids = doc.duplicate_objects(provider, [11])
    assert len(ids) == 1
    oid = doc.place_object(provider, TemplateChoice("PROP_A", "map", crc("PROP_A")), 30, 30)
    assert len(doc.objects) == 3 and doc.object(oid).type_crc == crc("PROP_A")


def test_templates_task_populates_dock_and_ignores_stale(data, monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    from tededit.ui import main_window
    from tededit.ui.main_window import MainWindow
    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(main_window, "QSettings", lambda *args: settings)
    monkeypatch.setattr(main_window, "find_game_roots", lambda: [])
    jobs = []
    def start(self, key, operation):
        jobs.append((key, operation))
        self._tasks[key] = operation
        self._update_progress()
    monkeypatch.setattr(MainWindow, "_start_task", start)
    indexes = game_templates.load_or_build(data, NAMES)
    roots = []
    def build(root, names):
        roots.append(root)
        assert names == NAMES
        return indexes
    monkeypatch.setattr(main_window, "build_object_templates", build)
    cancels = []
    monkeypatch.setattr(main_window, "cancel_object_templates", lambda: cancels.append(True))
    window = MainWindow()
    doc = MapDocument.from_bytes(fx.land_map())
    window.show_document(doc)
    window.set_game_folder(tmp_path)
    window._task_finished(jobs[-1][0], (SimpleNamespace(root=tmp_path, list=lambda pattern: []), NAMES))
    # Game data also queues the slot thumbnails (X2): find the build by key.
    key, operation = next(job for job in reversed(jobs) if job[0][0] == "templates")
    assert key == ("templates", window._game_generation)
    assert window.progress.text() == "Building object templates…"
    window._task_finished(key, operation())
    assert roots == [tmp_path]
    assert window.template_provider.game == indexes
    assert "PROP_A (game)" in [window.placement_dock.types.itemText(i)
                               for i in range(window.placement_dock.types.count())]
    assert window.statusBar().currentMessage() == "Object templates ready: 2 land, 2 space"
    assert cancels == [True]  # the first set_game_folder
    window.set_game_folder(tmp_path / "other")
    assert cancels == [True, True]  # a switch kills the stale generation's workers
    assert window.template_provider.game == {}
    window._task_finished(key, indexes)
    assert window.template_provider.game == {}
    window._task_finished(("templates", window._game_generation), RuntimeError("failed"))
    assert "Object templates unavailable" in window.statusBar().currentMessage()
    window.close()
    assert cancels == [True, True, True]  # closing never waits on a worker


# --- out-of-process build -------------------------------------------------

def loose_install(tmp_path, maps):
    """A loose game tree; the subprocess builder needs a real root on disk."""
    root = tmp_path / "corruption"
    (root / "Data").mkdir(parents=True, exist_ok=True)
    for name, raw in maps.items():
        path = root / "Data/Art/Maps" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return root


@pytest.fixture
def install(object_map, space_map, tmp_path, monkeypatch):
    monkeypatch.setattr(gamedata, "_cache_dir", lambda: tmp_path / "cache")
    # B's PROP_A carries a team entry, A's does not: the records differ, so
    # only a first-wins merge in sorted map order reproduces the in-process result.
    later = fx.land_map(
        fx.modern_object_record(21, crc("PROP_A"), (30, 30, 0), (0, 0, 90)),
        fx.modern_object_record(22, crc("DEFENDING FORCES POSITION"), (40, 40, 0), (0, 0, 0)),
        team_entries=(fx.team_entry(21, key=crc("PROP_A")), fx.team_entry(22, key=crc("DEFENDING FORCES POSITION"))))
    return loose_install(tmp_path, {"A.ted": object_map[1], "B.ted": later, "Invalid.ted": b"invalid",
                                    "S.ted": space_map[1]})


def worker_script(monkeypatch, script):
    monkeypatch.setattr(game_templates, "worker_command", lambda: [sys.executable, "-c", script])


@pytest.mark.parametrize("workers", [1, 3])
def test_subprocess_build_is_identical_to_in_process(install, workers):
    reference, stats = game_templates.build(gamedata.GameData(install), NAMES)
    assert stats == dict(maps_scanned=4, maps_skipped=1, records_refused=0)
    assert reference["land"]["PROP_A"][1] is False
    only_b = loose_install(install.parent / "b", {"B.ted": (install / "Data/Art/Maps/B.ted").read_bytes()})
    assert game_templates.build(gamedata.GameData(only_b), NAMES)[0]["land"]["PROP_A"][1] is True
    records, stats = game_templates.build_in_subprocess(gamedata.GameData(install), NAMES, workers=workers)
    assert records == reference
    assert stats["maps_scanned"] == 4 and stats["maps_skipped"] == 1
    assert not game_templates._children


def test_subprocess_build_without_maps_spawns_nothing(tmp_path, monkeypatch):
    root = loose_install(tmp_path, {})
    worker_script(monkeypatch, "raise SystemExit(9)")
    records, stats = game_templates.build_in_subprocess(gamedata.GameData(root), NAMES)
    assert records == {} and stats["maps_scanned"] == 0


def test_load_or_build_uses_builder_then_cache(install):
    calls = []
    def builder(data, names):
        calls.append(names)
        return game_templates.build(data, names)
    first = game_templates.load_or_build(gamedata.GameData(install), NAMES, builder=builder)
    second = game_templates.load_or_build(gamedata.GameData(install), NAMES, builder=builder)
    assert calls == [NAMES] and first == second
    assert first == game_templates.load_or_build(gamedata.GameData(install), NAMES)


# The worker time-out covers the child's whole life, interpreter start included,
# and workers start at below-normal priority. Only the hang case is about the
# time-out; the crash and garbage cases get one long enough that a starved or
# paging machine still reaches the failure under test (a missed failure would
# surface as "timed out", not as the expected message).
@pytest.mark.parametrize("failure, script, timeout, message", [
    ("crash", "import sys; sys.stdin.read(); print('boom', file=sys.stderr); raise SystemExit(3)",
     15, "exited with status 3: boom"),
    ("garbage", "import sys; sys.stdin.read(); print('not json')", 15, "bad output"),
    ("hang", "import sys, time; sys.stdin.read(); time.sleep(60)", 1, "timed out after 1 s"),
])
def test_worker_failures_raise_and_leave_no_child(install, monkeypatch, failure, script, timeout, message):
    worker_script(monkeypatch, script)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match=message):
        game_templates.load_or_build(gamedata.GameData(install), NAMES,
                                     builder=lambda data, names: game_templates.build_in_subprocess(
                                         data, names, workers=2, timeout=timeout))
    assert time.monotonic() - started < 20
    assert not game_templates._children
    assert not list((install.parent / "cache").glob("templates-*"))


def test_cancel_builds_kills_workers_and_fails_the_build(install, monkeypatch):
    worker_script(monkeypatch, "import sys, time; sys.stdin.read(); time.sleep(60)")
    outcome = []
    def run():
        try:
            outcome.append(game_templates.build_in_subprocess(gamedata.GameData(install), NAMES, workers=2))
        except RuntimeError as exc:
            outcome.append(exc)
    thread = threading.Thread(target=run)
    thread.start()
    deadline = time.monotonic() + 15
    while len(game_templates._children) < 2 and time.monotonic() < deadline:
        time.sleep(.05)
    processes = list(game_templates._children)
    assert len(processes) == 2
    game_templates.cancel_builds()
    thread.join(15)
    assert not thread.is_alive()
    assert isinstance(outcome[0], game_templates.BuildCancelled)
    assert all(process.poll() is not None for process in processes)
    assert not game_templates._children


class FakeProcess:
    def __init__(self):
        self.killed = False

    def kill(self):
        self.killed = True


def test_a_failed_shard_stops_only_its_own_build(monkeypatch):
    monkeypatch.setattr(game_templates, "_spawn", FakeProcess)
    first, second = game_templates._Build(), game_templates._Build()
    mine, other = first.spawn(), second.spawn()
    try:
        first.stop()
        assert mine.killed and not other.killed
        with pytest.raises(RuntimeError, match="stopped"):
            first.spawn()
        assert second.spawn() is not None
    finally:
        for build_ in (first, second):
            for process in list(build_.processes):
                build_.release(process)
    assert not game_templates._children


def test_cancel_marks_running_builds_and_refuses_later_spawns(monkeypatch):
    spawned = []
    monkeypatch.setattr(game_templates, "_spawn", lambda: spawned.append(FakeProcess()) or spawned[-1])
    build_ = game_templates._Build()
    process = build_.spawn()
    game_templates._builds.add(build_)
    try:
        game_templates.cancel_builds()
        assert process.killed and build_.cancelled
        with pytest.raises(game_templates.BuildCancelled):
            build_.spawn()
        assert len(spawned) == 1
    finally:
        game_templates._builds.discard(build_)
        build_.release(process)


def test_a_cancel_during_popen_kills_the_new_worker(monkeypatch):
    # Popen runs outside the lock; a cancel that lands meanwhile is caught at registration.
    build_ = game_templates._Build()
    created = []

    def spawn_while_cancelled():
        created.append(FakeProcess())
        build_.stop(cancelled=True)
        return created[-1]

    monkeypatch.setattr(game_templates, "_spawn", spawn_while_cancelled)
    with pytest.raises(game_templates.BuildCancelled):
        build_.spawn()
    assert created[0].killed and not build_.processes and not game_templates._children


def test_failed_workers_fall_back_to_the_in_process_build(install, monkeypatch):
    worker_script(monkeypatch, "import sys; sys.stdin.read(); raise SystemExit(3)")
    reference, _stats = game_templates.build(gamedata.GameData(install), NAMES)
    records, _stats = game_templates.build_out_of_process(gamedata.GameData(install), NAMES)
    assert records == reference
    assert not game_templates._children


def test_a_cancelled_build_is_not_retried_in_process(install, monkeypatch):
    def cancelled(data, names):
        raise game_templates.BuildCancelled("Template build cancelled")
    monkeypatch.setattr(game_templates, "build_in_subprocess", cancelled)
    monkeypatch.setattr(game_templates, "build", lambda data, names: pytest.fail("cancelled builds stay cancelled"))
    with pytest.raises(game_templates.BuildCancelled):
        game_templates.build_out_of_process(gamedata.GameData(install), NAMES)


def test_worker_launch_uses_running_interpreter(monkeypatch):
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    assert game_templates.worker_command() == [sys.executable, "-m", "tededit.game_templates"]
    monkeypatch.setattr(sys, "frozen", True)
    assert game_templates.worker_command() == [sys.executable, "--templates-worker"]


def test_worker_count_caps_by_cores_memory_and_override(monkeypatch):
    monkeypatch.delenv("TEDEDIT_TEMPLATES_WORKERS", raising=False)
    plenty = 8 * 2**30
    assert game_templates.worker_count(cpus=16, available=plenty) == 4
    assert game_templates.worker_count(cpus=6, available=plenty) == 3
    assert game_templates.worker_count(cpus=2, available=plenty) == 1
    # A test machine with little free memory gets fewer workers, never none.
    budget = game_templates.WORKER_MEMORY_BUDGET
    assert game_templates.worker_count(cpus=16, available=2 * budget + 1) == 2
    assert game_templates.worker_count(cpus=16, available=0) == 1
    # available=None means "read the machine", so the reading is injected: the
    # call used to read real free memory and fail on a machine with < 2 GB free.
    readings = []
    with monkeypatch.context() as patch:
        patch.setattr(game_templates, "available_memory_bytes", lambda: readings.pop())
        readings.append(None)  # memory cannot be read: cores alone decide
        assert game_templates.worker_count(cpus=16) == 4
        readings.append(budget - 1)  # under memory pressure: one worker, never none
        assert game_templates.worker_count(cpus=16) == 1
        readings.append(3 * budget)
        assert game_templates.worker_count(cpus=16) == 3
        assert not readings
    assert game_templates.worker_count() >= 1  # the real machine
    assert game_templates.available_memory_bytes() is None or game_templates.available_memory_bytes() > 0
    monkeypatch.setenv("TEDEDIT_TEMPLATES_WORKERS", "3")
    assert game_templates.worker_count(cpus=2, available=0) == 3


def test_spawn_options_keep_workers_quiet(monkeypatch):
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    monkeypatch.setenv("PYTHONPATH", "elsewhere")
    environment, flags = game_templates.spawn_options()
    package_parent = str(Path(game_templates.__file__).resolve().parents[1])
    assert environment["PYTHONPATH"].split(os.pathsep) == [package_parent, "elsewhere"]
    assert all(environment[key] == "1" for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"))
    if sys.platform == "win32":
        assert flags & subprocess.CREATE_NO_WINDOW and flags & subprocess.BELOW_NORMAL_PRIORITY_CLASS
    monkeypatch.setattr(sys, "frozen", True)
    environment, _flags = game_templates.spawn_options()
    assert environment["PYTHONPATH"] == "elsewhere"  # the frozen bundle imports itself


def test_entrypoint_dispatches_templates_worker(monkeypatch):
    from tededit import __main__ as gui
    calls = []
    monkeypatch.setattr(sys, "argv", ["TED-Edit", "--templates-worker"])
    monkeypatch.setattr(game_templates, "main", lambda: calls.append("worker") or 23)
    monkeypatch.setattr(gui, "main", lambda: pytest.fail("Worker mode started the GUI"))
    with pytest.raises(SystemExit) as exited:
        runpy.run_path(str(Path(__file__).resolve().parents[1] / "packaging/entrypoint.py"), run_name="__main__")
    assert exited.value.code == 23 and calls == ["worker"]


@pytest.mark.skipif(sys.platform != "win32", reason="Windowed Windows standard handles")
def test_windowed_worker_restores_streams(install, monkeypatch):
    # pythonw reproduces the missing streams of the windowed PyInstaller build.
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    if not pythonw.is_file():
        pytest.skip("pythonw.exe is not beside the interpreter")
    monkeypatch.setattr(game_templates, "worker_command", lambda: [
        str(pythonw), "-c", "import sys; sys.stdin = sys.stdout = sys.stderr = None\n"
        "from tededit.game_templates import main\nraise SystemExit(main())"])
    records, _stats = game_templates.build_in_subprocess(gamedata.GameData(install), NAMES, workers=1)
    assert records == game_templates.build(gamedata.GameData(install), NAMES)[0]
