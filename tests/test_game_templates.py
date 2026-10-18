"""Game template indexing, cache gates and placement integration."""

import json
import base64
import hashlib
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


def test_background_job_owns_gamedata(monkeypatch):
    pytest.importorskip("PySide6")
    from tededit.ui import background
    instances = []
    def make(root):
        instance = SimpleNamespace(root=root)
        instances.append(instance)
        return instance
    calls = []
    def load(data, names):
        calls.append((data, names))
        return {}
    monkeypatch.setattr(background, "GameData", make)
    monkeypatch.setattr(game_templates, "load_or_build", load)
    assert background.build_object_templates("root", NAMES) == {}
    assert background.build_object_templates("root", NAMES) == {}
    assert instances[0] is not instances[1]
    assert calls == [(instances[0], NAMES), (instances[1], NAMES)]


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
    window = MainWindow()
    doc = MapDocument.from_bytes(fx.land_map())
    window.show_document(doc)
    window.set_game_folder(tmp_path)
    window._task_finished(jobs[-1][0], (SimpleNamespace(root=tmp_path, list=lambda pattern: []), NAMES))
    key, operation = jobs[-1]
    assert key == ("templates", window._game_generation)
    assert window.progress.text() == "Building object templates…"
    window._task_finished(key, operation())
    assert roots == [tmp_path]
    assert window.template_provider.game == indexes
    assert "PROP_A (game)" in [window.placement_dock.types.itemText(i)
                               for i in range(window.placement_dock.types.count())]
    assert window.statusBar().currentMessage() == "Object templates ready: 2 land, 2 space"
    window.set_game_folder(tmp_path / "other")
    assert window.template_provider.game == {}
    window._task_finished(key, indexes)
    assert window.template_provider.game == {}
    window._task_finished(("templates", window._game_generation), RuntimeError("failed"))
    assert "Object templates unavailable" in window.statusBar().currentMessage()
    window.close()
