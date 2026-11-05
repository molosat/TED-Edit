"""Interface reconstruction reuses the session's loaded catalogues."""

from pathlib import Path

import pytest
from PySide6.QtCore import QEvent, QTimer

from tededit import catalogue as catalogue_module, gamedata, kernel
from tededit.ui.d3d_view import D3DTerrainView
from tededit.ui import background, main_window
from test_cinematic_actors import FakeGameData
from test_ui_interface_switch import switch
from test_ui_shells import FakeTerrainView, app, fake_3d, make_map, make_window, settings_map, run_until  # noqa: F401


@pytest.fixture(autouse=True)
def retire_windows(app):
    yield
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_loaded_game_round_trip_does_no_xml_work(make_window, settings_map, app, monkeypatch, tmp_path):
    class AssetView(FakeTerrainView):
        raw_texture_slots = ()
        sky_request = D3DTerrainView.sky_request
        object_request = D3DTerrainView.object_request

        def raw_texture_names(self, model, document):
            return {}

    monkeypatch.setattr(main_window, "create_terrain_view", AssetView)
    data = FakeGameData({
        "DATA/XML/GAMEOBJECTFILES.XML": b"<Files><File>TYPES.XML</File></Files>",
        "DATA/XML/FACTIONFILES.XML": b"<Files/>",
        "DATA/XML/TYPES.XML": b'<Objects><Prop Name="SYNTHETIC"><Land_Model_Name>NONE</Land_Model_Name></Prop></Objects>',
        "DATA/XML/LANDPRIMARYSKYDOMES.XML": b'<Objects><LandPrimarySkydome Name="FIXTURE"><Land_Model_Name>NONE</Land_Model_Name></LandPrimarySkydome></Objects>',
    })
    data.root = Path("synthetic-game")
    data._cache_key = lambda: "synthetic"
    data.cache_ui_catalogs = lambda: None
    monkeypatch.setattr(gamedata, "_cache_dir", lambda: tmp_path / "cache")
    monkeypatch.setattr(background, "GameData", lambda *args, **kwargs: data)
    monkeypatch.setattr(catalogue_module, "GameData", lambda *args, **kwargs: data)   # build_xml_catalogue (M6)
    monkeypatch.setattr(gamedata, "GameData", lambda *args, **kwargs: data)
    monkeypatch.setattr(main_window, "build_object_templates", lambda *args, **kwargs: {})
    document, _ = settings_map
    # Match the independent settings fixture's stored type CRC.
    monkeypatch.setattr(gamedata, "type_crc", lambda name: document.objects[0].type_crc if name == "SYNTHETIC" else 0)
    window = make_window()
    # Deliver the normal names -> templates -> XML job chain synchronously.
    monkeypatch.setattr(window, "_start_task", lambda key, operation: window._task_finished(key, operation()))
    window.show_document(document)
    window.set_game_folder(data.root)
    window.view_host.show_workspace("3d")
    window.view_host.show_workspace("2d")
    assert window.template_provider.xml is not None
    provider, catalogue = window.template_provider, window.template_provider.xml
    actor_provider = window.controllers.cinematics.actor_provider
    choices = [window.placement_dock.types.itemText(i) for i in range(window.placement_dock.types.count())]
    parser = kernel.import_kernel_module("xml_tolerant")
    parse, locate = parser.parse_bytes, kernel.locate_kernel
    counts = dict(xml=0, locate=0)

    def counted_parse(*args, **kwargs):
        counts["xml"] += 1
        return parse(*args, **kwargs)

    def counted_locate():
        counts["locate"] += 1
        return locate()

    monkeypatch.setattr(parser, "parse_bytes", counted_parse)
    monkeypatch.setattr(kernel, "locate_kernel", counted_locate)
    for _ in range(2):
        assert switch(window, app, "modern") == (True, "")
        assert switch(window, app, "legacy", workspace="2d") == (True, "")
        window.binder.refresh()
        assert window.game_data is data
        assert window.template_provider is provider and provider.xml is catalogue
        assert window.controllers.cinematics.actor_provider is actor_provider
        assert window.objects_dock.table.item(0, 1).text() == "SYNTHETIC"
        assert [window.placement_dock.types.itemText(i) for i in range(window.placement_dock.types.count())] == choices
    print(f"SWITCH_READS: {counts}")
    assert counts["xml"] == 0, counts
    assert counts["locate"] <= 1, counts


@pytest.mark.parametrize("indexed", [False, True])
def test_discovered_install_switch_and_availability_do_no_game_io(
        make_window, make_map, app, monkeypatch, tmp_path, indexed):
    root = tmp_path / "game"
    (root / "Data").mkdir(parents=True)
    meg = kernel.import_kernel_module("meg_format")
    (root / "Data/Textures.meg").write_bytes(meg.build([
        ("DATA/ART/TEXTURES/W_FIXTURE.DDS", b"texture"),
    ]))
    jobs = {}
    monkeypatch.setattr(main_window, "find_game_roots", lambda: [root])
    monkeypatch.setattr(main_window.MainWindow, "_start_task",
                        lambda self, key, operation: jobs.update({key: operation}))
    window = make_window()
    assert window._game_root == root
    key = ("names", window._game_generation)
    result = jobs.pop(key)() if indexed else (gamedata.GameData(root), {})
    window._task_finished(key, result)
    doc, _ = make_map(14, 14, lighting=True)
    window.show_document(doc)
    window.controllers.session_controller.set("tool", "Raise")
    calls = dict(index=0, meg=0, definitions=0, walk=0, read=0)

    def forbidden(name):
        def call(*args, **kwargs):
            calls[name] += 1
            raise AssertionError(f"Switch/availability performed game-data {name}")
        return call

    monkeypatch.setattr(gamedata.GameData, "_archive_index", forbidden("index"))
    monkeypatch.setattr(gamedata.GameData, "read", forbidden("read"))
    monkeypatch.setattr(Path, "rglob", forbidden("walk"))
    monkeypatch.setattr(meg, "parse", forbidden("meg"))
    monkeypatch.setattr(kernel.import_kernel_module("ted_object_synth"), "load_definitions", forbidden("definitions"))
    from tededit import definitions
    monkeypatch.setattr(definitions, "_parse", forbidden("definitions"))
    imports = kernel._import_module.cache_info().misses
    for destination in ("modern", "legacy", "modern"):
        assert switch(window, app, destination) == (True, "")
        window._update_actions()
        window._update_object_actions()
        window.controllers.refresh()
        window.binder.refresh()
        for command_id, _ in window.controllers.registry.commands():
            window.controllers.registry.state(command_id)
        assert window.controllers.session_controller.choices("tool")
    assert calls == dict.fromkeys(calls, 0)
    assert kernel._import_module.cache_info().misses == imports
    assert window.texture_catalog == (frozenset({"w_fixture"}) if indexed else None)


@pytest.mark.parametrize("outcome", ["commit", "rollback"])
def test_background_delivery_waits_for_switch_outcome(
        make_window, make_map, app, fake_3d, monkeypatch, outcome):
    window = make_window()
    doc, _ = make_map(14, 14, lighting=True)
    window.show_document(doc)
    fake_3d.present_after_ms = 30
    if outcome == "rollback":
        fake_3d.fail_on_present = "injected presentation failure"
    delivered = []
    original = window._apply_task_result

    def apply(key, result):
        assert window.interface_switcher.pending is None
        delivered.append(key)
        original(key, result)

    monkeypatch.setattr(window, "_apply_task_result", apply)
    monkeypatch.setattr(window, "_start_task", lambda *args: None)
    keys = [("templates", window._game_generation), ("xml", window._game_generation)]

    def complete_jobs():
        assert window.interface_switcher.pending is not None
        assert not window._background_ready.is_set()
        window._task_finished(keys[0], {})
        window._task_finished(keys[1], RuntimeError("catalogue unavailable"))
        assert not delivered

    QTimer.singleShot(0, complete_jobs)
    ok, _message = switch(window, app, "modern")
    assert ok == (outcome == "commit")
    assert window._background_ready.is_set()
    assert not delivered
    run_until(app, lambda: len(delivered) == 2)
    assert delivered == keys
    assert not window._deferred_task_results


def test_an_installed_xml_catalogue_is_frozen_with_the_settled_heap(make_window, monkeypatch):
    """The catalogue holds every DATA/XML tree (about 500k objects on the
    retail game) for the session and usually arrives after the opening
    settle: it is retained (frozen), or every later full collection rescans
    it on the GUI thread. A failed load retains nothing."""
    from tededit import collector
    from tededit.templates import XmlCatalogue
    window = make_window()
    monkeypatch.setattr(window, "_start_task", lambda *args: None)
    monkeypatch.setattr(window, "_start_thumbnails", lambda catalogue: None)
    retained = []
    monkeypatch.setattr(collector, "retain", lambda: retained.append(window.template_provider.xml))
    key = ("xml", window._game_generation)
    window._task_finished(key, RuntimeError("catalogue unavailable"))
    window._deliver_task_results()
    assert retained == [] and window.template_provider.xml is None
    catalogue = XmlCatalogue({}, [], (), {"land": (), "space": ()})
    window._task_finished(key, catalogue)
    window._deliver_task_results()
    assert retained == [catalogue]     # installed first, then frozen with it


def test_deferred_game_results_drop_stale_generations_and_close(make_window, monkeypatch):
    window = make_window()
    monkeypatch.setattr(window, "_start_task", lambda *args: None)
    token = window._begin_shell_refresh()
    key = ("xml", window._game_generation)
    window._task_finished(key, object())
    window._end_shell_refresh(token)
    window.set_game_folder(None)
    window._deliver_task_results()
    assert window.template_provider.xml is None
    token = window._begin_shell_refresh()
    window._task_finished(("xml", window._game_generation), object())
    window._end_shell_refresh(token)
    window._detach_tasks()
    assert not window._deferred_task_results and not window._task_delivery_timer.isActive()
    window._task_finished(key, object())
    assert not window._deferred_task_results


def test_failed_deferred_install_does_not_lose_or_replay_catalogue(make_window, make_map, monkeypatch):
    from collections import Counter
    from tededit.templates import XmlCatalogue

    window = make_window()
    doc, _ = make_map(14, 14, lighting=True)
    window.show_document(doc)
    window.view_host.show_workspace("3d")
    texture_key = ("textures", window._game_generation, window._map_generation)
    catalog_key = ("xml", window._game_generation)
    window._textures_requested = texture_key
    catalogue = XmlCatalogue({}, [], (), {"land": (), "space": ()})
    attempts, reports = Counter(), []
    original = window._apply_task_result

    def apply(key, result):
        attempts[key] += 1
        original(key, result)

    def fail_install(_images):
        raise RuntimeError("injected texture installation failure")

    monkeypatch.setattr(window, "_apply_task_result", apply)
    monkeypatch.setattr(window.terrain_view, "set_textures", fail_install)
    window.statusBar().messageChanged.connect(reports.append)
    token = window._begin_shell_refresh()
    for key, result in ((texture_key, ({}, [])), (catalog_key, catalogue)):
        window._tasks[key] = object()
        window._task_finished(key, result)
        assert key not in window._tasks
    window._end_shell_refresh(token)
    window._deliver_task_results()
    assert window.template_provider.xml is catalogue
    assert attempts == {texture_key: 1, catalog_key: 1}
    assert any("injected texture installation failure" in report for report in reports)
    assert not window._deferred_task_results and window._shell_refresh_depth == 0
    window._deliver_task_results()
    assert attempts == {texture_key: 1, catalog_key: 1}


@pytest.mark.parametrize("busy", ["switch", "refresh"])
def test_queued_game_work_waits_for_switch_completion(make_window, make_map, app, fake_3d, busy):
    window = make_window()
    doc, _ = make_map(14, 14, lighting=True)
    window.show_document(doc)
    fake_3d.present_after_ms = 30
    ran = []
    key = ("probe", window._game_generation, window._map_generation)
    window._start_task(key, lambda: ran.append("probe"))
    if busy == "switch":
        assert window.interface_switcher.request("modern")
        assert window.interface_switcher.pending is not None
    else:
        token = window._begin_shell_refresh()
    window._start_queued_tasks()
    assert not ran and len(window._queued_tasks) == 1
    if busy == "switch":
        run_until(app, lambda: window.interface_switcher.pending is None)
    else:
        window._end_shell_refresh(token)
    run_until(app, lambda: not window._tasks)
    assert ran == ["probe"] and not window._queued_tasks
