"""Interface reconstruction reuses the session's loaded catalogues."""

from pathlib import Path

import pytest
from PySide6.QtCore import QEvent

from tededit import gamedata, kernel
from tededit.ui.d3d_view import D3DTerrainView
from tededit.ui import background, main_window
from test_cinematic_actors import FakeGameData
from test_ui_interface_switch import switch
from test_ui_shells import FakeTerrainView, app, fake_3d, make_map, make_window, settings_map  # noqa: F401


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
    monkeypatch.setattr(gamedata, "_cache_dir", lambda: tmp_path / "cache")
    monkeypatch.setattr(background, "GameData", lambda *args, **kwargs: data)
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
    window.tabs.setCurrentIndex(1)
    window.tabs.setCurrentIndex(0)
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
        assert switch(window, app, "legacy", workspace=0) == (True, "")
        window.binder.refresh()
        assert window.game_data is data
        assert window.template_provider is provider and provider.xml is catalogue
        assert window.controllers.cinematics.actor_provider is actor_provider
        assert window.objects_dock.table.item(0, 1).text() == "SYNTHETIC"
        assert [window.placement_dock.types.itemText(i) for i in range(window.placement_dock.types.count())] == choices
    print(f"SWITCH_READS: {counts}")
    assert counts["xml"] == 0, counts
    assert counts["locate"] <= 1, counts
