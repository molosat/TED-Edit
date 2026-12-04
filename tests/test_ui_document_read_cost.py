"""Deterministic whole-map work budgets, using synthetic fixture bytes only."""

from collections.abc import Callable

import pytest
from threading import Event, get_ident, main_thread
from time import perf_counter
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication

from tededit import brushes, kernel
from tededit.gamedata import GameData
from tededit.ui import main_window
from tededit.brushes import Brush
from test_environments import environment_map, settings_map, fx  # noqa: F401
from test_ui_interface_switch import switch
from test_ui_shells import app, fake_3d, make_map, make_window, run_until  # noqa: F401
from test_features import helper


@pytest.fixture
def dense_large_map(make_map, tmp_path):
    # Actual terrain samples and independently framed object records, rather
    # than opaque padding, exercise the kernel's real open work.
    _, raw = make_map(769, 769, lighting=True)
    records = b"".join(fx.modern_object_record(i + 1, 1234, (20, 20, 0), (0, 0, 0))
                       for i in range(1000))
    fmt = kernel.import_kernel_module("ted_format")
    tree = fmt.parse(raw)
    body = tree.find_all((("c", 1),))[0]
    body.body.children[:] = [node for node in body.body.children if node.type_id != 0x102]
    body.body.children.extend(fmt.parse(fx.chunk(0x102, fx.chunk(1, records))).roots)
    zones = helper("test_ted_hint_zones")
    payload = zones.zone(zones.properties(1234, "Synthetic"),
                         cells=[(x, y, 0) for y in range(128) for x in range(128)])
    body.body.children.extend(fmt.parse(fx.chunk(0x10B, payload)).roots)
    path = tmp_path / "dense-synthetic.ted"
    path.write_bytes(tree.to_bytes())
    return path


@pytest.mark.parametrize("catalog_ready", [False, True])
def test_configured_game_open_work(make_window, app, dense_large_map, tmp_path,
                                   monkeypatch, catalog_ready):
    root = tmp_path / "game"
    data_dir = root / "Data"
    data_dir.mkdir(parents=True)
    meg = kernel.import_kernel_module("meg_format")
    (data_dir / "Textures.meg").write_bytes(meg.build([
        (f"DATA/ART/TEXTURES/W_SYNTHETIC_{i}.DDS", b"fixture") for i in range(10000)]))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    settings = main_window.QSettings("tededit", "tededit")
    settings.setValue("gameFolder", str(root))
    settings.setValue("terrainRenderer", "Direct3D9")
    released = Event()
    if catalog_ready:
        released.set()
    original_index = main_window.index_install

    def index(*args, **kwargs):
        assert released.wait(20)
        return original_index(*args, **kwargs)

    monkeypatch.setattr(main_window, "index_install", index)
    window = make_window()
    try:
        if catalog_ready:
            run_until(app, lambda: window.game_data is not None)
        fmt = kernel.import_kernel_module("ted_format")
        counts = dict(parse=0, encode=0, archive_main=0, hints=0)
        parse, encode, archive = fmt._parse, fmt.TedFile.to_bytes, GameData._archive_index
        map_bytes: int = dense_large_map.stat().st_size
        hints = kernel.import_kernel_module("ted_hint_zones")
        parse_hints = hints.parse
        from tededit import features
        monkeypatch.setattr(features, "_zone_cache", [None, ()])   # a cold open, whatever ran before

        # Counted at _parse, which the Python and native readers share; only whole-map parses count.
        def counted_parse(data, grammar):
            if len(data) == map_bytes:
                counts["parse"] += 1
            return parse(data, grammar)

        def counted_encode(tree, **kwargs):
            counts["encode"] += 1
            return encode(tree, **kwargs)

        def counted_hints(*args, **kwargs):
            counts["hints"] += 1
            return parse_hints(*args, **kwargs)

        def counted_archive(data, path):
            if get_ident() == main_thread().ident and path not in data._archives:
                counts["archive_main"] += 1
            return archive(data, path)

        monkeypatch.setattr(fmt, "_parse", counted_parse)
        monkeypatch.setattr(fmt.TedFile, "to_bytes", counted_encode)
        monkeypatch.setattr(hints, "parse", counted_hints)
        monkeypatch.setattr(GameData, "_archive_index", counted_archive)
        start = perf_counter()
        assert window.open_map(dense_large_map)
        seconds = perf_counter() - start
        print(f"CONFIGURED_OPEN ready={catalog_ready} bytes={dense_large_map.stat().st_size} "
              f"seconds={seconds:.4f} counts={counts}")
        assert window.document.width == 769 and len(window.document.objects) == 1000
        assert not window.document.dirty
        assert len(window.document.zones[0].cells) == 128 * 128
        assert counts == dict(parse=1, encode=0, archive_main=0, hints=1)
    finally:
        released.set()
        run_until(app, lambda: not window._tasks)
    assert len(window.texture_catalog) == 10000
    assert window.document.texture_catalog is window.texture_catalog
    assert len(window.controllers.tracks.texture_names()) == 10000


def test_hidden_settings_build_on_show_and_follow_latest_document(make_window, app, environment_map):
    from tededit import fields
    from tededit.document import MapDocument
    doc, raw = environment_map
    window = make_window()
    dock = window.settings_dock
    dock.hide()
    window.show_document(doc)
    assert not dock.is_built and window.session.map_document is doc
    assert window.controllers.environment.environment_count() == (2, "")
    assert window.shell.validate_pending() is None
    replacement = MapDocument.from_bytes(raw)
    window.show_document(replacement)
    assert not dock.is_built and window.session.map_document is replacement
    assert doc.set_field("map.name", None, "Retired map")
    assert replacement.set_field("map.name", None, "Latest map")
    dock.show()
    app.processEvents()
    assert dock.is_built and dock.document is replacement
    assert set(dock.editors) == {spec.name for spec in fields.list_fields(replacement)}
    assert dock.editors["map.name"].line.text() == "Latest map"
    assert dock.refresh not in doc.callbacks and dock.refresh in replacement.callbacks
    dock.editors["map.name"].line.setText("Visible edit")
    dock.editors["map.name"].commit()
    assert fields.read_value(replacement, "map.name") == "Visible edit"
    assert replacement.undo()
    assert dock.editors["map.name"].line.text() == "Latest map"


@pytest.fixture(autouse=True)
def retire_test_windows(app):
    yield
    # The shared factory schedules deletion. Drain it before subsequent UI
    # tests synthesize pointer events in a different top-level window.
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.fixture
def large_map(make_map, tmp_path):
    _, raw = make_map(14, 14, lighting=True)
    fmt = kernel.import_kernel_module("ted_format")
    tree = fmt.parse(raw)
    env = tree.find_all((("c", 1), ("c", 0x100)))[0]
    span = env.src_span
    count = 257 * 257
    raw = fx.land_map(
        grid=fx.height_grid(257, 257, cells=[0] * count,
                            layers=fx.layer_list(fx.retail_like_names())),
        extra_terrain=fx.passability_chunk([1] * count)
        + raw[span.offset:span.offset + span.length]
        + fx.chunk(0x7FFF, b"\0" * (5 * 1024 * 1024)))
    path = tmp_path / "synthetic.ted"
    path.write_bytes(raw)
    return path


@pytest.mark.parametrize("refreshes", [1, 8])
def test_whole_map_reads_are_bounded(make_window, app, large_map, monkeypatch, refreshes):
    window = make_window()
    fmt = kernel.import_kernel_module("ted_format")
    counts = dict(encode=0, parse=0)
    encode, build = fmt._encode_chunk, fmt._build_node

    def counted_encode(node, path):
        # One full encode per root c:1, excluding recursive chunk calls.
        if path == (("c", 1),):
            counts["encode"] += 1
        return encode(node, path)

    def counted_build(*args, **kwargs):
        if args[6] == (("c", 1),):
            counts["parse"] += 1
        return build(*args, **kwargs)

    monkeypatch.setattr(fmt, "_encode_chunk", counted_encode)
    monkeypatch.setattr(fmt, "_build_node", counted_build)
    measured = {}

    def measure(name, operation):
        counts.update(encode=0, parse=0)
        operation()
        for _ in range(refreshes):
            window.binder.refresh()
            window.controllers.refresh()
        measured[name] = dict(counts)

    measure("open", lambda: window.open_map(large_map))
    assert window.document is not None and window.document.width == 257
    measure("tool", lambda: window.controllers.session_controller.set("tool", "Tracks", force=True))
    measure("switch", lambda: switch(window, app, "modern"))
    assert window.shell.name == "modern"
    assert switch(window, app, "legacy", workspace="2d") == (True, "")
    measure("edit", lambda: brushes.raise_height(window.document, Brush(radius=55, strength=25), (60, 40)))
    assert window.document.dirty
    print(f"WHOLE_MAP_READS refreshes={refreshes}: {measured}")
    # Switching also validates captured widget values on scratch documents.
    # That fixed validation cost must not multiply with binder refreshes.
    for scenario, (encodes, parses) in {"open": (2, 4), "tool": (0, 0),
                                        "switch": (0, 9), "edit": (2, 3)}.items():
        assert measured[scenario]["encode"] <= encodes, measured
        assert measured[scenario]["parse"] <= parses, measured


def test_idle_startup_imports_the_open_modules(
    make_window: Callable[..., main_window.MainWindow], app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first open paid ~40-50 ms importing the map modules; a new window
    imports them while idle, before any map opens."""
    calls: list[bool] = []
    monkeypatch.setattr(kernel, "prepare_open_modules", lambda: calls.append(True))
    window = make_window()
    run_until(app, lambda: bool(calls))
    assert window.document is None and calls == [True]
