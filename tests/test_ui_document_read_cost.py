"""Deterministic whole-map work budgets, using synthetic fixture bytes only."""

import pytest
from PySide6.QtCore import QEvent

from tededit import brushes, kernel
from tededit.brushes import Brush
from test_environments import environment_map, settings_map, fx  # noqa: F401
from test_ui_interface_switch import switch
from test_ui_shells import app, fake_3d, make_map, make_window, run_until  # noqa: F401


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
    assert switch(window, app, "legacy", workspace=0) == (True, "")
    measure("edit", lambda: brushes.raise_height(window.document, Brush(radius=55, strength=25), (60, 40)))
    assert window.document.dirty
    print(f"WHOLE_MAP_READS refreshes={refreshes}: {measured}")
    # Switching also validates captured widget values on scratch documents.
    # That fixed validation cost must not multiply with binder refreshes.
    for scenario, (encodes, parses) in {"open": (2, 4), "tool": (0, 0),
                                        "switch": (0, 9), "edit": (2, 3)}.items():
        assert measured[scenario]["encode"] <= encodes, measured
        assert measured[scenario]["parse"] <= parses, measured
