"""Why is this cell blocked (X2): the blocker index, its query and the readout."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import math
import statistics
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt

from tededit import blockers, placement_tools
from tededit.blockers import Blocker
from tededit.document import MapDocument
from editing_helpers import app, fake_3d, make_map, make_window, seated_map  # noqa: F401
from test_ui_shaping import shape_window, shell  # noqa: F401

T = 123


@pytest.fixture
def blocker_map(seated_map):
    doc = seated_map
    doc.obstacle_footprint = lambda crc: (40.0, 40.0, -20.0, -20.0)
    doc.occupancy = lambda crc: ((20.0, 20.0, -10.0, -10.0), None)
    doc.shield_occupation = lambda crc: None
    return doc


def query(doc, ix, iy, generation=0):
    return blockers.blockers_at(doc, blockers.index_for(doc, generation), ix, iy)


def test_occupied_footprint_and_shield_kinds(blocker_map):
    doc = blocker_map
    found = query(doc, 16, 16)
    assert found[0] == Blocker("occupied", 11, T)
    assert Blocker("occupied", 12, T) in found
    assert all(b.kind != "footprint" for b in found if b.objectid in (11, 12))
    assert query(doc, 15, 15) == (Blocker("footprint", 11, T),)
    assert query(doc, 25, 25) == ()
    doc.shield_occupation = lambda crc: (60.0, 0x100)
    ring = placement_tools.shield_ring_cells(20.0, 20.0, 60.0)
    cell = next(c for c in sorted(ring) if 0 <= c[0] < 33 and 0 <= c[1] < 33
                and c not in doc.object_cells(13) and c not in doc._footprint_cells(T, (20.0, 20.0), 0.0))
    assert Blocker("shield", 13, T) in query(doc, *cell, generation=1)


def test_describe_formats_and_caps():
    items = (Blocker("occupied", 11, T), Blocker("footprint", 12, T), Blocker("shield", 13, T),
             Blocker("occupied", 14, T))
    assert blockers.describe(items, {T: "T"}) == " | blocked by T #11, T #12 (footprint), shield of T #13 +1 more"
    assert blockers.describe(items[:1], {}) == " | blocked by 0x0000007B #11"
    assert blockers.describe((), {T: "T"}) == ""


def test_unresolved_types_name_nothing(seated_map):
    doc = seated_map       # every hook answers None: no game data
    assert query(doc, 16, 16) == ()
    doc.obstacle_footprint = lambda crc: None
    doc.occupancy = lambda crc: None
    assert blockers.index_for(doc, 1).count == 0
    assert query(doc, 16, 16, 1) == ()


def test_index_cache_follows_objects_and_generation(blocker_map):
    doc = blocker_map
    first = blockers.index_for(doc, 0)
    assert blockers.index_for(doc, 0) is first
    assert blockers.index_for(doc, 1) is not first
    second = blockers.index_for(doc, 1)
    doc.objects = tuple(list(doc.objects))    # a new objects tuple, as an edit makes
    assert blockers.index_for(doc, 1) is not second


def test_readout_appends_after_the_fields(shape_window, seated_map, monkeypatch, shell):
    window = shape_window
    doc = window.document
    doc.obstacle_footprint = lambda crc: (40.0, 40.0, -20.0, -20.0)
    doc.occupancy = lambda crc: ((20.0, 20.0, -10.0, -10.0), None)
    window.update_readout(15, 15)
    settle_blockers(window)                  # the cursor at rest: the index is built
    window.update_readout(15, 15)
    text = window.statusBar().currentMessage()
    assert text.endswith(" | blocked by 0x0000007B #11 (footprint)"), text
    monkeypatch.setattr(window, "_readout_blockers", lambda ix, iy: "")
    window.update_readout(15, 15)
    plain = window.statusBar().currentMessage()
    assert text == plain + " | blocked by 0x0000007B #11 (footprint)"
    window.update_readout(25, 25)
    assert "blocked by" not in window.statusBar().currentMessage()


@pytest.mark.parametrize("shell", ["legacy"])
def test_readout_never_resolves_on_the_gui_thread(shape_window, seated_map, monkeypatch, shell):
    window = shape_window
    calls = []
    monkeypatch.setattr(window, "game_data", SimpleNamespace(root="game"))
    monkeypatch.setattr(window.template_provider, "xml", SimpleNamespace(definitions={}))

    def refuse(*args, **kwargs):
        raise AssertionError("a footprint resolved on the GUI thread")
    monkeypatch.setattr(placement_tools, "obstacle_footprint", refuse)
    monkeypatch.setattr(placement_tools, "occupancy", refuse)
    monkeypatch.setattr(window, "ensure_occupancy", lambda: calls.append(1) or False)
    window.update_readout(16, 16)
    settle_blockers(window)
    window.update_readout(16, 17)
    settle_blockers(window)
    assert "blocked by" not in window.statusBar().currentMessage()
    assert calls == [1]


class FakeDoc:
    kind = "land"

    def __init__(self, objects):
        self.objects = objects
        self._by_id = {o.objectid: o for o in objects}
        self.obstacle_footprint = lambda crc: (40.0, 60.0, -20.0, -30.0) if crc % 2 else None
        self.occupancy = lambda crc: ((20.0, 40.0, -10.0, -20.0), None) if crc % 3 else None
        self.shield_occupation = lambda crc: (80.0, 0x100) if crc == 7 else None

    def object(self, objectid):
        return self._by_id[objectid]

    object_cells = MapDocument.object_cells
    _own_cells = MapDocument._own_cells
    _footprint_cells = MapDocument._footprint_cells
    known_footprint = MapDocument.known_footprint
    footprint_state = MapDocument.footprint_state


def test_blocker_query_cost():
    rng = np.random.default_rng(2)
    objects = tuple(SimpleNamespace(objectid=100 + i, type_crc=int(rng.integers(1, 30)),
                                    position=(float(x), float(y), 0.0), rotation=(0.0, 0.0, float(h)))
                    for i, (x, y, h) in enumerate(zip(rng.uniform(0, 5120, 2000), rng.uniform(0, 5120, 2000),
                                                      rng.uniform(0, 360, 2000))))
    doc = FakeDoc(objects)
    builds = []
    for generation in range(5):
        start = time.perf_counter()
        index = blockers.index_for(doc, generation)
        builds.append(time.perf_counter() - start)
    assert index.count > 1000
    cells = rng.integers(0, 257, (200, 2))
    for ix, iy in cells[:20]:
        blockers.blockers_at(doc, index, int(ix), int(iy))      # the per-object memos, once
    times = []
    found = 0
    for ix, iy in cells:
        start = time.perf_counter()
        found += len(blockers.blockers_at(doc, index, int(ix), int(iy)))
        times.append(time.perf_counter() - start)
    assert statistics.median(times) <= 0.5e-3, statistics.median(times)
    assert statistics.median(builds) <= 20e-3, builds


@pytest.mark.parametrize("shell", ["legacy"])
def test_readout_rebuilds_when_the_catalogue_arrives(shape_window, seated_map, monkeypatch, shell):
    """Hovering between game data and the XML catalogue's arrival builds an
    index with no reach (nothing resolvable yet); the catalogue's arrival
    must rebuild it and start resolving, without waiting for an object edit."""
    window = shape_window
    calls = []
    monkeypatch.setattr(window, "game_data", SimpleNamespace(root="game"))
    monkeypatch.setattr(window.template_provider, "xml", None)
    monkeypatch.setattr(window, "ensure_occupancy", lambda: calls.append(1) or False)
    window.update_readout(16, 16)
    settle_blockers(window)
    window.update_readout(16, 17)
    settle_blockers(window)
    assert calls == [1]
    monkeypatch.setattr(window.template_provider, "xml", SimpleNamespace(definitions={}, factions=()))
    window.update_readout(16, 16)
    settle_blockers(window)
    assert calls == [1, 1]


def settle_blockers(window):
    """The idle build the readout asks for (the cursor at rest)."""
    timer = window._blocker_timer
    if timer.isActive():
        timer.stop()
        timer.timeout.emit()


def test_a_readout_never_builds_the_index(shape_window, seated_map, monkeypatch, shell):
    """A cursor move only queries a built index: the build (about 7 ms over
    2000 objects on the real map) runs from an idle timer once the cursor
    rests, never inside a move or a drag (the cinematic key-drag gate)."""
    window = shape_window
    doc = window.document
    doc.obstacle_footprint = lambda crc: (40.0, 40.0, -20.0, -20.0)
    doc.occupancy = lambda crc: ((20.0, 20.0, -10.0, -10.0), None)
    builds = []
    real = blockers.BlockerIndex.__init__
    monkeypatch.setattr(blockers.BlockerIndex, "__init__",
                        lambda self, document: builds.append(1) or real(self, document))
    window.update_readout(15, 15)
    assert builds == [] and window._blocker_timer.isActive()
    assert "blocked by" not in window.statusBar().currentMessage()
    settle_blockers(window)
    assert builds == [1]
    window.update_readout(15, 15)
    assert window.statusBar().currentMessage().endswith(" | blocked by 0x0000007B #11 (footprint)")
    assert builds == [1]


def test_no_blocker_work_while_a_button_is_held(shape_window, seated_map, monkeypatch, shell):
    """During a drag (any mouse button held) the readout neither queries nor
    schedules the blocker index; an idle build waits for the release."""
    from tededit.ui import main_window
    window = shape_window
    doc = window.document
    doc.obstacle_footprint = lambda crc: (40.0, 40.0, -20.0, -20.0)
    doc.occupancy = lambda crc: ((20.0, 20.0, -10.0, -10.0), None)
    window.update_readout(15, 15)
    settle_blockers(window)
    held = []
    monkeypatch.setattr(main_window.QApplication, "mouseButtons", staticmethod(lambda: held[-1] if held else Qt.NoButton))
    monkeypatch.setattr(blockers, "blockers_at", lambda *args: pytest.fail("queried during a drag"))
    held.append(Qt.LeftButton)
    window.update_readout(15, 15)
    assert "blocked by" not in window.statusBar().currentMessage()
    doc.objects = tuple(list(doc.objects))        # an edit: the index is stale
    window.update_readout(15, 16)
    assert not window._blocker_timer.isActive()


def forget_blockers_module(monkeypatch):
    import sys
    import tededit
    monkeypatch.delitem(sys.modules, "tededit.blockers")
    monkeypatch.delattr(tededit, "blockers")
    return sys.modules


def test_a_drag_never_imports_the_blocker_module(shape_window, seated_map, monkeypatch, shell):
    """The module's first import (its compile and dataclasses, ~3 ms) must
    not land in a drag's first move: a held button returns before it."""
    from tededit.ui import main_window
    window = shape_window
    modules = forget_blockers_module(monkeypatch)
    monkeypatch.setattr(main_window.QApplication, "mouseButtons", staticmethod(lambda: Qt.LeftButton))
    window.update_readout(15, 15)
    assert "tededit.blockers" not in modules


def test_showing_a_land_map_warms_the_blocker_module(make_window, seated_map, monkeypatch, app):
    """Imported while idle after a land map is shown, so the first hover
    does not pay it either."""
    window = make_window()
    modules = forget_blockers_module(monkeypatch)
    window.show_document(seated_map)
    app.processEvents()
    assert "tededit.blockers" in modules


@pytest.fixture
def land_map(tmp_path):
    """A known obstacle (#11, type T) beside one whose footprint failed to
    resolve but whose shield reads (#21, type U)."""
    from editing_helpers import fx, make_editable_map
    return make_editable_map(tmp_path, np.zeros((33, 33), dtype=np.int16), objects=(
        fx.modern_object_record(11, T, (320, 320, 0), (0, 0, 0)),
        fx.modern_object_record(21, U, (380, 320, 0), (0, 0, 0))))


U = 456


def test_mixed_known_and_unknown_through_the_readout(shape_window, land_map, shell):
    """the readout is a read-only query, so a failed
    footprint never raises the edits' refusal there. The known obstacle
    still blocks, the unknown one is named as unknown (neither clear nor
    blocked), and its readable shield still answers."""
    window = shape_window
    doc = window.document
    failed = placement_tools.Unresolved("Wall", "W_WALL.ALO not found")
    doc.obstacle_footprint = lambda crc: (40.0, 40.0, -20.0, -20.0) if crc == T else failed
    doc.occupancy = lambda crc: None
    doc.shield_occupation = lambda crc: (60.0, 0x100) if crc == U else None
    window.update_readout(15, 15)
    settle_blockers(window)
    window.update_readout(15, 15)
    text = window.statusBar().currentMessage()
    assert text.endswith(" | blocked by 0x0000007B #11 (footprint); footprint unknown: 0x000001C8 #21"), text
    ring = placement_tools.shield_ring_cells(380.0, 320.0, 60.0)
    cell = next(c for c in sorted(ring) if c not in doc._footprint_cells(T, (320.0, 320.0, 0.0), 0.0))
    window.update_readout(*cell)
    text = window.statusBar().currentMessage()
    assert "shield of 0x000001C8 #21" in text and "footprint unknown: 0x000001C8 #21" in text, text
    # Far from both: nothing named.
    window.update_readout(2, 2)
    assert "blocked by" not in window.statusBar().currentMessage()
    assert "unknown" not in window.statusBar().currentMessage()


def test_read_only_modules_never_reach_the_refusing_accessor():
    """Structural: the refusing known_footprint, and the
    document calls that go through it, belong to edits. The read-only
    queries (readouts, analysis layers, lint, the CLI) read footprint_state."""
    import re
    from pathlib import Path
    root = Path(blockers.__file__).parent
    refusing = re.compile(r"\.(known_footprint|_footprint_cells|obstacle_cells|placement_positions)\(")
    read_only = ["blockers.py", "footprints.py", "openness.py", "lint.py", "balance.py", "symmetry_check.py",
                 "cli.py", "preview.py", "controllers/overlays.py", "d3d/overlays.py"]
    for name in read_only:
        source = (root / name).read_text(encoding="utf-8")
        assert not refusing.search(source), (name, refusing.search(source).group(0))
