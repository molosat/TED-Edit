"""The budget readout's counts (Phase 8 X6, Decision 10), Qt-free."""

import json
import statistics
import time
from types import SimpleNamespace

import pytest

from tededit import budget
from tededit.object_layers import UserLayer
from editing_helpers import layered, object_map
from test_features import build_feature_map, settings_map  # noqa: F401


def lights_for(doc, per=2, missing=0):
    return {o.type_crc: per for o in doc.objects}, missing


def test_counts_and_text(settings_map):
    doc, *_ = build_feature_map(settings_map)
    n = len(doc.objects)
    result = budget.count(doc, lights_for(doc))
    assert result.text == f"{n} objects, 1 decals, 1 zones, 1 tracks, {2 * n} lights"
    six = object_map()
    assert budget.count(six, lights_for(six)).text == "6 objects, 0 decals, 0 zones, 0 tracks, 12 lights"
    assert budget.count(None, None).text == ""


def test_unknowns_never_zero():
    doc = object_map()
    doc.errors["zones"] = "bad"
    result = budget.count(doc, lights_for(doc))
    assert "? zones" in result.text and "0 zones" not in result.text
    assert "bad" in result.tooltip
    unloaded = budget.count(doc, None)
    assert "? lights" in unloaded.text and "the object models are not loaded" in unloaded.tooltip
    partial = budget.count(doc, ({doc.objects[0].type_crc: 1}, 2))
    assert "+ lights" in partial.text
    assert any(c.kind == "lights" and c.partial for c in partial.counts)


def test_space_map_leaves_out_what_it_lacks():
    doc = object_map("space")
    assert doc.zones is None
    text = budget.count(doc, lights_for(doc)).text
    assert "zones" not in text and "tracks" not in text and text.startswith("6 objects")


def test_over_reference_is_marked(monkeypatch):
    monkeypatch.setitem(budget.REFERENCE, "objects", 5)
    doc = object_map()
    result = budget.count(doc, lights_for(doc))
    assert result.text.startswith("6! objects")
    assert result.over == ("objects",)
    assert "Objects: 6 (largest shipped map: 5)" in result.tooltip
    assert budget.REFERENCE_NOTE in result.tooltip
    monkeypatch.setitem(budget.REFERENCE, "objects", None)
    assert "Objects: 6 (no reference)" in budget.count(doc, lights_for(doc)).tooltip


def test_measured_objects_and_the_load_advisory():
    """G5 (ruling, 2026-11-01; E7 measured on FoC land): the shipped
    maxima stay the references (lights 2,060); the objects row adds the
    measured load, and from 40,000 objects the tooltip warns of a slow load.
    The status text and its "!" are unchanged."""
    assert budget.REFERENCE["objects"] == 5957 and budget.REFERENCE["lights"] == 2060
    doc = object_map()
    result = budget.count(doc, lights_for(doc))
    lines = result.tooltip.split("\n")
    assert lines[0] == ("Objects: 6 (largest shipped map: 5,957); FoC land loaded and played at 96,000 objects "
                        "(measured, E7)")
    assert "Lights: 12 (largest shipped map: 2,060); FoC land loaded and played at 8,004 lights (measured, E7)" in lines
    assert budget.REFERENCE_NOTE == ("Each reference is the largest count in a shipped map, not a measured limit. "
                                     "FoC loaded and played maps far past every reference (measured, E7) and no "
                                     "limit was reached; EaW is THEORY")
    assert budget.SLOW_LOAD_NOTE not in result.tooltip
    assert budget.SLOW_LOAD_OBJECTS == 40000
    for value, slow in ((39999, False), (40000, True), (96000, True)):
        shown = budget.Budget((budget.Count("objects", value),))
        assert (budget.SLOW_LOAD_NOTE in shown.tooltip) is slow
        assert shown.text == f"{value:,}! objects"
    # Ruling (2026-11-01): the 40,000 threshold is an estimate between the measured 24,000 and 48,000.
    assert budget.SLOW_LOAD_NOTE == ("Load time: maps of 40,000 objects or more may load slowly. In testing a map "
                                     "loaded in about 11 s at 24,000 objects, 53 s at 48,000 and about 5 min at "
                                     "96,000 (FoC land, E7); 40,000 is an estimate between 24,000 and 48,000")
    lines = budget.Budget((budget.Count("objects", 48000),)).tooltip.split("\n")
    assert lines[1] == budget.SLOW_LOAD_NOTE         # right under the objects row
    # Review M5: FoC land facts; a space map shows neither.
    space = budget.count(object_map("space"), None)
    assert not space.land and "96,000" not in space.tooltip
    assert space.tooltip.split("\n")[0].endswith("; FoC space loaded and played at 16,000 objects (measured, E7)")
    assert budget.SLOW_LOAD_NOTE not in budget.Budget((budget.Count("objects", 48000),), land=False).tooltip


def test_session1_measured_kinds():
    """In-game session 1 (2026-11-02): each other land kind, and objects on
    space, loaded and played at one count with no failure: the tooltip gives
    that count per kind; the references and "!" are unchanged."""
    assert budget.REFERENCE == {"objects": 5957, "decals": 65, "zones": 183, "tracks": 231, "lights": 2060}
    shown = budget.Budget(tuple(budget.Count(k, 1) for k in ("decals", "zones", "tracks", "lights")))
    lines = shown.tooltip.split("\n")
    assert lines[0] == "Decals: 1 (largest shipped map: 65); FoC land loaded and played at 4,000 decals (measured, E7)"
    assert lines[1] == "AI zones: 1 (largest shipped map: 183); FoC land loaded and played at 784 AI zones (measured, E7)"
    assert lines[2] == "Tracks: 1 (largest shipped map: 231); FoC land loaded and played at 4,000 tracks (measured, E7)"
    assert lines[3] == ("Lights: 1 (largest shipped map: 2,060); FoC land loaded and played at 8,004 lights "
                        "(measured, E7)")
    space = budget.Budget((budget.Count("objects", 1), budget.Count("decals", 1)), land=False)
    assert "16,000 objects" in space.tooltip and "4,000 decals" not in space.tooltip
    assert budget.Budget((budget.Count("decals", 66),)).text == "66! decals"


def test_hidden_objects_are_counted():
    doc = object_map()
    before = budget.count(doc, None).text
    layered(doc, layers=(UserLayer("H", (11, 12), hidden=True),))
    after = budget.count(doc, None)
    assert after.text == before and after.text.startswith("6 objects")
    assert "Hidden objects are counted" in after.tooltip


def test_type_light_counts_never_blocks():
    from tededit.d3d.objects import ObjectAssetCache, ObjectType, _model_file, type_light_counts
    cache = ObjectAssetCache()
    cache._lock.acquire()
    try:
        start = time.perf_counter()
        assert type_light_counts(cache, "land", (1, 2)) == ({}, 2)
        assert time.perf_counter() - start < 0.5
    finally:
        cache._lock.release()
    cache.types[("land", 1)] = ObjectType(1, "LAMP", "lamp.alo")
    cache.models[_model_file("lamp.alo")] = SimpleNamespace(lights=(object(), object(), object()))
    cache.types[("land", 2)] = ObjectType(2, "MARKER", "")
    cache.types[("land", 3)] = None
    assert type_light_counts(cache, "land", (1, 2, 3, 4)) == ({1: 3, 2: 0}, 2)


def test_budget_scan_reads_maps(tmp_path, monkeypatch, capsys):
    from tededit.tools import budget_scan
    small, large = object_map(count=2), object_map(count=5)
    blobs = {"DATA/ART/MAPS/SMALL.TED": small.preview_bytes, "DATA/ART/MAPS/LARGE.TED": large.preview_bytes,
             "DATA/ART/MAPS/NOTES.TXT": b"x"}

    class FakeGame:
        def __init__(self, root, mods=()):
            self.root = root

        def list(self, *_glob):
            return list(blobs)

        def read(self, path):
            return blobs[path]
    monkeypatch.setattr(budget_scan, "GameData", FakeGame)
    before = sorted(p.name for p in tmp_path.iterdir())
    assert budget_scan.main(["--game", str(tmp_path)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["objects"] == {"value": 5, "map": "DATA/ART/MAPS/LARGE.TED"}
    assert out["maps"] == 2
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_cost_on_2000_objects():
    objects = tuple(SimpleNamespace(objectid=i, type_crc=i % 50, position=(0.0, 0.0, 0.0)) for i in range(2000))
    doc = SimpleNamespace(objects=objects, decals=(), zones=(), tracks=(), errors={}, kind="land")
    lights = ({i: 1 for i in range(50)}, 0)
    times = []
    for _ in range(5):
        start = time.perf_counter()
        budget.count(doc, lights)
        times.append(time.perf_counter() - start)
    assert statistics.median(times) <= 0.001


def bad_objects_map(kind="land"):
    """A map whose object list the kernel cannot read (errors["objects"])."""
    from tededit.document import MapDocument
    from test_document_save import fx
    raw = (fx.land_map(fx.chunk(0x44C, b"bad"), grid=fx.height_grid(16, 16)) if kind == "land"
           else fx.space_map(fx.chunk(0x44C, b"bad")))
    return MapDocument.from_bytes(raw)


@pytest.mark.parametrize("kind", ["land", "space"])
def test_unreadable_object_list_is_unknown(kind):
    """Adversarial 1: an unreadable object list is "?", never 0 objects or 0 lights."""
    doc = bad_objects_map(kind)
    assert "objects" in doc.errors
    shown = budget.count(doc, ({}, 0))
    assert shown.text.startswith("? objects") and "? lights" in shown.text
    assert "Objects: ?" in shown.tooltip
