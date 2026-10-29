"""A region of another map imported into this one (Phase 8 M7, verification criteria):
the plan (Qt-free) and the one-entry commit, then the controller's steps."""

import hashlib
import os
from dataclasses import replace

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")

from tededit import kernel, region_import
from tededit.document import IMPORT_REGION, MapDocument
from tededit.masking import MASK_OFF
from tededit.object_layers import Group, UserLayer
from tededit.region_import import RegionOptions, RegionRefused
from tededit.sidecar import ProtectRegion, Sidecar
from editing_helpers import app, fake_provider, fx, layered, selected_record  # noqa: F401
from transfer_helpers import Host, collect, digest, drain, make_hub, run, state

crc = kernel.import_kernel_module("crc").eaw_crc32
NAMES = {crc("PROP_A"): "PROP_A", crc("PROP_B"): "PROP_B"}
SIZE = 33
SCALE = 25 / 512
CHANGED = "The map changed while the import was prepared; import again"
NO_FILTERS = {"heights": MASK_OFF, "layers": MASK_OFF, "passability": MASK_OFF}


def layer_list(names, lock=None):
    """A layer list whose slots carry the 0x13 normal mini as well (the
    kernel names a slot only when it is present; Q1)."""
    children = []
    for index, name in enumerate(names):
        minis = fx.mini(0x0C, name.encode("ascii") + b"\0")
        minis += fx.mini(0x13, (name + "_B" if name else "").encode("ascii") + b"\0")
        if lock is not None:
            minis += fx.mini(0x0D, bytes((lock[index],)))
        children.append(fx.chunk(fx.LAYER_ID, minis))
    return fx.chunk(0x02, b"".join(children), container_bit=True)


def names_with(*pairs, fill=""):
    names = [fill] * 64
    for index, name in pairs:
        names[index] = name
    return names


def region_map(path, *, heights=0, layers=None, names=None, codes=None, objects=(), lock=None):
    """A saved SIZE-square land map at ``path``: ``heights`` raw (a scalar or
    a plane), ``layers`` slots, ``codes`` passability (a plane, row-major)."""
    h = (np.full((SIZE, SIZE), heights, dtype=np.int16) if np.isscalar(heights)
         else np.asarray(heights, dtype=np.int16))
    slots = np.zeros((SIZE, SIZE), dtype=np.uint8) if layers is None else np.asarray(layers, dtype=np.uint8)
    cells = ((h.astype(np.int64) & 0xffff) | (slots.astype(np.int64) << 16)).ravel().tolist()
    names = names_with((0, "L00")) if names is None else names
    plane = np.ones((SIZE, SIZE), dtype=np.int64) if codes is None else np.asarray(codes, dtype=np.int64)
    storage = plane.T.ravel().tolist()        # the c:10A storage order: ix * height + iy
    raw = fx.land_map(*objects, grid=fx.height_grid(SIZE, SIZE, cells=cells, layers=layer_list(names, lock)),
                      extra_terrain=fx.passability_chunk(storage))
    path.write_bytes(raw)
    return MapDocument(path)


def record(oid, name, x, y, z, owner=1):
    type_crc = crc(name) if not name.startswith("0x") else int(name, 16)
    return selected_record(oid, type_crc, (x, y, z), (3.0, 4.0, 15.0), owner)


def source_of(path):
    return region_import.read_source(path, NAMES)


def target_of(doc, locked=()):
    return region_import.target_snapshot(doc, frozenset(locked))


def options(**changes):
    values = dict(source_rect=(4, 4, 8, 8), target=(10, 10))
    values.update(changes)
    return RegionOptions(**values)


# -- the plan ------------------------------------------------------------------

def test_slots_by_name_and_free_slot(tmp_path):
    layers = np.zeros((SIZE, SIZE), dtype=np.uint8)
    layers[:, 8:] = 1
    source = source_of(region_map(tmp_path / "s.ted", layers=layers, names=names_with((0, "A"), (1, "B"))).path)
    names = names_with((0, "L00"), (1, "L01"), (2, "L02"), (3, "b"), (4, "L04"))
    target = region_map(tmp_path / "t.ted", names=names)
    plan = region_import.plan_region(source, target_of(target), options())
    assert plan.names_added == ((5, "A"),)
    assert set(np.unique(plan.layers)) == {3, 5}
    assert np.array_equal(plan.layers == 3, source.layers[4:12, 4:12] == 1)
    # A locked free slot is passed over, and so is an unnamed slot in use.
    plan = region_import.plan_region(source, target_of(target, locked=(5,)), options())
    assert plan.names_added == ((6, "A"),)
    used = np.zeros((SIZE, SIZE), dtype=np.uint8)
    used[0, 0] = 5
    busy = region_map(tmp_path / "busy.ted", layers=used, names=names)
    assert region_import.plan_region(source, target_of(busy), options()).names_added == ((6, "A"),)
    # No free slot: refused, naming the texture that does not fit.
    full = region_map(tmp_path / "full.ted", names=names_with((3, "B"), fill="X"))
    with pytest.raises(RegionRefused, match="A"):
        region_import.plan_region(source, target_of(full), options())
    # A used source slot without a name.
    layers[5, 5] = 2
    bad = source_of(region_map(tmp_path / "u.ted", layers=layers, names=names_with((0, "A"), (1, "B"))).path)
    with pytest.raises(RegionRefused, match="no texture name"):
        region_import.plan_region(bad, target_of(target), options())
    # A locked target slot the import would write.
    with pytest.raises(RegionRefused, match="locked"):
        region_import.plan_region(source, target_of(target, locked=(3,)), options())
    # Textures not asked for: nothing about slots is judged.
    plan = region_import.plan_region(bad, target_of(target, locked=(3,)), options(textures=False))
    assert plan.layers is None and plan.names_added == ()


def test_source_slots_with_one_name_share_one_target_slot(tmp_path):
    """Two source slots named alike (case aside) take one free target slot."""
    layers = np.zeros((SIZE, SIZE), dtype=np.uint8)
    layers[:, 8:] = 1
    source = source_of(region_map(tmp_path / "s.ted", layers=layers, names=names_with((0, "A"), (1, "a"))).path)
    target = region_map(tmp_path / "t.ted", names=names_with((5, ""), fill="X"))
    plan = region_import.plan_region(source, target_of(target), options())
    assert plan.names_added == ((5, "A"),)
    assert set(np.unique(plan.layers)) == {5}


def test_unknown_code_refused(tmp_path):
    codes = np.ones((SIZE, SIZE), dtype=np.int64)
    codes[6, 6] = 0x7777
    source = source_of(region_map(tmp_path / "s.ted", codes=codes).path)
    target = region_map(tmp_path / "t.ted")
    assert 0x7777 not in target.known_codes
    with pytest.raises(RegionRefused, match="0x7777"):
        region_import.plan_region(source, target_of(target), options())
    plan = region_import.plan_region(source, target_of(target), options(passability=False))
    assert plan.passability is None


def test_seam_offset(tmp_path):
    source = source_of(region_map(tmp_path / "s.ted", heights=1024).path)
    target = target_of(region_map(tmp_path / "t.ted", heights=2048))
    assert np.all(region_import.plan_region(source, target, options()).heights == 2048)
    assert np.all(region_import.plan_region(source, target, options(seam="None")).heights == 1024)
    heights = np.full((SIZE, SIZE), -30000, dtype=np.int16)
    heights[6:10, 6:10] = 30000
    steep = source_of(region_map(tmp_path / "steep.ted", heights=heights).path)
    high = target_of(region_map(tmp_path / "high.ted", heights=30000))
    with pytest.raises(RegionRefused, match="16-bit"):
        region_import.plan_region(steep, high, options())


def test_the_rectangle_is_inclusive(tmp_path):
    objects = [record(11, "PROP_A", 80.0, 80.0, 0.0), record(12, "PROP_A", 220.0, 220.0, 0.0),
               record(13, "PROP_A", 220.0, 240.0, 0.0), record(14, "PROP_A", 79.0, 100.0, 0.0)]
    source = source_of(region_map(tmp_path / "s.ted", objects=objects).path)
    plan = region_import.plan_region(source, target_of(region_map(tmp_path / "t.ted")), options())
    assert [(o.source_id, o.x, o.y) for o in plan.objects] == [(11, 200.0, 200.0), (12, 340.0, 340.0)]


@pytest.mark.parametrize("rect, origin", [
    ((30, 0, 8, 8), (0, 0)), ((-1, 0, 8, 8), (0, 0)), ((0, 0, 8, 8), (30, 30)), ((0, 0, 8, 8), (-2, 0)),
    ((0, 0, 1, 8), (0, 0)), ((0, 0, 8, 1), (0, 0)), ((0, 0, 34, 34), (0, 0))])
def test_rectangles_inside_both_grids(tmp_path, rect, origin):
    source = source_of(region_map(tmp_path / "s.ted").path)
    target = target_of(region_map(tmp_path / "t.ted"))
    with pytest.raises(RegionRefused):
        region_import.plan_region(source, target, options(source_rect=rect, target=origin))


def test_unreadable_source_disables_parts(tmp_path):
    source = source_of(region_map(tmp_path / "s.ted").path)
    target = target_of(region_map(tmp_path / "t.ted"))
    assert region_import.parts(source, target) == dict.fromkeys(region_import.PARTS, "")
    broken = replace(source, errors={**source.errors, "passability": "damaged"}, passability=None)
    reasons = region_import.parts(broken, target)
    assert reasons["passability"] and not reasons["heights"] and not reasons["textures"]
    with pytest.raises(RegionRefused, match="assability"):
        region_import.plan_region(broken, target, options())
    region_import.plan_region(broken, target, options(passability=False))
    no_heights = replace(source, errors={**source.errors, "height": "damaged"}, heights=None)
    reasons = region_import.parts(no_heights, target)
    assert reasons["heights"] and reasons["objects"]
    raw = fx.land_map(grid=fx.height_grid(SIZE, SIZE, layers=layer_list(names_with((0, "L00")))), kind=99,
                      extra_terrain=fx.passability_chunk([1] * SIZE * SIZE))
    (tmp_path / "header.ted").write_bytes(raw)
    with pytest.raises(RegionRefused, match="frame"):
        source_of(tmp_path / "header.ted")
    (tmp_path / "space.ted").write_bytes(fx.space_map())
    with pytest.raises(RegionRefused, match="land maps only"):
        source_of(tmp_path / "space.ted")


# -- the commit ----------------------------------------------------------------

def _import(doc, source, opts=None, filters=None):
    plan = region_import.plan_region(source, target_of(doc), opts or options())
    return doc.import_region(plan, filters=filters or NO_FILTERS), plan


def _full_source(tmp_path, name="s.ted", heights=1024):
    layers = np.zeros((SIZE, SIZE), dtype=np.uint8)
    layers[:, 8:] = 1
    codes = np.ones((SIZE, SIZE), dtype=np.int64)
    known = sorted(kernel.known_passability_codes())
    codes[:, 6:] = [c for c in known if c != 1][0]
    objects = [record(11, "PROP_A", 100.0, 100.0, 1024 * SCALE + 7.0),
               record(12, "PROP_B", 140.0, 160.0, 1024 * SCALE + 2.0, owner=3),
               record(13, "PROP_A", 400.0, 400.0, 0.0)]           # outside the rectangle
    return region_map(tmp_path / name, heights=heights, layers=layers, codes=codes, objects=objects,
                      names=names_with((0, "A"), (1, "B")))


def test_one_entry_and_undo(tmp_path):
    source = source_of(_full_source(tmp_path).path)
    doc = region_map(tmp_path / "t.ted", heights=2048, objects=[record(11, "PROP_A", 300.0, 300.0, 100.0)])
    before = digest(doc)
    result, plan = _import(doc, source, options(seam="None"))
    assert doc.history.labels == (IMPORT_REGION,)
    assert np.all(doc.heights[10:18, 10:18] == 1024)
    assert np.array_equal(doc.layers[10:18, 10:18], plan.layers)
    assert np.array_equal(doc.passability[10:18, 10:18], source.passability[4:12, 4:12])
    assert len(result.ids) == 2 and result.names_added == ((1, "A"), (2, "B"))
    assert doc.layer_names[1:3] == ("A", "B")
    doc.undo()
    assert digest(doc) == before and doc.layer_names[1] == ""


def test_new_ids_never_collide_or_inherit(tmp_path):
    source_doc = _full_source(tmp_path)
    source = source_of(source_doc.path)
    doc = region_map(tmp_path / "t.ted", heights=2048,
                     objects=[record(oid, "PROP_B", 20.0 * oid, 500.0, 100.0) for oid in (11, 12, 13)])
    layered(doc, groups=(Group("G", (13,)),), layers=(UserLayer("Locked", (13,), locked=True),))
    sidecar = doc.sidecar
    result, _plan = _import(doc, source)
    assert min(result.ids) > 13
    members = {oid for item in (*doc.sidecar.groups, *doc.sidecar.layers) for oid in item.members}
    assert members == {13} and doc.sidecar.groups == sidecar.groups and doc.sidecar.layers == sidecar.layers
    for new, old in zip(result.ids, (11, 12)):
        assert doc.object(new).type_crc == source_doc.object(old).type_crc
        assert doc.carried_values(new) == source_doc.carried_values(old)
        assert doc.object(new).rotation == source_doc.object(old).rotation


def test_objects_keep_their_height_above_ground(tmp_path):
    source = source_of(_full_source(tmp_path).path)
    doc = region_map(tmp_path / "t.ted", heights=2048)
    result, _plan = _import(doc, source)                 # "Match the border": the region lands at 100
    first, second = (doc.object(oid).position for oid in result.ids)
    assert first[:2] == (100.0 + 120.0, 100.0 + 120.0)
    assert first[2] == pytest.approx(2048 * SCALE + 7.0, abs=1e-3)
    assert second[2] == pytest.approx(2048 * SCALE + 2.0, abs=1e-3)


def test_existing_locked_and_hidden_objects_kept_and_reseated(tmp_path):
    source = source_of(region_map(tmp_path / "s.ted", heights=1024).path)
    doc = region_map(tmp_path / "t.ted", heights=0, objects=[record(11, "PROP_A", 260.0, 260.0, 3.0)])
    layered(doc, layers=(UserLayer("Locked", (11,), locked=True), UserLayer("Hidden", (11,), hidden=True)))
    layers = doc.sidecar.layers
    result, _plan = _import(doc, source, options(seam="None"))
    assert doc.object(11).position[2] == pytest.approx(1024 * SCALE + 3.0, abs=1e-3)
    assert doc.sidecar.layers == layers and result.reseated == 1


def test_planes_honour_protect_and_family_masks(tmp_path):
    source = source_of(_full_source(tmp_path).path)
    doc = region_map(tmp_path / "t.ted", heights=2048)
    doc.set_sidecar(Sidecar((ProtectRegion("P", ((190.0, 190.0), (270.0, 190.0), (270.0, 270.0),
                                                   (190.0, 270.0))),)), label="Protect region")
    protected = doc.protected.copy()
    old = {name: getattr(doc, name).copy() for name in ("heights", "layers", "passability")}
    _import(doc, source, options(seam="None"))
    for name, plane in old.items():
        assert np.array_equal(getattr(doc, name)[protected], plane[protected]), name
    window = np.zeros(protected.shape, dtype=bool)
    window[10:18, 10:18] = True
    assert np.any(doc.heights[window & ~protected] != old["heights"][window & ~protected])
    for family in ("heights", "layers", "passability"):
        doc = region_map(tmp_path / f"{family}.ted", heights=2048)
        old = {name: getattr(doc, name).copy() for name in ("heights", "layers", "passability")}
        filters = dict(NO_FILTERS, **{family: replace(MASK_OFF, height_max=1.0)})   # refuses every vertex
        _import(doc, source, options(seam="None"), filters)
        for name, plane in old.items():
            kept = np.array_equal(getattr(doc, name), plane)
            assert kept == (name == family), (family, name)


def test_stale_plan_and_mid_group_failure(tmp_path, monkeypatch):
    source = source_of(_full_source(tmp_path).path)
    doc = region_map(tmp_path / "t.ted", heights=2048)
    plan = region_import.plan_region(source, target_of(doc), options())
    doc.apply_shape(slice(0, 2), slice(0, 2), np.ones((2, 2), dtype=np.int16), label="Edit")
    before = state(doc)
    calls = []
    for name in ("stage_operations", "stage_object_operations"):
        real = getattr(kernel, name)
        monkeypatch.setattr(kernel, name, lambda *a, real=real, **k: calls.append(1) or real(*a, **k))
    with pytest.raises(kernel.WriteRefusal) as caught:
        doc.import_region(plan, filters=NO_FILTERS)
    assert caught.value.error_class == "stale-plan" and calls == [] and state(doc) == before
    monkeypatch.undo()
    plan = region_import.plan_region(source, target_of(doc), options())
    names = doc.layer_names
    planes = {name: getattr(doc, name).copy() for name in ("heights", "layers", "passability")}

    def fail(operations, label):
        raise kernel.WriteRefusal("synthetic", "clone refused")
    monkeypatch.setattr(doc, "_apply_objects", fail)
    with pytest.raises(kernel.WriteRefusal):
        doc.import_region(plan, filters=NO_FILTERS)
    assert state(doc) == before and doc.layer_names == names
    for name, plane in planes.items():
        assert np.array_equal(getattr(doc, name), plane)


def test_naming_needs_the_normal_mini(tmp_path):
    """Q1 pinned: without a texture catalogue the kernel names a slot whose
    chunk holds the 0x13 mini (above); a slot without it refuses, and the
    whole import is cancelled."""
    source = source_of(_full_source(tmp_path).path)
    raw = fx.land_map(grid=fx.height_grid(SIZE, SIZE, layers=fx.layer_list(names_with((0, "L00")))),
                      extra_terrain=fx.passability_chunk([1] * SIZE * SIZE))
    doc = MapDocument.from_bytes(raw, tmp_path / "bare.ted")       # no 0x13 mini in any slot
    before = state(doc)
    plan = region_import.plan_region(source, target_of(doc), options())
    assert plan.names_added == ((1, "A"), (2, "B"))
    with pytest.raises(Exception, match="0x13"):
        doc.import_region(plan, filters=NO_FILTERS)
    assert state(doc) == before and doc.layer_names[1] == ""


# -- the controller ------------------------------------------------------------

def _hub(doc, host=None):
    hub = make_hub(doc, host)
    hub.objects.provider = fake_provider(doc)
    return hub


def start(hub, host, path, opts):
    host.answers["region"] = [opts]
    hub.prompts.paths.append(str(path))
    return hub.transfer.import_region()


def test_skipped_objects_prompt(tmp_path, app):
    objects = [record(11, "PROP_A", 100.0, 100.0, 0.0), record(12, "0x12345678", 120.0, 120.0, 0.0)]
    source = region_map(tmp_path / "s.ted", objects=objects)
    doc = region_map(tmp_path / "t.ted")
    host = Host()
    hub = _hub(doc, host)
    before = state(doc)
    hub.prompts.answers.append("Cancel")
    start(hub, host, source.path, options())
    drain(host)
    kind, title, text = hub.prompts.asked[-1]
    assert kind == "ask" and "0x12345678" in text and state(doc) == before
    start(hub, host, source.path, options())          # no answer: the default is Cancel
    drain(host)
    assert state(doc) == before
    hub.prompts.answers.append("Skip")
    start(hub, host, source.path, options())
    drain(host)
    assert doc.history.labels == (IMPORT_REGION,) and len(doc.objects) == 1


def test_source_is_never_written(tmp_path, app):
    from test_cli import tree_state, zoned_mirror
    from tededit import features
    source = _full_source(tmp_path)
    layered(source, layers=(UserLayer("L", (11,)),))
    source.save()
    files = [source.path, source.path.with_suffix(".tededit.json")]
    assert files[1].exists()
    stamp = [(hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns) for p in files]
    folder = tmp_path / "zoned"
    folder.mkdir()
    zoned = zoned_mirror(folder)
    cache = __import__("pathlib").Path(os.environ["LOCALAPPDATA"]) / "TED-Edit" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    for n in range(features.ZONE_DISK_CACHE_KEEP):
        old = cache / f"zones-{n:032x}-old-v{features.ZONE_DISK_CACHE_VERSION}.json"
        old.write_text("{}", encoding="utf-8")
        os.utime(old, ns=(n * 10**9, n * 10**9))
    cached = tree_state(cache), tree_state(folder)
    doc = region_map(tmp_path / "t.ted")
    host = Host()
    hub = _hub(doc, host)
    for path in (source.path, zoned):
        hub.prompts.paths.append(str(path))
        hub.transfer.import_region()
        drain(host)
    assert [(hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns) for p in files] == stamp
    assert (tree_state(cache), tree_state(folder)) == cached


def test_freshness(tmp_path, app):
    source = _full_source(tmp_path).path
    doc = region_map(tmp_path / "t.ted", heights=2048)
    host = Host()
    hub = _hub(doc, host)
    found = collect(hub)
    before = state(doc)
    # A second import supersedes the first: the first read opens no dialog.
    start(hub, host, source, options())
    first = host.take()
    start(hub, host, source, options())
    run(first)
    assert host.dialogs == [] and state(doc) == before
    # A map replaced during the read: dropped silently.
    other = region_map(tmp_path / "other.ted")
    hub.session.set_document("map", other)
    run(host.take())
    assert host.dialogs == [] and other.history.labels == () and found == []
    hub.session.set_document("map", doc)
    # A game switch during the plan: dropped silently.
    start(hub, host, source, options())
    run(host.take())
    plan = host.take("transfer.region_plan")
    host.game_generation += 1
    run(plan)
    assert state(doc) == before and found == []

    # An edit after the dialog: "map changed".
    def edit_then_answer(argument):
        doc.apply_shape(slice(0, 2), slice(0, 2), np.ones((2, 2), dtype=np.int16), label="Edit")
        return options()
    start(hub, host, source, edit_then_answer)
    run(host.take())
    assert host.jobs == []          # refused at the dialog's close, before any plan
    assert doc.history.labels == ("Edit",) and found[-1] == ("warning", CHANGED)
    # A plan delivered after an edit: "map changed".
    start(hub, host, source, options())
    run(host.take())
    plan = host.take("transfer.region_plan")
    doc.apply_shape(slice(0, 2), slice(0, 2), np.full((2, 2), 2, dtype=np.int16), label="Edit")
    run(plan)
    assert doc.history.labels == ("Edit", "Edit") and found[-1] == ("warning", CHANGED)
    # And the clean path: one entry, from a file that is not this map.
    start(hub, host, source, options())
    drain(host)
    assert doc.history.labels[-1] == IMPORT_REGION and "from the saved file" not in found[-1][1]


def test_own_file_reads_the_saved_bytes(tmp_path, app):
    doc = _full_source(tmp_path, "own.ted")
    host = Host()
    hub = _hub(doc, host)
    found = collect(hub)
    doc.apply_shape(slice(4, 12), slice(4, 12), np.full((8, 8), 5000, dtype=np.int16), label="Edit")
    start(hub, host, doc.path, options(seam="None", objects=False))
    drain(host)
    assert np.all(doc.heights[10:18, 10:18] == 1024)        # the saved heights, not the edit
    assert "from the saved file" in found[-1][1]


def test_locked_slots_and_an_edit_during_the_prompt(tmp_path, app):
    layers = np.zeros((SIZE, SIZE), dtype=np.uint8)
    source = region_map(tmp_path / "s.ted", layers=layers, names=names_with((0, "B")),
                        objects=[record(11, "0x12345678", 100.0, 100.0, 0.0)])
    lock = [0] * 64
    lock[3] = 1
    doc = region_map(tmp_path / "t.ted", names=names_with((0, "L00"), (3, "B")), lock=lock)
    host = Host()
    hub = _hub(doc, host)
    found = collect(hub)
    before = state(doc)
    start(hub, host, source.path, options(objects=False))
    drain(host)
    assert state(doc) == before and "Layer 3 is locked" in found[-1][1]

    def ask(*args, **kwargs):
        doc.apply_shape(slice(0, 2), slice(0, 2), np.ones((2, 2), dtype=np.int16), label="Edit")
        return "Skip"
    hub.prompts.ask = ask
    start(hub, host, source.path, options(textures=False))
    drain(host)
    assert doc.history.labels == ("Edit",) and found[-1] == ("warning", CHANGED)


def test_the_brush_masks_hold(tmp_path, app):
    source = region_map(tmp_path / "s.ted", heights=1024)
    doc = region_map(tmp_path / "t.ted", heights=2048)
    host = Host()
    hub = _hub(doc, host)
    hub.height.set("mask_height_max", 50.0)            # the map stands at 100: every vertex refused
    old = doc.heights.copy()
    start(hub, host, source.path, options(seam="None", textures=False, passability=False, objects=False))
    drain(host)
    assert np.array_equal(doc.heights, old) and doc.history.labels == ()


def test_a_fully_protected_import_makes_no_entry(tmp_path):
    source = source_of(_full_source(tmp_path).path)
    doc = region_map(tmp_path / "t.ted", heights=2048)
    doc.set_sidecar(Sidecar((ProtectRegion("P", ((-10.0, -10.0), (700.0, -10.0), (700.0, 700.0),
                                                   (-10.0, 700.0))),)), label="Protect region")
    doc.save()
    before, names = state(doc), doc.layer_names
    _import(doc, source, options(seam="None", objects=False))
    assert state(doc) == before and doc.layer_names == names
