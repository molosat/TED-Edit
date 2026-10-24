"""RT4: the trees TED-Edit caches and publishes are sealed, and the save
path hands the parses it holds to the kernel's gates.

A sealed tree (``ted_format.parse(data, sealed=True)``, an earlier kernel change)
refuses every ordinary write, and the kernel's gates and apply_edits take it
for its bytes without checking it again; an unsealed one costs each gate a
full ``tree_represents`` walk. So every read-only tree here (the read cache,
the document's tree, every edit's and save's published parse) is sealed,
and any write TED-Edit code attempted to one would raise: the full
offscreen suite passing is the evidence that none does
(tests/test_sealed_bypasses.py scans for the object-level writes sealing
cannot refuse). Placement publishes the population kernel's own staged
parse, which that kernel does not seal yet.

The save stages from the cached parse, parses each staged step once (its
round trip, whose tree the next step and every gate read) and bakes on a
copy-on-write view, with the same gates, order and verdicts as before and
the same bytes."""
import hashlib
import struct
import sys

import numpy as np
import pytest

from editing_helpers import object_map
from tededit import brushes, kernel
from tededit.brushes import Brush
from tededit.document import MapDocument

sys.path.insert(0, str(kernel.locate_kernel() / "tests"))
import ted_fixtures as fx  # noqa: E402

fmt = kernel.import_kernel_module("ted_format")
pytestmark = pytest.mark.skipif(not kernel._seals(fmt), reason="the kernel does not seal trees")


def lit_object_map(tmp_path, name="lit.ted"):
    """A bakeable land map (lighting inputs, a shadow flag) with object_map's records."""
    source = object_map()
    tree = fmt.parse(source.preview_bytes)
    objects = kernel._modules().objects
    records = [source.preview_bytes[r.src_span.offset:r.src_span.offset + r.src_span.length]
               for r in objects._object_records(tree)]
    width = height = 33
    count = width * height
    cells = [((i * 37) % 900 - 300) & 0xFFFF | ((i % 3) << 16) | (60 << 24) for i in range(count)]
    props = b"".join((fx.mini(0, struct.pack("<I", width)), fx.mini(1, struct.pack("<I", height)),
                      fx.mini(0x16, struct.pack("<I", 0)), fx.mini(0x15, struct.pack("<f", 0)),
                      fx.mini(0x11, b"\x00")))
    grid = fx.chunk(0x101, fx.chunk(0, props) + fx.layer_list(fx.retail_like_names())
                    + fx.chunk(5, struct.pack(f"<{count}I", *cells)))
    env = fx.chunk(0x100, fx.chunk(4, fx.chunk(6, fx.mini(0x0B, struct.pack("<f", np.pi / 3))
                                               + fx.mini(0x08, struct.pack("<f", 0.4))))
                   + fx.chunk(8, fx.mini(0x25, struct.pack("<I", 0))))
    raw = fx.land_map(*records, grid=grid, extra_terrain=fx.passability_chunk([1] * count) + env)
    path = tmp_path / name
    path.write_bytes(raw)
    return MapDocument.open(path)


def assert_read_only(tree):
    assert kernel.is_sealed(tree)
    node = tree.roots[0]
    with pytest.raises(fmt.SealedTreeError):
        node.type_id = node.type_id
    with pytest.raises(fmt.SealedTreeError):
        tree.roots = list(tree.roots)
    with pytest.raises((AttributeError, TypeError)):
        tree.roots.append(node)


def _cached_trees():
    with kernel._readonly_parse_lock:
        return [tree for _, tree in kernel._readonly_parse_cache.values()]


# --- 1. sealed read-only trees ---------------------------------------------------

def test_the_read_cache_and_the_documents_tree_are_sealed(tmp_path):
    doc = lit_object_map(tmp_path)
    assert_read_only(doc.tree)
    assert_read_only(kernel.parse_readonly(doc.preview_bytes))
    assert_read_only(kernel.parse_readonly(bytearray(doc.preview_bytes)))   # uncached path
    assert_read_only(kernel.open_document(None, doc.preview_bytes).tree)
    # A caller cache on the tree itself stays allowed (TedFile.__dict__).
    assert kernel.env_count(doc.preview_bytes) == 1
    assert kernel.parse_readonly(doc.preview_bytes)._tededit_environment[0] == 1


def test_every_published_tree_is_sealed(tmp_path, monkeypatch):
    from tededit import document
    monkeypatch.setattr(document, "MARKER_HINT_WRITES_VERIFIED", True)
    doc = lit_object_map(tmp_path)
    kernel._readonly_parse_cache.clear()
    doc.move_object(11, 80, 80)                                # local object edit (deferred tree)
    assert_read_only(kernel.parse_readonly(doc.preview_bytes))
    doc.set_object_fields([12], "health", .5)
    doc._apply_objects([kernel.ObjectOperation("marker_hint", 13, ("pointguard",))], "Hint")
    assert_read_only(kernel.parse_readonly(doc.preview_bytes))   # the behaviour edit's parse
    assert doc.verify_now() == "verified"
    brushes.raise_height(doc, Brush(radius=25, strength=10, falloff="constant"), (80, 80))
    assert doc.save(backup=False, recompute_lighting=True).written
    assert_read_only(doc.tree)
    assert doc.tree is kernel.parse_readonly(doc.preview_bytes)
    assert all(kernel.is_sealed(tree) for tree in _cached_trees())


def test_a_restored_transform_keeps_a_sealed_tree(tmp_path):
    doc = lit_object_map(tmp_path)
    assert doc.reset_passability()
    assert_read_only(doc.tree)
    assert doc.undo()
    assert_read_only(doc.tree)
    assert doc.tree == fmt.parse(doc.preview_bytes)


# --- 2. the save hands its parses to the gates -------------------------------------

@pytest.fixture
def kernel_work(monkeypatch):
    """Parses and unsealed-tree checks the kernel does, by name."""
    counts = {"parse": 0, "tree_represents": 0}
    parse, represents = fmt.parse, fmt.tree_represents

    def counted_parse(data, *args, **kwargs):
        counts["parse"] += 1
        return parse(data, *args, **kwargs)

    def counted_represents(*args, **kwargs):
        counts["tree_represents"] += 1
        return represents(*args, **kwargs)
    for name, module in list(sys.modules.items()):
        if name.startswith("eaw_formats"):
            if getattr(module, "parse", None) is parse:
                monkeypatch.setattr(module, "parse", counted_parse)
            if getattr(module, "tree_represents", None) is represents:
                monkeypatch.setattr(module, "tree_represents", counted_represents)
    return counts


def _brush(doc, i):
    brushes.raise_height(doc, Brush(radius=30, strength=8 + i, falloff="constant"), (60 + 20 * i, 80))


def test_a_save_after_a_brush_parses_its_staged_bytes_once(tmp_path, kernel_work):
    doc = lit_object_map(tmp_path)
    _brush(doc, 0)
    kernel.parse_readonly(doc.preview_bytes)        # as the editor's views have it
    kernel_work.update(parse=0, tree_represents=0)
    assert doc.save(backup=False).written
    # The source is the cached parse; the heights step's round trip is the
    # one parse, read by its kernel and registry gates and the final proof.
    assert kernel_work == {"parse": 1, "tree_represents": 0}


def test_a_save_with_a_bake_parses_each_staged_step_once(tmp_path, kernel_work):
    doc = lit_object_map(tmp_path)
    _brush(doc, 0)
    kernel.parse_readonly(doc.preview_bytes)        # as the editor's views have it
    kernel_work.update(parse=0, tree_represents=0)
    assert doc.save(backup=False, recompute_lighting=True).written
    # The heights step's and the bake's round trips, then the lighting copy:
    # the copied bytes and its two plane steps. The replay base is the
    # preview's cached parse (no object edits), and the bake's parse serves
    # the copy and the adopted state.
    assert kernel_work == {"parse": 5, "tree_represents": 0}


def test_every_save_gate_still_runs_and_is_handed_the_trees(tmp_path, monkeypatch):
    m = kernel._modules()
    seen = []
    for module, name in ((m.sculpt, "differential_gate"), (m.sculpt, "differential_gate_multi"),
                         (m.sculpt, "kernel_gate"), (m.sculpt, "registry_gate"),
                         (m.paint, "registry_gate"), (m.passability, "registry_gate")):
        real = getattr(module, name)

        def spy(*args, _real=real, _label=f"{module.__name__.rsplit('.', 1)[-1]}.{name}", **kwargs):
            seen.append((_label, sorted(kwargs.keys() & {"original_tree", "staged_tree"})))
            return _real(*args, **kwargs)
        monkeypatch.setattr(module, name, spy)
    doc = lit_object_map(tmp_path)
    brushes.raise_height(doc, Brush(radius=30, strength=8, falloff="constant"), (60, 80))
    doc.layers[10:14, 10:14] = 2
    doc.passability[10:14, 10:14] = 2
    assert doc.save(backup=False, recompute_lighting=True).written
    both, original = ["original_tree", "staged_tree"], ["original_tree"]
    # differential_gate is the one-patch form of the multi gate (resolved as
    # a module global), so each of its calls shows a multi call after it.
    diff = [("ted_sculpt.differential_gate", original), ("ted_sculpt.differential_gate_multi", original)]
    kernel_gate, multi = ("ted_sculpt.kernel_gate", both), ("ted_sculpt.differential_gate_multi", original)
    heights = diff + [kernel_gate, ("ted_sculpt.registry_gate", both)]
    layers = diff + [kernel_gate, ("ted_paint.registry_gate", both)]
    passability = diff + [kernel_gate, ("ted_passability.registry_gate", both)]
    bake = [kernel_gate] + diff + [("ted_sculpt.registry_gate", both)]
    retain = heights + layers + [multi] + diff + [kernel_gate]
    # The order and set of gates of the tree-free path, each handed the parses.
    assert seen == heights + layers + passability + [multi] + bake + retain


# --- byte identity with the path that passes no trees -----------------------------

# The saved bytes of SEQUENCE on lit_object_map, as master the reference revision (no tree
# keywords, plain parses, in-place bake) wrote them with kernel the reference revision.
MASTER_SHA256 = [
    "edd76279931073f95e374e446db2e3d6ba96a58d0f45fc2e07397b75e8ad8fd7",
    "4b6804f93f1a6dfc07f9bb533b91080bcba50e8e5f4ec3809a2ddf3e9c04d3cc",
    "2382a6cd8c752a6258298c608fffc5cd07ab23420a2b922a5718af35ca6c8a20",
    "d1337f6689f0cf55046653a3f1a7997369c2e9c5ddefddcfe04100188d432ff8",
    "0e60cad434db108456b8bab7f178b67cbf79966939beb84da3822ba694b183d3",
]


def _sequence(doc):
    saved = []
    _brush(doc, 0)
    assert doc.save(backup=False).written
    saved.append(doc.path.read_bytes())
    _brush(doc, 1)
    doc.move_object(11, 90, 70)
    assert doc.save(backup=False).written
    saved.append(doc.path.read_bytes())
    _brush(doc, 2)
    assert doc.save(backup=False, recompute_lighting=True).written
    saved.append(doc.path.read_bytes())
    doc.set_object_fields([12], "health", .25)
    _brush(doc, 3)
    assert doc.save(backup=False, recompute_lighting=True).written
    saved.append(doc.path.read_bytes())
    _brush(doc, 1)
    assert doc.save(backup=False).written
    saved.append(doc.path.read_bytes())
    return saved


def test_saves_write_the_bytes_the_tree_free_path_writes(tmp_path, monkeypatch):
    fast = _sequence(lit_object_map(tmp_path, "fast.ted"))
    # The same edits with every RT4 keyword declined and plain parses: what
    # an older kernel (and master) runs.
    monkeypatch.setattr(kernel, "_takes_keywords", lambda function, *names: False)
    monkeypatch.setattr(kernel, "_seals", lambda fmt=None: False)
    kernel._readonly_parse_cache.clear()
    plain = _sequence(lit_object_map(tmp_path, "plain.ted"))
    assert len(set(fast)) == len(fast)                       # every save changed the map
    assert fast == plain
    # Against master's own output (a kernel change to the bake or the writers
    # moves these; the comparison above still holds then).
    assert [hashlib.sha256(raw).hexdigest() for raw in fast] == MASTER_SHA256


def test_a_bake_on_a_copy_on_write_view_leaves_the_published_tree_untouched(tmp_path, monkeypatch):
    doc = lit_object_map(tmp_path)
    rotate = kernel._modules().rotate
    real, calls = rotate.compute_terrain_shadows, []

    def spy(ted, **kwargs):
        calls.append(kwargs)
        return real(ted, **kwargs)
    monkeypatch.setattr(rotate, "compute_terrain_shadows", spy)
    _brush(doc, 0)
    tree, preview = kernel.parse_readonly(doc.preview_bytes), doc.preview_bytes
    assert doc.save(backup=False, recompute_lighting=True).written
    assert calls == [{"in_place": False}]
    assert tree.to_bytes(use_cache=False) == preview and tree == fmt.parse(preview)


def test_a_bake_that_leaves_the_shadow_flag_unset_is_refused(tmp_path, monkeypatch):
    from tededit.document import SaveRefused
    doc = lit_object_map(tmp_path)
    rotate = kernel._modules().rotate
    real = rotate.compute_terrain_shadows

    def unflagged(ted, **kwargs):
        baked = real(ted, **kwargs)
        props = baked.find_all((("c", 1), ("c", 0x101), ("c", 0)))[0]
        flag = next(mini for mini in props.body.minis if mini.mini_id == 0x11)
        flag.payload = b"\x00"
        return baked
    monkeypatch.setattr(rotate, "compute_terrain_shadows", unflagged)
    _brush(doc, 0)
    raw = doc.path.read_bytes()
    with pytest.raises(SaveRefused, match="differential-gate"):
        doc.save(backup=False, recompute_lighting=True)
    assert doc.path.read_bytes() == raw


# --- 5. feature releases plan on sealed trees ---------------------------------------

from test_features import CALLS, FLAGS, build_feature_map  # noqa: E402
from test_settings import settings_map  # noqa: E402,F401  (fixture)

ZONE_AND_TRACK_ROWS = [row for row in CALLS if row[0] in (
    "move_control_point", "add_control_point", "paint_zone_cells", "erase_zone_cells",
    "set_zone_parameters", "add_hint", "delete_zone")]


@pytest.mark.parametrize("name,args,kwargs", ZONE_AND_TRACK_ROWS, ids=[row[0] for row in ZONE_AND_TRACK_ROWS])
def test_zone_and_track_edits_hand_the_kernel_sealed_trees(settings_map, monkeypatch, kernel_work,  # noqa: F811
                                                           name, args, kwargs):
    doc, raw = build_feature_map(settings_map)
    edit = kernel.import_kernel_module("ted_edit")
    monkeypatch.setattr(edit, FLAGS[name], True)
    before = kernel.parse_readonly(doc.preview_bytes)
    assert kernel.is_sealed(before)
    kernel_work.update(parse=0, tree_represents=0)
    assert getattr(doc, name)(*args, **kwargs)
    # The cached parse is trusted as it is: no check of it against its bytes.
    assert kernel_work["tree_represents"] == 0 and kernel_work["parse"] <= 1
    assert kernel.is_sealed(kernel.parse_readonly(doc.preview_bytes))
    # And the next edit plans on the published tree the same way.
    kernel_work.update(parse=0, tree_represents=0)
    assert doc.undo() and doc.redo()
    assert kernel_work["tree_represents"] == 0


def test_a_replay_of_brush_windows_reads_its_planes_without_opening(tmp_path, monkeypatch, kernel_work):
    doc = lit_object_map(tmp_path)
    for i in range(3):
        _brush(doc, i)
    windows = [op for op in doc.pending_operations if isinstance(op, kernel.PlaneOperation)]
    assert len(windows) >= 3
    opens = []
    monkeypatch.setattr(kernel, "open_document", lambda *args, **kwargs: opens.append(args))
    kernel_work.update(parse=0, tree_represents=0)
    replayed = kernel.stage_operations(doc.original_bytes, windows)
    # The base is parsed once; each later window's plane and source are the
    # previous window's proven parse, its one parse its own round trip.
    assert not opens
    assert kernel_work == {"parse": 1 + len(windows), "tree_represents": 0}
    monkeypatch.undo()
    # Brush windows commute: the same bytes as staging the final plane at once.
    assert replayed == kernel.stage_document(doc.original_bytes, {"heights": doc.heights})
