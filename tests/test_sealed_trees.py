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


DEFAULT_LAYERS = object()


def lit_object_map(tmp_path, name="lit.ted", *, layer_table=DEFAULT_LAYERS):
    """A bakeable land map (lighting inputs, a shadow flag) with object_map's
    records. ``layer_table``: the c:101/c:2 chunk bytes (b"" leaves it out)."""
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
    if layer_table is DEFAULT_LAYERS:
        layer_table = fx.layer_list(fx.retail_like_names())
    grid = fx.chunk(0x101, fx.chunk(0, props) + layer_table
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
    # The heights step's and the bake's round trips; the bake's parse serves
    # the adopted state. The save makes no lighting copy (RT9).
    assert kernel_work == {"parse": 2, "tree_represents": 0}
    # The copy, made when a replay of a state before the save needs it: the
    # copied bytes and its heights step (a height-only edit leaves the bake's
    # layers the baseline's, so the layer step stages equal bytes and reads
    # the heights step's parse). The replay base is the preview's cached
    # parse (no object edits), and the bake's published parse serves the copy.
    kernel_work.update(parse=0, tree_represents=0)
    assert doc._object_base_bytes != doc.original_bytes
    assert kernel_work == {"parse": 2, "tree_represents": 0}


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
    assert seen == heights + layers + passability + [multi] + bake
    # The lighting copy's, when a replay needs it (RT9: not in the save).
    seen.clear()
    assert doc._object_base_bytes is not None
    assert seen == retain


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


# --- RT6: a plane step that stages equal bytes reads its own parse ------------
#
# The lighting copy restores both baseline planes onto the bake's grid; a
# plane the bake left as it was (layers after a height-only edit, both after
# a save with no plane edit) stages bytes equal to the step's input. That
# step still runs every read, writer and gate in the same order; only its
# round trip reads the input's sealed parse instead of parsing equal bytes
# again (kernel._round_trip_unchanged). Each test compares against the full
# round trip for every step, on the configured kernel. Since RT9 the copy is
# made when a replay of a state before the baking save needs it, not by the
# save: each outcome here is the save's and then the copy's (forced through
# the document's replay base).

def _every_step_in_full(monkeypatch):
    """Every plane step parses its staged bytes, as before RT6."""
    monkeypatch.setattr(kernel, "_round_trip_unchanged",
                        lambda m, before, after, tree, *, identity_proven: kernel._round_trip(m, before, after, tree))


def _edit_heights(doc):
    _brush(doc, 0)


def _edit_layers(doc):
    doc.layers[10:14, 10:14] = 2


def _edit_both(doc):
    _brush(doc, 0)
    doc.layers[10:14, 10:14] = 2


def _edit_objects(doc):
    doc.move_object(11, 90, 70)                      # no plane edit: the bake alone


RETAIN_EDITS = {"heights": _edit_heights, "layers": _edit_layers, "both": _edit_both, "objects": _edit_objects}
# The plane steps of the lighting copy that stage equal bytes, per edit.
UNCHANGED_STEPS = {"heights": 1, "layers": 1, "both": 0, "objects": 2}


def _save_outcome(doc, how):
    """(written and copied, refusal class and message, the saved file) of
    one save with a bake and then its lighting copy."""
    from tededit.document import SaveRefused
    target = doc.path if how == "save" else doc.path.with_name("copy.ted")
    try:
        base = doc._object_base_bytes                  # with any copy an earlier save left owed
        result = (doc.save(backup=False, recompute_lighting=True) if how == "save"
                  else doc.save_copy(target, backup=False, recompute_lighting=True))
        # The copy a replay of a state before the save makes (the document
        # releases its base instead when no such state is reachable).
        kernel.retain_baked_lighting(base, target.read_bytes())
    except SaveRefused as exc:
        return False, (exc.error_class, str(exc)), target.read_bytes() if target.exists() else None
    except Exception as exc:                            # noqa: BLE001 - compared by the callers
        # As the save whose replay needs the copy reports it.
        refused = SaveRefused(getattr(exc, "error_class", type(exc).__name__), str(exc))
        return False, (refused.error_class, str(refused)), target.read_bytes() if target.exists() else None
    return result.written, None, target.read_bytes()


def _both_ways(tmp_path, monkeypatch, edit, how="save", **map_kwargs):
    """For the fast path and then every step in full, each on a fresh map:
    the outcome of a save with a bake after ``edit``, of a second save after
    a brush (it stages from the retained baseline), and the fast path's
    calls (each one's identity_proven)."""
    outcomes = []
    for full in (False, True):
        with monkeypatch.context() as patch:
            calls = []
            real = kernel._round_trip_unchanged
            if full:
                _every_step_in_full(patch)
            else:
                def spy(*args, _real=real, _calls=calls, **kwargs):
                    _calls.append(kwargs["identity_proven"])
                    return _real(*args, **kwargs)
                patch.setattr(kernel, "_round_trip_unchanged", spy)
            folder = tmp_path / ("full" if full else "fast")
            folder.mkdir(exist_ok=True)
            doc = lit_object_map(folder, **map_kwargs)
            RETAIN_EDITS[edit](doc)
            first = _save_outcome(doc, how)
            _brush(doc, 2)
            second = _save_outcome(doc, "save")
            outcomes.append((first, second, calls))
    return outcomes


@pytest.mark.parametrize("how", ["save", "copy"])
@pytest.mark.parametrize("edit", list(RETAIN_EDITS))
def test_equal_byte_steps_save_what_every_full_step_saves(tmp_path, monkeypatch, edit, how):
    (fast_first, fast_second, calls), (full_first, full_second, _) = _both_ways(tmp_path, monkeypatch, edit, how)
    assert fast_first == full_first and fast_second == full_second
    assert fast_first[0] and fast_first[1] is None and fast_second[0]
    if how == "save":
        # The fast path is taken where a step stages equal bytes (the
        # reference never takes it); the second save adds its own.
        assert len(calls) >= UNCHANGED_STEPS[edit]


def test_the_unchanged_layer_step_saves_a_parse(tmp_path, kernel_work):
    doc = lit_object_map(tmp_path)
    _brush(doc, 0)
    kernel.parse_readonly(doc.preview_bytes)
    kernel_work.update(parse=0, tree_represents=0)
    assert doc.save(backup=False, recompute_lighting=True).written
    doc._object_base_bytes                              # the copy a replay before the save makes
    # The save's heights step and bake, then the copy's bytes and its heights
    # step; the copy's layer step stages equal bytes and reads that parse.
    assert kernel_work == {"parse": 4, "tree_represents": 0}


def _unchanged_copy_both_ways(tmp_path, monkeypatch, **map_kwargs):
    """Save As with a bake of a document with no edits (save_copy's own
    path, not save's): the outcome and the fast path's calls, then with
    every step in full, each on a fresh map."""
    outcomes = []
    for full in (False, True):
        with monkeypatch.context() as patch:
            calls = []
            if full:
                _every_step_in_full(patch)
            else:
                real = kernel._round_trip_unchanged

                def spy(*args, _real=real, _calls=calls, **kwargs):
                    _calls.append(kwargs["identity_proven"])
                    return _real(*args, **kwargs)
                patch.setattr(kernel, "_round_trip_unchanged", spy)
            folder = tmp_path / ("full" if full else "fast")
            folder.mkdir(exist_ok=True)
            doc = lit_object_map(folder, **map_kwargs)
            assert not doc.dirty
            patch.setattr(doc, "save", lambda *a, **k: pytest.fail("save_copy delegated to save"))
            outcomes.append((_save_outcome(doc, "copy"), calls))
    return outcomes


def _layer_tables():
    names = fx.retail_like_names()
    return {"absent": b"", "short": fx.layer_list(names[:10]),
            "twice": fx.layer_list(names) + fx.layer_list(names),
            "raw": fx.chunk(2, b"\x01\x02\x03")}


@pytest.mark.parametrize("how", ["save", "copy"])
@pytest.mark.parametrize("edit", ["heights", "objects"])
@pytest.mark.parametrize("table", list(_layer_tables()))
def test_a_broken_layer_table_refuses_as_every_full_step_does(tmp_path, monkeypatch, table, edit, how):
    """A map whose layer table is absent or malformed opens (its planes
    read), and the layer step's table read refuses it: a step over
    unchanged layers still makes that read, so the save refuses exactly
    when, and why, the full sequence does."""
    (fast_first, fast_second, _), (full_first, full_second, _) = _both_ways(
        tmp_path, monkeypatch, edit, how, layer_table=_layer_tables()[table])
    assert fast_first == full_first and fast_second == full_second
    assert fast_first[0] is False and fast_first[1][0] == "structure-ambiguous"


@pytest.mark.parametrize("table", [None, *_layer_tables()])
def test_save_as_of_an_unchanged_document_matches_every_full_step(tmp_path, monkeypatch, table):
    """save_copy's unchanged-document path stages the opened bytes with a
    bake and copies its light: the same outcome, reason and bytes as with
    every step in full, for a good layer table and each broken one."""
    kwargs = {} if table is None else {"layer_table": _layer_tables()[table]}
    (fast, calls), (full, _) = _unchanged_copy_both_ways(tmp_path, monkeypatch, **kwargs)
    assert fast == full
    if table is None:
        assert fast[0] and fast[1] is None
        assert calls == [False, True]          # both steps stage equal bytes; the first proves the parse
    else:
        assert fast[0] is False and fast[1][0] == "structure-ambiguous"


@pytest.mark.parametrize("edit,flag", [("heights", "TERRAIN_LAYER_WRITE_VERIFIED"),
                                       ("layers", "TERRAIN_HEIGHT_WRITE_VERIFIED"),
                                       ("objects", "TERRAIN_LAYER_WRITE_VERIFIED"),
                                       ("objects", "TERRAIN_HEIGHT_WRITE_VERIFIED")])
def test_an_unverified_writer_refuses_as_every_full_step_does(tmp_path, monkeypatch, edit, flag):
    """A writer flag cleared for the lighting copy only: every step reads
    it, so the save refuses as the full sequence does."""
    real = kernel.retain_baked_lighting

    def retain_unverified(checkpoint, baked):
        with monkeypatch.context() as patch:
            patch.setattr(kernel._modules().terrain, flag, False)
            return real(checkpoint, baked)
    monkeypatch.setattr(kernel, "retain_baked_lighting", retain_unverified)
    (fast_first, _, _), (full_first, _, _) = _both_ways(tmp_path, monkeypatch, edit)
    assert fast_first == full_first and fast_first[0] is False
    assert fast_first[1][0].endswith("-unverified")


@pytest.mark.parametrize("edit", ["heights", "objects"])
@pytest.mark.parametrize("module,gate", [("sculpt", "kernel_gate"), ("sculpt", "registry_gate"),
                                         ("paint", "registry_gate"), ("sculpt", "differential_gate_multi")])
def test_every_gate_of_an_equal_byte_step_still_runs(tmp_path, monkeypatch, edit, module, gate):
    """A gate made to refuse a step whose staged bytes equal its input, in
    the lighting copy only: the save refuses on the fast path exactly as
    with every step in full (each such step still calls every gate)."""
    m = kernel._modules()
    owner = getattr(m, module)
    real_gate, real_retain = getattr(owner, gate), kernel.retain_baked_lighting
    copying = []

    def refusing(*args, **kwargs):
        if copying and args[0] == args[1]:
            raise kernel.WriteRefusal("injected", f"{module}.{gate}")
        return real_gate(*args, **kwargs)

    def retain(checkpoint, baked):
        copying.append(True)
        try:
            return real_retain(checkpoint, baked)
        finally:
            copying.clear()
    monkeypatch.setattr(owner, gate, refusing)
    monkeypatch.setattr(kernel, "retain_baked_lighting", retain)
    (fast_first, _, calls), (full_first, _, _) = _both_ways(tmp_path, monkeypatch, edit)
    assert fast_first == full_first
    if edit == "heights" and gate == "registry_gate" and module == "sculpt":
        assert fast_first[0]        # the equal-byte step there is the layer step (paint's registry gate)
    else:
        assert fast_first[0] is False and fast_first[1] == ("injected", f"injected: {module}.{gate}")


def _cells_offset(raw):
    return fmt.parse(raw).find_all((("c", 1), ("c", 0x101), ("c", 5)))[0].src_span.offset + 8


def test_a_slot_past_the_loader_bound_refuses_as_every_full_step_does(tmp_path, monkeypatch):
    """A baseline whose unchanged layers hold slot 64: the copy's layer
    writer refuses it on both paths."""
    real = kernel.retain_baked_lighting

    def slot_64(raw):
        out = bytearray(raw)
        out[_cells_offset(raw) + 4 * 7 + 2] = 64
        return bytes(out)
    outcomes = []
    for full in (False, True):
        with monkeypatch.context() as patch:
            if full:
                _every_step_in_full(patch)
            seen = []

            def retain(checkpoint, baked, _seen=seen):
                try:
                    _seen.append(real(slot_64(checkpoint), slot_64(baked)))
                except Exception as exc:              # noqa: BLE001 - compared below
                    _seen.append((getattr(exc, "error_class", type(exc).__name__), str(exc)))
                return checkpoint
            patch.setattr(kernel, "retain_baked_lighting", retain)
            folder = tmp_path / ("full" if full else "fast")
            folder.mkdir()
            doc = lit_object_map(folder)
            _brush(doc, 0)
            doc.save(backup=False, recompute_lighting=True)
            doc._object_base_bytes                      # the copy a replay before the save makes
            outcomes.append(seen[0])
    assert outcomes[0] == outcomes[1] and outcomes[0][0] == "invalid-layer-index"


def test_a_failed_re_encode_of_an_unproven_parse_refuses_the_save_that_needs_the_copy(tmp_path, monkeypatch):
    """An object-only save with a bake: both plane steps of the lighting copy
    stage the copied bytes again, so the first one's round trip reads the
    copied bytes' fresh parse, whose re-encode nothing has proven yet. Made
    to re-encode differently, the save that needs the copy (one of a state
    before the baking save) is refused, as with every step in full, and the
    map on disk is untouched."""
    from tededit.document import SaveRefused
    sealed = type(fmt.parse(lit_object_map(tmp_path, "probe.ted").preview_bytes, sealed=True))
    real_to_bytes = sealed.to_bytes
    real_stage = kernel._stage_document
    outcomes = []
    for full in (False, True):
        with monkeypatch.context() as patch:
            target = []

            def stage(original, planes, recompute_lighting, source_tree=None, _target=target):
                if not recompute_lighting and set(planes) == {"heights", "layers"}:
                    _target.append(original)          # the lighting copy's bytes
                return real_stage(original, planes, recompute_lighting, source_tree)

            def to_bytes(self, *args, _target=target, **kwargs):
                data = real_to_bytes(self, *args, **kwargs)
                if _target and self._source == _target[-1] and kwargs.get("use_cache") is False:
                    return data + b"\0"               # the injected re-encode failure
                return data
            patch.setattr(kernel, "_stage_document", stage)
            patch.setattr(sealed, "to_bytes", to_bytes)
            calls = []
            if full:
                _every_step_in_full(patch)
            else:
                real = kernel._round_trip_unchanged

                def spy(*args, _real=real, _calls=calls, **kwargs):
                    _calls.append(kwargs["identity_proven"])
                    return _real(*args, **kwargs)
                patch.setattr(kernel, "_round_trip_unchanged", spy)
            folder = tmp_path / ("full" if full else "fast")
            folder.mkdir()
            doc = lit_object_map(folder)
            _edit_objects(doc)
            assert doc.save(backup=False, recompute_lighting=True).written
            saved = doc.path.read_bytes()
            assert not target                          # the save makes no copy (RT9)
            while doc.can_undo:
                doc.undo()                             # a state before the save: its replay needs the copy
            with pytest.raises(SaveRefused) as refused:
                doc.save(backup=False)
            assert doc.path.read_bytes() == saved
            outcomes.append((refused.value.error_class, str(refused.value)))
            if not full:
                assert calls == [False]               # the unproven parse's identity check refused
    assert outcomes[0] == outcomes[1]
    assert outcomes[0][0] == "kernel-gate" and "re-encode" in outcomes[0][1]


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
