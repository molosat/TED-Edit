"""RT10: a save's plane writers and bake hand over bytes spliced by the
kernel's restage instead of encoding the whole file, where the kernel's
writers take ``restage_from``; every gate and the round trip (a real parse of
the bytes and the identity of its re-encode) still run on those bytes.

The saved bytes are the same either way, a wrong carried byte is refused by
the same gates as a wrong encoded one, and an older kernel (or a spy without
the keyword) gets the full encode."""
import functools
import inspect

import pytest

from tededit import brushes, kernel
from tededit.brushes import Brush
from tededit.document import SaveRefused
from test_sealed_trees import _brush, lit_object_map

fmt = kernel.import_kernel_module("ted_format")
terrain = kernel.import_kernel_module("ted_terrain")
WRITERS = {
    "write_height_grid": terrain.write_height_grid,
    "write_layer_indices": terrain.write_layer_indices,
    "write_passability_grid": kernel.import_kernel_module("ted_passability").write_passability_grid,
    "compute_terrain_shadows": kernel.import_kernel_module("ted_rotate").compute_terrain_shadows,
}


def _declared(function, name):
    """Whether the function's own code has ``name`` as a keyword-only
    argument: read from ``__code__``, not through _names_keyword, so a
    broken detection fails test_detection_agrees_with_the_configured_kernel
    instead of skipping the tests below."""
    code = getattr(function, "__code__", None)
    if code is None:
        return False
    first = code.co_argcount            # positional (and positional-only) names come first
    return name in code.co_varnames[first:first + code.co_kwonlyargcount]


KERNEL_CARRIES = _declared(terrain.write_height_grid, "restage_from")
sealing = pytest.mark.skipif(not kernel._seals(fmt), reason="the kernel does not seal trees")
carrying = pytest.mark.skipif(not (KERNEL_CARRIES and kernel._seals(fmt)),
                              reason="the configured kernel's writers do not carry their bytes")

CELLS = (("c", 1), ("c", 0x101), ("c", 5))


def _edits(doc, kind):
    if kind == "heights":
        _brush(doc, 0)
    elif kind == "layers":
        brushes.paint_texture_slot(doc, Brush(radius=30, strength=1, falloff="constant"), (60, 80), 2)
    elif kind == "passability":
        brushes.paint_passability(doc, Brush(radius=30, strength=1, falloff="constant"), (60, 80), 0x100)
    else:
        _brush(doc, 1)
        brushes.paint_texture_slot(doc, Brush(radius=30, strength=1, falloff="constant"), (90, 90), 1)
        brushes.paint_passability(doc, Brush(radius=30, strength=1, falloff="constant"), (40, 60), 0x20)


@pytest.fixture
def full_encodes(monkeypatch):
    """Whole-file encodes of the kernel's trees (``to_bytes(use_cache=False)``)."""
    counts = {"encode": 0}
    real = fmt.TedFile.to_bytes

    def counted(self, *, use_cache=False):
        if not use_cache or self._source is None:
            counts["encode"] += 1
        return real(self, use_cache=use_cache)
    monkeypatch.setattr(fmt.TedFile, "to_bytes", counted)
    return counts


def _save(tmp_path, name, kind, lighting, monkeypatch=None, *, encode=False):
    doc = lit_object_map(tmp_path, name)
    _edits(doc, kind)
    if encode:
        with monkeypatch.context() as m:
            m.setattr(kernel, "_names_keyword", lambda function, keyword: False)
            assert doc.save(backup=False, recompute_lighting=lighting).written
    else:
        assert doc.save(backup=False, recompute_lighting=lighting).written
    return doc.path.read_bytes()


@carrying
@pytest.mark.parametrize("kind", ["heights", "layers", "passability", "all"])
@pytest.mark.parametrize("lighting", [False, True])
def test_spliced_and_encoded_saves_write_the_same_bytes(tmp_path, monkeypatch, kind, lighting):
    spliced = _save(tmp_path, "a.ted", kind, lighting)
    encoded = _save(tmp_path, "b.ted", kind, lighting, monkeypatch, encode=True)
    assert spliced == encoded
    assert fmt.parse(spliced).to_bytes() == spliced


@carrying
def test_a_bake_save_encodes_only_its_round_trips(tmp_path, full_encodes, monkeypatch):
    doc = lit_object_map(tmp_path)
    _brush(doc, 0)
    full_encodes["encode"] = 0
    assert doc.save(backup=False, recompute_lighting=True).written
    spliced = full_encodes["encode"]
    doc = lit_object_map(tmp_path, "b.ted")
    _brush(doc, 0)
    full_encodes["encode"] = 0
    with monkeypatch.context() as m:
        m.setattr(kernel, "_names_keyword", lambda function, keyword: False)
        assert doc.save(backup=False, recompute_lighting=True).written
    # The heights writer's and the bake's encodes became splices; the two
    # round trips' identity re-encodes remain.
    assert full_encodes["encode"] == spliced + 2
    assert spliced == 2


@sealing
def test_a_spy_without_the_keyword_gets_the_full_encode(tmp_path, monkeypatch):
    calls = []
    real = terrain.write_height_grid

    def spy(ted, grid, values, **kwargs):
        calls.append(kwargs)
        return real(ted, grid, values, **kwargs)
    monkeypatch.setattr(terrain, "write_height_grid", spy)
    doc = lit_object_map(tmp_path)
    _brush(doc, 0)
    assert doc.save(backup=False).written
    assert calls == [{}]


# --- negative controls: wrong carried bytes are refused by the same gates -------

def _carrying(real, tamper):
    """A writer with the keyword whose carried bytes ``tamper`` rewrites."""
    def write(ted, *args, restage_from=None, **kwargs):
        out = real(ted, *args, restage_from=restage_from, **kwargs)
        assert kernel.is_sealed(out) and out.deferred_verification
        data = bytearray(out.to_bytes(use_cache=True))
        tamper(data, out)
        return fmt._reseal_tree(out.roots, out.tail, out.degradations, bytes(data), True)
    return write


def _cells_offset(tree):
    return tree.find_all(CELLS)[0].src_span.offset + 8


@carrying
@pytest.mark.parametrize("label, tamper", [
    ("byte-outside-the-grid", lambda data, out: data.__setitem__(20, data[20] ^ 1)),
    ("unselected-height", lambda data, out: data.__setitem__(_cells_offset(out), data[_cells_offset(out)] ^ 1)),
    ("layer-byte", lambda data, out: data.__setitem__(_cells_offset(out) + 4 * 500 + 2,
                                                       data[_cells_offset(out) + 4 * 500 + 2] ^ 1)),
    ("selected-height", lambda data, out: data.__setitem__(_cells_offset(out) + 4 * 135,
                                                            data[_cells_offset(out) + 4 * 135] ^ 1)),
])
def test_a_wrong_carried_heights_byte_is_refused(tmp_path, monkeypatch, label, tamper):
    monkeypatch.setattr(terrain, "write_height_grid", _carrying(terrain.write_height_grid, tamper))
    doc = lit_object_map(tmp_path)
    _brush(doc, 0)
    raw = doc.path.read_bytes()
    with pytest.raises(SaveRefused, match="differential-gate"):
        doc.save(backup=False)
    assert doc.path.read_bytes() == raw


@carrying
@pytest.mark.parametrize("label, tamper, refusal", [
    # A header byte: the bytes no longer parse (the bake's round trip runs
    # before its differential gate, as for encoded bytes).
    ("header-byte", lambda data, out: data.__setitem__(20, data[20] ^ 1), "kernel-gate"),
    ("height-byte", lambda data, out: data.__setitem__(_cells_offset(out) + 40, data[_cells_offset(out) + 40] ^ 1),
     "differential-gate"),
    ("last-byte", lambda data, out: data.__setitem__(len(data) - 1, data[-1] ^ 1), "kernel-gate"),
    ("longer", lambda data, out: data.__setitem__(slice(len(data), None), b"\x00\x00\x00\x00"),
     "differential-gate"),
])
def test_a_wrong_carried_bake_byte_is_refused(tmp_path, monkeypatch, label, tamper, refusal):
    rotate = kernel._modules().rotate
    monkeypatch.setattr(rotate, "compute_terrain_shadows", _carrying(rotate.compute_terrain_shadows, tamper))
    doc = lit_object_map(tmp_path)
    _brush(doc, 0)
    raw = doc.path.read_bytes()
    with pytest.raises(SaveRefused, match=refusal):
        doc.save(backup=False, recompute_lighting=True)
    assert doc.path.read_bytes() == raw


@carrying
def test_the_tampering_stand_in_saves_untampered_bytes(tmp_path, monkeypatch):
    """The control for the refusals above: the stand-in writer, carrying
    the bytes it was given, saves what the real one does."""
    monkeypatch.setattr(terrain, "write_height_grid",
                        _carrying(terrain.write_height_grid, lambda data, out: None))
    doc = lit_object_map(tmp_path)
    _brush(doc, 0)
    assert doc.save(backup=False).written
    monkeypatch.undo()
    other = lit_object_map(tmp_path, "b.ted")
    _brush(other, 0)
    assert other.save(backup=False).written
    assert doc.path.read_bytes() == other.path.read_bytes()


# --- the planes a save reads back come from the bake's own decode ---------------

@sealing
def test_a_sealed_trees_planes_read_its_kept_decode(tmp_path, monkeypatch):
    doc = lit_object_map(tmp_path)
    tree = kernel.parse_sealed(doc.preview_bytes)
    grid = kernel._decoded_height_grid(tree)
    monkeypatch.setattr(kernel, "_HEIGHT_GRID", (None, None))
    calls = []
    real = terrain.read_height_grid
    monkeypatch.setattr(terrain, "read_height_grid", lambda ted: calls.append(ted) or real(ted))
    assert kernel._height_grid(tree) is grid
    assert calls == []
    other = kernel.parse_sealed(doc.preview_bytes)        # not decoded yet
    assert kernel._height_grid(other) is grid               # the content memo
    monkeypatch.setattr(kernel, "_HEIGHT_GRID", (None, None))
    assert kernel._height_grid(other) == grid and calls == [other]


# --- detection: the keyword only where the function called declares it ------

def test_detection_agrees_with_the_configured_kernel():
    """No skip: on a kernel whose writers declare restage_from (RT10) the
    detection must say so for each of them, and on an older one it must not."""
    for name, function in WRITERS.items():
        assert kernel._names_keyword(function, "restage_from") == _declared(function, "restage_from"), name
    assert len({_declared(function, "restage_from") for function in WRITERS.values()}) == 1


def _declares(ted, *args, restage_from=None, **kwargs):
    return ted


def _old(ted, *args, in_place=True):
    return ted


def test_detection_on_stand_ins():
    def spy(*args, **kwargs):
        return _declares(*args, **kwargs)

    @functools.wraps(_declares)
    def wrapped_old(ted, *args, in_place=True):          # borrows the declaring signature
        return _old(ted, *args, in_place=in_place)

    @functools.wraps(_declares)
    def wrapped_spy(*args, **kwargs):
        return _declares(*args, **kwargs)

    @functools.wraps(_old)
    def wrapped_declaring(ted, *args, restage_from=None, **kwargs):
        return _declares(ted, *args, restage_from=restage_from, **kwargs)

    def positional(ted, restage_from=None):
        return ted

    def explicit(ted, *args, restage_from=None):
        return ted
    explicit.__signature__ = inspect.signature(explicit)

    @functools.wraps(explicit)                            # copies __signature__ as well
    def wrapped_explicit(ted, *args):
        return ted

    class Writer:
        def write(self, ted, *, restage_from=None):
            return ted

    assert kernel._names_keyword(_declares, "restage_from")
    assert kernel._names_keyword(wrapped_declaring, "restage_from")
    assert kernel._names_keyword(Writer().write, "restage_from")
    for function in (_old, spy, wrapped_old, wrapped_spy, positional, len, lambda *a, **k: None,
                     wrapped_explicit, functools.partial(_declares)):
        assert not kernel._names_keyword(function, "restage_from"), function
    assert _declared(_declares, "restage_from") and not _declared(wrapped_old, "restage_from")


@sealing
@pytest.mark.parametrize("writer", ["write_height_grid", "compute_terrain_shadows"])
def test_a_decorated_old_signature_wrapper_saves(tmp_path, monkeypatch, writer):
    """A functools.wraps wrapper with the old signature around the kernel's
    writer is called without the keyword (it would raise TypeError) and the
    save writes the bytes the unwrapped writer does."""
    module = terrain if writer == "write_height_grid" else kernel._modules().rotate
    real = getattr(module, writer)
    calls = []
    if writer == "write_height_grid":
        @functools.wraps(real)
        def wrapper(ted, grid, values):
            calls.append(1)
            return real(ted, grid, values)
    else:
        @functools.wraps(real)
        def wrapper(ted, *, in_place=True):
            calls.append(1)
            return real(ted, in_place=in_place)
    reference = lit_object_map(tmp_path, "a.ted")
    _brush(reference, 0)
    assert reference.save(backup=False, recompute_lighting=True).written
    monkeypatch.setattr(module, writer, wrapper)
    doc = lit_object_map(tmp_path, "b.ted")
    _brush(doc, 0)
    assert doc.save(backup=False, recompute_lighting=True).written
    assert calls == [1]
    assert doc.path.read_bytes() == reference.path.read_bytes()
