"""TED-Edit reads a mini's file position only through kernel._mini_offset (RT7).

Since kernel RT7 a mini's span is relative to its owning chunk
(``mini.rel_span``); ``mini.src_span`` raises AttributeError, and
``ted_format.mini_span(chunk, mini)`` is the absolute span. A relative offset
taken for a file offset would read the wrong bytes, so TED-Edit keeps every
read of a span to an exact list: the chunk spans it slices records and
settings by, and the one mini read, ``kernel._mini_offset``, which uses the
kernel's mini_span when the kernel has one and the absolute ``src_span`` of
an older kernel otherwise. Any attribute or string reference to
``src_span`` or ``rel_span`` elsewhere in tededit/ fails here until it is
reviewed: a chunk span is added to the list, a mini's goes through the helper.
"""
import ast
from collections import Counter
from pathlib import Path

import pytest

from tededit import kernel

ROOT = Path(__file__).resolve().parents[1] / "tededit"
_NAMES = frozenset(("src_span", "rel_span"))


def _scan(path, tree):
    found = []

    def visit(node, scope, statement):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope = scope + (node.name,)
        if isinstance(node, ast.stmt):
            statement = node
        if isinstance(node, ast.Attribute) and node.attr in _NAMES:
            found.append((path, ".".join(scope), f"attr:{node.attr}", ast.unparse(statement)))
        elif isinstance(node, ast.Constant) and node.value in _NAMES:
            found.append((path, ".".join(scope), f"string:{node.value}", ast.unparse(statement)))
        for child in ast.iter_child_nodes(node):
            visit(child, scope, statement)

    visit(tree, (), tree)
    return found


ALLOWED = Counter({
    # the one mini read: an older kernel's absolute mini span
    ("kernel.py", "_mini_offset", "attr:src_span", "return mini.src_span.offset"): 1,
    # chunk spans: the c:1/c:101/c:2 material chunks of the settings snapshot
    ("document.py", "MapDocument._settings_snapshot", "attr:src_span",
     "materials = tuple((raw[node.src_span.offset:node.src_span.offset + node.src_span.length] "
     "for node in current.ted.find_all(path)))"): 3,
    # an object record (a child of the object list) copied by its bytes
    ("document_objects.py", "MapDocumentObjects.copy_objects", "attr:src_span",
     "span = pre.object_list.body.children[row].src_span"): 1,
    ("templates.py", "TemplateProvider.from_map", "attr:src_span",
     "span = pre.object_list.body.children[row].src_span"): 1,
    ("game_templates.py", "_scan", "attr:src_span", "span = child.src_span"): 1,
    # an object record's bytes hashed as a spline group member proof
    ("spline_groups.py", "calculate_member_proofs", "attr:src_span", "offset: int = record.src_span.offset"): 1,
    ("spline_groups.py", "calculate_member_proofs", "attr:src_span",
     "end: int = offset + record.src_span.length"): 1,
    # the environment list chunk of the settings signature
    ("fields.py", "signature", "attr:src_span", "span = node.src_span"): 1,
})


def _tededit_reads():
    found = []
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        found += _scan(rel, ast.parse(path.read_text(encoding="utf-8-sig"), filename=rel))
    return Counter(found)


def test_tededit_reads_spans_only_where_allowed():
    found = _tededit_reads()
    assert found - ALLOWED == Counter()
    assert ALLOWED - found == Counter()


@pytest.mark.parametrize("statement,kind", [
    ("x = mini.src_span.offset", "attr:src_span"),
    ("x = flag.rel_span.offset + 2", "attr:rel_span"),
    ("x = getattr(mini, 'rel_span')", "string:rel_span"),
    ("x = getattr(mini, 'src_span', None)", "string:src_span"),
    ("x = [m.rel_span for m in node.body.minis]", "attr:rel_span"),
])
def test_the_scan_finds_a_new_span_read(statement, kind):
    found = _scan("x.py", ast.parse(f"def reader(mini, flag, node):\n    {statement}\n"))
    assert [k for _, _, k, _ in found] == [kind]


def test_a_new_mini_read_in_a_module_fails_the_scan():
    stale = "def _flag_offset(props, flag):\n    return flag.src_span.offset + 2\n"
    patched = _tededit_reads() + Counter(_scan("kernel.py", ast.parse(stale)))
    assert patched - ALLOWED == Counter({
        ("kernel.py", "_flag_offset", "attr:src_span", "return flag.src_span.offset + 2"): 1})


def _chunk_with_minis(fmt, raw):
    tree = fmt.parse(raw)
    stack = list(tree.roots)
    while stack:
        node = stack.pop()
        if hasattr(node.body, "minis") and node.src_span.offset > 0 and node.body.minis:
            return node
        stack.extend(getattr(node.body, "children", ()))
    raise AssertionError("no mini chunk")


def test_the_helper_gives_the_mini_header_on_this_kernel():
    import sys
    try:
        tools = kernel.locate_kernel()
    except kernel.KernelNotFound as exc:
        pytest.skip(str(exc))
    sys.path.insert(0, str(tools / "tests"))
    import ted_fixtures as fx
    fmt = kernel.import_kernel_module("ted_format")
    raw = fx.land_map(fx.modern_object_record(11, 0xAA, (20, 20, 0), (0, 0, 15)))
    chunk = _chunk_with_minis(fmt, raw)
    pos = chunk.src_span.offset + 8
    for mini in chunk.body.minis:  # the headers, framed from the bytes
        assert kernel._mini_offset(fmt, chunk, mini) == pos
        assert raw[pos] == mini.mini_id and raw[pos + 1] == len(mini.payload)
        pos += 2 + raw[pos + 1]
    if hasattr(fmt, "RelSpan"):  # an RT7 kernel: the old name is gone, loudly
        with pytest.raises(AttributeError, match="mini_span"):
            chunk.body.minis[0].src_span
