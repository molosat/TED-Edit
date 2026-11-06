"""TED-Edit makes no object-level write that could get round a sealed tree (RT4).

The kernel's read-only trees (``parse(data, sealed=True)``, the trees
apply_edits returns, and so every tree TED-Edit caches or publishes) refuse
every ordinary write: attribute stores on their nodes, bodies and minis,
changes to their tuples, and the fields of the tree itself. What Python
cannot refuse is an explicit object-level call (``object.__setattr__``, a
slot descriptor's ``__set__``, a ``__class__`` store, ``list.append`` on a
container). This scan mirrors the kernel's
``tools/tests/test_ted_sealed_bypasses.py`` over tededit/: it bans the names
rather than call shapes. Any reference to ``__setattr__``, ``__delattr__``,
``__set__``, ``__delete__`` or ``__class__`` as an attribute or a name, any
of those or ``__dict__`` as a string constant, and any list mutator reached
through ``list`` is a finding, and the findings must equal ALLOWED exactly
(statement and count).

Known limit, as in the kernel: a name built at run time (``"__set" +
"attr__"``, an f-string's formatted part, ``"".join(...)``) is not seen. The
scan is defence in depth; sealing, not the scan, refuses ordinary writes
(tests/test_sealed_trees.py).
"""
import ast
from collections import Counter
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1] / "tededit"

_LIST_MUTATORS = frozenset((
    "__init__", "__setitem__", "__delitem__", "__iadd__", "__imul__", "append", "extend",
    "insert", "pop", "remove", "clear", "sort", "reverse"))
# The names that reach round an instance's own __setattr__: the base-class
# or object writers, a descriptor's own setter, and the class itself.
_BANNED = frozenset(("__setattr__", "__delattr__", "__set__", "__delete__", "__class__"))
# As a string, also the instance dictionary (setattr(x, "__dict__", ...)).
_BANNED_STRINGS = _BANNED | {"__dict__"}
_LIST_NAMES = frozenset(("list", "List"))


def _final_name(node):
    """``list`` for ``list``, ``builtins.list`` or ``typing.List``: the last
    name of a dotted reference, or None."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _scan(path, tree):
    """Every object-level write path in a module: (file, enclosing function,
    kind, source text of the statement), one entry per occurrence. Kinds as
    the kernel's scan: ``attr:<name>`` / ``name:<name>`` for a banned name,
    ``string:<name>`` for a banned name (or ``__dict__``) as a string
    constant, or a mutator's name in a ``getattr`` of something mentioning
    ``list``, and ``list.<method>`` for a mutator reached through ``list``,
    ``builtins.list``, ``typing.List`` or a module alias of one of them."""
    found = []
    list_names = set(_LIST_NAMES)
    for node in ast.walk(tree):  # ``L = builtins.list``, ``from typing import List as L``
        if (isinstance(node, ast.Assign) and _final_name(node.value) in _LIST_NAMES
                and isinstance(node.value, (ast.Name, ast.Attribute))):
            list_names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        if isinstance(node, ast.ImportFrom):
            list_names.update(a.asname for a in node.names if a.name in _LIST_NAMES and a.asname)

    def visit(node, scope, statement):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope = scope + (node.name,)
        if isinstance(node, ast.stmt):
            statement = node
        where = ".".join(scope)

        def report(kind):
            found.append((path, where, kind, ast.unparse(statement)))

        if isinstance(node, ast.Attribute):
            if node.attr in _BANNED:
                report(f"attr:{node.attr}")
            if node.attr in _LIST_MUTATORS and _final_name(node.value) in list_names:
                report(f"list.{node.attr}")
        elif isinstance(node, ast.Name) and node.id in _BANNED:
            report(f"name:{node.id}")
        elif isinstance(node, ast.Constant) and node.value in _BANNED_STRINGS:
            report(f"string:{node.value}")
        elif (isinstance(node, ast.Call) and _final_name(node.func) == "getattr"
                and node.args and "list" in ast.unparse(node.args[0]).lower()):
            for arg in node.args[1:]:
                if isinstance(arg, ast.Constant) and arg.value in _LIST_MUTATORS:
                    report(f"string:{arg.value}")
        for child in ast.iter_child_nodes(node):
            visit(child, scope, statement)

    visit(tree, (), tree)
    return found


# Exactly the references tededit/ makes to the banned names: frozen
# dataclasses normalising their own fields in __post_init__ (never a kernel
# tree), the history's two private writers (a History is no kernel tree:
# its public __setattr__ refuses assignment during a script run, Ruling
# R26, and its own code and script_run's restore write through these),
# and a widget attribute that happens to be named ``list`` (the check
# panel's QListWidget). Any other reference, or one more of these, fails
# the scan.
ALLOWED = Counter({
    ("tededit/d3d/camera.py", "LookThroughCamera.__post_init__", "attr:__setattr__",
     "object.__setattr__(self, 'eye', _xyz(self.eye, 'eye').copy())"): 1,
    ("tededit/d3d/camera.py", "LookThroughCamera.__post_init__", "attr:__setattr__",
     "object.__setattr__(self, 'fov_deg', float(np.clip(self.fov_deg, 0.01, 179.0)))"): 1,
    ("tededit/d3d/camera.py", "LookThroughCamera.__post_init__", "attr:__setattr__",
     "object.__setattr__(self, 'target', _xyz(self.target, 'target').copy())"): 1,
    ("tededit/history.py", "", "attr:__delattr__", "_unset = object.__delattr__"): 1,
    ("tededit/history.py", "", "attr:__setattr__", "_set = object.__setattr__"): 1,
    ("tededit/kernel.py", "EnvironmentOperation.__post_init__", "attr:__setattr__",
     "object.__setattr__(self, 'tee', bytes(self.tee))"): 1,
    ("tededit/kernel.py", "MapTransformOperation.__post_init__", "attr:__setattr__",
     "object.__setattr__(self, 'red', bytes(self.red))"): 1,
    ("tededit/kernel.py", "MaterialSetOperation.__post_init__", "attr:__setattr__",
     "object.__setattr__(self, 'tem', bytes(self.tem))"): 1,
    ("tededit/palette.py", "Palette.__post_init__", "attr:__setattr__",
     "object.__setattr__(self, '_order', tuple(order))"): 1,
    ("tededit/palette.py", "Palette.__post_init__", "attr:__setattr__",
     "object.__setattr__(self, '_total', sum((weight for _name, weight in order)))"): 1,
    ("tededit/palette.py", "Palette.__post_init__", "attr:__setattr__",
     "object.__setattr__(self, 'entries', entries)"): 1,
    # Qt attribute forwarding writes only a dock, never a sealed kernel tree.
    ("tededit/ui/classic/lazy_dock.py", "LazyDock.__setattr__", "attr:__setattr__",
     "super().__setattr__(name, value)"): 1,
    ("tededit/ui/check_panel.py", "CheckPanel.show_findings", "list.clear",
     "self.list.clear()"): 1,
    ("tededit/ui/prefab_panel.py", "PrefabPanel._fill", "list.clear",
     "self.list.clear()"): 1,
})


def _tededit_writes():
    files = sorted(PACKAGE.rglob("*.py"))
    assert any(p.name == "kernel.py" for p in files) and len(files) > 50
    found = []
    for path in files:
        rel = path.relative_to(PACKAGE.parent).as_posix()
        # Some modules start with a byte-order mark.
        found += _scan(rel, ast.parse(path.read_text(encoding="utf-8-sig"), filename=rel))
    return Counter(found)


def test_tededit_makes_no_object_level_write():
    found = _tededit_writes()
    assert found - ALLOWED == Counter()  # nothing else, and no more of these
    assert ALLOWED - found == Counter()  # and the allowance list stays exact


# (statement, the kinds the scan must report for it): the kernel's fixtures.
BYPASSES = [
    ('object.__setattr__(node, "type_id", 1)', {"attr:__setattr__"}),
    ('object.__delattr__(node, "body")', {"attr:__delattr__"}),
    ('ChunkNode.__setattr__(node, "type_id", 1)', {"attr:__setattr__"}),
    ('ted_format.ChunkNode.__setattr__(node, "type_id", 42)', {"attr:__setattr__"}),
    ('super().__setattr__("type_id", 1)', {"attr:__setattr__"}),
    ('type(node).__setattr__(node, "type_id", 1)', {"attr:__setattr__"}),
    ('write = object.__setattr__', {"attr:__setattr__"}),
    ('write = __setattr__', {"name:__setattr__"}),
    ('getattr(ChunkNode, "__setattr__")(node, "type_id", 1)', {"string:__setattr__"}),
    ('builtins.getattr(ChunkNode, "__setattr__")(node, "type_id", 42)', {"string:__setattr__"}),
    ('operator.attrgetter("__setattr__")(ChunkNode)(node, "type_id", 1)', {"string:__setattr__"}),
    ('operator.methodcaller("__setattr__", "type_id", 1)(node)', {"string:__setattr__"}),
    ('vars(ChunkNode)["__setattr__"](node, "type_id", 1)', {"string:__setattr__"}),
    ('ChunkNode.__dict__["type_id"].__set__(node, 1)', {"attr:__set__"}),
    ('TedFile.roots.__set__(tree, ())', {"attr:__set__"}),
    ('ChunkNode.type_id.__delete__(node)', {"attr:__delete__"}),
    ('getattr(ChunkNode.type_id, f"__set__")(node, 1)', {"string:__set__"}),
    ('list.append(tree.roots, node)', {"list.append"}),
    ('list.__init__(tree.roots, [])', {"list.__init__"}),
    ('builtins.list.extend(tree.roots, [node])', {"list.extend"}),
    ('typing.List.insert(tree.roots, 0, node)', {"list.insert"}),
    ('getattr(list, "insert")(tree.roots, 0, node)', {"string:insert"}),
    ('getattr(builtins.list, "append")(tree.roots, node)', {"string:append"}),
    ('node.__class__ = ChunkNode', {"attr:__class__"}),
    ('setattr(node, "__class__", ChunkNode)', {"string:__class__"}),
    ('x = node.__class__', {"attr:__class__"}),
    ('setattr(tree, "__dict__", {})', {"string:__dict__"}),
    ('vars(tree)["__dict__"] = {}', {"string:__dict__"}),
]


@pytest.mark.parametrize("statement,kinds", BYPASSES, ids=[b[0] for b in BYPASSES])
def test_the_scan_finds_each_kind_of_bypass(statement, kinds):
    source = f"def f(tree, node):\n    {statement}\n"
    found = _scan("x.py", ast.parse(source))
    assert {kind for _, _, kind, _ in found} == kinds
    assert all(where == "f" and text == ast.unparse(ast.parse(statement))
               for _, where, _, text in found)


@pytest.mark.parametrize("alias", ["L = builtins.list", "from typing import List as L"])
def test_the_scan_follows_list_aliases(alias):
    source = (f"{alias}\n"
              "def f(tree, node):\n"
              "    L.append(tree.roots, node)\n")
    assert [kind for _, _, kind, _ in _scan("x.py", ast.parse(source))] == ["list.append"]


def test_the_scan_passes_ordinary_code():
    # Ordinary writes reach a sealed tree's own refusing __setattr__ (raises).
    source = (
        "def f(tree, node, items):\n"
        "    node.type_id = 1\n"
        "    items.append(node)\n"
        "    setattr(node, 'type_id', 2)\n"
        "    getattr(node, 'body')\n"
        "    getattr(items, 'append')(node)\n"
        "    tree._tededit_environment = (1, 0)\n"
        "    x = type(node)\n")
    assert _scan("x.py", ast.parse(source)) == []


def test_the_scan_misses_names_built_at_run_time():
    # The known limit (see the module docstring): a name assembled at run time.
    source = ('def f(node):\n'
              '    getattr(object, "__set" + "attr__")(node, "type_id", 1)\n')
    assert _scan("x.py", ast.parse(source)) == []


@pytest.mark.parametrize("extra", [
    "    object.__setattr__(self, 'roots', [])\n",   # another write in an allowed function
    "    object.__setattr__(self, 'tem', bytes(self.tem))\n",   # one more of an allowed write
])
def test_an_allowance_covers_only_its_own_statement(extra):
    found = _tededit_writes()
    rel = "tededit/kernel.py"
    owner = "MaterialSetOperation.__post_init__"
    own = Counter({entry: n for entry, n in found.items() if entry[1] == owner})
    allowed = ("class MaterialSetOperation:\n"
               "    def __post_init__(self):\n"
               "        object.__setattr__(self, 'tem', bytes(self.tem))\n")
    unpatched = found - own + Counter(_scan(rel, ast.parse(allowed)))
    assert unpatched - ALLOWED == Counter()
    patched = found - own + Counter(_scan(rel, ast.parse(allowed + "    " + extra)))
    assert patched - ALLOWED != Counter()
