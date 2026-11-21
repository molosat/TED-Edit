"""Auto-paint rules (Phase 8 X10, M10 Decision 3), Qt-free: the one rule
match, the seeded blend, the ordered plan and the slot resolution."""

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from tededit import paint_rules, scatter
from tededit.paint_rules import MAX_BLEND, PaintRule, RuleRefusal
from tededit.progress import Cancelled, Progress
from tededit.seeded import rng_for_stream

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("grass", "rock", "sand", "snow")
SLOTS_OF_NAME = paint_rules.slots_by_name(NAMES)


def planes():
    """A 5 x 5 grid: heights 0-240 row-major, slopes by column, codes by
    row, slots cycling 0, 1, 2."""
    height = np.arange(25, dtype=np.float64).reshape(5, 5) * 10.0
    slope = np.tile(np.array([0.0, 20.0, 45.0, 70.0, 90.0]), (5, 1))
    codes = np.repeat(np.array([0x1, 0x2, 0x20, 0x1, 0x100], dtype=np.uint16), 5).reshape(5, 5)
    slots = (np.arange(25, dtype=np.uint8) % 3).reshape(5, 5)
    return height, slope, codes, slots


H, S, C, L = planes()
MATCH_CASES = [
    ("height only", PaintRule("rock", height_min=50.0, height_max=120.0), (H >= 50) & (H <= 120)),
    ("slope only, max 90 is off", PaintRule("rock", slope_min=20.0, slope_max=90.0), S >= 20),
    ("slope range", PaintRule("rock", slope_min=20.0, slope_max=45.0), (S >= 20) & (S <= 45)),
    ("codes", PaintRule("rock", codes=frozenset({0x1})), C == 0x1),
    ("on_textures by name", PaintRule("snow", on_textures=("Rock",)), L == 1),
    ("a name not on the map", PaintRule("rock", on_textures=("gravel",)), np.zeros((5, 5), dtype=bool)),
    ("ranges and mask", PaintRule("rock", height_min=100.0, on_textures=("sand",)), (H >= 100) & (L == 2)),
    ("invert with a mask", PaintRule("rock", height_min=100.0, codes=frozenset({0x1}), invert=True),
     (H >= 100) & (C != 0x1)),
    ("invert alone", PaintRule("rock", height_min=50.0, invert=True), H >= 50),
    ("no criterion", PaintRule("rock"), np.ones((5, 5), dtype=bool)),
]


@pytest.mark.parametrize("label, rule, expected", MATCH_CASES, ids=[c[0] for c in MATCH_CASES])
def test_match_table(label, rule, expected):
    got = paint_rules.match(rule, H, S, C, L, SLOTS_OF_NAME)
    assert got.dtype == bool and got.shape == (5, 5)
    assert np.array_equal(got, expected), label


def test_mask_texture_matches_every_slot_holding_it():
    """W_TempRockGrn02 held slots 1 and 10-13, and a rule on it matched slot 1 alone."""
    repeated_names = ("grass", "rock", "sand", "Rock")
    layers = np.arange(4, dtype=np.uint8).reshape(1, 4)
    flat = np.zeros((1, 4))
    got = paint_rules.match(PaintRule("grass", on_textures=("rock",)), flat, flat, None, layers,
                            paint_rules.slots_by_name(repeated_names))
    assert got.tolist() == [[False, True, False, True]]


def _compares_a_range(source):
    """Line numbers of comparisons in ``source`` where a rule range end (height_min ...) meets
    something other than a constant or another range end: a vertex judged
    against a range outside the one owner."""
    ranges = {"height_min", "height_max", "slope_min", "slope_max", "max_slope"}

    def names(node):
        return {n.id if isinstance(n, ast.Name) else n.attr
                for n in ast.walk(node) if isinstance(n, (ast.Name, ast.Attribute))}

    def constant(node):
        if isinstance(node, ast.UnaryOp):
            node = node.operand
        # Named module constants (UPPER_SNAKE) are constants too: the readability standard forbids bare numbers.
        return isinstance(node, ast.Constant) or (isinstance(node, ast.Name) and node.id.isupper())

    found = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Compare):
            continue
        operands = [node.left, *node.comparators]
        if any(names(o) & ranges for o in operands) and any(
                not constant(o) and not (names(o) & ranges) for o in operands):
            found.append(node.lineno)
    return found


def test_match_is_judge(monkeypatch):
    calls = []
    real = scatter.judge

    def recorder(filters, **inputs):
        calls.append((filters, sorted(inputs)))
        return real(filters, **inputs)
    monkeypatch.setattr(scatter, "judge", recorder)
    rule = PaintRule("rock", height_min=50.0, slope_max=45.0, codes=frozenset({0x1}), on_textures=("sand",))
    got = paint_rules.match(rule, H, S, C, L, SLOTS_OF_NAME)
    assert np.array_equal(got, (H >= 50) & (S <= 45) & (C == 0x1) & (L == 2))
    assert calls, "match must judge through scatter.judge"
    assert any(f.height_min == 50.0 and f.max_slope == 45.0 for f, _ in calls)
    assert any(f.codes == frozenset({0x1}) and f.slots == frozenset({2}) for f, _ in calls)
    calls.clear()
    paint_rules.match(PaintRule("rock", slope_min=10.0, slope_max=90.0), H, S, C, L, SLOTS_OF_NAME)
    assert [(f.slope_min, f.max_slope) for f, _ in calls] == [(10.0, 0.0)]     # a maximum of 90 is off
    # The single-owner guard: nothing else in tededit/ judges a vertex against a range.
    owners = {ROOT / "tededit" / "scatter.py", ROOT / "tededit" / "paint_rules.py"}
    found = [f"{path.relative_to(ROOT)}:{line}" for path in sorted((ROOT / "tededit").rglob("*.py"))
             if path not in owners for line in _compares_a_range(path.read_text(encoding="utf-8-sig"))]
    assert found == []
    # The scan sees a vertex plane judged against a range end, and lets
    # parameter checks (against a constant or the other end) pass.
    assert _compares_a_range("ok = world >= filters.height_min\nb = slope < r.slope_max * 2\n") == [1, 2]
    assert _compares_a_range("a = f.height_min > f.height_max\nb = slope_max >= 90.0\nc = f.max_slope > -1\n") == []


def run_plan(height, slope, codes, layers, rules, *, names=NAMES, locked=frozenset(), seed=1, editable=None):
    slots = paint_rules.resolve(rules, names, locked)
    editable = np.ones(layers.shape, dtype=bool) if editable is None else editable
    return paint_rules.plan(height, slope, codes, layers, rules, slots, paint_rules.slots_by_name(names),
                            locked, seed, editable, Progress(len(rules)))


def test_later_rules_on_top():
    layers = np.zeros((5, 5), dtype=np.uint8)
    rules = (PaintRule("rock"), PaintRule("sand", height_min=100.0))
    new, counts = run_plan(H, S, C, layers, rules)
    assert np.array_equal(new, np.where(H >= 100, 2, 1))
    assert counts == (int((H < 100).sum()), int((H >= 100).sum()))
    new, counts = run_plan(H, S, C, layers, (PaintRule("rock"), PaintRule("sand")))
    assert np.all(new == 2) and counts == (0, 25)


def test_rules_read_the_original_planes():
    layers = np.zeros((5, 5), dtype=np.uint8)
    layers[0, 0] = layers[2, 1] = 1                     # rock before the plan
    rules = (PaintRule("rock", slope_min=45.0), PaintRule("snow", on_textures=("rock",)))
    new, counts = run_plan(H, S, C, layers, rules)
    was_rock = layers == 1
    expected = np.where(was_rock, 3, np.where(S >= 45, 1, 0))
    assert np.array_equal(new, expected)
    assert counts == (int(((S >= 45) & ~was_rock).sum()), 2)


def test_blend_band():
    rows, cols = 64, 41
    col = np.tile(np.arange(cols), (rows, 1))
    hard = col < 20                                     # a step edge between columns 19 and 20
    rng = rng_for_stream(1, 0, "autopaint:0")
    assert np.array_equal(paint_rules.claims(hard, 0.0, rng), hard)
    inside = (20 - col) * 20.0                          # world distance to the edge, inside
    outside = (col - 19) * 20.0                         # and outside
    got = paint_rules.claims(hard, 100.0, rng_for_stream(1, 0, "autopaint:0"))
    assert got[hard & (inside > 50)].all()
    assert not got[~hard & (outside > 50)].any()
    band = (hard & (inside <= 50)) | (~hard & (outside <= 50))
    assert got[band].any() and not got[band].all()
    again = paint_rules.claims(hard, 100.0, rng_for_stream(1, 0, "autopaint:0"))
    other = paint_rules.claims(hard, 100.0, rng_for_stream(2, 0, "autopaint:0"))
    assert np.array_equal(got, again)
    assert not np.array_equal(got, other)
    assert MAX_BLEND == 400.0
    # The plan's blend is seeded the same way: one seed, the same claims twice.
    heights = col.astype(np.float64)
    flat = np.zeros((rows, cols))
    layers = np.zeros((rows, cols), dtype=np.uint8)
    rules = (PaintRule("rock", height_max=19.0, blend=100.0),)
    first = run_plan(heights, flat, None, layers, rules, seed=7)
    assert np.array_equal(first[0], run_plan(heights, flat, None, layers, rules, seed=7)[0])
    assert np.array_equal(first[0] == 1, paint_rules.claims(hard, 100.0, rng_for_stream(7, 0, "autopaint:0")))


def test_editable_and_locked_kept():
    layers = np.zeros((5, 5), dtype=np.uint8)
    layers[1, 3] = layers[3, 3] = 3                     # snow, a locked slot
    editable = np.ones((5, 5), dtype=bool)
    editable[:, :2] = False
    new, counts = run_plan(H, S, C, layers, (PaintRule("rock"),), locked=frozenset({3}), editable=editable)
    kept = ~editable | (layers == 3)
    assert np.array_equal(new[kept], layers[kept])
    assert np.all(new[~kept] == 1)
    assert counts == (int((~kept).sum()),)


RESOLVE_CASES = [
    ("unknown texture", (PaintRule("rock"), PaintRule("gravel")), NAMES, frozenset(),
     "Rule 2: the texture gravel has no slot on this map (give it a slot in Layer materials first)"),
    ("locked slot", (PaintRule("snow"),), NAMES, frozenset({3}), "Rule 1: slot 3 (snow) is locked"),
    ("a name in two slots", (PaintRule("rock"),), ("grass", "rock", "sand", "rock"), frozenset({3}), (1,)),
    ("case", (PaintRule("ROCK"), PaintRule("Sand")), NAMES, frozenset(), (1, 2)),
    ("no rules", (), NAMES, frozenset(), ()),
]


@pytest.mark.parametrize("label, rules, names, locked, expected", RESOLVE_CASES, ids=[c[0] for c in RESOLVE_CASES])
def test_resolve_refusals(label, rules, names, locked, expected):
    if isinstance(expected, str):
        with pytest.raises(RuleRefusal) as caught:
            paint_rules.resolve(rules, names, locked)
        assert str(caught.value) == expected
    else:
        assert paint_rules.resolve(rules, names, locked) == expected
    assert paint_rules.slot_names(("grass", "", None, "Rock", "rock")) == {"grass": 0, "rock": 3}


REFUSAL_CASES = [
    ("empty texture", PaintRule("  "), "Texture"),
    ("NaN", PaintRule("rock", height_min=math.nan), "Height min"),
    ("infinity", PaintRule("rock", blend=math.inf), "Blend"),
    ("min above max", PaintRule("rock", height_min=10.0, height_max=5.0), "Height min"),
    ("slope min above max", PaintRule("rock", slope_min=40.0, slope_max=30.0), "Slope min"),
    ("slope 95", PaintRule("rock", slope_max=95.0), "Slope max"),
    ("slope -1", PaintRule("rock", slope_min=-1.0), "Slope min"),
    ("slope max 0", PaintRule("rock", slope_max=0.0), "Slope max must be above 0"),
    ("blend -1", PaintRule("rock", blend=-1.0), "Blend"),
    ("blend 401", PaintRule("rock", blend=401.0), "Blend"),
    ("code 0x4000", PaintRule("rock", codes=frozenset({0x1, 0x4000})), "0x4000"),
]


@pytest.mark.parametrize("label, rule, named", REFUSAL_CASES, ids=[c[0] for c in REFUSAL_CASES])
def test_rule_refusal_table(label, rule, named):
    message = paint_rules.rule_refusal(rule)
    assert message and named in message, (label, message)


def test_rule_refusal_accepts_the_limits():
    for rule in (PaintRule("rock"), PaintRule("rock", slope_min=0.0, slope_max=90.0, blend=0.0),
                 PaintRule("rock", height_min=-5.0, height_max=-5.0, blend=MAX_BLEND,
                           codes=frozenset({0x1, 0x2, 0x20, 0x80, 0x100}), on_textures=("sand",), invert=True)):
        assert paint_rules.rule_refusal(rule) == ""


def test_plan_cancels(monkeypatch):
    judged = []
    real = paint_rules.match

    def counted(*args, **kwargs):
        judged.append(args)
        return real(*args, **kwargs)        # a plan that judged a rule fails the assertion, not a TypeError
    monkeypatch.setattr(paint_rules, "match", counted)
    progress = Progress(2)
    progress.cancel()
    rules = (PaintRule("rock"), PaintRule("sand"))
    layers = np.zeros((5, 5), dtype=np.uint8)
    with pytest.raises(Cancelled):
        paint_rules.plan(H, S, C, layers, rules, (1, 2), SLOTS_OF_NAME, frozenset(), 1,
                         np.ones((5, 5), dtype=bool), progress)
    assert judged == [] and progress.done == 0
