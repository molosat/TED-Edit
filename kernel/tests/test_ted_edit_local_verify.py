"""apply_edits(verify="local"): the fast path for length-preserving edits (RT3).

When every script entry replaces bytes with as many bytes, apply_edits splices
the replaced regions into the before image and returns the edited
copy-on-write tree instead of re-encoding and re-parsing the whole file.
Every planner refusal and semantic postcondition still runs, the replaced
regions and the edited nodes are checked locally (verify_local), and the two
whole-file gates move to verify_full, which the caller runs later (TED-Edit:
at idle and before every save).

What this file pins:
- every parse-reuse scenario has the same outcome under both modes, the local
  tree equals a fresh parse of its bytes, and the path that ran is reported;
- position independence, by random length-preserving edit chains on the
  fixtures and (with EAW_INSTALL) retail maps: the copy-on-write tree equals
  parse(after), spans and degradation offsets included, and the spliced bytes
  equal the full path's re-encoded bytes;
- each local gate refuses the fault it exists for, and verify_full and the
  check_sharing assertion catch what the local gates cannot see.
"""
import hashlib
import os
import random
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import test_ted_edit_parse_reuse as reuse  # noqa: E402
from eaw_formats import meg_format, ted_edit, ted_format, ted_objects  # noqa: E402
from eaw_formats import ted_family_edit as families  # noqa: E402
from eaw_formats.ted_edit import MoveObject, RotateObject, SetField  # noqa: E402


def _install_root():
    root = os.environ.get("EAW_INSTALL")
    return Path(root) if root else None


def _outcome(before, ops, kind, **options):
    """(text, after, tree): the outcome text as the parse-reuse goldens
    spell it, plus the bytes and returned tree when applied."""
    try:
        tree = ted_format.parse(before)
    except ted_format.TedParseError:
        tree = None
    try:
        after, results, after_tree = ted_edit.apply_edits(
            before, ops, kind=kind, before_tree=options.pop("before_tree", tree),
            return_tree=True, **options)
    except Exception as exc:  # noqa: BLE001 -- the refusal is the outcome
        return f"refused {type(exc).__name__}: {exc}", None, None
    return (f"applied {hashlib.sha256(after).hexdigest()} {results!r}",
            after, after_tree)


def _spans(tree):
    """(depth, type or mini id, span) of every node in pre-order."""
    out, stack = [], [(0, root) for root in reversed(tree.roots)]
    while stack:
        depth, node = stack.pop()
        out.append((depth, node.type_id, node.src_span))
        if isinstance(node.body, ted_format.ChunkBody):
            stack.extend((depth + 1, c) for c in reversed(node.body.children))
        elif isinstance(node.body, ted_format.MiniBody):
            out.extend((depth + 1, -m.mini_id, m.rel_span) for m in node.body.minis)
    return out


def _framing_kept(before, after):
    """Both images parse to trees of the same nodes at the same spans."""
    old, new = ted_format.parse(before), ted_format.parse(after)
    return _spans(old) == _spans(new) and old.degradations == new.degradations


def _assert_tree_is_the_parse(tree, after):
    """Dataclass equality covers every node's fields, spans included; on a
    mismatch, compare the span lists first for a readable failure."""
    fresh = ted_format.parse(after)
    if tree != fresh:
        assert _spans(tree) == _spans(fresh)
        assert tree.degradations == fresh.degradations
        assert tree.tail == fresh.tail
        assert tree == fresh
    assert tree.to_bytes(use_cache=False) == after
    assert tree.to_bytes(use_cache=True) is after or tree.to_bytes(use_cache=True) == after


# --- every parse-reuse scenario: same outcome, path reported -----------------

@pytest.mark.parametrize("scenario,source,kind,build", reuse.SCENARIOS,
                         ids=[s[0] for s in reuse.SCENARIOS])
def test_local_mode_keeps_every_outcome(scenario, source, kind, build):
    before = reuse._source(source)
    ops = build(before)
    full_text, full_after, full_tree = _outcome(before, ops, kind)
    try:
        supplied = ted_format.parse(before)
    except ted_format.TedParseError:
        shape = supplied = None
    else:
        shape = reuse._structure(supplied)
    text, after, tree = _outcome(before, ops, kind, verify="local",
                                 check_sharing=True, before_tree=supplied)
    assert text == full_text
    assert reuse._digest(text) == reuse.GOLDENS[scenario], text
    if supplied is not None:
        assert reuse._structure(supplied) == shape  # the before tree is untouched
    if after is None:
        return
    assert after == full_after
    remaining, _ = ted_edit.plan_ops(
        before, [ted_edit._normalize_object_op(before, op, kind) for op in ops], kind)
    script = ted_edit.derive_script(before, remaining)
    # The path that ran is on the tree: local exactly when the edit wrote
    # something and kept the file's framing (judged here from the two
    # parses, independently of the kernel's own eligibility test).
    expected_local = bool(script) and _framing_kept(before, after)
    assert tree.deferred_verification is expected_local
    if expected_local:
        assert tree is not full_tree and tree._source is after
        _assert_tree_is_the_parse(tree, after)
        fresh = ted_edit.verify_full(after, tree)
        assert fresh == tree and tree.deferred_verification is False
    elif script:
        assert tree == full_tree == ted_format.parse(after)
    else:
        assert after is before and tree is supplied


def test_local_mode_needs_return_tree_and_a_known_mode():
    before = reuse._land_three()
    ops = reuse._moves(2)(before)
    with pytest.raises(ValueError, match="return_tree=True"):
        ted_edit.apply_edits(before, ops, kind="land", verify="local")
    with pytest.raises(ValueError, match="verify must be"):
        ted_edit.apply_edits(before, ops, kind="land", return_tree=True, verify="fast")


def test_default_call_is_unchanged_by_the_new_parameters():
    before = reuse._land_three()
    ops = reuse._moves(3)(before)
    plain = ted_edit.apply_edits(before, ops, kind="land")
    explicit = ted_edit.apply_edits(before, ops, kind="land", verify="full")
    assert plain == explicit
    after, _, tree = ted_edit.apply_edits(before, ops, kind="land", return_tree=True)
    assert tree.deferred_verification is False and tree == ted_format.parse(after)


def test_a_local_tree_chains_as_the_next_before_tree():
    before = reuse._land_three()
    tree = ted_format.parse(before)
    for step in range(6):
        roster = reuse._roster(before)
        ops = [MoveObject(o.objectid, to=(o.position[0] + step, o.position[1], 1.0))
               for o in roster]
        expected, _ = ted_edit.apply_edits(before, ops, kind="land")
        before, _, tree = ted_edit.apply_edits(before, ops, kind="land", before_tree=tree,
                                               return_tree=True, verify="local")
        assert before == expected and tree.deferred_verification
        _assert_tree_is_the_parse(tree, before)


def test_a_length_change_takes_the_full_path():
    before = reuse._family_image()
    tree = ted_format.parse(before)
    after, _, out = ted_edit.apply_edits(
        before, [SetField("map.name", None, "A longer map name")], kind="land",
        before_tree=tree, return_tree=True, verify="local")
    assert len(after) != len(before)
    assert out.deferred_verification is False
    assert out == ted_format.parse(after)


# --- the randomised position-independence proof ------------------------------

_SEED = 20261023

_RETAIL = {
    "corellia": ("GameData", "_MP_LAND_CORELLIA.TED", 15),
    "naboo02": ("GameData", "_LAND_PLANET_NABOO_02.TED", 10),
    "kuat_rm01": ("GameData", "RM01_SPACE_PLANET_KUAT.TED", 30),
    "themaw": ("corruption", "_MP_SPACE_THEMAW.TED", 30),
    "kuat01": ("corruption", "_SPACE_PLANET_KUAT_01.TED", 30),
    "muunilinst": ("corruption", "_LAND_PLANET_MUUNILINST_01.TED", 5),
}
_RETAIL_CACHE = {}


def _retail(name):
    if name not in _RETAIL_CACHE:
        root = _install_root()
        if root is None or not root.exists():
            pytest.skip("set EAW_INSTALL to run the retail-map chains")
        game, entry, _ = _RETAIL[name]
        data = None
        for archive in ("maps.meg", "patch.meg", "patch2.meg"):
            matches = [p for p in (root / game / "Data").iterdir()
                       if p.name.lower() == archive]
            if not matches:
                continue
            meg = meg_format.parse(matches[0].read_bytes())
            for e in meg.entries:
                if e.name.upper().endswith("\\" + entry):
                    data = meg.read(e)
        if data is None:
            pytest.skip(f"{entry} not found under {root / game}")
        _RETAIL_CACHE[name] = data
    return _RETAIL_CACHE[name]


def _f32(rng, low, high):
    return struct.unpack("<f", struct.pack("<f", rng.uniform(low, high)))[0]


def _family_records(tree, name):
    try:
        node = families._node(tree, name)
        return getattr(families._read(node.body.payload, name), name)
    except Exception:  # noqa: BLE001 -- absent or unreadable family: no ops
        return []


# Map-level fixed-width fields the generator writes where the map has them:
# (name, target, value generator).
_SCALAR_FIELDS = [
    ("env.fog_start", {"env": 0}, lambda rng: _f32(rng, 0, 500)),
    ("env.sun_intensity", {"env": 0}, lambda rng: _f32(rng, 0, 2)),
    ("env.wind_heading", {"env": 0}, lambda rng: _f32(rng, 0, 360)),
    ("env.weather", {"env": 0}, lambda rng: rng.choice(["Clear", "Rain", "Snow"])),
    ("env.sun_diffuse", {"env": 0},
     lambda rng: tuple(rng.randint(0, 255) / 255 for _ in range(3))),
    ("terrain.water_table_height", None, lambda rng: _f32(rng, -20, 20)),
    ("terrain.layer_shininess", {"slot": 0}, lambda rng: _f32(rng, 1, 256)),
    ("terrain.layer_hard_edge", {"slot": 0}, lambda rng: rng.randint(0, 1)),
]

_OBJECT_FIELDS = [
    ("object.health", lambda rng: _f32(rng, 0.0, 1.0)),
    ("object.owner", lambda rng: rng.randint(0, 11)),
    ("object.enable_level", lambda rng: rng.randint(0, 255)),
    ("object.ai_usable", lambda rng: rng.randint(0, 1)),
    ("object.render_flags", lambda rng: rng.randint(0, 3)),
]


class _Edits:
    """Random edits whose encodings keep every length. Only targets the map
    has are drawn; refusals that still happen (an object without panel
    fields, a space map) must be identical on both paths."""

    def __init__(self, rng, before, kind):
        self.rng = rng
        self.land = kind == "land"  # the object panel fields are land-only
        tree = ted_format.parse(before)
        view = ted_edit.MapView(tree, kind=kind)
        self.objects = [o for o in ted_objects.objects_roster(tree)
                        if o.position is not None and o.rotation is not None]
        self.tracks = [(i, len(t.points)) for i, t in
                       enumerate(_family_records(tree, "tracks")) if t.points]
        self.zones = [z.zone_id for z in _family_records(tree, "zones")
                      if z.zone_id is not None]
        self.scalars = []
        for name, target, value in _SCALAR_FIELDS:
            try:
                present = view.get(name, target=target).state == "value"
            except Exception:  # noqa: BLE001 -- unreadable here: not drawn
                present = False
            if present:
                self.scalars.append((name, target, value))

    def batch(self):
        rng = self.rng
        kinds = ["move", "rotate", "back", "field", "scalar", "track", "zone"]
        weights = [6 if self.objects else 0, 4 if self.objects else 0,
                   3 if self.objects else 0,
                   3 if self.objects and self.land else 0, 2 if self.scalars else 0,
                   2 if self.tracks else 0, 2 if self.zones else 0]
        used = set()
        ops = []
        while not ops:
            for _ in range(rng.randint(1, 4)):
                ops.extend(getattr(self, rng.choices(kinds, weights)[0])(used))
        return ops

    def _pick_objects(self, used, most):
        free = [o for o in self.objects if o.objectid not in used]
        chosen = rng_sample(self.rng, free, self.rng.randint(1, most))
        used.update(o.objectid for o in chosen)
        return chosen

    def move(self, used):
        return [MoveObject(o.objectid, to=(_f32(self.rng, -2000, 2000),
                                           _f32(self.rng, -2000, 2000),
                                           _f32(self.rng, -50, 50)))
                for o in self._pick_objects(used, 30)]

    def rotate(self, used):
        return [RotateObject(o.objectid, to=(0.0, 0.0, _f32(self.rng, -360, 360)))
                for o in self._pick_objects(used, 30)]

    def back(self, used):
        """Objects back to where the chain started them: an earlier edit's
        before value, which a stale planning memo still holds (it would
        call the write already satisfied), or a no-op if never moved."""
        return [MoveObject(o.objectid, to=o.position) if self.rng.random() < 0.5
                else RotateObject(o.objectid, to=o.rotation)
                for o in self._pick_objects(used, 30)]

    def field(self, used):
        name, value = self.rng.choice(_OBJECT_FIELDS)
        return [SetField(name, {"objectid": o.objectid}, value(self.rng))
                for o in self._pick_objects(used, 5)]

    def scalar(self, used):
        name, target, value = self.rng.choice(self.scalars)
        if name in used:
            return []
        used.add(name)
        return [SetField(name, target, value(self.rng))]

    def track(self, used):
        if "track" in used:
            return []
        used.add("track")
        index, points = self.rng.choice(self.tracks)
        point = self.rng.randrange(points)
        if self.rng.random() < 0.5:
            return [ted_edit.SetPointWidth(index, point, _f32(self.rng, 1, 40))]
        return [ted_edit.MovePoint(index, point, (_f32(self.rng, -500, 500),
                                                  _f32(self.rng, -500, 500), 0.0))]

    def zone(self, used):
        if "zone" in used:
            return []
        used.add("zone")
        return [ted_edit.SetZoneCentre(self.rng.choice(self.zones),
                                       (_f32(self.rng, -900, 900),
                                        _f32(self.rng, -900, 900), 0.0))]


def rng_sample(rng, items, count):
    return rng.sample(items, min(count, len(items)))


def _kind_of(op):
    return op.field_name.split(".")[0] if isinstance(op, SetField) else type(op).__name__


def _chains(rng, before, kind, chains, length, *, check_sharing_every=1, seen=None,
            pin_path=True):
    """Run random edit chains; return (local steps, all steps).

    Each step applies one random batch twice from the same before bytes:
    the full path on a fresh parse, and the local path on the previous
    step's returned tree (a copy-on-write chain with rebased memos).
    ``seen`` collects the op kinds of the steps that took the local path;
    ``pin_path`` also requires the local path exactly when the framing was
    kept (two extra parses per step: fixtures only)."""
    local = total = 0
    for chain in range(chains):
        current = before
        tree = ted_format.parse(current)
        edits = _Edits(rng, current, kind)
        for step in range(length):
            ops = edits.batch()
            total += 1
            full_text, full_after, _ = _outcome(current, ops, kind)
            sharing = (total % check_sharing_every) == 0
            text, after, out = _outcome(current, ops, kind, before_tree=tree,
                                        verify="local", check_sharing=sharing)
            assert text == full_text, (chain, step, ops)
            if after is None:
                continue  # refused alike; the chain keeps its tree
            # Spliced bytes == the full path's to_bytes(use_cache=False).
            assert after == full_after, (chain, step, ops)
            if after is current:
                # Nothing written: the before tree itself comes back.
                assert out is tree, (chain, step, ops)
            elif pin_path:
                expected = _framing_kept(current, after)
                assert out.deferred_verification is expected, (chain, step, ops)
            if out.deferred_verification:
                local += 1
                _assert_tree_is_the_parse(out, after)
                if seen is not None:
                    seen.update(_kind_of(op) for op in ops)
            current, tree = after, out
        ted_edit.verify_full(current, tree)
    return local, total


_FIXTURE_CHAINS = [
    ("land_three", "land", 20, 5),
    ("land_panel", "land", 20, 5),
    ("space_three", "space", 15, 5),
    ("markers", "land", 15, 5),
    ("wind", "land", 10, 4),
    ("fog", "land", 10, 4),
    ("families", "land", 15, 5),
    ("zones", "land", 10, 4),
]


@pytest.mark.parametrize("source,kind,chains,length", _FIXTURE_CHAINS,
                         ids=[c[0] for c in _FIXTURE_CHAINS])
def test_random_length_preserving_chains_on_fixtures(source, kind, chains, length):
    rng = random.Random(f"{_SEED}-{source}")
    local, total = _chains(rng, reuse._source(source), kind, chains, length)
    assert total == chains * length
    # The point is the local path: most random batches must take it.
    assert local >= total // 2, (local, total)


@pytest.mark.parametrize("name", list(_RETAIL))
def test_random_length_preserving_chains_on_retail_maps(name):
    before = _retail(name)
    kind = "space" if "SPACE" in _RETAIL[name][1] else "land"
    steps = _RETAIL[name][2]
    rng = random.Random(f"{_SEED}-{name}")
    seen = set()
    local, total = _chains(rng, before, kind, max(1, steps // 5), min(5, steps),
                           check_sharing_every=5, seen=seen, pin_path=False)
    assert local >= total // 2, (local, total)
    assert {"MoveObject", "RotateObject"} & seen, seen
    if kind == "land" and steps >= 10:
        assert {"env", "terrain"} & seen, seen


def _header_slack_map(slack, *, seeded):
    """The base-position markers map with a header mini 0x12 of ``slack``
    bytes: non-canonical input, which bookkeeping rewrites to one byte."""
    tree = ted_format.parse(reuse._markers(seeded=seeded))
    minis = tree.roots[0].body.minis
    minis[:] = [m for m in minis if m.mini_id != 0x12]
    minis.append(ted_format.MiniNode(0x12, b"\0" * slack, ted_format.RelSpan(0, 0)))
    return tree.to_bytes()


def test_a_reframing_edit_of_equal_length_takes_the_full_path():
    """a review of 20e3f59 (P2): bookkeeping shrinks a 29-byte header
    mini 0x12 to one byte and inserts the 28-byte c:3 root right after it,
    in one Replace of unchanged length. Every span after it is stale, so
    the local path must not take it: the full path runs, with the same
    outcome as verify="full"."""
    before = _header_slack_map(29, seeded=False)
    ops = reuse._move_first_marker(before)
    full_text, full_after, full_tree = _outcome(before, ops, "land")
    text, after, tree = _outcome(before, ops, "land", verify="local", check_sharing=True)
    assert text == full_text and text.startswith("applied")
    assert after == full_after and len(after) == len(before)
    assert not _framing_kept(before, after)
    assert tree.deferred_verification is False
    assert tree == full_tree == ted_format.parse(after)
    # Its script is all same-length Replaces: the length test alone passes it.
    remaining, _ = ted_edit.plan_ops(before, ops, "land")
    assert ted_edit._length_preserving(ted_edit.derive_script(before, remaining))
    # The next edit on the result keeps the framing and is local again.
    again, _, out = ted_edit.apply_edits(
        after, [MoveObject(1, to=(5.0, 6.0, 7.0))], kind="land", before_tree=tree,
        return_tree=True, verify="local")
    assert out.deferred_verification
    _assert_tree_is_the_parse(out, again)


@pytest.mark.parametrize("seeded", [False, True], ids=["unseeded", "seeded"])
def test_random_chains_on_header_slack_maps(seeded):
    """Random marker edits on maps whose header mini 0x12 has random slack
    (and the one length that hides the reframing in a single Replace)."""
    rng = random.Random(f"{_SEED}-slack-{seeded}")
    for slack in [29, 1, 0] + [rng.randint(0, 60) for _ in range(9)]:
        local, total = _chains(rng, _header_slack_map(slack, seeded=seeded), "land", 2, 4)
        assert total == 8


def test_the_fixture_chains_cover_every_edit_kind():
    """Guard the generator: on the fixtures alone, the local path runs
    moves, rotations, object and env fields, track and zone writes."""
    seen = set()
    for source, kind, _, _ in _FIXTURE_CHAINS:
        _chains(random.Random(f"{_SEED}-{source}"), reuse._source(source), kind, 3, 4,
                seen=seen)
    assert {"MoveObject", "RotateObject", "object", "env", "SetPointWidth",
            "MovePoint", "SetZoneCentre"} <= seen, seen


def test_moving_back_after_a_local_edit_is_not_already_satisfied():
    """Planning on a local tree reads the edited payloads: moving an object
    back to where it was before the previous edit writes it."""
    before = reuse._land_three()
    tree = ted_format.parse(before)
    o = reuse._roster(before)[0]
    moved, _, tree = ted_edit.apply_edits(
        before, [MoveObject(o.objectid, to=(9.0, 9.0, 9.0))], kind="land",
        before_tree=tree, return_tree=True, verify="local")
    back, results, tree = ted_edit.apply_edits(
        moved, [MoveObject(o.objectid, to=o.position)], kind="land",
        before_tree=tree, return_tree=True, verify="local")
    assert [r.status for r in results] == ["applied"]
    assert back == before
    _assert_tree_is_the_parse(tree, back)


# --- each local gate refuses its fault ---------------------------------------

def _fault(monkeypatch, tamper):
    """Run derivation, then ``tamper(script, private)`` before the gates."""
    original = ted_edit._derive_script_and_tree

    def tampered(*args, **kwargs):
        script, private = original(*args, **kwargs)
        return tamper(script, private), private

    monkeypatch.setattr(ted_edit, "_derive_script_and_tree", tampered)


def _local(before, ops, kind="land", **options):
    return ted_edit.apply_edits(before, ops, kind=kind, before_tree=ted_format.parse(before),
                                return_tree=True, verify="local", **options)


def _first_mini_write(script, private):
    """The Replace of one owned mini payload, and that mini."""
    for node in private._owned.values():
        if isinstance(node.body, ted_format.MiniBody):
            for mini in node.body.minis:
                start = ted_format.mini_span(node, mini).offset + 1
                for entry in script:
                    if entry.start == start and len(mini.payload) >= 4:
                        return entry, node, mini
    raise AssertionError("no owned mini write")


def test_splice_identity_is_checked(monkeypatch):
    """A splice that changes a byte inside a node the edit does not touch
    (no header, no edited node): only the identity gate sees it."""
    before = reuse._land_three()
    splice = ted_edit._splice

    def corrupting(before_bytes, script):
        after = bytearray(splice(before_bytes, script))
        tree = ted_format.parse(before_bytes)
        last = tree.find_all(ted_objects.OBJECT_LIST_PATH)[0].body.children[-1]
        offset = last.src_span.offset + last.src_span.length - 1
        after[offset] ^= 1
        return bytes(after)

    monkeypatch.setattr(ted_edit, "_splice", corrupting)
    with pytest.raises(ted_edit.UnexpectedBytes, match="untouched (before|trailing) interval"):
        _local(before, [MoveObject(1001, to=(1.0, 2.0, 3.0))])


def test_payload_postcondition_runs_locally(monkeypatch):
    """Derivation writing other bytes than planned, consistently in the tree
    and the script: identity and re-decode agree, only the payload
    postcondition refuses."""
    before = reuse._land_three()

    def tamper(script, private):
        entry, node, mini = _first_mini_write(script, private)
        payload = bytes([mini.payload[0] ^ 1]) + mini.payload[1:]
        index = node.body.minis.index(mini)
        node.body.minis[index] = ted_format.MiniNode(mini.mini_id, payload, mini.rel_span)
        return [ted_edit.Replace(e.start, e.end, bytes([len(payload)]) + payload)
                if e is entry else e for e in script]

    _fault(monkeypatch, tamper)
    with pytest.raises(ted_edit.PostconditionFailed, match="read-back payload differs"):
        _local(before, reuse._moves(1)(before))


def test_family_postconditions_run_locally(monkeypatch):
    before = reuse._family_image()
    ops = reuse._track_width(before)
    _, _, tree = _local(before, ops)
    assert tree.deferred_verification  # this op is a local-path op

    def failing(after_ted, planned):
        raise ted_edit.PostconditionFailed("family readback")

    monkeypatch.setattr(ted_edit, "verify_batch", failing)
    with pytest.raises(ted_edit.PostconditionFailed, match="family readback"):
        _local(before, ops)


def test_tree_not_matching_the_bytes_is_refused(monkeypatch):
    """The tree changed without a script entry: the re-decode refuses."""
    before = reuse._land_three()

    def tamper(script, private):
        entry, node, mini = _first_mini_write(script, private)
        index = node.body.minis.index(mini)
        node.body.minis[index] = ted_format.MiniNode(
            mini.mini_id, bytes([mini.payload[0] ^ 1]) + mini.payload[1:], mini.rel_span)
        return script

    _fault(monkeypatch, tamper)
    with pytest.raises(ted_edit.PostconditionFailed, match="re-decode"):
        _local(before, reuse._moves(1)(before))


def test_script_entry_on_a_shared_node_is_refused(monkeypatch):
    before = reuse._land_three()

    def tamper(script, private):
        # Rewrite bytes of the last object record, which no op owns.
        last = private.tree.find_all(ted_objects.OBJECT_LIST_PATH)[0].body.children[-1]
        assert not private.owns(last)
        start = last.src_span.offset + last.src_span.length - 1
        old = before[start:start + 1]
        return sorted(script + [ted_edit.Replace(start, start + 1, bytes([old[0] ^ 1]))],
                      key=lambda e: e.start)

    _fault(monkeypatch, tamper)
    with pytest.raises(ted_edit.UnexpectedBytes, match="shares with the before tree"):
        _local(before, [MoveObject(1001, to=(1.0, 2.0, 3.0))])


def _tampered_local(before, ops, tamper, kind="land"):
    """verify_local called directly on a tampered derivation, past the
    eligibility test apply_edits makes first: the local gates' own
    defence against what that test already diverts to the full path."""
    tree = ted_format.parse(before)
    remaining, _ = ted_edit.plan_ops(before, ops, kind, ted=tree)
    script, private = ted_edit._derive_script_and_tree(before, remaining, ted=tree)
    script = tamper(script, private)
    after = ted_edit._splice(before, script)
    ted_edit.verify_local(before, after, script, private, remaining)


def _assert_full_path_taken(before, ops):
    after, _, tree = _local(before, ops)
    assert tree.deferred_verification is False
    assert tree == ted_format.parse(after)
    assert after == ted_edit.apply_edits(before, ops, kind="land")[0]


def _shift_span(script, private):
    entry, node, mini = _first_mini_write(script, private)
    node.src_span = ted_format.SrcSpan(node.src_span.offset + 1, node.src_span.length)
    return script


def test_a_header_out_of_place_is_refused(monkeypatch):
    before = reuse._land_three()
    ops = reuse._moves(1)(before)
    with pytest.raises(ted_edit.UnexpectedBytes, match="frame"):
        _tampered_local(before, ops, _shift_span)
    # apply_edits sees the moved span first and takes the full path, whose
    # tree is the read-back parse.
    _fault(monkeypatch, _shift_span)
    _assert_full_path_taken(before, ops)


def test_size_word_of_an_edited_chunk_is_checked(monkeypatch):
    before = reuse._land_three()

    def tamper(script, private):
        entry, node, mini = _first_mini_write(script, private)
        node.raw_size_word ^= 0x80000000
        return script

    _fault(monkeypatch, tamper)
    with pytest.raises(ted_edit.UnexpectedBytes, match="size word"):
        _local(before, reuse._moves(1)(before))


def _extra_degradation(script, private):
    entry, node, mini = _first_mini_write(script, private)
    path = None
    for p, n in _owned_paths(private.tree, private):
        if n is node:
            path = p
    private.tree.degradations.append(ted_format.Degradation(path, node.src_span.offset))
    return script


def test_degradation_record_is_checked(monkeypatch):
    before = reuse._land_three()
    ops = reuse._moves(1)(before)
    with pytest.raises(ted_edit.PostconditionFailed, match="degradation record"):
        _tampered_local(before, ops, _extra_degradation)
    _fault(monkeypatch, _extra_degradation)
    _assert_full_path_taken(before, ops)


@pytest.mark.parametrize("change", ["insert_root", "remove_child", "mini_length",
                                    "raw_length", "chunk_span", "body_kind",
                                    "foreign_root", "swapped_roots"])
def test_framing_criterion_rejects_each_structural_change(change):
    """_framing_preserved, case by case, on a correct move's derivation."""
    before = reuse._land_three()
    tree = ted_format.parse(before)
    remaining, _ = ted_edit.plan_ops(before, reuse._moves(1)(before), "land", ted=tree)
    script, private = ted_edit._derive_script_and_tree(before, remaining, ted=tree)
    assert ted_edit._local_eligible(script, private)
    entry, node, mini = _first_mini_write(script, private)
    record_list = private.tree.find_all(ted_objects.OBJECT_LIST_PATH)[0]
    if change == "foreign_root":
        # An equal node that is neither the before tree's nor its copy.
        old = private.tree.roots[0]
        private.tree.roots[0] = ted_format.ChunkNode(
            old.type_id, old.raw_size_word, old.body, old.src_span)
    elif change == "swapped_roots":
        roots = private.tree.roots
        roots[0], roots[1] = roots[1], roots[0]
    elif change == "insert_root":
        private.tree.roots.append(ted_format.ChunkNode(
            9, 0, ted_format.RawBody(b""), ted_format.SrcSpan(len(before), 8)))
    elif change == "remove_child":
        del record_list.body.children[-1]
    elif change == "mini_length":
        index = node.body.minis.index(mini)
        node.body.minis[index] = ted_format.MiniNode(
            mini.mini_id, mini.payload + b"\0", mini.rel_span)
    elif change == "raw_length":
        path = ((("c", 1), 0), (("c", 0x102), 0), (("c", 0), 0))  # a raw leaf
        private.own(path)
        raw, _, _ = ted_edit._locate_occurrence(private.tree, path)
        assert private.owns(raw) and isinstance(raw.body, ted_format.RawBody)
        raw.body = ted_format.RawBody(raw.body.payload + b"\0")
    elif change == "chunk_span":
        node.src_span = ted_format.SrcSpan(node.src_span.offset, node.src_span.length + 1)
    else:
        node.body = ted_format.RawBody(b"".join(
            bytes((m.mini_id, len(m.payload))) + m.payload for m in node.body.minis))
    assert not ted_edit._framing_preserved(private)
    assert not ted_edit._local_eligible(script, private)


def test_eligibility_also_needs_same_length_replaces():
    """With the framing kept, a script entry that is a Delete, or a Replace
    of another length, still sends the edit to the full path."""
    before = reuse._land_three()
    tree = ted_format.parse(before)
    remaining, _ = ted_edit.plan_ops(before, reuse._moves(1)(before), "land", ted=tree)
    script, private = ted_edit._derive_script_and_tree(before, remaining, ted=tree)
    assert ted_edit._local_eligible(script, private)
    first = script[0]
    for odd in (ted_edit.Delete(first.start, first.end),
                ted_edit.Replace(first.start, first.end, first.new_bytes + b"\0")):
        assert not ted_edit._local_eligible([odd] + script[1:], private)


def _owned_paths(tree, private):
    stack = [((("c", r.type_id),), r) for r in tree.roots]
    while stack:
        path, node = stack.pop()
        if not private.owns(node):
            continue
        yield path, node
        if isinstance(node.body, ted_format.ChunkBody):
            stack.extend((path + (("c", c.type_id),), c) for c in node.body.children)


def test_shared_node_mutation_is_caught_by_check_sharing_and_verify_full(monkeypatch):
    """A derivation bug that mutates a node shared with the before tree,
    without a script entry, is invisible to the local gates (they skip shared
    nodes by design); check_sharing refuses it at once and verify_full later."""
    before = reuse._land_three()

    def tamper(script, private):
        last = private.tree.find_all(ted_objects.OBJECT_LIST_PATH)[0].body.children[-1]
        transform = last.body.children[-1].body.children[0]
        assert not private.owns(last)
        mini = transform.body.minis[-1]
        transform.body.minis[-1] = ted_format.MiniNode(
            mini.mini_id, bytes([mini.payload[0] ^ 1]) + mini.payload[1:], mini.rel_span)
        return script

    _fault(monkeypatch, tamper)
    ops = [MoveObject(1001, to=(1.0, 2.0, 3.0))]
    with pytest.raises(ted_edit.PostconditionFailed, match="copy-on-write"):
        _local(before, ops, check_sharing=True)
    after, _, tree = _local(before, ops)
    assert tree.deferred_verification
    with pytest.raises(ted_edit.UnexpectedBytes, match="re-encode"):
        ted_edit.verify_full(after, tree)
    assert tree.deferred_verification


def test_verify_full_catches_a_span_only_difference():
    """Equal encodings but another tree (a shifted span): the re-encode
    passes, the re-parse comparison refuses."""
    before = reuse._land_three()
    after, _, tree = _local(before, reuse._moves(2)(before))
    last = tree.find_all(ted_objects.OBJECT_LIST_PATH)[0].body.children[-1]
    shifted = ted_format.SrcSpan(last.src_span.offset, last.src_span.length + 1)
    original_span = last.src_span
    last.src_span = shifted
    try:
        assert tree.to_bytes(use_cache=False) == after
        with pytest.raises(ted_edit.PostconditionFailed, match="another tree"):
            ted_edit.verify_full(after, tree)
    finally:
        last.src_span = original_span
    assert ted_edit.verify_full(after, tree) == tree
    with pytest.raises(ValueError, match="other bytes"):
        ted_edit.verify_full(before, tree)


def test_check_sharing_passes_on_a_correct_derivation():
    before = reuse._land_three()
    tree = ted_format.parse(before)
    shape = reuse._structure(tree)
    ted_edit.apply_edits(before, reuse._moves(3)(before), kind="land", before_tree=tree,
                         return_tree=True, verify="local", check_sharing=True)
    ted_edit.apply_edits(before, reuse._delete_teamed(before), kind="land",
                         before_tree=tree, check_sharing=True)
    assert reuse._structure(tree) == shape


def test_copy_on_write_check_sharing_detects_in_place_and_replaced_nodes():
    tree = ted_format.parse(reuse._land_three())
    record = tree.find_all(ted_objects.OBJECT_LIST_PATH)[0].body.children[0]
    view = ted_format.CopyOnWrite(tree, check_sharing=True)
    view.check_sharing()
    payload = record.body.children[0].body.minis[0].payload
    record.body.children[0].body.minis[0].payload = bytes(bytearray(payload))  # equal, not identical
    with pytest.raises(ted_format.SharedNodeMutated):
        view.check_sharing()
    record.body.children[0].body.minis[0].payload = payload
    view.check_sharing()
    with pytest.raises(ValueError):
        ted_format.CopyOnWrite(tree).check_sharing()


# --- rebased planning memos ----------------------------------------------------

def test_the_local_tree_gets_rebased_memos_equal_to_a_fresh_walk(monkeypatch):
    before = reuse._land_three()
    tree = ted_format.parse(before, sealed=True)  # memos are kept for sealed trees only
    ops = reuse._moves(2)(before)
    after, _, out = ted_edit.apply_edits(before, ops, kind="land", before_tree=tree,
                                         return_tree=True, verify="local")
    memos = ted_edit._TREE_MEMOS[id(out)][1]
    fresh = ted_edit.MapView(out, kind="land")
    for key, candidates in memos.walks.items():
        assert [(id(n), p) for n, p in candidates] == \
            [(id(n), p) for n, p in fresh._walk(key)]
    for key, verdict in memos.degraded.items():
        assert fresh._path_is_degraded(key) is verdict
    # A move does not touch OBJECTIDs: the index is carried over.
    assert memos.object_index is ted_edit._TREE_MEMOS[id(tree)][1].object_index
    # The next plan on the local tree walks nothing and plans as on a parse.
    walks = []
    monkeypatch.setattr(ted_edit.MapView, "_walk_chunks",
                        lambda self, path: walks.append(path) or [])
    second = reuse._moves(3)(after)
    planned = ted_edit.plan_ops(after, second, "land", ted=out)
    assert walks == []
    monkeypatch.undo()
    assert repr(planned) == repr(ted_edit.plan_ops(after, second, "land",
                                                   ted=ted_format.parse(after)))
