"""Local staging of length-changing edits (RT5, 2026-10-24).

apply_edits(verify="local") and synthesize(verify="local") on a sealed
before tree build the after bytes and the after tree from the edited
copy-on-write view (ted_format.restage) instead of encoding the whole tree
and parsing the result: untouched nodes are slices of the before bytes,
edited and new nodes are encoded, nodes whose offset moved are re-spanned.
Every planner refusal, the script identity gate and every semantic
postcondition still run; the whole-file re-encode and re-parse are left to
verify_full (TED-Edit: at idle and before every save).

What this file pins:
- every parse-reuse scenario (apply_edits and synthesize) has the same
  outcome on a sealed tree under both modes, and every edit that wrote
  something took a local path whose tree equals parse(after), spans and
  degradation offsets included, and passes verify_full;
- the same, by length-changing edit kind, on fixtures, retail maps
  (EAW_INSTALL) and a large real map (TED_LARGE_MAP, a path to a .ted);
- seeded random chains of mixed length-changing and length-preserving
  edits, each step against the full path on a fresh parse, each local step
  planned on the previous step's tree;
- each restage criterion: a view it cannot prove takes the full path, a
  before tree that differs from its bytes where the edit rewrites it is
  refused, a script the bytes do not satisfy and a failed postcondition are
  refused, and verify_full catches what the local checks leave to it.
"""
import os
import random
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import test_ted_edit_local_verify as rt3  # noqa: E402
import test_ted_edit_parse_reuse as reuse  # noqa: E402
import test_ted_populate_parse_reuse as populate_reuse  # noqa: E402
from eaw_formats import (  # noqa: E402
    ted_edit, ted_format, ted_objects, ted_populate, ted_templates, ted_tracks,
)
from eaw_formats import ted_family_edit as families  # noqa: E402
from eaw_formats import ted_hint_zones  # noqa: E402
from eaw_formats.crc import eaw_crc32  # noqa: E402
from eaw_formats.ted_edit import DeleteObject, MoveObject, SetField  # noqa: E402
from test_ted_edit_families import (  # noqa: E402
    CASES as FAMILY_CASES, decal_expected, image as family_image, pass30_image,
)
from test_ted_populate import EVIDENCE  # noqa: E402

_SEED = 20261024


def _sealed(data):
    return ted_format.parse(data, sealed=True)


def _outcome(before, ops, kind, **options):
    return rt3._outcome(before, ops, kind, **options)


def _local(before, ops, kind="land", *, tree=None, **options):
    tree = _sealed(before) if tree is None else tree
    return ted_edit.apply_edits(before, ops, kind=kind, before_tree=tree, return_tree=True,
                                verify="local", **options)


def _restaged(before, after):
    """Whether the bytes took the RT5 path rather than RT3's: a length or
    framing change (judged from the two parses, not the kernel's test)."""
    return len(after) != len(before) or not rt3._framing_kept(before, after)


def _assert_local_tree(tree, after):
    assert tree.deferred_verification is True
    assert ted_format.is_sealed(tree) and tree._source is after
    rt3._assert_tree_is_the_parse(tree, after)
    assert ted_format.can_reuse(tree, after)


def _assert_verifies(tree, after):
    fresh = ted_edit.verify_full(after, tree)
    assert fresh == tree and tree.deferred_verification is False


def _assert_same_as_full(before, ops, kind, *, tree=None, expect_restage=True,
                         check_sharing=True):
    """The local path on a sealed tree against the full path on a fresh
    parse: same outcome text; when applied, same bytes, a local tree equal
    to the parse, verify_full passes. Returns (after, tree)."""
    full_text, full_after, _ = _outcome(before, ops, kind)
    tree = _sealed(before) if tree is None else tree
    shape = reuse._structure(tree)
    text, after, out = _outcome(before, ops, kind, before_tree=tree, verify="local",
                                check_sharing=check_sharing)
    assert text == full_text, (text, full_text)
    assert reuse._structure(tree) == shape  # the before tree is untouched
    if after is None:
        return None, None
    assert after == full_after
    if after is before:
        assert out is tree
        return after, out
    _assert_local_tree(out, after)
    if expect_restage:
        assert _restaged(before, after)
    return after, out


# --- every parse-reuse scenario on a sealed tree -----------------------------

@pytest.mark.parametrize("scenario,source,kind,build", reuse.SCENARIOS,
                         ids=[s[0] for s in reuse.SCENARIOS])
def test_every_edit_scenario_is_local_on_a_sealed_tree(scenario, source, kind, build):
    before = reuse._source(source)
    ops = build(before)
    try:
        tree = _sealed(before)
    except ted_format.TedParseError:
        tree = None
    full_text, full_after, _ = _outcome(before, ops, kind)
    text, after, out = _outcome(before, ops, kind, before_tree=tree, verify="local",
                                check_sharing=tree is not None)
    assert text == full_text
    assert reuse._digest(text) == reuse.GOLDENS[scenario], text
    if after is None or after is before:
        return
    assert after == full_after
    # Whatever it wrote, it was staged locally: by RT3's path when every
    # length and the framing were kept, by restage otherwise.
    _assert_local_tree(out, after)
    _assert_verifies(out, after)


@pytest.mark.parametrize("scenario,source,index,build,patches,kwargs",
                         populate_reuse.SCENARIOS,
                         ids=[s[0] for s in populate_reuse.SCENARIOS])
def test_every_place_scenario_is_local_on_a_sealed_tree(scenario, source, index, build,
                                                        patches, kwargs, monkeypatch):
    before = populate_reuse._source(source)
    jobs, idx = build(before), index(before)
    populate_reuse._patch(monkeypatch, patches)
    full = populate_reuse._outcome(before, jobs, idx, kwargs)
    tree = _sealed(before)
    shape = reuse._structure(tree)
    try:
        result = ted_populate.synthesize(before, jobs, idx, evidence=EVIDENCE, tree=tree,
                                         verify="local", **kwargs)
    except Exception:  # noqa: BLE001 -- refused alike, see the outcome text
        result = None
    local = populate_reuse._outcome(before, jobs, idx, kwargs, tree=_sealed(before),
                                    verify="local")
    assert local == full
    assert populate_reuse._digest(local) == populate_reuse.GOLDENS[scenario], local
    assert reuse._structure(tree) == shape
    if result is None:
        return
    staged, out = result.staged_bytes, result.staged_tree
    if staged == before:
        return
    _assert_local_tree(out, staged)
    _assert_verifies(out, staged)


# --- by edit kind, on fixtures ------------------------------------------------

def _degraded_land_three():
    """land_three with a degraded c:1/c:103 (a minis path whose body does
    not tile) after the object list: deletions move a degradation."""
    tree = ted_format.parse(reuse._land_three())
    root = next(r for r in tree.roots if r.type_id == 1)
    root.body.children.append(ted_format.ChunkNode(
        0x103, 1, ted_format.RawBody(b"\x05"), ted_format.SrcSpan(0, 0)))
    data = tree.to_bytes()
    assert [d.path for d in ted_format.parse(data).degradations] == [(("c", 1), ("c", 0x103))]
    return data


_KIND_CASES = [
    # (id, source, kind, op builder)
    ("delete_teamed", reuse._land_three, "land", reuse._delete_teamed),
    ("delete_untouched_team", reuse._land_three, "land",
     lambda d: [DeleteObject(1002)]),
    ("delete_all", reuse._land_three, "land", reuse._delete_all),
    ("delete_last", reuse._land_one, "land", reuse._delete_all),
    ("delete_and_move", reuse._land_three, "land", reuse._delete_and_move),
    ("delete_space", reuse._space_three, "space", lambda d: [DeleteObject(40328)]),
    ("delete_marker", reuse._markers, "land", reuse._delete_first_marker),
    ("create_c3_root", lambda: reuse._markers(seeded=False), "land", reuse._move_first_marker),
    ("delete_moves_a_degradation", _degraded_land_three, "land", lambda d: [DeleteObject(1001)]),
    ("map_name_longer", reuse._family_image, "land",
     lambda d: [SetField("map.name", None, "A much longer map name")]),
    ("map_name_shorter", reuse._family_image, "land", lambda d: [SetField("map.name", None, "N")]),
    ("family_batch", reuse._family_image, "land", reuse._family_batch),
    ("family_mix", reuse._family_image, "land",
     lambda d: [ted_edit.AddDecal((1.0, 2.0, 0.0)), SetField("map.name", None, "Mix")]),
    ("zone_geometry", reuse._zones, "land", reuse._zone_geometry),
    ("zone_membership", reuse._zones, "land", reuse._zone_membership),
    ("zone_paint", reuse._zones, "land",
     lambda d: [ted_edit.PaintZoneCells(9, ((0, 0), (5, 3), (4, 3)))]),
    ("zone_erase", reuse._zones, "land", lambda d: [ted_edit.EraseZoneCells(7, ((1, 2),))]),
    ("zone_reset", reuse._zones, "land", reuse._zone_reset),
    ("zone_autoconnect", reuse._autoconnect, "land", reuse._auto_connect),
    ("zone_generate", reuse._autoconnect, "land", reuse._generate_zones),
] + [(f"family_{label}", family_image, "land", (lambda make: lambda d: [make(d)])(make))
     for label, make in FAMILY_CASES]


@pytest.mark.parametrize("label,source,kind,build", _KIND_CASES,
                         ids=[c[0] for c in _KIND_CASES])
def test_each_edit_kind_matches_the_full_path(label, source, kind, build):
    before = source()
    after, tree = _assert_same_as_full(before, build(before), kind, expect_restage=False)
    assert after is not None and after is not before, label
    _assert_verifies(tree, after)


def test_the_kind_cases_cover_length_changes_of_every_family():
    changed = set()
    for label, source, kind, build in _KIND_CASES:
        before = source()
        after, _, tree = _local(before, build(before), kind)
        if _restaged(before, after):
            changed.add(label)
    assert {"delete_teamed", "delete_all", "delete_space", "create_c3_root",
            "delete_moves_a_degradation", "map_name_longer", "map_name_shorter",
            "zone_paint", "zone_erase", "zone_membership", "family_add_decal",
            "family_delete_decal", "family_add_point", "family_delete_point",
            "family_add_track", "family_delete_track", "family_zone_name",
            "family_add_hint", "family_remove_hint"} <= changed, changed


def test_a_moved_degradation_keeps_its_record():
    before = _degraded_land_three()
    after, _, tree = _local(before, [DeleteObject(1001)])
    old = ted_format.parse(before).degradations[0]
    new = tree.degradations[0]
    assert new.path == old.path and new.offset < old.offset
    assert tree.degradations == ted_format.parse(after).degradations


def test_length_preserving_edits_keep_rt3s_path_and_memos():
    before = reuse._land_three()
    tree = _sealed(before)
    after, _, out = _local(before, reuse._moves(2)(before), tree=tree)
    assert out.deferred_verification and len(after) == len(before)
    assert ted_edit._memo_entry(out) is not None  # rebased memos: RT3's path ran
    # A length change from the same tree is restaged, with no memos carried.
    after, _, out = _local(before, [DeleteObject(1002)], tree=tree)
    assert out.deferred_verification and ted_edit._memo_entry(out) is None


def test_chained_length_changes_plan_on_the_previous_tree():
    before = reuse._land_three()
    tree = _sealed(before)
    steps = [[DeleteObject(1002)], [MoveObject(1003, to=(1.0, 2.0, 3.0))],
             [DeleteObject(1003), MoveObject(1001, to=(4.0, 5.0, 6.0))],
             [DeleteObject(1001)]]
    for ops in steps:
        expected, _ = ted_edit.apply_edits(before, ops, kind="land")
        before, _, tree = _local(before, ops, tree=tree)
        assert before == expected
        _assert_local_tree(tree, before)
    _assert_verifies(tree, before)


def test_an_unsealed_before_tree_takes_the_full_path_untouched():
    before = reuse._land_three()
    tree = ted_format.parse(before)
    shape = reuse._structure(tree)
    after, _, out = ted_edit.apply_edits(before, [DeleteObject(1002)], kind="land",
                                         before_tree=tree, return_tree=True, verify="local")
    assert out.deferred_verification is False and out == ted_format.parse(after)
    assert reuse._structure(tree) == shape


def test_the_default_mode_is_unchanged_for_length_changes():
    before = reuse._land_three()
    tree = _sealed(before)
    plain = ted_edit.apply_edits(before, [DeleteObject(1002)], kind="land")
    after, results, out = ted_edit.apply_edits(before, [DeleteObject(1002)], kind="land",
                                               before_tree=tree, return_tree=True)
    assert (after, results) == plain and out.deferred_verification is False


# --- synthesize ---------------------------------------------------------------

def _place(before, jobs, index, tree, **options):
    return ted_populate.synthesize(before, jobs, index, evidence=EVIDENCE, tree=tree, **options)


def test_place_local_needs_a_sealed_tree_of_the_bytes():
    before = populate_reuse._source("land_one")
    jobs = [populate_reuse._job()]
    index = ted_templates.TemplateIndex(editor_build=populate_reuse.BUILD,
                                        templates=dict(populate_reuse.INDEX.templates))
    full = _place(before, jobs, index, None)
    for tree in (None, ted_format.parse(before)):
        result = _place(before, jobs, index, tree, verify="local")
        assert result == full and result.staged_tree.deferred_verification is False
        assert ted_format.is_sealed(result.staged_tree)  # the gate's parse is sealed
    result = _place(before, jobs, index, _sealed(before), verify="local")
    assert result == full and result.staged_tree.deferred_verification is True
    with pytest.raises(ValueError, match="verify must be"):
        _place(before, jobs, index, None, verify="fast")


def test_place_on_a_tree_of_other_bytes_uses_the_bytes():
    """A supplied tree is used only if it is the parse of map_bytes; any
    other tree (here: of the map before an earlier placement) is declined
    and the bytes are parsed, on both paths."""
    before = populate_reuse._source("land_one")
    index = populate_reuse.INDEX
    first = _place(before, [populate_reuse._job(x=1.0)], index, None)
    stale = _sealed(before)
    expected = _place(first.staged_bytes, [populate_reuse._job(x=2.0)], index, None)
    for verify in ("full", "local"):
        got = _place(first.staged_bytes, [populate_reuse._job(x=2.0)], index, stale,
                     verify=verify)
        assert got == expected
        assert got.staged_tree.deferred_verification is False


def test_place_chains_locally():
    before = populate_reuse._source("land_one")
    tree = _sealed(before)
    for i in range(4):
        jobs = [populate_reuse._job(x=float(i), y=float(2 * i))]
        expected = _place(before, jobs, populate_reuse.INDEX, None)
        result = _place(before, jobs, populate_reuse.INDEX, tree, verify="local")
        assert result == expected
        before, tree = result.staged_bytes, result.staged_tree
        _assert_local_tree(tree, before)
    _assert_verifies(tree, before)


def test_place_gates_run_on_the_local_tree(monkeypatch):
    before = populate_reuse._source("land_one")
    seen = []
    real = ted_populate.registry_gate

    def spy(staged, *args, **kwargs):
        seen.append(staged)
        return real(staged, *args, **kwargs)

    monkeypatch.setattr(ted_populate, "registry_gate", spy)
    result = _place(before, [populate_reuse._job()], populate_reuse.INDEX, _sealed(before),
                    verify="local")
    assert seen == [result.staged_tree] and seen[0] is result.staged_tree

    def refuse(*args, **kwargs):
        raise ted_populate.PopulateRefusal("registry-gate", "planted")

    monkeypatch.setattr(ted_populate, "registry_gate", refuse)
    with pytest.raises(ted_populate.PopulateRefusal, match="planted"):
        _place(before, [populate_reuse._job()], populate_reuse.INDEX, _sealed(before),
               verify="local")


# --- real maps -----------------------------------------------------------------

def _large_map():
    path = os.environ.get("TED_LARGE_MAP")
    if not path or not Path(path).is_file():
        pytest.skip("set TED_LARGE_MAP to a large land .ted to run the real-map differentials")
    return Path(path).read_bytes()


_REAL_SOURCES = {
    "large": _large_map,
    "corellia": lambda: reuse._real_map("corellia"),
    "muunilinst": lambda: reuse._real_map("muunilinst"),
}


def _real_scenarios(data):
    """The interactions RT5 stages, built from the map: (label, ops or a
    synthesize call)."""
    tree = ted_format.parse(data)
    roster = ted_objects.objects_roster(tree)
    team = ted_objects._team_keys(tree)
    plain = [o.objectid for o in roster if o.objectid not in team]
    keyed = [o.objectid for o in roster if o.objectid in team]
    rng = random.Random(f"{_SEED}-real")
    out = [("delete20", [DeleteObject(i) for i in rng.sample(plain, min(20, len(plain)))]),
           ("delete_tail", [DeleteObject(i) for i in plain[-5:]])]
    if keyed:
        out.append(("delete_teamed", [DeleteObject(i) for i in rng.sample(keyed, 1)]
                    + [DeleteObject(i) for i in rng.sample(plain, 3)]))
    zones = rt3._family_records(tree, "zones")
    if zones:
        zone = max(zones, key=lambda z: len(z.cells))
        cells = sorted((x, y) for x, y, _ in zone.cells)[:40]
        out.append(("zone_erase", [ted_edit.EraseZoneCells(zone.zone_id, tuple(cells))]))
        occupied = {(x, y) for z in zones for x, y, _ in z.cells}
        width, height = __import__("eaw_formats.ted_terrain", fromlist=["x"]).height_grid_dims(tree)
        free = [(x, y) for y in range(height) for x in range(width) if (x, y) not in occupied]
        out.append(("zone_paint", [ted_edit.PaintZoneCells(zone.zone_id, tuple(free[:40]))]))
        out.append(("zone_hint", [ted_edit.AddHint(zone.zone_id, "High_Ground", 2.0)]))
    tracks = rt3._family_records(tree, "tracks")
    if tracks and len(tracks[0].points) >= 2:
        (x0, y0, z0), (x1, y1, z1) = tracks[0].points[:2]
        out.append(("track_add_point", [ted_edit.AddPoint(
            0, 1, ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), tracks[0].widths[0])]))
        out.append(("track_delete_point", [ted_edit.DeletePoint(0, 1)]))
    out.append(("name", [SetField("map.name", None, "RT5 restaged")]))
    return out


def _in_map_place(data, name, team_entry, count):
    index = populate_reuse._in_map_index(data, name, "land", team_entry)
    tree = ted_format.parse(data)
    positions = [o.position for o in ted_objects.objects_roster(tree)][:count]
    return index, [ted_populate.ResolvedPlacement(type_name=name, x=p[0] + 3.0, y=p[1] - 2.0,
                                                  z=float(p[2]), rotate=(0.0, 0.0, 15.0 * i))
                   for i, p in enumerate(positions)]


@pytest.mark.parametrize("source", list(_REAL_SOURCES))
def test_real_map_edits_match_the_full_path(source):
    before = _REAL_SOURCES[source]()
    tree = _sealed(before)
    for label, ops in _real_scenarios(before):
        full_text, full_after, _ = _outcome(before, ops, "land")
        text, after, out = _outcome(before, ops, "land", before_tree=tree, verify="local")
        assert text == full_text, label
        if after is None:
            continue
        assert after == full_after, label
        _assert_local_tree(out, after)
        assert _restaged(before, after), label
        _assert_verifies(out, after)


@pytest.mark.parametrize("source", list(_REAL_SOURCES))
@pytest.mark.parametrize("name,team_entry", [("PROP_RT5_TEST", False),
                                             ("DEFENDING FORCES POSITION", True)])
def test_real_map_places_match_the_full_path(source, name, team_entry):
    before = _REAL_SOURCES[source]()
    index, jobs = _in_map_place(before, name, team_entry, 14)
    full = _place(before, jobs, index, None)
    local = _place(before, jobs, index, _sealed(before), verify="local")
    assert local == full
    _assert_local_tree(local.staged_tree, local.staged_bytes)
    _assert_verifies(local.staged_tree, local.staged_bytes)


# --- seeded random chains of mixed edits -----------------------------------------

class _Mixed(rt3._Edits):
    """rt3's length-preserving edits plus length-changing ones, drawn from
    the current map (rebuilt each step: deletions change what exists)."""

    LENGTH_KINDS = ["delete", "name", "cells", "membership", "hint", "zone_name",
                    "points", "tracks", "decals"]

    def __init__(self, rng, before, kind):
        super().__init__(rng, before, kind)
        tree = ted_format.parse(before)
        self.raw = before
        self.track_records = rt3._family_records(tree, "tracks")
        self.zone_records = [z for z in rt3._family_records(tree, "zones")
                             if z.zone_id is not None]
        self.decal_count = len(rt3._family_records(tree, "decals"))
        try:
            families._node(tree, "decals")
            self.has_decals = True
        except Exception:  # noqa: BLE001 -- no decal family on this map
            self.has_decals = False
        try:
            view = ted_edit.MapView(tree, kind=kind)
            self.has_name = view.get("map.name", target=None).state == "value"
        except Exception:  # noqa: BLE001 -- unreadable here: not drawn
            self.has_name = False
        try:
            from eaw_formats.ted_terrain import height_grid_dims
            self.grid = height_grid_dims(tree)
        except Exception:  # noqa: BLE001 -- no height grid: no painting
            self.grid = None

    def batch(self):
        rng = self.rng
        weights = [4 if self.objects else 0, 1 if self.has_name else 0,
                   2 if self.zone_records and self.grid else 0,
                   1 if self.zone_records else 0, 1 if self.zone_records else 0,
                   1 if self.zone_records else 0, 2 if self.track_records else 0,
                   1 if self.track_records else 0, 1 if self.has_decals else 0]
        if not any(weights):
            weights[0] = 1  # nothing to draw: a refused delete, alike on both paths
        used = set()
        ops = []
        for _ in range(20):
            if ops:
                break
            if rng.random() < 0.35:
                try:
                    ops.extend(super().batch())
                except ValueError:  # nothing length-preserving left to draw
                    pass
            for _ in range(rng.randint(1, 3)):
                ops.extend(getattr(self, "l_" + rng.choices(self.LENGTH_KINDS, weights)[0])(used))
        # Nothing left to draw (every object deleted): a refusal, alike on both paths.
        return ops or [DeleteObject(987654321)]

    def l_delete(self, used):
        return [DeleteObject(o.objectid) for o in self._pick_objects(used, 3)]

    def l_name(self, used):
        if "name" in used:
            return []
        used.add("name")
        return [SetField("map.name", None, "N" * self.rng.randint(1, 40))]

    def _zone(self, used, key):
        if key in used or "zone_member" in used:
            return None
        used.add(key)
        return self.rng.choice(self.zone_records)

    def l_cells(self, used):
        zone = self._zone(used, "cells")
        if zone is None:
            return []
        width, height = self.grid
        cells = tuple(sorted({(self.rng.randrange(width), self.rng.randrange(height))
                              for _ in range(self.rng.randint(1, 12))}))
        if self.rng.random() < 0.5 and zone.cells:
            own = sorted({(x, y) for x, y, _ in zone.cells})
            cells = tuple(sorted(self.rng.sample(own, min(len(own), self.rng.randint(1, 8)))))
            return [ted_edit.EraseZoneCells(zone.zone_id, cells)]
        return [ted_edit.PaintZoneCells(zone.zone_id, cells)]

    def l_membership(self, used):
        if used & {"cells", "hint", "zone_name", "zone_member"}:
            return []
        used.add("zone_member")
        if self.rng.random() < 0.5 and len(self.zone_records) > 1:
            return [ted_edit.DeleteZone(self.rng.choice(self.zone_records).zone_id)]
        return [ted_edit.AddZone((_f32(self.rng), _f32(self.rng), 0.0),
                                 name="Z" * self.rng.randint(1, 9))]

    def l_hint(self, used):
        zone = self._zone(used, "hint")
        if zone is None:
            return []
        try:
            tokens = [hint.token for hint in zone.hints]
        except Exception:  # noqa: BLE001 -- unreadable hints: add only (refused alike)
            tokens = []
        if tokens and self.rng.random() < 0.5:
            return [ted_edit.RemoveHint(zone.zone_id, self.rng.choice(tokens))]
        return [ted_edit.AddHint(zone.zone_id, self.rng.choice(["Base", "High_Ground", "Retreat"]),
                                 _f32(self.rng, 0.0, 9.0))]

    def l_zone_name(self, used):
        zone = self._zone(used, "zone_name")
        if zone is None:
            return []
        return [ted_edit.SetZoneName(zone.zone_id, "Z" * self.rng.randint(1, 30))]

    def l_points(self, used):
        if used & {"track", "points", "tracks"}:
            return []
        used.add("points")
        index = self.rng.randrange(len(self.track_records))
        track = self.track_records[index]
        count = len(track.points)
        if count > 2 and self.rng.random() < 0.5:
            return [ted_edit.DeletePoint(index, self.rng.randrange(count))]
        width = track.widths[0] if count else 10.0
        return [ted_edit.AddPoint(index, self.rng.randint(0, count),
                                  (_f32(self.rng), _f32(self.rng), 0.0), width)]

    def l_tracks(self, used):
        if used & {"track", "points", "tracks"}:
            return []
        used.add("tracks")
        if len(self.track_records) > 1 and self.rng.random() < 0.5:
            return [ted_edit.DeleteTrack(self.rng.randrange(len(self.track_records)))]
        return [ted_edit.AddTrack(self.rng.choice(self.track_records).to_bytes())]

    def l_decals(self, used):
        if "decals" in used:
            return []
        used.add("decals")
        if self.decal_count and self.rng.random() < 0.5:
            index = self.rng.randrange(self.decal_count)
            expected = rt3._family_records(ted_format.parse(self.raw), "decals")[index].to_bytes()
            return [ted_edit.DeleteDecal(index, expected)]
        return [ted_edit.AddDecal((_f32(self.rng), _f32(self.rng), 0.0))]


def _f32(rng, low=-900.0, high=900.0):
    return rt3._f32(rng, low, high)


def _mixed_chains(rng, before, kind, chains, length, *, parse_every=1):
    """Run random mixed chains against the full path; return (restaged
    steps, local steps, steps). The local path plans on the previous step's
    sealed tree; the full path on a fresh parse of the same bytes."""
    restaged = local = total = 0
    for _ in range(chains):
        current, tree = before, _sealed(before)
        for step in range(length):
            ops = _Mixed(rng, current, kind).batch()
            total += 1
            full_text, full_after, _ = _outcome(current, ops, kind)
            text, after, out = _outcome(current, ops, kind, before_tree=tree, verify="local",
                                        check_sharing=step % 3 == 0)
            assert text == full_text, (step, ops)
            if after is None:
                continue
            assert after == full_after, (step, ops)
            if after is current:
                assert out is tree
                continue
            assert out.deferred_verification and ted_format.is_sealed(out), (step, ops)
            local += 1
            if len(after) != len(current):
                restaged += 1
            if total % parse_every == 0:
                rt3._assert_tree_is_the_parse(out, after)
            current, tree = after, out
        _assert_verifies(tree, current) if tree.deferred_verification else None
    return restaged, local, total


def _land_many(count=16):
    """A land map with ``count`` objects, every fourth keying a team entry."""
    from ted_fixtures import land_map, object_record, team_entry
    records = [object_record(2000 + i, 0xA0 + i % 5, (10.0 * i, 5.0 * i, 0.0), (0.0, 0.0, 9.0 * i))
               for i in range(count)]
    return land_map(*records, team_entries=tuple(team_entry(2000 + i, key=i + 1)
                                                 for i in range(0, count, 4)))


_MIXED_FIXTURES = [
    ("land_many", _land_many, "land", 10, 6),
    ("markers", reuse._markers, "land", 8, 3),
    ("families", reuse._family_image, "land", 15, 5),
    ("zones", reuse._zones, "land", 15, 5),
    ("pass30_wide", lambda: pass30_image(4), "land", 8, 5),
    ("space_three", reuse._space_three, "space", 8, 4),
    ("degraded", _degraded_land_three, "land", 8, 4),
]


@pytest.mark.parametrize("label,source,kind,chains,length", _MIXED_FIXTURES,
                         ids=[c[0] for c in _MIXED_FIXTURES])
def test_random_mixed_chains_on_fixtures(label, source, kind, chains, length):
    rng = random.Random(f"{_SEED}-{label}")
    restaged, local, total = _mixed_chains(rng, source(), kind, chains, length)
    assert total == chains * length
    assert restaged >= total // 4, (restaged, local, total)


@pytest.mark.parametrize("name", ["corellia", "muunilinst", "naboo02"])
def test_random_mixed_chains_on_retail_maps(name):
    before = rt3._retail(name)
    rng = random.Random(f"{_SEED}-{name}")
    restaged, local, total = _mixed_chains(rng, before, "land", 2, 5)
    assert restaged >= total // 2, (restaged, local, total)


def test_random_mixed_chains_on_the_large_map():
    before = _large_map()
    rng = random.Random(f"{_SEED}-large")
    restaged, local, total = _mixed_chains(rng, before, "land", 1, 8)
    assert restaged >= total // 2, (restaged, local, total)


def test_random_place_chains_mixed_with_edits():
    """Placements (synthesize) interleaved with apply_edits deletions and
    moves, all planned on the previous step's sealed tree."""
    rng = random.Random(f"{_SEED}-places")
    before = populate_reuse._source("land_team")
    index = populate_reuse.TEAM_INDEX
    tree = _sealed(before)
    for step in range(16):
        roster = ted_objects.objects_roster(ted_format.parse(before))
        if rng.random() < 0.5 or len(roster) < 3:
            jobs = [populate_reuse._job(rng.choice(["PROP_X", "MARKER_M"]),
                                        x=_f32(rng, 0.0, 60.0), y=_f32(rng, 0.0, 60.0), z=1.0)
                    for _ in range(rng.randint(1, 3))]
            full = populate_reuse._outcome(before, jobs, index, {})
            text = populate_reuse._outcome(before, jobs, index, {}, tree=tree, verify="local")
            assert text == full, step
            if not text.startswith("applied"):
                continue
            result = _place(before, jobs, index, tree, verify="local")
            after, out = result.staged_bytes, result.staged_tree
        else:
            victim = rng.choice(roster).objectid
            ops = [DeleteObject(victim)] if rng.random() < 0.6 else [
                MoveObject(victim, to=(_f32(rng, 0, 60), _f32(rng, 0, 60), 0.0))]
            after, out = _assert_same_as_full(before, ops, "land", tree=tree,
                                              expect_restage=False)
            if after is None:
                continue
        _assert_local_tree(out, after)
        before, tree = after, out
    _assert_verifies(tree, before)


# --- each restage criterion ---------------------------------------------------------

def _view_of(before, ops, kind="land", tree=None):
    """(script, private, remaining) of a correct derivation on a sealed tree."""
    tree = _sealed(before) if tree is None else tree
    remaining, _ = ted_edit.plan_ops(before, ops, kind, ted=tree)
    script, private = ted_edit._derive_script_and_tree(before, remaining, ted=tree)
    return script, private, remaining


def _object_list(private):
    return private.tree.find_all(ted_objects.OBJECT_LIST_PATH)[0]


def _tamper_swap_shared(private, before):
    children = _object_list(private).body.children
    children[0], children[1] = children[1], children[0]


def _tamper_foreign_sealed(private, before):
    other = _sealed(before)  # equal content, but not the before tree's nodes
    children = _object_list(private).body.children
    children[0] = other.find_all(ted_objects.OBJECT_LIST_PATH)[0].body.children[0]


def _tamper_duplicate_shared(private, before):
    children = _object_list(private).body.children
    children.insert(1, children[0])


def _tamper_chunks_at_raw_path(private, before):
    root = next(r for r in private.tree.roots if private.owns(r) and r.type_id == 1)
    root.body.children.append(ted_format.ChunkNode(0x0F, 0, ted_format.ChunkBody([]),
                                                   ted_format.SrcSpan(0, 0)))


def _tamper_leaf_redecodes(private, before):
    # A raw body at the header's minis path whose bytes do tile as minis:
    # the parser would decode it, so the view is not its parse.
    header = next(r for r in private.tree.roots if r.type_id == 0)
    assert private.owns(header)
    header.body = ted_format.RawBody(b"".join(
        bytes((m.mini_id, len(m.payload))) + m.payload for m in header.body.minis))


def _tamper_duplicate_written(private, before):
    node = ted_format.ChunkNode(0x13, 0, ted_format.RawBody(b"x"), ted_format.SrcSpan(0, 0))
    private.tree.roots.extend([node, node])


def _tamper_long_mini(private, before):
    header = next(r for r in private.tree.roots if r.type_id == 0)
    header.body.minis.append(ted_format.MiniNode(0x77, b"\0" * 256, ted_format.RelSpan(0, 0)))


def _tamper_sealed_mini(private, before):
    header = next(r for r in private.tree.roots if r.type_id == 0)
    original = next(r for r in private.original.roots if r.type_id == 0)
    header.body.minis[0] = original.body.minis[0]


def _tamper_tail(private, before):
    private.tree.tail = b"\x01"


_UNPROVABLE = {
    "swapped_shared": _tamper_swap_shared,
    "foreign_sealed": _tamper_foreign_sealed,
    "duplicate_shared": _tamper_duplicate_shared,
    "chunks_at_raw_path": _tamper_chunks_at_raw_path,
    "leaf_redecodes": _tamper_leaf_redecodes,
    "duplicate_written": _tamper_duplicate_written,
    "long_mini": _tamper_long_mini,
    "sealed_mini": _tamper_sealed_mini,
    "tail": _tamper_tail,
}


@pytest.mark.parametrize("label", list(_UNPROVABLE))
def test_restage_declines_each_view_it_cannot_prove(label):
    before = reuse._land_three()
    script, private, _ = _view_of(before, [DeleteObject(1002)])
    _UNPROVABLE[label](private, before)
    assert ted_format.restage(private, before) is None


@pytest.mark.parametrize("label", list(_UNPROVABLE))
def test_apply_edits_takes_the_full_path_for_an_unprovable_view(label, monkeypatch):
    """The same tampered derivation through apply_edits: the local mode's
    outcome is the full path's (whatever it is: often a refusal, as the
    tampered tree does not satisfy the script), never a local tree."""
    before = reuse._land_three()
    rt3._fault(monkeypatch, lambda script, private: (_UNPROVABLE[label](private, before),
                                                     script)[1])
    full_text, _, _ = _outcome(before, [DeleteObject(1002)], "land")
    text, after, out = _outcome(before, [DeleteObject(1002)], "land",
                                before_tree=_sealed(before), verify="local")
    assert text == full_text
    if out is not None:
        assert out.deferred_verification is False


def test_restage_declines_an_unsealed_tree_or_other_bytes():
    before = reuse._land_three()
    script, private, _ = _view_of(before, [DeleteObject(1002)], tree=ted_format.parse(before))
    assert ted_format.restage(private, before) is None
    script, private, _ = _view_of(before, [DeleteObject(1002)])
    assert ted_format.restage(private, before + b"\0") is None


def test_a_written_leaf_the_parser_degrades_is_recorded_as_a_degradation():
    """An owned raw leaf at a path the grammar decodes, with bytes that do
    not tile there: the parser keeps it raw and records a degradation, so
    the restaged tree must too (at the leaf's after offset)."""
    before = reuse._land_three()
    script, private, _ = _view_of(before, [DeleteObject(1002)])
    header = next(r for r in private.tree.roots if r.type_id == 0)
    assert private.owns(header)
    header.body = ted_format.RawBody(b"\x01\x05ab")  # a mini overrunning its body
    after, tree = ted_format.restage(private, before)
    assert tree.degradations == (ted_format.Degradation((("c", 0),), 0),)
    rt3._assert_tree_is_the_parse(tree, after)
    _assert_verifies(tree, after)


def _wire(type_id, body, container=False):
    return struct.pack("<II", type_id, len(body) | (0x80000000 if container else 0)) + body


def _owned_view(before, *paths):
    private = ted_format.CopyOnWrite(_sealed(before))
    for path in paths:
        private.own_all(path)
    return private


_C1, _C2 = (("c", 1),), (("c", 2),)


def test_a_shared_child_under_a_retyped_parent_takes_the_full_path():
    """a review repro (review of fe96124): the root c:1 becomes c:2, so its
    shared c:0x101 child, a chunk list under c:1, decodes raw under c:2."""
    before = struct.pack("<IIII", 1, 8, 0x101, 0)
    private = _owned_view(before, _C1)
    private.tree.roots[0].type_id = 2
    assert type(private.tree.roots[0].body.children[0]) is ted_format._SealedChunkNode
    assert ted_format.restage(private, before) is None
    # Why it cannot be shared: the parse of the same bytes decodes it raw.
    full = ted_format.parse(private.tree.to_bytes(use_cache=False))
    assert type(full.roots[0].body.children[0].body) is ted_format.RawBody


def test_a_retyped_parent_that_turns_a_raw_child_into_chunks_takes_the_full_path():
    """The other direction: under c:2 a c:0x101 child is raw; its payload
    tiles as a chunk list, which is how c:1/c:0x101 decodes it."""
    before = _wire(2, _wire(0x101, _wire(5, b"")), container=True)
    assert type(_sealed(before).roots[0].body.children[0].body) is ted_format._SealedRawBody
    private = _owned_view(before, _C2)
    private.tree.roots[0].type_id = 1
    assert ted_format.restage(private, before) is None
    full = ted_format.parse(private.tree.to_bytes(use_cache=False))
    assert type(full.roots[0].body.children[0].body) is ted_format.ChunkBody


def test_a_type_change_at_depth_unshares_every_descendant():
    """c:1/c:0x100 becomes c:0x101 (still a chunk list there): its shared
    c:4 child, a chunk list at c:1/c:0x100/c:4, is raw at c:1/c:0x101/c:4;
    and a copy whose own type is kept does not restore the path for its
    shared grandchildren."""
    record = _wire(4, _wire(6, bytes((1, 2)) + b"ab"), container=True)
    before = _wire(1, _wire(0x100, record, container=True), container=True)
    assert type(_sealed(before).roots[0].body.children[0].body.children[0].body) \
        is ted_format._SealedChunkBody
    private = _owned_view(before, _C1 + (("c", 0x100),))
    private.tree.roots[0].body.children[0].type_id = 0x101
    assert ted_format.restage(private, before) is None
    full = ted_format.parse(private.tree.to_bytes(use_cache=False))
    assert type(full.roots[0].body.children[0].body.children[0].body) is ted_format.RawBody
    # The same change with the c:4 copy owned too (its type unchanged): its
    # c:6 child is still shared below a changed path.
    private = _owned_view(before, _C1 + (("c", 0x100), ("c", 4)))
    private.tree.roots[0].body.children[0].type_id = 0x101
    assert ted_format.restage(private, before) is None


def test_a_kept_type_below_a_retyped_ancestor_does_not_restore_the_path(monkeypatch):
    """The path is carried down, not judged one level at a time. V1's
    grammar has no two chunk-list parents with a chunk-list child of the
    same type, so the copy in between already fails the grammar check;
    with two entries added, c:1/c:0x100/c:2 and c:1/c:0x101/c:2 are both
    chunk lists, and a shared c:7 below them is a chunk list under 0x100
    but minis (the 0x101/c:2 wildcard) under 0x101."""
    table = ted_format.V1_GRAMMAR._table
    assert ted_format._SEALED_V1_GRAMMAR._table is table
    monkeypatch.setitem(table, _C1 + (("c", 0x100), ("c", 2)), "chunks")
    monkeypatch.setitem(table, _C1 + (("c", 0x100), ("c", 2), ("c", 7)), "chunks")
    grandchild = _wire(7, _wire(9, b""), container=True)  # also tiles as four empty minis
    before = _wire(1, _wire(0x100, _wire(2, grandchild, container=True), container=True),
                   container=True)
    assert type(_sealed(before).roots[0].body.children[0].body.children[0].body.children[0]
                .body) is ted_format._SealedChunkBody
    private = _owned_view(before, _C1 + (("c", 0x100), ("c", 2)))
    private.tree.roots[0].body.children[0].type_id = 0x101
    middle = private.tree.roots[0].body.children[0].body.children[0]
    assert private.owns(middle) and middle.type_id == 2
    assert ted_format.restage(private, before) is None
    full = ted_format.parse(private.tree.to_bytes(use_cache=False))
    assert type(full.roots[0].body.children[0].body.children[0].body.children[0].body) \
        is ted_format.MiniBody


def test_a_copy_moved_under_another_parent_does_not_share_its_children():
    """A copy's children may be shared only when the copy sits under the
    copy of its own before-tree parent: here the c:2 list of the first
    c:0x101 is moved into the second, at the same path, and its shared
    minis child is not taken on trust."""
    inner = _wire(2, _wire(5, bytes((1, 1)) + b"z"), container=True)
    before = _wire(1, _wire(0x101, inner, container=True)
                   + _wire(0x101, b"", container=True), container=True)
    private = _owned_view(before, _C1 + (("c", 0x101), ("c", 2)))
    first, second = private.tree.roots[0].body.children
    moved = first.body.children.pop()
    assert private.owns(moved)
    second.body.children.append(moved)
    assert ted_format.restage(private, before) is None


def test_a_retyped_sibling_leaf_still_restages():
    """A type change that leaves the shared nodes' paths alone: c:1's raw
    zone leaf becomes another raw leaf (and grows), the shared object list
    after it moves; restage proves it and the tree is the parse."""
    objects = _wire(0x102, _wire(1, _wire(0x44c, _wire(0x454, bytes((1, 1)) + b"q"),
                                          container=True), container=True), container=True)
    before = _wire(1, _wire(0x10b, b"zone") + objects, container=True)
    assert ted_format.V1_GRAMMAR.kind_for(_C1 + (("c", 0x10b),)) == "raw"
    assert ted_format.V1_GRAMMAR.kind_for(_C1 + (("c", 0x10a),)) == "raw"
    private = _owned_view(before, _C1 + (("c", 0x10b),))
    leaf, shared = private.tree.roots[0].body.children
    assert private.owns(leaf) and not private.owns(shared)
    leaf.type_id = 0x10a
    leaf.body.payload = b"zone and more"
    staged = ted_format.restage(private, before)
    assert staged is not None
    after, tree = staged
    assert after == private.tree.to_bytes(use_cache=False)
    rt3._assert_tree_is_the_parse(tree, after)
    _assert_verifies(tree, after)
    assert tree.roots[0].body.children[1].src_span.offset == shared.src_span.offset + 9


def _forced(tree, node, **fields):
    """Change a sealed node in place (an explicit object-level write, the
    one way a sealed tree can stop being its bytes' parse)."""
    for name, value in fields.items():
        object.__setattr__(node, name, value)


def test_a_stray_change_where_the_edit_rewrites_is_refused():
    """A sealed before tree whose zone leaf differs from the bytes (same
    length): the zone edit would rewrite the leaf from the tree. The full
    path writes the stray bytes (it trusts a sealed tree, and its read-back
    agrees with what it wrote); the local path checks each node it copies
    against the before bytes and refuses."""
    before = reuse._zones()
    tree = _sealed(before)
    leaf = tree.find_all(families.PATHS["zones"])[0]
    collection = ted_hint_zones.parse(leaf.body.payload)
    zone = collection.zones[0]
    zone.set_centre((1.0, 2.0, 99.0))  # same length, other bytes
    stray = collection.to_bytes()
    assert len(stray) == len(leaf.body.payload) and stray != leaf.body.payload
    body = leaf.body
    _forced(tree, body, payload=stray)
    ops = [ted_edit.SetZoneName(collection.zones[1].zone_id, "Renamed zone")]
    full_after, _, _ = ted_edit.apply_edits(before, ops, kind="land", before_tree=tree,
                                            return_tree=True)
    centre = struct.pack("<3f", 1.0, 2.0, 99.0)
    assert centre in full_after and centre not in before  # the full path wrote it
    with pytest.raises(ted_edit.UnexpectedBytes, match="not the parse of the before bytes"):
        _local(before, ops, tree=tree)


def test_a_stray_change_in_an_untouched_node_is_not_written_and_verify_full_fails():
    """A stray change in a record the edit does not touch: the local bytes
    take that record from the before bytes (the stray content is not
    written); the tree carries it, so verify_full refuses the pair."""
    before = reuse._land_three()
    tree = _sealed(before)
    records = tree.find_all(ted_objects.OBJECT_LIST_PATH)[0].body.children
    transform = records[2].body.children[-1].body.children[0]
    mini = transform.body.minis[-1]
    _forced(tree, mini, payload=bytes([mini.payload[0] ^ 1]) + mini.payload[1:])
    after, _, out = _local(before, [DeleteObject(1001)], tree=tree)
    assert after == ted_edit.apply_edits(before, [DeleteObject(1001)], kind="land")[0]
    with pytest.raises(ted_edit.UnexpectedBytes, match="re-encode"):
        ted_edit.verify_full(after, out)
    assert out.deferred_verification


def test_a_stray_change_in_a_placed_on_tree_is_refused():
    before = populate_reuse._source("land_one")
    tree = _sealed(before)
    header = next(r for r in tree.roots if r.type_id == 0)
    extra = ted_format.MiniNode(0x30, b"stray", ted_format.RelSpan(0, 0))
    _forced(tree, header.body, minis=ted_format._Sealed(list(header.body.minis) + [extra]))
    with pytest.raises(ted_populate.PopulateRefusal, match="not the parse of the map bytes"):
        _place(before, [populate_reuse._job()], populate_reuse.INDEX, tree, verify="local")


def test_a_script_the_bytes_do_not_satisfy_is_refused(monkeypatch):
    """Derivation removing a record the script keeps: the restaged bytes
    lack it, and the identity gate refuses."""
    before = reuse._land_three()

    def keep_record(script, private):
        records = private.original.find_all(ted_objects.OBJECT_LIST_PATH)[0].body.children
        start = records[1].src_span.offset  # 1002, the deleted record
        kept = [entry for entry in script
                if not (isinstance(entry, ted_edit.Delete) and entry.start == start)]
        assert len(kept) == len(script) - 1
        return kept

    rt3._fault(monkeypatch, keep_record)
    with pytest.raises(ted_edit.UnexpectedBytes):
        _local(before, [DeleteObject(1002)])


def test_a_size_word_entry_the_bytes_do_not_satisfy_is_refused(monkeypatch):
    before = reuse._land_three()

    def wrong_word(script, private):
        out = []
        for entry in script:
            if isinstance(entry, ted_edit.Replace) and entry.end - entry.start == 4:
                word = struct.unpack("<I", entry.new_bytes)[0]
                entry = ted_edit.Replace(entry.start, entry.end, struct.pack("<I", word + 1))
            out.append(entry)
        return out

    rt3._fault(monkeypatch, wrong_word)
    with pytest.raises(ted_edit.UnexpectedBytes, match="differs from the planned bytes"):
        _local(before, [DeleteObject(1002)])


def test_a_payload_postcondition_runs_on_the_restaged_tree(monkeypatch):
    """A written payload other than planned, consistently in the tree and
    the script, in a batch that also changes lengths: framing, re-decode and
    identity agree; only the payload postcondition refuses."""
    before = reuse._land_three()
    ops = [DeleteObject(1003), MoveObject(1001, to=(1.0, 2.0, 3.0))]

    def tamper(script, private):
        entry, node, mini = rt3._first_mini_write(script, private)
        payload = bytes([mini.payload[0] ^ 1]) + mini.payload[1:]
        index = node.body.minis.index(mini)
        node.body.minis[index] = ted_format.MiniNode(mini.mini_id, payload, mini.rel_span)
        return [ted_edit.Replace(e.start, e.end, bytes([len(payload)]) + payload)
                if e is entry else e for e in script]

    rt3._fault(monkeypatch, tamper)
    with pytest.raises(ted_edit.PostconditionFailed, match="read-back payload differs"):
        _local(before, ops)


def test_the_restaged_tree_meets_every_postcondition(monkeypatch):
    before = reuse._land_three()
    seen = []
    real = ted_edit._readback_postconditions

    def spy(before_ted, after_ted, remaining, script):
        seen.append(after_ted)
        return real(before_ted, after_ted, remaining, script)

    monkeypatch.setattr(ted_edit, "_readback_postconditions", spy)
    after, _, out = _local(before, [DeleteObject(1002)])
    assert seen == [out]

    def failing(*args):
        raise ted_edit.PostconditionFailed("planted")

    monkeypatch.setattr(ted_edit, "_readback_postconditions", failing)
    with pytest.raises(ted_edit.PostconditionFailed, match="planted"):
        _local(before, [DeleteObject(1002)])


def test_family_gates_run_on_the_restaged_tree(monkeypatch):
    before = reuse._zones()
    ops = [ted_edit.SetZoneName(7, "A much longer zone name")]
    after, _, out = _local(before, ops)
    assert len(after) != len(before)
    seen = []
    real = ted_populate.kernel_gate

    def spy(original, staged):
        seen.append(staged)
        return real(original, staged)

    monkeypatch.setattr(ted_populate, "kernel_gate", spy)
    after, _, out = _local(before, ops)
    assert seen == [out]
    def failing(after_ted, planned):
        raise ted_edit.PostconditionFailed("family readback")

    monkeypatch.setattr(ted_edit, "verify_batch", failing)
    with pytest.raises(ted_edit.PostconditionFailed, match="family readback"):
        _local(before, ops)


def test_verify_full_catches_a_restaged_tree_changed_later():
    before = reuse._land_three()
    after, _, out = _local(before, [DeleteObject(1001)])
    records = out.find_all(ted_objects.OBJECT_LIST_PATH)[0].body.children
    last = records[-1]
    span = last.src_span
    _forced(out, last, src_span=ted_format.SrcSpan(span.offset, span.length + 1))
    with pytest.raises(ted_edit.PostconditionFailed, match="another tree"):
        ted_edit.verify_full(after, out)
    _forced(out, last, src_span=span)
    _assert_verifies(out, after)


def test_restage_moves_untouched_subtrees_as_sealed_copies():
    """Shared nodes before the first length change are the before tree's
    own; nodes after it are sealed copies with shifted spans and shared raw
    payloads."""
    before = reuse._land_three()
    tree = _sealed(before)
    after, _, out = _local(before, [DeleteObject(1002)], tree=tree)
    old = tree.find_all(ted_objects.OBJECT_LIST_PATH)[0].body.children
    new = out.find_all(ted_objects.OBJECT_LIST_PATH)[0].body.children
    assert new[0] is old[0]  # before the deletion: shared as is
    moved, original = new[1], old[2]
    assert moved is not original and type(moved) is type(original)
    assert moved.src_span.offset < original.src_span.offset
    assert moved == ted_format.parse(after).find_all(
        ted_objects.OBJECT_LIST_PATH)[0].body.children[1]
    raw = [c for c in original.body.children[-1].body.children
           if isinstance(c.body, ted_format.RawBody)]
    raw_moved = [c for c in moved.body.children[-1].body.children
                 if isinstance(c.body, ted_format.RawBody)]
    assert all(a.body is b.body for a, b in zip(raw, raw_moved))
