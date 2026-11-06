"""RT6 (the design notes): TED-Edit's own commit costs.

Each incremental path or memo is checked against the computation it
replaces (a reference copy of the old code, or a full rebuild), on random
inputs and after the edits, undos and redos that could leave it stale.
The lighting copy's equal-byte plane steps (which reuse their input's
sealed parse) are in test_sealed_trees.py."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import random
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from tededit import kernel
from tededit.changes import object_delta

from editing_helpers import app, fake_3d, fake_provider, make_window, pad_map, object_map  # noqa: F401
from realtime_equivalence import assert_equivalent, settle
from test_settings import settings_map  # noqa: F401
from test_realtime_length_changes import zone_map  # noqa: F401


# ---------------------------------------------------------------- object_delta

@dataclass(frozen=True)
class Obj:
    objectid: int
    value: int


def _ids(objects):
    index = {}
    for obj in objects:
        index.setdefault(obj.objectid, []).append(obj)
    return index


def reference_delta(before, after):
    """object_delta before RT6: the equal-length scan, else by id over the
    whole rosters."""
    if before is after:
        return frozenset(), frozenset(), frozenset()
    before, after = tuple(before), tuple(after)
    if len(before) == len(after):
        changed = set()
        for old, new in zip(before, after):
            if old is new:
                continue
            if old.objectid != new.objectid:
                break
            if old != new:
                changed.add(new.objectid)
        else:
            return frozenset(), frozenset(), frozenset(changed)
    old, new = _ids(before), _ids(after)
    changed = set()
    for oid in old.keys() & new.keys():
        a, b = old[oid], new[oid]
        if len(a) != len(b) or any(x is not y and x != y for x, y in zip(a, b)):
            changed.add(oid)
    return frozenset(new.keys() - old.keys()), frozenset(old.keys() - new.keys()), frozenset(changed)


def _edit_roster(rng, before):
    after = list(before)
    for _ in range(rng.randint(1, 3)):
        kind = rng.choice(("delete", "insert", "change", "duplicate", "swap", "reinsert"))
        if kind == "delete" and after:
            start = rng.randrange(len(after))
            del after[start:start + rng.randint(1, 4)]
        elif kind == "insert":
            at = rng.randint(0, len(after))
            # New ids, or ids the roster already has elsewhere (a map may hold duplicates).
            pool = [o.objectid for o in before] or [1]
            oid = rng.choice(pool) if rng.random() < .4 else rng.randint(100, 140)
            after[at:at] = [Obj(oid, rng.randint(0, 3))]
        elif kind == "change" and after:
            at = rng.randrange(len(after))
            after[at] = Obj(after[at].objectid, after[at].value + rng.choice((0, 1)))   # equal or changed
        elif kind == "duplicate" and after:
            after.insert(rng.randint(0, len(after)), rng.choice(after))
        elif kind == "swap" and len(after) > 1:
            i, j = rng.sample(range(len(after)), 2)
            after[i], after[j] = after[j], after[i]
        elif kind == "reinsert" and after:
            obj = after.pop(rng.randrange(len(after)))
            after.insert(rng.randint(0, len(after)), Obj(obj.objectid, obj.value))   # equal, not identical
    return tuple(after)


def test_object_delta_matches_comparing_the_whole_rosters_by_id():
    rng = random.Random(6)
    for trial in range(3000):
        before = tuple(Obj(rng.randint(1, 30), rng.randint(0, 3)) for _ in range(rng.randint(0, 25)))
        after = _edit_roster(rng, before)
        assert object_delta(before, after) == reference_delta(before, after), (trial, before, after)


def test_object_delta_trims_only_rows_whose_ids_stay_apart():
    a, b, c, d = Obj(1, 0), Obj(2, 0), Obj(3, 0), Obj(1, 1)
    # The middle row's id also occurs in the identical prefix: compared by id over all.
    assert object_delta((a, b, c), (a, d, b, c)) == (frozenset(), frozenset(), frozenset({1}))
    assert object_delta((a, b, c), (a, c)) == (frozenset(), frozenset({2}), frozenset())
    assert object_delta((a, b), (a, b, c)) == (frozenset({3}), frozenset(), frozenset())


def test_object_delta_compares_only_the_rows_between_the_identical_ends(monkeypatch):
    from tededit import changes
    seen = []
    real = changes._ids
    monkeypatch.setattr(changes, "_ids", lambda objects: seen.append(len(objects)) or real(objects))
    roster = tuple(Obj(i, 0) for i in range(2000))
    assert object_delta(roster, roster[:700] + roster[720:]) == (frozenset(), frozenset(range(700, 720)), frozenset())
    assert seen == [20, 0]                        # the deleted rows against none, not 2000 against 1980
    seen.clear()
    placed = roster[:5] + (Obj(5000, 0),) + roster[5:]
    assert object_delta(roster, placed) == (frozenset({5000}), frozenset(), frozenset())
    assert seen == [0, 1]


# ---------------------------------------------------------------- ground_height

def reference_ground_height(document, x, y):
    """object_fields.ground_height before RT6 (NumPy scalar arithmetic)."""
    if document.kind != "land" or document.heights is None:
        return 0.
    heights = document.heights
    h, w = heights.shape
    gx, gy = np.clip(x / 20.0, 0, w - 1), np.clip(y / 20.0, 0, h - 1)
    ix, iy = int(gx), int(gy)
    jx, jy = min(ix + 1, w - 1), min(iy + 1, h - 1)
    tx, ty = gx - ix, gy - iy
    c = heights[[iy, iy, jy, jy], [ix, jx, ix, jx]].astype(np.float32) * document.height_scale
    return float((1 - ty) * ((1 - tx) * c[0] + tx * c[1]) + ty * ((1 - tx) * c[2] + tx * c[3]))


@pytest.mark.parametrize("scale", [0.0625, np.float32(0.1), 1 / 3, np.float64(0.7)])
def test_ground_height_is_bit_identical_to_the_numpy_formula(scale):
    from tededit.object_fields import ground_height
    from tededit.terrain import CELL_SIZE
    assert CELL_SIZE == 20.0
    rng = np.random.default_rng(6)
    heights = rng.integers(-32768, 32768, size=(9, 13)).astype(np.int16)
    doc = SimpleNamespace(kind="land", heights=heights, height_scale=scale)
    w, h = 12 * 20.0, 8 * 20.0
    points = [(float(x), float(y)) for x, y in rng.uniform(-40, w + 40, size=(400, 2)) * [1, h / w]]
    points += [(0., 0.), (w, h), (w, 0.), (0., h), (-0., 5.), (w - 1e-9, h - 1e-9), (20., 40.), (w + 1, 3.)]
    points += [(int(x), int(y)) for x, y in points[:40]]                       # ints take the NumPy path
    points += [(np.float32(x), np.float32(y)) for x, y in points[:40]]        # float32 arithmetic there
    for x, y in points:
        assert ground_height(doc, x, y) == reference_ground_height(doc, x, y), (x, y)
        assert type(ground_height(doc, x, y)) is float
    def outcome(function, x, y):
        try:
            return repr(function(doc, x, y))
        except Exception as exc:                 # noqa: BLE001 - compared below
            return type(exc).__name__
    for bad in (float("nan"), float("inf"), float("-inf")):
        for x, y in ((bad, 1.), (1., bad)):
            assert outcome(ground_height, x, y) == outcome(reference_ground_height, x, y), (x, y)
    assert ground_height(SimpleNamespace(kind="space", heights=heights, height_scale=1.), 1., 1.) == 0.


def test_ground_height_takes_its_float_path_inside_the_grid(monkeypatch):
    from tededit import object_fields

    def no_clip(*args, **kwargs):
        raise AssertionError("the NumPy scalar path ran")
    heights = np.arange(99, dtype=np.int16).reshape(9, 11)
    doc = SimpleNamespace(kind="land", heights=heights, height_scale=0.0625)
    expected = reference_ground_height(doc, 37.5, 61.25)
    monkeypatch.setattr(object_fields, "np", SimpleNamespace(array=np.array, float32=np.float32, clip=no_clip))
    assert object_fields.ground_height(doc, 37.5, 61.25) == expected
    with pytest.raises(AssertionError, match="NumPy scalar path"):
        object_fields.ground_height(doc, 37, 61)          # ints: the general path (negative control)


# ---------------------------------------------------------------- zone cell owners

def _zone_groups(rng, count, size):
    return [(None, (), [], [(rng.randrange(size), rng.randrange(size)) for _ in range(rng.randint(0, 12))])
            for _ in range(count)]


def test_zone_owner_updates_match_a_full_build():
    """Owners and the shared-cell map after an update equal a full build of
    the new zones, with zones that share cells, repeat a cell, empty or move."""
    from tededit.ui.map_view import MapView
    rng = random.Random(6)
    for trial in range(2000):
        size = rng.choice((3, 5, 20))
        previous = _zone_groups(rng, rng.randint(1, 8), size)
        owners, shared = MapView._zone_cell_owners(previous)
        for step in range(3):
            groups = list(previous)
            changed = sorted(rng.sample(range(len(groups)), rng.randint(0, len(groups))))
            for index in changed:
                kind = rng.random()
                cells = list(groups[index][3])
                if kind < .3:
                    cells += [(rng.randrange(size), rng.randrange(size)) for _ in range(rng.randint(1, 4))]
                elif kind < .6 and cells:
                    del cells[rng.randrange(len(cells))]
                elif kind < .8:
                    cells = [(rng.randrange(size), rng.randrange(size)) for _ in range(rng.randint(0, 6))]
                groups[index] = (None, (), [], cells)       # a changed group may hold the same cells
            MapView._update_zone_owners(owners, shared, changed, previous, groups)
            assert (owners, shared) == MapView._zone_cell_owners(groups), (trial, step)
            previous = groups


def test_zone_edits_keep_the_owners_a_full_build_gives(make_window, app, zone_map):
    from dataclasses import replace
    window = make_window()
    window.show_document(zone_map[0])
    settle(window, app)
    view, doc = window.view, window.document
    model = doc.to_model()
    first, second = model.zones[0], model.zones[1]
    shared = replace(second, cells=second.cells + first.cells[:1])
    for zones in ((first, shared), (replace(first, name="Renamed"), shared),
                  (replace(first, cells=first.cells[1:]), shared), (first, second)):
        view.sync_features(replace(model, zones=zones), families=("zones",))
        assert (view._zone_owners, view._zone_groups[2]) == view._zone_cell_owners(view._zone_groups[1])
    # Edits through the document, their undo and redo: the view equals a full resync.
    owned = {tuple(cell[:2]) for zone in doc.zones for cell in zone.cells}
    free = [(x, y) for y in range(doc.height) for x in range(doc.width) if (x, y) not in owned][:2]
    from tededit.ui.map_view import MapView as View
    builds = []
    real_build = View._zone_cell_owners

    def counted(groups):
        builds.append(len(groups))
        return real_build(groups)
    for label, edit in (("paint", lambda: doc.paint_zone_cells(1, free)),
                        ("erase", lambda: doc.erase_zone_cells(0, [tuple(doc.zones[0].cells[0][:2])]))):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(View, "_zone_cell_owners", staticmethod(counted))
            assert edit(), label
            settle(window, app)
        assert builds == [], label                  # one zone of two changed: updated, not rebuilt
        assert_equivalent(window, app, label)
        assert doc.undo()
        assert_equivalent(window, app, f"{label} undo")
        assert doc.redo()
        assert_equivalent(window, app, f"{label} redo")


# ---------------------------------------------------------------- behaviour reads

@pytest.fixture
def behaviours(monkeypatch):
    from tededit import document
    monkeypatch.setattr(document, "MARKER_HINT_WRITES_VERIFIED", True)
    monkeypatch.setattr(document, "STARTING_OBJECT_WRITES_VERIFIED", True)


def _reads(doc, ids):
    rows = []
    for name in ("marker_hint", "starting_object"):
        for oid in ids:
            try:
                rows.append((name, oid, getattr(doc, name)(oid)))
            except ValueError as exc:
                rows.append((name, oid, "refused", str(exc)))
    return rows


def _fresh_reads(doc, ids):
    kept = doc._behaviour_caches
    doc._behaviour_caches = ()
    try:
        return _reads(doc, ids)
    finally:
        doc._behaviour_caches = kept


def test_carried_behaviour_reads_answer_as_a_fresh_index(behaviours, monkeypatch):
    doc = pad_map(count=8, pads=(11, 12))
    carries, real = [], doc._carried_behaviours

    def spy(data, previous):
        entry = real(data, previous)
        if previous is not None:             # not _fresh_reads' empty start
            carries.append(bool(entry[2]))
        return entry
    monkeypatch.setattr(doc, "_carried_behaviours", spy)
    ids = [o.objectid for o in doc.objects] + [99]

    def check(label):
        assert _reads(doc, ids) == _fresh_reads(doc, ids), label
    check("open")
    edits = [
        ("move", lambda: doc.move_object(13, 90, 70), True),
        ("health", lambda: doc.set_object_fields([14], "health", .5), True),
        ("hint", lambda: doc.set_object_fields([11], "marker_hint", "guard"), True),
        ("hint again", lambda: doc.set_object_fields([11], "marker_hint", "pointguard"), True),
        ("delete", lambda: doc.delete_objects([15]), False),
        ("move after delete", lambda: doc.move_object(16, 80, 40), True),
    ]
    for label, edit, carried in edits:
        # A preview Redo restored answers from its kept values without an
        # index, which leaves nothing to carry: start each edit from one built.
        doc._behaviour_caches = ()
        _reads(doc, ids)
        carries.clear()
        assert edit() is not False, label
        check(label)
        # Negative control: the carry is taken exactly where the record ids stay in place.
        assert carries == [carried], label
        assert doc.undo(), label
        check(f"{label} undo")
        assert doc.redo(), label
        check(f"{label} redo")


def test_a_record_list_whose_ids_moved_is_not_carried(behaviours, monkeypatch):
    """Same record count, different OBJECTIDs in place (here: two records
    swapped): the index and the values start afresh."""
    from tededit import fields
    doc = pad_map(count=6, pads=(11,))
    assert _reads(doc, [11, 12, 13]) == _fresh_reads(doc, [11, 12, 13])
    m = kernel._modules()
    tree = m.format.parse(doc.preview_bytes)
    listed = tree.find_all(m.objects.OBJECT_LIST_PATH)[0].body.children
    rows = [i for i, child in enumerate(listed) if child.type_id == 0x44C]
    listed[rows[0]], listed[rows[1]] = listed[rows[1]], listed[rows[0]]
    tree._source = None
    swapped = kernel.parse_readonly(tree.to_bytes())
    previous = doc._behaviour_caches[0]
    monkeypatch.setattr(fields, "view", lambda document: SimpleNamespace(ted=swapped))
    entry = doc._carried_behaviours(b"swapped", previous)
    assert entry == (b"swapped", {}, [])
    # The same tree is carried (negative control for the comparison above).
    monkeypatch.setattr(fields, "view", lambda document: SimpleNamespace(ted=kernel.parse_readonly(doc.preview_bytes)))
    assert doc._carried_behaviours(b"same", previous)[2]


# ---------------------------------------------------------------- objects controller and docks

@pytest.fixture
def objects_window(make_window, app, behaviours):
    window = make_window()
    window.show_document(pad_map(count=40, pads=(11,)))
    settle(window, app)
    return window


def test_hidden_ids_are_the_objects_the_visibility_test_hides(objects_window, app, monkeypatch):
    from dataclasses import replace
    objects = objects_window.controllers.objects
    view = objects_window.controllers.view
    real = objects_window.document
    # One object with no owner mini (a filter never hides it).
    doc = SimpleNamespace(objects=(replace(real.objects[0], owner=None), *real.objects[1:]))
    monkeypatch.setattr(objects, "_selection_model", lambda: doc)
    owners = sorted({o.owner for o in doc.objects if o.owner is not None})
    for shown in (True, False):
        for filtered in (frozenset(), frozenset(owners[:1]), frozenset(owners), frozenset({77})):
            view.set("objects_visible", shown)
            view.set("faction_filter", filtered)
            expected = frozenset(o.objectid for o in doc.objects if not objects._visible_object(o))
            with monkeypatch.context() as patch:
                # Pinned: the filters are read once, not per object.
                patch.setattr(objects, "_visible_object", lambda obj: pytest.fail("asked per object"))
                assert objects.hidden_ids() == expected, (shown, filtered)
    assert len(owners) > 1


@pytest.mark.parametrize("duplicates", [False, True])
@pytest.mark.parametrize("query", ["", "prop", "PROP_B", "index", "no such type"])
def test_the_placement_notice_and_rows_match_the_provider(objects_window, app, monkeypatch, query, duplicates):
    from tededit import templates
    monkeypatch.setattr(templates, "IN_MAP_DUPLICATE_VERIFIED", duplicates)
    window = objects_window
    provider = fake_provider(window.document)
    window.template_provider = provider
    dock = window.placement_dock
    dock.provider = provider
    window.controllers.objects.set("type_search", query)
    dock.refresh()
    expected = any(not provider.enabled(choice) for choice in provider.choices())
    assert expected is not duplicates              # the map types are disabled exactly without duplicates
    assert (dock.notice.text() != "") is expected
    rows = [(dock.types.itemText(i), dock.types.model().item(i).isEnabled()) for i in range(dock.types.count())]
    choices = window.controllers.objects.placement_choices()
    assert rows == [(choice.label, choice.enabled) for choice in choices]
    current = dock.types.currentIndex()
    enabled = [i for i, (_, on) in enumerate(rows) if on]
    selected: templates.TemplateChoice | None = window.controllers.objects.get("placement_type")
    if selected is not None and query.casefold() not in selected.name.casefold():
        # M2: Legacy search hides rows without changing the shared placement choice.
        assert current == -1
    else:
        assert current == (enabled[0] if enabled else -1) or current in enabled


def test_the_placement_list_asks_each_choice_once(objects_window, app, monkeypatch):
    """Pinned fast paths: placement_choices asks enabled() once per listed
    choice, and the dock's notice reads the catalogue again only under a
    query (else its own rows are every choice)."""
    window = objects_window
    provider = fake_provider(window.document)
    window.template_provider = provider
    dock = window.placement_dock
    dock.provider = provider
    objects = window.controllers.objects
    dock.ensure_built()
    asked, listed = [], []
    real_enabled, real_choices = provider.enabled, provider.choices
    monkeypatch.setattr(provider, "enabled", lambda choice: asked.append(choice) or real_enabled(choice))
    monkeypatch.setattr(provider, "choices", lambda: listed.append(1) or real_choices())
    assert len(objects.placement_choices()) == len(asked) == len(real_choices())

    def reads(query):
        objects.set("type_search", query)
        listed.clear()
        dock.refresh()
        return len(listed)
    assert reads("prop") == reads("") + 1


# ---------------------------------------------------------------- features: zones tool and water

@pytest.fixture
def features_window(make_window, app, zone_map):
    window = make_window()
    window.show_document(zone_map[0])
    settle(window, app)
    return window


def test_zone_tool_edits_keep_the_selection_a_full_resync_shows(features_window, app, monkeypatch):
    """With the AI Zones tool and a decal selected: the view's selection
    restyle after a zone edit is the full resync's, and the window selects
    the zone again only when the controller's record moved."""
    window = features_window
    doc = window.document
    hub = window.controllers
    hub.decals.select_decal(0)
    hub.session_controller.set("tool", "AI Zones", force=True)
    hub.zones.set("record", 1)
    settle(window, app)
    assert window.view.decal_selection == (0,)
    view, calls = window.view, []
    real = view.select_feature

    def spy(*args, **kwargs):
        calls.append(args[:2])
        return real(*args, **kwargs)
    monkeypatch.setattr(view, "select_feature", spy)
    owned = {tuple(cell[:2]) for zone in doc.zones for cell in zone.cells}
    free = [(x, y) for y in range(doc.height) for x in range(doc.width) if (x, y) not in owned][:2]
    assert doc.paint_zone_cells(1, free)
    settle(window, app)
    assert calls == [("zones", 1)]              # sync_features' restyle only, not a second one
    assert_equivalent(window, app, "paint")
    for label, edit in (("rename", lambda: doc.set_zone_parameters(1, name="Renamed")),
                        ("add", lambda: doc.add_zone("Delta", (50., 50., 0.))),
                        ("delete", lambda: doc.delete_zone(0))):
        assert edit(), label
        assert_equivalent(window, app, label)
        assert doc.undo()
        assert_equivalent(window, app, f"{label} undo")
        assert doc.redo()
        assert_equivalent(window, app, f"{label} redo")
    # A record the view does not show (the controller moved it): selected again,
    # the decal outlines put back after.
    calls.clear()
    view._feature_selection = ("zones", 0, -1)
    assert doc.set_zone_parameters(0, name="Again")
    settle(window, app)
    assert ("zones", hub.zones.record) in calls and calls[-1] == ("zones", hub.zones.record)
    assert_equivalent(window, app, "record moved")


def test_feature_edits_keep_the_water_decode_and_settings_edits_replace_it(features_window, app, monkeypatch):
    window = features_window
    doc = window.document
    water = window.controllers.water
    from tededit.controllers import terrain
    reads = []
    real = terrain.fields.read_field

    water_fields = set(terrain.WATER_FIELDS.values())

    def counted(*args, **kwargs):
        if args[1] in water_fields:
            reads.append(args[1])
        return real(*args, **kwargs)
    monkeypatch.setattr(terrain.fields, "read_field", counted)
    # (A full resync decodes afresh: count only what the delta path reads.)
    for label, edit in (("zone rename", lambda: doc.set_zone_parameters(0, name="Gamma")),
                        ("track point", lambda: doc.move_control_point(0, 0, 25, 35)),
                        ("zone paint", lambda: doc.erase_zone_cells(0, [tuple(doc.zones[0].cells[0][:2])]))):
        assert edit(), label
        settle(window, app)
        assert not reads, label                        # no settings read changed
        assert_equivalent(window, app, label)
        reads.clear()
        assert doc.undo()
        settle(window, app)
        assert not reads, f"{label} undo"
        assert_equivalent(window, app, f"{label} undo")
        reads.clear()
    assert doc.set_field("terrain.water_opacity", None, 0.5)
    settle(window, app)
    assert reads and water.get("opacity") == pytest.approx(0.5)      # negative control: a settings edit decodes
    assert_equivalent(window, app, "water opacity")
    reads.clear()
    assert doc.undo()
    settle(window, app)
    assert reads
    assert_equivalent(window, app, "water opacity undo")
