"""RT8 (the design notes): the last two commits above the
50 ms window target, a team placement and a 77-object move. Every path here
keeps the RT2 contract (realtime_equivalence: the delta-synced window equals
a full resync) and each memo or skip has a staleness test and a negative
control."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import math

import pytest

from tededit import kernel

from editing_helpers import app, fake_3d, fake_provider, make_window, pad_map, object_map  # noqa: F401
from realtime_equivalence import assert_equivalent, settle
from test_realtime_change_sets import behaviours, check_undo_redo, objects_window  # noqa: F401


def _browser(window):
    from tededit.ui.asset_browser import AssetBrowser
    browsers = [b for b in window.findChildren(AssetBrowser) if b.view.isVisible()]
    assert browsers, "the Modern asset browser is shown"
    return browsers[0]


@pytest.fixture
def modern_window(objects_window, app):
    window = objects_window
    provider = fake_provider(window.document)
    window.template_provider.index = provider.index
    window._replace_shell("modern")
    settle(window, app)
    window._refresh_templates()
    settle(window, app)
    return window


# ---------------------------------------------------------------- asset cards

def test_placement_moves_one_card_and_matches_a_full_resync(modern_window, app, monkeypatch):
    """A type that enters the map moves its card from the index section to
    the map section: the browser moves that one row (no model reset), and
    the window equals a full resync after the placement, its undo and redo,
    and after deleting the type's last object."""
    window = modern_window
    doc = window.document
    browser = _browser(window)
    model = browser.model
    resets = []
    model.modelReset.connect(lambda: resets.append(1))
    choice = next(c for c in window.template_provider.choices() if c.source == "index")
    before = {(c.name, c.kind): c for c in model.cards}
    assert doc.place_objects(window.template_provider, choice, [(300, 300), (340, 320)])
    settle(window, app)
    assert resets == []
    # Untouched cards are the shown objects; the moved card is new.
    kept = [c for c in model.cards if before.get((c.name, c.kind)) is c]
    assert len(kept) == len(model.cards) - 1
    moved = model.cards[model.rows[(choice.name, doc.kind)]]
    assert moved.source == "map"
    assert_equivalent(window, app, "place index type")
    check_undo_redo(window, app, "place index type")
    placed = [o.objectid for o in doc.objects if o.type_crc == moved.choice.type_crc]
    assert placed
    resets.clear()
    assert doc.delete_objects(placed)
    settle(window, app)
    assert resets == []
    assert model.cards[model.rows[(choice.name, doc.kind)]].source == "index"
    assert_equivalent(window, app, "delete the type's last objects")


def test_the_equivalence_snapshot_sees_card_images(modern_window, app):
    """Negative control for asset_state: a card that keeps an image entry or
    a pending load a full refresh would not give it, or a failure the
    refresh clears, is a difference."""
    from tededit.ui.asset_browser import AssetCard
    window = modern_window
    browser = _browser(window)
    model = browser.model
    assert_equivalent(window, app, "before")
    card = next(c for c in model.cards if c.feature is None)
    dead = AssetCard(card.name, card.kind, path=card.path)   # held below: its id stays unused
    for spoil, label in ((lambda: model.images.__setitem__((id(dead), dead.path), object()), "dead image"),
                         (lambda: model.images.__setitem__((id(card), card.path + "x"), object()), "old path"),
                         (lambda: model.loading.add(dead), "dead load"),
                         (lambda: setattr(model.cards[0], "failure", "stale failure"), "failure")):
        card = next(c for c in model.cards if c.feature is None and c.name == dead.name)
        spoil()
        with pytest.raises(AssertionError):
            assert_equivalent(window, app, label)
        assert_equivalent(window, app, label + " cleared")    # the resync reset the model


def test_a_changed_image_source_resets_the_cards(modern_window, app):
    """Staleness: the cards' image sources (the document and the game data)
    are the ones the shown cards were read with, else a full reset."""
    window = modern_window
    browser = _browser(window)
    resets = []
    browser.model.modelReset.connect(lambda: resets.append(1))
    browser._card_sources = (browser._card_sources[0], object())   # another game
    browser.refresh_catalogue()
    assert resets == [1]
    browser.refresh_catalogue()                                   # the same sources again
    assert resets == [1]


def test_feature_cards_follow_their_image_sources(modern_window, app):
    """Staleness: the decal and track-texture cards' images come from the
    feature controllers; a change there replaces (and repaints) every
    feature card, while other cards stay."""
    window = modern_window
    browser = _browser(window)
    model = browser.model
    before = list(model.cards)
    features = {i for i, c in enumerate(before) if c.feature is not None}
    assert features
    window.controllers.tracks.set_texture_images({})
    settle(window, app)
    browser.flush()
    for i, card in enumerate(model.cards):
        assert (card is before[i]) == (i not in features)
    again = list(model.cards)
    browser.catalogue_stale()
    browser.flush()
    assert all(a is b for a, b in zip(model.cards, again))     # nothing changed: every card kept


def _cards(names, kind="land", **fields):
    from tededit.ui.asset_browser import AssetCard
    return [AssetCard(name, kind, **fields) for name in names]


@pytest.mark.parametrize("before, after, reset", [
    ("abcdef", "abcdef", False),
    ("abcdef", "adbcef", False),          # d moved up
    ("abcdef", "acdebf", False),          # b moved down
    ("abcdef", "fabcde", False),
    ("abcdef", "badcef", True),           # two swaps
    ("abcdef", "abcdeg", True),           # another key
    ("abcdef", "abcde", True),            # one fewer
])
def test_card_update_equals_a_replace(app, before, after, reset):
    from tededit.ui.asset_browser import AssetBrowser, AssetModel, _card_fields

    class Host:
        list_mode = False

    model = AssetModel(None)
    resets, moves = [], []
    model.modelReset.connect(lambda: resets.append(1))
    model.rowsInserted.connect(lambda *a: moves.append(a[1]))
    model.replace(_cards(before))
    resets.clear()
    shown = list(model.cards)
    # Every shown card has an image entry and a pending load: an entry may
    # stay only with its card (a dead card's id can come back for a new one).
    for card in shown:
        model.images[(id(card), card.path)] = object()
        model.loading.add(card)
    new = _cards(after)
    # One card's fields change in place (same key, same row).
    new[0].category = "Changed"
    model.update(new)
    assert [_card_fields(c) for c in model.cards] == [_card_fields(c) for c in new]
    assert model.rows == {(c.name, c.kind): i for i, c in enumerate(new)}
    assert bool(resets) == reset
    live = {(id(c), c.path) for c in model.cards}
    assert set(model.images) <= live and model.loading <= set(model.cards)
    if not reset:
        # Cards whose fields are unchanged stay the shown objects, but for
        # the moved one (a new row).
        moved = {c.name for c, d in zip(shown, new) if c.name != d.name}
        for card in model.cards[1:]:
            old = next((c for c in shown if c.name == card.name), None)
            assert card is old or card.name in moved or _card_fields(card) != _card_fields(old)
        assert len(moves) == (1 if moved else 0)


def test_feature_cards_are_replaced_unless_their_images_stand(app):
    """The kept-card rule for feature cards: an equal feature card is
    replaced and repainted unless the caller states its image source is
    unchanged."""
    from tededit.ui.asset_browser import AssetModel
    model = AssetModel(None)
    model.replace(_cards("ab", feature=(0, 0)))
    first = model.cards[0]
    changed = []
    model.dataChanged.connect(lambda a, b, roles: changed.append((a.row(), b.row())))
    model.update(_cards("ab", feature=(0, 0)), keep_features=True)
    assert model.cards[0] is first and changed == []
    model.update(_cards("ab", feature=(0, 0)))
    assert model.cards[0] is not first and changed == [(0, 1)]


# ---------------------------------------------------------------- record gates

def _gates(controller, doc, ids):
    from tededit.object_fields import FIELDS, field_gate
    return {f.key: field_gate(f, doc, ids, hidden_ids=controller._hidden, provider=controller.provider)
            for f in FIELDS}


def test_the_content_memo_answers_moved_records_as_the_gate(objects_window, app):
    """A moved record is a new object: its other fields' checks come from
    the content memo (record_inputs), and every answer equals the plain
    gate, after moves, rotations and their undo."""
    from tededit.object_fields import FIELDS
    window = objects_window
    doc = window.document
    objects = window.controllers.objects
    ids = tuple(o.objectid for o in doc.objects[:8])
    objects.select(ids)
    settle(window, app)

    def memoised():
        return {f.key: objects.field_state(f.key)[:2] for f in FIELDS}

    assert memoised() == _gates(objects, doc, ids)
    computed = []
    original = objects._record_gate

    def spy(key, record, compute, inputs=None):
        def counted():
            computed.append(key)
            return compute()
        return original(key, record, counted, inputs)

    objects._record_gate = spy
    try:
        doc.move_objects({oid: (100 + 7 * n, 120 + 5 * n) for n, oid in enumerate(ids)})
        settle(window, app)
        assert memoised() == _gates(objects, doc, ids)
        # Only the checks that read the position payload ran again.
        from tededit.object_fields import field_for
        registry = kernel.import_kernel_module("ted_fields").REGISTRY
        position_mini = registry["object.position"].mini_id
        rerun = {key for key in computed}
        assert rerun and all(registry[field_for(key).kernel].mini_id == position_mini for key in rerun)
        computed.clear()
        doc.rotate_objects({ids[0]: 45.0})
        settle(window, app)
        assert memoised() == _gates(objects, doc, ids)
        assert doc.undo() and doc.undo()
        settle(window, app)
        assert memoised() == _gates(objects, doc, ids)
    finally:
        objects._record_gate = original


def test_the_content_memo_keys_on_every_payload_it_reads(objects_window, app):
    """Negative control: the same record id and type with a corrupt
    rotation mirror (0x12), which only the rotation check reads, is refused
    by that check, memo or not; a fresh object with equal inputs is answered
    from the memo."""
    from dataclasses import replace
    from tededit.object_fields import field_for, field_gate
    window = objects_window
    doc = window.document
    objects = window.controllers.objects
    good = doc.objects[3]
    minis = tuple((mini, b"\x00" if mini == 0x12 else payload)
                  for mini, payload in dict(good.fields)["object.transform_minis"])
    bad = replace(good, fields=tuple((k, minis if k == "object.transform_minis" else v) for k, v in good.fields))
    twin = replace(good)                         # equal inputs, a new object
    field = field_for("angle_z")

    def memo(key, record, compute, inputs=None):
        objects._hold_record_gates()
        return objects._record_gate(key, record, compute, inputs)

    roster = doc.objects
    try:
        for record in (good, bad, twin):
            doc.objects = tuple(record if o is good else o for o in roster)
            assert field_gate(field, doc, (good.objectid,), memo=memo) == field_gate(field, doc, (good.objectid,))
        assert field_gate(field, doc, (good.objectid,))[0] is True
        doc.objects = tuple(bad if o is good else o for o in roster)
        assert field_gate(field, doc, (good.objectid,), memo=memo)[0] is False
    finally:
        doc.objects = roster


def test_the_content_memo_keys_on_the_field(objects_window, app):
    """Negative control: two fields whose record inputs are equal (a record
    with neither of their minis) are refused each with its own reason."""
    from dataclasses import replace
    from tededit.object_fields import field_for, field_gate
    doc = objects_window.document
    objects = objects_window.controllers.objects
    good = doc.objects[3]
    bare = replace(good, fields=tuple((k, () if k == "object.transform_minis" else v) for k, v in good.fields))

    def memo(key, record, compute, inputs=None):
        objects._hold_record_gates()
        return objects._record_gate(key, record, compute, inputs)

    roster = doc.objects
    try:
        doc.objects = tuple(bare if o is good else o for o in roster)
        answers = {}
        for key in ("health", "enable_level"):
            field = field_for(key)
            answers[key] = field_gate(field, doc, (good.objectid,), memo=memo)
            assert answers[key] == field_gate(field, doc, (good.objectid,))
            assert answers[key][0] is False and field.kernel in answers[key][1]
        assert answers["health"] != answers["enable_level"]
    finally:
        doc.objects = roster


def test_record_inputs_name_what_the_refusal_reads():
    """The content key holds the object id, the type and the field's own
    payloads (with the 0x12 mirror for the rotation), in record order."""
    from types import SimpleNamespace
    from tededit.object_fields import field_for, record_inputs
    registry = kernel.import_kernel_module("ted_fields").REGISTRY
    payloads = {0x12: [b"m"], registry["object.rotation"].mini_id: [b"r"]}
    obj = SimpleNamespace(type_crc=7)
    rotation = field_for("angle_z")
    key = record_inputs(rotation, registry[rotation.kernel], 5, obj, lambda mini: payloads.get(mini, ()))
    assert key == (5, 7, (b"r",), (b"m",))
    other = next(f for f in __import__("tededit.object_fields", fromlist=["FIELDS"]).FIELDS
                 if f.key not in ("marker_hint", "starting_object") and f.kernel != "object.rotation")
    row = registry[other.kernel]
    assert record_inputs(other, row, 5, obj, lambda mini: payloads.get(mini, ()))[3] is None


# ---------------------------------------------------------------- batch positions

def _reference_position(tree, heights, x, y, z, *, keep_z=False):
    """kernel.object_position as it stood before RT8 (the reference revision), copied here
    so the batch is compared with an independent per-object read."""
    m = kernel._modules()
    if not all(math.isfinite(float(v)) for v in (x, y, z)):
        raise kernel.WriteRefusal("invalid-position", "Position must be finite")
    kind = m.populate.header_kind(tree)
    if kind == "land":
        grid = kernel._height_grid(tree)
        m.terrain.world_to_grid(grid, x, y)
        units = m.terrain.CELL_WORLD_UNITS
        x, y = max(0., min(float(x), (grid.width-1)*units)), max(0., min(float(y), (grid.height-1)*units))
        if not keep_z:
            current = kernel._current_height_grid(grid, heights, m.terrain.HEIGHT_SCALE)
            gx, gy = m.terrain.world_to_grid(current, x, y)
            z = m.terrain.sample_height(current, gx, gy)
    elif kind == "space":
        extent = kernel.space_extent(tree)
        m.populate._check_space_bounds((x, y, z), extent)
    else:
        raise kernel.WriteRefusal("unsupported-kind", "Unknown map frame")
    return float(x), float(y), float(z)


def _outcome(read):
    """The values, or the refusal's class, type and message."""
    try:
        return "ok", read()
    except Exception as exc:
        return "refused", type(exc).__name__, getattr(exc, "error_class", None), str(exc)


def _reference_batch(tree, heights, points, keep_z):
    return [_reference_position(tree, heights, *p, keep_z=keep_z) for p in points]


@pytest.mark.parametrize("kind", ["land", "space"])
def test_object_positions_equal_the_reference_reads(kind):
    doc = object_map(kind=kind, count=12)
    near = [(o.position[0] + 13, o.position[1] - 9, o.position[2]) for o in doc.objects]
    cases = {
        "near": near,
        "far": near[:3] + [(-50., 1e9, 0.), (1e9, -1e9, 5.)],          # clamped on land, refused in space
        "non-finite first": [(math.nan, 0., 0.)] + near[:2],
        "non-finite later": near[:2] + [(0., math.inf, 0.)] + near[2:4],
        "far then non-finite": near[:1] + [(1e9, 1e9, 1e9), (math.inf, 0., 0.)],
        "empty": [],
    }
    refused = 0
    for name, points in cases.items():
        for keep_z in (False, True):
            want = _outcome(lambda: _reference_batch(doc.tree, doc.heights, points, keep_z))
            got = _outcome(lambda: kernel.object_positions(doc.tree, doc.heights, points, keep_z=keep_z))
            assert got == want, (kind, name, keep_z)
            assert _outcome(lambda: [kernel.object_position(doc.tree, doc.heights, *p, keep_z=keep_z)
                                     for p in points]) == want
            refused += want[0] == "refused"
    assert refused >= 4                       # the refusal cases above do refuse


def test_object_positions_raise_the_first_refusal(objects_window, monkeypatch):
    doc = objects_window.document
    good = (100., 100., 0.)
    with pytest.raises(kernel.WriteRefusal) as batch:
        kernel.object_positions(doc.tree, doc.heights, [good, (math.inf, 0., 0.), good])
    assert batch.value.error_class == "invalid-position" and "finite" in str(batch.value)
    m = kernel._modules()
    monkeypatch.setattr(m.populate, "header_kind", lambda tree: None)
    for points in ([good], [good, (math.inf, 0., 0.)]):
        want = _outcome(lambda: _reference_batch(doc.tree, doc.heights, points, False))
        assert _outcome(lambda: kernel.object_positions(doc.tree, doc.heights, points)) == want
        assert want[2] == "unsupported-kind"
    # The finite check comes before the frame, as each per-object read had it.
    points = [(math.inf, 0., 0.)]
    assert _outcome(lambda: kernel.object_positions(doc.tree, doc.heights, points))[2] == "invalid-position"
    assert kernel.object_positions(doc.tree, doc.heights, []) == []


# ---------------------------------------------------------------- retired parses

def test_displaced_parses_wait_for_the_settle(monkeypatch):
    """The read-only cache's displaced entries are freed at the next settle,
    never read again, and at most _RETIRED_LIMIT wait."""
    import gc
    import weakref
    monkeypatch.setattr(kernel, "_retired_parses", [])
    kernel.release_retired_parses()

    class Tree:
        pass

    refs = []
    for n in range(kernel._READONLY_PARSE_CACHE_SIZE + 4):
        raw, tree = bytes([n]) * (n + 8), Tree()
        refs.append(weakref.ref(tree))
        kernel._remember_readonly(raw, tree)
        del tree
    gc.collect()
    alive = [ref() is not None for ref in refs]
    # Four cached, two retired, the oldest two freed at once.
    assert alive == [False, False, True, True, True, True, True, True]
    assert len(kernel._retired_parses) == kernel._RETIRED_LIMIT
    retired = [entry[1] for entry in kernel._retired_parses]
    assert all(kernel._cached_readonly(entry[0]) is None for entry in kernel._retired_parses)
    del retired
    assert kernel.retired_parses_pending()
    assert kernel.release_retired_parses() == 2
    gc.collect()
    assert [ref() is not None for ref in refs] == [False] * 4 + [True] * 4
    assert not kernel.retired_parses_pending()
    kernel.forget_readonly_parses()


def test_the_window_settle_releases_displaced_parses(objects_window, app, monkeypatch):
    window = objects_window
    monkeypatch.setattr(kernel, "_retired_parses", [object()])
    window._settled()
    assert not kernel.retired_parses_pending()
    # Held while a gesture is open, as the dropped undo entries are.
    kernel._retired_parses.append(object())
    monkeypatch.setattr(window, "_sweep_blocked", lambda: True)
    window._settled()
    assert kernel.retired_parses_pending() and window._release_timer.isActive()
    window._release_timer.stop()
    kernel.release_retired_parses()


# ---------------------------------------------------------------- roster rows

def test_the_incremental_roster_equals_a_full_read(objects_window):
    doc = objects_window.document
    ids = [o.objectid for o in doc.objects[:5]]
    assert doc.move_objects({oid: (150 + n, 160 + n) for n, oid in enumerate(ids)})
    assert doc.objects == kernel.object_roster(doc._object_preview_bytes)
    assert doc.delete_objects(ids[:2])
    assert doc.objects == kernel.object_roster(doc._object_preview_bytes)


def test_the_incremental_roster_without_roster_fields(objects_window, monkeypatch):
    """An older kernel (no roster_fields) reads objects_roster's rows: the
    same roster either way."""
    from types import SimpleNamespace
    doc = objects_window.document
    previous = doc.objects
    ids = [o.objectid for o in previous[:3]]
    assert doc.move_objects({oid: (210 + n, 160) for n, oid in enumerate(ids)})
    operations = doc.pending_object_ops[-3:]
    with_rows = kernel.incremental_object_roster(doc._object_preview_bytes, previous, operations)
    real = kernel._modules

    class Older:
        def __init__(self, module):
            self._module = module

        def __getattr__(self, name):
            if name == "roster_fields":
                raise AttributeError(name)
            return getattr(self._module, name)

    def older(*args, **kwargs):
        m = real(*args, **kwargs)
        return SimpleNamespace(**{**vars(m), "objects": Older(m.objects)}) if hasattr(m, "__dict__") else m

    monkeypatch.setattr(kernel, "_modules", older)
    assert kernel.incremental_object_roster(doc._object_preview_bytes, previous, operations) == with_rows
    assert with_rows == kernel.object_roster(doc._object_preview_bytes)


# ---------------------------------------------------------------- behaviour index

def test_undo_brings_back_a_proven_behaviour_index(objects_window, app, monkeypatch):
    """After an undo the behaviour cache of the earlier bytes takes the
    departing index when it answers as a fresh one (same records, same
    ids), and its reads equal the kernel readers'."""
    window = objects_window
    doc = window.document
    pad = 11
    reads = kernel.import_kernel_module("ted_build_pads")
    built = []
    objects = kernel.import_kernel_module("ted_objects")
    original = objects.ObjectIndex.__init__

    def counting(self, ted):
        built.append(1)
        original(self, ted)

    monkeypatch.setattr(objects.ObjectIndex, "__init__", counting)
    first = doc.starting_object(pad)
    assert doc.move_objects({12: (200, 220)})
    doc.starting_object(pad)
    assert doc.undo()
    built.clear()
    assert doc.starting_object(12) is None and doc.starting_object(pad) == first
    assert built == []
    from tededit import fields
    assert first == reads.starting_object(fields.view(doc).ted, pad)


def test_a_different_record_list_is_not_carried(objects_window):
    """Negative control: a parse with another record count gets no carried
    index, both when the ids after the change moved (a middle delete) and
    when every remaining record keeps its id in place (the last one
    deleted: only the count differs)."""
    doc = objects_window.document
    doc.starting_object(11)
    previous = doc._behaviour_caches[0]
    assert doc.delete_objects([doc.objects[-1].objectid])
    assert doc._carried_index(previous) is None
    assert doc.undo()
    assert doc._carried_index(previous) is not None      # the same records again
    assert doc.delete_objects([14])
    assert doc._carried_index(previous) is None


# ---------------------------------------------------------------- roster membership delta

def test_the_roster_follows_adds_and_removes_without_a_rebuild(objects_window, app, monkeypatch):
    """A placement (added at the end), a delete and the placement's undo
    update the controller's roster in place; the undo of a delete in the
    middle (ids come back out of order) rebuilds it. The window equals a
    full resync after each (the controller's roster, hover ordinals, hidden
    set and type set are part of that state)."""
    window = objects_window
    doc = window.document
    objects = window.controllers.objects
    provider = fake_provider(doc)
    choice = next(c for c in provider.choices() if c.source == "index")
    results = []
    original = objects._roster_membership_delta

    def spy(document, ids):
        results.append(original(document, ids))
        return results[-1]

    monkeypatch.setattr(objects, "_roster_membership_delta", spy)
    assert doc.place_objects(provider, choice, [(300, 300), (340, 320)])
    assert_equivalent(window, app, "place")
    assert results == [True]
    assert doc.undo()
    assert_equivalent(window, app, "place undone")
    assert results[-1] is True
    middle = [o.objectid for o in doc.objects[10:13]]
    assert doc.delete_objects(middle)
    assert_equivalent(window, app, "delete in the middle")
    assert results[-1] is True
    assert doc.undo()
    assert_equivalent(window, app, "delete undone")
    assert results[-1] is False          # the ids come back in the middle: a rebuild


def test_a_roster_with_duplicate_ids_is_rebuilt(objects_window, app):
    """Negative control: duplicated ids share one roster entry, so the
    membership delta declines and the rebuild runs."""
    from dataclasses import replace
    window = objects_window
    doc = window.document
    objects = window.controllers.objects
    roster = doc.objects
    try:
        doc.objects = (*roster, replace(roster[0]))
        assert objects._roster_membership_delta(doc, {roster[0].objectid}) is False
        # A new id listed twice at the end (the kept roster plus the added
        # ids would read as the document's order).
        new = replace(roster[0], objectid=max(o.objectid for o in roster) + 1)
        doc.objects = (*roster, new, replace(new))
        assert objects._roster_membership_delta(doc, {new.objectid}) is False
    finally:
        doc.objects = roster


def test_a_removed_hidden_object_leaves_the_hidden_set(objects_window, app):
    """Deleting objects the owner filter hides, and the undo, keep the hidden
    set to the shown roster, as a rebuild does."""
    window = objects_window
    doc = window.document
    objects = window.controllers.objects
    owners = sorted({o.owner for o in doc.objects if o.owner is not None})
    window.controllers.view.set("faction_filter", frozenset(owners[:1]))
    settle(window, app)
    hidden = [o.objectid for o in doc.objects if o.objectid in objects._hidden][-2:]
    assert hidden and set(hidden) <= objects._hidden
    assert doc.delete_objects(hidden)
    assert_equivalent(window, app, "hidden objects deleted")
    assert not set(hidden) & objects._hidden
    assert doc.undo()
    assert_equivalent(window, app, "hidden objects back")
    assert set(hidden) <= objects._hidden


# ---------------------------------------------------------------- placement checks per template

def test_each_template_is_checked_once_per_staging_call(objects_window, monkeypatch):
    """The same template object passes once per call; another template (or
    a call without the dict) is checked again, and a failing one refuses."""
    from dataclasses import replace
    doc = objects_window.document
    provider = fake_provider(doc)
    index = provider.index
    template = index.templates["INDEX_ONLY"]
    templates = kernel.import_kernel_module("ted_templates")
    parses = []
    original = templates.parse_record

    def counting(raw):
        parses.append(raw)
        return original(raw)

    monkeypatch.setattr(templates, "parse_record", counting)

    def op(t, oid):
        return kernel.ObjectOperation("place", oid, (100., 100., 0., 0., 0., 0.), index, t)

    validated = {}
    kernel._placement_job(op(template, 900), validated)
    kernel._placement_job(op(template, 901), validated)
    assert len(parses) == 1
    kernel._placement_job(op(template, 902))
    assert len(parses) == 2
    twin = replace(template)                      # equal, another object: checked again
    kernel._placement_job(op(twin, 903), validated)
    assert len(parses) == 3
    broken = replace(template, record_bytes=template.record_bytes[:-3])
    with pytest.raises(Exception):
        kernel._placement_job(op(broken, 904), validated)


def test_one_staging_call_checks_each_template_once(objects_window, monkeypatch):
    """Through MapDocument.place_objects: every job of one staging call shares
    one validation dict, the template's checks (validate_template) run once
    per call (a new call checks again), and a template that fails its checks
    refuses exactly as without the dict."""
    from dataclasses import replace
    doc = objects_window.document
    provider = fake_provider(doc)
    choice = next(c for c in provider.choices() if c.source == "index")
    template = provider.index.templates["INDEX_ONLY"]
    templates = kernel.import_kernel_module("ted_templates")
    checks, jobs = [], []
    check = templates.validate_template
    monkeypatch.setattr(templates, "validate_template",
                        lambda parsed, record, name, *rest: (checks.append(name), check(parsed, record, name, *rest))[1])
    job = kernel._placement_job

    def spy(op, validated=None):
        jobs.append((op.template, validated))
        return job(op, validated)

    monkeypatch.setattr(kernel, "_placement_job", spy)
    points = [(300. + 30 * k, 300.) for k in range(4)]
    assert doc.place_objects(provider, choice, points)
    assert len(jobs) == 4 and all(t is template for t, _ in jobs)
    shared = jobs[0][1]
    assert shared is not None and all(v is shared for _, v in jobs)
    assert checks == ["INDEX_ONLY"]
    jobs.clear(); checks.clear()
    assert doc.place_objects(provider, choice, points[:2])
    assert jobs[0][1] is not shared and checks == ["INDEX_ONLY"]

    # A template that fails its checks: the refusal and the untouched
    # document are those of the unshared path (validated=None every time).
    broken = replace(template, record_bytes=template.record_bytes[:-3])
    provider.index.templates["INDEX_ONLY"] = broken
    before = (doc.objects, doc.preview_bytes)

    def place():
        return _outcome(lambda: doc.place_objects(provider, choice, points))

    shared_refusal = place()
    assert shared_refusal[0] == "refused" and (doc.objects, doc.preview_bytes) == before
    monkeypatch.setattr(kernel, "_placement_job", lambda op, validated=None: job(op, None))
    assert place() == shared_refusal and (doc.objects, doc.preview_bytes) == before


# ---------------------------------------------------------------- header kind memo

def test_the_header_kind_follows_the_tree(objects_window, monkeypatch):
    doc = objects_window.document
    calls = []
    original = kernel.document_kind
    monkeypatch.setattr(kernel, "document_kind", lambda tree: (calls.append(tree), original(tree))[1])
    doc._kind_memo = None
    assert doc.editable and doc.editable
    assert len(calls) == 1
    held = doc.tree
    doc.tree = kernel.parse_sealed(doc.preview_bytes)     # another tree object: read again
    try:
        assert doc.editable and len(calls) == 2
        monkeypatch.setattr(kernel, "is_sealed", lambda tree, fmt=None: False)
        doc._kind_memo = None
        assert doc.editable and doc.editable
        assert len(calls) == 4                             # an unsealed tree is never kept
    finally:
        doc.tree = held


# ---------------------------------------------------------------- 2D markers

def _marker_invariant(view, objects):
    """Each marker holds its row and the very object shown there, at its
    position, as a fresh marker would."""
    from tededit.ui.map_view import world_to_grid
    assert len(view.markers) == len(objects) and view._marker_objects == list(objects)
    for row, (marker, obj) in enumerate(zip(view.markers, objects)):
        assert marker.data(0) == row and marker.data(1) is obj and view._marker_objects[row] is obj
        gx, gy = world_to_grid(*obj.position[:2])
        assert (round(marker.pos().x(), 4), round(marker.pos().y(), 4)) == (round(gx, 4), round(-gy, 4))


def test_markers_hold_the_shown_objects_on_every_path(objects_window, app):
    """The add/remove path skips a leading run of markers that show the very
    objects, none of them changed; that needs every path to leave each
    marker holding the shown object itself, not an equal one. Negative
    controls: an equal copy (positional path, full path), and a moved
    object inside the leading run of an add."""
    from dataclasses import replace
    from types import SimpleNamespace
    view = objects_window.view
    objects = list(objects_window.document.objects)
    model = SimpleNamespace(objects=objects)
    view.sync_objects(model)
    _marker_invariant(view, objects)
    # Positional path: equal copies of rows 0 and 3.
    objects = [replace(o) if i in (0, 3) else o for i, o in enumerate(objects)]
    model.objects = objects
    view.sync_objects(model, changed={objects[0].objectid, objects[3].objectid})
    _marker_invariant(view, objects)
    # Full path: an equal copy of row 1.
    objects = [replace(o) if i == 1 else o for i, o in enumerate(objects)]
    model.objects = objects
    view.sync_objects(model)
    _marker_invariant(view, objects)
    # Add path: row 2 moves as an object is appended (the run must stop at 2).
    moved = replace(objects[2], position=(objects[2].position[0] + 40., objects[2].position[1] + 40.,
                                         objects[2].position[2]))
    added = replace(objects[5], objectid=max(o.objectid for o in objects) + 1)
    objects = [moved if i == 2 else o for i, o in enumerate(objects)] + [added]
    model.objects = objects
    view.sync_objects(model, changed={moved.objectid, added.objectid})
    _marker_invariant(view, objects)
    # Remove path with an equal copy in front and no id named for it.
    removed = objects[4]
    objects = [replace(objects[0])] + objects[1:4] + objects[5:]
    model.objects = objects
    view.sync_objects(model, changed={removed.objectid})
    _marker_invariant(view, objects)


def test_layer_z_adjust_follows_the_catalogue(objects_window, monkeypatch):
    """Kept per catalogue object: the same catalogue answers from the memo,
    another one afresh (negative control)."""
    from types import SimpleNamespace
    from tededit.ui import main_window
    window = objects_window
    calls = []
    monkeypatch.setattr(main_window, "layer_z_adjust", lambda catalogue, name: (calls.append(name), catalogue.z)[1])
    monkeypatch.setattr(window, "_catalogue_names", lambda catalogue: {7: "TYPE"})
    first, second = SimpleNamespace(z=1.5), SimpleNamespace(z=-2.0)
    window.template_provider.xml = first
    assert window._layer_z_adjust(7) == 1.5 and window._layer_z_adjust(7) == 1.5 and len(calls) == 1
    assert window._layer_z_adjust(8) is None
    window.template_provider.xml = second
    assert window._layer_z_adjust(7) == -2.0 and len(calls) == 2
