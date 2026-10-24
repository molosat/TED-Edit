"""Real-time editing RT5: length-changing edits staged locally.

On a kernel whose ``populate.synthesize`` takes ``verify`` (kernel
RT5), an object delete, a placement or duplicate (with or without a team
entry), a zone paint or erase and a track point add or delete are staged by
the kernel's local path like a move: the bytes are built from the edited
copy-on-write tree, the planner refusals and postconditions run, and the
whole-file re-encode and re-parse are owed (a ``kernel.Deferred``). Each such
pair chains on the pinned tree it was planned on, so a burst of mixed local
edits owes one check; a failure refuses every write. On an older kernel the
same edits take the full path and come back verified, with the same bytes.
A fake ``kernel.verify_full`` fails on demand."""
import inspect
import struct

import pytest

from editing_helpers import fake_provider
from tededit import kernel, verify
from tededit.document import UNVERIFIED, MapDocument, SaveRefused
from tededit.templates import TemplateProvider
from test_features import build_feature_map, fx, helper
from test_objects import NAMES, object_map  # noqa: F401  (fixture)
from test_realtime_verify import Verifications
from test_settings import settings_map  # noqa: F401  (fixture)


def length_changes_local():
    """Whether this kernel stages length-changing edits locally (RT5)."""
    m = kernel._modules()
    return kernel._verifies_locally(m.populate.synthesize, getattr(m.edit, "verify_full", None))


RT5 = length_changes_local()
needs_rt5 = pytest.mark.skipif(not RT5, reason="the kernel stages length-changing edits on its full path")


@pytest.fixture
def checks(monkeypatch):
    fake = Verifications(kernel.verify_full)
    monkeypatch.setattr(kernel, "verify_full", fake)
    return fake


@pytest.fixture
def installs(monkeypatch):
    calls = []
    monkeypatch.setattr(kernel, "install_document", lambda path, staged, **kwargs: calls.append(staged))
    return calls


@pytest.fixture
def zone_map(settings_map):
    """build_feature_map with a consistent zone leaf (two zones with their
    cell counts) on a 4 x 4 grid, a decal and a three-point track."""
    doc, raw = build_feature_map(settings_map)
    fmt = kernel.import_kernel_module("ted_format")
    zones = helper("test_ted_hint_zones")
    tree = fmt.parse(raw)
    leaf = tree.find_all((("c", 1), ("c", 0x10B)))[0]
    leaf.body.payload = leaf.body.payload.replace(fx.mini(3, struct.pack("<I", 725)),
                                                fx.mini(3, struct.pack("<I", 2)))
    properties = zones.properties(5678, "Beta")
    properties = properties.replace(fx.mini(3, struct.pack("<I", 725)), fx.mini(3, struct.pack("<I", 1)))
    leaf.body.payload += zones.zone(properties, connections=[(1234, 34)], cells=[(0, 0, 1)])
    raw = tree.to_bytes(use_cache=False)
    doc.path.write_bytes(raw)
    return MapDocument(doc.path), raw


def _free_cells(doc, count=2):
    owned = {tuple(cell[:2]) for zone in doc.zones for cell in zone.cells}
    return [(x, y) for y in range(doc.height) for x in range(doc.width) if (x, y) not in owned][:count]


def _next_ids(doc, count):
    return kernel.import_kernel_module("ted_populate").allocate_ids([obj.objectid for obj in doc.objects], count)


def _index_choice(provider):
    return next(choice for choice in provider.choices() if choice.source == "index")


# kind -> (map fixture, edit); each edit changes the file's length.
EDITS = {
    "delete": ("object_map", lambda doc: doc.delete_objects([11])),
    "delete_team": ("object_map", lambda doc: doc.delete_objects([12])),      # keys a team entry
    "place": ("object_map", lambda doc: doc.place_objects(
        fake_provider(doc), _index_choice(fake_provider(doc)), [(30, 30), (60, 20)])),
    "duplicate_team": ("object_map", lambda doc: doc.duplicate_objects(TemplateProvider(doc, NAMES), [12])),
    "zone_paint": ("zone_map", lambda doc: doc.paint_zone_cells(0, _free_cells(doc))),
    "zone_erase": ("zone_map", lambda doc: doc.erase_zone_cells(0, [tuple(doc.zones[0].cells[0][:2])])),
    "track_add_point": ("zone_map", lambda doc: doc.add_control_point(0, 20, 40)),
    "track_delete_point": ("zone_map", lambda doc: doc.delete_control_point(0, 1)),
}


@pytest.fixture(params=sorted(EDITS))
def edit(request):
    fixture, apply = EDITS[request.param]
    doc, _raw = request.getfixturevalue(fixture)
    return request.param, doc, apply


def _shown(doc):
    return (doc.preview_bytes, doc.objects, doc.decals, doc.tracks, doc.zones)


def test_each_length_change_matches_the_full_path(edit, checks):
    """Local on an RT5 kernel (owed, pinned, then verified by its own
    check), full path on an older one; the same bytes and reads either way."""
    kind, doc, apply = edit
    assert doc.verification == verify.VERIFIED
    apply(doc)
    check = doc.verification_check
    if RT5:
        assert doc.verification == verify.PENDING, kind
        assert check.debt is not None and check.debt.data is doc.preview_bytes
        assert check.tree.deferred_verification and check.inherited == () and check.subsumed == ()
        assert kernel.parse_readonly(doc.preview_bytes) is check.tree
    else:
        assert check is None and doc.verification == verify.VERIFIED, kind
    full = MapDocument(doc.path)
    with kernel.full_verification():
        apply(full)
    assert full.verification_check is None
    assert _shown(doc) == _shown(full)
    assert doc.verify_now() == verify.VERIFIED and doc.verification_check is check
    assert len(checks.calls) == (1 if RT5 else 0)
    assert kernel.object_roster(doc.preview_bytes) == doc.objects


@needs_rt5
def test_a_failing_length_change_blocks_save_and_autosave_until_replayed(edit, checks, installs):
    kind, doc, apply = edit
    before = doc.path.read_bytes()
    apply(doc)
    staged = doc.preview_bytes
    checks.fail(staged)
    with pytest.raises(SaveRefused) as refusal:
        doc.save(backup=False)
    assert refusal.value.error_class == UNVERIFIED and installs == []
    assert doc.verification == verify.FAILED and doc.dirty and doc.path.read_bytes() == before
    with pytest.raises(SaveRefused) as refusal:
        doc.autosave_job()()
    assert refusal.value.error_class == UNVERIFIED
    with pytest.raises(SaveRefused):
        doc.save(doc.path.with_name("copy.ted"), backup=False)
    assert not doc.path.with_name("copy.ted").exists()
    # The replay through the full gates recovers it, with the same bytes.
    doc.replay_from_checkpoint()
    assert doc.verification == verify.VERIFIED and doc.preview_bytes == staged
    assert doc.save(backup=False).written and installs == [staged]


# --- chains of mixed kinds ------------------------------------------------------

def _mixed_chain(doc):
    """Placements, moves, a delete, zone, track and decal edits: length
    changing (RT5) and length preserving (RT3) local edits in turn."""
    provider = fake_provider(doc)
    placed = doc.place_objects(provider, _index_choice(provider), [(30, 30), (50, 20)])
    steps = [
        lambda: doc.move_object(placed[0], 40, 35),
        lambda: doc.paint_zone_cells(0, _free_cells(doc)),
        lambda: doc.delete_objects([placed[1]]),
        lambda: doc.add_control_point(0, 20, 40),
        lambda: doc.move_decal(0, 30, 30),
        lambda: doc.erase_zone_cells(1, [tuple(doc.zones[1].cells[0][:2])]),
        lambda: doc.delete_control_point(0, 0),
    ]
    checks = [doc.verification_check]
    for step in steps:
        assert step() is not False
        checks.append(doc.verification_check)
    return checks


@needs_rt5
def test_a_mixed_local_chain_owes_one_check(zone_map, checks, installs):
    doc, _raw = zone_map
    chain = _mixed_chain(doc)
    assert all(check.tree is not None for check in chain)
    # Each pair was planned on the one before it: it subsumes that pair's
    # serialization check and inherits nothing.
    assert chain[0].inherited == () and chain[0].subsumed == ()
    for earlier, later in zip(chain, chain[1:]):
        assert later.subsumed == (earlier,) and later.inherited == ()
        assert later.debt.planned_on is earlier.debt
    base, operations = doc._object_base_bytes, tuple(doc.pending_operations)
    doc.save(backup=False)
    assert [after for after, _ in checks.calls] == [chain[-1].data] and installs == [chain[-1].data]
    # Every step through the kernel's full gates, from the opened map: the same bytes.
    with kernel.full_verification():
        assert kernel.stage_operations(base, operations) == chain[-1].data


@needs_rt5
@pytest.mark.parametrize("failing", ["last", "middle"])
def test_a_mixed_chain_is_decided_by_its_own_check(zone_map, checks, installs, failing):
    """The newest pair's check decides its bytes; an earlier pair it
    subsumed failing does not block it, and stays failed for undo."""
    doc, _raw = zone_map
    chain = _mixed_chain(doc)
    target = chain[-1] if failing == "last" else chain[3]
    checks.fail(target.data)
    if failing == "last":
        with pytest.raises(SaveRefused) as refusal:
            doc.save(backup=False)
        assert refusal.value.error_class == UNVERIFIED and installs == []
        assert doc.verification == verify.FAILED and "earlier edit" not in str(refusal.value)
        return
    assert target.ensure() == verify.FAILED
    doc.save(backup=False)
    assert installs == [chain[-1].data] and chain[-1].verified


@needs_rt5
def test_a_full_path_step_in_a_mixed_chain_keeps_the_earlier_pairs_owed(zone_map, checks, installs):
    doc, _raw = zone_map
    provider = fake_provider(doc)
    doc.place_objects(provider, _index_choice(provider), [(30, 30)])
    placed = doc.verification_check
    doc.paint_zone_cells(0, _free_cells(doc))
    painted = doc.verification_check
    doc.set_field("map.name", None, "Changed")              # settings: the full path
    named = doc.verification_check
    assert named.tree is None and named.inherited == (painted,)
    doc.add_control_point(0, 20, 40)                        # local, planned on the settings' fresh parse
    last = doc.verification_check
    assert last.inherited == (named,) and last.subsumed == ()
    checks.fail(placed.data)
    doc.verify_now()
    # The paint subsumed the placement: its own check passes, and so does the chain.
    assert painted.verified and last.verified and placed.state == verify.PENDING
    checks.fail(painted.data)
    doc.undo()
    doc.undo()
    assert doc.verification_check is painted and painted.verified       # a verified pair stays verified
    doc.redo()
    doc.redo()
    assert doc.verification_check is last and last.verified
    doc.save(backup=False)
    assert installs == [last.data]


@needs_rt5
def test_a_failed_pair_in_a_chain_fails_everything_staged_after_it(zone_map, checks, installs):
    doc, _raw = zone_map
    doc.delete_control_point(0, 1)
    first = doc.verification_check
    checks.fail(first.data)
    assert doc.verify_now() == verify.FAILED
    calls = len(checks.calls)
    provider = fake_provider(doc)
    doc.place_objects(provider, _index_choice(provider), [(30, 30)])       # local, on the failed tree
    assert doc.verification == verify.FAILED
    doc.paint_zone_cells(0, _free_cells(doc))
    assert doc.verification == verify.FAILED and len(checks.calls) == calls
    with pytest.raises(SaveRefused):
        doc.save(backup=False)
    assert installs == []


# --- undo and redo across deferred pairs -------------------------------------------

@needs_rt5
def test_undo_and_redo_bring_back_each_pairs_own_state(object_map, checks, installs):
    doc, raw = object_map
    doc.delete_objects([11])
    deleted = doc.verification_check
    oid, = doc.duplicate_objects(TemplateProvider(doc, NAMES), [12])
    duplicated = doc.verification_check
    assert duplicated.subsumed == (deleted,) and duplicated.debt.planned_on is deleted.debt
    assert doc.verify_now() == verify.VERIFIED
    assert deleted.pending and deleted.tree is not None          # its own check, kept for undo
    assert doc.undo() and doc.verification_check is deleted and doc.verification == verify.PENDING
    assert kernel.parse_readonly(doc.preview_bytes) is deleted.tree
    checks.fail(deleted.data)
    with pytest.raises(SaveRefused):
        doc.save(backup=False)
    assert installs == [] and deleted.state == verify.FAILED
    assert doc.undo() and doc.verification == verify.VERIFIED and not doc.dirty       # the opened map
    assert doc.redo() and doc.verification == verify.FAILED
    assert doc.redo() and doc.verification_check is duplicated and doc.verification == verify.VERIFIED
    doc.save(backup=False)
    assert installs == [duplicated.data] and doc.object(oid).has_team_entry


@needs_rt5
def test_an_edit_after_undo_plans_on_the_restored_pairs_tree(object_map, checks):
    doc, _raw = object_map
    doc.delete_objects([11])
    deleted = doc.verification_check
    doc.move_object(12, 50, 50)
    assert doc.undo() and doc.verification_check is deleted
    provider = fake_provider(doc)
    doc.place_objects(provider, _index_choice(provider), [(30, 30)])
    placed = doc.verification_check
    assert placed.subsumed == (deleted,) and placed.debt.planned_on is deleted.debt
    assert doc.verify_now() == verify.VERIFIED
    assert [after for after, _ in checks.calls] == [placed.data]


# --- one staging call, several placement runs ------------------------------------

@needs_rt5
def test_placement_runs_in_one_staging_chain_their_debts(object_map, checks):
    doc, _raw = object_map
    provider = fake_provider(doc)
    index, template = provider.resolve(_index_choice(provider))
    operations = [kernel.ObjectOperation("place", oid, (30. + 10 * i, 30., 0., 0., 0., 0.), index, template,
                                         batch=i) for i, oid in enumerate(_next_ids(doc, 3))]
    source = doc.preview_bytes
    with kernel.deferred_staging() as debts:
        staged = kernel.stage_object_operations(source, operations)
    assert len(debts) == 3 and debts[-1].data is staged
    assert debts[0].planned_on is None
    assert debts[1].planned_on is debts[0] and debts[2].planned_on is debts[1]
    check = verify.PreviewCheck.after_edit(None, staged, debts, lambda: staged)
    assert check.debt is debts[-1] and check.inherited == ()
    assert check.ensure() == verify.VERIFIED and [after for after, _ in checks.calls] == [staged]


# --- feature detection and refusals -------------------------------------------------

def test_a_synthesize_without_verify_gets_the_plain_call(object_map, monkeypatch):
    """An older kernel's synthesize (no ``verify``): placement takes the
    full path, verified at staging, with no keyword it does not take."""
    populate = kernel.import_kernel_module("ted_populate")
    real, calls = populate.synthesize, []

    def synthesize(map_bytes, resolved, index, *, evidence=None, kind_assert=None, dry_run=False, tree=None):
        calls.append(tree)
        return real(map_bytes, resolved, index, evidence=evidence, kind_assert=kind_assert,
                    dry_run=dry_run, tree=tree)
    monkeypatch.setattr(populate, "synthesize", synthesize)
    doc, _raw = object_map
    oid, = doc.duplicate_objects(TemplateProvider(doc, NAMES), [12])
    assert len(calls) == 1 and doc.verification_check is None and doc.verification == verify.VERIFIED
    assert doc.object(oid).has_team_entry


def test_placement_asks_for_the_local_path_only_inside_deferred_staging(object_map, monkeypatch):
    populate = kernel.import_kernel_module("ted_populate")
    real, modes = populate.synthesize, []

    def synthesize(*args, **kwargs):
        modes.append(kwargs.get("verify", "full"))
        return real(*args, **kwargs)
    synthesize.__signature__ = inspect.signature(real)       # feature detection reads it
    monkeypatch.setattr(populate, "synthesize", synthesize)
    doc, _raw = object_map
    provider = fake_provider(doc)
    index, template = provider.resolve(_index_choice(provider))
    op = kernel.ObjectOperation("place", _next_ids(doc, 1)[0], (30., 30., 0., 0., 0., 0.), index, template,
                                batch=1)
    kernel.stage_object_operations(doc.preview_bytes, [op])
    with kernel.deferred_staging():
        with kernel.full_verification():
            kernel.stage_object_operations(doc.preview_bytes, [op])
        kernel.stage_object_operations(doc.preview_bytes, [op])
    assert modes == ["full", "full", "local" if RT5 else "full"]


def test_a_deferred_placement_nobody_collects_is_refused(object_map, monkeypatch):
    """A deferred staged tree outside deferred_staging has no owner for its
    check: refused, never published."""
    from types import SimpleNamespace
    populate = kernel.import_kernel_module("ted_populate")
    real = populate.synthesize

    def synthesize(*args, **kwargs):
        staged = real(*args, **kwargs)
        return SimpleNamespace(placed=staged.placed, staged_bytes=bytes(bytearray(staged.staged_bytes)),
                               staged_tree=SimpleNamespace(deferred_verification=True))
    monkeypatch.setattr(populate, "synthesize", synthesize)
    doc, _raw = object_map
    provider = fake_provider(doc)
    index, template = provider.resolve(_index_choice(provider))
    op = kernel.ObjectOperation("place", _next_ids(doc, 1)[0], (30., 30., 0., 0., 0., 0.), index, template,
                                batch=1)
    with pytest.raises(kernel.WriteRefusal) as refusal:
        kernel.stage_object_operations(doc.preview_bytes, [op])
    assert refusal.value.error_class == "unverified-edit"
