"""Real-time editing RT9: the save path on a long session.

A save no longer makes the lighting copy of the replay base (the bake's
light retained in the opened bytes): the replay after a save starts from
the saved bytes, which carry the bake, and replays only the edits made
since. A replay of a state before a save (undo past it) starts from an
earlier save or the opened bytes; the lighting copies it needs are made
then, from the same inputs and in the same order a save made them before.
A replay whose bytes equal the preview reads the preview's planes instead
of opening the bytes again.

Each save here is compared with what the save wrote before RT9: every
pending operation replayed from the opened bytes, carrying each baking
save's light (``MasterReplay``), then the same plane and bake staging."""
import numpy as np
import pytest

from tededit import document, kernel
from tededit.document import SaveRefused
from test_realtime_length_changes import _free_cells, zone_map  # noqa: F401  (fixture)
from test_sealed_trees import _brush, lit_object_map
from test_settings import settings_map  # noqa: F401  (fixture)

# The lighting copy itself, for the reference (the tests count the document's calls).
REAL_RETAIN = kernel.retain_baked_lighting


class MasterReplay:
    """The bytes a save wrote before RT9, for the document's current state."""

    def __init__(self, doc):
        self.doc = doc
        self.base = doc.original_bytes

    def expected(self, recompute_lighting=False):
        doc = self.doc
        current, opened, _ = document._replay(self.base, doc.pending_operations, doc.path, doc.light,
                                              doc.preview_bytes)
        baseline = {"heights": opened.heights, "layers": opened.model.layers,
                    "passability": opened.model.passability}
        planes = {name: getattr(doc, name) for name, values in baseline.items()
                  if values is not None and not np.array_equal(getattr(doc, name), values)}
        return kernel.stage_document(current, planes, recompute_lighting=recompute_lighting)

    def saved(self, written, recompute_lighting=False):
        """Track the replay base as a save did: a baking save copied its light in."""
        if recompute_lighting:
            self.base = REAL_RETAIN(self.base, written)

    def save(self, recompute_lighting=False):
        expected = self.expected(recompute_lighting)
        assert self.doc.save(backup=False, recompute_lighting=recompute_lighting).written
        written = self.doc.path.read_bytes()
        assert written == expected
        self.saved(written, recompute_lighting)
        return written


@pytest.fixture
def retains(monkeypatch):
    """The document's calls of kernel.retain_baked_lighting (the lighting copy)."""
    calls = []

    def spy(checkpoint, baked):
        calls.append((checkpoint, baked))
        return REAL_RETAIN(checkpoint, baked)
    monkeypatch.setattr(kernel, "retain_baked_lighting", spy)
    return calls


@pytest.fixture
def replayed(monkeypatch):
    """The operation counts kernel.stage_operations was asked to replay."""
    calls = []
    real = kernel.stage_operations

    def spy(before, operations, **kwargs):
        calls.append(len(operations))
        return real(before, operations, **kwargs)
    monkeypatch.setattr(kernel, "stage_operations", spy)
    return calls


@pytest.fixture
def opens(monkeypatch):
    """The bytes kernel.open_document opened."""
    calls = []
    real = kernel.open_document

    def spy(path, data=None):
        calls.append(data)
        return real(path, data)
    monkeypatch.setattr(kernel, "open_document", spy)
    return calls


def _nudge(doc, i):
    doc.move_object(11 + i % 3, 70 + 5 * i, 60 + 3 * i)


def _window(doc, delta=40):
    values = (doc.heights[0:2, 0:2].astype(np.int32) + delta).astype(np.int16)
    doc._apply_plane("heights", slice(0, 2), slice(0, 2), values, label="brush")


# --- #1: no lighting copy in a save ------------------------------------------

def test_a_baking_save_makes_no_lighting_copy(tmp_path, retains):
    doc = lit_object_map(tmp_path)
    master = MasterReplay(doc)
    _brush(doc, 0)
    _nudge(doc, 0)
    master.save(recompute_lighting=True)
    assert retains == []
    # The next edits replay from the saved bytes, which carry the bake: the
    # same bytes as from the opened bytes with the bake copied in.
    _brush(doc, 1)
    _nudge(doc, 1)
    master.save()
    _brush(doc, 2)
    master.save(recompute_lighting=True)
    assert retains == []


@pytest.mark.parametrize("bake_second", [False, True])
def test_a_settings_edit_after_a_baking_save_replays_as_from_the_retained_base(tmp_path, retains, replayed,
                                                                               bake_second):
    """A settings field keeps the ordered replay: after a baking save it
    replays from the saved bytes, the edits since that save only."""
    doc = lit_object_map(tmp_path)
    master = MasterReplay(doc)
    _brush(doc, 0)
    _nudge(doc, 0)
    master.save(recompute_lighting=True)
    doc.set_field("env.sun_z", {"env": 0}, 20.)
    _brush(doc, 1)
    expected = master.expected(bake_second)
    replayed.clear()
    assert doc.save(backup=False, recompute_lighting=bake_second).written
    assert doc.path.read_bytes() == expected
    assert retains == [] and replayed == [2]           # the field and the brush window


def test_a_refused_replay_after_a_baking_save_refuses_as_from_the_retained_base(tmp_path, monkeypatch):
    doc = lit_object_map(tmp_path)
    master = MasterReplay(doc)
    _brush(doc, 0)
    master.save(recompute_lighting=True)
    doc.set_field("env.sun_z", {"env": 0}, 20.)
    edit = kernel.import_kernel_module("ted_edit")

    def refused(*args, **kwargs):
        raise kernel.WriteRefusal("injected-refusal", "the replayed field is refused")
    monkeypatch.setattr(edit, "apply_edits", refused)
    with pytest.raises(kernel.WriteRefusal) as reference:
        master.expected()
    on_disk = doc.path.read_bytes()
    with pytest.raises(SaveRefused) as refusal:
        doc.save(backup=False)
    assert refusal.value.error_class == reference.value.error_class == "injected-refusal"
    assert str(reference.value) in str(refusal.value)
    assert doc.path.read_bytes() == on_disk and doc.dirty


def test_a_refusing_lighting_copy_refuses_only_the_replay_that_needs_it(tmp_path, monkeypatch):
    """The baking save's bytes passed their own checks and are written; the
    lighting copy is made (and refuses) only for a replay of a state before
    that save."""
    doc = lit_object_map(tmp_path)
    master = MasterReplay(doc)
    _nudge(doc, 0)
    _brush(doc, 0)

    def refused(checkpoint, baked):
        raise kernel.WriteRefusal("injected-copy", "the lighting copy is refused")
    monkeypatch.setattr(kernel, "retain_baked_lighting", refused)
    master.save(recompute_lighting=True)
    # Forward edits replay from the saved bytes: no copy is needed.
    doc.set_field("env.sun_z", {"env": 0}, 20.)
    master.save()
    # Undo past the baking save: that replay needs the copy, and refuses.
    while doc.can_undo:
        doc.undo()
    on_disk = doc.path.read_bytes()
    with pytest.raises(SaveRefused) as refusal:
        doc.save(backup=False)
    assert refusal.value.error_class == "injected-copy" and doc.path.read_bytes() == on_disk
    assert doc.dirty


def test_undo_past_baking_saves_replays_from_the_retained_base(tmp_path, retains):
    doc = lit_object_map(tmp_path)
    master, opened = MasterReplay(doc), doc.original_bytes
    _brush(doc, 0)
    _nudge(doc, 0)
    s1 = master.save(recompute_lighting=True)            # S1, baked
    _brush(doc, 1)
    _nudge(doc, 1)
    master.save()                                         # S2
    _brush(doc, 2)
    s3 = master.save(recompute_lighting=True)            # S3, baked
    _nudge(doc, 2)
    master.save()                                         # S4
    assert retains == []
    entries = len(doc.history._undo)
    # Back across S4 and S3 (a baking save): the two copies are made now,
    # in the order the saves made them, from the opened bytes.
    doc.undo()
    doc.undo()
    master.save()
    assert [baked for _, baked in retains] == [s1, s3] and retains[0][0] == opened
    # Further back, across S2 and S1, then forward to the end again: the
    # copied base is kept, and the states from S3 on replay from S3 or later.
    for _ in range(entries - 2):
        doc.undo()
    master.save()
    while doc.can_redo:
        doc.redo()
        if doc.dirty:
            master.save()
    assert len(retains) == 2


# --- #3: the replay after a save starts from the saved bytes ------------------

def _zone_session(doc):
    """Zone, track and decal edits, each saved."""
    yield lambda: doc.paint_zone_cells(0, _free_cells(doc))
    yield lambda: doc.move_control_point(0, 0, 2, 3)
    yield lambda: doc.move_decal(0, 3, 1)
    yield lambda: doc.erase_zone_cells(0, [tuple(doc.zones[0].cells[0][:2])])


def test_saved_zone_track_and_decal_edits_replay_only_what_follows_the_save(zone_map, replayed):  # noqa: F811
    doc, _raw = zone_map
    master = MasterReplay(doc)
    for step in _zone_session(doc):
        assert step() is not False
        expected = master.expected()
        replayed.clear()
        assert doc.save(backup=False).written
        assert doc.path.read_bytes() == expected
        assert replayed == [1], replayed            # the one edit since the last save
        master.saved(expected)


def test_a_zone_edit_after_saves_on_the_preview_path_replays_only_itself(zone_map, replayed):  # noqa: F811
    """Saves on the preview path (brush windows) used to leave the replay
    resume point at the opened bytes: the first zone save then replayed every
    edit since the map was opened."""
    doc, _raw = zone_map
    master = MasterReplay(doc)
    for i in range(3):
        _window(doc, 40 if i % 2 == 0 else -40)
        master.save()
    assert doc.paint_zone_cells(0, _free_cells(doc)) is not False
    expected = master.expected()
    replayed.clear()
    assert doc.save(backup=False).written
    assert doc.path.read_bytes() == expected and replayed == [1]


def test_undo_and_redo_across_several_saves_write_the_replayed_bytes(zone_map):  # noqa: F811
    doc, _raw = zone_map
    master = MasterReplay(doc)
    for step in _zone_session(doc):
        assert step() is not False
        master.save()
    doc.undo()                                       # past one save
    master.save()
    doc.undo()
    doc.undo()                                       # past two more
    master.save()
    doc.redo()
    master.save()
    assert doc.paint_zone_cells(1, _free_cells(doc, 1)) is not False   # a new branch
    master.save()
    while doc.can_undo:
        doc.undo()
    master.save()                                    # the opened state again


def test_a_brush_window_and_a_track_edit_after_a_save(zone_map):  # noqa: F811
    doc, _raw = zone_map
    master = MasterReplay(doc)
    assert doc.paint_zone_cells(0, _free_cells(doc))
    master.save()
    _window(doc)
    assert doc.move_control_point(0, 0, 2, 3) is not False
    master.save()
    doc.undo()
    master.save()
    doc.undo()
    master.save()
    doc.redo()
    doc.redo()
    master.save()


def test_a_brush_after_a_saved_zone_edit_takes_the_preview_path(zone_map, replayed):  # noqa: F811
    """The zone edit is in the saved bytes; what follows is a brush window,
    which commutes with the preview: no replay at all."""
    doc, _raw = zone_map
    master = MasterReplay(doc)
    assert doc.paint_zone_cells(0, _free_cells(doc))
    master.save()
    _window(doc)
    expected = master.expected()
    replayed.clear()
    assert doc.save(backup=False).written
    assert doc.path.read_bytes() == expected and replayed == []


def test_the_verification_replay_after_a_save_starts_from_the_saved_bytes(tmp_path):
    """The replay that verifies a pair of unknown state (verify.PreviewCheck)
    rebuilds the preview: after a save with brush windows, from the saved
    bytes, which hold those windows."""
    doc = lit_object_map(tmp_path)
    _brush(doc, 0)
    assert doc.save(backup=False).written
    _nudge(doc, 0)
    assert doc._replay_route(doc.pending_operations)() == doc.preview_bytes


def test_autosave_after_a_save_stages_the_replayed_bytes(zone_map, replayed):  # noqa: F811
    doc, _raw = zone_map
    master = MasterReplay(doc)
    assert doc.paint_zone_cells(0, _free_cells(doc))
    master.save()
    assert doc.move_control_point(0, 0, 2, 3) is not False
    replayed.clear()
    staged = doc.autosave_job()()
    assert replayed == [1]
    assert staged == master.expected()


def test_save_points_are_bounded(zone_map):  # noqa: F811
    doc, _raw = zone_map
    master = MasterReplay(doc)
    for i in range(7):
        assert doc.move_decal(0, 1 + i % 3, 1 + i % 2) is not False
        master.save()
    assert len(doc._save_points) <= document.SAVE_POINTS
    while doc.can_undo:
        doc.undo()
        if doc.dirty:
            master.save()


# --- #2: a replay equal to the preview is not opened again ---------------------

def test_a_replay_equal_to_the_preview_reads_its_planes(zone_map, opens):  # noqa: F811
    doc, _raw = zone_map
    master = MasterReplay(doc)
    assert doc.paint_zone_cells(0, _free_cells(doc))
    expected = master.expected()
    opens.clear()
    assert doc.save(backup=False).written
    assert doc.path.read_bytes() == expected and opens == []


def test_a_replay_that_differs_from_the_preview_is_opened(zone_map, opens):  # noqa: F811
    """A brush window before a zone edit stages at save, not into the
    preview: the replay holds it, so it is opened as before."""
    doc, _raw = zone_map
    master = MasterReplay(doc)
    _window(doc)
    assert doc.paint_zone_cells(0, _free_cells(doc))
    expected = master.expected()
    opens.clear()
    assert doc.save(backup=False).written
    assert doc.path.read_bytes() == expected and len(opens) >= 1


def test_a_replay_equal_to_the_preview_with_another_light_is_opened(tmp_path, opens):
    """An in-session bake (Compute Shadows) changes the document's light,
    not the preview: that replay is opened and its light reconciled as before."""
    doc = lit_object_map(tmp_path)
    master = MasterReplay(doc)
    doc.set_field("env.sun_z", {"env": 0}, 20.)
    assert doc.compute_shadows()
    expected = master.expected()
    opens.clear()
    assert doc.save(backup=False).written
    assert doc.path.read_bytes() == expected and len(opens) >= 1


# --- the replay base stays bounded over repeated baking saves -----------------

def _lit(tmp_path, max_entries):
    return document.MapDocument.open(lit_object_map(tmp_path).path, max_entries=max_entries)


def test_repeated_baking_saves_without_undo_release_the_opened_bytes(tmp_path, retains):
    """No undo: nothing can replay from the opened bytes, so each baking
    save's owed copy is released with them, never made."""
    doc = _lit(tmp_path, 0)
    master = MasterReplay(doc)
    for i in range(20):
        _brush(doc, i % 3)
        _nudge(doc, i)
        master.save(recompute_lighting=True)
        assert doc._root_copies == () and doc._root_base is doc._save_points[0][1]
    assert retains == [] and doc.history.labels == ()


def test_repeated_baking_saves_with_dropped_history_keep_the_owed_copies_bounded(tmp_path, retains):
    """Undo reaches states before the last baking save: the copies they need
    are owed, and the idle settle makes the oldest ones past the bound, in
    the order the saves made them; the replays still match."""
    doc = _lit(tmp_path, 2)
    master = MasterReplay(doc)
    for i in range(20):
        _brush(doc, i % 3)
        doc.set_field("env.sun_z", {"env": 0}, 20. + i)   # keeps the ordered replay
        master.save(recompute_lighting=True)
        doc.history.release_dropped()
        doc.settle_replay_base()                   # the window's idle settle
        assert len(doc._root_copies) <= document.ROOT_COPIES_HELD
    assert len(retains) == 20 - document.ROOT_COPIES_HELD
    doc.undo()
    doc.undo()                                     # past the last baking save
    master.save()                                  # replayed from the opened bytes, every copy made
    assert doc._root_copies == () and len(retains) == 20


def test_a_baking_save_after_the_base_moved_to_a_save(tmp_path):
    """The base moves to the oldest save once every reachable state extends
    it; a later baking save's light is copied into that save's bytes, and an
    undo past the baking save replays the bytes the opened base gives."""
    doc = _lit(tmp_path, 1)
    master = MasterReplay(doc)
    _brush(doc, 0)
    master.save(recompute_lighting=True)           # B1
    _nudge(doc, 0)
    master.save()                                   # every reachable state extends B1
    assert doc._root_prefix and doc._root_base is doc._save_points[0][1]
    _brush(doc, 1)
    master.save(recompute_lighting=True)           # B2: the moved base owes its light
    assert len(doc._root_copies) == 1
    doc.undo()
    master.save()


def test_a_refused_copy_at_idle_refuses_the_replay_that_needs_it(tmp_path, monkeypatch):
    doc = _lit(tmp_path, 2)
    master = MasterReplay(doc)

    def refused(checkpoint, baked):
        raise kernel.WriteRefusal("injected-copy", "the lighting copy is refused")
    monkeypatch.setattr(kernel, "retain_baked_lighting", refused)
    for i in range(document.ROOT_COPIES_HELD + 2):
        _brush(doc, i % 3)
        doc.set_field("env.sun_z", {"env": 0}, 20. + i)   # keeps the ordered replay
        master.save(recompute_lighting=True)
        assert doc.settle_replay_base() is False   # the refusal is kept, not raised
    assert doc._root_copies == () and doc._root_refusal is not None
    doc.undo()
    doc.undo()
    on_disk = doc.path.read_bytes()
    with pytest.raises(SaveRefused) as refusal:
        doc.save(backup=False)
    assert refusal.value.error_class == "injected-copy" and doc.path.read_bytes() == on_disk


def test_group_boundaries_match_the_kernel_s():
    import random
    rng = random.Random(9)
    kinds = ["move", "rotate", "place", "duplicate", "delete", "marker_hint", None]
    for _ in range(200):
        operations = []
        for _ in range(rng.randrange(1, 12)):
            kind = rng.choice(kinds)
            if kind is None:
                operations.append(kernel.PlaneOperation("heights", (0, 1), (0, 1), b"\0\0"))
            else:
                operations.append(kernel.ObjectOperation(kind, 11, batch=rng.choice([None, 1, 2])))
        for index in range(len(operations) + 1):
            assert document._group_boundary(operations, index) == kernel._group_boundary(operations, index)


# --- undo restores the preview's origin --------------------------------------

def test_undo_across_saves_restores_each_preview_s_origin(tmp_path):
    """An edit of unknown state after undo across saves is checked by a
    replay from the origin of the preview undo restored (a save with a brush
    window that the opened bytes lack): the replay rebuilds the preview."""
    doc = lit_object_map(tmp_path)
    _brush(doc, 0)
    assert doc.save(backup=False).written           # S1 holds the brush window
    _nudge(doc, 0)
    assert doc.save(backup=False).written           # S2
    _nudge(doc, 1)
    doc.undo()
    doc.undo()                                      # the state S1 wrote, staged from S1
    _nudge(doc, 2)                                  # an edit after the undo
    replay = doc._replay_route(doc.pending_operations)
    assert replay() == doc.preview_bytes
    check = document.verify.PreviewCheck.after_edit(None, doc.preview_bytes, None, replay)
    assert check.ensure() == document.verify.VERIFIED


# --- the base moves only past operations the lighting copy commutes with -------

def _empty_slot_tem(raw, slot):
    from test_materialsets import MATERIALS
    fmt = kernel.import_kernel_module("ted_format")
    tree = fmt.parse(raw)
    for mini in tree.find_all(MATERIALS)[0].body.children[slot].body.minis:
        if mini.mini_id == 12:
            mini.payload = b"\0"
    return kernel.import_kernel_module("ted_materialsets").export_tem(tree.to_bytes(use_cache=False))


def _paint_cell(doc, slot):
    doc._apply_plane("layers", slice(5, 6), slice(5, 6), np.array([[slot]], dtype=np.uint8), label="paint")


def test_a_material_set_load_holds_the_base_for_the_save_after_undo(tmp_path):
    """The review's sequence: with the base moved past a material set that
    empties a painted slot, the lighting copy resolved the cell's index
    against that table and refused a save (and autosave) the opened base
    stages."""
    doc = _lit(tmp_path, 1)
    master = MasterReplay(doc)
    _paint_cell(doc, 1)
    master.save()
    doc.load_material_set(_empty_slot_tem(doc.preview_bytes, 1))
    assert doc.layer_names[1] == ""
    master.save(recompute_lighting=True)
    _brush(doc, 0)
    master.save()
    assert doc._root_prefix == ()                   # a material set load holds the base
    _paint_cell(doc, 0)
    master.save(recompute_lighting=True)
    doc.undo()
    expected = master.expected()
    assert doc.autosave_job()() == expected
    assert doc.save(backup=False).written and doc.path.read_bytes() == expected


@pytest.mark.parametrize("excluded", ["field", "layers", "material"])
def test_an_operation_the_copy_does_not_commute_with_holds_the_base(tmp_path, excluded):
    doc = _lit(tmp_path, 0)
    master = MasterReplay(doc)
    if excluded == "field":
        doc.set_field("env.sun_z", {"env": 0}, 20.)
    elif excluded == "layers":
        _paint_cell(doc, 1)
    else:
        doc.load_material_set(_empty_slot_tem(doc.preview_bytes, 3))
    master.save(recompute_lighting=True)
    _nudge(doc, 0)
    _brush(doc, 1)
    master.save(recompute_lighting=True)
    assert doc._root_prefix == () and len(doc._root_copies) == 2


def test_allowed_operations_move_the_base(tmp_path):
    doc = _lit(tmp_path, 0)
    master = MasterReplay(doc)
    _brush(doc, 0)
    _nudge(doc, 0)
    master.save(recompute_lighting=True)
    assert doc._root_prefix == tuple(doc.pending_operations) and doc._root_copies == ()


def test_one_idle_turn_makes_one_copy(tmp_path, retains):
    """Many baking saves with no idle turn between them: each turn makes the
    oldest owed copy only, and the replays still match."""
    doc = _lit(tmp_path, 200)
    master = MasterReplay(doc)
    saves = document.ROOT_COPIES_HELD + 4
    baked = []
    for i in range(saves):
        _brush(doc, i % 3)
        doc.set_field("env.sun_z", {"env": 0}, 20. + i)
        baked.append(master.save(recompute_lighting=True))
    assert len(doc._root_copies) == saves and retains == []
    assert doc.settle_replay_base() is True
    assert [b for _, b in retains] == baked[:1] and len(doc._root_copies) == saves - 1
    turns = 1
    while doc.settle_replay_base():
        turns += 1
    turns += 1                                      # the turn that left the bound
    assert [b for _, b in retains] == baked[:saves - document.ROOT_COPIES_HELD]
    assert turns == len(retains) and len(doc._root_copies) == document.ROOT_COPIES_HELD
    for _ in range(6):
        doc.undo()                                  # back past three baking saves
    master.save()                                   # that replay makes the copies still owed, in order
    assert [b for _, b in retains] == baked


def test_every_feature_command_is_reviewed_for_the_lighting_copy():
    # A new feature family or command must be reviewed for commutativity with
    # the lighting copy and listed (or deliberately left out) in document.py.
    from tededit import features
    reviewed = document._LIGHT_COPY_INDEPENDENT_FEATURES
    assert set(reviewed) == set(features.FAMILIES)
    for family, commands in features.GATES.items():
        assert set(commands) <= reviewed[family], family


def test_an_unreviewed_feature_command_blocks_the_base_move():
    from tededit.features import FeatureOperation
    known = FeatureOperation.__new__(FeatureOperation)
    unknown = FeatureOperation.__new__(FeatureOperation)
    other = FeatureOperation.__new__(FeatureOperation)
    for op, family, command in ((known, "zones", "paint_cells"), (unknown, "zones", "future_command"),
                                (other, "future_family", "add")):
        object.__setattr__(op, "family", family)
        object.__setattr__(op, "command", command)
    assert document._independent_of_light_copy(known)
    assert not document._independent_of_light_copy(unknown)
    assert not document._independent_of_light_copy(other)
