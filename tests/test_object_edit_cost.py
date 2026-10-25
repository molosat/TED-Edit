"""Incremental reads/markers and byte-identical saves through the real kernel."""
import numpy as np
import pytest

from editing_helpers import app, fake_3d, make_window, object_map, fake_provider, fx
from test_objects import object_map as team_map, NAMES
from test_document_save import make_map
from test_map_transform import canvas_map
from tededit import brushes, kernel, templates
from tededit.brushes import Brush
from tededit.document import MapDocument


def test_incremental_roster_matches_full_roster(tmp_path, monkeypatch):
    doc = object_map()
    doc.path = tmp_path / "objects.ted"
    provider = fake_provider(doc)
    monkeypatch.setattr(templates, "IN_MAP_DUPLICATE_VERIFIED", True)

    def check(action, touched):
        before = {o.objectid: o for o in doc.objects}
        action()
        assert doc.objects == kernel.object_roster(doc.preview_bytes)
        for obj in doc.objects:
            if obj.objectid in before and obj.objectid not in touched:
                assert obj is before[obj.objectid]

    check(lambda: doc.move_objects({11: (80, 80), 12: (100, 100)}), {11, 12})
    check(lambda: doc.rotate_object(13, 90), {13})
    for key, value in (("health", 45), ("owner", 3), ("angle_x", 40),
                       ("reflection", True), ("refraction", True)):
        check(lambda: doc.set_object_fields([11, 12], key, value), {11, 12})
    check(lambda: doc.place_object(provider, provider.choices()[0], 160, 160), set())
    placed = doc.objects[-1].objectid
    check(lambda: doc.duplicate_objects(provider, [11]), set())
    check(lambda: doc.delete_objects([12, placed]), {12, placed})
    steps = len(doc.history.labels)
    for _ in range(steps):
        assert doc.undo()
        assert doc.objects == kernel.object_roster(doc.preview_bytes)
    for _ in range(steps):
        assert doc.redo()
        assert doc.objects == kernel.object_roster(doc.preview_bytes)


def test_incremental_team_roster_matches_full(team_map):
    doc, _ = team_map
    for action in (lambda: doc.move_object(12, 60, 60),
                   lambda: doc.rotate_object(12, 65),
                   lambda: doc.delete_object(12), doc.undo, doc.redo):
        action()
        assert doc.objects == kernel.object_roster(doc.preview_bytes)


def test_incremental_roster_tracks_regenerated_team_membership(team_map, monkeypatch):
    doc, raw = team_map
    fmt = kernel.import_kernel_module("ted_format")
    tree = fmt.parse(raw)
    tree.roots[:] = [root for root in tree.roots if root.type_id != 2]
    doc = MapDocument.from_bytes(tree.to_bytes())
    assert not doc.object(12).has_team_entry
    monkeypatch.setattr(templates, "IN_MAP_DUPLICATE_VERIFIED", True)
    doc.duplicate_objects(templates.TemplateProvider(doc, NAMES), [11])
    assert doc.objects == kernel.object_roster(doc.preview_bytes)
    assert doc.object(12).has_team_entry


@pytest.mark.parametrize("fallback", ["unknown", "kind", "non-object-field", "unknown-field",
                                      "count", "order", "ambiguous"])
def test_incremental_roster_falls_back(monkeypatch, fallback):
    doc = object_map()
    previous = doc.objects
    operations = [kernel.ObjectOperation("move", 11, (80, 80, 0))]
    if fallback == "unknown":
        operations = [object()]
    elif fallback == "kind":
        operations = [kernel.ObjectOperation("unknown", 11)]
    elif fallback == "non-object-field":
        operations = [kernel.ObjectOperation("field", 11, ("camera.pitch", 10))]
    elif fallback == "unknown-field":
        operations = [kernel.ObjectOperation("field", 11, ("object.unknown", 10))]
    elif fallback == "count":
        previous = previous[:-1]
    elif fallback == "order":
        previous = tuple(reversed(previous))
    else:
        previous = (*previous, previous[0])
    calls = []
    full = kernel.object_roster

    def read(raw):
        calls.append(raw)
        return full(raw)

    monkeypatch.setattr(kernel, "object_roster", read)
    assert kernel.incremental_object_roster(doc.preview_bytes, previous, operations) == doc.objects
    assert calls == [doc.preview_bytes]


def test_incremental_roster_decodes_only_touched_records(monkeypatch):
    doc = object_map(count=1000)
    counts = []
    original = kernel._decoded_object_fields

    def decoded(objects, tree, *, records=None):
        assert records is not None
        counts.append(len(records))
        return original(objects, tree, records=records)

    monkeypatch.setattr(kernel, "_decoded_object_fields", decoded)
    doc.move_object(11, 80, 80)
    doc.set_object_fields(range(11, 61), "health", 30)
    assert counts == [1, 50]


def test_object_edit_updates_only_changed_markers(make_window, app, monkeypatch):
    doc = object_map()
    window = make_window()
    window.show_document(doc)
    view, hub = window.view, window.controllers
    window.set_type_names({doc.object(11).type_crc: "PROP_A"})
    hub.objects.select((11,))
    hub.view.set("faction_filter", frozenset({0}))
    before = {marker.data(1).objectid: marker for marker in view.markers}
    raster = view._raster.pixmap().cacheKey()

    def forbidden(*args, **kwargs):
        pytest.fail("Object edits must not rebuild terrain rasters or height controls")

    monkeypatch.setattr(window, "_render_rasters", forbidden)
    monkeypatch.setattr(window, "_refresh_height_map", forbidden)
    assert doc.move_object(11, 100, 100)
    after = {marker.data(1).objectid: marker for marker in view.markers}
    assert all(after[oid] is marker for oid, marker in before.items() if oid != 11)
    assert after[11].data(1) == doc.object(11)
    assert after[11].pos().x() == 5 and after[11].pos().y() == -5
    assert after[11].isSelected() and view.selected_ids() == {11}
    assert "PROP_A" in after[11].toolTip()
    assert not after[12].isVisible()
    assert view._raster.pixmap().cacheKey() == raster
    assert doc.undo() and doc.redo()
    assert all(view.markers[i] is before[obj.objectid]
               for i, obj in enumerate(doc.objects) if obj.objectid != 11)


def test_incremental_markers_place_delete_and_visibility(make_window, app):
    doc = object_map()
    window = make_window()
    window.show_document(doc)
    view, hub = window.view, window.controllers
    provider = fake_provider(doc)
    original = {m.data(1).objectid: m for m in view.markers}
    hub.objects.select((13,))
    doc.delete_object(11)
    assert all(m is original[m.data(1).objectid] for m in view.markers)
    assert all(m.data(0) == i for i, m in enumerate(view.markers))
    assert view.selected_ids() == {13}
    hub.view.set("faction_filter", frozenset({1}))
    new_id = doc.place_object(provider, provider.choices()[0], 120, 120)
    new = next(m for m in view.markers if m.data(1).objectid == new_id)
    assert new.isVisible() == (new_id not in hub.objects.hidden_ids())
    view.set_objects_visible(False, .4)
    doc.move_object(12, 90, 90)
    assert not any(m.isVisible() for m in view.markers)
    assert all(m.opacity() == .4 for m in view.markers)
    view.set_objects_visible(True, 1)
    assert all(m.isVisible() == (m.data(1).objectid not in hub.objects.hidden_ids()) for m in view.markers)


def replay_save_bytes(doc, *, recompute_lighting=False):
    raw, base = doc._replay_operations()
    baseline = {"heights": base.heights, "layers": base.model.layers,
                "passability": base.model.passability}
    planes = {name: getattr(doc, name) for name, values in baseline.items()
              if values is not None and not np.array_equal(getattr(doc, name), values)}
    return kernel.stage_document(raw, planes, recompute_lighting=recompute_lighting)


@pytest.mark.parametrize("sequence", ["objects", "mixed", "undo", "cancel", "settings"])
def test_save_matches_replay(tmp_path, monkeypatch, sequence):
    doc = object_map()
    if sequence == "settings":
        fmt = kernel.import_kernel_module("ted_format")
        tree = fmt.parse(doc.preview_bytes)
        slot = tree.find_all((("c", 1), ("c", 0x101), ("c", 2), ("c", 3)))[63]
        slot.body = fmt.parse(fx.chunk(3, fx.mini(12, b"\0") + fx.mini(19, b"\0"))).roots[0].body
        doc = MapDocument.from_bytes(tree.to_bytes())
    doc.path = tmp_path / "saved.ted"
    provider = fake_provider(doc)
    b = Brush(radius=25, strength=10, falloff="constant")
    doc.move_object(11, 80, 80)
    if sequence != "objects":
        brushes.raise_height(doc, b, (80, 80))
        brushes.paint_texture_slot(doc, b, (60, 60), 3)
        doc.set_object_fields([11, 12], "health", 45)
        brushes.paint_passability(doc, b, (100, 100), 256)
        if sequence == "settings":
            doc.set_field("terrain.layer_color", {"slot": 63}, "NEW_TEXTURE")
            brushes.paint_texture_slot(doc, b, (120, 120), 63)
    placed = doc.place_object(provider, provider.choices()[0], 160, 160)
    doc.delete_object(12)
    doc.rotate_object(placed, 80)
    if sequence == "undo":
        assert doc.undo() and doc.undo()
    if sequence == "cancel":
        doc.begin_stroke("Cancel")
        doc.move_object(11, 90, 90)
        brushes.raise_height(doc, b, (80, 80))
        assert doc.history.cancel_stroke()
    expected = replay_save_bytes(doc)
    labels = doc.history.labels
    if sequence != "settings":
        def forbidden():
            pytest.fail("Safe saves must not replay pending operations")
        monkeypatch.setattr(doc, "_replay_operations", forbidden)
    assert doc.save(backup=False).written
    assert doc.path.read_bytes() == expected
    assert doc.history.labels == labels and not doc.dirty
    assert doc.undo() and doc.dirty
    monkeypatch.undo()
    expected = replay_save_bytes(doc)
    assert doc.save(backup=False).written
    assert doc.path.read_bytes() == expected
    assert doc.redo() and doc.dirty
    assert doc.save(backup=False).written
    assert doc.path.read_bytes() == replay_save_bytes(doc)


def test_save_fast_path_keeps_checkpoint_after_repeated_saves(tmp_path):
    doc = object_map()
    doc.path = tmp_path / "repeat.ted"
    initial = doc.preview_bytes
    for i in range(3):
        doc.move_object(11, 80 + i, 80)
        assert doc.save(backup=False).written
        assert doc.path.read_bytes() == replay_save_bytes(doc)
    for _ in range(3):
        assert doc.undo()
        doc.save(backup=False)
        assert doc.path.read_bytes() == replay_save_bytes(doc)
    assert doc.path.read_bytes() == initial


def test_save_matches_replay_after_lighting_bake_and_undo(make_map, tmp_path):
    base, raw = make_map(5, 5, lighting=True)
    fmt = kernel.import_kernel_module("ted_format")
    tree = fmt.parse(raw)
    listing = tree.find_all(kernel._modules().objects.OBJECT_LIST_PATH)[0]
    listing.body.children.extend(fmt.parse(
        fx.modern_object_record(11, 1234, (20, 20, 0), (0, 0, 0))).roots)
    doc = MapDocument.from_bytes(tree.to_bytes(), tmp_path / "baked-objects.ted")
    brushes.raise_height(doc, Brush(radius=35, strength=25), (40, 40))
    doc.move_object(11, 40, 40)
    expected = replay_save_bytes(doc, recompute_lighting=True)
    assert doc.save(backup=False, recompute_lighting=True).written
    assert doc.path.read_bytes() == expected
    assert doc.undo()
    assert doc.save(backup=False).written
    assert doc.path.read_bytes() == replay_save_bytes(doc)
    assert doc.redo()
    assert doc.save(backup=False).written
    assert doc.path.read_bytes() == replay_save_bytes(doc)


def test_mixed_undo_refreshes_terrain(make_window, app, monkeypatch):
    doc = object_map()
    window = make_window()
    window.show_document(doc)
    calls = []
    original = window._render_rasters

    def render(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(window, "_render_rasters", render)
    doc.begin_stroke("Terrain and objects")
    brushes.raise_height(doc, Brush(radius=25, strength=10), (80, 80))
    doc.move_object(11, 80, 80)
    doc.end_stroke()
    assert len(calls) == 1
    assert doc.undo() and len(calls) == 2
    assert doc.redo() and len(calls) == 3


def test_dimension_change_still_refreshes_height_controls(make_window, app, canvas_map, monkeypatch):
    doc, _ = canvas_map()
    window = make_window()
    window.show_document(doc)
    calls = []
    original = window._refresh_height_map

    def refresh():
        calls.append((doc.width, doc.height))
        original()

    monkeypatch.setattr(window, "_refresh_height_map", refresh)
    assert doc.resize_map(3, 1)
    assert doc.undo() and doc.redo()
    assert calls == [(94, 32), (63, 63), (94, 32)]


def test_selected_ids_follow_the_selection_roster_and_filters(make_window, app):
    """selected_ids is kept between asks; any change it reads gives the
    answer a fresh scan gives."""
    doc = object_map()
    window = make_window()
    window.show_document(doc)
    hub = window.controllers
    objects = hub.objects

    def fresh():
        return tuple(oid for oid in objects.session.selection if objects.visible(oid))
    objects.select((11, 12, 13))
    assert objects.selected_ids() == fresh() == (11, 12, 13)
    assert objects.selected_ids() is objects.selected_ids()          # kept
    hub.view.set("faction_filter", frozenset({0}))                  # owner 1 objects hidden
    assert objects.selected_ids() == fresh() and 12 not in objects.selected_ids()
    hub.view.set("faction_filter", frozenset())
    objects.select((11, 12, 13))
    hub.view.set("faction_filter", frozenset({0}))
    doc.set_object_fields([11], "owner", 1)                         # the roster hides 11 too
    assert objects.selected_ids() == fresh() and 11 not in objects.selected_ids()
    hub.view.set("faction_filter", frozenset())
    hub.view.set("objects_visible", False)
    assert objects.selected_ids() == fresh() == ()
    hub.view.set("objects_visible", True)
    objects.select((13, 14))
    assert objects.selected_ids() == fresh() == (13, 14)
    doc.delete_objects([14])
    assert objects.selected_ids() == fresh() == (13,)


def test_selected_ids_keys_do_not_lean_on_the_selection_reconcile(make_window, app, monkeypatch):
    """The filters and the roster version are keys of their own: with the
    selection frozen (it keeps hidden ids, and its identity does not move),
    a filter change or a roster change still re-answers."""
    doc = object_map()
    window = make_window()
    window.show_document(doc)
    hub = window.controllers
    objects = hub.objects

    def fresh():
        return tuple(oid for oid in objects.session.selection if objects.visible(oid))
    objects.select((11, 12, 13))
    monkeypatch.setattr(objects.session, "set_selection", lambda ids: None)
    selection = objects.session.selection
    assert objects.selected_ids() == (11, 12, 13)
    hub.view.set("faction_filter", frozenset({0}))
    assert objects.session.selection is selection
    assert objects.selected_ids() == fresh() and 12 not in objects.selected_ids()
    hub.view.set("faction_filter", frozenset())
    hub.view.set("objects_visible", False)
    assert objects.session.selection is selection and objects.selected_ids() == fresh() == ()
    hub.view.set("objects_visible", True)
    hub.view.set("faction_filter", frozenset({0}))
    assert 11 in objects.selected_ids()
    # A roster change that leaves the document's objects as they were.
    objects._roster[11] = objects._roster[12]
    objects._roster_version += 1
    assert objects.session.selection is selection
    assert objects.selected_ids() == fresh() and 11 not in objects.selected_ids()


def test_behaviour_reads_are_kept_per_preview_for_undo(monkeypatch):
    """Marker hints read for a preview are answered again after undo and
    redo without a new object index; each preview keeps its own values."""
    from tededit import document
    monkeypatch.setattr(document, "MARKER_HINT_WRITES_VERIFIED", True)
    doc = object_map()
    objects = kernel.import_kernel_module("ted_objects")
    built = []
    real = objects.ObjectIndex

    class Counted(real):
        def __init__(self, ted):
            built.append(ted)
            super().__init__(ted)
    monkeypatch.setattr(objects, "ObjectIndex", Counted)
    assert doc.marker_hint(11) is None and doc.marker_hint(12) is None and len(built) == 1
    doc.set_object_fields([11], "marker_hint", "guard")             # the writer resolves ids too
    assert doc.marker_hint(11) == "guard" and doc.marker_hint(12) is None
    reads = len(built)
    assert doc.undo() and doc.marker_hint(11) is None and doc.marker_hint(12) is None
    assert doc.redo() and doc.marker_hint(11) == "guard" and doc.marker_hint(12) is None
    assert len(built) == reads
    # An id not read before on a restored preview is answered by the index
    # carried from the departing preview (RT8: every record keeps its id in
    # place, so it answers as a fresh one would) without a new index.
    assert doc.undo() and doc.marker_hint(13) is None and len(built) == reads
    # Only the current preview keeps an index (and with it a tree) alive.
    caches = doc._behaviour_caches
    assert caches[0][2] and not any(entry[2] for entry in caches[1:])
