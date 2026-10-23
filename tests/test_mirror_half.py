"""Phase 7 verification criteria: Mirror map half (W4): planes, the seam, objects, Team_NN
renumbering, one undo entry, the dialog and the command in both shells."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import struct

import numpy as np
import pytest

pytest.importorskip("PySide6")

from tededit import kernel, symmetry
from tededit.document import MapDocument
from editing_helpers import app, fx, make_window, fake_3d, read_only_map, make_map  # noqa: F401

crc = kernel.import_kernel_module("crc").eaw_crc32
HS = 25 / 512
N = 33          # vertices per side; the centre is (320, 320)


def record(oid, name, position, heading=0.0, owner=1, *, health=0.75, ai_usable=1, render_flags=0):
    """A real object record with the verified transform minis, an owner and
    the other writable fields."""
    tree, node = kernel.import_kernel_module("ted_templates").parse_record(
        fx.modern_object_record(oid, crc(name), position, (0, 0, heading)))
    minis = kernel._modules().objects._transform_minis(node)
    payload = b"".join(fx.mini(m.mini_id, bytes(m.payload)) for m in minis)
    extra = (fx.mini(2, struct.pack("<I", owner)) + fx.mini(3, struct.pack("<f", health))
             + fx.mini(0x0B, b"\0") + fx.mini(0x28, bytes([ai_usable]))
             + fx.mini(0x29, b"\0") + fx.mini(0x34, bytes([render_flags])) + fx.mini(0x09, b"\0" * 4))
    return fx.chunk(0x44C,
        fx.chunk(0x454, fx.mini(0, b"\0" * 8) + fx.mini(1, b"\0" * 8))
        + fx.chunk(0x459, fx.chunk(0x4B0, payload + extra), container_bit=True), container_bit=True)


def build_map(tmp_path, objects=(), *, seed=5, name="mirror.ted", width=N):
    rng = np.random.default_rng(seed)
    heights = rng.integers(-400, 1200, (N, width)).astype(np.int16)
    layers = rng.integers(0, 4, (N, width)).astype(np.int64)
    codes = rng.choice([1, 2, 32, 128, 256], N * width).tolist()
    cells = ((heights.astype(np.int64) & 0xffff) | (layers << 16)).ravel().tolist()
    raw = fx.land_map(*[record(*o) if isinstance(o, tuple) else record(**o) for o in objects],
                      grid=fx.height_grid(width, N, cells=cells, layers=fx.layer_list(fx.retail_like_names())),
                      extra_terrain=fx.passability_chunk(codes))
    return MapDocument.from_bytes(raw, tmp_path / name)


def provider_for(doc, index_names=(), *, xml=False):
    """The map's types by name, plus index templates for ``index_names``;
    ``xml`` stands in a loaded game XML catalogue offering nothing more."""
    from tededit.templates import TemplateProvider
    module = kernel.import_kernel_module("ted_templates")
    names = {o.type_crc: n for o in doc.objects for n in NAMES if crc(n) == o.type_crc}
    provider = TemplateProvider(doc, names)
    templates = {}
    for n in index_names:
        # Defaults that differ from the map's records (owner 0, full health).
        rec = module.normalize_record(record(1, n, (0.0, 0.0, 0.0), owner=0, health=1.0))
        templates[n.upper()] = module.Template(n, doc.kind, rec, False)
    provider.index = module.TemplateIndex(module.E2_PROVEN_EDITOR_BUILD, templates)
    if xml:
        from tededit.templates import XmlCatalogue
        provider.xml = XmlCatalogue({}, [], (), {"land": (), "space": ()})
    return provider


def owner(doc, oid):
    return doc.field_values([oid], "owner")


NAMES = ("PROP_A", "PROP_B", "Team_00_Base_Position_Marker", "Team_01_Base_Position_Marker",
         "Team_00_Spawn_Point_Marker")


def ground(doc, x, y):
    from tededit.terrain import sample_height
    return float(sample_height(doc.heights.astype(np.float32) * doc.height_scale, x, y))


def by_position(doc):
    return {(round(o.position[0], 3), round(o.position[1], 3)): o for o in doc.objects}


GROUP = {"X": (lambda a: a[:, ::-1],), "Y": (lambda a: a[::-1, :],), "180°": (lambda a: a[::-1, ::-1],),
         "Diagonal": (lambda a: a.T,), "4-way": (lambda a: a[:, ::-1], lambda a: a[::-1, :])}


@pytest.mark.parametrize("mode, source", [("X", "left"), ("X", "right"), ("Y", "bottom"), ("Y", "top"),
                                          ("180°", "left"), ("180°", "top"), ("Diagonal", "top-left"),
                                          ("Diagonal", "bottom-right"), ("4-way", "bottom-left"),
                                          ("4-way", "top-right")])
def test_planes_mirror_exactly(tmp_path, mode, source):
    doc = build_map(tmp_path)
    before = {name: getattr(doc, name).copy() for name in ("heights", "layers", "passability")}
    result = doc.mirror_half(mode, source, seam=0, renumber=False, provider=provider_for(doc))
    _sy, _sx, target = symmetry.source_vertices(mode, source, N, N)
    for name, old in before.items():
        new = getattr(doc, name)
        for flip in GROUP[mode]:
            assert np.array_equal(new, flip(new)), (name, mode, source)
        # The source side is untouched; every target vertex is its mirrored source.
        assert np.array_equal(new[~target], old[~target])
        assert not np.array_equal(new, old)
    assert doc.history.labels == ("Mirror map",) and result.deleted == 0 and result.copied == 0


def test_seam_band_smoothed_only_inside(tmp_path):
    plain = build_map(tmp_path, name="a.ted")
    plain.mirror_half("X", "left", seam=0, renumber=False, provider=provider_for(plain))
    doc = build_map(tmp_path, name="b.ted")
    doc.mirror_half("X", "left", seam=2, renumber=False, provider=provider_for(doc))
    band = symmetry.seam_band("X", "left", N, N, 2)
    assert band[:, 14:19].all() and not band[:, :14].any() and not band[:, 19:].any()
    assert np.array_equal(doc.heights[~band], plain.heights[~band])
    # Inside, the brush's 3 x 3 mean of the mirrored heights (missing
    # neighbours at the border not counted), once.
    padded = np.pad(plain.heights.astype(np.float64), 1)
    valid = np.pad(np.ones((N, N)), 1)
    total, count = np.zeros((N, N)), np.zeros((N, N))
    for dy in range(3):
        for dx in range(3):
            total += padded[dy:dy + N, dx:dx + N]
            count += valid[dy:dy + N, dx:dx + N]
    assert np.array_equal(doc.heights[band], np.rint(total / count)[band].astype(np.int16))
    assert np.array_equal(doc.heights, doc.heights[:, ::-1])
    # Heights only: the other planes are the exact mirror.
    assert np.array_equal(doc.layers, plain.layers) and np.array_equal(doc.passability, plain.passability)


def test_target_objects_replaced_with_mirrored_copies(tmp_path):
    doc = build_map(tmp_path, objects=[(11, "PROP_A", (100.0, 200.0, 0.0), 30.0, 2),
                                       (12, "PROP_B", (500.0, 300.0, 0.0), 0.0, 1),
                                       (13, "PROP_B", (320.0, 100.0, 0.0), 45.0, 1)])
    source = doc.object(11)
    offset = source.position[2] - ground(doc, *source.position[:2])
    result = doc.mirror_half("X", "left", seam=0, renumber=True, provider=provider_for(doc))
    assert (result.deleted, result.copied) == (1, 1)
    placed = by_position(doc)
    assert (500.0, 300.0) not in placed                     # the target's object is gone
    assert placed[(320.0, 100.0)].objectid == 13            # an object on the axis stays
    copy = placed[(540.0, 200.0)]
    assert copy.objectid not in (11, 12, 13) and copy.type_crc == crc("PROP_A")
    assert copy.rotation[2] == pytest.approx(330.0, abs=1e-3)
    assert owner(doc, copy.objectid) == 2 == owner(doc, 11)
    assert copy.position[2] == pytest.approx(ground(doc, 540.0, 200.0) + offset, abs=1e-3)
    # Fields come with the record (health 0.75).
    assert doc.field_values([copy.objectid], "health") == doc.field_values([11], "health")
    assert doc.history.labels == ("Mirror map",)


def test_kept_objects_reseat_on_the_seam_and_progress_reports(tmp_path):
    doc = build_map(tmp_path, objects=[(11, "PROP_A", (300.0, 200.0, 5.0), 0.0, 1)])
    offset = doc.object(11).position[2] - ground(doc, 300.0, 200.0)
    stages = []
    result = doc.mirror_half("X", "left", seam=4, renumber=False, provider=provider_for(doc),
                             progress=stages.append)
    assert stages == ["Mirroring the terrain", "Writing the objects"] and result.copied == 1
    # The seam moved the ground under the source object: it is reseated, and
    # its copy sits on the mirrored ground with the same offset.
    assert doc.object(11).position[2] == pytest.approx(ground(doc, 300.0, 200.0) + offset, abs=1e-3)
    copy = by_position(doc)[(340.0, 200.0)]
    assert copy.position[2] == pytest.approx(ground(doc, 340.0, 200.0) + offset, abs=1e-3)
    assert copy.position[2] == pytest.approx(doc.object(11).position[2], abs=1e-3)


def test_deletes_before_reseated_and_renumbered_records(tmp_path):
    """Review fix (native, the real map): the kernel's read-back refuses one
    edit call that deletes a record before one it moves or edits (the
    indices shift). Here the target's object comes first in the file, then
    a source object the seam reseats and a Team_NN marker whose copy takes
    its fields: every edit is written and Save replays them."""
    doc = build_map(tmp_path, objects=[(12, "PROP_B", (500.0, 300.0, 0.0), 0.0, 1),
                                       (11, "PROP_A", (300.0, 200.0, 5.0), 0.0, 1),
                                       (13, "Team_00_Base_Position_Marker", (100.0, 100.0, 0.0), 0.0, 2)])
    offset = doc.object(11).position[2] - ground(doc, 300.0, 200.0)
    provider = provider_for(doc, ("Team_01_Base_Position_Marker",), xml=True)
    result = doc.mirror_half("X", "left", seam=4, renumber=True, provider=provider)
    assert (result.deleted, result.copied, result.renumbered) == (1, 2, 1)
    assert doc.object(11).position[2] == pytest.approx(ground(doc, 300.0, 200.0) + offset, abs=1e-3)
    team = by_position(doc)[(540.0, 100.0)]
    assert team.type_crc == crc("Team_01_Base_Position_Marker") and owner(doc, team.objectid) == 2
    assert doc.history.labels == ("Mirror map",)
    saved = doc.save(tmp_path / "saved.ted")
    assert saved.written
    reopened = MapDocument.open(tmp_path / "saved.ted")
    assert sorted(o.objectid for o in reopened.objects) == sorted(o.objectid for o in doc.objects)


def test_failed_delete_call_rolls_everything_back(tmp_path, monkeypatch):
    """when the second kernel call (the deletes) fails, the planes,
    the objects, the preview bytes, the history and the redo stack are
    exactly as before (the copies already staged are rolled back too)."""
    doc = build_map(tmp_path, objects=[(12, "PROP_B", (500.0, 300.0, 0.0), 0.0, 1),
                                       (11, "PROP_A", (300.0, 200.0, 5.0), 0.0, 1)])
    doc._apply_plane("layers", slice(0, 1), slice(0, 1), np.full((1, 1), 3, np.uint8), label="Paint texture")
    doc._apply_plane("layers", slice(1, 2), slice(0, 1), np.full((1, 1), 2, np.uint8), label="Fill texture")
    assert doc.undo()
    entries = doc.history.entries()
    assert entries == (("Paint texture",), ("Fill texture",))
    planes = {name: getattr(doc, name).copy() for name in ("heights", "layers", "passability")}
    objects, preview, dirty = tuple(doc.objects), doc.preview_bytes, doc.dirty
    pending = (tuple(doc.pending_object_ops), tuple(doc.pending_operations))
    original = kernel.stage_object_operations

    def deletes_fail(before, operations):
        if operations and all(op.kind == "delete" for op in operations):
            raise kernel.WriteRefusal("probe", "the deletes failed")
        return original(before, operations)
    monkeypatch.setattr(kernel, "stage_object_operations", deletes_fail)
    with pytest.raises(kernel.WriteRefusal, match="the deletes failed"):
        doc.mirror_half("X", "left", seam=4, renumber=False, provider=provider_for(doc))
    for name, plane in planes.items():
        assert np.array_equal(getattr(doc, name), plane), name
    assert tuple(doc.objects) == objects and doc.preview_bytes == preview and doc.dirty == dirty
    assert (tuple(doc.pending_object_ops), tuple(doc.pending_operations)) == pending
    assert doc.history.entries() == entries and doc.history.stroke is None
    assert doc.redo() and doc.history.labels == ("Paint texture", "Fill texture")


def test_failure_is_reported_and_readable(app, tmp_path, monkeypatch):
    """A refusal or failure is never silent: the status reports it and the
    session keeps the message for the caller (the dialog, the native test)."""
    from tededit.controllers import Controllers
    from tededit.controllers.base import Prompts
    from tededit.session import Session
    doc = build_map(tmp_path, objects=[(11, "PROP_A", (100.0, 200.0, 0.0), 30.0, 2)])
    hub = Controllers(Session(), prompts=Prompts())
    hub.session.set_document("map", doc)
    hub.configure_tools(doc, kernel.known_passability_codes())
    hub.objects.provider = provider_for(doc)
    statuses = []
    hub.session_controller.status.connect(lambda level, text: statuses.append((level, text)))

    def broken(*args, **kwargs):
        raise ValueError("read-back payload differs")
    monkeypatch.setattr(kernel, "stage_object_operations", broken)
    assert hub.session_controller.mirror_half("X", "left", 4, False) is None
    assert statuses[-1][0] == "error" and "read-back payload differs" in statuses[-1][1]
    assert "Mirror Map Half failed" in hub.session_controller.mirror_message
    assert not doc.history.labels and not doc.dirty


def test_commit_notifies_once(tmp_path, monkeypatch):
    doc = build_map(tmp_path, objects=[(11, "PROP_A", (100.0, 200.0, 0.0), 30.0, 2),
                                       (12, "PROP_B", (500.0, 300.0, 0.0), 0.0, 1)])
    calls = []
    doc.callbacks.append(lambda d: calls.append(d))
    staged = []
    original = kernel.stage_object_operations

    def count(*args, **kwargs):
        staged.append(True)
        return original(*args, **kwargs)
    monkeypatch.setattr(kernel, "stage_object_operations", count)
    doc.mirror_half("X", "left", seam=3, renumber=True, provider=provider_for(doc))
    # One notification; two stagings: the copies, fields and reseats, then
    # the deletes (the kernel's read-back refuses deletes mixed with edits).
    assert len(calls) == 1 and len(staged) == 2


def test_team_renumber_two_and_four_way(tmp_path):
    doc = build_map(tmp_path, objects=[(11, "Team_00_Base_Position_Marker", (100.0, 100.0, 0.0), 20.0, 1),
                                       (12, "Team_00_Spawn_Point_Marker", (140.0, 100.0, 0.0), 0.0, 1)])
    provider = provider_for(doc, ("Team_01_Base_Position_Marker", "Team_01_Spawn_Point_Marker"), xml=True)
    result = doc.mirror_half("X", "left", seam=0, renumber=True, provider=provider)
    assert result.renumbered == 2 and result.kept_types == ""
    placed = by_position(doc)
    assert placed[(540.0, 100.0)].type_crc == crc("Team_01_Base_Position_Marker")
    assert placed[(500.0, 100.0)].type_crc == crc("Team_01_Spawn_Point_Marker")
    assert owner(doc, placed[(540.0, 100.0)].objectid) == 1
    assert placed[(540.0, 100.0)].rotation[2] == pytest.approx(340.0, abs=1e-3)
    four = build_map(tmp_path, objects=[(11, "Team_00_Base_Position_Marker", (100.0, 100.0, 0.0), 0.0, 3)],
                     name="four.ted")
    names = tuple(f"Team_0{t}_Base_Position_Marker" for t in (1, 2, 3))
    result = four.mirror_half("4-way", "bottom-left", seam=0, renumber=True, provider=provider_for(four, names, xml=True))
    assert result.renumbered == 3 and result.copied == 3
    placed = by_position(four)
    assert placed[(540.0, 100.0)].type_crc == crc(names[0])     # the X image is team 01
    assert placed[(100.0, 540.0)].type_crc == crc(names[1])     # the Y image team 02
    assert placed[(540.0, 540.0)].type_crc == crc(names[2])     # the 180° image team 03
    assert {owner(four, o.objectid) for o in four.objects} == {3}


WRITABLE = ("owner", "health", "ai_usable", "reflection", "refraction", "enable_level", "spawns_garrisons",
            "marker_hint", "starting_object")


def test_renumbered_copy_keeps_every_source_field(tmp_path):
    """Review fix: a renumbered copy is the destination type's template, so
    every writable field of the source is written over its defaults."""
    source = dict(oid=11, name="Team_00_Base_Position_Marker", position=(100.0, 100.0, 0.0), heading=20.0,
                  owner=2, health=0.25, ai_usable=0, render_flags=1)
    doc = build_map(tmp_path, objects=[source])
    provider = provider_for(doc, ("Team_01_Base_Position_Marker",), xml=True)
    result = doc.mirror_half("X", "left", seam=0, renumber=True, provider=provider)
    assert result.renumbered == 1
    copy = by_position(doc)[(540.0, 100.0)]
    assert copy.type_crc == crc("Team_01_Base_Position_Marker")
    for key in WRITABLE:
        assert doc.field_values([copy.objectid], key) == doc.field_values([11], key), key
    assert doc.field_values([copy.objectid], "health") == pytest.approx(25.0)
    # Every other decoded field too: the copy is the source's record retyped.
    skip = {"object.id", "object.type_crc", "object.position", "object.rotation",
            "object.rotation_display_mirror", "object.transform_minis"}
    fields = lambda o: {k: v for k, v in o.fields if k not in skip}  # noqa: E731
    assert fields(copy) == fields(doc.object(11))


@pytest.mark.parametrize("source_hint, destination_hint", [(None, "Destination"), ("Source", None)])
def test_renumbered_copy_keeps_the_sources_hint_or_its_absence(tmp_path, source_hint, destination_hint):
    """Review fix: the destination type's template can be a map object with
    its own Marker Hint; the copy has exactly the source's hint, or none."""
    doc = build_map(tmp_path, objects=[(11, "Team_00_Base_Position_Marker", (100.0, 100.0, 0.0), 0.0, 1),
                                       (12, "Team_01_Base_Position_Marker", (500.0, 500.0, 0.0), 0.0, 1)])
    for oid, hint in ((11, source_hint), (12, destination_hint)):
        if hint is not None:
            doc.set_object_fields([oid], "marker_hint", hint)
    assert doc.marker_hint(11) == source_hint and doc.marker_hint(12) == destination_hint
    provider = provider_for(doc, xml=True)
    result = doc.mirror_half("X", "left", seam=0, renumber=True, provider=provider)
    assert (result.renumbered, result.deleted) == (1, 1)
    copy = by_position(doc)[(540.0, 100.0)]
    assert copy.type_crc == crc("Team_01_Base_Position_Marker")
    assert doc.marker_hint(copy.objectid) == source_hint


def test_renumber_counts_teams_on_the_axis(tmp_path):
    """Review fix: Decision 11's T is every team on the source side, axis
    included: Team_00 on the X axis (its own image, not copied) and Team_01
    inside the source half make T = {00, 01}, so Team_01's copy is Team_03."""
    doc = build_map(tmp_path, objects=[(11, "Team_00_Base_Position_Marker", (320.0, 100.0, 0.0), 0.0, 1),
                                       (12, "Team_01_Base_Position_Marker", (100.0, 100.0, 0.0), 0.0, 1)])
    provider = provider_for(doc, ("Team_03_Base_Position_Marker",), xml=True)
    result = doc.mirror_half("X", "left", seam=0, renumber=True, provider=provider)
    assert result.kept_types == "" and (result.copied, result.renumbered) == (1, 1)
    placed = by_position(doc)
    assert placed[(540.0, 100.0)].type_crc == crc("Team_03_Base_Position_Marker")
    assert placed[(320.0, 100.0)].objectid == 11


def test_renumber_refused_keeps_types_and_reports(tmp_path):
    doc = build_map(tmp_path, objects=[(11, "Team_00_Base_Position_Marker", (100.0, 100.0, 0.0), 0.0, 1)])
    # The game XML is loaded, but Team_01's marker is not in the catalogue.
    provider = provider_for(doc, xml=True)
    result = doc.mirror_half("X", "left", seam=0, renumber=True, provider=provider)
    assert result.renumbered == 0 and result.copied == 1
    assert "TEAM_01_BASE_POSITION_MARKER IS NOT IN THE LOADED CATALOGUE" in result.kept_types.upper()
    assert by_position(doc)[(540.0, 100.0)].type_crc == crc("Team_00_Base_Position_Marker")
    # Source teams that are not 00 ... |T|-1 are refused too.
    other = build_map(tmp_path, objects=[(11, "Team_01_Base_Position_Marker", (100.0, 100.0, 0.0), 0.0, 1)],
                      name="other.ted")
    result = other.mirror_half("X", "left", seam=0, renumber=True, provider=provider_for(other, xml=True))
    assert "not 00 to 00" in result.kept_types and result.renumbered == 0
    # Renumber off: the types are kept and nothing is reported.
    off = build_map(tmp_path, objects=[(11, "Team_00_Base_Position_Marker", (100.0, 100.0, 0.0), 0.0, 1)],
                    name="off.ted")
    result = off.mirror_half("X", "left", seam=0, renumber=False, provider=provider_for(off, xml=True))
    assert result.renumbered == 0 and result.kept_types == ""


def test_no_xml_skips_renumber_with_reason(tmp_path):
    doc = build_map(tmp_path, objects=[(11, "Team_00_Base_Position_Marker", (100.0, 100.0, 0.0), 0.0, 1)])
    provider = provider_for(doc)
    assert provider.xml is None
    result = doc.mirror_half("X", "left", seam=0, renumber=True, provider=provider)
    assert result.renumbered == 0 and "game XML" in result.kept_types
    assert by_position(doc)[(540.0, 100.0)].type_crc == crc("Team_00_Base_Position_Marker")


def test_one_undo_entry_restores_everything(tmp_path):
    doc = build_map(tmp_path, objects=[(11, "PROP_A", (100.0, 200.0, 0.0), 30.0, 2),
                                       (12, "PROP_B", (500.0, 300.0, 0.0), 0.0, 1)])
    planes = {name: getattr(doc, name).copy() for name in ("heights", "layers", "passability")}
    objects = tuple(doc.objects)
    preview = doc.preview_bytes
    doc.mirror_half("4-way", "bottom-left", seam=4, renumber=True, provider=provider_for(doc))
    after = ({name: getattr(doc, name).copy() for name in planes}, tuple(doc.objects))
    assert doc.history.labels == ("Mirror map",) and doc.dirty
    assert doc.undo()
    for name, plane in planes.items():
        assert np.array_equal(getattr(doc, name), plane)
    assert tuple(doc.objects) == objects and doc.preview_bytes == preview
    assert doc.redo()
    for name, plane in after[0].items():
        assert np.array_equal(getattr(doc, name), plane)
    assert tuple(doc.objects) == after[1]


def test_refusals(tmp_path, read_only_map):
    doc = build_map(tmp_path)
    wide = build_map(tmp_path, name="w.ted", width=65)
    with pytest.raises(kernel.WriteRefusal, match="square"):
        wide.mirror_half("Diagonal", "top-left", seam=0, renumber=False, provider=None)
    with pytest.raises(kernel.WriteRefusal, match="left or right"):
        doc.mirror_half("X", "top", seam=0, renumber=False, provider=None)
    with pytest.raises(kernel.WriteRefusal):
        read_only_map.mirror_half("X", "left", seam=0, renumber=False, provider=None)
    assert not doc.history.labels


def test_asymmetric_bounds_warns(app, tmp_path, monkeypatch):
    doc = build_map(tmp_path)
    monkeypatch.setattr(MapDocument, "playable_bounds", lambda self: ((100.0, 20.0), (620.0, 620.0)))
    result = doc.mirror_half("X", "left", seam=0, renumber=False, provider=provider_for(doc))
    assert any("not symmetric" in w for w in result.warnings)
    from tededit.ui.mirror_dialog import MirrorDialog
    dialog = MirrorDialog(doc)
    dialog.set_choice("X", "left")
    assert "not symmetric" in dialog.warning.text() and dialog.warning.isVisibleTo(dialog)


def test_dialog_states_count_and_unmirrored_features(app, tmp_path):
    from tededit.ui.mirror_dialog import MirrorDialog
    doc = build_map(tmp_path, objects=[(11, "PROP_A", (100.0, 200.0, 0.0), 30.0, 2),
                                       (12, "PROP_B", (500.0, 300.0, 0.0), 0.0, 1),
                                       (13, "PROP_B", (520.0, 340.0, 0.0), 0.0, 1)])
    dialog = MirrorDialog(doc)
    dialog.set_choice("X", "left")
    text = dialog.summary.text()
    assert "2 objects" in text and "deleted" in text and "1 object" in text
    for feature in symmetry.NOT_MIRRORED:
        assert feature in dialog.not_mirrored.text()
    assert [dialog.mode.itemData(i) for i in range(dialog.mode.count())] == list(symmetry.HALF_SOURCES)
    dialog.set_choice("4-way", "bottom-left")
    assert [dialog.source.itemData(i) for i in range(dialog.source.count())] == list(symmetry.HALF_SOURCES["4-way"])
    assert "3 copies" in dialog.summary.text()
    values = dialog.values()
    assert values == {"mode": "4-way", "source": "bottom-left", "seam": 4, "renumber": True}
    assert not dialog.warning.isVisibleTo(dialog)


@pytest.mark.parametrize("shell_name", ["legacy", "modern"])
def test_command_runs_from_the_map_menu_in_both_shells(make_window, app, tmp_path, monkeypatch, shell_name):
    from PySide6.QtWidgets import QDialog
    from tededit.ui import mirror_dialog
    from test_ui_interface_switch import switch
    window = make_window()
    doc = build_map(tmp_path, objects=[(11, "PROP_A", (100.0, 200.0, 0.0), 30.0, 2)])
    window.show_document(doc)
    window.template_provider = provider_for(doc)
    app.processEvents()
    if shell_name == "modern":
        assert switch(window, app, "modern") == (True, "")
    assert "map.mirror_half" in window.shell.reachable()
    assert window.controllers.registry.state("map.mirror_half").enabled
    monkeypatch.setattr(mirror_dialog.MirrorDialog, "exec", lambda self: QDialog.DialogCode.Accepted)
    window.command_actions["map.mirror_half"].trigger()
    app.processEvents()
    assert doc.history.labels == ("Mirror map",)
    assert by_position(doc)[(540.0, 200.0)].type_crc == crc("PROP_A")


def test_command_unavailable_on_read_only_and_space_maps(app, read_only_map):
    from editing_helpers import object_map
    from tededit.controllers import Controllers
    from tededit.controllers.base import Prompts
    from tededit.session import Session
    for doc in (read_only_map, object_map("space")):
        hub = Controllers(Session(), prompts=Prompts())
        hub.session.set_document("map", doc)
        hub.configure_tools(doc, kernel.known_passability_codes())
        state = hub.registry.state("map.mirror_half")
        assert not state.enabled and state.reason
