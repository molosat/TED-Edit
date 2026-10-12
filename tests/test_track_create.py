"""Editor-default track creation and texture replay."""
import pytest

from tededit import features, kernel
from tededit.document import MapDocument
from tededit.terrain import sample_height
from test_features import feature_map, settings_map


def state(doc):
    return (doc.preview_bytes, tuple(doc.pending_operations), doc.tracks,
            doc.can_undo, doc.can_redo, doc.dirty)


@pytest.mark.parametrize("empty", [False, True])
def test_new_track_round_trip(feature_map, empty):
    doc, _ = feature_map
    if empty:
        while doc.tracks:
            doc.delete_track(0)
        doc.save()
    before, count = doc.preview_bytes, len(doc.tracks)
    points = [(10., 15.), (30., 25.), (40., 50.)]
    expected = [(x, y, sample_height(doc.heights, x, y) * doc.height_scale) for x, y in points]
    assert doc.new_track(points)
    track = doc.tracks[-1]
    assert len(doc.tracks) == count + 1
    assert track.texture == "W_Generic_White.tga"
    assert track.widths == (20., 20., 20.)
    assert dict(track.properties)["track_type"] == 1
    for actual, wanted in zip(track.points, expected):
        assert actual == pytest.approx(wanted)
    preview = doc.preview_bytes
    doc.undo()
    assert doc.preview_bytes == before
    doc.redo()
    assert doc.preview_bytes == preview
    assert doc.save().written
    assert MapDocument(doc.path).tracks == doc.tracks
    doc.undo()
    assert doc.save().written and len(MapDocument(doc.path).tracks) == count
    doc.redo()
    assert doc.save().written and MapDocument(doc.path).tracks[-1] == track


def test_new_track_refusal_preserves_redo(feature_map):
    doc, _ = feature_map
    doc.new_track([(10, 10, 3), (20, 20, 4), (30, 30, 5)])
    assert doc.tracks[-1].points == ((10., 10., 3.), (20., 20., 4.), (30., 30., 5.))
    doc.undo()
    before = state(doc)
    with pytest.raises(kernel.WriteRefusal) as caught:
        doc.new_track([(10, 10), (20, 20)])
    assert caught.value.error_class == "invalid-new-track"
    assert state(doc) == before


def test_texture_round_trip_and_atomic_refusal(feature_map):
    doc, _ = feature_map
    original = doc.tracks[0]
    assert doc.set_track_texture(0, "W_New_Road.dds")
    updated = doc.tracks[0]
    assert updated.texture == "W_New_Road.dds"
    assert (updated.points, updated.widths, updated.properties) == (original.points, original.widths, original.properties)
    doc.undo()
    before = state(doc)
    with pytest.raises(Exception):
        doc.set_track_texture(0, "folder/W_Bad.tga")
    assert state(doc) == before
    doc.redo()
    assert doc.tracks[0] == updated
    assert doc.save().written
    assert MapDocument(doc.path).tracks[0] == updated


@pytest.mark.parametrize("command,flag", [("new_track", "TRACK_MEMBERSHIP_WRITES_VERIFIED"),
                                           ("set_texture", "TRACK_TEXTURE_WRITES_VERIFIED")])
def test_closed_track_gate(feature_map, monkeypatch, command, flag):
    doc, _ = feature_map
    monkeypatch.setattr(kernel.import_kernel_module("ted_edit"), flag, False)
    assert not features.capability("tracks", doc.kind, command).enabled
    before = state(doc)
    with pytest.raises(kernel.WriteRefusal, match=flag):
        if command == "new_track":
            doc.new_track([(10, 10), (20, 20), (30, 30)])
        else:
            doc.set_track_texture(0, "W_New.tga")
    assert state(doc) == before


@pytest.mark.parametrize("command,flag", [("new_track", "TRACK_MEMBERSHIP_WRITES_VERIFIED"),
                                           ("set_texture", "TRACK_TEXTURE_WRITES_VERIFIED")])
def test_revoked_track_gate_refuses_save(feature_map, monkeypatch, tmp_path, command, flag):
    from tededit.document import SaveRefused
    doc, raw = feature_map
    if command == "new_track":
        doc.new_track([(10, 10), (20, 20), (30, 30)])
    else:
        doc.set_track_texture(0, "W_New.tga")
    before = state(doc)
    monkeypatch.setattr(kernel.import_kernel_module("ted_edit"), flag, False)
    target = tmp_path / "refused.ted"
    with pytest.raises(SaveRefused, match=flag):
        doc.save_copy(target)
    assert not target.exists() and doc.path.read_bytes() == raw
    assert state(doc) == before
