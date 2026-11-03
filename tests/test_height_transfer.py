"""16-bit PNG and R16 height map import and export through the transfer
controller, headless (Phase 8 M7, verification criteria)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")

from tededit import grey_images, raster_import
from tededit.raster_import import HeightImportOptions
from tededit.sidecar import ProtectRegion, Sidecar
from editing_helpers import (app, bumpy_map, flat_map, make_editable_map, object_map,  # noqa: F401
                             object_offsets, read_only_map, seated_map)
from test_document_save import make_map  # noqa: F401
from transfer_helpers import Host, collect, digest, drain, make_hub, run, state, write_png16

LABEL = "Import height map"
CHANGED = "The map changed while the import was prepared; import again"
RAMP = np.tile(np.linspace(0, 65535, 33).astype(np.uint16), (33, 1))


@pytest.fixture
def host():
    return Host()


def start(hub, host, path, options):
    host.answers["height"] = [options]
    hub.prompts.paths.append(str(path))
    return hub.transfer.import_heights()


def protect(doc, square):
    doc.set_sidecar(Sidecar((ProtectRegion("Region 1", square),)), label="Protect region")
    doc.save()
    assert not doc.dirty


def test_whole_map_import_is_one_entry_and_reseats(seated_map, host, tmp_path, app):
    doc = seated_map
    hub = make_hub(doc, host)
    before_offsets = object_offsets(doc)
    before = digest(doc)
    start(hub, host, write_png16(tmp_path / "h.png", RAMP), HeightImportOptions(0.0, 200.0))
    assert [job[0] for job in host.jobs] == ["transfer.heights_read"]
    run(host.take())
    info = host.dialogs[-1][1]
    assert (info.name, info.kind, info.width, info.height, info.bits) == ("h.png", "png", 33, 33, 16)
    assert (info.low, info.high, info.polygon) == (0, 65535, None)
    assert doc.history.labels == ()
    run(host.take("transfer.heights_plan"))
    assert doc.history.labels == (LABEL,)
    assert doc.heights[:, 32].min() == np.rint(200.0 / doc.height_scale)
    assert np.allclose(object_offsets(doc), before_offsets, atol=1e-3)
    doc.undo()
    assert digest(doc) == before


def test_protect_and_height_mask_hold(tmp_path, host, app):
    heights = np.zeros((33, 33), dtype=np.int16)
    heights[:, 20:] = 2000
    doc = make_editable_map(tmp_path, heights)
    protect(doc, ((100.0, 100.0), (300.0, 100.0), (300.0, 300.0), (100.0, 300.0)))
    protected = doc.protected.copy()
    hub = make_hub(doc, host)
    hub.height.set("mask_height_max", 50.0)        # vertices at 2000 raw (97.7 world) are refused
    old = doc.heights.copy()
    start(hub, host, write_png16(tmp_path / "h.png", np.full((4, 4), 9, dtype=np.uint16)),
          HeightImportOptions(-30.0, 40.0))
    drain(host)
    assert doc.history.labels[-1] == LABEL
    kept = protected | (old * doc.height_scale > 50.0)
    assert np.array_equal(doc.heights[kept], old[kept])
    assert np.all(doc.heights[~kept] == np.rint(-30.0 / doc.height_scale))


def test_everything_protected_makes_no_entry(flat_map, host, tmp_path, app):
    doc = flat_map
    protect(doc, ((-10.0, -10.0), (700.0, -10.0), (700.0, 700.0), (-10.0, 700.0)))
    hub = make_hub(doc, host)
    found = collect(hub)
    before = state(doc)
    start(hub, host, write_png16(tmp_path / "h.png", RAMP), HeightImportOptions(0.0, 100.0))
    drain(host)
    assert state(doc) == before
    assert any("nothing to change" in text for _, text in found)


def test_read_only_space_and_stroke_refused(read_only_map, host, tmp_path, app):
    for doc in (read_only_map, object_map("space")):
        hub = make_hub(doc, host)
        found = collect(hub)
        assert hub.transfer.import_heights() is False
        assert hub.prompts.asked == [] and host.jobs == []
        assert found and found[-1][0] == "warning"
    doc = make_editable_map(tmp_path, np.zeros((33, 33), dtype=np.int16))
    hub = make_hub(doc, host)
    found = collect(hub)
    before = state(doc)
    start(hub, host, write_png16(tmp_path / "h.png", RAMP), HeightImportOptions(0.0, 100.0))
    run(host.take())
    doc.begin_stroke("Raise")
    run(host.take("transfer.heights_plan"))
    doc.history.cancel_stroke()
    assert state(doc) == before
    assert "stroke" in found[-1][1]


def test_stale_steps_are_dropped(flat_map, host, tmp_path, app):
    doc = flat_map
    hub = make_hub(doc, host)
    found = collect(hub)
    png = write_png16(tmp_path / "h.png", RAMP)
    before = state(doc)
    # A read delivered after a second import started opens no dialog.
    start(hub, host, png, HeightImportOptions(0.0, 100.0))
    first = host.take()
    start(hub, host, png, HeightImportOptions(0.0, 100.0))
    run(first)
    assert host.dialogs == [] and state(doc) == before
    # A plan delivered after an edit is dropped with "map changed".
    run(host.take())
    plan = host.take("transfer.heights_plan")
    doc.apply_shape(slice(0, 2), slice(0, 2), np.ones((2, 2), dtype=np.int16), label="Edit")
    edited = state(doc)
    run(plan)
    assert state(doc) == edited and found[-1] == ("warning", CHANGED)
    # A plan delivered after the map was replaced is dropped silently.
    start(hub, host, png, HeightImportOptions(0.0, 100.0))
    run(host.take())
    plan = host.take("transfer.heights_plan")
    other = make_editable_map(tmp_path, np.zeros((33, 33), dtype=np.int16))
    hub.session.set_document("map", other)
    count = len(found)
    run(plan)
    assert len(found) == count and other.history.labels == () and state(doc) == edited
    # The latest request's failure reports; an older one's is silent.
    hub.session.set_document("map", doc)
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not a png at all, not even close")
    hub.prompts.paths.append(str(bad))
    hub.transfer.import_heights()
    old_failure = host.take()
    hub.prompts.paths.append(str(bad))
    hub.transfer.import_heights()
    count = len(found)
    run(old_failure)
    assert len(found) == count
    run(host.take())
    assert found[-1][0] == "error" and "not a PNG" in found[-1][1]
    assert state(doc) == edited


def test_a_game_switch_drops_the_read(flat_map, host, tmp_path, app):
    doc = flat_map
    hub = make_hub(doc, host)
    found = collect(hub)
    start(hub, host, write_png16(tmp_path / "h.png", RAMP), HeightImportOptions(0.0, 100.0))
    host.game_generation += 1
    run(host.take())
    assert host.dialogs == [] and found == [] and doc.history.labels == ()


def test_dialog_cancel_and_edit_during_the_dialog(flat_map, host, tmp_path, app):
    doc = flat_map
    hub = make_hub(doc, host)
    found = collect(hub)
    png = write_png16(tmp_path / "h.png", RAMP)
    before = state(doc)
    start(hub, host, png, None)
    drain(host)
    assert state(doc) == before and host.jobs == []

    def edit_then_answer(info):
        doc.apply_shape(slice(0, 2), slice(0, 2), np.ones((2, 2), dtype=np.int16), label="Edit")
        return HeightImportOptions(0.0, 100.0)

    start(hub, host, png, edit_then_answer)
    run(host.take())
    assert host.jobs == []          # refused at the dialog's close, before any plan
    assert doc.history.labels == ("Edit",) and found[-1] == ("warning", CHANGED)


def test_r16_needs_its_width(flat_map, host, tmp_path, app):
    doc = flat_map
    hub = make_hub(doc, host)
    found = collect(hub)
    raw = tmp_path / "h.r16"
    raw.write_bytes(grey_images.encode_r16(np.tile(np.arange(10, dtype=np.uint16) * 1000, (5, 1))))
    start(hub, host, raw, HeightImportOptions(0.0, 100.0, r16_width=0))
    drain(host)
    assert doc.history.labels == () and "type the width" in found[-1][1]
    assert host.dialogs[-1][1].width == 0 and host.dialogs[-1][1].count == 50
    start(hub, host, raw, HeightImportOptions(0.0, 100.0, r16_width=10))
    drain(host)
    assert doc.history.labels == (LABEL,)
    assert doc.heights[0, 32] == np.rint(100.0 / doc.height_scale) and doc.heights[0, 0] == 0


def test_plateau_target_needs_the_captured_polygon(flat_map, host, tmp_path, app):
    doc = flat_map
    hub = make_hub(doc, host)
    found = collect(hub)
    start(hub, host, write_png16(tmp_path / "h.png", RAMP), HeightImportOptions(0.0, 100.0, "Plateau polygon"))
    drain(host)
    assert doc.history.labels == () and raster_import.NO_POLYGON in found[-1][1]


def test_mask_corners_are_not_the_import_plateau(flat_map, host, tmp_path, app):
    """Height import's Plateau scope ignores a height mask polygon being
    drawn under the Plateau tool (QoL row 1.7 review)."""
    doc = flat_map
    hub = make_hub(doc, host)
    found = collect(hub)
    hub.session_controller.set("tool", "Plateau")
    assert hub.height.mask_polygon_draw()
    for point in ((100.0, 100.0), (400.0, 100.0), (400.0, 400.0)):
        hub.shape.add_point(*point)
    start(hub, host, write_png16(tmp_path / "h.png", RAMP), HeightImportOptions(0.0, 100.0, "Plateau polygon"))
    drain(host)
    assert doc.history.labels == () and raster_import.NO_POLYGON in found[-1][1]


def _export(hub, host, path, fmt="png"):
    hub.prompts.paths.append(str(path))
    return hub.transfer.export_heights(fmt)


@pytest.mark.parametrize("fmt", ["png", "r16"])
def test_export_formats_and_status(bumpy_map, host, tmp_path, fmt, app):
    doc = bumpy_map
    hub = make_hub(doc, host)
    found = collect(hub)
    path = tmp_path / f"out.{fmt}"
    assert _export(hub, host, path, fmt) is True
    assert not path.exists()
    drain(host)
    data = path.read_bytes()
    if fmt == "png":
        header = grey_images.png_header(data[:33])
        assert (header.bit_depth, header.colour_type, header.width, header.height) == (16, 0, 33, 33)
    else:
        assert len(data) == 33 * 33 * 2
    low, high = (float(v) for v in doc.height_range())
    level, text = found[-1]
    assert level == "info" and f"out.{fmt}" in text and "33 × 33" in text
    assert f"Min {raster_import.world_text(low)}" in text and f"Max {raster_import.world_text(high)}" in text


def test_export_suffix_and_sidecar_names_refused(bumpy_map, host, tmp_path, app):
    hub = make_hub(bumpy_map, host)
    found = collect(hub)
    (tmp_path / "map.png").write_bytes(b"keep me")
    listing = sorted(p.name for p in tmp_path.iterdir())
    for name, fmt in (("map", "png"), ("x.tededit.json", "png"), ("x.png", "r16"), ("map.r16x", "r16")):
        assert _export(hub, host, tmp_path / name, fmt) is False
        assert host.jobs == [] and found[-1][0] == "warning"
    assert sorted(p.name for p in tmp_path.iterdir()) == listing
    assert (tmp_path / "map.png").read_bytes() == b"keep me"


def test_export_holds_the_state_at_the_command(bumpy_map, host, tmp_path, app):
    doc = bumpy_map
    hub = make_hub(doc, host)
    old = doc.heights.copy()
    path = tmp_path / "out.r16"
    _export(hub, host, path, "r16")
    doc.apply_shape(slice(0, 33), slice(0, 33), np.full((33, 33), 77, dtype=np.int16), label="Edit")
    drain(host)
    expected, _low, _high = raster_import.export_samples(old, doc.height_scale)
    assert path.read_bytes() == grey_images.encode_r16(expected)


def test_export_reads_the_map_before_the_save_dialog(bumpy_map, host, tmp_path, app):
    """An edit while the save dialog is open is not exported."""
    doc = bumpy_map
    hub = make_hub(doc, host)
    old = doc.heights.copy()
    path = tmp_path / "out.r16"

    def edit_then_choose(*args):
        doc.apply_shape(slice(0, 33), slice(0, 33), np.full((33, 33), 77, dtype=np.int16), label="Edit")
        return str(path)
    hub.prompts.choose_save = edit_then_choose
    assert hub.transfer.export_heights("r16") is True
    drain(host)
    expected, _low, _high = raster_import.export_samples(old, doc.height_scale)
    assert path.read_bytes() == grey_images.encode_r16(expected)


def test_export_refused_during_a_stroke(bumpy_map, host, tmp_path, app):
    doc = bumpy_map
    hub = make_hub(doc, host)
    found = collect(hub)
    doc.begin_stroke("Raise")
    try:
        assert _export(hub, host, tmp_path / "out.png") is False
    finally:
        doc.history.cancel_stroke()
    assert host.jobs == [] and not (tmp_path / "out.png").exists()
    assert "stroke" in found[-1][1]


def test_failed_export_keeps_the_old_file(bumpy_map, host, tmp_path, monkeypatch, app):
    hub = make_hub(bumpy_map, host)
    found = collect(hub)
    path = tmp_path / "out.png"
    path.write_bytes(b"old")
    _export(hub, host, path)

    def fail(*args):
        raise OSError("disk full")
    monkeypatch.setattr(os, "replace", fail)
    drain(host)
    monkeypatch.undo()
    assert path.read_bytes() == b"old" and list(tmp_path.glob("*.part")) == []
    assert found[-1][0] == "error" and "nothing was written" in found[-1][1]


def test_every_export_reports_and_a_tip_survives_a_new_map(bumpy_map, host, tmp_path, app):
    """The host holds deliveries weakly (as the window does): an export
    superseded by a second one, or by a new map, still reports; a brush
    image loading across a map change still loads."""
    doc = bumpy_map
    hub = make_hub(doc, host)
    found = collect(hub)
    hub.transfer.export_heights("png", str(tmp_path / "a.png"))
    hub.transfer.export_heights("png", str(tmp_path / "b.png"))
    hub.session.set_document("map", make_editable_map(tmp_path, np.zeros((9, 9), dtype=np.int16)))
    drain(host)
    names = [text.split(":")[1].split("(")[0].strip() for level, text in found if level == "info"]
    assert names == ["a.png", "b.png"]
    tip = write_png16(tmp_path / "tip.png", RAMP)
    hub.height.load_tip(str(tip))
    hub.session.set_document("map", doc)
    hub.transfer.game_changed()
    drain(host)
    assert hub.height.tip is not None
