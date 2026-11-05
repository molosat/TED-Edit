"""The reference image in both shells (Phase 8 X8, M8 Decision 6): loaded
on a worker into one sidecar-only entry, placed, fitted, locked and
removed, refused when unreadable or locked, kept when its file is missing,
drawn in 2D at z 0.4 and draped in both 3D views."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import json
import struct
import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QLocale, QPointF, Qt
from PySide6.QtGui import QColor, QImage, QImageReader
from PySide6.QtTest import QTest

from tededit import reference_image as ri
from tededit import sidecar
from tededit import terrain_surface
from tededit.document import MapDocument
from tededit.reference_image import Placement
from tededit.sidecar import ProtectRegion, Sidecar
from editing_helpers import app, fake_3d, make_window, flat_map, object_map  # noqa: F401
from test_document_save import make_map  # noqa: F401
from test_map_transform import transform_map  # noqa: F401
from test_ui_interface_switch import switch
from test_ui_shaping import shape_window, shell, use, pixel  # noqa: F401
from test_ui_transfer_input import finish, replace_text

PLACED = Placement(path="C:/maps/ref.png", width=64, height=32, x=320.0, y=320.0, scale=5.0,
                   rotation=30.0, opacity=0.5, locked=False)
LOCKED = "The reference image is locked; unlock it first"
COMMANDS = ("reference.load", "reference.place", "reference.fit", "reference.lock", "reference.remove")


# -- fixtures and helpers -------------------------------------------------------------------

@pytest.fixture
def saved(flat_map):
    """flat_map written to its path, so it reopens and saves in place."""
    flat_map.path.write_bytes(flat_map.original_bytes)
    return flat_map.path


def open_in(window, app, path):
    window.show_document(MapDocument.open(path))
    window.view_host.show_workspace("2d")
    app.processEvents()
    return window.document


@pytest.fixture
def window(make_window, app, shell, saved, monkeypatch):
    window = make_window()
    jobs = []
    monkeypatch.setattr(window, "run_background", lambda name, operation, deliver: jobs.append(
        (name, operation, deliver)) or name)
    window.jobs = jobs
    open_in(window, app, saved)
    if shell == "modern":
        assert switch(window, app, "modern") == (True, "")
    window.view.fit()
    app.processEvents()
    window.found = []
    for controller in window.controllers.all():
        controller.status.connect(lambda level, text: window.found.append((level, text)))
    return window


def run(window, name):
    """Run and deliver the oldest recorded ``name`` job."""
    index = next(i for i, job in enumerate(window.jobs) if job[0] == name)
    _name, operation, deliver = window.jobs.pop(index)
    try:
        result = operation()
    except Exception as exc:
        result = exc
    return deliver(result)


def names(window):
    return [job[0] for job in window.jobs]


def png(path, width=64, height=32):
    """A four-colour PNG: red, green, blue and white quadrants."""
    image = QImage(width, height, QImage.Format.Format_RGBA8888)
    image.fill(QColor(255, 255, 255))
    for x0, y0, colour in ((0, 0, (255, 0, 0)), (width // 2, 0, (0, 255, 0)), (0, height // 2, (0, 0, 255))):
        for y in range(y0, y0 + height // 2):
            for x in range(x0, x0 + width // 2):
                image.setPixelColor(x, y, QColor(*colour))
    assert image.save(str(path), "PNG")
    return str(path)


def load(window, path):
    window.controllers.prompts.choose_open = lambda *args: str(path)
    return window.command_dispatcher.dispatch("reference.load")


def place_record(window, app, placement, label="Reference image"):
    doc = window.document
    assert doc.set_sidecar(replace(doc.sidecar, reference=placement), label=label)
    app.processEvents()


def errors(window):
    return [text for level, text in window.found if level in ("warning", "error")]


def scene_corners(item):
    pixmap = item.pixmap()
    w, h = pixmap.width(), pixmap.height()
    return np.array([(p.x(), p.y()) for p in (item.mapToScene(QPointF(0, 0)), item.mapToScene(QPointF(w, 0)),
                                              item.mapToScene(QPointF(w, h)), item.mapToScene(QPointF(0, h)))])


def expected_corners(placement):
    points = ri.corners(placement) / 20
    return np.stack((points[:, 0], -points[:, 1]), axis=1)


def state(doc):
    return doc.sidecar, doc.history.labels, doc.dirty


# -- loading ---------------------------------------------------------------------------------

def test_load_is_one_entry_and_sidecar_only(window, app, tmp_path, saved):
    doc = window.document
    path = png(tmp_path / "ref.png")
    labels = doc.history.labels
    assert load(window, path) is not False
    assert names(window) == ["reference.load"]
    assert doc.sidecar.reference is None and doc.history.labels == labels and not doc.dirty
    run(window, "reference.load")
    app.processEvents()
    placed = doc.sidecar.reference
    x, y, scale = ri.fit(64, 32, doc.heights.shape)
    assert placed == Placement(str(Path(path).resolve()), 64, 32, x, y, scale, 0.0, 0.5, False)
    assert doc.history.labels == (*labels, "Reference image")
    assert doc.sidecar_dirty and not doc.map_dirty
    assert "reference.show" not in names(window)           # the decoded image is shown as it is
    item = window.view.reference_item()
    assert item is not None and item.isVisible()
    raw, mtime = saved.read_bytes(), saved.stat().st_mtime_ns
    doc.save()
    assert saved.read_bytes() == raw and saved.stat().st_mtime_ns == mtime
    assert sidecar.read(sidecar.path_for(saved))[0].reference == placed
    assert doc.undo() and doc.sidecar.reference is None
    app.processEvents()
    assert window.view.reference_item() is None


def png_chunk(kind, body):
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def huge_png(path):
    """A PNG whose header claims 9000 x 9000 over one tiny data chunk."""
    header = png_chunk(b"IHDR", struct.pack(">IIBBBBB", 9000, 9000, 8, 6, 0, 0, 0))
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + header + png_chunk(b"IDAT", zlib.compress(b"\x00" * 16))
                           + png_chunk(b"IEND", b""))
    return str(path)


def truncated_png(path):
    full = Path(png(path, 64, 64)).read_bytes()
    Path(path).write_bytes(full[:len(full) // 2])
    return str(path)


def jpeg_named_png(path):
    image = QImage(16, 16, QImage.Format.Format_RGB32)
    image.fill(QColor(10, 200, 30))
    assert image.save(str(path), "JPG")
    return str(path)


def text_named_png(path):
    Path(path).write_text("not an image", encoding="utf-8")
    return str(path)


UNREADABLE = {
    "text": (text_named_png, "not a PNG"),
    "truncated": (truncated_png, "could not be decoded"),
    "jpeg": (jpeg_named_png, "not a PNG"),
    "huge": (huge_png, "8192 x 8192"),
}


@pytest.mark.parametrize("case", sorted(UNREADABLE))
def test_unreadable_files_refuse(window, app, tmp_path, monkeypatch, case):
    doc = window.document
    make, reason = UNREADABLE[case]
    path = make(tmp_path / "bad.png")
    if case == "huge":
        monkeypatch.setattr(QImageReader, "read", lambda *a: pytest.fail("the huge image was decoded"))
    before = state(doc)
    load(window, path)
    run(window, "reference.load")
    app.processEvents()
    assert state(doc) == before
    assert len(errors(window)) == 1 and reason in errors(window)[0] and "bad.png" in errors(window)[0]
    assert window.view.reference_item() is None


def test_missing_file_keeps_placement(window, app, tmp_path, saved, monkeypatch):
    path = png(tmp_path / "gone.png")
    placed = replace(PLACED, path=str(Path(path).resolve()))
    sidecar.write(sidecar.path_for(saved), Sidecar(reference=placed))
    Path(path).unlink()
    doc = open_in(window, app, saved)
    assert doc.sidecar.reference == placed
    run(window, "reference.show")
    app.processEvents()
    assert errors(window) == ["Reference image gone.png not found; its placement is kept"]
    assert window.view.reference_item() is None and doc.sidecar.reference == placed and not doc.dirty
    monkeypatch.setattr(window, "ask_reference", lambda placement: (100.0, 200.0, 2.0, 0.0, 40), raising=False)
    assert window.command_dispatcher.dispatch("reference.place")
    assert (doc.sidecar.reference.x, doc.sidecar.reference.opacity) == (100.0, 0.4)
    app.processEvents()
    assert "reference.show" not in names(window)            # a known-missing file is not read again
    assert len(errors(window)) == 1


def test_size_change_is_stretched_to_the_record(window, app, tmp_path):
    path = png(tmp_path / "ref.png", 32, 32)
    placed = replace(PLACED, path=str(Path(path).resolve()))
    place_record(window, app, placed)
    run(window, "reference.show")
    app.processEvents()
    item = window.view.reference_item()
    assert item is not None and item.isVisible()
    np.testing.assert_allclose(scene_corners(item), expected_corners(placed), atol=1e-6)
    assert any("stretched" in text for _level, text in window.found)


# -- the place dialog ------------------------------------------------------------------------

BOX_TEXTS = {"x_box": ("1000001", "-", "1e"), "y_box": ("-1000001", "-", "."),
             "scale_box": ("0", "1000.5", "-1"), "rotation_box": ("361", "-", "1e"),
             "opacity_box": ("101", "-1", "-")}
FINISHES = ("ok", "focus", "enter")


def run_place(window, monkeypatch, act, how):
    from tededit.ui import view_dialogs
    seen = []

    def exec_(dialog):
        dialog.show()
        try:
            box = act(dialog)
            seen.append(finish(dialog, box, how))
            return dialog.result()
        finally:
            dialog.close()
    monkeypatch.setattr(view_dialogs.ReferenceDialog, "exec", exec_)
    window.command_dispatcher.dispatch("reference.place")
    assert len(seen) == 1
    return seen[0]


@pytest.mark.parametrize("how", FINISHES)
def test_place_dialog_follows_numberbox(window, app, monkeypatch, how):
    placed = replace(PLACED, x=333.3, y=-12.345678)       # numbers binary32 cannot hold exactly
    place_record(window, app, placed)
    doc = window.document
    for name, texts in BOX_TEXTS.items():
        for text in texts:
            before = state(doc)

            def act(dialog, name=name, text=text):
                box = getattr(dialog, name)
                edit = box.lineEdit()
                QTest.keyClick(edit, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
                QTest.keyClick(edit, Qt.Key.Key_Delete)
                replace_text(box, text)
                assert edit.text() == text
                return box
            assert run_place(window, monkeypatch, act, how) is False, (name, text)
            assert state(doc) == before, (name, text)
    labels = doc.history.labels
    old = QLocale()
    QLocale.setDefault(QLocale(QLocale.Language.German))
    try:
        def act(dialog):
            replace_text(dialog.scale_box, "2.5")
            return dialog.scale_box
        assert run_place(window, monkeypatch, act, how) is True
    finally:
        QLocale.setDefault(old)
    assert doc.sidecar.reference == replace(placed, scale=2.5)      # untouched boxes keep their numbers
    assert doc.history.labels == (*labels, "Reference image")


def test_locked_refuses_edits(window, app, monkeypatch):
    place_record(window, app, replace(PLACED, locked=True))
    doc = window.document
    monkeypatch.setattr(window, "ask_reference", lambda placement: pytest.fail("the dialog opened"), raising=False)
    before = state(doc)
    for command in ("reference.place", "reference.fit", "reference.remove", "reference.load"):
        assert not window.command_actions[command].isEnabled(), command
        assert window.command_dispatcher.dispatch(command) is False
        assert errors(window)[-1] == LOCKED, command
        assert state(doc) == before
    assert window.command_actions["reference.lock"].isChecked()
    labels = doc.history.labels
    assert window.command_dispatcher.dispatch("reference.lock")
    assert doc.sidecar.reference == PLACED and doc.history.labels == (*labels, "Reference image")
    assert not window.command_actions["reference.lock"].isChecked()


def no_dialogs(window, monkeypatch):
    """A command that gets past its refusal fails at once, never waits on a dialog."""
    window.controllers.prompts.choose_open = lambda *args: "unexpected.png"
    monkeypatch.setattr(window, "ask_reference", lambda placement: (1.0, 1.0, 1.0, 0.0, 50), raising=False)


def test_unreadable_section_refuses_every_command(window, app, saved, monkeypatch):
    raw = {**ri.placement_to_json(PLACED), "format": 2}
    sidecar.path_for(saved).write_text(json.dumps({"format": 1, "protect": [], "reference": raw}), encoding="utf-8")
    doc = open_in(window, app, saved)
    no_dialogs(window, monkeypatch)
    assert sidecar.section_unreadable(doc.sidecar, "reference")
    for command in COMMANDS:
        assert window.command_dispatcher.dispatch(command) is False
        assert errors(window)[-1] == ri.REFERENCE_UNREADABLE, command
    region = ProtectRegion("Region 1", ((40.0, 40.0), (100.0, 40.0), (100.0, 100.0)))
    assert doc.set_sidecar(replace(doc.sidecar, protect=(region,)), label="Protect region")
    doc.save()
    written = json.loads(sidecar.path_for(saved).read_text(encoding="utf-8"))
    assert written["reference"] == raw and written["protect"][0]["name"] == "Region 1"


# -- showing ---------------------------------------------------------------------------------

def test_2d_item_placement_and_opacity(window, app, tmp_path):
    path = png(tmp_path / "ref.png")
    load(window, path)
    run(window, "reference.load")
    doc = window.document
    placed = replace(doc.sidecar.reference, rotation=30.0, opacity=0.25, x=300.0)
    place_record(window, app, placed)
    item = window.view.reference_item()
    np.testing.assert_allclose(scene_corners(item), expected_corners(placed), atol=1e-6)
    assert item.opacity() == pytest.approx(0.25) and item.zValue() == pytest.approx(0.4)
    assert item.acceptedMouseButtons() == Qt.MouseButton.NoButton
    before = state(doc)
    assert window.controllers.view.set("reference_visible", False)
    app.processEvents()
    assert window.view.reference_item() is None or not window.view.reference_item().isVisible()
    assert window.controllers.view.set("reference_visible", True)
    app.processEvents()
    assert window.view.reference_item().isVisible() and state(doc) == before


def test_stale_decode_dropped(window, app, tmp_path, make_window, flat_map):
    doc = window.document
    first, second = png(tmp_path / "a.png"), png(tmp_path / "b.png", 32, 32)
    load(window, first)
    load(window, second)
    run(window, "reference.load")            # the first: superseded
    assert doc.sidecar.reference is None and errors(window) == []
    run(window, "reference.load")
    assert doc.sidecar.reference.path == str(Path(second).resolve())
    # A map replaced before delivery drops it silently.
    load(window, first)
    other = MapDocument.from_bytes(flat_map.original_bytes, tmp_path / "other.ted")
    window.show_document(other)
    app.processEvents()
    run(window, "reference.load")
    assert other.sidecar.reference is None and not other.dirty and errors(window) == []
    # The latest failure reports; an older one is silent.
    bad1, bad2 = tmp_path / "bad1.png", tmp_path / "bad2.png"
    bad1.write_text("x", encoding="utf-8")
    bad2.write_text("y", encoding="utf-8")
    load(window, bad1)
    load(window, bad2)
    run(window, "reference.load")
    assert errors(window) == []
    run(window, "reference.load")
    assert len(errors(window)) == 1 and "bad2.png" in errors(window)[0]


def test_load_delivered_inside_a_stroke_refuses(window, app, tmp_path):
    doc = window.document
    load(window, png(tmp_path / "ref.png"))
    doc.begin_stroke("Raise")
    try:
        before = doc.sidecar
        run(window, "reference.load")
        assert doc.sidecar == before and doc.sidecar.reference is None
        assert errors(window) == ["Finish the stroke first, then load the reference image again"]
    finally:
        doc.end_stroke()
    assert doc.sidecar.reference is None and doc.history.labels == ()


def test_space_map_refuses(make_window, app, monkeypatch):
    window = make_window()
    window.show_document(object_map("space"))
    app.processEvents()
    no_dialogs(window, monkeypatch)
    found = []
    window.controllers.reference.status.connect(lambda level, text: found.append(text))
    for command in COMMANDS:
        assert window.command_dispatcher.dispatch(command) is False
    assert found and all(text == "The reference image needs a land map" for text in found)


def test_3d_drape_rebuilt_at_idle(shape_window, app, tmp_path, monkeypatch):
    window = shape_window
    jobs = []
    monkeypatch.setattr(window, "run_background", lambda name, operation, deliver: jobs.append(
        (name, operation, deliver)) or name)
    window.jobs = jobs
    calls, pushed = [], []
    original = ri.drape
    monkeypatch.setattr(ri, "drape", lambda *a, **k: calls.append(1) or original(*a, **k))
    view = window.terrain_view
    monkeypatch.setattr(view, "set_reference", lambda *args: pushed.append(args))
    path = png(tmp_path / "ref.png")
    placed = replace(PLACED, path=str(Path(path).resolve()))
    place_record(window, app, placed)
    run(window, "reference.show")
    app.processEvents()
    assert len(calls) == 1 and pushed and pushed[-1][0] is not None
    rgba, vertices, quads, opacity = pushed[-1]
    assert rgba.shape == (32, 64, 4) and opacity == 0.5 and len(quads) and quads.shape[1] == 4
    calls.clear(); pushed.clear()
    use(window, "Raise")
    window.controllers.height.set("strength", 5.0)
    view.setFocus()
    QTest.mousePress(view, Qt.LeftButton, Qt.NoModifier, pixel(window, 320.0, 320.0))
    for x in (330.0, 340.0):
        QTest.mouseMove(view, pixel(window, x, 320.0))
        assert calls == []
    QTest.mouseRelease(view, Qt.LeftButton, Qt.NoModifier, pixel(window, 340.0, 320.0))
    assert calls == []
    app.processEvents()
    assert len(calls) == 1 and len(pushed) == 1
    doc = window.document
    expected, _ = original(doc.heights.astype(np.float64) * doc.height_scale, placed)
    np.testing.assert_allclose(pushed[0][1], expected, atol=1e-3)
    assert window.controllers.view.set("reference_visible", False)
    app.processEvents()
    assert pushed[-1][0] is None


def test_3d_drape_waits_out_a_stroke_opened_before_idle(shape_window, app, tmp_path, monkeypatch):
    window = shape_window
    jobs = []
    monkeypatch.setattr(window, "run_background", lambda name, operation, deliver: jobs.append(
        (name, operation, deliver)) or name)
    window.jobs = jobs
    calls = []
    original = ri.drape
    monkeypatch.setattr(ri, "drape", lambda *a, **k: calls.append(1) or original(*a, **k))
    monkeypatch.setattr(window.terrain_view, "set_reference", lambda *args: None)
    path = png(tmp_path / "ref.png")
    place_record(window, app, replace(PLACED, path=str(Path(path).resolve())))
    calls.clear()
    run(window, "reference.show")            # schedules the drape, not yet run
    doc = window.document
    doc.begin_stroke("Raise")
    app.processEvents()
    assert calls == []
    assert doc.end_stroke() is False         # a stroke that changed nothing sends no change
    app.processEvents()                      # every stroke close resumes the deferred rebuild
    assert len(calls) == 1


def test_d3d_scene_drapes_a_clamped_texture(monkeypatch):
    from test_d3d_overlays import CAMERA, overlay_scene
    from tededit.d3d import overlay_scene as scene_module
    from tededit.d3d import overlays
    from tededit.d3d.renderer import TOPOLOGY_TRIANGLES
    scene, renderer, _ = overlay_scene(monkeypatch)
    rgba = np.full((32, 64, 4), 255, np.uint8)
    vertices, quads = ri.drape(np.zeros((40, 40)), PLACED)
    scene.set_reference((rgba, vertices, quads, 0.5))
    scene.sync(CAMERA, 640, 480)
    draw, = scene.reference_draws
    assert draw[8] == TOPOLOGY_TRIANGLES and draw[5] == scene_module.PRESET_REFERENCE
    assert draw[3] == 2 * len(quads)
    # Split along the terrain chunks' diagonal.
    _, _, uploaded = renderer.prim_meshes[draw[1]]
    np.testing.assert_array_equal(np.asarray(uploaded).reshape(-1), terrain_surface.D3D.triangles(quads))
    data = renderer.texture_data[draw[7]]
    width, height = struct.unpack("<HH", data[12:16])
    assert (width, height) == (128, 64) and data[17] == 0x28           # padded, top-origin BGRA
    prim, _, _ = renderer.prim_meshes[draw[1]]
    assert set(prim["colour"].tolist()) == {(128 << 24) | 0xFFFFFF}
    _, (su, ou, sv, ov) = ri.padded(rgba)
    np.testing.assert_allclose(prim["uv"][:, 0], ou + su * vertices[:, 3], atol=1e-6)
    states = overlays.reference_states(scene.lighting)
    assert (2, 0, 1, 3) in states and (2, 0, 2, 3) in states            # CLAMP: outside samples clear
    released = []
    monkeypatch.setattr(renderer, "release_texture", released.append, raising=False)
    scene.set_reference(None)
    scene.sync(CAMERA, 640, 480)
    assert scene.reference_draws == [] and released == [draw[7]]


def test_d3d_scene_keeps_the_texture_across_a_new_drape(monkeypatch):
    """Review (Important): a height edit gives a new drape of the same
    picture; only the prim is rebuilt, the texture is not uploaded again.
    A new picture replaces the texture and releases the old one."""
    from test_d3d_overlays import CAMERA, overlay_scene
    scene, renderer, _ = overlay_scene(monkeypatch)
    loads, released = [], []
    load = renderer.load_texture
    monkeypatch.setattr(renderer, "load_texture", lambda data: loads.append(load(data)) or loads[-1], raising=False)
    monkeypatch.setattr(renderer, "release_texture", released.append, raising=False)
    rgba = np.full((32, 64, 4), 255, np.uint8)
    vertices, quads = ri.drape(np.zeros((40, 40)), PLACED)
    scene.set_reference((rgba, vertices, quads, 0.5))
    scene.sync(CAMERA, 640, 480)
    first, = scene.reference_draws
    uploads = len(loads)                                    # the scene's other textures included
    raised, _ = ri.drape(np.ones((40, 40)), PLACED)
    scene.set_reference((rgba, raised, quads, 0.25))       # an edit: same picture, new drape and opacity
    scene.sync(CAMERA, 640, 480)
    second, = scene.reference_draws
    assert len(loads) == uploads and released == [] and second[7] == first[7]
    prim, _, _ = renderer.prim_meshes[second[1]]
    np.testing.assert_allclose(prim["position"][:, 2], raised[:, 2])
    assert set(prim["colour"].tolist()) == {(64 << 24) | 0xFFFFFF}
    scene.set_reference((rgba.copy(), raised, quads, 0.25))   # a new picture
    scene.sync(CAMERA, 640, 480)
    third, = scene.reference_draws
    assert len(loads) == uploads + 1 and released == [first[7]] and third[7] != first[7]
    scene.set_reference(None)
    scene.sync(CAMERA, 640, 480)
    assert scene.reference_draws == [] and released == [first[7], third[7]]


def test_gl_view_takes_the_reference():
    from tededit.ui.terrain3d import Terrain3DView
    gl = Terrain3DView()
    try:
        rgba = np.zeros((4, 4, 4), np.uint8)
        vertices, quads = ri.drape(np.zeros((40, 40)), PLACED)
        gl.set_reference(rgba, vertices, quads, 0.5)
        assert gl.reference_triangle_count() == 2 * len(quads)
        # Split along build_mesh's diagonal.
        np.testing.assert_array_equal(gl._reference[2], terrain_surface.GL.triangles(quads))
        gl.set_reference(None, None, None, 0.0)
        assert gl.reference_triangle_count() == 0
    finally:
        gl.deleteLater()


def test_document_transforms_move_the_reference(transform_map):
    """Shift and Rotate move a placement with no regions or paths beside it
    (the document's sidecar-transform guard), in the map's one entry."""
    doc, _raw = transform_map
    placed = replace(PLACED, x=100.0, y=60.0)
    doc.set_sidecar(Sidecar(reference=placed), label="Reference image")
    labels = doc.history.labels
    assert doc.shift_map(2, 0, confirm=lambda n: True)
    assert doc.sidecar.reference == replace(placed, x=140.0)
    assert doc.history.labels == (*labels, "Shift map")
    assert doc.undo() and doc.sidecar.reference == placed
    assert doc.rotate_map(180, confirm=lambda n: True)
    # The kernel rotates about n * 10 = 140 for 14 vertices.
    assert (doc.sidecar.reference.x, doc.sidecar.reference.y) == pytest.approx((180.0, 220.0))
    assert doc.sidecar.reference.rotation == pytest.approx(PLACED.rotation + 180.0)
    assert doc.undo() and doc.sidecar.reference == placed


def test_decoded_copies_own_their_pixels(app, tmp_path):
    """Both decoded copies outlive the QImages they were read from (a native
    run crashed in the D3D upload: a 3D copy scaled from an image wider than
    the texture viewed a freed buffer)."""
    import gc
    from tededit.controllers.reference import decode
    width = ri.TEXTURE_MAX_SIDE + 50                    # the 3D copy is a scaled, temporary QImage
    image = QImage(width, 6, QImage.Format.Format_RGBA8888)
    image.fill(QColor(10, 200, 30, 255))
    path = tmp_path / "wide.png"
    assert image.save(str(path), "PNG")
    decoded = decode(path)
    gc.collect()
    assert decoded.rgba_3d.flags["OWNDATA"] or decoded.rgba_3d.base is None or \
        isinstance(decoded.rgba_3d.base, np.ndarray) and decoded.rgba_3d.base.flags["OWNDATA"]
    scratch = [QImage(width, 6, QImage.Format.Format_RGBA8888) for _ in range(8)]
    for other in scratch:
        other.fill(QColor(250, 0, 250, 0))                 # reuse any freed buffer
    assert decoded.rgba_3d.shape[1] == ri.TEXTURE_MAX_SIDE - 2
    assert (decoded.rgba_3d[..., :3] == (10, 200, 30)).all() and (decoded.rgba_3d[..., 3] == 255).all()
