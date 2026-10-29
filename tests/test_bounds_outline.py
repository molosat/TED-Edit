"""The 3D playable-bounds outline follows the settings preview: a playable
bounds field edit, Undo, Redo, Save and Undo after Save each redraw it."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from tededit import kernel
from tededit.controllers import Controllers
from tededit.d3d import overlay_scene as scene_module
from tededit.d3d import overlays as ov
from tededit.d3d.camera import EditorCamera
from tededit.document import MapDocument
from tededit.session import Session
from test_d3d_overlays import OverlayRenderer
from test_settings import settings_map  # noqa: F401
from editing_helpers import app, event_pixel, TerrainPickingD3DView  # noqa: F401
from test_d3d_view_lifecycle import fake  # noqa: F401

sys.path.insert(0, str(kernel.locate_kernel() / "tests"))
import ted_fixtures as fx  # noqa: E402

CAMERA = EditorCamera((200, 200, 0), 34, 70, 460)


def outline_scene(document):
    library = SimpleNamespace(resolve=lambda name: SimpleNamespace(data=b"effect"))
    renderer = OverlayRenderer()
    scene = scene_module.OverlayScene(renderer, library)
    scene.set_model(document.to_model())
    scene.set_document(document)
    return scene, renderer


def drawn(scene, renderer, document, new_model):
    """The boundary line positions the scene draws; ``new_model`` passes the
    window's fresh model first (the window path), otherwise the scene keeps
    the model it has and must notice the settings change itself."""
    if new_model:
        scene.set_model(document.to_model())
    scene.sync(CAMERA, 640, 480)
    return [renderer.prim_meshes[draw[1]][0]["position"].tolist() for draw in scene.boundary_draws]


def expected(scene, kind, bounds):
    return [lines["position"].tolist()
            for lines in ov.boundary_lines(kind, bounds, scene._model.heights, scene._water())]


def walk(document, edit, bounds_before, bounds_after, kind, new_model):
    """Edit, Undo, Redo, Save, Undo: the outline after each step."""
    scene, renderer = outline_scene(document)
    assert drawn(scene, renderer, document, new_model) == expected(scene, kind, bounds_before)
    steps = (("edit", edit, bounds_after), ("undo", document.undo, bounds_before),
             ("redo", document.redo, bounds_after), ("save", document.save, bounds_after),
             ("undo after save", document.undo, bounds_before))
    for label, step, bounds in steps:
        result = step()
        assert result or label == "save", label
        assert drawn(scene, renderer, document, new_model) == expected(scene, kind, bounds), label


@pytest.mark.parametrize("new_model", [False, True], ids=["same-model", "new-model"])
def test_land_outline_follows_a_playable_bounds_edit(settings_map, new_model):  # noqa: F811
    doc, _raw = settings_map
    hub = Controllers(Session())
    hub.session.set_document("map", doc)
    before = {"playable": ((20.0, 20.0), (760.0, 560.0))}
    after = {"playable": ((-1.0, -2.0), (760.0, 560.0))}

    def edit():
        return hub.environment.commit_field("map.playable_min", None, (-1.0, -2.0, 0.0))
    walk(doc, edit, before, after, "land", new_model)


@pytest.mark.parametrize("new_model", [False, True], ids=["same-model", "new-model"])
def test_space_outline_follows_a_playable_bounds_edit(tmp_path, new_model):
    path = tmp_path / "space.ted"
    path.write_bytes(fx.space_map())
    doc = MapDocument(path)
    hub = Controllers(Session())
    hub.session.set_document("map", doc)
    extent = ((-5000.0, -5000.0), (5000.0, 5000.0))
    before = {"extent": extent, "playable": ((-4600.0, -4600.0), (4600.0, 4600.0))}
    after = {"extent": extent, "playable": ((-3070.0, -3130.0), (4600.0, 4600.0))}

    def edit():
        return hub.environment.commit_field("map.space_playable_min", None, (-3070.0, -3130.0, 0.0))
    walk(doc, edit, before, after, "space", new_model)


def test_map_bounds_is_read_once_per_settings_state(settings_map, monkeypatch):  # noqa: F811
    """Object edits reuse the bounds; a settings edit reads them again."""
    doc, _raw = settings_map
    bounds = doc.map_bounds()
    reads = []
    original = kernel.import_kernel_module
    monkeypatch.setattr(kernel, "import_kernel_module",
                        lambda name: (reads.append(name), original(name))[1])
    x, y, _z = doc.object(11).position
    assert doc.move_objects({11: (x + 20.0, y)})
    assert doc.map_bounds() == bounds and "ted_canvas" not in reads
    assert doc.set_field("map.playable_max", None, (700.0, 500.0, 0.0))
    # The write's own bounds gate reads its corners with the same strict
    # reader; the count is of the outline's reads after it.
    reads.clear()
    assert doc.map_bounds() == {"playable": ((20.0, 20.0), (700.0, 500.0))}
    assert doc.map_bounds() == {"playable": ((20.0, 20.0), (700.0, 500.0))}
    assert reads.count("ted_canvas") == 1
    # The playable rectangle the placement tools use is the outline's.
    assert doc.playable_bounds() == doc.map_bounds()["playable"]


def test_overlay_map_bounds_reads_the_document(settings_map):  # noqa: F811
    doc, _raw = settings_map
    assert doc.set_field("map.playable_max", None, (700.0, 500.0, 0.0))
    assert ov.map_bounds(doc) == {"playable": ((20.0, 20.0), (700.0, 500.0))}
    assert ov.map_bounds(None) is None


def test_a_colour_preview_keeps_the_outline_meshes(settings_map):  # noqa: F811
    """A live colour preview gives settings_revision a new overrides tuple on
    every access; the outline rebuilds only when its bounds or the water
    level it is draped at change."""
    doc, _raw = settings_map
    scene, renderer = outline_scene(doc)
    scene.sync(CAMERA, 640, 480)
    meshes = [draw[1] for draw in scene.boundary_draws]
    assert meshes
    for rgb in ((1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)):
        doc.colour_overrides["env.fog_color"] = rgb
        for _ in range(3):
            scene.sync(CAMERA, 640, 480)
    assert [draw[1] for draw in scene.boundary_draws] == meshes
    assert not [mesh for mesh in meshes if ("mesh", mesh) in renderer.released]
    # Another setting's edit moves the revision but not the outline's inputs.
    assert doc.set_field("camera.pitch", None, 40.0)
    scene.sync(CAMERA, 640, 480)
    assert [draw[1] for draw in scene.boundary_draws] == meshes
    assert not [mesh for mesh in meshes if ("mesh", mesh) in renderer.released]
    # A bounds edit under the preview still redraws the outline.
    assert doc.set_field("map.playable_min", None, (-1.0, -2.0, 0.0))
    assert drawn(scene, renderer, doc, False) == expected(
        scene, "land", {"playable": ((-1.0, -2.0), (760.0, 560.0))})
    assert all(("mesh", mesh) in renderer.released for mesh in meshes)


def test_a_colour_preview_keeps_the_settings_reads(settings_map, monkeypatch):  # noqa: F811
    """A live colour preview gives settings_revision a new overrides tuple on
    every access, but cannot change the bounds or the environments: the
    cached reads parse once while it is active."""
    from tededit import document as document_module
    doc, _raw = settings_map
    reads = []

    def counted(name, read):
        return lambda *args: (reads.append(name), read(*args))[1]
    monkeypatch.setattr(document_module, "_read_playable_bounds",
                        counted("playable", document_module._read_playable_bounds))
    monkeypatch.setattr(document_module, "_read_map_bounds", counted("map", document_module._read_map_bounds))
    monkeypatch.setattr(kernel, "env_count", counted("environments", kernel.env_count))
    for rgb in ((1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)):
        doc.colour_overrides["env.fog_color"] = rgb
        for _ in range(3):
            assert doc.playable_bounds() == ((20.0, 20.0), (760.0, 560.0))
            assert doc.map_bounds() == {"playable": ((20.0, 20.0), (760.0, 560.0))}
            # This fixture has no current-environment marker: the refusal is
            # cached with the revision as a value is.
            with pytest.raises(kernel.WriteRefusal):
                doc.environment_count()
    assert sorted(reads) == ["environments", "map", "playable"]
    # A settings edit under the preview still reads them again.
    assert doc.set_field("map.playable_min", None, (-1.0, -2.0, 0.0))
    assert doc.playable_bounds() == ((-1.0, -2.0), (760.0, 560.0))
    assert reads.count("playable") == 2


def space_document(tmp_path):
    """A space map whose playable rectangle (+-4600) is inset from its outer
    extent (+-5000)."""
    path = tmp_path / "space.ted"
    path.write_bytes(fx.space_map())
    return MapDocument(path)


def test_space_playable_bounds_read_the_space_playable_pair(tmp_path):
    """Space c:103 keeps the playable pair in minis 7/8 (4/5 are the outer
    extent, 6 is absent): playable_bounds reads it, as the outline does, and
    follows its edits, Undo, Redo and Save."""
    doc = space_document(tmp_path)
    old, new = ((-4600.0, -4600.0), (4600.0, 4600.0)), ((-4600.0, -4600.0), (4000.0, 4000.0))
    assert doc.playable_bounds() == old == doc.map_bounds()["playable"]
    assert doc.map_bounds()["extent"] == ((-5000.0, -5000.0), (5000.0, 5000.0))
    assert doc.set_field("map.space_playable_max", None, (4000.0, 4000.0, 0.0))
    assert doc.playable_bounds() == new == doc.map_bounds()["playable"]
    assert doc.undo() and doc.playable_bounds() == old
    assert doc.redo() and doc.playable_bounds() == new
    doc.save()
    assert doc.playable_bounds() == new
    assert doc.undo() and doc.playable_bounds() == old


@pytest.mark.parametrize("view_type", ["gl", "d3d"])
def test_3d_space_picking_clamps_to_the_playable_rectangle(app, fake, tmp_path, view_type):  # noqa: F811
    """Both 3D views pick the space ground plane only inside the playable
    rectangle, not the wider outer extent, and follow a bounds edit and its
    Undo when the window hands them the document again."""
    from PySide6.QtCore import QPointF
    from tededit.d3d.camera import for_document
    from tededit.ui.terrain3d import Terrain3DView
    doc = space_document(tmp_path)
    view = Terrain3DView() if view_type == "gl" else TerrainPickingD3DView()
    try:
        view.resize(800, 600)
        view.set_model(doc.to_model())
        view.set_document(doc)
        view.camera = for_document(EditorCamera((4500.0, 0.0, 0.0), 80, 0, 3000), doc)

        def picks(x):
            return view.pick_ground(QPointF(event_pixel(view, (x, 0.0, 0.0)))) is not None
        assert picks(4300.0) and not picks(4800.0)     # 4800 is inside the +-5000 extent
        assert doc.set_field("map.space_playable_max", None, (4000.0, 4000.0, 0.0))
        view.set_document(doc)                          # MainWindow._sync_terrain after a change
        assert not picks(4300.0) and picks(3900.0)
        assert doc.undo()
        view.set_document(doc)
        assert picks(4300.0) and not picks(4800.0)
    finally:
        view.cleanup(); view.deleteLater(); app.processEvents()
