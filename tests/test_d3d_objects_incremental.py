"""ObjectScene patches its flat draw arrays on object edits (moves, adds,
deletes) instead of rebuilding them: the draws match a full rebuild's, and
only the changed objects' rows are built."""

from dataclasses import replace

import numpy as np
import pytest

from tededit.d3d import objects_scene as scene_module
from tededit.d3d.terrain_lighting import terrain_lighting
from test_d3d_objects import FixedCloudRenderer, assets_for, camera, library, obj, objects_model

NAMES = ("HOUSE", "PAD", "PLAIN", "GROVE", "BROKEN")


def placed(n=10, moved=()):
    """``n`` objects on a line; ``moved`` ids sit 40 units further along y."""
    kinds = ("HOUSE", "PAD", "GROVE", "PLAIN")
    return [obj(oid, kinds[oid % len(kinds)], position=(60. + 12 * oid, 200. + (40. if oid in moved else 0.), 5.),
                rotation=(0., 0., 15. * oid), owner=oid % 2) for oid in range(1, n + 1)]


def scene_for(objects, assets):
    renderer = FixedCloudRenderer()
    scene = scene_module.ObjectScene(renderer, library())
    scene.set_model(objects_model(objects))
    scene.set_document(None)
    scene.set_lighting(terrain_lighting(None))
    scene.set_assets(assets)
    return scene, renderer


def drawn(scene, renderer):
    """The frame's draw lists with handles replaced by what they hold: the
    effect and mesh by their source, a block by its values, a fixed-function
    preset by its states and world matrix."""
    def content(d):
        effect, mesh, *rest = d
        block, preset = rest[2], rest[3]
        if block >= 0:
            values = renderer.blocks[block][1]
            block = tuple(sorted((k, np.asarray(v).tobytes()) for k, v in values.items()))
        if preset >= scene_module.OBJECT_FF_PRESET:
            quads = renderer.presets[preset]
            world = next(v for kind, _, state, v in quads
                         if kind == scene_module.STATE_TRANSFORM and state == scene_module.D3DTS_WORLD)
            preset = (tuple(q for q in quads if q[2] != scene_module.D3DTS_WORLD or q[0] != scene_module.STATE_TRANSFORM),
                      renderer.transforms[world].tobytes())
        vertices = renderer.meshes[mesh][0]
        return (renderer.effects[effect], vertices.tobytes(), rest[0], rest[1], block, preset, *rest[4:])
    return [[content(d) for d in group] for group in scene._lists]


def flat_state(flat):
    """The flat arrays a frame reads, layouts by value."""
    out = {name: getattr(flat, name).tolist() for name in scene_module._Flat._DRAW_ARRAYS
           if name not in ("selected", "distance")}
    out["times"] = [repr(t) for t in out["times"]]      # unrecorded: nan
    # Fixed-function slots only name presets: which draws have one, each its own.
    slots = flat.fixed_slots[flat.fixed_slots >= 0]
    assert len(set(slots.tolist())) == len(slots)
    out["fixed_slots"] = (flat.fixed_slots >= 0).tolist()
    out.update({name: getattr(flat, name).tolist() for name in scene_module._Flat._OBJECT_ARRAYS})
    out["collisions"] = [repr(row) for row in out["collisions"]]      # no collision mesh: nan
    out["object_rows"] = flat.object_rows.tolist()
    out["keys"] = list(flat.keys)
    out["layouts"] = [flat.layouts[i] for i in flat.layout_rows.tolist()]
    out["overrides"] = [None if o is None else o.tobytes() for o in flat.overrides]
    out["records"] = [None if r is None else tuple(map(str, r)) for r in flat.records]
    return out


@pytest.fixture(scope="module")
def assets():
    return assets_for(names=NAMES)


def edits():
    """Moves (first, middle, last), deletes, adds, a re-add and a delete-all."""
    base = placed()
    by_id = {o.objectid: o for o in base}
    yield base
    yield placed(moved={5})
    yield placed(moved={5, 1})
    yield placed(moved={1, 10})
    yield [o for o in placed(moved={1, 10}) if o.objectid not in (3, 7)]
    yield [o for o in placed(moved={1, 10}) if o.objectid != 7] + [obj(11, "GROVE", position=(90., 180., 0.))]
    yield [o for o in placed(12, moved={2}) if o.objectid != 4] + [replace(by_id[4], owner=1)]
    yield [o for o in placed(12, moved={2}) if o.objectid > 6]
    yield []
    yield placed(4)


def test_position_preview_patches_only_changed_objects(assets, monkeypatch):
    scene, renderer = scene_for(placed(), assets)
    model = scene._model
    scene.sync(camera(), 800, 600, budget=None)
    original = scene._flat_of
    built = []
    def flat_of(ids):
        ids = tuple(ids); built.append(ids)
        return original(ids)
    monkeypatch.setattr(scene, "_flat_of", flat_of)
    for positions in ({2: (100., 300., 5.)}, {2: (120., 300., 5.)}, {}):
        scene.set_position_preview(positions)
        scene.sync(camera(), 800, 600, budget=None)
        assert built[-1] == (2,)
        assert scene._model is model and model.objects == tuple(placed())
    assert len(built) == 3


@pytest.mark.parametrize("limit", [None, 3])
def test_patched_draws_match_a_full_rebuild(assets, limit, monkeypatch):
    if limit is not None:
        # More fixed-function draws than slots: the first ones in order get them.
        monkeypatch.setattr(scene_module, "OBJECT_FF_LIMIT", limit)
    patches = []
    original = scene_module._Flat.patched
    monkeypatch.setattr(scene_module._Flat, "patched",
                        lambda self, changed, extra: patches.append(set(changed)) or original(self, changed, extra))
    cams = [camera(), replace(camera(), distance=400.), replace(camera(), yaw_deg=60, distance=150.)]
    patched, patched_renderer = scene_for(placed(), assets)
    full, full_renderer = scene_for(placed(), assets)
    for step, objects in enumerate(edits()):
        for scene in (patched, full):
            scene.set_model(objects_model(objects))
        full._invalidate()                  # the reference rebuilds every time
        for cam in cams[step % 3:] + cams[:step % 3]:
            patched.sync(cam, 640, 480, float(step), budget=None)
            full.sync(cam, 640, 480, float(step), budget=None)
            assert drawn(patched, patched_renderer) == drawn(full, full_renderer), step
            # The arrays themselves: as this scene's own rebuild would give them.
            if patched._flat is not None:
                assert flat_state(patched._flat) == flat_state(patched._flat_of(patched._draws)), step
        assert patched._lod_state == full._lod_state
        assert patched.status == full.status
    # Every edit after the first frame was a patch of the objects it changed
    # (the reference never patched). An empty map draws nothing, so its
    # deletes join the next patch.
    assert patches == [{5}, {1}, {5, 10}, {3, 7}, {3, 11}, {1, 2, 4, 7, 10, 11, 12}, set(range(1, 7)),
                       set(range(1, 5)) | set(range(7, 13))]


def test_an_object_move_builds_only_its_own_rows(assets, monkeypatch):
    scene, renderer = scene_for(placed(), assets)
    scene.sync(camera(), 640, 480, budget=None)
    total = len(scene._flat.keys)
    built = []
    original = scene_module._Flat.__init__

    def counted(self, entries):
        built.append(len(entries))
        original(self, entries)
    monkeypatch.setattr(scene_module._Flat, "__init__", counted)
    presets = []
    set_state_preset = renderer.set_state_preset
    renderer.set_state_preset = lambda preset, quads: (presets.append(preset), set_state_preset(preset, quads))
    scene.set_model(objects_model(placed(moved={5})))
    scene.sync(camera(), 640, 480, budget=None)
    own = sum(1 for key in scene._flat.keys if key[0] == 5)
    assert built == [own] and 0 < own < total
    # Only the moved object's fixed-function presets are set again.
    fixed = [p for p in presets if p >= scene_module.OBJECT_FF_PRESET]
    assert 0 < len(fixed) <= sum(1 for key, f in zip(scene._flat.keys, scene._flat.fixed) if key[0] == 5 and f)
    # Deleting an object builds nothing; a new material rebuilds everything.
    built.clear()
    scene.set_model(objects_model([o for o in placed(moved={5}) if o.objectid != 2]))
    scene.sync(camera(), 640, 480, budget=None)
    assert built == [0]
    scene.reload_effect("MeshGloss.fx")
    built.clear()
    scene.sync(camera(), 640, 480, budget=None)
    assert built == [len(scene._flat.keys)]


def test_another_document_rebuilds_the_flat_arrays(assets):
    scene, _ = scene_for(placed(), assets)
    scene.sync(camera(), 640, 480, budget=None)
    scene.set_model(objects_model(placed(moved={3})))
    scene.set_document(object())
    assert scene._patch_base is None and scene._flat is None
    scene.sync(camera(), 640, 480, budget=None)
    assert flat_state(scene._flat) == flat_state(scene._flat_of(scene._draws))
