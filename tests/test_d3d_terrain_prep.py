"""The first frame's terrain inputs (editor normals, every chunk's passes)
come from caches a background task fills while the map is being shown;
the frame built from them is the frame built without them."""

import numpy as np
from types import SimpleNamespace

from tededit.d3d import prims, terrain_passes
from tededit.d3d.camera import EditorCamera
from tededit.d3d.scene import TerrainScene, prepare_terrain
from tededit.d3d.terrain_passes import chunk_pass_table, chunk_passes, chunk_counts
from tededit.features import TrackInfo
from test_d3d_prims import _kernel, track
from test_d3d_scene import FakeRenderer
from test_ui_smoke import synthetic_model


def larger_model():
    model = synthetic_model()
    rows, cols = 67, 98   # three by four chunks, the last ones partial
    heights = (np.arange(rows * cols, dtype=np.float32).reshape(rows, cols) % 37) * 3
    layers = ((np.arange(rows)[:, None] // 9 + np.arange(cols)[None, :] // 13) % 5).astype(np.uint8)
    return SimpleNamespace(heights=heights, layers=layers, layer_names=model.layer_names, tracks=())


def same_pass(a, b):
    return (a.cx, a.cy, a.slot) == (b.cx, b.cy, b.slot) and np.array_equal(a.alpha, b.alpha) \
        and np.array_equal(a.indices, b.indices) and np.array_equal(a.blendTexScale, b.blendTexScale) \
        and np.array_equal(a.blendTexOffset, b.blendTexOffset)


def test_the_pass_table_is_every_chunks_passes_and_is_kept(monkeypatch):
    monkeypatch.setattr(terrain_passes, "_PASS_TABLE_CACHE", [])
    terrain_passes.PASS_TABLE_STATS["built"] = 0
    model = larger_model()
    table = chunk_pass_table(model.layers, hidden_slots=[2], hard_slots=(4,))
    ny, nx = chunk_counts(model.layers.shape)
    assert list(table) == [(cx, cy) for cy in range(ny) for cx in range(nx)]
    for (cx, cy), passes in table.items():
        direct = list(chunk_passes(model.layers, cx, cy, {2}, {4}))
        assert len(passes) == len(direct) and all(same_pass(a, b) for a, b in zip(passes, direct))
    assert terrain_passes.PASS_TABLE_STATS["built"] == 1
    assert chunk_pass_table(model.layers.copy(), [2], [4]) is table   # equal bytes, other sets order
    assert chunk_pass_table(model.layers, (), ()) is not table            # other hole/hard sets
    assert terrain_passes.PASS_TABLE_STATS["built"] == 2
    edited = model.layers.copy()
    edited[5, 5] = 3
    chunk_pass_table(edited)
    assert chunk_pass_table(model.layers, [2], [4]) is not table         # two entries kept
    assert terrain_passes.PASS_TABLE_STATS["built"] == 4
    # The chunk grid is the heights': a slot grid smaller than it (as some
    # fixtures have) still gets every chunk's passes, and its own entry.
    small = model.layers[:40, :40]
    wide = chunk_pass_table(small, grid_shape=model.layers.shape)
    assert list(wide) == list(table)
    for (cx, cy), passes in wide.items():
        direct = list(chunk_passes(small, cx, cy))
        assert len(passes) == len(direct) and all(same_pass(a, b) for a, b in zip(passes, direct))
    assert chunk_pass_table(small) is not wide and len(chunk_pass_table(small)) < len(wide)


def build_scene(model, document=None):
    renderer = FakeRenderer()
    library = SimpleNamespace(data=b"effect")
    library.resolve = lambda name: SimpleNamespace(data=library.data)
    scene = TerrainScene(renderer, library)
    scene.set_model(model)
    scene.set_document(document)
    scene.set_texture_bytes({1: b"raw texture"})
    scene.sync(EditorCamera((50, 60, 7), 34, 70, 460), 640, 480)
    return renderer, scene


def test_prepare_terrain_fills_what_the_first_frame_reads(monkeypatch):
    monkeypatch.setattr(terrain_passes, "_PASS_TABLE_CACHE", [])
    monkeypatch.setattr(terrain_passes, "_NORMALS_CACHE", [])
    stats = terrain_passes.PASS_TABLE_STATS, terrain_passes.NORMALS_STATS
    model = larger_model()
    renderer, cold = build_scene(model)
    cold_counts = (stats[0]["built"], stats[1]["full"])
    monkeypatch.setattr(terrain_passes, "_PASS_TABLE_CACHE", [])
    monkeypatch.setattr(terrain_passes, "_NORMALS_CACHE", [])
    prepare_terrain(model, None)
    prepared_counts = (stats[0]["built"], stats[1]["full"])
    assert prepared_counts == (cold_counts[0] + 1, cold_counts[1] + 1)
    warm_renderer, warm = build_scene(model)
    # The frame computed neither the table nor the normals again.
    assert (stats[0]["built"], stats[1]["full"]) == prepared_counts
    # And it is the same frame: the same meshes, blend textures, blocks and draws.
    assert len(warm_renderer.alpha_data) == len(renderer.alpha_data) > 1
    for (_, a), (_, b) in zip(sorted(warm_renderer.alpha_data.items()), sorted(renderer.alpha_data.items())):
        assert np.array_equal(a, b)
    for (_, a), (_, b) in zip(sorted(warm_renderer.mesh_data.items()), sorted(renderer.mesh_data.items())):
        assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert list(warm_renderer.block_values) == list(renderer.block_values)
    for block, values in warm_renderer.block_values.items():
        other = renderer.block_values[block]
        assert list(values) == list(other)
        assert all(np.array_equal(np.asarray(values[k]), np.asarray(other[k])) for k in values)
    assert warm.draws == cold.draws and warm.chunk_meshes == cold.chunk_meshes
    assert all(same_pass(a[2], b[2]) for a, b in zip(warm.pass_inputs, cold.pass_inputs))
    # A model without terrain needs nothing.
    prepare_terrain(SimpleNamespace(heights=None, layers=None, layer_names=()), None)
    prepare_terrain(None, None)


def test_prepare_terrain_samples_every_track_for_the_first_frame(monkeypatch):
    _kernel()
    prims._cached_samples.cache_clear()
    sampled: list[TrackInfo] = []
    original = prims._track_samples
    monkeypatch.setattr(prims, "_track_samples", lambda item: sampled.append(item) or original(item))
    model = larger_model()
    model.tracks = (track(),)
    prepare_terrain(model, None)
    assert sampled == [track()]
    prims.track_samples(track())     # the first frame's call reads the cache
    assert sampled == [track()]
