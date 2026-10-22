"""The renderer's device-state shadows: an upload the device already holds
is skipped, and every event that changes the device state behind the
shadow (a release, a reload, a block, a recording) is honoured."""

from types import SimpleNamespace

import numpy as np
import pytest

from tededit.d3d import renderer as module
from tededit.d3d.binding import DrawListCache, ParameterShadow, TableShadow, float_token


def stub_renderer():
    """A Renderer on a stub DLL that records every native call."""
    renderer = module.Renderer.__new__(module.Renderer)
    renderer._closed = False
    import threading
    renderer._thread = threading.get_ident()
    calls = []

    def record(name, result=0):
        def call(*args):
            calls.append((name,) + tuple(a if isinstance(a, (int, bytes)) else "ptr" for a in args))
            return result
        return call

    effects = [1]

    def load_effect(data, size, err, errlen):
        effects[0] += 1
        calls.append(("tr_load_effect",))
        return effects[0]
    renderer._dll = SimpleNamespace(
        tr_set_matrix=record("tr_set_matrix"), tr_set_matrix_array=record("tr_set_matrix_array"),
        tr_set_vector=record("tr_set_vector"), tr_set_float_array=record("tr_set_float_array"),
        tr_set_texture=record("tr_set_texture"), tr_release_effect=record("tr_release_effect"),
        tr_release_texture=record("tr_release_texture"), tr_load_effect=load_effect,
        tr_begin_param_block=record("tr_begin_param_block"), tr_end_param_block=record("tr_end_param_block", 9),
        tr_set_values=record("tr_set_values"), tr_record_block=record("tr_record_block", 5),
        tr_set_render_state_preset=record("tr_set_render_state_preset"),
        tr_set_state_preset=record("tr_set_state_preset"),
        tr_set_texture_transform=record("tr_set_texture_transform"),
        tr_set_fixed_function=record("tr_set_fixed_function"),
        tr_render=record("tr_render"), tr_render_target=record("tr_render_target"),
        tr_last_error=lambda buffer, size: 0)
    return renderer, calls


def names(calls):
    return [call[0] for call in calls]


def test_parameter_shadow_forgets_by_effect_key_and_texture():
    shadow = ParameterShadow()
    shadow.set(1, "VIEW", b"a")
    shadow.set(1, "TEX", 7)
    shadow.set(2, "VIEW", b"a")
    assert shadow.holds(1, "VIEW", b"a") and not shadow.holds(1, "VIEW", b"b") and not shadow.holds(3, "VIEW", b"a")
    shadow.forget_keys(1, ("VIEW", "none"))
    assert not shadow.holds(1, "VIEW", b"a") and shadow.holds(2, "VIEW", b"a")
    shadow.forget_texture(7)
    assert not shadow.holds(1, "TEX", 7)
    shadow.forget_effect(2)
    assert not shadow.holds(2, "VIEW", b"a")
    tables = TableShadow()
    tables.set("preset", 3, b"x")
    assert tables.holds("preset", 3, b"x") and not tables.holds("transform", 3, b"x")


def test_float_token_needs_a_contiguous_float_array_of_the_shape():
    array = np.eye(4, dtype=np.float32)
    assert float_token(array, (4, 4)) == ("f", array.tobytes())
    assert float_token(array, None, 2) == ("f", array.tobytes())
    assert float_token(array, (4,)) is None and float_token(array, None, 1) is None
    assert float_token(array.astype(np.float64), (4, 4)) == ("d", array.astype(np.float64).tobytes())
    assert float_token(array.astype(np.float16), (4, 4)) is None
    assert float_token(array[:, ::2], (4, 2)) is None
    assert float_token([[1.] * 4] * 4, (4, 4)) is None


def test_a_float64_input_is_remembered_in_both_forms():
    renderer, calls = stub_renderer()
    view = np.eye(4)
    renderer.set_matrix(1, "VIEW", view)
    renderer.set_matrix(1, "VIEW", view.copy())                  # the float64 bytes match: no conversion
    renderer.set_matrix(1, "VIEW", view.astype(np.float32))      # the float32 value the device holds
    renderer.set_matrix(1, "VIEW", view)
    assert names(calls) == ["tr_set_matrix"]
    renderer.set_matrix(1, "VIEW", view * 2)
    renderer.set_matrix(1, "VIEW", view)
    assert names(calls) == ["tr_set_matrix"] * 3
    renderer.release_effect(1)
    renderer.set_matrix(1, "VIEW", view)
    assert names(calls) == ["tr_set_matrix"] * 3 + ["tr_release_effect", "tr_set_matrix"]


def test_repeated_values_are_uploaded_once_and_changes_always():
    renderer, calls = stub_renderer()
    view = np.eye(4, dtype=np.float32)
    renderer.set_matrix(1, "VIEW", view)
    renderer.set_matrix(1, "VIEW", view)
    renderer.set_matrix(1, "VIEW", view.tolist())        # the same value in another form
    renderer.set_matrix(1, "VIEW", np.asarray(view, dtype=np.float64))
    assert names(calls) == ["tr_set_matrix"]
    renderer.set_matrix(1, "VIEW", view * 2)
    renderer.set_matrix(2, "VIEW", view)                 # another effect holds its own value
    assert names(calls) == ["tr_set_matrix"] * 3
    renderer.set_vector(1, "EYE", (1, 2, 3, 1))
    renderer.set_vector(1, "EYE", np.array((1, 2, 3, 1), dtype=np.float32))
    renderer.set_float_array(1, "TIME", np.array((.5,), dtype=np.float32))
    renderer.set_float_array(1, "TIME", [.5])
    renderer.set_float_array(1, "TIME", [.6])
    renderer.set_matrix_array(1, "SPH", np.zeros((3, 4, 4), dtype=np.float32))
    renderer.set_matrix_array(1, "SPH", np.zeros((3, 4, 4), dtype=np.float32))
    renderer.set_texture(1, "TEX", 4)
    renderer.set_texture(1, "TEX", 4)
    renderer.set_texture(1, "TEX", 5)
    assert names(calls)[3:] == ["tr_set_vector", "tr_set_float_array", "tr_set_float_array", "tr_set_matrix_array",
                                "tr_set_texture", "tr_set_texture"]


def test_a_cached_value_still_validates_its_shape():
    renderer, calls = stub_renderer()
    renderer.set_matrix(1, "VIEW", np.eye(4, dtype=np.float32))
    with pytest.raises(ValueError):
        renderer.set_matrix(1, "VIEW", np.eye(4, dtype=np.float32).reshape(16))
    with pytest.raises(ValueError):
        renderer.set_matrix_array(1, "VIEW", np.eye(4, dtype=np.float32))
    with pytest.raises(ValueError):
        renderer.set_vector(1, "VIEW", np.full(4, np.nan, dtype=np.float32))


def test_release_reload_and_texture_release_forget_the_effect_state():
    renderer, calls = stub_renderer()
    view = np.eye(4, dtype=np.float32)
    renderer.set_matrix(2, "VIEW", view)
    renderer.set_texture(2, "TEX", 4)
    renderer.release_effect(2)
    renderer.set_matrix(2, "VIEW", view)           # a reused id starts empty
    assert names(calls) == ["tr_set_matrix", "tr_set_texture", "tr_release_effect", "tr_set_matrix"]
    del calls[:]
    effect = renderer.load_effect(b"fx")
    renderer.set_matrix(effect, "VIEW", view)
    renderer.set_matrix(effect, "VIEW", view)
    assert names(calls) == ["tr_load_effect", "tr_set_matrix"]
    del calls[:]
    renderer.set_texture(effect, "TEX", 4)
    renderer.set_texture(3, "TEX", 4)
    renderer.release_texture(4)                    # the DLL unbinds it from every effect
    renderer.set_texture(effect, "TEX", 4)
    renderer.set_texture(3, "TEX", 4)
    assert names(calls) == ["tr_set_texture"] * 2 + ["tr_release_texture"] + ["tr_set_texture"] * 2


def test_blocks_and_set_values_forget_their_keys_and_recordings_skip_nothing():
    renderer, calls = stub_renderer()
    view = np.eye(4, dtype=np.float32)
    renderer.set_matrix(1, "VIEW", view)
    renderer.set_vector(1, "diffuseTexU", (1, 0, 0, 0))
    renderer.begin_param_block(1)
    renderer.set_vector(1, "diffuseTexU", (1, 0, 0, 0))       # recorded although held
    renderer.set_matrix(1, "VIEW", view)
    assert renderer.end_param_block(1) == 9
    renderer.set_matrix(1, "VIEW", view)                       # set by the recording: set again
    renderer.set_matrix(1, "VIEW", view)
    renderer.set_vector(1, "diffuseTexU", (1, 0, 0, 0))
    assert names(calls) == ["tr_set_matrix", "tr_set_vector", "tr_begin_param_block", "tr_set_vector",
                            "tr_set_matrix", "tr_end_param_block", "tr_set_matrix", "tr_set_vector"]
    del calls[:]
    layout = renderer.block_layout([("VIEW", 16), ("EYE", 4)])
    renderer.set_vector(1, "EYE", (0, 0, 0, 1))
    renderer.set_values(1, layout, np.zeros(20, dtype=np.float32))
    renderer.set_vector(1, "EYE", (0, 0, 0, 1))
    renderer.set_matrix(1, "VIEW", view)
    assert names(calls) == ["tr_set_vector", "tr_set_values", "tr_set_vector", "tr_set_matrix"]
    del calls[:]
    assert renderer.record_block_row(1, layout, np.zeros(20, dtype=np.float32)) == 5
    renderer.set_vector(1, "EYE", (0, 0, 0, 1))
    renderer.set_matrix(1, "VIEW", view)
    assert names(calls) == ["tr_record_block", "tr_set_vector", "tr_set_matrix"]


def test_tables_and_the_fixed_function_are_set_once_per_value():
    renderer, calls = stub_renderer()
    renderer.set_render_state_preset(6, ((28, 1), (34, 0xFF000000)))
    renderer.set_render_state_preset(6, [(28, 1), (34, 0xFF000000)])
    renderer.set_render_state_preset(6, ((28, 0), (34, 0xFF000000)))
    renderer.set_state_preset(6, ((0, 0, 28, 1),))                 # the same id, the other kind
    renderer.set_state_preset(6, ((0, 0, 28, 1),))
    renderer.set_texture_transform(5, np.eye(4))
    renderer.set_texture_transform(5, np.eye(4, dtype=np.float32))
    renderer.set_texture_transform(6, np.eye(4))
    light, material = bytes(module.D3DLIGHT9_SIZE), bytes(module.D3DMATERIAL9_SIZE)
    renderer.set_fixed_function(np.eye(4), np.eye(4), np.eye(4), [light], material)
    renderer.set_fixed_function(np.eye(4), np.eye(4), np.eye(4), [light], [material])
    renderer.set_fixed_function(np.eye(4), np.eye(4), np.eye(4), [], material)
    assert names(calls) == ["tr_set_render_state_preset", "tr_set_render_state_preset", "tr_set_state_preset",
                            "tr_set_texture_transform", "tr_set_texture_transform",
                            "tr_set_fixed_function", "tr_set_fixed_function"]
    assert calls[-2][-3] == 1 and calls[-1][-3] == 0      # the light counts reach the DLL


def test_draw_list_cache_reuses_the_packed_array_of_an_equal_list():
    packs = []

    def pack(draw_list):
        packs.append(list(draw_list))
        return ("packed", len(draw_list))
    cache = DrawListCache(size=2)
    a = [(1, 2, 0, 3, -1, 0, -1, -1, 0, -1), (1, 3, 0, 3, -1, 0, -1, -1, 0, -1)]
    assert cache.packed(a, pack) == ("packed", 2) and cache.packed(list(a), pack) == ("packed", 2)
    assert len(packs) == 1
    b = a[:1]
    cache.packed(b, pack)
    cache.packed(a, pack)
    assert len(packs) == 2
    a.append((1, 4))                       # the caller's list is not the cache's
    cache.packed(a, pack)
    assert len(packs) == 3
    cache.packed([(1, 5)], pack)           # evicts the oldest entry (size 2)
    cache.packed(b, pack)
    assert len(packs) == 5
    assert cache.packed(np.array(a[:2]), pack) == ("packed", 2) and len(packs) == 6   # arrays are not cached
    assert cache.packed([np.array(a[0])], pack) == ("packed", 1)                       # nor rows that are arrays


def test_render_reuses_the_packed_draws_of_the_same_list():
    renderer, calls = stub_renderer()
    draws = [(1, 2, 0, 3, -1, 0, -1, -1, 0, -1)]
    assert renderer.render(0, 0, 0, draws) and renderer.render(0, 0, 0, list(draws))
    packed = renderer._draw_cache._entries[0][1]
    assert len(packed) == 1 and packed[0].effect == 1 and packed[0].mesh == 2
    assert renderer.render_target(4, draws, 0xFF000000, 2)
    assert names(calls) == ["tr_render", "tr_render", "tr_render_target"]
    with pytest.raises(ValueError):
        renderer.render(0, 0, 0, [(1, 2, 0, 3, -1, 0, -1, -1, 99, -1)])
