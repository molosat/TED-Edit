"""Optional native smoke check; CPU/error-path checks need no native DLL."""

import os
import sys
import threading

import numpy as np
import pytest

from tededit.d3d import renderer as module


def test_resize_diagnostics_use_native_sizes_and_actual_reset_count():
    from types import SimpleNamespace

    def sizes(*outputs):
        for output, value in zip(outputs, (320, 240, 3840, 2160)):
            output._obj.value = value
        return 0

    renderer = module.Renderer.__new__(module.Renderer)
    renderer._closed = False
    renderer._thread = threading.get_ident()
    renderer._dll = SimpleNamespace(tr_get_sizes=sizes, tr_reset_count=lambda: 7,
                                    tr_destroy=lambda: 0)
    try:
        assert renderer.view_size == (320, 240)
        assert renderer.back_buffer_size == (3840, 2160)
        assert renderer.reset_count() == 7
        renderer._dll.tr_reset_count = lambda: module.NOT_READY
        with pytest.raises(module.RendererError) as caught:
            renderer._check(renderer._dll.tr_reset_count(), "not ready")
        assert caught.value.status == module.NOT_READY
    finally:
        renderer.close()
    with pytest.raises(module.RendererError, match="closed"):
        renderer.reset_count()


def test_brief_native_calls_keep_the_gil_and_blocking_ones_release_it(monkeypatch):
    """_bind takes every entry point from the PyDLL handle (the call keeps
    the GIL) except the device-blocking and decoding ones, which release it
    (the CDLL); both get their signatures."""
    import ctypes as ct
    from types import SimpleNamespace

    class Handle:
        def __init__(self, kind):
            self.kind, self.functions = kind, {}

        def __getattr__(self, item):
            if item.startswith("tr_"):
                return self.functions.setdefault(item, SimpleNamespace(handle=self.kind))
            raise AttributeError(item)

    releasing, held = Handle("releasing"), Handle("held")
    releasing._name = "tedrender.dll"
    real_handle = module.held_handle
    monkeypatch.setattr(module, "held_handle", lambda path: held if path == "tedrender.dll" else None)
    renderer = module.Renderer.__new__(module.Renderer)
    renderer._dll = releasing
    renderer._bind()
    library = renderer._dll
    for name in ("tr_set_texture", "tr_set_vector", "tr_set_float_array", "tr_set_matrix", "tr_begin_param_block",
                 "tr_end_param_block", "tr_delete_param_block", "tr_record_blocks", "tr_release_texture",
                 "tr_create_alpha_texture", "tr_set_mesh", "tr_bake_texture", "tr_last_error"):
        assert getattr(library, name).handle == "held", name
    for name in module.RELEASING_CALLS:
        assert getattr(library, name).handle == "releasing", name
    assert "tr_render_target" in module.RELEASING_CALLS   # it resets a lost device
    assert set(module.RELEASING_CALLS) == set(releasing.functions)
    assert len(held.functions) + len(releasing.functions) == 47   # every signature, including quality request/readback, is bound
    assert library.tr_set_texture.argtypes == [ct.c_int, ct.c_char_p, ct.c_int]
    assert library.tr_render.restype is ct.c_int and library.tr_set_texture.restype is ct.c_int
    if module.DLL_PATH.is_file():
        assert isinstance(real_handle(module.DLL_PATH), ct.PyDLL)


def test_missing_dll_has_actionable_import_error(monkeypatch):
    path = module.DLL_PATH.parent / "missing-test-tedrender.dll"
    assert not path.exists()
    monkeypatch.setattr(module, "DLL_PATH", path)
    with pytest.raises(ImportError, match=r"missing.*tedrender\.dll.*build\.cmd.*June 2010"):
        module.Renderer(0, 320, 240)


def test_absent_installed_dll_is_reported():
    if module.DLL_PATH.is_file():
        pytest.skip("DLL is installed; use the native test")
    with pytest.raises(ImportError, match="VS 2022 x64"):
        module.Renderer(0, 320, 240)


def test_numpy_conversion_preserves_row_vector_matrix_and_sliced_arrays():
    matrix = np.arange(16, dtype=np.float64).reshape(4, 4)
    converted = module._floats(matrix, (4, 4))
    np.testing.assert_array_equal(converted, matrix)
    assert converted.dtype == np.float32 and converted.flags.c_contiguous
    sliced = np.arange(24).reshape(4, 6)[:, :3]
    converted = module._floats(sliced, (4, 3))
    np.testing.assert_array_equal(converted, sliced)
    assert converted.flags.c_contiguous
    with pytest.raises(ValueError):
        module._uints([-1, 0, 1])
    with pytest.raises(ValueError):
        module._uints([2**32])
    with pytest.raises(ValueError):
        module._floats([np.nan])


# Smallest FF effect: unlit vertex colour, no texture.
_FF_EFFECT = b"""technique t0 { pass p0 { Lighting = FALSE; ZEnable = FALSE;
    ColorOp[0] = SELECTARG1; ColorArg1[0] = DIFFUSE; AlphaOp[0] = SELECTARG1; AlphaArg1[0] = DIFFUSE;
    ColorOp[1] = DISABLE; VertexShader = NULL; PixelShader = NULL; } }"""


def _native_prim_draws(renderer):
    """A FVF triangle (16-bit indices) and a line list through an FF effect."""
    from tededit.d3d import prims
    effect = renderer.load_effect(_FF_EFFECT)
    tri = np.zeros(3, dtype=prims.PRIM_VERTEX)
    tri["position"] = ((-1, -1, .5), (-1, 3, .5), (3, -1, .5))
    tri["colour"] = 0xFF00FF00
    mesh = renderer.set_prim_mesh(tri, prims.FVF_PRIM, np.array((0, 1, 2), np.uint16))
    line = np.zeros(2, dtype=prims.LINE_VERTEX)
    line["position"] = ((-1, 0, .5), (1, 0, .5))
    line["colour"] = 0xFFFF0000
    lines = renderer.set_prim_mesh(line, prims.FVF_LINE)
    renderer.set_fixed_function(np.eye(4), np.eye(4), np.eye(4), [],
                                [prims.FRAME_MATERIAL, prims.d3d_material()])
    renderer.set_state_preset(1, [(module.STATE_RENDER, 0, 22, 1), (module.STATE_MATERIAL, 0, 0, 1)])
    renderer.set_state_preset(2, [(module.STATE_RENDER, 0, 137, 0)])
    renderer.set_texture_transform(0, np.eye(4))
    rgba = renderer.capture(32, 32, [(effect, mesh, 0, 1, -1, 1, 2, -1, 0, 0)], (0, 0, 0))
    np.testing.assert_allclose(rgba[16, 16], (0, 255, 0, 255), atol=1)
    # STATE_TRANSFORM (Phase 8): a preset sets the projection to a stored
    # matrix for its draw only; the next draw starts from the frame's again.
    away = np.eye(4)
    away[3, 0] = 10.0
    renderer.set_texture_transform(4096, away)
    renderer.set_state_preset(3, [(module.STATE_TRANSFORM, 0, module.D3DTS_PROJECTION, 4096)])
    rgba = renderer.capture(32, 32, [(effect, mesh, 0, 1, -1, 3, -1, -1, 0, -1)], (0, 0, 0))
    np.testing.assert_allclose(rgba[16, 16], (0, 0, 0, 255), atol=1)
    rgba = renderer.capture(32, 32, [(effect, mesh, 0, 1, -1, 3, -1, -1, 0, -1),
                                     (effect, mesh, 0, 1, -1, 1, -1, -1, 0, -1)], (0, 0, 0))
    np.testing.assert_allclose(rgba[16, 16], (0, 255, 0, 255), atol=1)
    renderer.set_state_preset(3, [(module.STATE_TRANSFORM, 0, module.D3DTS_PROJECTION, 70000)])
    with pytest.raises(module.RendererError):
        renderer.capture(32, 32, [(effect, mesh, 0, 1, -1, 3, -1, -1, 0, -1)], (0, 0, 0))
    rgba = renderer.capture(32, 32, [(effect, lines, 0, 1, -1, 1, 2, -1, 1, -1)], (0, 0, 0))
    assert (rgba[..., 0] > 200).any() and not (rgba[..., 1] > 200).any()
    # The refusal names the draw and its mesh's counts, so a stale mesh id is traceable.
    with pytest.raises(module.RendererError, match=rf"Invalid draw index range: draw 0 \(mesh {lines}, "
                       r"topology 1, start 0, count 2\); the mesh has 2 vertices, 0 indices"):
        renderer.capture(32, 32, [(effect, lines, 0, 2, -1, -1, -1, -1, 1, -1)], (0, 0, 0))
    renderer.release_mesh(mesh)
    renderer.release_mesh(lines)
    renderer.release_effect(effect)


_BLOCK_EFFECT = b"""float4 Tint : TINT = {0, 0, 0, 1};
float4x3 Bones[2] : BONES;
float4 vs(float3 p : POSITION) : POSITION { return float4(mul(float4(p, 1), Bones[1]), 1); }
float4 ps() : COLOR { return Tint; }
technique t0 { pass p0 { ZEnable = FALSE; CullMode = NONE;
    VertexShader = compile vs_2_0 vs(); PixelShader = compile ps_2_0 ps(); } }"""


def _force_native_reset(renderer, width, height):
    """Exercise resource reconstruction even with monitor-sized back buffers."""
    before = renderer.reset_count()
    buffer_width, _ = renderer.back_buffer_size
    assert renderer.resize(buffer_width + 2, height)
    assert renderer.resize(width, height)
    assert renderer.reset_count() == before + 1


def _native_block_rows(renderer):
    """Phase 5b batched blocks: a matrix-array palette and a vector per row,
    a block replaced in place, and a failing row reported with its index."""
    from tededit.d3d import prims
    effect = renderer.load_effect(_BLOCK_EFFECT)
    tri = np.zeros(3, dtype=prims.PRIM_VERTEX)
    tri["position"] = ((-1, -1, .5), (-1, 3, .5), (3, -1, .5))
    mesh = renderer.set_prim_mesh(tri, prims.FVF_PRIM, np.array((0, 1, 2), np.uint16))
    layout = renderer.block_layout([("TINT", 4), ("BONES", 32)])
    bones = np.concatenate((np.zeros(16), np.eye(4).reshape(-1)))
    table = np.array([np.concatenate(((0, 1, 0, 1), bones)), np.concatenate(((0, 0, 1, 1), bones))])
    ids, done, error = renderer.record_block_rows([effect, effect], layout, table)
    assert error is None and done == 2 and ids[0] != ids[1]
    draw = lambda block: [(effect, mesh, 0, 1, int(block), -1, -1, -1, 0, -1)]
    np.testing.assert_allclose(renderer.capture(16, 16, draw(ids[0]), (0, 0, 0))[8, 8], (0, 255, 0, 255), atol=1)
    np.testing.assert_allclose(renderer.capture(16, 16, draw(ids[1]), (0, 0, 0))[8, 8], (0, 0, 255, 255), atol=1)
    table[0, :4] = (1, 0, 0, 1)
    again, done, error = renderer.record_block_rows([effect], layout, table[:1], ids[:1])
    assert error is None and again[0] == ids[0]
    np.testing.assert_allclose(renderer.capture(16, 16, draw(ids[0]), (0, 0, 0))[8, 8], (255, 0, 0, 255), atol=1)
    _, done, error = renderer.record_block_rows([effect, effect], layout, table, [ids[0], 10**6])
    assert done == 1 and isinstance(error, module.RendererError)
    # A reset rebuilds blocks from their recorded values: the float4x3 palette
    # must come back in the parameter's own layout.
    _force_native_reset(renderer, 320, 240)
    np.testing.assert_allclose(renderer.capture(16, 16, draw(ids[1]), (0, 0, 0))[8, 8], (0, 0, 255, 255), atol=1)
    for block in ids:
        renderer.delete_param_block(int(block))
    renderer.release_mesh(mesh)
    renderer.release_effect(effect)


def _native_targets(renderer):
    """Phase 3 render targets: clear, draw, read back, bake mips, cube faces, reset."""
    from tededit.d3d import prims
    effect = renderer.load_effect(_FF_EFFECT)
    tri = np.zeros(3, dtype=prims.PRIM_VERTEX)
    tri["position"] = ((-1, -1, .5), (-1, 3, .5), (3, -1, .5))
    tri["colour"] = 0xFF0000FF
    mesh = renderer.set_prim_mesh(tri, prims.FVF_PRIM, np.array((0, 1, 2), np.uint16))
    target = renderer.create_target(16, 8)
    assert renderer.render_target(target, [], 0xFF102030)
    rgba = renderer.read_texture(target, 16, 8)
    assert rgba.shape == (8, 16, 4) and tuple(rgba[3, 5]) == (0x10, 0x20, 0x30, 0xFF)
    assert renderer.render_target(target, [(effect, mesh, 0, 1, -1, -1, -1, -1, 0, -1)], 0xFF000000)
    np.testing.assert_array_equal(renderer.read_texture(target, 16, 8)[4, 8], (0, 0, 255, 255))
    baked = renderer.bake_texture(target)
    np.testing.assert_array_equal(renderer.read_texture(baked, 16, 8), renderer.read_texture(target, 16, 8))
    np.testing.assert_array_equal(renderer.read_texture(baked, 1, 1, level=4)[0, 0], (0, 0, 255, 255))
    with pytest.raises(module.RendererError):
        renderer.read_texture(baked, 16, 8, level=1)  # level 1 is 8x4
    cube = renderer.create_target(4, 4, cube=True)
    for face in range(6):
        assert renderer.render_target(cube, [], 0xFF000000 | face, face)
    assert tuple(renderer.read_texture(cube, 4, 4, face=5)[0, 0]) == (0, 0, 5, 255)
    with pytest.raises(module.RendererError):
        renderer.render_target(cube, [], 0, 6)
    with pytest.raises(module.RendererError):
        renderer.create_target(4, 8, cube=True)
    with pytest.raises(module.RendererError):
        renderer.render_target(target, [(effect, mesh, 0, 1, -1, -1, -1, target, 0, -1)])
    # Targets bind like textures and survive a reset (contents are re-rendered).
    _force_native_reset(renderer, 200, 150)
    assert renderer.render_target(target, [], 0xFF405060)
    assert tuple(renderer.read_texture(target, 16, 8)[0, 0]) == (0x40, 0x50, 0x60, 0xFF)
    np.testing.assert_array_equal(renderer.read_texture(baked, 1, 1, level=4)[0, 0], (0, 0, 255, 255))
    for resource in (target, baked, cube):
        renderer.release_texture(resource)
    renderer.release_mesh(mesh)
    renderer.release_effect(effect)


# Phase 6 stand-ins for the shadow effects: a z-fail stencil volume (colour
# writes off), the hard darken, the alpha write and a pass that shows the
# frame copy's alpha (the blur's input).
_VOLUME_EFFECT = b"""technique t0 { pass p0 { Lighting = FALSE; ColorWriteEnable = 0; ZFunc = LESS;
    ZWriteEnable = FALSE; StencilEnable = TRUE; StencilRef = 1; StencilMask = 0x3f; StencilWriteMask = 0x3f;
    StencilFunc = ALWAYS; StencilPass = KEEP; StencilFail = KEEP; StencilZFail = INCR;
    VertexShader = NULL; PixelShader = NULL; } }"""
_DARKEN_EFFECT = b"""technique t0 { pass p0 { Lighting = FALSE; StencilEnable = TRUE; StencilFunc = NOTEQUAL;
    StencilRef = 0; StencilMask = 0x4f; StencilWriteMask = 0; ZWriteEnable = FALSE; ZFunc = ALWAYS;
    AlphaBlendEnable = TRUE; SrcBlend = ZERO; DestBlend = SRCCOLOR; VertexShader = NULL; PixelShader = NULL; } }"""
_GROUND_EFFECT = b"""technique t0 { pass p0 { Lighting = FALSE; ColorOp[0] = SELECTARG1; ColorArg1[0] = DIFFUSE;
    AlphaOp[0] = SELECTARG1; AlphaArg1[0] = DIFFUSE; ColorOp[1] = DISABLE; VertexShader = NULL; PixelShader = NULL; } }"""
_TO_ALPHA_EFFECT = b"""technique t0 { pass p0 { Lighting = FALSE; StencilEnable = TRUE; StencilFunc = NOTEQUAL;
    StencilRef = 0; StencilMask = 0x3f; ZWriteEnable = FALSE; ZFunc = ALWAYS; AlphaBlendEnable = FALSE;
    ColorWriteEnable = ALPHA; VertexShader = NULL; PixelShader = NULL; } }"""
_COPY_ALPHA_EFFECT = b"""sampler s0 : register(s0);
float4 ps(float2 uv : TEXCOORD0) : COLOR { float a = tex2D(s0, uv).a; return float4(a, a, a, 1); }
technique t0 { pass p0 { Lighting = FALSE; ZEnable = FALSE; StencilEnable = FALSE;
    VertexShader = NULL; PixelShader = compile ps_2_0 ps(); } }"""


def _native_shadows(renderer):
    """Phase 6: a z-fail stencil count under an occluder, the hard darken
    through a screen quad, and the soft path's alpha write, frame copy and
    FRAME_TEXTURE binding; the copy survives a reset."""
    from tededit.d3d import prims, shadows
    plain, volume = renderer.load_effect(_GROUND_EFFECT), renderer.load_effect(_VOLUME_EFFECT)
    darken, to_alpha = renderer.load_effect(_DARKEN_EFFECT), renderer.load_effect(_TO_ALPHA_EFFECT)
    show = renderer.load_effect(_COPY_ALPHA_EFFECT)
    renderer.set_fixed_function(np.eye(4), np.eye(4), np.eye(4), [], [prims.FRAME_MATERIAL])

    def triangle(z, colour, left):
        tri = np.zeros(3, dtype=prims.PRIM_VERTEX)
        tri["position"] = (((-1, -1, z), (-1, 1, z), (0, -1, z)) if left else ((-1, -1, z), (-1, 3, z), (3, -1, z)))
        tri["colour"] = colour
        return renderer.set_prim_mesh(tri, prims.FVF_PRIM, np.array((0, 1, 2), np.uint16))

    ground = triangle(.5, 0xFFC8C8C8, False)          # the whole frame at depth .5
    caster = triangle(.9, 0xFFFF0000, True)           # behind the ground: z-fails on the left
    quads = renderer.set_prim_mesh(shadows.darken_vertices(0x00404040), prims.FVF_LINE)
    renderer.set_state_preset(15, shadows.DARKEN_STATES)
    scene = [(plain, ground, 0, 1, -1, -1, -1, -1, 0, -1), (volume, caster, 0, 1, -1, -1, -1, -1, 0, -1)]
    hard = scene + [(darken, quads, 0, 2, -1, 15, -1, -1, module.TOPOLOGY_SCREEN, -1)]
    rgba = renderer.capture(32, 32, hard, (0, 0, 0))
    # Darkened by 0x40 / 255 where the volume's stencil count is set, untouched elsewhere.
    np.testing.assert_allclose(rgba[28, 4, :3], (50, 50, 50), atol=2)
    np.testing.assert_allclose(rgba[4, 28, :3], (200, 200, 200), atol=1)
    soft = scene + [(to_alpha, quads, 0, 2, -1, 15, -1, -1, module.TOPOLOGY_SCREEN, -1), module.COPY_FRAME_DRAW,
                    (show, quads, 6, 2, -1, 15, -1, module.FRAME_TEXTURE, module.TOPOLOGY_SCREEN, -1)]
    for _ in range(2):
        rgba = renderer.capture(32, 32, soft, (0, 0, 0))
        assert rgba[28, 4, 0] < 5 and rgba[4, 28, 0] > 250
        _force_native_reset(renderer, 300, 200)  # the frame copy is rebuilt after a reset
    with pytest.raises(module.RendererError):
        renderer.capture(32, 32, scene + soft[-1:], (0, 0, 0))   # FRAME_TEXTURE before any copy
    assert isinstance(renderer.back_buffer_alpha, bool)
    for mesh in (ground, caster, quads):
        renderer.release_mesh(mesh)
    for effect in (plain, volume, darken, to_alpha, show):
        renderer.release_effect(effect)


# Phase 7 stand-ins: an additive fixed-function fill whose second pass is an
# AlamoCleanup pass, a two-pass additive effect (red, then green) for the
# pass restriction, and a pass that shows a bound texture.
_CLEANUP_EFFECT = b"""technique t0 {
    pass p0 { Lighting = FALSE; ZEnable = FALSE; AlphaBlendEnable = TRUE; SrcBlend = ONE; DestBlend = ONE;
              ColorOp[0] = SELECTARG1; ColorArg1[0] = DIFFUSE; AlphaOp[0] = SELECTARG1; AlphaArg1[0] = DIFFUSE;
              ColorOp[1] = DISABLE; VertexShader = NULL; PixelShader = NULL; }
    pass p1 < bool AlamoCleanup = true; > { AlphaBlendEnable = TRUE; } }"""
_PASSES_EFFECT = b"""technique t0 {
    pass p0 { Lighting = FALSE; ZEnable = FALSE; AlphaBlendEnable = TRUE; SrcBlend = ONE; DestBlend = ONE;
              TextureFactor = 0xFFFF0000; ColorOp[0] = SELECTARG1; ColorArg1[0] = TFACTOR; ColorOp[1] = DISABLE;
              VertexShader = NULL; PixelShader = NULL; }
    pass p1 { Lighting = FALSE; ZEnable = FALSE; AlphaBlendEnable = TRUE; SrcBlend = ONE; DestBlend = ONE;
              TextureFactor = 0xFF00FF00; ColorOp[0] = SELECTARG1; ColorArg1[0] = TFACTOR; ColorOp[1] = DISABLE;
              VertexShader = NULL; PixelShader = NULL; } }"""
_SHOW_EFFECT = b"""texture tex; sampler s0 : register(s0) = sampler_state { Texture = (tex); };
float4 ps(float2 uv : TEXCOORD0) : COLOR { return tex2D(s0, uv); }
technique t0 { pass p0 { Lighting = FALSE; ZEnable = FALSE; AlphaBlendEnable = FALSE;
    VertexShader = NULL; PixelShader = compile ps_2_0 ps(); } }"""


def _native_post(renderer):
    """Phase 7: AlamoCleanup passes are not drawn, a draw runs one chosen
    pass, VENDOR_FILTER_n skips the adapter's techniques, and the target
    copy, colour clear and target switch records draw a copy into a smaller
    target and back; misuse is rejected and the chain survives a reset."""
    from tededit.d3d import prims, shadows
    vendor = renderer.adapter_vendor
    assert 0 <= vendor <= 0xFFFF
    filtered = renderer.load_effect(b"technique t0 < int VENDOR_FILTER_0 = %d; > { pass p0 { } } "
                                    b"technique t1 { pass p0 { } }" % vendor)
    renderer.select_engine_technique(filtered)
    assert renderer.effect_technique(filtered) == "t1"
    cleanup, passes = renderer.load_effect(_CLEANUP_EFFECT), renderer.load_effect(_PASSES_EFFECT)
    show = renderer.load_effect(_SHOW_EFFECT)
    # pass49: a technique whose first pass has no vertex shader is fixed-function.
    shaded = renderer.load_effect(b"float4 vs(float4 p : POSITION) : POSITION { return p; } "
                                  b"technique t0 { pass p0 { VertexShader = compile vs_2_0 vs(); } }")
    assert renderer.effect_fixed_function(cleanup) and renderer.effect_fixed_function(show)
    assert not renderer.effect_fixed_function(shaded)
    renderer.release_effect(shaded)
    renderer.set_fixed_function(np.eye(4), np.eye(4), np.eye(4), [], [prims.FRAME_MATERIAL])
    grey = renderer.set_prim_mesh(shadows.darken_vertices(0xFF404040), prims.FVF_LINE)

    def quad(effect, start=0, texture=-1):
        return (effect, grey, start, 2, -1, -1, -1, texture, module.TOPOLOGY_SCREEN, -1)
    # The cleanup pass is left out: one additive 0x40, not two.
    np.testing.assert_allclose(renderer.capture(16, 16, [quad(cleanup)], (0, 0, 0))[8, 8, :3], (64, 64, 64), atol=1)
    np.testing.assert_array_equal(renderer.capture(16, 16, [quad(passes)], (0, 0, 0))[8, 8, :3], (255, 255, 0))
    renderer.set_effect_pass(passes, 1)
    np.testing.assert_array_equal(renderer.capture(16, 16, [quad(passes)], (0, 0, 0))[8, 8, :3], (0, 255, 0))
    renderer.select_engine_technique(passes)      # a new technique clears the chosen pass
    np.testing.assert_array_equal(renderer.capture(16, 16, [quad(passes)], (0, 0, 0))[8, 8, :3], (255, 255, 0))
    renderer.set_effect_pass(passes, 1)
    renderer.set_effect_pass(passes, -1)
    np.testing.assert_array_equal(renderer.capture(16, 16, [quad(passes)], (0, 0, 0))[8, 8, :3], (255, 255, 0))
    with pytest.raises(module.RendererError):
        renderer.set_effect_pass(passes, 2)
    big, small = renderer.create_target(16, 16), renderer.create_target(4, 4)
    renderer.set_texture(show, "tex", big)
    chain = [quad(passes), module.copy_target_draw(big), module.clear_colour_draw(0x00000080),
             module.set_target_draw(small), quad(show, 6), module.set_target_draw(-1), quad(cleanup)]
    for _ in range(2):
        rgba = renderer.capture(16, 16, chain, (0, 0, 0))
        # The frame: cleared to blue, then the grey fill added.
        np.testing.assert_allclose(rgba[8, 8, :3], (64, 64, 192), atol=1)
        np.testing.assert_array_equal(renderer.read_texture(small, 4, 4)[2, 2, :3], (255, 255, 0))
        np.testing.assert_array_equal(renderer.read_texture(big, 16, 16)[8, 8, :3], (255, 255, 0))
        _force_native_reset(renderer, 260, 180)  # targets and bindings survive a reset
    for bad in ([module.set_target_draw(big), quad(show, 6)],               # samples the bound target
                [module.set_target_draw(small), module.copy_target_draw(small)],
                [module.set_target_draw(small), module.CLEAR_DEPTH_DRAW],     # no depth surface there
                [module.set_target_draw(small), module.COPY_FRAME_DRAW],      # the frame copy is full size
                [module.set_target_draw(grey + 1000)]):
        with pytest.raises(module.RendererError):
            renderer.capture(16, 16, bad, (0, 0, 0))
    for texture in (big, small):
        renderer.release_texture(texture)
    renderer.release_mesh(grey)
    for effect in (filtered, cleanup, passes, show):
        renderer.release_effect(effect)


def test_native_renderer_on_hidden_child_hwnd():
    if not module.DLL_PATH.is_file():
        pytest.skip("Build native/tedrender/build.cmd to enable the native smoke test")
    if sys.platform != "win32":
        pytest.skip("D3D9 requires Windows")
    # Do not change the process platform for this test or create an offscreen HWND.
    if os.environ.get("QT_QPA_PLATFORM", "").lower().split(":", 1)[0] in ("offscreen", "minimal"):
        pytest.skip("A real native Qt Windows platform is required")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QWidget
    app = QApplication.instance() or QApplication([])
    if app.platformName().lower() != "windows":
        pytest.skip("Run under Qt's default Windows platform")
    parent = QWidget()
    widget = QWidget(parent)
    widget.setAttribute(Qt.WidgetAttribute.WA_NativeWindow)
    widget.resize(320, 240)
    try:
        with module.Renderer(int(widget.winId()), 320, 240) as renderer:
            # Capture must succeed on an occluded hidden HWND and use its own
            # size; the BGRA readback becomes top-down RGBA in the wrapper.
            rgba = renderer.capture(80, 60, [], (0.1, 0.2, 0.3))
            assert rgba.shape == (60, 80, 4) and rgba.dtype == np.uint8
            np.testing.assert_allclose(rgba[0, 0], (25, 51, 76, 255), atol=1)
            # Hidden-window presentation may be skipped as occluded, but must not fail.
            assert isinstance(renderer.render(0.1, 0.2, 0.3, []), bool)
            assert isinstance(renderer.resize(400, 300), bool)
            assert renderer.capture(96, 72, [], (0.3, 0.2, 0.1)).shape == (72, 96, 4)
            assert isinstance(renderer.render(0.1, 0.2, 0.3, []), bool)
            _native_prim_draws(renderer)
            _native_block_rows(renderer)
            _native_targets(renderer)
            _native_shadows(renderer)
            _native_post(renderer)
    finally:
        widget.close()
        parent.close()


def test_qt_lifecycle_and_orbit_without_dll(monkeypatch):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QMouseEvent, QWheelEvent
    from PySide6.QtWidgets import QApplication
    from tededit.ui import d3d_view

    created = []

    class FakeRenderer:
        def __init__(self, hwnd, width, height):
            self.calls = []
            self.closed = False
            created.append(self)

        def resize(self, width, height):
            self.calls.append(("resize", width, height))
            return True

        def render(self, r, g, b, draws):
            self.calls.append(("render", draws))
            return True

        def close(self):
            self.closed = True

    monkeypatch.setattr(d3d_view, "Renderer", FakeRenderer)
    # CPU widget checks do not need a default-platform HWND.
    if QApplication.instance() is None:
        monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    view = d3d_view.D3DView()
    initialized = []
    view.initialize_renderer = initialized.append
    assert view.renderer is None
    try:
        view.show()
        app.processEvents()

        assert initialized == created and len(created) == 1
        assert view.paintEngine() is None and view._timer.isActive()
        view.render()
        assert any(call[0] == "render" for call in created[0].calls)
        view.resize(400, 300)
        app.processEvents()
        assert any(call[0] == "resize" for call in created[0].calls)
        original_yaw, original_distance = view.yaw, view.distance
        press = QMouseEvent(QMouseEvent.Type.MouseButtonPress, QPointF(10, 10), QPointF(10, 10),
                            Qt.MouseButton.RightButton, Qt.MouseButton.RightButton,
                            Qt.KeyboardModifier.ControlModifier)
        view.mousePressEvent(press)
        move = QMouseEvent(QMouseEvent.Type.MouseMove, QPointF(30, 20), QPointF(30, 20),
                           Qt.MouseButton.NoButton, Qt.MouseButton.RightButton,
                           Qt.KeyboardModifier.ControlModifier)
        view.mouseMoveEvent(move)
        assert view.yaw > original_yaw
        wheel = QWheelEvent(QPointF(30, 20), QPointF(30, 20),
                            QPoint(), QPoint(0, 120),
                            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                            Qt.ScrollPhase.NoScrollPhase, False)
        view.wheelEvent(wheel)
        assert view.distance < original_distance
        view.hide()
        assert not view._timer.isActive()
        view.show()
        assert len(created) == 1
    finally:
        view.close()
        assert created[0].closed
        app.processEvents()


def test_capture_wrapper_without_dll():
    import threading
    from types import SimpleNamespace
    calls = []
    def capture(width, height, draws, count, r, g, b, output):
        calls.append((width, height, count, r, g, b))
        rgba = np.ctypeslib.as_array(output, shape=(height * width * 4,)).reshape(height, width, 4)
        rgba[:] = (10, 20, 30, 255)
        return 0
    renderer = module.Renderer.__new__(module.Renderer)
    renderer._closed = False
    renderer._thread = threading.get_ident()
    renderer._dll = SimpleNamespace(tr_capture=capture)
    rgba = renderer.capture(8, 6, [(0, 1)], (0.1, 0.2, 0.3))
    assert rgba.shape == (6, 8, 4) and rgba.flags.c_contiguous and rgba.dtype == np.uint8
    np.testing.assert_array_equal(rgba[-1, -1], (10, 20, 30, 255))
    assert calls[0][:3] == (8, 6, 1)
    with pytest.raises(ValueError):
        renderer.capture(0, 6, [])
    with pytest.raises(ValueError):
        renderer.capture(8, 6, [(0, -1)])


def test_draw_abi_ranges_blocks_and_legacy_pairs():
    import ctypes
    assert ctypes.sizeof(module.Draw) == 40
    assert [getattr(module.Draw, name).offset for name, _ in module.Draw._fields_] == list(range(0, 40, 4))
    legacy = module.Renderer._draws([(0, 4)])[0]
    assert (legacy.effect, legacy.mesh, legacy.start_index, legacy.primitive_count,
            legacy.block, legacy.preset) == (0, 4, 0, -1, -1, -1)
    assert (legacy.post_preset, legacy.texture, legacy.topology, legacy.texture_transform) == (-1, -1, 0, -1)
    # Terrain (six-field) and prim (ten-field) records mix in one frame.
    draws = module.Renderer._draws([(2, 3, 90, 20, 7, 0), (4, 5, 6, 7, -1, 1, 2, 3, 1, 0)])
    assert (draws[0].start_index, draws[0].primitive_count, draws[0].block) == (90, 20, 7)
    assert (draws[0].post_preset, draws[0].texture, draws[0].topology) == (-1, -1, 0)
    assert (draws[1].post_preset, draws[1].texture, draws[1].topology, draws[1].texture_transform) == (2, 3, 1, 0)
    assert len(module.Renderer._draws([])) == 0
    clear = module.Renderer._draws([module.CLEAR_DEPTH_DRAW])[0]
    assert clear.topology == module.TOPOLOGY_CLEAR_DEPTH == 2
    # Phase 6: screen quads (3), the frame copy (4) and FRAME_TEXTURE (-2).
    copy = module.Renderer._draws([module.COPY_FRAME_DRAW])[0]
    assert copy.topology == module.TOPOLOGY_COPY_FRAME == 4
    screen = module.Renderer._draws([(0, 1, 6, 2, -1, 15, -1, module.FRAME_TEXTURE, module.TOPOLOGY_SCREEN, -1)])[0]
    assert (screen.texture, screen.topology) == (-2, 3)
    for invalid in ([(0, 1, -1, 1, -1, -1)], [(0, 1, 0, 1, -2, 0)], [(0, 1, 0)], [(0., 1.)],
                    [(0, 1, 0, 1, -1, -1, -1, -1, 8, -1)], [(0, 1, 0, 1, -1, -1, -2, -1, 0, -1)],
                    [(0, 1, 0, 1, -1, -1, -1, -3, 0, -1)], [(0, 1, 0, 1, -1, -1, -1, -1, 0, -2)]):
        with pytest.raises(ValueError):
            module.Renderer._draws(invalid)


def test_prim_wrappers_validate_and_pass_raw_records():
    import threading
    from types import SimpleNamespace
    from tededit.d3d import prims
    calls = {}
    def record(name, result=0):
        def call(*args):
            calls[name] = args
            return result
        return call
    renderer = module.Renderer.__new__(module.Renderer)
    renderer._closed = False
    renderer._thread = threading.get_ident()
    renderer._dll = SimpleNamespace(tr_set_prim_mesh=record("mesh", 9), tr_set_state_preset=record("preset"),
                                    tr_set_fixed_function=record("ff"), tr_set_texture_transform=record("tt"))
    vertices = np.zeros(4, dtype=prims.PRIM_VERTEX)
    assert renderer.set_prim_mesh(vertices, prims.FVF_PRIM, np.array((0, 1, 2), np.uint16)) == 9
    assert calls["mesh"][1:4] == (4, 36, 0x152) and calls["mesh"][5:] == (3, 2)
    lines = np.zeros(6, dtype=prims.LINE_VERTEX)
    renderer.set_prim_mesh(lines, prims.FVF_LINE)
    assert calls["mesh"][1:4] == (6, 24, 0x142) and calls["mesh"][4:] == (None, 0, 4)
    with pytest.raises(ValueError):
        renderer.set_prim_mesh(vertices, prims.FVF_PRIM, np.array((0, 1, 4), np.uint16))
    with pytest.raises(ValueError):
        renderer.set_prim_mesh(vertices, prims.FVF_PRIM, np.array((0, 1, 2), np.int64))
    renderer.set_state_preset(3, [(module.STATE_STAGE, 0, 24, 2), (module.STATE_MATERIAL, 0, 0, 1)])
    assert calls["preset"][0] == 3 and calls["preset"][2] == 2
    renderer.set_state_preset(3, [(module.STATE_TRANSFORM, 0, module.D3DTS_PROJECTION, 4096)])
    assert calls["preset"][2] == 1
    for bad in ((module.STATE_TRANSFORM, 0, 0, 0), (module.STATE_TRANSFORM, 0, 17, 0), (5, 0, 0, 0)):
        with pytest.raises(ValueError):
            renderer.set_state_preset(3, [bad])
    light = prims.d3d_light((1, 1, 1, 1), (0, 0, 0, 0), (0, 0, 0, 1), (0, 0, -1))
    renderer.set_fixed_function(np.eye(4), np.eye(4), np.eye(4), [light] * 3,
                                [prims.FRAME_MATERIAL, prims.d3d_material()])
    assert calls["ff"][4] == 3 and calls["ff"][6] == 2
    with pytest.raises(ValueError):
        renderer.set_fixed_function(np.eye(4), np.eye(4), np.eye(4), [light[:-1]], prims.d3d_material())
    with pytest.raises(ValueError):
        renderer.set_fixed_function(np.eye(4), np.eye(4), np.eye(4), [], [])
    renderer.set_texture_transform(2, np.eye(4))
    assert calls["tt"][0] == 2
    with pytest.raises(ValueError):
        renderer.set_texture_transform(-1, np.eye(4))


def test_alpha_texture_wrapper_passes_contiguous_bytes():
    import threading
    from types import SimpleNamespace
    calls = []
    def create(w, h, alpha):
        calls.append((w, h, np.ctypeslib.as_array(alpha, shape=(w*h,)).copy()))
        return 5
    renderer = module.Renderer.__new__(module.Renderer)
    renderer._closed = False
    renderer._thread = threading.get_ident()
    renderer._dll = SimpleNamespace(tr_create_alpha_texture=create)
    alpha = np.array(((0, 255, 0), (255, 0, 255)), dtype=np.uint8)[:, ::-1]
    assert renderer.create_alpha_texture(alpha) == 5
    assert calls[0][:2] == (3, 2)
    np.testing.assert_array_equal(calls[0][2], alpha.ravel())
    with pytest.raises(ValueError):
        renderer.create_alpha_texture(alpha.astype(np.float32))


def test_capture_command_missing_dll_is_clear(monkeypatch, capsys, tmp_path):
    from tededit.tools import render_capture
    monkeypatch.setattr(render_capture, "DLL_PATH", tmp_path / "missing-tedrender.dll")
    assert render_capture.main(["absent.ted", "--out", str(tmp_path / "out.png")]) == 1
    error = capsys.readouterr().err
    assert "missing" in error and "build.cmd" in error and "June 2010" in error
    assert not (tmp_path / "out.png").exists()


def test_object_wrappers_pass_declarations_and_block_rows():
    import ctypes as ct
    import threading
    from types import SimpleNamespace
    calls = {}
    def record(name, result=0):
        def call(*args):
            calls[name] = args
            return result
        return call
    def effect_string(effect, key, out, length):
        calls["string"] = (effect, key, length)
        ct.memmove(out, b"Opaque\0", 7)
        return 0
    def record_block(effect, count, keys, sizes, values):
        calls["block"] = (effect, count, ct.string_at(keys, 12),
                          np.ctypeslib.as_array(sizes, shape=(count,)).tolist(),
                          np.ctypeslib.as_array(values, shape=(20,)).copy())
        return 11
    renderer = module.Renderer.__new__(module.Renderer)
    renderer._closed = False
    renderer._thread = threading.get_ident()
    renderer._dll = SimpleNamespace(tr_set_decl_mesh=record("decl", 4), tr_effect_string=effect_string,
                                    tr_select_engine_technique=record("tech"), tr_record_block=record_block)
    assert renderer.effect_string(3, "_ALAMO_RENDER_PHASE") == "Opaque"
    renderer.select_engine_technique(3)
    assert calls["tech"] == (3, module.SHADER_LOD_DX9)
    vertices = np.zeros(3, dtype=[("position", "<f4", 3), ("uv", "<f4", 2)])
    elements = [(0, 2, 0, 0), (12, 1, 5, 0)]
    assert renderer.set_decl_mesh(vertices, elements, np.array((0, 1, 2), np.uint16)) == 4
    assert calls["decl"][1:3] == (3, 20) and calls["decl"][4] == 2 and calls["decl"][6:] == (3, 2)
    with pytest.raises(ValueError):
        renderer.set_decl_mesh(vertices, elements, np.array((0, 1, 3), np.uint16))
    with pytest.raises(ValueError):
        renderer.set_decl_mesh(np.zeros((3, 5), np.float32), elements, np.array((0, 1, 2), np.uint16))
    with pytest.raises(ValueError):
        renderer.set_decl_mesh(vertices, [(0, 2, 0, 0), (16, 1, 5, 0)], np.array((0, 1, 2), np.uint16))
    layout = renderer.block_layout([("WORLD", 16), ("Color", 4)])
    row = np.arange(20, dtype=np.float32)
    assert renderer.record_block_row(3, layout, row) == 11
    assert calls["block"][1:4] == (2, b"WORLD\0Color\0", [16, 4])
    np.testing.assert_array_equal(calls["block"][4], row)
    with pytest.raises(ValueError):
        renderer.record_block_row(3, layout, row[:19])
    with pytest.raises(ValueError):
        renderer.block_layout([("WORLD", 0)])
    assert renderer.record_block(3, [("WORLD", np.eye(4)), ("Color", (1, 2, 3, 4))]) == 11


def test_block_rows_wrapper_reports_partial_batches():
    import ctypes as ct
    import threading
    from types import SimpleNamespace
    calls = {}

    def record_blocks(rows, effects, count, keys, sizes, values, ids, done):
        calls["args"] = (rows, np.ctypeslib.as_array(effects, shape=(rows,)).tolist(), count,
                         np.ctypeslib.as_array(values, shape=(rows * 20,)).copy(),
                         np.ctypeslib.as_array(ids, shape=(rows,)).tolist())
        out = np.ctypeslib.as_array(ids, shape=(rows,))
        stop = calls.get("stop", rows)
        for i in range(stop):
            out[i] = 40 + i if out[i] < 0 else out[i]
        ct.cast(done, ct.POINTER(ct.c_int))[0] = stop
        return 0 if stop == rows else -1
    renderer = module.Renderer.__new__(module.Renderer)
    renderer._closed = False
    renderer._thread = threading.get_ident()
    renderer._dll = SimpleNamespace(tr_record_blocks=record_blocks, tr_last_error=lambda buf, n: 0)
    layout = renderer.block_layout([("WORLD", 16), ("Color", 4)])
    table = np.arange(60, dtype=np.float32).reshape(3, 20)
    ids, done, error = renderer.record_block_rows([3, 3, 5], layout, table, [-1, 7, -1])
    assert ids.tolist() == [40, 7, 42] and done == 3 and error is None
    assert calls["args"][:3] == (3, [3, 3, 5], 2) and calls["args"][4] == [-1, 7, -1]
    np.testing.assert_array_equal(calls["args"][3], table.reshape(-1))
    calls["stop"] = 1
    ids, done, error = renderer.record_block_rows([3, 3, 5], layout, table)
    assert done == 1 and isinstance(error, module.RendererError) and ids.tolist() == [40, -1, -1]
    with pytest.raises(ValueError):
        renderer.record_block_rows([3], layout, table)


def test_draw_arrays_convert_at_once():
    rows = np.array([(2, 3, 90, 20, 7, 0, -1, -1, 0, -1), (4, 5, 6, 7, -1, 1, 2, 3, 1, 0)], dtype=np.int64)
    from_array = module.Renderer._draws(rows)
    from_list = module.Renderer._draws([tuple(r) for r in rows.tolist()])
    assert bytes(from_array) == bytes(from_list) and from_array[1].texture_transform == 0
    with pytest.raises(ValueError):
        module.Renderer._draws(np.array([(0, 1, 0, 1, -2, 0, -1, -1, 0, -1)]))
