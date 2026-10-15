"""ALO reader on a small synthetic model built here (no game files)."""

import struct

import numpy as np
import pytest

from tededit import alo


def chunk(ident, payload, container=False):
    return struct.pack("<II", ident, len(payload) | (0x80000000 if container else 0)) + payload


def mini(ident, payload):
    return bytes((ident, len(payload))) + payload


def cstring(text):
    return text.encode("latin-1") + b"\0"


def bone(name, parent, matrix_rows, visible=True, billboard=None):
    head = struct.pack("<II", 0xFFFFFFFF if parent is None else parent, int(visible))
    ident = 0x205
    if billboard is not None:
        head += struct.pack("<I", billboard)
        ident = 0x206
    data = head + struct.pack("<12f", *np.asarray(matrix_rows, dtype=np.float32).ravel())
    return chunk(0x202, chunk(0x203, cstring(name)) + chunk(ident, data), True)


def param(kind, name, value):
    if kind == alo.PARAM_TEXTURE:
        encoded = cstring(value)
    elif kind == alo.PARAM_FLOAT:
        encoded = struct.pack("<f", value)
    else:
        encoded = struct.pack(f"<{len(value)}f", *value)
    return chunk(kind, mini(1, cstring(name)) + mini(2, encoded))


def vertices(positions, colours=None):
    records = np.zeros(len(positions), dtype=alo.MASTER_VERTEX)
    records["position"] = positions
    records["normal"] = (0, 0, 1)
    records["uv"][:, 0] = np.asarray(positions)[:, :2] / 10
    records["colour"] = (1, 1, 1, 1) if colours is None else colours
    return records


def mesh(name, shader, fmt, records, indices, params=(), hidden=False, collision=False,
         bounds=((-1, -1, -1), (1, 1, 1))):
    info = struct.pack("<I6fIII", 1, *bounds[0], *bounds[1], 0, int(hidden), int(collision))
    material = chunk(0x10100, chunk(0x10101, cstring(shader)) + b"".join(params), True)
    geometry = chunk(0x10000, chunk(0x10001, struct.pack("<II", len(records), len(indices) // 3))
                     + chunk(0x10002, cstring(fmt)) + chunk(0x10007, records.tobytes())
                     + chunk(0x10004, np.asarray(indices, dtype="<u2").tobytes()), True)
    return chunk(0x400, chunk(0x401, cstring(name)) + chunk(0x402, info) + material + geometry, True)


def connection(obj, bone_index):
    return chunk(0x602, mini(2, struct.pack("<I", obj)) + mini(3, struct.pack("<I", bone_index)))


IDENTITY_ROWS = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0))


def sky_alo(sun_distance=4000., dome_lift=360.):
    """A dome (Skydome.fx) on a lifted bone and a sun quad on a billboard bone."""
    dome_positions = np.array(((-500, -500, 0), (500, -500, 0), (0, 500, 0), (0, 0, 400)), dtype=np.float32)
    colours = np.array(((1, .5, .25, 1), (0, 0, 0, 0), (.2, .4, .6, .8), (1, 1, 1, 1)), dtype=np.float32)
    quad = np.array(((-100, 0, -100), (100, 0, -100), (100, 0, 100), (-100, 0, 100)), dtype=np.float32)
    skeleton = chunk(0x200, chunk(0x201, struct.pack("<I", 3) + bytes(124))
                     + bone("Root", None, IDENTITY_ROWS)
                     + bone("GeoSphere01", 0, ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, dome_lift)))
                     + bone("sun_billboard", 0, ((1, 0, 0, sun_distance), (0, 1, 0, 0), (0, 0, 1, 0)),
                            billboard=7), True)
    dome = mesh("GeoSphere01", "Skydome.fx", "alD3dVertNU2C", vertices(dome_positions, colours),
                (0, 1, 3, 1, 2, 3), (param(alo.PARAM_FLOAT4, "Emissive", (.5, .5, .5, 0)),
                                     param(alo.PARAM_FLOAT, "CloudScale", 5.),
                                     param(alo.PARAM_TEXTURE, "BaseTexture", "W_Sky.tga"),
                                     param(alo.PARAM_TEXTURE, "CloudTexture", "W_Clouds.tga")))
    sun = mesh("sun_billboard", "MeshAdditive.fx", "alD3dVertNU2", vertices(quad), (0, 1, 2, 0, 2, 3),
               (param(alo.PARAM_TEXTURE, "BaseTexture", "W_Sun.tga"),
                param(alo.PARAM_FLOAT4, "Color", (1, 1, 1, 1))))
    hidden = mesh("Hidden", "Skydome.fx", "alD3dVertNU2C", vertices(dome_positions), (0, 1, 2), hidden=True)
    lod = mesh("GeoSphere01_LOD1", "Skydome.fx", "alD3dVertNU2C", vertices(dome_positions), (0, 1, 2))
    connections = chunk(0x600, chunk(0x601, struct.pack("<II", 4, 0)) + connection(0, 1) + connection(1, 2)
                        + connection(2, 0) + connection(3, 1)
                        + chunk(0x603, mini(5, cstring("p_stars")) + mini(6, struct.pack("<I", 2))), True)
    return skeleton + dome + sun + hidden + lod + connections


def test_parses_meshes_materials_and_skeleton():
    model = alo.parse_alo(sky_alo())
    assert [m.name for m in model.meshes] == ["GeoSphere01", "sun_billboard", "Hidden", "GeoSphere01_LOD1"]
    dome = model.meshes[0].submeshes[0]
    assert dome.shader == "Skydome.fx" and dome.vertex_format == "alD3dVertNU2C"
    assert dome.textures == {"BaseTexture": "W_Sky.tga", "CloudTexture": "W_Clouds.tga"}
    params = {p.name: p for p in dome.params}
    assert params["Emissive"].kind == "float4" and params["Emissive"].value == (.5, .5, .5, 0)
    assert params["CloudScale"].kind == "float" and params["CloudScale"].value == 5.
    assert dome.indices.tolist() == [0, 1, 3, 1, 2, 3]
    assert [b.name for b in model.bones] == ["Root", "GeoSphere01", "sun_billboard"]
    assert model.bones[2].billboard == 7 and model.bones[1].billboard == 0
    assert model.connections == {0: 1, 1: 2, 2: 0, 3: 1}
    assert model.proxies == (("p_stars", 2),)
    np.testing.assert_allclose(model.mesh_transform(0)[3, :3], (0, 0, 360))
    np.testing.assert_allclose(model.mesh_transform(1)[3, :3], (4000, 0, 0))
    assert model.meshes[2].hidden and not model.meshes[0].hidden


def test_static_selection_skips_hidden_and_lower_detail():
    model = alo.parse_alo(sky_alo())
    assert alo.static_meshes(model) == [0, 1]
    assert alo.static_meshes(model, lod=1) == [3]


def test_bone_matrices_compose_parent_first():
    rows = ((0, -1, 0, 10), (1, 0, 0, 0), (0, 0, 1, 0))  # Rz(90) then +10 x
    data = (chunk(0x200, bone("Root", None, rows) + bone("Child", 0, ((1, 0, 0, 5), (0, 1, 0, 0), (0, 0, 1, 0))),
                  True))
    model = alo.parse_alo(data)
    point = np.array((1., 0., 0., 1.)) @ model.bone_world(1)
    # Child +5 x, then the root's rotation and translation: (6, 0) -> (0, 6) + (10, 0).
    np.testing.assert_allclose(point[:3], (10, 6, 0), atol=1e-6)


def test_engine_vertices_match_the_fvf_layouts():
    model = alo.parse_alo(sky_alo())
    fvf, out = alo.engine_vertices(model.meshes[0].submeshes[0])
    assert fvf == 338 and out.dtype.itemsize == 36
    # D3DCOLOR by truncation (OBSERVED byte-equal to the editor's vertex buffer).
    assert out["colour"].tolist() == [0xFFFF7F3F, 0, 0xCC336699, 0xFFFFFFFF]
    np.testing.assert_allclose(out["uv0"][1], (50, -50))
    fvf, out = alo.engine_vertices(model.meshes[1].submeshes[0])
    assert fvf == 274 and out.dtype.itemsize == 32
    assert alo.vertex_layout("alD3dVertRSkinNU2") is None


@pytest.mark.parametrize("damage", [lambda d: d[:-3], lambda d: d[:4] + struct.pack("<I", 0xFFFFFFF0) + d[8:]])
def test_malformed_data_raises_alo_error(damage):
    with pytest.raises(alo.AloError):
        alo.parse_alo(damage(sky_alo()))


def test_out_of_range_indices_are_rejected():
    data = mesh("Bad", "Skydome.fx", "alD3dVertNU2C", vertices(np.zeros((3, 3))), (0, 1, 5))
    with pytest.raises(alo.AloError, match="out of range"):
        alo.parse_alo(data)


def test_b4i4_skins_upload_in_the_rskin_layout():
    assert alo.skin_upload_format("alD3dVertB4I4NU2") == "alD3dVertRSkinNU2"
    assert alo.skin_upload_format("alD3dVertB4I4NU2U3U3") == "alD3dVertRSkinNU2U3U3"
    assert alo.skin_upload_format("alD3dVertNU2") == "alD3dVertNU2"


def test_short_packing_truncates_and_wraps_like_the_engine():
    # (short)(int)(x * scale): toward zero, then the low 16 bits.
    values = np.array([0.5, -0.5, 1.99999, 8.25, -8.25, 3e9, np.nan], dtype=np.float32)
    packed = alo._short(values, 4096)
    assert packed.dtype == np.int16
    assert packed.tolist() == [2048, -2048, 8191, 33792 - 65536, -33792 + 65536, 0, 0]
    assert alo._low16([70000, 5]).tolist() == [70000 - 65536, 5]
