"""Map objects (pass44): types, placement, colour, constants and ObjectScene
with a fake native renderer. No game files."""

import struct
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tededit import alo
from tededit.d3d import objects as module
from tededit.d3d import objects_scene as scene_module
from tededit.d3d.camera import EditorCamera
from tededit.d3d.renderer import CLEAR_DEPTH_DRAW, RendererError, UnknownParameterError
from tededit.d3d.terrain_lighting import terrain_lighting
from tededit.model import ObjectInfo
from test_alo import IDENTITY_ROWS, bone, chunk, connection, cstring, mesh, mini, param, vertices
from test_d3d_sky import FakeGameData
from test_ui_smoke import synthetic_model

QUAD = np.array(((-10, -10, 0), (10, -10, 0), (10, 10, 0), (-10, 10, 0)), dtype=np.float32)
QUAD_INDICES = (0, 1, 2, 0, 2, 3)


def building_alo():
    """A light before the meshes (object numbering), two damage variants, a
    mesh without a variant on a wind billboard bone, an additive glow with a
    float4 Color, a shadow volume, a tree, a skinned mesh and a hidden mesh."""
    skeleton = chunk(0x200, chunk(0x201, struct.pack("<I", 3) + bytes(124))
                     + bone("Root", None, IDENTITY_ROWS)
                     + bone("Body", 0, ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 10)))
                     + bone("FLAG", 0, ((1, 0, 0, 5), (0, 1, 0, 0), (0, 0, 1, 20)), billboard=5), True)
    bump = (param(alo.PARAM_FLOAT4, "Colorization", (1, 1, 1, 1)), param(alo.PARAM_TEXTURE, "BaseTexture", "W_Body.tga"),
            param(alo.PARAM_FLOAT4, "Diffuse", (.5, .5, .5, 1)))
    meshes = [mesh("Body_ALT0", "MeshBumpColorize.fx", "alD3dVertNU2U3U3", vertices(QUAD + (0, 0, 0)), QUAD_INDICES, bump),
              mesh("Body_ALT1", "MeshBumpColorize.fx", "alD3dVertNU2U3U3", vertices(QUAD + (1, 0, 0)), QUAD_INDICES, bump),
              mesh("Flag", "MeshGloss.fx", "alD3dVertNU2", vertices(QUAD + (2, 0, 0)), QUAD_INDICES,
                   (param(alo.PARAM_TEXTURE, "BaseTexture", "W_Flag.tga"),)),
              mesh("Glow", "MeshAdditive.fx", "alD3dVertNU2", vertices(QUAD + (3, 0, 0)), QUAD_INDICES,
                   (param(alo.PARAM_FLOAT4, "Color", (1, 1, 1, 0)),)),
              mesh("Shadow", "MeshShadowVolume.fx", "alD3dVertN", vertices(QUAD + (4, 0, 0)), QUAD_INDICES),
              mesh("Leaves", "Tree.fx", "alD3dVertNU2", vertices(QUAD + (5, 0, 0)), QUAD_INDICES),
              mesh("Arm", "RSkinGloss.fx", "alD3dVertRSkinNU2", vertices(QUAD + (6, 0, 0)), QUAD_INDICES),
              mesh("Hidden", "MeshGloss.fx", "alD3dVertNU2", vertices(QUAD + (7, 0, 0)), QUAD_INDICES, hidden=True),
              mesh("Collide", "MeshGloss.fx", "alD3dVertNU2", vertices(QUAD + (8, 0, 0)), QUAD_INDICES, collision=True)]
    # Object numbering: the light is object 0, so mesh i is object i + 1.
    bones = {0: 1, 1: 1, 2: 2, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0, 8: 0}
    connections = chunk(0x600, chunk(0x601, struct.pack("<II", 10, 0))
                        + b"".join(connection(i + 1, b) for i, b in bones.items()), True)
    return skeleton + chunk(0x1300, b"") + b"".join(meshes) + connections


TYPES_XML = b"""<?xml version="1.0"?>
<GameObjectFiles>
  <GenericObject Name="House">
    <Land_Model_Name>W_House.alo</Land_Model_Name>
    <Scale_Factor>2.0</Scale_Factor>
    <Land_Damage_Thresholds>1.0, 0.5</Land_Damage_Thresholds>
    <Land_Damage_Alternates>0, 1</Land_Damage_Alternates>
  </GenericObject>
  <GenericObject Name="Pad">
    <Variant_Of_Existing_Type>House</Variant_Of_Existing_Type>
    <LandBehavior>CAPTURE_POINT</LandBehavior>
  </GenericObject>
  <GenericObject Name="Plain">
    <Variant_Of_Existing_Type>House</Variant_Of_Existing_Type>
    <No_Colorization_Color>10, 20, 30, 255</No_Colorization_Color>
    <SpaceBehavior>CAPTURE_POINT</SpaceBehavior>
  </GenericObject>
  <GenericObject Name="Moon">
    <Space_Model_Name>W_House.alo</Space_Model_Name>
    <In_Background>Yes</In_Background>
  </GenericObject>
  <GenericObject Name="Broken">
    <Land_Model_Name>W_Missing.alo</Land_Model_Name>
  </GenericObject>
</GameObjectFiles>"""
FACTION_FILES = b"<FactionFiles><File>Factions.xml</File></FactionFiles>"
FACTIONS_XML = b"""<Factions>
  <Faction Name="Rebel"><Color>185, 40, 39, 255</Color><No_Colorization_Color>199, 105, 59, 255</No_Colorization_Color></Faction>
  <Faction Name="Empire"><Color>54, 134, 242, 255</Color><No_Colorization_Color>255, 255, 255, 255</No_Colorization_Color></Faction>
</Factions>"""


def game():
    return FakeGameData({"DATA/XML/OBJECTS.XML": TYPES_XML, "DATA/XML/FACTIONFILES.XML": FACTION_FILES,
                         "DATA/XML/FACTIONS.XML": FACTIONS_XML, "DATA/ART/MODELS/W_HOUSE.ALO": building_alo(),
                         "DATA/ART/TEXTURES/W_BODY.DDS": b"body", "DATA/ART/TEXTURES/W_FLAG.TGA": b"flag"})


def crc(name):
    from tededit import kernel
    return kernel.import_kernel_module("crc").eaw_crc32(name)


def assets_for(kind="land", names=("HOUSE", "PAD", "PLAIN", "MOON", "BROKEN"), cache=None, gamedata=None):
    request = module.ObjectRequest(kind, tuple(sorted(crc(n) for n in names)))
    return module.load_object_assets(gamedata or game(), request, cache)


def obj(oid, name, position=(100., 200., 5.), rotation=(0., 0., 30.), owner=0, health=1.):
    return ObjectInfo(oid, crc(name), position, rotation, False, owner, health)


# --- ALO selection and layouts -----------------------------------------------

def test_alo_numbers_meshes_after_lights_and_keeps_collision_meshes():
    model = alo.parse_alo(building_alo())
    assert model.mesh_objects == tuple(range(1, 10))
    assert model.mesh_bone(0) == 1 and model.mesh_bone(2) == 2 and model.mesh_bone(3) == 0
    np.testing.assert_allclose(model.mesh_transform(0)[3, :3], (0, 0, 10))
    names = [model.meshes[i].name for i in alo.static_meshes(model, alt=0)]
    # No _ALT suffix: every variant; collision-enabled meshes are drawn; hidden ones are not.
    assert names == ["Body_ALT0", "Flag", "Glow", "Shadow", "Leaves", "Arm", "Collide"]
    assert [model.meshes[i].name for i in alo.static_meshes(model, alt=1)][0] == "Body_ALT1"
    assert alo.mesh_alt("Body_ALT1_LOD2") == 1 and alo.mesh_alt("Flag") is None


def test_declaration_layouts_follow_the_traced_strides():
    expected = {"alD3dVertN": 24, "alD3dVertNU2": 32, "alD3dVertNU2C": 36, "alD3dVertNU2U2": 40,
                "alD3dVertNU2U3U3": 56}
    for name, stride in expected.items():
        dtype, elements = alo.declaration_layout(name)
        assert dtype.itemsize == stride
    _, elements = alo.declaration_layout("alD3dVertNU2U3U3")
    assert elements == ((0, 2, 0, 0), (12, 2, 3, 0), (24, 1, 5, 0), (32, 2, 6, 0), (44, 2, 7, 0))
    assert alo.declaration_layout("alD3dVertRSkinNU2") is None
    sub = alo.parse_alo(building_alo()).meshes[0].submeshes[0]
    out, _ = alo.declaration_vertices(sub)
    np.testing.assert_array_equal(out["position"], QUAD)
    np.testing.assert_array_equal(out["uv0"], sub.vertices["uv"][:, 0])
    with pytest.raises(alo.AloError):
        alo.declaration_vertices(sub, "alD3dVertGrass")


# --- types, factions and colour ------------------------------------------------

def test_types_resolve_through_variants_with_their_fields():
    assets = assets_for()
    house, pad, plain = (assets.types[crc(n)] for n in ("HOUSE", "PAD", "PLAIN"))
    assert (house.model, house.scale, house.thresholds, house.alternates) == ("W_House.alo", 2., (1., .5), (0, 1))
    assert pad.team_colour and pad.scale == 2. and not house.team_colour
    # A space behaviour does not make a land capture point.
    assert plain.no_colorization == (10., 20., 30.) and not plain.team_colour
    assert assets.types[crc("MOON")].model == ""  # no land model
    assert [f.name for f in assets.factions] == ["Rebel", "Empire"]
    assert set(assets.models) == {"W_HOUSE.ALO"}
    assert assets.textures == {"w_body.tga": b"body", "w_flag.tga": b"flag"}
    assert any("W_Missing.alo" in f for f in assets.failures)
    space = assets_for("space", ("MOON",))
    assert space.types[crc("MOON")].in_background


def test_cache_parses_each_model_once_across_requests():
    cache = module.ObjectAssetCache()
    first = assets_for(names=("HOUSE",), cache=cache)
    second = assets_for(names=("HOUSE", "PAD"), cache=cache)
    assert second.models["W_HOUSE.ALO"] is first.models["W_HOUSE.ALO"]
    assert second.textures["w_body.tga"] is first.textures["w_body.tga"]
    assert module.load_object_assets(game(), None).types == {}


def test_damage_alternates_follow_the_observed_rule():
    assert module.damage_alt(1., (1.,), (3,)) == 3
    assert module.damage_alt(1., (1., .5, 0.), (1, 2, 3)) == 1
    assert module.damage_alt(1., (1., .66, .33, 0.), (0, 1, 2, 3)) == 0
    assert module.damage_alt(1., (.66, .33, 0.), (1, 2, 3)) == 0
    assert module.damage_alt(None, (), ()) == 0
    assert module.damage_alt(.3, (.66, .33, 0.), (1, 2, 3)) == 2   # THEORY below 1


def test_colorization_by_behaviour_type_and_faction():
    assets = assets_for()
    house, pad, plain = (assets.types[crc(n)] for n in ("HOUSE", "PAD", "PLAIN"))
    f = assets.factions
    np.testing.assert_allclose(module.colorization(pad, 1, f), (54 / 255, 134 / 255, 242 / 255, 1))
    np.testing.assert_allclose(module.colorization(house, 0, f), (199 / 255, 105 / 255, 59 / 255, 1))
    np.testing.assert_allclose(module.colorization(plain, 1, f), (10 / 255, 20 / 255, 30 / 255, 1))
    assert module.colorization(house, 2, f) is None
    assert not module.colorization(house, None, f).flags.writeable


# --- placement -------------------------------------------------------------------

def test_object_matrix_turns_by_heading_plus_90_and_scales():
    m = module.object_matrix((1, 2, 3), (0, 0, 30), 2.)
    np.testing.assert_allclose(np.array((1, 0, 0, 0)) @ m, (2 * np.cos(np.radians(120)), 2 * np.sin(np.radians(120)), 0, 0),
                               atol=1e-12)
    np.testing.assert_allclose(m[3, :3], (1, 2, 3))
    tilted = module.object_matrix((0, 0, 0), (10, 20, 30), 1.)
    expected = module._rz(30) @ module._ry(20) @ module._rx(10) @ module._rz(90)
    np.testing.assert_allclose(tilted[:3, :3], expected.T)


def test_object_draws_place_meshes_on_their_bones_and_skip_deferred_families():
    assets = assets_for()
    draws, skipped = module.object_draws(obj(7, "PAD", owner=1), assets, wind_heading=0.)
    assert [(d.mesh, d.stem) for d in draws] == [(0, "MESHBUMPCOLORIZE"), (2, "MESHGLOSS"), (3, "MESHADDITIVE"),
                                                 (8, "MESHGLOSS")]
    assert skipped == {"tree": 1, "skinned": 1}
    body, flag, glow, _ = draws
    placement = module.object_matrix((100, 200, 5), (0, 0, 30), 2.)
    np.testing.assert_allclose(body.world, alo.parse_alo(building_alo()).mesh_transform(0) @ placement)
    # The wind billboard turns to Rz(90) whatever the heading, at the placed bone.
    np.testing.assert_allclose(flag.world[:3, :3], module._rz(90).T * 2, atol=1e-12)
    np.testing.assert_allclose(flag.world[3, :3], (np.array((5, 0, 20, 1.)) @ placement)[:3])
    # Capture points recolour MeshAdditive "Color" too.
    assert [n for n, _ in body.overrides] == ["Colorization"]
    assert [n for n, _ in glow.overrides] == ["Colorization", "Color"]
    plain, _ = module.object_draws(obj(8, "HOUSE", health=.4), assets)
    assert plain[0].mesh == 1 and [n for n, _ in plain[2].overrides] == ["Colorization"]
    assert module.object_draws(obj(9, "HOUSE", owner=5), assets) == ([], {"owner": 1})
    assert module.object_draws(obj(10, "BROKEN"), assets) == ([], {})
    lines = module.skipped_summary({"tree": 2, "grass": 0, "skinned": 1, "owner": 3})
    assert "2 tree" in lines[0] and "skinned" in lines[0] and "3 objects" in lines[1]


# --- constants -------------------------------------------------------------------

def camera():
    return EditorCamera((100, 200, 0), 34, 0, 900)


def test_draw_constants_and_their_vectorized_rows_agree():
    lighting = terrain_lighting(None)
    _, view, projection = camera().matrices(640, 480)
    draws, _ = module.object_draws(obj(7, "PAD", rotation=(5, 10, 30)), assets_for())
    rows = module.draw_constant_rows([d.world for d in draws], view, projection, camera().eye, lighting)
    assert rows.shape == (len(draws), sum(size for _, size in module.DRAW_KEYS))
    for draw, row in zip(draws, rows):
        single = module.draw_constants(draw.world, view, projection, camera().eye, lighting)
        offset = 0
        for key, size in module.DRAW_KEYS:
            np.testing.assert_allclose(row[offset:offset + size], single[key].reshape(-1), rtol=2e-5, atol=1e-4)
            offset += size
        world = draw.world
        light = lighting.constants["m_light0Vector"][:3] @ np.linalg.inv(world[:3, :3])
        np.testing.assert_allclose(single["DIR_LIGHT_OBJ_VEC_0"][:3], light / np.linalg.norm(light), atol=1e-6)
        np.testing.assert_allclose(single["EYE_OBJ_POSITION"], (*(np.append(camera().eye, 1) @ np.linalg.inv(world))[:3], 1),
                                   rtol=1e-5)


def test_frame_constants_use_the_background_light_context():
    lighting = terrain_lighting(None)
    _, view, projection = camera().matrices(640, 480)
    from tededit.d3d.water import fow_texgen
    fow = fow_texgen(20, 30)
    scene = module.frame_constants(view, projection, camera().eye, lighting, fow)
    np.testing.assert_array_equal(scene["SPH_LIGHT_ALL"], lighting.constants["m_sphAll"])
    np.testing.assert_array_equal(scene["FOW_TEX_V"], fow[1])
    np.testing.assert_allclose(scene["VIEWPROJECTION"], view @ projection)
    background = module.frame_constants(view, projection, camera().eye, lighting, None, background=True)
    from tededit.d3d.sky import sky_sph
    from tededit.d3d.terrain_lighting import sph_matrices
    np.testing.assert_allclose(background["SPH_LIGHT_ALL"], sky_sph(lighting, "background"))
    np.testing.assert_allclose(background["SPH_LIGHT_FILL"], sph_matrices([], lighting.ambient))
    assert "FOW_TEX_U" not in background and background["LIGHT_SCALE"].tolist() == [1, 1, 1, 1]


def test_visibility_and_transparent_order():
    _, view, projection = camera().matrices(640, 480)
    near = SimpleNamespace(centre=np.array((100., 200., 0.)), radius=5.)
    far = SimpleNamespace(centre=np.array((100., 900., 0.)), radius=5.)
    behind = SimpleNamespace(centre=np.array((100., -5000., 0.)), radius=5.)
    assert module.visible([near, far, behind], view, projection).tolist() == [True, True, False]
    assert module.back_to_front([near, far], camera().eye) == [1, 0]


# --- the scene ----------------------------------------------------------------------

class ObjectRenderer:
    """Records the calls ObjectScene makes; effect strings per shader name."""

    STRINGS = {b"MeshAdditive.fx": {"_ALAMO_RENDER_PHASE": "Transparent", "_ALAMO_VERTEX_TYPE": "alD3dVertNU2"},
               b"MeshGloss.fx": {"_ALAMO_RENDER_PHASE": "Opaque", "_ALAMO_VERTEX_TYPE": "alD3dVertNU2"},
               b"MeshBumpColorize.fx": {"_ALAMO_RENDER_PHASE": "Opaque", "_ALAMO_VERTEX_TYPE": "alD3dVertNU2U3U3"}}
    PARAMETERS = {"Colorization", "BaseTexture", "Diffuse", "Color", "FOW_TEXTURE", "TIME"}

    def __init__(self):
        self.next_id = 0
        self.effects, self.meshes, self.textures, self.blocks, self.targets = {}, {}, {}, {}, {}
        self.values, self.presets, self.released, self.rendered = {}, {}, [], []
        self.fail_effect = None
        self.cube_shaders = set()

    def _id(self):
        self.next_id += 1
        return self.next_id

    def load_effect(self, data):
        if self.fail_effect is not None and data == self.fail_effect[0]:
            raise self.fail_effect[1]
        resource = self._id()
        self.effects[resource] = data
        return resource

    def select_engine_technique(self, effect):
        assert effect in self.effects

    def effect_string(self, effect, key):
        value = self.STRINGS.get(self.effects[effect], {}).get(key)
        if value is None:
            raise UnknownParameterError(key, -2)
        return value

    def set_decl_mesh(self, vertices, elements, indices):
        resource = self._id()
        self.meshes[resource] = (vertices, elements, indices)
        return resource

    def _set(self, effect, key, value):
        if key == "SKY_CUBE_TEXTURE" and self.effects[effect] in self.cube_shaders:
            self.values[effect, key] = value
            return
        if key not in self.PARAMETERS:
            raise UnknownParameterError(key, -2)
        self.values[effect, key] = value

    set_vector = set_float_array = set_texture = _set

    def load_texture(self, data):
        resource = self._id()
        self.textures[resource] = data
        return resource

    def create_target(self, width, height, cube=False):
        resource = self._id()
        self.targets[resource] = (width, height, cube)
        return resource

    def render_target(self, target, draws, argb=0, face=0):
        self.rendered.append((target, face, argb, list(draws)))
        return True

    def block_layout(self, keys):
        return SimpleNamespace(keys=[k for k, _ in keys], sizes=[s for _, s in keys])

    def record_block_row(self, effect, layout, row):
        assert len(row) == sum(layout.sizes)
        resource = self._id()
        values, offset = {}, 0
        for key, size in zip(layout.keys, layout.sizes):
            values[key] = np.array(row[offset:offset + size])
            offset += size
        self.blocks[resource] = (effect, values)
        return resource

    def delete_param_block(self, block):
        self.released.append(("block", block))
        del self.blocks[block]

    def set_render_state_preset(self, preset, pairs):
        self.presets[preset] = dict(pairs)

    def release_effect(self, effect):
        self.released.append(("effect", effect))

    def release_mesh(self, mesh):
        self.released.append(("mesh", mesh))

    def release_texture(self, texture):
        self.released.append(("texture", texture))


def library(missing=()):
    def resolve(name):
        if name in missing:
            raise FileNotFoundError(name)
        return SimpleNamespace(data=name.encode())
    return SimpleNamespace(resolve=resolve)


def objects_model(objects):
    return replace(synthetic_model(), heights=np.zeros((20, 30), dtype=np.float32), objects=tuple(objects))


def make_scene(objects=None, assets=None, renderer=None, effects=None):
    renderer = renderer or ObjectRenderer()
    scene = scene_module.ObjectScene(renderer, effects or library())
    scene.set_model(objects_model(objects or (obj(7, "PAD", owner=1), obj(8, "HOUSE"))))
    scene.set_document(None)
    scene.set_lighting(terrain_lighting(None))
    scene.set_assets(assets or assets_for())
    return scene, renderer


def test_scene_draws_opaque_and_transparent_with_one_effect_per_material():
    scene, renderer = make_scene()
    scene.sync(camera(), 640, 480, 2., budget=None)
    assert scene.pending == 0 and scene.background_draws == []
    opaque, transparent = scene.opaque_draws, scene.transparent_draws
    shaders = [renderer.effects[d[0]] for d in opaque]
    assert sorted(shaders) == sorted([b"MeshBumpColorize.fx", b"MeshGloss.fx", b"MeshGloss.fx"] * 2)
    assert [renderer.effects[d[0]] for d in transparent] == [b"MeshAdditive.fx"] * 2
    # Materials are shared between objects: one effect per (model, mesh, sub-mesh).
    assert len({d[0] for d in opaque + transparent}) == 4
    assert all(d[5] == scene_module.OBJECT_PRESET for d in opaque)
    assert all(d[5] == scene_module.OBJECT_TRANSPARENT_PRESET for d in transparent)
    assert renderer.presets[scene_module.OBJECT_PRESET][168] == 7
    assert renderer.presets[scene_module.OBJECT_TRANSPARENT_PRESET][168] == 15
    assert renderer.presets[scene_module.OBJECT_PRESET][22] == 2
    # Per-draw blocks carry the object's own world and colour.
    body = next(d for d in opaque if renderer.effects[d[0]] == b"MeshBumpColorize.fx"
                and renderer.blocks[d[4]][1]["Colorization"][0] < .5)
    values = renderer.blocks[body[4]][1]
    np.testing.assert_allclose(values["Colorization"], (54 / 255, 134 / 255, 242 / 255, 1), rtol=1e-6)
    _, view, projection = camera().matrices(640, 480)
    world = values["WORLD"].reshape(4, 4)
    np.testing.assert_allclose(values["WORLDVIEWPROJECTION"].reshape(4, 4), world @ view @ projection, rtol=1e-4,
                               atol=1e-3)
    glow = renderer.blocks[transparent[0][4]][1]
    assert "Color" in glow or "Color" in renderer.blocks[transparent[1][4]][1]
    # The ALO material and textures bind once on the material effect.
    effect = body[0]
    assert renderer.values[effect, "Diffuse"].tolist() == [.5, .5, .5, 1]
    assert renderer.textures[renderer.values[effect, "BaseTexture"]] == b"body"
    assert renderer.values[effect, "TIME"].tolist() == [2.]
    vertices, elements, _ = renderer.meshes[body[1]]
    assert vertices.dtype.itemsize == 56 and elements[3] == (32, 2, 6, 0)
    assert any("2 tree" in line and "2 skinned" in line for line in scene.status)


def test_scene_uploads_within_its_budget_and_streams_the_rest(monkeypatch):
    clock = iter(np.arange(0, 100, .02))
    monkeypatch.setattr(scene_module.time, "perf_counter", lambda: next(clock))
    scene, renderer = make_scene()
    scene.sync(camera(), 640, 480)
    first = len(scene.draws)
    assert scene.pending > 0
    for _ in range(10):
        scene.sync(camera(), 640, 480)
    assert scene.pending == 0 and len(scene.draws) > first


def test_scene_rerecords_only_changed_objects_and_new_cameras():
    scene, renderer = make_scene()
    scene.sync(camera(), 640, 480, budget=None)
    blocks = dict(renderer.blocks)
    scene.sync(camera(), 640, 480)
    assert renderer.blocks == blocks and not [r for r in renderer.released if r[0] == "block"]
    effects = dict(renderer.effects)
    moved = obj(8, "HOUSE", position=(150., 250., 5.))
    scene.set_model(objects_model((obj(7, "PAD", owner=1), moved)))
    scene.sync(camera(), 640, 480)
    changed = {b for b in blocks if b not in renderer.blocks}
    assert changed and all(renderer.blocks.get(b) is None for b in changed)
    kept = [b for b in blocks if b in renderer.blocks]
    assert len(kept) == len(changed)  # the other object's blocks survived
    assert renderer.effects == effects  # no material was rebuilt
    turned = replace(camera(), yaw_deg=40)
    scene.sync(turned, 640, 480)
    assert not set(blocks) & set(renderer.blocks)


def test_scene_hides_reports_failures_and_retries_after_a_reset():
    renderer = ObjectRenderer()
    renderer.fail_effect = (b"MeshGloss.fx", RendererError("bad bytecode"))
    scene, _ = make_scene(renderer=renderer)
    scene.sync(camera(), 640, 480, budget=None)
    assert any("MeshGloss.fx" in line and "bad bytecode" in line for line in scene.status)
    assert {renderer.effects[d[0]] for d in scene.draws} == {b"MeshBumpColorize.fx", b"MeshAdditive.fx"}
    scene.set_visible(False)
    scene.sync(camera(), 640, 480)
    assert scene.draws == []
    scene.set_visible(True)
    # A pending device reset propagates and the material is retried.
    renderer.fail_effect = (b"MeshAdditive.fx", RendererError("reset", -4))
    scene2, _ = make_scene(renderer=renderer)
    with pytest.raises(RendererError):
        scene2.sync(camera(), 640, 480, budget=None)
    renderer.fail_effect = None
    scene2.sync(camera(), 640, 480, budget=None)
    assert any(renderer.effects[d[0]] == b"MeshAdditive.fx" for d in scene2.transparent_draws)
    missing, _ = make_scene(effects=library(missing=("MeshAdditive.fx",)))
    missing.sync(camera(), 640, 480, budget=None)
    assert missing.transparent_draws == [] and any("unavailable" in line for line in missing.status)


def test_new_assets_keep_unchanged_materials_and_reload_drops_one_shader():
    cache = module.ObjectAssetCache()
    scene, renderer = make_scene(assets=assets_for(names=("HOUSE", "PAD"), cache=cache))
    scene.sync(camera(), 640, 480, budget=None)
    effects = set(renderer.effects)
    scene.set_assets(assets_for(names=("HOUSE", "PAD", "PLAIN"), cache=cache))
    scene.sync(camera(), 640, 480, budget=None)
    assert not [r for r in renderer.released if r[0] == "effect"] and set(renderer.effects) == effects
    assert scene.reload_effect("MeshGloss.fx") and not scene.reload_effect("Nothing.fx")
    scene.sync(camera(), 640, 480, budget=None)
    released = {renderer.effects[e] for kind, e in renderer.released if kind == "effect"}
    assert released == {b"MeshGloss.fx"}
    assert any(renderer.effects[d[0]] == b"MeshGloss.fx" for d in scene.opaque_draws)


def test_background_objects_and_the_reflection_cube():
    renderer = ObjectRenderer()
    renderer.cube_shaders = {b"MeshBumpColorize.fx"}
    space = assets_for("space", ("MOON",))
    scene = scene_module.ObjectScene(renderer, library())
    scene.set_model(replace(synthetic_model(), heights=None, objects=(obj(3, "MOON", owner=0),)))
    sky = SimpleNamespace(clear_colour=(1., 0., 0.), cube_draws=lambda face: [("sky", face)])
    scene.set_sky(sky)
    scene.set_assets(space)
    scene.sync(camera(), 640, 480, budget=None)
    assert scene.background_draws and scene.opaque_draws == [] and scene.transparent_draws == []
    block = renderer.blocks[scene.background_draws[0][4]][1]
    from tededit.d3d.sky import sky_sph
    np.testing.assert_allclose(block["SPH_LIGHT_ALL"].reshape(3, 4, 4), sky_sph(scene.lighting, "background"))
    cube = [t for t, spec in renderer.targets.items() if spec[2]]
    assert len(cube) == 1 and [f for _, f, _, _ in renderer.rendered] == list(range(6))
    assert renderer.rendered[0][2] == 0xFFFF0000 and renderer.rendered[0][3] == [("sky", 0)]
    assert CLEAR_DEPTH_DRAW[8] == 2


def test_owner_and_health_come_from_the_transform_minis():
    from tededit import kernel
    records = []

    class Mini:
        def __init__(self, mini_id, payload):
            self.mini_id, self.payload = mini_id, payload
    fake = SimpleNamespace(_object_records=lambda ted: ["a", "b"],
                           _transform_minis=lambda record: [Mini(2, struct.pack("<I", 4)), Mini(3, struct.pack("<f", .5))]
                           if record == "a" else [Mini(2, b"bad")])
    assert kernel._owner_health(fake, None) == {0: (4, .5), 1: (None, None)}
    assert records == []


def test_cached_failures_are_reported_on_every_load():
    cache = module.ObjectAssetCache()
    first = assets_for(cache=cache)
    second = assets_for(cache=cache)
    missing = [f for f in first.failures if "W_Missing.alo" in f]
    assert missing and [f for f in second.failures if "W_Missing.alo" in f] == missing


def test_model_parts_do_not_keep_models_alive():
    import gc
    import weakref
    model = alo.parse_alo(building_alo())
    module.model_parts(model, 0)
    ref = weakref.ref(model)
    del model
    gc.collect()
    assert ref() is None
    assert not any(entry[0]() is None for entry in module._PARTS.values())


def test_a_failed_block_drops_only_its_material():
    renderer = ObjectRenderer()
    original = renderer.record_block_row
    def record(effect, layout, row):
        if renderer.effects[effect] == b"MeshAdditive.fx":
            raise RendererError("block failed")
        return original(effect, layout, row)
    renderer.record_block_row = record
    scene, _ = make_scene(renderer=renderer)
    scene.sync(camera(), 640, 480, budget=None)
    assert scene.transparent_draws == [] and len(scene.opaque_draws) == 6
    assert any("block failed" in line for line in scene.status)
    scene.sync(replace(camera(), yaw_deg=40), 640, 480)
    assert len(scene.opaque_draws) > 0


def test_unreadable_factions_still_draw_every_object():
    plain = module.ObjectType(1, "X", "W_House.alo")
    np.testing.assert_allclose(module.colorization(plain, 5, ()), (1, 1, 1, 1))
    coloured = module.ObjectType(2, "Y", "W_House.alo", no_colorization=(255., 0., 0.))
    np.testing.assert_allclose(module.colorization(coloured, 0, ()), (1, 0, 0, 1))


def test_reload_clears_failures_of_retried_materials():
    renderer = ObjectRenderer()
    original = renderer.record_block_row
    renderer.fail = True
    def record(effect, layout, row):
        if renderer.fail and renderer.effects[effect] == b"MeshAdditive.fx":
            raise RendererError("block failed")
        return original(effect, layout, row)
    renderer.record_block_row = record
    scene, _ = make_scene(renderer=renderer)
    scene.sync(camera(), 640, 480, budget=None)
    assert any("block failed" in line for line in scene.status)
    renderer.fail = False
    assert scene.reload_effect("MeshGloss.fx")
    scene.sync(replace(camera(), yaw_deg=40), 640, 480, budget=None)
    assert not any("block failed" in line for line in scene.status)
    assert scene.transparent_draws
