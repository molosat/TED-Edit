"""Map objects (pass44, pass45): types, placement, colour, constants, LOD,
skinning, wind and ObjectScene with a fake native renderer. No game files."""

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
    arm = vertices(QUAD + (6, 0, 0))
    arm["bone_index"][:, 0] = 1    # palette entry 0 is reserved (pass45)
    meshes = [mesh("Body_ALT0", "MeshBumpColorize.fx", "alD3dVertNU2U3U3", vertices(QUAD + (0, 0, 0)), QUAD_INDICES, bump),
              mesh("Body_ALT1", "MeshBumpColorize.fx", "alD3dVertNU2U3U3", vertices(QUAD + (1, 0, 0)), QUAD_INDICES, bump),
              mesh("Flag", "MeshGloss.fx", "alD3dVertNU2", vertices(QUAD + (2, 0, 0)), QUAD_INDICES,
                   (param(alo.PARAM_TEXTURE, "BaseTexture", "W_Flag.tga"),)),
              mesh("Glow", "MeshAdditive.fx", "alD3dVertNU2", vertices(QUAD + (3, 0, 0)), QUAD_INDICES,
                   (param(alo.PARAM_FLOAT4, "Color", (1, 1, 1, 0)),)),
              mesh("Shadow", "MeshShadowVolume.fx", "alD3dVertN", vertices(QUAD + (4, 0, 0)), QUAD_INDICES),
              mesh("Leaves", "Tree.fx", "alD3dVertNU2", vertices(QUAD + (5, 0, 0)), QUAD_INDICES),
              mesh("Arm", "RSkinGloss.fx", "alD3dVertRSkinNU2", arm, QUAD_INDICES),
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
    <Land_Model_Anim_Override_Name>RI_Infantry.alo</Land_Model_Anim_Override_Name>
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
  <GenericObject Name="Squad">
    <Variant_Of_Existing_Type>House</Variant_Of_Existing_Type>
    <Company_Units>Trooper, Trooper</Company_Units>
  </GenericObject>
  <GenericObject Name="Grove">
    <Land_Model_Name>W_Grove.alo</Land_Model_Name>
    <Is_Decoration>Yes</Is_Decoration>
  </GenericObject>
  <GenericObject Name="Sapling">
    <Variant_Of_Existing_Type>Grove</Variant_Of_Existing_Type>
    <Is_Decoration>No</Is_Decoration>
  </GenericObject>
  <GenericObject Name="Shield">
    <Variant_Of_Existing_Type>House</Variant_Of_Existing_Type>
    <Base_Shield_Radius>740</Base_Shield_Radius>
    <Select_Box_Scale>180</Select_Box_Scale>
    <Behavior>SELECTABLE</Behavior>
  </GenericObject>
  <GenericObject Name="Walker">
    <Variant_Of_Existing_Type>House</Variant_Of_Existing_Type>
    <Scale_Factor>1.6</Scale_Factor>
    <Select_Box_Scale>30</Select_Box_Scale>
    <Behavior>SELECTABLE</Behavior>
    <LandBehavior>WALK_LOCOMOTOR, TURRET, TARGETING</LandBehavior>
    <Targeting_Max_Attack_Distance>240.0</Targeting_Max_Attack_Distance>
    <Projectile_Types>Proj_Laser</Projectile_Types>
  </GenericObject>
  <GenericObject Name="Mortar">
    <Variant_Of_Existing_Type>Walker</Variant_Of_Existing_Type>
    <Projectile_Types>Proj_Grenade, Proj_Laser</Projectile_Types>
  </GenericObject>
  <GenericObject Name="Trooper">
    <Variant_Of_Existing_Type>House</Variant_Of_Existing_Type>
    <Behavior>SELECTABLE</Behavior>
    <LandBehavior>TARGETING</LandBehavior>
    <Targeting_Max_Attack_Distance>140.0</Targeting_Max_Attack_Distance>
    <Occlusion_Silhouette_Enabled>Yes</Occlusion_Silhouette_Enabled>
  </GenericObject>
  <Projectile Name="Proj_Laser">
    <Max_Speed>10.0</Max_Speed>
  </Projectile>
  <Projectile Name="Proj_Grenade">
    <Max_Speed>30.0</Max_Speed>
    <Projectile_Category>GRENADE</Projectile_Category>
    <Projectile_Grenade_Gravity>1.636363636</Projectile_Grenade_Gravity>
    <Projectile_Grenade_Gravity_Lob_Mod>1.0</Projectile_Grenade_Gravity_Lob_Mod>
  </Projectile>
</GameObjectFiles>"""
FACTION_FILES = b"<FactionFiles><File>Factions.xml</File></FactionFiles>"
FACTIONS_XML = b"""<Factions>
  <Faction Name="Rebel"><Color>185, 40, 39, 255</Color><No_Colorization_Color>199, 105, 59, 255</No_Colorization_Color></Faction>
  <Faction Name="Empire"><Color>54, 134, 242, 255</Color><No_Colorization_Color>255, 255, 255, 255</No_Colorization_Color></Faction>
</Factions>"""


def grove_alo():
    """Three LODs of a tree (the engine draws one per frame), an unsuffixed
    trunk drawn at every LOD and a grass tuft; 30 units tall."""
    tall = QUAD + (0, 0, 0)
    tall[:2, 2] = 30.
    crown = ((-10, -10, 0), (10, 10, 33))
    meshes = [mesh("Crown_LOD0", "Tree.fx", "alD3dVertNU2", vertices(tall), QUAD_INDICES, bounds=crown),
              mesh("Crown_LOD1", "Tree.fx", "alD3dVertNU2", vertices(tall + (0, 0, 1)), QUAD_INDICES, bounds=crown),
              mesh("Crown_LOD2", "Tree.fx", "alD3dVertNU2", vertices(tall + (0, 0, 2)), QUAD_INDICES, bounds=crown),
              mesh("Trunk", "MeshGloss.fx", "alD3dVertNU2", vertices(tall + (0, 0, 3)), QUAD_INDICES, bounds=crown),
              mesh("Tuft", "Grass.fx", "alD3dVertGrass", vertices(QUAD + (0, 0, 4)), QUAD_INDICES, bounds=crown)]
    return chunk(0x200, chunk(0x201, struct.pack("<I", 1) + bytes(124)) + bone("Root", None, IDENTITY_ROWS), True) \
        + b"".join(meshes)


def game():
    return FakeGameData({"DATA/XML/OBJECTS.XML": TYPES_XML, "DATA/XML/FACTIONFILES.XML": FACTION_FILES,
                         "DATA/XML/FACTIONS.XML": FACTIONS_XML, "DATA/ART/MODELS/W_HOUSE.ALO": building_alo(),
                         "DATA/ART/MODELS/W_GROVE.ALO": grove_alo(),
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
    assert alo.declaration_layout("alD3dVertB4I4RSkinNU2") is None
    sub = alo.parse_alo(building_alo()).meshes[0].submeshes[0]
    out, _ = alo.declaration_vertices(sub)
    np.testing.assert_array_equal(out["position"], QUAD)
    np.testing.assert_array_equal(out["uv0"], sub.vertices["uv"][:, 0])
    with pytest.raises(alo.AloError):
        alo.declaration_vertices(sub, "alD3dVertB4I4RSkinNU2")


def test_skinned_and_grass_declarations_follow_the_engine_tables():
    # pass45: engine tables 0x140f08ff0 / 09010 / 09038 / 09158.
    layouts = {"alD3dVertRSkinNU2": (24, ((0, 2, 0, 0), (12, 7, 3, 0), (20, 6, 5, 0))),
               "alD3dVertRSkinNU2C": (32, ((0, 2, 0, 0), (12, 7, 3, 0), (20, 4, 10, 0), (24, 1, 5, 0))),
               "alD3dVertRSkinNU2U3U3": (52, ((0, 2, 0, 0), (12, 7, 3, 0), (20, 1, 5, 0), (28, 2, 6, 0),
                                              (40, 2, 7, 0))),
               "alD3dVertGrass": (24, ((0, 2, 0, 0), (12, 6, 5, 0), (16, 1, 5, 1)))}
    for name, (stride, elements) in layouts.items():
        dtype, actual = alo.declaration_layout(name)
        assert dtype.itemsize == stride and actual == elements, name
    src = np.zeros(3, dtype=alo.MASTER_VERTEX)
    src["normal"] = ((-0.5248640179634094, -0.40416187047958374, -0.7491134405136108),
                     (0.9999655485153198, -0.008059858344495296, -0.001985847484320402), (0, 0, 1))
    src["uv"][:, 0] = ((0.2914533019065857, 0.872077226638794), (0.9995005130767822, 0.000499725341796875),
                       (-.5, 9.))
    src["bone_index"][:, 0] = (1, 7, 2)
    src["bone_weight"][:, :3] = (34.25, -34.0, 4.6)
    sub = alo.SubMesh("RSkinGloss.fx", "alD3dVertRSkinNU2", (), src, np.array((0, 1, 2), np.uint16), (0, 1, 2))
    out, _ = alo.declaration_vertices(sub)
    # OBSERVED (EB_TLTower, RI_Infantry): trunc(n * 16384), w the palette index; trunc(uv * 4096).
    assert out["normal_skin"].tolist() == [[-8599, -6621, -12273, 1], [16383, -132, -32, 7], [0, 0, 16384, 2]]
    # DECOMPILED (pass50): past the int16 range the value wraps (9 * 4096 = 36864).
    assert out["uv0_short"].tolist() == [[1193, 3572], [4093, 2], [-2048, 36864 - 65536]]
    grass, _ = alo.declaration_vertices(sub, "alD3dVertGrass")
    assert grass["clump"].tolist() == [[34.25, -34.0]] * 3


def test_engine_lod_and_alt_names():
    assert [alo.engine_lod(n) for n in ("A", "A_LOD0", "A_LOD2", "A_ALT1_LOD12", "A_lod1", "A_LOD")] \
        == [-1, 0, 2, 1, -1, 0]
    assert [alo.engine_alt(n) for n in ("A", "B_ALT1", "B_ALT1_LOD2", "B_ALT", "B_alt2")] == [-1, 1, 1, 0, -1]
    grove = alo.parse_alo(grove_alo())
    assert alo.max_lod(grove) == 2 and alo.max_lod(alo.parse_alo(building_alo())) == 0
    assert alo.object_meshes(grove) == [0, 1, 2, 3, 4]
    low, high = alo.model_box(grove)
    np.testing.assert_allclose(low, (-10, -10, 0))
    np.testing.assert_allclose(high, (10, 10, 33))
    house = alo.parse_alo(building_alo())
    # Hidden meshes are not drawn but count towards the box (bounds through each mesh's bone).
    assert 7 not in alo.object_meshes(house)
    np.testing.assert_allclose(np.array(alo.model_box(house)), ((-1, -1, -1), (6, 1, 21)))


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


def test_types_carry_the_range_ring_and_the_selection_box():
    # DECOMPILED FUN_14026d630 / FUN_140064720; radii OBSERVED trace_c_ranges2
    # (shield 740, AT-ST 240, SPMAT lob range 30^2 / 1.636 = 550).
    assets = assets_for(names=("HOUSE", "SHIELD", "WALKER", "MORTAR", "TROOPER"))
    house, shield, walker, mortar, trooper = (assets.types[crc(n)] for n in
                                              ("HOUSE", "SHIELD", "WALKER", "MORTAR", "TROOPER"))
    assert shield.range_radius == 740. and walker.range_radius == 240.
    assert mortar.range_radius == pytest.approx(550., abs=1e-3)
    assert trooper.range_radius == 0. and house.range_radius == 0.   # no TURRET behaviour
    # Scale_Factor x Select_Box_Scale of a SELECTABLE type (OBSERVED 48, trace_c_select_atst).
    assert walker.select_box == pytest.approx(48.) and shield.select_box == 360.
    assert house.select_box == 0. and trooper.select_box == 0.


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
    # OBSERVED pass50 (trace_objs barracks): inclusive, compared in float32,
    # so 0.66 and 0.33 read from XML reach their own alternate.
    thresholds, alternates = (1., .66, .33, 0.), (0, 1, 2, 3)
    assert [module.damage_alt(h, thresholds, alternates) for h in (.8, .66, .5, .33, .1, 0.)] == [0, 1, 1, 2, 2, 3]
    assert module.damage_alt(np.float32(.66), (np.float64(.66),), (1,)) == 1
    # Space types read the Land tags too (DECOMPILED: no Space_Damage tag).
    assert module.DAMAGE_TAGS["space"] == module.DAMAGE_TAGS["land"]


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


def test_object_draws_place_meshes_on_their_bones():
    assets = assets_for()
    draws, skipped = module.object_draws(obj(7, "PAD", owner=1), assets, wind_heading=0.)
    assert [(d.mesh, d.stem, d.kind) for d in draws] == [
        (0, "MESHBUMPCOLORIZE", "rigid"), (2, "MESHGLOSS", "rigid"), (3, "MESHADDITIVE", "rigid"),
        (5, "TREE", "tree"), (6, "RSKINGLOSS", "skin"), (8, "MESHGLOSS", "rigid")]
    assert skipped == {"shadow": 1}
    body, flag, glow, leaves, arm, _ = draws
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
    # A skinned sub-mesh draws in the rest pose: model space through its palette.
    np.testing.assert_allclose(arm.world, placement)
    palette = dict(arm.overrides)["SKINMATRIXARRAY"].reshape(24, 4, 4)
    np.testing.assert_allclose(palette[0], np.eye(4))
    np.testing.assert_allclose(palette[1:], np.repeat(placement[None], 23, axis=0), rtol=1e-6)
    # The tree bends at its box centre with the box height times Scale_Factor.
    np.testing.assert_allclose(leaves.bend, (*(np.array((2.5, 0, 10, 1)) @ placement)[:2], 2 * 22), atol=1e-9)
    assert body.bend is None and leaves.max_lod == 0 and leaves.lod == -1
    # A company draws its own model; its members are the scene's (members.py).
    squad, reasons = module.object_draws(obj(11, "SQUAD"), assets_for(names=("SQUAD",)))
    assert squad and reasons == {"shadow": 1}
    lines = module.skipped_summary({"bones": 1, "owner": 3})
    assert "24 bones" in lines[0] and "3 objects" in lines[1]


def test_lod_factor_and_choice_follow_the_engine():
    _, view, projection = camera().matrices(640, 480)
    centre = np.array((100., 200., 0.))
    near = np.array((centre, (300., 300., 300.)))
    far = np.array((centre + (0, 6000, 0), (20., 20., 20.)))
    factors = module.lod_factors(np.array((near, far)), view, projection)
    # The factor: 4 K max_i |ndc(c + e_i) - ndc(c)|^2, clamped to [0, 1].
    vp = view @ projection

    def ndc(p):
        q = np.append(p, 1) @ vp
        return q[:2] / q[3]
    expected = min(1., max(np.sum((ndc(far[0] + np.eye(3)[i] * 20) - ndc(far[0])) ** 2) for i in range(3))
                   * 4 * module.LOD_SCALE)
    assert factors[0] == 1. and factors[1] == pytest.approx(expected) and 0 < expected < 1
    assert module.chosen_lods([0., .34, .67, 1., .5], [2, 2, 2, 2, 0]).tolist() == [0, 1, 2, 2, 0]
    # Behind the eye the engine divides by w with no test (FUN_1400c4600):
    # the mirror image's factor, not a special case.
    behind = np.array((centre + (0, -9000, 0), (1., 1., 1.)))
    mirror = module.lod_factors(behind[None], view, projection)[0]

    def factor(box):
        return min(1., max(np.sum((ndc(box[0] + np.eye(3)[i] * box[1][i]) - ndc(box[0])) ** 2)
                           for i in range(3)) * 4 * module.LOD_SCALE)
    assert mirror == pytest.approx(factor(behind)) and mirror < 1
    # A point on the eye plane (w = 0) gives inf -> 1; NaN (0 / 0) gives 0.
    with np.errstate(all="ignore"):
        assert module.lod_factors(np.array(((camera().eye, (0., 0., 0.)),)), view, projection)[0] == 0.


def test_lod_hysteresis_keeps_the_last_choice():
    lods, kept = module.hysteresis_lods([.5, .5, .5, .3], [2, 2, 2, 2], [-1., .45, .58, .41], [0, 0, 2, 1])
    # New (-1) and moved by >= 0.1: re-chosen at the new factor; otherwise kept.
    assert lods.tolist() == [1, 0, 2, 0] and kept.tolist() == [.5, .45, .58, .3]
    assert module.lod_range(.4, 2) == (0, 1) and module.lod_range(.05, 2) == (0, 0)
    # A kept LOD never exceeds the model's highest (a reloaded model with fewer LODs).
    assert module.hysteresis_lods([.5], [0], [.45], [2])[0].tolist() == [0]
    assert module.lod_range(.95, 2) == (2, 2) and module.lod_range(.7, 1) == (1, 1)


def test_wind_bend_and_grass_parameters():
    wind = module.wind_vector(5.0556, 30)
    np.testing.assert_allclose(wind, (5.0556 * np.cos(np.radians(30)), 5.0556 * .5, 0), atol=1e-12)
    np.testing.assert_allclose(module.wind_grass_params(wind), (np.cos(np.radians(30)), .5, 0, 5.0556), rtol=1e-6)
    assert module.wind_grass_params((0, 0, 0)).tolist() == [0, 0, 0, 0]
    t, (cx, cy, h) = 12.92248, (250., 125., 20.)
    tau = 2 * np.pi
    amount = .5 * (np.sin(tau * t / 3 + tau * np.sin(tau * cx / 1000) * np.sin(tau * cy / 1000)) + 1)
    bend = module.wind_bend([(cx, cy, h), (cx, cy, 0.)], t, wind)
    np.testing.assert_allclose(bend[0], (*(amount * wind), 1 / h ** 2), rtol=1e-6)
    assert bend[1][3] == 0.   # deviation: no division by zero
    assert module.scene_time(28800 + 2.5) == pytest.approx(2.5)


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
    assert module.back_to_front([], camera().eye) == []


# --- the scene ----------------------------------------------------------------------

class ObjectRenderer:
    """Records the calls ObjectScene makes; effect strings per shader name."""

    STRINGS = {b"MeshAdditive.fx": {"_ALAMO_RENDER_PHASE": "Transparent", "_ALAMO_VERTEX_TYPE": "alD3dVertNU2"},
               b"Tree.fx": {"_ALAMO_RENDER_PHASE": "Transparent", "_ALAMO_VERTEX_TYPE": "alD3dVertNU2"},
               b"Grass.fx": {"_ALAMO_RENDER_PHASE": "SemiOpaque", "_ALAMO_VERTEX_TYPE": "alD3dVertGrass"},
               b"RSkinGloss.fx": {"_ALAMO_RENDER_PHASE": "Opaque", "_ALAMO_VERTEX_TYPE": "alD3dVertRSkinNU2"},
               b"MeshGloss.fx": {"_ALAMO_RENDER_PHASE": "Opaque", "_ALAMO_VERTEX_TYPE": "alD3dVertNU2"},
               b"MeshBumpColorize.fx": {"_ALAMO_RENDER_PHASE": "Opaque", "_ALAMO_VERTEX_TYPE": "alD3dVertNU2U3U3"},
               b"MeshShadowVolume.fx": {"_ALAMO_RENDER_PHASE": "Shadow", "_ALAMO_VERTEX_TYPE": "alD3dVertN"},
               b"RSkinOccludedUnit.fx": {"_ALAMO_RENDER_PHASE": "Occluded", "_ALAMO_VERTEX_TYPE": "alD3dVertRSkinNU2"},
               b"MeshOccludedUnit.fx": {"_ALAMO_RENDER_PHASE": "Occluded", "_ALAMO_VERTEX_TYPE": "alD3dVertNU2"}}
    PARAMETERS = {"Colorization", "BaseTexture", "Diffuse", "Color", "FOW_TEXTURE", "TIME"}

    def __init__(self):
        self.next_id = 0
        self.effects, self.meshes, self.textures, self.blocks, self.targets = {}, {}, {}, {}, {}
        self.values, self.presets, self.released, self.rendered = {}, {}, [], []
        self.fail_effect = None
        self.fail_block = None     # effect name -> True to fail its blocks
        self.fail_values = None    # effect name -> True to fail its frame values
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

    def set_values(self, effect, layout, row):
        if self.fail_values is not None and self.fail_values(self.effects[effect]):
            raise RendererError("values failed")
        offset = 0
        for key, size in zip(layout.keys, layout.sizes):
            self.values[effect, key] = np.array(row[offset:offset + size])
            offset += size

    def record_block_rows(self, effects, layout, table, ids=None):
        ids = [-1] * len(effects) if ids is None else [int(i) for i in ids]
        out = list(ids)
        for n, (effect, row) in enumerate(zip(effects, table)):
            effect = int(effect)
            if self.fail_block is not None and self.fail_block(self.effects[effect]):
                return np.array(out), n, RendererError("block failed")
            assert len(row) == sum(layout.sizes)
            values, offset = {}, 0
            for key, size in zip(layout.keys, layout.sizes):
                values[key] = np.array(row[offset:offset + size])
                offset += size
            if ids[n] >= 0:
                assert self.blocks[ids[n]][0] == effect
                resource = ids[n]
            else:
                resource = self._id()
            self.blocks[resource] = (effect, values)
            out[n] = resource
        return np.array(out), len(effects), None

    def delete_param_block(self, block):
        self.released.append(("block", block))
        del self.blocks[block]

    def set_render_state_preset(self, preset, pairs):
        self.presets[preset] = dict(pairs)

    def set_state_preset(self, preset, quads):
        self.presets[preset] = list(quads)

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
    assert sorted(shaders) == sorted([b"MeshBumpColorize.fx", b"MeshGloss.fx", b"MeshGloss.fx", b"RSkinGloss.fx"] * 2)
    assert sorted(renderer.effects[d[0]] for d in transparent) == [b"MeshAdditive.fx"] * 2 + [b"Tree.fx"] * 2
    # Materials are shared between objects: one effect per (model, mesh, sub-mesh).
    assert len({d[0] for d in opaque + transparent}) == 6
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
    assert any("Color" in renderer.blocks[d[4]][1] for d in transparent
               if renderer.effects[d[0]] == b"MeshAdditive.fx")
    # Skinned draws carry their palette; trees their bend at the scene clock.
    arm = next(d for d in opaque if renderer.effects[d[0]] == b"RSkinGloss.fx")
    assert renderer.blocks[arm[4]][1]["SKINMATRIXARRAY"].size == 384
    vertices, elements, _ = renderer.meshes[arm[1]]
    assert vertices.dtype.itemsize == 24 and elements[1] == (12, 7, 3, 0)
    tree = next(d for d in transparent if renderer.effects[d[0]] == b"Tree.fx")
    assert renderer.blocks[tree[4]][1]["WIND_BEND_VECTOR"].size == 4
    # The ALO material and textures bind once on the material effect.
    effect = body[0]
    assert renderer.values[effect, "Diffuse"].tolist() == [.5, .5, .5, 1]
    assert renderer.textures[renderer.values[effect, "BaseTexture"]] == b"body"
    assert renderer.values[effect, "TIME"].tolist() == [2.]
    vertices, elements, _ = renderer.meshes[body[1]]
    assert vertices.dtype.itemsize == 56 and elements[3] == (32, 2, 6, 0)
    assert scene.status == ["Object model W_Missing.alo unavailable (DATA/ART/MODELS/W_MISSING.ALO)"]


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
    before = {b: v[1]["WORLDVIEWPROJECTION"].copy() for b, v in renderer.blocks.items()}
    turned = replace(camera(), yaw_deg=40)
    scene.sync(turned, 640, 480)
    # Re-recorded in place: the same ids with the new camera's values.
    shown = {d[4] for d in scene.draws}
    assert shown and shown <= set(before)
    assert all(not np.allclose(renderer.blocks[b][1]["WORLDVIEWPROJECTION"], before[b]) for b in shown)


def test_scene_rerecords_only_trees_when_the_clock_moves():
    scene, renderer = make_scene()
    scene.sync(camera(), 640, 480, 1., budget=None)
    values = {b: {k: v.copy() for k, v in entry[1].items()} for b, entry in renderer.blocks.items()}
    scene.sync(camera(), 640, 480, 2.)
    trees = {d[4] for d in scene.draws if renderer.effects[d[0]] == b"Tree.fx"}
    assert len(trees) == 2
    for block, entry in renderer.blocks.items():
        moved = not np.array_equal(entry[1]["WIND_BEND_VECTOR"], values[block]["WIND_BEND_VECTOR"]) \
            if "WIND_BEND_VECTOR" in entry[1] else False
        assert moved == (block in trees) or not np.any(scene._wind_vector)
    assert all(renderer.values[d[0], "TIME"].tolist() == [2.] for d in scene.draws
               if (d[0], "TIME") in renderer.values)


def test_scene_draws_the_lod_the_engine_picks():
    grove = obj(20, "GROVE", position=(100., 200., 0.), rotation=(0., 0., 0.))
    scene, renderer = make_scene(objects=(grove,), assets=assets_for(names=("GROVE",)))
    scene.sync(replace(camera(), distance=60.), 640, 480, budget=None)
    names = sorted(renderer.effects[d[0]] for d in scene.draws)
    # One crown LOD, the trunk (no suffix) and the grass tuft (sorted with the transparent draws).
    assert names == [b"Grass.fx", b"MeshGloss.fx", b"Tree.fx"]
    assert len(scene.transparent_draws) == 2 and len(scene.opaque_draws) == 1
    near_crown = next(d for d in scene.draws if renderer.effects[d[0]] == b"Tree.fx")
    far = replace(camera(), distance=20000.)
    scene.sync(far, 640, 480)
    far_crown = next(d for d in scene.draws if renderer.effects[d[0]] == b"Tree.fx")
    assert far_crown[1] != near_crown[1]   # another LOD's mesh
    draws, _ = module.object_draws(grove, scene._assets)
    _, view, projection = far.matrices(640, 480)
    chosen = module.chosen_lods(module.lod_factors(draws[0].box[None], view, projection), [2])[0]
    crown = next(d for d in draws if d.lod == chosen)
    assert renderer.meshes[far_crown[1]][0]["position"][0][2] == pytest.approx(
        scene._assets.models["W_GROVE.ALO"].meshes[crown.mesh].submeshes[0].vertices["position"][0][2])


def test_scene_hides_reports_failures_and_retries_after_a_reset():
    renderer = ObjectRenderer()
    renderer.fail_effect = (b"MeshGloss.fx", RendererError("bad bytecode"))
    scene, _ = make_scene(renderer=renderer)
    scene.sync(camera(), 640, 480, budget=None)
    assert any("MeshGloss.fx" in line and "bad bytecode" in line for line in scene.status)
    assert {renderer.effects[d[0]] for d in scene.draws} == {b"MeshBumpColorize.fx", b"MeshAdditive.fx",
                                                             b"RSkinGloss.fx", b"Tree.fx",
                                                             b"MeshShadowVolume.fx"}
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
    missing, other = make_scene(effects=library(missing=("MeshAdditive.fx",)))
    missing.sync(camera(), 640, 480, budget=None)
    assert [other.effects[d[0]] for d in missing.transparent_draws] == [b"Tree.fx"] * 2
    assert any("unavailable" in line for line in missing.status)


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
    effect = scene.background_draws[0][0]
    from tededit.d3d.sky import sky_sph
    np.testing.assert_allclose(renderer.values[effect, "SPH_LIGHT_ALL"].reshape(3, 4, 4),
                               sky_sph(scene.lighting, "background"))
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
    renderer.fail_block = lambda name: name == b"MeshAdditive.fx"
    scene, _ = make_scene(renderer=renderer)
    scene.sync(camera(), 640, 480, budget=None)
    assert [renderer.effects[d[0]] for d in scene.transparent_draws] == [b"Tree.fx"] * 2
    assert len(scene.opaque_draws) == 8
    assert any("block failed" in line for line in scene.status)
    scene.sync(replace(camera(), yaw_deg=40), 640, 480)
    assert len(scene.opaque_draws) > 0
    # The frame constants set on each effect fail the same way.
    renderer = ObjectRenderer()
    renderer.fail_values = lambda name: name == b"Tree.fx"
    scene, _ = make_scene(renderer=renderer)
    scene.sync(camera(), 640, 480, budget=None)
    assert [renderer.effects[d[0]] for d in scene.transparent_draws] == [b"MeshAdditive.fx"] * 2
    assert any("values failed" in line for line in scene.status)
    frame = next(d for d in scene.opaque_draws)
    assert renderer.values[frame[0], "SPH_LIGHT_ALL"].size == 48 and "SPH_LIGHT_ALL" not in renderer.blocks[frame[4]][1]


def test_unreadable_factions_still_draw_every_object():
    plain = module.ObjectType(1, "X", "W_House.alo")
    np.testing.assert_allclose(module.colorization(plain, 5, ()), (1, 1, 1, 1))
    coloured = module.ObjectType(2, "Y", "W_House.alo", no_colorization=(255., 0., 0.))
    np.testing.assert_allclose(module.colorization(coloured, 0, ()), (1, 0, 0, 1))


def test_reload_clears_failures_of_retried_materials():
    renderer = ObjectRenderer()
    renderer.fail_block = lambda name: name == b"MeshAdditive.fx"
    scene, _ = make_scene(renderer=renderer)
    scene.sync(camera(), 640, 480, budget=None)
    assert any("block failed" in line for line in scene.status)
    renderer.fail_block = None
    assert scene.reload_effect("MeshGloss.fx")
    scene.sync(replace(camera(), yaw_deg=40), 640, 480, budget=None)
    assert not any("block failed" in line for line in scene.status)
    assert scene.transparent_draws


# --- shadow volumes (pass46) ---------------------------------------------------

def test_object_draws_keep_shadow_volumes_only_when_asked():
    assets = assets_for()
    plain, skipped = module.object_draws(obj(7, "PAD", owner=1), assets)
    assert skipped == {"shadow": 1} and not any(d.shadow for d in plain)
    with_shadows, skipped = module.object_draws(obj(7, "PAD", owner=1), assets, shadows=True)
    assert "shadow" not in skipped
    volumes = [d for d in with_shadows if d.shadow]
    assert [d.stem for d in volumes] == ["MESHSHADOWVOLUME"]
    assert [d.material for d in with_shadows if not d.shadow] == [d.material for d in plain]


def test_shadow_projection_extrusions_and_swept_bounds():
    projection = np.arange(16, dtype=np.float64).reshape(4, 4)
    biased = module.shadow_projection(projection)
    assert biased[3, 2] == projection[3, 2] + module.SHADOW_DEPTH_BIAS
    biased[3, 2] = projection[3, 2]
    np.testing.assert_array_equal(biased, projection)
    rigid = SimpleNamespace(kind=module.RIGID, world=np.diag((2., 2., 2., 1.)))
    skin = SimpleNamespace(kind=module.SKIN, world=np.diag((2., 2., 2., 1.)))
    # A rigid volume extrudes in object space (scaled), a skinned one in world space.
    np.testing.assert_allclose(module.shadow_extrusions([rigid, skin]), (400., 200.))
    lighting = SimpleNamespace(constants={"m_light0Vector": np.array((0., 0., 2., 0.))})
    centres, radii = module.shadow_bounds(np.array(((1., 2., 3.),)), np.array((5.,)), np.array((400.,)), lighting)
    np.testing.assert_allclose(centres, ((1., 2., -197.),))   # half the extrusion away from the light
    np.testing.assert_allclose(radii, (205.,))


def test_shadow_volumes_draw_as_their_own_group_with_the_shadow_phase_constants():
    scene, renderer = make_scene()
    scene.sync(camera(), 640, 480, budget=None)
    volumes = scene.shadow_draws
    assert volumes and {renderer.effects[d[0]] for d in volumes} == {b"MeshShadowVolume.fx"}
    assert all(d[5] == -1 for d in volumes)          # the effect sets every state
    assert not {d[0] for d in volumes} & {d[0] for d in scene.opaque_draws + scene.transparent_draws}
    assert scene.draws == scene.opaque_draws + volumes + scene.transparent_draws
    _, view, projection = camera().matrices(640, 480)
    biased = module.shadow_projection(projection)
    effect = volumes[0][0]
    np.testing.assert_allclose(renderer.values[effect, "SHADOW_EXTRUSION_DISTANCE"], (200, 0, 0, 0))
    np.testing.assert_allclose(renderer.values[effect, "VIEWPROJECTION"].reshape(4, 4), view @ biased,
                               rtol=1e-5, atol=1e-4)
    values = renderer.blocks[volumes[0][4]][1]
    world = values["WORLD"].reshape(4, 4)
    np.testing.assert_allclose(values["WORLDVIEWPROJECTION"].reshape(4, 4), world @ view @ biased,
                               rtol=1e-4, atol=1e-3)
    # Other effects keep the plain projection and no extrusion.
    body = scene.opaque_draws[0][0]
    np.testing.assert_allclose(renderer.values[body, "VIEWPROJECTION"].reshape(4, 4), view @ projection,
                               rtol=1e-5, atol=1e-4)
    assert (body, "SHADOW_EXTRUSION_DISTANCE") not in renderer.values
    # The Shadows layer: off leaves every other draw, on brings the volumes back.
    opaque = scene.opaque_draws
    scene.set_shadows(False)
    scene.sync(camera(), 640, 480, budget=None)
    assert scene.shadow_draws == [] and scene.opaque_draws == opaque
    scene.set_shadows(True)
    scene.sync(camera(), 640, 480, budget=None)
    assert scene.shadow_draws == volumes


def test_shadow_volume_in_another_phase_is_reported_not_drawn(monkeypatch):
    monkeypatch.setitem(ObjectRenderer.STRINGS, b"MeshShadowVolume.fx",
                        {"_ALAMO_RENDER_PHASE": "Opaque", "_ALAMO_VERTEX_TYPE": "alD3dVertN"})
    scene, _ = make_scene()
    scene.sync(camera(), 640, 480, budget=None)
    assert scene.shadow_draws == []
    assert any("MeshShadowVolume.fx" in line and "OPAQUE phase" in line for line in scene.status)


def test_sun_cards_turn_away_from_the_sun():
    world = np.eye(4)
    world[3, :3] = (10., 20., 3.)
    light = np.array((-0.539, 0.642, 0.545))           # Naboo's sun, towards the light
    m = module.sun_world(world, light, 1.2)
    away = -light[:2] / np.linalg.norm(light[:2])
    np.testing.assert_allclose(m[1, :2] / 1.2, away)    # +y points away from the sun
    np.testing.assert_allclose(m[3, :3], (10., 20., 3.))
    np.testing.assert_allclose(m[:3, :3] @ m[:3, :3].T, np.eye(3) * 1.44, atol=1e-12)
    # The card's own light vector then has x = 0 and y < 0 (OBSERVED pass46 §2).
    obj_light = module.draw_constants(m, np.eye(4), np.eye(4), (0, 0, 0),
                                      SimpleNamespace(constants={"m_light0Vector": np.append(light, 0.)}))
    vector = obj_light["DIR_LIGHT_OBJ_VEC_0"]
    assert abs(vector[0]) < 1e-6 and vector[1] < 0
    # A light straight overhead keeps the placed matrix.
    np.testing.assert_array_equal(module.sun_world(world, (0., 0., 1.)), world)


def test_a_new_sun_replaces_only_objects_with_sun_cards(monkeypatch):
    calls = []
    real = scene_module.object_draws

    def recording(obj, assets, wind=0., shadows=False, light=(0., 0., 1.), lighting=None, **kwargs):
        calls.append((obj.objectid, light))
        draws, skipped = real(obj, assets, wind, shadows=shadows, light=light, lighting=lighting, **kwargs)
        if obj.objectid == 8:
            draws = [replace(d, sun=True) for d in draws]
        return draws, skipped

    monkeypatch.setattr(scene_module, "object_draws", recording)
    scene, _ = make_scene()
    scene.sync(camera(), 640, 480, budget=None)
    calls.clear()
    lighting = terrain_lighting(None)
    sun = replace(lighting, constants={**lighting.constants, "m_light0Vector": np.array((.6, 0., .8, 0.))})
    scene.set_lighting(sun)
    scene.sync(camera(), 640, 480, budget=None)
    assert calls == [(8, (.6, 0., .8))]
    calls.clear()
    scene.set_lighting(replace(sun))                     # same sun: nothing re-placed
    scene.sync(camera(), 640, 480, budget=None)
    assert calls == []


def test_heat_phase_objects_are_their_own_farthest_first_group(monkeypatch):
    # MeshHeat's phase is "Heat" (pass47): those draws leave the scene phases
    # for the post scene, with the transparent states plus LINEAR sampling.
    monkeypatch.setitem(ObjectRenderer.STRINGS, b"MeshAdditive.fx",
                        {"_ALAMO_RENDER_PHASE": "Heat", "_ALAMO_VERTEX_TYPE": "alD3dVertNU2"})
    scene, renderer = make_scene()
    scene.sync(camera(), 640, 480, 2., budget=None)
    heat = scene.heat_draws
    assert len(heat) == 2 and all(renderer.effects[d[0]] == b"MeshAdditive.fx" for d in heat)
    assert not any(renderer.effects[d[0]] == b"MeshAdditive.fx" for d in scene.transparent_draws + scene.opaque_draws)
    assert heat[0] not in scene.draws
    assert all(d[5] == scene_module.OBJECT_HEAT_PRESET for d in heat)
    preset = renderer.presets[scene_module.OBJECT_HEAT_PRESET]
    assert (0, 0, 168, 15) in preset and (2, 0, 5, 2) in preset and (2, 0, 6, 2) in preset
    # Farthest first, as Transparent (DECOMPILED FUN_1400edd90).
    eye = camera().eye
    blocks = [d[4] for d in heat]
    world = [renderer.blocks[b][1]["WORLD"].reshape(4, 4)[3, :3] for b in blocks]
    assert np.linalg.norm(world[0] - eye) >= np.linalg.norm(world[1] - eye) - 1e-3
    # View > Heat Distortions > Heat Debug: the heat items join the
    # transparent phase's farthest-first sort (DECOMPILED, OBSERVED trace_c_heatdebug).
    scene.set_heat_debug(True)
    scene.sync(camera(), 640, 480, 2., budget=None)
    assert scene.heat_draws == [] and all(d in scene.transparent_draws for d in heat)
    transparent = scene.transparent_draws
    distance = [np.linalg.norm(renderer.blocks[d[4]][1]["WORLD"].reshape(4, 4)[3, :3] - eye) for d in transparent
                if d[4] >= 0 and "WORLD" in renderer.blocks[d[4]][1]]
    assert all(a >= b - 1e-3 for a, b in zip(distance, distance[1:]))
    scene.set_heat_debug(False)
    scene.sync(camera(), 640, 480, 2., budget=None)
    assert scene.heat_draws == heat


class FixedCloudRenderer(ObjectRenderer):
    """MeshAdditive.fx as a fixed-function technique (MeshAlpha's shape) and
    MeshGloss.fx as a TerrainMesh-phase effect. Every effect accepts the
    cloud parameters, as AlamoEngine.fxh declares them for all."""

    CLOUD = {"m_cloudTexture", "m_cloudTexU", "m_cloudTexV"}
    STRINGS = {**ObjectRenderer.STRINGS,
               b"MeshGloss.fx": {"_ALAMO_RENDER_PHASE": "TerrainMesh", "_ALAMO_VERTEX_TYPE": "alD3dVertNU2"}}

    def __init__(self):
        super().__init__()
        self.transforms, self.fixed_function = {}, []

    def effect_fixed_function(self, effect):
        return self.effects[effect] == b"MeshAdditive.fx"

    def set_fixed_function(self, world, view, projection, lights, materials):
        self.fixed_function.append((np.array(view), np.array(projection), list(lights)))

    def set_texture_transform(self, transform, matrix):
        self.transforms[transform] = np.array(matrix)

    def _set(self, effect, key, value):
        if key in self.CLOUD:
            self.values[effect, key] = value
            return
        super()._set(effect, key, value)

    set_vector = set_float_array = set_texture = _set


def test_terrain_mesh_objects_sample_the_terrain_clouds():
    from tededit.d3d.terrain_lighting import cloud_planes
    renderer = FixedCloudRenderer()
    scene, _ = make_scene(renderer=renderer)
    lighting = replace(terrain_lighting(None), cloud=(250., (5., -2.)))
    scene.set_lighting(lighting)
    scene.sync(camera(), 640, 480, 10., budget=None)
    gloss = {d[0] for d in scene.draws if renderer.effects[d[0]] == b"MeshGloss.fx"}
    assert gloss
    # White until the terrain's texture load delivers the cloud bytes, then those.
    assert all(renderer.textures[renderer.values[e, "m_cloudTexture"]] != b"clouds" for e in gloss)
    scene.set_cloud_texture(b"clouds")
    scene.sync(camera(), 640, 480, 10., budget=None)     # rebinds in sync
    for effect in gloss:
        assert renderer.textures[renderer.values[effect, "m_cloudTexture"]] == b"clouds"
    scene.set_cloud_texture(b"clouds2")
    scene.sync(camera(), 640, 480, 10., budget=None)
    assert {renderer.textures[renderer.values[e, "m_cloudTexture"]] for e in gloss} == {b"clouds2"}
    for effect in gloss:
        for key, plane in zip(("m_cloudTexU", "m_cloudTexV"), cloud_planes(scene.lighting, 10.)):
            np.testing.assert_allclose(renderer.values[effect, key], plane)
    # Only the TerrainMesh-phase effect gets them, though every effect declares them.
    assert not any(key in renderer.CLOUD for (effect, key) in renderer.values if effect not in gloss)
    # Unmoving planes are not set again.
    calls = []
    renderer.set_vector = lambda effect, key, value: calls.append(key)
    scene.sync(camera(), 640, 480, 10., budget=None)
    assert calls == []
    # The planes scroll with the unwrapped clock.
    del renderer.set_vector
    scene.sync(camera(), 640, 480, 30000., budget=None)
    effect = next(iter(gloss))
    np.testing.assert_allclose(renderer.values[effect, "m_cloudTexU"], cloud_planes(scene.lighting, 30000.)[0])


def test_fixed_function_objects_draw_with_their_world_transform():
    renderer = FixedCloudRenderer()
    scene, _ = make_scene(renderer=renderer)
    scene.sync(camera(), 640, 480, budget=None)
    fixed = [d for d in scene.draws if renderer.effects[d[0]] == b"MeshAdditive.fx"]
    assert len(fixed) == 2 and all(d[4] == -1 for d in fixed)
    _, view, projection = camera().matrices(640, 480)
    np.testing.assert_allclose(renderer.fixed_function[-1][0], view)
    worlds = {}
    for d in fixed:
        assert d[5] >= scene_module.OBJECT_FF_PRESET + 2
        quads = renderer.presets[d[5]]
        transforms = {state: value for kind, _, state, value in quads if kind == scene_module.STATE_TRANSFORM}
        np.testing.assert_allclose(renderer.transforms[transforms[scene_module.D3DTS_VIEW]], view)
        worlds[d[5]] = renderer.transforms[transforms[scene_module.D3DTS_WORLD]]
        states = {state: value for kind, _, state, value in quads if kind == scene_module.STATE_RENDER}
        assert states[168] == 15 and states[scene_module.RS["FOGVERTEXMODE"]] == 3
    # Each object at its own placement.
    expected = sorted(tuple(np.round(d.world[3, :3], 3)) for o in (obj(7, "PAD", owner=1), obj(8, "HOUSE"))
                      for d in module.object_draws(o, scene._assets)[0] if d.shader.endswith("MeshAdditive.fx"))
    assert sorted(tuple(np.round(w[3, :3], 3)) for w in worlds.values()) == expected


def test_scene_lods_keep_their_choice_within_the_hysteresis():
    grove = obj(20, "GROVE", position=(100., 200., 0.), rotation=(0., 0., 0.))
    house = obj(8, "HOUSE")
    scene, renderer = make_scene(objects=(grove, house), assets=assets_for(names=("GROVE", "HOUSE")))
    box = module.object_draws(grove, scene._assets)[0][0].box

    def at(value):
        """A camera distance where (maxLod + 1) x factor is ``value``."""
        lo, hi = 1., 1e6
        for _ in range(80):
            mid = (lo * hi) ** .5
            _, view, projection = replace(camera(), distance=mid).matrices(640, 480)
            if 3 * module.lod_factors(box[None], view, projection)[0] > value:
                lo = mid
            else:
                hi = mid
        return replace(camera(), distance=lo)

    def crown_lod(cam):
        scene.sync(cam, 640, 480, budget=None)
        crowns = {float(m.submeshes[0].vertices["position"][0][2]): int(m.name[-1])
                  for m in scene._assets.models["W_GROVE.ALO"].meshes if m.name.startswith("Crown_LOD")}
        drawn = [crowns.get(float(renderer.meshes[d[1]][0]["position"][0][2])) for d in scene.draws
                 if renderer.effects[d[0]] == b"Tree.fx"]
        (lod,) = [x for x in drawn if x is not None]
        return lod
    assert crown_lod(at(1.05)) == 1
    assert crown_lod(at(.95)) == 1          # moved 0.1 / 3 in factor: kept
    scene.set_model(objects_model((grove, obj(8, "HOUSE", position=(150., 250., 5.)))))
    assert crown_lod(at(.95)) == 1          # kept across a flat rebuild
    assert crown_lod(at(.6)) == 0           # moved past the hysteresis
    scene.set_model(objects_model((house,)))
    assert 20 not in scene._lod_state       # a deleted object forgets its choice
    scene._lod_state[8] = (.5, 1)
    scene.set_document(object())            # another map starts afresh
    assert scene._lod_state == {}


def test_a_material_that_fails_after_its_cloud_bind_is_forgotten():
    renderer = FixedCloudRenderer()
    renderer.cube_shaders = {b"MeshGloss.fx"}

    def broken(*args, **kwargs):
        raise RendererError("no cube target")
    renderer.create_target = broken
    scene, _ = make_scene(renderer=renderer)
    scene.sync(camera(), 640, 480, budget=None)
    assert scene._cloud_users == {} and any("MeshGloss" in s for s in scene.status)
    # New cloud bytes then rebind nothing (no released effect is touched).
    scene.set_cloud_texture(b"clouds")
    scene.sync(camera(), 640, 480, budget=None)


# --- idle poses (pass45 §4, pass54; Phase 6 M2) ---------------------------------

def idle_animation(rotation=(0., 0., 0., 1.), bones=(1,), frames=2):
    """A kernel Animation whose listed bones hold one constant rotation (x, y, z, w)."""
    from tededit.kernel import import_kernel_module
    anim = import_kernel_module("alamo_anim")
    channels = {b: anim.BoneChannels(f"bone{b}", None, None, None, None, 0, None, None, rotation, None, None)
                for b in bones}
    return anim.Animation(frames, 30., channels)


def test_idle_pose_samples_bone_worlds_and_falls_back_to_rest():
    model = alo.parse_alo(building_alo())
    s = c = np.sqrt(.5)
    pose = module.idle_pose(model, idle_animation((0., 0., s, c)), 0)
    assert set(pose) == {0, 1, 2}
    # Body (bone 1, child of Root): the rest translation (0, 0, 10) with a 90 degree turn about z.
    expected = np.eye(4)
    expected[:3, :3] = module._rz(90.).T
    expected[3, 2] = 10.
    np.testing.assert_allclose(pose[1], expected, atol=1e-12)
    # Bones outside the animation keep their rest world; a frame past the end clamps.
    np.testing.assert_allclose(pose[2], model.bone_world(2), atol=1e-12)
    np.testing.assert_allclose(module.idle_pose(model, idle_animation((0., 0., s, c)), 99)[1], expected, atol=1e-12)
    assert module.idle_pose(model, None, 0) == {}


def test_posed_palette_applies_bone_transforms_through_the_skin_map():
    model = alo.parse_alo(building_alo())
    placement = module.object_matrix((1., 2., 3.), (0., 0., 30.), 1.5)
    s = c = np.sqrt(.5)
    pose = module.idle_pose(model, idle_animation((0., 0., s, c)), 0)
    palette = module.posed_palette(model, placement, pose).reshape(24, 4, 4)
    np.testing.assert_allclose(palette[0], np.eye(4))
    rest = model.bone_world(1)
    np.testing.assert_allclose(palette[1], np.linalg.inv(rest) @ pose[1] @ placement, atol=1e-6)
    # Bone 2 is unchanged: inv(rest) x rest x placement.
    np.testing.assert_allclose(palette[2], placement, atol=1e-6)
    # Entries past the skeleton are the placement, as the rest-pose palette uploads.
    np.testing.assert_allclose(palette[3:], np.repeat(placement[None], 21, axis=0), atol=1e-6)
    # A sub-mesh's skin map chooses the bone of each palette entry.
    mapped = module.posed_palette(model, placement, pose, skin_map=(0, 2, 1)).reshape(24, 4, 4)
    np.testing.assert_allclose(mapped[1], placement, atol=1e-6)
    np.testing.assert_allclose(mapped[2], palette[1], atol=1e-6)
    # No pose: byte-identical to the rest-pose upload.
    assert module.posed_palette(model, placement, {}).tobytes() == module.skin_palette(placement).tobytes()
    assert module.posed_palette(model, placement, pose).dtype == np.float32


def test_member_draws_pose_rigid_parts_on_animated_bones():
    """OBSERVED trace_land (pass54 section 4.1): a member's rigid part on an
    animated bone (Tyber's held basemesh01) draws at the posed bone, not
    the rest bone; without a pose it keeps its rest world."""
    from tededit.d3d import members
    assets = assets_for(names=("HOUSE",))
    house = assets.type_named("HOUSE")
    model = assets.models[module.model_key(house)]
    member = members.MemberInstance(30, "HOUSE", module.model_key(house), "RI_INFANTRY_IDLE_00.ALA",
                                    (100., 200., 5.), 30., 1.5, 0, 1)
    s = c = np.sqrt(.5)
    pose = module.idle_pose(model, idle_animation((0., 0., s, c)), 0)
    draws, _ = module.member_draws(member, house, assets, pose=pose)
    placement = module.object_matrix((100., 200., 5.), (0., 0., 30.), 1.5)
    body = next(d for d in draws if model.meshes[d.mesh].name == "Body_ALT0")
    np.testing.assert_allclose(body.world, pose[1] @ placement, atol=1e-9)
    assert not np.allclose(body.world, model.mesh_transform(0) @ placement)
    rest, _ = module.member_draws(member, house, assets, pose={})
    np.testing.assert_allclose(next(d for d in rest if d.mesh == body.mesh).world,
                               model.mesh_transform(0) @ placement, atol=1e-9)
