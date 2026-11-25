"""Company members (pass54 §1, Phase 6 M2): the formation search, spawning,
idle frames, the type fields they read, and the objects scene's members
and silhouettes. No game files, no DLL."""

import math
import struct
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tededit.d3d import members as module
from tededit.d3d import objects
from tededit.d3d import objects_scene as scene_module
from tededit.d3d.terrain_lighting import terrain_lighting
from test_alo import chunk, mini
from test_d3d_objects import ObjectRenderer, assets_for, camera, crc, game, library, obj, objects_model

# Col_Main of EI_TROOPER.ALO, RI_INFANTRY.ALO and NI_BOTHAN.ALO (pass54 §1.2).
INFANTRY_BOX = (np.array((-3.44, -2.96, -0.02)), np.array((3.41, 2.96, 10.08)))
STEP = 1.2 * 6.85
PASSABILITY_BLOCKED = 2   # any code with a bit besides Clear (1) refuses a member


def otype(name="SQUAD", units=("TROOPER", "TROOPER"), model="EI_TROOPER.ALO", scale=5., override=""):
    return SimpleNamespace(name=name, model=model, scale=scale, company_units=tuple(units), anim_override=override)


TROOPER = otype("TROOPER", (), "EI_TROOPER.ALO", 1.5)
REBEL = otype("REBEL_TROOPER", (), "RI_INFANTRY.ALO", 1.5, "RI_INFANTRY.ALO")
NO_MODEL = otype("GHOST", (), "", 1.5)
TYPES = {"TROOPER": TROOPER, "REBEL_TROOPER": REBEL, "GHOST": NO_MODEL}


def company(oid=46812, heading=7.6, units=18, position=(1000., 1400., 0.), owner=2, name="TROOPER"):
    return obj(oid, "SQUAD", position=position, rotation=(0., 0., heading), owner=owner), otype(units=(name,) * units)


def spawn(company_and_type, *, terrain_height=lambda x, y: 0., blocked=None, frames=31, box=INFANTRY_BOX, seed=None):
    placed, squad = company_and_type
    return module.spawn_members(
        placed, squad, terrain_height=terrain_height, blocked=blocked, resolve_type=TYPES.get,
        collision_box=lambda model: box if model else None,
        frame_count=lambda animation: frames, seed=seed)


def slots(members, centre):
    """{(ring, slot)} of the members on pass45 §4's 4/8/16-slot rings (ring 0 is the centre)."""
    out = set()
    for m in members:
        d = np.subtract(m.position[:2], centre)
        ring = round(float(np.linalg.norm(d)) / STEP)
        if ring == 0:
            out.add((0, 0))
            continue
        count = {1: 4, 2: 8, 3: 16}.get(ring, 32)
        slot = (math.degrees(math.atan2(d[1], d[0])) % 360) / (360 / count)
        assert abs(slot - round(slot)) < 1e-6, (ring, slot)
        out.add((ring, int(round(slot))))
    return out


# --- the search --------------------------------------------------------------

def test_step_is_the_collision_box_width_times_1_2():
    assert module.formation_step(INFANTRY_BOX) == pytest.approx(STEP)
    # A unit box (no collision mesh): 2 x 1.2.
    assert module.formation_step(objects.UNIT_BOX) == pytest.approx(2.4)
    # The larger of width and depth.
    assert module.formation_step((np.array((-1., -4., 0.)), np.array((1., 4., 1.)))) == pytest.approx(9.6)


def test_candidates_start_at_the_centre_then_rings_of_22_5_degrees():
    first = list(module.candidates((10., 20.), 2., limit=5.))
    assert first[0] == (10., 20.)
    # Ring 1 at r = 2: 17 angles 0..360 (360 repeats 0, as the loop does), then ring 2 at r = 4; 6 >= 5 stops.
    assert len(first) == 1 + 17 * 2
    np.testing.assert_allclose(first[1], (12., 20.))
    np.testing.assert_allclose(first[2], (10. + 2 * math.cos(math.radians(22.5)), 20. + 2 * math.sin(math.radians(22.5))))
    np.testing.assert_allclose(first[17], (12., 20.), atol=1e-12)
    np.testing.assert_allclose(first[18], (14., 20.))


def test_box_xy_goes_through_abs_matrix_and_the_raw_box_does_not():
    centre, extents = module.box_xy(INFANTRY_BOX)
    np.testing.assert_allclose(centre, (-0.015, 0.))
    np.testing.assert_allclose(extents, (3.425, 2.96))
    # A placed member at heading 0: object_matrix's Rz(90) swaps the extents, scale 1.5 grows them.
    placement = objects.object_matrix((5., 6., 7.), (0., 0., 0.), 1.5)
    centre, extents = module.box_xy(INFANTRY_BOX, placement)
    np.testing.assert_allclose(extents, (1.5 * 2.96, 1.5 * 3.425))
    np.testing.assert_allclose(centre, (5., 6. - 0.015 * 1.5), atol=1e-12)


def test_free_position_takes_the_first_candidate_the_blocker_clears():
    blocked = lambda centre, extents, point: centre[1] < 1004.  # noqa: E731
    xy = module.free_position((1000., 1000.), INFANTRY_BOX, blocked)
    # The centre, 0 deg (y 1000) and 22.5 deg (y 1003.1) are blocked; 45 deg (y 1005.8) is free.
    np.testing.assert_allclose(xy, (1000. + STEP * math.cos(math.radians(45)), 1000. + STEP * math.sin(math.radians(45))))
    assert module.free_position((0., 0.), INFANTRY_BOX, lambda c, e, p: True, limit=100.) is None


def test_free_position_tests_the_candidate_point_and_the_translated_box():
    """The cell test takes the candidate itself; the box test the model box
    translated to it (its own centre offset included)."""
    offset_box = ((-1., 4., 0.), (1., 8., 2.))         # centre offset +6 on y
    seen = []
    module.free_position((1000., 1000.), offset_box, lambda c, e, p: seen.append((c, p)) or False)
    (centre, point), = seen
    assert point == (1000., 1000.) and centre == pytest.approx((1000., 1006.))


def test_blockers_cell_test_takes_the_candidate_not_the_box_centre():
    clear = np.ones((4, 4), dtype=bool)
    clear[1, 2] = False                                   # cell x 40..60, y 20..40 is not Clear
    blockers = module.Blockers(clear, ())
    # The candidate (50, 10) lies in a Clear cell although its box centre (50, 30) does not.
    assert not blockers.blocked((50., 30.), (1., 1.), (50., 10.))
    assert blockers.blocked((50., 30.), (1., 1.))         # no point: the centre's cell decides
    assert blockers.blocked((50., 10.), (1., 1.), (50., 30.))


# --- spawning ----------------------------------------------------------------

@pytest.mark.parametrize("heading,units,expected", [
    # trace_land companies replayed with their own members as the only blockers (pass54 §1.3).
    (7.6, 18, {(0, 0)} | {(2, s) for s in range(8)} | {(3, s) for s in range(1, 16, 2)} | {(4, 0)}),
    (197.6, 18, {(0, 0)} | {(2, s) for s in range(8)} | {(3, s) for s in range(1, 16, 2)} | {(4, 0)}),
    (0., 10, {(0, 0)} | {(1, s) for s in range(4)} | {(2, s) for s in range(5)}),
    (136.5, 10, {(0, 0)} | {(2, s) for s in range(8)} | {(4, 0)}),
    (96.3, 10, {(0, 0), (1, 1), (1, 3)} | {(2, s) for s in range(7)}),
])
def test_spawn_replays_trace_land_ring_fills(heading, units, expected):
    members, reports = spawn(company(heading=heading, units=units))
    assert reports == ()
    assert len(members) == units
    assert slots(members, (1000., 1400.)) == expected


def test_members_are_spawned_in_list_order_with_repeats_and_in_order_of_search():
    placed, squad = company(units=3)
    squad.company_units = ("TROOPER", "REBEL_TROOPER", "TROOPER")
    members, _ = spawn((placed, squad), terrain_height=lambda x, y: x / 100.)
    assert [m.type_name for m in members] == ["TROOPER", "REBEL_TROOPER", "TROOPER"]
    assert [m.model_file for m in members] == ["EI_TROOPER.ALO", "RI_INFANTRY.ALO", "EI_TROOPER.ALO"]
    # The first member sits at the company; the others follow the search order.
    assert members[0].position[:2] == (1000., 1400.)
    assert members[1].position[0] > members[0].position[0]


def test_members_take_scale_override_heading_ground_and_owner():
    placed, squad = company(heading=33., units=2, owner=4, name="REBEL_TROOPER")
    members, _ = spawn((placed, squad), terrain_height=lambda x, y: 0.5 * x)
    for m in members:
        assert m.company_objectid == 46812 and m.owner == 4
        assert m.scale == 1.5 and m.heading == 33.
        assert m.position[2] == pytest.approx(0.5 * m.position[0])
        assert m.model_file == "RI_INFANTRY.ALO" and m.animation == "RI_INFANTRY_IDLE_00.ALA"


def test_idle_animation_comes_from_the_override_or_the_model():
    assert module.idle_animation(TROOPER) == "EI_TROOPER_IDLE_00.ALA"
    assert module.idle_animation(REBEL) == "RI_INFANTRY_IDLE_00.ALA"
    assert module.idle_animation(otype(model="Data\\Art\\Models\\ni_bothan.alo", override="")) == "NI_BOTHAN_IDLE_00.ALA"


def test_member_spawn_degrades_and_reports():
    placed, squad = company(units=2)
    # A unit type without a land model: reported, skipped, the rest still spawn.
    squad.company_units = ("GHOST", "TROOPER", "UNKNOWN")
    members, reports = spawn((placed, squad))
    assert [m.type_name for m in members] == ["TROOPER"]
    assert reports == ("46812 SQUAD: GHOST has no land model; member 1 skipped",
                       "46812 SQUAD: UNKNOWN is not a known type; member 3 skipped")
    # A missing model: reported and skipped.
    members, reports = spawn(company(units=1), box=None)
    assert members == () and reports == ("46812 SQUAD: EI_TROOPER.ALO is not loaded; member 1 skipped",)
    # Every position blocked: reported, no member.
    members, reports = spawn(company(units=1), blocked=lambda c, e, p: True)
    assert members == () and reports == ("46812 SQUAD: no free position within 2500 for member 1",)
    # A missing idle animation: the member stands (frame 0) and is reported once per animation.
    members, reports = spawn(company(units=2), frames=None)
    assert [m.frame for m in members] == [0, 0]
    assert reports == ("46812 SQUAD: EI_TROOPER_IDLE_00.ALA is not loaded; members stand in the rest pose",)


def test_spawn_is_deterministic_per_seed():
    a, _ = spawn(company(units=6))
    b, _ = spawn(company(units=6))
    assert a == b
    assert all(0 <= m.frame < 31 for m in a)
    assert len({m.frame for m in a}) > 1
    c, _ = spawn(company(units=6), seed=7)
    assert [m.frame for m in c] != [m.frame for m in a]
    assert [m.position for m in c] == [m.position for m in a]
    # The default seed is crc32 of the objectid's text (plan Decision 5).
    import zlib
    rng = np.random.default_rng(zlib.crc32(b"46812"))
    assert [m.frame for m in a] == [module.idle_frame(rng, 31) for _ in a]


def test_external_blockers_displace_members_and_spawned_members_block_later_ones():
    placed, squad = company(heading=0., units=2)
    # Block the centre: member 1 goes to ring 1 at 0 deg, member 2 to the next free slot after it.
    members, _ = spawn((placed, squad), blocked=lambda c, e, p: abs(c[0] - 1000.) <= e[0] and abs(c[1] - 1400.) <= e[1])
    assert slots(members, (1000., 1400.)) == {(1, 0), (1, 1)}


def test_company_members_spawn_in_ascending_objectid_order_and_skip_decorations():
    """OBSERVED trace_land (pass54 section 4.1): where two formations overlap
    the lower objectid's members hold the contested slots whatever the file
    order; a decoration (Is_Decoration, the bushes and ground cover) never
    displaces a member, DECOMPILED pass54 section 1.2 (5), while any other
    object blocks with its collision box or, without a collision mesh, the
    unit box (W_GROVE has none; W_HOUSE has its Collide mesh)."""
    data = game()
    data.files["DATA/ART/MODELS/RI_INFANTRY_IDLE_00.ALA"] = idle_ala()
    assets = assets_for(names=("SQUAD", "HOUSE", "GROVE", "SAPLING"), gamedata=data)
    assert assets.types[crc("GROVE")].decoration and not assets.types[crc("SAPLING")].decoration
    heights, clear = np.zeros((20, 30), dtype=np.float32), np.ones((20, 30), dtype=np.uint16)
    later = obj(31, "SQUAD", position=(150., 200., 0.), rotation=(0., 0., 0.), owner=1)
    first = obj(30, "SQUAD", position=(150., 200., 0.), rotation=(0., 0., 0.), owner=1)
    members, reports = module.company_members((later, first), assets, heights, clear)
    assert list(members) == [30, 31] and reports == {30: (), 31: ()}
    assert members[30][0].position[:2] == (150., 200.)          # 30 spawned first: it holds the centre
    assert members[31][0].position[:2] != (150., 200.)
    grove = obj(8, "GROVE", position=(150., 200., 0.), rotation=(0., 0., 0.))
    members, _ = module.company_members((first, grove), assets, heights, clear)
    assert members[30][0].position[:2] == (150., 200.)          # the grove is a decoration: no blocker
    sapling = obj(8, "SAPLING", position=(150., 200., 0.), rotation=(0., 0., 0.))
    members, _ = module.company_members((first, sapling), assets, heights, clear)
    assert members[30][0].position[:2] != (150., 200.)          # not a decoration: its unit box blocks
    house = obj(9, "HOUSE", position=(150., 200., 0.), rotation=(0., 0., 0.))
    members, _ = module.company_members((first, house), assets, heights, clear)
    assert members[30][0].position[:2] != (150., 200.)          # the house's Collide mesh blocks the centre


def test_memberless_team_ids_lists_only_companies_that_spawn_no_member():
    """Remove All Teams' set (button_parity 32883): a company with no Clear
    cell within reach spawns no member; a non-company object is never listed."""
    assets = assets_for(names=("SQUAD", "HOUSE"))
    heights = np.zeros((20, 30), dtype=np.float32)
    all_clear = np.ones((20, 30), dtype=np.uint16)
    none_clear = np.full((20, 30), PASSABILITY_BLOCKED, dtype=np.uint16)
    placed = (obj(30, "SQUAD", position=(150., 200., 0.)), obj(9, "HOUSE", position=(400., 300., 0.)))
    assert module.memberless_team_ids(placed, assets, heights, all_clear) == []
    assert module.memberless_team_ids(placed, assets, heights, none_clear) == [30]


# --- the type fields -----------------------------------------------------------

def test_company_units_keep_order_and_repeats_and_the_override_is_read():
    assets = assets_for(names=("SQUAD", "HOUSE"))
    squad = assets.types[crc("SQUAD")]
    assert squad.company_units == ("TROOPER", "TROOPER")
    # The override is the member type's (the company's own is never read).
    assert assets.types[crc("HOUSE")].anim_override == "RI_Infantry.alo"
    assert assets_for(names=("GROVE",)).types[crc("GROVE")].anim_override == ""


def idle_ala(frames=4):
    """An ALA turning bone 1 ("Body") about z by 90 degrees x frame / (frames - 1)."""
    def quaternion(angle):
        return struct.pack("<4h", 0, 0, int(round(32767 * math.sin(angle / 2))), int(round(32767 * math.cos(angle / 2))))
    info = mini(1, struct.pack("<I", frames)) + mini(2, struct.pack("<f", 30.)) + mini(3, struct.pack("<I", 1))
    body = mini(4, b"Body\0") + mini(5, struct.pack("<I", 1)) + mini(10, struct.pack("<I", 0))
    rotations = b"".join(quaternion(math.radians(90.) * f / max(frames - 1, 1)) for f in range(frames))
    return chunk(0x1000, chunk(0x1001, info) + chunk(0x1002, chunk(0x1003, body) + chunk(0x1006, rotations), True), True)


def test_assets_load_the_members_types_models_and_idle_animations():
    data = game()
    data.files["DATA/ART/MODELS/RI_INFANTRY_IDLE_00.ALA"] = idle_ala()
    assets = assets_for(names=("SQUAD",), gamedata=data)
    # The member type (House) loads with the company, by name, with its model and animation.
    assert assets.type_named("trooper").name == "TROOPER" and "W_HOUSE.ALO" in assets.models
    assert assets.animations["RI_INFANTRY_IDLE_00.ALA"].frame_count == 4
    # Without the ALA the animation is None and reported once.
    assets = assets_for(names=("SQUAD",))
    assert assets.animations == {"RI_INFANTRY_IDLE_00.ALA": None}
    assert any("RI_INFANTRY_IDLE_00.ALA" in f for f in assets.failures)


# --- the scene ------------------------------------------------------------------

SQUAD = obj(30, "SQUAD", position=(150., 200., 0.), rotation=(0., 0., 0.), owner=1)
HOUSE = obj(8, "HOUSE", position=(400., 300., 0.))


GROVE = obj(9, "GROVE", position=(420., 330., 0.))      # a decoration without a collision mesh


def scene_for(placed=(SQUAD, HOUSE), *, gamedata=None, heights=None, ala=True, names=("SQUAD", "HOUSE")):
    data = gamedata or game()
    if ala:
        data.files["DATA/ART/MODELS/RI_INFANTRY_IDLE_00.ALA"] = idle_ala()
    renderer = ObjectRenderer()
    scene = scene_module.ObjectScene(renderer, library())
    model = objects_model(placed)
    # Clear cells everywhere (the synthetic map's codes are not).
    model = replace(model, passability=np.ones(model.heights.shape, dtype=np.uint16))
    if heights is not None:
        model = replace(model, heights=heights)
    scene.set_model(model)
    scene.set_document(None)
    scene.set_lighting(terrain_lighting(None))
    scene.set_assets(assets_for(names=names, gamedata=data))
    scene.sync(camera(), 640, 480, budget=None)   # the assets place the objects and spawn the members
    return scene, renderer


def member_ids(scene):
    return sorted(oid for oid in scene._draws if oid < 0)


def test_scene_spawns_members_for_companies_and_rebuilds_on_triggers():
    scene, renderer = scene_for()
    members = scene.members[30]
    assert len(members) == 2 and [m.type_name for m in members] == ["TROOPER", "TROOPER"]
    assert members[0].position[:2] == (150., 200.) and members[0].owner == 1 and members[0].scale == 2.
    assert len(member_ids(scene)) == 2 and all(objects.member_company(oid) == 30 for oid in member_ids(scene))
    assert scene.members[30][1].position[0] > 150.

    def rebuilt(action):
        before = scene.members.get(30)
        action()
        return scene.members.get(30) is not before
    model = scene._model
    # An unrelated edit does not re-spawn; a move, an owner change and a damage change do.
    assert not rebuilt(lambda: scene.set_model(replace(model, objects=(SQUAD, replace(HOUSE, position=(420., 300., 0.))))))
    assert rebuilt(lambda: scene.set_model(replace(model, objects=(replace(SQUAD, position=(170., 200., 0.)), HOUSE))))
    assert rebuilt(lambda: scene.set_model(replace(model, objects=(replace(SQUAD, owner=0), HOUSE))))
    assert rebuilt(lambda: scene.set_model(replace(model, objects=(replace(SQUAD, health=.2), HOUSE))))
    model = replace(model, objects=(replace(SQUAD, health=.2), HOUSE))
    # Terrain under the company re-spawns; terrain far away does not.
    near = model.heights.copy()
    near[10, 8] = 9.
    assert rebuilt(lambda: scene.set_model(replace(model, heights=near)))
    far = near.copy()
    far[19, 29] = 30.
    assert not rebuilt(lambda: scene.set_model(replace(model, heights=far)))
    assert scene.members[30][0].position[2] != 0.   # the member stands on the raised ground
    # Hide Objects on the company drops its members; off brings them back.
    scene.set_hidden_objects({30})
    assert scene.members == {} and member_ids(scene) == []
    scene.set_hidden_objects(())
    assert len(scene.members[30]) == 2
    # The status line counts them.
    assert "2 members of 1 companies" in scene.status


def test_stamps_respawn_members_as_a_full_rebuild_does_reusing_the_placed_boxes(monkeypatch):
    """Height stamps re-spawn only the companies in reach and reuse the placed
    objects' blocker boxes (members.placed_blocker_boxes, built once per set
    of placed objects); the members after every stamp equal those a scene
    built from scratch on the same terrain and objects spawns. Moving the
    house builds the boxes again."""
    squad_far = obj(31, "SQUAD", position=(520., 340., 0.), rotation=(0., 0., 30.), owner=2)
    scene, _ = scene_for((SQUAD, squad_far, HOUSE))
    builds: list[int] = []
    original = scene_module.placed_blocker_boxes
    monkeypatch.setattr(scene_module, "placed_blocker_boxes", lambda *args: builds.append(1) or original(*args))
    model = scene._model
    heights = model.heights.copy()
    # (rows, columns, raise): near SQUAD, near squad_far, then a corner out of both companies' reach.
    stamps = ((slice(9, 12), slice(6, 10), 7.), (slice(16, 19), slice(25, 28), 4.), (slice(0, 3), slice(0, 3), 9.))
    for rows, columns, rise in stamps:
        heights = heights.copy()
        heights[rows, columns] += rise
        model = replace(model, heights=heights)
        scene.set_model(model)
        assert builds == []
        fresh, _ = scene_for((SQUAD, squad_far, HOUSE), heights=heights)
        builds.clear()
        assert scene.members == fresh.members
        assert member_ids(scene) == member_ids(fresh)
    moved_house = replace(HOUSE, position=(170., 230., 0.))
    model = replace(model, objects=(SQUAD, squad_far, moved_house))
    scene.set_model(model)
    heights = heights.copy()
    heights[9:12, 6:10] += 3.
    scene.set_model(replace(model, heights=heights))
    assert builds == [1]
    fresh, _ = scene_for((SQUAD, squad_far, moved_house), heights=heights)
    assert scene.members == fresh.members


def test_members_draw_through_rskin_with_their_palettes_and_colour():
    scene, renderer = scene_for()
    scene.sync(camera(), 640, 480, budget=None)
    skinned = [d for d in scene.opaque_draws if renderer.effects[d[0]] == b"RSkinGloss.fx"]
    assert len(skinned) == 4   # the company, the house and the two members
    # Member 0 stands at the company, member 1 on ring 2 (ring 1 is inside member 0's scaled box).
    worlds = {tuple(np.round(renderer.blocks[d[4]][1]["WORLD"][12:14].astype(np.float64), 1).tolist()) for d in skinned}
    assert worlds == {(150., 200.), (154.8, 200.), (400., 300.)}
    # The members' draws: the company owner's colour (the Empire's
    # No_Colorization_Color, white, for a plain type) and a palette posed at
    # the member's frame.
    for member in scene.members[30]:
        draws = scene._draws[objects.member_id(member)]
        arm = next(d for d in draws if d.kind == objects.SKIN and not d.silhouette)
        np.testing.assert_allclose(arm.colour, (1., 1., 1., 1.), rtol=1e-6)
        assert member.owner == 1
        palette = dict(arm.overrides)["SKINMATRIXARRAY"].reshape(24, 4, 4)
        placement = objects.object_matrix(member.position, (0., 0., 0.), 2.)
        np.testing.assert_allclose(arm.world, placement)
        rest = np.allclose(palette[1], placement, atol=1e-5)
        assert rest == (member.frame == 0), (member.frame, palette[1])
        assert objects.member_company(arm.objectid) == 30
    assert {m.frame for m in scene.members[30]} <= {0, 1, 2, 3}
    assert "2 members of 1 companies" in scene.status


def test_members_never_break_the_company_draw():
    data = game()
    data.files["DATA/XML/OBJECTS.XML"] = data.files["DATA/XML/OBJECTS.XML"].replace(
        b"<Company_Units>Trooper, Trooper</Company_Units>", b"<Company_Units>Moon, Broken</Company_Units>")
    scene, renderer = scene_for(gamedata=data, ala=False)
    scene.sync(camera(), 640, 480, budget=None)
    assert scene.members == {} and member_ids(scene) == []
    assert any(d.objectid == 30 for d in scene._draws[30])
    assert any("MOON has no land model" in line for line in scene.status)
    assert any("W_MISSING.ALO is not loaded" in line for line in scene.status)


def resync(scene, occluded, monkeypatch):
    """Sync with every object occluded (True) or none (False), as a new frame would."""
    monkeypatch.setattr(scene_module, "occluded_mask",
                        lambda positions, eye, heights, **kw: np.full(len(positions), bool(occluded)))
    scene._serial += 1
    scene.sync(camera(), 640, 480, budget=None)


def test_silhouette_states_and_colour(monkeypatch):
    scene, renderer = scene_for()
    resync(scene, True, monkeypatch)
    silhouettes = scene.silhouette_draws
    assert silhouettes and all(renderer.effects[d[0]] in (b"RSkinOccludedUnit.fx", b"MeshOccludedUnit.fx")
                               for d in silhouettes)
    # Only the members (the company and house types have no Occlusion_Silhouette_Enabled).
    assert {d.objectid for d in scene._draws[30] if d.silhouette} == set()
    assert all(oid < 0 for oid, draws in scene._draws.items() if any(d.silhouette for d in draws))
    for d in silhouettes:
        values = renderer.blocks[d[4]][1]
        np.testing.assert_allclose(values["Color"], (54 / 255, 134 / 255, 242 / 255, 128 / 255), rtol=1e-6)
        assert d[5] == scene_module.OBJECT_PRESET
    assert "SKINMATRIXARRAY" in renderer.blocks[next(d for d in silhouettes
                                                     if renderer.effects[d[0]] == b"RSkinOccludedUnit.fx")[4]][1]
    # Silhouettes sit between the opaque and the shadow draws.
    draws = scene.draws
    first = min(draws.index(d) for d in silhouettes)
    assert all(draws.index(d) < first for d in scene.opaque_draws)
    assert all(draws.index(d) > first for d in scene.shadow_draws)
    # A visible member draws no silhouette.
    resync(scene, False, monkeypatch)
    assert scene.silhouette_draws == []


def test_occlusion_ray_from_cell_and_neighbours():
    heights = np.zeros((20, 30), dtype=np.float32)
    heights[:, 9:12] = 100.      # a ridge band at x 180..220
    eye = (0., 200., 150.)
    # Behind the ridge: occluded. On top of it: the rays climb to the eye.
    occluded = module.occluded_mask([(300., 200., 0.), (200., 200., 100.)], eye, heights)
    assert occluded.tolist() == [True, False]
    # A spike beside the member's cell: its own ray clears it, the (0, +1) neighbour's hits: occluded (any ray).
    spike = np.zeros((20, 30), dtype=np.float32)
    spike[11, 5] = 1000.
    assert module.occluded_mask([(300., 200., 0.)], eye, spike).tolist() == [True]
    assert module.occluded_mask([(300., 160., 0.)], eye, spike).tolist() == [False]
    assert module.occluded_mask(np.zeros((0, 3)), eye, spike).tolist() == []
    assert module.occluded_mask([(300., 200., 0.)], eye, None).tolist() == [False]


def test_hide_objects_removes_members_and_silhouettes(monkeypatch):
    scene, renderer = scene_for()
    resync(scene, True, monkeypatch)
    assert scene.silhouette_draws and member_ids(scene)
    scene.set_hidden_objects({30})
    scene.sync(camera(), 640, 480, budget=None)
    assert scene.silhouette_draws == [] and member_ids(scene) == [] and scene.members == {}
    # The whole Objects layer off: nothing is drawn; members stay spawned for the pick.
    scene.set_hidden_objects(())
    scene.set_visible(False)
    scene.sync(camera(), 640, 480, budget=None)
    assert scene.draws == [] and len(scene.members[30]) == 2
    # render_capture --no-members: no members at all.
    scene.set_visible(True)
    scene.set_members(False)
    scene.sync(camera(), 640, 480, budget=None)
    assert scene.members == {} and member_ids(scene) == [] and scene.silhouette_draws == []


def test_member_hit_resolves_to_the_company():
    scene, renderer = scene_for()
    member = scene.members[30][1]
    origin = np.array((member.position[0], member.position[1], 500.))
    assert scene.member_hit(origin, (0., 0., -1.)) == 30
    assert scene.member_hit(np.array((900., 900., 500.)), (0., 0., -1.)) is None
    scene.set_hidden_objects({30})
    assert scene.member_hit(origin, (0., 0., -1.)) is None
    scene.set_hidden_objects(())
    scene.set_visible(False)
    assert scene.member_hit(origin, (0., 0., -1.)) is None


def test_blockers_grid_matches_testing_every_box():
    rng = np.random.default_rng(7)
    boxes = [(rng.uniform(-400, 400, 2), rng.uniform(0.5, 90, 2)) for _ in range(300)]
    # Touching boxes and bucket edges are the cases a grid can get wrong.
    boxes += [((64., 0.), (10., 10.)), ((-0.0, 128.), (0., 0.))]
    blockers = module.Blockers(None, boxes)

    def brute(centre, extents):
        return any(abs(c[0] - centre[0]) <= e[0] + extents[0] and abs(c[1] - centre[1]) <= e[1] + extents[1]
                   for c, e in boxes)
    queries = [(tuple(rng.uniform(-500, 500, 2)), tuple(rng.uniform(0.1, 40, 2))) for _ in range(2000)]
    queries += [((84., 0.), (10., 10.)), ((0., 138.), (0., 10.)), ((0., 138.1), (0., 10.))]
    assert [blockers.blocked(c, e) for c, e in queries] == [brute(c, e) for c, e in queries]
    blockers.add((1000., 1000.), (5., 5.))
    assert blockers.blocked((1009., 1000.), (4., 1.)) and not blockers.blocked((1010., 1000.), (4.9, 1.))


def test_occlusion_tests_only_silhouette_objects(monkeypatch):
    scene, _renderer = scene_for(placed=(SQUAD, HOUSE, GROVE), names=("SQUAD", "HOUSE", "GROVE"))
    seen = []

    def spy(positions, eye, heights, boxes=None, own=None):
        seen.append((len(positions), len(boxes[0]), list(own)))
        return np.ones(len(positions), dtype=bool)
    monkeypatch.setattr(scene_module, "occluded_mask", spy)
    scene._serial += 1
    scene.sync(camera(), 640, 480, budget=None)
    flat = scene._flat
    with_silhouette = len(np.unique(flat.object_rows[flat.silhouette]))
    assert seen and 0 < seen[-1][0] <= with_silhouette < len(flat.anchors)
    assert scene.silhouette_draws
    # The occluders are the collision boxes of the drawn objects with a
    # collision mesh (the company, the house and both members; not the grove,
    # whose model has none), each tested position naming its own.
    tested, boxes, own = seen[-1]
    assert len(flat.anchors) == 5 and boxes == 4 and len(own) == tested and all(0 <= i < boxes for i in own)
    assert np.isnan(flat.collisions[list(flat.object_ids).index(9), 0, 0])


def test_occlusion_slab_tests_only_the_boxes_in_reach(monkeypatch):
    """A ray starts within a cell of its position and runs RAY_LENGTH, so
    only the boxes in the 3 x 3 reach buckets around a position are
    slab-tested (a box wider than WIDE, a base shield's dome, against every
    position; a position's own box never). n=150 against m=2000 random
    boxes runs in a few milliseconds (the PR body's timing)."""
    heights = np.zeros((20, 120), dtype=np.float32)
    eye = (0., 200., 60.)
    member, mate = (330., 200., 0.), (292., 200., 0.)
    far = (2000., 200., 0.)                       # five buckets away: never paired
    dome = (1200., 700., 0.)                      # wide: paired with every position its extent reaches
    centres = np.array([far, member, dome, mate])
    extents = np.array([(3., 3., 10.), (3., 3., 10.), (990., 990., 200.), (3., 3., 10.)])
    pi, bi = module._reachable_pairs([member, mate], centres, extents, own=[1, 3])
    pairs = sorted(zip(pi.tolist(), bi.tolist()))
    assert pairs == [(0, 2), (0, 3), (1, 1), (1, 2)]
    # A wide box beyond its own extent plus the reach is not paired either.
    pi, bi = module._reachable_pairs([member], centres, np.array([(3., 3., 10.)] * 2 + [(500., 500., 200.)] + [(3., 3., 10.)]), own=[1])
    assert sorted(bi.tolist()) == [3]
    # Through occluded_mask: the slab test runs on those pairs and still finds the mate.
    seen = []
    original = module._reachable_pairs

    def spy(positions, centres, extents, own=None):
        pi, bi = original(positions, centres, extents, own)
        seen.append(len(pi))
        return pi, bi
    monkeypatch.setattr(module, "_reachable_pairs", spy)
    assert module.occluded_mask([member, mate], eye, heights, boxes=(centres, extents), own=[1, 3]).tolist() == [True, False]
    assert seen == [4]
    # A ray that clips a wide box's corner: the unit stands 193 units off the
    # corner, its centre 900 away (a Euclidean cut on the centre dropped it).
    corner_heights = np.zeros((60, 60), dtype=np.float32)
    unit, wide = (636.4, 636.4, 0.), (np.array([(0., 0., 0.)]), np.array([(500., 500., 200.)]))
    pi, bi = original([unit], *wide, own=[-1])
    assert bi.tolist() == [0]
    assert module.occluded_mask([unit], (0., 0., 100.), corner_heights, boxes=wide, own=[-1]).tolist() == [True]
    # Nothing in reach: no pair, not occluded.
    assert module.occluded_mask([member], eye, heights, boxes=(centres[:1], extents[:1]), own=[-1]).tolist() == [False]
    assert seen == [4, 1, 0]


def test_occlusion_rays_hit_the_other_units_collision_boxes():
    """pass54 section 4 (THEORY): a unit is occluded when a ray from its cell
    toward the eye enters another unit's or placed object's collision box;
    its own box never counts."""
    heights = np.zeros((20, 30), dtype=np.float32)
    eye = (0., 200., 60.)
    # The mate stands toward the eye. The member's rays start at the cell corners (340, 200) and
    # (320, 200) among others: the one from (320, 200) enters the mate's box before climbing over
    # it; the mate's own rays (from (300, 200) and nearer the eye) never reach the member.
    member, mate = (330., 200., 0.), (292., 200., 0.)
    boxes = ([member, mate], [(3., 3., 10.), (3., 3., 10.)])
    # The mate stands between the member and the eye: occluded; the mate itself is not.
    assert module.occluded_mask([member, mate], eye, heights, boxes=boxes, own=[0, 1]).tolist() == [True, False]
    # Without the own-box exclusion a unit would occlude itself.
    assert module.occluded_mask([member], eye, heights, boxes=boxes).tolist() == [True]
    # A box beside the ray, or beyond the eye, does not count.
    aside = ([(300., 240., 0.)], [(3., 3., 10.)])
    assert module.occluded_mask([member], eye, heights, boxes=aside, own=[-1]).tolist() == [False]
    behind = ([(-40., 200., 0.)], [(3., 3., 10.)])
    assert module.occluded_mask([member], eye, heights, boxes=behind, own=[-1]).tolist() == [False]
    # No boxes: the terrain test alone.
    assert module.occluded_mask([member], eye, heights, boxes=(np.zeros((0, 3)), np.zeros((0, 3)))).tolist() == [False]
