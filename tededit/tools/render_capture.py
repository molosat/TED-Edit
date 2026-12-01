"""Capture game-shader terrain, decals, tracks, water, sky domes, map objects, particles, heat, bloom and the
editor's overlays on a hidden native Windows widget."""

import argparse
import math
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QWidget

from ..d3d.camera import EditorCamera, for_document, map_camera
from ..d3d.effects import EffectLibrary
from ..d3d.objects import load_object_assets, object_request
from ..d3d.objects_scene import ObjectScene
from ..d3d.overlay_scene import OverlayScene, object_rings, overlay_texture_names, select_boxes
from ..d3d.particle_scene import (ParticleAssetCache, ParticleScene, load_particle_assets, merge_far_first,
                                  object_sources, particle_request, sky_sources, weather_scenario_name)
from ..d3d.post import PostScene
from ..d3d.renderer import CLEAR_DEPTH_DRAW, DLL_PATH, Renderer
from ..d3d.shadows import ShadowScene
from ..d3d.prim_scene import PrimScene, is_prim_texture_key, prim_texture_names
from ..d3d.scene import TerrainScene, load_texture_bytes, terrain_texture_names
from ..d3d.sky import SKY_ASSETS_KEY, load_sky_assets, sky_settings
from ..d3d.sky_scene import SkyScene, is_sky_texture_key
from ..d3d.water_scene import WaterScene, is_water_texture_key, water_texture_names
from ..document import MapDocument
from ..gamedata import GameData, find_game_roots


THUMBNAIL_TEAM_COLOUR = (.5, .5, .5, 1.)


def camera_argument(value):
    if value == "map":
        return value
    try:
        pitch, yaw, tx, ty, tz, distance = map(float, value.split(","))
        return EditorCamera((tx, ty, tz), pitch, yaw, distance)
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError("Camera must be map or pitch,yaw,tx,ty,tz,distance (degrees/world units)") from exc


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Dimensions must be positive")
    return result


def _has_terrain(model):
    return model.heights is not None and min(model.heights.shape) >= 2


def brush_argument(value):
    try:
        x, y, radius = map(float, value.split(","))
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError("Brush must be x,y,radius (world units)") from exc
    if radius <= 0:
        raise argparse.ArgumentTypeError("Brush radius must be positive")
    return x, y, radius


def ids_argument(value):
    try:
        return tuple(int(v) for v in value.split(",") if v.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated object ids") from exc


def track_argument(value):
    try:
        parts = [int(v) for v in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Tracks tool must be TRACK or TRACK,POINT") from exc
    if not 1 <= len(parts) <= 2:
        raise argparse.ArgumentTypeError("Tracks tool must be TRACK or TRACK,POINT")
    return parts[0], parts[1] if len(parts) == 2 else -1


def obstacle_cells(document, root, mods=()):
    """The document's object-occupied cells, resolved as the editor window does."""
    from ..placement_tools import document_obstacle_cells
    return document_obstacle_cells(document, root, mods)


def shield_cells(document, root, mods=()):
    """The document's base-shield ring cells {(x, y): bits} (pass52)."""
    from ..placement_tools import document_shield_cells
    return document_shield_cells(document, root, mods)


def capture_object(renderer, effects, assets, type_name, views: list[tuple[int, float]]) -> list[np.ndarray]:
    """Capture one fitted type through the same ObjectScene as map captures,
    once per (size, yaw) of ``views``. One scene serves every view, so the
    type's materials upload once (a scene per view was a third of a card)."""
    from dataclasses import replace
    from types import SimpleNamespace
    from ..alo import model_box
    from ..gamedata import type_crc
    from ..model import ObjectInfo
    from ..d3d.camera import EditorCamera
    from ..d3d.objects import model_key, object_matrix

    crc = type_crc(type_name)
    otype = assets.types[crc]
    box = model_box(assets.models[model_key(otype)])
    if box is None:
        raise ValueError('Model has no finite bounds')
    low, high = (np.asarray(v, dtype=float) for v in box)
    corners = np.array([(x, y, z, 1.) for x in (low[0], high[0])
                        for y in (low[1], high[1]) for z in (low[2], high[2])])
    points = (corners @ object_matrix((0., 0., 0.), (0., 0., 0.), otype.scale))[:, :3]
    target = (points.min(axis=0) + points.max(axis=0)) * .5
    radius = max(float(np.linalg.norm(points - target, axis=1).max()), 1.)
    # Narrow perspective approximates orthographic framing without changing the
    # shared renderer's projection contract. Fit the entire bounding sphere.
    distance = radius / math.sin(math.radians(20.) / 2.) * 1.12
    obj = ObjectInfo(1, crc, (0., 0., 0.), (0., 0., 0.), False, health=1.)
    model = SimpleNamespace(objects=(obj,), heights=None)
    # Background types belong in the same fitted, foreground preview scene.
    assets = replace(assets, types={crc: replace(otype, in_background=False)},
                     factions=(), colour_override=THUMBNAIL_TEAM_COLOUR)
    scene = ObjectScene(renderer, effects)
    try:
        scene.set_model(model)
        scene.set_document(None)
        scene.set_assets(assets)
        scene.set_shadows(False)
        images = []
        for size, yaw in views:
            camera = EditorCamera(target, 25., yaw, min(distance, 59000.), fov_deg=20.,
                                  near=max(.01, distance - radius * 2.), far=distance + radius * 3.)
            scene.sync(camera, size, size, budget=None)
            draws = scene.background_draws + scene.opaque_draws + scene.transparent_draws
            if not draws:
                raise ValueError('No drawable model materials: ' + '; '.join(scene.status))
            rgba = renderer.capture(size, size, draws, clear=(.12, .16, .20))
            rgba[..., 3] = 255
            images.append(rgba)
        return images
    finally:
        scene.clear()


def capture_scene(renderer, effects, model, document, textures, camera, width, height, prims=True,
                  water=True, seconds=0., sky=True, objects=None, shadows=True, soft_shadows=False,
                  heat=True, bloom=False, passability=False, wireframe=False, obstacles=(), brush=None,
                  selection=(), track_tool=None, boundary=True, fog=True, ranges=False, heat_debug=False,
                  shields=None, particles=None, particle_seconds=None, members=True):
    """Sky background, background objects and a depth-only clear (pass44),
    terrain, prims (pass41 order), opaque objects (pass44), opaque sky,
    shadow volumes and the darken pass (pass46), water, lava or ice (pass42),
    then transparent sky (pass43) and transparent objects; returns top-down
    RGBA with alpha 255, as the window presents it. ``objects`` is an
    ObjectAssets set, or None to leave the objects (and shadows) out;
    ``shadows`` draws the objects' shadows on land maps (the editor's View
    Shadows), ``soft_shadows`` blurs them (View Soft Shadows). ``heat`` and
    ``bloom`` add the passes after the transparent phase (pass47; the
    editor's View Heat, on, and Bloom, off); ``heat_debug`` draws the heat
    objects with the transparent phase and skips the distortion (View > Heat
    Distortions > Heat Debug, pass51). The editor's overlays (pass48):
    ``passability`` and ``wireframe`` replace the terrain passes (with the
    ``obstacles`` cells as occupied and the ``shields`` ring cells
    {(x, y): bits} marked, pass52), ``brush`` (x, y, radius) draws the blob,
    ``selection`` highlights those object ids, ``track_tool`` (track, point)
    shows the Tracks tool's display (and hides the boundary), and
    ``boundary`` draws the playable-area lines that close the editor's frame,
    followed by the object range rings with ``ranges`` (View > Show Object
    Ranges, pass51).
    ``fog`` is the editor's View Fog (on); water tracks (track_type 0) draw
    right after the water (pass49). ``particles`` (ParticleAssets, None to
    leave them out) runs the particle systems for ``particle_seconds``
    (default ``seconds``) from the map's opening and draws their last frame:
    background ones after the background objects, transparent ones merged
    with the transparent objects far to near, heat ones in the heat phase
    (pass53)."""
    scene = TerrainScene(renderer, effects)
    scene.set_model(model)
    scene.set_document(document)
    # View > Wireframe and View Fog off: no fog in the frame (pass48 section 2, pass49).
    scene.set_fog_off(wireframe or not fog)
    scene.set_texture_bytes({k: v for k, v in textures.items()
                             if not is_prim_texture_key(k) and not is_water_texture_key(k)
                             and not is_sky_texture_key(k)})
    scene.sync(camera, width, height, seconds)
    for failure in scene.failures:
        print(f"Terrain: {failure}", file=sys.stderr)
    sky_scene = None
    if sky:
        sky_scene = SkyScene(renderer, effects)
        sky_scene.set_model(model)
        sky_scene.set_document(document)
        if _has_terrain(model):
            sky_scene.set_lighting(scene.lighting)
        sky_scene.set_texture_bytes(textures)
        sky_scene.sync(camera, width, height, seconds)
        for failure in sky_scene.failures:
            print(f"Sky: {failure}", file=sys.stderr)
    object_scene = None
    if objects is not None:
        object_scene = ObjectScene(renderer, effects)
        object_scene.set_model(model)
        object_scene.set_document(document)
        if _has_terrain(model):
            object_scene.set_lighting(scene.lighting)
        object_scene.set_sky(sky_scene)
        object_scene.set_cloud_texture(textures.get("cloud"))
        object_scene.set_assets(objects)
        object_scene.set_heat_debug(heat_debug)
        object_scene.set_members(members)
        # OBSERVED (trace_space): no shadow volumes on space maps.
        object_scene.set_shadows(shadows and _has_terrain(model))
        object_scene.sync(camera, width, height, seconds, budget=None)
        for failure in object_scene.status:
            print(f"Objects: {failure}", file=sys.stderr)
    darken = []
    if object_scene is not None and object_scene.shadow_draws:
        shadow_scene = ShadowScene(renderer, effects)
        shadow_scene.set_lighting(scene.lighting)
        shadow_scene.set_soft(soft_shadows)
        shadow_scene.sync()
        for failure in shadow_scene.failures:
            print(f"Shadows: {failure}", file=sys.stderr)
        darken = object_scene.shadow_draws + shadow_scene.draws(object_scene.shadow_draws)
    particle_scene = None
    if particles is not None:
        particle_scene = ParticleScene(renderer, effects)
        particle_scene.set_model(model)
        particle_scene.set_document(document)
        particle_scene.set_object_assets(objects)
        particle_scene.set_sky_assets(textures.get(SKY_ASSETS_KEY) if sky else None, sky_settings(document))
        particle_scene.set_assets(particles)
        particle_scene.set_lighting(scene.lighting if _has_terrain(model) else getattr(sky_scene, "lighting", None))
        particle_scene.warm(camera, width, height, seconds if particle_seconds is None else particle_seconds)
        for failure in particle_scene.failures:
            print(f"Particles: {failure}", file=sys.stderr)
    draws = (sky_scene.background_draws if sky_scene else [])
    background = (object_scene.background_draws if object_scene is not None else []) + (
        particle_scene.background_draws if particle_scene is not None else [])
    if background:
        draws = draws + background + [CLEAR_DEPTH_DRAW]
    types = getattr(objects, "types", None) or {}
    overlays = OverlayScene(renderer, effects)
    overlays.set_model(model)
    overlays.set_document(document)
    overlays.set_lighting(scene.lighting if _has_terrain(model) else getattr(sky_scene, "lighting", None))
    overlays.set_terrain_overlay(passability, wireframe)
    overlays.set_obstacles(obstacles, shields)
    overlays.set_boundary_visible(boundary and track_tool is None)
    overlays.set_texture_bytes(textures)
    if brush is not None:
        overlays.set_brush(brush[:2], brush[2])
    if selection:
        boxes = object_scene.object_boxes(selection, select=True) if object_scene is not None else {}
        positions = {obj.objectid: obj.position for obj in model.objects or ()}
        select = select_boxes(model.objects, types, selection)
        overlays.set_selection([(*(boxes[oid] if oid in boxes else (positions[oid], (0., 0., 0.))),
                                 select.get(oid, 0.)) for oid in selection if oid in boxes or oid in positions])
    if ranges:
        overlays.set_ranges(object_rings(model.objects, types))
    overlays.sync(camera, width, height)
    for failure in overlays.failures:
        print(f"Overlays: {failure}", file=sys.stderr)
    draws = draws + (overlays.terrain_draws or scene.draws)
    prim_scene = None
    if prims:
        prim_scene = PrimScene(renderer, effects)
        prim_scene.set_model(model)
        prim_scene.set_document(document)
        prim_scene.set_lighting(scene.lighting)
        prim_scene.set_decals(model.decals)
        prim_scene.set_tracks(model.tracks)
        prim_scene.set_texture_bytes(textures)
        if track_tool is not None:
            prim_scene.set_track_tool(True, *track_tool)
        prim_scene.sync(camera, width, height, seconds)
        for failure in prim_scene.failures:
            print(f"Prims: {failure}", file=sys.stderr)
        draws = draws + prim_scene.draws
    draws = draws + overlays.brush_draws
    if object_scene is not None:
        draws = draws + object_scene.opaque_draws + object_scene.silhouette_draws
    if sky_scene is not None:
        draws = draws + sky_scene.opaque_draws
    draws = draws + darken
    if water:
        water_scene = WaterScene(renderer, effects)
        water_scene.set_model(model)
        water_scene.set_document(document)
        water_scene.set_lighting(scene.lighting)
        water_scene.set_terrain(scene)
        water_scene.set_sky(sky_scene)
        water_scene.set_texture_bytes(textures)
        water_scene.sync(camera, width, height, seconds)
        for failure in water_scene.failures:
            print(f"Water: {failure}", file=sys.stderr)
        draws = draws + water_scene.draws
        if prim_scene is not None:
            draws = draws + prim_scene.water_track_draws
    clear = (0.12, 0.16, 0.20)
    if sky_scene is not None:
        draws = draws + sky_scene.transparent_draws
        clear = sky_scene.clear_colour or clear
    transparent = ((object_scene.transparent_draws, object_scene.transparent_distances)
                   if object_scene is not None else ([], []))
    heat_draws = (object_scene.heat_draws, object_scene.heat_distances) if object_scene is not None else ([], [])
    if particle_scene is not None:
        transparent = (merge_far_first(*transparent, particle_scene.transparent_draws,
                                       particle_scene.transparent_distances), None)
        heat_draws = (merge_far_first(*heat_draws, particle_scene.heat_draws, particle_scene.heat_distances), None)
    draws = draws + transparent[0]
    draws = draws + overlays.selection_draws
    if heat or bloom:
        post = PostScene(renderer, effects)
        post.set_heat(heat)
        post.set_bloom(bloom)
        post.set_heat_debug(heat_debug)
        post.set_lighting(scene.lighting if _has_terrain(model) else getattr(sky_scene, "lighting", None))
        post.sync(width, height)
        for failure in post.failures:
            print(f"Post: {failure}", file=sys.stderr)
        draws = draws + post.draws(heat_draws[0])
    draws = draws + overlays.boundary_draws
    rgba = renderer.capture(width, height, draws, clear=clear)
    # The frame's alpha is a by-product (the darken pass clears it); the
    # window presents opaque pixels.
    rgba[..., 3] = 255
    return rgba


def build_parser():
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=positive_int, default=1280)
    parser.add_argument("--height", type=positive_int, default=720)
    parser.add_argument("--game", type=Path)
    parser.add_argument("--mod", type=Path)
    parser.add_argument("--camera", type=camera_argument, default="map")
    parser.add_argument("--fov", type=float, default=55.0)
    parser.add_argument("--editor-stretch", action="store_true",
                        help="Reproduce the editor's 4:3 frame stretched to the image, for diffs against its captures")
    parser.add_argument("--no-prims", action="store_true", help="Draw the terrain without decals and tracks")
    parser.add_argument("--no-water", action="store_true", help="Leave out water, lava and ice")
    parser.add_argument("--no-sky", action="store_true", help="Leave out the sky domes and the map's clear colour")
    parser.add_argument("--no-objects", action="store_true", help="Leave out the map objects")
    parser.add_argument("--no-shadows", action="store_true", help="Leave out the objects' shadows")
    parser.add_argument("--soft-shadows", action="store_true",
                        help="Blur the shadows (the editor's View Soft Shadows, off by default)")
    parser.add_argument("--no-heat", action="store_true",
                        help="Leave out the heat distortion (the editor's View Heat, on by default)")
    parser.add_argument("--bloom", action="store_true", help="Add bloom (the editor's View Bloom, off by default)")
    parser.add_argument("--heat-debug", action="store_true",
                        help="The editor's View > Heat Distortions > Heat Debug (off by default)")
    parser.add_argument("--passability", action="store_true",
                        help="The editor's View Passability overlay (object-occupied cells included)")
    parser.add_argument("--wireframe", action="store_true", help="The editor's View Wireframe overlay")
    parser.add_argument("--no-fog", action="store_true", help="The editor's View Fog off (on by default)")
    parser.add_argument("--brush", type=brush_argument, help="Draw the brush blob at x,y with radius (world units)")
    parser.add_argument("--select", type=ids_argument, default=(),
                        help="Highlight these object ids (comma-separated) as selected")
    parser.add_argument("--tracks-tool", type=track_argument,
                        help="The Tracks tool's display with TRACK (and POINT) selected; hides the boundary")
    parser.add_argument("--no-boundary", action="store_true",
                        help="Leave out the playable-area boundary lines (and the range rings drawn with them)")
    parser.add_argument("--ranges", action="store_true",
                        help="The editor's View > Show Object Ranges rings (off by default)")
    parser.add_argument("--time", type=float, default=0.,
                        help="Scene clock in seconds (a trace's m_time) for wind, water and animated effects")
    parser.add_argument("--no-particles", action="store_true", help="Leave out the particle systems")
    parser.add_argument("--no-members", action="store_true",
                        help="Leave out the companies' spawned members and their silhouettes (Phase 6 M2)")
    parser.add_argument("--particle-time", type=float,
                        help="Seconds the particle systems run from the map's opening before the frame "
                             "(default: --time; at 0 no system has stepped, so none is drawn)")
    parser.add_argument("--also-no-particles", type=Path, metavar="PNG",
                        help="Also write the same scene drawn without particles to PNG, from the same loaded "
                             "scene (the bytes a separate --no-particles run gives); for the sweep's particle mask")
    return parser


def _save_png(rgba, width, height, path):
    image = QImage(rgba.data, width, height, rgba.strides[0], QImage.Format.Format_RGBA8888)
    if not image.save(str(path), "PNG"):
        raise OSError(f"Could not write PNG: {path}")


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not DLL_PATH.is_file():
        print(f"Render capture: missing {DLL_PATH}. Build native\\tedrender\\build.cmd "
              "with VS 2022 x64 and the June 2010 DirectX SDK.", file=sys.stderr)
        return 1
    widget = None
    try:
        app = QApplication.instance() or QApplication([sys.argv[0]])
        if app.platformName().lower() != "windows":
            raise RuntimeError("D3D9 capture requires Qt's windows platform; unset QT_QPA_PLATFORM")
        document = MapDocument.from_bytes(args.map.read_bytes(), path=args.map)
        model = document.to_model()
        if getattr(document, "kind", "land") != "space" and not _has_terrain(model):
            raise ValueError("Capture requires a land heightfield with at least two rows and columns")
        root = args.game or next(iter(find_game_roots()), None)
        if root is None:
            raise FileNotFoundError("No game installation found; pass --game ROOT or set TEDEDIT_GAME")
        data = GameData(root, mods=[args.mod] if args.mod else [])
        camera = map_camera(document) if args.camera == "map" else args.camera
        if camera is None:
            raise ValueError("The map has no usable saved camera; pass --camera pitch,yaw,tx,ty,tz,distance")
        camera = for_document(replace(camera, fov_deg=args.fov, editor_aspect=args.editor_stretch), document)
        names = terrain_texture_names(model, document) if _has_terrain(model) else {}
        if not args.no_prims:
            names.update(prim_texture_names(model))
        if not args.no_water:
            names.update(water_texture_names(document))
        if args.brush is not None or args.select:
            names.update(overlay_texture_names())
        textures, failures = load_texture_bytes(data, names)
        if not args.no_sky:
            settings = sky_settings(document)
            textures[SKY_ASSETS_KEY] = load_sky_assets(data, settings.request if settings else None)
        for failure in failures:
            print(f"Texture lookup: {failure}", file=sys.stderr)
        objects = None
        if not args.no_objects:
            # Types come from the unpatched XML, as the editor's (pass38 section 7).
            xml = GameData(root, patches=False, mods=[args.mod] if args.mod else [])
            objects = load_object_assets(data, object_request(model, document), xml_gamedata=xml)
        particles = None
        if not args.no_particles:
            xml = GameData(root, patches=False, mods=[args.mod] if args.mod else [])
            sources = object_sources(model, objects) + sky_sources(textures.get(SKY_ASSETS_KEY),
                                                                    sky_settings(document), model.heights)
            particles = load_particle_assets(data, particle_request(sources, weather_scenario_name(document)),
                                             ParticleAssetCache(), xml_gamedata=xml)
        obstacles, shields = (), {}
        if (args.passability or args.wireframe) and _has_terrain(model):
            obstacles = obstacle_cells(document, root, mods=[args.mod] if args.mod else [])
            shields = shield_cells(document, root, mods=[args.mod] if args.mod else [])
        effects = EffectLibrary(data)
        widget = QWidget()
        widget.setAttribute(Qt.WidgetAttribute.WA_NativeWindow)
        widget.resize(args.width, args.height)
        # winId creates the device HWND; it never needs to be shown or presented.
        options = dict(prims=not args.no_prims, water=not args.no_water, seconds=args.time, sky=not args.no_sky,
                       objects=objects, shadows=not args.no_shadows, soft_shadows=args.soft_shadows,
                       heat=not args.no_heat, bloom=args.bloom, passability=args.passability,
                       wireframe=args.wireframe, obstacles=obstacles, shields=shields, brush=args.brush,
                       selection=args.select, track_tool=args.tracks_tool, boundary=not args.no_boundary,
                       fog=not args.no_fog, ranges=args.ranges, heat_debug=args.heat_debug,
                       particle_seconds=args.particle_time, members=not args.no_members)
        with Renderer(int(widget.winId()), args.width, args.height) as renderer:
            rgba = capture_scene(renderer, effects, model, document, textures, camera,
                                 args.width, args.height, particles=particles, **options)
            without = None
            if args.also_no_particles is not None:
                # The same loaded scene drawn again without particles: every scene is rebuilt by
                # capture_scene, only the device, effects, assets and camera are shared.
                without = capture_scene(renderer, effects, model, document, textures, camera,
                                        args.width, args.height, particles=None, **options)
        _save_png(rgba, args.width, args.height, args.out)
        print(f"Captured {args.width}x{args.height}: {args.out}")
        if without is not None:
            _save_png(without, args.width, args.height, args.also_no_particles)
            print(f"Captured {args.width}x{args.height} without particles: {args.also_no_particles}")
        return 0
    except Exception as exc:
        print(f"Render capture failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if widget is not None:
            widget.close()


if __name__ == "__main__":
    raise SystemExit(main())
