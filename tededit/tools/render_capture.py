"""Capture game-shader terrain, decals, tracks, water, sky domes, map objects, heat and bloom on a hidden native
Windows widget."""

import argparse
from dataclasses import replace
from pathlib import Path
import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QWidget

from ..d3d.camera import EditorCamera, for_document, map_camera
from ..d3d.effects import EffectLibrary
from ..d3d.objects import load_object_assets, object_request
from ..d3d.objects_scene import ObjectScene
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


def capture_scene(renderer, effects, model, document, textures, camera, width, height, prims=True,
                  water=True, seconds=0., sky=True, objects=None, shadows=True, soft_shadows=False,
                  heat=True, bloom=False):
    """Sky background, background objects and a depth-only clear (pass44),
    terrain, prims (pass41 order), opaque objects (pass44), opaque sky,
    shadow volumes and the darken pass (pass46), water, lava or ice (pass42),
    then transparent sky (pass43) and transparent objects; returns top-down
    RGBA with alpha 255, as the window presents it. ``objects`` is an
    ObjectAssets set, or None to leave the objects (and shadows) out;
    ``shadows`` draws the objects' shadows on land maps (the editor's View
    Shadows), ``soft_shadows`` blurs them (View Soft Shadows). ``heat`` and
    ``bloom`` add the passes after the transparent phase (pass47; the
    editor's View Heat, on, and Bloom, off)."""
    scene = TerrainScene(renderer, effects)
    scene.set_model(model)
    scene.set_document(document)
    scene.set_texture_bytes({k: v for k, v in textures.items()
                             if not is_prim_texture_key(k) and not is_water_texture_key(k)
                             and not is_sky_texture_key(k)})
    scene.sync(camera, width, height)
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
        object_scene.set_assets(objects)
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
    draws = (sky_scene.background_draws if sky_scene else [])
    if object_scene is not None and object_scene.background_draws:
        draws = draws + object_scene.background_draws + [CLEAR_DEPTH_DRAW]
    draws = draws + scene.draws
    if prims:
        prim_scene = PrimScene(renderer, effects)
        prim_scene.set_model(model)
        prim_scene.set_document(document)
        prim_scene.set_lighting(scene.lighting)
        prim_scene.set_decals(model.decals)
        prim_scene.set_tracks(model.tracks)
        prim_scene.set_texture_bytes(textures)
        prim_scene.sync(camera, width, height)
        for failure in prim_scene.failures:
            print(f"Prims: {failure}", file=sys.stderr)
        draws = draws + prim_scene.draws
    if object_scene is not None:
        draws = draws + object_scene.opaque_draws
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
    clear = (0.12, 0.16, 0.20)
    if sky_scene is not None:
        draws = draws + sky_scene.transparent_draws
        clear = sky_scene.clear_colour or clear
    if object_scene is not None:
        draws = draws + object_scene.transparent_draws
    if heat or bloom:
        post = PostScene(renderer, effects)
        post.set_heat(heat)
        post.set_bloom(bloom)
        post.set_lighting(scene.lighting if _has_terrain(model) else getattr(sky_scene, "lighting", None))
        post.sync(width, height)
        for failure in post.failures:
            print(f"Post: {failure}", file=sys.stderr)
        draws = draws + post.draws(object_scene.heat_draws if object_scene is not None else ())
    rgba = renderer.capture(width, height, draws, clear=clear)
    # The frame's alpha is a by-product (the darken pass clears it); the
    # window presents opaque pixels.
    rgba[..., 3] = 255
    return rgba


def main(argv=None):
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
    parser.add_argument("--time", type=float, default=0.,
                        help="Scene clock in seconds (a trace's m_time) for wind, water and animated effects")
    args = parser.parse_args(argv)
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
        effects = EffectLibrary(data)
        widget = QWidget()
        widget.setAttribute(Qt.WidgetAttribute.WA_NativeWindow)
        widget.resize(args.width, args.height)
        # winId creates the device HWND; it never needs to be shown or presented.
        with Renderer(int(widget.winId()), args.width, args.height) as renderer:
            rgba = capture_scene(renderer, effects, model, document, textures, camera,
                                 args.width, args.height, prims=not args.no_prims, water=not args.no_water,
                                 seconds=args.time, sky=not args.no_sky, objects=objects,
                                 shadows=not args.no_shadows, soft_shadows=args.soft_shadows,
                                 heat=not args.no_heat, bloom=args.bloom)
        image = QImage(rgba.data, args.width, args.height, rgba.strides[0], QImage.Format.Format_RGBA8888)
        if not image.save(str(args.out), "PNG"):
            raise OSError(f"Could not write PNG: {args.out}")
        print(f"Captured {args.width}x{args.height}: {args.out}")
        return 0
    except Exception as exc:
        print(f"Render capture failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if widget is not None:
            widget.close()


if __name__ == "__main__":
    raise SystemExit(main())
