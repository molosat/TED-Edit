"""Pure terrain constants from kernel field values, following pass40 section 3."""

from __future__ import annotations

from dataclasses import dataclass, fields as dataclass_fields, is_dataclass
import math

import numpy as np

from .. import fields, kernel


def light_direction(z: float, tilt: float) -> np.ndarray:
    z, t = math.radians(z), math.radians(tilt)
    return np.array((math.cos(t)*math.sin(z), -math.cos(t)*math.cos(z), math.sin(t)), dtype=np.float32)


def texgen(scale: float = 100., z: float = 0., tilt: float = 0.) -> tuple[np.ndarray, np.ndarray]:
    if not math.isfinite(scale) or scale <= 0:
        scale = 100.
    z, t = math.radians(z), math.radians(tilt)
    return (np.array((math.cos(z), -math.sin(z), 0, 0), dtype=np.float32)/scale,
            np.array((math.sin(z)*math.cos(t), math.cos(z)*math.cos(t), -math.sin(t), 0), dtype=np.float32)/scale)


def fog_values(start: float, end: float) -> np.ndarray:
    return np.array((1/(start-end), -end/(start-end)) if start != end else (0, 1), dtype=np.float32)


def sph_matrices(lights: list, ambient: np.ndarray | tuple[float, float, float] = (0, 0, 0)) -> np.ndarray:
    """Project directional RGB lights onto the nine real SH basis functions."""
    sh = np.zeros((9, 3), dtype=np.float64)
    for colour, direction in lights:
        x, y, z = direction
        basis = np.array((.282095, .488603*y, .488603*z, .488603*x,
                          1.092548*x*y, 1.092548*y*z, .315392*(3*z*z-1),
                          1.092548*x*z, .546274*(x*x-y*y)))
        sh += basis[:, None] * np.asarray(colour)
    c1, c2, c3, c4, c5 = .429043, .511664, .743125, .886227, .247708
    l0, ly, lz, lx, lxy, lyz, lzz, lxz, lxx = sh
    m = np.array(((c1*lxx, c1*lxy, c1*lxz, c2*lx),
                  (c1*lxy, -c1*lxx, c1*lyz, c2*ly),
                  (c1*lxz, c1*lyz, c3*lzz, c2*lz),
                  (c2*lx, c2*ly, c2*lz, c4*l0-c5*lzz+ambient)))
    return np.ascontiguousarray(m.transpose(2, 0, 1), dtype=np.float32)


# The current environment marker record (mini 0x25 holds the index) and the
# environment list it indexes.
_ENV_MARKER = (("c", 1), ("c", 0x100), ("c", 8))
_ENV_LIST = (("c", 1), ("c", 0x100), ("c", 4))


def _env_marker(document) -> tuple[bytes, int] | None:
    """The marker record's bytes and the list's record count from the field
    view's parse (``fields.view``, which every lighting read shares), or None
    if they cannot be read."""
    try:
        tree = fields.view(document).ted
        markers, lists = tree.find_all(_ENV_MARKER), tree.find_all(_ENV_LIST)
    except Exception:
        return None
    if len(markers) != 1 or len(lists) != 1:
        return None
    payload = getattr(markers[0].body, "payload", None)
    children = getattr(lists[0].body, "children", None)
    if payload is None or children is None:
        return None
    return bytes(payload), len(children)


def settings_revision(document) -> tuple:
    """Objects whose identities change whenever terrain_lighting's reads can:
    a MapDocument's settings revision, else the preview bytes."""
    if document is None:
        return ()
    revision = getattr(document, "settings_revision", None)
    if revision is not None:
        return tuple(revision)
    return (getattr(document, "preview_bytes", None),)


def same_lighting(a, b) -> bool:
    """Whether two lightings (or any of their values) are equal, arrays by
    dtype, shape and content."""
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)
    if is_dataclass(a):
        return all(same_lighting(getattr(a, f.name), getattr(b, f.name)) for f in dataclass_fields(a))
    if isinstance(a, dict):
        return list(a) == list(b) and all(same_lighting(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(map(same_lighting, a, b))
    return bool(a == b)


def current_environment(document) -> int:
    """The map's current environment index.

    Every scene asks on each document change. The document shares the read
    with its environment controls. The answer is also kept on the
    document with the marker record's bytes and the list's length, read from
    the field view's parse that the lighting reads share: a change that leaves
    both alone (an object edit, a field edit) costs no kernel lookup.
    """
    if document is not None and hasattr(document, "preview_bytes"):
        data = document.preview_bytes
        cached = getattr(document, "_current_env_cache", None)
        if cached is not None and cached[0] is data:
            return cached[2]
        marker = _env_marker(document)
        if cached is not None and marker is not None and cached[1] == marker:
            env = cached[2]
        else:
            try:
                # Kernel exposes the observed c:1/c:100/c:8 mini 0x25 marker
                # through ted_envsets, although it is not a registry field.
                read = getattr(document, "current_environment", None)
                env = read() if callable(read) else kernel.current_env(data)
            except (kernel.KernelNotFound, kernel.WriteRefusal, ImportError, ValueError):
                env = None
        if env is not None:
            try:
                document._current_env_cache = (data, marker, env)
            except AttributeError:  # a document type without attribute storage
                pass
            return env
    # DECOMPILED (pass49): the environment manager's constructor
    # FUN_1401bf020 sets the current index (+0xa0) to 0.
    return 0


def _read(document, name: str, target: dict[str, float] | None,
          default: float | str | tuple[float, float, float] | None) -> float | str | tuple[float, float, float] | None:
    if document is None or not hasattr(document, "preview_bytes"):
        return default
    overrides = getattr(document, "colour_overrides", None)
    if overrides and name in overrides and (
            not name.startswith("env.") or target == {"env": current_environment(document)}):
        return overrides[name]   # a live colour preview (I11) for the shown environment
    value = fields.read_value(document, name, target)
    return default if value is None else value


@dataclass(frozen=True)
class LayerLighting:
    diffuseTexU: np.ndarray
    diffuseTexV: np.ndarray
    materialDiffuse: np.ndarray
    materialSpecular: np.ndarray
    colour: str
    normal: str
    hidden: bool
    hard: bool


@dataclass(frozen=True)
class TerrainLighting:
    env: int
    constants: dict
    fog_colour: tuple
    fog_enabled: bool
    cloud_texture: str
    layers: dict
    # Fixed-function lights for prims (pass41 D4): diffuse, specular, ambient
    # and direction (away from the light) per light, plus fog start and end.
    fixed_lights: tuple = ()
    fog_start: float = 1000.
    fog_end: float = 10000.
    # The SH inputs before projection, for scenes that light the sky with a
    # different light context (pass43 section 4): sun colour (unscaled),
    # intensity and direction; (colour * intensity, direction) per fill; ambient.
    sun: tuple = ((1., 1., 1.), .75, (0., 0., 1.))
    fills: tuple = ()
    ambient: tuple = (0., 0., 0.)
    # The shadow darken colour, env field 0x17 (pass46): the darken quads'
    # diffuse is trunc(c * 255) per channel with alpha 0.
    shadow_colour: tuple = (.5, .5, .5)
    # SceneBloom's BloomCutoff, BloomStrength and BloomSize (pass47): env
    # fields 0x24 weather_cutoff, 0x23 bloom_strength and 0x28 bloom_size.
    # The defaults are SceneBloom.fx's own.
    bloom: tuple = (1., .1, .25)
    # The cloud layer's size and velocity (world units per second), pass49.
    cloud: tuple = (500., (0., 0.))


def cloud_planes(lighting: TerrainLighting, seconds: float) -> tuple[np.ndarray, np.ndarray]:
    """m_cloudTexU and m_cloudTexV at scene time ``seconds``.

    DECOMPILED (pass49): FUN_1400fca20 inverts diag(size) with translation
    offset (FUN_140160a60); FUN_1400b33a0 adds velocity * dt to the offset
    every scene tick (dt clamped to 1 s, FUN_140122e20) from the map's open;
    FUN_1401e94f0 sets size = wind_size and velocity = wind_speed2 *
    (cos, sin)(wind_heading degrees). OBSERVED trace_cloud: U.w and V.w equal
    -velocity * m_time / size; the planes never rotate with the heading.
    """
    size, (vx, vy) = lighting.cloud
    size, t = np.float32(size), np.float32(seconds)
    inverse = np.float32(1) / size
    return (np.array((inverse, 0, 0, -(np.float32(vx) * t) / size), dtype=np.float32),
            np.array((0, inverse, 0, -(np.float32(vy) * t) / size), dtype=np.float32))


def terrain_lighting(document, slots: list[int] | np.ndarray | tuple = (), layer_names: tuple = ()) -> TerrainLighting:
    env = current_environment(document)
    def e(name: str, default: float | str | tuple[float, float, float]) -> float | str | tuple[float, float, float]:
        return _read(document, "env."+name, {"env": env}, default)
    sun_colour, intensity = tuple(map(float, e("sun_diffuse", (1, 1, 1)))), float(e("sun_intensity", .75))
    sun = np.asarray(sun_colour, dtype=np.float32) * intensity
    spec = np.asarray(e("sun_specular", (1, 1, 1)), dtype=np.float32) * (2*e("sun_intensity", .75))
    direction = light_direction(e("sun_z", 0), e("sun_tilt", 45))
    fills = []
    for i, angle in ((1, 120), (2, 210)):
        colour = np.asarray(e(f"fill{i}_diffuse", (.75, .75, .75))) * e(f"fill{i}_intensity", .5)
        fills.append((colour, light_direction(e(f"fill{i}_z", angle), e(f"fill{i}_tilt", -10))))
    ambient = np.asarray(e("sun_ambient", (0, 0, 0)))
    fixed_lights = ({"diffuse": (*np.float32(sun), 1.), "specular": (*np.float32(spec), 0.),
                     "ambient": (*np.float32(ambient), 1.), "direction": tuple(-direction)},) + tuple(
        {"diffuse": (*np.float32(colour), 1.), "specular": (0., 0., 0., 0.),
         "ambient": (0., 0., 0., 0.), "direction": tuple(-d)} for colour, d in fills)
    size = e("wind_size", 500)
    if size <= 0:
        size = 500
    constants = {"m_light0ObjVector": np.array((*direction, 0), dtype=np.float32),
                 "m_light0Vector": np.array((*direction, 0), dtype=np.float32),
                 "m_light0Diffuse": np.array((*sun, 1), dtype=np.float32),
                 "m_light0Specular": np.array((*spec, 0), dtype=np.float32),
                 "m_sphFill": sph_matrices(fills, ambient),
                 "m_sphAll": sph_matrices(fills + [(sun, direction)], ambient),
                 "m_fogVals": fog_values(e("fog_start", 1000), e("fog_end", 10000)),
                 # The planes at time 0; TerrainScene binds cloud_planes per frame.
                 "m_cloudTexU": np.array((1/size, 0, 0, 0), dtype=np.float32),
                 "m_cloudTexV": np.array((0, 1/size, 0, 0), dtype=np.float32)}
    layers = {}
    for slot in slots:
        def l(name: str, default: int | str | tuple[float, float, float]) -> float | str | tuple[float, float, float]:
            return _read(document, "terrain.layer_"+name, {"slot": int(slot)}, default)
        u, v = texgen(l("texture_scale", 100), l("z_angle", 0), l("tilt_angle", 0))
        colour = layer_names[slot] if slot < len(layer_names) else ""
        layers[int(slot)] = LayerLighting(u, v, np.array((*l("diffuse", (1, 1, 1)), 1), dtype=np.float32),
            np.array((*l("specular", (.7, .7, .7)), 1), dtype=np.float32), l("color", colour), l("normal", ""),
            # DECOMPILED FUN_1400b5c00 (pass49): mini 0x23 layer_hole loads to
            # record +0x82 and mini 0x12 layer_hard_edge to +0x81.
            bool(l("hole", False)), bool(l("hard_edge", False)))
    cloud = _read(document, "terrain.cloud_texture", None, e("cloud_texture", "W_Clouds00"))
    return TerrainLighting(env, constants, tuple(e("fog_color", (.5, .5, .5))),
                           bool(e("fog_enabled", False)), cloud, layers, fixed_lights,
                           float(e("fog_start", 1000)), float(e("fog_end", 10000)),
                           (sun_colour, intensity, tuple(map(float, direction))),
                           tuple((tuple(map(float, c)), tuple(map(float, d))) for c, d in fills),
                           tuple(map(float, ambient)),
                           tuple(map(float, e("shadow_color", (.5, .5, .5)))),
                           (float(e("weather_cutoff", 1.)), float(e("bloom_strength", .1)),
                            float(e("bloom_size", .25))),
                           (float(size), _cloud_velocity(e("wind_speed2", 0.), e("wind_heading", 0.))))


def _cloud_velocity(speed: float, heading: float) -> tuple[float, float]:
    """wind_speed2 * (cos h, sin h), h = wind_heading in degrees (FUN_1401e94f0)."""
    h = np.float32(heading) * np.float32(2 * np.pi) / np.float32(360)
    speed = np.float32(speed)
    return float(speed * np.float32(np.cos(h))), float(speed * np.float32(np.sin(h)))
