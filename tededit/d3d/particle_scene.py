"""Particle systems in the native view and render_capture (pass53).

Sources (DECOMPILED / OBSERVED in pass53):

- Object proxies: a placed object's model attaches each 0x603 proxy whose
  file is a particle system (root chunk 0x0900) at the proxy's bone; a proxy
  with the hidden flag, on a hidden bone, or of another damage variant
  (``_ALT<n>`` in its name, -1 for every variant, as meshes) emits nothing.
  In_Background objects' particles draw in the background phase.
- Sky domes: the dome models' proxies (``p_stars_med`` on space domes),
  placed with the dome.
- Weather: the environment's weather scenario (WeatherScenarios.xml
  ``emitter_name``) at the scenario's phase intensity.

The simulation and billboards are particles.py's. Each frame the systems
advance by the frame time (capped at 1 s, the scene clock's cap), the
visible emitters' vertices go into one dynamic FVF 0x142 mesh, and each
emitter is one draw through the prim effect of its blend mode
(MODE_EFFECTS), heat emitters through mode 2 in the heat phase. Transparent
draws merge with the transparent objects far to near (one sorted list,
pass50 section 5); background draws follow the background objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import threading
import xml.etree.ElementTree as ET
import zlib

import numpy as np

from ..alo import AloError, _bone_visible, engine_alt
from ..particle_alo import is_particle_alo, parse_particle_alo
from .particles import (DEPTH_TEXTURE_BLENDS, QUAD_INDICES, Camera, Random, SystemBatch, Transform,
                        batch_vertices, ground_collider)
from .prims import FVF_LINE, MODE_EFFECTS, RS, STATE_RENDER, STATE_SAMPLER
from .renderer import (D3DTS_PROJECTION, D3DTS_VIEW, D3DTS_WORLD, STATE_TRANSFORM, TOPOLOGY_TRIANGLES,
                       RendererError, UnknownParameterError)
from .scene import solid_texture

# Presets, after the tracks' (32 + 4096) and before the sky's fixed-function
# ones (8192): per phase (transparent, background, heat), with depth testing
# and without (noDepthTest), then the after-pass preset.
PARTICLE_PRESET_BASE = 5000
PARTICLE_PHASE_PRESETS = {"transparent": 5000, "background": 5002, "heat": 5004}
PARTICLE_AFTER_PRESET = 5006
_ALPHATESTENABLE = 15
# Stored matrices after the prims' projection (4096): identity world, view, projection.
PARTICLE_WORLD, PARTICLE_VIEW, PARTICLE_PROJECTION = 4097, 4098, 4099
# The editor's clock (pass49): a frame's dt is capped at 1 s.
MAX_FRAME_DT = 1.
# The heat emitters' mode (FUN_140138810: isHeatParticle draws as mode 2).
HEAT_DRAW_MODE = 2
BACKGROUND, TRANSPARENT, HEAT = "background", "transparent", "heat"
_NOT_READY = -4


def _recoverable(exc):
    return not (isinstance(exc, RendererError) and exc.status == _NOT_READY)


# --- sources --------------------------------------------------------------

def particle_file(name):
    """The engine's file for a proxy name: the name up to "_ALT" or "_LOD"
    (FUN_1400c0d80 strips the suffix), upper case, with .ALO."""
    stem = Path(str(name).replace("\\", "/")).name
    for marker in ("_ALT", "_LOD"):
        at = stem.find(marker)
        if at >= 0:
            stem = stem[:at]
    stem = stem.upper()
    if stem.endswith(".ALO"):
        stem = stem[:-4]
    return stem + ".ALO" if stem else ""


@dataclass(frozen=True)
class ParticleSource:
    """One placed particle system: ``key`` identifies it across rebuilds,
    ``file`` the particle ALO (upper case), ``world`` its row-vector matrix,
    ``phase`` BACKGROUND or TRANSPARENT (heat emitters always draw in the
    heat phase) and ``intensity`` the spawn factor (weather only)."""
    key: tuple
    file: str
    world: np.ndarray = field(compare=False, repr=False)
    phase: str = TRANSPARENT
    intensity: float = 1.
    weather: bool = False


def model_proxies(model, alt=0):
    """(proxy index, file, bone world) of the proxies a model attaches for a
    damage variant: not hidden, on a visible bone, of that variant or of
    every variant."""
    out = []
    flags = getattr(model, "proxy_flags", ()) or ()
    for index, (name, bone) in enumerate(model.proxies):
        hidden = flags[index][0] if index < len(flags) else False
        if hidden or not name:
            continue
        variant = engine_alt(name)
        if variant != -1 and variant != alt:
            continue
        if bone is None or not 0 <= bone < len(model.bones):
            world = np.eye(4)
        else:
            if not _bone_visible(model, bone):
                continue
            world = model.bone_world(bone)
        file = particle_file(name)
        if file:
            out.append((index, file, world))
    return out


def object_sources(model, assets):
    """The placed objects' proxies (sources, in object order)."""
    from .objects import colorization, damage_alt, model_key, object_matrix
    out = []
    if model is None or assets is None:
        return out
    for obj in model.objects or ():
        otype = assets.types.get(int(obj.type_crc))
        key = model_key(otype)
        alo = assets.models.get(key) if key else None
        if alo is None or not alo.proxies:
            continue
        if colorization(otype, getattr(obj, "owner", None), assets.factions) is None:
            continue    # the editor draws no such object
        alt = damage_alt(getattr(obj, "health", None), otype.thresholds, otype.alternates)
        placement = object_matrix(obj.position, obj.rotation, otype.scale)
        phase = BACKGROUND if otype.in_background else TRANSPARENT
        for index, file, bone in model_proxies(alo, alt):
            out.append(ParticleSource(("object", int(obj.objectid), index, file), file, bone @ placement, phase))
    return out


def sky_sources(sky_assets, settings, heights):
    """The sky domes' proxies, placed with their dome."""
    from .sky import dome_object, dome_position
    out = []
    if sky_assets is None:
        return out
    for dome in sky_assets.types:
        if dome is None:
            continue
        alo = sky_assets.models.get(dome.model.upper())
        if alo is None or not alo.proxies:
            continue
        tilt, z = settings.angles[dome.slot] if settings is not None else (0., 0.)
        kind = settings.kind if settings is not None else "land"
        obj = dome_object(dome_position(kind, heights, dome.layer_z), tilt, z, dome.scale)
        phase = BACKGROUND if dome.in_background else TRANSPARENT
        for index, file, bone in model_proxies(alo):
            out.append(ParticleSource(("sky", dome.slot, index, file), file, bone @ obj, phase))
    return out


# --- weather ----------------------------------------------------------------

@dataclass(frozen=True)
class WeatherScenario:
    name: str
    file: str                 # the emitter's particle ALO (upper case)
    phases: tuple             # (intensity, duration, ease out) per phase


def parse_weather_scenarios(data):
    """WeatherScenarios.xml -> {NAME: WeatherScenario}; the editor upper-cases
    the names (FUN_1402e4230)."""
    root = ET.fromstring(data)
    out = {}
    for node in root.iter("Weather_Scenario"):
        name = (node.get("name") or node.get("Name") or "").strip()
        if not name:
            continue
        phases = []
        for phase in node.iter("Phase"):
            def number(tag, default=0.):
                child = phase.find(tag)
                try:
                    return float(child.text) if child is not None and child.text else default
                except ValueError:
                    return default
            phases.append((number("Emitter_Intensity"), number("Duration"), number("Ease_Out_Duration")))
        out[name.upper()] = WeatherScenario(name, particle_file(node.get("emitter_name") or ""), tuple(phases))
    return out


class WeatherTimeline:
    """A weather scenario's phases as the game runs them (DECOMPILED pass53:
    FUN_1402ad2d0 starts phase 0; FUN_1402ad200 draws the phase's length
    uniformly in [0.3, 1] x Duration and sets the emitter's spawn factor
    (alParticleGroup parameter 0) to Emitter_Intensity; when it ends
    FUN_1402aea80 eases for a length drawn in [0.3, 1] x Ease_Out_Duration,
    the factor moving linearly to the next phase's intensity; then
    FUN_1402ada80 moves to the next phase, wrapping). The editor draws the
    lengths from the game's shared random stream (DAT_140f0b454) and counts
    them in logic frames; TED-Edit draws them from its own stream and counts
    seconds, so its weather follows the same shape at other moments
    (deviation, pass53)."""

    def __init__(self, scenario, rng=None):
        self.phases = tuple(scenario.phases) or ((1., 0., 0.),)
        self.rng = rng or Random(_seed(("weather", scenario.name)))
        self.index = 0
        self.easing = False
        self._start_phase()

    def _length(self, top):
        """FUN_140172d60(rng, 0.3 x top, top)."""
        top = np.float32(top)
        low = np.float32(top * np.float32(.3))
        lo, hi = min(low, top), max(low, top)
        return float(np.float32((hi - lo) * np.float32(self.rng.unit(1)[0]) + lo))

    def _start_phase(self):
        phase = self.phases[self.index]
        self.length = self._length(phase[1])
        self.elapsed = 0.
        self.intensity = float(phase[0])

    def advance(self, dt):
        """Run ``dt`` seconds; returns the spawn factor."""
        self.elapsed += max(float(dt), 0.)
        if self.easing:
            x = min(self.elapsed / self.length, 1.) if self.length > 0. else 1.
            here, there = self.phases[self.index][0], self.phases[(self.index + 1) % len(self.phases)][0]
            self.intensity = float((1. - x) * here + there * x)
        if self.elapsed >= self.length:
            if not self.easing:
                self.easing = True
                self.length = self._length(self.phases[self.index][2])
                self.elapsed = 0.
            else:
                self.easing = False
                self.index = (self.index + 1) % len(self.phases)
                self._start_phase()
        return self.intensity


def water_table(document):
    """The water (lava, ice) table height particles land on, or None when
    the map has none (render mode None)."""
    from .terrain_lighting import _read
    from .water import MODE_NONE, water_mode
    if document is None or water_mode(document) == MODE_NONE:
        return None
    try:
        return float(_read(document, "terrain.water_table_height", None, 0.))
    except (TypeError, ValueError):
        return None


def weather_scenario_name(document):
    """The current environment's weather scenario (env mini 0x29), or None."""
    from .terrain_lighting import _read, current_environment
    if document is None:
        return None
    env = current_environment(document)
    name = _read(document, "env.weather_scenario", {"env": env}, None)
    return str(name).strip() or None if name else None


# --- assets -----------------------------------------------------------------

@dataclass(frozen=True)
class ParticleRequest:
    files: tuple              # particle ALO files (upper case), sorted
    scenario: str | None = None


@dataclass(frozen=True, eq=False)
class ParticleAssets:
    request: ParticleRequest
    systems: dict             # file -> ParticleSystem (particle files only)
    textures: dict            # texture name (lower case) -> bytes
    scenario: WeatherScenario | None = None
    other: frozenset = frozenset()     # proxy files that are not particle systems (models, lens flares)
    failures: tuple = ()
    missing: tuple = ()                # proxy files the game lacks (the engine attaches nothing either)


class ParticleAssetCache:
    """Parsed systems, texture bytes and scenarios of one installation,
    shared by background loads (thread safe). Failures are cached and
    re-reported by every load that hits them."""

    def __init__(self):
        self._lock = threading.Lock()
        self.systems, self.textures, self.failures = {}, {}, {}
        self.scenarios = None


def particle_request(sources, scenario=None):
    return ParticleRequest(tuple(sorted({s.file for s in sources})), scenario)


def load_particle_assets(gamedata, request, cache=None, xml_gamedata=None):
    """Resolve the request's particle systems, textures and weather scenario
    (background thread). ``xml_gamedata`` reads WeatherScenarios.xml (the
    editor's unpatched view, as the types)."""
    from ..gamedata import texture_path
    cache = cache or ParticleAssetCache()
    xml = xml_gamedata or gamedata
    failures = {}
    systems, textures, other, missing = {}, {}, set(), []
    scenario = None
    if request is None:
        return ParticleAssets(ParticleRequest(()), {}, {})
    with cache._lock:
        def failed(key):
            if key in cache.failures:
                failures[key] = cache.failures[key]

        files = list(request.files)
        if request.scenario:
            if cache.scenarios is None:
                try:
                    cache.scenarios = parse_weather_scenarios(xml.read("DATA/XML/WEATHERSCENARIOS.XML"))
                except Exception as exc:
                    cache.scenarios = {}
                    cache.failures["scenarios"] = f"Weather scenarios unreadable ({exc}); no weather particles"
            failed("scenarios")
            scenario = cache.scenarios.get(request.scenario.upper())
            if scenario is None and "scenarios" not in cache.failures:
                failures[("scenario", request.scenario)] = (f"Weather scenario {request.scenario} not in "
                                                            "WeatherScenarios.xml; no weather particles")
            elif scenario is not None and scenario.file:
                files.append(scenario.file)
        for file in sorted(set(files)):
            if file not in cache.systems:
                if not gamedata.exists("DATA/ART/MODELS/" + file):
                    # e.g. a dome's "Lensflare0": not a file; the engine's load fails quietly.
                    cache.systems[file] = "missing"
                try:
                    if cache.systems.get(file) != "missing":
                        data = gamedata.read("DATA/ART/MODELS/" + file)
                        cache.systems[file] = parse_particle_alo(data) if is_particle_alo(data) else False
                except (OSError, AloError, ValueError, KeyError) as exc:
                    cache.systems[file] = None
                    cache.failures[("system", file)] = f"Particle system {file} unavailable ({exc})"
            failed(("system", file))
            system = cache.systems[file]
            if system == "missing":
                other.add(file)
                missing.append(file)
                continue
            if system is False:
                other.add(file)
                continue
            if system is None:
                continue
            systems[file] = system
            for emitter in system.emitters:
                names = [emitter.texture]
                if emitter.blend in DEPTH_TEXTURE_BLENDS and emitter.normal_texture:
                    names.append(emitter.normal_texture)
                for texture in names:
                    tkey = texture.lower()
                    if tkey not in cache.textures:
                        try:
                            path = texture_path(gamedata, texture)
                            if path is None:
                                raise FileNotFoundError(texture)
                            cache.textures[tkey] = gamedata.read(path)
                        except Exception as exc:
                            cache.textures[tkey] = None
                            cache.failures[("texture", tkey)] = f"Particle texture {texture}: {exc}"
                    failed(("texture", tkey))
                    if cache.textures[tkey] is not None:
                        textures[tkey] = cache.textures[tkey]
    return ParticleAssets(request, systems, textures, scenario, frozenset(other), tuple(failures.values()),
                          tuple(missing))


# --- frame lists --------------------------------------------------------------

def merge_far_first(first, first_distances, second, second_distances):
    """Merge two far-to-near lists into one (stable; ``first`` wins ties)."""
    if not second:
        return list(first)
    if not first:
        return list(second)
    keys = np.concatenate((np.asarray(first_distances, dtype=np.float64),
                           np.asarray(second_distances, dtype=np.float64)))
    rank = np.concatenate((np.zeros(len(first)), np.ones(len(second))))
    order = np.lexsort((rank, -keys))
    items = list(first) + list(second)
    return [items[i] for i in order.tolist()]


@dataclass
class _Group:
    """Placements of one file started together (one SystemBatch)."""
    file: str
    sources: list           # ParticleSource per instance
    batch: SystemBatch


def _seed(key):
    """A stable per-batch seed (the editor shares one global stream, which
    no tool can reproduce; pass53)."""
    return zlib.crc32(repr(key).encode("utf-8")) & 0xFFFFFFFF


class ParticleSystems:
    """The simulation side, without a device (render_capture and tests use
    it directly): the placed systems, advanced by frame time. Placements of
    one file that start together run as one SystemBatch. ``seed`` varies
    every batch's random stream (the verifier's repeated runs)."""

    def __init__(self, seed=0):
        self.seed = int(seed)
        self.groups = []
        self.assets = None
        self.failures = []
        self._wind = np.zeros(3)
        self._ground = None
        self.timeline = None      # WeatherTimeline of the weather sources
        self.scenario = None
        self._serial = 0
        self.version = 0          # bumped whenever a particle may have changed

    @property
    def keys(self):
        return [s.key for g in self.groups for s in g.sources]

    def set_sources(self, sources, assets):
        """Keep the placements whose key and file are unchanged (their
        particles live on, moved ones re-placed), drop the others and start
        the new ones in a new batch per file."""
        self.assets = assets
        self.failures = []
        wanted, missing = {}, {}
        for source in sources:
            system = assets.systems.get(source.file) if assets is not None else None
            if system is None:
                if assets is not None and source.file not in assets.other:
                    missing[source.file] = missing.get(source.file, 0) + 1
                continue
            wanted[source.key] = (source, system)
        groups = []
        placed = set()
        for group in self.groups:
            keep = np.array([s.key in wanted and wanted[s.key][1] is group.batch.system for s in group.sources],
                            dtype=bool)
            if not keep.any():
                continue
            if not keep.all():
                group.batch.keep_instances(keep)
            group.sources = [wanted[s.key][0] for s, k in zip(group.sources, keep) if k]
            group.batch.set_transforms([Transform.from_row_matrix(s.world) for s in group.sources])
            placed.update(s.key for s in group.sources)
            groups.append(group)
        fresh = {}
        for key, (source, system) in wanted.items():
            if key not in placed:
                fresh.setdefault(source.file, []).append(source)
        for file, members in sorted(fresh.items()):
            self._serial += 1
            batch = SystemBatch(wanted[members[0].key][1], [Transform.from_row_matrix(s.world) for s in members],
                                Random(_seed((file, self._serial, members[0].key) + ((self.seed,) if self.seed else ()))))
            batch.wind = self._wind.copy()
            batch.ground = self._ground
            groups.append(_Group(file, members, batch))
        self.groups = groups
        self.version += 1
        for file, count in sorted(missing.items()):
            if assets is not None and not any(file in f for f in assets.failures):
                self.failures.append(f"Particle system {file} not loaded ({count} placements)")
        return self

    def set_ground(self, collider):
        """The ground the systems' emitters collide with (particles.ground_collider)."""
        self._ground = collider
        for group in self.groups:
            group.batch.ground = collider

    def set_wind(self, wind):
        """The scene wind (wind_speed x (cos, sin)(heading), as the objects'),
        which wind-affected emitters take: THEORY (pass53) that the editor's
        particle group +0x21c is the same scene wind."""
        self._wind = np.asarray(wind, dtype=np.float64).copy()
        for group in self.groups:
            group.batch.wind = self._wind.copy()
        self.version += 1

    def set_timeline(self, scenario):
        """Run ``scenario``'s phases (None: no weather) on the weather sources."""
        self.scenario = scenario
        self.timeline = None if scenario is None else WeatherTimeline(
            scenario, Random(_seed(("weather", scenario.name) + ((self.seed,) if self.seed else ()))))

    def advance(self, dt):
        """Advance every system by a frame of ``dt`` seconds (capped at 1 s)."""
        dt = min(max(float(dt), 0.), MAX_FRAME_DT)
        intensity = self.timeline.advance(dt) if self.timeline is not None else None
        changed = False
        for group in self.groups:
            if intensity is not None and group.sources and group.sources[0].weather:
                before = group.batch.intensity
                group.batch.set_intensity(intensity)
                changed |= group.batch.intensity != before
            changed |= bool(group.batch.advance(dt))
        if changed:
            # Only a step (10 a second) or a new spawn factor changes a particle.
            self.version += 1

    def warm(self, seconds, frame=1. / 60.):
        """Run ``seconds`` of frames from the current state (capture)."""
        for _ in range(int(round(float(seconds) / frame))):
            self.advance(frame)

    def batches(self, camera, view_projection=None):
        """[(source, EmitterBatch)] of the emitters in view, per placement."""
        out = []
        for group in self.groups:
            for state in group.batch.emitters:
                for batch in batch_vertices(group.batch, state, camera, view_projection):
                    out.append((group.sources[batch.instance], batch))
        return out


class ParticleScene:
    """Uploads the frame's particles and records their draws."""

    def __init__(self, renderer, effects):
        self.renderer, self.effects = renderer, effects
        self.sim = ParticleSystems()
        self._model = self._document = None
        self._objects = self._sky = None
        self._sky_settings = None
        self._assets = None
        self._visible = True
        self._objects_visible = True
        self._dirty = True
        self._effects = {}            # effect name -> id
        self._failed_effects = {}
        self._missing = set()
        self._textures = {}           # texture key -> id (None: failed)
        self._texture_failures = {}
        self._white = None
        self._mesh = None
        self._frame_key, self._frame_failures = None, []
        self._presets_set = False
        self._lists = ([], [], [], [], [])   # background, transparent, transparent distances, heat, heat distances
        self.lighting = None
        self.seconds = 0.
        self.failures = []

    # --- inputs -----------------------------------------------------------

    def set_model(self, model):
        if model is not self._model:
            self._model = model
            self._dirty = True

    def set_document(self, document):
        if document is not self._document:
            if self._document is not None:
                # Another map: its systems start afresh with its clock.
                self.sim = ParticleSystems()
                self.seconds = 0.
            self._document = document
            self._dirty = True

    def set_object_assets(self, assets):
        if assets is not self._objects:
            self._objects = assets
            self._dirty = True

    def set_sky_assets(self, assets, settings=None):
        if assets is not self._sky or settings != self._sky_settings:
            self._sky, self._sky_settings = assets, settings
            self._dirty = True

    def set_assets(self, assets):
        if assets is not self._assets:
            self._assets = assets
            self._dirty = True

    def set_lighting(self, lighting):
        if lighting is not self.lighting:
            self.lighting = lighting
            self._dirty = True

    def set_visible(self, visible):
        """The Particles layer (on, as the editor, which has no switch)."""
        visible = bool(visible)
        if visible != self._visible:
            self._visible = visible
            if visible:
                # The editor restarts stopped emitters when they show again
                # (FUN_14014a2a0); TED-Edit starts them afresh.
                self.sim = ParticleSystems()
                self._dirty = True

    def set_objects_visible(self, visible):
        """Hide Objects hides every owner, which stops its emitters
        (DECOMPILED FUN_14014a2a0); weather and sky systems keep running."""
        visible = bool(visible)
        if visible != self._objects_visible:
            self._objects_visible = visible
            self._dirty = True

    def wind(self):
        from .objects import wind_vector
        from .terrain_lighting import _read, current_environment
        if self._document is None:
            return np.zeros(3)
        env = {"env": self.lighting.env if self.lighting is not None else current_environment(self._document)}
        heading = float(_read(self._document, "env.wind_heading", env, 0.) or 0.)
        speed = float(_read(self._document, "env.wind_speed", env, 0.) or 0.)
        return wind_vector(speed, heading)

    def ground(self):
        """The collider of the current terrain and water table."""
        return ground_collider(getattr(self._model, "heights", None), water_table(self._document))

    def sources(self):
        """Every source of the current inputs (objects, sky, weather)."""
        heights = getattr(self._model, "heights", None)
        out = []
        if self._objects_visible:
            out += object_sources(self._model, self._objects)
        out += sky_sources(self._sky, self._sky_settings, heights)
        assets = self._assets
        if assets is not None and assets.scenario is not None and assets.scenario.file:
            out.append(ParticleSource(("weather", assets.scenario.name), assets.scenario.file, np.eye(4),
                                      TRANSPARENT, 1., True))
        return out

    def request(self):
        """The asset request of the current inputs (for the background loader)."""
        return particle_request([s for s in self.sources() if not s.weather],
                                weather_scenario_name(self._document))

    # --- device -------------------------------------------------------------

    def _release_mesh(self):
        if self._mesh is not None:
            self.renderer.release_mesh(self._mesh)
            self._mesh = None

    def clear(self):
        self._release_mesh()
        for texture in self._textures.values():
            if texture is not None:
                self.renderer.release_texture(texture)
        if self._white is not None:
            self.renderer.release_texture(self._white)
        for effect in self._effects.values():
            self.renderer.release_effect(effect)
        self._textures, self._white, self._effects, self._failed_effects = {}, None, {}, {}
        self._texture_failures, self._missing = {}, set()
        self._presets_set = False
        self._lists = ([], [], [], [], [])

    @property
    def effect_names(self):
        return tuple(self._effects) + tuple(self._failed_effects)

    def reload_effect(self, name):
        if name not in self._effects and name not in self._failed_effects:
            return False
        candidate = self.renderer.load_effect(self.effects.resolve(name).data)
        old = self._effects.get(name)
        self._effects[name] = candidate
        self._failed_effects.pop(name, None)
        if old is not None:
            self.renderer.release_effect(old)
        self._missing = {entry for entry in self._missing if entry[0] != old}
        self._frame_key = None      # the recorded draws name the old effect
        return True

    def _effect(self, name):
        if name in self._effects:
            return self._effects[name]
        if name in self._failed_effects:
            return None
        try:
            self._effects[name] = self.renderer.load_effect(self.effects.resolve(name).data)
        except Exception as exc:
            if not _recoverable(exc):
                raise
            self._failed_effects[name] = str(exc)
            return None
        return self._effects[name]

    def _texture(self, name):
        key = name.lower()
        if key in self._textures:
            return self._textures[key] if self._textures[key] is not None else self._white_texture()
        data = self._assets.textures.get(key) if self._assets is not None else None
        resource = None
        if data is None:
            self._texture_failures[key] = f"Missing particle texture {name}; using white"
        else:
            try:
                resource = self.renderer.load_texture(data)
            except Exception as exc:
                if not _recoverable(exc):
                    raise
                self._texture_failures[key] = f"Particle texture {name} failed to load ({exc}); using white"
        self._textures[key] = resource
        return resource if resource is not None else self._white_texture()

    def _white_texture(self):
        if self._white is None:
            self._white = self.renderer.load_texture(solid_texture(255, 255, 255))
        return self._white

    def _bind(self, effect, method, key, value):
        if (effect, key) in self._missing:
            return
        try:
            getattr(self.renderer, method)(effect, key, value)
        except UnknownParameterError:
            self._missing.add((effect, key))

    def _bind_globals(self, effect, view, projection, eye, width, height):
        """The engine globals a prim effect's shader technique reads (as
        PrimScene's, with the plain projection and an identity world)."""
        if self.lighting is not None:
            for key, value in self.lighting.constants.items():
                method = ("set_matrix_array" if value.ndim == 3 else
                          "set_float_array" if len(value) == 2 else "set_vector")
                self._bind(effect, method, key, value)
        world = np.eye(4)
        for key, value in (("WORLD", world), ("VIEW", view), ("PROJECTION", projection), ("WORLDVIEW", view),
                           ("VIEWPROJECTION", view @ projection), ("WORLDVIEWPROJECTION", view @ projection),
                           ("WORLDINVERSE", world), ("VIEWINVERSE", np.linalg.inv(view)),
                           ("WORLDVIEWINVERSE", np.linalg.inv(view))):
            self._bind(effect, "set_matrix", key, value)
        for key in ("EYE_POSITION", "EYE_OBJ_POSITION"):
            self._bind(effect, "set_vector", key, (*eye, 1))
        self._bind(effect, "set_vector", "RESOLUTION_CONSTANTS", (width, height, .5 / width, .5 / height))

    def _presets(self):
        """OBSERVED (pass53, every fixed-function particle draw): identity
        world, the frame's view and plain projection, CULLMODE NONE, no depth
        writes, no alpha test, LESSEQUAL (ALWAYS with noDepthTest), colour
        writes RGBA in the transparent and heat phases and RGB in the
        background phase (trace_space), fog and lighting off; the effect sets
        the blend. ALPHAREF and ALPHAFUNC are left as earlier draws set them
        (OBSERVED 8 or 128 with the test off)."""
        common = [(STATE_RENDER, 0, RS[name], value) for name, value in (
            ("CULLMODE", 1), ("ZWRITEENABLE", 0), ("COLORVERTEX", 0), ("DIFFUSEMATERIALSOURCE", 0),
            ("SPECULARMATERIALSOURCE", 0))] + [(STATE_RENDER, 0, _ALPHATESTENABLE, 0)]
        common += [(STATE_SAMPLER, 0, state, 2) for state in (5, 6, 7)]
        common += [(STATE_TRANSFORM, 0, D3DTS_WORLD, PARTICLE_WORLD), (STATE_TRANSFORM, 0, D3DTS_VIEW, PARTICLE_VIEW),
                   (STATE_TRANSFORM, 0, D3DTS_PROJECTION, PARTICLE_PROJECTION)]
        for phase, preset in PARTICLE_PHASE_PRESETS.items():
            writes = [(STATE_RENDER, 0, RS["COLORWRITEENABLE"], 7 if phase == BACKGROUND else 15)]
            for offset, zfunc in ((0, 4), (1, 8)):
                self.renderer.set_state_preset(preset + offset, common + writes
                                               + [(STATE_RENDER, 0, RS["ZFUNC"], zfunc)])
        self.renderer.set_render_state_preset(PARTICLE_AFTER_PRESET, [(RS["FOGENABLE"], 0), (RS["LIGHTING"], 0)])

    # --- frame ---------------------------------------------------------------

    def sync(self, camera, width, height, dt=0.):
        """Advance the systems by ``dt`` and record this frame's draws."""
        failures = []
        if not self._visible:
            self._lists = ([], [], [], [], [])
            self._release_mesh()
            self.failures = []
            return
        if self._dirty:
            self.sim.set_sources(self.sources(), self._assets)
            self.sim.set_wind(self.wind())
            self.sim.set_ground(self.ground())
            scenario = self._assets.scenario if self._assets is not None else None
            if scenario is not self.sim.scenario:
                self.sim.set_timeline(scenario)
            self._dirty = False
        self.seconds += min(max(float(dt), 0.), MAX_FRAME_DT)
        self.sim.advance(dt)
        self.draw_frame(camera, width, height, failures)

    def warm(self, camera, width, height, seconds, frame=1. / 60.):
        """Capture: run ``seconds`` of frames from a fresh start (the editor's
        systems start when the map opens) and record the last frame."""
        self.sim = ParticleSystems().set_sources(self.sources(), self._assets) if self._visible else ParticleSystems()
        self.sim.set_wind(self.wind())
        self.sim.set_ground(self.ground())
        self._dirty = False
        self.seconds = 0.
        if not self._visible:
            self._lists = ([], [], [], [], [])
            return
        self.sim.set_timeline(self._assets.scenario if self._assets is not None else None)
        self.sim.warm(seconds, frame)
        self.seconds = float(seconds)
        self.draw_frame(camera, width, height)

    def _status(self, failures):
        assets = self._assets
        notes = list(assets.failures) if assets is not None else []
        if assets is not None and assets.missing:
            notes.append("Particle proxies without a file, not drawn (nor by the editor): "
                         + ", ".join(assets.missing))
        return failures + self.sim.failures + notes

    def draw_frame(self, camera, width, height, failures=None):
        """Build and record the frame's draws. The particles change only
        when a system steps (10 times a second) or the camera moves; other
        frames keep the last mesh and draws."""
        failures = [] if failures is None else failures
        _, view, projection = camera.matrices(width, height)
        view = np.asarray(view, dtype=np.float64)
        projection = np.asarray(projection, dtype=np.float64)
        key = (id(self.sim), self.sim.version, view.tobytes(), projection.tobytes(), width, height)
        if key == self._frame_key and self._mesh is not None:
            self.failures = self._status(failures + self._frame_failures)
            return
        self._frame_key = None
        self._lists = ([], [], [], [], [])
        cam = Camera.from_matrices(view, projection)
        batches = self.sim.batches(cam, view @ projection)
        self._release_mesh()
        if not batches:
            self.failures = self._status(failures)
            return
        self.renderer.set_texture_transform(PARTICLE_WORLD, np.eye(4, dtype=np.float32))
        self.renderer.set_texture_transform(PARTICLE_VIEW, view.astype(np.float32))
        self.renderer.set_texture_transform(PARTICLE_PROJECTION, projection.astype(np.float32))
        if not self._presets_set:
            self._presets()
            self._presets_set = True
        vertices, specs, kept = [], [], []
        eye = cam.eye
        skipped = {}
        groups = {}     # (source key, instance) -> group number
        for source, batch in batches:
            emitter = batch.emitter
            mode = HEAT_DRAW_MODE if emitter.heat else emitter.blend
            name = MODE_EFFECTS[mode] if 0 <= mode < len(MODE_EFFECTS) else None
            if name is None or mode == 10:
                # Mode 13 has no effect; PrimHeat needs the frame copy (THEORY: no shipped emitter uses it).
                skipped[mode] = skipped.get(mode, 0) + 1
                continue
            vertices.append(batch.vertices)
            kept.append(batch)
            group = groups.setdefault((source.key, batch.instance), len(groups))
            specs.append((name, emitter, HEAT if emitter.heat else source.phase, group))
        for mode, count in sorted(skipped.items()):
            failures.append(f"Particle blend mode {mode} not drawn ({count} emitters)")
        if not specs:
            self.failures = self._status(failures)
            return
        all_vertices = np.concatenate(vertices)
        # One index list for every batch, in batch order (quads 0 1 2 2 3 0, triangles 0 1 2).
        k = np.array([b.per_particle for b in kept], dtype=np.int64)
        counts = np.array([b.count for b in kept], dtype=np.int64)
        per = np.repeat(k, counts)                                        # vertices of each particle
        first_vertex = np.cumsum(per) - per
        sizes = np.where(per == 4, 6, 3)
        first_index = np.cumsum(sizes) - sizes
        all_indices = np.empty(int(sizes.sum()), dtype=np.uint32)
        quads = per == 4
        all_indices[(first_index[quads][:, None] + np.arange(6)).reshape(-1)] = (
            first_vertex[quads][:, None] + QUAD_INDICES[None, :]).reshape(-1)
        tris = ~quads
        all_indices[(first_index[tris][:, None] + np.arange(3)).reshape(-1)] = (
            first_vertex[tris][:, None] + np.arange(3)).reshape(-1)
        batch_first = np.cumsum(counts) - counts                          # first particle of each batch
        starts = np.where(counts > 0, first_index[np.minimum(batch_first, len(per) - 1)], 0)
        primitives = (counts * np.where(k == 4, 2, 1)).tolist()
        starts = starts.tolist()
        # The box of each placement's emitters (one sort key per system).
        vertex_starts = np.cumsum(counts * k) - counts * k
        pos = all_vertices["position"].astype(np.float64)
        low = np.minimum.reduceat(pos, vertex_starts, axis=0)
        high = np.maximum.reduceat(pos, vertex_starts, axis=0)
        group_ids = np.array([spec[3] for spec in specs])
        g_low = np.full((len(groups), 3), np.inf)
        g_high = np.full((len(groups), 3), -np.inf)
        np.minimum.at(g_low, group_ids, low)
        np.maximum.at(g_high, group_ids, high)
        group_distance = np.linalg.norm((g_low + g_high) * .5 - eye, axis=1).tolist()
        self._mesh = self.renderer.set_prim_mesh(all_vertices, FVF_LINE, all_indices)
        specs = [(name, starts[i], primitives[i], emitter, phase, group)
                 for i, (name, emitter, phase, group) in enumerate(specs)]
        background, transparent, transparent_d, heat, heat_d = [], [], [], [], []
        bound = set()
        # OBSERVED (pass53): a system's emitters draw together, in file order,
        # at one place in the sorted list. THEORY: its key is the distance to
        # the centre of its particles' box.
        specs.sort(key=lambda spec: (-group_distance[spec[5]], spec[5], spec[3].index))
        for name, start, primitives, emitter, phase, group in specs:
            distance = group_distance[group]
            effect = self._effect(name)
            if effect is None:
                continue
            if effect not in bound:
                self._bind_globals(effect, view, projection, eye, width, height)
                bound.add(effect)
            texture = self._texture(emitter.texture)
            preset = PARTICLE_PHASE_PRESETS[phase] + (1 if emitter.no_depth_test else 0)
            draw = (effect, self._mesh, start, primitives, -1, preset, PARTICLE_AFTER_PRESET, texture,
                    TOPOLOGY_TRIANGLES, -1)
            if phase == BACKGROUND:
                background.append((distance, draw))
            elif phase == HEAT:
                heat.append(draw)
                heat_d.append(distance)
            else:
                transparent.append(draw)
                transparent_d.append(distance)
        # Each phase far to near, already in order (the transparent and heat
        # lists merge with the objects').
        background = [d for _, d in background]
        self._lists = (background, transparent, transparent_d, heat, heat_d)
        for name, error in sorted(self._failed_effects.items()):
            failures.append(f"Particle effect {name} unavailable: {error}")
        failures += list(self._texture_failures.values())
        self._frame_key, self._frame_failures = key, list(failures)
        self.failures = self._status(failures)

    @property
    def background_draws(self):
        return list(self._lists[0])

    @property
    def transparent_draws(self):
        """Transparent-phase particle draws, far to near."""
        return list(self._lists[1])

    @property
    def transparent_distances(self):
        return list(self._lists[2])

    @property
    def heat_draws(self):
        """Heat-phase particle draws (heat emitters), far to near."""
        return list(self._lists[3])

    @property
    def heat_distances(self):
        return list(self._lists[4])
