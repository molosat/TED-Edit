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

Frame time: the view queues each system's steps (10 a second each) with a
snapshot of its vertex data, and a worker thread runs them between the
frames' own Python work (ParticleSystems.advance, frame_begin/frame_end);
the frame draws each system's last snapshot, so the systems go through the
editor's states, a few frames late, and no frame waits for a step. Capture
and the verifier step at once.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
import threading
from time import perf_counter
from typing import TYPE_CHECKING, Any
import xml.etree.ElementTree as ET
import zlib
from collections.abc import Callable

import numpy as np

from ..alo import AloError, _bone_visible, engine_alt
from ..particle_alo import is_particle_alo, parse_particle_alo
from .camera import EditorCamera
from .particles import (DEPTH_TEXTURE_BLENDS, QUAD_INDICES, VERTEX, Camera, EmitterBatch, Random, SystemBatch,
                        Transform, frame_batches, ground_collider, particle_data, snapshot)
from .prims import FVF_LINE, MODE_EFFECTS, RS, STATE_RENDER, STATE_SAMPLER
from .renderer import (D3DTS_PROJECTION, D3DTS_VIEW, D3DTS_WORLD, STATE_TRANSFORM, TOPOLOGY_TRIANGLES,
                       RendererError, UnknownParameterError)
from .scene import solid_texture

if TYPE_CHECKING:
    from ..gamedata import GameData
    from ..model import MapModel
    from .objects import ObjectAssets
    from .sky import SkyAssets, SkySettings
    from .terrain_lighting import TerrainLighting

# Presets, after the tracks' (32 + 4096) and before the sky's fixed-function
# ones (8192): per phase (transparent, background, heat), with depth testing
# and without (noDepthTest), then the after-pass preset.
PARTICLE_PHASE_PRESETS = {"transparent": 5000, "background": 5002, "heat": 5004}
PARTICLE_AFTER_PRESET = 5006
_ALPHATESTENABLE = 15
# Stored matrices after the prims' projection (4096): identity world, view, projection.
PARTICLE_WORLD, PARTICLE_VIEW, PARTICLE_PROJECTION = 4097, 4098, 4099
# The editor's clock (pass49): a frame's dt is capped at 1 s.
MAX_FRAME_DT = 1.
# The view's share of a frame for the systems' queued steps (seconds), and
# the frames a step may wait before it runs regardless (ParticleSystems.advance).
STEP_BUDGET = .003
MAX_STEP_LAG = 4
# The worker (ParticleSystems._may_start): how soon after a frame's Python
# work it may start work of any length, the frames after which work starts
# even during a frame (a tick at 60 Hz), and the frames after which the frame
# waits for the queue (a starved thread).
WORKER_WINDOW_START = .002
WORKER_URGENT_LAG = 6
MAX_WORKER_LAG = 120
# The heat emitters' mode (FUN_140138810: isHeatParticle draws as mode 2).
HEAT_DRAW_MODE = 2
BACKGROUND, TRANSPARENT, HEAT = "background", "transparent", "heat"
_NOT_READY = -4
# pass53 §1 (FUN_1400c0d80): this stock dome proxy attaches no particle ALO.
# Lensflare0 is an XML lens-flare definition, not a missing map particle.
KNOWN_OPTIONAL_PROXY_FILES = frozenset({"LENSFLARE0.ALO"})


def _recoverable(exc: RendererError) -> bool:
    return not (isinstance(exc, RendererError) and exc.status == _NOT_READY)


# --- sources --------------------------------------------------------------

def particle_file(name: str) -> str:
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


def model_proxies(model, alt: int = 0) -> list[tuple[int, str, np.ndarray]]:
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


def object_sources(model: MapModel | None, assets: ObjectAssets | None,
                   hidden_objects: frozenset | frozenset[int] = frozenset()) -> list:
    """The placed objects' proxies (sources, in object order)."""
    from .objects import colorization, damage_alt, model_key, object_matrix
    out = []
    if model is None or assets is None:
        return out
    for obj in model.objects or ():
        if obj.objectid in hidden_objects:
            continue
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


def sky_sources(sky_assets: SkyAssets | None, settings: SkySettings | None, heights: np.ndarray | None) -> list:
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


def parse_weather_scenarios(data: bytes) -> dict[str, WeatherScenario]:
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
            def number(tag: str, default: float = 0.) -> float:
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

    def __init__(self, scenario: WeatherScenario, rng: Random | None = None) -> None:
        self.phases = tuple(scenario.phases) or ((1., 0., 0.),)
        self.rng = rng or Random(_seed(("weather", scenario.name)))
        self.index = 0
        self.easing = False
        self._start_phase()

    def _length(self, top: float) -> float:
        """FUN_140172d60(rng, 0.3 x top, top)."""
        top = np.float32(top)
        low = np.float32(top * np.float32(.3))
        lo, hi = min(low, top), max(low, top)
        return float(np.float32((hi - lo) * np.float32(self.rng.unit(1)[0]) + lo))

    def _start_phase(self) -> None:
        phase = self.phases[self.index]
        self.length = self._length(phase[1])
        self.elapsed = 0.
        self.intensity = float(phase[0])

    def advance(self, dt: float) -> float:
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

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.systems, self.textures, self.failures = {}, {}, {}
        self.scenarios = None


def particle_request(sources: list, scenario=None) -> ParticleRequest:
    return ParticleRequest(tuple(sorted({s.file for s in sources})), scenario)


def load_particle_assets(gamedata: GameData, request: ParticleRequest | None, cache: ParticleAssetCache | None = None,
                         xml_gamedata: GameData | None = None) -> ParticleAssets:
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
        def failed(key: tuple[str, str]) -> None:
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

def merge_far_first(first: list, first_distances: list, second: list, second_distances: list) -> list:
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
    intensity: float | None = None   # the last spawn factor passed to the batch


def _seed(key: tuple[int | str | tuple[int | str, ...], ...]) -> int:
    """A stable per-batch seed (the editor shares one global stream, which
    no tool can reproduce; pass53)."""
    return zlib.crc32(repr(key).encode("utf-8")) & 0xFFFFFFFF


class ParticleSystems:
    """The simulation side, without a device (render_capture and tests use
    it directly): the placed systems, advanced by frame time. Placements of
    one file that start together run as one SystemBatch. ``seed`` varies
    every batch's random stream (the verifier's repeated runs)."""

    def __init__(self, seed: int = 0) -> None:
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
        self._queue = deque()     # (frame, batch, "step" | "intensity" | "snapshot", value), oldest first
        self._cost = {}           # (id(batch), kind) -> its recent run time (seconds)
        self._frame = 0
        # The worker thread (start_worker) and what it shares with the frame.
        self._lock = threading.Condition()
        self._worker = None
        self._running = self._stopping = False
        self._flushing = 0
        self._in_frame = False
        self._window = None       # (opened, closes): the frame's idle time (frame_end), None: no frames
        self.error = None

    @property
    def keys(self) -> list[tuple[str | int, ...]]:
        return [s.key for g in self.groups for s in g.sources]

    def set_sources(self, sources: list, assets: ParticleAssets | None) -> ParticleSystems:
        """Keep the placements whose key and file are unchanged (their
        particles live on, moved ones re-placed), drop the others and start
        the new ones in a new batch per file."""
        self.flush()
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
        live = {id(group.batch) for group in groups}
        self._cost = {key: value for key, value in self._cost.items() if key[0] in live}
        self.version += 1
        for file, count in sorted(missing.items()):
            if assets is not None and not any(file in f for f in assets.failures):
                self.failures.append(f"Particle system {file} not loaded ({count} placements)")
        return self

    def set_ground(self, collider) -> None:
        """The ground the systems' emitters collide with (particles.ground_collider).
        A system with queued work takes it after that work, which belongs
        to the old ground, so the frame waits for none of it (a flush)."""
        with self._lock:
            self._ground = collider
            for group in self.groups:
                batch = group.batch
                if batch.queued:
                    batch.queued += 1
                    self._queue.append((self._frame, batch, "ground", collider))
                else:
                    batch.ground = collider
            self._lock.notify_all()

    def set_wind(self, wind: np.ndarray) -> None:
        """The scene wind (wind_speed x (cos, sin)(heading), as the objects'),
        which wind-affected emitters take. DECOMPILED and OBSERVED (Q15): each
        update copies the scene's +0x1ac (FUN_1401e94f0 sets it from the
        environment; the grass reads it too) into the group's +0x21c
        (FUN_140147730)."""
        self.flush()
        self._wind = np.asarray(wind, dtype=np.float64).copy()
        for group in self.groups:
            group.batch.wind = self._wind.copy()
        self.version += 1

    def set_timeline(self, scenario) -> None:
        """Run ``scenario``'s phases (None: no weather) on the weather sources."""
        self.flush()
        self.scenario = scenario
        self.timeline = None if scenario is None else WeatherTimeline(
            scenario, Random(_seed(("weather", scenario.name) + ((self.seed,) if self.seed else ()))))

    def advance(self, dt: float, budget: float | None = None) -> None:
        """Advance every system by a frame of ``dt`` seconds (capped at 1 s).

        Each system's clock and throttle run here, frame by frame, as the
        editor's. Without ``budget`` or a worker the work they call for (a
        step, a new spawn factor) runs now (capture, the verifier). With
        either (the view) it is queued, with a snapshot of the system's
        vertex data after it: the worker thread (start_worker) runs the
        queue as it comes; else it runs oldest first while this frame's
        share stays under the ``budget`` (seconds), work queued
        ``MAX_STEP_LAG`` frames ago or more regardless. A system's work runs
        in its order with the same arguments, so its particles go through
        the same states as without a queue; until its snapshot is taken the
        frame draws its last one. The 10 Hz steps thus leave the frame (or
        spread over the frames between them) and each system shows a few
        frames late."""
        dt = min(max(float(dt), 0.), MAX_FRAME_DT)
        queued = budget is not None or self._worker is not None
        if not queued:
            self.flush()
        self._frame += 1
        intensity = self.timeline.advance(dt) if self.timeline is not None else None
        with self._lock:
            for group in self.groups:
                batch = group.batch
                work = []
                if (intensity is not None and intensity != group.intensity and group.sources
                        and group.sources[0].weather):
                    group.intensity = intensity
                    work.append(("intensity", intensity))
                step = batch.accumulate(dt)
                if step is not None:
                    work.append(("step", step))
                if not work:
                    continue
                if queued:
                    work.append(("snapshot", None))
                    batch.held = True
                batch.queued += len(work)
                self._queue.extend((self._frame, batch, kind, value) for kind, value in work)
            if self._worker is not None:
                self._lock.notify_all()
                late = bool(self._queue) and self._frame - self._queue[0][0] > MAX_WORKER_LAG
        if self._worker is None:
            self._run_queue(budget)
        elif late:
            # The worker has fallen far behind (a starved thread): wait for it.
            self.flush()

    @property
    def pending(self) -> int:
        """Queued work (steps, spawn factors, snapshots) not yet run."""
        return len(self._queue)

    def flush(self) -> None:
        """Run every queued step, spawn factor and snapshot now (wait for
        the worker to run them)."""
        if self._worker is None:
            self._run_queue(None)
            return
        with self._lock:
            self._flushing += 1
            self._lock.notify_all()
            try:
                while (self._queue or self._running) and self.error is None:
                    if not self._worker.is_alive():
                        raise RuntimeError("Particle step thread ended with work queued")
                    self._lock.wait(.1)
            finally:
                self._flushing -= 1
        self._raise_error()

    def _raise_error(self) -> None:
        if self.error is not None:
            raise RuntimeError(f"Particle step failed: {self.error}") from self.error

    def start_worker(self) -> None:
        """Run the queued work on a background thread from now on (the
        view): the frame keeps only the vertex build. numpy releases the
        GIL in its loops and the renderer's ctypes calls release it too, so
        the thread mostly runs while the frame waits on the device."""
        if self._worker is None:
            self._stopping = False
            self._worker = threading.Thread(target=self._work, name="particle steps", daemon=True)
            self._worker.start()

    def stop_worker(self) -> None:
        """Stop the worker after the work it is running; the rest of the
        queue stays (flush or advance runs it here)."""
        worker = self._worker
        if worker is None:
            return
        with self._lock:
            self._stopping = True
            self._lock.notify_all()
        worker.join()
        self._worker = None

    def frame_begin(self) -> None:
        """The frame's own Python work starts: the worker starts no more
        work until frame_end (the two would take turns on the GIL, and the
        frame would wait for each turn)."""
        with self._lock:
            self._in_frame = True

    def frame_end(self, next_frame: float) -> None:
        """The frame's Python work is done (the device draws and presents,
        then the event loop waits): the worker may run work it expects to
        finish before ``next_frame`` (perf_counter seconds), and work of any
        length right at the window's start."""
        with self._lock:
            self._in_frame = False
            self._window = (perf_counter(), float(next_frame))
            self._lock.notify_all()

    def _may_start(self, frame: int, batch: SystemBatch, kind: str) -> bool:
        """Whether the worker may start this work now (under the lock):
        not during the frame's Python work, and only if it should end before
        the next frame, unless it waited a tick's worth of frames (a slow
        machine's frames leave no idle time; the frame then shares the GIL)."""
        if self._flushing or self._frame - frame >= WORKER_URGENT_LAG:
            return True
        if self._in_frame:
            return False
        if self._window is None:
            return True
        opened, closes = self._window
        now = perf_counter()
        return now + self._cost.get((id(batch), kind), 0.) <= closes or now - opened <= WORKER_WINDOW_START

    def _work(self) -> None:
        while True:
            with self._lock:
                while not self._stopping and not (self._queue and self._may_start(*self._queue[0][:3])):
                    self._lock.wait()
                if self._stopping:
                    return
                _, batch, kind, value = self._queue[0]
                self._running = True
            try:
                changed = self._run_op(batch, kind, value)
            except Exception as exc:     # reported by the next frame (flush / check)
                with self._lock:
                    self.error = exc
                    self._running = False
                    self._lock.notify_all()
                return
            with self._lock:
                self._queue.popleft()
                self._finish(batch, changed)
                self._running = False
                self._lock.notify_all()

    def check(self) -> None:
        """Raise the worker's failure, if any (the frame reports it). The
        failure stays: these systems stop, and the scene keeps reporting it
        until it replaces them (another map, the Particles layer)."""
        self._raise_error()

    def _run_op(self, batch: SystemBatch, kind: str, value) -> bool:
        """Run one piece of queued work; whether it changed what the frame
        shows (a snapshot) or would (a step or spawn factor)."""
        if kind == "ground":
            batch.ground = value
            return False
        began = perf_counter()
        changed = False
        if kind == "intensity":
            before = batch.intensity
            batch.set_intensity(value)
            changed = batch.intensity != before
        elif kind == "step":
            batch.step(value)
            changed = True
        else:
            # Take every emitter's snapshot first, then publish them together.
            stale = [state for state in batch.emitters if state.cache is None or state.cache["key"] != batch.changes]
            taken = [snapshot(batch, state, publish=False) for state in stale]
            for state, data in zip(stale, taken):
                state.cache = data
            changed = bool(stale)
        key = (id(batch), kind)
        self._cost[key] = .5 * (self._cost.get(key, 0.) + perf_counter() - began)
        return changed

    def _finish(self, batch: SystemBatch, changed: bool) -> None:
        """Count one piece of a batch's work done (under the lock). A held
        system's changes show when its last queued work is done."""
        batch.unshown |= changed
        batch.queued -= 1
        if not batch.queued:
            batch.held = False
            if batch.unshown:
                batch.unshown = False
                self.version += 1

    def _run_queue(self, budget: float | None) -> None:
        """Run the queue's oldest work here: all of it without a budget;
        else the overdue work, then more while this frame's share stays
        within the budget, or within the queue's estimated cost spread over
        the frames left before its oldest work falls due, if that is more."""
        queue = self._queue
        if not queue:
            return
        start = perf_counter()
        allowance = None
        if budget is not None:
            left = max(1, MAX_STEP_LAG - (self._frame - queue[0][0]))
            cost = sum(self._cost.get((id(batch), kind), 0.) for _, batch, kind, _ in queue)
            allowance = max(budget, cost / left)
        first = True
        while queue:
            frame, batch, kind, value = queue[0]
            if (allowance is not None and not first and self._frame - frame < MAX_STEP_LAG
                    and perf_counter() - start + self._cost.get((id(batch), kind), 0.) > allowance):
                break
            first = False
            changed = self._run_op(batch, kind, value)
            queue.popleft()
            self._finish(batch, changed)

    def warm(self, seconds: float, frame: float = 1. / 60.) -> None:
        """Run ``seconds`` of frames from the current state (capture)."""
        for _ in range(int(round(float(seconds) / frame))):
            self.advance(frame)

    def retained_batches(self, camera: Camera, view_projection: np.ndarray) -> list[tuple[ParticleSource, EmitterBatch]]:
        # A review camera reads published snapshots, never particle_data (which
        # can publish a new snapshot) or the simulator's work/pacing methods.
        retained: list[tuple[ParticleSource, EmitterBatch]] = []
        for group in self.groups:
            for state in group.batch.emitters:
                published: dict[str, Any] | None = state.cache
                if published is None:
                    continue
                batches: list[EmitterBatch] = frame_batches(
                    [(group.batch, state)], camera, view_projection, [published],
                )[0]
                retained.extend((group.sources[batch.instance], batch) for batch in batches)
        return retained

    def batches(self, camera: Camera, view_projection: np.ndarray | None = None) -> list:
        """[(source, EmitterBatch)] of the emitters in view, per placement.
        Each emitter's batches are kept until its system changes or the
        camera moves, so a frame only rebuilds the systems that stepped."""
        out = []
        view = (camera.eye.tobytes(), camera.right.tobytes(), camera.up.tobytes(), camera.forward.tobytes(),
                float(camera.sx), float(camera.sy),
                None if view_projection is None else np.asarray(view_projection, dtype=np.float64).tobytes())
        stale, snapshots = [], []
        for group in self.groups:
            for state in group.batch.emitters:
                particle_data(group.batch, state)
                data = state.cache
                if data is None:            # held before its first snapshot: nothing to draw yet
                    state.vertex_cache, state.vertex_key = (), None
                elif state.vertex_key != (data["key"], view):
                    stale.append((group.batch, state))
                    snapshots.append(data)
        if stale:
            built = frame_batches(stale, camera, view_projection, snapshots)
            for (system, state), data, batches in zip(stale, snapshots, built):
                state.vertex_cache, state.vertex_key = batches, (data["key"], view)
        for group in self.groups:
            for state in group.batch.emitters:
                for batch in state.vertex_cache:
                    out.append((group.sources[batch.instance], batch))
        return out


class ParticleScene:
    """Uploads the frame's particles and records their draws."""

    def __init__(self, renderer, effects) -> None:
        self.renderer, self.effects = renderer, effects
        self._worker = False
        self.sim = ParticleSystems()
        self._model = self._document = None
        self._objects = self._sky = None
        self._sky_settings = None
        self._assets = None
        self._visible = True
        self._objects_visible = True
        self._water_visible = True     # the View Water flag (the water plane in the ground test)
        self._dirty = True
        # A new model's changes ("model", "heights", "objects") since the last
        # sync, and the wind and water table the systems last took.
        self._changes = set()
        self._wind = self._table = None
        # Every source's placement and the heights the systems last took.
        self._signature = self._heights = None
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
        # sync's share of a frame for queued steps (None: step at once).
        self.step_budget = STEP_BUDGET

    # --- inputs -----------------------------------------------------------

    def set_model(self, model: MapModel | None) -> None:
        """A new model of the same map re-places the sources only when its
        objects or heights changed, and moves the ground only with the
        heights, so its systems wait for no step (flush) otherwise."""
        if model is None and self._model is None:
            return
        old, self._model = self._model, model
        if old is None or model is None or self._dirty:
            self._dirty = True
            return
        # Against the heights the systems took (a copy: arrays may change in place).
        heights = (self._heights, model.heights)
        if (heights[0] is None) != (heights[1] is None) or (
                heights[0] is not None and (heights[0].shape != heights[1].shape or not np.array_equal(*heights))):
            self._changes.add("heights")
        if old.objects != model.objects:
            self._changes.add("objects")
        self._changes.add("model")

    def set_document(self, document) -> None:
        if document is not self._document:
            if self._document is not None:
                # Another map: its systems start afresh with its clock.
                self._replace_sim(ParticleSystems())
                self.seconds = 0.
            self._document = document
            self._dirty = True

    def set_object_assets(self, assets: ObjectAssets) -> None:
        if assets is not self._objects:
            self._objects = assets
            self._dirty = True

    def set_sky_assets(self, assets: SkyAssets, settings: SkySettings | None = None) -> None:
        if assets is not self._sky or settings != self._sky_settings:
            self._sky, self._sky_settings = assets, settings
            self._dirty = True

    def set_assets(self, assets: ParticleAssets) -> None:
        if assets is not self._assets:
            self._assets = assets
            self._dirty = True

    def set_lighting(self, lighting: TerrainLighting) -> None:
        if lighting is not self.lighting:
            self.lighting = lighting
            self._dirty = True

    def set_worker(self, on: bool) -> None:
        """Step the systems on a background thread (the view); off, sync
        runs the steps within ``step_budget``."""
        self._worker = bool(on)
        if self._worker:
            self.sim.start_worker()
        else:
            self._replace_sim(self.sim, worker=False)

    def _replace_sim(self, sim: ParticleSystems, worker: bool | None = None) -> None:
        old, self.sim = self.sim, sim
        if old is not sim:
            old.stop_worker()
        if worker is None:
            worker = self._worker
        if worker:
            sim.start_worker()
        else:
            # The steps run here from now on (the rest of the queue too).
            sim.stop_worker()

    def close(self) -> None:
        """Stop the worker thread (the view is going away)."""
        self.sim.stop_worker()

    def frame_begin(self) -> None:
        """The view's frame starts its Python work (ParticleSystems.frame_begin)."""
        self.sim.frame_begin()

    def frame_end(self, next_frame: float) -> None:
        """The view's frame hands over to the device (ParticleSystems.frame_end)."""
        self.sim.frame_end(next_frame)

    def set_visible(self, visible: bool) -> None:
        """The Particles layer (on, as the editor, which has no switch)."""
        visible = bool(visible)
        if visible != self._visible:
            self._visible = visible
            if visible:
                # The editor restarts stopped emitters when they show again
                # (FUN_14014a2a0); TED-Edit starts them afresh.
                self._replace_sim(ParticleSystems())
                self._dirty = True

    def set_objects_visible(self, visible: bool) -> None:
        """Hide Objects hides every owner, which stops its emitters
        (DECOMPILED FUN_14014a2a0); weather and sky systems keep running."""
        visible = bool(visible)
        if visible != self._objects_visible:
            self._objects_visible = visible
            self._dirty = True

    def set_water_visible(self, visible: bool) -> None:
        """The Water layer: the editor's water flag (DAT_140f08d21, on at
        start) also gates the water plane in the particles' ground test
        (DECOMPILED, pass53 section 14), so hiding the water lets particles
        fall through to the terrain. The systems take the new ground as on a
        settings change (``_update_model``: set_ground, no restart)."""
        visible = bool(visible)
        if visible != self._water_visible:
            self._water_visible = visible
            self._changes.add("water")

    def water_level(self) -> float | None:
        """The water table particles collide with: ``water_table`` while
        the Water layer shows, else None."""
        return water_table(self._document) if self._water_visible else None

    def set_hidden_objects(self, ids: frozenset | frozenset[int]) -> None:
        ids = frozenset(ids)
        if ids != getattr(self, "_hidden_objects", frozenset()):
            self._hidden_objects = ids
            self._dirty = True

    def wind(self) -> np.ndarray:
        from .objects import wind_vector
        from .terrain_lighting import _read, current_environment
        if self._document is None:
            return np.zeros(3)
        env = {"env": self.lighting.env if self.lighting is not None else current_environment(self._document)}
        heading = float(_read(self._document, "env.wind_heading", env, 0.) or 0.)
        speed = float(_read(self._document, "env.wind_speed", env, 0.) or 0.)
        return wind_vector(speed, heading)

    def ground(self) -> Callable[..., Any] | tuple[str, float | None] | None:
        """The collider of the current terrain and the shown water table."""
        return ground_collider(getattr(self._model, "heights", None), self.water_level())

    def sources(self) -> list:
        """Every source of the current inputs (objects, sky, weather)."""
        heights = getattr(self._model, "heights", None)
        out = []
        if self._objects_visible:
            out += object_sources(self._model, self._objects, getattr(self, "_hidden_objects", frozenset()))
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

    def _release_mesh(self) -> None:
        if self._mesh is not None:
            self.renderer.release_mesh(self._mesh)
            self._mesh = None

    def clear(self) -> None:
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
    def effect_names(self) -> tuple[str, ...]:
        return tuple(self._effects) + tuple(self._failed_effects)

    def reload_effect(self, name: str) -> bool:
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

    def _effect(self, name: str) -> int | None:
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

    def _texture(self, name: str) -> int:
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

    def _white_texture(self) -> int:
        if self._white is None:
            self._white = self.renderer.load_texture(solid_texture(255, 255, 255))
        return self._white

    def _bind(self, effect: int, method: str, key: str, value: np.ndarray | tuple[float, float, float, float]) -> None:
        if (effect, key) in self._missing:
            return
        try:
            getattr(self.renderer, method)(effect, key, value)
        except UnknownParameterError:
            self._missing.add((effect, key))

    def _bind_globals(self, effect: int, view: np.ndarray, projection: np.ndarray, eye: np.ndarray, width: int,
                      height: int) -> None:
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

    def _presets(self) -> None:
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

    def sync(self, camera: EditorCamera, width: int, height: int, dt: float = 0.) -> None:
        """Advance the systems by ``dt`` and record this frame's draws (the
        steps queued: set_worker, step_budget)."""
        failures = []
        if not self._visible:
            self._lists = ([], [], [], [], [])
            self._release_mesh()
            self.failures = []
            return
        if self._dirty:
            self._set_sources(force=True)
            self._wind, self._table = self.wind(), self.water_level()
            self.sim.set_wind(self._wind)
            self.sim.set_ground(self.ground())
            scenario = self._assets.scenario if self._assets is not None else None
            if scenario is not self.sim.scenario:
                self.sim.set_timeline(scenario)
            self._dirty = False
            self._changes.clear()
            self._keep_heights()
        elif self._changes:
            self._update_model()
            self._keep_heights()
        self.sim.check()
        self.seconds += min(max(float(dt), 0.), MAX_FRAME_DT)
        self.sim.advance(dt, self.step_budget)
        self.draw_frame(camera, width, height, failures)

    def rebind_retained(self, camera: EditorCamera, width: int, height: int, *,
                        hidden_objects: frozenset[int] = frozenset()) -> None:
        if not self._visible:
            self._lists = ([], [], [], [], [])
            return
        self.draw_frame(camera, width, height, retained=True, hidden_objects=hidden_objects)

    def _keep_heights(self) -> None:
        heights = getattr(self._model, "heights", None)
        self._heights = None if heights is None else np.array(heights, copy=True)

    def _update_model(self) -> None:
        """A new model of the same map: the sources follow its objects and
        heights (the sky domes stand on the terrain), the ground its
        heights, and the wind and water table its settings and the Water
        layer."""
        changes, self._changes = self._changes, set()
        if changes & {"heights", "objects"}:
            self._set_sources()
        wind = self.wind()
        if self._wind is None or not np.array_equal(wind, self._wind):
            self._wind = wind
            self.sim.set_wind(wind)
        table = self.water_level()
        if "heights" in changes or table != self._table:
            self._table = table
            self.sim.set_ground(self.ground())

    def _set_sources(self, force: bool = False) -> None:
        """Give the systems the current sources. Unless ``force``, systems
        that already have them wait for no step (set_sources flushes)."""
        sources = self.sources()
        signature = [(s.key, s.file, np.asarray(s.world).tobytes(), s.phase, s.intensity, s.weather)
                     for s in sources]
        if force or signature != self._signature:
            self.sim.set_sources(sources, self._assets)
            self._signature = signature

    def warm(self, camera: EditorCamera, width: int, height: int, seconds: float, frame: float = 1. / 60.) -> None:
        """Capture: run ``seconds`` of frames from a fresh start (the editor's
        systems start when the map opens) and record the last frame. The new
        systems step at once, worker or not."""
        self._replace_sim(ParticleSystems().set_sources(self.sources(), self._assets) if self._visible
                          else ParticleSystems(), worker=False)
        self._wind, self._table = self.wind(), self.water_level()
        self.sim.set_wind(self._wind)
        self.sim.set_ground(self.ground())
        self._dirty = False
        self._changes.clear()
        self._signature = None
        self._keep_heights()
        self.seconds = 0.
        if not self._visible:
            self._lists = ([], [], [], [], [])
            return
        self.sim.set_timeline(self._assets.scenario if self._assets is not None else None)
        self.sim.warm(seconds, frame)
        self.seconds = float(seconds)
        self.draw_frame(camera, width, height)

    def _status(self, failures: list) -> list:
        assets = self._assets
        notes = list(assets.failures) if assets is not None else []
        missing: tuple[str, ...] = tuple(
            name for name in assets.missing if name not in KNOWN_OPTIONAL_PROXY_FILES
        ) if assets is not None else ()
        if missing:
            notes.append("Particle proxies without a file, not drawn (nor by the editor): "
                         + ", ".join(missing))
        return failures + self.sim.failures + notes

    def draw_frame(self, camera: EditorCamera, width: int, height: int,
                   failures: list[str] | None = None, *, retained: bool = False,
                   hidden_objects: frozenset[int] = frozenset()) -> None:
        """Build and record the frame's draws. The particles change only
        when a system steps (10 times a second) or the camera moves; other
        frames keep the last mesh and draws."""
        failures = [] if failures is None else failures
        _, view, projection = camera.matrices(width, height)
        view = np.asarray(view, dtype=np.float64)
        projection = np.asarray(projection, dtype=np.float64)
        key = (id(self.sim), self.sim.version, view.tobytes(), projection.tobytes(), width, height, hidden_objects)
        if key == self._frame_key and self._mesh is not None:
            self.failures = self._status(failures + self._frame_failures)
            return
        self._frame_key = None
        self._lists = ([], [], [], [], [])
        cam = Camera.from_matrices(view, projection)
        batches = (self.sim.retained_batches(cam, view @ projection) if retained
                   else self.sim.batches(cam, view @ projection))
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
            is_hidden_object: bool = source.key[:1] == ("object",) and source.key[1] in hidden_objects
            if is_hidden_object:
                continue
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
        # The same records joined as plain words (structured concatenation is slow).
        all_vertices = np.concatenate([v.view(np.float32) for v in vertices]).view(VERTEX)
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
    def background_draws(self) -> list:
        return list(self._lists[0])

    @property
    def transparent_draws(self) -> list:
        """Transparent-phase particle draws, far to near."""
        return list(self._lists[1])

    @property
    def transparent_distances(self) -> list:
        return list(self._lists[2])

    @property
    def heat_draws(self) -> list:
        """Heat-phase particle draws (heat emitters), far to near."""
        return list(self._lists[3])

    @property
    def heat_distances(self) -> list:
        return list(self._lists[4])
