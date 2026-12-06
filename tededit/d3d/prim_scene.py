"""Decal and track prims drawn after the terrain, shared by the view and capture.

The order is the editor's (pass41): every track (markers, textured ribbon,
spline), then one decal batch per render mode, ascending. Water tracks
(track_type 0) are not in that run: they draw after the water (pass49). Each prim goes
through its mode's game effect with the first valid technique, plus the
engine's fixed-function inputs and render states from prims.py.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from .prims import (DECAL_ATLAS, DRAWN_MODES, FVF_LINE, FVF_PRIM, HEAT_MODE, MARKER_MODE, UNLIT_DECAL_MODES,
                    MODE_EFFECTS, RS, SKIPPED_MODES, STATE_RENDER, STATE_SAMPLER, TRACK_MODE, TerrainSampler,
                    d3d_material, decal_batches, prim_lights, prim_render_states, sampler_states, track_markers,
                    track_address_modes, track_prims, track_stage_states, track_texture_transform)
from .camera import prim_projection
from .renderer import (D3DTS_PROJECTION, STATE_TRANSFORM, TOPOLOGY_LINES, TOPOLOGY_TRIANGLES, RendererError,
                       UnknownParameterError, copy_target_draw)
from .scene import solid_texture
from .terrain_lighting import _read, terrain_lighting
from .water import MODE_NONE, water_mode

if TYPE_CHECKING:
    from ..features import TrackInfo
    from ..model import MapModel
    from .camera import EditorCamera
    from .prims import TrackPrims
    from .terrain_lighting import TerrainLighting

# Preset ids after the terrain's preset 0. PRESET_UNLIT_AFTER keeps the
# technique's Lighting = false for UNLIT_DECAL_MODES (pass41 D5).
PRESET_TRIANGLES, PRESET_TRIANGLES_AFTER, PRESET_LINES, PRESET_LINES_AFTER = 1, 2, 3, 4
PRESET_UNLIT_AFTER = 5
# Water tracks' lines: the plain projection (pass49).
PRESET_LINES_WATER = 19
# Water uses 6, 8 and 9 (water_scene), objects 7, 14 and 18, sky 10..13 and
# 16, the shadow darken 15, the post heat 17, the water tracks' lines 19,
# the overlays 24..30; tracks follow from 32.
PRESET_FIRST_TRACK = 32
RIBBON_DEPTH_WRITES = (STATE_RENDER, 0, RS["ZWRITEENABLE"], 0)
# The stored-matrix id of the depth-biased prim projection (track texture
# transforms use the track numbers below it).
PRIM_PROJECTION = 4096
PRIM_PROJECTION_STATE = (STATE_TRANSFORM, 0, D3DTS_PROJECTION, PRIM_PROJECTION)
# OBSERVED on every prim draw of object_render_trace (pass41 section 4).
DISTANCE_FADE_VALS = (-0.001, 11.)
_SAMP_MAGFILTER, _SAMP_MINFILTER, _SAMP_MIPFILTER, _LINEAR = 5, 6, 7, 2
ATLAS_KEY = "decal_atlas"
# A spec standing for the copy of the frame that mode 10 (PrimHeat) samples.
HEAT_COPY = "<heat copy>"
_EXTERNAL = object()
_NOT_READY = -4  # renderer status: a device reset is pending; the view retries


def _recoverable(exc: ValueError | RendererError) -> bool:
    """Per-item failures are reported and skipped; a pending reset is not one."""
    return not (isinstance(exc, RendererError) and exc.status == _NOT_READY)


def track_texture_key(name: str) -> tuple[str, str]:
    return ("track", name.lower())


def prim_texture_names(model: MapModel | None) -> dict:
    """Raw texture requests for the prims: the decal atlas and each track texture."""
    names = {}
    if model is not None and model.decals:
        names[ATLAS_KEY] = DECAL_ATLAS
    for track in (model.tracks or ()) if model is not None else ():
        if track.texture:
            names[track_texture_key(track.texture)] = track.texture
    return names


def is_prim_texture_key(key: int | str | tuple[str, str]) -> bool:
    return key == ATLAS_KEY or (isinstance(key, tuple) and key[:1] == ("track",))


def water_level(document) -> float | None:
    """Water plane height, or None when the map has no water.

    DECOMPILED (pass42 section 1, answering Q13's water half): the culling
    test reads terrain +0x200 and +0x204, which the loader fills from minis
    0x15 water_table_height and 0x16 water_render_mode; mode None (0) is no
    water. The kernel surfaces the mode by name, so "None" must not count.
    """
    if water_mode(document) == MODE_NONE:
        return None
    return float(_read(document, "terrain.water_table_height", None, 0.))


def _stage0_filters() -> list[tuple[int, int, int, int]]:
    return [(STATE_SAMPLER, 0, state, _LINEAR) for state in (_SAMP_MAGFILTER, _SAMP_MINFILTER, _SAMP_MIPFILTER)]


# DECOMPILED FUN_1400ad7f0 (pass48): in the Tracks tool every click sets the
# current track's display flags to 7 (markers, spline, ribbon) and every other
# track's to 4 (ribbon only).
TOOL_CURRENT_FLAGS, TOOL_OTHER_FLAGS = 7, 4


def with_display_flags(track: TrackInfo, flags: int) -> TrackInfo:
    """The track drawn with other display flags; the map is not changed."""
    props = tuple((key, flags if key == "display_flags" else value) for key, value in track.properties)
    if not any(key == "display_flags" for key, _ in props):
        props += (("display_flags", flags),)
    return replace(track, properties=props)


def _scaled_alpha(vertices: np.ndarray, opacity: float) -> np.ndarray:
    if opacity >= 1 or not len(vertices):
        return vertices
    vertices = vertices.copy()
    colour = vertices["colour"].astype(np.uint64)
    alpha = np.rint((colour >> 24) * max(0., opacity)).astype(np.uint64)
    vertices["colour"] = ((alpha << 24) | (colour & 0xFFFFFF)).astype(np.uint32)
    return vertices


class PrimScene:
    def __init__(self, renderer, effects) -> None:
        self.renderer, self.effects = renderer, effects
        self._model = self._document = None
        self._decals, self._decal_state = (), (True, 1.)
        self._tracks, self._track_state = (), (True, 1.)
        # While the Tracks tool is active: current track, selected point, draw guides.
        self._track_tool: tuple[int, int, bool] | None = None
        self._texture_bytes = {}
        # Geometry depends on the heights and the water level only; both caches
        # survive document, layer, texture and opacity changes.
        self._sampler = self._heights_key = None
        self._water = None
        self._cache, self._track_cache = {}, {}
        self._dirty = True
        self._effects = {}        # effect name -> renderer id
        self._failed_effects = {}
        self._missing = set()
        self._meshes, self._textures = [], []
        self._specs = []          # draws with the effect by name
        self._water_specs = []    # water tracks, drawn after the water (pass49)
        self._tracks_built = []
        # Mode 10's frame copy: a full-size target and the effect it is bound to.
        self._heat_target = self._heat_size = self._heat_bound = self._heat_failure = None
        self.lighting = terrain_lighting(None)
        # The document whose lighting is current, or _EXTERNAL when the owner
        # supplies TerrainScene's (reading the environment costs ~1 s on Naboo).
        self._lighting_source = None
        self.failures, self.skipped = [], {}

    # --- inputs -----------------------------------------------------------

    def _drop_geometry(self) -> None:
        self._sampler, self._cache, self._track_cache = None, {}, {}

    def set_model(self, model: MapModel | None) -> None:
        """The prims read only the heights (decals and tracks come from
        set_decals and set_tracks), so an object edit rebuilds nothing,
        unless the last build reported a failure, which it then retries."""
        heights = None if model is None else model.heights
        key = None if heights is None else (heights.shape, hash(np.ascontiguousarray(heights).tobytes()))
        if key != self._heights_key:
            self._heights_key = key
            self._drop_geometry()
            self._dirty = True
        elif model is not self._model and self.failures:
            self._dirty = True
        self._model = model

    def set_document(self, document) -> None:
        # Lighting and fog are re-read on every rebuild, which only re-uploads
        # meshes; geometry is recomputed only when the water level changes.
        water = water_level(document)
        if water != self._water:
            self._water = water
            self._drop_geometry()
            self._dirty = True
        if document is not self._document:
            self._document = document
            self._dirty = True

    def set_lighting(self, lighting: TerrainLighting) -> None:
        """Use the terrain's environment lighting instead of reading it again."""
        if lighting is not self.lighting:
            self.lighting, self._lighting_source = lighting, _EXTERNAL
            self._dirty = True

    def set_decals(self, decals: tuple | None, visible: bool = True, opacity: float = 1.0) -> None:
        state = tuple(decals or ()), (bool(visible), float(opacity))
        if state != (self._decals, self._decal_state):
            self._decals, self._decal_state = state
            self._dirty = True

    def set_tracks(self, tracks: tuple | None, visible: bool = True, opacity: float = 1.0) -> None:
        state = tuple(tracks or ()), (bool(visible), float(opacity))
        if state != (self._tracks, self._track_state):
            self._tracks, self._track_state = state
            self._dirty = True

    def set_track_tool(
        self, active: bool, current: int = -1, point: int = -1, *, draw_guides: bool = True,
    ) -> None:
        """The Tracks tool's display: the current track with markers and
        spline, its selected point yellow, the others ribbon only (pass48).
        TED-Edit shows this without writing the flags into the map (D4)."""
        state: tuple[int, int, bool] | None = (int(current), int(point), draw_guides) if active else None
        if state != self._track_tool:
            self._track_tool = state
            self._dirty = True

    def set_texture_bytes(self, textures: dict) -> None:
        textures = {k: v for k, v in dict(textures).items() if is_prim_texture_key(k)}
        if textures != self._texture_bytes:
            self._texture_bytes = textures
            self._dirty = True

    @property
    def effect_names(self) -> tuple[str, ...]:
        """Loaded prim effects and those that failed, which a fixed file may reload."""
        return tuple(self._effects) + tuple(self._failed_effects)

    @property
    def draws(self) -> list:
        out = []
        for name, *fields in self._specs:
            if name == HEAT_COPY:
                if self._heat_bound is not None:
                    out.append(copy_target_draw(self._heat_target))
                continue
            effect = self._effects.get(name)
            if effect is not None:
                out.append((effect, *fields))
        return out

    @property
    def water_track_draws(self) -> list:
        """Tracks of track_type 0, which the editor draws in the water phase
        right after the water, with the plain projection (DECOMPILED
        FUN_1400fcc60: task type 5 in phase 7, FUN_140102c50 case 5; OBSERVED
        trace_water). They exist only while the map has water (mode not
        None); the caller adds them only while View Water is on."""
        return [(effect, *fields) for name, *fields in self._water_specs
                if (effect := self._effects.get(name)) is not None]

    # --- effects and globals ------------------------------------------------

    def _bind(self, effect: int, method: str, key: str, value: np.ndarray | tuple[float, float, float, float]) -> None:
        if (effect, key) in self._missing:
            return
        try:
            getattr(self.renderer, method)(effect, key, value)
        except UnknownParameterError:
            self._missing.add((effect, key))

    def _bind_globals(self, effect: int, camera_args: tuple[EditorCamera, int, int] | None) -> None:
        for key, value in self.lighting.constants.items():
            method = ("set_matrix_array" if value.ndim == 3 else
                      "set_float_array" if len(value) == 2 else "set_vector")
            self._bind(effect, method, key, value)
        self._bind(effect, "set_float_array", "DISTANCE_FADE_VALS", np.array(DISTANCE_FADE_VALS, dtype=np.float32))
        if camera_args is None:
            return
        camera, width, height = camera_args
        world, view, _ = camera.matrices(width, height)
        # Shader prims read the same depth-biased projection (OBSERVED object_render_trace, pass48).
        projection = prim_projection(camera, width, height)
        world_view = world @ view
        for key, value in (("WORLD", world), ("VIEW", view), ("PROJECTION", projection),
                           ("WORLDVIEW", world_view), ("VIEWPROJECTION", view @ projection),
                           ("WORLDVIEWPROJECTION", world_view @ projection),
                           ("WORLDINVERSE", np.linalg.inv(world)), ("VIEWINVERSE", np.linalg.inv(view)),
                           ("WORLDVIEWINVERSE", np.linalg.inv(world_view))):
            self._bind(effect, "set_matrix", key, value)
        for key in ("EYE_POSITION", "EYE_OBJ_POSITION"):
            self._bind(effect, "set_vector", key, (*camera.eye, 1))
        self._bind(effect, "set_vector", "RESOLUTION_CONSTANTS", (width, height, .5 / width, .5 / height))

    def _load_effect(self, name: str) -> int:
        effect = self.renderer.load_effect(self.effects.resolve(name).data)
        self._missing = {entry for entry in self._missing if entry[0] != effect}
        return effect

    def _ensure_effects(self, names: list) -> None:
        for name in names:
            if name in self._effects or name in self._failed_effects:
                continue
            try:
                self._effects[name] = self._load_effect(name)
            except Exception as exc:
                self._failed_effects[name] = str(exc)

    def reload_effect(self, name: str) -> bool:
        """Replace one prim effect; a failed load keeps the previous one."""
        if name not in self._effects and name not in self._failed_effects:
            return False
        candidate = self._load_effect(name)
        old = self._effects.get(name)
        self._effects[name] = candidate
        self._failed_effects.pop(name, None)
        if old is not None:
            self.renderer.release_effect(old)
            self._missing = {entry for entry in self._missing if entry[0] != old}
        return True

    # --- building ---------------------------------------------------------

    def _release(self, meshes: list, textures: list | tuple) -> None:
        for mesh in meshes:
            self.renderer.release_mesh(mesh)
        for texture in textures:
            self.renderer.release_texture(texture)

    def _sampler_for(self, model: MapModel) -> TerrainSampler:
        if self._sampler is None:
            self._sampler = TerrainSampler(model.heights, water=self._water)
        return self._sampler

    def _track_prims(self, sampler: TerrainSampler, track: TrackInfo) -> TrackPrims:
        """Cached per track; a failure is cached too, as its message."""
        try:
            built = self._track_cache.get(track)
        except TypeError:
            return track_prims(sampler, track)
        if built is None:
            try:
                built = track_prims(sampler, track)
            except Exception as exc:
                built = f"{type(exc).__name__}: {exc}"
            self._track_cache[track] = built
        if isinstance(built, str):
            raise ValueError(built)
        return built

    def _rebuild(self) -> None:
        model = self._model
        if self._lighting_source is not _EXTERNAL and self._lighting_source is not self._document:
            self.lighting, self._lighting_source = terrain_lighting(self._document), self._document
        sampler = self._sampler_for(model)
        meshes, textures, specs, water_specs, failures, tracks_built = [], [], [], [], [], []
        decals = self._decals if self._decal_state[0] and self._decal_state[1] > 0 else ()
        tracks = self._tracks if self._track_state[0] and self._track_state[1] > 0 else ()
        before, after = prim_render_states(self.lighting)
        line_before, line_after = prim_render_states(self.lighting, lines=True)
        # Every prim draws with the engine's depth-biased projection (pass48),
        # except the water tracks, which also write RGBA (pass49).
        water_before = prim_render_states(self.lighting, water=True)[0]
        water_line_before = prim_render_states(self.lighting, lines=True, water=True)[0]
        before, line_before = before + [PRIM_PROJECTION_STATE], line_before + [PRIM_PROJECTION_STATE]
        filters = _stage0_filters()
        self.renderer.set_state_preset(PRESET_TRIANGLES, before + sampler_states() + filters)
        self.renderer.set_state_preset(PRESET_TRIANGLES_AFTER, after)
        self.renderer.set_state_preset(PRESET_LINES, line_before + sampler_states() + filters)
        self.renderer.set_state_preset(PRESET_LINES_WATER, water_line_before + sampler_states() + filters)
        self.renderer.set_state_preset(PRESET_LINES_AFTER, line_after)
        self.renderer.set_state_preset(PRESET_UNLIT_AFTER, prim_render_states(self.lighting, unlit=True)[1])
        track_textures, skipped, atlas = {}, {}, None
        white = []

        def texture(key: str | tuple[str, str], name: str) -> int:
            """Load once; bad or missing bytes fall back to white and are reported."""
            data = self._texture_bytes.get(key)
            if data is not None:
                try:
                    resource = self.renderer.load_texture(data)
                    textures.append(resource)
                    return resource
                except Exception as exc:
                    if not _recoverable(exc):
                        raise
                    failures.append(f"Prim texture {name} failed to load ({exc}); using white")
            else:
                failures.append(f"Missing prim texture {name}; using white")
            if not white:
                white.append(self.renderer.load_texture(solid_texture(255, 255, 255)))
                textures.append(white[0])
            return white[0]

        try:
            # The editor draws a loaded map's tracks in reverse file order (pass41 T2).
            if len(tracks) > PRIM_PROJECTION:
                failures.append(f"Only the first {PRIM_PROJECTION} tracks are drawn")
                tracks = tracks[:PRIM_PROJECTION]
            for number, track in reversed(list(enumerate(tracks))):
                item_meshes, item_specs = [], []
                # DECOMPILED FUN_1400fcc60 (pass49): track_type 0 (track +0x1a8)
                # draws in the water phase, and only while the map has water.
                on_water = int(dict(track.properties).get("track_type", 2)) == 0
                if on_water and self._water is None:
                    continue
                try:
                    point = -1
                    if self._track_tool is not None:
                        current, point, draw_guides = self._track_tool
                        show_track_guides: bool = draw_guides and number == current
                        track = with_display_flags(track, TOOL_CURRENT_FLAGS if show_track_guides else TOOL_OTHER_FLAGS)
                        point = point if number == current else -1
                    built = self._track_prims(sampler, track)
                    if point >= 0 and len(built.markers):
                        built = replace(built, markers=track_markers(sampler, track, selected=point))
                    key = track_texture_key(track.texture or "")
                    if len(built.ribbon_indices) and key not in track_textures:
                        track_textures[key] = texture(key, track.texture or "(no track texture)")
                    lines = np.concatenate((built.markers, built.spline))
                    line_mesh = self.renderer.set_prim_mesh(lines, FVF_LINE) if len(lines) else None
                    if line_mesh is not None:
                        item_meshes.append(line_mesh)

                    def line_draw(start: int, count: int) -> tuple[int | str, ...]:
                        return (MODE_EFFECTS[MARKER_MODE], line_mesh, start, count, -1,
                                PRESET_LINES_WATER if on_water else PRESET_LINES, PRESET_LINES_AFTER, -1,
                                TOPOLOGY_LINES, -1)
                    if len(built.markers):
                        item_specs.append(line_draw(0, len(built.markers) // 2))
                    ribbon = len(built.ribbon_indices) > 0
                    if ribbon:
                        mesh = self.renderer.set_prim_mesh(_scaled_alpha(built.ribbon, self._track_state[1]),
                                                           FVF_PRIM, built.ribbon_indices)
                        item_meshes.append(mesh)
                        preset = PRESET_FIRST_TRACK + number
                        address_u, address_v = track_address_modes(track)
                        # PrimDiffuseAlpha sets no depth writes; the editor draws ribbons
                        # without them (OBSERVED pass48 section 6), which matters once
                        # the biased depth would hide objects behind a ribbon.
                        self.renderer.set_state_preset(preset, (water_before if on_water else before)
                                                       + sampler_states(address_u, address_v)
                                                       + filters + track_stage_states() + [RIBBON_DEPTH_WRITES])
                        item_specs.append((MODE_EFFECTS[TRACK_MODE], mesh, 0, len(built.ribbon_indices) // 3, -1,
                                           preset, PRESET_TRIANGLES_AFTER, track_textures[key],
                                           TOPOLOGY_TRIANGLES, number))
                    if len(built.spline):
                        item_specs.append(line_draw(len(built.markers), len(built.spline) // 2))
                except Exception as exc:
                    self._release(item_meshes, ())
                    if not _recoverable(exc):
                        raise
                    failures.append(f"Track {number} skipped: {exc}")
                    continue
                meshes.extend(item_meshes)
                (water_specs if on_water else specs).extend(item_specs)
                if ribbon:
                    tracks_built.append((number, track))

            for batch in decal_batches(sampler, decals, self._cache, failures):
                if batch.mode not in DRAWN_MODES:
                    skipped[batch.mode] = skipped.get(batch.mode, 0) + len(batch.sources)
                    continue
                try:
                    if atlas is None:
                        atlas = texture(ATLAS_KEY, DECAL_ATLAS)
                    mesh = self.renderer.set_prim_mesh(_scaled_alpha(batch.vertices, self._decal_state[1]),
                                                       FVF_PRIM, batch.indices)
                except Exception as exc:
                    if not _recoverable(exc):
                        raise
                    failures.append(f"Decal mode {batch.mode} batch skipped ({len(batch.sources)} decals): {exc}")
                    continue
                meshes.append(mesh)
                if batch.mode == HEAT_MODE:
                    specs.append((HEAT_COPY,))
                after_preset = PRESET_UNLIT_AFTER if batch.mode in UNLIT_DECAL_MODES else PRESET_TRIANGLES_AFTER
                specs.append((MODE_EFFECTS[batch.mode], mesh, 0, batch.primitive_count, -1,
                              PRESET_TRIANGLES, after_preset, atlas, TOPOLOGY_TRIANGLES, -1))
        except Exception:
            self._release(meshes, textures)
            raise
        self._release(self._meshes, self._textures)
        self._meshes, self._textures, self._specs, self._water_specs = meshes, textures, specs, water_specs
        self._tracks_built, self.skipped = tracks_built, skipped
        self._ensure_effects(sorted({spec[0] for spec in specs + water_specs} - {HEAT_COPY}))
        for name, error in sorted(self._failed_effects.items()):
            if any(spec[0] == name for spec in specs + water_specs):
                failures.append(f"Prim effect {name} unavailable: {error}")
        for mode, count in sorted(skipped.items()):
            failures.append(f"Decal render mode {mode} not drawn ({count} decals): {SKIPPED_MODES[mode]}")
        self.failures = failures
        self._dirty = False

    def _drop_heat_target(self) -> None:
        if self._heat_target is not None:
            self.renderer.release_texture(self._heat_target)
        self._heat_target = self._heat_size = self._heat_bound = self._heat_failure = None

    def _sync_heat_target(self, width: int, height: int) -> None:
        """Mode 10 (PrimHeat) samples SceneTexture : HEAT_TEXTURE at the
        screen position plus a distortion from the atlas. The engine never
        binds it (no HEAT_TEXTURE string in the editor or the game, pass47
        section 6: THEORY, its decals sample nothing and draw black).
        Deliberate deviation D3: bind a copy of the frame as it stands before
        the mode 10 batch, the shader's intent."""
        effect = self._effects.get(MODE_EFFECTS[HEAT_MODE])
        if effect is None or not any(spec[0] == HEAT_COPY for spec in self._specs):
            if self._heat_target is not None:
                self._drop_heat_target()
            return
        if self._heat_bound != effect:
            self._heat_failure = None
        if self._heat_size != (width, height):
            target = self.renderer.create_target(width, height)
            old = self._heat_target
            self._heat_target, self._heat_size, self._heat_bound = target, (width, height), None
            if old is not None:
                self.renderer.release_texture(old)
        if self._heat_bound != effect:
            try:
                self.renderer.set_texture(effect, "SceneTexture", self._heat_target)
            except UnknownParameterError as exc:
                # Its decals then sample nothing; reported on every sync below.
                self._heat_failure = f"Prim effect PrimHeat has no SceneTexture: {exc}"
            self._heat_bound = effect
        if self._heat_failure and self._heat_failure not in self.failures:
            self.failures = list(self.failures) + [self._heat_failure]

    def clear(self) -> None:
        self._release(self._meshes, self._textures)
        self._meshes, self._textures, self._specs, self._tracks_built = [], [], [], []
        self._water_specs = []
        self._drop_heat_target()
        for effect in self._effects.values():
            self.renderer.release_effect(effect)
        self._effects, self._failed_effects, self._missing = {}, {}, set()

    def sync(self, camera: EditorCamera, width: int, height: int, seconds: float = 0.) -> None:
        model = self._model
        if model is None or model.heights is None or min(model.heights.shape) < 2:
            if self._specs or self._water_specs or self._meshes:
                self._release(self._meshes, self._textures)
                self._meshes, self._textures, self._specs, self._tracks_built = [], [], [], []
                self._water_specs = []
            self._dirty = True
            return
        if self._dirty:
            self._rebuild()
        self._sync_heat_target(width, height)
        if not self._specs and not self._water_specs:
            return
        world, view, projection = camera.matrices(width, height)
        self.renderer.set_texture_transform(PRIM_PROJECTION, prim_projection(camera, width, height))
        lights = prim_lights(self.lighting)
        # PrimDiffuseAlpha's material, which its technique also sets; the lit
        # prims (mode 7, shader modes) never see the editor's leftovers (D5).
        self.renderer.set_fixed_function(world, view, projection, lights, d3d_material())
        for number, track in self._tracks_built:
            self.renderer.set_texture_transform(number, track_texture_transform(track, seconds))
        for effect in self._effects.values():
            self._bind_globals(effect, (camera, width, height))
