"""Phase 0 terrain setup shared by the native viewport and offscreen capture."""

import numpy as np

from ..gamedata import texture_path
from ..terrain import build_mesh
from .renderer import UnknownParameterError

TERRAIN_EFFECT = "TerrainRenderBaked.fx"


def load_texture_bytes(gamedata, names):
    """Resolve original DDS/TGA bytes; D3DX, rather than Python, decodes them."""
    textures, failures = {}, []
    for slot, name in enumerate(names):
        if not name:
            continue
        try:
            path = texture_path(gamedata, name)
            if path is None:
                raise FileNotFoundError(name)
            textures[slot] = gamedata.read(path)
        except Exception as exc:
            failures.append(f"{slot}: {exc}")
    return textures, failures


class TerrainScene:
    def __init__(self, renderer, effects):
        self.renderer, self.effects = renderer, effects
        self.mesh = self.texture = self.effect = None
        self._geometry = self._texture_bytes = None
        self._mesh_dirty = self._texture_dirty = False
        self._camera_args = None
        self._missing = set()

    @property
    def draws(self):
        if any(resource is None for resource in (self.mesh, self.texture, self.effect)):
            return []
        return [(self.effect, self.mesh)]

    def set_model(self, model):
        self._geometry = build_mesh(model) if model.heights is not None else None
        self._mesh_dirty = True

    def set_texture_bytes(self, textures):
        data = textures.get(0)
        if data != self._texture_bytes:
            self._texture_bytes = data
            self._texture_dirty = True

    def _bind(self, effect, method, key, value):
        if (effect, key) in self._missing:
            return
        try:
            getattr(self.renderer, method)(effect, key, value)
        except UnknownParameterError:
            # A mod may intentionally omit a parameter the retail effect uses.
            self._missing.add((effect, key))

    def _bind_effect(self, effect):
        if self.texture is not None:
            self._bind(effect, "set_texture", "diffuseTexture", self.texture)
        self._bind(effect, "set_vector", "diffuseTexU", (0.01, 0, 0, 0))
        self._bind(effect, "set_vector", "diffuseTexV", (0, 0.01, 0, 0))
        self._bind(effect, "set_float_array", "FOG_VALS", (0, 0))
        if self._camera_args is not None:
            self._bind_camera(effect, *self._camera_args)

    def _bind_camera(self, effect, camera, width, height):
        world, view, projection = camera.matrices(width, height)
        for key, value in (("WORLD", world), ("VIEW", view), ("PROJECTION", projection),
                           ("WORLDVIEW", world @ view), ("VIEWPROJECTION", view @ projection),
                           ("WORLDVIEWPROJECTION", world @ view @ projection)):
            self._bind(effect, "set_matrix", key, value)
        self._bind(effect, "set_vector", "EYE_POSITION", (*camera.eye, 1))

    def reload_effect(self, name=TERRAIN_EFFECT):
        """Commit a replacement only after loading and rebinding succeed."""
        candidate = None
        try:
            candidate = self.renderer.load_effect(self.effects.resolve(name).data)
            self._missing = {entry for entry in self._missing if entry[0] != candidate}
            self._bind_effect(candidate)
        except Exception:
            if candidate is not None:
                self.renderer.release_effect(candidate)
            # Shared effect parameters may have changed; restore the old values.
            if self.effect is not None:
                self._bind_effect(self.effect)
            raise
        old, self.effect = self.effect, candidate
        if old is not None:
            self.renderer.release_effect(old)
            self._missing = {entry for entry in self._missing if entry[0] != old}

    def sync(self, camera, width, height):
        self._camera_args = camera, width, height
        if self._mesh_dirty:
            candidate = None
            if self._geometry is not None and self._geometry.indices.size:
                geometry = self._geometry
                candidate = self.renderer.set_mesh(geometry.vertices[:, :3], geometry.vertices[:, 3:6],
                    np.full(len(geometry.vertices), 0xFFFFFFFF, dtype=np.uint32), geometry.indices)
            if self.mesh is not None:
                self.renderer.release_mesh(self.mesh)
            self.mesh, self._mesh_dirty = candidate, False
        if self._texture_dirty:
            candidate = (self.renderer.load_texture(self._texture_bytes)
                         if self._texture_bytes is not None else None)
            old, self.texture = self.texture, candidate
            if self.effect is not None and candidate is not None:
                self._bind(self.effect, "set_texture", "diffuseTexture", candidate)
            if old is not None:
                self.renderer.release_texture(old)
            self._texture_dirty = False
        if self.mesh is None or self.texture is None:
            return
        if self.effect is None:
            self.reload_effect()
        self._bind_camera(self.effect, camera, width, height)
