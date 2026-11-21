"""Terrain-only skirmish lobby images, with world +x right and +y up."""

from collections.abc import Mapping
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from . import gamedata
from .dds import decode_dds, decode_tga
from .dds_write import build_mips, write_dds
from .raster import hillshade, layer_rgba

if TYPE_CHECKING:
    from collections.abc import Callable
    from .document import MapDocument
    from .model import MapModel

_LOG = logging.getLogger(__name__)
# Why the last GL render returned None ("" after a GL image): the CLI's
# preview reports it instead of using the software image (M6 Decision 15).
gl_failure = ""

SOFTWARE_AMBIENT_RATIO = 0.45
BAKED_LIGHT_MAX = 255


class PreviewUnavailable(RuntimeError):
    """The GL preview could not render and the caller refused the software one."""


def _model(document):
    return document.to_model() if hasattr(document, "to_model") else document


def _slot_images(model, textures):
    """Providers may be slot->RGBA mappings, slot callables, or GameData."""
    images = {}
    if textures is None or model.layers is None:
        return images
    for slot in map(int, np.unique(model.layers)):
        try:
            if isinstance(textures, Mapping):
                image = textures.get(slot)
            elif callable(textures):
                image = textures(slot)
            else:
                name = model.layer_names[slot] if slot < len(model.layer_names) else ""
                path = gamedata.texture_path(textures, name) if name else None
                if path is None:
                    continue
                decoder = decode_dds if path.lower().endswith(".dds") else decode_tga
                image = decoder(textures.read(path))
            if image is None:
                continue
            image = np.asarray(image)
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 4 or 0 in image.shape:
                raise ValueError("Texture must be nonempty uint8 RGBA")
            images[slot] = image
        except (OSError, ValueError, KeyError) as exc:
            _LOG.warning("Preview slot %s uses its palette colour: %s", slot, exc)
    return images


def _render_gl(model, images, size):
    # Import lazily so the software path works without Qt or PyOpenGL.
    global gl_failure
    try:
        from .ui.terrain3d import render_gl_preview
        image = render_gl_preview(model, images, size)
    except Exception as exc:
        _LOG.debug("GL preview unavailable; using software: %s", exc, exc_info=True)
        gl_failure = str(exc) or type(exc).__name__
        return None
    gl_failure = "" if image is not None else "no desktop OpenGL 3.3 context"
    return image


def _render_software(model: "MapModel", images: dict[int, np.ndarray], size: int,
                     lighting: Literal["baked", "fallback_unbaked"] = "baked") -> np.ndarray:
    z = np.asarray(model.heights, dtype=np.float32)
    slots = np.zeros(z.shape, dtype=np.uint8) if model.layers is None else np.asarray(model.layers)
    if slots.shape != z.shape:
        raise ValueError("Layer slots must match the heightfield")
    colours = layer_rgba(slots).astype(np.float32)
    for slot, image in images.items():
        colours[slots == slot, :3] = image[..., :3].mean(axis=(0, 1))
    illumination: np.ndarray = SOFTWARE_AMBIENT_RATIO + (1 - SOFTWARE_AMBIENT_RATIO) * hillshade(z)
    if model.light is not None:
        if model.light.shape != z.shape:
            raise ValueError("Baked light must match the heightfield")
        baked_ratio: np.ndarray = np.asarray(model.light, dtype=np.float32) / BAKED_LIGHT_MAX
        # Fresh and partly baked maps need visible relief in agent review images.
        if lighting == "fallback_unbaked":
            baked_ratio = np.where(model.light == 0, 1, baked_ratio)
        illumination *= baked_ratio
    colours[..., :3] *= illumination[..., None]
    colours[..., 3] = 255
    # Sample the same world bounds as GL, then flip stored +y rows for display.
    h, w = z.shape
    x = (np.arange(size) + 0.5) / size * (w - 1)
    y = (np.arange(size) + 0.5) / size * (h - 1)
    ix, iy = x.astype(int), y.astype(int)
    jx, jy = np.minimum(ix + 1, w - 1), np.minimum(iy + 1, h - 1)
    tx, ty = (x - ix)[None, :, None], (y - iy)[:, None, None]
    bottom = colours[iy[:, None], ix] * (1 - tx) + colours[iy[:, None], jx] * tx
    top = colours[jy[:, None], ix] * (1 - tx) + colours[jy[:, None], jx] * tx
    return np.ascontiguousarray(np.rint(np.clip(bottom * (1 - ty) + top * ty, 0, 255))[::-1], dtype=np.uint8)


def render_preview(document: "MapDocument | MapModel",
                   textures: "Mapping[int, np.ndarray] | Callable[[int], np.ndarray | None] | gamedata.GameData | None" = None,
                   size: int = 512, *, require_gl: bool = False, prefer_gl: bool = True,
                   lighting: Literal["baked", "fallback_unbaked"] = "baked") -> np.ndarray:
    """Render a model/document to top-origin RGBA, preferring offscreen GL.

    Software uses mean texture colours, baked light, and world-space hillshade.
    Neither path includes objects or editor overlays. Stored arrays are untouched.
    With ``require_gl`` a GL failure raises PreviewUnavailable(reason)
    instead of falling back to software (the CLI never falls back silently).
    ``prefer_gl=False`` keeps headless callers from importing the Qt renderer.
    Agent-only ``lighting="fallback_unbaked"`` uses software hillshade with its
    ambient floor wherever baked light is absent or zero.
    """
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 1:
        raise ValueError("Preview size must be a positive integer")
    model = _model(document)
    if model.heights is None:
        raise ValueError("Lobby previews require a terrain heightfield")
    z = np.asarray(model.heights)
    if z.ndim != 2 or 0 in z.shape or not np.isfinite(z).all():
        raise ValueError("Preview requires a finite nonempty heightfield")
    images = _slot_images(model, textures)
    # Singleton axes have no mesh triangles; use software for these small maps.
    if require_gl and min(z.shape) < 2:
        raise PreviewUnavailable("the heightfield is too small for a GL mesh")
    image: np.ndarray | None = _render_gl(model, images, int(size)) if prefer_gl and lighting == "baked" and min(z.shape) > 1 else None
    if require_gl and image is None:
        raise PreviewUnavailable(gl_failure or "no desktop OpenGL 3.3 context")
    return image if image is not None else _render_software(model, images, int(size), lighting)


def preview_path(document, mod_root=None, *, path=None) -> Path:
    """Resolve a destination and refuse game-install paths outside root/Mods."""
    if path is not None and mod_root is not None:
        raise ValueError("Specify a mod folder or an explicit DDS path, not both")
    if path is None:
        if mod_root is None:
            raise ValueError("A mod folder or DDS path is required")
        destination = Path(mod_root).expanduser()
        if destination.suffix.lower() != ".dds":
            destination /= Path("Data/Art/Textures") / (Path(document.path).stem + ".DDS")
    else:
        destination = Path(path).expanduser()
    if destination.suffix.lower() != ".dds":
        raise ValueError("Lobby preview destination must be a DDS file")
    destination = destination.resolve()
    for root in gamedata.find_game_roots():
        try:
            relative = destination.relative_to(Path(root).resolve())
        except ValueError:
            continue
        if len(relative.parts) < 3 or relative.parts[0].casefold() != "mods":
            raise ValueError("Refusing to write inside the game install; choose a Mods subfolder or an external mod")
    return destination


def export_preview(document, mod_root=None, *, path=None, overwrite=False,
                   textures=None, rgba=None) -> Path:
    """Write <map file stem>.DDS (512 square DXT5, 10 mips) into a mod.

    Passing an explicit .dds destination in the second argument is also accepted.
    rgba lets the UI export exactly the image the mapper reviewed.
    """
    destination = preview_path(document, mod_root, path=path)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Lobby preview already exists: {destination}")
    image = render_preview(document, textures, 512) if rgba is None else np.asarray(rgba)
    if image.shape != (512, 512, 4) or image.dtype != np.uint8:
        raise ValueError("Export preview must be a 512x512 uint8 RGBA image")
    data = write_dds(None, build_mips(image))
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive create also prevents an intervening export from being overwritten.
    with destination.open("wb" if overwrite else "xb") as stream:
        stream.write(data)
    return destination
