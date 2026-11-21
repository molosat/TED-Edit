"""Original 256-pixel MapPreview TGA output; the DDS lobby export remains separate."""

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .preview import preview_path, render_preview
from .tga import write_tga

if TYPE_CHECKING:
    from .document import MapDocument
    from .model import MapModel

MAP_PREVIEW_SIZE_PX = 256
RGBA_CHANNEL_COUNT = 4


def map_preview_path(document: "MapDocument | MapModel", mod_root: str | Path) -> Path:
    texture_path: Path = preview_path(document, mod_root)
    return texture_path.parent / "MapPreview" / (Path(document.path).stem + ".tga")


def render_map_preview(document: "MapDocument | MapModel", textures: object | None = None) -> np.ndarray:
    # Software samples the full x/y extent into a square, independent of the viewport camera.
    return render_preview(document, textures, MAP_PREVIEW_SIZE_PX, prefer_gl=False)


def export_map_preview(path: Path, rgba: np.ndarray, *, overwrite: bool = False) -> Path:
    if rgba.shape != (MAP_PREVIEW_SIZE_PX, MAP_PREVIEW_SIZE_PX, RGBA_CHANNEL_COUNT) or rgba.dtype != np.uint8:
        raise ValueError("MapPreview needs a 256 x 256 uint8 RGBA image")
    if path.exists() and not overwrite:
        raise FileExistsError(f"Map preview already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_tga(path, rgba)
    return path
