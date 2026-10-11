"""Lazy, read-only adapter to the the format kernel."""

import os
import sys
from pathlib import Path

import numpy as np

from .model import MapModel, ObjectInfo


class KernelNotFound(RuntimeError):
    """The configured tools directory does not contain the format kernel."""


def locate_kernel() -> Path:
    configured = os.environ.get("TEDEDIT_FORMAT_DIR")
    root = Path(__file__).resolve().parents[1]
    tools = Path(configured).expanduser() if configured else root / "kernel"
    if not (tools / "eaw_formats" / "ted_format.py").is_file():
        raise KernelNotFound(
            f"Format kernel not found at {tools}. Set TEDEDIT_FORMAT_DIR to the "
            "kernel folder."
        )
    return tools.resolve()


def error_message(exc: Exception) -> str:
    category = getattr(exc, "error_class", type(exc).__name__)
    return f"{category}: {exc}"


def load_map(path: str | Path) -> MapModel:
    tools = str(locate_kernel())
    if tools not in sys.path:
        sys.path.insert(0, tools)
    from eaw_formats import ted_format, ted_objects, ted_paint, ted_passability, ted_terrain

    path = Path(path)
    ted = ted_format.parse(path.read_bytes())
    errors: dict[str, str] = {}
    width = height = 0
    heights = layers = light = passability = None
    grid = None
    names = [""] * 16
    objects: tuple[ObjectInfo, ...] = ()
    try:
        candidate = ted_terrain.read_height_grid(ted)
        shape = (candidate.height, candidate.width)
        heights = np.asarray(candidate.heights, dtype=np.float32).reshape(shape)
        cells = np.asarray(candidate.cells_u32, dtype=np.uint32).reshape(shape)
        layers = ((cells >> 16) & 0xFF).astype(np.uint8)
        light = (cells >> 24).astype(np.uint8)
        grid = candidate
        width, height = candidate.width, candidate.height
    except Exception as exc:
        heights = layers = light = None
        for layer in ("height", "texture", "light"):
            errors[layer] = error_message(exc)
    try:
        table = ted_paint.read_layer_table(ted)
        for slot in table.slots:
            if 0 <= slot.index < 16:
                names[slot.index] = slot.color_texture
    except Exception as exc:
        errors["texture"] = error_message(exc)
    try:
        if grid is None:
            raise ValueError("Passability requires a readable heightfield")
        plane = ted_passability.read_passability_grid(ted, grid)
        passability = np.asarray(plane.codes, dtype=np.uint16).reshape(width, height).T.copy()
    except Exception as exc:
        errors["passability"] = error_message(exc)
    try:
        roster = ted_objects.objects_roster(ted)
        converted = []
        for obj in roster:
            if obj.objectid is None or obj.type_crc is None or obj.position is None or obj.rotation is None:
                raise ValueError("Object record has an incomplete identity or transform")
            converted.append(ObjectInfo(
                obj.objectid, obj.type_crc, tuple(obj.position), tuple(obj.rotation), obj.has_team_entry
            ))
        objects = tuple(converted)
    except Exception as exc:
        errors["objects"] = error_message(exc)
    return MapModel(
        path, width, height, heights, layers, light, passability,
        tuple(names), objects, errors, "land" if heights is not None else "space-or-flat",
    )
