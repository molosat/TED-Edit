"""The viewer's kernel-independent document snapshot."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


def _default_layer_names() -> tuple[str, ...]:
    # Import lazily: kernel.py also imports this kernel-independent snapshot.
    from .kernel import layer_slot_count
    return ("",) * layer_slot_count()


@dataclass(frozen=True)
class ObjectInfo:
    objectid: int
    type_crc: int
    position: tuple[float, float, float]
    rotation: tuple[float, float, float]
    has_team_entry: bool


@dataclass(frozen=True)
class MapModel:
    path: Path
    width: int
    height: int
    heights: NDArray[np.float32] | None
    layers: NDArray[np.uint8] | None
    light: NDArray[np.uint8] | None
    passability: NDArray[np.uint16] | None
    layer_names: tuple[str, ...] = field(default_factory=_default_layer_names)
    objects: tuple[ObjectInfo, ...] = ()
    errors: dict[str, str] = field(default_factory=dict)
    kind: str = "land"
    space_extent: tuple[float, float] | None = None
    decals: tuple | None = None
    tracks: tuple | None = None
    zones: tuple | None = None
