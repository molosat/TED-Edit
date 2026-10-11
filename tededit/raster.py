"""Pure NumPy raster colours and compositing in the stored grid frame."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

RGBA = NDArray[np.uint8]
PASSABILITY_NAMES = {
    0x1: "Clear", 0x2: "Steep", 0x20: "Water", 0x80: "InfantryOnly",
    0x100: "Impassable", 0x4: "Obstacle",
}
PASSABILITY_COLOURS = {
    0x1: (74, 174, 85, 255), 0x2: (224, 164, 53, 255),
    0x20: (45, 125, 220, 255), 0x80: (66, 207, 207, 255),
    0x100: (215, 55, 55, 255), 0x4: (115, 83, 53, 255),
}
UNKNOWN_COLOUR = (255, 0, 255, 255)


def hillshade(heights: ArrayLike, cell: float = 20.0,
              azimuth: float = 315, altitude: float = 45) -> NDArray[np.float32]:
    z = np.asarray(heights, dtype=np.float32)
    if z.ndim != 2 or cell <= 0:
        raise ValueError("Expected a 2D heightfield and a positive cell size")
    dy = np.gradient(z, cell, axis=0) if z.shape[0] > 1 else np.zeros_like(z)
    dx = np.gradient(z, cell, axis=1) if z.shape[1] > 1 else np.zeros_like(z)
    az, alt = np.radians([azimuth, altitude])
    # North is the top of the raster; increasing iy follows the stored rows.
    shade = (-dx * np.sin(az) * np.cos(alt) + dy * np.cos(az) * np.cos(alt)
             + np.sin(alt)) / np.sqrt(1 + dx * dx + dy * dy)
    return np.clip(shade, 0, 1).astype(np.float32)


def elevation_ramp(heights: ArrayLike) -> RGBA:
    z = np.asarray(heights, dtype=np.float32)
    span = float(np.ptp(z))
    t = (z - z.min()) / span if span else np.zeros_like(z)
    stops = np.array([[35, 85, 120], [77, 140, 76], [179, 154, 106], [245, 245, 235]])
    rgb = np.stack([np.interp(t, np.linspace(0, 1, 4), stops[:, i]) for i in range(3)], axis=-1)
    out = np.empty(z.shape + (4,), dtype=np.uint8)
    out[..., :3] = np.rint(rgb).astype(np.uint8)
    out[..., 3] = 255
    return out


def slot_palette() -> RGBA:
    rgb = np.array([
        (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200),
        (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230),
        (210, 245, 60), (250, 190, 212), (0, 128, 128), (220, 190, 255),
        (170, 110, 40), (255, 250, 200), (128, 0, 0), (0, 0, 128),
    ], dtype=np.uint8)
    return np.column_stack((rgb, np.full(16, 255, dtype=np.uint8)))


def layer_rgba(layers: ArrayLike) -> RGBA:
    slots = np.asarray(layers)
    out = slot_palette()[np.clip(slots, 0, 15)]
    out[(slots < 0) | (slots > 15)] = UNKNOWN_COLOUR
    return out


def light_rgba(light: ArrayLike) -> RGBA:
    values = np.asarray(light, dtype=np.uint8)
    out = np.empty(values.shape + (4,), dtype=np.uint8)
    out[..., :3] = values[..., None]
    out[..., 3] = 255
    return out


def passability_rgba(codes: ArrayLike) -> RGBA:
    values = np.asarray(codes)
    out = np.empty(values.shape + (4,), dtype=np.uint8)
    out[:] = UNKNOWN_COLOUR
    for code, colour in PASSABILITY_COLOURS.items():
        out[values == code] = colour
    return out


def composite(layers: list[tuple[RGBA, float]]) -> RGBA:
    """Blend back to front, applying opacity to each source's alpha."""
    if not layers:
        return np.zeros((0, 0, 4), dtype=np.uint8)
    shape = layers[0][0].shape
    rgb = np.zeros(shape[:-1] + (3,), dtype=np.float32)
    alpha = np.zeros(shape[:-1] + (1,), dtype=np.float32)
    for rgba, opacity in layers:
        if rgba.shape != shape:
            raise ValueError("Composite layers must have matching RGBA shapes")
        src = rgba.astype(np.float32) / 255
        a = src[..., 3:4] * np.clip(opacity, 0, 1)
        rgb = src[..., :3] * a + rgb * (1 - a)
        alpha = a + alpha * (1 - a)
    straight = np.divide(rgb, alpha, out=np.zeros_like(rgb), where=alpha > 0)
    return np.rint(np.clip(np.concatenate((straight, alpha), axis=-1), 0, 1) * 255).astype(np.uint8)


def grid_to_world(ix: float, iy: float) -> tuple[float, float]:
    return ix * 20, iy * 20


def world_to_grid(x: float, y: float) -> tuple[float, float]:
    return x / 20, y / 20
