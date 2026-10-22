"""Numpy raster previews, in world xy (array rows run toward positive y).

Origins are the lower-left pixel boundary, not the first pixel centre.
These previews approximate texture placement; they are not the game renderer.
"""

from typing import NamedTuple

import numpy as np


class FeatureComposite(NamedTuple):
    """Three blend layers sharing a world origin and pixel size."""

    over: np.ndarray
    origin: tuple[float, float]
    step: float
    multiply: np.ndarray
    additive: np.ndarray


def _texture(image):
    if image is None:
        return None
    image = np.asarray(image)
    if (image.ndim != 3 or image.shape[2] != 4 or not all(image.shape[:2])
            or not np.isfinite(image).all()):
        return None
    return image


def _sample(image, u, v, *, repeat_u=False, repeat_v=False):
    """Bilinear RGBA, with periodic filtering across repeat seams."""
    h, w = image.shape[:2]

    def axis(t, size, repeat):
        p = (np.remainder(t, 1) * size - .5 if repeat
             else np.clip(t, 0, 1) * (size - 1))
        lo = np.floor(p).astype(np.int64)
        weight = (p - lo)[..., None]
        hi = lo + 1
        if repeat:
            lo, hi = lo % size, hi % size
        else:
            lo, hi = np.clip(lo, 0, size - 1), np.clip(hi, 0, size - 1)
        return lo, hi, weight

    x0, x1, fx = axis(u, w, repeat_u)
    y0, y1, fy = axis(v, h, repeat_v)
    return ((image[y0, x0] * (1-fx) + image[y0, x1] * fx) * (1-fy)
            + (image[y1, x0] * (1-fx) + image[y1, x1] * fx) * fy)


def _ribbon(points, widths, spacing, ncol=3):
    """Float64 port of the kernel's editor ribbon (ted_river_passability._ribbon).

    Same natural cubic splines, per-segment sample counts, width interpolation,
    column layout and triangle order. Arc length is measured on a dense polyline
    rather than the editor's adaptive binary32 recursion, which is exact enough
    for a preview and orders of magnitude faster.
    """
    points = np.asarray(points, dtype=float)
    n = len(points)
    g, e, derivative = np.zeros(n), np.zeros((n, 3)), np.zeros((n, 3))
    g[0] = .5
    for i in range(1, n-1):
        g[i] = 1/(4-g[i-1])
    g[n-1] = 1/(2-g[n-2])
    e[0] = (points[1]-points[0])*3*g[0]
    for i in range(1, n-1):
        e[i] = ((points[i+1]-points[i-1])*3-e[i-1])*g[i]
    e[n-1] = ((points[n-1]-points[n-2])*3-e[n-2])*g[n-1]
    derivative[n-1] = e[n-1]
    for i in range(n-2, -1, -1):
        derivative[i] = e[i]-g[i]*derivative[i+1]
    a, b = points[:-1], derivative[:-1]
    c = (points[1:]-points[:-1])*3-derivative[:-1]*2-derivative[1:]
    d = (points[:-1]-points[1:])*2+derivative[:-1]+derivative[1:]

    def position(k, t):
        t = np.asarray(t)[..., None]
        return ((d[k]*t+c[k])*t+b[k])*t+a[k]

    def tangent(k, t):
        t = np.asarray(t)[..., None]
        return (d[k]*3*t+c[k]*2)*t+b[k]

    dense = np.linspace(0, 1, 257)
    centres, tangents, sample_widths = [position(0, 0.)], [tangent(0, 0.)], []
    for k in range(n-1):
        length = np.linalg.norm(np.diff(position(k, dense), axis=0), axis=1).sum()
        count = int(max(1, min(100, np.ceil(length/spacing))))
        t = np.arange(1, count+1)/count
        centres.extend(position(k, t))
        tangents.extend(tangent(k, t))
        sample_widths.extend(np.arange(count)/count*(widths[k+1]-widths[k])+widths[k])
    sample_widths.append(widths[-1])
    centres, tangents = np.asarray(centres)[:, :2], np.asarray(tangents)[:, :2]
    normal = np.column_stack((tangents[:, 1], -tangents[:, 0]))
    norm = np.linalg.norm(normal, axis=1, keepdims=True)
    normal = np.divide(normal, norm, out=np.zeros_like(normal), where=norm > 0)
    half = normal*(np.asarray(sample_widths)[:, None]/2)
    steps = np.linspace(0, 1, ncol)
    vertices = (centres[:, None, :]+half[:, None, :]-2*half[:, None, :]*steps[None, :, None]).reshape(-1, 2)
    triangles = []
    for row in range(len(centres)-1):
        for column in range(ncol-1):
            v = row*ncol+column
            if column % 2 == 0:
                triangles.extend(((v, v+1, v+ncol+1), (v+ncol+1, v+ncol, v)))
            else:
                triangles.extend(((v, v+1, v+ncol), (v+ncol, v+ncol+1, v+1)))
    return vertices, triangles


def _bounds(vertices, step):
    origin = vertices.min(axis=0)
    size = np.ceil((vertices.max(axis=0) - origin) / step).astype(np.int64)
    return origin, size


def decal_image(atlas_rgba, decal, cells=4, world_per_pixel=.5):
    """Sample one atlas slot onto the rotated decal's world footprint."""
    atlas = _texture(atlas_rgba)
    if atlas is None:
        return None
    try:
        position = np.asarray(decal.position, dtype=float)
        scale = np.abs(np.asarray(decal.scale, dtype=float))
        picker = np.asarray(decal.picker, dtype=float)
        angle, intensity = float(decal.angle), float(decal.intensity)
        if (position.size < 2 or scale.shape != (2,) or picker.shape != (2,)
                or not np.isfinite(np.r_[position, scale, picker, angle, intensity,
                                         world_per_pixel]).all()
                or world_per_pixel <= 0 or np.any(scale <= 0)
                or not isinstance(cells, int) or cells <= 0):
            return None
        column, row = np.clip(picker, 0, cells-1).astype(int)
        h, w = atlas.shape[:2]
        slot = atlas[row*h//cells:(row+1)*h//cells,
                     column*w//cells:(column+1)*w//cells]
        if not all(slot.shape[:2]):
            return None
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array(((c, -s), (s, c)))
        corners = np.array(((-1, -1), (-1, 1), (1, -1), (1, 1))) * scale/2
        origin, (width, height) = _bounds(corners @ rotation.T + position[:2], world_per_pixel)
        x, y = np.meshgrid(origin[0] + (np.arange(width)+.5)*world_per_pixel,
                           origin[1] + (np.arange(height)+.5)*world_per_pixel)
        dx, dy = x-position[0], y-position[1]
        local_x, local_y = c*dx + s*dy, -s*dx + c*dy
        inside = (np.abs(local_x) <= scale[0]/2) & (np.abs(local_y) <= scale[1]/2)
        rgba = _sample(slot, local_x/scale[0]+.5, .5-local_y/scale[1])
        # Opaque draws, and modulate blending (ZERO, SRCCOLOR) ignores texel alpha.
        if decal.render_mode in (0, 3, 6, 8, 9):
            rgba[..., 3] = 255
        else:
            rgba[..., 3] *= np.clip(intensity, 0, 1)
        rgba[~inside] = 0
        return np.rint(np.clip(rgba, 0, 255)).astype(np.uint8), tuple(origin), world_per_pixel
    except (TypeError, ValueError, OverflowError):
        return None


class TrackMesh(NamedTuple):
    xy: np.ndarray
    triangles: np.ndarray
    uv: np.ndarray
    alpha: np.ndarray


def track_mesh(track):
    """Shared static ribbon geometry/attributes; scroll is applied at draw time."""
    try:
        points = np.asarray(track.points, dtype=float)
        widths = np.asarray(track.widths, dtype=float)
        props = dict(track.properties)
        names = ("spacing", "u_stretch", "u_scroll", "v_scroll", "opacity",
                 "start_opacity", "end_opacity", "edge1_opacity", "edge_middle", "edge2_opacity",
                 "clamp_u", "clamp_v")
        defaults = (10., 0., 0., 0., 1., 1., 1., 1., 1., 1., False, False)
        p = {name: float(props.get(name, default)) for name, default in zip(names, defaults)}
        if (points.ndim != 2 or len(points) < 2 or points.shape[1] != 3
                or widths.shape != (len(points),) or p["spacing"] <= 0
                or not np.isfinite(np.r_[points.ravel(), widths, list(p.values())]).all()):
            return None
        ncol = 3
        vertices, triangles = _ribbon(points, widths, p["spacing"], ncol)
        vertices = np.asarray(vertices, dtype=float)
        if not np.isfinite(vertices).all():
            return None
        centres = vertices.reshape(-1, ncol, 2)[:, 1]
        distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(centres, axis=0), axis=1))]
        total = distance[-1]
        if not np.isfinite(total) or total <= 0:
            return None
        # DECOMPILED FUN_1400D8E20: U is arc length over u_stretch (whole-track
        # fallback when 0), V runs across the columns. Vertex alpha is column
        # opacity times opacity; start/end opacity scale only the first/last
        # rows. u_scroll/v_scroll are not mesh inputs (animation), so ignored.
        u = distance/(p["u_stretch"] if p["u_stretch"] > 0 else total)
        v = np.arange(ncol)/(ncol-1)
        alpha = np.full(len(distance), p["opacity"])
        alpha[0] *= p["start_opacity"]
        alpha[-1] *= p["end_opacity"]
        attributes = np.column_stack((np.repeat(u, ncol), np.tile(v, len(u)),
            (alpha[:, None] * np.array([p["edge1_opacity"], p["edge_middle"], p["edge2_opacity"]])).ravel()))
        if not np.isfinite(attributes).all():
            return None
        if np.any(np.ptp(vertices, axis=0) <= 0):
            return None
        return TrackMesh(vertices, np.asarray(triangles, dtype=np.uint32),
                         attributes[:, :2], attributes[:, 2])
    except (TypeError, ValueError, OverflowError, ZeroDivisionError):
        return None


def track_image(texture_rgba, track, world_per_pixel=2.):
    """Rasterise the shared ribbon with interpolated UVs and vertex alpha at t=0."""
    texture = _texture(texture_rgba)
    if texture is None:
        return None
    mesh = track_mesh(track)
    if mesh is None:
        return None
    try:
        if not np.isfinite(world_per_pixel) or world_per_pixel <= 0:
            return None
        vertices, triangles, uv, alpha = mesh
        attributes = np.column_stack((uv, alpha))
        props = dict(track.properties)
        origin, (width, height) = _bounds(vertices, world_per_pixel)
        if width <= 0 or height <= 0:
            return None
        # Premultiplied working buffer for source-over, converted on return.
        canvas = np.zeros((height, width, 4), dtype=float)
        pixels = (vertices-origin)/world_per_pixel
        for indices in triangles:
            indices = np.asarray(indices)
            a, b, c = pixels[indices]
            determinant = (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
            if determinant == 0:
                continue
            if determinant < 0:
                indices = indices[[0, 2, 1]]
                a, b, c = pixels[indices]
                determinant = -determinant
            lo = np.maximum(0, np.floor(np.minimum(np.minimum(a, b), c)).astype(int))
            hi = np.minimum((width, height), np.ceil(np.maximum(np.maximum(a, b), c)).astype(int))
            if np.any(hi <= lo):
                continue
            x, y = np.meshgrid(np.arange(lo[0], hi[0])+.5, np.arange(lo[1], hi[1])+.5)
            weights, inside = [], np.ones(x.shape, dtype=bool)
            ia, ib, ic = indices
            for first, second in ((ib, ic), (ic, ia), (ia, ib)):
                # Evaluate every edge from its lower vertex index so the two
                # triangles sharing it see bit-identical values (sign flipped).
                sign = 1. if first < second else -1.
                start, end = pixels[min(first, second)], pixels[max(first, second)]
                dx, dy = end-start
                edge = sign*(dx*(y-start[1]) - dy*(x-start[0]))
                dx, dy = sign*dx, sign*dy
                # Half-open shared edges: each sample belongs to one triangle.
                inclusive = dy > 0 or (dy == 0 and dx < 0)
                inside &= (edge > 0) | ((edge == 0) & inclusive)
                weights.append(edge/determinant)
            if not inside.any():
                continue
            uv_alpha = np.stack(weights, axis=-1)[inside] @ attributes[indices]
            sampled = _sample(texture, uv_alpha[:, 0], uv_alpha[:, 1],
                              repeat_u=not float(props.get("clamp_u", False)),
                              repeat_v=not float(props.get("clamp_v", False)))/255.
            sa = np.clip(sampled[:, 3] * uv_alpha[:, 2], 0, 1)
            region = canvas[lo[1]:hi[1], lo[0]:hi[0]]
            dest = region[inside]
            dest[:, :3] = sampled[:, :3]*sa[:, None] + dest[:, :3]*(1-sa[:, None])
            dest[:, 3] = sa + dest[:, 3]*(1-sa)
            region[inside] = dest
        if not np.isfinite(canvas).all():
            return None
        np.divide(canvas[..., :3], canvas[..., 3, None], out=canvas[..., :3],
                  where=canvas[..., 3, None] > 0)
        return np.rint(np.clip(canvas*255, 0, 255)).astype(np.uint8), tuple(origin), world_per_pixel
    except (TypeError, ValueError, OverflowError, ZeroDivisionError):
        return None


def feature_previews(atlas_rgba, track_textures, decals, tracks):
    """{("decals", decal) | ("tracks", track): preview or None} for frozen
    feature snapshots, keyed as MapView caches them, so a worker can render
    them before the GUI thread lays the features out."""
    previews = {}
    for decal in decals or ():
        try:
            previews[("decals", decal)] = decal_image(atlas_rgba, decal)
        except TypeError:   # an unhashable snapshot is rendered by the view
            continue
    for track in tracks or ():
        texture = track.texture.lower() if isinstance(track.texture, str) else None
        try:
            previews[("tracks", track)] = track_image(track_textures.get(texture), track)
        except TypeError:
            continue
    return previews


def composite_features(model, atlas, track_textures, world_per_pixel=2.0, cache=None):
    """Multiply, additive and source-over layers across the terrain extent.

    Visibility and family opacity belong to the caller. Cache keys and preview
    resolutions match MapView, so its immutable feature snapshots can be reused.
    """
    if not np.isfinite(world_per_pixel) or world_per_pixel <= 0:
        raise ValueError("world_per_pixel must be finite and positive")
    if model.heights is None or min(model.heights.shape) < 2:
        return None
    h, w = model.heights.shape
    extent = np.array((w-1, h-1), dtype=float)*20
    step = max(float(world_per_pixel), float(extent.max()/4096))
    width, height = np.minimum(4096, np.ceil(extent/step).astype(int))
    canvas = np.zeros((height, width, 4), dtype=np.uint8)
    multiply = np.full((height, width, 3), 255, dtype=np.uint8)
    additive = np.zeros((height, width, 3), dtype=np.uint8)
    drawn = False
    for family, items in (("decals", model.decals), ("tracks", model.tracks)):
        for feature in items or ():
            mode = feature.render_mode if family == "decals" else None
            # StencilDarken.fx only draws where shadow volumes marked stencil.
            # The preview has no shadow volumes; heat likewise has no terrain draw.
            if mode in (8, 9, 10):
                continue
            key = (family, feature)
            try:
                cached = cache is not None and key in cache
            except TypeError:
                cached = False
            if cached:
                result = cache[key]
            else:
                result = (decal_image(atlas, feature) if family == "decals" else
                          track_image(track_textures.get(feature.texture.lower()), feature))
                if cache is not None:
                    try:
                        cache[key] = result
                    except TypeError:
                        pass
            if result is None:
                continue
            image, origin, source_step = result
            origin = np.asarray(origin, dtype=float)
            size = np.array(image.shape[1::-1])*source_step
            # Destination pixel centres, clipped to both world footprints.
            lo = np.maximum(0, np.ceil(origin/step-.5).astype(int))
            hi = np.minimum((width, height), np.ceil(np.minimum(origin+size, extent)/step-.5).astype(int))
            if np.any(hi <= lo):
                continue
            premult = image.astype(np.float32)/255
            premult[..., :3] *= premult[..., 3, None]
            # Work in strips to bound temporary memory for large decals.
            for y0 in range(lo[1], hi[1], 128):
                y1 = min(y0+128, hi[1])
                x, y = np.meshgrid((np.arange(lo[0], hi[0])+.5)*step,
                                   (np.arange(y0, y1)+.5)*step)
                u = ((x-origin[0])/source_step-.5)/max(image.shape[1]-1, 1)
                v = ((y-origin[1])/source_step-.5)/max(image.shape[0]-1, 1)
                source = _sample(premult, u, v)
                if mode in (3, 6):
                    region = multiply[y0:y1, lo[0]:hi[0]]
                    factor = 1 - source[..., 3, None] + source[..., :3]
                    region[:] = np.rint(np.clip(region * factor, 0, 255)).astype(np.uint8)
                    continue
                if mode in (1, 4):
                    region = additive[y0:y1, lo[0]:hi[0]]
                    region[:] = np.rint(np.clip(region + source[..., :3]*255, 0, 255)).astype(np.uint8)
                    continue
                region = canvas[y0:y1, lo[0]:hi[0]]
                dest = region.astype(np.float32)/255
                sa = source[..., 3, None]
                alpha = sa + dest[..., 3, None]*(1-sa)
                rgb = source[..., :3] + dest[..., :3]*dest[..., 3, None]*(1-sa)
                np.divide(rgb, alpha, out=rgb, where=alpha > 0)
                region[..., :3] = np.rint(np.clip(rgb*255, 0, 255)).astype(np.uint8)
                region[..., 3] = np.rint(alpha[..., 0]*255).astype(np.uint8)
            drawn = True
    return FeatureComposite(canvas, (0., 0.), step, multiply, additive) if drawn else None
