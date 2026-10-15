"""Pure placement geometry from the proven Petroglyph editor build."""
import math
import struct


def facing_angle(press, cursor):
    dx, dy = cursor[0] - press[0], cursor[1] - press[1]
    distance = math.hypot(dx, dy)
    if not distance:
        return 0.0
    theta = math.acos(max(-1., min(1., dx / distance))) * 57.2957763671875
    if dy < -0.0:
        theta = 360. - theta
    return theta - 90. if theta >= 90. else theta + 270.


def line_positions(press, cursor, step):
    if not math.isfinite(step) or step <= 0:
        raise ValueError("Line step must be positive and finite")
    dx, dy = cursor[0] - press[0], cursor[1] - press[1]
    distance = math.hypot(dx, dy)
    count = math.ceil(distance / step) if distance >= step else 1
    if not distance:
        return [tuple(press[:2])]
    return [(press[0] + k * step * dx / distance,
             press[1] + k * step * dy / distance) for k in range(count)]


def _alo_bounds(data):
    """Read validated mesh x/y bounds from nested ALO chunks."""
    bounds = []
    def walk(start, end):
        while start < end:
            if end - start < 8:
                raise ValueError("Truncated ALO chunk")
            tag, size = struct.unpack_from('<II', data, start)
            nested = size & 0x80000000
            size &= 0x7fffffff
            body, stop = start + 8, start + 8 + size
            if stop > end:
                raise ValueError("Truncated ALO body")
            if nested:
                walk(body, stop)
            elif tag == 0x402:
                if size < 28:
                    raise ValueError("Truncated mesh bounds")
                _, xmin, ymin, zmin, xmax, ymax, zmax = struct.unpack_from('<I6f', data, body)
                if not all(math.isfinite(v) for v in (xmin, ymin, zmin, xmax, ymax, zmax)) or any(
                        lo > hi for lo, hi in ((xmin, xmax), (ymin, ymax), (zmin, zmax))):
                    raise ValueError("Invalid mesh bounds")
                bounds.append((xmin, ymin, xmax, ymax))
            start = stop
    try:
        walk(0, len(data))
    except (ValueError, struct.error, RecursionError):
        return None
    return bounds or None


def alo_x_extent(data):
    bounds = _alo_bounds(data)
    return max(b[2] for b in bounds) - min(b[0] for b in bounds) if bounds else None


def alo_obstacle_footprint(data, scale=1.):
    """Fallback dimensions from the union's maximum x/y, with swapped axes."""
    bounds = _alo_bounds(data)
    if bounds is None:
        return None
    mx = abs(max(b[2] for b in bounds)) * scale
    my = abs(max(b[3] for b in bounds)) * scale
    return 2 * my, 2 * mx, -my, -mx


def obstacle_footprint(game_data, catalogue, names, type_crc):
    """(width, height, x offset, y offset) of a LAND_OBSTACLE type from the
    game XML (``names``: CRC -> type name of ``catalogue``), with the ALO
    fallback when the XML sizes are zero; None for other types."""
    from . import kernel
    try:
        synth = kernel.import_kernel_module("ted_object_synth")
        chain = synth._type_chain(catalogue.definitions, names[type_crc])
        behaviors = set()
        for tag in ("BEHAVIOR", "LANDBEHAVIOR"):
            node = synth._nearest(chain, tag)
            if node is not None:
                behaviors.update(synth._tokens(node.text))
        if "LAND_OBSTACLE" not in behaviors:
            return None

        def number(tag, default=0.):
            node = synth._nearest(chain, tag)
            return float(node.text.strip()) if node is not None else default
        dims = tuple(number(tag) for tag in ("OBSTACLE_WIDTH", "OBSTACLE_HEIGHT",
                                            "OBSTACLE_X_OFFSET", "OBSTACLE_Y_OFFSET"))
        if dims[0] == 0 or dims[1] == 0:
            node = synth._nearest(chain, "LAND_MODEL_NAME")
            name = node.text.strip() if node is not None else ""
            dims = None
            if name:
                if not name.lower().endswith(".alo"):
                    name += ".alo"
                dims = alo_obstacle_footprint(game_data.read("DATA/ART/MODELS/" + name),
                                              number("SCALE_FACTOR", 1.))
        if dims is not None and not all(math.isfinite(v) for v in dims):
            return None
        return dims
    except (OSError, ValueError, KeyError):
        return None


def document_obstacle_cells(document, root, mods=()):
    """The document's object-occupied cells with the footprints resolved from
    the game at ``root`` as the editor window resolves them (no Qt app)."""
    from . import kernel
    from .gamedata import GameData
    from .ui.background import build_xml_catalogue
    catalogue = build_xml_catalogue(root, mods=list(mods))
    data = GameData(root, mods=list(mods)) if mods else GameData(root)
    crc = kernel.import_kernel_module("crc").eaw_crc32
    names = {crc(name): name for name in catalogue.definitions}
    cache = {}

    def footprint(type_crc):
        if type_crc not in cache:
            cache[type_crc] = obstacle_footprint(data, catalogue, names, type_crc)
        return cache[type_crc]
    document.obstacle_footprint = footprint
    return document.obstacle_cells()


def world_cell(x, y):
    # int matches C truncation toward zero, including negative coordinates.
    return int((x + 10.) / 20.), int((y + 10.) / 20.)


def footprint_cells(x, y, heading_degrees, w, h, xo, yo):
    """Sample an unscaled obstacle rectangle every ten world units."""
    if not all(math.isfinite(v) for v in (x, y, heading_degrees, w, h, xo, yo)):
        return set()
    angle = math.radians(heading_degrees)
    c, s = math.cos(angle), math.sin(angle)
    # Conservative superset: Fine_Tune_Occupied_Passability (default true)
    # trims samples with vertical collision-geometry rays in the editor.
    # TED-Edit does not reproduce that collision-shape test.
    return {world_cell(x + c * lx - s * ly, y + s * lx + c * ly)
            for u in range(max(0, math.ceil(w / 10.)))
            for v in range(max(0, math.ceil(h / 10.)))
            for lx, ly in [(u * 10. + xo, v * 10. + yo)]}


def snap_position(x, y, passability, blocked=frozenset(), bounds=None):
    if passability is None:
        return x, y
    height, width = passability.shape
    cx, cy = world_cell(x, y)
    def free(ix, iy):
        if not (0 <= ix < width and 0 <= iy < height) or (ix, iy) in blocked:
            return False
        if bounds is not None:
            lo, hi = bounds
            if not (lo[0] < 20 * ix < hi[0] and lo[1] < 20 * iy < hi[1]):
                return False
        code = int(passability[iy, ix])
        return (code & 1) == code
    if free(cx, cy):
        return cx * 20., cy * 20.
    for r in range(10):
        for ix in range(cx - r, cx + r):
            for iy in (cy - r, cy + r):
                if free(ix, iy):
                    return ix * 20., iy * 20.
        for iy in range(cy - r + 1, cy + r - 1):
            for ix in (cx - r, cx + r):
                if free(ix, iy):
                    return ix * 20., iy * 20.
    return x, y
