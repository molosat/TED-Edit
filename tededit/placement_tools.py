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


def alo_x_extent(data):
    """Union mesh bounds in nested ALO chunks; unavailable bounds return None."""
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
                bounds.append((xmin, xmax))
            start = stop
    try:
        walk(0, len(data))
    except (ValueError, struct.error, RecursionError):
        return None
    return max(b[1] for b in bounds) - min(b[0] for b in bounds) if bounds else None


def world_cell(x, y):
    return int((x - 10.) / 20.), int((y - 10.) / 20.)


def passability_row(cy, height):
    """Passability cells are top-first relative to world y."""
    return height - 1 - cy


def snap_position(x, y, passability, occupied=()):
    if passability is None:
        return x, y
    height, width = passability.shape
    blocked = {world_cell(*point[:2]) for point in occupied}
    cx, cy = world_cell(x, y)
    def free(ix, iy):
        if not (0 <= ix < width and 0 <= iy < height) or (ix, iy) in blocked:
            return False
        code = int(passability[passability_row(iy, height), ix])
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
