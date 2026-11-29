"""The terrain surface each 3D renderer draws.

Both renderers draw one vertex per height sample and two triangles per
cell, but split the cell along different diagonals:

- Direct3D 9 (the editor's terrain chunks, ``terrain_passes.chunk_passes``,
  and its brush blob, ``overlays.brush_blob``): (0,0)-(1,1);
- OpenGL (``terrain.build_mesh``): (1,0)-(0,1).

An overlay drawn on the terrain lies on the surface only when it follows
that renderer's triangles: a height between samples comes from the
triangle under the point (``heights_at``), and a line is split wherever it
crosses a cell row, a cell column or the cell's diagonal (``pieces``,
``polyline``), so each piece lies in one triangle's plane. Bilinear
sampling, or a split along the other diagonal, sinks under the ground on
uneven cells.

This is for drawing only. Game data keeps the game's bilinear rule
(``terrain.sample_height``: object z, scatter, members), and the editor's
own overlays keep its DECOMPILED one (``overlays.editor_height``: range
rings, the land boundary).

Corners of a cell quad are (0,0) (1,0) (1,1) (0,1) in (x, y) cell steps;
``split`` turns quads into the renderer's two triangles."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CELL = 20.0
SPLIT_TOLERANCE_RATIO = 1e-12


@dataclass(frozen=True)
class Surface:
    name: str
    split: tuple          # quad corners -> two triangles along this diagonal
    rising: bool          # True: the diagonal is fx = fy; False: fx + fy = 1

    def heights_at(self, heights, x, y):
        """The height of this renderer's terrain triangles at world (x, y)
        (broadcast; points off the grid take the nearest edge)."""
        heights = np.asarray(heights, dtype=np.float64)
        x, y = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64))
        rows, cols = heights.shape
        gx = np.clip(x / CELL, 0, cols - 1)
        gy = np.clip(y / CELL, 0, rows - 1)
        return self._sample_cell_heights(heights, gx, gy)

    def _sample_cell_heights(
        self, heights: np.ndarray, grid_x: np.ndarray, grid_y: np.ndarray
    ) -> np.ndarray:
        rows, cols = heights.shape
        left: np.ndarray = np.minimum(np.floor(grid_x).astype(np.intp), max(cols - 2, 0))
        bottom: np.ndarray = np.minimum(np.floor(grid_y).astype(np.intp), max(rows - 2, 0))
        fx: np.ndarray = grid_x - left
        fy: np.ndarray = grid_y - bottom
        right: np.ndarray = np.minimum(left + 1, cols - 1)
        top: np.ndarray = np.minimum(bottom + 1, rows - 1)
        h00, h10 = heights[bottom, left], heights[bottom, right]
        h01, h11 = heights[top, left], heights[top, right]
        if self.rising:
            lower = fx >= fy                    # triangle (0,0) (1,0) (1,1)
            return np.where(lower, h00 + fx * (h10 - h00) + fy * (h11 - h10),
                            h00 + fy * (h01 - h00) + fx * (h11 - h01))
        near = fx + fy <= 1                     # triangle (0,0) (1,0) (0,1)
        return np.where(near, h00 + fx * (h10 - h00) + fy * (h01 - h00),
                        h11 + (1 - fx) * (h01 - h11) + (1 - fy) * (h10 - h11))

    def triangles(self, quads):
        """Flat uint32 triangle indices of (n, 4) cell quads, split along
        this renderer's diagonal."""
        quads = np.asarray(quads, np.uint32).reshape(-1, 4)
        return np.ascontiguousarray(quads[:, list(self.split)].reshape(-1), np.uint32)

    def _families(self, a, b):
        """(start, delta) in cells of each segment's x, y and diagonal
        coordinate: the lines it must split at are where these are whole."""
        d = b - a
        diagonal = (a[:, 0] - a[:, 1], d[:, 0] - d[:, 1]) if self.rising else             (a[:, 0] + a[:, 1], d[:, 0] + d[:, 1])
        return ((a[:, 0], d[:, 0]), (a[:, 1], d[:, 1]), diagonal)

    def pieces(self, heights, a, b, lift=0.0):
        """(n, 2, 3) pieces of the segments ``a[i] -> b[i]`` (world x, y),
        each split wherever it crosses a cell column, a cell row or this
        renderer's cell diagonal, with every end on its triangles plus
        ``lift``: each piece lies in one triangle's plane. Vectorised over
        the segments (thousands of footprint squares at once)."""
        a = np.asarray(a, np.float64).reshape(-1, 2)
        b = np.asarray(b, np.float64).reshape(-1, 2)
        n = len(a)
        if not n:
            return np.zeros((0, 2, 3))
        ids, ts = [np.arange(n), np.arange(n)], [np.zeros(n), np.ones(n)]
        for start, delta in self._families(a / CELL, b / CELL):
            end = start + delta
            first = np.floor(np.minimum(start, end)) + 1
            count = np.maximum(np.ceil(np.maximum(start, end)) - first, 0).astype(np.intp)
            count[delta == 0] = 0
            seg = np.repeat(np.arange(n), count)
            if not len(seg):
                continue
            offset = np.arange(len(seg)) - np.repeat(np.cumsum(count) - count, count)
            ids.append(seg)
            ts.append((first[seg] + offset - start[seg]) / delta[seg])
        ids, ts = np.concatenate(ids), np.clip(np.concatenate(ts), 0.0, 1.0)
        order = np.lexsort((ts, ids))
        ids, ts = ids[order], ts[order]
        keep = np.ones(len(ts), bool)                # drop repeats (a vertex is on three lines)
        keep[1:] = (ids[1:] != ids[:-1]) | (ts[1:] - ts[:-1] > SPLIT_TOLERANCE_RATIO)
        ids, ts = ids[keep], ts[keep]
        xy = a[ids] + (b - a)[ids] * ts[:, None]
        points = np.column_stack((xy, self.heights_at(heights, xy[:, 0], xy[:, 1]) + lift))
        same = ids[1:] == ids[:-1]
        return np.stack((points[:-1][same], points[1:][same]), axis=1)

    def drape_rings(
        self, heights: np.ndarray, paths: np.ndarray, centre_xy: tuple[float, float], lift: float
    ) -> tuple[tuple[np.ndarray, ...], float]:
        """Drape two closed, equal-length XY rings and their centre in one sample."""
        starts: np.ndarray = paths[:, :-1].reshape(-1, paths.shape[-1])
        ends: np.ndarray = paths[:, 1:].reshape(starts.shape)
        families: np.ndarray = np.array(self._families(starts / CELL, ends / CELL))
        origins: np.ndarray = families[:, 0, :].T
        deltas: np.ndarray = families[:, 1, :].T
        limits: np.ndarray = origins + deltas
        first_lines: np.ndarray = np.floor(np.minimum(origins, limits)) + 1
        high_lines: np.ndarray = np.maximum(origins, limits)
        if (first_lines + 1 < high_lines).any():
            centre_z: float = float(self.heights_at(heights, *centre_xy)) + lift
            return tuple(self.polyline(heights, path, lift) for path in paths), centre_z
        crosses: np.ndarray = (first_lines < high_lines) & (deltas != 0)
        samples: np.ndarray = np.empty((len(starts), origins.shape[1] + 2))
        samples[:, 0], samples[:, 1:] = 0, 1
        # 1 stands in for a missing crossing. Only a ring's final chord can
        # contribute its endpoint, which is also at 1.
        fractions: np.ndarray = samples[:, 1:-1]
        np.divide(first_lines - origins, deltas, out=fractions, where=crosses)
        fractions.sort(axis=1)
        # A crossing shared by grid lines is a single vertex. Intermediate
        # endpoints are supplied by the next chord, which starts at ratio 0.
        keep_samples: np.ndarray = np.empty(samples.shape, dtype=bool)
        keep_samples[:, 0], keep_samples[:, -1] = True, False
        keep_samples[:, 1:-1] = (fractions < 1) & (
            fractions - samples[:, :-2] > SPLIT_TOLERANCE_RATIO
        )
        segments_per_ring: int = paths.shape[1] - 1
        ring_ends: np.ndarray = np.arange(segments_per_ring - 1, len(starts), segments_per_ring)
        has_near_end_crossing: np.ndarray = (
            (fractions < 1) & (1 - fractions <= SPLIT_TOLERANCE_RATIO)
        ).any(axis=1)
        keep_samples[ring_ends, -1] = ~has_near_end_crossing[ring_ends]
        # The legacy polyline omits each intermediate chord's last retained
        # sample, even when a crossing takes the place of its endpoint.
        has_near_end_crossing[ring_ends] = False
        chords_with_replaced_end: np.ndarray = np.flatnonzero(has_near_end_crossing)
        last_kept_sample: np.ndarray = samples.shape[1] - 1 - np.argmax(
            keep_samples[chords_with_replaced_end, ::-1], axis=1
        )
        keep_samples[chords_with_replaced_end, last_kept_sample] = False
        chords, samples_idx = np.nonzero(keep_samples)
        world: np.ndarray = np.empty((len(chords) + 1, paths.shape[-1] + 1))
        world[:-1, :-1] = (
            starts[chords] + (ends - starts)[chords] * samples[chords, samples_idx, None]
        )
        world[-1, :-1] = centre_xy
        # Clipping is unnecessary here: every chord and the centre lie
        # inside the terrain extent, which the brush checks before batching.
        world[:, -1] = self._sample_cell_heights(
            np.asarray(heights, dtype=np.float64), world[:, 0] / CELL, world[:, 1] / CELL
        ) + lift
        split: int = int(chords.searchsorted(ring_ends[0], side="right"))
        return (world[:split], world[split:-1]), float(world[-1, -1])

    def polyline(self, heights, points, lift=0.0):
        """(n, 3) points of the 2D polyline ``points`` on this renderer's
        terrain plus ``lift``: every vertex and every row, column and
        diagonal crossing between them, so each piece lies in one triangle."""
        points = np.asarray(points, np.float64).reshape(-1, 2)
        if len(points) < 2:
            return np.column_stack((points, self.heights_at(heights, points[:, 0], points[:, 1]) + lift))                 if len(points) else np.zeros((0, 3))
        pieces = self.pieces(heights, points[:-1], points[1:], lift)
        return np.vstack((pieces[:, 0], pieces[-1:, 1]))

    def axis_runs(self, coordinates, count):
        """Axis-aligned lines at ``coordinates`` (cells), each running across
        ``count`` vertex rows (or columns): [(coordinates, runs)] groups,
        ``runs`` the cell-step positions along each line of the group, every
        vertex row plus the diagonal crossing inside each cell. Lines on a
        vertex column run along cell edges and have no diagonal crossing."""
        coordinates = np.asarray(coordinates, np.float64)
        steps = np.arange(count, dtype=np.float64)
        frac = coordinates - np.floor(coordinates)
        edge = (frac < 1e-9) | (frac > 1 - 1e-9)
        groups = []
        if edge.any():
            groups.append((coordinates[edge], np.broadcast_to(steps, (int(edge.sum()), count))))
        if (~edge).any() and count > 1:
            # Rising diagonal fx = fy: a line of constant x crosses it at the
            # same fraction along y (and a line of constant y along x).
            # Falling (fx + fy = 1): at one minus it.
            t = frac[~edge] if self.rising else 1 - frac[~edge]
            runs = np.empty((len(t), 2 * count - 1))
            runs[:, 0::2] = steps
            runs[:, 1::2] = steps[:-1] + t[:, None]
            groups.append((coordinates[~edge], runs))
        return groups


D3D = Surface("Direct3D9", (0, 1, 2, 0, 2, 3), True)
GL = Surface("OpenGL", (0, 1, 3, 1, 2, 3), False)


def of(view):
    """The surface a 3D view draws (its TERRAIN_SURFACE), Direct3D 9 by default."""
    return getattr(view, "TERRAIN_SURFACE", D3D)
