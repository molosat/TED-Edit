//! Bakes the TED byte-3 shadow plane without touching the Python tree.
//! ted_rotate supplies the sun vector so both implementations use the same trig.

use std::mem::size_of;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

const VERTEX_BYTES: usize = size_of::<u32>();
// Copies of ted_rotate.S, HS, the 10000.0 sun reach, the 1e-4 determinant cut and
// _isclose's tolerances: change both, or native and numpy bakes stop matching.
const CELL_SIZE_WORLD: f64 = 20.0;
const HEIGHT_SCALE: f64 = 25.0 / 512.0;
const SUN_REACH_WORLD: f64 = 10_000.0;
const MIN_ABS_DETERMINANT: f64 = 1e-4;
const CORNER_REL_TOL: f64 = 1e-12;
const CORNER_ABS_TOL: f64 = 1e-15;
const NO_CELL: isize = -1;
const LIT: u8 = 255;
const SHADOWED: u8 = 0;
const BLUR_SAMPLE_COUNT: u32 = 9;

#[derive(Clone, Copy)]
struct Point {
    x: f64,
    y: f64,
    z: f64,
}

impl Point {
    fn subtract(self, other: Self) -> Self {
        Self {
            x: self.x - other.x,
            y: self.y - other.y,
            z: self.z - other.z,
        }
    }

    fn cross(self, other: Self) -> Self {
        Self {
            x: self.y * other.z - self.z * other.y,
            y: self.z * other.x - self.x * other.z,
            z: self.x * other.y - self.y * other.x,
        }
    }

    fn dot(self, other: Self) -> f64 {
        // _segment_hits adds from left to right with a rounding at every op.
        (self.x * other.x + self.y * other.y) + self.z * other.z
    }
}

struct Ray {
    origin: Point,
    direction: Point,
    sun_is_up: bool,
}

impl Ray {
    fn towards_sun(vertex: Point, sun: Point) -> Self {
        let origin: Point = Point {
            x: vertex.x + sun.x,
            y: vertex.y + sun.y,
            z: vertex.z + sun.z,
        };
        let end: Point = Point {
            x: vertex.x + SUN_REACH_WORLD * sun.x,
            y: vertex.y + SUN_REACH_WORLD * sun.y,
            z: vertex.z + SUN_REACH_WORLD * sun.z,
        };
        // Endpoint rounding can change each segment, even for the same sun vector.
        Self {
            origin,
            direction: end.subtract(origin),
            sun_is_up: sun.z > 0.0,
        }
    }

    fn crosses_water(&self, water: f64) -> bool {
        if self.direction.z == 0.0 {
            return false;
        }
        let crossing: f64 = (water - self.origin.z) / self.direction.z;
        0.0 < crossing && crossing < 1.0
    }

    fn height_at(&self, parameter: f64) -> f64 {
        self.origin.z + parameter * self.direction.z
    }

    fn hits_triangle(&self, first: Point, second: Point, third: Point) -> bool {
        let first_edge: Point = second.subtract(first);
        let second_edge: Point = third.subtract(first);
        let direction_cross: Point = self.direction.cross(second_edge);
        let determinant: f64 = first_edge.dot(direction_cross);
        if determinant.abs() < MIN_ABS_DETERMINANT {
            return false;
        }
        let inverse: f64 = 1.0 / determinant;
        let offset: Point = self.origin.subtract(first);
        let first_weight: f64 = offset.dot(direction_cross) * inverse;
        if !(0.0..=1.0).contains(&first_weight) {
            return false;
        }
        let offset_cross: Point = offset.cross(first_edge);
        let second_weight: f64 = self.direction.dot(offset_cross) * inverse;
        if second_weight < 0.0 || first_weight + second_weight > 1.0 {
            return false;
        }
        let hit: f64 = second_edge.dot(offset_cross) * inverse;
        0.0 < hit && hit < 1.0
    }
}

struct Mesh {
    side: usize,
    heights: Vec<f64>,
    cell_maxima: Vec<f64>,
    maximum: f64,
}

impl Mesh {
    fn decode(payload: &[u8], side: usize) -> Self {
        let heights: Vec<f64> = payload
            .chunks_exact(VERTEX_BYTES)
            .map(|sample| f64::from(i16::from_le_bytes([sample[0], sample[1]])) * HEIGHT_SCALE)
            .collect();
        let maximum: f64 = heights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let cell_side: usize = side - 1;
        let mut cell_maxima: Vec<f64> = Vec::with_capacity(cell_side * cell_side);
        for row in 0..cell_side {
            for col in 0..cell_side {
                let upper: usize = row * side + col;
                let lower: usize = upper + side;
                cell_maxima.push(
                    heights[upper]
                        .max(heights[upper + 1])
                        .max(heights[lower].max(heights[lower + 1])),
                );
            }
        }
        Self {
            side,
            heights,
            cell_maxima,
            maximum,
        }
    }

    fn vertex(&self, col: usize, row: usize) -> Point {
        Point {
            x: col as f64 * CELL_SIZE_WORLD,
            y: row as f64 * CELL_SIZE_WORLD,
            z: self.heights[row * self.side + col],
        }
    }

    #[inline]
    fn cell_blocks_ray(&self, ray: &Ray, col: usize, row: usize, low_height: f64) -> bool {
        if self.cell_maxima[row * (self.side - 1) + col] < low_height {
            return false;
        }
        let start: Point = self.vertex(col, row);
        let right: Point = self.vertex(col + 1, row);
        let opposite: Point = self.vertex(col + 1, row + 1);
        let down: Point = self.vertex(col, row + 1);
        ray.hits_triangle(start, right, opposite) || ray.hits_triangle(start, opposite, down)
    }

    #[inline]
    fn visit_cell(&self, ray: &Ray, col: usize, row: usize, entry: f64, end: f64) -> Option<u8> {
        let entry_height: f64 = ray.height_at(entry);
        if ray.sun_is_up && entry_height > self.maximum {
            return Some(LIT);
        }
        let low_height: f64 = entry_height.min(ray.height_at(end));
        self.cell_blocks_ray(ray, col, row, low_height)
            .then_some(SHADOWED)
    }

    // Return the final light level when a ray stops; None continues the march.
    fn visit_cells(
        &self,
        ray: &Ray,
        cols: [isize; 2],
        rows: [isize; 2],
        entry: f64,
        end: f64,
    ) -> Option<u8> {
        let cell_range: std::ops::Range<isize> = 0..(self.side as isize - 1);
        for row in rows.into_iter().filter(|row| cell_range.contains(row)) {
            for col in cols.into_iter().filter(|col| cell_range.contains(col)) {
                // _Tracer.group stops only if at least one cell was yielded.
                if let Some(light) = self.visit_cell(ray, col as usize, row as usize, entry, end) {
                    return Some(light);
                }
            }
        }
        None
    }
}

struct Axis {
    cell: isize,
    step: isize,
    starts_on_border: bool,
    origin: f64,
    direction: f64,
}

impl Axis {
    fn start(origin: f64, direction: f64) -> Self {
        let floor: f64 = (origin / CELL_SIZE_WORLD).floor();
        let starts_on_border: bool = origin == floor * CELL_SIZE_WORLD;
        let step: isize = (direction > 0.0) as isize - (direction < 0.0) as isize;
        let cell: isize = floor as isize - (starts_on_border && step < 0) as isize;
        Self {
            cell,
            step,
            starts_on_border,
            origin,
            direction,
        }
    }

    fn start_cells(&self) -> [isize; 2] {
        if !self.starts_on_border {
            return [self.cell, NO_CELL];
        }
        // Undo the negative step's start adjustment to visit both sides of t=0.
        let border: isize = self.cell + (self.step < 0) as isize;
        [border - 1, border]
    }

    fn follows_border(&self) -> bool {
        self.starts_on_border && self.step == 0
    }

    fn is_live(&self, last_vertex: isize) -> bool {
        (0..last_vertex).contains(&self.cell) || (self.cell == last_vertex && self.follows_border())
    }

    fn find_neighbours(&self, cell: isize) -> [isize; 2] {
        // Grid-line rays touch cells on both sides, including at the far edge.
        [
            cell,
            if self.follows_border() {
                cell - 1
            } else {
                NO_CELL
            },
        ]
    }

    fn next_crossing(&self) -> f64 {
        if self.step == 0 {
            return f64::INFINITY;
        }
        let boundary: isize = self.cell + (self.step > 0) as isize;
        (boundary as f64 * CELL_SIZE_WORLD - self.origin) / self.direction
    }
}

fn is_corner(next_x: f64, next_y: f64) -> bool {
    if next_x == next_y {
        return true;
    }
    if !(next_x.is_finite() && next_y.is_finite()) {
        return false;
    }
    let difference: f64 = (next_y - next_x).abs();
    // Match CPython's isclose, including the comparison against either bound.
    difference <= (CORNER_REL_TOL * next_y).abs()
        || difference <= (CORNER_REL_TOL * next_x).abs()
        || difference <= CORNER_ABS_TOL
}

fn march_ray(mesh: &Mesh, ray: &Ray) -> u8 {
    let last_vertex: isize = mesh.side as isize - 1;
    let limit: f64 = last_vertex as f64 * CELL_SIZE_WORLD;
    let inside_map: std::ops::RangeInclusive<f64> = 0.0..=limit;
    let starts_inside: bool =
        inside_map.contains(&ray.origin.x) && inside_map.contains(&ray.origin.y);
    if last_vertex == 0 || !starts_inside {
        return LIT;
    }
    let mut x: Axis = Axis::start(ray.origin.x, ray.direction.x);
    let mut y: Axis = Axis::start(ray.origin.y, ray.direction.y);
    if x.starts_on_border || y.starts_on_border {
        if let Some(light) = mesh.visit_cells(ray, x.start_cells(), y.start_cells(), 0.0, 0.0) {
            return light;
        }
    }
    let mut entry: f64 = 0.0;
    let follows_border: bool = x.follows_border() || y.follows_border();
    let mut next_x: f64 = x.next_crossing();
    let mut next_y: f64 = y.next_crossing();
    while x.is_live(last_vertex) && y.is_live(last_vertex) {
        let end: f64 = next_x.min(next_y).min(1.0);
        let light: Option<u8> = if follows_border {
            mesh.visit_cells(
                ray,
                x.find_neighbours(x.cell),
                y.find_neighbours(y.cell),
                entry,
                end,
            )
        } else {
            // The live check guarantees an in-bounds cell for rays off the borders.
            mesh.visit_cell(ray, x.cell as usize, y.cell as usize, entry, end)
        };
        if let Some(light) = light {
            return light;
        }
        if end >= 1.0 {
            break;
        }
        let corner: bool = is_corner(next_x, next_y);
        if corner {
            // Near ties need both side cells over the full interval for height pruning.
            let cut: f64 = next_x.max(next_y).min(1.0);
            let cols: [isize; 2] = x.find_neighbours(x.cell);
            let rows: [isize; 2] = y.find_neighbours(y.cell);
            let next_cols: [isize; 2] = x.find_neighbours(x.cell + x.step);
            let next_rows: [isize; 2] = y.find_neighbours(y.cell + y.step);
            let light: Option<u8> = mesh
                .visit_cells(ray, next_cols, rows, end, cut)
                .or_else(|| mesh.visit_cells(ray, cols, next_rows, end, cut));
            if let Some(light) = light {
                return light;
            }
        }
        let advance_x: bool = next_x <= next_y || corner;
        let advance_y: bool = next_y <= next_x || corner;
        // An unchanged cell has the same quotient. After a step, divide from
        // the original ray origin again to avoid accumulating rounding error.
        if advance_x {
            x.cell += x.step;
            next_x = x.next_crossing();
        }
        if advance_y {
            y.cell += y.step;
            next_y = y.next_crossing();
        }
        entry = end;
    }
    LIT
}

fn blur_in_raster_order(plane: &mut [u8], side: usize) {
    for row in 1..side - 1 {
        for col in 1..side - 1 {
            let center: usize = row * side + col;
            // The blur reads the already-blurred row above and neighbour to the left.
            let sum: u32 = [center - side, center, center + side]
                .into_iter()
                .map(|index| {
                    u32::from(plane[index - 1])
                        + u32::from(plane[index])
                        + u32::from(plane[index + 1])
                })
                .sum();
            plane[center] = (sum / BLUR_SAMPLE_COUNT) as u8;
        }
    }
}

fn bake(payload: &[u8], side: usize, mode: u32, water: f64, sun: Point) -> Vec<u8> {
    let mesh: Mesh = Mesh::decode(payload, side);
    let mut plane: Vec<u8> = Vec::with_capacity(side * side);
    for row in 0..side {
        for col in 0..side {
            let ray: Ray = Ray::towards_sun(mesh.vertex(col, row), sun);
            // As in _light_python: water shades a vertex only under a nonzero water render mode.
            let light: u8 = if mode != 0 && ray.crosses_water(water) {
                SHADOWED
            } else {
                march_ray(&mesh, &ray)
            };
            plane.push(light);
        }
    }
    blur_in_raster_order(&mut plane, side);
    plane
}

#[pyfunction]
pub(crate) fn bake_shadow_plane<'py>(
    py: Python<'py>,
    payload: Bound<'py, PyBytes>,
    side: usize,
    mode: u32,
    water: f64,
    sun: (f64, f64, f64),
) -> PyResult<Bound<'py, PyBytes>> {
    let expected_bytes: Option<usize> = side
        .checked_mul(side)
        .and_then(|samples| samples.checked_mul(VERTEX_BYTES));
    if side == 0 || expected_bytes != Some(payload.as_bytes().len()) {
        return Err(PyValueError::new_err(
            "terrain grid length must be 4*N*N for positive integer N",
        ));
    }
    let owned_payload: Vec<u8> = payload.as_bytes().to_vec();
    let (x, y, z): (f64, f64, f64) = sun;
    // PyO3 renamed allow_threads to detach. Only Rust-owned data crosses here.
    let plane: Vec<u8> =
        py.detach(move || bake(&owned_payload, side, mode, water, Point { x, y, z }));
    Ok(PyBytes::new(py, &plane))
}
