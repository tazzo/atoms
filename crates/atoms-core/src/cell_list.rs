/// Fast flat linked-cell list for O(N) neighbor lookup in 2D and 3D.
pub struct CellList {
    dims: [usize; 3],
    cell_size: [f64; 3],
    head: Vec<i32>,
    next: Vec<i32>,
    active_cells: Vec<usize>,
    is_2d: bool,
    periodic: bool,
}

/// Forward half-stencil offsets in 3D so every adjacent cell pair is visited exactly once
/// (when all grid dimensions are >= 3).
const HALF_STENCIL_3D: [(isize, isize, isize); 13] = [
    (1, 0, 0),
    (-1, 1, 0),
    (0, 1, 0),
    (1, 1, 0),
    (-1, -1, 1),
    (0, -1, 1),
    (1, -1, 1),
    (-1, 0, 1),
    (0, 0, 1),
    (1, 0, 1),
    (-1, 1, 1),
    (0, 1, 1),
    (1, 1, 1),
];

/// Forward half-stencil offsets in 2D so every adjacent cell pair is visited exactly once
/// (when all grid dimensions are >= 3).
const HALF_STENCIL_2D: [(isize, isize); 4] = [(1, 0), (-1, 1), (0, 1), (1, 1)];

impl CellList {
    pub fn new() -> Self {
        Self {
            dims: [1, 1, 1],
            cell_size: [1.0, 1.0, 1.0],
            head: Vec::new(),
            next: Vec::new(),
            active_cells: Vec::new(),
            is_2d: true,
            periodic: false,
        }
    }

    pub fn build(
        &mut self,
        positions: &[[f64; 3]],
        box_size: [f64; 3],
        cutoff: f64,
        is_2d: bool,
        periodic: bool,
    ) {
        self.is_2d = is_2d;
        self.periodic = periodic;

        let safe_cut = cutoff.max(0.5);
        let nx = (box_size[0] / safe_cut).floor().max(1.0) as usize;
        let ny = (box_size[1] / safe_cut).floor().max(1.0) as usize;
        let nz = if is_2d {
            1
        } else {
            (box_size[2] / safe_cut).floor().max(1.0) as usize
        };

        self.dims = [nx, ny, nz];
        self.cell_size = [
            box_size[0] / nx as f64,
            box_size[1] / ny as f64,
            if is_2d { 1.0 } else { box_size[2] / nz as f64 },
        ];

        let total_cells = nx * ny * nz;
        if self.head.len() != total_cells {
            self.head.resize(total_cells, -1);
        } else {
            // Reset only previously occupied cells instead of memsetting the entire grid.
            for &c in &self.active_cells {
                self.head[c] = -1;
            }
        }
        self.active_cells.clear();
        self.next.clear();
        self.next.resize(positions.len(), -1);

        let inv_sx = 1.0 / self.cell_size[0];
        let inv_sy = 1.0 / self.cell_size[1];
        let inv_sz = 1.0 / self.cell_size[2];
        let max_cx = nx as isize - 1;
        let max_cy = ny as isize - 1;
        let max_cz = nz as isize - 1;

        for (i, pos) in positions.iter().enumerate() {
            let cx = ((pos[0] * inv_sx).floor() as isize).clamp(0, max_cx) as usize;
            let cy = ((pos[1] * inv_sy).floor() as isize).clamp(0, max_cy) as usize;
            let cz = if is_2d {
                0
            } else {
                ((pos[2] * inv_sz).floor() as isize).clamp(0, max_cz) as usize
            };
            let cell = (cz * ny + cy) * nx + cx;
            if self.head[cell] < 0 {
                self.active_cells.push(cell);
            }
            self.next[i] = self.head[cell];
            self.head[cell] = i as i32;
        }
    }

    #[inline]
    fn cell_index(&self, cx: usize, cy: usize, cz: usize) -> usize {
        (cz * self.dims[1] + cy) * self.dims[0] + cx
    }

    /// Calls `f(i, j)` for every candidate unique pair `i < j` in same or adjacent cells.
    pub fn for_each_pair<F: FnMut(usize, usize)>(&self, mut f: F) {
        let [nx, ny, nz] = self.dims;
        let nxy = nx * ny;
        let use_small_guard = nx <= 2 || ny <= 2 || (!self.is_2d && nz <= 2);

        if !use_small_guard && !self.periodic {
            // Fast path: non-periodic grid with dims >= 3. Iterate ONLY occupied cells
            // with an explicit forward half-stencil — zero empty cells, zero dedup arrays!
            for &c1 in &self.active_cells {
                let mut i = self.head[c1];
                while i >= 0 {
                    let iu = i as usize;
                    let mut j = self.next[iu];
                    while j >= 0 {
                        let ju = j as usize;
                        if iu < ju { f(iu, ju); } else { f(ju, iu); }
                        j = self.next[ju];
                    }
                    i = self.next[iu];
                }

                let cz = c1 / nxy;
                let rem = c1 - cz * nxy;
                let cy = rem / nx;
                let cx = rem - cy * nx;
                let cx_i = cx as isize;
                let cy_i = cy as isize;
                let cz_i = cz as isize;
                let nx_i = nx as isize;
                let ny_i = ny as isize;
                let nz_i = nz as isize;

                if self.is_2d {
                    for &(dx, dy) in &HALF_STENCIL_2D {
                        let ncx = cx_i + dx;
                        let ncy = cy_i + dy;
                        if ncx < 0 || ncx >= nx_i || ncy < 0 || ncy >= ny_i {
                            continue;
                        }
                        let c2 = (ncy as usize) * nx + ncx as usize;
                        let b0 = self.head[c2];
                        if b0 < 0 {
                            continue;
                        }
                        let mut a = self.head[c1];
                        while a >= 0 {
                            let au = a as usize;
                            let mut b = b0;
                            while b >= 0 {
                                let bu = b as usize;
                                if au < bu { f(au, bu); } else { f(bu, au); }
                                b = self.next[bu];
                            }
                            a = self.next[au];
                        }
                    }
                } else {
                    for &(dx, dy, dz) in &HALF_STENCIL_3D {
                        let ncx = cx_i + dx;
                        let ncy = cy_i + dy;
                        let ncz = cz_i + dz;
                        if ncx < 0 || ncx >= nx_i || ncy < 0 || ncy >= ny_i || ncz < 0 || ncz >= nz_i {
                            continue;
                        }
                        let c2 = (ncz as usize * ny + ncy as usize) * nx + ncx as usize;
                        let b0 = self.head[c2];
                        if b0 < 0 {
                            continue;
                        }
                        let mut a = self.head[c1];
                        while a >= 0 {
                            let au = a as usize;
                            let mut b = b0;
                            while b >= 0 {
                                let bu = b as usize;
                                if au < bu { f(au, bu); } else { f(bu, au); }
                                b = self.next[bu];
                            }
                            a = self.next[au];
                        }
                    }
                }
            }
            return;
        }

        // General path: periodic grids and/or tiny grids (dims <= 2).
        let dz_range = if self.is_2d || nz == 1 { 0..=0 } else { -1..=1 };
        let dy_range = if ny == 1 { 0..=0 } else { -1..=1 };
        let dx_range = if nx == 1 { 0..=0 } else { -1..=1 };

        for &c1 in &self.active_cells {
            let cz = c1 / nxy;
            let rem = c1 - cz * nxy;
            let cy = rem / nx;
            let cx = rem - cy * nx;

            let mut i = self.head[c1];
            while i >= 0 {
                let iu = i as usize;
                let mut j = self.next[iu];
                while j >= 0 {
                    let ju = j as usize;
                    if iu < ju { f(iu, ju); } else { f(ju, iu); }
                    j = self.next[ju];
                }
                i = self.next[iu];
            }

            let mut visited = [usize::MAX; 27];
            let mut vlen = 0usize;
            if use_small_guard {
                visited[vlen] = c1;
                vlen += 1;
            }

            for dz in dz_range.clone() {
                for dy in dy_range.clone() {
                    for dx in dx_range.clone() {
                        if dx == 0 && dy == 0 && dz == 0 {
                            continue;
                        }
                        let (Some(ncx), Some(ncy), Some(ncz)) = (
                            neighbor_coord(cx, dx, nx, self.periodic),
                            neighbor_coord(cy, dy, ny, self.periodic),
                            neighbor_coord(cz, dz, nz, self.periodic),
                        ) else {
                            continue;
                        };
                        let c2 = self.cell_index(ncx, ncy, ncz);
                        if c2 <= c1 {
                            continue;
                        }
                        if use_small_guard {
                            if visited[..vlen].contains(&c2) {
                                continue;
                            }
                            visited[vlen] = c2;
                            vlen += 1;
                        }

                        let b0 = self.head[c2];
                        if b0 < 0 {
                            continue;
                        }
                        let mut a = self.head[c1];
                        while a >= 0 {
                            let au = a as usize;
                            let mut b = b0;
                            while b >= 0 {
                                let bu = b as usize;
                                if au < bu { f(au, bu); } else { f(bu, au); }
                                b = self.next[bu];
                            }
                            a = self.next[au];
                        }
                    }
                }
            }
        }
    }
}

#[inline]
fn neighbor_coord(c: usize, delta: isize, dim: usize, periodic: bool) -> Option<usize> {
    let next = c as isize + delta;
    if next < 0 {
        if periodic {
            Some((next + dim as isize) as usize)
        } else {
            None
        }
    } else if next >= dim as isize {
        if periodic {
            Some((next - dim as isize) as usize)
        } else {
            None
        }
    } else {
        Some(next as usize)
    }
}
