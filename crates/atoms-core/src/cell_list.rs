/// Fast flat linked-cell list for O(N) neighbor lookup in 2D and 3D.
pub struct CellList {
    dims: [usize; 3],
    cell_size: [f64; 3],
    head: Vec<i32>,
    next: Vec<i32>,
    is_2d: bool,
    periodic: bool,
}

impl CellList {
    pub fn new() -> Self {
        Self {
            dims: [1, 1, 1],
            cell_size: [1.0, 1.0, 1.0],
            head: Vec::new(),
            next: Vec::new(),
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
        self.head.clear();
        self.head.resize(total_cells, -1);
        self.next.clear();
        self.next.resize(positions.len(), -1);

        for (i, pos) in positions.iter().enumerate() {
            let cx = cell_coord(pos[0], self.cell_size[0], nx);
            let cy = cell_coord(pos[1], self.cell_size[1], ny);
            let cz = if is_2d {
                0
            } else {
                cell_coord(pos[2], self.cell_size[2], nz)
            };
            let cell = self.cell_index(cx, cy, cz);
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
        let dz_range = if self.is_2d || nz == 1 { 0..=0 } else { -1..=1 };
        let dy_range = if ny == 1 { 0..=0 } else { -1..=1 };
        let dx_range = if nx == 1 { 0..=0 } else { -1..=1 };

        // To avoid duplicates without complex offset tables, emit pairs where i < j
        // across all adjacent cells. When dims are small (e.g. 2 cells periodic),
        // track duplicates simply by requiring canonical neighbor cell order when needed.
        let use_small_guard = nx <= 2 || ny <= 2 || (!self.is_2d && nz <= 2);

        for cz in 0..nz {
            for cy in 0..ny {
                for cx in 0..nx {
                    let c1 = self.cell_index(cx, cy, cz);
                    let mut i = self.head[c1];
                    if i < 0 {
                        continue;
                    }

                    // Pairs within the same cell
                    while i >= 0 {
                        let iu = i as usize;
                        let mut j = self.next[iu];
                        while j >= 0 {
                            let ju = j as usize;
                            if iu < ju {
                                f(iu, ju);
                            } else {
                                f(ju, iu);
                            }
                            j = self.next[ju];
                        }
                        i = self.next[iu];
                    }

                    // Pairs with neighbor cells (only check half-stencil when dims >= 3)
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

                                let mut a = self.head[c1];
                                while a >= 0 {
                                    let au = a as usize;
                                    let mut b = self.head[c2];
                                    while b >= 0 {
                                        let bu = b as usize;
                                        if au < bu {
                                            f(au, bu);
                                        } else {
                                            f(bu, au);
                                        }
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
    }
}

#[inline]
fn cell_coord(x: f64, size: f64, max_cells: usize) -> usize {
    let idx = (x / size).floor() as isize;
    idx.clamp(0, max_cells as isize - 1) as usize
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
