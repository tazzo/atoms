use std::collections::HashMap;

use crate::config::SpeciesConfig;

/// Disjoint Set Union (Union-Find) for O(alpha(N)) dynamic molecule tracking.
pub struct UnionFind {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl UnionFind {
    pub fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
        }
    }

    pub fn reset(&mut self, n: usize) {
        self.parent.clear();
        self.parent.extend(0..n);
        self.rank.clear();
        self.rank.resize(n, 0);
    }

    pub fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    pub fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        if self.rank[ra] < self.rank[rb] {
            self.parent[ra] = rb;
        } else if self.rank[ra] > self.rank[rb] {
            self.parent[rb] = ra;
        } else {
            self.parent[rb] = ra;
            self.rank[ra] += 1;
        }
    }
}

#[derive(Clone, Debug)]
pub struct MoleculeCensus {
    /// Number of connected components with >= 2 atoms.
    pub bonded_molecules: usize,
    /// Number of free single atoms.
    pub free_atoms: usize,
    /// Size of the largest connected molecule.
    pub largest_size: usize,
    /// Top molecular formulas (e.g. `("H2O", 3)`), sorted by count desc.
    pub top_formulas: Vec<(String, usize)>,
}

pub fn compute_census(
    n: usize,
    particle_species: &[usize],
    species: &[SpeciesConfig],
    bonds: &[(usize, usize)],
    uf: &mut UnionFind,
) -> MoleculeCensus {
    uf.reset(n);
    for &(i, j) in bonds {
        uf.union(i, j);
    }

    let s_count = species.len();
    let mut comp_counts: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..n {
        let root = uf.find(i);
        let entry = comp_counts.entry(root).or_insert_with(|| vec![0; s_count]);
        entry[particle_species[i]] += 1;
    }

    let mut bonded_molecules = 0usize;
    let mut free_atoms = 0usize;
    let mut largest_size = 1usize;
    let mut formulas: HashMap<String, usize> = HashMap::new();

    for counts in comp_counts.values() {
        let size: usize = counts.iter().sum();
        largest_size = largest_size.max(size);
        if size <= 1 {
            free_atoms += 1;
            continue;
        }
        bonded_molecules += 1;
        let formula = format_formula(counts, species);
        *formulas.entry(formula).or_insert(0) += 1;
    }

    let mut top_formulas: Vec<(String, usize)> = formulas.into_iter().collect();
    top_formulas.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    MoleculeCensus {
        bonded_molecules,
        free_atoms,
        largest_size,
        top_formulas,
    }
}

fn format_formula(counts: &[usize], species: &[SpeciesConfig]) -> String {
    let mut order: Vec<usize> = (0..species.len()).filter(|&i| counts[i] > 0).collect();
    // Classic Hill-like ordering: C first, then H, then alphabetical by symbol.
    order.sort_by_key(|&i| match species[i].symbol.as_str() {
        "C" => (0, species[i].symbol.as_str()),
        "H" => (1, species[i].symbol.as_str()),
        other => (2, other),
    });

    let mut out = String::new();
    for i in order {
        out.push_str(&species[i].symbol);
        if counts[i] > 1 {
            out.push_str(&counts[i].to_string());
        }
    }
    out
}
