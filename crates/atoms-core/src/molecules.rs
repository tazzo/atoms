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
pub struct FormulaStat {
    pub formula: String,
    pub count: usize,
    /// Number of instances whose atoms all have satisfied valence slots (`deg >= max_valence`).
    pub complete_count: usize,
    /// Minimum number of unfilled valence slots across instances (0 when complete).
    pub free_slots: usize,
    /// Number of atoms in one molecule of this formula.
    pub size: usize,
}

impl FormulaStat {
    pub fn is_complete(&self) -> bool {
        self.count > 0 && self.complete_count == self.count
    }

    pub fn has_complete(&self) -> bool {
        self.complete_count > 0
    }
}

#[derive(Clone, Debug)]
pub struct MoleculeCensus {
    /// Number of connected components with >= 2 atoms.
    pub bonded_molecules: usize,
    /// Number of bonded molecules with all valence slots completed.
    pub complete_molecules: usize,
    /// Number of free single atoms.
    pub free_atoms: usize,
    /// Size of the largest connected molecule.
    pub largest_size: usize,
    /// Top molecular formulas (e.g. `("H2O", 3)`), sorted by count desc.
    pub top_formulas: Vec<(String, usize)>,
    /// Detailed per-formula stats including valence completion status.
    pub formula_stats: Vec<FormulaStat>,
    /// Per-atom index into `formula_stats` (`None` for free single atoms).
    pub atom_formula_ids: Vec<Option<usize>>,
}

/// A stable-ordered slot inside the aging molecule summary tracker.
#[derive(Clone, Debug)]
pub struct MoleculeSlot {
    pub formula: String,
    pub count: usize,
    pub complete_count: usize,
    pub peak_count: usize,
    pub free_slots: usize,
    pub size: usize,
    pub ever_complete: bool,
    pub first_seen_step: u64,
    /// Steps elapsed since `count` last dropped to 0 (0 while active).
    pub age_at_zero_steps: u64,
}

impl MoleculeSlot {
    pub fn is_complete(&self) -> bool {
        if self.count > 0 {
            self.complete_count == self.count
        } else {
            self.ever_complete
        }
    }

    /// Opacity multiplier in `[0.18, 1.0]` used to fade extinct formulas before eviction.
    pub fn opacity(&self, ttl_steps: u64) -> f32 {
        if self.count > 0 {
            return 1.0;
        }
        let ttl = ttl_steps.max(1) as f32;
        let t = (self.age_at_zero_steps as f32 / ttl).clamp(0.0, 1.0);
        0.62 * (1.0 - t) + 0.18 * t
    }
}

/// Stable-ordered history queue for molecules so UI cards do not flicker in and out.
///
/// Active molecules stay ordered by count descending (tie-broken by first appearance so
/// equal-count cards hold their seat). Formulas that drop to `0` move to the end dimmed
/// and gradually age out after `ttl_steps`.
#[derive(Clone, Debug)]
pub struct MoleculeHistory {
    pub slots: Vec<MoleculeSlot>,
    pub ttl_steps: u64,
    last_step: u64,
}

impl Default for MoleculeHistory {
    fn default() -> Self {
        Self::new(18_000)
    }
}

impl MoleculeHistory {
    pub fn new(ttl_steps: u64) -> Self {
        Self {
            slots: Vec::new(),
            ttl_steps: ttl_steps.max(100),
            last_step: 0,
        }
    }

    pub fn clear(&mut self) {
        self.slots.clear();
        self.last_step = 0;
    }

    pub fn update(&mut self, census: &MoleculeCensus, step: u64) {
        // Handle reset/rewind cleanly.
        if step < self.last_step {
            self.clear();
        }
        let delta = step.saturating_sub(self.last_step);
        self.last_step = step;

        let mut seen: HashMap<&str, &FormulaStat> = HashMap::with_capacity(census.formula_stats.len());
        for st in &census.formula_stats {
            seen.insert(st.formula.as_str(), st);
        }

        for slot in &mut self.slots {
            if let Some(st) = seen.remove(slot.formula.as_str()) {
                slot.count = st.count;
                slot.complete_count = st.complete_count;
                slot.free_slots = st.free_slots;
                slot.size = st.size;
                slot.peak_count = slot.peak_count.max(st.count);
                slot.ever_complete |= st.has_complete();
                slot.age_at_zero_steps = 0;
            } else {
                slot.count = 0;
                slot.complete_count = 0;
                slot.age_at_zero_steps = slot.age_at_zero_steps.saturating_add(delta);
            }
        }

        for (_, st) in seen {
            self.slots.push(MoleculeSlot {
                formula: st.formula.clone(),
                count: st.count,
                complete_count: st.complete_count,
                peak_count: st.count,
                free_slots: st.free_slots,
                size: st.size,
                ever_complete: st.has_complete(),
                first_seen_step: step,
                age_at_zero_steps: 0,
            });
        }

        // Remove formulas that have stayed extinct past their aging TTL.
        let ttl = self.ttl_steps;
        self.slots
            .retain(|s| s.count > 0 || s.age_at_zero_steps < ttl);

        // Stable order: active count desc -> complete first -> first seen asc;
        // then extinct slots ordered most-recently-vanished first.
        self.slots.sort_by(|a, b| {
            let a_active = a.count > 0;
            let b_active = b.count > 0;
            b_active
                .cmp(&a_active)
                .then_with(|| {
                    if a_active {
                        b.count
                            .cmp(&a.count)
                            .then_with(|| b.is_complete().cmp(&a.is_complete()))
                            .then_with(|| a.first_seen_step.cmp(&b.first_seen_step))
                            .then_with(|| a.formula.cmp(&b.formula))
                    } else {
                        a.age_at_zero_steps
                            .cmp(&b.age_at_zero_steps)
                            .then_with(|| a.first_seen_step.cmp(&b.first_seen_step))
                            .then_with(|| a.formula.cmp(&b.formula))
                    }
                })
        });
    }
}

pub fn compute_census(
    n: usize,
    particle_species: &[usize],
    species: &[SpeciesConfig],
    bonds: &[(usize, usize)],
    uf: &mut UnionFind,
) -> MoleculeCensus {
    let ones: Vec<u8> = vec![1; bonds.len()];
    compute_census_with_orders(n, particle_species, species, bonds, &ones, uf)
}

pub fn compute_census_with_orders(
    n: usize,
    particle_species: &[usize],
    species: &[SpeciesConfig],
    bonds: &[(usize, usize)],
    bond_orders: &[u8],
    uf: &mut UnionFind,
) -> MoleculeCensus {
    uf.reset(n);
    let mut degrees = vec![0usize; n];
    for (idx, &(i, j)) in bonds.iter().enumerate() {
        uf.union(i, j);
        let mult = bond_orders.get(idx).copied().unwrap_or(1).max(1) as usize;
        degrees[i] += mult;
        degrees[j] += mult;
    }

    let s_count = species.len();
    let mut comp_counts: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut comp_missing: HashMap<usize, usize> = HashMap::new();
    for i in 0..n {
        let root = uf.find(i);
        let sp_idx = particle_species[i];
        let entry = comp_counts.entry(root).or_insert_with(|| vec![0; s_count]);
        entry[sp_idx] += 1;
        let max_v = species[sp_idx].max_valence.round().max(0.0) as usize;
        let miss = max_v.saturating_sub(degrees[i]);
        *comp_missing.entry(root).or_insert(0) += miss;
    }

    let mut bonded_molecules = 0usize;
    let mut complete_molecules = 0usize;
    let mut free_atoms = 0usize;
    let mut largest_size = 1usize;
    let mut formulas: HashMap<String, FormulaStat> = HashMap::new();
    let mut root_formula: HashMap<usize, String> = HashMap::new();

    for (root, counts) in comp_counts {
        let size: usize = counts.iter().sum();
        largest_size = largest_size.max(size);
        if size <= 1 {
            free_atoms += 1;
            continue;
        }
        bonded_molecules += 1;
        let missing = comp_missing.get(&root).copied().unwrap_or(0);
        let is_complete = missing == 0;
        if is_complete {
            complete_molecules += 1;
        }
        let formula = format_formula(&counts, species);
        root_formula.insert(root, formula.clone());
        let entry = formulas.entry(formula.clone()).or_insert(FormulaStat {
            formula,
            count: 0,
            complete_count: 0,
            free_slots: missing,
            size,
        });
        entry.count += 1;
        if is_complete {
            entry.complete_count += 1;
        }
        entry.free_slots = entry.free_slots.min(missing);
    }

    let mut formula_stats: Vec<FormulaStat> = formulas.into_values().collect();
    formula_stats.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.formula.cmp(&b.formula)));
    let top_formulas: Vec<(String, usize)> = formula_stats
        .iter()
        .map(|s| (s.formula.clone(), s.count))
        .collect();
    let formula_to_idx: HashMap<&str, usize> = formula_stats
        .iter()
        .enumerate()
        .map(|(idx, s)| (s.formula.as_str(), idx))
        .collect();
    let mut atom_formula_ids = vec![None; n];
    for i in 0..n {
        let root = uf.find(i);
        if let Some(f) = root_formula.get(&root) {
            atom_formula_ids[i] = formula_to_idx.get(f.as_str()).copied();
        }
    }

    MoleculeCensus {
        bonded_molecules,
        complete_molecules,
        free_atoms,
        largest_size,
        top_formulas,
        formula_stats,
        atom_formula_ids,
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
