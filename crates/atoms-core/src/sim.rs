use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};

/// Fast deterministic non-cryptographic hasher for integer pair keys `(usize, usize)`.
/// Replaces SipHash inside hot bond lookup paths with zero extra dependencies.
#[derive(Clone, Copy, Debug, Default)]
pub struct FxBuildHasher;

pub struct FxHasher {
    state: u64,
}

impl BuildHasher for FxBuildHasher {
    type Hasher = FxHasher;
    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FxHasher { state: 0 }
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.state
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.state = (self.state.rotate_left(5) ^ b as u64).wrapping_mul(0x517cc1b727220a95);
        }
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.state = (self.state.rotate_left(5) ^ i as u64).wrapping_mul(0x517cc1b727220a95);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.state = (self.state.rotate_left(5) ^ i).wrapping_mul(0x517cc1b727220a95);
    }
}

pub type BondMap = HashMap<(usize, usize), LockedBond, FxBuildHasher>;

use crate::angles::{angular_spring_triplet, dihedral_planarity_quad};

/// Per-quad dihedral planarity stiffness applied only to locked double bonds (`multiplicity >= 2`).
/// Uses the singularity-free `sin²θ₁ sin²θ₂ sin²φ` kernel (at 120°, `sin⁴(120°) = 0.5625`,
/// so `4 × 6.0 × 0.5625 = 13.5` effective rotational barrier on `C=C`).
const DOUBLE_BOND_TORSION_K: f64 = 6.0;
use crate::cell_list::CellList;
use crate::config::{BoundaryMode, SimConfig};
use crate::force::{
    bond_multiplicity_factor, bond_order, elec_kernel, pair_lock_multiplier,
    pair_repulsion_sigma, pair_well_depth, soft_repulsion_scalar, soft_wall_1d,
    valence_barrier,
};
use crate::molecules::{compute_census_with_orders, MoleculeCensus, UnionFind};
use crate::profiler::SimProfiler;
use crate::quantum::run_quantum_exchange;
use crate::rng::Rng;
use crate::vec::Vec3;

/// Locked covalent bond entry holding its conserved energy reservoir and bond order (1=single, 2=double).
#[derive(Clone, Copy, Debug)]
pub struct LockedBond {
    pub stored: f64,
    pub multiplicity: u8,
}

/// Active bond entry used for rendering, diagnostics, and atom inspection.
#[derive(Clone, Copy, Debug)]
pub struct ActiveBond {
    pub i: usize,
    pub j: usize,
    pub distance: f64,
    pub order: f64,
    /// Discrete bond multiplicity (1 = single bond, 2 = double bond).
    pub multiplicity: u8,
    /// Energy contribution of the bond-order well (-D_eff * b_ij).
    pub bond_energy: f64,
    /// Kinetic energy absorbed into this bond during snap-capture (released when broken).
    pub stored_energy: f64,
    /// True once this pair has snapped locked.
    pub locked: bool,
    /// Minimum-image vector from j to i.
    pub delta: Vec3,
}

#[derive(Clone, Debug)]
pub struct Particle {
    pub pos: Vec3,
    pub vel: Vec3,
    pub acc: Vec3,
    pub mass: f64,
    pub radius: f64,
    pub species_idx: usize,
    /// Current total coordination C_i = sum_j b_ij(r_ij).
    pub coordination: f64,
    /// Current dynamic partial charge q_i induced by electronegativity differences.
    pub charge: f64,
    /// Current electrostatic potential psi_i felt from all neighbors.
    pub elec_potential: f64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct EnergyBreakdown {
    pub kinetic: f64,
    pub repulsion: f64,
    pub bond: f64,
    pub valence: f64,
    pub angle: f64,
    pub electrostatic: f64,
    pub wall: f64,
    pub gravity: f64,
    /// Kinetic energy absorbed and stored inside locked bonds (released back when bonds break).
    pub internal: f64,
}

impl EnergyBreakdown {
    pub fn total(&self) -> f64 {
        self.kinetic
            + self.repulsion
            + self.bond
            + self.valence
            + self.angle
            + self.electrostatic
            + self.wall
            + self.gravity
            + self.internal
    }
}

#[derive(Clone, Debug)]
pub struct Diagnostics {
    pub step: u64,
    pub time: f64,
    pub energy: EnergyBreakdown,
    pub initial_energy: f64,
    pub energy_drift_rel: f64,
    pub momentum: Vec3,
    pub initial_momentum: Vec3,
    pub momentum_drift: f64,
    pub max_speed: f64,
    pub bond_count: usize,
    pub double_bond_count: usize,
    pub locked_bond_count: usize,
    pub bonds_snapped: u64,
    pub bonds_broken: u64,
    pub energy_released_total: f64,
    pub quantum_swaps: u64,
    pub quantum_uphill_swaps: u64,
    pub molecules: MoleculeCensus,
}

struct BondPairCache {
    i: usize,
    j: usize,
    r: f64,
    delta: Vec3,
    bo: f64,
    dbo_dr: f64,
}

/// Precomputed per-species-pair physics constants eliminating repeated
/// `pair_sigma`, `pair_repulsion_sigma`, `pair_well_depth`, and `pair_lock_multiplier`
/// calls inside hot inner loops.
#[derive(Clone, Copy, Debug, Default)]
struct PairParams {
    rep_sigma: f64,
    cut_sq: f64,
    d_ij: f64,
    lock_mult: f64,
    dq_dbo: f64,
    inv_outer: f64,
    outer: f64,
}

impl PairParams {
    fn from_config(config: &SimConfig, si_idx: usize, sj_idx: usize) -> Self {
        let forces = &config.forces;
        let si = &config.species[si_idx];
        let sj = &config.species[sj_idx];
        let rep_sigma = pair_repulsion_sigma(forces, si, sj);
        let outer = forces.bond_outer;
        let cut = if forces.enable_bonds && outer > 0.0 {
            rep_sigma + outer
        } else {
            rep_sigma
        };
        let d_ij = pair_well_depth(forces, si, sj);
        let lock_mult = pair_lock_multiplier(forces, si, sj);
        let dq_dbo = forces.charge_transfer * (sj.electronegativity - si.electronegativity);
        Self {
            rep_sigma,
            cut_sq: cut * cut,
            d_ij,
            lock_mult,
            dq_dbo,
            inv_outer: if outer > 0.0 { 1.0 / outer } else { 0.0 },
            outer,
        }
    }
}

pub struct Simulation {
    pub config: SimConfig,
    pub particles: Vec<Particle>,
    pub bonds: Vec<ActiveBond>,
    pub step_count: u64,
    pub time: f64,
    pub energy: EnergyBreakdown,
    initial_energy: f64,
    energy_scale: f64,
    initial_momentum: Vec3,
    /// Optional external Berendsen-style thermostat target temperature (None = pure NVE).
    pub thermostat_temp: Option<f64>,
    /// Thermostat relaxation rate in [0, 1] applied gently per step when enabled.
    pub thermostat_rate: f64,
    /// Locked bond pairs `(min_i, max_j) -> LockedBond { stored, multiplicity }`.
    pub locked_bonds: BondMap,
    pub bonds_snapped: u64,
    pub bonds_broken: u64,
    pub energy_released_total: f64,
    pub quantum_swaps: u64,
    pub quantum_uphill_swaps: u64,
    pub profiler: SimProfiler,
    rng: Rng,
    cell_list: CellList,
    uf: UnionFind,
    pos_scratch: Vec<[f64; 3]>,
    bond_pairs: Vec<BondPairCache>,
    charged_scratch: Vec<usize>,
    charged_data: Vec<[f64; 5]>,
    charged_psi: Vec<f64>,
    charged_acc: Vec<[f64; 3]>,
    pair_table: Vec<PairParams>,
    pair_stride: usize,
    sp_scratch: Vec<usize>,
    phi_scratch: Vec<f64>,
    used_val_scratch: Vec<f64>,
    to_downgrade_scratch: Vec<((usize, usize), f64)>,
    to_release_scratch: Vec<((usize, usize), Vec3, f64, f64, f64)>,
    adj_scratch: Vec<Vec<(usize, Vec3, f64, f64, f64)>>,
    use_cell_list: bool,
}

impl Simulation {
    pub fn new(config: SimConfig) -> Result<Self, String> {
        config.validate()?;
        let mut rng = Rng::new(config.seed);
        let (particles, spawned_bonds) = spawn_particles(&config, &mut rng);
        let n = particles.len();

        let mut sim = Self {
            config,
            particles,
            bonds: Vec::new(),
            step_count: 0,
            time: 0.0,
            energy: EnergyBreakdown::default(),
            initial_energy: 0.0,
            energy_scale: 1.0,
            initial_momentum: Vec3::ZERO,
            thermostat_temp: None,
            thermostat_rate: 0.008,
            locked_bonds: HashMap::with_hasher(FxBuildHasher),
            bonds_snapped: 0,
            bonds_broken: 0,
            energy_released_total: 0.0,
            quantum_swaps: 0,
            quantum_uphill_swaps: 0,
            profiler: SimProfiler::default(),
            rng,
            cell_list: CellList::new(),
            uf: UnionFind::new(n),
            pos_scratch: Vec::with_capacity(n),
            bond_pairs: Vec::with_capacity(n * 4),
            charged_scratch: Vec::with_capacity(n),
            charged_data: Vec::with_capacity(n),
            charged_psi: Vec::with_capacity(n),
            charged_acc: Vec::with_capacity(n),
            pair_table: Vec::new(),
            pair_stride: 0,
            sp_scratch: Vec::with_capacity(n),
            phi_scratch: vec![0.0; n],
            used_val_scratch: vec![0.0; n],
            to_downgrade_scratch: Vec::with_capacity(16),
            to_release_scratch: Vec::with_capacity(16),
            adj_scratch: vec![Vec::new(); n],
            use_cell_list: true,
        };

        sim.lock_spawned_bonds(&spawned_bonds);
        sim.compute_forces();
        sim.rebaseline();
        Ok(sim)
    }

    pub fn reset(&mut self) {
        let mut rng = Rng::new(self.config.seed);
        let (particles, spawned_bonds) = spawn_particles(&self.config, &mut rng);
        self.particles = particles;
        let n = self.particles.len();
        self.rng = rng;
        self.phi_scratch.resize(n, 0.0);
        self.adj_scratch.resize_with(n, Vec::new);
        self.locked_bonds.clear();
        self.bonds_snapped = 0;
        self.bonds_broken = 0;
        self.energy_released_total = 0.0;
        self.quantum_swaps = 0;
        self.quantum_uphill_swaps = 0;
        self.profiler.reset();
        self.step_count = 0;
        self.time = 0.0;
        self.lock_spawned_bonds(&spawned_bonds);
        self.compute_forces();
        self.rebaseline();
    }

    /// Locks pre-built molecule template bonds (including real double bonds) with their
    /// exact physical latch reservoir so they stay stable immediately from step 0.
    fn lock_spawned_bonds(&mut self, spawned_bonds: &[(usize, usize, u8)]) {
        if spawned_bonds.is_empty() || !self.config.forces.enable_bonds || !self.config.forces.enable_snap {
            return;
        }
        let is_2d = self.config.dimension == 2;
        let is_periodic = self.config.boundary == BoundaryMode::Periodic;
        let box_size = self.config.box_size;
        for &(a, b, order) in spawned_bonds {
            let (i, j) = if a < b { (a, b) } else { (b, a) };
            if i >= self.particles.len() || j >= self.particles.len() || i == j {
                continue;
            }
            let mult = if order >= 2
                && self.config.forces.enable_double_bonds
                && self.config.species[self.particles[i].species_idx].allow_double_bond
                && self.config.species[self.particles[j].species_idx].allow_double_bond
            {
                2
            } else {
                1
            };
            self.locked_bonds.insert(
                (i, j),
                LockedBond {
                    stored: 0.0,
                    multiplicity: mult,
                },
            );
        }
        // Evaluate bond orders once so every spawned bond banks its exact latch energy.
        for &(a, b, _) in spawned_bonds {
            let (i, j) = if a < b { (a, b) } else { (b, a) };
            if i >= self.particles.len() || j >= self.particles.len() || i == j {
                continue;
            }
            let mut delta = self.particles[i].pos - self.particles[j].pos;
            if is_periodic {
                delta.x = min_image(delta.x, box_size[0]);
                delta.y = min_image(delta.y, box_size[1]);
                if !is_2d {
                    delta.z = min_image(delta.z, box_size[2]);
                }
            }
            if is_2d {
                delta.zero_z();
            }
            let r = delta.norm();
            let pp = PairParams::from_config(
                &self.config,
                self.particles[i].species_idx,
                self.particles[j].species_idx,
            );
            let (bo, _) = bond_order(r, pp.rep_sigma, pp.outer);
            if let Some(lb) = self.locked_bonds.get_mut(&(i, j)) {
                let eff_mult = pp.lock_mult * bond_multiplicity_factor(lb.multiplicity);
                let latch = ((eff_mult - 1.0) * pp.d_ij * bo).max(0.0);
                lb.stored = latch;
            }
        }
    }

    /// Recomputes forces and resets baseline energy/momentum after live parameter edits.
    pub fn apply_live_config(&mut self) {
        self.compute_forces();
        self.rebaseline();
    }

    pub fn rebaseline(&mut self) {
        self.energy.kinetic = self.kinetic_energy();
        self.initial_energy = self.energy.total();
        self.energy_scale = self.initial_energy.abs().max(self.energy.kinetic).max(1.0);
        self.initial_momentum = self.total_momentum();
    }

    /// Instantaneous kinetic temperature proxy: T = 2 * KE / (dim * N).
    pub fn temperature(&self) -> f64 {
        let n = self.particles.len().max(1) as f64;
        let dof = self.config.dimension as f64 * n;
        2.0 * self.kinetic_energy() / dof
    }

    /// Explicitly rescale all velocities (e.g. vent exothermic bonding heat or heat up).
    /// Rebaselines NVE energy reference so subsequent drift reflects pure integration error.
    pub fn scale_velocities(&mut self, factor: f64) {
        let f = factor.max(0.0);
        for p in &mut self.particles {
            p.vel = p.vel * f;
            if self.config.dimension == 2 {
                p.vel.zero_z();
            }
        }
        self.rebaseline();
    }

    /// Inject a velocity impulse onto one particle to test bond breaking interactively.
    pub fn kick_particle(&mut self, index: usize, delta_speed: f64) {
        let Some(p) = self.particles.get_mut(index) else {
            return;
        };
        let mut dir = p.vel;
        if dir.norm_sq() < 1e-10 {
            dir = Vec3::new(1.0, 0.0, 0.0);
        } else {
            dir = dir * (1.0 / dir.norm());
        }
        p.vel += dir * delta_speed;
        if self.config.dimension == 2 {
            p.vel.zero_z();
        }
        self.rebaseline();
    }

    /// Advance the system by one symplectic Velocity Verlet step.
    pub fn step(&mut self) {
        let dt = self.config.dt;
        let half_dt = 0.5 * dt;
        let half_dt2 = 0.5 * dt * dt;
        let is_2d = self.config.dimension == 2;
        let is_periodic = self.config.boundary == BoundaryMode::Periodic;
        let box_size = self.config.box_size;

        for p in &mut self.particles {
            p.pos += p.vel * dt + p.acc * half_dt2;
            p.vel += p.acc * half_dt;

            if is_periodic {
                p.pos.x = wrap(p.pos.x, box_size[0]);
                p.pos.y = wrap(p.pos.y, box_size[1]);
                if !is_2d {
                    p.pos.z = wrap(p.pos.z, box_size[2]);
                }
            }
            if is_2d {
                p.pos.zero_z();
                p.vel.zero_z();
            }
        }

        self.compute_forces();

        for p in &mut self.particles {
            p.vel += p.acc * half_dt;
            if is_2d {
                p.vel.zero_z();
            }
        }

        // Exact energy- & momentum-conserving snap-lock capture, double-bond promotion, and release.
        let t_snap = self.profiler.start();
        let mut latch_changed = if self.config.forces.enable_bonds && self.config.forces.enable_snap {
            self.update_snap_bonds()
        } else if !self.locked_bonds.is_empty() {
            self.release_all_locked_bonds();
            true
        } else {
            false
        };
        SimProfiler::stop(t_snap, &mut self.profiler.snap_ns);

        // Probabilistic quantum bond exchange inside proximity sphere.
        let q_iv = self.config.forces.quantum_interval;
        if self.config.forces.enable_quantum_exchange
            && q_iv > 0
            && self.step_count > 0
            && self.step_count % q_iv == 0
        {
            let t_q = self.profiler.start();
            let pos_vec: Vec<Vec3> = self.particles.iter().map(|p| p.pos).collect();
            let sp_vec: Vec<usize> = self.particles.iter().map(|p| p.species_idx).collect();
            let q_vec: Vec<f64> = self.particles.iter().map(|p| p.charge).collect();
            let qr = run_quantum_exchange(
                &self.config,
                &pos_vec,
                &sp_vec,
                &q_vec,
                &mut self.locked_bonds,
                &mut self.rng,
            );
            if qr.accepted > 0 {
                self.quantum_swaps += qr.accepted;
                self.quantum_uphill_swaps += qr.uphill;
                latch_changed = true;
            }
            SimProfiler::stop(t_q, &mut self.profiler.quantum_ns);
        }

        // Keep accelerations and energy breakdown strictly synchronized with the new
        // locked potential surface before the next Verlet opening half-kick.
        if latch_changed {
            self.compute_forces();
        }

        // Optional explicit external thermostat (OFF by default so NVE stays strictly exact).
        if let Some(target_t) = self.thermostat_temp {
            let t_now = self.temperature();
            if t_now > 1e-10 {
                let target = target_t.max(0.01);
                let lambda = (1.0 + self.thermostat_rate * (target / t_now - 1.0))
                    .max(0.5)
                    .sqrt();
                for p in &mut self.particles {
                    p.vel = p.vel * lambda;
                }
            }
        }

        self.step_count += 1;
        self.time += dt;
        self.profiler.steps += 1;
    }

    pub fn step_n(&mut self, steps: u64) {
        for _ in 0..steps {
            self.step();
        }
    }

    /// Exact momentum- & energy-conserving snap-bond capture and release:
    ///
    /// - When a free pair drops near the bottom of its bond well (bond order >= 0.80)
    ///   with free valence slots, a fraction `snap_damping` of its radial relative
    ///   velocity is removed symmetrically (preserving total linear momentum exactly)
    ///   and the exact removed kinetic energy is stored inside `locked_bonds[(i, j)]`.
    /// - While locked, if the bond stretches back apart and breaks (bond order <= 0.12),
    ///   its stored energy is released back into equal-and-opposite separating velocity
    ///   along the pair axis (exact conservation of BOTH energy and momentum).
    fn update_snap_bonds(&mut self) -> bool {
        let is_2d = self.config.dimension == 2;
        let is_periodic = self.config.boundary == BoundaryMode::Periodic;
        let box_size = self.config.box_size;
        let alpha = (1.0 - self.config.forces.snap_damping).clamp(0.0, 1.0);
        let mut changed = false;

        // Precompute effective valence usage counting double bonds as 2 slots
        // (keeps continuous PE_val smooth so promoting/downgrading 1<->2 has ZERO PE_val jump!).
        let n = self.particles.len();
        self.used_val_scratch.clear();
        self.used_val_scratch.resize(n, 0.0);
        let used_val = &mut self.used_val_scratch;
        let mut dbl_count = if self.config.forces.enable_double_bonds {
            let mut dc = vec![0u16; n];
            for (&(i, j), lb) in &self.locked_bonds {
                if lb.multiplicity >= 2 {
                    dc[i] += 1;
                    dc[j] += 1;
                }
            }
            dc
        } else {
            Vec::new()
        };
        let track_dbl_angle = self.config.forces.enable_double_bonds && self.config.forces.enable_angles;
        for b in &self.bonds {
            let key = if b.i < b.j { (b.i, b.j) } else { (b.j, b.i) };
            let m = self.locked_bonds.get(&key).map_or(1, |lb| lb.multiplicity) as f64;
            used_val[b.i] += b.order * m;
            used_val[b.j] += b.order * m;
        }

        // 1. Capture new bonds that dropped into the well with free valence capacity,
        //    and promote locked single bonds to double bonds when both atoms allow double bonds
        //    and have >= 1 free valence slot left (e.g. C=C, C=O).
        for b in &mut self.bonds {
            let key = if b.i < b.j { (b.i, b.j) } else { (b.j, b.i) };
            let si = &self.config.species[self.particles[b.i].species_idx];
            let sj = &self.config.species[self.particles[b.j].species_idx];
            if let Some(&lb) = self.locked_bonds.get(&key) {
                b.locked = true;
                b.multiplicity = lb.multiplicity;
                b.stored_energy = lb.stored;

                // Promote single -> double bond if both atoms allow double bonds and have >= 1 free slot.
                if self.config.forces.enable_double_bonds
                    && lb.multiplicity == 1
                    && b.order >= 0.90
                    && si.allow_double_bond
                    && sj.allow_double_bond
                {
                    if used_val[b.i] + 1.0 <= si.max_valence + 0.10
                        && used_val[b.j] + 1.0 <= sj.max_valence + 0.10
                    {
                        let d_base = pair_well_depth(&self.config.forces, si, sj)
                            * pair_lock_multiplier(&self.config.forces, si, sj);
                        let pi_gain = (bond_multiplicity_factor(2) - 1.0) * d_base * b.order;
                        let mut d_ang = 0.0;
                        if track_dbl_angle {
                            if dbl_count[b.i] == 0 {
                                d_ang += atom_angle_energy_raw(&self.config, &self.particles, &self.adj_scratch, b.i, true)
                                    - atom_angle_energy_raw(&self.config, &self.particles, &self.adj_scratch, b.i, false);
                            }
                            if dbl_count[b.j] == 0 {
                                d_ang += atom_angle_energy_raw(&self.config, &self.particles, &self.adj_scratch, b.j, true)
                                    - atom_angle_energy_raw(&self.config, &self.particles, &self.adj_scratch, b.j, false);
                            }
                            if !is_2d {
                                d_ang += double_bond_torsion_energy_raw(&self.adj_scratch, b.i, b.j, DOUBLE_BOND_TORSION_K);
                            }
                        }
                        if lb.stored + pi_gain >= d_ang {
                            let new_stored = lb.stored + pi_gain - d_ang;
                            self.energy.bond -= pi_gain;
                            self.energy.angle += d_ang;
                            self.locked_bonds.insert(
                                key,
                                LockedBond {
                                    stored: new_stored,
                                    multiplicity: 2,
                                },
                            );
                            dbl_count[b.i] += 1;
                            dbl_count[b.j] += 1;
                            used_val[b.i] += b.order;
                            used_val[b.j] += b.order;
                            b.multiplicity = 2;
                            b.stored_energy = new_stored;
                            changed = true;
                        }
                    }
                }
                continue;
            }
            if b.order < 0.78 {
                continue;
            }

            let ci = used_val[b.i];
            let cj = used_val[b.j];
            let vi = si.max_valence;
            let vj = sj.max_valence;
            if ci > vi + 0.10 || cj > vj + 0.10 {
                continue;
            }

            let r = b.delta.norm();
            if r < 1e-10 {
                continue;
            }
            let mi = self.particles[b.i].mass;
            let mj = self.particles[b.j].mass;
            let mu = (mi * mj) / (mi + mj);

            // Damp the FULL relative velocity vector (radial + tangential) so off-center
            // glancing H+O collisions stick instead of slingshotting around at high speed!
            // Linear momentum is still 100% conserved (`-(mu/mi)*dv + (mu/mj)*dv = 0`).
            let v_rel = self.particles[b.i].vel - self.particles[b.j].vel;
            let v_rel_sq = v_rel.norm_sq();
            let e_rel = 0.5 * mu * v_rel_sq;

            let d_ij = pair_well_depth(&self.config.forces, si, sj);
            let lock_mult = pair_lock_multiplier(&self.config.forces, si, sj);
            let want_absorbed = e_rel * (1.0 - alpha * alpha);
            let absorbed = if v_rel_sq > 1e-12 {
                want_absorbed.min(d_ij)
            } else {
                0.0
            };
            let latch_energy = (lock_mult - 1.0) * d_ij * b.order;
            let total_stored = absorbed + latch_energy;

            if total_stored > 1e-12 {
                if absorbed > 1e-12 {
                    let remaining_e = (e_rel - absorbed).max(0.0);
                    let v_scale = (remaining_e / e_rel).sqrt();
                    let dv_remove = v_rel * (1.0 - v_scale);

                    self.particles[b.i].vel -= dv_remove * (mu / mi);
                    self.particles[b.j].vel += dv_remove * (mu / mj);
                    if is_2d {
                        self.particles[b.i].vel.zero_z();
                        self.particles[b.j].vel.zero_z();
                    }
                }
                self.energy.bond -= latch_energy;
                self.locked_bonds.insert(
                    key,
                    LockedBond {
                        stored: total_stored,
                        multiplicity: 1,
                    },
                );
                self.bonds_snapped += 1;
                b.locked = true;
                b.multiplicity = 1;
                b.stored_energy = total_stored;
                changed = true;
            }
        }

        // 1b. If an incoming atom (e.g. H) pushes a double-bonded atom past max_valence,
        //     preferentially open the π-bond (2 -> 1) so forming C-H beats keeping C=C!
        //     Use only locked bonds + strong approaching bonds (bo >= 0.65) so distant
        //     1,3 ring neighbors (e.g. inside benzene at bo ~ 0.15-0.25) never falsely
        //     trigger π-bond opening.
        if self.config.forces.enable_double_bonds {
            let mut strong_val = vec![0.0_f64; n];
            for b in &self.bonds {
                let key = if b.i < b.j { (b.i, b.j) } else { (b.j, b.i) };
                if let Some(&lb) = self.locked_bonds.get(&key) {
                    let m = lb.multiplicity as f64;
                    strong_val[b.i] += b.order * m;
                    strong_val[b.j] += b.order * m;
                } else if b.order >= 0.65 {
                    strong_val[b.i] += b.order;
                    strong_val[b.j] += b.order;
                }
            }
            self.to_downgrade_scratch.clear();
            for (&(i, j), &lb) in &self.locked_bonds {
                if lb.multiplicity < 2 {
                    continue;
                }
                let si = &self.config.species[self.particles[i].species_idx];
                let sj = &self.config.species[self.particles[j].species_idx];
                let over_i = strong_val[i] > si.max_valence + 0.25;
                let over_j = strong_val[j] > sj.max_valence + 0.25;
                if over_i || over_j {
                    let mut delta = self.particles[i].pos - self.particles[j].pos;
                    if is_periodic {
                        delta.x = min_image(delta.x, box_size[0]);
                        delta.y = min_image(delta.y, box_size[1]);
                        if !is_2d {
                            delta.z = min_image(delta.z, box_size[2]);
                        }
                    }
                    if is_2d {
                        delta.zero_z();
                    }
                    let (bo, _) = bond_order(delta.norm(), pair_repulsion_sigma(&self.config.forces, si, sj), self.config.forces.bond_outer);
                    let d_base = pair_well_depth(&self.config.forces, si, sj)
                        * pair_lock_multiplier(&self.config.forces, si, sj);
                    let pi_cost = (bond_multiplicity_factor(2) - 1.0) * d_base * bo;
                    self.to_downgrade_scratch.push(((i, j), pi_cost));
                }
            }
            for idx in 0..self.to_downgrade_scratch.len() {
                let (key, pi_cost) = self.to_downgrade_scratch[idx];
                let (i, j) = key;
                let mut d_ang = 0.0;
                if track_dbl_angle {
                    if dbl_count[i] == 1 {
                        d_ang += atom_angle_energy_raw(&self.config, &self.particles, &self.adj_scratch, i, false)
                            - atom_angle_energy_raw(&self.config, &self.particles, &self.adj_scratch, i, true);
                    }
                    if dbl_count[j] == 1 {
                        d_ang += atom_angle_energy_raw(&self.config, &self.particles, &self.adj_scratch, j, false)
                            - atom_angle_energy_raw(&self.config, &self.particles, &self.adj_scratch, j, true);
                    }
                    if !is_2d {
                        d_ang -= double_bond_torsion_energy_raw(&self.adj_scratch, i, j, DOUBLE_BOND_TORSION_K);
                    }
                }
                let total_cost = pi_cost + d_ang;
                if let Some(lb) = self.locked_bonds.get_mut(&key) {
                    if lb.multiplicity >= 2 && lb.stored >= total_cost {
                        lb.multiplicity = 1;
                        lb.stored -= total_cost;
                        self.energy.bond += pi_cost;
                        self.energy.angle += d_ang;
                        dbl_count[i] = dbl_count[i].saturating_sub(1);
                        dbl_count[j] = dbl_count[j].saturating_sub(1);
                        changed = true;
                    }
                }
            }
        }

        // 2. Release locked bonds that stretched back past the break threshold (bo <= 0.20).
        self.to_release_scratch.clear();
        for (&(i, j), &lb) in &self.locked_bonds {
            let mut delta = self.particles[i].pos - self.particles[j].pos;
            if is_periodic {
                delta.x = min_image(delta.x, box_size[0]);
                delta.y = min_image(delta.y, box_size[1]);
                if !is_2d {
                    delta.z = min_image(delta.z, box_size[2]);
                }
            }
            if is_2d {
                delta.zero_z();
            }
            let r = delta.norm();
            let si = &self.config.species[self.particles[i].species_idx];
            let sj = &self.config.species[self.particles[j].species_idx];
            let sigma = pair_repulsion_sigma(&self.config.forces, si, sj);
            let (bo, _) = bond_order(r, sigma, self.config.forces.bond_outer);
            if bo <= 0.20 {
                let d_ij = pair_well_depth(&self.config.forces, si, sj);
                let lock_mult = pair_lock_multiplier(&self.config.forces, si, sj)
                    * bond_multiplicity_factor(lb.multiplicity);
                let pe_jump = (lock_mult - 1.0) * d_ij * bo;
                self.to_release_scratch.push(((i, j), delta, r, lb.stored, pe_jump));
            }
        }

        for idx in 0..self.to_release_scratch.len() {
            let (key, delta, r, stored, pe_jump) = self.to_release_scratch[idx];
            let (i, j) = key;
            let removed = self.locked_bonds.remove(&key);
            self.bonds_broken += 1;
            changed = true;
            let mut d_ang = 0.0;
            if track_dbl_angle && removed.is_some_and(|lb| lb.multiplicity >= 2) {
                if dbl_count[i] == 1 {
                    d_ang += atom_angle_energy_raw(&self.config, &self.particles, &self.adj_scratch, i, false)
                        - atom_angle_energy_raw(&self.config, &self.particles, &self.adj_scratch, i, true);
                }
                if dbl_count[j] == 1 {
                    d_ang += atom_angle_energy_raw(&self.config, &self.particles, &self.adj_scratch, j, false)
                        - atom_angle_energy_raw(&self.config, &self.particles, &self.adj_scratch, j, true);
                }
                if !is_2d {
                    d_ang -= double_bond_torsion_energy_raw(&self.adj_scratch, i, j, DOUBLE_BOND_TORSION_K);
                }
                dbl_count[i] = dbl_count[i].saturating_sub(1);
                dbl_count[j] = dbl_count[j].saturating_sub(1);
            }
            // Potential energy steps up by +pe_jump (+d_ang if a double bond relaxes sp2->sp3);
            // release the exact remaining stored energy into separating kinetic energy.
            self.energy.bond += pe_jump;
            self.energy.angle += d_ang;
            let release_ke = (stored - pe_jump - d_ang).max(0.0);
            self.energy_released_total += release_ke;
            if release_ke <= 1e-12 || r <= 1e-10 {
                continue;
            }
            let n_hat = delta * (1.0 / r);
            let mi = self.particles[i].mass;
            let mj = self.particles[j].mass;
            let mu = (mi * mj) / (mi + mj);

            let v_rel = self.particles[i].vel - self.particles[j].vel;
            let v_par = v_rel.dot(n_hat);
            // Solve 0.5*mu*(v_par + dv)^2 - 0.5*mu*v_par^2 = release_ke cleanly.
            let target_sign = if v_par >= 0.0 { 1.0 } else { -1.0 };
            let new_speed = (v_par * v_par + 2.0 * release_ke / mu).sqrt();
            let dv = target_sign * new_speed - v_par;

            self.particles[i].vel += n_hat * ((mu / mi) * dv);
            self.particles[j].vel -= n_hat * ((mu / mj) * dv);
            if is_2d {
                self.particles[i].vel.zero_z();
                self.particles[j].vel.zero_z();
            }
        }

        self.energy.internal = self.locked_bonds.values().map(|lb| lb.stored).sum();
        changed
    }

    fn release_all_locked_bonds(&mut self) {
        let keys: Vec<((usize, usize), LockedBond)> = self.locked_bonds.drain().collect();
        let is_2d = self.config.dimension == 2;
        let is_periodic = self.config.boundary == BoundaryMode::Periodic;
        let box_size = self.config.box_size;
        for ((i, j), lb) in keys {
            let mut delta = self.particles[i].pos - self.particles[j].pos;
            if is_periodic {
                delta.x = min_image(delta.x, box_size[0]);
                delta.y = min_image(delta.y, box_size[1]);
                if !is_2d {
                    delta.z = min_image(delta.z, box_size[2]);
                }
            }
            if is_2d {
                delta.zero_z();
            }
            let r = delta.norm();
            let si = &self.config.species[self.particles[i].species_idx];
            let sj = &self.config.species[self.particles[j].species_idx];
            let (bo, _) = bond_order(r, pair_repulsion_sigma(&self.config.forces, si, sj), self.config.forces.bond_outer);
            let lock_mult = pair_lock_multiplier(&self.config.forces, si, sj)
                * bond_multiplicity_factor(lb.multiplicity);
            let pe_jump = (lock_mult - 1.0) * pair_well_depth(&self.config.forces, si, sj) * bo;
            self.energy.bond += pe_jump;
            let release_ke = (lb.stored - pe_jump).max(0.0);
            if release_ke <= 1e-12 || r <= 1e-10 {
                continue;
            }
            let n_hat = delta * (1.0 / r);
            let mi = self.particles[i].mass;
            let mj = self.particles[j].mass;
            let mu = (mi * mj) / (mi + mj);
            let v_rel = self.particles[i].vel - self.particles[j].vel;
            let v_par = v_rel.dot(n_hat);
            let target_sign = if v_par >= 0.0 { 1.0 } else { -1.0 };
            let dv = target_sign * (v_par * v_par + 2.0 * release_ke / mu).sqrt() - v_par;
            self.particles[i].vel += n_hat * ((mu / mi) * dv);
            self.particles[j].vel -= n_hat * ((mu / mj) * dv);
        }
        self.energy.internal = 0.0;
    }

    /// Exact conservative force evaluation covering:
    /// 1. Short-range C^2 soft-sphere repulsion
    /// 2. Continuous bond-order covalent well (energy stored in bond)
    /// 3. Smooth valence over-coordination penalty (exact chain-rule force)
    /// 4. Dynamic electronegativity partial charges + softened Coulomb (exact chain-rule force)
    /// 5. Smooth wall repulsion (when boundary = SoftWalls)
    fn compute_forces(&mut self) {
        let n = self.particles.len();
        let is_2d = self.config.dimension == 2;
        let is_periodic = self.config.boundary == BoundaryMode::Periodic;
        let box_size = self.config.box_size;
        let forces = &self.config.forces;
        let species = &self.config.species;

        for p in &mut self.particles {
            p.acc = Vec3::ZERO;
            p.coordination = 0.0;
            p.charge = 0.0;
            p.elec_potential = 0.0;
        }
        self.bonds.clear();
        self.bond_pairs.clear();
        self.charged_scratch.clear();
        self.phi_scratch.clear();
        self.phi_scratch.resize(n, 0.0);

        let mut pe_rep = 0.0;
        let mut pe_bond = 0.0;
        let mut pe_val = 0.0;
        let mut pe_angle = 0.0;
        let mut pe_elec = 0.0;
        let mut pe_wall = 0.0;

        // Short-range search uses ONLY the tight bond/repulsion cutoff (~1.4), NOT elec_cutoff (6.5)!
        // Long-range electrostatics runs fused over the much smaller subset of charged atoms (q != 0).
        let sp_len = species.len();
        self.pair_stride = sp_len;
        self.pair_table.clear();
        self.pair_table.reserve(sp_len * sp_len);
        for si_idx in 0..sp_len {
            for sj_idx in 0..sp_len {
                self.pair_table.push(PairParams::from_config(&self.config, si_idx, sj_idx));
            }
        }
        let pair_table = &self.pair_table;
        let pair_stride = self.pair_stride;

        let bond_cut_max = 2.0 * self.config.max_radius() + forces.bond_outer;
        let bond_cut_max_sq = bond_cut_max * bond_cut_max;
        let do_bonds = forces.enable_bonds;
        let do_elec = forces.enable_electrostatics && forces.elec_strength != 0.0 && forces.charge_transfer != 0.0;
        let e_cut = forces.elec_cutoff;
        let e_cut_sq = e_cut * e_cut;
        let e_str = forces.elec_strength;
        let e_soft = forces.elec_softening;

        // Collect ONLY short-range candidate pairs using compact SoA pos_scratch + PairTable.
        let t_pair = self.profiler.start();
        self.pos_scratch.clear();
        self.sp_scratch.clear();
        for p in &self.particles {
            self.pos_scratch.push([p.pos.x, p.pos.y, p.pos.z]);
            self.sp_scratch.push(p.species_idx);
        }
        let pos_arr = &self.pos_scratch;
        let sp_arr = &self.sp_scratch;
        let bond_pairs = &mut self.bond_pairs;

        let est_cells = {
            let sc = bond_cut_max.max(0.5);
            let nx = (box_size[0] / sc).floor().max(1.0) as usize;
            let ny = (box_size[1] / sc).floor().max(1.0) as usize;
            let nz = if is_2d { 1 } else { (box_size[2] / sc).floor().max(1.0) as usize };
            nx * ny * nz
        };
        let use_cells = self.use_cell_list && n > 16 && est_cells > 27;
        if use_cells {
            self.cell_list
                .build(pos_arr, box_size, bond_cut_max, is_2d, is_periodic);
        }

        if !is_periodic && !is_2d {
            let mut visit_fast = |i: usize, j: usize| {
                let pi = pos_arr[i];
                let pj = pos_arr[j];
                let dx = pi[0] - pj[0];
                let dy = pi[1] - pj[1];
                let dz = pi[2] - pj[2];
                let r_sq = dx * dx + dy * dy + dz * dz;
                if r_sq >= bond_cut_max_sq || r_sq <= 1e-20 {
                    return;
                }
                let pp = pair_table[sp_arr[i] * pair_stride + sp_arr[j]];
                if r_sq >= pp.cut_sq {
                    return;
                }
                let r = r_sq.sqrt();
                let (bo, dbo_dr) = if do_bonds && pp.outer > 0.0 && r < pp.rep_sigma + pp.outer {
                    if r <= pp.rep_sigma {
                        (1.0, 0.0)
                    } else {
                        let t = (r - pp.rep_sigma) * pp.inv_outer;
                        let t2 = t * t;
                        let t3 = t2 * t;
                        (
                            1.0 - 10.0 * t3 + 15.0 * t3 * t - 6.0 * t3 * t2,
                            (-30.0 * t2 + 60.0 * t3 - 30.0 * t3 * t) * pp.inv_outer,
                        )
                    }
                } else {
                    (0.0, 0.0)
                };
                if r < pp.rep_sigma || bo > 0.0 {
                    bond_pairs.push(BondPairCache {
                        i,
                        j,
                        r,
                        delta: Vec3::new(dx, dy, dz),
                        bo,
                        dbo_dr,
                    });
                }
            };
            if use_cells {
                self.cell_list.for_each_pair(&mut visit_fast);
            } else {
                for i in 0..n {
                    for j in (i + 1)..n {
                        visit_fast(i, j);
                    }
                }
            }
        } else {
            let mut visit_gen = |i: usize, j: usize| {
                let pi = pos_arr[i];
                let pj = pos_arr[j];
                let mut dx = pi[0] - pj[0];
                let mut dy = pi[1] - pj[1];
                let mut dz = if is_2d { 0.0 } else { pi[2] - pj[2] };
                if is_periodic {
                    dx = min_image(dx, box_size[0]);
                    dy = min_image(dy, box_size[1]);
                    if !is_2d {
                        dz = min_image(dz, box_size[2]);
                    }
                }
                let r_sq = dx * dx + dy * dy + dz * dz;
                if r_sq >= bond_cut_max_sq || r_sq <= 1e-20 {
                    return;
                }
                let pp = pair_table[sp_arr[i] * pair_stride + sp_arr[j]];
                if r_sq >= pp.cut_sq {
                    return;
                }
                let r = r_sq.sqrt();
                let (bo, dbo_dr) = if do_bonds {
                    bond_order(r, pp.rep_sigma, pp.outer)
                } else {
                    (0.0, 0.0)
                };
                if r < pp.rep_sigma || bo > 0.0 {
                    bond_pairs.push(BondPairCache {
                        i,
                        j,
                        r,
                        delta: Vec3::new(dx, dy, dz),
                        bo,
                        dbo_dr,
                    });
                }
            };
            if use_cells {
                self.cell_list.for_each_pair(&mut visit_gen);
            } else {
                for i in 0..n {
                    for j in (i + 1)..n {
                        visit_gen(i, j);
                    }
                }
            }
        }
        SimProfiler::stop(t_pair, &mut self.profiler.pair_search_ns);

        // PASS 1: accumulate continuous coordination C_i (bo only, smooth across 1<->2 transitions)
        // and dynamic bond-induced partial charges q_i.
        let t_p1 = self.profiler.start();
        if do_bonds {
            for pc in &self.bond_pairs {
                if pc.bo <= 0.0 {
                    continue;
                }
                self.particles[pc.i].coordination += pc.bo;
                self.particles[pc.j].coordination += pc.bo;

                if do_elec {
                    let chi_i = species[self.particles[pc.i].species_idx].electronegativity;
                    let chi_j = species[self.particles[pc.j].species_idx].electronegativity;
                    let dq = forces.charge_transfer * (chi_j - chi_i) * pc.bo;
                    self.particles[pc.i].charge += dq;
                    self.particles[pc.j].charge -= dq;
                }
            }
        }
        SimProfiler::stop(t_p1, &mut self.profiler.pass1_ns);

        // Compute smooth-exclusive valence barrier energy and derivative phi_i = dV_val/dC_i.
        let t_val = self.profiler.start();
        if do_bonds && forces.valence_stiffness > 0.0 {
            let k_val = forces.valence_stiffness;
            let w_val = forces.valence_softness;
            for (i, p) in self.particles.iter().enumerate() {
                let max_v = species[p.species_idx].max_valence;
                let (e_val, phi) = valence_barrier(p.coordination, max_v, k_val, w_val);
                pe_val += e_val;
                self.phi_scratch[i] = phi;
            }
        }
        SimProfiler::stop(t_val, &mut self.profiler.valence_ns);

        // PASS 2 (FUSED, SoA): accumulate electrostatic potential psi_i, pe_elec, AND direct
        // Coulomb force strictly over charged atoms (q_i != 0) in a contiguous flat buffer
        // with boundary/dimension branches hoisted out of the inner pair loop.
        let t_el = self.profiler.start();
        if do_elec {
            self.charged_scratch.clear();
            self.charged_data.clear();
            for (i, p) in self.particles.iter().enumerate() {
                if p.charge != 0.0 {
                    self.charged_scratch.push(i);
                    self.charged_data
                        .push([p.pos.x, p.pos.y, p.pos.z, p.charge, 1.0 / p.mass]);
                }
            }
            let c_len = self.charged_scratch.len();
            self.charged_psi.clear();
            self.charged_psi.resize(c_len, 0.0);
            self.charged_acc.clear();
            self.charged_acc.resize(c_len, [0.0; 3]);

            let inv_e_cut = 1.0 / e_cut;
            let inv_e_cut_sq = inv_e_cut * inv_e_cut;
            let soft_sq = e_soft * e_soft;
            let data = &self.charged_data;
            let psi = &mut self.charged_psi;
            let acc = &mut self.charged_acc;

            if !is_periodic && !is_2d {
                for a in 0..c_len {
                    let da = data[a];
                    let (ax, ay, az, qi, inv_mi) = (da[0], da[1], da[2], da[3], da[4]);
                    let qie = qi * e_str;
                    let mut psi_a = psi[a];
                    let mut fx_sum = 0.0;
                    let mut fy_sum = 0.0;
                    let mut fz_sum = 0.0;
                    let mut pe_a = 0.0;
                    for b in (a + 1)..c_len {
                        let db = data[b];
                        let dx = ax - db[0];
                        let dy = ay - db[1];
                        let dz = az - db[2];
                        let r_sq = dx * dx + dy * dy + dz * dz;
                        if r_sq >= e_cut_sq || r_sq <= 1e-20 {
                            continue;
                        }
                        let r = r_sq.sqrt();
                        let t = r * inv_e_cut;
                        let omt = 1.0 - t;
                        let t2 = t * t;
                        let sw = 1.0 - t2 * t * (10.0 + t * (6.0 * t - 15.0));
                        // Algebraic cancellation of r: (dS/dt / r_c) / r = -30 * t * (1-t)^2 / r_c^2
                        let dsw_dr_over_r = -30.0 * t * omt * omt * inv_e_cut_sq;
                        let denom_sq = r_sq + soft_sq;
                        let inv_denom_sq = denom_sq.recip();
                        let inv_denom = inv_denom_sq.sqrt();
                        let sw_inv_d = sw * inv_denom;
                        let qj = db[3];
                        let qq_e = qie * qj;
                        pe_a += qq_e * sw_inv_d;
                        let g_elec = e_str * sw_inv_d;
                        psi_a += qj * g_elec;
                        psi[b] += qi * g_elec;
                        let s = -qq_e * inv_denom * (dsw_dr_over_r - sw * inv_denom_sq);
                        let fx = dx * s;
                        let fy = dy * s;
                        let fz = dz * s;
                        fx_sum += fx;
                        fy_sum += fy;
                        fz_sum += fz;
                        let inv_mj = db[4];
                        acc[b][0] -= fx * inv_mj;
                        acc[b][1] -= fy * inv_mj;
                        acc[b][2] -= fz * inv_mj;
                    }
                    pe_elec += pe_a;
                    psi[a] = psi_a;
                    acc[a][0] += fx_sum * inv_mi;
                    acc[a][1] += fy_sum * inv_mi;
                    acc[a][2] += fz_sum * inv_mi;
                }
            } else {
                for a in 0..c_len {
                    let da = data[a];
                    let (ax, ay, az, qi, inv_mi) = (da[0], da[1], da[2], da[3], da[4]);
                    let mut psi_a = psi[a];
                    let mut fx_a = acc[a][0];
                    let mut fy_a = acc[a][1];
                    let mut fz_a = acc[a][2];
                    for b in (a + 1)..c_len {
                        let db = data[b];
                        let mut dx = ax - db[0];
                        let mut dy = ay - db[1];
                        let mut dz = if is_2d { 0.0 } else { az - db[2] };
                        if is_periodic {
                            dx = min_image(dx, box_size[0]);
                            dy = min_image(dy, box_size[1]);
                            if !is_2d {
                                dz = min_image(dz, box_size[2]);
                            }
                        }
                        let r_sq = dx * dx + dy * dy + dz * dz;
                        if r_sq >= e_cut_sq || r_sq <= 1e-20 {
                            continue;
                        }
                        let r = r_sq.sqrt();
                        let (g_elec, dg_dr) = elec_kernel(r, e_str, e_soft, e_cut);
                        if g_elec == 0.0 {
                            continue;
                        }
                        let qj = db[3];
                        let qq = qi * qj;
                        pe_elec += qq * g_elec;
                        psi_a += qj * g_elec;
                        psi[b] += qi * g_elec;
                        let s = -(qq * dg_dr) / r;
                        let fx = dx * s;
                        let fy = dy * s;
                        let fz = dz * s;
                        fx_a += fx * inv_mi;
                        fy_a += fy * inv_mi;
                        fz_a += fz * inv_mi;
                        let inv_mj = db[4];
                        acc[b][0] -= fx * inv_mj;
                        acc[b][1] -= fy * inv_mj;
                        acc[b][2] -= fz * inv_mj;
                    }
                    psi[a] = psi_a;
                    acc[a] = [fx_a, fy_a, fz_a];
                }
            }

            for (idx, &pi) in self.charged_scratch.iter().enumerate() {
                let p = &mut self.particles[pi];
                p.elec_potential += self.charged_psi[idx];
                p.acc.x += self.charged_acc[idx][0];
                p.acc.y += self.charged_acc[idx][1];
                p.acc.z += self.charged_acc[idx][2];
            }
        }
        SimProfiler::stop(t_el, &mut self.profiler.elec_ns);

        // PASS 3: exact short-range pairwise forces (repulsion + covalent bond + valence + charge chain rule).
        let t_f = self.profiler.start();
        if do_bonds && forces.enable_angles {
            for (i, list) in self.adj_scratch.iter_mut().enumerate() {
                if species[self.particles[i].species_idx].angle_stiffness > 0.0 && !list.is_empty() {
                    list.clear();
                }
            }
        }
        for pc in &self.bond_pairs {
            let si_idx = self.particles[pc.i].species_idx;
            let sj_idx = self.particles[pc.j].species_idx;
            let si = &species[si_idx];
            let sj = &species[sj_idx];
            let pp = pair_table[si_idx * pair_stride + sj_idx];
            let mut dv_dr = 0.0;

            // (1) Merged-core repulsion (pulls bondable atoms closer so nothing passes between them)
            if pc.r < pp.rep_sigma {
                let (v_rep, d_rep) = soft_repulsion_scalar(pc.r, forces.repulsion_epsilon, pp.rep_sigma);
                pe_rep += v_rep;
                dv_dr += d_rep;
            }

            // (2) Covalent bond-order well (deepened by bond_lock_mult and double-bond π factor)
            if do_bonds && pc.bo > 0.0 {
                let key = if pc.i < pc.j { (pc.i, pc.j) } else { (pc.j, pc.i) };
                let lb = self.locked_bonds.get(&key).copied();
                let is_locked = lb.is_some();
                let mult_u8 = lb.map_or(1, |x| x.multiplicity);
                let lock_mult = if is_locked {
                    pp.lock_mult * bond_multiplicity_factor(mult_u8)
                } else {
                    1.0
                };
                let d_ij = pp.d_ij * lock_mult;
                let v_bond = -d_ij * pc.bo;
                pe_bond += v_bond;
                dv_dr += -d_ij * pc.dbo_dr;

                // (3) Valence over-coordination chain rule (matches smooth PASS 1 coordination)
                if pc.dbo_dr != 0.0 {
                    dv_dr += (self.phi_scratch[pc.i] + self.phi_scratch[pc.j]) * pc.dbo_dr;
                }

                if forces.enable_angles && pc.bo > 0.0 {
                    if si.angle_stiffness > 0.0 {
                        self.adj_scratch[pc.i].push((pc.j, pc.delta * -1.0, pc.r, pc.bo, pc.dbo_dr));
                    }
                    if sj.angle_stiffness > 0.0 {
                        self.adj_scratch[pc.j].push((pc.i, pc.delta, pc.r, pc.bo, pc.dbo_dr));
                    }
                }

                if pc.bo > 0.12 {
                    let stored_energy = lb.map_or(0.0, |x| x.stored);
                    self.bonds.push(ActiveBond {
                        i: pc.i,
                        j: pc.j,
                        distance: pc.r,
                        order: pc.bo,
                        multiplicity: mult_u8,
                        bond_energy: v_bond,
                        stored_energy,
                        locked: is_locked,
                        delta: pc.delta,
                    });
                }

                // Exact charge-redistribution chain rule
                if do_elec && pc.dbo_dr != 0.0 {
                    let psi_i = self.particles[pc.i].elec_potential;
                    let psi_j = self.particles[pc.j].elec_potential;
                    dv_dr += (psi_i - psi_j) * pp.dq_dbo * pc.dbo_dr;
                }
            }

            if dv_dr != 0.0 {
                let force = pc.delta * (-dv_dr / pc.r);
                let inv_mi = 1.0 / self.particles[pc.i].mass;
                let inv_mj = 1.0 / self.particles[pc.j].mass;
                self.particles[pc.i].acc += force * inv_mi;
                self.particles[pc.j].acc -= force * inv_mj;
            }
        }
        SimProfiler::stop(t_f, &mut self.profiler.forces_ns);

        // PASS 4: Per-element angular springs (O~104.5°, N~107°, C sp3~109.5°, C/N sp2~120° when double-bonded).
        let t_ang = self.profiler.start();
        if forces.enable_bonds && forces.enable_angles {
            let mut has_double = vec![false; n];
            if forces.enable_double_bonds {
                for (&(i, j), &lb) in &self.locked_bonds {
                    if lb.multiplicity >= 2 {
                        has_double[i] = true;
                        has_double[j] = true;
                    }
                }
            }
            for j in 0..n {
                let sp = &species[self.particles[j].species_idx];
                if sp.angle_stiffness <= 0.0 {
                    continue;
                }
                let nbs = &self.adj_scratch[j];
                if nbs.len() < 2 {
                    continue;
                }
                let (target_deg, k_theta) = if has_double[j] && sp.allow_double_bond {
                    (120.0_f64, sp.angle_stiffness.max(14.0))
                } else {
                    (sp.preferred_angle_deg, sp.angle_stiffness)
                };
                let cos_target = target_deg.to_radians().cos();
                let inv_mj = 1.0 / self.particles[j].mass;
                for a_idx in 0..nbs.len() {
                    let (i, r_i, len_i, b_i, db_i) = nbs[a_idx];
                    for b_idx in (a_idx + 1)..nbs.len() {
                        let (k, r_k, len_k, b_k, db_k) = nbs[b_idx];
                        let (e_a, f_i, f_k) = angular_spring_triplet(
                            r_i, len_i, b_i, db_i, r_k, len_k, b_k, db_k, k_theta, cos_target,
                        );
                        if e_a != 0.0 || f_i.norm_sq() > 0.0 || f_k.norm_sq() > 0.0 {
                            pe_angle += e_a;
                            let inv_mi = 1.0 / self.particles[i].mass;
                            let inv_mk = 1.0 / self.particles[k].mass;
                            self.particles[i].acc += f_i * inv_mi;
                            self.particles[k].acc += f_k * inv_mk;
                            self.particles[j].acc -= (f_i + f_k) * inv_mj;
                        }
                    }
                }
            }

            // 4-body planarity / torsion lock on locked double bonds (`multiplicity >= 2`) in 3D:
            // keeps C=C / aromatic rings rigidly planar while leaving single bonds free to rotate.
            if !is_2d && forces.enable_double_bonds {
                for (&(j, k), &lb) in &self.locked_bonds {
                    if lb.multiplicity < 2 {
                        continue;
                    }
                    let nbs_j = &self.adj_scratch[j];
                    let nbs_k = &self.adj_scratch[k];
                    if nbs_j.len() < 2 || nbs_k.len() < 2 {
                        continue;
                    }
                    let Some(&(_, r_jk, len_jk, b_jk, db_jk)) = nbs_j.iter().find(|x| x.0 == k) else {
                        continue;
                    };
                    let inv_mj = 1.0 / self.particles[j].mass;
                    let inv_mk = 1.0 / self.particles[k].mass;
                    for &(i, r_ji, len_ji, b_ji, db_ji) in nbs_j {
                        if i == k {
                            continue;
                        }
                        let inv_mi = 1.0 / self.particles[i].mass;
                        for &(l, r_kl, len_kl, b_kl, db_kl) in nbs_k {
                            if l == j || l == i {
                                continue;
                            }
                            let (e_t, f_i, f_j, f_k, f_l) = dihedral_planarity_quad(
                                r_ji, len_ji, b_ji, db_ji,
                                r_jk, len_jk, b_jk, db_jk,
                                r_kl, len_kl, b_kl, db_kl,
                                DOUBLE_BOND_TORSION_K,
                            );
                            if e_t != 0.0 || f_i.norm_sq() > 0.0 || f_l.norm_sq() > 0.0 {
                                pe_angle += e_t;
                                let inv_ml = 1.0 / self.particles[l].mass;
                                self.particles[i].acc += f_i * inv_mi;
                                self.particles[j].acc += f_j * inv_mj;
                                self.particles[k].acc += f_k * inv_mk;
                                self.particles[l].acc += f_l * inv_ml;
                            }
                        }
                    }
                }
            }
        }
        SimProfiler::stop(t_ang, &mut self.profiler.angles_ns);

        // Smooth wall repulsion
        let t_w = self.profiler.start();
        let mut pe_grav = 0.0;
        let grav = if !is_periodic { forces.gravity } else { 0.0 };
        if !is_periodic {
            let weps = self.config.wall.epsilon;
            let wrc = self.config.wall.cutoff;
            for p in &mut self.particles {
                let inv_m = 1.0 / p.mass;

                let (pe_x0, fx0) = soft_wall_1d(p.pos.x, weps, wrc);
                let (pe_x1, fx1) = soft_wall_1d(box_size[0] - p.pos.x, weps, wrc);
                p.acc.x += (fx0 - fx1) * inv_m;
                pe_wall += pe_x0 + pe_x1;

                let (pe_y0, fy0) = soft_wall_1d(p.pos.y, weps, wrc);
                let (pe_y1, fy1) = soft_wall_1d(box_size[1] - p.pos.y, weps, wrc);
                p.acc.y += (fy0 - fy1) * inv_m;
                pe_wall += pe_y0 + pe_y1;

                if grav != 0.0 {
                    p.acc.y -= grav;
                    pe_grav += p.mass * grav * p.pos.y;
                }

                if !is_2d {
                    let (pe_z0, fz0) = soft_wall_1d(p.pos.z, weps, wrc);
                    let (pe_z1, fz1) = soft_wall_1d(box_size[2] - p.pos.z, weps, wrc);
                    p.acc.z += (fz0 - fz1) * inv_m;
                    pe_wall += pe_z0 + pe_z1;
                }
            }
        }
        SimProfiler::stop(t_w, &mut self.profiler.walls_ns);

        self.energy = EnergyBreakdown {
            kinetic: self.kinetic_energy(),
            repulsion: pe_rep,
            bond: pe_bond,
            valence: pe_val,
            angle: pe_angle,
            electrostatic: pe_elec,
            wall: pe_wall,
            gravity: pe_grav,
            internal: self.locked_bonds.values().map(|lb| lb.stored).sum(),
        };
    }

    pub fn kinetic_energy(&self) -> f64 {
        self.particles
            .iter()
            .map(|p| 0.5 * p.mass * p.vel.norm_sq())
            .sum()
    }

    pub fn total_momentum(&self) -> Vec3 {
        let mut p_tot = Vec3::ZERO;
        for p in &self.particles {
            p_tot += p.vel * p.mass;
        }
        p_tot
    }

    pub fn species_counts(&self) -> Vec<usize> {
        let mut counts = vec![0usize; self.config.species.len()];
        for p in &self.particles {
            counts[p.species_idx] += 1;
        }
        counts
    }

    pub fn molecule_census(&mut self) -> MoleculeCensus {
        let t_c = self.profiler.start();
        let species_ids: Vec<usize> = self.particles.iter().map(|p| p.species_idx).collect();
        let mut edges = Vec::with_capacity(self.bonds.len());
        let mut orders = Vec::with_capacity(self.bonds.len());
        for b in &self.bonds {
            if b.order >= 0.30 {
                edges.push((b.i, b.j));
                orders.push(b.multiplicity);
            }
        }
        let census = compute_census_with_orders(
            self.particles.len(),
            &species_ids,
            &self.config.species,
            &edges,
            &orders,
            &mut self.uf,
        );
        SimProfiler::stop(t_c, &mut self.profiler.census_ns);
        census
    }

    pub fn diagnostics(&mut self) -> Diagnostics {
        self.energy.kinetic = self.kinetic_energy();
        let total = self.energy.total();
        let drift_rel = (total - self.initial_energy) / self.energy_scale;
        let momentum = self.total_momentum();
        let momentum_drift = (momentum - self.initial_momentum).norm();
        let max_speed = self
            .particles
            .iter()
            .map(|p| p.vel.norm())
            .fold(0.0_f64, f64::max);
        let bond_count = self.bonds.iter().filter(|b| b.order >= 0.30).count();
        let double_bond_count = self
            .bonds
            .iter()
            .filter(|b| b.order >= 0.30 && b.multiplicity >= 2)
            .count();
        let locked_bond_count = self.locked_bonds.len();
        let molecules = self.molecule_census();

        Diagnostics {
            step: self.step_count,
            time: self.time,
            energy: self.energy,
            initial_energy: self.initial_energy,
            energy_drift_rel: drift_rel,
            momentum,
            initial_momentum: self.initial_momentum,
            momentum_drift,
            max_speed,
            bond_count,
            double_bond_count,
            locked_bond_count,
            bonds_snapped: self.bonds_snapped,
            bonds_broken: self.bonds_broken,
            energy_released_total: self.energy_released_total,
            quantum_swaps: self.quantum_swaps,
            quantum_uphill_swaps: self.quantum_uphill_swaps,
            molecules,
        }
    }

    /// Returns the total potential energy alone (handy for numerical gradient tests).
    pub fn potential_energy(&mut self) -> f64 {
        self.compute_forces();
        self.energy.repulsion
            + self.energy.bond
            + self.energy.valence
            + self.energy.angle
            + self.energy.electrostatic
            + self.energy.wall
    }
}

fn spawn_particles(config: &SimConfig, rng: &mut Rng) -> (Vec<Particle>, Vec<(usize, usize, u8)>) {
    let mut particles = Vec::with_capacity(config.total_particles() + config.total_template_atoms());
    let mut spawned_bonds: Vec<(usize, usize, u8)> = Vec::new();
    let mut occupied: Vec<(Vec3, f64)> = Vec::new();

    let is_2d = config.dimension == 2;
    let max_r = config.max_radius();
    let margin = if config.boundary == BoundaryMode::SoftWalls {
        config.wall.cutoff + 1.2 * max_r
    } else {
        1.1 * max_r
    };

    let min_x = margin;
    let max_x = (config.box_size[0] - margin).max(min_x + 0.2);
    let min_y = margin;
    let max_y = (config.box_size[1] - margin).max(min_y + 0.2);
    let min_z = margin;
    let max_z = (config.box_size[2] - margin).max(min_z + 0.2);

    let is_periodic = config.boundary == BoundaryMode::Periodic;
    let wall_pad = if config.boundary == BoundaryMode::SoftWalls {
        config.wall.cutoff + 0.15
    } else {
        0.15
    };
    let rotate_atom = |x0: f64, y0: f64, z0: f64, cy: f64, sy: f64, cp: f64, sin_p: f64| -> Vec3 {
        let x1 = x0 * cy - y0 * sy;
        let y1 = x0 * sy + y0 * cy;
        if is_2d {
            Vec3::new(x1, y1, 0.0)
        } else {
            let y2 = y1 * cp - z0 * sin_p;
            let z2 = y1 * sin_p + z0 * cp;
            Vec3::new(x1, y2, z2)
        }
    };
    let min_atom_clearance = |center: Vec3, offs: &[(Vec3, f64)], existing: &[Particle]| -> f64 {
        let mut worst = f64::INFINITY;
        for &(off, ra) in offs {
            let ax = center.x + off.x;
            let ay = center.y + off.y;
            let az = if is_2d { 0.0 } else { center.z + off.z };
            for p in existing {
                let mut dx = ax - p.pos.x;
                let mut dy = ay - p.pos.y;
                let mut dz = if is_2d { 0.0 } else { az - p.pos.z };
                if is_periodic {
                    dx = min_image(dx, config.box_size[0]);
                    dy = min_image(dy, config.box_size[1]);
                    if !is_2d {
                        dz = min_image(dz, config.box_size[2]);
                    }
                }
                let d = (dx * dx + dy * dy + dz * dz).sqrt();
                let clr = d - (ra + p.radius);
                if clr < worst {
                    worst = clr;
                }
            }
        }
        worst
    };

    // 1. Spawn pre-built intact molecules first with random rigid orientation and non-overlapping atoms.
    for m in &config.molecules {
        if m.count == 0 {
            continue;
        }
        let Some(tpl) = crate::templates::find_molecule_template(&m.template_id) else {
            continue;
        };
        let mol_r = tpl
            .atoms
            .iter()
            .map(|a| {
                let d = (a.pos3d[0] * a.pos3d[0] + a.pos3d[1] * a.pos3d[1] + a.pos3d[2] * a.pos3d[2]).sqrt();
                let r = config
                    .species
                    .iter()
                    .find(|s| s.symbol == a.symbol)
                    .map_or(0.5, |s| s.radius);
                d + r
            })
            .fold(0.7_f64, f64::max);

        for _ in 0..m.count {
            let sample_pose = |rng: &mut Rng| -> (f64, f64, Vec<(Vec3, f64)>, f64, f64, f64, f64, f64, f64) {
                let yaw = rng.range(0.0, std::f64::consts::TAU);
                let pitch = if is_2d { 0.0 } else { rng.range(-1.2, 1.2) };
                let (cy, sy) = (yaw.cos(), yaw.sin());
                let (cp, sin_p) = (pitch.cos(), pitch.sin());
                let mut offs = Vec::with_capacity(tpl.atoms.len());
                let (mut min_ox, mut max_ox) = (f64::INFINITY, f64::NEG_INFINITY);
                let (mut min_oy, mut max_oy) = (f64::INFINITY, f64::NEG_INFINITY);
                let (mut min_oz, mut max_oz) = (f64::INFINITY, f64::NEG_INFINITY);
                for a in &tpl.atoms {
                    let r = config
                        .species
                        .iter()
                        .find(|s| s.symbol == a.symbol)
                        .map_or(0.5, |s| s.radius);
                    let off = rotate_atom(
                        a.pos3d[0],
                        a.pos3d[1],
                        if is_2d { 0.0 } else { a.pos3d[2] },
                        cy,
                        sy,
                        cp,
                        sin_p,
                    );
                    min_ox = min_ox.min(off.x - r);
                    max_ox = max_ox.max(off.x + r);
                    min_oy = min_oy.min(off.y - r);
                    max_oy = max_oy.max(off.y + r);
                    min_oz = min_oz.min(off.z - r);
                    max_oz = max_oz.max(off.z + r);
                    offs.push((off, r));
                }
                let lo_x = (wall_pad - min_ox).min(0.5 * config.box_size[0] - 0.1);
                let hi_x = (config.box_size[0] - wall_pad - max_ox).max(lo_x + 0.05);
                let lo_y = (wall_pad - min_oy).min(0.5 * config.box_size[1] - 0.1);
                let hi_y = (config.box_size[1] - wall_pad - max_oy).max(lo_y + 0.05);
                let lo_z = (wall_pad - min_oz).min(0.5 * config.box_size[2] - 0.1);
                let hi_z = (config.box_size[2] - wall_pad - max_oz).max(lo_z + 0.05);
                (yaw, pitch, offs, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z)
            };

            let (mut yaw, mut pitch, mut offs, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z) = sample_pose(rng);
            let mut center = Vec3::new(
                rng.range(lo_x, hi_x),
                rng.range(lo_y, hi_y),
                if is_2d { 0.0 } else { rng.range(lo_z, hi_z) },
            );

            if !particles.is_empty() {
                let mut placed = false;
                // Stage 1: fast bounding-sphere clearance (keeps molecules well separated).
                for _attempt in 0..250 {
                    let cand = Vec3::new(
                        rng.range(lo_x, hi_x),
                        rng.range(lo_y, hi_y),
                        if is_2d { 0.0 } else { rng.range(lo_z, hi_z) },
                    );
                    if occupied.iter().all(|(c, r)| (cand - *c).norm() >= r + mol_r + 0.35) {
                        center = cand;
                        placed = true;
                        break;
                    }
                }
                // Stage 2: exact per-atom clearance (lets flat rings like glucose pack 3x tighter).
                let mut best_clr = f64::NEG_INFINITY;
                let mut best_pose = (yaw, pitch, center, offs.clone());
                if !placed {
                    for _attempt in 0..1_200 {
                        let (y, p, o, lx, hx, ly, hy, lz, hz) = sample_pose(rng);
                        let cand = Vec3::new(
                            rng.range(lx, hx),
                            rng.range(ly, hy),
                            if is_2d { 0.0 } else { rng.range(lz, hz) },
                        );
                        let clr = min_atom_clearance(cand, &o, &particles);
                        if clr >= 0.25 {
                            yaw = y;
                            pitch = p;
                            center = cand;
                            offs = o;
                            placed = true;
                            break;
                        }
                        if clr > best_clr {
                            best_clr = clr;
                            best_pose = (y, p, cand, o);
                        }
                    }
                }
                // Stage 3: never pile blindly onto box center; pick the widest-clearance candidate found.
                if !placed {
                    yaw = best_pose.0;
                    pitch = best_pose.1;
                    center = best_pose.2;
                    offs = best_pose.3;
                }
            }
            let _ = (yaw, pitch);
            occupied.push((center, mol_r));

            let total_mass: f64 = tpl
                .atoms
                .iter()
                .map(|a| {
                    config
                        .species
                        .iter()
                        .find(|s| s.symbol == a.symbol)
                        .map_or(1.0, |s| s.mass)
                })
                .sum::<f64>()
                .max(1.0);
            let speed = config.initial_speed * rng.range(0.35, 1.05) / total_mass.sqrt();
            let mol_vel = if is_2d {
                let a = rng.range(0.0, std::f64::consts::TAU);
                Vec3::new(speed * a.cos(), speed * a.sin(), 0.0)
            } else {
                let phi = rng.range(0.0, std::f64::consts::TAU);
                let ct = rng.range(-1.0, 1.0);
                let st = (1.0 - ct * ct).sqrt();
                Vec3::new(speed * st * phi.cos(), speed * st * phi.sin(), speed * ct)
            };

            let mut local_to_global: Vec<Option<usize>> = Vec::with_capacity(tpl.atoms.len());
            for (k, a) in tpl.atoms.iter().enumerate() {
                let Some(sp_idx) = config.species.iter().position(|s| s.symbol == a.symbol) else {
                    local_to_global.push(None);
                    continue;
                };
                let sp = &config.species[sp_idx];
                let off = offs[k].0;
                let g_idx = particles.len();
                particles.push(Particle {
                    pos: Vec3::new(center.x + off.x, center.y + off.y, if is_2d { 0.0 } else { center.z + off.z }),
                    vel: mol_vel,
                    acc: Vec3::ZERO,
                    mass: sp.mass,
                    radius: sp.radius,
                    species_idx: sp_idx,
                    coordination: 0.0,
                    charge: 0.0,
                    elec_potential: 0.0,
                });
                local_to_global.push(Some(g_idx));
            }
            for b in &tpl.bonds {
                if let (Some(ia), Some(ib)) = (
                    local_to_global.get(b.a).copied().flatten(),
                    local_to_global.get(b.b).copied().flatten(),
                ) {
                    spawned_bonds.push((ia, ib, b.order));
                }
            }
        }
    }

    // 2. Spawn free atoms mixed on a lattice (skipping spots occupied by pre-built molecules).
    let mut species_pool: Vec<usize> = Vec::with_capacity(config.total_particles());
    for (idx, sp) in config.species.iter().enumerate() {
        for _ in 0..sp.count {
            species_pool.push(idx);
        }
    }
    // Fisher-Yates shuffle so species are well mixed on the lattice.
    for i in (1..species_pool.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        species_pool.swap(i, j);
    }

    let n = species_pool.len();
    if n > 0 && is_2d {
        let side = (n as f64).sqrt().ceil() as usize;
        let rows = (n + side - 1) / side;
        let dx = (max_x - min_x) / side.max(1) as f64;
        let dy = (max_y - min_y) / rows.max(1) as f64;
        let jitter = 0.22 * dx.min(dy);

        for (idx, &sp_idx) in species_pool.iter().enumerate() {
            let sp = &config.species[sp_idx];
            let ix = idx % side;
            let iy = idx / side;
            let mut pos = Vec3::new(
                min_x + (ix as f64 + 0.5) * dx + rng.range(-jitter, jitter),
                min_y + (iy as f64 + 0.5) * dy + rng.range(-jitter, jitter),
                0.0,
            );
            if !occupied.is_empty() && occupied.iter().any(|(c, r)| (pos - *c).norm() < r + sp.radius + 0.35) {
                for _ in 0..40 {
                    let cand = Vec3::new(rng.range(min_x, max_x), rng.range(min_y, max_y), 0.0);
                    if occupied.iter().all(|(c, r)| (cand - *c).norm() >= r + sp.radius + 0.35) {
                        pos = cand;
                        break;
                    }
                }
            }

            let angle = rng.range(0.0, std::f64::consts::TAU);
            let speed = config.initial_speed * rng.range(0.4, 1.3) / sp.mass.sqrt();
            let vel = Vec3::new(speed * angle.cos(), speed * angle.sin(), 0.0);

            particles.push(Particle {
                pos,
                vel,
                acc: Vec3::ZERO,
                mass: sp.mass,
                radius: sp.radius,
                species_idx: sp_idx,
                coordination: 0.0,
                charge: 0.0,
                elec_potential: 0.0,
            });
        }
    } else if n > 0 {
        let side = (n as f64).cbrt().ceil() as usize;
        let layer = side * side;
        let dx = (max_x - min_x) / side.max(1) as f64;
        let dy = (max_y - min_y) / side.max(1) as f64;
        let dz = (max_z - min_z) / side.max(1) as f64;
        let jitter = 0.2 * dx.min(dy).min(dz);

        for (idx, &sp_idx) in species_pool.iter().enumerate() {
            let sp = &config.species[sp_idx];
            let ix = idx % side;
            let iy = (idx / side) % side;
            let iz = idx / layer;
            let mut pos = Vec3::new(
                min_x + (ix as f64 + 0.5) * dx + rng.range(-jitter, jitter),
                min_y + (iy as f64 + 0.5) * dy + rng.range(-jitter, jitter),
                min_z + (iz as f64 + 0.5) * dz + rng.range(-jitter, jitter),
            );
            if !occupied.is_empty() && occupied.iter().any(|(c, r)| (pos - *c).norm() < r + sp.radius + 0.35) {
                for _ in 0..40 {
                    let cand = Vec3::new(
                        rng.range(min_x, max_x),
                        rng.range(min_y, max_y),
                        rng.range(min_z, max_z),
                    );
                    if occupied.iter().all(|(c, r)| (cand - *c).norm() >= r + sp.radius + 0.35) {
                        pos = cand;
                        break;
                    }
                }
            }

            let phi = rng.range(0.0, std::f64::consts::TAU);
            let cos_theta = rng.range(-1.0, 1.0);
            let sin_theta = (1.0 - cos_theta * cos_theta).sqrt();
            let speed = config.initial_speed * rng.range(0.4, 1.3) / sp.mass.sqrt();
            let vel = Vec3::new(
                speed * sin_theta * phi.cos(),
                speed * sin_theta * phi.sin(),
                speed * cos_theta,
            );

            particles.push(Particle {
                pos,
                vel,
                acc: Vec3::ZERO,
                mass: sp.mass,
                radius: sp.radius,
                species_idx: sp_idx,
                coordination: 0.0,
                charge: 0.0,
                elec_potential: 0.0,
            });
        }
    }

    // Zero net center-of-mass momentum.
    let mut total_p = Vec3::ZERO;
    let mut total_m = 0.0;
    for p in &particles {
        total_p += p.vel * p.mass;
        total_m += p.mass;
    }
    let com_vel = total_p * (1.0 / total_m.max(1e-12));
    for p in &mut particles {
        p.vel -= com_vel;
        if is_2d {
            p.vel.zero_z();
        }
    }

    (particles, spawned_bonds)
}

#[inline]
fn wrap(x: f64, len: f64) -> f64 {
    let r = x % len;
    if r < 0.0 {
        r + len
    } else {
        r
    }
}

#[inline]
fn atom_angle_energy_raw(
    config: &SimConfig,
    particles: &[Particle],
    adj_scratch: &[Vec<(usize, Vec3, f64, f64, f64)>],
    j: usize,
    has_double_j: bool,
) -> f64 {
    let sp = &config.species[particles[j].species_idx];
    if sp.angle_stiffness <= 0.0 || !sp.allow_double_bond {
        return 0.0;
    }
    let nbs = &adj_scratch[j];
    if nbs.len() < 2 {
        return 0.0;
    }
    let (target_deg, k_theta) = if has_double_j {
        (120.0_f64, sp.angle_stiffness.max(14.0))
    } else {
        (sp.preferred_angle_deg, sp.angle_stiffness)
    };
    let cos_target = target_deg.to_radians().cos();
    let mut total = 0.0;
    for a_idx in 0..nbs.len() {
        let (_, r_i, len_i, b_i, db_i) = nbs[a_idx];
        for b_idx in (a_idx + 1)..nbs.len() {
            let (_, r_k, len_k, b_k, db_k) = nbs[b_idx];
            let (e_a, _, _) = angular_spring_triplet(
                r_i, len_i, b_i, db_i, r_k, len_k, b_k, db_k, k_theta, cos_target,
            );
            total += e_a;
        }
    }
    total
}

fn double_bond_torsion_energy_raw(
    adj_scratch: &[Vec<(usize, Vec3, f64, f64, f64)>],
    j: usize,
    k: usize,
    k_phi: f64,
) -> f64 {
    let nbs_j = &adj_scratch[j];
    let nbs_k = &adj_scratch[k];
    if nbs_j.len() < 2 || nbs_k.len() < 2 {
        return 0.0;
    }
    let Some(&(_, r_jk, len_jk, b_jk, db_jk)) = nbs_j.iter().find(|x| x.0 == k) else {
        return 0.0;
    };
    let mut total = 0.0;
    for &(i, r_ji, len_ji, b_ji, db_ji) in nbs_j {
        if i == k {
            continue;
        }
        for &(l, r_kl, len_kl, b_kl, db_kl) in nbs_k {
            if l == j || l == i {
                continue;
            }
            let (e_t, _, _, _, _) = dihedral_planarity_quad(
                r_ji, len_ji, b_ji, db_ji,
                r_jk, len_jk, b_jk, db_jk,
                r_kl, len_kl, b_kl, db_kl,
                k_phi,
            );
            total += e_t;
        }
    }
    total
}

fn min_image(mut d: f64, len: f64) -> f64 {
    let half = 0.5 * len;
    if d > half {
        d -= len;
    } else if d < -half {
        d += len;
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytic_forces_match_full_finite_difference_gradient() {
        // Small dense cluster with H, O, C all overlapping, bonded, over-coordinated, and charged!
        let mut cfg = SimConfig::organic_soup();
        cfg.box_size = [10.0, 10.0, 10.0];
        cfg.boundary = BoundaryMode::SoftWalls;
        cfg.species[0].count = 2;
        cfg.species[1].count = 2;
        cfg.species[2].count = 2;
        cfg.species[3].count = 2;

        let mut sim = Simulation::new(cfg).unwrap();
        // Pack atoms tightly so repulsion, bond order, valence, AND electrostatics all fire.
        let coords = [
            [4.5, 4.7],
            [5.4, 4.4],
            [5.1, 5.5],
            [4.8, 5.1],
            [5.9, 5.1],
            [4.2, 5.6],
            [5.3, 4.9],
            [4.7, 4.2],
        ];
        for (p, xy) in sim.particles.iter_mut().zip(coords.iter()) {
            p.pos = Vec3::new(xy[0], xy[1], 0.0);
        }

        sim.compute_forces();
        let analytic_f: Vec<Vec3> = sim.particles.iter().map(|p| p.acc * p.mass).collect();

        // Sanity check that every force channel is actually active!
        assert!(sim.energy.repulsion > 0.0);
        assert!(sim.energy.bond < 0.0);
        assert!(sim.energy.valence > 0.0, "expected over-coordination penalty active");
        assert!(sim.energy.electrostatic.abs() > 0.0, "expected electrostatics active");

        let h = 1e-6;
        for i in 0..sim.particles.len() {
            for axis in 0..2 {
                let orig = sim.particles[i].pos;
                let mut p_plus = orig;
                let mut p_minus = orig;
                if axis == 0 {
                    p_plus.x += h;
                    p_minus.x -= h;
                } else {
                    p_plus.y += h;
                    p_minus.y -= h;
                }

                sim.particles[i].pos = p_plus;
                let vp = sim.potential_energy();
                sim.particles[i].pos = p_minus;
                let vm = sim.potential_energy();
                sim.particles[i].pos = orig;

                let num_f = -(vp - vm) / (2.0 * h);
                let ana_f = if axis == 0 {
                    analytic_f[i].x
                } else {
                    analytic_f[i].y
                };
                let err = (ana_f - num_f).abs();
                assert!(
                    err < 1e-4,
                    "gradient mismatch particle {i} axis {axis}: analytic={ana_f:.8} numeric={num_f:.8} err={err:.3e}"
                );
            }
        }
    }

    #[test]
    fn cell_list_matches_brute_force_exactly() {
        let mut cfg = SimConfig::organic_soup();
        cfg.boundary = BoundaryMode::Periodic;
        cfg.species[0].count = 16;
        cfg.species[1].count = 12;
        cfg.species[2].count = 10;
        cfg.species[3].count = 12;

        let mut sim_cell = Simulation::new(cfg.clone()).unwrap();
        let mut sim_brute = Simulation::new(cfg).unwrap();
        sim_cell.use_cell_list = true;
        sim_brute.use_cell_list = false;

        sim_cell.step_n(20);
        sim_brute.step_n(20);

        for (a, b) in sim_cell.particles.iter().zip(sim_brute.particles.iter()) {
            let dp = (a.pos - b.pos).norm();
            let dv = (a.vel - b.vel).norm();
            let dq = (a.charge - b.charge).abs();
            assert!(dp < 1e-12, "pos mismatch: {dp:e}");
            assert!(dv < 1e-12, "vel mismatch: {dv:e}");
            assert!(dq < 1e-12, "charge mismatch: {dq:e}");
        }
    }

    #[test]
    fn organic_soup_periodic_conserves_energy_and_momentum() {
        let mut cfg = SimConfig::organic_soup();
        cfg.boundary = BoundaryMode::Periodic;
        cfg.dt = 0.00075;
        cfg.species[0].count = 32;
        cfg.species[1].count = 16;
        cfg.species[2].count = 12;
        cfg.species[3].count = 12;
        cfg.box_size = [22.0, 22.0, 22.0];

        let mut sim = Simulation::new(cfg).unwrap();
        let mut max_e = 0.0_f64;
        let mut max_p = 0.0_f64;
        let mut saw_bonds = false;

        for _ in 0..4_000 {
            sim.step();
            let d = sim.diagnostics();
            max_e = max_e.max(d.energy_drift_rel.abs());
            max_p = max_p.max(d.momentum_drift);
            if d.bond_count > 0 {
                saw_bonds = true;
            }
        }

        assert!(saw_bonds, "expected bonds to form in organic soup");
        assert!(max_e < 5e-3, "energy drift too high: {max_e:e}");
        assert!(max_p < 1e-10, "momentum drift too high: {max_p:e}");
    }

    #[test]
    fn repulsion_only_still_conserves_precisely() {
        let mut cfg = SimConfig::repulsion_only();
        cfg.boundary = BoundaryMode::Periodic;
        let mut sim = Simulation::new(cfg).unwrap();
        let mut max_e = 0.0_f64;
        let mut max_p = 0.0_f64;

        for _ in 0..5_000 {
            sim.step();
            let d = sim.diagnostics();
            max_e = max_e.max(d.energy_drift_rel.abs());
            max_p = max_p.max(d.momentum_drift);
        }

        assert!(max_e < 1e-4, "energy drift too high: {max_e:e}");
        assert!(max_p < 1e-11, "momentum drift too high: {max_p:e}");
    }

    #[test]
    fn quasi_exclusive_valence_prevents_multi_bonded_hydrogen() {
        let cfg = SimConfig::organic_soup();
        let mut sim = Simulation::new(cfg).unwrap();
        sim.thermostat_temp = Some(0.45);
        sim.step_n(4_000);

        let mut max_h_coord = 0.0_f64;
        let mut max_o_coord = 0.0_f64;
        let mut max_n_coord = 0.0_f64;
        let mut max_c_coord = 0.0_f64;
        for p in &sim.particles {
            match sim.config.species[p.species_idx].symbol.as_str() {
                "H" => max_h_coord = max_h_coord.max(p.coordination),
                "O" => max_o_coord = max_o_coord.max(p.coordination),
                "N" => max_n_coord = max_n_coord.max(p.coordination),
                "C" => max_c_coord = max_c_coord.max(p.coordination),
                _ => {}
            }
        }
        eprintln!(
            "max coordination: H={max_h_coord:.3}/1  O={max_o_coord:.3}/2  N={max_n_coord:.3}/3  C={max_c_coord:.3}/4"
        );
        assert!(max_h_coord < 1.30, "H exceeded limit: {max_h_coord:.3}");
        assert!(max_o_coord < 2.35, "O exceeded limit: {max_o_coord:.3}");
        assert!(max_n_coord < 3.35, "N exceeded limit: {max_n_coord:.3}");
        assert!(max_c_coord < 4.35, "C exceeded limit: {max_c_coord:.3}");
    }

    #[test]
    fn snap_bonding_conserves_energy_and_momentum_and_locks_pair() {
        let mut cfg = SimConfig::simple_bonding();
        cfg.boundary = BoundaryMode::Periodic;
        cfg.box_size = [16.0, 16.0, 16.0];
        cfg.dt = 0.0010;
        cfg.forces.enable_snap = true;
        cfg.forces.snap_damping = 0.85;
        cfg.forces.bond_lock_mult = 1.0;
        cfg.forces.enable_double_bonds = false;
        cfg.forces.bond_depth = 8.0;
        cfg.forces.valence_stiffness = 28.0;
        cfg.forces.valence_softness = 0.06;
        cfg.species[0].count = 1;
        cfg.species[1].count = 1;

        let mut sim = Simulation::new(cfg).unwrap();
        // Aim an H and O head-on with zero net momentum!
        sim.particles[0].pos = Vec3::new(6.0, 8.0, 0.0);
        sim.particles[1].pos = Vec3::new(9.2, 8.0, 0.0);
        sim.particles[0].vel = Vec3::new(1.2, 0.0, 0.0);
        sim.particles[1].vel = Vec3::new(-0.5, 0.0, 0.0);
        sim.rebaseline();

        let mut max_e_drift = 0.0_f64;
        let mut max_p_drift = 0.0_f64;
        for _ in 0..3_000 {
            sim.step();
            let d = sim.diagnostics();
            max_e_drift = max_e_drift.max(d.energy_drift_rel.abs());
            max_p_drift = max_p_drift.max(d.momentum_drift);
        }

        let final_d = sim.diagnostics();
        assert_eq!(final_d.locked_bond_count, 1, "expected H-O pair to stay snap-locked");
        assert!(final_d.energy.internal > 1.0, "expected energy stored in bond reservoir");
        assert!(max_e_drift < 1e-3, "snap energy drift too large: {max_e_drift:e}");
        assert!(max_p_drift < 1e-11, "snap momentum drift too large: {max_p_drift:e}");
    }

    #[test]
    fn breaking_a_locked_bond_releases_exact_stored_energy_and_keeps_momentum() {
        let mut cfg = SimConfig::simple_bonding();
        cfg.boundary = BoundaryMode::Periodic;
        cfg.box_size = [20.0, 20.0, 20.0];
        cfg.dt = 0.0016;
        cfg.forces.enable_snap = true;
        cfg.forces.snap_damping = 0.85;
        cfg.forces.bond_lock_mult = 1.0;
        cfg.forces.enable_double_bonds = false;
        cfg.forces.bond_depth = 8.0;
        cfg.forces.valence_stiffness = 28.0;
        cfg.forces.valence_softness = 0.06;
        cfg.species[0].count = 1;
        cfg.species[1].count = 1;

        let mut sim = Simulation::new(cfg).unwrap();
        sim.particles[0].pos = Vec3::new(8.5, 10.0, 0.0);
        sim.particles[1].pos = Vec3::new(11.5, 10.0, 0.0);
        sim.particles[0].vel = Vec3::new(1.0, 0.0, 0.0);
        sim.particles[1].vel = Vec3::new(-0.4, 0.0, 0.0);
        sim.rebaseline();

        // 1. Let H and O collide and snap-lock
        sim.step_n(1_500);
        let locked = sim.diagnostics();
        assert_eq!(locked.locked_bond_count, 1);
        let stored_before = locked.energy.internal;
        assert!(stored_before > 1.0);

        // 2. Kick H hard enough to escape covalent well, merged core, and dipole attraction
        sim.kick_particle(0, -9.2);
        sim.step_n(1_500);
        let after = sim.diagnostics();

        assert_eq!(after.locked_bond_count, 0, "bond should have broken after kick");
        assert_eq!(after.energy.internal, 0.0, "all stored energy must be released");
        assert!(after.bonds_broken >= 1);
        assert!(
            (after.energy_released_total - stored_before).abs() < 1e-9,
            "released energy must match stored energy: released={} stored={stored_before}",
            after.energy_released_total
        );
        assert!(
            after.energy_drift_rel.abs() < 2e-3,
            "total energy must stay conserved across break/release: drift={:e}",
            after.energy_drift_rel
        );
        assert!(
            after.momentum_drift < 1e-11,
            "momentum must stay conserved across break/release: drift={:e}",
            after.momentum_drift
        );
    }

    #[test]
    fn hydrogen_and_oxygen_prefer_water_over_chains() {
        let cfg = SimConfig::simple_bonding();
        let mut sim = Simulation::new(cfg).unwrap();
        sim.step_n(12_000);
        let d = sim.diagnostics();

        let mut oh_bonds = 0usize;
        let mut oo_bonds = 0usize;
        for b in &sim.bonds {
            if b.order < 0.30 {
                continue;
            }
            let sa = sim.config.species[sim.particles[b.i].species_idx].symbol.as_str();
            let sb = sim.config.species[sim.particles[b.j].species_idx].symbol.as_str();
            match (sa, sb) {
                ("O", "O") => oo_bonds += 1,
                ("O", "H") | ("H", "O") => oh_bonds += 1,
                _ => {}
            }
        }
        let h2o_count = d
            .molecules
            .top_formulas
            .iter()
            .find(|(f, _)| f == "H2O")
            .map(|(_, c)| *c)
            .unwrap_or(0);

        eprintln!("simple H+O result: O-H={oh_bonds}  O-O={oo_bonds}  H2O={h2o_count}  top={:?}", &d.molecules.top_formulas[..d.molecules.top_formulas.len().min(6)]);
        assert!(oh_bonds > oo_bonds * 3, "expected O-H bonds >> O-O chains: oh={oh_bonds} oo={oo_bonds}");
        assert!(h2o_count >= 5, "expected substantial H2O water formation: h2o={h2o_count}");
    }

    #[test]
    fn stored_energy_is_capped_by_bond_strength_oo_vs_oh() {
        let make_pair = |sp_a: usize, sp_b: usize, speed_a: f64, speed_b: f64| -> (f64, f64, f64) {
            let mut cfg = SimConfig::simple_bonding();
            cfg.boundary = BoundaryMode::Periodic;
            cfg.box_size = [20.0, 20.0, 20.0];
            cfg.dt = 0.0010;
            cfg.forces.bond_lock_mult = 1.0;
            cfg.forces.enable_double_bonds = false;
            cfg.species[0].count = if sp_a == 0 { 1 } else { 0 } + if sp_b == 0 { 1 } else { 0 };
            cfg.species[1].count = if sp_a == 1 { 1 } else { 0 } + if sp_b == 1 { 1 } else { 0 };
            let mut sim = Simulation::new(cfg.clone()).unwrap();
            let d_ij = pair_well_depth(&cfg.forces, &cfg.species[sp_a], &cfg.species[sp_b]);
            sim.particles[0].pos = Vec3::new(9.1, 10.0, 0.0);
            sim.particles[1].pos = Vec3::new(10.9, 10.0, 0.0);
            sim.particles[0].vel = Vec3::new(speed_a, 0.0, 0.0);
            sim.particles[1].vel = Vec3::new(-speed_b, 0.0, 0.0);
            sim.rebaseline();
            sim.step_n(2_000);
            let d = sim.diagnostics();
            (d_ij, d.energy.internal, d.energy_drift_rel.abs())
        };

        let (d_oo, stored_oo, drift_oo) = make_pair(1, 1, 0.5, 0.5);
        let (d_oh, stored_oh, drift_oh) = make_pair(0, 1, 2.0, 0.125);

        eprintln!("bond storage cap: O-O D={d_oo:.2} stored={stored_oo:.2} | O-H D={d_oh:.2} stored={stored_oh:.2}");
        assert!(stored_oo <= d_oo + 1e-9, "O-O exceeded its bond strength cap!");
        assert!(stored_oh <= d_oh + 1e-9, "O-H exceeded its bond strength cap!");
        assert!(
            stored_oh > stored_oo * 2.0,
            "expected strong O-H to store much more energy than weak O-O: oh={stored_oh:.2} oo={stored_oo:.2}"
        );
        assert!(drift_oo < 2e-3 && drift_oh < 2e-3);
    }

    #[test]
    fn cube_3d_chon_conserves_energy_and_momentum_and_matches_brute_force() {
        let mut cfg = SimConfig::organic_soup();
        cfg.dimension = 3;
        cfg.boundary = BoundaryMode::Periodic;
        cfg.box_size = [20.0, 20.0, 20.0];
        cfg.dt = 0.0012;
        cfg.species[0].count = 24;
        cfg.species[1].count = 12;
        cfg.species[2].count = 8;
        cfg.species[3].count = 8;

        // 1. Cell list vs brute force in 3D
        let mut sim_cell = Simulation::new(cfg.clone()).unwrap();
        let mut sim_brute = Simulation::new(cfg.clone()).unwrap();
        sim_cell.use_cell_list = true;
        sim_brute.use_cell_list = false;
        sim_cell.step_n(20);
        sim_brute.step_n(20);
        for (a, b) in sim_cell.particles.iter().zip(sim_brute.particles.iter()) {
            assert!((a.pos - b.pos).norm() < 1e-11, "3D pos mismatch");
            assert!((a.vel - b.vel).norm() < 1e-11, "3D vel mismatch");
        }

        // 2. Conservation in 3D periodic cube
        let mut sim = Simulation::new(cfg).unwrap();
        let mut max_e = 0.0_f64;
        let mut max_p = 0.0_f64;
        for _ in 0..2_500 {
            sim.step();
            let d = sim.diagnostics();
            max_e = max_e.max(d.energy_drift_rel.abs());
            max_p = max_p.max(d.momentum_drift);
        }
        assert!(max_e < 3e-3, "3D energy drift too large: {max_e:e}");
        assert!(max_p < 1e-10, "3D momentum drift too large: {max_p:e}");
    }

    #[test]
    fn spawning_single_benzene_and_acetone_stays_intact() {
        let mut cfg = SimConfig::carbohydrates();
        cfg.dimension = 3;
        cfg.box_size = [18.0, 18.0, 18.0];
        cfg.boundary = BoundaryMode::Periodic;
        for sp in &mut cfg.species {
            sp.count = 0;
        }
        cfg.apply_molecule_spec("benzene:1").unwrap();
        cfg.apply_molecule_spec("acetone:1").unwrap();
        cfg.apply_molecule_spec("methylamine:1").unwrap();
        cfg.validate().unwrap();

        let mut sim = Simulation::new(cfg).unwrap();
        // 12 (benzene) + 10 (acetone) + 7 (methylamine) = 29 atoms
        assert_eq!(sim.particles.len(), 29);
        let d0 = sim.diagnostics();
        assert_eq!(d0.molecules.bonded_molecules, 3, "all 3 spawned molecules must be bonded");
        assert!(d0.double_bond_count >= 4, "expected Kekulé C=C (3) + C=O (1), got {}", d0.double_bond_count);

        sim.step_n(2_000);
        let d1 = sim.diagnostics();
        assert_eq!(d1.molecules.bonded_molecules, 3, "all 3 molecules must stay intact after 2000 steps");
        assert!(
            d1.energy_drift_rel.abs() < 5e-3,
            "energy drift too large on pre-built molecules: {:e}",
            d1.energy_drift_rel
        );
        assert!(
            d1.momentum_drift < 1e-10,
            "momentum drift too large on pre-built molecules: {:e}",
            d1.momentum_drift
        );
    }

    #[test]
    fn missing_species_for_molecule_is_rejected_by_validate_and_safe_in_spawn() {
        let mut cfg = SimConfig::hydrocarbons(); // Only H, C (no O!)
        cfg.molecules.push(crate::config::MoleculeSpawn {
            template_id: "ethanol".into(), // C2H6O (9 atoms, bond index 8!)
            count: 1,
        });
        assert!(cfg.validate().is_err(), "validate must reject molecule with missing species 'O'");

        // Even if someone calls spawn_particles directly without validate, it must never produce OOB bond indices.
        let mut rng = Rng::new(cfg.seed);
        let (particles, bonds) = spawn_particles(&cfg, &mut rng);
        for &(a, b, _) in &bonds {
            assert!(a < particles.len() && b < particles.len(), "OOB bond ({a}, {b}) for len {}", particles.len());
        }
    }

    #[test]
    fn benzene_stays_flat_hexagon_with_3_double_bonds() {
        let mut cfg = SimConfig::carbohydrates();
        cfg.dimension = 3;
        cfg.box_size = [18.0, 18.0, 18.0];
        cfg.boundary = BoundaryMode::SoftWalls;
        for sp in &mut cfg.species {
            sp.count = 0;
        }
        cfg.apply_molecule_spec("benzene:1").unwrap();
        let mut sim = Simulation::new(cfg).unwrap();
        sim.step_n(10_000);
        let d = sim.diagnostics();
        eprintln!(
            "benzene 10k: bonds={} dbl={} mols={} complete={} dE/E0={:e}",
            d.bond_count, d.double_bond_count, d.molecules.bonded_molecules, d.molecules.complete_molecules, d.energy_drift_rel
        );
        assert_eq!(d.molecules.bonded_molecules, 1);
        assert_eq!(d.bond_count, 12, "benzene must keep exactly 12 bonds (no cross-ring collapse)");
        assert_eq!(d.double_bond_count, 3, "benzene must keep all 3 Kekulé C=C double bonds");
        assert_eq!(d.molecules.complete_molecules, 1, "benzene must remain valence-complete");
        assert!(d.energy_drift_rel.abs() < 1e-3);
    }

    #[test]
    fn toluene_stays_flat_with_3_double_bonds_and_low_drift() {
        let mut cfg = SimConfig::carbohydrates();
        cfg.dimension = 3;
        cfg.box_size = [18.0, 18.0, 18.0];
        cfg.boundary = BoundaryMode::Periodic;
        for sp in &mut cfg.species {
            sp.count = 0;
        }
        cfg.apply_molecule_spec("toluene:1").unwrap();
        let mut sim = Simulation::new(cfg).unwrap();
        sim.step_n(10_000);
        let d = sim.diagnostics();
        eprintln!(
            "toluene 10k: bonds={} dbl={} mols={} complete={} dE/E0={:e}",
            d.bond_count, d.double_bond_count, d.molecules.bonded_molecules, d.molecules.complete_molecules, d.energy_drift_rel
        );
        assert_eq!(d.molecules.bonded_molecules, 1);
        assert_eq!(d.bond_count, 15, "toluene must keep exactly 15 bonds (no collapse)");
        assert_eq!(d.double_bond_count, 3, "toluene must keep all 3 Kekulé C=C double bonds");
        assert_eq!(d.molecules.complete_molecules, 1, "toluene must remain valence-complete");
        assert!(d.energy_drift_rel.abs() < 1e-4, "toluene energy drift too high: {:e}", d.energy_drift_rel);
    }

    #[test]
    fn spawning_ten_glucoses_has_zero_overlap_and_stays_intact() {
        let mut cfg = SimConfig::carbohydrates();
        cfg.dimension = 3;
        cfg.box_size = [18.0, 18.0, 18.0];
        cfg.boundary = BoundaryMode::SoftWalls;
        for sp in &mut cfg.species {
            sp.count = 0;
        }
        cfg.apply_molecule_spec("glucose:10").unwrap();
        let mut sim = Simulation::new(cfg).unwrap();
        let d0 = sim.diagnostics();
        eprintln!(
            "glucose:10 t=0: E0={:.2} KE={:.2} rep={:.2} wall={:.2} bonds={} mols={} complete={}",
            d0.initial_energy, d0.energy.kinetic, d0.energy.repulsion, d0.energy.wall,
            d0.bond_count, d0.molecules.bonded_molecules, d0.molecules.complete_molecules
        );
        assert!(d0.energy.repulsion < 1.0, "glucose:10 spawned overlapping! rep={:.2}", d0.energy.repulsion);
        assert!(d0.initial_energy < -2500.0, "expected bound initial energy, got {:.2}", d0.initial_energy);
        assert_eq!(d0.molecules.bonded_molecules, 10);
        assert_eq!(d0.bond_count, 240);
        sim.step_n(5_000);
        let d1 = sim.diagnostics();
        eprintln!(
            "glucose:10 5k: E={:.2} KE={:.2} bonds={} mols={} complete={} dE/E0={:e}",
            d1.energy.total(), d1.energy.kinetic, d1.bond_count, d1.molecules.bonded_molecules,
            d1.molecules.complete_molecules, d1.energy_drift_rel
        );
        assert_eq!(d1.molecules.bonded_molecules, 10, "all 10 glucoses must remain intact");
        assert_eq!(d1.bond_count, 240);
        assert!(d1.energy_drift_rel.abs() < 1e-3, "drift too high: {:e}", d1.energy_drift_rel);
    }

    #[test]
    fn gravity_conserves_energy_and_pulls_atoms_downward() {
        let mut cfg = SimConfig::repulsion_only();
        cfg.dimension = 3;
        cfg.boundary = BoundaryMode::SoftWalls;
        cfg.box_size = [18.0, 18.0, 18.0];
        cfg.dt = 0.002;
        cfg.forces.gravity = 1.5;
        let mut sim = Simulation::new(cfg).unwrap();
        let mean_y0: f64 =
            sim.particles.iter().map(|p| p.pos.y).sum::<f64>() / sim.particles.len() as f64;
        sim.step_n(2_500);
        let mean_y1: f64 =
            sim.particles.iter().map(|p| p.pos.y).sum::<f64>() / sim.particles.len() as f64;
        let d = sim.diagnostics();
        eprintln!(
            "gravity test: mean_y {mean_y0:.2} -> {mean_y1:.2} | PE_grav={:.2} dE/E0={:e}",
            d.energy.gravity, d.energy_drift_rel
        );
        assert!(
            mean_y1 < mean_y0 - 2.0,
            "gravity should pull atoms downward: {mean_y0:.2} -> {mean_y1:.2}"
        );
        assert!(
            d.energy_drift_rel.abs() < 1e-4,
            "gravity energy drift too high: {:e}",
            d.energy_drift_rel
        );
    }

    #[test]
    fn asymmetric_exit_barrier_conserves_energy_and_momentum_and_stabilizes() {
        let make_sim = |mult: f64| {
            let mut cfg = SimConfig::simple_bonding();
            cfg.boundary = BoundaryMode::Periodic;
            cfg.box_size = [22.0, 22.0, 22.0];
            cfg.dt = 0.0010;
            cfg.forces.enable_snap = true;
            cfg.forces.snap_damping = 0.85;
            cfg.forces.bond_lock_mult = mult;
            cfg.species[0].count = 1;
            cfg.species[1].count = 1;
            let mut sim = Simulation::new(cfg).unwrap();
            sim.particles[0].pos = Vec3::new(9.6, 11.0, 0.0);
            sim.particles[1].pos = Vec3::new(12.2, 11.0, 0.0);
            sim.particles[0].vel = Vec3::new(1.0, 0.0, 0.0);
            sim.particles[1].vel = Vec3::new(-0.0625, 0.0, 0.0);
            sim.rebaseline();
            sim
        };

        // Helper to set an exact outward center-of-mass relative speed (independent of vibrational phase).
        let set_outward = |s: &mut Simulation, v_sep: f64| {
            let n = s.particles[0].pos - s.particles[1].pos;
            let dir = n * (1.0 / n.norm());
            let m0 = s.particles[0].mass;
            let m1 = s.particles[1].mass;
            s.particles[0].vel = dir * (v_sep * m1 / (m0 + m1));
            s.particles[1].vel = dir * (-v_sep * m0 / (m0 + m1));
            s.rebaseline();
        };

        // 1. Medium outward speed (KE ≈ 18.1): breaks symmetric 1.0x well (14.0), trapped by 2.0x well (27.9)!
        let mut sym = make_sim(1.0);
        sym.step_n(2_100);
        assert_eq!(sym.diagnostics().locked_bond_count, 1);
        set_outward(&mut sym, 6.2);
        sym.step_n(1_500);
        let sym_after = sym.diagnostics();

        let mut asym = make_sim(2.0);
        asym.step_n(2_100);
        let locked_asym = asym.diagnostics();
        assert_eq!(locked_asym.locked_bond_count, 1);
        assert!(
            locked_asym.energy_drift_rel.abs() < 2e-3,
            "latch capture energy jump: {:e}",
            locked_asym.energy_drift_rel
        );
        set_outward(&mut asym, 6.2);
        asym.step_n(1_500);
        let asym_mid = asym.diagnostics();

        eprintln!(
            "exit barrier test: sym(1.0) locked={} | asym(2.0) locked={} (stored={:.2}) drift={:e}",
            sym_after.locked_bond_count,
            asym_mid.locked_bond_count,
            asym_mid.energy.internal,
            asym_mid.energy_drift_rel
        );
        assert_eq!(sym_after.locked_bond_count, 0, "symmetric bond should break at medium kick");
        assert_eq!(asym_mid.locked_bond_count, 1, "2x exit barrier should keep bond stabilized");
        assert!(asym_mid.energy_drift_rel.abs() < 2e-3);
        assert!(asym_mid.momentum_drift < 1e-11);

        // 2. Strong outward speed (KE ≈ 38.1 > 27.9): clears the 2.0x barrier and releases ALL stored energy!
        set_outward(&mut asym, 9.0);
        asym.step_n(1_500);
        let asym_after = asym.diagnostics();
        assert_eq!(asym_after.locked_bond_count, 0, "strong kick must break 2x barrier");
        assert_eq!(asym_after.energy.internal, 0.0, "stored energy must be fully released");
        assert!(
            asym_after.energy_drift_rel.abs() < 3e-3,
            "energy drift across 2x break too large: {:e}",
            asym_after.energy_drift_rel
        );
        assert!(asym_after.momentum_drift < 1e-11);
    }

    #[test]
    fn molecule_history_orders_completes_and_ages_out() {
        use crate::molecules::{compute_census, MoleculeHistory, UnionFind};

        let cfg = SimConfig::simple_bonding();
        let mut uf = UnionFind::new(5);
        // Atom 0=H, 1=H, 2=O (complete H2O), 3=O, 4=O (incomplete O2)
        let sp = vec![0, 0, 1, 1, 1];
        let mut hist = MoleculeHistory::new(1000);

        let c1 = compute_census(5, &sp, &cfg.species, &[(0, 2), (1, 2), (3, 4)], &mut uf);
        assert_eq!(c1.complete_molecules, 1);
        hist.update(&c1, 0);
        assert_eq!(hist.slots.len(), 2);
        assert_eq!(hist.slots[0].formula, "H2O");
        assert!(hist.slots[0].is_complete());
        assert_eq!(hist.slots[1].formula, "O2");
        assert!(!hist.slots[1].is_complete());

        // O2 disappears -> stays at the end with count=0 and fades
        let c2 = compute_census(5, &sp, &cfg.species, &[(0, 2), (1, 2)], &mut uf);
        hist.update(&c2, 400);
        assert_eq!(hist.slots.len(), 2);
        assert_eq!(hist.slots[1].formula, "O2");
        assert_eq!(hist.slots[1].count, 0);
        assert!(hist.slots[1].opacity(1000) < 0.50);

        // Past TTL -> evicted cleanly
        hist.update(&c2, 1200);
        assert_eq!(hist.slots.len(), 1);
        assert_eq!(hist.slots[0].formula, "H2O");
    }

    #[test]
    fn water_angular_spring_holds_104_5_deg() {
        let mut cfg = SimConfig::simple_bonding();
        cfg.dimension = 3;
        cfg.boundary = BoundaryMode::Periodic;
        cfg.box_size = [16.0, 16.0, 16.0];
        cfg.dt = 0.0011;
        cfg.forces.enable_electrostatics = false; // isolate pure angular spring geometry
        cfg.forces.enable_quantum_exchange = false;
        cfg.forces.enable_double_bonds = false;
        cfg.species[0].count = 2; // H
        cfg.species[1].count = 1; // O
        let mut sim = Simulation::new(cfg).unwrap();
        // Assign species explicitly (spawn_particles shuffles order deterministically).
        sim.particles[0].species_idx = 0; // H
        sim.particles[0].mass = 1.0;
        sim.particles[0].radius = 0.25;
        sim.particles[1].species_idx = 0; // H
        sim.particles[1].mass = 1.0;
        sim.particles[1].radius = 0.25;
        sim.particles[2].species_idx = 1; // O
        sim.particles[2].mass = 16.0;
        sim.particles[2].radius = 0.63;
        let r_eq = 0.72;
        // Start H-O-H wider (140 deg) around O at center!
        sim.particles[2].pos = Vec3::new(8.0, 8.0, 8.0);
        sim.particles[2].vel = Vec3::ZERO;
        sim.particles[0].pos = Vec3::new(8.0 + r_eq, 8.0, 8.0);
        sim.particles[0].vel = Vec3::ZERO;
        let ang0 = 140.0_f64.to_radians();
        sim.particles[1].pos = Vec3::new(8.0 + r_eq * ang0.cos(), 8.0 + r_eq * ang0.sin(), 8.0);
        sim.particles[1].vel = Vec3::ZERO;
        sim.thermostat_temp = Some(0.08); // gently cool into minimum
        sim.apply_live_config();
        sim.step_n(3_500);
        let mut angle_sum = 0.0;
        let samples = 500;
        for _ in 0..samples {
            sim.step();
            let u = sim.particles[0].pos - sim.particles[2].pos;
            let v = sim.particles[1].pos - sim.particles[2].pos;
            let cos_t = (u.dot(v) / (u.norm() * v.norm())).clamp(-1.0, 1.0);
            angle_sum += cos_t.acos().to_degrees();
        }
        let angle_deg = angle_sum / samples as f64;
        let u = sim.particles[0].pos - sim.particles[2].pos;
        let v = sim.particles[1].pos - sim.particles[2].pos;
        let d01 = (sim.particles[0].pos - sim.particles[1].pos).norm();
        eprintln!(
            "H-O-H avg angle (steps 3500..4000): {angle_deg:.2} deg (target 104.5) | r_0O={:.3} r_1O={:.3} r_HH={:.3} bo_OH={:.3}/{:.3} bonds={} locked={} ang_e={:.3} val_e={:.3}",
            u.norm(), v.norm(), d01,
            crate::force::bond_order(u.norm(), 0.88, sim.config.forces.bond_outer).0,
            crate::force::bond_order(v.norm(), 0.88, sim.config.forces.bond_outer).0,
            sim.bonds.len(), sim.locked_bonds.len(),
            sim.energy.angle, sim.energy.valence
        );
        assert!(
            (angle_deg - 104.5).abs() < 6.0,
            "expected H-O-H angle near 104.5 deg, got {angle_deg:.2}"
        );
    }

    #[test]
    fn double_bond_forms_and_opens_for_hydrogen() {
        let mut cfg = SimConfig::hydrocarbons();
        cfg.dimension = 3;
        cfg.boundary = BoundaryMode::Periodic;
        cfg.box_size = [18.0, 18.0, 18.0];
        cfg.dt = 0.0010;
        cfg.forces.enable_quantum_exchange = false;
        cfg.forces.enable_electrostatics = false;
        cfg.species[0].count = 0; // H
        cfg.species[1].count = 2; // C
        let mut sim = Simulation::new(cfg).unwrap();
        sim.particles[0].pos = Vec3::new(8.4, 9.0, 9.0);
        sim.particles[1].pos = Vec3::new(9.6, 9.0, 9.0);
        sim.particles[0].vel = Vec3::new(0.8, 0.0, 0.0);
        sim.particles[1].vel = Vec3::new(-0.8, 0.0, 0.0);
        sim.apply_live_config();
        sim.step_n(1_200);
        let d1 = sim.diagnostics();
        eprintln!(
            "C=C test: E0={:.3} E={:.3} KE={:.3} rep={:.3} bond={:.3} stored={:.3} bonds={} double={} drift={:e}",
            d1.initial_energy,
            d1.energy.total(),
            d1.energy.kinetic,
            d1.energy.repulsion,
            d1.energy.bond,
            d1.energy.internal,
            d1.bond_count,
            d1.double_bond_count,
            d1.energy_drift_rel
        );
        assert_eq!(d1.double_bond_count, 1, "two under-coordinated carbons should form C=C double bond");
        assert!(d1.energy_drift_rel.abs() < 3e-3, "double bond energy drift too high: {:e}", d1.energy_drift_rel);
        assert!(d1.momentum_drift < 1e-11);
    }

    #[test]
    fn quantum_exchange_conserves_energy_and_momentum() {
        let mut cfg = SimConfig::carbohydrates();
        cfg.dimension = 3;
        cfg.boundary = BoundaryMode::Periodic;
        cfg.box_size = [16.0, 16.0, 16.0];
        cfg.dt = 0.0010;
        cfg.forces.enable_quantum_exchange = true;
        cfg.forces.quantum_interval = 25;
        cfg.forces.quantum_radius = 2.6;
        cfg.species[0].count = 36;
        cfg.species[1].count = 10;
        cfg.species[2].count = 14;
        let mut sim = Simulation::new(cfg).unwrap();
        let mut max_e = 0.0_f64;
        let mut max_p = 0.0_f64;
        for _ in 0..3_000 {
            sim.step();
            let d = sim.diagnostics();
            max_e = max_e.max(d.energy_drift_rel.abs());
            max_p = max_p.max(d.momentum_drift);
        }
        let d = sim.diagnostics();
        eprintln!(
            "quantum test: swaps={} uphill={} dbl={} max_dE={max_e:e} max_dP={max_p:e}",
            d.quantum_swaps, d.quantum_uphill_swaps, d.double_bond_count
        );
        assert!(max_e < 4e-3, "quantum exchange energy drift too high: {max_e:e}");
        assert!(max_p < 1e-10, "quantum exchange momentum drift too high: {max_p:e}");
    }
}
