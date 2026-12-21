use std::collections::HashMap;

use crate::cell_list::CellList;
use crate::config::{BoundaryMode, SimConfig};
use crate::force::{
    bond_order, elec_kernel, pair_lock_multiplier, pair_sigma, pair_well_depth,
    soft_repulsion_scalar, soft_wall_1d, valence_barrier,
};
use crate::molecules::{compute_census, MoleculeCensus, UnionFind};
use crate::rng::Rng;
use crate::vec::Vec3;

/// Active bond entry used for rendering, diagnostics, and atom inspection.
#[derive(Clone, Copy, Debug)]
pub struct ActiveBond {
    pub i: usize,
    pub j: usize,
    pub distance: f64,
    pub order: f64,
    /// Energy contribution of the bond-order well (-D_ij * b_ij).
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
    pub electrostatic: f64,
    pub wall: f64,
    /// Kinetic energy absorbed and stored inside locked bonds (released back when bonds break).
    pub internal: f64,
}

impl EnergyBreakdown {
    pub fn total(&self) -> f64 {
        self.kinetic
            + self.repulsion
            + self.bond
            + self.valence
            + self.electrostatic
            + self.wall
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
    pub locked_bond_count: usize,
    pub bonds_snapped: u64,
    pub bonds_broken: u64,
    pub energy_released_total: f64,
    pub molecules: MoleculeCensus,
}

struct PairCache {
    i: usize,
    j: usize,
    r: f64,
    delta: Vec3,
    bo: f64,
    dbo_dr: f64,
    g_elec: f64,
    dg_elec_dr: f64,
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
    /// Locked bond pairs `(min_i, max_j) -> stored internal energy` (released when bond breaks).
    pub locked_bonds: HashMap<(usize, usize), f64>,
    pub bonds_snapped: u64,
    pub bonds_broken: u64,
    pub energy_released_total: f64,
    cell_list: CellList,
    uf: UnionFind,
    pos_scratch: Vec<[f64; 3]>,
    pairs_scratch: Vec<PairCache>,
    phi_scratch: Vec<f64>,
    use_cell_list: bool,
}

impl Simulation {
    pub fn new(config: SimConfig) -> Result<Self, String> {
        config.validate()?;
        let mut rng = Rng::new(config.seed);
        let particles = spawn_particles(&config, &mut rng);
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
            locked_bonds: HashMap::new(),
            bonds_snapped: 0,
            bonds_broken: 0,
            energy_released_total: 0.0,
            cell_list: CellList::new(),
            uf: UnionFind::new(n),
            pos_scratch: Vec::with_capacity(n),
            pairs_scratch: Vec::with_capacity(n * 8),
            phi_scratch: vec![0.0; n],
            use_cell_list: true,
        };

        sim.compute_forces();
        sim.rebaseline();
        Ok(sim)
    }

    pub fn reset(&mut self) {
        let mut rng = Rng::new(self.config.seed);
        self.particles = spawn_particles(&self.config, &mut rng);
        let n = self.particles.len();
        self.phi_scratch.resize(n, 0.0);
        self.locked_bonds.clear();
        self.bonds_snapped = 0;
        self.bonds_broken = 0;
        self.energy_released_total = 0.0;
        self.step_count = 0;
        self.time = 0.0;
        self.compute_forces();
        self.rebaseline();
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

        // Exact energy- & momentum-conserving snap-lock capture and release.
        let latch_changed = if self.config.forces.enable_bonds && self.config.forces.enable_snap {
            self.update_snap_bonds()
        } else if !self.locked_bonds.is_empty() {
            self.release_all_locked_bonds();
            true
        } else {
            false
        };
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

        // 1. Capture new bonds that dropped into the well with free valence capacity.
        for b in &mut self.bonds {
            let key = if b.i < b.j { (b.i, b.j) } else { (b.j, b.i) };
            if self.locked_bonds.contains_key(&key) {
                b.locked = true;
                b.stored_energy = self.locked_bonds.get(&key).copied().unwrap_or(0.0);
                continue;
            }
            if b.order < 0.92 {
                continue;
            }

            let ci = self.particles[b.i].coordination;
            let cj = self.particles[b.j].coordination;
            let vi = self.config.species[self.particles[b.i].species_idx].max_valence;
            let vj = self.config.species[self.particles[b.j].species_idx].max_valence;
            if ci > vi + 0.10 || cj > vj + 0.10 {
                continue;
            }

            let r = b.delta.norm();
            if r < 1e-10 {
                continue;
            }
            let n_hat = b.delta * (1.0 / r);
            let mi = self.particles[b.i].mass;
            let mj = self.particles[b.j].mass;
            let mu = (mi * mj) / (mi + mj);

            let v_rel = self.particles[b.i].vel - self.particles[b.j].vel;
            let v_par = v_rel.dot(n_hat);
            let e_par = 0.5 * mu * v_par * v_par;

            // Cap snap-absorbed kinetic energy at the pair's bond depth D_ij so weak bonds
            // (e.g. O-O ≈ 3.3) store little motion while strong bonds (e.g. O-H ≈ 12.4)
            // absorb far more. Additionally bank `latch_energy` to deepen the locked exit
            // barrier to `bond_lock_mult * D_ij` with ZERO instantaneous energy jump.
            let si = &self.config.species[self.particles[b.i].species_idx];
            let sj = &self.config.species[self.particles[b.j].species_idx];
            let d_ij = pair_well_depth(&self.config.forces, si, sj);
            let lock_mult = pair_lock_multiplier(&self.config.forces, si, sj);
            let want_absorbed = e_par * (1.0 - alpha * alpha);
            let absorbed = if v_par.abs() > 1e-6 {
                want_absorbed.min(d_ij)
            } else {
                0.0
            };
            let latch_energy = (lock_mult - 1.0) * d_ij * b.order;
            let total_stored = absorbed + latch_energy;

            if total_stored > 1e-12 {
                if absorbed > 1e-12 {
                    let remaining_e = (e_par - absorbed).max(0.0);
                    let target_sign = if v_par >= 0.0 { 1.0 } else { -1.0 };
                    let v_new = target_sign * (2.0 * remaining_e / mu).sqrt();
                    let dv_remove = v_par - v_new;

                    self.particles[b.i].vel -= n_hat * ((mu / mi) * dv_remove);
                    self.particles[b.j].vel += n_hat * ((mu / mj) * dv_remove);
                    if is_2d {
                        self.particles[b.i].vel.zero_z();
                        self.particles[b.j].vel.zero_z();
                    }
                }
                // Shift bond potential downward by latch_energy while banking +latch_energy
                // inside `locked_bonds`, keeping total energy strictly unchanged.
                self.energy.bond -= latch_energy;
                self.locked_bonds.insert(key, total_stored);
                self.bonds_snapped += 1;
                b.locked = true;
                b.stored_energy = total_stored;
                changed = true;
            }
        }

        // 2. Release locked bonds that stretched back past the break threshold (bo <= 0.20).
        let mut to_release = Vec::new();
        for (&(i, j), &stored) in &self.locked_bonds {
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
            let sigma = pair_sigma(si, sj);
            let (bo, _) = bond_order(r, sigma, self.config.forces.bond_outer);
            if bo <= 0.20 {
                let d_ij = pair_well_depth(&self.config.forces, si, sj);
                let lock_mult = pair_lock_multiplier(&self.config.forces, si, sj);
                let pe_jump = (lock_mult - 1.0) * d_ij * bo;
                to_release.push(((i, j), delta, r, stored, pe_jump));
            }
        }

        for (key, delta, r, stored, pe_jump) in to_release {
            self.locked_bonds.remove(&key);
            self.bonds_broken += 1;
            changed = true;
            // Potential energy steps up by +pe_jump when the exit barrier disengages;
            // release the exact remaining stored energy into separating kinetic energy.
            self.energy.bond += pe_jump;
            let release_ke = (stored - pe_jump).max(0.0);
            self.energy_released_total += release_ke;
            if release_ke <= 1e-12 || r <= 1e-10 {
                continue;
            }
            let (i, j) = key;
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

        self.energy.internal = self.locked_bonds.values().sum();
        changed
    }

    fn release_all_locked_bonds(&mut self) {
        let keys: Vec<((usize, usize), f64)> = self.locked_bonds.drain().collect();
        let is_2d = self.config.dimension == 2;
        let is_periodic = self.config.boundary == BoundaryMode::Periodic;
        let box_size = self.config.box_size;
        for ((i, j), stored) in keys {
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
            let (bo, _) = bond_order(r, pair_sigma(si, sj), self.config.forces.bond_outer);
            let lock_mult = pair_lock_multiplier(&self.config.forces, si, sj);
            let pe_jump = (lock_mult - 1.0) * pair_well_depth(&self.config.forces, si, sj) * bo;
            self.energy.bond += pe_jump;
            let release_ke = (stored - pe_jump).max(0.0);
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
        let max_cut = forces.max_cutoff(self.config.max_radius());
        let max_cut_sq = max_cut * max_cut;

        for p in &mut self.particles {
            p.acc = Vec3::ZERO;
            p.coordination = 0.0;
            p.charge = 0.0;
            p.elec_potential = 0.0;
        }
        self.bonds.clear();
        self.pairs_scratch.clear();
        self.phi_scratch.clear();
        self.phi_scratch.resize(n, 0.0);

        let mut pe_rep = 0.0;
        let mut pe_bond = 0.0;
        let mut pe_val = 0.0;
        let mut pe_elec = 0.0;
        let mut pe_wall = 0.0;

        // Collect candidate interacting pairs using O(N) cell list (or brute-force in tests).
        let particles = &self.particles;
        let pairs_scratch = &mut self.pairs_scratch;

        let mut visit_pair = |i: usize, j: usize| {
            let mut delta = particles[i].pos - particles[j].pos;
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
            let r_sq = delta.norm_sq();
            if r_sq >= max_cut_sq || r_sq <= 1e-20 {
                return;
            }
            let r = r_sq.sqrt();
            let si = &species[particles[i].species_idx];
            let sj = &species[particles[j].species_idx];
            let sigma = pair_sigma(si, sj);

            let (bo, dbo_dr) = if forces.enable_bonds {
                bond_order(r, sigma, forces.bond_outer)
            } else {
                (0.0, 0.0)
            };

            let (g_elec, dg_elec_dr) = if forces.enable_electrostatics {
                elec_kernel(r, forces.elec_strength, forces.elec_softening, forces.elec_cutoff)
            } else {
                (0.0, 0.0)
            };

            // Only store pairs that interact through at least one term.
            if r < sigma || bo > 0.0 || g_elec != 0.0 {
                pairs_scratch.push(PairCache {
                    i,
                    j,
                    r,
                    delta,
                    bo,
                    dbo_dr,
                    g_elec,
                    dg_elec_dr,
                });
            }
        };

        if self.use_cell_list && n > 16 {
            self.pos_scratch.clear();
            for p in &self.particles {
                self.pos_scratch.push([p.pos.x, p.pos.y, p.pos.z]);
            }
            self.cell_list
                .build(&self.pos_scratch, box_size, max_cut, is_2d, is_periodic);
            self.cell_list.for_each_pair(&mut visit_pair);
        } else {
            for i in 0..n {
                for j in (i + 1)..n {
                    visit_pair(i, j);
                }
            }
        }

        // PASS 1: accumulate coordination C_i and bond-induced partial charges q_i.
        if forces.enable_bonds {
            for pc in &self.pairs_scratch {
                if pc.bo <= 0.0 {
                    continue;
                }
                self.particles[pc.i].coordination += pc.bo;
                self.particles[pc.j].coordination += pc.bo;

                if forces.enable_electrostatics && forces.charge_transfer != 0.0 {
                    let chi_i = species[self.particles[pc.i].species_idx].electronegativity;
                    let chi_j = species[self.particles[pc.j].species_idx].electronegativity;
                    let dq = forces.charge_transfer * (chi_j - chi_i) * pc.bo;
                    self.particles[pc.i].charge += dq;
                    self.particles[pc.j].charge -= dq;
                }
            }
        }

        // Compute smooth-exclusive valence barrier energy and derivative phi_i = dV_val/dC_i.
        if forces.enable_bonds && forces.valence_stiffness > 0.0 {
            let k_val = forces.valence_stiffness;
            let w_val = forces.valence_softness;
            for (i, p) in self.particles.iter().enumerate() {
                let max_v = species[p.species_idx].max_valence;
                let (e_val, phi) = valence_barrier(p.coordination, max_v, k_val, w_val);
                pe_val += e_val;
                self.phi_scratch[i] = phi;
            }
        }

        // PASS 2: accumulate electrostatic potential psi_i = sum_j q_j g(r_ij) and pe_elec.
        if forces.enable_electrostatics && forces.elec_strength != 0.0 && forces.charge_transfer != 0.0 {
            for pc in &self.pairs_scratch {
                if pc.g_elec == 0.0 {
                    continue;
                }
                let qi = self.particles[pc.i].charge;
                let qj = self.particles[pc.j].charge;
                if qi == 0.0 && qj == 0.0 {
                    continue;
                }
                pe_elec += qi * qj * pc.g_elec;
                self.particles[pc.i].elec_potential += qj * pc.g_elec;
                self.particles[pc.j].elec_potential += qi * pc.g_elec;
            }
        }

        // PASS 3: exact pairwise forces dV/dr summed across all active terms.
        for pc in &self.pairs_scratch {
            let si = &species[self.particles[pc.i].species_idx];
            let sj = &species[self.particles[pc.j].species_idx];
            let sigma = pair_sigma(si, sj);
            let mut dv_dr = 0.0;

            // (1) Core repulsion (starts at sigma_ij = r_i + r_j, uniform epsilon)
            if pc.r < sigma {
                let (v_rep, d_rep) = soft_repulsion_scalar(pc.r, forces.repulsion_epsilon, sigma);
                pe_rep += v_rep;
                dv_dr += d_rep;
            }

            // (2) Covalent bond-order well (deepened by bond_lock_mult once locked) + active bond list
            if forces.enable_bonds && pc.bo > 0.0 {
                let key = if pc.i < pc.j { (pc.i, pc.j) } else { (pc.j, pc.i) };
                let is_locked = self.locked_bonds.contains_key(&key);
                let lock_mult = if is_locked {
                    pair_lock_multiplier(forces, si, sj)
                } else {
                    1.0
                };
                let d_ij = pair_well_depth(forces, si, sj) * lock_mult;
                let v_bond = -d_ij * pc.bo;
                pe_bond += v_bond;
                dv_dr += -d_ij * pc.dbo_dr;

                // (3) Valence over-coordination chain rule
                if pc.dbo_dr != 0.0 {
                    dv_dr += (self.phi_scratch[pc.i] + self.phi_scratch[pc.j]) * pc.dbo_dr;
                }

                if pc.bo > 0.12 {
                    let stored_energy = self.locked_bonds.get(&key).copied().unwrap_or(0.0);
                    self.bonds.push(ActiveBond {
                        i: pc.i,
                        j: pc.j,
                        distance: pc.r,
                        order: pc.bo,
                        bond_energy: v_bond,
                        stored_energy,
                        locked: is_locked,
                        delta: pc.delta,
                    });
                }
            }

            // (4) Electrostatics: direct Coulomb + exact charge-redistribution chain rule
            if forces.enable_electrostatics && forces.elec_strength != 0.0 && forces.charge_transfer != 0.0 {
                let qi = self.particles[pc.i].charge;
                let qj = self.particles[pc.j].charge;
                if qi != 0.0 || qj != 0.0 {
                    dv_dr += qi * qj * pc.dg_elec_dr;
                }
                if forces.enable_bonds && pc.dbo_dr != 0.0 {
                    let psi_i = self.particles[pc.i].elec_potential;
                    let psi_j = self.particles[pc.j].elec_potential;
                    let dq_dbo = forces.charge_transfer * (sj.electronegativity - si.electronegativity);
                    dv_dr += (psi_i - psi_j) * dq_dbo * pc.dbo_dr;
                }
            }

            if dv_dr != 0.0 {
                // Force on i from j is -dV/dr * (r_i - r_j) / r.
                let force = pc.delta * (-dv_dr / pc.r);
                let inv_mi = 1.0 / self.particles[pc.i].mass;
                let inv_mj = 1.0 / self.particles[pc.j].mass;
                self.particles[pc.i].acc += force * inv_mi;
                self.particles[pc.j].acc -= force * inv_mj;
            }
        }

        // Smooth wall repulsion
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

                if !is_2d {
                    let (pe_z0, fz0) = soft_wall_1d(p.pos.z, weps, wrc);
                    let (pe_z1, fz1) = soft_wall_1d(box_size[2] - p.pos.z, weps, wrc);
                    p.acc.z += (fz0 - fz1) * inv_m;
                    pe_wall += pe_z0 + pe_z1;
                }
            }
        }

        self.energy = EnergyBreakdown {
            kinetic: self.kinetic_energy(),
            repulsion: pe_rep,
            bond: pe_bond,
            valence: pe_val,
            electrostatic: pe_elec,
            wall: pe_wall,
            internal: self.locked_bonds.values().sum(),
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
        let species_ids: Vec<usize> = self.particles.iter().map(|p| p.species_idx).collect();
        let edges: Vec<(usize, usize)> = self
            .bonds
            .iter()
            .filter(|b| b.order >= 0.30)
            .map(|b| (b.i, b.j))
            .collect();
        compute_census(
            self.particles.len(),
            &species_ids,
            &self.config.species,
            &edges,
            &mut self.uf,
        )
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
            locked_bond_count,
            bonds_snapped: self.bonds_snapped,
            bonds_broken: self.bonds_broken,
            energy_released_total: self.energy_released_total,
            molecules,
        }
    }

    /// Returns the total potential energy alone (handy for numerical gradient tests).
    pub fn potential_energy(&mut self) -> f64 {
        self.compute_forces();
        self.energy.repulsion
            + self.energy.bond
            + self.energy.valence
            + self.energy.electrostatic
            + self.energy.wall
    }
}

fn spawn_particles(config: &SimConfig, rng: &mut Rng) -> Vec<Particle> {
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

    let mut particles = Vec::with_capacity(n);

    if is_2d {
        let side = (n as f64).sqrt().ceil() as usize;
        let rows = (n + side - 1) / side;
        let dx = (max_x - min_x) / side.max(1) as f64;
        let dy = (max_y - min_y) / rows.max(1) as f64;
        let jitter = 0.22 * dx.min(dy);

        for (idx, &sp_idx) in species_pool.iter().enumerate() {
            let sp = &config.species[sp_idx];
            let ix = idx % side;
            let iy = idx / side;
            let x = min_x + (ix as f64 + 0.5) * dx + rng.range(-jitter, jitter);
            let y = min_y + (iy as f64 + 0.5) * dy + rng.range(-jitter, jitter);

            let angle = rng.range(0.0, std::f64::consts::TAU);
            let speed = config.initial_speed * rng.range(0.4, 1.3) / sp.mass.sqrt();
            let vel = Vec3::new(speed * angle.cos(), speed * angle.sin(), 0.0);

            particles.push(Particle {
                pos: Vec3::new(x, y, 0.0),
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
    } else {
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
            let x = min_x + (ix as f64 + 0.5) * dx + rng.range(-jitter, jitter);
            let y = min_y + (iy as f64 + 0.5) * dy + rng.range(-jitter, jitter);
            let z = min_z + (iz as f64 + 0.5) * dz + rng.range(-jitter, jitter);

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
                pos: Vec3::new(x, y, z),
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

    particles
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
        cfg.dt = 0.0016;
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
        cfg.dt = 0.0014;
        cfg.forces.enable_snap = true;
        cfg.forces.snap_damping = 0.85;
        cfg.forces.bond_lock_mult = 1.0;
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

        // 2. Kick H hard enough to escape both the covalent well and the dipole attraction
        sim.kick_particle(0, -8.2);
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
            cfg.dt = 0.0012;
            cfg.forces.bond_lock_mult = 1.0;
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
    fn asymmetric_exit_barrier_conserves_energy_and_momentum_and_stabilizes() {
        let make_sim = |mult: f64| {
            let mut cfg = SimConfig::simple_bonding();
            cfg.boundary = BoundaryMode::Periodic;
            cfg.box_size = [22.0, 22.0, 22.0];
            cfg.dt = 0.0012;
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
        sym.step_n(1_500);
        assert_eq!(sym.diagnostics().locked_bond_count, 1);
        set_outward(&mut sym, 6.2);
        sym.step_n(1_500);
        let sym_after = sym.diagnostics();

        let mut asym = make_sim(2.0);
        asym.step_n(1_500);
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
}
