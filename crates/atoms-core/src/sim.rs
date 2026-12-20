use crate::config::{BoundaryMode, SimConfig};
use crate::force::{soft_repulsion, soft_wall_1d};
use crate::rng::Rng;
use crate::vec::Vec3;

#[derive(Clone, Debug)]
pub struct Particle {
    pub pos: Vec3,
    pub vel: Vec3,
    pub acc: Vec3,
    pub mass: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Diagnostics {
    pub step: u64,
    pub time: f64,
    pub kinetic_energy: f64,
    pub potential_energy: f64,
    pub total_energy: f64,
    pub initial_energy: f64,
    pub energy_drift_rel: f64,
    pub momentum: Vec3,
    pub initial_momentum: Vec3,
    pub momentum_drift: f64,
    pub max_speed: f64,
}

pub struct Simulation {
    pub config: SimConfig,
    pub particles: Vec<Particle>,
    pub step_count: u64,
    pub time: f64,
    potential_energy: f64,
    initial_energy: f64,
    initial_momentum: Vec3,
}

impl Simulation {
    pub fn new(config: SimConfig) -> Result<Self, String> {
        config.validate()?;
        let mut rng = Rng::new(config.seed);
        let particles = spawn_lattice_particles(&config, &mut rng);

        let mut sim = Self {
            config,
            particles,
            step_count: 0,
            time: 0.0,
            potential_energy: 0.0,
            initial_energy: 0.0,
            initial_momentum: Vec3::ZERO,
        };

        sim.compute_forces();
        sim.initial_energy = sim.kinetic_energy() + sim.potential_energy;
        sim.initial_momentum = sim.total_momentum();
        Ok(sim)
    }

    pub fn reset(&mut self) {
        let mut rng = Rng::new(self.config.seed);
        self.particles = spawn_lattice_particles(&self.config, &mut rng);
        self.step_count = 0;
        self.time = 0.0;
        self.compute_forces();
        self.initial_energy = self.kinetic_energy() + self.potential_energy;
        self.initial_momentum = self.total_momentum();
    }

    /// Advance the system by one Velocity Verlet step (symplectic, time-reversible).
    pub fn step(&mut self) {
        let dt = self.config.dt;
        let half_dt = 0.5 * dt;
        let half_dt2 = 0.5 * dt * dt;
        let is_2d = self.config.dimension == 2;
        let is_periodic = self.config.boundary == BoundaryMode::Periodic;
        let box_size = self.config.box_size;

        // 1. Half-step velocity & full-step position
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

        // 2. Recompute forces/accelerations at the new positions
        self.compute_forces();

        // 3. Complete velocity half-step
        for p in &mut self.particles {
            p.vel += p.acc * half_dt;
            if is_2d {
                p.vel.zero_z();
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

    fn compute_forces(&mut self) {
        let n = self.particles.len();
        let is_2d = self.config.dimension == 2;
        let is_periodic = self.config.boundary == BoundaryMode::Periodic;
        let box_size = self.config.box_size;
        let eps = self.config.repulsion.epsilon;
        let rc = self.config.repulsion.cutoff;

        for p in &mut self.particles {
            p.acc = Vec3::ZERO;
        }

        let mut pe = 0.0;

        // Pairwise repulsion (O(N^2) for Prototype 1; cell lists come in Phase 2).
        for i in 0..n {
            for j in (i + 1)..n {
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

                let (pair_pe, force) = soft_repulsion(delta, eps, rc);
                if pair_pe != 0.0 {
                    pe += pair_pe;
                    let inv_mi = 1.0 / self.particles[i].mass;
                    let inv_mj = 1.0 / self.particles[j].mass;
                    self.particles[i].acc += force * inv_mi;
                    self.particles[j].acc -= force * inv_mj;
                }
            }
        }

        // Smooth wall repulsion (if not periodic)
        if !is_periodic {
            let weps = self.config.wall.epsilon;
            let wrc = self.config.wall.cutoff;
            for p in &mut self.particles {
                let inv_m = 1.0 / p.mass;

                let (pe_x0, fx0) = soft_wall_1d(p.pos.x, weps, wrc);
                let (pe_x1, fx1) = soft_wall_1d(box_size[0] - p.pos.x, weps, wrc);
                p.acc.x += (fx0 - fx1) * inv_m;
                pe += pe_x0 + pe_x1;

                let (pe_y0, fy0) = soft_wall_1d(p.pos.y, weps, wrc);
                let (pe_y1, fy1) = soft_wall_1d(box_size[1] - p.pos.y, weps, wrc);
                p.acc.y += (fy0 - fy1) * inv_m;
                pe += pe_y0 + pe_y1;

                if !is_2d {
                    let (pe_z0, fz0) = soft_wall_1d(p.pos.z, weps, wrc);
                    let (pe_z1, fz1) = soft_wall_1d(box_size[2] - p.pos.z, weps, wrc);
                    p.acc.z += (fz0 - fz1) * inv_m;
                    pe += pe_z0 + pe_z1;
                }
            }
        }

        self.potential_energy = pe;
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

    pub fn diagnostics(&self) -> Diagnostics {
        let ke = self.kinetic_energy();
        let pe = self.potential_energy;
        let total = ke + pe;
        let drift_rel = if self.initial_energy.abs() > 1e-15 {
            (total - self.initial_energy) / self.initial_energy
        } else {
            total - self.initial_energy
        };
        let momentum = self.total_momentum();
        let momentum_drift = (momentum - self.initial_momentum).norm();
        let max_speed = self
            .particles
            .iter()
            .map(|p| p.vel.norm())
            .fold(0.0_f64, f64::max);

        Diagnostics {
            step: self.step_count,
            time: self.time,
            kinetic_energy: ke,
            potential_energy: pe,
            total_energy: total,
            initial_energy: self.initial_energy,
            energy_drift_rel: drift_rel,
            momentum,
            initial_momentum: self.initial_momentum,
            momentum_drift,
            max_speed,
        }
    }
}

fn spawn_lattice_particles(config: &SimConfig, rng: &mut Rng) -> Vec<Particle> {
    let n = config.particle_count;
    let is_2d = config.dimension == 2;
    let margin = if config.boundary == BoundaryMode::SoftWalls {
        config.wall.cutoff + 0.35 * config.repulsion.cutoff
    } else {
        0.5 * config.repulsion.cutoff
    };

    let min_x = margin;
    let max_x = (config.box_size[0] - margin).max(min_x + 0.1);
    let min_y = margin;
    let max_y = (config.box_size[1] - margin).max(min_y + 0.1);
    let min_z = margin;
    let max_z = (config.box_size[2] - margin).max(min_z + 0.1);

    let mut particles = Vec::with_capacity(n);

    if is_2d {
        let side = (n as f64).sqrt().ceil() as usize;
        let rows = (n + side - 1) / side;
        let dx = (max_x - min_x) / side.max(1) as f64;
        let dy = (max_y - min_y) / rows.max(1) as f64;
        let jitter = 0.2 * dx.min(dy);

        for idx in 0..n {
            let ix = idx % side;
            let iy = idx / side;
            let x = min_x + (ix as f64 + 0.5) * dx + rng.range(-jitter, jitter);
            let y = min_y + (iy as f64 + 0.5) * dy + rng.range(-jitter, jitter);

            let angle = rng.range(0.0, std::f64::consts::TAU);
            let speed = config.initial_speed * rng.range(0.5, 1.2);
            let vel = Vec3::new(speed * angle.cos(), speed * angle.sin(), 0.0);

            particles.push(Particle {
                pos: Vec3::new(x, y, 0.0),
                vel,
                acc: Vec3::ZERO,
                mass: config.mass,
            });
        }
    } else {
        let side = (n as f64).cbrt().ceil() as usize;
        let layer = side * side;
        let dx = (max_x - min_x) / side.max(1) as f64;
        let dy = (max_y - min_y) / side.max(1) as f64;
        let dz = (max_z - min_z) / side.max(1) as f64;
        let jitter = 0.2 * dx.min(dy).min(dz);

        for idx in 0..n {
            let ix = idx % side;
            let iy = (idx / side) % side;
            let iz = idx / layer;
            let x = min_x + (ix as f64 + 0.5) * dx + rng.range(-jitter, jitter);
            let y = min_y + (iy as f64 + 0.5) * dy + rng.range(-jitter, jitter);
            let z = min_z + (iz as f64 + 0.5) * dz + rng.range(-jitter, jitter);

            let phi = rng.range(0.0, std::f64::consts::TAU);
            let cos_theta = rng.range(-1.0, 1.0);
            let sin_theta = (1.0 - cos_theta * cos_theta).sqrt();
            let speed = config.initial_speed * rng.range(0.5, 1.2);
            let vel = Vec3::new(
                speed * sin_theta * phi.cos(),
                speed * sin_theta * phi.sin(),
                speed * cos_theta,
            );

            particles.push(Particle {
                pos: Vec3::new(x, y, z),
                vel,
                acc: Vec3::ZERO,
                mass: config.mass,
            });
        }
    }

    // Remove net center-of-mass drift so initial total momentum is zero.
    let mut avg_vel = Vec3::ZERO;
    for p in &particles {
        avg_vel += p.vel;
    }
    avg_vel = avg_vel * (1.0 / n as f64);
    for p in &mut particles {
        p.vel -= avg_vel;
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
    fn periodic_2d_conserves_energy_and_momentum() {
        let mut cfg = SimConfig::default();
        cfg.boundary = BoundaryMode::Periodic;
        cfg.particle_count = 48;
        cfg.dt = 0.004;

        let mut sim = Simulation::new(cfg).unwrap();
        let mut max_e_drift = 0.0_f64;
        let mut max_p_drift = 0.0_f64;

        for _ in 0..10_000 {
            sim.step();
            let d = sim.diagnostics();
            max_e_drift = max_e_drift.max(d.energy_drift_rel.abs());
            max_p_drift = max_p_drift.max(d.momentum_drift);
        }

        assert!(
            max_e_drift < 1e-4,
            "periodic 2D energy drift too large: {max_e_drift:e}"
        );
        assert!(
            max_p_drift < 1e-11,
            "periodic 2D momentum drift too large: {max_p_drift:e}"
        );
    }

    #[test]
    fn soft_walls_2d_conserves_energy() {
        let mut cfg = SimConfig::default();
        cfg.boundary = BoundaryMode::SoftWalls;
        cfg.particle_count = 48;
        cfg.dt = 0.004;

        let mut sim = Simulation::new(cfg).unwrap();
        let mut max_e_drift = 0.0_f64;

        for _ in 0..10_000 {
            sim.step();
            let d = sim.diagnostics();
            max_e_drift = max_e_drift.max(d.energy_drift_rel.abs());
        }

        assert!(
            max_e_drift < 1e-4,
            "soft_walls 2D energy drift too large: {max_e_drift:e}"
        );
    }

    #[test]
    fn periodic_3d_conserves_energy_and_momentum() {
        let mut cfg = SimConfig::default();
        cfg.dimension = 3;
        cfg.boundary = BoundaryMode::Periodic;
        cfg.particle_count = 27;
        cfg.box_size = [12.0, 12.0, 12.0];
        cfg.dt = 0.004;

        let mut sim = Simulation::new(cfg).unwrap();
        let mut max_e_drift = 0.0_f64;
        let mut max_p_drift = 0.0_f64;

        for _ in 0..5_000 {
            sim.step();
            let d = sim.diagnostics();
            max_e_drift = max_e_drift.max(d.energy_drift_rel.abs());
            max_p_drift = max_p_drift.max(d.momentum_drift);
        }

        assert!(
            max_e_drift < 1e-4,
            "periodic 3D energy drift too large: {max_e_drift:e}"
        );
        assert!(
            max_p_drift < 1e-11,
            "periodic 3D momentum drift too large: {max_p_drift:e}"
        );
    }

    #[test]
    fn repulsion_potential_matches_numerical_derivative() {
        let eps = 8.0;
        let rc = 1.6;
        let h = 1e-6;
        for r in [0.25, 0.7, 1.2, 1.55] {
            let (vp, _) = soft_repulsion(Vec3::new(r + h, 0.0, 0.0), eps, rc);
            let (vm, _) = soft_repulsion(Vec3::new(r - h, 0.0, 0.0), eps, rc);
            let (_, f) = soft_repulsion(Vec3::new(r, 0.0, 0.0), eps, rc);
            let num_f = -(vp - vm) / (2.0 * h);
            let err = (f.x - num_f).abs();
            assert!(err < 1e-5, "r={r}: analytic={} numeric={num_f}", f.x);
        }
    }
}
