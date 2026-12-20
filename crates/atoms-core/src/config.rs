use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryMode {
    /// Smooth repulsive walls (conserves total energy).
    SoftWalls,
    /// Periodic torus box (conserves both total energy and linear momentum).
    Periodic,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RepulsionConfig {
    /// Potential strength epsilon (energy units).
    pub epsilon: f64,
    /// Interaction cutoff distance r_c (length units).
    pub cutoff: f64,
}

impl Default for RepulsionConfig {
    fn default() -> Self {
        Self {
            epsilon: 8.0,
            cutoff: 1.6,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WallConfig {
    /// Wall potential strength epsilon_w (energy units).
    pub epsilon: f64,
    /// Distance from each wall where smooth repulsion starts.
    pub cutoff: f64,
}

impl Default for WallConfig {
    fn default() -> Self {
        Self {
            epsilon: 12.0,
            cutoff: 1.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SimConfig {
    /// 2 for 2D mode (z fixed at 0), 3 for 3D mode.
    pub dimension: u8,
    pub seed: u64,
    pub particle_count: usize,
    /// Domain extent [Lx, Ly, Lz]. In 2D mode Lz is ignored.
    pub box_size: [f64; 3],
    pub dt: f64,
    pub initial_speed: f64,
    pub mass: f64,
    pub boundary: BoundaryMode,
    #[serde(default)]
    pub repulsion: RepulsionConfig,
    #[serde(default)]
    pub wall: WallConfig,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            dimension: 2,
            seed: 42,
            particle_count: 64,
            box_size: [20.0, 20.0, 20.0],
            dt: 0.005,
            initial_speed: 2.0,
            mass: 1.0,
            boundary: BoundaryMode::SoftWalls,
            repulsion: RepulsionConfig::default(),
            wall: WallConfig::default(),
        }
    }
}

impl SimConfig {
    pub fn from_toml_file(path: impl AsRef<Path>) -> Result<Self, Box<dyn std::error::Error>> {
        let text = fs::read_to_string(path)?;
        let cfg: Self = toml::from_str(&text)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.dimension != 2 && self.dimension != 3 {
            return Err(format!("dimension must be 2 or 3, got {}", self.dimension));
        }
        if self.particle_count == 0 {
            return Err("particle_count must be > 0".into());
        }
        if self.dt <= 0.0 || !self.dt.is_finite() {
            return Err("dt must be positive and finite".into());
        }
        if self.mass <= 0.0 || !self.mass.is_finite() {
            return Err("mass must be positive and finite".into());
        }
        if self.repulsion.cutoff <= 0.0 || self.repulsion.epsilon < 0.0 {
            return Err("repulsion cutoff must be > 0 and epsilon >= 0".into());
        }
        for (i, len) in self.box_size.iter().enumerate() {
            if self.dimension == 2 && i == 2 {
                continue;
            }
            if *len <= 0.0 || !len.is_finite() {
                return Err(format!("box_size[{i}] must be positive and finite"));
            }
        }
        if self.boundary == BoundaryMode::SoftWalls {
            if self.wall.cutoff <= 0.0 || self.wall.epsilon < 0.0 {
                return Err("wall cutoff must be > 0 and epsilon >= 0".into());
            }
            if self.box_size[0] <= 2.0 * self.wall.cutoff
                || self.box_size[1] <= 2.0 * self.wall.cutoff
                || (self.dimension == 3 && self.box_size[2] <= 2.0 * self.wall.cutoff)
            {
                return Err("box_size must be larger than 2 * wall.cutoff".into());
            }
        }
        Ok(())
    }
}
