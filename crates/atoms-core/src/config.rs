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
pub struct SpeciesConfig {
    pub symbol: String,
    pub name: String,
    pub mass: f64,
    pub radius: f64,
    pub max_valence: f64,
    pub electronegativity: f64,
    /// Preferred bond angle in degrees (e.g. O=104.5° tetrahedral water, N=107°, C=109.5°, H=0).
    #[serde(default)]
    pub preferred_angle_deg: f64,
    /// Angular spring stiffness k_theta (0 = isotropic; O strong, N medium, C gentler/flexible).
    #[serde(default)]
    pub angle_stiffness: f64,
    /// Whether this species can participate in double bonds (e.g. C=C, C=O).
    #[serde(default)]
    pub allow_double_bond: bool,
    pub color: [f32; 3],
    pub count: usize,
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
            epsilon: 16.0,
            cutoff: 1.1,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ForceConfig {
    pub enable_bonds: bool,
    pub enable_electrostatics: bool,
    /// Short-range core repulsion strength epsilon_rep.
    pub repulsion_epsilon: f64,
    /// Base covalent well depth D_e (energy stored per full bond).
    pub bond_depth: f64,
    /// Extra bond stabilization per unit electronegativity difference (Pauling-like polarity boost).
    #[serde(default = "default_polarity_boost")]
    pub polarity_boost: f64,
    /// Weakening factor when BOTH atoms are strongly electronegative (chi > 0.55), e.g. O-O peroxides.
    #[serde(default = "default_en_repulsion")]
    pub en_repulsion: f64,
    /// Extra distance beyond (r_i + r_j) where bond order decays smoothly to 0.
    pub bond_outer: f64,
    /// Over-coordination penalty stiffness k_val (limits bonds to max_valence).
    /// Values > max pair well depth make bonds quasi-exclusive.
    pub valence_stiffness: f64,
    /// Transition width w for the smooth exclusive valence barrier (smaller = stricter).
    #[serde(default = "default_valence_softness")]
    pub valence_softness: f64,
    /// When true, forming a bond snaps/damps relative radial motion and stores the
    /// removed kinetic energy inside the bond (exact energy + momentum conservation).
    #[serde(default = "default_enable_snap")]
    pub enable_snap: bool,
    /// Fraction of radial approach velocity removed on snap capture in [0, 1].
    #[serde(default = "default_snap_damping")]
    pub snap_damping: f64,
    /// Asymmetric exit-barrier multiplier for locked bonds (>= 1.0).
    /// Entering a bond uses depth D_ij; once locked, pulling it back out climbs
    /// `bond_lock_mult * D_ij` (with exact zero-step energy banked in `E_stored`
    /// and released back cleanly upon bond breaking).
    #[serde(default = "default_bond_lock_mult")]
    pub bond_lock_mult: f64,
    /// Medium-range Coulomb coupling constant k_e.
    pub elec_strength: f64,
    /// Partial charge transferred per unit bond order and electronegativity diff.
    pub charge_transfer: f64,
    /// Softening radius a in 1 / sqrt(r^2 + a^2).
    pub elec_softening: f64,
    /// Smooth cutoff radius for medium-range electrostatics.
    pub elec_cutoff: f64,
    /// Enable per-element angular bond-direction springs (O~104.5°, N~107°, C~109.5° gentle).
    #[serde(default = "default_enable_angles")]
    pub enable_angles: bool,
    /// Enable carbon/oxygen double bonds (order 2, counts as 2 valence slots; +0.62× D_ij pi bond).
    #[serde(default = "default_enable_double_bonds")]
    pub enable_double_bonds: bool,
    /// Merged-core repulsion factor for bondable pairs (e.g. 0.78 pulls bonded cores closer
    /// so nothing passes between them).
    #[serde(default = "default_bond_core_shrink")]
    pub bond_core_shrink: f64,
    /// Enable probabilistic 4-body quantum bond exchange inside proximity sphere.
    #[serde(default = "default_enable_quantum")]
    pub enable_quantum_exchange: bool,
    /// Quantum action sphere radius around bond midpoints.
    #[serde(default = "default_quantum_radius")]
    pub quantum_radius: f64,
    /// Inverse temperature beta for Metropolis uphill tunneling probability `exp(-beta * dE)`.
    #[serde(default = "default_quantum_beta")]
    pub quantum_beta: f64,
    /// Evaluate quantum bond exchanges every `quantum_interval` steps.
    #[serde(default = "default_quantum_interval")]
    pub quantum_interval: u64,
    /// Uniform downward gravitational acceleration along -Y (active in SoftWalls mode only;
    /// skipped in Periodic mode so vertical wraparound never breaks energy conservation).
    #[serde(default)]
    pub gravity: f64,
}

fn default_polarity_boost() -> f64 {
    0.85
}

fn default_en_repulsion() -> f64 {
    7.5
}

fn default_valence_softness() -> f64 {
    0.045
}

fn default_enable_snap() -> bool {
    true
}

fn default_snap_damping() -> f64 {
    0.94
}

fn default_bond_lock_mult() -> f64 {
    2.0
}

fn default_enable_angles() -> bool {
    true
}

fn default_enable_double_bonds() -> bool {
    true
}

fn default_bond_core_shrink() -> f64 {
    0.78
}

fn default_enable_quantum() -> bool {
    true
}

fn default_quantum_radius() -> f64 {
    2.15
}

fn default_quantum_beta() -> f64 {
    0.9
}

fn default_quantum_interval() -> u64 {
    60
}

impl Default for ForceConfig {
    fn default() -> Self {
        Self {
            enable_bonds: true,
            enable_electrostatics: true,
            repulsion_epsilon: 30.0,
            bond_depth: 9.0,
            polarity_boost: default_polarity_boost(),
            en_repulsion: default_en_repulsion(),
            bond_outer: 0.38,
            valence_stiffness: 38.0,
            valence_softness: default_valence_softness(),
            enable_snap: default_enable_snap(),
            snap_damping: default_snap_damping(),
            bond_lock_mult: default_bond_lock_mult(),
            elec_strength: 12.0,
            charge_transfer: 0.80,
            elec_softening: 0.65,
            elec_cutoff: 6.5,
            enable_angles: default_enable_angles(),
            enable_double_bonds: default_enable_double_bonds(),
            bond_core_shrink: default_bond_core_shrink(),
            enable_quantum_exchange: default_enable_quantum(),
            quantum_radius: default_quantum_radius(),
            quantum_beta: default_quantum_beta(),
            quantum_interval: default_quantum_interval(),
            gravity: 0.0,
        }
    }
}

impl ForceConfig {
    /// Maximum interaction cutoff needed by the neighbor cell list.
    pub fn max_cutoff(&self, max_radius: f64) -> f64 {
        let bond_cut = 2.0 * max_radius + self.bond_outer;
        let rep_cut = 2.0 * max_radius;
        let mut rc = rep_cut;
        if self.enable_bonds {
            rc = rc.max(bond_cut);
        }
        if self.enable_electrostatics {
            rc = rc.max(self.elec_cutoff);
        }
        rc
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MoleculeSpawn {
    pub template_id: String,
    pub count: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SimConfig {
    /// 2 for 2D mode (z fixed at 0), 3 for 3D mode.
    pub dimension: u8,
    pub seed: u64,
    /// Domain extent [Lx, Ly, Lz]. In 2D mode Lz is ignored.
    pub box_size: [f64; 3],
    pub dt: f64,
    pub initial_speed: f64,
    pub boundary: BoundaryMode,
    #[serde(default)]
    pub wall: WallConfig,
    #[serde(default)]
    pub forces: ForceConfig,
    pub species: Vec<SpeciesConfig>,
    /// Pre-built intact molecules spawned alongside free atoms at start/reset.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub molecules: Vec<MoleculeSpawn>,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self::carbohydrates()
    }
}

impl SimConfig {
    /// Default three-species carbohydrate / organic sandbox (CHO: H=1, C=12, O=16 — no Nitrogen).
    /// Balanced H-rich stoichiometry favors complete saturated molecules (H2O, CH4, CH3OH, H2, C2H6).
    pub fn carbohydrates() -> Self {
        Self {
            dimension: 2,
            seed: 42,
            box_size: [32.0, 32.0, 32.0],
            dt: 0.0011,
            initial_speed: 0.85,
            boundary: BoundaryMode::SoftWalls,
            wall: WallConfig {
                epsilon: 24.0,
                cutoff: 1.1,
            },
            forces: ForceConfig::default(),
            species: vec![
                SpeciesConfig {
                    symbol: "H".into(),
                    name: "Hydrogen (1-bond)".into(),
                    mass: 1.0,
                    radius: crate::force::radius_from_mass(1.0),
                    max_valence: 1.0,
                    electronegativity: 0.20,
                    preferred_angle_deg: 0.0,
                    angle_stiffness: 0.0,
                    allow_double_bond: false,
                    color: [0.95, 0.96, 0.98],
                    count: 120,
                },
                SpeciesConfig {
                    symbol: "C".into(),
                    name: "Carbon (4-bond)".into(),
                    mass: 12.0,
                    radius: crate::force::radius_from_mass(12.0),
                    max_valence: 4.0,
                    electronegativity: 0.50,
                    preferred_angle_deg: 109.5,
                    angle_stiffness: 8.0,
                    allow_double_bond: true,
                    color: [0.30, 0.32, 0.37],
                    count: 25,
                },
                SpeciesConfig {
                    symbol: "O".into(),
                    name: "Oxygen (2-bond)".into(),
                    mass: 16.0,
                    radius: crate::force::radius_from_mass(16.0),
                    max_valence: 2.0,
                    electronegativity: 0.85,
                    preferred_angle_deg: 104.5,
                    angle_stiffness: 12.0,
                    allow_double_bond: true,
                    color: [0.96, 0.21, 0.23],
                    count: 35,
                },
            ],
            molecules: Vec::new(),
        }
    }
    /// Prototype 1 baseline: 100 identical atoms with smooth repulsion only.
    pub fn repulsion_only() -> Self {
        Self {
            dimension: 2,
            seed: 42,
            box_size: [28.0, 28.0, 28.0],
            dt: 0.004,
            initial_speed: 2.0,
            boundary: BoundaryMode::SoftWalls,
            wall: WallConfig::default(),
            forces: ForceConfig {
                enable_bonds: false,
                enable_electrostatics: false,
                repulsion_epsilon: 12.0,
                ..ForceConfig::default()
            },
            species: vec![SpeciesConfig {
                symbol: "A".into(),
                name: "Neutral sphere".into(),
                mass: 1.0,
                radius: crate::force::radius_from_mass(1.0),
                max_valence: 0.0,
                electronegativity: 0.5,
                preferred_angle_deg: 0.0,
                angle_stiffness: 0.0,
                allow_double_bond: false,
                color: [0.42, 0.72, 0.96],
                count: 100,
            }],
            molecules: Vec::new(),
        }
    }

    /// Two-species water chemistry sandbox (2:1 H=1 + O=16, real mass proportions).
    pub fn simple_bonding() -> Self {
        Self {
            dimension: 2,
            seed: 7,
            box_size: [36.0, 36.0, 36.0],
            dt: 0.0012,
            initial_speed: 1.0,
            boundary: BoundaryMode::SoftWalls,
            wall: WallConfig {
                epsilon: 24.0,
                cutoff: 1.1,
            },
            forces: ForceConfig::default(),
            species: vec![
                SpeciesConfig {
                    symbol: "H".into(),
                    name: "Hydrogen (1-bond)".into(),
                    mass: 1.0,
                    radius: crate::force::radius_from_mass(1.0),
                    max_valence: 1.0,
                    electronegativity: 0.20,
                    preferred_angle_deg: 0.0,
                    angle_stiffness: 0.0,
                    allow_double_bond: false,
                    color: [0.95, 0.96, 0.98],
                    count: 100,
                },
                SpeciesConfig {
                    symbol: "O".into(),
                    name: "Oxygen (2-bond)".into(),
                    mass: 16.0,
                    radius: crate::force::radius_from_mass(16.0),
                    max_valence: 2.0,
                    electronegativity: 0.85,
                    preferred_angle_deg: 104.5,
                    angle_stiffness: 12.0,
                    allow_double_bond: true,
                    color: [0.96, 0.21, 0.23],
                    count: 50,
                },
            ],
            molecules: Vec::new(),
        }
    }

    /// Four-species organic chemistry soup (CHON: H=1, C=12, N=14, O=16).
    pub fn organic_soup() -> Self {
        Self {
            dimension: 2,
            seed: 42,
            box_size: [40.0, 40.0, 40.0],
            dt: 0.0012,
            initial_speed: 1.0,
            boundary: BoundaryMode::SoftWalls,
            wall: WallConfig {
                epsilon: 24.0,
                cutoff: 1.1,
            },
            forces: ForceConfig::default(),
            species: vec![
                SpeciesConfig {
                    symbol: "H".into(),
                    name: "Hydrogen (1-bond)".into(),
                    mass: 1.0,
                    radius: crate::force::radius_from_mass(1.0),
                    max_valence: 1.0,
                    electronegativity: 0.20,
                    preferred_angle_deg: 0.0,
                    angle_stiffness: 0.0,
                    allow_double_bond: false,
                    color: [0.95, 0.96, 0.98],
                    count: 84,
                },
                SpeciesConfig {
                    symbol: "O".into(),
                    name: "Oxygen (2-bond)".into(),
                    mass: 16.0,
                    radius: crate::force::radius_from_mass(16.0),
                    max_valence: 2.0,
                    electronegativity: 0.85,
                    preferred_angle_deg: 104.5,
                    angle_stiffness: 12.0,
                    allow_double_bond: true,
                    color: [0.96, 0.21, 0.23],
                    count: 36,
                },
                SpeciesConfig {
                    symbol: "N".into(),
                    name: "Nitrogen (3-bond)".into(),
                    mass: 14.0,
                    radius: crate::force::radius_from_mass(14.0),
                    max_valence: 3.0,
                    electronegativity: 0.72,
                    preferred_angle_deg: 107.0,
                    angle_stiffness: 6.5,
                    allow_double_bond: true,
                    color: [0.22, 0.64, 1.00],
                    count: 30,
                },
                SpeciesConfig {
                    symbol: "C".into(),
                    name: "Carbon (4-bond)".into(),
                    mass: 12.0,
                    radius: crate::force::radius_from_mass(12.0),
                    max_valence: 4.0,
                    electronegativity: 0.50,
                    preferred_angle_deg: 109.5,
                    angle_stiffness: 8.0,
                    allow_double_bond: true,
                    color: [0.30, 0.32, 0.37],
                    count: 30,
                },
            ],
            molecules: Vec::new(),
        }
    }

    /// Two-species hydrocarbon sandbox (H=1 + C=12 for chains, branches, and rings).
    pub fn hydrocarbons() -> Self {
        Self {
            dimension: 2,
            seed: 13,
            box_size: [36.0, 36.0, 36.0],
            dt: 0.0012,
            initial_speed: 1.0,
            boundary: BoundaryMode::SoftWalls,
            wall: WallConfig {
                epsilon: 24.0,
                cutoff: 1.1,
            },
            forces: ForceConfig::default(),
            species: vec![
                SpeciesConfig {
                    symbol: "H".into(),
                    name: "Hydrogen (1-bond)".into(),
                    mass: 1.0,
                    radius: crate::force::radius_from_mass(1.0),
                    max_valence: 1.0,
                    electronegativity: 0.20,
                    preferred_angle_deg: 0.0,
                    angle_stiffness: 0.0,
                    allow_double_bond: false,
                    color: [0.95, 0.96, 0.98],
                    count: 100,
                },
                SpeciesConfig {
                    symbol: "C".into(),
                    name: "Carbon (4-bond)".into(),
                    mass: 12.0,
                    radius: crate::force::radius_from_mass(12.0),
                    max_valence: 4.0,
                    electronegativity: 0.50,
                    preferred_angle_deg: 109.5,
                    angle_stiffness: 8.0,
                    allow_double_bond: true,
                    color: [0.30, 0.32, 0.37],
                    count: 34,
                },
            ],
            molecules: Vec::new(),
        }
    }

    pub fn from_preset(name: &str) -> Option<Self> {
        match name {
            "repulsion" | "repulsion_only" => Some(Self::repulsion_only()),
            "simple" | "simple_bonding" | "water" => Some(Self::simple_bonding()),
            "hc" | "hydrocarbons" => Some(Self::hydrocarbons()),
            "cho" | "carbs" | "carbohydrates" => Some(Self::carbohydrates()),
            "organic" | "organic_soup" | "chon" => Some(Self::organic_soup()),
            _ => None,
        }
    }

    pub fn from_toml_file(path: impl AsRef<Path>) -> Result<Self, Box<dyn std::error::Error>> {
        let text = fs::read_to_string(path)?;
        let cfg: Self = toml::from_str(&text)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn to_toml_string(&self) -> Result<String, toml::ser::Error> {
        toml::to_string_pretty(self)
    }

    pub fn write_toml_file(&self, path: impl AsRef<Path>) -> Result<(), Box<dyn std::error::Error>> {
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(path, self.to_toml_string()?)?;
        Ok(())
    }

    /// Agent-friendly `--set key=value` override helper shared across CLI and Viewer.
    pub fn apply_set(&mut self, kv: &str) -> Result<(), String> {
        let (raw_key, val) = kv
            .split_once('=')
            .ok_or_else(|| format!("expected key=value, got '{kv}'"))?;
        let key = raw_key.trim();
        let val = val.trim();

        let parse_f64 = || val.parse::<f64>().map_err(|_| format!("invalid float for '{key}': '{val}'"));
        let parse_bool = || match val.to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => Ok(true),
            "0" | "false" | "no" | "off" => Ok(false),
            _ => Err(format!("invalid bool for '{key}': '{val}'")),
        };

        if let Some(rest) = key.strip_prefix("species.") {
            let (sym, field) = rest
                .split_once('.')
                .ok_or_else(|| format!("expected species.<SYMBOL>.<field>, got '{key}'"))?;
            return self.apply_species_spec(&format!("{sym}:{field}={val}"));
        }

        match key {
            "dimension" | "dim" => {
                self.dimension = val.parse::<u8>().map_err(|_| format!("invalid dimension: '{val}'"))?;
            }
            "seed" => {
                self.seed = val.parse::<u64>().map_err(|_| format!("invalid seed: '{val}'"))?;
            }
            "dt" => self.dt = parse_f64()?,
            "initial_speed" | "speed" => self.initial_speed = parse_f64()?,
            "boundary" => {
                self.boundary = match val {
                    "soft_walls" | "walls" => BoundaryMode::SoftWalls,
                    "periodic" | "torus" => BoundaryMode::Periodic,
                    _ => return Err(format!("invalid boundary '{val}' (use soft_walls|periodic)")),
                };
            }
            "box" | "box_size" => {
                let parts: Vec<&str> = val.split(['x', ',']).collect();
                match parts.as_slice() {
                    [s] => {
                        let v: f64 = s.parse().map_err(|_| format!("invalid box size: '{val}'"))?;
                        self.box_size = [v, v, v];
                    }
                    [x, y] => {
                        let vx: f64 = x.parse().map_err(|_| format!("invalid box x: '{val}'"))?;
                        let vy: f64 = y.parse().map_err(|_| format!("invalid box y: '{val}'"))?;
                        self.box_size = [vx, vy, vx.max(vy)];
                    }
                    [x, y, z] => {
                        let vx: f64 = x.parse().map_err(|_| format!("invalid box x: '{val}'"))?;
                        let vy: f64 = y.parse().map_err(|_| format!("invalid box y: '{val}'"))?;
                        let vz: f64 = z.parse().map_err(|_| format!("invalid box z: '{val}'"))?;
                        self.box_size = [vx, vy, vz];
                    }
                    _ => return Err(format!("invalid box format '{val}' (use L, WxH, or WxHxD)")),
                }
            }
            "wall.epsilon" | "wall_epsilon" => self.wall.epsilon = parse_f64()?,
            "wall.cutoff" | "wall_cutoff" => self.wall.cutoff = parse_f64()?,
            "enable_bonds" | "forces.enable_bonds" => self.forces.enable_bonds = parse_bool()?,
            "enable_electrostatics" | "forces.enable_electrostatics" => {
                self.forces.enable_electrostatics = parse_bool()?
            }
            "repulsion_epsilon" | "forces.repulsion_epsilon" => {
                self.forces.repulsion_epsilon = parse_f64()?
            }
            "bond_depth" | "forces.bond_depth" => self.forces.bond_depth = parse_f64()?,
            "polarity_boost" | "forces.polarity_boost" => self.forces.polarity_boost = parse_f64()?,
            "en_repulsion" | "forces.en_repulsion" => self.forces.en_repulsion = parse_f64()?,
            "bond_outer" | "forces.bond_outer" => self.forces.bond_outer = parse_f64()?,
            "valence_stiffness" | "forces.valence_stiffness" => {
                self.forces.valence_stiffness = parse_f64()?
            }
            "valence_softness" | "forces.valence_softness" => {
                self.forces.valence_softness = parse_f64()?
            }
            "enable_snap" | "forces.enable_snap" => {
                self.forces.enable_snap = parse_bool()?
            }
            "snap_damping" | "forces.snap_damping" => {
                self.forces.snap_damping = parse_f64()?
            }
            "bond_lock_mult" | "forces.bond_lock_mult" => {
                self.forces.bond_lock_mult = parse_f64()?
            }
            "elec_strength" | "forces.elec_strength" => self.forces.elec_strength = parse_f64()?,
            "charge_transfer" | "forces.charge_transfer" => {
                self.forces.charge_transfer = parse_f64()?
            }
            "elec_softening" | "forces.elec_softening" => self.forces.elec_softening = parse_f64()?,
            "elec_cutoff" | "forces.elec_cutoff" => self.forces.elec_cutoff = parse_f64()?,
            "enable_angles" | "forces.enable_angles" => self.forces.enable_angles = parse_bool()?,
            "enable_double_bonds" | "forces.enable_double_bonds" => {
                self.forces.enable_double_bonds = parse_bool()?
            }
            "bond_core_shrink" | "forces.bond_core_shrink" => {
                self.forces.bond_core_shrink = parse_f64()?
            }
            "enable_quantum_exchange" | "forces.enable_quantum_exchange" => {
                self.forces.enable_quantum_exchange = parse_bool()?
            }
            "quantum_radius" | "forces.quantum_radius" => {
                self.forces.quantum_radius = parse_f64()?
            }
            "quantum_beta" | "forces.quantum_beta" => self.forces.quantum_beta = parse_f64()?,
            "quantum_interval" | "forces.quantum_interval" => {
                self.forces.quantum_interval = val
                    .parse::<u64>()
                    .map_err(|_| format!("invalid u64 for '{key}': '{val}'"))?
            }
            "gravity" | "forces.gravity" => self.forces.gravity = parse_f64()?,
            _ => return Err(format!("unknown config key '{key}' (run with --list-keys)")),
        }
        Ok(())
    }

    /// Agent-friendly `--species SYMBOL:count=...,mass=...,radius=...,valence=...,chi=...,color=#rrggbb`.
    /// Updates an existing species with matching symbol, or appends a new one.
    pub fn apply_species_spec(&mut self, spec: &str) -> Result<(), String> {
        let (sym_raw, fields_str) = spec
            .split_once(':')
            .ok_or_else(|| format!("expected SYMBOL:k=v,..., got '{spec}'"))?;
        let sym = sym_raw.trim();
        if sym.is_empty() {
            return Err("species symbol cannot be empty".into());
        }

        let pos = self.species.iter().position(|s| s.symbol == sym);
        let idx = match pos {
            Some(i) => i,
            None => {
                self.species.push(SpeciesConfig {
                    symbol: sym.to_string(),
                    name: format!("Custom ({sym})"),
                    mass: 1.5,
                    radius: 0.42,
                    max_valence: 2.0,
                    electronegativity: 0.5,
                    color: [0.76, 0.56, 0.96],
                    preferred_angle_deg: 0.0,
                    angle_stiffness: 0.0,
                    allow_double_bond: false,
                    count: 20,
                });
                self.species.len() - 1
            }
        };

        let sp = &mut self.species[idx];
        let mut mass_changed = false;
        let mut explicit_radius = false;
        for pair in fields_str.split(',') {
            let pair = pair.trim();
            if pair.is_empty() {
                continue;
            }
            let (k, v) = pair
                .split_once('=')
                .ok_or_else(|| format!("expected k=v in species spec '{spec}', got '{pair}'"))?;
            let k = k.trim();
            let v = v.trim();
            match k {
                "count" => sp.count = v.parse().map_err(|_| format!("invalid count '{v}'"))?,
                "mass" => {
                    sp.mass = v.parse().map_err(|_| format!("invalid mass '{v}'"))?;
                    mass_changed = true;
                }
                "radius" => {
                    sp.radius = v.parse().map_err(|_| format!("invalid radius '{v}'"))?;
                    explicit_radius = true;
                }
                "valence" | "max_valence" => {
                    sp.max_valence = v.parse().map_err(|_| format!("invalid valence '{v}'"))?
                }
                "chi" | "electronegativity" => {
                    sp.electronegativity = v.parse().map_err(|_| format!("invalid chi '{v}'"))?
                }
                "name" => sp.name = v.to_string(),
                "color" => sp.color = parse_hex_color(v)?,
                _ => return Err(format!("unknown species field '{k}'")),
            }
        }
        if mass_changed && !explicit_radius {
            sp.radius = crate::force::radius_from_mass(sp.mass);
        }
        Ok(())
    }

    pub fn settable_keys_help() -> &'static str {
        "Settable keys for --set key=value:\n  \
         dimension (2|3), seed, dt, initial_speed, boundary (soft_walls|periodic), box (L|WxH|WxHxD)\n  \
         wall.epsilon, wall.cutoff\n  \
         enable_bonds, enable_electrostatics, repulsion_epsilon, bond_depth, polarity_boost, en_repulsion, bond_outer,\n  \
         valence_stiffness, valence_softness, enable_snap, snap_damping, bond_lock_mult, elec_strength, charge_transfer, elec_softening, elec_cutoff\n  \
         species.<SYMBOL>.<count|mass|radius|valence|chi|name|color>\n\
         Species shorthand:\n  \
         --species N:count=24,mass=2.2,radius=0.44,valence=3,chi=0.72,color=#b088ff"
    }

    pub fn total_particles(&self) -> usize {
        self.species.iter().map(|s| s.count).sum()
    }

    /// Total number of atoms contributed by pre-built `molecules` entries.
    pub fn total_template_atoms(&self) -> usize {
        let mut total = 0usize;
        for m in &self.molecules {
            if let Some(tpl) = crate::templates::find_molecule_template(&m.template_id) {
                total += tpl.atoms.len() * m.count;
            }
        }
        total
    }

    /// Ensures every element required by `tpl` exists in `self.species` (adding missing ones with `count = 0`).
    pub fn ensure_species_for_template(&mut self, tpl: &crate::templates::MoleculeTemplate) {
        for a in &tpl.atoms {
            if !self.species.iter().any(|s| s.symbol == a.symbol) {
                self.species.push(crate::templates::canonical_species(a.symbol, 0));
            }
        }
    }

    /// Agent-friendly `--molecule ID:COUNT` helper (e.g. `benzene:1`, `water:5`).
    pub fn apply_molecule_spec(&mut self, spec: &str) -> Result<(), String> {
        let (id, cnt_str) = spec
            .split_once(':')
            .unwrap_or((spec, "1"));
        let count: usize = cnt_str
            .trim()
            .parse()
            .map_err(|_| format!("invalid molecule count in '{spec}'"))?;
        let tpl = crate::templates::find_molecule_template(id)
            .ok_or_else(|| format!("unknown molecule template '{id}'"))?;
        self.ensure_species_for_template(&tpl);
        if let Some(existing) = self.molecules.iter_mut().find(|m| m.template_id == tpl.id) {
            existing.count = count;
        } else if count > 0 {
            self.molecules.push(MoleculeSpawn {
                template_id: tpl.id.to_string(),
                count,
            });
        }
        self.molecules.retain(|m| m.count > 0);
        Ok(())
    }

    pub fn max_radius(&self) -> f64 {
        self.species
            .iter()
            .map(|s| s.radius)
            .fold(0.2_f64, f64::max)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.dimension != 2 && self.dimension != 3 {
            return Err(format!("dimension must be 2 or 3, got {}", self.dimension));
        }
        for m in &self.molecules {
            if m.count > 0 {
                let tpl = crate::templates::find_molecule_template(&m.template_id)
                    .ok_or_else(|| format!("unknown molecule template '{}'", m.template_id))?;
                for a in &tpl.atoms {
                    if !self.species.iter().any(|s| s.symbol == a.symbol) {
                        return Err(format!(
                            "molecule '{}' requires species '{}' (missing from species list)",
                            tpl.id, a.symbol
                        ));
                    }
                }
            }
        }
        if self.species.is_empty() || (self.total_particles() == 0 && self.total_template_atoms() == 0) {
            return Err("must define at least one species or pre-built molecule with count > 0".into());
        }
        for s in &self.species {
            if s.mass <= 0.0 || !s.mass.is_finite() {
                return Err(format!("species '{}' mass must be positive", s.symbol));
            }
            if s.radius <= 0.0 || !s.radius.is_finite() {
                return Err(format!("species '{}' radius must be positive", s.symbol));
            }
            if s.max_valence < 0.0 || !s.max_valence.is_finite() {
                return Err(format!("species '{}' max_valence must be >= 0", s.symbol));
            }
        }
        if self.dt <= 0.0 || !self.dt.is_finite() {
            return Err("dt must be positive and finite".into());
        }
        if self.forces.repulsion_epsilon < 0.0 || self.forces.bond_depth < 0.0 || self.forces.bond_outer <= 0.0 {
            return Err("invalid repulsion/bond parameters".into());
        }
        if self.forces.valence_stiffness < 0.0
            || self.forces.valence_softness <= 0.0
            || !(0.0..=1.0).contains(&self.forces.snap_damping)
            || !(1.0..=5.0).contains(&self.forces.bond_lock_mult)
            || self.forces.elec_softening <= 0.0
            || self.forces.elec_cutoff <= 0.0
        {
            return Err("invalid valence/snap/electrostatic parameters".into());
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

fn parse_hex_color(s: &str) -> Result<[f32; 3], String> {
    let hex = s.strip_prefix('#').unwrap_or(s);
    if hex.len() != 6 {
        return Err(format!("color must be #RRGGBB, got '{s}'"));
    }
    let r = u8::from_str_radix(&hex[0..2], 16).map_err(|_| format!("invalid hex color '{s}'"))?;
    let g = u8::from_str_radix(&hex[2..4], 16).map_err(|_| format!("invalid hex color '{s}'"))?;
    let b = u8::from_str_radix(&hex[4..6], 16).map_err(|_| format!("invalid hex color '{s}'"))?;
    Ok([r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0])
}
