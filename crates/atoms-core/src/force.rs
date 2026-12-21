use crate::config::{ForceConfig, SpeciesConfig};

/// Quintic smootherstep switching function going smoothly from 1 (t=0) to 0 (t=1)
/// with vanishing first and second derivatives at both endpoints (C^2 continuous).
///
/// Returns `(S(t), dS/dt)`.
#[inline]
pub fn smootherstep_down(t: f64) -> (f64, f64) {
    if t <= 0.0 {
        return (1.0, 0.0);
    }
    if t >= 1.0 {
        return (0.0, 0.0);
    }
    let t2 = t * t;
    let t3 = t2 * t;
    let s = 1.0 - 10.0 * t3 + 15.0 * t3 * t - 6.0 * t3 * t2;
    let ds = -30.0 * t2 + 60.0 * t3 - 30.0 * t3 * t;
    (s, ds)
}

/// Standard atomic radius derived from mass (constant 3D density: r ∝ m^(1/3)).
/// Calibrated for real atomic mass proportions (H=1 -> r=0.25, C=12 -> r=0.57, N=14 -> r=0.60, O=16 -> r=0.63).
/// Larger/heavier atoms automatically start core repulsion at a larger distance sigma_ij = r_i + r_j.
#[inline]
pub fn radius_from_mass(mass: f64) -> f64 {
    (0.25 * mass.max(0.05).cbrt()).clamp(0.18, 1.40)
}

/// Combined core contact distance sigma_ij = r_i + r_j.
#[inline]
pub fn pair_sigma(a: &SpeciesConfig, b: &SpeciesConfig) -> f64 {
    a.radius + b.radius
}

/// Core repulsion onset distance. When bonds are enabled, bondable pairs pull slightly
/// closer (`bond_core_shrink * sigma_ij`) into a merged core so nothing passes between them.
#[inline]
pub fn pair_repulsion_sigma(forces: &ForceConfig, a: &SpeciesConfig, b: &SpeciesConfig) -> f64 {
    let s = pair_sigma(a, b);
    if forces.enable_bonds && a.max_valence > 0.0 && b.max_valence > 0.0 {
        s * forces.bond_core_shrink.clamp(0.55, 1.0)
    } else {
        s
    }
}

/// Extra π-bond energy factor for a double bond (`1.0` for single bond, `1.62` for double bond).
/// Real chemistry analogy: C=C (614 kJ/mol) vs C-C (348 kJ/mol) -> +0.62× extra, so opening a
/// double bond to add an incoming H (C-H) is energetically preferred!
#[inline]
pub fn bond_multiplicity_factor(mult: u8) -> f64 {
    if mult >= 2 { 1.62 } else { 1.0 }
}

/// Pair covalent well depth D_ij (Pauling-inspired polarity + lone-pair weakening).
///
/// - Polar bonds (e.g. O-H, N-H, C-O) are significantly stronger via `polarity_boost * |chi_i - chi_j|`.
/// - Bonds between two strongly electronegative atoms (chi > 0.55, e.g. O-O peroxides)
///   are weakened via `en_repulsion`, so O pairs stay weaker than O-H (favoring H2O over
///   long -O-O-O- chains) while still allowing O2 pairs when isolated.
#[inline]
pub fn pair_well_depth(forces: &ForceConfig, a: &SpeciesConfig, b: &SpeciesConfig) -> f64 {
    if !forces.enable_bonds {
        return 0.0;
    }
    let chi_diff = (a.electronegativity - b.electronegativity).abs();
    let polar_factor = 1.0 + forces.polarity_boost * chi_diff;
    let ex_a = (a.electronegativity - 0.55).max(0.0);
    let ex_b = (b.electronegativity - 0.55).max(0.0);
    let en_factor = (1.0 - forces.en_repulsion * ex_a * ex_b).clamp(0.30, 1.0);
    forces.bond_depth * polar_factor * en_factor
}

/// Effective asymmetric exit-barrier multiplier for a locked pair `(a, b)`.
///
/// Weak bonds (e.g. `O-O` where `D_ij < bond_depth`) receive a proportionally
/// gentler exit barrier so they can still rearrange, while normal and polar bonds
/// (e.g. `C-C`, `C-H`, `O-H`) receive the full `bond_lock_mult` barrier.
#[inline]
pub fn pair_lock_multiplier(forces: &ForceConfig, a: &SpeciesConfig, b: &SpeciesConfig) -> f64 {
    let m = forces.bond_lock_mult.max(1.0);
    if m <= 1.0 || forces.bond_depth <= 0.0 {
        return 1.0;
    }
    let d_ij = pair_well_depth(forces, a, b);
    let ratio = (d_ij / forces.bond_depth).clamp(0.0, 1.0);
    1.0 + (m - 1.0) * ratio
}

/// Pair bond-order outer cutoff r_b = rep_sigma_ij + bond_outer.
/// Anchoring the bond-order inner edge to `rep_sigma_ij` removes the flat plateau
/// between core contact and `sigma_ij`, keeping bonded atoms tightly nestled together.
#[inline]
pub fn pair_bond_cutoff(forces: &ForceConfig, a: &SpeciesConfig, b: &SpeciesConfig) -> f64 {
    pair_repulsion_sigma(forces, a, b) + forces.bond_outer
}

/// Smooth soft-sphere repulsion:
///
///   V_rep(r) = epsilon_rep * (1 - r / sigma)^4   for r < sigma
///
/// Returns `(potential, dV_dr)`. Note force on i from j is `-dV_dr * (r_i - r_j) / r`.
#[inline(always)]
pub fn soft_repulsion_scalar(r: f64, epsilon: f64, sigma: f64) -> (f64, f64) {
    if r >= sigma || sigma <= 0.0 || epsilon == 0.0 {
        return (0.0, 0.0);
    }
    let s = 1.0 - r / sigma;
    let s2 = s * s;
    let v = epsilon * s2 * s2;
    let dv_dr = -(4.0 * epsilon / sigma) * s2 * s;
    (v, dv_dr)
}

/// Continuous bond-order function b_ij(r) in [0, 1].
/// Equals 1 for r <= sigma and drops smoothly (C^2) to 0 at r = sigma + bond_outer.
///
/// Returns `(b, db_dr)`.
#[inline]
pub fn bond_order(r: f64, sigma: f64, outer: f64) -> (f64, f64) {
    if outer <= 0.0 || r >= sigma + outer {
        return (0.0, 0.0);
    }
    if r <= sigma {
        return (1.0, 0.0);
    }
    let t = (r - sigma) / outer;
    let (s, ds_dt) = smootherstep_down(t);
    (s, ds_dt / outer)
}

/// Smoothly cut-off softened Coulomb kernel:
///
///   g(r) = k_e * S(r / elec_cutoff) / sqrt(r^2 + a^2)
///
/// Returns `(g(r), dg_dr)`.
#[inline]
pub fn elec_kernel(r: f64, k_e: f64, softening: f64, cutoff: f64) -> (f64, f64) {
    if k_e == 0.0 || r >= cutoff {
        return (0.0, 0.0);
    }
    let denom_sq = r * r + softening * softening;
    let denom = denom_sq.sqrt();
    let inv_denom = 1.0 / denom;
    let (sw, dsw_dt) = smootherstep_down(r / cutoff);
    let dsw_dr = dsw_dt / cutoff;

    let g = k_e * sw * inv_denom;
    let dg_dr = k_e * (dsw_dr * inv_denom - sw * r * inv_denom / denom_sq);
    (g, dg_dr)
}

/// Bare pair potential V_bare(r) = V_rep(r) - D_ij * b_ij(r).
/// Used for plotting the textbook potential well curve.
pub fn bare_pair_potential(
    forces: &ForceConfig,
    a: &SpeciesConfig,
    b: &SpeciesConfig,
    r: f64,
) -> f64 {
    let sigma = pair_repulsion_sigma(forces, a, b);
    let (v_rep, _) = soft_repulsion_scalar(r, forces.repulsion_epsilon, sigma);
    let mut v = v_rep;
    if forces.enable_bonds {
        let d_ij = pair_well_depth(forces, a, b);
        let (bo, _) = bond_order(r, sigma, forces.bond_outer);
        v -= d_ij * bo;
    }
    v
}

/// Smooth C^inf quasi-exclusive valence over-coordination barrier:
///
///   V_val(C) = k_val * softplus(C - V_max, w)
///
/// Unlike a quadratic penalty (which has ZERO initial slope at C = V_max and lets
/// atoms sneakily double-bond), the softplus ramp jumps smoothly over width `w`
/// from slope ~0 (free slot) to slope ~k_val (> bond depth, blocking extra bonds
/// unless an incoming collision displaces an existing bond partner).
///
/// Returns `(energy, dV_dC)`.
#[inline(always)]
pub fn valence_barrier(coord: f64, max_valence: f64, k_val: f64, softness: f64) -> (f64, f64) {
    if k_val <= 0.0 {
        return (0.0, 0.0);
    }
    let w = softness.max(0.01);
    // Offset the ramp slightly past exact `max_valence` so a perfectly saturated
    // molecule (e.g. H2O at C_O=2.0, CH4 at C_C=4.0) does NOT suffer half-slope
    // self-repulsion pushing its last bond back open, while any extra intruder
    // (C > max_valence + 0.12) immediately hits the full exclusive wall.
    let x = coord - (max_valence + 0.12);
    let u = x / w;
    let (sp_e, sp_d) = if u > 24.0 {
        (x, 1.0)
    } else if u < -24.0 {
        (0.0, 0.0)
    } else {
        let eu = u.exp();
        let one_plus_eu = 1.0 + eu;
        (w * one_plus_eu.ln(), eu / one_plus_eu)
    };
    // Add a smooth quadratic reinforcement above the offset so 3-body pileups cannot overwhelm the wall.
    let over = x.max(0.0);
    let energy = k_val * (sp_e + 1.5 * over * over);
    let deriv = k_val * (sp_d + 3.0 * over);
    (energy, deriv)
}

/// Effective pair potential seen by two atoms considering their *external*
/// coordination (excluding this pair) and current partial charges.
///
/// Shows visually how valence exclusivity flips a taken slot into a repulsive barrier
/// or lowers the escape energy needed to break/swap a bond!
pub fn effective_pair_potential(
    forces: &ForceConfig,
    a: &SpeciesConfig,
    b: &SpeciesConfig,
    ext_coord_a: f64,
    ext_coord_b: f64,
    charge_a: f64,
    charge_b: f64,
    r: f64,
) -> f64 {
    let sigma = pair_repulsion_sigma(forces, a, b);
    let (v_rep, _) = soft_repulsion_scalar(r, forces.repulsion_epsilon, sigma);
    let mut v = v_rep;

    if forces.enable_bonds {
        let d_ij = pair_well_depth(forces, a, b);
        let (bo, _) = bond_order(r, sigma, forces.bond_outer);
        v -= d_ij * bo;

        // Incremental smooth-exclusive valence barrier change caused by adding bond order `bo`.
        let k = forces.valence_stiffness;
        let w = forces.valence_softness;
        let (va_with, _) = valence_barrier(ext_coord_a + bo, a.max_valence, k, w);
        let (va_without, _) = valence_barrier(ext_coord_a, a.max_valence, k, w);
        let (vb_with, _) = valence_barrier(ext_coord_b + bo, b.max_valence, k, w);
        let (vb_without, _) = valence_barrier(ext_coord_b, b.max_valence, k, w);
        v += (va_with - va_without) + (vb_with - vb_without);
    }

    if forces.enable_electrostatics {
        let (g, _) = elec_kernel(r, forces.elec_strength, forces.elec_softening, forces.elec_cutoff);
        v += charge_a * charge_b * g;
    }

    v
}

/// Plug-and-play force term contract so new potentials (Morse, Lennard-Jones,
/// dipole, hydrogen bonds, magnetic, angular bending, ...) can be registered
/// and composed cleanly without rewriting the Velocity Verlet integrator.
pub trait ForceTerm: Send + Sync {
    fn id(&self) -> &'static str;
    fn label(&self) -> &'static str;
    fn enabled(&self, cfg: &ForceConfig) -> bool;
    /// Pairwise scalar contribution `(potential, dV_dr)` at separation `r`.
    fn pair_potential(&self, cfg: &ForceConfig, a: &SpeciesConfig, b: &SpeciesConfig, r: f64) -> (f64, f64);
}

pub struct SoftRepulsionTerm;

impl ForceTerm for SoftRepulsionTerm {
    fn id(&self) -> &'static str {
        "soft_repulsion"
    }
    fn label(&self) -> &'static str {
        "Core soft-sphere repulsion"
    }
    fn enabled(&self, cfg: &ForceConfig) -> bool {
        cfg.repulsion_epsilon > 0.0
    }
    fn pair_potential(&self, cfg: &ForceConfig, a: &SpeciesConfig, b: &SpeciesConfig, r: f64) -> (f64, f64) {
        soft_repulsion_scalar(r, cfg.repulsion_epsilon, pair_sigma(a, b))
    }
}

pub struct CovalentBondTerm;

impl ForceTerm for CovalentBondTerm {
    fn id(&self) -> &'static str {
        "covalent_bond_order"
    }
    fn label(&self) -> &'static str {
        "Covalent bond-order well (Pauling polarity)"
    }
    fn enabled(&self, cfg: &ForceConfig) -> bool {
        cfg.enable_bonds && cfg.bond_depth > 0.0
    }
    fn pair_potential(&self, cfg: &ForceConfig, a: &SpeciesConfig, b: &SpeciesConfig, r: f64) -> (f64, f64) {
        let sigma = pair_repulsion_sigma(cfg, a, b);
        let d_ij = pair_well_depth(cfg, a, b);
        let (bo, dbo_dr) = bond_order(r, sigma, cfg.bond_outer);
        (-d_ij * bo, -d_ij * dbo_dr)
    }
}

/// Default plug-and-play pairwise force registry.
pub fn builtin_force_terms() -> Vec<Box<dyn ForceTerm>> {
    vec![Box::new(SoftRepulsionTerm), Box::new(CovalentBondTerm)]
}

/// Smooth 1D wall repulsion pushing toward +direction when `dist < cutoff`.
#[inline(always)]
pub fn soft_wall_1d(dist: f64, epsilon: f64, cutoff: f64) -> (f64, f64) {
    if dist >= cutoff || epsilon == 0.0 {
        return (0.0, 0.0);
    }
    let clamped = dist.max(0.0);
    let s = 1.0 - clamped / cutoff;
    let s2 = s * s;
    let potential = epsilon * s2 * s2;
    let force = (4.0 * epsilon / cutoff) * s2 * s;
    if dist < 0.0 {
        let extra = -dist;
        let k = 4.0 * epsilon / cutoff;
        return (potential + k * extra + 0.5 * k * extra * extra, force + k * extra);
    }
    (potential, force)
}
