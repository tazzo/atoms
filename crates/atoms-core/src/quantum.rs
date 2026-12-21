use crate::config::{BoundaryMode, ForceConfig, SimConfig};
use crate::force::{bond_order, pair_lock_multiplier, pair_repulsion_sigma, pair_well_depth};
use crate::rng::Rng;
use crate::sim::{BondMap, LockedBond};
use crate::vec::Vec3;

/// Outcome summary for one quantum exchange scan pass.
#[derive(Clone, Copy, Debug, Default)]
pub struct QuantumPassResult {
    pub accepted: u64,
    pub uphill: u64,
}

#[inline]
fn ordered(a: usize, b: usize) -> (usize, usize) {
    if a < b { (a, b) } else { (b, a) }
}

#[inline]
fn min_image(d: f64, len: f64) -> f64 {
    if d > 0.5 * len {
        d - len
    } else if d < -0.5 * len {
        d + len
    } else {
        d
    }
}

#[inline]
fn pair_delta(a: Vec3, b: Vec3, is_2d: bool, is_periodic: bool, box_size: [f64; 3]) -> Vec3 {
    let mut d = a - b;
    if is_periodic {
        d.x = min_image(d.x, box_size[0]);
        d.y = min_image(d.y, box_size[1]);
        if !is_2d {
            d.z = min_image(d.z, box_size[2]);
        }
    }
    if is_2d {
        d.zero_z();
    }
    d
}

/// Evaluates probabilistic 4-body bond swaps `(a-b) + (c-d) -> (a-c) + (b-d)` inside the
/// quantum action sphere (`forces.quantum_radius`), keeping all 4 atoms' bond counts complete
/// and conserving total energy and linear momentum exactly via the `E_stored` bond reservoir.
///
/// Design:
/// - Biased toward lower-energy configurations (downhill "click" accepted with high probability).
/// - Rare uphill tunneling events occur with Metropolis probability `exp(-beta * dE)`.
/// - Only swaps whose potential energy difference fits strictly inside the pair's `E_stored`
///   reservoir are executed, guaranteeing exact zero-drift conservation.
pub fn run_quantum_exchange(
    config: &SimConfig,
    positions: &[Vec3],
    species_ids: &[usize],
    charges: &[f64],
    locked: &mut BondMap,
    rng: &mut Rng,
) -> QuantumPassResult {
    let mut res = QuantumPassResult::default();
    let forces: &ForceConfig = &config.forces;
    if !forces.enable_bonds || !forces.enable_quantum_exchange || locked.len() < 2 {
        return res;
    }

    let is_2d = config.dimension == 2;
    let is_periodic = config.boundary == BoundaryMode::Periodic;
    let box_size = config.box_size;
    let q_rad = forces.quantum_radius;
    let q_rad_sq = q_rad * q_rad;

    // Collect single locked bonds only (double bonds preserve their own pi-bond channel).
    let mut singles: Vec<((usize, usize), Vec3, f64)> = Vec::with_capacity(locked.len());
    for (&(a, b), lb) in locked.iter() {
        if lb.multiplicity != 1 {
            continue;
        }
        let dab = pair_delta(positions[a], positions[b], is_2d, is_periodic, box_size);
        let mid = positions[b] + dab * 0.5;
        singles.push(((a, b), mid, lb.stored));
    }
    if singles.len() < 2 {
        return res;
    }

    let mut used = vec![false; positions.len()];
    let max_checks = 48usize;
    let mut checks = 0usize;

    for idx_u in 0..singles.len() {
        if checks >= max_checks {
            break;
        }
        let ((a, b), mid1, s1) = singles[idx_u];
        if used[a] || used[b] || !locked.contains_key(&(a, b)) {
            continue;
        }
        for idx_v in (idx_u + 1)..singles.len() {
            if checks >= max_checks {
                break;
            }
            let ((c, d), mid2, s2) = singles[idx_v];
            if a == c || a == d || b == c || b == d || used[c] || used[d] {
                continue;
            }
            let dm = pair_delta(mid1, mid2, is_2d, is_periodic, box_size);
            if dm.norm_sq() > q_rad_sq {
                continue;
            }
            checks += 1;

            // Try both possible pairings: (a-c, b-d) and (a-d, b-c).
            let candidates = [((a, c), (b, d)), ((a, d), (b, c))];
            for (k1_raw, k2_raw) in candidates {
                let k1 = ordered(k1_raw.0, k1_raw.1);
                let k2 = ordered(k2_raw.0, k2_raw.1);
                if locked.contains_key(&k1) || locked.contains_key(&k2) {
                    continue;
                }

                let (bo1, d1_eff, d1_base) = locked_bond_eval(forces, config, positions, species_ids, k1.0, k1.1, is_2d, is_periodic, box_size);
                let (bo2, d2_eff, d2_base) = locked_bond_eval(forces, config, positions, species_ids, k2.0, k2.1, is_2d, is_periodic, box_size);
                // Require substantial overlap (bo >= 0.45) so distant 1,3 ring neighbors
                // (e.g. inside benzene/toluene at bo ~ 0.25) do not self-swap across the ring.
                if bo1 < 0.45 || bo2 < 0.45 {
                    continue;
                }

                let (bo_old1, d_old1_eff, d_old1_base) = locked_bond_eval(forces, config, positions, species_ids, a, b, is_2d, is_periodic, box_size);
                let (bo_old2, d_old2_eff, d_old2_base) = locked_bond_eval(forces, config, positions, species_ids, c, d, is_2d, is_periodic, box_size);

                // Exact covalent potential change accounting for the fact that unlocked pairs
                // ALREADY contribute `-d_base * bo`: locking adds `-(d_eff - d_base) * bo`,
                // unlocking adds `+(d_eff - d_base) * bo`.
                let delta_pe_bond = (d_old1_eff - d_old1_base) * bo_old1
                    + (d_old2_eff - d_old2_base) * bo_old2
                    - (d1_eff - d1_base) * bo1
                    - (d2_eff - d2_base) * bo2;

                // Score preference uses full well-depth difference so swaps remain biased toward stronger bonds.
                let score_pe = -(d1_eff * bo1 + d2_eff * bo2) + (d_old1_eff * bo_old1 + d_old2_eff * bo_old2);

                // Small dipole preference bias (for scoring probability; exact ledger uses delta_pe_bond).
                let q_bias = 0.25
                    * (charges[k1.0] * charges[k1.1] + charges[k2.0] * charges[k2.1]
                        - charges[a] * charges[b]
                        - charges[c] * charges[d]);
                let score_de = score_pe + q_bias;

                let accept_prob = if score_de <= 0.0 {
                    0.85
                } else {
                    (-forces.quantum_beta * score_de).exp().min(0.35)
                };

                if rng.next_f64() >= accept_prob {
                    continue;
                }

                // Exact conservation check: total stored reservoir must absorb `delta_pe_bond`.
                let total_stored_after = (s1 + s2) - delta_pe_bond;
                if total_stored_after < 0.0 {
                    continue;
                }

                let w_sum = (d1_eff * bo1 + d2_eff * bo2).max(1e-9);
                let st1 = total_stored_after * (d1_eff * bo1) / w_sum;
                let st2 = total_stored_after - st1;

                locked.remove(&(a, b));
                locked.remove(&(c, d));
                locked.insert(k1, LockedBond { stored: st1, multiplicity: 1 });
                locked.insert(k2, LockedBond { stored: st2, multiplicity: 1 });
                used[a] = true;
                used[b] = true;
                used[c] = true;
                used[d] = true;
                res.accepted += 1;
                if score_de > 0.0 {
                    res.uphill += 1;
                }
                break;
            }
        }
    }

    res
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn locked_bond_eval(
    forces: &ForceConfig,
    config: &SimConfig,
    positions: &[Vec3],
    species_ids: &[usize],
    i: usize,
    j: usize,
    is_2d: bool,
    is_periodic: bool,
    box_size: [f64; 3],
) -> (f64, f64, f64) {
    let si = &config.species[species_ids[i]];
    let sj = &config.species[species_ids[j]];
    let delta = pair_delta(positions[i], positions[j], is_2d, is_periodic, box_size);
    let r = delta.norm();
    let (bo, _) = bond_order(r, pair_repulsion_sigma(forces, si, sj), forces.bond_outer);
    let d_base = pair_well_depth(forces, si, sj);
    let d_eff = d_base * pair_lock_multiplier(forces, si, sj);
    (bo, d_eff, d_base)
}
