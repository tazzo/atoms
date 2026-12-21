use crate::vec::Vec3;

/// Smooth cosine-harmonic angular spring energy and exact analytic forces for a triplet `(i - j - k)`
/// centered on atom `j`:
///
///   V_ang = 0.5 * k_theta * b_ij * b_kj * (cos(theta) - cos(theta_0))^2
///
/// Properties:
/// - Smooth everywhere including collinear 180° (no `acos` singularity).
/// - Automatically fades to 0 as either bond breaks (`b -> 0`).
/// - Conserves linear momentum exactly (`F_j = -(F_i + F_k)`).
///
/// Returns `(energy, F_i, F_k)` where `r_i = pos[i] - pos[j]` and `r_k = pos[k] - pos[j]`
/// are minimum-image displacement vectors pointing outward from center `j`.
#[inline]
pub fn angular_spring_triplet(
    r_i: Vec3,
    len_i: f64,
    b_i: f64,
    db_i: f64,
    r_k: Vec3,
    len_k: f64,
    b_k: f64,
    db_k: f64,
    k_theta: f64,
    cos_target: f64,
) -> (f64, Vec3, Vec3) {
    if k_theta <= 0.0 || b_i <= 0.0 || b_k <= 0.0 || len_i <= 1e-10 || len_k <= 1e-10 {
        return (0.0, Vec3::ZERO, Vec3::ZERO);
    }
    let inv_i = 1.0 / len_i;
    let inv_k = 1.0 / len_k;
    let u = r_i * inv_i;
    let v = r_k * inv_k;
    let cos_t = u.dot(v).clamp(-1.0, 1.0);
    let diff = cos_t - cos_target;
    let half_k_d2 = 0.5 * k_theta * diff * diff;
    let w = b_i * b_k;
    let energy = half_k_d2 * w;

    // dV/d(cos_t) = k_theta * w * (cos_t - cos_target)
    let dv_dcos = k_theta * w * diff;
    // grad_i(cos_t) = (v - cos_t * u) / |r_i|
    let g_cos_i = (v - u * cos_t) * inv_i;
    let g_cos_k = (u - v * cos_t) * inv_k;

    // Product-rule bond-order weighting derivatives: dV/dr_i += 0.5*k*d^2 * b_k * db_i * u
    let f_i = -(g_cos_i * dv_dcos + u * (half_k_d2 * b_k * db_i));
    let f_k = -(g_cos_k * dv_dcos + v * (half_k_d2 * b_i * db_k));
    (energy, f_i, f_k)
}

/// Smooth, singularity-free 4-body planarity / torsion lock for a double bond `(i - j = k - l)`:
///
///   u = a_hat × b_hat,   v = b_hat × c_hat,   p = u × v
///   V_tors = 0.5 * k_phi * b_ij * b_jk * b_kl * |p|^2
///          = 0.5 * k_phi * b_ij * b_jk * b_kl * sin^2(theta_ijk) * sin^2(theta_jkl) * sin^2(phi)
///
/// Properties:
/// - Zero energy at both 0° (*cis*) and 180° (*trans*) planar configurations; peak at 90° twist.
/// - Completely C^infinity smooth everywhere, including collinear 180° bends (no `1/sin(theta)`
///   gimbal-lock force spike ever!).
/// - Automatically fades smoothly to 0 as any of the three bonds breaks (`b -> 0`).
/// - Conserves total linear momentum identically (`F_i + F_j + F_k + F_l == 0`).
///
/// Input vectors:
/// - `a = pos[i] - pos[j]` (`len_a`, `b_a`, `db_a`)
/// - `b = pos[k] - pos[j]` (`len_b`, `b_b`, `db_b`) — central double bond axis
/// - `c = pos[l] - pos[k]` (`len_c`, `b_c`, `db_c`)
///
/// Returns `(energy, F_i, F_j, F_k, F_l)`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn dihedral_planarity_quad(
    a: Vec3,
    len_a: f64,
    b_a: f64,
    db_a: f64,
    b: Vec3,
    len_b: f64,
    b_b: f64,
    db_b: f64,
    c: Vec3,
    len_c: f64,
    b_c: f64,
    db_c: f64,
    k_phi: f64,
) -> (f64, Vec3, Vec3, Vec3, Vec3) {
    if k_phi <= 0.0
        || b_a <= 0.0
        || b_b <= 0.0
        || b_c <= 0.0
        || len_a <= 1e-10
        || len_b <= 1e-10
        || len_c <= 1e-10
    {
        return (0.0, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
    }

    let inv_a = 1.0 / len_a;
    let inv_b = 1.0 / len_b;
    let inv_c = 1.0 / len_c;
    let a_hat = a * inv_a;
    let b_hat = b * inv_b;
    let c_hat = c * inv_c;

    let u = a_hat.cross(b_hat);
    let v = b_hat.cross(c_hat);
    let p = u.cross(v);
    let p_sq = p.norm_sq();

    let w = b_a * b_b * b_c;
    let u0 = 0.5 * k_phi * p_sq;
    let energy = u0 * w;

    // dV/dp = k_phi * w * p
    let g_p = p * (k_phi * w);
    let g_u = v.cross(g_p);
    let g_v = g_p.cross(u);

    let g_ahat = b_hat.cross(g_u);
    let g_chat = g_v.cross(b_hat);
    let g_bhat = g_u.cross(a_hat) + c_hat.cross(g_v);

    // Project unit-vector gradients onto position vectors: d(x_hat)/dx = (I - x_hat x_hat^T) / |x|
    let dv_da = (g_ahat - a_hat * g_ahat.dot(a_hat)) * inv_a;
    let dv_db = (g_bhat - b_hat * g_bhat.dot(b_hat)) * inv_b;
    let dv_dc = (g_chat - c_hat * g_chat.dot(c_hat)) * inv_c;

    let mut f_i = -dv_da;
    let mut f_l = -dv_dc;
    let mut f_j = dv_da + dv_db;
    let mut f_k = dv_dc - dv_db;

    // Product-rule bond-order radial derivatives: dV/d|a| = u0 * b_b * b_c * db_a, etc.
    if db_a != 0.0 {
        let fr = a_hat * (u0 * b_b * b_c * db_a);
        f_i -= fr;
        f_j += fr;
    }
    if db_b != 0.0 {
        let fr = b_hat * (u0 * b_a * b_c * db_b);
        f_k -= fr;
        f_j += fr;
    }
    if db_c != 0.0 {
        let fr = c_hat * (u0 * b_a * b_b * db_c);
        f_l -= fr;
        f_k += fr;
    }

    (energy, f_i, f_j, f_k, f_l)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::force::bond_order;

    #[test]
    fn dihedral_planarity_analytic_forces_match_finite_difference() {
        let sigma = 0.85;
        let outer = 0.45;
        let k_phi = 3.5;
        // Non-planar twisted geometry with all three bonds in the smooth transition zone (0 < bo < 1).
        let p = [
            Vec3::new(-0.92, 0.58, 0.34),  // i
            Vec3::new(0.0, 0.0, 0.0),      // j
            Vec3::new(1.04, 0.06, -0.05),  // k
            Vec3::new(1.78, -0.52, 0.62),  // l
        ];

        let eval = |pos: &[Vec3; 4]| {
            let a = pos[0] - pos[1];
            let b = pos[2] - pos[1];
            let c = pos[3] - pos[2];
            let la = a.norm();
            let lb = b.norm();
            let lc = c.norm();
            let (ba, dba) = bond_order(la, sigma, outer);
            let (bb, dbb) = bond_order(lb, sigma, outer);
            let (bc, dbc) = bond_order(lc, sigma, outer);
            dihedral_planarity_quad(a, la, ba, dba, b, lb, bb, dbb, c, lc, bc, dbc, k_phi)
        };

        let (e0, fi, fj, fk, fl) = eval(&p);
        assert!(e0 > 0.01, "expected nonzero twisted dihedral energy, got {e0}");
        let f_sum = fi + fj + fk + fl;
        assert!(f_sum.norm() < 1e-12, "net force must vanish: {:?}", f_sum);

        let forces = [fi, fj, fk, fl];
        let eps = 1e-6;
        for atom in 0..4 {
            for axis in 0..3 {
                let mut pp = p;
                let mut pm = p;
                match axis {
                    0 => {
                        pp[atom].x += eps;
                        pm[atom].x -= eps;
                    }
                    1 => {
                        pp[atom].y += eps;
                        pm[atom].y -= eps;
                    }
                    _ => {
                        pp[atom].z += eps;
                        pm[atom].z -= eps;
                    }
                }
                let f_num = -(eval(&pp).0 - eval(&pm).0) / (2.0 * eps);
                let f_ana = match axis {
                    0 => forces[atom].x,
                    1 => forces[atom].y,
                    _ => forces[atom].z,
                };
                assert!(
                    (f_ana - f_num).abs() < 1e-6,
                    "atom {atom} axis {axis}: analytic={f_ana:.8} numeric={f_num:.8}"
                );
            }
        }
    }
}
