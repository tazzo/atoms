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
