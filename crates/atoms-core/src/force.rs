use crate::vec::Vec3;

/// Smooth C^2-continuous repulsive soft-sphere potential:
///
///   V(r) = epsilon * (1 - r / cutoff)^4     for r < cutoff
///   V(r) = 0                                for r >= cutoff
///
/// Its force magnitude is:
///
///   F(r) = -dV/dr = 4 * epsilon / cutoff * (1 - r / cutoff)^3
///
/// Because V, V', and V'' all vanish continuously at r = cutoff,
/// Velocity Verlet preserves total energy accurately with no cutoff impulses.
#[inline]
pub fn soft_repulsion(delta: Vec3, epsilon: f64, cutoff: f64) -> (f64, Vec3) {
    let r_sq = delta.norm_sq();
    let rc_sq = cutoff * cutoff;
    if r_sq >= rc_sq || r_sq == 0.0 {
        return (0.0, Vec3::ZERO);
    }

    let r = r_sq.sqrt();
    let s = 1.0 - r / cutoff;
    let s2 = s * s;
    let potential = epsilon * s2 * s2;
    let force_mag = (4.0 * epsilon / cutoff) * s2 * s;
    let force = delta * (force_mag / r);
    (potential, force)
}

/// Smooth 1D wall repulsion pushing toward +direction when `dist < cutoff`.
#[inline]
pub fn soft_wall_1d(dist: f64, epsilon: f64, cutoff: f64) -> (f64, f64) {
    if dist >= cutoff {
        return (0.0, 0.0);
    }
    let clamped = dist.max(0.0);
    let s = 1.0 - clamped / cutoff;
    let s2 = s * s;
    let potential = epsilon * s2 * s2;
    let force = (4.0 * epsilon / cutoff) * s2 * s;
    // Below 0, add a smooth linear continuation so escaped atoms are pulled back consistently.
    if dist < 0.0 {
        let extra = -dist;
        let k = 4.0 * epsilon / cutoff;
        return (potential + k * extra + 0.5 * k * extra * extra, force + k * extra);
    }
    (potential, force)
}
