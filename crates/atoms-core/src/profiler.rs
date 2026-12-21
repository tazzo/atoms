use std::time::Instant;

/// Lightweight per-phase nanosecond profiler for the simulation engine.
/// Disabled by default (`enabled = false`) for zero hot-loop overhead; toggle
/// via `--profile` in `atoms-cli` or the viewer's profiling view.
#[derive(Clone, Debug, Default)]
pub struct SimProfiler {
    pub enabled: bool,
    pub steps: u64,
    pub pair_search_ns: u64,
    pub pass1_ns: u64,
    pub valence_ns: u64,
    pub angles_ns: u64,
    pub elec_ns: u64,
    pub forces_ns: u64,
    pub walls_ns: u64,
    pub snap_ns: u64,
    pub quantum_ns: u64,
    pub census_ns: u64,
}

impl SimProfiler {
    pub fn reset(&mut self) {
        let en = self.enabled;
        *self = Self::default();
        self.enabled = en;
    }

    #[inline]
    pub fn start(&self) -> Option<Instant> {
        self.enabled.then(Instant::now)
    }

    #[inline]
    pub fn stop(t: Option<Instant>, slot: &mut u64) {
        if let Some(start) = t {
            *slot += start.elapsed().as_nanos() as u64;
        }
    }

    pub fn total_ns(&self) -> u64 {
        self.pair_search_ns
            + self.pass1_ns
            + self.valence_ns
            + self.angles_ns
            + self.elec_ns
            + self.forces_ns
            + self.walls_ns
            + self.snap_ns
            + self.quantum_ns
            + self.census_ns
    }

    pub fn format_report(&self) -> String {
        let total = self.total_ns().max(1) as f64;
        let rows = [
            ("pair_search (cell list)", self.pair_search_ns),
            ("pass1 (coord + charge)", self.pass1_ns),
            ("valence barrier", self.valence_ns),
            ("angular springs", self.angles_ns),
            ("electrostatic potential", self.elec_ns),
            ("pass3 (pair forces)", self.forces_ns),
            ("walls", self.walls_ns),
            ("snap/latch/double-bond", self.snap_ns),
            ("quantum exchange", self.quantum_ns),
            ("molecule census", self.census_ns),
        ];
        let mut out = format!("Profile breakdown ({} steps, total {:.2} ms):\n", self.steps, total / 1e6);
        for (name, ns) in rows {
            let pct = 100.0 * ns as f64 / total;
            out.push_str(&format!("  {name:<26} {:>8.2} ms  ({:>5.1}%)\n", ns as f64 / 1e6, pct));
        }
        out
    }
}
