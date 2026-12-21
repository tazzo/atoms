use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use atoms_core::{ActiveBond, Diagnostics, ForceConfig, Particle, SimConfig, Simulation};

/// Commands sent from the UI/render thread to the background physics engine thread.
pub enum EngineCmd {
    SetPaused(bool),
    SetStepsPerSnap(u64),
    StepOnce { gen: u64 },
    Reset { gen: u64 },
    SetConfig { config: SimConfig, gen: u64, status: Option<String> },
    SyncLive {
        dt: f64,
        forces: ForceConfig,
        thermostat_temp: Option<f64>,
        gen: u64,
    },
    ScaleVelocities { factor: f64, gen: u64 },
    KickParticle { index: usize, delta_speed: f64, gen: u64 },
    Stop,
}

/// Read-only snapshot published by the background physics thread into a single-slot mailbox.
/// Older unread snapshots are overwritten so UI latency never builds up.
pub struct SimSnapshot {
    pub particles: Vec<Particle>,
    pub bonds: Vec<ActiveBond>,
    pub config: SimConfig,
    pub thermostat_temp: Option<f64>,
    pub step_count: u64,
    pub time: f64,
    pub steps_per_sec: f64,
    pub diag: Diagnostics,
    pub gen: u64,
    pub clear_history: bool,
    pub status_msg: Option<String>,
}

/// Handle owned by the viewer UI for communicating with the decoupled simulation thread.
pub struct EngineHandle {
    tx: Sender<EngineCmd>,
    latest: Arc<Mutex<Option<SimSnapshot>>>,
    thread: Option<JoinHandle<()>>,
    pub sent_gen: u64,
}

impl EngineHandle {
    pub fn spawn(sim: Simulation, initial_steps_per_snap: u64) -> Self {
        let (tx, rx) = mpsc::channel::<EngineCmd>();
        let latest = Arc::new(Mutex::new(None));
        let latest_bg = Arc::clone(&latest);
        let thread = thread::Builder::new()
            .name("atoms-engine".into())
            .spawn(move || engine_loop(sim, initial_steps_per_snap, rx, latest_bg))
            .expect("spawn atoms-engine thread");

        Self {
            tx,
            latest,
            thread: Some(thread),
            sent_gen: 0,
        }
    }

    pub fn next_gen(&mut self) -> u64 {
        self.sent_gen = self.sent_gen.wrapping_add(1);
        self.sent_gen
    }

    pub fn send(&self, cmd: EngineCmd) {
        let _ = self.tx.send(cmd);
    }

    /// Non-blocking pop of the most recent snapshot produced by the physics thread.
    pub fn take_latest(&self) -> Option<SimSnapshot> {
        self.latest.lock().ok().and_then(|mut slot| slot.take())
    }

    pub fn shutdown(&mut self) {
        let _ = self.tx.send(EngineCmd::Stop);
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for EngineHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn publish_snapshot(
    latest: &Arc<Mutex<Option<SimSnapshot>>>,
    sim: &mut Simulation,
    gen: u64,
    steps_per_sec: f64,
    clear_history: bool,
    status_msg: Option<String>,
) {
    let diag = sim.diagnostics();
    let snap = SimSnapshot {
        particles: sim.particles.clone(),
        bonds: sim.bonds.clone(),
        config: sim.config.clone(),
        thermostat_temp: sim.thermostat_temp,
        step_count: sim.step_count,
        time: sim.time,
        steps_per_sec,
        diag,
        gen,
        clear_history,
        status_msg,
    };
    if let Ok(mut slot) = latest.lock() {
        // Preserve pending clear_history or status message if UI hadn't consumed the previous slot yet!
        let prev_clear = slot.as_ref().map_or(false, |s| s.clear_history);
        let prev_msg = slot.as_ref().and_then(|s| s.status_msg.clone());
        let mut next = snap;
        next.clear_history |= prev_clear;
        if next.status_msg.is_none() {
            next.status_msg = prev_msg;
        }
        *slot = Some(next);
    }
}

fn engine_loop(
    mut sim: Simulation,
    initial_steps_per_snap: u64,
    rx: Receiver<EngineCmd>,
    latest: Arc<Mutex<Option<SimSnapshot>>>,
) {
    let mut paused = false;
    let mut steps_per_snap = initial_steps_per_snap.clamp(1, 50_000);
    let mut cur_gen = 0u64;

    let mut rate_window_start = Instant::now();
    let mut rate_window_steps = 0u64;
    let mut steps_per_sec = 0.0f64;
    let mut last_pub = Instant::now();

    publish_snapshot(&latest, &mut sim, cur_gen, 0.0, false, None);

    loop {
        let mut dirty_publish = false;
        let mut clear_history = false;
        let mut status_msg: Option<String> = None;

        // When paused, block until a command arrives so idle CPU stays at ~0%!
        if paused {
            match rx.recv() {
                Ok(cmd) => {
                    if !handle_cmd(
                        cmd,
                        &mut sim,
                        &mut paused,
                        &mut steps_per_snap,
                        &mut cur_gen,
                        &mut dirty_publish,
                        &mut clear_history,
                        &mut status_msg,
                    ) {
                        return;
                    }
                    if clear_history {
                        rate_window_start = Instant::now();
                        rate_window_steps = 0;
                        steps_per_sec = 0.0;
                    }
                }
                Err(_) => return,
            }
        }

        // Drain any additional queued commands promptly before running the next batch.
        while let Ok(cmd) = rx.try_recv() {
            if !handle_cmd(
                cmd,
                &mut sim,
                &mut paused,
                &mut steps_per_snap,
                &mut cur_gen,
                &mut dirty_publish,
                &mut clear_history,
                &mut status_msg,
            ) {
                return;
            }
            if clear_history {
                rate_window_start = Instant::now();
                rate_window_steps = 0;
                steps_per_sec = 0.0;
            }
        }

        if paused {
            if dirty_publish {
                publish_snapshot(&latest, &mut sim, cur_gen, 0.0, clear_history, status_msg);
                last_pub = Instant::now();
            }
            continue;
        }

        // Run a full physics batch completely decoupled from UI rendering!
        sim.step_n(steps_per_snap);
        rate_window_steps += steps_per_snap;

        let now = Instant::now();
        let rate_elapsed = now.duration_since(rate_window_start).as_secs_f64();
        if rate_elapsed >= 0.25 {
            steps_per_sec = rate_window_steps as f64 / rate_elapsed;
            rate_window_start = now;
            rate_window_steps = 0;
        }

        // Low steps/snap (1..=25): pace smoothly to ~60 snapshots/s for slow-motion inspection.
        // High steps/snap (> 25): run 100% full throttle, publishing snapshots at most ~60 Hz
        // (unless a command forced an immediate publish) so Union-Find census never bottlenecks physics!
        let min_interval = if steps_per_snap <= 25 {
            Duration::from_micros(16_000)
        } else {
            Duration::from_millis(16)
        };
        let elapsed_pub = now.duration_since(last_pub);
        if dirty_publish || elapsed_pub >= min_interval {
            publish_snapshot(&latest, &mut sim, cur_gen, steps_per_sec, clear_history, status_msg);
            last_pub = Instant::now();
        } else if steps_per_snap <= 25 {
            thread::sleep(min_interval - elapsed_pub);
            publish_snapshot(&latest, &mut sim, cur_gen, steps_per_sec, false, None);
            last_pub = Instant::now();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_cmd(
    cmd: EngineCmd,
    sim: &mut Simulation,
    paused: &mut bool,
    steps_per_snap: &mut u64,
    cur_gen: &mut u64,
    dirty_publish: &mut bool,
    clear_history: &mut bool,
    status_msg: &mut Option<String>,
) -> bool {
    match cmd {
        EngineCmd::SetPaused(p) => {
            *paused = p;
            *dirty_publish = true;
        }
        EngineCmd::SetStepsPerSnap(k) => {
            *steps_per_snap = k.clamp(1, 50_000);
        }
        EngineCmd::StepOnce { gen } => {
            *paused = true;
            *cur_gen = gen;
            sim.step();
            *dirty_publish = true;
        }
        EngineCmd::Reset { gen } => {
            *cur_gen = gen;
            sim.reset();
            *dirty_publish = true;
            *clear_history = true;
        }
        EngineCmd::SetConfig { config, gen, status } => {
            *cur_gen = gen;
            if let Ok(new_sim) = Simulation::new(config) {
                *sim = new_sim;
                *clear_history = true;
                *status_msg = status;
            } else {
                *status_msg = Some("Invalid configuration".into());
            }
            *dirty_publish = true;
        }
        EngineCmd::SyncLive {
            dt,
            forces,
            thermostat_temp,
            gen,
        } => {
            *cur_gen = gen;
            let was_bath = sim.thermostat_temp.is_some();
            sim.config.dt = dt;
            sim.config.forces = forces;
            sim.thermostat_temp = thermostat_temp;
            if was_bath && thermostat_temp.is_none() {
                sim.rebaseline();
            } else {
                sim.apply_live_config();
            }
            *dirty_publish = true;
        }
        EngineCmd::ScaleVelocities { factor, gen } => {
            *cur_gen = gen;
            sim.scale_velocities(factor);
            let pct = ((factor * factor - 1.0) * 100.0).round();
            *status_msg = Some(format!("Heat adjusted ({pct:+.0}% KE, E0 reset)"));
            *dirty_publish = true;
        }
        EngineCmd::KickParticle {
            index,
            delta_speed,
            gen,
        } => {
            *cur_gen = gen;
            sim.kick_particle(index, delta_speed);
            *status_msg = Some(format!("Kicked atom #{index} (+{delta_speed:.1})"));
            *dirty_publish = true;
        }
        EngineCmd::Stop => return false,
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn background_engine_advances_and_publishes_snapshots() {
        let sim = Simulation::new(SimConfig::carbohydrates()).unwrap();
        let mut handle = EngineHandle::spawn(sim, 200);
        // Wait up to 2s for several batches to run on the background thread.
        let mut last_step = 0u64;
        for _ in 0..40 {
            thread::sleep(Duration::from_millis(25));
            if let Some(snap) = handle.take_latest() {
                last_step = snap.step_count;
                if last_step >= 400 {
                    break;
                }
            }
        }
        assert!(last_step >= 400, "expected background thread to advance >=400 steps, got {last_step}");

        let gen = handle.next_gen();
        handle.send(EngineCmd::Reset { gen });
        let mut saw_clear = false;
        for _ in 0..40 {
            thread::sleep(Duration::from_millis(15));
            if let Some(snap) = handle.take_latest() {
                if snap.clear_history {
                    saw_clear = true;
                    break;
                }
            }
        }
        assert!(saw_clear, "expected Reset command to publish clear_history snapshot");
        handle.shutdown();
    }

    #[test]
    fn switching_preset_fewer_species_keeps_snapshots_consistent() {
        let sim = Simulation::new(SimConfig::carbohydrates()).unwrap();
        let mut handle = EngineHandle::spawn(sim, 25);
        thread::sleep(Duration::from_millis(60));

        let hc = SimConfig::from_preset("hc").expect("hc preset");
        let hc_species_len = hc.species.len();
        assert!(hc_species_len < 3);

        let cfg_gen = handle.next_gen();
        handle.send(EngineCmd::SetConfig {
            config: hc,
            gen: cfg_gen,
            status: None,
        });

        let mut saw_new = false;
        for _ in 0..40 {
            thread::sleep(Duration::from_millis(15));
            if let Some(snap) = handle.take_latest() {
                // Any snapshot with gen >= cfg_gen MUST match the new species count!
                if snap.gen >= cfg_gen {
                    assert_eq!(snap.config.species.len(), hc_species_len);
                    for p in &snap.particles {
                        assert!(p.species_idx < snap.config.species.len());
                    }
                    saw_new = true;
                    break;
                }
            }
        }
        assert!(saw_new, "expected SetConfig snapshot for hc preset");
        handle.shutdown();
    }
}
