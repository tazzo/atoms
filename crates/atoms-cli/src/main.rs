use std::env;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

use atoms_core::{BoundaryMode, SimConfig, Simulation};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut config_path: Option<PathBuf> = None;
    let mut steps: u64 = 10_000;
    let mut report_every: u64 = 1_000;
    let mut csv_path: Option<PathBuf> = None;
    let mut periodic_override = false;
    let mut count_override: Option<usize> = None;
    let mut dim_override: Option<u8> = None;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--config" => config_path = Some(PathBuf::from(args.next().ok_or("missing --config value")?)),
            "--steps" => steps = args.next().ok_or("missing --steps value")?.parse()?,
            "--report-every" => report_every = args.next().ok_or("missing --report-every value")?.parse()?,
            "--csv" => csv_path = Some(PathBuf::from(args.next().ok_or("missing --csv value")?)),
            "--periodic" => periodic_override = true,
            "--count" => count_override = Some(args.next().ok_or("missing --count value")?.parse()?),
            "--dim" => dim_override = Some(args.next().ok_or("missing --dim value")?.parse()?),
            "-h" | "--help" => {
                println!(
                    "Usage: atoms-cli [--config path] [--steps N] [--report-every M] [--csv out.csv] [--periodic] [--count N] [--dim 2|3]"
                );
                return Ok(());
            }
            other => return Err(format!("unknown argument: {other}").into()),
        }
    }

    let mut cfg = match config_path {
        Some(path) => SimConfig::from_toml_file(path)?,
        None => SimConfig::default(),
    };
    if periodic_override {
        cfg.boundary = BoundaryMode::Periodic;
    }
    if let Some(c) = count_override {
        cfg.particle_count = c;
    }
    if let Some(d) = dim_override {
        cfg.dimension = d;
    }

    let mut sim = Simulation::new(cfg.clone())?;
    let mut csv_writer = if let Some(path) = csv_path {
        let mut w = BufWriter::new(File::create(path)?);
        writeln!(w, "step,time,ke,pe,total_e,drift_rel,px,py,pz,p_drift,max_speed")?;
        Some(w)
    } else {
        None
    };

    println!(
        "atoms-cli | dim={}D | particles={} | boundary={:?} | dt={} | steps={}",
        cfg.dimension, cfg.particle_count, cfg.boundary, cfg.dt, steps
    );
    println!(
        "{:>8} {:>9} {:>12} {:>12} {:>12} {:>12} {:>11}",
        "step", "time", "KE", "PE", "E_total", "dE/E0", "|dP|"
    );

    let start = Instant::now();
    let mut max_abs_e_drift = 0.0_f64;
    let mut max_p_drift = 0.0_f64;

    let report = |sim: &Simulation, csv: &mut Option<BufWriter<File>>, max_e: &mut f64, max_p: &mut f64| -> std::io::Result<()> {
        let d = sim.diagnostics();
        *max_e = max_e.max(d.energy_drift_rel.abs());
        *max_p = max_p.max(d.momentum_drift);
        println!(
            "{:>8} {:>9.3} {:>12.6} {:>12.6} {:>12.6} {:>+12.3e} {:>11.3e}",
            d.step, d.time, d.kinetic_energy, d.potential_energy, d.total_energy, d.energy_drift_rel, d.momentum_drift
        );
        if let Some(w) = csv.as_mut() {
            writeln!(
                w,
                "{},{:.6},{:.12},{:.12},{:.12},{:.12e},{:.12},{:.12},{:.12},{:.12e},{:.12}",
                d.step,
                d.time,
                d.kinetic_energy,
                d.potential_energy,
                d.total_energy,
                d.energy_drift_rel,
                d.momentum.x,
                d.momentum.y,
                d.momentum.z,
                d.momentum_drift,
                d.max_speed
            )?;
        }
        Ok(())
    };

    report(&sim, &mut csv_writer, &mut max_abs_e_drift, &mut max_p_drift)?;

    let report_every = report_every.max(1);
    let mut done = 0_u64;
    while done < steps {
        let chunk = report_every.min(steps - done);
        sim.step_n(chunk);
        done += chunk;
        report(&sim, &mut csv_writer, &mut max_abs_e_drift, &mut max_p_drift)?;
    }

    if let Some(w) = csv_writer.as_mut() {
        w.flush()?;
    }

    let elapsed = start.elapsed().as_secs_f64();
    let steps_per_sec = if elapsed > 0.0 { steps as f64 / elapsed } else { 0.0 };
    println!(
        "done in {:.3}s ({:.0} steps/s) | max |dE/E0| = {:.3e} | max |dP| = {:.3e}",
        elapsed, steps_per_sec, max_abs_e_drift, max_p_drift
    );

    Ok(())
}
