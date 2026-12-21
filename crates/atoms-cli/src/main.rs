use std::collections::BTreeMap;
use std::env;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

use atoms_core::{BoundaryMode, Diagnostics, SimConfig, Simulation};

#[derive(Clone, Copy, PartialEq, Eq)]
enum OutputFormat {
    Table,
    Jsonl,
    Csv,
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn format_json_map(map: &BTreeMap<String, usize>) -> String {
    let parts: Vec<String> = map
        .iter()
        .map(|(k, v)| format!("\"{}\":{v}", json_escape(k)))
        .collect();
    format!("{{{}}}", parts.join(","))
}

fn format_json_signed_map(map: &BTreeMap<String, isize>) -> String {
    let parts: Vec<String> = map
        .iter()
        .map(|(k, v)| format!("\"{}\":{v}", json_escape(k)))
        .collect();
    format!("{{{}}}", parts.join(","))
}

fn formula_map(diag: &Diagnostics) -> BTreeMap<String, usize> {
    diag.molecules
        .top_formulas
        .iter()
        .cloned()
        .collect()
}

fn compute_deltas(
    prev: &BTreeMap<String, usize>,
    curr: &BTreeMap<String, usize>,
) -> BTreeMap<String, isize> {
    let mut diff = BTreeMap::new();
    for (k, &v) in curr {
        let old = prev.get(k).copied().unwrap_or(0);
        if v != old {
            diff.insert(k.clone(), v as isize - old as isize);
        }
    }
    for (k, &old) in prev {
        if !curr.contains_key(k) && old > 0 {
            diff.insert(k.clone(), -(old as isize));
        }
    }
    diff
}

fn make_jsonl_sample(
    cfg: &SimConfig,
    diag: &Diagnostics,
    curr_map: &BTreeMap<String, usize>,
    deltas: &BTreeMap<String, isize>,
) -> String {
    let n = cfg.total_particles().max(1) as f64;
    let dof = cfg.dimension as f64 * n;
    let temp = 2.0 * diag.energy.kinetic / dof;
    let total = diag.energy.total();

    format!(
        "{{\"event\":\"sample\",\"step\":{},\"time\":{:.6},\"temp\":{:.6},\"energy\":{{\"ke\":{:.6},\"rep\":{:.6},\"bond\":{:.6},\"val\":{:.6},\"elec\":{:.6},\"wall\":{:.6},\"internal\":{:.6},\"total\":{:.6},\"drift_rel\":{:.6e}}},\"momentum_drift\":{:.6e},\"max_speed\":{:.6},\"bonds\":{},\"locked_bonds\":{},\"bonds_snapped\":{},\"bonds_broken\":{},\"energy_released_total\":{:.6},\"bonded_molecules\":{},\"free_atoms\":{},\"largest_molecule\":{},\"formulas\":{},\"reaction_delta\":{}}}",
        diag.step,
        diag.time,
        temp,
        diag.energy.kinetic,
        diag.energy.repulsion,
        diag.energy.bond,
        diag.energy.valence,
        diag.energy.electrostatic,
        diag.energy.wall,
        diag.energy.internal,
        total,
        diag.energy_drift_rel,
        diag.momentum_drift,
        diag.max_speed,
        diag.bond_count,
        diag.locked_bond_count,
        diag.bonds_snapped,
        diag.bonds_broken,
        diag.energy_released_total,
        diag.molecules.bonded_molecules,
        diag.molecules.free_atoms,
        diag.molecules.largest_size,
        format_json_map(curr_map),
        format_json_signed_map(deltas),
    )
}

fn make_jsonl_config(cfg: &SimConfig) -> String {
    let species_json: Vec<String> = cfg
        .species
        .iter()
        .map(|s| {
            format!(
                "{{\"symbol\":\"{}\",\"count\":{},\"mass\":{},\"radius\":{},\"max_valence\":{},\"chi\":{}}}",
                json_escape(&s.symbol),
                s.count,
                s.mass,
                s.radius,
                s.max_valence,
                s.electronegativity
            )
        })
        .collect();
    format!(
        "{{\"event\":\"config\",\"dimension\":{},\"seed\":{},\"boundary\":\"{:?}\",\"box\":[{},{},{}],\"dt\":{},\"initial_speed\":{},\"particles\":{},\"forces\":{{\"enable_bonds\":{},\"enable_electrostatics\":{},\"repulsion_epsilon\":{},\"bond_depth\":{},\"bond_outer\":{},\"valence_stiffness\":{},\"elec_strength\":{},\"charge_transfer\":{},\"elec_softening\":{},\"elec_cutoff\":{}}},\"species\":[{}]}}",
        cfg.dimension,
        cfg.seed,
        cfg.boundary,
        cfg.box_size[0],
        cfg.box_size[1],
        cfg.box_size[2],
        cfg.dt,
        cfg.initial_speed,
        cfg.total_particles(),
        cfg.forces.enable_bonds,
        cfg.forces.enable_electrostatics,
        cfg.forces.repulsion_epsilon,
        cfg.forces.bond_depth,
        cfg.forces.bond_outer,
        cfg.forces.valence_stiffness,
        cfg.forces.elec_strength,
        cfg.forces.charge_transfer,
        cfg.forces.elec_softening,
        cfg.forces.elec_cutoff,
        species_json.join(","),
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut config_path: Option<PathBuf> = None;
    let mut preset: Option<String> = None;
    let mut set_overrides: Vec<String> = Vec::new();
    let mut species_overrides: Vec<String> = Vec::new();
    let mut dump_config_path: Option<PathBuf> = None;
    let mut steps: u64 = 10_000;
    let mut report_every: u64 = 1_000;
    let mut format = OutputFormat::Table;
    let mut csv_path: Option<PathBuf> = None;
    let mut log_path: Option<PathBuf> = None;
    let mut periodic_override = false;
    let mut dim_override: Option<u8> = None;
    let mut thermostat_temp: Option<f64> = None;
    let mut profile = false;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--config" => config_path = Some(PathBuf::from(args.next().ok_or("missing --config value")?)),
            "--preset" => preset = Some(args.next().ok_or("missing --preset value")?),
            "--set" => set_overrides.push(args.next().ok_or("missing --set key=value")?),
            "--species" => species_overrides.push(args.next().ok_or("missing --species spec")?),
            "--dump-config" => {
                dump_config_path = Some(PathBuf::from(args.next().ok_or("missing --dump-config path")?))
            }
            "--steps" => steps = args.next().ok_or("missing --steps value")?.parse()?,
            "--report-every" => report_every = args.next().ok_or("missing --report-every value")?.parse()?,
            "--format" => {
                format = match args.next().ok_or("missing --format value")?.as_str() {
                    "table" => OutputFormat::Table,
                    "jsonl" | "json" => OutputFormat::Jsonl,
                    "csv" => OutputFormat::Csv,
                    other => return Err(format!("unknown format '{other}' (use table|jsonl|csv)").into()),
                }
            }
            "--csv" => csv_path = Some(PathBuf::from(args.next().ok_or("missing --csv value")?)),
            "--log" => log_path = Some(PathBuf::from(args.next().ok_or("missing --log value")?)),
            "--periodic" => periodic_override = true,
            "--profile" => profile = true,
            "--dim" => dim_override = Some(args.next().ok_or("missing --dim value")?.parse()?),
            "--temp" => thermostat_temp = Some(args.next().ok_or("missing --temp value")?.parse()?),
            "--list-keys" => {
                println!("{}", SimConfig::settable_keys_help());
                return Ok(());
            }
            "-h" | "--help" => {
                println!(
                    "atoms-cli — agent-first headless runner & logger for atoms\n\n\
                     Usage:\n  \
                     atoms-cli [--config path | --preset organic|simple|repulsion]\n            \
                               [--set key=value ...] [--species SYMBOL:k=v,... ...]\n            \
                               [--dump-config out.toml] [--periodic] [--dim 2|3]\n            \
                               [--steps N] [--report-every M]\n            \
                               [--format table|jsonl|csv] [--log run.jsonl] [--csv out.csv]\n            \
                               [--list-keys]"
                );
                return Ok(());
            }
            other => return Err(format!("unknown argument: {other}").into()),
        }
    }

    let mut cfg = if let Some(path) = config_path {
        SimConfig::from_toml_file(path)?
    } else if let Some(name) = preset {
        SimConfig::from_preset(&name).ok_or_else(|| format!("unknown preset: {name}"))?
    } else {
        SimConfig::default()
    };

    if periodic_override {
        cfg.boundary = BoundaryMode::Periodic;
    }
    if let Some(d) = dim_override {
        cfg.dimension = d;
    }
    for kv in &set_overrides {
        cfg.apply_set(kv)?;
    }
    for spec in &species_overrides {
        cfg.apply_species_spec(spec)?;
    }
    cfg.validate()?;

    if let Some(path) = &dump_config_path {
        cfg.write_toml_file(path)?;
    }

    let mut sim = Simulation::new(cfg.clone())?;
    sim.thermostat_temp = thermostat_temp;
    sim.profiler.enabled = profile;
    let mut csv_writer = if let Some(path) = csv_path {
        let mut w = BufWriter::new(File::create(path)?);
        writeln!(
            w,
            "step,time,ke,pe_rep,pe_bond,pe_val,pe_elec,pe_wall,total_e,drift_rel,p_drift,bonds,molecules,largest,top_species"
        )?;
        Some(w)
    } else {
        None
    };

    let mut log_writer = if let Some(path) = log_path {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let mut w = BufWriter::new(File::create(path)?);
        writeln!(w, "{}", make_jsonl_config(&cfg))?;
        Some(w)
    } else {
        None
    };

    match format {
        OutputFormat::Table => {
            println!(
                "atoms-cli | dim={}D | N={} | boundary={:?} | dt={} | bonds={} | elec={} | steps={}",
                cfg.dimension,
                cfg.total_particles(),
                cfg.boundary,
                cfg.dt,
                cfg.forces.enable_bonds,
                cfg.forces.enable_electrostatics,
                steps
            );
            println!(
                "{:>7} {:>8} {:>9} {:>9} {:>9} {:>9} {:>10} {:>10} {:>5} {:>4} {:>4}  {}",
                "step", "time", "KE", "PE_bond", "E_stored", "PE_val", "E_total", "dE/E0", "bonds", "dbl", "mols", "top molecules"
            );
        }
        OutputFormat::Jsonl => {
            println!("{}", make_jsonl_config(&cfg));
        }
        OutputFormat::Csv => {
            println!(
                "step,time,ke,pe_rep,pe_bond,pe_val,pe_elec,pe_wall,total_e,drift_rel,p_drift,bonds,molecules,largest,top_species"
            );
        }
    }

    let start = Instant::now();
    let mut max_abs_e_drift = 0.0_f64;
    let mut max_p_drift = 0.0_f64;
    let mut prev_formulas = BTreeMap::new();

    let mut emit = |sim: &mut Simulation| -> std::io::Result<()> {
        let d = sim.diagnostics();
        let total = d.energy.total();
        max_abs_e_drift = max_abs_e_drift.max(d.energy_drift_rel.abs());
        max_p_drift = max_p_drift.max(d.momentum_drift);

        let curr_formulas = formula_map(&d);
        let deltas = compute_deltas(&prev_formulas, &curr_formulas);
        prev_formulas = curr_formulas.clone();

        let top_str: String = d
            .molecules
            .top_formulas
            .iter()
            .take(5)
            .map(|(f, c)| format!("{f}:{c}"))
            .collect::<Vec<_>>()
            .join(" ");

        match format {
            OutputFormat::Table => {
                println!(
                    "{:>7} {:>8.2} {:>9.2} {:>9.2} {:>9.2} {:>9.2} {:>10.3} {:>+10.2e} {:>5} {:>4} {:>4}  {}",
                    d.step,
                    d.time,
                    d.energy.kinetic,
                    d.energy.bond,
                    d.energy.internal,
                    d.energy.valence,
                    total,
                    d.energy_drift_rel,
                    d.bond_count,
                    d.double_bond_count,
                    d.molecules.bonded_molecules,
                    top_str
                );
            }
            OutputFormat::Jsonl => {
                println!("{}", make_jsonl_sample(&cfg, &d, &curr_formulas, &deltas));
            }
            OutputFormat::Csv => {
                println!(
                    "{},{:.6},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.10e},{:.10e},{},{},{},\"{}\"",
                    d.step,
                    d.time,
                    d.energy.kinetic,
                    d.energy.repulsion,
                    d.energy.bond,
                    d.energy.valence,
                    d.energy.electrostatic,
                    d.energy.wall,
                    total,
                    d.energy_drift_rel,
                    d.momentum_drift,
                    d.bond_count,
                    d.molecules.bonded_molecules,
                    d.molecules.largest_size,
                    top_str
                );
            }
        }

        if let Some(w) = log_writer.as_mut() {
            writeln!(w, "{}", make_jsonl_sample(&cfg, &d, &curr_formulas, &deltas))?;
        }
        if let Some(w) = csv_writer.as_mut() {
            writeln!(
                w,
                "{},{:.6},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.10e},{:.10e},{},{},{},\"{}\"",
                d.step,
                d.time,
                d.energy.kinetic,
                d.energy.repulsion,
                d.energy.bond,
                d.energy.valence,
                d.energy.electrostatic,
                d.energy.wall,
                total,
                d.energy_drift_rel,
                d.momentum_drift,
                d.bond_count,
                d.molecules.bonded_molecules,
                d.molecules.largest_size,
                top_str
            )?;
        }
        Ok(())
    };

    emit(&mut sim)?;

    let report_every = report_every.max(1);
    let mut done = 0_u64;
    while done < steps {
        let chunk = report_every.min(steps - done);
        sim.step_n(chunk);
        done += chunk;
        emit(&mut sim)?;
    }

    let elapsed = start.elapsed().as_secs_f64();
    let steps_per_sec = if elapsed > 0.0 { steps as f64 / elapsed } else { 0.0 };
    let summary_json = format!(
        "{{\"event\":\"summary\",\"steps\":{},\"elapsed_s\":{:.4},\"steps_per_sec\":{:.1},\"max_abs_energy_drift_rel\":{:.6e},\"max_momentum_drift\":{:.6e},\"final_formulas\":{}}}",
        steps,
        elapsed,
        steps_per_sec,
        max_abs_e_drift,
        max_p_drift,
        format_json_map(&prev_formulas)
    );

    if let Some(w) = log_writer.as_mut() {
        writeln!(w, "{summary_json}")?;
        w.flush()?;
    }
    if let Some(w) = csv_writer.as_mut() {
        w.flush()?;
    }

    match format {
        OutputFormat::Table => {
            println!(
                "done in {:.3}s ({:.0} steps/s) | max |dE/E0| = {:.3e} | max |dP| = {:.3e}",
                elapsed, steps_per_sec, max_abs_e_drift, max_p_drift
            );
            if profile {
                print!("{}", sim.profiler.format_report());
            }
        }
        OutputFormat::Jsonl => println!("{summary_json}"),
        OutputFormat::Csv => {}
    }

    Ok(())
}
