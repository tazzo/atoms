use std::collections::VecDeque;
use std::fs;
use std::path::PathBuf;

use atoms_core::force::{bare_pair_potential, effective_pair_potential, pair_bond_cutoff, pair_sigma};
use atoms_core::{
    builtin_molecule_templates, canonical_species, find_molecule_template, BoundaryMode,
    Diagnostics, MoleculeHistory, MoleculeTemplate, SimConfig, Simulation, SpeciesConfig,
};
use egui::{Color32, CornerRadius, Pos2, Rect, RichText, Stroke, Vec2};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorMode {
    Species,
    Charge,
    Speed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoleculeFilter {
    All,
    Complete,
}

#[derive(Clone, Copy, Debug)]
pub struct EnergySample {
    pub ke: f64,
    pub pe_bond: f64,
    pub internal: f64,
    pub total: f64,
}

pub struct UiState {
    pub panel_open: bool,
    pub builder_open: bool,
    pub selected_tpl_idx: usize,
    pub add_mol_count: usize,
    pub open_mol_picker: bool,
    pub draft_config: Option<SimConfig>,
    pub preset_name: String,
    pub saved_presets: Vec<PathBuf>,
    pub forces_open: bool,
    pub panel_scroll_y: Option<f32>,
    pub inspector_pos: Option<[f32; 2]>,
    pub color_mode: ColorMode,
    pub show_bonds: bool,
    pub show_mol_strip: bool,
    pub mol_filter: MoleculeFilter,
    pub highlighted_formula: Option<String>,
    pub mol_history: MoleculeHistory,
    pub selected_atom: Option<usize>,
    pub plot_species_a: usize,
    pub plot_species_b: usize,
    pub open_combo: Option<String>,
    pub steps_per_frame: u64,
    pub engine_steps_per_sec: f64,
    pub pending_live_sync: bool,
    pub energy_history: VecDeque<EnergySample>,
    pub pending_preset: Option<&'static str>,
    pub pending_apply_config: Option<SimConfig>,
    pub pending_switch_dim: Option<u8>,
    pub pending_reset: bool,
    pub pending_step_once: bool,
    pub pending_screenshot: bool,
    pub pending_kick: Option<(usize, f64)>,
    pub pending_scale_vel: Option<f64>,
    pub status_message: Option<(String, std::time::Instant)>,
}

impl UiState {
    pub fn new() -> Self {
        Self {
            panel_open: true,
            builder_open: false,
            selected_tpl_idx: 0,
            add_mol_count: 1,
            open_mol_picker: false,
            draft_config: None,
            preset_name: "custom-mix".into(),
            saved_presets: list_saved_presets(),
            forces_open: false,
            panel_scroll_y: None,
            inspector_pos: None,
            color_mode: ColorMode::Species,
            show_bonds: true,
            show_mol_strip: true,
            mol_filter: MoleculeFilter::All,
            highlighted_formula: None,
            mol_history: MoleculeHistory::new(18_000),
            selected_atom: None,
            plot_species_a: 0,
            plot_species_b: 1,
            open_combo: None,
            steps_per_frame: 25,
            engine_steps_per_sec: 0.0,
            pending_live_sync: false,
            energy_history: VecDeque::with_capacity(240),
            pending_preset: None,
            pending_apply_config: None,
            pending_switch_dim: None,
            pending_reset: false,
            pending_step_once: false,
            pending_screenshot: false,
            pending_kick: None,
            pending_scale_vel: None,
            status_message: None,
        }
    }

    pub fn refresh_presets(&mut self) {
        self.saved_presets = list_saved_presets();
    }

    pub fn push_energy(&mut self, d: &Diagnostics) {
        if self.energy_history.len() >= 240 {
            self.energy_history.pop_front();
        }
        self.energy_history.push_back(EnergySample {
            ke: d.energy.kinetic,
            pe_bond: d.energy.bond,
            internal: d.energy.internal,
            total: d.energy.total(),
        });
    }

    pub fn clamp_species(&mut self, len: usize) {
        if len == 0 {
            return;
        }
        if self.plot_species_a >= len {
            self.plot_species_a = 0;
        }
        if self.plot_species_b >= len {
            self.plot_species_b = (len - 1).min(1);
        }
    }
}

pub fn build_ui(
    ctx: &egui::Context,
    sim: &mut Simulation,
    diag: &Diagnostics,
    paused: &mut bool,
    ui_state: &mut UiState,
) -> Rect {
    ui_state.clamp_species(sim.config.species.len());

    // Compact dark scientific styling
    let mut style = (*ctx.style()).clone();
    style.visuals = egui::Visuals::dark();
    style.visuals.panel_fill = Color32::from_rgb(15, 19, 27);
    style.visuals.window_fill = Color32::from_rgb(20, 25, 35);
    style.visuals.window_stroke = Stroke::new(1.0_f32, Color32::from_rgb(65, 78, 98));
    ctx.set_style(style);

    // Floating toggle chip anchored in the exact same TOP-RIGHT corner as "Hide »".
    if !ui_state.panel_open {
        egui::Area::new(egui::Id::new("panel_toggle"))
            .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-8.0, 6.0))
            .show(ctx, |ui| {
                if ui
                    .small_button("« Show")
                    .on_hover_text("Show side panel (P to toggle)")
                    .clicked()
                {
                    ui_state.panel_open = true;
                }
            });
    }

    if ui_state.panel_open {
        egui::SidePanel::right("controls_panel")
            .default_width(305.0)
            .resizable(true)
            .show(ctx, |ui| {
                let mut scroll = egui::ScrollArea::vertical();
                if let Some(y) = ui_state.panel_scroll_y {
                    scroll = scroll.vertical_scroll_offset(y);
                }
                scroll.show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.heading(RichText::new("atoms").strong().color(Color32::from_rgb(120, 200, 250)));
                        ui.label(RichText::new("v0.2").small().weak());
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("Hide »").on_hover_text("Hide side panel (P to toggle)").clicked() {
                                ui_state.panel_open = false;
                            }
                        });
                    });
                    ui.separator();

                    // Playback controls
                    ui.horizontal_wrapped(|ui| {
                        let play_label = if *paused { "▶ Play" } else { "⏸ Pause" };
                        if ui.button(play_label).clicked() {
                            *paused = !*paused;
                        }
                        if ui.button("⏭ Step").clicked() {
                            *paused = true;
                            ui_state.pending_step_once = true;
                        }
                        if ui.button("↻ Reset").clicked() {
                            ui_state.pending_reset = true;
                        }
                        if ui.button("📷 Shot (S)").clicked() {
                            ui_state.pending_screenshot = true;
                        }
                    });

                    ui.horizontal(|ui| {
                        ui.label("Steps/snap:");
                        ui.add(
                            egui::Slider::new(&mut ui_state.steps_per_frame, 1..=1000)
                                .logarithmic(true),
                        )
                        .on_hover_text(
                            "Physics steps per snapshot on the background engine thread (1..=1000). Rendering never blocks the engine.",
                        );
                    });
                    if ui_state.engine_steps_per_sec > 0.0 {
                        ui.label(
                            RichText::new(format!(
                                "Engine: {:>7.0} steps/s  (step {})",
                                ui_state.engine_steps_per_sec, diag.step
                            ))
                            .monospace()
                            .small()
                            .color(Color32::from_rgb(130, 195, 240)),
                        );
                    }

                    if ui
                        .add(
                            egui::Slider::new(&mut sim.config.dt, 0.0005..=0.012)
                                .logarithmic(true)
                                .text("dt"),
                        )
                        .changed()
                    {
                        ui_state.pending_live_sync = true;
                    }

                    // Presets
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Preset:").weak());
                        if ui.small_button("CHO").on_hover_text("Carbohydrates (H+C+O, default — no Nitrogen)").clicked() {
                            ui_state.pending_preset = Some("cho");
                        }
                        if ui.small_button("CHON").on_hover_text("Organic soup with Nitrogen").clicked() {
                            ui_state.pending_preset = Some("organic");
                        }
                        if ui.small_button("H+O").on_hover_text("Water (2:1 H+O)").clicked() {
                            ui_state.pending_preset = Some("simple");
                        }
                        if ui.small_button("H+C").on_hover_text("Hydrocarbons (chains & branches)").clicked() {
                            ui_state.pending_preset = Some("hc");
                        }
                        if ui.small_button("Rep.").on_hover_text("Repulsion only").clicked() {
                            ui_state.pending_preset = Some("repulsion");
                        }
                        if ui
                            .small_button("Mix…")
                            .on_hover_text("Open custom preset & species builder")
                            .clicked()
                        {
                            ui_state.builder_open = !ui_state.builder_open;
                            if ui_state.builder_open {
                                ui_state.draft_config = Some(sim.config.clone());
                                ui_state.refresh_presets();
                            }
                        }
                    });

                    // Dimension switch (2D plane <-> 3D cube)
                    ui.add_space(3.0);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("View:").weak());
                        if ui.selectable_label(sim.config.dimension == 2, "2D Box").clicked() && sim.config.dimension != 2 {
                            ui_state.pending_switch_dim = Some(2);
                        }
                        if ui.selectable_label(sim.config.dimension == 3, "3D Cube").clicked() && sim.config.dimension != 3 {
                            ui_state.pending_switch_dim = Some(3);
                        }
                    });

                    // Explicit thermal controls (pure NVE by default!)
                    ui.add_space(3.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.monospace(format!("T={:.2}", sim.temperature()));
                        if ui.small_button("❄ Cool").on_hover_text("Remove 30% kinetic heat (rebaselines E0)").clicked() {
                            ui_state.pending_scale_vel = Some(0.8367);
                        }
                        if ui.small_button("🔥 Heat").on_hover_text("Add 40% kinetic heat (rebaselines E0)").clicked() {
                            ui_state.pending_scale_vel = Some(1.1832);
                        }
                        let mut use_bath = sim.thermostat_temp.is_some();
                        if ui.checkbox(&mut use_bath, "Bath").on_hover_text("Optional external thermostat (OFF = pure NVE)").changed() {
                            sim.thermostat_temp = if use_bath { Some(0.45) } else { None };
                            ui_state.pending_live_sync = true;
                        }
                    });
                    if let Some(target_t) = sim.thermostat_temp.as_mut() {
                        if ui.add(egui::Slider::new(target_t, 0.05..=3.0).text("Target T")).changed() {
                            ui_state.pending_live_sync = true;
                        }
                    }

                    if let Some((msg, when)) = &ui_state.status_message {
                        if when.elapsed().as_secs() < 4 {
                            ui.label(RichText::new(msg).small().color(Color32::from_rgb(130, 230, 160)));
                        }
                    }

                    ui.separator();

                    // Diagnostics & Molecule Census
                    ui.label(RichText::new("System & Molecules").strong());
                    ui.horizontal_wrapped(|ui| {
                        ui.monospace(format!("N={}", sim.particles.len()));
                        ui.monospace(format!(
                            "bonds={} ({} lock, {} dbl)",
                            diag.bond_count, diag.locked_bond_count, diag.double_bond_count
                        ));
                        ui.monospace(format!("mols={}", diag.molecules.bonded_molecules));
                        ui.monospace(format!("max={}", diag.molecules.largest_size));
                        if diag.quantum_swaps > 0 {
                            ui.monospace(format!("Q={} ({}↑)", diag.quantum_swaps, diag.quantum_uphill_swaps));
                        }
                    });
                    if !diag.molecules.top_formulas.is_empty() {
                        let summary: String = diag
                            .molecules
                            .top_formulas
                            .iter()
                            .take(6)
                            .map(|(f, c)| format!("{f}×{c}"))
                            .collect::<Vec<_>>()
                            .join("  ");
                        ui.label(RichText::new(summary).monospace().small().color(Color32::from_rgb(235, 205, 115)));
                    }

                    ui.add_space(4.0);
                    egui::Grid::new("energy_grid").num_columns(2).spacing([10.0, 2.0]).show(ui, |ui| {
                        ui.label(RichText::new("Kinetic (KE)").color(Color32::from_rgb(245, 175, 85)));
                        ui.monospace(format!("{:>8.2}", diag.energy.kinetic));
                        ui.end_row();

                        ui.label(RichText::new("Bond well (PE_bond)").color(Color32::from_rgb(95, 215, 165)));
                        ui.monospace(format!("{:>8.2}", diag.energy.bond));
                        ui.end_row();

                        ui.label(RichText::new("Stored in bonds (E_int)").color(Color32::from_rgb(185, 145, 255)));
                        ui.monospace(format!("{:>8.2}", diag.energy.internal))
                            .on_hover_text(format!(
                                "Snapped: {}  Broken: {}  Released E: {:.2}",
                                diag.bonds_snapped, diag.bonds_broken, diag.energy_released_total
                            ));
                        ui.end_row();

                        ui.label(RichText::new("Repulsion + Wall").color(Color32::from_rgb(165, 185, 210)));
                        ui.monospace(format!("{:>8.2}", diag.energy.repulsion + diag.energy.wall));
                        ui.end_row();

                        if sim.config.forces.gravity.abs() > 1e-6 || diag.energy.gravity.abs() > 1e-6 {
                            ui.label(RichText::new("Gravity (mgy)").color(Color32::from_rgb(205, 195, 140)));
                            ui.monospace(format!("{:>8.2}", diag.energy.gravity));
                            ui.end_row();
                        }

                        ui.label(RichText::new("Valence penalty").color(Color32::from_rgb(240, 125, 165)));
                        ui.monospace(format!("{:>8.2}", diag.energy.valence));
                        ui.end_row();

                        ui.label(RichText::new("Angular springs").color(Color32::from_rgb(135, 225, 210)));
                        ui.monospace(format!("{:>8.2}", diag.energy.angle));
                        ui.end_row();

                        ui.label(RichText::new("Electrostatic").color(Color32::from_rgb(120, 185, 250)));
                        ui.monospace(format!("{:>8.2}", diag.energy.electrostatic));
                        ui.end_row();

                        ui.label(RichText::new("Total E").strong());
                        ui.monospace(format!("{:>8.2}", diag.energy.total()));
                        ui.end_row();

                        ui.label("Drift dE/E0");
                        let drift_color = if diag.energy_drift_rel.abs() < 5e-3 {
                            Color32::from_rgb(120, 225, 145)
                        } else {
                            Color32::from_rgb(250, 120, 100)
                        };
                        ui.colored_label(drift_color, format!("{:+.2e}", diag.energy_drift_rel));
                        ui.end_row();

                        if sim.config.boundary == BoundaryMode::Periodic {
                            ui.label("Momentum |dP|");
                            ui.monospace(format!("{:.2e}", diag.momentum_drift));
                            ui.end_row();
                        }
                    });

                    // Live energy sparkline
                    ui.add_space(4.0);
                    draw_energy_chart(ui, &ui_state.energy_history);

                    ui.separator();

                    // Appearance & Legend
                    ui.label(RichText::new("Color & Legend").strong());
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut ui_state.color_mode, ColorMode::Species, "Species");
                        ui.selectable_value(&mut ui_state.color_mode, ColorMode::Charge, "Charge");
                        ui.selectable_value(&mut ui_state.color_mode, ColorMode::Speed, "Speed");
                    });
                    ui.checkbox(&mut ui_state.show_bonds, "Show bonds (width = order)");

                    let counts = sim.species_counts();
                    for (idx, sp) in sim.config.species.iter().enumerate() {
                        let col = Color32::from_rgb(
                            (sp.color[0] * 255.0) as u8,
                            (sp.color[1] * 255.0) as u8,
                            (sp.color[2] * 255.0) as u8,
                        );
                        ui.horizontal(|ui| {
                            let (rect, _) = ui.allocate_exact_size(Vec2::splat(11.0), egui::Sense::hover());
                            ui.painter().circle_filled(rect.center(), 5.0, col);
                            ui.label(format!(
                                "{} (×{})  m={:.1}  val={:.0}  χ={:.2}",
                                sp.symbol,
                                counts.get(idx).copied().unwrap_or(0),
                                sp.mass,
                                sp.max_valence,
                                sp.electronegativity
                            ));
                        });
                    }

                    ui.separator();

                    // Force Parameters
                    let forces_header = egui::CollapsingHeader::new(RichText::new("Forces & Parameters").strong())
                        .open(if ui_state.forces_open { Some(true) } else { None });
                    forces_header.show(ui, |ui| {
                        let mut changed = false;
                        changed |= ui.checkbox(&mut sim.config.forces.enable_bonds, "Enable covalent bonds").changed();
                        changed |= ui.checkbox(&mut sim.config.forces.enable_snap, "Snap-lock bonds (store KE)").changed();
                        changed |= ui.checkbox(&mut sim.config.forces.enable_angles, "Angular springs (O 104.5°)").changed();
                        changed |= ui.checkbox(&mut sim.config.forces.enable_double_bonds, "Carbon/O double bonds").changed();
                        changed |= ui.checkbox(&mut sim.config.forces.enable_quantum_exchange, "Quantum bond exchange").changed();
                        changed |= ui.checkbox(&mut sim.config.forces.enable_electrostatics, "Enable electrostatics (χ)").changed();
                        changed |= ui
                            .add(egui::Slider::new(&mut sim.config.forces.repulsion_epsilon, 2.0..=40.0).text("Repulsion ε"))
                            .changed();
                        changed |= ui
                            .add(egui::Slider::new(&mut sim.config.forces.bond_depth, 0.0..=14.0).text("Bond depth D"))
                            .changed();
                        changed |= ui
                            .add(egui::Slider::new(&mut sim.config.forces.polarity_boost, 0.0..=2.0).text("Polarity boost"))
                            .on_hover_text("Strengthens polar bonds like O-H, N-H, C-O")
                            .changed();
                        changed |= ui
                            .add(egui::Slider::new(&mut sim.config.forces.en_repulsion, 0.0..=10.0).text("EN-EN weaken"))
                            .on_hover_text("Weakens O-O / N-O bonds so water wins over peroxide chains")
                            .changed();
                        changed |= ui
                            .add(egui::Slider::new(&mut sim.config.forces.snap_damping, 0.0..=1.0).text("Snap damping"))
                            .on_hover_text("Fraction of radial collision speed stored inside the bond on capture")
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut sim.config.forces.bond_lock_mult, 1.0..=3.5)
                                    .text("Exit barrier ×"),
                            )
                            .on_hover_text("Easy in (1.0×), harder out (N×). Extra energy banked conservatively in E_stored.")
                            .changed();
                        changed |= ui
                            .add(egui::Slider::new(&mut sim.config.forces.bond_outer, 0.20..=1.50).text("Bond range"))
                            .changed();
                        changed |= ui
                            .add(egui::Slider::new(&mut sim.config.forces.valence_stiffness, 0.0..=45.0).text("Valence k"))
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut sim.config.forces.valence_softness, 0.03..=0.40)
                                    .text("Exclusivity w"),
                            )
                            .on_hover_text("Smaller w = stricter exclusive bonds (S_N2 swaps only)")
                            .changed();
                        changed |= ui
                            .add(egui::Slider::new(&mut sim.config.forces.elec_strength, 0.0..=24.0).text("Coulomb k_e"))
                            .on_hover_text("Dipole/partial-charge electrostatic strength (higher folds polar chains)")
                            .changed();
                        changed |= ui
                            .add(egui::Slider::new(&mut sim.config.forces.charge_transfer, 0.0..=2.0).text("Charge xfer"))
                            .changed();
                        changed |= ui
                            .add(egui::Slider::new(&mut sim.config.forces.bond_core_shrink, 0.60..=1.0).text("Core shrink"))
                            .on_hover_text("Pulls bonded atom cores closer so nothing passes between them")
                            .changed();
                        changed |= ui
                            .add(egui::Slider::new(&mut sim.config.forces.gravity, 0.0..=5.0).text("Gravity g"))
                            .on_hover_text("Uniform downward pull (-Y) toward the floor. Active in SoftWalls mode (disabled in Periodic).")
                            .changed();

                        if changed {
                            ui_state.pending_live_sync = true;
                        }
                    });
                    // Clear one-shot forced open so interactive clicks can toggle it afterward.
                    if ui_state.forces_open && ctx.input(|i| i.pointer.any_click()) {
                        ui_state.forces_open = false;
                    }

                    ui.separator();

                    // Pair potential curve viewer
                    ui.label(RichText::new("Action Potential V(r)").strong());
                    ui.horizontal(|ui| {
                        let sp_a_id = ui.make_persistent_id(egui::Id::new("sp_a"));
                        let sp_b_id = ui.make_persistent_id(egui::Id::new("sp_b"));
                        if let Some(target) = ui_state.open_combo.take() {
                            match target.as_str() {
                                "sp_a" => ui.memory_mut(|m| m.open_popup(sp_a_id.with("popup"))),
                                "sp_b" => ui.memory_mut(|m| m.open_popup(sp_b_id.with("popup"))),
                                _ => {}
                            }
                        }
                        egui::ComboBox::from_id_salt("sp_a")
                            .width(60.0)
                            .selected_text(&sim.config.species[ui_state.plot_species_a].symbol)
                            .show_ui(ui, |ui| {
                                for (idx, sp) in sim.config.species.iter().enumerate() {
                                    ui.selectable_value(&mut ui_state.plot_species_a, idx, &sp.symbol);
                                }
                            });
                        ui.label("↔");
                        egui::ComboBox::from_id_salt("sp_b")
                            .width(60.0)
                            .selected_text(&sim.config.species[ui_state.plot_species_b].symbol)
                            .show_ui(ui, |ui| {
                                for (idx, sp) in sim.config.species.iter().enumerate() {
                                    ui.selectable_value(&mut ui_state.plot_species_b, idx, &sp.symbol);
                                }
                            });
                    });

                    draw_potential_plot(
                        ui,
                        sim,
                        ui_state.plot_species_a,
                        ui_state.plot_species_b,
                        None,
                        None,
                    );

                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(if sim.config.dimension == 3 {
                            "Click atom inspect • Right-drag orbit • Scroll zoom"
                        } else {
                            "Click any atom to inspect • Scroll zoom • Right-drag pan"
                        })
                        .small()
                        .weak(),
                    );
                });
            });
    }

    // Top 2-row Molecule Summary Strip (spans strictly above the 2D box / 3D cube!)
    if ui_state.show_mol_strip {
        egui::TopBottomPanel::top("molecule_strip")
            .frame(
                egui::Frame::NONE
                    .fill(Color32::from_rgb(13, 17, 25))
                    .inner_margin(egui::Margin::symmetric(10, 6))
                    .stroke(Stroke::new(1.0_f32, Color32::from_rgb(38, 46, 62))),
            )
            .show(ctx, |ui| {
                draw_molecule_strip(ui, diag, ui_state);
            });
    } else {
        egui::Area::new(egui::Id::new("mol_strip_toggle"))
            .anchor(egui::Align2::LEFT_TOP, egui::vec2(8.0, 6.0))
            .show(ctx, |ui| {
                if ui
                    .small_button("Molecules ▾")
                    .on_hover_text("Show molecule summary grid")
                    .clicked()
                {
                    ui_state.show_mol_strip = true;
                }
            });
    }

    let sim_rect = ctx.available_rect();

    // Floating Inspector Pop-up for clicked atom
    if let Some(atom_idx) = ui_state.selected_atom {
        if atom_idx >= sim.particles.len() {
            ui_state.selected_atom = None;
        } else {
            let mut open = true;
            let sp_idx = sim.particles[atom_idx].species_idx;
            let sp = sim.config.species[sp_idx].clone();
            let p = sim.particles[atom_idx].clone();
            let ke = 0.5 * p.mass * p.vel.norm_sq();

            // Gather active bonds involving this atom
            let neighbor_bonds: Vec<(usize, String, f64, f64, f64, f64, bool)> = sim
                .bonds
                .iter()
                .filter_map(|b| {
                    let other = if b.i == atom_idx {
                        b.j
                    } else if b.j == atom_idx {
                        b.i
                    } else {
                        return None;
                    };
                    let sym = sim.config.species[sim.particles[other].species_idx]
                        .symbol
                        .clone();
                    Some((other, sym, b.distance, b.order, b.bond_energy, b.stored_energy, b.locked))
                })
                .collect();

            let mut win = egui::Window::new(format!("Atom #{atom_idx} — {} ({})", sp.symbol, sp.name))
                .open(&mut open)
                .default_width(290.0)
                .resizable(false);
            if let Some([ix, iy]) = ui_state.inspector_pos {
                win = win.fixed_pos(Pos2::new(ix, iy));
            } else {
                win = win.default_pos(Pos2::new(16.0, 16.0));
            }
            win.show(ctx, |ui| {
                    egui::Grid::new("atom_grid").num_columns(2).spacing([10.0, 2.0]).show(ui, |ui| {
                        ui.label("Position");
                        if sim.config.dimension == 3 {
                            ui.monospace(format!("({:.1}, {:.1}, {:.1})", p.pos.x, p.pos.y, p.pos.z));
                        } else {
                            ui.monospace(format!("({:.2}, {:.2})", p.pos.x, p.pos.y));
                        }
                        ui.end_row();
                        ui.label("Speed / KE");
                        ui.monospace(format!("{:.2}  /  {:.2}", p.vel.norm(), ke));
                        ui.end_row();
                        ui.label("Mass");
                        ui.monospace(format!("{:.2}", p.mass));
                        ui.end_row();
                        ui.label("Coordination");
                        let c_col = if p.coordination > sp.max_valence + 0.1 {
                            Color32::from_rgb(255, 130, 110)
                        } else {
                            Color32::from_rgb(130, 230, 165)
                        };
                        ui.colored_label(c_col, format!("{:.2} / {:.0}", p.coordination, sp.max_valence));
                        ui.end_row();
                        ui.label("Partial charge q");
                        let q_col = if p.charge < -0.02 {
                            Color32::from_rgb(110, 190, 255)
                        } else if p.charge > 0.02 {
                            Color32::from_rgb(255, 140, 100)
                        } else {
                            Color32::LIGHT_GRAY
                        };
                        ui.colored_label(q_col, format!("{:+.3} (χ={:.2})", p.charge, sp.electronegativity));
                        ui.end_row();
                    });

                    ui.separator();
                    ui.label(RichText::new(format!("Active bonds ({})", neighbor_bonds.len())).strong());
                    if neighbor_bonds.is_empty() {
                        ui.label(RichText::new("No active bonds").weak().small());
                    } else {
                        for (other, sym, dist, order, energy, stored, locked) in neighbor_bonds.iter().take(6) {
                            ui.horizontal(|ui| {
                                if ui.small_button(format!("#{other} {sym}")).clicked() {
                                    ui_state.selected_atom = Some(*other);
                                }
                                let lock_tag = if *locked { format!(" [+{stored:.1}]") } else { String::new() };
                                ui.monospace(format!("r={dist:.2} b={order:.2} V={energy:+.1}{lock_tag}"));
                            });
                        }
                    }

                    // Live effective potential plot against strongest bonded neighbor (or same species)
                    if let Some(&(other_idx, _, dist, order, _, _, _)) = neighbor_bonds
                        .iter()
                        .max_by(|a, b| a.3.partial_cmp(&b.3).unwrap_or(std::cmp::Ordering::Equal))
                    {
                        let other_sp = sim.particles[other_idx].species_idx;
                        let ext_a = (p.coordination - order).max(0.0);
                        let ext_b = (sim.particles[other_idx].coordination - order).max(0.0);
                        ui.add_space(4.0);
                        ui.label(
                            RichText::new(format!(
                                "Live V_eff(r) vs #{other_idx} {}",
                                sim.config.species[other_sp].symbol
                            ))
                            .small()
                            .strong(),
                        );
                        draw_potential_plot(
                            ui,
                            sim,
                            sp_idx,
                            other_sp,
                            Some((ext_a, ext_b, p.charge, sim.particles[other_idx].charge)),
                            Some(dist),
                        );
                    }

                    ui.separator();
                    ui.horizontal(|ui| {
                        if ui.button("⚡ Kick (+3.0 speed)").clicked() {
                            ui_state.pending_kick = Some((atom_idx, 3.0));
                        }
                    });
                });

            if !open {
                ui_state.selected_atom = None;
            }
        }
    }

    // Floating Preset & Species Mix Builder Window
    if ui_state.builder_open {
        let mut open = true;
        let draft = ui_state
            .draft_config
            .get_or_insert_with(|| sim.config.clone());
        let mut apply_now = false;
        let mut save_now = false;
        let mut load_path: Option<PathBuf> = None;

        egui::Window::new("Preset & Species Builder")
            .open(&mut open)
            .default_pos(Pos2::new(24.0, 24.0))
            .default_width(470.0)
            .resizable(true)
            .show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Template:").weak());
                    if ui.small_button("CHO (Carbs)").clicked() {
                        *draft = SimConfig::carbohydrates();
                    }
                    if ui.small_button("CHON").clicked() {
                        *draft = SimConfig::organic_soup();
                    }
                    if ui.small_button("H+O (Water)").clicked() {
                        *draft = SimConfig::simple_bonding();
                    }
                    if ui.small_button("H+C (Chains)").clicked() {
                        *draft = SimConfig::hydrocarbons();
                    }
                    if ui.small_button("Only O").clicked() {
                        let mut c = SimConfig::simple_bonding();
                        c.species[0].count = 0;
                        c.species[1].count = 60;
                        *draft = c;
                    }
                    if ui.small_button("Repulsion").clicked() {
                        *draft = SimConfig::repulsion_only();
                    }
                });

                ui.separator();
                ui.horizontal(|ui| {
                    ui.label("Box L:");
                    let mut side = draft.box_size[0];
                    if ui.add(egui::DragValue::new(&mut side).speed(0.5).range(12.0..=80.0)).changed() {
                        draft.box_size = [side, side, side];
                    }
                    ui.label("Speed:");
                    ui.add(egui::DragValue::new(&mut draft.initial_speed).speed(0.05).range(0.0..=5.0));
                    ui.label("Seed:");
                    ui.add(egui::DragValue::new(&mut draft.seed).speed(1.0));
                });

                ui.add_space(4.0);
                let mut remove_idx: Option<usize> = None;
                egui::Grid::new("builder_species_grid")
                    .striped(true)
                    .num_columns(7)
                    .spacing([6.0, 4.0])
                    .show(ui, |ui| {
                        ui.label(RichText::new("Col").small().weak());
                        ui.label(RichText::new("Sym").small().weak());
                        ui.label(RichText::new("Count").small().weak());
                        ui.label(RichText::new("Mass").small().weak());
                        ui.label(RichText::new("Val").small().weak());
                        ui.label(RichText::new("χ").small().weak());
                        ui.label("");
                        ui.end_row();

                        let can_delete = draft.species.len() > 1;
                        for (idx, sp) in draft.species.iter_mut().enumerate() {
                            let mut rgb = [
                                (sp.color[0] * 255.0) as u8,
                                (sp.color[1] * 255.0) as u8,
                                (sp.color[2] * 255.0) as u8,
                            ];
                            if ui.color_edit_button_srgb(&mut rgb).changed() {
                                sp.color = [
                                    rgb[0] as f32 / 255.0,
                                    rgb[1] as f32 / 255.0,
                                    rgb[2] as f32 / 255.0,
                                ];
                            }
                            ui.add(egui::TextEdit::singleline(&mut sp.symbol).desired_width(34.0));
                            ui.add(egui::DragValue::new(&mut sp.count).speed(1.0).range(0..=400));
                            if ui
                                .add(egui::DragValue::new(&mut sp.mass).speed(0.2).range(0.1..=64.0))
                                .on_hover_text(format!("Auto radius r={:.2} (∝ m^1/3)", sp.radius))
                                .changed()
                            {
                                sp.radius = atoms_core::force::radius_from_mass(sp.mass);
                            }
                            ui.add(egui::DragValue::new(&mut sp.max_valence).speed(0.25).range(0.0..=8.0));
                            ui.add(egui::DragValue::new(&mut sp.electronegativity).speed(0.02).range(0.0..=1.2));
                            if can_delete && ui.small_button("Del").clicked() {
                                remove_idx = Some(idx);
                            } else {
                                ui.label("");
                            }
                            ui.end_row();
                        }
                    });
                if let Some(i) = remove_idx {
                    draft.species.remove(i);
                }

                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    if ui.small_button("+ Add Species").clicked() {
                        draft.species.push(SpeciesConfig {
                            symbol: format!("X{}", draft.species.len() + 1),
                            name: "Custom".into(),
                            mass: 2.0,
                            radius: atoms_core::force::radius_from_mass(2.0),
                            max_valence: 3.0,
                            electronegativity: 0.60,
                            preferred_angle_deg: 109.5,
                            angle_stiffness: 1.5,
                            allow_double_bond: false,
                            color: [0.95, 0.78, 0.32],
                            count: 20,
                        });
                    }
                    ui.label(
                        RichText::new(format!(
                            "Free: {}  •  In molecules: {}  •  Total: {} atoms",
                            draft.total_particles(),
                            draft.total_template_atoms(),
                            draft.total_particles() + draft.total_template_atoms()
                        ))
                        .monospace()
                        .small()
                        .weak(),
                    );
                    if draft.total_particles() > 0 && ui.small_button("Zero free").on_hover_text("Set all free atoms to 0 so you can test single pre-built molecules alone").clicked() {
                        for sp in &mut draft.species {
                            sp.count = 0;
                        }
                    }
                });

                // Pre-built Molecules Picker (left: drawn structure, right: name & formula)
                ui.separator();
                ui.label(RichText::new("Pre-built Molecules").strong());
                let templates = builtin_molecule_templates();
                if ui_state.selected_tpl_idx >= templates.len() {
                    ui_state.selected_tpl_idx = 0;
                }
                let cur_tpl = &templates[ui_state.selected_tpl_idx];

                ui.horizontal(|ui| {
                    // Selected preview badge on the left of the dropdown
                    draw_molecule_mini(ui, cur_tpl, Vec2::new(40.0, 26.0));
                    let picker_id = ui.make_persistent_id(egui::Id::new("mol_tpl_picker"));
                    if ui_state.open_mol_picker {
                        ui_state.open_mol_picker = false;
                        ui.memory_mut(|m| m.open_popup(picker_id.with("popup")));
                    }
                    egui::ComboBox::from_id_salt("mol_tpl_picker")
                        .width(245.0)
                        .height(340.0)
                        .selected_text(format!("{} ({})", cur_tpl.name, cur_tpl.formula))
                        .show_ui(ui, |ui| {
                            for (idx, tpl) in templates.iter().enumerate() {
                                let is_sel = idx == ui_state.selected_tpl_idx;
                                let row_resp = ui
                                    .horizontal(|ui| {
                                        draw_molecule_mini(ui, tpl, Vec2::new(44.0, 28.0));
                                        let label = RichText::new(format!(
                                            "{}  ({})",
                                            tpl.name, tpl.formula
                                        ))
                                        .strong();
                                        let sub = RichText::new(tpl.category.label())
                                            .small()
                                            .weak();
                                        ui.vertical(|ui| {
                                            ui.set_min_width(175.0);
                                            if ui.selectable_label(is_sel, label).clicked() {
                                                ui_state.selected_tpl_idx = idx;
                                                ui.close_menu();
                                            }
                                            ui.label(sub);
                                        });
                                    })
                                    .response;
                                if row_resp.clicked() {
                                    ui_state.selected_tpl_idx = idx;
                                    ui.close_menu();
                                }
                                ui.separator();
                            }
                        });
                    ui.label(RichText::new("×").weak());
                    ui.add(egui::DragValue::new(&mut ui_state.add_mol_count).speed(0.2).range(1..=40));
                    if ui.button("+ Add").clicked() {
                        let spec = format!("{}:{}", cur_tpl.id, ui_state.add_mol_count);
                        let _ = draft.apply_molecule_spec(&spec);
                    }
                });

                if !draft.molecules.is_empty() {
                    ui.add_space(4.0);
                    let mut remove_mol_idx: Option<usize> = None;
                    egui::ScrollArea::vertical()
                        .id_salt("queued_molecules_scroll")
                        .max_height(130.0)
                        .show(ui, |ui| {
                            for (idx, m) in draft.molecules.iter_mut().enumerate() {
                                let Some(tpl) = find_molecule_template(&m.template_id) else {
                                    continue;
                                };
                                ui.horizontal(|ui| {
                                    draw_molecule_mini(ui, &tpl, Vec2::new(38.0, 24.0));
                                    ui.label(
                                        RichText::new(format!("{} ({})", tpl.name, tpl.formula))
                                            .strong(),
                                    );
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        if ui.small_button("Del").clicked() {
                                            remove_mol_idx = Some(idx);
                                        }
                                        ui.add(egui::DragValue::new(&mut m.count).speed(0.2).range(0..=50));
                                        ui.label(RichText::new("×").small().weak());
                                    });
                                });
                            }
                        });
                    if let Some(i) = remove_mol_idx {
                        draft.molecules.remove(i);
                    }
                    draft.molecules.retain(|m| m.count > 0);
                }

                ui.separator();
                ui.horizontal(|ui| {
                    ui.label("Name:");
                    ui.add(egui::TextEdit::singleline(&mut ui_state.preset_name).desired_width(140.0));
                    if ui.button("Save Preset").clicked() {
                        save_now = true;
                    }
                    if ui.button(RichText::new("Apply & Reset").strong()).clicked() {
                        apply_now = true;
                    }
                });

                if !ui_state.saved_presets.is_empty() {
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Saved:").small().weak());
                        for path in &ui_state.saved_presets {
                            let label = path
                                .file_stem()
                                .and_then(|s| s.to_str())
                                .unwrap_or("preset");
                            if ui.small_button(label).clicked() {
                                load_path = Some(path.clone());
                            }
                        }
                    });
                }
            });

        if save_now {
            let clean_name: String = ui_state
                .preset_name
                .trim()
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
                .collect();
            let fname = if clean_name.is_empty() { "custom".into() } else { clean_name };
            let path = PathBuf::from(format!("presets/{fname}.toml"));
            if let Some(cfg) = ui_state.draft_config.as_mut() {
                for m in cfg.molecules.clone() {
                    if m.count > 0 {
                        if let Some(tpl) = find_molecule_template(&m.template_id) {
                            cfg.ensure_species_for_template(&tpl);
                        }
                    }
                }
                match cfg.validate().map_err(|e| e.into()).and_then(|()| cfg.write_toml_file(&path)) {
                    Ok(()) => {
                        ui_state.status_message =
                            Some((format!("Saved {}", path.display()), std::time::Instant::now()));
                        ui_state.refresh_presets();
                    }
                    Err(e) => {
                        ui_state.status_message =
                            Some((format!("Save error: {e}"), std::time::Instant::now()));
                    }
                }
            }
        }
        if let Some(path) = load_path {
            match SimConfig::from_toml_file(&path) {
                Ok(cfg) => {
                    if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                        ui_state.preset_name = stem.to_string();
                    }
                    ui_state.draft_config = Some(cfg.clone());
                    ui_state.pending_apply_config = Some(cfg);
                    ui_state.status_message =
                        Some((format!("Loaded {}", path.display()), std::time::Instant::now()));
                }
                Err(e) => {
                    ui_state.status_message =
                        Some((format!("Load error: {e}"), std::time::Instant::now()));
                }
            }
        }
        if apply_now {
            if let Some(mut cfg) = ui_state.draft_config.clone() {
                for m in cfg.molecules.clone() {
                    if m.count > 0 {
                        if let Some(tpl) = find_molecule_template(&m.template_id) {
                            cfg.ensure_species_for_template(&tpl);
                        }
                    }
                }
                match cfg.validate() {
                    Ok(()) => {
                        ui_state.draft_config = Some(cfg.clone());
                        ui_state.pending_apply_config = Some(cfg);
                    }
                    Err(e) => {
                        ui_state.status_message =
                            Some((format!("Invalid mix: {e}"), std::time::Instant::now()));
                    }
                }
            }
        }
        if !open {
            ui_state.builder_open = false;
        }
    }

    sim_rect
}

fn draw_molecule_mini(ui: &mut egui::Ui, tpl: &MoleculeTemplate, size: Vec2) {
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(10, 14, 21));
    painter.rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0_f32, Color32::from_rgb(44, 54, 72)),
        egui::StrokeKind::Inside,
    );

    let half_w = 0.5 * (rect.width() - 9.0).max(6.0);
    let half_h = 0.5 * (rect.height() - 8.0).max(6.0);
    let scale = half_w.min(half_h);
    let c = rect.center();
    let to_pt = |p: [f32; 2]| Pos2::new(c.x + p[0] * scale, c.y + p[1] * scale);

    // Draw bonds first (double bonds rendered as twin parallel lines!)
    for b in &tpl.bonds {
        let pa = to_pt(tpl.atoms[b.a].pos2d);
        let pb = to_pt(tpl.atoms[b.b].pos2d);
        if b.order >= 2 {
            let d = pb - pa;
            let len = d.length().max(0.001);
            let n = Vec2::new(-d.y / len, d.x / len) * 1.45;
            let st = Stroke::new(1.1_f32, Color32::from_rgb(165, 182, 208));
            painter.line_segment([pa + n, pb + n], st);
            painter.line_segment([pa - n, pb - n], st);
        } else {
            painter.line_segment([pa, pb], Stroke::new(1.25_f32, Color32::from_rgb(138, 152, 174)));
        }
    }

    // Draw atoms using the canonical CPK colors (H white, C dark gray + rim, O red, N azure)
    for a in &tpl.atoms {
        let sp = canonical_species(a.symbol, 0);
        let col = Color32::from_rgb(
            (sp.color[0] * 255.0) as u8,
            (sp.color[1] * 255.0) as u8,
            (sp.color[2] * 255.0) as u8,
        );
        let r = match a.symbol {
            "H" => 2.1_f32,
            _ => 3.3_f32,
        };
        let pt = to_pt(a.pos2d);
        painter.circle_filled(pt, r, col);
        if a.symbol == "C" {
            painter.circle_stroke(pt, r, Stroke::new(0.75_f32, Color32::from_rgb(135, 142, 156)));
        }
    }
}

fn list_saved_presets() -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir("presets") else {
        return Vec::new();
    };
    let mut out: Vec<PathBuf> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|x| x.to_str()) == Some("toml"))
        .collect();
    out.sort();
    out
}

fn draw_energy_chart(ui: &mut egui::Ui, history: &VecDeque<EnergySample>) {
    let desired = Vec2::new(ui.available_width().max(180.0), 62.0);
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(10, 13, 19));
    painter.rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0_f32, Color32::from_rgb(40, 48, 62)),
        egui::StrokeKind::Inside,
    );

    if history.len() < 2 {
        return;
    }

    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for s in history {
        for v in [s.ke, s.pe_bond, s.internal, s.total] {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
    }
    let span = (max_v - min_v).max(1.0);
    let pad_y = 0.08 * span;
    let lo = min_v - pad_y;
    let hi = max_v + pad_y;

    let to_pt = |i: usize, val: f64| -> Pos2 {
        let x = rect.left() + 4.0 + (rect.width() - 8.0) * (i as f32 / (history.len() - 1) as f32);
        let t = ((val - lo) / (hi - lo)) as f32;
        let y = rect.bottom() - 4.0 - (rect.height() - 8.0) * t;
        Pos2::new(x, y)
    };

    // Zero baseline
    if lo < 0.0 && hi > 0.0 {
        let y0 = to_pt(0, 0.0).y;
        painter.line_segment(
            [Pos2::new(rect.left() + 2.0, y0), Pos2::new(rect.right() - 2.0, y0)],
            Stroke::new(1.0_f32, Color32::from_rgb(45, 55, 70)),
        );
    }

    let series: &[(Color32, fn(&EnergySample) -> f64)] = &[
        (Color32::from_rgb(95, 215, 165), |s| s.pe_bond),
        (Color32::from_rgb(185, 145, 255), |s| s.internal),
        (Color32::from_rgb(245, 175, 85), |s| s.ke),
        (Color32::from_rgb(235, 240, 248), |s| s.total),
    ];

    for &(color, f) in series {
        let pts: Vec<Pos2> = history.iter().enumerate().map(|(i, s)| to_pt(i, f(s))).collect();
        painter.add(egui::Shape::line(pts, Stroke::new(1.5_f32, color)));
    }
}

fn draw_potential_plot(
    ui: &mut egui::Ui,
    sim: &Simulation,
    sp_a_idx: usize,
    sp_b_idx: usize,
    env: Option<(f64, f64, f64, f64)>,
    current_r: Option<f64>,
) {
    let sp_a = &sim.config.species[sp_a_idx];
    let sp_b = &sim.config.species[sp_b_idx];
    let sigma = pair_sigma(sp_a, sp_b);
    let r_cut = pair_bond_cutoff(&sim.config.forces, sp_a, sp_b);
    let r_min = (0.55 * sigma).max(0.2);
    let r_max = (r_cut + 0.6).max(sigma + 1.0);

    let desired = Vec2::new(ui.available_width().max(180.0), 108.0);
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(10, 13, 19));
    painter.rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0_f32, Color32::from_rgb(40, 48, 62)),
        egui::StrokeKind::Inside,
    );

    let samples = 72usize;
    let mut bare_vals = Vec::with_capacity(samples);
    let mut eff_vals = Vec::with_capacity(samples);
    let mut min_v = -0.5_f64;
    let mut max_v = 1.0_f64;
    let cap_v = (sim.config.forces.bond_depth * 2.2).max(5.0);

    for k in 0..samples {
        let r = r_min + (r_max - r_min) * (k as f64 / (samples - 1) as f64);
        let vb = bare_pair_potential(&sim.config.forces, sp_a, sp_b, r).clamp(-cap_v, cap_v);
        bare_vals.push((r, vb));
        min_v = min_v.min(vb);
        max_v = max_v.max(vb);

        if let Some((ea, eb, qa, qb)) = env {
            let ve = effective_pair_potential(&sim.config.forces, sp_a, sp_b, ea, eb, qa, qb, r)
                .clamp(-cap_v, cap_v);
            eff_vals.push((r, ve));
            min_v = min_v.min(ve);
            max_v = max_v.max(ve);
        }
    }

    let pad = 0.1 * (max_v - min_v).max(1.0);
    let lo = min_v - pad;
    let hi = max_v + pad;

    let to_pt = |r: f64, v: f64| -> Pos2 {
        let tx = ((r - r_min) / (r_max - r_min)) as f32;
        let ty = ((v - lo) / (hi - lo)) as f32;
        Pos2::new(
            rect.left() + 6.0 + (rect.width() - 12.0) * tx,
            rect.bottom() - 6.0 - (rect.height() - 12.0) * ty,
        )
    };

    // Zero potential line
    let y0 = to_pt(r_min, 0.0).y;
    painter.line_segment(
        [Pos2::new(rect.left() + 2.0, y0), Pos2::new(rect.right() - 2.0, y0)],
        Stroke::new(1.0_f32, Color32::from_rgb(55, 65, 82)),
    );

    // Bare potential curve (cyan)
    let bare_pts: Vec<Pos2> = bare_vals.iter().map(|&(r, v)| to_pt(r, v)).collect();
    painter.add(egui::Shape::line(
        bare_pts,
        Stroke::new(1.8_f32, Color32::from_rgb(90, 200, 245)),
    ));

    // Effective potential curve (amber) when inside a molecule
    if !eff_vals.is_empty() {
        let eff_pts: Vec<Pos2> = eff_vals.iter().map(|&(r, v)| to_pt(r, v)).collect();
        painter.add(egui::Shape::line(
            eff_pts,
            Stroke::new(2.0_f32, Color32::from_rgb(250, 185, 70)),
        ));
    }

    // Current pair distance dot
    if let Some(r_now) = current_r {
        if r_now >= r_min && r_now <= r_max {
            let v_now = if let Some((ea, eb, qa, qb)) = env {
                effective_pair_potential(&sim.config.forces, sp_a, sp_b, ea, eb, qa, qb, r_now)
            } else {
                bare_pair_potential(&sim.config.forces, sp_a, sp_b, r_now)
            }
            .clamp(-cap_v, cap_v);
            let pt = to_pt(r_now, v_now);
            painter.circle_filled(pt, 4.5, Color32::from_rgb(255, 240, 110));
        }
    }

    // Tiny legend caption inside corner
    let well_depth = bare_vals.iter().map(|&(_, v)| v).fold(0.0_f64, f64::min);
    let label = if env.is_some() {
        format!("cyan=bare ({well_depth:.1})  amber=live eff")
    } else if sim.config.forces.bond_lock_mult > 1.01 {
        format!(
            "in={well_depth:.1}  exit×{:.1} ({:.1})  r_cut={r_cut:.2}",
            sim.config.forces.bond_lock_mult,
            well_depth * sim.config.forces.bond_lock_mult
        )
    } else {
        format!("well={well_depth:.2}  r_eq={sigma:.2}  r_cut={r_cut:.2}")
    };
    painter.text(
        Pos2::new(rect.left() + 6.0, rect.top() + 3.0),
        egui::Align2::LEFT_TOP,
        label,
        egui::FontId::monospace(10.0),
        Color32::from_rgb(175, 190, 210),
    );
}

fn draw_molecule_strip(ui: &mut egui::Ui, diag: &Diagnostics, ui_state: &mut UiState) {
    let ttl = ui_state.mol_history.ttl_steps;
    let filtered: Vec<_> = ui_state
        .mol_history
        .slots
        .iter()
        .filter(|s| match ui_state.mol_filter {
            MoleculeFilter::All => true,
            MoleculeFilter::Complete => s.is_complete(),
        })
        .collect();

    // Compact header bar
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("Molecules")
                .strong()
                .small()
                .color(Color32::from_rgb(185, 205, 232)),
        );
        ui.label(
            RichText::new(format!(
                "{} active · {} complete",
                diag.molecules.bonded_molecules, diag.molecules.complete_molecules
            ))
            .monospace()
            .small()
            .weak(),
        );
        ui.add_space(6.0);
        ui.selectable_value(&mut ui_state.mol_filter, MoleculeFilter::All, RichText::new("All").small());
        ui.selectable_value(
            &mut ui_state.mol_filter,
            MoleculeFilter::Complete,
            RichText::new("Complete").small(),
        );
        if let Some(hl) = ui_state.highlighted_formula.clone() {
            ui.add_space(6.0);
            if ui
                .small_button(
                    RichText::new(format!("Focus: {hl} ×"))
                        .color(Color32::from_rgb(72, 240, 255))
                        .strong(),
                )
                .on_hover_text("Clear molecule highlight")
                .clicked()
            {
                ui_state.highlighted_formula = None;
            }
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.small_button("×").on_hover_text("Hide molecule grid").clicked() {
                ui_state.show_mol_strip = false;
            }
            ui.add_space(4.0);
            ui.label(
                RichText::new("0 aging")
                    .small()
                    .color(Color32::from_rgb(120, 130, 146)),
            );
            ui.add_space(4.0);
            ui.label(
                RichText::new("open")
                    .small()
                    .color(Color32::from_rgb(240, 184, 87)),
            );
            let (d2, _) = ui.allocate_exact_size(Vec2::splat(7.0), egui::Sense::hover());
            ui.painter().circle_filled(d2.center(), 3.0, Color32::from_rgb(240, 184, 87));
            ui.add_space(4.0);
            ui.label(
                RichText::new("complete")
                    .small()
                    .color(Color32::from_rgb(72, 218, 140)),
            );
            let (d1, _) = ui.allocate_exact_size(Vec2::splat(7.0), egui::Sense::hover());
            ui.painter().circle_filled(d1.center(), 3.0, Color32::from_rgb(72, 218, 140));
        });
    });

    ui.add_space(4.0);

    // 2-row stable-ordered grid filled column by column (highest count at top-left).
    const CARD_W: f32 = 88.0;
    const CARD_H: f32 = 22.0;
    const GAP_X: f32 = 5.0;
    const GAP_Y: f32 = 4.0;
    let avail_w = ui.available_width().max(CARD_W);
    let cols = (((avail_w + GAP_X) / (CARD_W + GAP_X)).floor() as usize).max(1);
    let max_cards = cols * 2;
    let grid_h = CARD_H * 2.0 + GAP_Y;
    let (grid_rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, grid_h), egui::Sense::hover());

    if filtered.is_empty() {
        let msg = match ui_state.mol_filter {
            MoleculeFilter::All => "No bonded molecules yet — waiting for collisions…",
            MoleculeFilter::Complete => "No valence-complete molecules yet — waiting for full bonds…",
        };
        ui.painter().text(
            Pos2::new(grid_rect.left() + 4.0, grid_rect.center().y),
            egui::Align2::LEFT_CENTER,
            msg,
            egui::FontId::proportional(11.5),
            Color32::from_rgb(120, 132, 150),
        );
        return;
    }

    let font_formula = egui::FontId::monospace(11.0);
    let font_count = egui::FontId::monospace(10.5);

    for (idx, slot) in filtered.iter().take(max_cards).enumerate() {
        let col = idx / 2;
        let row = idx % 2;
        let x = grid_rect.left() + col as f32 * (CARD_W + GAP_X);
        let y = grid_rect.top() + row as f32 * (CARD_H + GAP_Y);
        let card = Rect::from_min_size(Pos2::new(x, y), Vec2::new(CARD_W, CARD_H));

        let is_hl = ui_state.highlighted_formula.as_deref() == Some(slot.formula.as_str());
        let alpha = slot.opacity(ttl);
        let fade = |c: Color32| -> Color32 {
            Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), (alpha * 255.0).round() as u8)
        };

        let (bg, border, dot, text_col, stroke_w) = if is_hl {
            (
                Color32::from_rgb(18, 48, 60),
                Color32::from_rgb(64, 240, 255),
                Color32::from_rgb(88, 246, 255),
                Color32::from_rgb(236, 252, 255),
                2.0_f32,
            )
        } else if slot.count == 0 {
            (
                fade(Color32::from_rgb(24, 28, 36)),
                fade(Color32::from_rgb(70, 78, 92)),
                fade(Color32::from_rgb(110, 118, 132)),
                fade(Color32::from_rgb(148, 156, 170)),
                1.0_f32,
            )
        } else if slot.is_complete() {
            (
                Color32::from_rgb(18, 38, 31),
                Color32::from_rgb(62, 188, 124),
                Color32::from_rgb(72, 224, 144),
                Color32::from_rgb(225, 248, 236),
                1.0_f32,
            )
        } else {
            (
                Color32::from_rgb(38, 31, 20),
                Color32::from_rgb(198, 148, 62),
                Color32::from_rgb(242, 186, 86),
                Color32::from_rgb(248, 234, 204),
                1.0_f32,
            )
        };

        let painter = ui.painter();
        painter.rect_filled(card, CornerRadius::same(4), bg);
        painter.rect_stroke(
            card,
            CornerRadius::same(4),
            Stroke::new(stroke_w, border),
            egui::StrokeKind::Inside,
        );
        painter.circle_filled(Pos2::new(card.left() + 8.0, card.center().y), 3.0, dot);

        // Truncate overly long formulas gracefully so they never bleed outside the pill.
        let formula_txt = if slot.formula.len() > 7 {
            format!("{}…", &slot.formula[..6])
        } else {
            slot.formula.clone()
        };
        painter.text(
            Pos2::new(card.left() + 15.0, card.center().y),
            egui::Align2::LEFT_CENTER,
            formula_txt,
            font_formula.clone(),
            text_col,
        );

        let count_txt = if slot.count == 0 {
            "0".to_string()
        } else {
            format!("×{}", slot.count)
        };
        painter.text(
            Pos2::new(card.right() - 5.0, card.center().y),
            egui::Align2::RIGHT_CENTER,
            count_txt,
            font_count.clone(),
            if slot.count == 0 {
                text_col
            } else {
                dot
            },
        );

        // Click to highlight/unhighlight all instances of this molecule in the 2D/3D view!
        let resp = ui.interact(card, egui::Id::new(("mol_card", &slot.formula)), egui::Sense::click());
        if resp.clicked() {
            if is_hl {
                ui_state.highlighted_formula = None;
            } else if slot.count > 0 {
                ui_state.highlighted_formula = Some(slot.formula.clone());
            }
        }
        if slot.count > 0 || is_hl {
            resp.clone().on_hover_cursor(egui::CursorIcon::PointingHand);
        }
        resp.on_hover_text(if slot.count == 0 {
            let left = ttl.saturating_sub(slot.age_at_zero_steps);
            format!(
                "{}  (count: 0, peak: {})\nStatus: extinct ({})\nFades out in {} steps",
                slot.formula,
                slot.peak_count,
                if slot.ever_complete { "was complete" } else { "open valence" },
                left
            )
        } else {
            format!(
                "{}  (count: {}, complete: {}/{}, peak: {})\nAtoms: {}  •  Min open valence slots: {}\n{}",
                slot.formula,
                slot.count,
                slot.complete_count,
                slot.count,
                slot.peak_count,
                slot.size,
                slot.free_slots,
                if is_hl { "Click to clear highlight" } else { "Click to highlight in cube/box" }
            )
        });
    }

    if filtered.len() > max_cards {
        let hidden = filtered.len() - max_cards;
        ui.painter().text(
            Pos2::new(grid_rect.right() - 2.0, grid_rect.bottom() - 2.0),
            egui::Align2::RIGHT_BOTTOM,
            format!("+{hidden} more"),
            egui::FontId::monospace(9.5),
            Color32::from_rgb(135, 148, 168),
        );
    }
}
