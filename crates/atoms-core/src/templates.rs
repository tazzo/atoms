use std::f64::consts::{PI, TAU};

use crate::config::{ForceConfig, SpeciesConfig};
use crate::force::{bond_order, pair_sigma, radius_from_mass};
use crate::vec::Vec3;

/// Category used to group pre-built molecules (ready to extend with sugars & amino acids).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoleculeCategory {
    Basic,
    Hydrocarbon,
    Aromatic,
    Oxygenated,
    Amine,
    Sugar,
}

impl MoleculeCategory {
    pub fn label(self) -> &'static str {
        match self {
            Self::Basic => "Base",
            Self::Hydrocarbon => "Idrocarburi",
            Self::Aromatic => "Aromatici",
            Self::Oxygenated => "Ossigenati",
            Self::Amine => "Ammine",
            Self::Sugar => "Zuccheri",
        }
    }
}

#[derive(Clone, Debug)]
pub struct TemplateAtom {
    pub symbol: &'static str,
    /// Normalized 2D coordinates used for structural mini-diagrams in the UI dropdown.
    pub pos2d: [f32; 2],
    /// Initial 3D physical coordinates (centered near origin, scaled around engine bond lengths).
    pub pos3d: [f64; 3],
}

#[derive(Clone, Debug)]
pub struct TemplateBond {
    pub a: usize,
    pub b: usize,
    /// Bond multiplicity: `1` = single, `2` = double.
    pub order: u8,
}

#[derive(Clone, Debug)]
pub struct MoleculeTemplate {
    pub id: &'static str,
    pub name: &'static str,
    pub formula: &'static str,
    pub category: MoleculeCategory,
    pub atoms: Vec<TemplateAtom>,
    pub bonds: Vec<TemplateBond>,
}

/// Standard CPK color & physical defaults for core biogenic elements.
///
/// Colors requested:
/// - H: White
/// - C: Dark gray (readable charcoal against dark viewport)
/// - O: Red
/// - N: Azure blue
pub fn canonical_species(symbol: &str, count: usize) -> SpeciesConfig {
    match symbol {
        "H" => SpeciesConfig {
            symbol: "H".into(),
            name: "Hydrogen (1-bond)".into(),
            mass: 1.0,
            radius: radius_from_mass(1.0),
            max_valence: 1.0,
            electronegativity: 0.20,
            preferred_angle_deg: 0.0,
            angle_stiffness: 0.0,
            allow_double_bond: false,
            color: [0.95, 0.96, 0.98],
            count,
        },
        "C" => SpeciesConfig {
            symbol: "C".into(),
            name: "Carbon (4-bond)".into(),
            mass: 12.0,
            radius: radius_from_mass(12.0),
            max_valence: 4.0,
            electronegativity: 0.50,
            preferred_angle_deg: 109.5,
            angle_stiffness: 2.0,
            allow_double_bond: true,
            color: [0.30, 0.32, 0.37],
            count,
        },
        "O" => SpeciesConfig {
            symbol: "O".into(),
            name: "Oxygen (2-bond)".into(),
            mass: 16.0,
            radius: radius_from_mass(16.0),
            max_valence: 2.0,
            electronegativity: 0.85,
            preferred_angle_deg: 104.5,
            angle_stiffness: 12.0,
            allow_double_bond: true,
            color: [0.96, 0.21, 0.23],
            count,
        },
        "N" => SpeciesConfig {
            symbol: "N".into(),
            name: "Nitrogen (3-bond)".into(),
            mass: 14.0,
            radius: radius_from_mass(14.0),
            max_valence: 3.0,
            electronegativity: 0.72,
            preferred_angle_deg: 107.0,
            angle_stiffness: 6.5,
            allow_double_bond: true,
            color: [0.22, 0.64, 1.00],
            count,
        },
        other => SpeciesConfig {
            symbol: other.into(),
            name: format!("Custom ({other})"),
            mass: 12.0,
            radius: radius_from_mass(12.0),
            max_valence: 2.0,
            electronegativity: 0.5,
            preferred_angle_deg: 109.5,
            angle_stiffness: 2.0,
            allow_double_bond: false,
            color: [0.90, 0.74, 0.32],
            count,
        },
    }
}

/// Ideal bond length between two canonical species for the given force config.
fn ideal_bond_len(sym_a: &str, sym_b: &str, forces: &ForceConfig) -> f64 {
    let a = canonical_species(sym_a, 0);
    let b = canonical_species(sym_b, 0);
    let sigma = pair_sigma(&a, &b);
    let shrink = forces.bond_core_shrink.clamp(0.55, 1.0);
    let _ = bond_order;
    (sigma * shrink).max(0.52)
}

/// Returns the built-in catalog of 16 pre-built molecular templates.
/// Ready to be extended with simple carbohydrates (pentoses/hexoses) and amino acids.
pub fn builtin_molecule_templates() -> Vec<MoleculeTemplate> {
    let fc = ForceConfig::default();
    vec![
        water_tpl(&fc),
        methane_tpl(&fc),
        ethane_tpl(&fc),
        propane_tpl(&fc),
        butane_tpl(&fc),
        cyclohexane_tpl(&fc),
        ethene_tpl(&fc),
        propene_tpl(&fc),
        benzene_tpl(&fc),
        toluene_tpl(&fc),
        formaldehyde_tpl(&fc),
        acetaldehyde_tpl(&fc),
        methanol_tpl(&fc),
        ethanol_tpl(&fc),
        acetone_tpl(&fc),
        methylamine_tpl(&fc),
        glucose_tpl(&fc),
    ]
}

pub fn find_molecule_template(id_or_formula: &str) -> Option<MoleculeTemplate> {
    let needle = id_or_formula.trim().to_ascii_lowercase();
    builtin_molecule_templates().into_iter().find(|t| {
        t.id.eq_ignore_ascii_case(&needle)
            || t.name.eq_ignore_ascii_case(&needle)
            || t.formula.eq_ignore_ascii_case(&needle)
    })
}

fn atom(symbol: &'static str, p2: [f32; 2], p3: [f64; 3]) -> TemplateAtom {
    TemplateAtom {
        symbol,
        pos2d: p2,
        pos3d: p3,
    }
}

fn bond(a: usize, b: usize, order: u8) -> TemplateBond {
    TemplateBond { a, b, order }
}

fn normalize_center(atoms: &mut [TemplateAtom]) {
    if atoms.is_empty() {
        return;
    }
    let n = atoms.len() as f64;
    let mut cx = 0.0;
    let mut cy = 0.0;
    let mut cz = 0.0;
    let mut mx = 0.0_f32;
    let mut my = 0.0_f32;
    for a in atoms.iter() {
        cx += a.pos3d[0];
        cy += a.pos3d[1];
        cz += a.pos3d[2];
        mx += a.pos2d[0];
        my += a.pos2d[1];
    }
    cx /= n;
    cy /= n;
    cz /= n;
    mx /= atoms.len() as f32;
    my /= atoms.len() as f32;

    let mut max_r2 = 0.01_f32;
    for a in atoms.iter_mut() {
        a.pos3d[0] -= cx;
        a.pos3d[1] -= cy;
        a.pos3d[2] -= cz;
        a.pos2d[0] -= mx;
        a.pos2d[1] -= my;
        max_r2 = max_r2.max(a.pos2d[0].abs()).max(a.pos2d[1].abs());
    }
    // Scale 2D sketch cleanly into [-0.9, 0.9]
    let inv = 0.88 / max_r2;
    for a in atoms.iter_mut() {
        a.pos2d[0] *= inv;
        a.pos2d[1] *= inv;
    }
}

fn finish(
    id: &'static str,
    name: &'static str,
    formula: &'static str,
    category: MoleculeCategory,
    mut atoms: Vec<TemplateAtom>,
    bonds: Vec<TemplateBond>,
) -> MoleculeTemplate {
    normalize_center(&mut atoms);
    MoleculeTemplate {
        id,
        name,
        formula,
        category,
        atoms,
        bonds,
    }
}

/// Add tetrahedral hydrogens around atom `center_idx` along directions away from `existing_dirs`.
fn add_tetra_h(
    atoms: &mut Vec<TemplateAtom>,
    bonds: &mut Vec<TemplateBond>,
    center_idx: usize,
    center_sym: &str,
    existing_dirs: &[Vec3],
    needed: usize,
    fc: &ForceConfig,
) {
    let base = Vec3::new(
        atoms[center_idx].pos3d[0],
        atoms[center_idx].pos3d[1],
        atoms[center_idx].pos3d[2],
    );
    let len = ideal_bond_len(center_sym, "H", fc);
    let dirs = complete_tetra_dirs(existing_dirs, needed);
    let p2_base = atoms[center_idx].pos2d;
    for (k, d) in dirs.into_iter().enumerate() {
        let p3 = base + d * len;
        // Spread hydrogens cleanly around the heavy atom in 2D sketch
        let ang = if existing_dirs.is_empty() {
            k as f32 * std::f32::consts::FRAC_PI_2 + std::f32::consts::FRAC_PI_4
        } else {
            let avg_x: f32 = existing_dirs.iter().map(|v| v.x as f32).sum();
            let avg_y: f32 = existing_dirs.iter().map(|v| v.y as f32).sum();
            let away = (-avg_y).atan2(-avg_x);
            let spread = match needed {
                1 => 0.0,
                2 => 0.68 * (k as f32 - 0.5) * 2.0,
                3 => 1.05 * (k as f32 - 1.0),
                _ => k as f32 * 1.57,
            };
            away + spread
        };
        let p2 = [p2_base[0] + 0.52 * ang.cos(), p2_base[1] + 0.52 * ang.sin()];
        let h_idx = atoms.len();
        atoms.push(atom("H", p2, [p3.x, p3.y, p3.z]));
        bonds.push(bond(center_idx, h_idx, 1));
    }
}

fn norm(v: Vec3) -> Vec3 {
    let l = v.norm();
    if l < 1e-12 {
        Vec3::new(1.0, 0.0, 0.0)
    } else {
        v * (1.0 / l)
    }
}

fn ortho_basis(axis: Vec3) -> (Vec3, Vec3) {
    let a = norm(axis);
    let ref_v = if a.z.abs() < 0.8 {
        Vec3::new(0.0, 0.0, 1.0)
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    };
    let u = norm(Vec3::new(
        a.y * ref_v.z - a.z * ref_v.y,
        a.z * ref_v.x - a.x * ref_v.z,
        a.x * ref_v.y - a.y * ref_v.x,
    ));
    let w = Vec3::new(
        a.y * u.z - a.z * u.y,
        a.z * u.x - a.x * u.z,
        a.x * u.y - a.y * u.x,
    );
    (u, w)
}

fn complete_tetra_dirs(existing: &[Vec3], needed: usize) -> Vec<Vec3> {
    if needed == 0 {
        return Vec::new();
    }
    match existing.len() {
        0 => {
            let t = 1.0 / 3.0_f64.sqrt();
            vec![
                Vec3::new(t, t, t),
                Vec3::new(t, -t, -t),
                Vec3::new(-t, t, -t),
                Vec3::new(-t, -t, t),
            ]
            .into_iter()
            .take(needed)
            .collect()
        }
        1 => {
            let a = norm(existing[0]) * -1.0;
            let (u, w) = ortho_basis(a);
            let cos_c = (180.0 - 109.5_f64).to_radians().cos();
            let sin_c = (180.0 - 109.5_f64).to_radians().sin();
            (0..needed)
                .map(|k| {
                    let phi = k as f64 * (TAU / 3.0);
                    norm(a * cos_c + (u * phi.cos() + w * phi.sin()) * sin_c)
                })
                .collect()
        }
        2 => {
            let d0 = norm(existing[0]);
            let d1 = norm(existing[1]);
            let bis = norm((d0 + d1) * -1.0);
            let perp = norm(Vec3::new(
                d0.y * d1.z - d0.z * d1.y,
                d0.z * d1.x - d0.x * d1.z,
                d0.x * d1.y - d0.y * d1.x,
            ));
            let half = (109.5_f64 * 0.5).to_radians();
            vec![
                norm(bis * half.cos() + perp * half.sin()),
                norm(bis * half.cos() - perp * half.sin()),
            ]
            .into_iter()
            .take(needed)
            .collect()
        }
        _ => {
            let sum: Vec3 = existing.iter().copied().fold(Vec3::ZERO, |acc, v| acc + norm(v));
            vec![norm(sum * -1.0)]
        }
    }
}

fn water_tpl(fc: &ForceConfig) -> MoleculeTemplate {
    let l = ideal_bond_len("O", "H", fc);
    let half = (104.5_f64 * 0.5).to_radians();
    let atoms = vec![
        atom("O", [0.0, -0.18], [0.0, 0.0, 0.0]),
        atom("H", [-0.66, 0.34], [-l * half.sin(), l * half.cos(), 0.0]),
        atom("H", [0.66, 0.34], [l * half.sin(), l * half.cos(), 0.0]),
    ];
    let bonds = vec![bond(0, 1, 1), bond(0, 2, 1)];
    finish("water", "Acqua", "H2O", MoleculeCategory::Basic, atoms, bonds)
}

fn methane_tpl(fc: &ForceConfig) -> MoleculeTemplate {
    let l = ideal_bond_len("C", "H", fc);
    let t = l / 3.0_f64.sqrt();
    let atoms = vec![
        atom("C", [0.0, 0.0], [0.0, 0.0, 0.0]),
        atom("H", [0.0, -0.78], [t, t, t]),
        atom("H", [0.78, 0.0], [t, -t, -t]),
        atom("H", [0.0, 0.78], [-t, t, -t]),
        atom("H", [-0.78, 0.0], [-t, -t, t]),
    ];
    let bonds = vec![bond(0, 1, 1), bond(0, 2, 1), bond(0, 3, 1), bond(0, 4, 1)];
    finish("methane", "Metano", "CH4", MoleculeCategory::Hydrocarbon, atoms, bonds)
}

fn ethane_tpl(fc: &ForceConfig) -> MoleculeTemplate {
    let lcc = ideal_bond_len("C", "C", fc);
    let mut atoms = vec![
        atom("C", [-0.45, 0.0], [-0.5 * lcc, 0.0, 0.0]),
        atom("C", [0.45, 0.0], [0.5 * lcc, 0.0, 0.0]),
    ];
    let mut bonds = vec![bond(0, 1, 1)];
    add_tetra_h(&mut atoms, &mut bonds, 0, "C", &[Vec3::new(1.0, 0.0, 0.0)], 3, fc);
    add_tetra_h(&mut atoms, &mut bonds, 1, "C", &[Vec3::new(-1.0, 0.0, 0.0)], 3, fc);
    finish("ethane", "Etano", "C2H6", MoleculeCategory::Hydrocarbon, atoms, bonds)
}

fn propane_tpl(fc: &ForceConfig) -> MoleculeTemplate {
    alkane_chain("propane", "Propano", "C3H8", 3, fc)
}

fn butane_tpl(fc: &ForceConfig) -> MoleculeTemplate {
    alkane_chain("butane", "Butano", "C4H10", 4, fc)
}

fn alkane_chain(
    id: &'static str,
    name: &'static str,
    formula: &'static str,
    n_c: usize,
    fc: &ForceConfig,
) -> MoleculeTemplate {
    let lcc = ideal_bond_len("C", "C", fc);
    let half = (109.5_f64 * 0.5).to_radians();
    let dx = lcc * half.sin();
    let dy = lcc * half.cos();

    let mut atoms = Vec::new();
    let mut bonds = Vec::new();
    for i in 0..n_c {
        let x = i as f64 * dx;
        let y = if i % 2 == 0 { 0.0 } else { dy };
        atoms.push(atom("C", [x as f32, y as f32], [x, y, 0.0]));
        if i > 0 {
            bonds.push(bond(i - 1, i, 1));
        }
    }
    for i in 0..n_c {
        let p = Vec3::new(atoms[i].pos3d[0], atoms[i].pos3d[1], atoms[i].pos3d[2]);
        let mut dirs = Vec::new();
        if i > 0 {
            let prev = Vec3::new(atoms[i - 1].pos3d[0], atoms[i - 1].pos3d[1], atoms[i - 1].pos3d[2]);
            dirs.push(prev - p);
        }
        if i + 1 < n_c {
            let next = Vec3::new(atoms[i + 1].pos3d[0], atoms[i + 1].pos3d[1], atoms[i + 1].pos3d[2]);
            dirs.push(next - p);
        }
        let need = 4 - dirs.len();
        add_tetra_h(&mut atoms, &mut bonds, i, "C", &dirs, need, fc);
    }
    finish(id, name, formula, MoleculeCategory::Hydrocarbon, atoms, bonds)
}

fn cyclohexane_tpl(fc: &ForceConfig) -> MoleculeTemplate {
    let lcc = ideal_bond_len("C", "C", fc);
    let ring_r = lcc * 1.02;
    let chair_z = lcc * 0.22;
    let mut atoms = Vec::new();
    let mut bonds = Vec::new();
    for i in 0..6 {
        let a = i as f64 * (TAU / 6.0);
        let z = if i % 2 == 0 { chair_z } else { -chair_z };
        atoms.push(atom(
            "C",
            [a.cos() as f32, a.sin() as f32],
            [ring_r * a.cos(), ring_r * a.sin(), z],
        ));
    }
    for i in 0..6 {
        bonds.push(bond(i, (i + 1) % 6, 1));
    }
    for i in 0..6 {
        let p = Vec3::new(atoms[i].pos3d[0], atoms[i].pos3d[1], atoms[i].pos3d[2]);
        let p_prev = Vec3::new(
            atoms[(i + 5) % 6].pos3d[0],
            atoms[(i + 5) % 6].pos3d[1],
            atoms[(i + 5) % 6].pos3d[2],
        );
        let p_next = Vec3::new(
            atoms[(i + 1) % 6].pos3d[0],
            atoms[(i + 1) % 6].pos3d[1],
            atoms[(i + 1) % 6].pos3d[2],
        );
        add_tetra_h(&mut atoms, &mut bonds, i, "C", &[p_prev - p, p_next - p], 2, fc);
    }
    finish("cyclohexane", "Cicloesano", "C6H12", MoleculeCategory::Hydrocarbon, atoms, bonds)
}

fn ethene_tpl(fc: &ForceConfig) -> MoleculeTemplate {
    let lcc = ideal_bond_len("C", "C", fc) * 0.94;
    let lch = ideal_bond_len("C", "H", fc);
    let ang = 60.0_f64.to_radians();
    let atoms = vec![
        atom("C", [-0.42, 0.0], [-0.5 * lcc, 0.0, 0.0]),
        atom("C", [0.42, 0.0], [0.5 * lcc, 0.0, 0.0]),
        atom("H", [-0.82, -0.56], [-0.5 * lcc - lch * ang.cos(), lch * ang.sin(), 0.0]),
        atom("H", [-0.82, 0.56], [-0.5 * lcc - lch * ang.cos(), -lch * ang.sin(), 0.0]),
        atom("H", [0.82, -0.56], [0.5 * lcc + lch * ang.cos(), lch * ang.sin(), 0.0]),
        atom("H", [0.82, 0.56], [0.5 * lcc + lch * ang.cos(), -lch * ang.sin(), 0.0]),
    ];
    let bonds = vec![
        bond(0, 1, 2), // C=C double bond
        bond(0, 2, 1),
        bond(0, 3, 1),
        bond(1, 4, 1),
        bond(1, 5, 1),
    ];
    finish("ethene", "Etene", "C2H4", MoleculeCategory::Hydrocarbon, atoms, bonds)
}

fn propene_tpl(fc: &ForceConfig) -> MoleculeTemplate {
    let lcc = ideal_bond_len("C", "C", fc);
    let lch = ideal_bond_len("C", "H", fc);
    let a120 = 60.0_f64.to_radians();
    let mut atoms = vec![
        atom("C", [-0.72, 0.22], [-0.94 * lcc, 0.0, 0.0]),
        atom("C", [0.05, 0.22], [0.0, 0.0, 0.0]),
        atom(
            "C",
            [0.62, -0.35],
            [lcc * a120.cos(), lcc * a120.sin(), 0.0],
        ),
        atom(
            "H",
            [-1.08, -0.26],
            [-0.94 * lcc - lch * a120.cos(), lch * a120.sin(), 0.0],
        ),
        atom(
            "H",
            [-1.08, 0.68],
            [-0.94 * lcc - lch * a120.cos(), -lch * a120.sin(), 0.0],
        ),
        atom("H", [0.10, 0.78], [lch * a120.cos(), -lch * a120.sin(), 0.0]),
    ];
    let mut bonds = vec![
        bond(0, 1, 2), // C=C double bond
        bond(1, 2, 1),
        bond(0, 3, 1),
        bond(0, 4, 1),
        bond(1, 5, 1),
    ];
    let p1 = Vec3::new(atoms[1].pos3d[0], atoms[1].pos3d[1], atoms[1].pos3d[2]);
    let p2 = Vec3::new(atoms[2].pos3d[0], atoms[2].pos3d[1], atoms[2].pos3d[2]);
    add_tetra_h(&mut atoms, &mut bonds, 2, "C", &[p1 - p2], 3, fc);
    finish("propene", "Propene", "C3H6", MoleculeCategory::Hydrocarbon, atoms, bonds)
}

fn benzene_tpl(fc: &ForceConfig) -> MoleculeTemplate {
    let lcc = ideal_bond_len("C", "C", fc) * 0.96;
    let lch = ideal_bond_len("C", "H", fc);
    let mut atoms = Vec::new();
    let mut bonds = Vec::new();
    for i in 0..6 {
        let a = i as f64 * (TAU / 6.0) - PI / 6.0;
        atoms.push(atom(
            "C",
            [0.64 * a.cos() as f32, 0.64 * a.sin() as f32],
            [lcc * a.cos(), lcc * a.sin(), 0.0],
        ));
    }
    for i in 0..6 {
        let order = if i % 2 == 0 { 2 } else { 1 };
        bonds.push(bond(i, (i + 1) % 6, order));
    }
    for i in 0..6 {
        let a = i as f64 * (TAU / 6.0) - PI / 6.0;
        let hr = lcc + lch;
        let h_idx = atoms.len();
        atoms.push(atom(
            "H",
            [1.02 * a.cos() as f32, 1.02 * a.sin() as f32],
            [hr * a.cos(), hr * a.sin(), 0.0],
        ));
        bonds.push(bond(i, h_idx, 1));
    }
    finish("benzene", "Benzene", "C6H6", MoleculeCategory::Aromatic, atoms, bonds)
}

fn toluene_tpl(fc: &ForceConfig) -> MoleculeTemplate {
    let lcc = ideal_bond_len("C", "C", fc) * 0.96;
    let lch = ideal_bond_len("C", "H", fc);
    let mut atoms = Vec::new();
    let mut bonds = Vec::new();
    for i in 0..6 {
        let a = i as f64 * (TAU / 6.0);
        atoms.push(atom(
            "C",
            [0.58 * a.cos() as f32, 0.58 * a.sin() as f32],
            [lcc * a.cos(), lcc * a.sin(), 0.0],
        ));
    }
    for i in 0..6 {
        let order = if i % 2 == 0 { 2 } else { 1 };
        bonds.push(bond(i, (i + 1) % 6, order));
    }
    // Carbon 0 gets a methyl group (CH3) pointing outward along +X
    let methyl_r = lcc + ideal_bond_len("C", "C", fc);
    let ch3_idx = atoms.len();
    atoms.push(atom("C", [1.08, 0.0], [methyl_r, 0.0, 0.0]));
    bonds.push(bond(0, ch3_idx, 1));
    add_tetra_h(&mut atoms, &mut bonds, ch3_idx, "C", &[Vec3::new(-1.0, 0.0, 0.0)], 3, fc);
    // Remaining 5 ring carbons get one H each
    for i in 1..6 {
        let a = i as f64 * (TAU / 6.0);
        let hr = lcc + lch;
        let h_idx = atoms.len();
        atoms.push(atom(
            "H",
            [0.92 * a.cos() as f32, 0.92 * a.sin() as f32],
            [hr * a.cos(), hr * a.sin(), 0.0],
        ));
        bonds.push(bond(i, h_idx, 1));
    }
    finish("toluene", "Metilbenzene", "C7H8", MoleculeCategory::Aromatic, atoms, bonds)
}

fn formaldehyde_tpl(fc: &ForceConfig) -> MoleculeTemplate {
    let lco = ideal_bond_len("C", "O", fc) * 0.94;
    let lch = ideal_bond_len("C", "H", fc);
    let a = 60.0_f64.to_radians();
    let atoms = vec![
        atom("C", [0.0, 0.05], [0.0, 0.0, 0.0]),
        atom("O", [0.0, -0.78], [0.0, lco, 0.0]),
        atom("H", [-0.66, 0.56], [-lch * a.sin(), -lch * a.cos(), 0.0]),
        atom("H", [0.66, 0.56], [lch * a.sin(), -lch * a.cos(), 0.0]),
    ];
    let bonds = vec![bond(0, 1, 2), bond(0, 2, 1), bond(0, 3, 1)];
    finish("formaldehyde", "Aldeide formica", "CH2O", MoleculeCategory::Oxygenated, atoms, bonds)
}

fn acetaldehyde_tpl(fc: &ForceConfig) -> MoleculeTemplate {
    let lcc = ideal_bond_len("C", "C", fc);
    let lco = ideal_bond_len("C", "O", fc) * 0.94;
    let lch = ideal_bond_len("C", "H", fc);
    let a = 60.0_f64.to_radians();
    let mut atoms = vec![
        atom("C", [-0.55, 0.15], [-lcc * a.sin(), -lcc * a.cos(), 0.0]),
        atom("C", [0.15, 0.15], [0.0, 0.0, 0.0]),
        atom("O", [0.42, -0.62], [0.0, lco, 0.0]),
        atom("H", [0.76, 0.54], [lch * a.sin(), -lch * a.cos(), 0.0]),
    ];
    let mut bonds = vec![bond(0, 1, 1), bond(1, 2, 2), bond(1, 3, 1)];
    let p0 = Vec3::new(atoms[0].pos3d[0], atoms[0].pos3d[1], atoms[0].pos3d[2]);
    let p1 = Vec3::new(atoms[1].pos3d[0], atoms[1].pos3d[1], atoms[1].pos3d[2]);
    add_tetra_h(&mut atoms, &mut bonds, 0, "C", &[p1 - p0], 3, fc);
    finish("acetaldehyde", "Acetaldeide", "C2H4O", MoleculeCategory::Oxygenated, atoms, bonds)
}

fn methanol_tpl(fc: &ForceConfig) -> MoleculeTemplate {
    let lco = ideal_bond_len("C", "O", fc);
    let loh = ideal_bond_len("O", "H", fc);
    let oh_ang = (180.0 - 104.5_f64).to_radians();
    let mut atoms = vec![
        atom("C", [-0.42, 0.0], [0.0, 0.0, 0.0]),
        atom("O", [0.38, 0.0], [lco, 0.0, 0.0]),
        atom(
            "H",
            [0.84, -0.45],
            [lco + loh * oh_ang.cos(), loh * oh_ang.sin(), 0.0],
        ),
    ];
    let mut bonds = vec![bond(0, 1, 1), bond(1, 2, 1)];
    add_tetra_h(&mut atoms, &mut bonds, 0, "C", &[Vec3::new(1.0, 0.0, 0.0)], 3, fc);
    finish("methanol", "Metanolo", "CH4O", MoleculeCategory::Oxygenated, atoms, bonds)
}

fn ethanol_tpl(fc: &ForceConfig) -> MoleculeTemplate {
    let lcc = ideal_bond_len("C", "C", fc);
    let lco = ideal_bond_len("C", "O", fc);
    let loh = ideal_bond_len("O", "H", fc);
    let half = (109.5_f64 * 0.5).to_radians();
    let p0 = Vec3::new(0.0, 0.0, 0.0);
    let p1 = Vec3::new(lcc * half.sin(), lcc * half.cos(), 0.0);
    let p2 = Vec3::new(p1.x + lco * half.sin(), p1.y - lco * half.cos(), 0.0);
    let oh_dir = complete_tetra_dirs(&[p1 - p2], 1)[0];
    let p3 = p2 + oh_dir * loh;
    let mut atoms = vec![
        atom("C", [-0.72, 0.16], [p0.x, p0.y, p0.z]),
        atom("C", [-0.10, -0.22], [p1.x, p1.y, p1.z]),
        atom("O", [0.55, 0.16], [p2.x, p2.y, p2.z]),
        atom("H", [0.95, -0.22], [p3.x, p3.y, p3.z]),
    ];
    let mut bonds = vec![bond(0, 1, 1), bond(1, 2, 1), bond(2, 3, 1)];
    add_tetra_h(&mut atoms, &mut bonds, 0, "C", &[p1 - p0], 3, fc);
    add_tetra_h(&mut atoms, &mut bonds, 1, "C", &[p0 - p1, p2 - p1], 2, fc);
    finish("ethanol", "Etanolo", "C2H6O", MoleculeCategory::Oxygenated, atoms, bonds)
}

fn acetone_tpl(fc: &ForceConfig) -> MoleculeTemplate {
    let lcc = ideal_bond_len("C", "C", fc);
    let lco = ideal_bond_len("C", "O", fc) * 0.94;
    let a = 60.0_f64.to_radians();
    let mut atoms = vec![
        atom("C", [0.0, 0.08], [0.0, 0.0, 0.0]),
        atom("O", [0.0, -0.78], [0.0, lco, 0.0]),
        atom("C", [-0.68, 0.45], [-lcc * a.sin(), -lcc * a.cos(), 0.0]),
        atom("C", [0.68, 0.45], [lcc * a.sin(), -lcc * a.cos(), 0.0]),
    ];
    let mut bonds = vec![bond(0, 1, 2), bond(0, 2, 1), bond(0, 3, 1)];
    let p0 = Vec3::ZERO;
    let p2 = Vec3::new(atoms[2].pos3d[0], atoms[2].pos3d[1], atoms[2].pos3d[2]);
    let p3 = Vec3::new(atoms[3].pos3d[0], atoms[3].pos3d[1], atoms[3].pos3d[2]);
    add_tetra_h(&mut atoms, &mut bonds, 2, "C", &[p0 - p2], 3, fc);
    add_tetra_h(&mut atoms, &mut bonds, 3, "C", &[p0 - p3], 3, fc);
    finish("acetone", "Acetone", "C3H6O", MoleculeCategory::Oxygenated, atoms, bonds)
}

fn methylamine_tpl(fc: &ForceConfig) -> MoleculeTemplate {
    let lcn = ideal_bond_len("C", "N", fc);
    let lnh = ideal_bond_len("N", "H", fc);
    let mut atoms = vec![
        atom("C", [-0.42, 0.0], [0.0, 0.0, 0.0]),
        atom("N", [0.40, 0.0], [lcn, 0.0, 0.0]),
    ];
    let mut bonds = vec![bond(0, 1, 1)];
    add_tetra_h(&mut atoms, &mut bonds, 0, "C", &[Vec3::new(1.0, 0.0, 0.0)], 3, fc);
    let nh_dirs = complete_tetra_dirs(&[Vec3::new(-1.0, 0.0, 0.0)], 2);
    for (k, d) in nh_dirs.into_iter().enumerate() {
        let p3 = Vec3::new(lcn, 0.0, 0.0) + d * lnh;
        let y2 = if k == 0 { -0.48 } else { 0.48 };
        let h_idx = atoms.len();
        atoms.push(atom("H", [0.85, y2], [p3.x, p3.y, p3.z]));
        bonds.push(bond(1, h_idx, 1));
    }
    finish("methylamine", "Metilammina", "CH5N", MoleculeCategory::Amine, atoms, bonds)
}

/// β-D-glucopyranose (chair conformation, all-equatorial `-OH` and `-CH2OH` groups).
fn glucose_tpl(fc: &ForceConfig) -> MoleculeTemplate {
    let lcc = ideal_bond_len("C", "C", fc);
    let lco = ideal_bond_len("C", "O", fc);
    let lch = ideal_bond_len("C", "H", fc);
    let loh = ideal_bond_len("O", "H", fc);
    let ring_r = 0.5 * (lcc + lco) * 1.04;
    let chair_z = lcc * 0.24;

    let mut atoms = Vec::with_capacity(24);
    let mut bonds = Vec::with_capacity(24);

    // Ring indices: 0=C1, 1=C2, 2=C3, 3=C4, 4=C5, 5=O5
    // Angle layout puts O5 at upper-right (60°), C1 at 0°, C2 at -60°, C3 at -120°, C4 at 180°, C5 at 120°.
    let ring_angles_deg = [0.0_f64, -60.0, -120.0, 180.0, 120.0, 60.0];
    let ring_syms = ["C", "C", "C", "C", "C", "O"];
    for i in 0..6 {
        let a = ring_angles_deg[i].to_radians();
        let z = if i % 2 == 0 { chair_z } else { -chair_z };
        atoms.push(atom(
            ring_syms[i],
            [0.52 * a.cos() as f32, 0.52 * -a.sin() as f32],
            [ring_r * a.cos(), ring_r * a.sin(), z],
        ));
    }
    for i in 0..6 {
        bonds.push(bond(i, (i + 1) % 6, 1));
    }

    let pos3 = |atoms: &[TemplateAtom], idx: usize| {
        Vec3::new(atoms[idx].pos3d[0], atoms[idx].pos3d[1], atoms[idx].pos3d[2])
    };

    // Helper: add bent -OH substituent attached to carbon `c_idx` pointing roughly along `dir_out`.
    let add_oh = |atoms: &mut Vec<TemplateAtom>,
                  bonds: &mut Vec<TemplateBond>,
                  c_idx: usize,
                  dir_out: Vec3,
                  p2_o: [f32; 2],
                  p2_h: [f32; 2]| {
        let pc = pos3(atoms, c_idx);
        let d = dir_out * (1.0 / dir_out.norm().max(1e-9));
        let po = pc + d * lco;
        let o_idx = atoms.len();
        atoms.push(atom("O", p2_o, [po.x, po.y, po.z]));
        bonds.push(bond(c_idx, o_idx, 1));

        // Bent C-O-H (~104.5°): rotate slightly away from the ring center in XY/Z.
        let h_dirs = complete_tetra_dirs(&[d * -1.0], 1);
        let ph = po + h_dirs[0] * loh;
        let h_idx = atoms.len();
        atoms.push(atom("H", p2_h, [ph.x, ph.y, ph.z]));
        bonds.push(bond(o_idx, h_idx, 1));
        d
    };

    // Carbons C1..C4: each gets one equatorial -OH (all equatorial in β-D-glucose) and one axial -H.
    for i in 0..4 {
        let pc = pos3(&atoms, i);
        let d_prev = pos3(&atoms, (i + 5) % 6) - pc;
        let d_next = pos3(&atoms, (i + 1) % 6) - pc;
        let a = ring_angles_deg[i].to_radians();
        let eq_dirs = complete_tetra_dirs(&[d_prev, d_next], 2);
        let radial = Vec3::new(a.cos(), a.sin(), 0.0);
        // Pick the more radially outward direction for -OH and the axial one for -H.
        let (d_oh, d_h) = if eq_dirs[0].dot(radial) >= eq_dirs[1].dot(radial) {
            (eq_dirs[0], eq_dirs[1])
        } else {
            (eq_dirs[1], eq_dirs[0])
        };
        let r2_o = 0.86_f32;
        let r2_h = 1.10_f32;
        let h_ang = a + if i % 2 == 0 { 0.20 } else { -0.20 };
        add_oh(
            &mut atoms,
            &mut bonds,
            i,
            d_oh,
            [r2_o * a.cos() as f32, r2_o * -a.sin() as f32],
            [r2_h * h_ang.cos() as f32, r2_h * -h_ang.sin() as f32],
        );
        let ph = pc + d_h * lch;
        let h_idx = atoms.len();
        let h_r2 = 0.30_f32;
        atoms.push(atom("H", [h_r2 * a.cos() as f32, h_r2 * -a.sin() as f32], [ph.x, ph.y, ph.z]));
        bonds.push(bond(i, h_idx, 1));
    }

    // C5 (index 4): one equatorial -CH2OH group (C6 -> O6 -> H + 2xH) and one axial -H.
    {
        let i = 4;
        let pc5 = pos3(&atoms, i);
        let d_prev = pos3(&atoms, 3) - pc5;
        let d_next = pos3(&atoms, 5) - pc5;
        let a = ring_angles_deg[i].to_radians();
        let eq_dirs = complete_tetra_dirs(&[d_prev, d_next], 2);
        let radial = Vec3::new(a.cos(), a.sin(), 0.0);
        let (d_c6, d_h5) = if eq_dirs[0].dot(radial) >= eq_dirs[1].dot(radial) {
            (eq_dirs[0], eq_dirs[1])
        } else {
            (eq_dirs[1], eq_dirs[0])
        };
        let pc6 = pc5 + d_c6 * lcc;
        let c6_idx = atoms.len();
        atoms.push(atom("C", [-0.54, -0.78], [pc6.x, pc6.y, pc6.z]));
        bonds.push(bond(i, c6_idx, 1));

        // C6 substituents: 1x -OH (pointing outward away from ring) and 2x -H.
        let c6_dirs = complete_tetra_dirs(&[pc5 - pc6], 3);
        let (best_o_idx, _) = c6_dirs
            .iter()
            .enumerate()
            .max_by(|(_, u), (_, v)| u.dot(radial).total_cmp(&v.dot(radial)))
            .unwrap();
        let d_o6 = c6_dirs[best_o_idx];
        add_oh(
            &mut atoms,
            &mut bonds,
            c6_idx,
            d_o6,
            [-0.92, -0.82],
            [-1.12, -0.62],
        );
        let mut h2_k = 0;
        for (idx, d) in c6_dirs.into_iter().enumerate() {
            if idx == best_o_idx {
                continue;
            }
            let ph = pc6 + d * lch;
            let h_idx = atoms.len();
            let p2 = if h2_k == 0 { [-0.30, -0.96] } else { [-0.56, -1.04] };
            h2_k += 1;
            atoms.push(atom("H", p2, [ph.x, ph.y, ph.z]));
            bonds.push(bond(c6_idx, h_idx, 1));
        }

        let ph5 = pc5 + d_h5 * lch;
        let h5_idx = atoms.len();
        atoms.push(atom("H", [-0.15, -0.26], [ph5.x, ph5.y, ph5.z]));
        bonds.push(bond(i, h5_idx, 1));
    }

    finish("glucose", "Glucosio", "C6H12O6", MoleculeCategory::Sugar, atoms, bonds)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_templates_have_valid_valence_and_no_overlaps() {
        let templates = builtin_molecule_templates();
        assert_eq!(templates.len(), 17, "expected all 17 built-in molecule templates (incl. glucose)");

        for tpl in &templates {
            let mut bond_sum = vec![0usize; tpl.atoms.len()];
            for b in &tpl.bonds {
                assert!(b.a < tpl.atoms.len() && b.b < tpl.atoms.len() && b.a != b.b);
                assert!(b.order == 1 || b.order == 2);
                bond_sum[b.a] += b.order as usize;
                bond_sum[b.b] += b.order as usize;
            }
            for (idx, a) in tpl.atoms.iter().enumerate() {
                let sp = canonical_species(a.symbol, 0);
                let max_v = sp.max_valence.round() as usize;
                assert_eq!(
                    bond_sum[idx], max_v,
                    "template '{}' atom #{idx} ({}) valence mismatch: got {}, expected {max_v}",
                    tpl.id, a.symbol, bond_sum[idx]
                );
            }
            // No two atoms inside a template may overlap closer than 0.35 units.
            for i in 0..tpl.atoms.len() {
                for j in (i + 1)..tpl.atoms.len() {
                    let dx = tpl.atoms[i].pos3d[0] - tpl.atoms[j].pos3d[0];
                    let dy = tpl.atoms[i].pos3d[1] - tpl.atoms[j].pos3d[1];
                    let dz = tpl.atoms[i].pos3d[2] - tpl.atoms[j].pos3d[2];
                    let d = (dx * dx + dy * dy + dz * dz).sqrt();
                    assert!(
                        d > 0.35,
                        "template '{}' atoms {i} and {j} overlap too closely: d={d:.3}",
                        tpl.id
                    );
                }
            }
        }
    }
}
