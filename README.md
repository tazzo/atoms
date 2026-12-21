# atoms

Cross-platform 2D/3D particle and simplified molecular dynamics simulator written in **Rust + `wgpu` + `egui`**.

The long-term goal is a fast, programmable sandbox where simple, energy-conserving forces (short-range repulsion, continuous bond-order valence, electronegativity / partial charges, medium-range electrostatics, and energy-balanced hot/cold walls) drive molecule formation and evolution — running both **graphically** (Linux Vulkan, Windows DirectX 12, future WebGPU) and **headlessly** with molecule tracking and autonomous PNG screenshots.

## Phase 2 (Current — `v0.2.0`)

- **Core engine (`crates/atoms-core`)**:
  - Pure Rust, `f64` precision, dimension-agnostic (`Vec3` 2D/3D), deterministic PRNG, symplectic **Velocity Verlet**.
  - $O(N)$ flat **cell lists** for neighbor search (verified identical to brute-force within `1e-12`).
  - **Exact conservative simplified chemistry** (all forces derived analytically from a single scalar potential and verified by finite-difference gradient tests):
    1. **Core repulsion**: $C^2$-smooth soft-sphere repulsion $V_{\text{rep}}(r) = \varepsilon (1 - r / \sigma_{ij})^4$.
    2. **Covalent bond-order well**: smooth quintic switching $b_{ij}(r) \in [0, 1]$, storing real negative binding energy $-D_{ij} b_{ij}$ inside the bond (even identical electronegative pairs like O–O stabilize!).
    3. **Valence saturation penalty**: smooth over-coordination energy $\frac{k}{2} \max(0, C_i - V_i)^2$ limiting bonds (e.g. `H=1`, `O=2`, `C=4`).
    4. **Dynamic electronegativity & electrostatics**: bond-induced partial charges $q_i = \sum_j \kappa_q (\chi_j - \chi_i) b_{ij}$ + smoothly cut-off Coulomb forces (with full chain-rule gradient!).
    5. **Conservative snap-lock bonds**: when a pair with free valence drops into the well (`b ≥ 0.80`), radial collision speed is damped symmetrically (`snap_damping = 0.85`, preserving total momentum to machine precision) and the exact removed kinetic energy is stored inside `E_stored` per bond — released right back into equal-and-opposite separating velocity if a strong collision breaks the bond (`b ≤ 0.12`).
  - **Molecule tracking & aging summary**: **Union-Find** connected components, Hill-like formula census (`H2`, `HO`, `H2O`, `CO`, `CHO`, `CH2O`, ...), per-molecule valence completion (`deg >= max_valence`), and **`MoleculeHistory`** stable-ordered aging queue (`count` desc, extinct `0` entries stay dimmed at the tail before expiring).
  - **Plug-and-play force contract**: `ForceTerm` trait and `builtin_force_terms()` registry in `force.rs` ready for custom potentials (Morse, Lennard-Jones, dipole, hydrogen bonds, magnetic).
  - **Conservative asymmetric exit-barrier latch (`bond_lock_mult = 1.8`)**: entering a bond uses the normal smooth well `D_ij`; once locked, exiting climbs up to `bond_lock_mult × D_ij` (scaled proportionally for weak bonds like `O–O` so water still wins), banking the exact energy offset inside `E_stored` and resynchronizing forces immediately (exact `ΔE` to `~1e-7`, `ΔP < 1e-11`).
- **Headless CLI (`crates/atoms-cli`)**: Fast runner reporting `KE`, `PE_bond`, `PE_val`, `PE_elec`, `E_total`, `dE/E0`, bonds, molecule count, and top formulas (plus `--csv`).
- **Interactive & Headless GPU Viewer (`crates/atoms-viewer`)**:
  - Cross-platform `wgpu` + `egui` interface supporting **live 2D Box ↔ 3D Cube** switching (`View: 2D Box | 3D Cube` or `--dim 2|3`):
    - **2D Box**: shaded spheres, bond sticks colored by polarity and scaled by bond order, pan + zoom.
    - **3D Cube**: 12-edge wireframe cube with floor grid, ray-shaded impostor spheres with exact `@builtin(frag_depth)` occlusion, camera-facing cylindrical bond sticks, sRGB-linearized CPK colors, atmospheric depth fade, orbit camera (`--orbit YAW,PITCH`), and projected 3D click-picking.
  - **Decoupled background engine thread (`engine_thread.rs`)**: physics runs continuously off the UI/render thread (0% CPU when paused) and publishes latest snapshots into a single-slot mailbox; UI stays buttery-smooth at any **`Steps/snap` (`1..=1000`, logarithmic)** with live **`Engine: X steps/s`** readout.
  - **Top 2-row Molecule Summary Strip** above the 2D box / 3D cube: shows formulas, counts, **complete** (green) vs **open valence** (amber) badges, fading **`0` aging** cards at the end, **`All | Complete`** filter toggle, and **click-to-highlight** (lights up matching molecules with cyan halos & thicker bonds while dimming background atoms in both 2D & 3D; CLI `--highlight FORMULA|auto`).
  - Collapsible side panel (Play/Pause/Step/Reset/Screenshot, presets `CHO` / `CHON` / `H+O` / `H+C` / `Rep.` / `Mix…`, live energy breakdown & sparkline chart, molecule census, color mode `Species`/`Charge`/`Speed`, live force sliders including **`Exit barrier ×`**, and **pair action-potential plot `V(r)`**).
  - **Clickable atoms** (works paused or running, 2D and 3D!) open a floating **Inspector pop-up** with position, speed, `KE`, coordination `C/V`, partial charge `q`, active bonds, live effective **`V_eff(r)` potential curve** (showing how neighboring bonds shift the escape energy), and a **`Kick (+3.0 speed)`** button to test bond breaking.
  - **Autonomous headless screenshots**: render world + full `egui` UI offscreen to PNG without opening a window!
  - Controls: `Space` pause/resume • `R` reset • `S` save screenshot • `P` toggle side panel • `Esc` quit • Left-click inspect atom • Scroll zoom • Right-drag pan (2D) / orbit (3D).

## Quick Start

```bash
# Run physics gradient, cell-list, and conservation tests
cargo test --release

# Run headless chemistry simulation with agent-friendly overrides & JSONL event log
cargo run --release -p atoms-cli -- \
  --preset organic --set valence_stiffness=10 --set initial_speed=1.1 \
  --steps 4000 --report-every 2000 --format jsonl --log screenshots/run.jsonl

# Add/override a custom species and save the resolved TOML for reuse in the viewer
cargo run --release -p atoms-cli -- \
  --preset simple --species N:count=25,mass=2.2,radius=0.44,valence=3,chi=0.72,color=#b088ff \
  --dump-config screenshots/custom.toml --steps 4000

# Discover all tunable CLI keys
cargo run --release -p atoms-cli -- --list-keys

# Run interactive 2D or 3D Cube GUI viewer (also accepts --set, --species, --dump-config)
cargo run --release -p atoms-viewer -- --config config/default.toml
cargo run --release -p atoms-viewer -- --dim 3

# Capture headless PNG screenshots of ANY 2D/3D UI state (menus, pop-ups, orbit, zoom, colors)
cargo run --release -p atoms-viewer -- --headless --preset organic --dim 3 --steps 10000 --orbit 0.62,0.36 --select auto --inspector-pos 18,18 --screenshot screenshots/cube3d-chon.png
cargo run --release -p atoms-viewer -- --headless --preset simple --dim 3 --steps 10000 --orbit -0.85,0.52 --screenshot screenshots/cube3d-water.png
cargo run --release -p atoms-viewer -- --headless --preset organic --steps 4000 --forces-open --scroll-panel 360 --plot O,O --screenshot screenshots/ui-forces-open.png
cargo run --release -p atoms-viewer -- --headless --preset organic --steps 4000 --scroll-panel 360 --open-combo sp_b --screenshot screenshots/ui-combo-open.png
cargo run --release -p atoms-viewer -- --headless --preset organic --steps 4000 --select auto --focus-selected --zoom 3.0 --color charge --inspector-pos 18,18 --screenshot screenshots/ui-zoomed-inspector.png
cargo run --release -p atoms-viewer -- --headless --preset organic --steps 4000 --panel closed --select auto --inspector-pos 18,48 --screenshot screenshots/ui-panel-closed.png
```

## Presets

- `cho` (default, `config/default.toml`): 180 **CHO carbohydrate** atoms (`H×120`, `C×25`, `O×35` — no Nitrogen, `32²` 2D / `18³` 3D box, `bond_depth=9.0`, `bond_outer=0.50`, `bond_lock_mult=2.0`, `snap_damping=0.94`, `valence_stiffness=38.0`, offset valence ramp `max_valence + 0.12`, snap threshold `bo >= 0.92`). Yields **`60%+` complete molecules** in pure NVE 3D runs (`H2O×14`, `H2×24`).
- `organic` (`chon`): 180 **CHON** atoms (`H×84`, `O×36`, `N×30`, `C×30`), includes Nitrogen.
- `simple` (`water`): 150 atoms (`H×100`, `O×50`), 2:1 water stoichiometry.
- `hc` (`hydrocarbons`): 134 atoms (`H×100`, `C×34`), chains, branches, and `CH4`/`C2H6`-style clusters.
- `repulsion`: 100 identical atoms, smooth repulsion only (Prototype 1 baseline).
- **Custom presets & pre-built molecules**: click **`Mix…`** inside the viewer (or `--builder-open` / `--open-mol-picker`) to edit species counts/properties, drop any of **16 pre-built intact molecules** (Acqua, Metano, Etano, Propano, Butano, Cicloesano, Etene, Propene, Benzene, Metilbenzene, Aldeide formica, Acetaldeide, Metanolo, Etanolo, Acetone, Metilammina) from a visual dropdown (2D structural mini-diagram on the left, name/formula on the right), use `Zero free` to test a single molecule alone, save/load `presets/*.toml`, or pass `--molecule benzene:1 --molecule water:2` on the CLI.
- **CPK element colors**: **H** white (`#f2f5fa`), **C** dark gray (`#4d525e`), **O** red (`#f5363b`), **N** azure blue (`#38a3ff`).

## Roadmap

1. **Prototype 1 (done)**: Repulsion-only 2D collisions, Velocity Verlet `f64`, headless CLI + `wgpu` viewer.
2. **Phase 2 (done)**: Cell lists, bond-order chemistry, valence limits, electronegativity/partial charges, Union-Find formulas, `egui` side panel, atom inspector, `V(r)`/`V_eff(r)` plots, live & headless screenshots.
3. **Next (`TAZ-17`)**: Weisfeiler-Lehman / exact canonical molecule isomorphism (`petgraph`/`graph-canon`) + balanced hot/cold thermal gradient walls.
4. **Scale-up & 3D (`TAZ-18`, in progress)**: 3D Cube viewer done; `rayon` multi-core CPU, optional `wgpu` compute shaders, Linux + Windows CI builds remaining.
