# atoms

Cross-platform 2D/3D particle and simplified molecular dynamics simulator written in **Rust + `wgpu`**.

The long-term goal is a fast, programmable sandbox where simple, energy-conserving forces (short-range repulsion, bond-order valence, electronegativity / partial charges, medium-range electrostatics, and energy-balanced hot/cold walls) drive molecule formation and evolution — running both **graphically** (Linux Vulkan, Windows DirectX 12, future WebGPU) and **headlessly** with molecule tracking.

## Prototype 1 (Current Scope)

- **Core engine (`crates/atoms-core`)**: Pure Rust, `f64` precision, dimension-agnostic (`Vec3` supporting 2D now and 3D later), deterministic PRNG, **Velocity Verlet** symplectic integrator.
- **Force model**: Smooth $C^2$-continuous soft-sphere repulsion only:
  $$V(r) = \varepsilon \left(1 - \frac{r}{r_c}\right)^4 \quad (r < r_c)$$
  Zero jump in potential, force, or curvature at the cutoff $r_c$ — preventing artificial energy blow-ups.
- **Boundaries**: Soft reflective walls (default, exact energy conservation) or periodic box (exact energy + linear momentum conservation).
- **Headless CLI (`crates/atoms-cli`)**: Runs fast without a window and prints kinetic energy, potential energy, total energy, relative drift, and total momentum (with optional CSV output).
- **GPU Viewer (`crates/atoms-viewer`)**: Cross-platform `wgpu` + `winit` instanced 2D renderer showing atoms colored by kinetic speed in real time (`Space`: pause/resume, `R`: reset, `Esc`: quit).

## Quick Start

```bash
# Run physics conservation tests
cargo test --release

# Run headless simulation (prints energy & momentum diagnostics)
cargo run --release -p atoms-cli -- --config config/default.toml --steps 10000 --report-every 1000

# Run with periodic boundaries (verifies momentum conservation too)
cargo run --release -p atoms-cli -- --periodic --steps 20000 --report-every 2000

# Run real-time 2D GPU viewer
cargo run --release -p atoms-viewer -- --config config/default.toml
```

## Workspace Layout

- `crates/atoms-core` — Physics engine, config schema, smooth force law, diagnostics (no graphics dependencies).
- `crates/atoms-cli` — Headless runner and CSV logger.
- `crates/atoms-viewer` — Real-time `wgpu` renderer decoupled from the core simulation.
- `config/default.toml` — Default simulation parameters.

## Roadmap

1. **Prototype 1 (done)**: Repulsion-only 2D collisions, Velocity Verlet `f64`, headless + `wgpu` viewer, energy & momentum checks.
2. **Spatial indexing**: Cell lists / spatial hashing for $O(N)$ neighbor lookup.
3. **Simplified chemistry**: Multiple atom species (mass, radius, max valence), bond-order attraction (Tersoff-inspired), electronegativity & partial charges (QEq/EEq), medium-range Coulomb forces.
4. **Molecule tracking**: Union-Find connected components + Weisfeiler-Lehman / canonical graph hashing (`petgraph` / `graph-canon`).
5. **Thermal gradient walls**: Hot wall + cold wall with strict zero-net-energy budget.
6. **Scale-up & 3D**: Multi-core CPU (`rayon`), optional `wgpu` compute shaders, 3D camera & rendering.

## Design Notes

Project decisions, architecture notes, and open backlog items are tracked in `tazvault` (`Tech/Projects/atoms/` and `backlog/tasks/`).
