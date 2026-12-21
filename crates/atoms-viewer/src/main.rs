mod engine_thread;
mod render3d;
mod ui;

use std::env;
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use atoms_core::{BoundaryMode, Diagnostics, MoleculeCensus, SimConfig, Simulation};
use bytemuck::{Pod, Zeroable};
use egui_wgpu::ScreenDescriptor;
use engine_thread::{EngineCmd, EngineHandle};
use render3d::{fill_instances_3d, AtomInstance3D, BondInstance3D, Camera3D, WorldRenderer3D};
use ui::{build_ui, ColorMode, MoleculeFilter, UiState};
use wgpu::util::DeviceExt;
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalPosition};
use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    scale: [f32; 2],
    camera: [f32; 2],
    box_size: [f32; 2],
    _pad: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AtomInstance {
    pos: [f32; 2],
    radius: f32,
    selected: f32,
    color: [f32; 3],
    charge_norm: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BondInstance {
    a: [f32; 2],
    b: [f32; 2],
    width: f32,
    order: f32,
    color: [f32; 3],
}

struct Camera2D {
    center: [f64; 2],
    zoom: f64,
}

impl Camera2D {
    fn new(box_size: [f64; 3]) -> Self {
        Self {
            center: [0.5 * box_size[0], 0.5 * box_size[1]],
            zoom: 1.0,
        }
    }

    fn uniforms(&self, viewport_w: f32, viewport_h: f32, box_size: [f64; 3]) -> Uniforms {
        let lx = box_size[0] as f32;
        let ly = box_size[1] as f32;
        let aspect = viewport_w.max(1.0) / viewport_h.max(1.0);
        let pad = 1.10_f32;
        let half_w = 0.5 * lx * pad / self.zoom as f32;
        let half_h = 0.5 * ly * pad / self.zoom as f32;
        let world_aspect = half_w / half_h;
        let (sx, sy) = if aspect >= world_aspect {
            (1.0 / (half_h * aspect), 1.0 / half_h)
        } else {
            (1.0 / half_w, aspect / half_w)
        };
        Uniforms {
            scale: [sx, sy],
            camera: [self.center[0] as f32, self.center[1] as f32],
            box_size: [lx, ly],
            _pad: [0.0, 0.0],
        }
    }

    fn screen_to_world(
        &self,
        px: f32,
        py: f32,
        view_w: f32,
        view_h: f32,
        box_size: [f64; 3],
    ) -> [f64; 2] {
        let u = self.uniforms(view_w, view_h, box_size);
        let ndc_x = (px / view_w.max(1.0)) * 2.0 - 1.0;
        let ndc_y = 1.0 - (py / view_h.max(1.0)) * 2.0;
        [
            self.center[0] + (ndc_x / u.scale[0]) as f64,
            self.center[1] + (ndc_y / u.scale[1]) as f64,
        ]
    }
}

struct WorldRenderer {
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    atom_buf: wgpu::Buffer,
    atom_capacity: usize,
    bond_buf: wgpu::Buffer,
    bond_capacity: usize,
    box_pipeline: wgpu::RenderPipeline,
    bond_pipeline: wgpu::RenderPipeline,
    atom_pipeline: wgpu::RenderPipeline,
}

impl WorldRenderer {
    fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let uniforms = Uniforms {
            scale: [1.0, 1.0],
            camera: [0.0, 0.0],
            box_size: [30.0, 30.0],
            _pad: [0.0, 0.0],
        };
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("atoms-uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("atoms-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("atoms-bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("atoms-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("atoms-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let box_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("box-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_box"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_box"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineStrip,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let bond_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("bond-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_bond"),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<BondInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x2,
                        1 => Float32x2,
                        2 => Float32,
                        3 => Float32,
                        4 => Float32x3,
                    ],
                }],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_bond"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let atom_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("atom-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_atom"),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<AtomInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x2,
                        1 => Float32,
                        2 => Float32,
                        3 => Float32x3,
                        4 => Float32,
                    ],
                }],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_atom"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let atom_capacity = 256;
        let atom_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("atoms-instances"),
            size: (atom_capacity * std::mem::size_of::<AtomInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bond_capacity = 512;
        let bond_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bond-instances"),
            size: (bond_capacity * std::mem::size_of::<BondInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            uniform_buf,
            bind_group,
            atom_buf,
            atom_capacity,
            bond_buf,
            bond_capacity,
            box_pipeline,
            bond_pipeline,
            atom_pipeline,
        }
    }

    fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniforms: &Uniforms,
        atoms: &[AtomInstance],
        bonds: &[BondInstance],
    ) {
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(uniforms));

        if atoms.len() > self.atom_capacity {
            self.atom_capacity = atoms.len().next_power_of_two();
            self.atom_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("atoms-instances"),
                size: (self.atom_capacity * std::mem::size_of::<AtomInstance>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if !atoms.is_empty() {
            queue.write_buffer(&self.atom_buf, 0, bytemuck::cast_slice(atoms));
        }

        if bonds.len() > self.bond_capacity {
            self.bond_capacity = bonds.len().next_power_of_two();
            self.bond_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bond-instances"),
                size: (self.bond_capacity * std::mem::size_of::<BondInstance>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if !bonds.is_empty() {
            queue.write_buffer(&self.bond_buf, 0, bytemuck::cast_slice(bonds));
        }
    }

    fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        viewport: [u32; 4],
        atom_count: u32,
        bond_count: u32,
        clear_full: bool,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("world-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: if clear_full {
                        wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.004,
                            g: 0.006,
                            b: 0.011,
                            a: 1.0,
                        })
                    } else {
                        wgpu::LoadOp::Load
                    },
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            timestamp_writes: None,
        });

        let [vx, vy, vw, vh] = viewport;
        pass.set_viewport(vx as f32, vy as f32, vw.max(1) as f32, vh.max(1) as f32, 0.0, 1.0);
        pass.set_scissor_rect(vx, vy, vw.max(1), vh.max(1));
        pass.set_bind_group(0, &self.bind_group, &[]);

        pass.set_pipeline(&self.box_pipeline);
        pass.draw(0..5, 0..1);

        if bond_count > 0 {
            pass.set_pipeline(&self.bond_pipeline);
            pass.set_vertex_buffer(0, self.bond_buf.slice(..));
            pass.draw(0..6, 0..bond_count);
        }

        if atom_count > 0 {
            pass.set_pipeline(&self.atom_pipeline);
            pass.set_vertex_buffer(0, self.atom_buf.slice(..));
            pass.draw(0..6, 0..atom_count);
        }
    }
}

fn fill_instances(
    sim: &Simulation,
    census: &MoleculeCensus,
    ui_state: &UiState,
    atoms_out: &mut Vec<AtomInstance>,
    bonds_out: &mut Vec<BondInstance>,
) {
    atoms_out.clear();
    bonds_out.clear();

    let ref_speed = (sim.config.initial_speed.max(0.5) * 2.5) as f32;
    let selected = ui_state.selected_atom;
    let hl_active = ui_state.highlighted_formula.is_some();
    let hl_idx = ui_state
        .highlighted_formula
        .as_deref()
        .and_then(|f| census.formula_stats.iter().position(|s| s.formula == f));
    let is_hl_atom = |idx: usize| -> bool {
        hl_idx.is_some() && census.atom_formula_ids.get(idx).copied().flatten() == hl_idx
    };

    for (idx, p) in sim.particles.iter().enumerate() {
        let sp = &sim.config.species[p.species_idx];
        let color = match ui_state.color_mode {
            ColorMode::Species => sp.color,
            ColorMode::Speed => speed_ramp((p.vel.norm() as f32 / ref_speed).clamp(0.0, 1.0)),
            ColorMode::Charge => charge_ramp((p.charge as f32 * 2.2).clamp(-1.0, 1.0)),
        };
        let visual_radius = (p.radius * 0.60) as f32;
        let is_sel = selected == Some(idx);
        let is_hl = is_hl_atom(idx);
        let sel_flag = match (is_sel, is_hl, hl_active) {
            (true, true, _) => 3.0,
            (false, true, _) => 2.0,
            (true, false, _) => 1.0,
            (false, false, true) => -1.0,
            (false, false, false) => 0.0,
        };

        atoms_out.push(AtomInstance {
            pos: [p.pos.x as f32, p.pos.y as f32],
            radius: visual_radius,
            selected: sel_flag,
            color,
            charge_norm: (p.charge as f32 * 2.0).clamp(-1.0, 1.0),
        });
    }
    // Draw dimmed atoms first in 2D so bright highlighted molecules sit cleanly on top.
    atoms_out.sort_by_key(|a| a.selected >= -0.5);

    if ui_state.show_bonds {
        let lx = sim.config.box_size[0];
        let ly = sim.config.box_size[1];
        for b in &sim.bonds {
            if b.order < 0.22 {
                continue;
            }
            let pa = sim.particles[b.j].pos;
            let pb = sim.particles[b.i].pos;
            // Skip sticks that wrap across a periodic seam.
            if (pa.x - pb.x).abs() > 0.5 * lx || (pa.y - pb.y).abs() > 0.5 * ly {
                continue;
            }
            let bond_hl = is_hl_atom(b.i) && is_hl_atom(b.j);
            let chi_a = sim.config.species[sim.particles[b.j].species_idx].electronegativity;
            let chi_b = sim.config.species[sim.particles[b.i].species_idx].electronegativity;
            let polar = ((chi_a - chi_b).abs() / 0.7).clamp(0.0, 1.0) as f32;
            let (color, width, order_out) = if bond_hl {
                (
                    [
                        (0.56 + 0.28 * polar).min(1.0),
                        (0.64 + 0.12 * polar).min(1.0),
                        (0.74 - 0.12 * polar).clamp(0.0, 1.0),
                    ],
                    (0.056 + 0.075 * b.order) as f32,
                    b.order as f32,
                )
            } else if hl_active {
                ([0.42, 0.46, 0.52], (0.040 + 0.048 * b.order) as f32, -(b.order as f32))
            } else {
                // Neutral muted slate-gray (nonpolar) to subtle warm bronze (polar)
                // so vibrant CPK atoms always pop clearly in front of bond sticks.
                (
                    [0.42 + 0.24 * polar, 0.48 + 0.08 * polar, 0.56 - 0.16 * polar],
                    (0.048 + 0.068 * b.order) as f32,
                    b.order as f32,
                )
            };
            if b.multiplicity >= 2 {
                let dx = pb.x - pa.x;
                let dy = pb.y - pa.y;
                let dlen = dx.hypot(dy).max(1e-6);
                let off = 0.085;
                let ox = (-dy / dlen * off) as f32;
                let oy = (dx / dlen * off) as f32;
                for sign in [-1.0_f32, 1.0_f32] {
                    bonds_out.push(BondInstance {
                        a: [pa.x as f32 + ox * sign, pa.y as f32 + oy * sign],
                        b: [pb.x as f32 + ox * sign, pb.y as f32 + oy * sign],
                        width: width * 0.68,
                        order: order_out,
                        color,
                    });
                }
            } else {
                bonds_out.push(BondInstance {
                    a: [pa.x as f32, pa.y as f32],
                    b: [pb.x as f32, pb.y as f32],
                    width,
                    order: order_out,
                    color,
                });
            }
        }
    }
}

fn speed_ramp(t: f32) -> [f32; 3] {
    let slow = [0.24_f32, 0.62, 0.96];
    let mid = [0.98_f32, 0.82, 0.32];
    let fast = [0.95_f32, 0.34, 0.28];
    if t < 0.5 {
        let u = t * 2.0;
        [
            slow[0] + (mid[0] - slow[0]) * u,
            slow[1] + (mid[1] - slow[1]) * u,
            slow[2] + (mid[2] - slow[2]) * u,
        ]
    } else {
        let u = (t - 0.5) * 2.0;
        [
            mid[0] + (fast[0] - mid[0]) * u,
            mid[1] + (fast[1] - mid[1]) * u,
            mid[2] + (fast[2] - mid[2]) * u,
        ]
    }
}

fn charge_ramp(q: f32) -> [f32; 3] {
    let neg = [0.24_f32, 0.64, 0.98];
    let neu = [0.68_f32, 0.72, 0.78];
    let pos = [0.98_f32, 0.38, 0.28];
    if q < 0.0 {
        let u = -q;
        [
            neu[0] + (neg[0] - neu[0]) * u,
            neu[1] + (neg[1] - neu[1]) * u,
            neu[2] + (neg[2] - neu[2]) * u,
        ]
    } else {
        let u = q;
        [
            neu[0] + (pos[0] - neu[0]) * u,
            neu[1] + (pos[1] - neu[1]) * u,
            neu[2] + (pos[2] - neu[2]) * u,
        ]
    }
}

fn save_texture_to_png(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
    is_bgra: bool,
    path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let bytes_per_pixel = 4u32;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let unpadded = width * bytes_per_pixel;
    let padded = ((unpadded + align - 1) / align) * align;

    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("screenshot-staging"),
        size: (padded * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("screenshot-copy"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(encoder.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv()??;

    let data = slice.get_mapped_range();
    let mut pixels = Vec::with_capacity((unpadded * height) as usize);
    for row in 0..height as usize {
        let start = row * padded as usize;
        let row_bytes = &data[start..start + unpadded as usize];
        if is_bgra {
            for px in row_bytes.chunks_exact(4) {
                pixels.extend_from_slice(&[px[2], px[1], px[0], 255]);
            }
        } else {
            for px in row_bytes.chunks_exact(4) {
                pixels.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
        }
    }
    drop(data);
    staging.unmap();

    let file = File::create(path)?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(&pixels)?;
    Ok(())
}

struct ShotOptions {
    steps: u64,
    out_path: PathBuf,
    width: u32,
    height: u32,
    select_atom: Option<SelectTarget>,
    panel_open: bool,
    show_ui: bool,
    show_mol_strip: bool,
    mol_filter: MoleculeFilter,
    highlight_formula: Option<String>,
    builder_open: bool,
    open_mol_picker: bool,
    forces_open: bool,
    panel_scroll_y: Option<f32>,
    inspector_pos: Option<[f32; 2]>,
    color_mode: ColorMode,
    show_bonds: bool,
    plot_pair: Option<(String, String)>,
    open_combo: Option<String>,
    zoom: f64,
    pan: Option<[f64; 2]>,
    orbit: Option<[f64; 2]>,
    focus_selected: bool,
    kick: Option<(usize, f64)>,
    thermostat_temp: Option<f64>,
}

#[derive(Clone, Debug)]
enum SelectTarget {
    Index(usize),
    Auto,
}

fn resolve_select_target(sim: &Simulation, target: Option<&SelectTarget>) -> Option<usize> {
    match target? {
        SelectTarget::Index(i) => (*i < sim.particles.len()).then_some(*i),
        SelectTarget::Auto => {
            // Pick the atom with highest coordination (most interesting bonded environment!).
            sim.particles
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| {
                    a.coordination
                        .partial_cmp(&b.coordination)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(i, _)| i)
        }
    }
}

fn render_headless_screenshot(
    mut sim: Simulation,
    opts: ShotOptions,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut ui_state = UiState::new();
    ui_state.panel_open = opts.panel_open;
    ui_state.show_mol_strip = opts.show_mol_strip;
    ui_state.mol_filter = opts.mol_filter;
    ui_state.builder_open = opts.builder_open;
    ui_state.open_mol_picker = opts.open_mol_picker;
    if opts.builder_open {
        ui_state.draft_config = Some(sim.config.clone());
    }
    ui_state.forces_open = opts.forces_open;
    ui_state.panel_scroll_y = opts.panel_scroll_y;
    ui_state.inspector_pos = opts.inspector_pos;
    ui_state.color_mode = opts.color_mode;
    ui_state.show_bonds = opts.show_bonds;
    ui_state.open_combo = opts.open_combo.clone();
    sim.thermostat_temp = opts.thermostat_temp;

    if let Some((sym_a, sym_b)) = &opts.plot_pair {
        if let Some(ia) = sim.config.species.iter().position(|s| &s.symbol == sym_a) {
            ui_state.plot_species_a = ia;
        }
        if let Some(ib) = sim.config.species.iter().position(|s| &s.symbol == sym_b) {
            ui_state.plot_species_b = ib;
        }
    }

    // Sample energy history & aging molecule history along the run so both are populated!
    let t_run = Instant::now();
    let samples = 60u64;
    let chunk = (opts.steps / samples).max(1);
    let mut done = 0u64;
    let d0 = sim.diagnostics();
    ui_state.push_energy(&d0);
    ui_state.mol_history.update(&d0.molecules, d0.step);
    while done < opts.steps {
        let s = chunk.min(opts.steps - done);
        sim.step_n(s);
        done += s;
        let d = sim.diagnostics();
        ui_state.push_energy(&d);
        ui_state.mol_history.update(&d.molecules, d.step);
    }
    let elapsed_s = t_run.elapsed().as_secs_f64();
    if opts.steps > 0 && elapsed_s > 1e-4 {
        ui_state.engine_steps_per_sec = opts.steps as f64 / elapsed_s;
    }

    if let Some((id, dv)) = opts.kick {
        sim.kick_particle(id, dv);
        ui_state.status_message = Some((format!("Kicked atom #{id} (+{dv:.1})"), Instant::now()));
    }

    let diag = sim.diagnostics();
    ui_state.mol_history.update(&diag.molecules, diag.step);
    ui_state.selected_atom = resolve_select_target(&sim, opts.select_atom.as_ref());
    if let Some(hl) = &opts.highlight_formula {
        ui_state.highlighted_formula = if hl == "auto" {
            // Pick the largest rare (count == 1) active molecule so the halo beacon really shines!
            diag.molecules
                .formula_stats
                .iter()
                .filter(|s| s.count == 1)
                .max_by_key(|s| s.size)
                .or_else(|| diag.molecules.formula_stats.first())
                .map(|s| s.formula.clone())
        } else {
            Some(hl.clone())
        };
    }

    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .ok_or("no suitable GPU adapter found for headless rendering")?;

    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("atoms-headless-device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::default(),
        },
        None,
    ))?;

    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("headless-target"),
        size: wgpu::Extent3d {
            width: opts.width,
            height: opts.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

    let mut world = WorldRenderer::new(&device, format);
    let mut world3d = WorldRenderer3D::new(&device, format, opts.width, opts.height);

    // Run egui layout BEFORE encoding the 2D/3D world so we know the exact viewport
    // left over below the top molecule strip and left of the right controls panel!
    let mut egui_state_out: Option<(egui_wgpu::Renderer, egui::FullOutput, Vec<egui::ClippedPrimitive>)> = None;
    let mut sim_rect = [0u32, 0u32, opts.width.max(1), opts.height.max(1)];
    if opts.show_ui {
        let egui_ctx = egui::Context::default();
        // Disable fade-in animations so windows, collapsible headers & popups render at crisp 100% state.
        egui_ctx.style_mut(|s| s.animation_time = 0.0);
        let mut egui_renderer = egui_wgpu::Renderer::new(&device, format, None, 1, false);
        let mut paused = true;
        // Run three layout passes (for ScrollArea offset + CollapsingHeader + ComboBox popups),
        // uploading texture deltas on EVERY pass so the font atlas is never dropped!
        let mut full_output = egui::FullOutput::default();
        let mut avail = egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(opts.width as f32, opts.height as f32),
        );
        for pass_i in 0..3 {
            let raw_input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(opts.width as f32, opts.height as f32),
                )),
                time: Some(pass_i as f64 * 0.5),
                ..Default::default()
            };
            full_output = egui_ctx.run(raw_input, |ctx| {
                ctx.style_mut(|s| s.animation_time = 0.0);
                avail = build_ui(ctx, &mut sim, &diag, &mut paused, &mut ui_state);
            });
            for (id, delta) in &full_output.textures_delta.set {
                egui_renderer.update_texture(&device, &queue, *id, delta);
            }
        }
        let vx = avail.min.x.max(0.0).round() as u32;
        let vy = avail.min.y.max(0.0).round() as u32;
        let vw = avail.width().max(1.0).round().min(opts.width.saturating_sub(vx) as f32) as u32;
        let vh = avail.height().max(1.0).round().min(opts.height.saturating_sub(vy) as f32) as u32;
        sim_rect = [vx, vy, vw.max(1), vh.max(1)];
        let clipped = egui_ctx.tessellate(full_output.shapes.clone(), 1.0);
        egui_state_out = Some((egui_renderer, full_output, clipped));
    }

    let [vx, vy, sim_width, sim_height] = sim_rect;

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("headless-encoder"),
    });

    let drawn_bonds: usize;
    if sim.config.dimension == 3 {
        let mut cam3d = Camera3D::new(sim.config.box_size);
        cam3d.zoom = opts.zoom.clamp(0.35, 10.0);
        if let Some([yaw, pitch]) = opts.orbit {
            cam3d.yaw = yaw;
            cam3d.pitch = pitch.clamp(-1.45, 1.45);
        }
        if opts.focus_selected {
            if let Some(idx) = ui_state.selected_atom {
                let p = sim.particles[idx].pos;
                cam3d.center = [p.x, p.y, p.z];
            }
        }
        let u3d = cam3d.uniforms(sim_width as f32, sim_height as f32, sim.config.box_size);
        let mut atoms3d = Vec::new();
        let mut bonds3d = Vec::new();
        fill_instances_3d(&sim, &diag.molecules, &ui_state, &mut atoms3d, &mut bonds3d);
        drawn_bonds = bonds3d.len();
        world3d.ensure_depth_size(&device, opts.width, opts.height);
        world3d.upload(&device, &queue, &u3d, &atoms3d, &bonds3d);
        world3d.encode(
            &mut encoder,
            &view,
            [vx, vy, sim_width, sim_height],
            atoms3d.len() as u32,
            bonds3d.len() as u32,
        );
    } else {
        let mut camera = Camera2D::new(sim.config.box_size);
        camera.zoom = opts.zoom.clamp(0.4, 10.0);
        if let Some(pan) = opts.pan {
            camera.center = pan;
        } else if opts.focus_selected {
            if let Some(idx) = ui_state.selected_atom {
                let p = sim.particles[idx].pos;
                camera.center = [p.x, p.y];
            }
        }
        let uniforms = camera.uniforms(sim_width as f32, sim_height as f32, sim.config.box_size);

        let mut atom_inst = Vec::new();
        let mut bond_inst = Vec::new();
        fill_instances(&sim, &diag.molecules, &ui_state, &mut atom_inst, &mut bond_inst);
        drawn_bonds = bond_inst.len();
        world.upload(&device, &queue, &uniforms, &atom_inst, &bond_inst);
        world.encode(
            &mut encoder,
            &view,
            [vx, vy, sim_width, sim_height],
            atom_inst.len() as u32,
            bond_inst.len() as u32,
            true,
        );
    }

    if let Some((mut egui_renderer, full_output, clipped)) = egui_state_out {
        let screen_desc = ScreenDescriptor {
            size_in_pixels: [opts.width, opts.height],
            pixels_per_point: 1.0,
        };
        egui_renderer.update_buffers(&device, &queue, &mut encoder, &clipped, &screen_desc);
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui-headless-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            egui_renderer.render(&mut pass.forget_lifetime(), &clipped, &screen_desc);
        }
        for id in &full_output.textures_delta.free {
            egui_renderer.free_texture(id);
        }
    }

    queue.submit(Some(encoder.finish()));
    save_texture_to_png(&device, &queue, &texture, opts.width, opts.height, false, &opts.out_path)?;

    println!(
        "saved screenshot {} ({}x{}) | step={} | N={} | bonds={} (drawn={}) | mols={} | selected={:?} | E={:.3} (dE/E0={:+.2e})",
        opts.out_path.display(),
        opts.width,
        opts.height,
        diag.step,
        sim.particles.len(),
        diag.bond_count,
        drawn_bonds,
        diag.molecules.bonded_molecules,
        ui_state.selected_atom,
        diag.energy.total(),
        diag.energy_drift_rel
    );
    Ok(())
}

// ---------------- Interactive Windowed App ----------------

struct GpuState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    world: WorldRenderer,
    world3d: WorldRenderer3D,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    offscreen: wgpu::Texture,
    offscreen_size: (u32, u32),
}

struct App {
    /// Local read-only display mirror updated exclusively from background engine snapshots
    /// (except when the user drags a live slider, which immediately syncs back via `EngineCmd`).
    sim: Simulation,
    engine: EngineHandle,
    /// Generation of the last topology/preset/reset command; snapshots older than this
    /// are discarded so particles and `config.species` can never go out of sync.
    cfg_gen: u64,
    paused: bool,
    last_sent_paused: bool,
    last_sent_steps_per_snap: u64,
    ui_state: UiState,
    camera: Camera2D,
    camera3d: Camera3D,
    atoms_inst: Vec<AtomInstance>,
    bonds_inst: Vec<BondInstance>,
    atoms3d_inst: Vec<AtomInstance3D>,
    bonds3d_inst: Vec<BondInstance3D>,
    cursor_pos: [f32; 2],
    panning: bool,
    last_pan_pos: [f32; 2],
    last_diag: Diagnostics,
    last_sample_time: Instant,
    sim_rect: [f32; 4],
    exiting: bool,
    gpu: Option<GpuState>,
}

impl App {
    fn new(mut sim: Simulation, initial_steps_per_snap: u64) -> Self {
        let diag = sim.diagnostics();
        let camera = Camera2D::new(sim.config.box_size);
        let camera3d = Camera3D::new(sim.config.box_size);
        let mut ui_state = UiState::new();
        ui_state.steps_per_frame = initial_steps_per_snap.max(1);
        ui_state.push_energy(&diag);
        ui_state.mol_history.update(&diag.molecules, diag.step);

        // Clone an independent initial simulation for the background worker thread!
        let bg_sim = Simulation::new(sim.config.clone()).expect("spawn bg sim");
        let engine = EngineHandle::spawn(bg_sim, ui_state.steps_per_frame);

        Self {
            sim,
            engine,
            cfg_gen: 0,
            paused: false,
            last_sent_paused: false,
            last_sent_steps_per_snap: ui_state.steps_per_frame,
            ui_state,
            camera,
            camera3d,
            atoms_inst: Vec::new(),
            bonds_inst: Vec::new(),
            atoms3d_inst: Vec::new(),
            bonds3d_inst: Vec::new(),
            cursor_pos: [0.0, 0.0],
            panning: false,
            last_pan_pos: [0.0, 0.0],
            last_diag: diag,
            last_sample_time: Instant::now(),
            sim_rect: [0.0, 0.0, 965.0, 820.0],
            exiting: false,
            gpu: None,
        }
    }

    fn replace_local_config(&mut self, cfg: SimConfig, status: Option<String>) {
        match Simulation::new(cfg.clone()) {
            Ok(mut new_sim) => {
                self.camera = Camera2D::new(cfg.box_size);
                self.camera3d = Camera3D::new(cfg.box_size);
                self.ui_state.selected_atom = None;
                self.ui_state.highlighted_formula = None;
                self.ui_state.energy_history.clear();
                self.ui_state.mol_history.clear();
                self.ui_state.clamp_species(cfg.species.len());
                self.last_diag = new_sim.diagnostics();
                self.ui_state
                    .mol_history
                    .update(&self.last_diag.molecules, self.last_diag.step);
                self.ui_state.push_energy(&self.last_diag);
                self.sim = new_sim;
                let gen = self.engine.next_gen();
                self.cfg_gen = gen;
                self.engine.send(EngineCmd::SetConfig {
                    config: cfg,
                    gen,
                    status,
                });
            }
            Err(e) => {
                self.ui_state.status_message = Some((format!("Invalid mix: {e}"), Instant::now()));
            }
        }
    }

    fn apply_pending_actions(&mut self) {
        if let Some(new_dim) = self.ui_state.pending_switch_dim.take() {
            let mut cfg = self.sim.config.clone();
            cfg.dimension = new_dim;
            let side = if new_dim == 3 { 18.0 } else { 32.0 };
            cfg.box_size = [side, side, side];
            self.replace_local_config(cfg, Some(format!("Switched to {new_dim}D")));
        }
        if let Some(cfg) = self.ui_state.pending_apply_config.take() {
            self.replace_local_config(cfg, Some("Applied custom mixture!".into()));
        }
        if let Some(preset) = self.ui_state.pending_preset.take() {
            if let Some(mut cfg) = SimConfig::from_preset(preset) {
                if self.sim.config.dimension == 3 && cfg.dimension != 3 {
                    cfg.dimension = 3;
                    cfg.box_size = [18.0, 18.0, 18.0];
                }
                self.replace_local_config(cfg, None);
            }
        }
        if self.ui_state.pending_reset {
            self.ui_state.pending_reset = false;
            self.ui_state.selected_atom = None;
            self.ui_state.highlighted_formula = None;
            self.ui_state.energy_history.clear();
            self.ui_state.mol_history.clear();
            self.sim.reset();
            self.last_diag = self.sim.diagnostics();
            let gen = self.engine.next_gen();
            self.cfg_gen = gen;
            self.engine.send(EngineCmd::Reset { gen });
        }
        if self.ui_state.pending_step_once {
            self.ui_state.pending_step_once = false;
            self.paused = true;
            self.last_sent_paused = true;
            let gen = self.engine.next_gen();
            self.engine.send(EngineCmd::StepOnce { gen });
        }
        if let Some((idx, dv)) = self.ui_state.pending_kick.take() {
            let gen = self.engine.next_gen();
            self.engine.send(EngineCmd::KickParticle {
                index: idx,
                delta_speed: dv,
                gen,
            });
        }
        if let Some(factor) = self.ui_state.pending_scale_vel.take() {
            let gen = self.engine.next_gen();
            self.engine.send(EngineCmd::ScaleVelocities { factor, gen });
        }
        if self.ui_state.pending_live_sync {
            self.ui_state.pending_live_sync = false;
            let gen = self.engine.next_gen();
            self.engine.send(EngineCmd::SyncLive {
                dt: self.sim.config.dt,
                forces: self.sim.config.forces.clone(),
                thermostat_temp: self.sim.thermostat_temp,
                gen,
            });
        }
        if self.paused != self.last_sent_paused {
            self.last_sent_paused = self.paused;
            self.engine.send(EngineCmd::SetPaused(self.paused));
        }
        if self.ui_state.steps_per_frame != self.last_sent_steps_per_snap {
            self.last_sent_steps_per_snap = self.ui_state.steps_per_frame;
            self.engine
                .send(EngineCmd::SetStepsPerSnap(self.ui_state.steps_per_frame));
        }
    }

    fn pull_latest_snapshot(&mut self) {
        if let Some(snap) = self.engine.take_latest() {
            // Drop any in-flight snapshot from a previous preset/config/reset so
            // `particles` and `config.species` are never mismatched.
            if snap.gen < self.cfg_gen {
                return;
            }
            let is_fresh_cfg = snap.gen >= self.engine.sent_gen;
            if snap.clear_history {
                self.ui_state.energy_history.clear();
                self.ui_state.mol_history.clear();
            }
            if is_fresh_cfg {
                self.sim.config = snap.config;
                self.sim.thermostat_temp = snap.thermostat_temp;
                self.ui_state.clamp_species(self.sim.config.species.len());
            }
            self.sim.particles = snap.particles;
            self.sim.bonds = snap.bonds;
            self.sim.step_count = snap.step_count;
            self.sim.time = snap.time;
            self.sim.energy = snap.diag.energy;
            self.last_diag = snap.diag;
            self.ui_state.engine_steps_per_sec = snap.steps_per_sec;
            self.ui_state
                .mol_history
                .update(&self.last_diag.molecules, self.last_diag.step);
            if self.last_sample_time.elapsed().as_millis() >= 100 || snap.clear_history {
                self.ui_state.push_energy(&self.last_diag);
                self.last_sample_time = Instant::now();
            }
            if let Some(msg) = snap.status_msg {
                self.ui_state.status_message = Some((msg, Instant::now()));
            }
        }
    }

    fn pick_atom(&mut self) {
        if self.gpu.is_none() {
            return;
        }
        let [vx, vy, sim_w, sim_h] = self.sim_rect;
        let lx = self.cursor_pos[0] - vx;
        let ly = self.cursor_pos[1] - vy;
        if lx < 0.0 || ly < 0.0 || lx > sim_w || ly > sim_h {
            return;
        }
        if self.sim.config.dimension == 3 {
            let max_side = self.sim.config.box_size[0]
                .max(self.sim.config.box_size[1])
                .max(self.sim.config.box_size[2])
                .max(1.0);
            let mut best: Option<(usize, f32, f32)> = None;
            for (idx, p) in self.sim.particles.iter().enumerate() {
                let Some((sx, sy, ndc_z)) = self.camera3d.project(
                    [p.pos.x, p.pos.y, p.pos.z],
                    sim_w,
                    sim_h,
                    self.sim.config.box_size,
                ) else {
                    continue;
                };
                let dx = sx - lx;
                let dy = sy - ly;
                let dist = (dx * dx + dy * dy).sqrt();
                let approx_px_r = ((p.radius * 0.95) as f32 / max_side as f32)
                    * sim_h
                    * (self.camera3d.zoom as f32)
                    * 0.95;
                let hit_r = approx_px_r.max(12.0);
                if dist <= hit_r {
                    let take = match best {
                        None => true,
                        Some((_, best_d, best_z)) => {
                            if (ndc_z - best_z).abs() > 0.015 && dist <= hit_r * 0.85 && best_d <= hit_r * 0.85 {
                                ndc_z < best_z
                            } else {
                                dist < best_d
                            }
                        }
                    };
                    if take {
                        best = Some((idx, dist, ndc_z));
                    }
                }
            }
            self.ui_state.selected_atom = best.map(|(idx, _, _)| idx);
            return;
        }
        let world = self.camera.screen_to_world(
            lx,
            ly,
            sim_w,
            sim_h,
            self.sim.config.box_size,
        );
        let mut best: Option<(usize, f64)> = None;
        for (idx, p) in self.sim.particles.iter().enumerate() {
            let dx = p.pos.x - world[0];
            let dy = p.pos.y - world[1];
            let dist = (dx * dx + dy * dy).sqrt();
            let hit_r = (p.radius * 1.45).max(0.75);
            if dist <= hit_r && best.map_or(true, |(_, d)| dist < d) {
                best = Some((idx, dist));
            }
        }
        self.ui_state.selected_atom = best.map(|(idx, _)| idx);
    }

    fn render(&mut self) {
        self.apply_pending_actions();
        self.pull_latest_snapshot();

        let Some(gpu) = self.gpu.as_mut() else {
            return;
        };

        let width = gpu.config.width.max(1);
        let height = gpu.config.height.max(1);
        let ppp = gpu.window.scale_factor() as f32;

        // Build egui UI first so the 2D/3D viewport fits strictly below the top molecule strip
        // and to the left of the right controls panel.
        let raw_input = gpu.egui_state.take_egui_input(&gpu.window);
        let mut avail_rect = egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(width as f32 / ppp, height as f32 / ppp),
        );
        let full_output = gpu.egui_ctx.run(raw_input, |ctx| {
            avail_rect = build_ui(ctx, &mut self.sim, &self.last_diag, &mut self.paused, &mut self.ui_state);
        });
        gpu.egui_state
            .handle_platform_output(&gpu.window, full_output.platform_output);
        let clipped = gpu.egui_ctx.tessellate(full_output.shapes, ppp);
        let screen_desc = ScreenDescriptor {
            size_in_pixels: [width, height],
            pixels_per_point: ppp,
        };

        let vx = (avail_rect.min.x * ppp).max(0.0).round() as u32;
        let vy = (avail_rect.min.y * ppp).max(0.0).round() as u32;
        let sim_w = (avail_rect.width() * ppp)
            .max(1.0)
            .round()
            .min(width.saturating_sub(vx) as f32) as u32;
        let sim_h = (avail_rect.height() * ppp)
            .max(1.0)
            .round()
            .min(height.saturating_sub(vy) as f32) as u32;
        let sim_w = sim_w.max(1);
        let sim_h = sim_h.max(1);
        self.sim_rect = [vx as f32, vy as f32, sim_w as f32, sim_h as f32];

        let is_3d = self.sim.config.dimension == 3;
        if is_3d {
            gpu.world3d.ensure_depth_size(&gpu.device, width, height);
            let u3 = self
                .camera3d
                .uniforms(sim_w as f32, sim_h as f32, self.sim.config.box_size);
            fill_instances_3d(
                &self.sim,
                &self.last_diag.molecules,
                &self.ui_state,
                &mut self.atoms3d_inst,
                &mut self.bonds3d_inst,
            );
            gpu.world3d.upload(
                &gpu.device,
                &gpu.queue,
                &u3,
                &self.atoms3d_inst,
                &self.bonds3d_inst,
            );
        } else {
            let uniforms = self.camera.uniforms(sim_w as f32, sim_h as f32, self.sim.config.box_size);
            fill_instances(
                &self.sim,
                &self.last_diag.molecules,
                &self.ui_state,
                &mut self.atoms_inst,
                &mut self.bonds_inst,
            );
            gpu.world
                .upload(&gpu.device, &gpu.queue, &uniforms, &self.atoms_inst, &self.bonds_inst);
        }

        for (id, delta) in &full_output.textures_delta.set {
            gpu.egui_renderer
                .update_texture(&gpu.device, &gpu.queue, *id, delta);
        }

        // Ensure offscreen screenshot texture matches current window size if capturing
        let take_shot = self.ui_state.pending_screenshot;
        self.ui_state.pending_screenshot = false;
        if take_shot && gpu.offscreen_size != (width, height) {
            gpu.offscreen = create_offscreen_texture(&gpu.device, gpu.config.format, width, height);
            gpu.offscreen_size = (width, height);
        }

        let output = match gpu.surface.get_current_texture() {
            Ok(tex) => tex,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                gpu.surface.configure(&gpu.device, &gpu.config);
                return;
            }
            Err(e) => {
                eprintln!("surface error: {e}");
                return;
            }
        };
        let target_view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("atoms-frame"),
            });

        gpu.egui_renderer
            .update_buffers(&gpu.device, &gpu.queue, &mut encoder, &clipped, &screen_desc);

        // Render world + egui onto offscreen target when taking screenshot, else directly to surface
        if take_shot {
            let off_view = gpu
                .offscreen
                .create_view(&wgpu::TextureViewDescriptor::default());
            if is_3d {
                gpu.world3d.encode(
                    &mut encoder,
                    &off_view,
                    [vx, vy, sim_w, sim_h],
                    self.atoms3d_inst.len() as u32,
                    self.bonds3d_inst.len() as u32,
                );
            } else {
                gpu.world.encode(
                    &mut encoder,
                    &off_view,
                    [vx, vy, sim_w, sim_h],
                    self.atoms_inst.len() as u32,
                    self.bonds_inst.len() as u32,
                    true,
                );
            }
            {
                let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("egui-offscreen"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &off_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    occlusion_query_set: None,
                    timestamp_writes: None,
                });
                gpu.egui_renderer
                    .render(&mut pass.forget_lifetime(), &clipped, &screen_desc);
            }
            encoder.copy_texture_to_texture(
                gpu.offscreen.as_image_copy(),
                output.texture.as_image_copy(),
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
        } else {
            if is_3d {
                gpu.world3d.encode(
                    &mut encoder,
                    &target_view,
                    [vx, vy, sim_w, sim_h],
                    self.atoms3d_inst.len() as u32,
                    self.bonds3d_inst.len() as u32,
                );
            } else {
                gpu.world.encode(
                    &mut encoder,
                    &target_view,
                    [vx, vy, sim_w, sim_h],
                    self.atoms_inst.len() as u32,
                    self.bonds_inst.len() as u32,
                    true,
                );
            }
            {
                let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("egui-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    occlusion_query_set: None,
                    timestamp_writes: None,
                });
                gpu.egui_renderer
                    .render(&mut pass.forget_lifetime(), &clipped, &screen_desc);
            }
        }

        gpu.queue.submit(std::iter::once(encoder.finish()));

        if take_shot {
            let ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let path = PathBuf::from(format!("screenshots/atoms-{ts}-step{}.png", self.sim.step_count));
            let is_bgra = matches!(
                gpu.config.format,
                wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
            );
            match save_texture_to_png(&gpu.device, &gpu.queue, &gpu.offscreen, width, height, is_bgra, &path) {
                Ok(()) => {
                    let msg = format!("Saved {}", path.display());
                    println!("{msg}");
                    self.ui_state.status_message = Some((msg, Instant::now()));
                }
                Err(e) => {
                    let msg = format!("Screenshot error: {e}");
                    eprintln!("{msg}");
                    self.ui_state.status_message = Some((msg, Instant::now()));
                }
            }
        }

        output.present();

        for id in &full_output.textures_delta.free {
            gpu.egui_renderer.free_texture(id);
        }
    }
}

fn create_offscreen_texture(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("atoms-offscreen-shot"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }

        let attrs = Window::default_attributes()
            .with_title("atoms v0.2 — Simplified Chemistry Sandbox")
            .with_inner_size(LogicalSize::new(1280.0, 820.0));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));

        let instance = wgpu::Instance::default();
        let surface = instance
            .create_surface(window.clone())
            .expect("create surface");

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .expect("no suitable GPU adapter found");

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("atoms-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::default(),
            },
            None,
        ))
        .expect("failed to request GPU device");

        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_DST,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let world = WorldRenderer::new(&device, format);
        let world3d = WorldRenderer3D::new(&device, format, config.width, config.height);
        let egui_ctx = egui::Context::default();
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let egui_renderer = egui_wgpu::Renderer::new(&device, format, None, 1, false);
        let offscreen = create_offscreen_texture(&device, format, config.width, config.height);

        self.gpu = Some(GpuState {
            window,
            surface,
            device,
            queue,
            config,
            world,
            world3d,
            egui_ctx,
            egui_state,
            egui_renderer,
            offscreen,
            offscreen_size: (size.width.max(1), size.height.max(1)),
        });
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        if self.exiting || event_loop.exiting() {
            return;
        }
        let consumed = if let Some(gpu) = self.gpu.as_mut() {
            gpu.egui_state.on_window_event(&gpu.window, &event).consumed
        } else {
            false
        };

        match event {
            WindowEvent::CloseRequested => {
                self.exiting = true;
                event_loop.set_control_flow(ControlFlow::Wait);
                self.engine.shutdown();
                self.gpu = None;
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                if size.width > 0 && size.height > 0 {
                    if let Some(gpu) = self.gpu.as_mut() {
                        gpu.config.width = size.width;
                        gpu.config.height = size.height;
                        gpu.surface.configure(&gpu.device, &gpu.config);
                    }
                }
            }
            WindowEvent::CursorMoved {
                position: PhysicalPosition { x, y },
                ..
            } => {
                let pos = [x as f32, y as f32];
                if self.panning {
                    let dx = pos[0] - self.last_pan_pos[0];
                    let dy = pos[1] - self.last_pan_pos[1];
                    if self.sim.config.dimension == 3 {
                        self.camera3d.yaw -= (dx as f64) * 0.007;
                        self.camera3d.pitch = (self.camera3d.pitch + (dy as f64) * 0.007).clamp(-1.45, 1.45);
                    } else if let Some(gpu) = self.gpu.as_ref() {
                        let ppp = gpu.window.scale_factor() as f32;
                        let panel_px = if self.ui_state.panel_open {
                            315.0 * ppp
                        } else {
                            0.0
                        };
                        let sim_w = (gpu.config.width as f32 - panel_px).max(1.0);
                        let sim_h = gpu.config.height as f32;
                        let u = self.camera.uniforms(sim_w, sim_h, self.sim.config.box_size);
                        self.camera.center[0] -= (dx / sim_w * 2.0 / u.scale[0]) as f64;
                        self.camera.center[1] += (dy / sim_h * 2.0 / u.scale[1]) as f64;
                    }
                    self.last_pan_pos = pos;
                }
                self.cursor_pos = pos;
            }
            WindowEvent::MouseWheel { delta, .. } if !consumed => {
                let y = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y as f64,
                    MouseScrollDelta::PixelDelta(p) => p.y / 60.0,
                };
                let factor = (1.12_f64).powf(y);
                if self.sim.config.dimension == 3 {
                    self.camera3d.zoom = (self.camera3d.zoom * factor).clamp(0.4, 8.0);
                } else {
                    self.camera.zoom = (self.camera.zoom * factor).clamp(0.4, 8.0);
                }
            }
            WindowEvent::MouseInput { state, button, .. } if !consumed => match button {
                MouseButton::Left if state == ElementState::Pressed => {
                    self.pick_atom();
                }
                MouseButton::Right | MouseButton::Middle => {
                    self.panning = state == ElementState::Pressed;
                    self.last_pan_pos = self.cursor_pos;
                }
                _ => {}
            },
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } if !consumed => match code {
                KeyCode::Escape => {
                    self.exiting = true;
                    event_loop.set_control_flow(ControlFlow::Wait);
                    self.engine.shutdown();
                    self.gpu = None;
                    event_loop.exit();
                }
                KeyCode::Space => self.paused = !self.paused,
                KeyCode::KeyR => self.ui_state.pending_reset = true,
                KeyCode::KeyS => self.ui_state.pending_screenshot = true,
                KeyCode::KeyP => self.ui_state.panel_open = !self.ui_state.panel_open,
                _ => {}
            },
            WindowEvent::RedrawRequested => {
                if self.exiting || event_loop.exiting() {
                    return;
                }
                self.render();
                if !self.exiting && !event_loop.exiting() {
                    if let Some(gpu) = self.gpu.as_ref() {
                        gpu.window.request_redraw();
                    }
                }
            }
            _ => {}
        }
    }
}

fn parse_size(s: &str) -> Result<(u32, u32), Box<dyn std::error::Error>> {
    let (w, h) = s.split_once('x').ok_or("size must be WxH, e.g. 1280x800")?;
    Ok((w.parse()?, h.parse()?))
}

fn parse_pair_f32(s: &str) -> Result<[f32; 2], Box<dyn std::error::Error>> {
    let (a, b) = s.split_once(',').ok_or("expected X,Y")?;
    Ok([a.trim().parse()?, b.trim().parse()?])
}

fn parse_pair_f64(s: &str) -> Result<[f64; 2], Box<dyn std::error::Error>> {
    let (a, b) = s.split_once(',').ok_or("expected X,Y")?;
    Ok([a.trim().parse()?, b.trim().parse()?])
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut config_path: Option<PathBuf> = None;
    let mut preset: Option<String> = None;
    let mut set_overrides: Vec<String> = Vec::new();
    let mut species_overrides: Vec<String> = Vec::new();
    let mut molecule_overrides: Vec<String> = Vec::new();
    let mut dump_config_path: Option<PathBuf> = None;
    let mut periodic_override = false;
    let mut headless = false;
    let mut steps: u64 = 3000;
    let mut screenshot_path: Option<PathBuf> = None;
    let mut size: (u32, u32) = (1280, 800);
    let mut select_atom: Option<SelectTarget> = None;
    let mut panel_open = true;
    let mut show_ui = true;
    let mut show_mol_strip = true;
    let mut mol_filter = MoleculeFilter::All;
    let mut highlight_formula: Option<String> = None;
    let mut builder_open = false;
    let mut open_mol_picker = false;
    let mut forces_open = false;
    let mut panel_scroll_y: Option<f32> = None;
    let mut inspector_pos: Option<[f32; 2]> = None;
    let mut color_mode = ColorMode::Species;
    let mut show_bonds = true;
    let mut plot_pair: Option<(String, String)> = None;
    let mut open_combo: Option<String> = None;
    let mut zoom: f64 = 1.0;
    let mut pan: Option<[f64; 2]> = None;
    let mut orbit: Option<[f64; 2]> = None;
    let mut dim_override: Option<u8> = None;
    let mut focus_selected = false;
    let mut kick: Option<(usize, f64)> = None;
    let mut thermostat_temp: Option<f64> = None;
    let mut steps_per_frame: u64 = 25;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--config" => config_path = Some(PathBuf::from(args.next().ok_or("missing --config value")?)),
            "--preset" => preset = Some(args.next().ok_or("missing --preset value")?),
            "--set" => set_overrides.push(args.next().ok_or("missing --set key=value")?),
            "--species" => species_overrides.push(args.next().ok_or("missing --species spec")?),
            "--molecule" => molecule_overrides.push(args.next().ok_or("missing --molecule ID:COUNT")?),
            "--dump-config" => {
                dump_config_path = Some(PathBuf::from(args.next().ok_or("missing --dump-config path")?))
            }
            "--periodic" => periodic_override = true,
            "--headless" => headless = true,
            "--steps" => steps = args.next().ok_or("missing --steps value")?.parse()?,
            "--screenshot" => screenshot_path = Some(PathBuf::from(args.next().ok_or("missing --screenshot value")?)),
            "--size" => size = parse_size(&args.next().ok_or("missing --size value")?)?,
            "--select" => {
                let v = args.next().ok_or("missing --select value")?;
                select_atom = Some(if v == "auto" {
                    SelectTarget::Auto
                } else {
                    SelectTarget::Index(v.parse()?)
                });
            }
            "--no-ui" => {
                panel_open = false;
                show_ui = false;
            }
            "--panel" => {
                panel_open = match args.next().ok_or("missing --panel value")?.as_str() {
                    "open" | "on" | "true" => true,
                    "closed" | "off" | "false" => false,
                    other => return Err(format!("invalid --panel '{other}' (open|closed)").into()),
                }
            }
            "--mol-strip" => {
                show_mol_strip = match args.next().ok_or("missing --mol-strip value")?.as_str() {
                    "open" | "on" | "true" => true,
                    "closed" | "off" | "false" => false,
                    other => return Err(format!("invalid --mol-strip '{other}' (on|off)").into()),
                }
            }
            "--mol-filter" => {
                mol_filter = match args.next().ok_or("missing --mol-filter value")?.as_str() {
                    "all" => MoleculeFilter::All,
                    "complete" | "saturated" | "full" => MoleculeFilter::Complete,
                    other => return Err(format!("invalid --mol-filter '{other}' (all|complete)").into()),
                }
            }
            "--highlight" => {
                highlight_formula = Some(args.next().ok_or("missing --highlight FORMULA|auto")?);
            }
            "--forces-open" => forces_open = true,
            "--builder-open" => builder_open = true,
            "--open-mol-picker" => {
                builder_open = true;
                open_mol_picker = true;
            }
            "--scroll-panel" => panel_scroll_y = Some(args.next().ok_or("missing --scroll-panel value")?.parse()?),
            "--inspector-pos" => inspector_pos = Some(parse_pair_f32(&args.next().ok_or("missing --inspector-pos X,Y")?)?),
            "--color" => {
                color_mode = match args.next().ok_or("missing --color value")?.as_str() {
                    "species" => ColorMode::Species,
                    "charge" => ColorMode::Charge,
                    "speed" => ColorMode::Speed,
                    other => return Err(format!("invalid --color '{other}' (species|charge|speed)").into()),
                }
            }
            "--no-bonds" => show_bonds = false,
            "--plot" => {
                let v = args.next().ok_or("missing --plot A,B")?;
                let (a, b) = v.split_once(',').ok_or("--plot must be A,B e.g. H,O")?;
                plot_pair = Some((a.trim().to_string(), b.trim().to_string()));
            }
            "--open-combo" => {
                let v = args.next().ok_or("missing --open-combo sp_a|sp_b")?;
                open_combo = Some(v);
            }
            "--dim" => {
                let d: u8 = args.next().ok_or("missing --dim value (2|3)")?.parse()?;
                if d != 2 && d != 3 {
                    return Err("--dim must be 2 or 3".into());
                }
                dim_override = Some(d);
            }
            "--orbit" => orbit = Some(parse_pair_f64(&args.next().ok_or("missing --orbit YAW,PITCH")?)?),
            "--zoom" => zoom = args.next().ok_or("missing --zoom value")?.parse()?,
            "--pan" => pan = Some(parse_pair_f64(&args.next().ok_or("missing --pan X,Y")?)?),
            "--focus-selected" => focus_selected = true,
            "--kick" => {
                let v = args.next().ok_or("missing --kick ID,SPEED")?;
                let (id, dv) = v.split_once(',').ok_or("--kick must be ID,SPEED")?;
                kick = Some((id.trim().parse()?, dv.trim().parse()?));
            }
            "--temp" => thermostat_temp = Some(args.next().ok_or("missing --temp value")?.parse()?),
            "--steps-per-frame" => {
                steps_per_frame = args
                    .next()
                    .ok_or("missing --steps-per-frame value")?
                    .parse()?
            }
            "--list-keys" => {
                println!("{}", SimConfig::settable_keys_help());
                return Ok(());
            }
            "-h" | "--help" => {
                println!(
                    "Usage: atoms-viewer [--config path | --preset cho|organic|simple|hc|repulsion]\n                    \
                     [--set key=value ...] [--species SYMBOL:k=v,... ...] [--dump-config out.toml]\n                    \
                     [--periodic] [--steps-per-frame K] [--list-keys]\n\
                     UI / Screenshot control:\n                    \
                     --headless [--steps N] --screenshot out.png [--size WxH]\n                    \
                     [--panel open|closed | --no-ui] [--mol-strip on|off] [--mol-filter all|complete]\n                    \
                     [--highlight FORMULA|auto] [--builder-open] [--forces-open] [--scroll-panel Y]\n                    \
                     [--builder-open] [--forces-open] [--scroll-panel Y]\n                    \
                     [--color species|charge|speed] [--no-bonds] [--plot A,B] [--open-combo sp_a|sp_b]\n                    \
                     [--dim 2|3] [--orbit YAW,PITCH] [--select ID|auto] [--inspector-pos X,Y]\n                    \
                     [--zoom F] [--pan X,Y | --focus-selected] [--kick ID,SPEED]"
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
    for kv in &set_overrides {
        cfg.apply_set(kv)?;
    }
    for spec in &species_overrides {
        cfg.apply_species_spec(spec)?;
    }
    for mspec in &molecule_overrides {
        cfg.apply_molecule_spec(mspec)?;
    }
    let has_explicit_box = set_overrides
        .iter()
        .any(|kv| kv.starts_with("box") || kv.starts_with("box_size"));
    if let Some(d) = dim_override {
        cfg.dimension = d;
        if d == 3 && !has_explicit_box && cfg.box_size[0] >= 30.0 {
            cfg.box_size = [18.0, 18.0, 18.0];
        }
    }
    cfg.validate()?;
    if let Some(path) = &dump_config_path {
        cfg.write_toml_file(path)?;
    }

    let sim = Simulation::new(cfg)?;

    if headless || screenshot_path.is_some() {
        let out = screenshot_path.unwrap_or_else(|| PathBuf::from("screenshots/headless.png"));
        return render_headless_screenshot(
            sim,
            ShotOptions {
                steps,
                out_path: out,
                width: size.0,
                height: size.1,
                select_atom,
                panel_open,
                show_ui,
                show_mol_strip,
                mol_filter,
                highlight_formula,
                builder_open,
                open_mol_picker,
                forces_open,
                panel_scroll_y,
                inspector_pos,
                color_mode,
                show_bonds,
                plot_pair,
                open_combo,
                zoom,
                pan,
                orbit,
                focus_selected,
                kick,
                thermostat_temp,
            },
        );
    }

    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::new(sim, steps_per_frame.max(1));
    if thermostat_temp.is_some() {
        app.sim.thermostat_temp = thermostat_temp;
        let gen = app.engine.next_gen();
        app.engine.send(EngineCmd::SyncLive {
            dt: app.sim.config.dt,
            forces: app.sim.config.forces.clone(),
            thermostat_temp,
            gen,
        });
    }
    app.ui_state.panel_open = panel_open;
    app.ui_state.show_mol_strip = show_mol_strip;
    app.ui_state.mol_filter = mol_filter;
    app.ui_state.highlighted_formula = highlight_formula;
    app.ui_state.builder_open = builder_open;
    app.ui_state.open_mol_picker = open_mol_picker;
    if builder_open {
        app.ui_state.draft_config = Some(app.sim.config.clone());
    }
    app.ui_state.forces_open = forces_open;
    app.ui_state.panel_scroll_y = panel_scroll_y;
    app.ui_state.inspector_pos = inspector_pos;
    app.ui_state.color_mode = color_mode;
    app.ui_state.show_bonds = show_bonds;
    app.ui_state.selected_atom = resolve_select_target(&app.sim, select_atom.as_ref());
    app.camera.zoom = zoom.clamp(0.4, 10.0);
    app.camera3d.zoom = zoom.clamp(0.4, 10.0);
    if let Some([yaw, pitch]) = orbit {
        app.camera3d.yaw = yaw;
        app.camera3d.pitch = pitch.clamp(-1.45, 1.45);
    }
    if let Some(p) = pan {
        app.camera.center = p;
    } else if focus_selected {
        if let Some(idx) = app.ui_state.selected_atom {
            let p = app.sim.particles[idx].pos;
            app.camera.center = [p.x, p.y];
            app.camera3d.center = [p.x, p.y, p.z];
        }
    }
    event_loop.run_app(&mut app)?;
    Ok(())
}
