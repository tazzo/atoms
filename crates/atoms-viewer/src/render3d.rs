use atoms_core::{MoleculeCensus, Simulation};
use bytemuck::{Pod, Zeroable};

use crate::ui::{ColorMode, UiState};
use crate::{charge_ramp, speed_ramp};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Uniforms3D {
    pub view_proj: [[f32; 4]; 4],
    pub cam_right: [f32; 4],
    pub cam_up: [f32; 4],
    pub cam_pos: [f32; 4],
    pub box_size: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct AtomInstance3D {
    pub pos: [f32; 3],
    pub radius: f32,
    pub selected: f32,
    pub color: [f32; 3],
    pub charge_norm: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct BondInstance3D {
    pub a: [f32; 3],
    pub b: [f32; 3],
    pub width: f32,
    pub order: f32,
    pub color: [f32; 3],
}

pub struct Camera3D {
    pub center: [f64; 3],
    pub yaw: f64,
    pub pitch: f64,
    pub zoom: f64,
}

impl Camera3D {
    pub fn new(box_size: [f64; 3]) -> Self {
        Self {
            center: [0.5 * box_size[0], 0.5 * box_size[1], 0.5 * box_size[2]],
            yaw: 0.62,
            pitch: 0.36,
            zoom: 1.0,
        }
    }

    pub fn basis_and_eye(&self, box_size: [f64; 3]) -> ([f32; 3], [f32; 3], [f32; 3], [f32; 3]) {
        let max_side = box_size[0].max(box_size[1]).max(box_size[2]).max(1.0);
        let dist = (2.15 * max_side) / self.zoom.clamp(0.35, 10.0);
        let cp = self.pitch.cos();
        let sp = self.pitch.sin();
        let sy = self.yaw.sin();
        let cy = self.yaw.cos();
        let eye = [
            self.center[0] + dist * cp * sy,
            self.center[1] + dist * sp,
            self.center[2] + dist * cp * cy,
        ];
        let fwd = normalize3(sub3(self.center, eye));
        let world_up = [0.0, 1.0, 0.0];
        let right = normalize3(cross3(fwd, world_up));
        let up = cross3(right, fwd);
        (
            [eye[0] as f32, eye[1] as f32, eye[2] as f32],
            [right[0] as f32, right[1] as f32, right[2] as f32],
            [up[0] as f32, up[1] as f32, up[2] as f32],
            [fwd[0] as f32, fwd[1] as f32, fwd[2] as f32],
        )
    }

    pub fn uniforms(&self, viewport_w: f32, viewport_h: f32, box_size: [f64; 3]) -> Uniforms3D {
        let (eye, right, up, fwd) = self.basis_and_eye(box_size);
        let aspect = viewport_w.max(1.0) / viewport_h.max(1.0);
        let fov_y = 44.0_f32.to_radians();
        let near = 0.5_f32;
        let far = (box_size[0].max(box_size[1]).max(box_size[2]) as f32) * 16.0;

        let view = view_matrix(eye, right, up, fwd);
        let proj = perspective_wgpu(fov_y, aspect, near, far);
        let view_proj = mul4(proj, view);

        Uniforms3D {
            view_proj,
            cam_right: [right[0], right[1], right[2], 0.0],
            cam_up: [up[0], up[1], up[2], 0.0],
            cam_pos: [eye[0], eye[1], eye[2], 1.0],
            box_size: [box_size[0] as f32, box_size[1] as f32, box_size[2] as f32, 0.0],
        }
    }

    /// Project a 3D world point to `(screen_x, screen_y, ndc_z)` inside a viewport.
    pub fn project(
        &self,
        p: [f64; 3],
        view_w: f32,
        view_h: f32,
        box_size: [f64; 3],
    ) -> Option<(f32, f32, f32)> {
        let u = self.uniforms(view_w, view_h, box_size);
        let m = u.view_proj;
        let v = [p[0] as f32, p[1] as f32, p[2] as f32, 1.0];
        let x = m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2] + m[3][0];
        let y = m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2] + m[3][1];
        let z = m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2] + m[3][2];
        let w = m[0][3] * v[0] + m[1][3] * v[1] + m[2][3] * v[2] + m[3][3];
        if w <= 0.01 {
            return None;
        }
        let ndc_x = x / w;
        let ndc_y = y / w;
        let ndc_z = z / w;
        if !(0.0..=1.0).contains(&ndc_z) {
            return None;
        }
        let sx = (ndc_x * 0.5 + 0.5) * view_w;
        let sy = (0.5 - ndc_y * 0.5) * view_h;
        Some((sx, sy, ndc_z))
    }
}

pub struct WorldRenderer3D {
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    atom_buf: wgpu::Buffer,
    atom_capacity: usize,
    bond_buf: wgpu::Buffer,
    bond_capacity: usize,
    cube_pipeline: wgpu::RenderPipeline,
    floor_pipeline: wgpu::RenderPipeline,
    bond_pipeline: wgpu::RenderPipeline,
    bond_ghost_pipeline: wgpu::RenderPipeline,
    atom_pipeline: wgpu::RenderPipeline,
    atom_ghost_pipeline: wgpu::RenderPipeline,
    fg_atom_count: u32,
    fg_bond_count: u32,
    depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    depth_size: (u32, u32),
}

impl WorldRenderer3D {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat, width: u32, height: u32) -> Self {
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("atoms3d-uniforms"),
            size: std::mem::size_of::<Uniforms3D>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("atoms3d-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("atoms3d-bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("atoms3d-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader3d.wgsl").into()),
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("atoms3d-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let depth_format = wgpu::TextureFormat::Depth32Float;
        let depth_state = |write: bool| {
            Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: write,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            })
        };

        let cube_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cube3d-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_cube"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_cube"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: depth_state(false),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let floor_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("floor3d-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_floor"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_floor"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: depth_state(false),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let bond_layout_desc = [wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<BondInstance3D>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![
                0 => Float32x3,
                1 => Float32x3,
                2 => Float32,
                3 => Float32,
                4 => Float32x3,
            ],
        }];

        let bond_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("bond3d-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_bond3d"),
                buffers: &bond_layout_desc,
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_bond3d"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: depth_state(true),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let bond_ghost_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("bond3d-ghost-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_bond3d"),
                buffers: &bond_layout_desc,
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_bond3d"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: depth_state(false),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let atom_layout_desc = [wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<AtomInstance3D>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![
                0 => Float32x3,
                1 => Float32,
                2 => Float32,
                3 => Float32x3,
                4 => Float32,
            ],
        }];

        let atom_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("atom3d-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_atom3d"),
                buffers: &atom_layout_desc,
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_atom3d"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: depth_state(true),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let atom_ghost_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("atom3d-ghost-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_atom3d"),
                buffers: &atom_layout_desc,
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_atom3d"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: depth_state(false),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let atom_capacity = 256;
        let atom_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("atoms3d-instances"),
            size: (atom_capacity * std::mem::size_of::<AtomInstance3D>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bond_capacity = 512;
        let bond_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bonds3d-instances"),
            size: (bond_capacity * std::mem::size_of::<BondInstance3D>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (depth_tex, depth_view) = create_depth_texture(device, width, height);

        Self {
            uniform_buf,
            bind_group,
            atom_buf,
            atom_capacity,
            bond_buf,
            bond_capacity,
            cube_pipeline,
            floor_pipeline,
            bond_pipeline,
            bond_ghost_pipeline,
            atom_pipeline,
            atom_ghost_pipeline,
            fg_atom_count: 0,
            fg_bond_count: 0,
            depth_tex,
            depth_view,
            depth_size: (width.max(1), height.max(1)),
        }
    }

    pub fn ensure_depth_size(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let sz = (width.max(1), height.max(1));
        if self.depth_size != sz {
            let (tex, view) = create_depth_texture(device, sz.0, sz.1);
            self.depth_tex = tex;
            self.depth_view = view;
            self.depth_size = sz;
        }
    }

    pub fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniforms: &Uniforms3D,
        atoms: &[AtomInstance3D],
        bonds: &[BondInstance3D],
    ) {
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(uniforms));

        if atoms.len() > self.atom_capacity {
            self.atom_capacity = atoms.len().next_power_of_two();
            self.atom_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("atoms3d-instances"),
                size: (self.atom_capacity * std::mem::size_of::<AtomInstance3D>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if !atoms.is_empty() {
            queue.write_buffer(&self.atom_buf, 0, bytemuck::cast_slice(atoms));
        }
        self.fg_atom_count = atoms.iter().take_while(|a| a.selected >= -0.5).count() as u32;

        if bonds.len() > self.bond_capacity {
            self.bond_capacity = bonds.len().next_power_of_two();
            self.bond_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bonds3d-instances"),
                size: (self.bond_capacity * std::mem::size_of::<BondInstance3D>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if !bonds.is_empty() {
            queue.write_buffer(&self.bond_buf, 0, bytemuck::cast_slice(bonds));
        }
        self.fg_bond_count = bonds.iter().take_while(|b| b.order >= 0.0).count() as u32;
    }

    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        viewport: [u32; 4],
        atom_count: u32,
        bond_count: u32,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("world3d-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.004,
                        g: 0.006,
                        b: 0.011,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            occlusion_query_set: None,
            timestamp_writes: None,
        });

        let [vx, vy, vw, vh] = viewport;
        pass.set_viewport(vx as f32, vy as f32, vw.max(1) as f32, vh.max(1) as f32, 0.0, 1.0);
        pass.set_scissor_rect(vx, vy, vw.max(1), vh.max(1));
        pass.set_bind_group(0, &self.bind_group, &[]);

        // Floor grid + 12 cube edges behind/around molecules
        pass.set_pipeline(&self.floor_pipeline);
        pass.draw(0..12, 0..1);

        pass.set_pipeline(&self.cube_pipeline);
        pass.draw(0..24, 0..1);

        // 1. Opaque foreground/highlighted atoms & bonds first (exact 3D depth occlusion).
        let fg_atoms = self.fg_atom_count.min(atom_count);
        let fg_bonds = self.fg_bond_count.min(bond_count);
        if fg_atoms > 0 {
            pass.set_pipeline(&self.atom_pipeline);
            pass.set_vertex_buffer(0, self.atom_buf.slice(..));
            pass.draw(0..6, 0..fg_atoms);
        }
        if fg_bonds > 0 {
            pass.set_pipeline(&self.bond_pipeline);
            pass.set_vertex_buffer(0, self.bond_buf.slice(..));
            pass.draw(0..6, 0..fg_bonds);
        }

        // 2. Dimmed non-highlighted atoms & bonds as translucent grey glass (depth_write=false):
        //    occluded cleanly behind highlighted molecules, transparent when in front of them!
        if fg_atoms < atom_count {
            pass.set_pipeline(&self.atom_ghost_pipeline);
            pass.set_vertex_buffer(0, self.atom_buf.slice(..));
            pass.draw(0..6, fg_atoms..atom_count);
        }
        if fg_bonds < bond_count {
            pass.set_pipeline(&self.bond_ghost_pipeline);
            pass.set_vertex_buffer(0, self.bond_buf.slice(..));
            pass.draw(0..6, fg_bonds..bond_count);
        }
    }
}

pub fn fill_instances_3d(
    sim: &Simulation,
    census: &MoleculeCensus,
    ui_state: &UiState,
    atoms_out: &mut Vec<AtomInstance3D>,
    bonds_out: &mut Vec<BondInstance3D>,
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
        let visual_radius = (p.radius * 0.72) as f32;
        let is_sel = selected == Some(idx);
        let is_hl = is_hl_atom(idx);
        let sel_flag = match (is_sel, is_hl, hl_active) {
            (true, true, _) => 3.0,
            (false, true, _) => 2.0,
            (true, false, _) => 1.0,
            (false, false, true) => -1.0,
            (false, false, false) => 0.0,
        };

        atoms_out.push(AtomInstance3D {
            pos: [p.pos.x as f32, p.pos.y as f32, p.pos.z as f32],
            radius: visual_radius,
            selected: sel_flag,
            color,
            charge_norm: (p.charge as f32 * 2.0).clamp(-1.0, 1.0),
        });
    }
    // Partition so opaque foreground/highlighted atoms come first and dimmed ghosts follow.
    atoms_out.sort_by_key(|a| a.selected < -0.5);

    if ui_state.show_bonds {
        let lx = sim.config.box_size[0];
        let ly = sim.config.box_size[1];
        let lz = sim.config.box_size[2];
        for b in &sim.bonds {
            if b.order < 0.22 {
                continue;
            }
            let pa = sim.particles[b.j].pos;
            let pb = sim.particles[b.i].pos;
            if (pa.x - pb.x).abs() > 0.5 * lx
                || (pa.y - pb.y).abs() > 0.5 * ly
                || (pa.z - pb.z).abs() > 0.5 * lz
            {
                continue;
            }
            let bond_hl = is_hl_atom(b.i) && is_hl_atom(b.j);
            let chi_a = sim.config.species[sim.particles[b.j].species_idx].electronegativity;
            let chi_b = sim.config.species[sim.particles[b.i].species_idx].electronegativity;
            let polar = ((chi_a - chi_b).abs() / 0.7).clamp(0.0, 1.0) as f32;
            let (color, width, order_out) = if bond_hl {
                // Keep natural chemical bond color, crisp and bright (no neon cyan smear).
                (
                    [
                        (0.56 + 0.28 * polar).min(1.0),
                        (0.64 + 0.12 * polar).min(1.0),
                        (0.74 - 0.12 * polar).clamp(0.0, 1.0),
                    ],
                    (0.062 + 0.080 * b.order) as f32,
                    b.order as f32,
                )
            } else if hl_active {
                // Negative order encodes translucent ghost bond for depth_write=false pass.
                ([0.42, 0.46, 0.52], (0.045 + 0.055 * b.order) as f32, -(b.order as f32))
            } else {
                (
                    [0.42 + 0.24 * polar, 0.48 + 0.08 * polar, 0.56 - 0.16 * polar],
                    (0.055 + 0.075 * b.order) as f32,
                    b.order as f32,
                )
            };
            if b.multiplicity >= 2 {
                // Draw double bonds as crisp twin parallel sticks!
                let dir = [pb.x - pa.x, pb.y - pa.y, pb.z - pa.z];
                let perp_raw = if dir[1].abs() < 0.8 * dir[0].hypot(dir[2]).max(1e-6) {
                    [-dir[2], 0.0, dir[0]]
                } else {
                    [dir[1], -dir[0], 0.0]
                };
                let plen = (perp_raw[0] * perp_raw[0] + perp_raw[1] * perp_raw[1] + perp_raw[2] * perp_raw[2])
                    .sqrt()
                    .max(1e-6);
                let off = 0.085;
                let ox = (perp_raw[0] / plen * off) as f32;
                let oy = (perp_raw[1] / plen * off) as f32;
                let oz = (perp_raw[2] / plen * off) as f32;
                for sign in [-1.0_f32, 1.0_f32] {
                    bonds_out.push(BondInstance3D {
                        a: [pa.x as f32 + ox * sign, pa.y as f32 + oy * sign, pa.z as f32 + oz * sign],
                        b: [pb.x as f32 + ox * sign, pb.y as f32 + oy * sign, pb.z as f32 + oz * sign],
                        width: width * 0.68,
                        order: order_out,
                        color,
                    });
                }
            } else {
                bonds_out.push(BondInstance3D {
                    a: [pa.x as f32, pa.y as f32, pa.z as f32],
                    b: [pb.x as f32, pb.y as f32, pb.z as f32],
                    width,
                    order: order_out,
                    color,
                });
            }
        }
        // Partition so opaque foreground/highlighted bonds come first and dimmed ghosts follow.
        bonds_out.sort_by_key(|b| b.order < 0.0);
    }
}

fn create_depth_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("atoms3d-depth"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
    [v[0] / len, v[1] / len, v[2] / len]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn view_matrix(eye: [f32; 3], right: [f32; 3], up: [f32; 3], fwd: [f32; 3]) -> [[f32; 4]; 4] {
    let z = [-fwd[0], -fwd[1], -fwd[2]];
    [
        [right[0], up[0], z[0], 0.0],
        [right[1], up[1], z[1], 0.0],
        [right[2], up[2], z[2], 0.0],
        [-dot3(right, eye), -dot3(up, eye), -dot3(z, eye), 1.0],
    ]
}

fn perspective_wgpu(fov_y: f32, aspect: f32, near: f32, far: f32) -> [[f32; 4]; 4] {
    let f = 1.0 / (0.5 * fov_y).tan();
    let nf = near - far;
    [
        [f / aspect, 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, far / nf, -1.0],
        [0.0, 0.0, (far * near) / nf, 0.0],
    ]
}

fn mul4(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] = a[0][r] * b[c][0]
                + a[1][r] * b[c][1]
                + a[2][r] * b[c][2]
                + a[3][r] * b[c][3];
        }
    }
    out
}
