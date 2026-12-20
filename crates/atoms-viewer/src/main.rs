use std::env;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use atoms_core::{BoundaryMode, SimConfig, Simulation};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    scale: [f32; 2],
    box_size: [f32; 2],
    radius: f32,
    _pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AtomInstance {
    pos: [f32; 2],
    speed_norm: f32,
}

struct GpuState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    instance_buf: wgpu::Buffer,
    atom_pipeline: wgpu::RenderPipeline,
    box_pipeline: wgpu::RenderPipeline,
}

struct App {
    sim: Simulation,
    sim_steps_per_frame: u64,
    paused: bool,
    instances: Vec<AtomInstance>,
    gpu: Option<GpuState>,
    last_title_update: Instant,
}

impl App {
    fn new(sim: Simulation, steps_per_frame: u64) -> Self {
        let count = sim.particles.len();
        Self {
            sim,
            sim_steps_per_frame: steps_per_frame,
            paused: false,
            instances: Vec::with_capacity(count),
            gpu: None,
            last_title_update: Instant::now(),
        }
    }

    fn compute_uniforms(&self, width: u32, height: u32) -> Uniforms {
        let lx = self.sim.config.box_size[0] as f32;
        let ly = self.sim.config.box_size[1] as f32;
        let aspect = width.max(1) as f32 / height.max(1) as f32;
        let pad = 1.12_f32;
        let half_w = 0.5 * lx * pad;
        let half_h = 0.5 * ly * pad;
        let world_aspect = half_w / half_h;
        let (sx, sy) = if aspect >= world_aspect {
            (1.0 / (half_h * aspect), 1.0 / half_h)
        } else {
            (1.0 / half_w, aspect / half_w)
        };
        let visual_radius = (0.35 * self.sim.config.repulsion.cutoff as f32).max(0.2);

        Uniforms {
            scale: [sx, sy],
            box_size: [lx, ly],
            radius: visual_radius,
            _pad: 0.0,
        }
    }

    fn refresh_instances(&mut self) {
        self.instances.clear();
        let ref_speed = (self.sim.config.initial_speed.max(0.5) * 2.0) as f32;
        for p in &self.sim.particles {
            let speed = p.vel.norm() as f32;
            self.instances.push(AtomInstance {
                pos: [p.pos.x as f32, p.pos.y as f32],
                speed_norm: (speed / ref_speed).clamp(0.0, 1.0),
            });
        }
    }

    fn render(&mut self) {
        if !self.paused {
            self.sim.step_n(self.sim_steps_per_frame);
        }
        self.refresh_instances();

        let Some(gpu) = self.gpu.as_ref() else {
            return;
        };

        gpu.queue
            .write_buffer(&gpu.instance_buf, 0, bytemuck::cast_slice(&self.instances));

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

        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("atoms-frame"),
            });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("atoms-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.045,
                            g: 0.055,
                            b: 0.075,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });

            pass.set_bind_group(0, &gpu.bind_group, &[]);

            pass.set_pipeline(&gpu.box_pipeline);
            pass.draw(0..5, 0..1);

            pass.set_pipeline(&gpu.atom_pipeline);
            pass.set_vertex_buffer(0, gpu.instance_buf.slice(..));
            pass.draw(0..6, 0..self.instances.len() as u32);
        }

        gpu.queue.submit(std::iter::once(encoder.finish()));
        output.present();

        if self.last_title_update.elapsed().as_millis() >= 250 {
            let d = self.sim.diagnostics();
            let state = if self.paused { "PAUSED" } else { "RUN" };
            let title = format!(
                "atoms [{state}] | N={} | step={} | E={:.4} (dE/E0={:+.2e}) | |dP|={:.2e} | Space/R/Esc",
                self.sim.particles.len(),
                d.step,
                d.total_energy,
                d.energy_drift_rel,
                d.momentum_drift
            );
            gpu.window.set_title(&title);
            self.last_title_update = Instant::now();
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }

        let attrs = Window::default_attributes()
            .with_title("atoms — Prototype 1 (2D repulsion)")
            .with_inner_size(LogicalSize::new(900.0, 900.0));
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
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let uniforms = self.compute_uniforms(config.width, config.height);
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("atoms-uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });

        self.refresh_instances();
        let instance_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("atoms-instances"),
            contents: bytemuck::cast_slice(&self.instances),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("atoms-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("atoms-pipeline-layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let atom_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("atoms-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<AtomInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32],
                }],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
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

        let box_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("atoms-box-pipeline"),
            layout: Some(&pipeline_layout),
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
                    blend: Some(wgpu::BlendState::REPLACE),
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

        self.gpu = Some(GpuState {
            window,
            surface,
            device,
            queue,
            config,
            uniform_buf,
            bind_group,
            instance_buf,
            atom_pipeline,
            box_pipeline,
        });
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } => match code {
                KeyCode::Escape => event_loop.exit(),
                KeyCode::Space => self.paused = !self.paused,
                KeyCode::KeyR => self.sim.reset(),
                _ => {}
            },
            WindowEvent::Resized(size) => {
                if size.width > 0 && size.height > 0 {
                    let uniforms = self.compute_uniforms(size.width, size.height);
                    if let Some(gpu) = self.gpu.as_mut() {
                        gpu.config.width = size.width;
                        gpu.config.height = size.height;
                        gpu.surface.configure(&gpu.device, &gpu.config);
                        gpu.queue
                            .write_buffer(&gpu.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                self.render();
                if let Some(gpu) = self.gpu.as_ref() {
                    gpu.window.request_redraw();
                }
            }
            _ => {}
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut config_path: Option<PathBuf> = None;
    let mut periodic_override = false;
    let mut count_override: Option<usize> = None;
    let mut steps_per_frame: u64 = 4;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--config" => config_path = Some(PathBuf::from(args.next().ok_or("missing --config value")?)),
            "--periodic" => periodic_override = true,
            "--count" => count_override = Some(args.next().ok_or("missing --count value")?.parse()?),
            "--steps-per-frame" => {
                steps_per_frame = args
                    .next()
                    .ok_or("missing --steps-per-frame value")?
                    .parse()?
            }
            "-h" | "--help" => {
                println!(
                    "Usage: atoms-viewer [--config path] [--periodic] [--count N] [--steps-per-frame K]"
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
    if cfg.dimension != 2 {
        return Err("atoms-viewer Prototype 1 currently renders 2D simulations (dimension = 2)".into());
    }
    if periodic_override {
        cfg.boundary = BoundaryMode::Periodic;
    }
    if let Some(c) = count_override {
        cfg.particle_count = c;
    }

    let sim = Simulation::new(cfg)?;
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::new(sim, steps_per_frame.max(1));
    event_loop.run_app(&mut app)?;
    Ok(())
}
