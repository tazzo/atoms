struct Uniforms {
    // Converts centered world coordinates into NDC (-1..1)
    scale: vec2<f32>,
    // Camera center in world coordinates
    camera: vec2<f32>,
    // Simulation box dimensions
    box_size: vec2<f32>,
    _pad: vec2<f32>,
};

@group(0) @binding(0)
var<uniform> u: Uniforms;

fn world_to_clip(w: vec2<f32>) -> vec4<f32> {
    let ndc = (w - u.camera) * u.scale;
    return vec4<f32>(ndc, 0.0, 1.0);
}

// ---------- Simulation box outline ----------

@vertex
fn vs_box(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    var pts = array<vec2<f32>, 5>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(u.box_size.x, 0.0),
        vec2<f32>(u.box_size.x, u.box_size.y),
        vec2<f32>(0.0, u.box_size.y),
        vec2<f32>(0.0, 0.0),
    );
    return world_to_clip(pts[vid]);
}

@fragment
fn fs_box() -> @location(0) vec4<f32> {
    return vec4<f32>(0.30, 0.37, 0.48, 0.85);
}

// ---------- Bond sticks (instanced quads) ----------

struct BondInstance {
    @location(0) a: vec2<f32>,
    @location(1) b: vec2<f32>,
    @location(2) width: f32,
    @location(3) order: f32,
    @location(4) color: vec3<f32>,
};

struct BondOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec3<f32>,
    @location(1) alpha: f32,
    @location(2) v_edge: f32,
};

@vertex
fn vs_bond(@builtin(vertex_index) vid: u32, inst: BondInstance) -> BondOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0,  1.0),
        vec2<f32>(0.0, -1.0),
        vec2<f32>(1.0,  1.0),
        vec2<f32>(0.0,  1.0),
    );
    let c = corners[vid];
    let dir = inst.b - inst.a;
    let len = max(length(dir), 0.0001);
    let n = vec2<f32>(-dir.y, dir.x) / len;
    let world = mix(inst.a, inst.b, c.x) + n * (c.y * inst.width);

    var out: BondOut;
    out.clip_pos = world_to_clip(world);
    out.color = inst.color;
    out.alpha = (0.45 + 0.55 * clamp(inst.order, 0.0, 1.0));
    // Pass SIGNED v_edge so the GPU interpolates through 0.0 at the stick centerline!
    out.v_edge = c.y;
    return out;
}

@fragment
fn fs_bond(in: BondOut) -> @location(0) vec4<f32> {
    let soft = 1.0 - smoothstep(0.35, 1.0, abs(in.v_edge));
    return vec4<f32>(in.color, in.alpha * soft);
}

// ---------- Atoms (instanced shaded discs + selection ring) ----------

struct AtomInstance {
    @location(0) pos: vec2<f32>,
    @location(1) radius: f32,
    @location(2) selected: f32,
    @location(3) color: vec3<f32>,
    @location(4) charge_norm: f32,
};

struct AtomOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) color: vec3<f32>,
    @location(2) selected: f32,
    @location(3) charge_norm: f32,
};

@vertex
fn vs_atom(@builtin(vertex_index) vid: u32, inst: AtomInstance) -> AtomOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let local = corners[vid];
    // Expand quad slightly so selection halo / glow fits cleanly.
    let quad_scale = inst.radius * (1.0 + select(0.18, 0.85, inst.selected > 0.5));
    let world = inst.pos + local * quad_scale;

    var out: AtomOut;
    out.clip_pos = world_to_clip(world);
    out.local = local * (quad_scale / max(inst.radius, 0.001));
    out.color = inst.color;
    out.selected = inst.selected;
    out.charge_norm = inst.charge_norm;
    return out;
}

@fragment
fn fs_atom(in: AtomOut) -> @location(0) vec4<f32> {
    let d = length(in.local);

    // Selection ring (1.0 = gold inspector) and/or molecule highlight halo (>= 1.5 = cyan beacon)
    if (in.selected > 0.5 && d > 1.03) {
        if (in.selected >= 1.5) {
            let core_ring = 1.0 - smoothstep(0.0, 0.17, abs(d - 1.38));
            let soft_glow = (1.0 - smoothstep(1.03, 1.82, d)) * 0.42;
            let a = max(core_ring * 0.96, soft_glow);
            if (a <= 0.01) {
                discard;
            }
            let halo_col = select(
                vec3<f32>(0.08, 0.88, 1.0),
                vec3<f32>(1.0, 0.84, 0.20),
                in.selected >= 2.5,
            );
            return vec4<f32>(halo_col, a);
        }
        let ring = 1.0 - smoothstep(0.0, 0.16, abs(d - 1.32));
        if (ring <= 0.01) {
            discard;
        }
        return vec4<f32>(1.0, 0.90, 0.35, ring * 0.95);
    }

    if (d > 1.0) {
        discard;
    }

    let alpha = 1.0 - smoothstep(0.84, 1.0, d);

    // Soft sphere lighting
    let z = sqrt(max(0.0, 1.0 - d * d));
    let n = vec3<f32>(in.local.x, in.local.y, z);
    let light = normalize(vec3<f32>(-0.35, 0.45, 0.82));
    let diffuse = 0.44 + 0.56 * max(0.0, dot(n, light));
    let spec = pow(max(0.0, dot(n, normalize(vec3<f32>(-0.25, 0.35, 0.90)))), 18.0) * 0.28;

    // Subtle colored rim encoding partial charge (+ warm / - cool)
    let q = clamp(in.charge_norm, -1.0, 1.0);
    let rim_mask = smoothstep(0.62, 0.98, d) * abs(q);
    let q_color = select(vec3<f32>(0.25, 0.65, 1.0), vec3<f32>(1.0, 0.42, 0.28), q > 0.0);

    let is_dim = in.selected < -0.5;
    let is_hl = in.selected >= 1.5;
    let shaded = in.color * diffuse + vec3<f32>(spec * select(1.0, 0.12, is_dim));
    var final_rgb = mix(shaded, q_color, rim_mask * select(0.55, 0.12, is_dim));
    var out_alpha = alpha;
    if (is_dim) {
        final_rgb = final_rgb * 0.24;
        out_alpha = alpha * 0.42;
    } else if (is_hl) {
        let cyan_rim = smoothstep(0.68, 1.0, d);
        final_rgb = mix(final_rgb, vec3<f32>(0.15, 0.94, 1.0), cyan_rim * 0.42);
    }
    return vec4<f32>(final_rgb, out_alpha);
}
