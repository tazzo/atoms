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
    let is_dim_bond = inst.order < 0.0;
    let eff_order = abs(inst.order);
    out.alpha = select(0.45 + 0.55 * clamp(eff_order, 0.0, 1.0), 0.16, is_dim_bond);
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
    // Only expand quad for single-atom Inspector selection ring (1.0 or 3.0),
    // NOT for molecule formula highlight (2.0).
    let is_inspector = (inst.selected > 0.5 && inst.selected < 1.5) || inst.selected >= 2.5;
    let quad_scale = inst.radius * (1.0 + select(0.18, 0.48, is_inspector));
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

    // Thin gold ring ONLY for the single atom open in the Inspector.
    let is_inspector = (in.selected > 0.5 && in.selected < 1.5) || in.selected >= 2.5;
    if (is_inspector && d > 1.03) {
        let ring = 1.0 - smoothstep(0.0, 0.14, abs(d - 1.28));
        if (ring <= 0.01) {
            discard;
        }
        return vec4<f32>(1.0, 0.90, 0.35, ring * 0.92);
    }

    if (d > 1.0) {
        discard;
    }

    let alpha = 1.0 - smoothstep(0.84, 1.0, d);

    let is_dim = in.selected < -0.5;
    let is_hl = in.selected >= 1.5;

    // Soft sphere lighting
    let z = sqrt(max(0.0, 1.0 - d * d));
    let n = vec3<f32>(in.local.x, in.local.y, z);
    let light = normalize(vec3<f32>(-0.35, 0.45, 0.82));
    let ndl = max(0.0, dot(n, light));
    let diffuse = select(0.44 + 0.56 * ndl, 0.58 + 0.58 * ndl, is_hl);
    let spec = pow(max(0.0, dot(n, normalize(vec3<f32>(-0.25, 0.35, 0.90)))), 18.0) * 0.28;

    // Subtle colored rim encoding partial charge (+ warm / - cool)
    let q = clamp(in.charge_norm, -1.0, 1.0);
    let rim_mask = smoothstep(0.62, 0.98, d) * abs(q);
    let q_color = select(vec3<f32>(0.25, 0.65, 1.0), vec3<f32>(1.0, 0.42, 0.28), q > 0.0);

    let shaded = in.color * diffuse + vec3<f32>(spec * select(1.0, 1.30, is_hl));
    var final_rgb = mix(shaded, q_color, rim_mask * select(0.55, 0.0, is_dim));
    var out_alpha = alpha;
    if (is_dim) {
        let luma = dot(in.color, vec3<f32>(0.299, 0.587, 0.114));
        let ghost = mix(in.color, vec3<f32>(luma * 0.72 + 0.20, luma * 0.75 + 0.21, luma * 0.82 + 0.24), 0.82);
        final_rgb = ghost * (0.55 + 0.45 * ndl);
        out_alpha = alpha * 0.24;
    }
    return vec4<f32>(final_rgb, out_alpha);
}
