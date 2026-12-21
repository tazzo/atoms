struct Uniforms3D {
    view_proj: mat4x4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    cam_pos: vec4<f32>,
    box_size: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u: Uniforms3D;

// ---------- 3D Wireframe Cube (12 edges = 24 vertices) ----------

fn cube_corner(idx: u32) -> vec3<f32> {
    let x = f32(idx & 1u) * u.box_size.x;
    let y = f32((idx >> 1u) & 1u) * u.box_size.y;
    let z = f32((idx >> 2u) & 1u) * u.box_size.z;
    return vec3<f32>(x, y, z);
}

struct LineOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) depth_fade: f32,
};

@vertex
fn vs_cube(@builtin(vertex_index) vid: u32) -> LineOut {
    var edges = array<u32, 24>(
        // Bottom face (y=0)
        0u, 1u,  1u, 5u,  5u, 4u,  4u, 0u,
        // Top face (y=Ly)
        2u, 3u,  3u, 7u,  7u, 6u,  6u, 2u,
        // Vertical pillars
        0u, 2u,  1u, 3u,  4u, 6u,  5u, 7u,
    );
    let world = cube_corner(edges[vid]);
    let dist = length(world - u.cam_pos.xyz);
    let max_d = max(u.box_size.x * 3.0, 1.0);

    var out: LineOut;
    out.clip_pos = u.view_proj * vec4<f32>(world, 1.0);
    out.depth_fade = clamp(1.15 - dist / max_d, 0.35, 1.0);
    return out;
}

@fragment
fn fs_cube(in: LineOut) -> @location(0) vec4<f32> {
    return vec4<f32>(0.38, 0.50, 0.68, 0.72 * in.depth_fade);
}

// ---------- Subtle bottom floor grid (y = 0) for instant 3D depth reading ----------

@vertex
fn vs_floor(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    // 5 lines along X and 5 lines along Z (skipping outer edges drawn by vs_cube)
    let line_idx = vid / 2u;
    let end = f32(vid & 1u);
    let lx = u.box_size.x;
    let lz = u.box_size.z;
    var world = vec3<f32>(0.0, 0.0, 0.0);
    if (line_idx < 3u) {
        let t = f32(line_idx + 1u) * 0.25;
        world = vec3<f32>(t * lx, 0.0, end * lz);
    } else {
        let t = f32(line_idx - 2u) * 0.25;
        world = vec3<f32>(end * lx, 0.0, t * lz);
    }
    return u.view_proj * vec4<f32>(world, 1.0);
}

@fragment
fn fs_floor() -> @location(0) vec4<f32> {
    return vec4<f32>(0.18, 0.25, 0.36, 0.38);
}

// ---------- 3D Bond Sticks (camera-facing cylindrical quads) ----------

struct BondInstance3D {
    @location(0) a: vec3<f32>,
    @location(1) b: vec3<f32>,
    @location(2) width: f32,
    @location(3) order: f32,
    @location(4) color: vec3<f32>,
};

struct BondOut3D {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec3<f32>,
    @location(1) alpha: f32,
    @location(2) v_edge: f32,
    @location(3) depth_fade: f32,
};

@vertex
fn vs_bond3d(@builtin(vertex_index) vid: u32, inst: BondInstance3D) -> BondOut3D {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0,  1.0),
        vec2<f32>(0.0, -1.0),
        vec2<f32>(1.0,  1.0),
        vec2<f32>(0.0,  1.0),
    );
    let c = corners[vid];
    let base = mix(inst.a, inst.b, c.x);
    let axis = inst.b - inst.a;
    let to_cam = u.cam_pos.xyz - base;
    var side = cross(axis, to_cam);
    let slen = length(side);
    if (slen < 0.0001) {
        side = u.cam_right.xyz;
    } else {
        side = side / slen;
    }
    let world = base + side * (c.y * inst.width);
    let dist = length(u.cam_pos.xyz - world);
    let max_d = max(u.box_size.x * 3.0, 1.0);

    var out: BondOut3D;
    out.clip_pos = u.view_proj * vec4<f32>(world, 1.0);
    out.color = inst.color;
    let is_dim_bond = inst.order < 0.0;
    let eff_order = abs(inst.order);
    out.alpha = select(0.50 + 0.50 * clamp(eff_order, 0.0, 1.0), 0.14, is_dim_bond);
    out.v_edge = c.y;
    out.depth_fade = select(clamp(1.15 - 0.55 * (dist / max_d), 0.55, 1.0), 0.90, is_dim_bond);
    return out;
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

@fragment
fn fs_bond3d(in: BondOut3D) -> @location(0) vec4<f32> {
    let e = abs(in.v_edge);
    if (e > 1.0) {
        discard;
    }
    let cyl = sqrt(max(0.0, 1.0 - e * e));
    let shade = 0.45 + 0.55 * cyl;
    let soft = 1.0 - smoothstep(0.70, 1.0, e);
    let base_col = srgb_to_linear(in.color);
    return vec4<f32>(base_col * shade * in.depth_fade, in.alpha * soft);
}

// ---------- 3D Shaded Spheres (impostor billboards + exact frag depth) ----------

struct AtomInstance3D {
    @location(0) pos: vec3<f32>,
    @location(1) radius: f32,
    @location(2) selected: f32,
    @location(3) color: vec3<f32>,
    @location(4) charge_norm: f32,
};

struct AtomOut3D {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) world_center: vec3<f32>,
    @location(2) radius: f32,
    @location(3) color: vec3<f32>,
    @location(4) selected: f32,
    @location(5) charge_norm: f32,
};

struct FragOut3D {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@vertex
fn vs_atom3d(@builtin(vertex_index) vid: u32, inst: AtomInstance3D) -> AtomOut3D {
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
    // NOT for molecule formula highlight (2.0) — keep highlighted molecules crisp & halo-free.
    let is_inspector = (inst.selected > 0.5 && inst.selected < 1.5) || inst.selected >= 2.5;
    let expand = select(1.06, 1.48, is_inspector);
    let r_quad = inst.radius * expand;
    let world = inst.pos + (u.cam_right.xyz * local.x + u.cam_up.xyz * local.y) * r_quad;

    var out: AtomOut3D;
    out.clip_pos = u.view_proj * vec4<f32>(world, 1.0);
    out.local = local * expand;
    out.world_center = inst.pos;
    out.radius = inst.radius;
    out.color = inst.color;
    out.selected = inst.selected;
    out.charge_norm = inst.charge_norm;
    return out;
}

@fragment
fn fs_atom3d(in: AtomOut3D) -> FragOut3D {
    let d = length(in.local);
    var out: FragOut3D;

    // Thin gold ring ONLY for the single atom open in the Inspector (no halo on formula highlight).
    let is_inspector = (in.selected > 0.5 && in.selected < 1.5) || in.selected >= 2.5;
    if (is_inspector && d > 1.02) {
        let ring = 1.0 - smoothstep(0.0, 0.12, abs(d - 1.28));
        if (ring <= 0.01) {
            discard;
        }
        out.color = vec4<f32>(1.0, 0.90, 0.35, ring * 0.92);
        out.depth = in.clip_pos.z;
        return out;
    }

    if (d > 1.0) {
        discard;
    }

    // Exact sphere surface point in world space -> accurate depth occlusion & lighting!
    let z_local = sqrt(max(0.0, 1.0 - d * d));
    let view_fwd = normalize(u.cam_pos.xyz - in.world_center);
    let n_world = normalize(u.cam_right.xyz * in.local.x + u.cam_up.xyz * in.local.y + view_fwd * z_local);
    let surf_world = in.world_center + n_world * in.radius;
    let surf_clip = u.view_proj * vec4<f32>(surf_world, 1.0);
    out.depth = surf_clip.z / surf_clip.w;

    let is_hl = in.selected >= 1.5;
    let is_dim = in.selected < -0.5;

    // Key light from camera upper-left + soft fill + rim
    let light_dir = normalize(u.cam_up.xyz * 0.65 - u.cam_right.xyz * 0.45 + view_fwd * 0.72);
    let ndl = max(0.0, dot(n_world, light_dir));
    let diffuse = select(0.20 + 0.80 * ndl, 0.34 + 0.78 * ndl, is_hl);
    let half_v = normalize(light_dir + view_fwd);
    let spec = pow(max(0.0, dot(n_world, half_v)), 28.0) * 0.38;

    // Subtle distance atmospheric fade for crisp 3D depth perception
    let dist = length(u.cam_pos.xyz - in.world_center);
    let max_d = max(u.box_size.x * 3.0, 1.0);
    let depth_fade = select(clamp(1.12 - 0.34 * (dist / max_d), 0.72, 1.0), 1.14, is_hl);

    // Subtle charge rim tint (disabled on dimmed ghost atoms so they stay clean cool grey)
    let q = clamp(in.charge_norm, -1.0, 1.0);
    let rim_mask = smoothstep(0.62, 0.98, d) * abs(q);
    let q_color = srgb_to_linear(select(vec3<f32>(0.25, 0.65, 1.0), vec3<f32>(1.0, 0.42, 0.28), q > 0.0));

    let base_col = srgb_to_linear(in.color);
    let spec_mul = select(select(1.0, 1.35, is_hl), 0.14, is_dim);
    let shaded = (base_col * diffuse + vec3<f32>(spec * spec_mul)) * depth_fade;
    var rgb = mix(shaded, q_color, rim_mask * select(0.38, 0.0, is_dim));
    var out_alpha = 1.0;
    if (is_dim) {
        // Desaturated translucent grey glass so highlighted molecules behind stay sharp & readable.
        let luma = dot(base_col, vec3<f32>(0.299, 0.587, 0.114));
        let ghost_base = mix(base_col, vec3<f32>(luma * 0.75 + 0.10, luma * 0.78 + 0.11, luma * 0.85 + 0.13), 0.84);
        rgb = ghost_base * (0.38 + 0.55 * ndl) + vec3<f32>(spec * 0.18);
        out_alpha = 0.22;
    }
    out.color = vec4<f32>(rgb, out_alpha);
    return out;
}
