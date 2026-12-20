struct Uniforms {
    scale: vec2<f32>,
    box_size: vec2<f32>,
    radius: f32,
    _pad: f32,
};

@group(0) @binding(0)
var<uniform> u: Uniforms;

struct AtomInstance {
    @location(0) pos: vec2<f32>,
    @location(1) speed_norm: f32,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) speed_norm: f32,
};

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    inst: AtomInstance,
) -> VertexOut {
    // Full quad around atom center (-1..1)
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let local = corners[vid];
    let world = inst.pos + local * u.radius;
    let centered = (world - 0.5 * u.box_size) * u.scale;

    var out: VertexOut;
    out.clip_pos = vec4<f32>(centered, 0.0, 1.0);
    out.local = local;
    out.speed_norm = inst.speed_norm;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let d = length(in.local);
    if (d > 1.0) {
        discard;
    }

    // Smooth anti-aliased edge
    let alpha = 1.0 - smoothstep(0.86, 1.0, d);

    // Subtle color ramp from cool cyan-blue (slow) to warm amber-coral (fast)
    let t = clamp(in.speed_norm, 0.0, 1.0);
    let slow = vec3<f32>(0.24, 0.62, 0.96);
    let mid  = vec3<f32>(0.98, 0.80, 0.30);
    let fast = vec3<f32>(0.95, 0.34, 0.28);
    let base = mix(mix(slow, mid, smoothstep(0.0, 0.55, t)), fast, smoothstep(0.45, 1.0, t));

    // Soft sphere shading highlight
    let z = sqrt(max(0.0, 1.0 - d * d));
    let n = vec3<f32>(in.local.x, in.local.y, z);
    let light = normalize(vec3<f32>(-0.35, 0.45, 0.82));
    let diffuse = 0.45 + 0.55 * max(0.0, dot(n, light));
    let rim = pow(1.0 - z, 2.5) * 0.18;

    return vec4<f32>(base * diffuse + vec3<f32>(rim), alpha);
}

// Box outline shader (draws the simulation container boundary)
@vertex
fn vs_box(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let half = 0.5 * u.box_size;
    var pts = array<vec2<f32>, 5>(
        vec2<f32>(-half.x, -half.y),
        vec2<f32>( half.x, -half.y),
        vec2<f32>( half.x,  half.y),
        vec2<f32>(-half.x,  half.y),
        vec2<f32>(-half.x, -half.y),
    );
    return vec4<f32>(pts[vid] * u.scale, 0.0, 1.0);
}

@fragment
fn fs_box() -> @location(0) vec4<f32> {
    return vec4<f32>(0.32, 0.38, 0.46, 1.0);
}
