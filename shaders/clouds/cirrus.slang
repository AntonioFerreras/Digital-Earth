// The upper ice layer lives in a spherical shell above the voxel cascades.
// Coordinates in the layer are kilometres along and across the upper wind.
module cirrus;

import atmosphere.media;
import atmosphere.phase;
import atmosphere.solar_disk;
import clouds.air;
import clouds.bench_frame;
import clouds.brick_map;
import clouds.sphere_pool;
import clouds.sphere_billows;
import common.constants;
import common.geometry;
import common.rng;
import common.sampling;
import shared.bindings;

Texture3D<float2> wisp_noise;

// CloudBench.Cirrus in scene.zig. Zero leaves the lower clouds alone.
static const uint MIXED = 1;
static const uint FIBRATUS = 2;
static const uint UNCINUS = 3;
static const uint SPISSATUS = 4;
static const uint FLOCCUS = 5;
static const uint CASTELLANUS = 6;
static const uint RADIATUS = 7;
static const uint VERTEBRATUS = 8;
static const uint INTORTUS = 9;
static const uint DUPLICATUS = 10;

// The two periodic, zero-mean channels already used for the cumulus edges.
float2 ice_noise(float3 p)
{
    return wisp_noise.SampleLevel(linear_clamp, (frac(p) * 128.0 + 0.5) / 129.0, 0.0);
}

// Smooth value noise for the much larger scales of the wind and humidity.
float field(float2 p)
{
    float2 f = frac(p);
    f = f * f * (3.0 - 2.0 * f);
    uint2 i = uint2(int2(floor(p)));
    uint base = i.x * 0x8da6b343u + i.y * 0xd8163841u;
    uint4 h = base + uint4(0u, 0x8da6b343u, 0xd8163841u, 0x65bceb84u);
    h = (h ^ (h >> 16)) * 0x7feb352du;
    h = (h ^ (h >> 15)) * 0x846ca68bu;
    float4 v = float4(h >> 8) / 16777216.0;
    return lerp(lerp(v.x, v.y, f.x), lerp(v.z, v.w, f.x), f.y);
}

float weather(float2 p, float seed)
{
    return field(float2(0.83 * p.x + 0.56 * p.y, -0.56 * p.x + 0.83 * p.y) + seed);
}

// Cut obliquely across the periodic volume. Following a single texture
// axis would repeat the same small fibres across a whole bank.
float2 silk(float2 uv, float z)
{
    return ice_noise(float3(0.8 * uv.x + 0.6 * uv.y, 0.48 * uv.x - 0.64 * uv.y + 0.6 * z,
                            0.36 * uv.x - 0.48 * uv.y - 0.8 * z));
}

// Each generating cell sheds a fine trail. Its near-vertical first part
// bends into the upper wind as the falling crystals get older.
float hooks(float2 q, float h, float2 fluff)
{
    float ice = 0.0;
    // Stagger the sources downwind on each lane. Evaluate the previous
    // source too, so long trails can run through the next one's head.
    float y = q.y / 2.7;
    float shear = weather(q / 15, 71.5);
    for (int j = 0; j < 2; ++j)
    {
        int row = int(floor(y)) - j;
        float phase = hash_unit(pcg4d(uint4(uint(row), 0, 62, 7)).z);
        float x = q.x / 8.4 + phase;
        for (int i = 0; i < 2; ++i)
        {
            int col = int(floor(x)) - i;
            float4 r = float4(pcg4d(uint4(uint(col), uint(row), 7, 84)) >> 8) / 16777216.0;
            float2 p = float2((x - col) * 8.4, (y - row) * 2.7) - float2(1.4 + r.x * 5.6, 0.95 + r.y * 1.32);
            float strength = smoothstep(0.04, 0.55, r.w);
            float reach = 2.7 + 6.0 * r.z;
            float t = saturate((p.x + 0.40) / reach);
            float fall = sqrt(t * (0.6 + 0.4 * t));
            float bend = (0.22 + 1.68 * shear) * (0.90 + 0.62 * (1.0 - r.y));
            float curve = bend * (1.0 - exp(-4.4 * t)) + (r.x - 0.5) * (1.6 * t * t - 0.25 * t);
            float across = p.y - curve;
            float thickness = (0.32 + 0.27 * r.w) * (1.28 + 1.36 * fall);
            float z = h - (0.78 - 0.60 * fall);
            // Cull before the detailed samples. The fade at lane
            // edges also bounds the support of the two-row search.
            if (strength == 0.0 || p.x < -1.4 || p.x >= reach || abs(across) > 2.0) continue;
            // The falloff below gives the trail compact support. The
            // head still contributes outside it and needs no fibre reads.
            float trail = 0.0;
            if (abs(z) < 0.27 && p.x > -0.62)
            {
                float2 fibre = silk(float2(p.x / 6.3, (across + 0.51 * z) / 0.92), 0.25 * h + r.z);
                float2 haze = silk(float2(p.x / 10.0, across / 2.75), h * 0.44);
                trail = 1.0 - smoothstep(0.0, thickness, abs(across + 0.21 * fluff.x + 0.52 * haze.y));
                float mask = smoothstep(-0.62, 0.18, p.x) * (1.0 - smoothstep(0.18, 1.0, t));
                float thread = saturate(0.46 + 0.81 * fibre.x + 0.64 * fibre.y + 0.53 * fluff.y + 0.67 * haze.x);
                trail *= mask * thread * (1.0 - smoothstep(0.0, 0.27, abs(z)));
            }
            float2 cap = (p - float2(0.06, 0.17)) / float2(0.64 + 0.23 * r.x, 0.43 + 0.19 * r.w);
            float dh = h - (0.76 - 0.12 * p.x);
            float head = 1.0 - smoothstep(0.0, 1.35, dot(cap, cap) + 24.0 * dh * dh - fluff.x * 2.2 - fluff.y * 1.3);
            float edge = smoothstep(0.0, 0.27, 1.0 - abs(y - row - 1.0));
            ice += (2.21 * head * (1.0 - 0.78 * r.z) + 2.78 * trail) * strength * edge;
        }
    }
    return ice;
}

float ice_density(float2 p, float h)
{
    uint kind = uint(bench.cirrus.x);
    // Two vertically separated sheets in different winds. Rotating the
    // upper domain gives the layers independent cloud cover and parallax.
    float exposure = 1.0;
    if (kind == DUPLICATUS)
    {
        float upper = smoothstep(0.19, 0.81, weather(p / 14.0, 21.0));
        exposure = 0.27 + (h > 0.5 ? upper : 1.0 - upper);
        if (h > 0.5)
            p = float2(0.866 * p.x - 0.5 * p.y, 0.5 * p.x + 0.866 * p.y);
        h = frac(h * 2.0);
    }
    // These formations have no density outside the sheet. The filament
    // core is contained in [0.21, 0.81] for the full range of wide.
    if ((h < 0.06 || h > 0.94) &&
        (kind == FIBRATUS || kind == DUPLICATUS || kind == INTORTUS ||
         kind == SPISSATUS || kind == RADIATUS || kind == VERTEBRATUS)) return 0.0;
    float wet = weather(p / float2(23, 14), 0.0);
    float coverage = bench.cirrus.y;
    float cover = exposure * smoothstep(0.29, 0.86, wet + coverage - 0.34) * saturate(coverage * 5);
    if (cover <= 0.0) return 0.0;
    float2 wind = float2(weather(p / 21.0, 134.3), weather(p / 22.0, -31.5)) - 0.5;
    float2 broad = p + 5.8 * wind;
    // A smooth sequence of cross-stream shears rolls up the strands.
    // The shear changes with height, leaving overlapping fine strands.
    if (kind == INTORTUS)
    {
        broad.x += 4.8 * (field(float2(p.y * 0.23 + h * 0.42, p.x * 0.056)) - 0.5);
        broad.y += 4.1 * (field(float2(broad.x * 0.19, p.y * 0.11 - 0.43 * h)) - 0.5);
        broad.x += 1.7 * (field(float2(broad.y * 0.31, broad.x * 0.09)) - 0.5);
    }
    float2 q = broad;
    q += 0.86 * (float2(weather(p / 5.0, 21), weather(p / 6.0, -22)) - 0.5);
    float2 curl = ice_noise(float3(p / 16.0, 0.18));
    q += 0.11 * curl;
    q.x /= bench.cirrus_flow.z;
    float2 fluff = silk(p / 3.7, h * 0.60);

    float age = saturate((0.80 - h) / 0.68);
    float sheet = smoothstep(0.06, 0.42, h) * (1.0 - smoothstep(0.62, 0.94, h));
    float wide = weather(q / float2(18, 6.6), 39.0);
    float2 billow = silk(q / float2(19.0, 6.8), h * 0.45);
    float band = weather(q / float2(11.2, 2.9), 46.0);
    float ridge = 0.52 * band + 0.48 * wide + 0.49 * billow.x + 0.18 * billow.y;
    // Most of a mixed sky needs only one of the more expensive forms.
    float regime = kind == MIXED ? weather(p / 18.0, 71.0) : 0.0;
    float plumes = smoothstep(0.30, 0.57, regime) * (1.0 - smoothstep(0.60, 0.78, regime));
    float tuft_weight = kind == MIXED ? smoothstep(0.70, 0.90, wide) * (1.0 - plumes) : 0.0;

    // Floccus: small generating tufts with virga peeling off underneath.
    // Castellanus shares the tufts but grows upright along a continuous base.
    float puffs = 0.0;
    if (tuft_weight > 0.0 || kind == FLOCCUS || kind == CASTELLANUS)
    {
        float fall = kind == CASTELLANUS ? 0.23 : 0.73 + 0.51 * billow.y;
        float2 source = q - fall * float2(1.45 * age * age, (0.46 + 1.1 * wind.x + 0.92 * billow.x) * age);
        float cells = weather(source / float2(0.91, 0.84), 32.5);
        float2 plume = silk(source / float2(2.7, 1.12), 0.06 * h);
        float tufts = smoothstep(0.61, 0.97, cells + 0.45 * fluff.x + 0.24 * fluff.y);
        float cap = smoothstep(0.32, 0.73, h) * (1.0 - smoothstep(0.74, 0.97, h));
        float tail = smoothstep(0.01, 0.49, h) * (1.0 - smoothstep(0.55, 0.76, h));
        puffs = 2.42 * cap * tufts + 0.85 * tail * smoothstep(0.55, 0.94, cells + 0.33 * plume.x + 0.21 * plume.y + 0.41 * fluff.x);
        if (kind == FLOCCUS || tuft_weight == 1.0) return cover * puffs;
        if (kind == CASTELLANUS)
        {
            float z = h - (0.35 + 0.19 * billow.y);
            float base = 1.0 - smoothstep(0.0, 0.17, abs(z));
            float line = weather(q / float2(14.0, 1.15), 9.4);
            return cover * smoothstep(0.57, 0.84, line + 0.24 * billow.x) *
                   (1.9 * puffs + base * (0.72 + 1.6 * plume.y));
        }
    }

    // The same fan separates into diffuse veils and narrow strands.
    // Strong cross-shear at one height should not bend the entire column.
    float2 uv = q;
    uv.y += (h - 0.55) * (1.35 * wind.x + 0.44);
    float2 fine = float2(broad.x / bench.cirrus_flow.z, broad.y);
    fine.y += (h - 0.53) * (0.21 + 0.74 * wind.y) + 0.38 * (q.y - broad.y);
    float2 fibres = silk(fine / float2(19.0, 1.28), h * 0.19);
    float2 threads = silk(float2(fine.x, fine.y + 0.14 * p.x) / float2(5.0, 0.40), h * 0.15);
    float streak = saturate(0.51 + 1.38 * fibres.x + 1.15 * fibres.y + 0.94 * threads.x + 0.64 * threads.y);
    float filament = 0.0;
    if (kind != SPISSATUS && kind != VERTEBRATUS)
    {
        float mid = 0.51 + 0.22 * (wide - 0.5);
        float core = 1.0 - smoothstep(0.0, 0.19, abs(h - mid));
        float fan = weather(uv / float2(13.0, 1.7), 18.3);
        float drift = weather((uv + float2(7.3 * h, 1.2 * wind.x)) / float2(20, 3.8), 26.7);
        float bundle = smoothstep(0.31, 0.85, 0.30 * ridge + 0.37 * fan + 0.33 * drift + 0.14 * curl.y);
        float veil = smoothstep(0.34, 0.89, drift + 0.37 * billow.y);
        filament = bundle * (core * 1.75 + 0.36 * sheet) * (0.21 + 0.77 * streak) +
                      0.18 * veil * sheet * (0.65 + threads.x + 0.47 * fluff.y);
    }
    if (kind == UNCINUS) return cover * (hooks(q, h, fluff) + 0.17 * filament);
    if (kind == FIBRATUS || kind == DUPLICATUS) return cover * filament;
    if (kind == INTORTUS) return cover * filament * smoothstep(0.19, 0.61, wide + 0.43 * curl.x);

    float dense = 0.0;
    if (regime > 0.69 || kind == SPISSATUS || kind == RADIATUS)
    {
        float body = weather((q - float2(age * age * 4.6, age)) / float2(5.6, 3.7), 31.8);
        dense = sheet * smoothstep(0.38, 0.83, 0.53 * ridge + 0.47 * body + 0.23 * fluff.x) * (2.1 + 0.72 * streak);
    }
    if (kind == MIXED)
    {
        float background = lerp(filament, dense, smoothstep(0.69, 0.96, regime));
        float cirri = background * (1.0 - 0.69 * plumes);
        if (plumes > 0.0) cirri += plumes * hooks(q, h, fluff);
        return cover * lerp(cirri, puffs, tuft_weight);
    }
    if (kind == SPISSATUS) return cover * dense;
    if (kind == RADIATUS) return cover * (filament + 0.35 * dense) * smoothstep(0.32, 0.67, band + 0.42 * billow.y);

    if (kind != VERTEBRATUS) return 0.0;
    // Broken spines with ribs curling away in both directions.
    float crosswind = frac((q.y + 6.0 * wind.x) / 29.0) - 0.5;
    float across = abs(crosswind);
    // Vary the strength and reach along the spine and across its sides.
    // The outer strands follow a longer, more strongly swept arc.
    float sweep = weather(float2(q.x / 6.5, crosswind * 3.2), 38.1);
    float reach = 0.14 + 0.16 * sweep;
    float bend = across * (4.0 + 7.5 * sweep + 21.0 * across);
    float2 branch = float2(q.x - bend + 0.39 * fluff.x + 0.43 * age, crosswind);
    float ribs = smoothstep(0.26, 0.88, field(branch * float2(0.91, 3.8) + 7.1) + 0.41 * billow.y);
    float2 vane = silk(branch * float2(0.72, 0.93), h * 0.12);
    float fray = saturate(0.49 + 1.86 * vane.x + 1.1 * vane.y + 0.51 * fluff.y);
    float spine = 1.0 - smoothstep(0.0, 0.029, across + 0.06 * fluff.x + 0.025 * billow.y);
    float feather = (1.0 - smoothstep(0.017, reach, across)) * ribs * fray;
    return cover * smoothstep(0.18, 0.61, wide + 0.42 * billow.x) * sheet *
           (spine * (0.34 + streak) + 1.17 * feather);
}

float ice_at(float3 w)
{
    float2 flow = bench.cirrus_flow.xy;
    float2 offset = float2(pcg4d(uint4(0, 424, uint(bench.cirrus_flow.w), 0)).xy >> 8) / 16384.0;
    float h = 0.5 + (length(w) - PLANET_RADIUS - bench.cirrus.w) / ICE_DEPTH_M;
    float2 xz = (w.xz - bench.sky.zw * bench.origin.w) * 0.001;
    float2 q = float2(dot(xz, flow), dot(xz, float2(-flow.y, flow.x))) + offset;
    return max(0.0, ice_density(q, h));
}

public float ice_phase(float mu)
{
    return 0.55 * hg_phase(mu, 0.75) + 0.45 * hg_phase(mu, 0.08);
}

public float3 sample_ice_phase(float3 u, float3 dir)
{
    return sample_hg_phase(u.xy, dir, u.z < 0.55 ? 0.75 : 0.08);
}

// Conservative density bounds for tracking. All masks are at most one,
// the only unbounded factors use the measured maximum of the wisp table.
// A hook can receive a head and a trail from each of four cells.
float ice_bound()
{
    uint kind = uint(bench.cirrus.x);
    float noise = billow_scales.wisps.y;
    float filament = 2.11 * 0.98 + 0.18 * (0.65 + 1.47 * noise);
    float puffs = 2.42 + 0.85;
    float dense = 2.82;
    float hook = 4.0 * (2.21 + 2.78);
    if (kind == MIXED) return max(puffs, max(filament, dense) + hook);
    if (kind == UNCINUS) return hook + 0.17 * filament;
    if (kind == DUPLICATUS) return 1.27 * filament;
    if (kind == SPISSATUS) return dense;
    if (kind == FLOCCUS) return puffs;
    if (kind == CASTELLANUS) return 1.9 * puffs + 0.72 + 1.6 * noise;
    if (kind == RADIATUS) return filament + 0.35 * dense;
    if (kind == VERTEBRATUS) return 1.34 + 1.17;
    return filament;
}

// Reference only. Delta track the first collision before limit (metres),
// or ratio track the beam to the sun. Skip the empty interior of the shell,
// including when the ray starts in the ice or grazes both sides.
public float track_ice(float3 origin, float3 dir, float limit, bool shadow, inout Rng rng)
{
    float result = shadow ? 1.0 : -1.0;
    if (any(bench.cirrus.xyz <= 0.0)) return result;
    float r = PLANET_RADIUS + bench.cirrus.w;
    float2 outer = ray_sphere(origin, dir, r + 0.5 * ICE_DEPTH_M);
    float lo = max(0.0, outer.x);
    float hi = min(limit, outer.y);
    if (hi <= lo) return result;
    float2 inner = ray_sphere(origin, dir, r - 0.5 * ICE_DEPTH_M);
    float bound = ice_bound();
    float free_path = ICE_DEPTH_M / (bound * bench.cirrus.z);
    for (uint i = 0; i < 2; ++i)
    {
        float t = i == 0 ? lo : max(lo, inner.y);
        float stop = i == 0 ? min(hi, inner.x) : hi;
        while (t < stop)
        {
            float2 u = rng.next4().xy;
            t -= log(1.0 - u.x) * free_path;
            if (t >= stop) break;
            float probability = ice_at(origin + t * dir) / bound;
            if (!shadow)
            {
                if (u.y < probability) return t;
            }
            else
            {
                result *= 1.0 - probability;
                if (result < 0.1)
                {
                    if (u.y * 0.1 >= result) return 0.0;
                    result = 0.1;
                }
            }
        }
    }
    return result;
}

// Optical depth, visible distance and relative spread through one side
// of the shell. Keep moments in sample indices to avoid subtracting
// squared planet-scale distances when the layer is thin.
float3 integrate_ice(float3 origin, float3 dir, float lo, float hi, float jitter, bool lighting)
{
    if (hi <= lo) return 0.0;
    uint taps = uint(clamp(7.0 + (hi - lo) / 570.0, 8.0, 22.0));
    if (lighting) taps = max(4u, taps / 2);
    // Resolve both half-height sheets when sampling the density field.
    if (uint(bench.cirrus.x) == DUPLICATUS) taps *= 2;
    float dt = (hi - lo) / float(taps);
    float scale = dt * bench.cirrus.z / ICE_DEPTH_M;
    float depth = 0.0;
    float3 moment = 0.0;
    for (uint k = 0; k < taps; ++k)
    {
        float t = lo + (float(k) + jitter) * dt;
        float tau = ice_at(origin + t * dir) * scale;
        // Bias the lighting point toward visible ice. A softer falloff
        // than direct transmission leaves room for multiply scattered light.
        float weight = tau * exp(-0.65 * (depth + 0.5 * tau));
        moment += weight * float3(1.0, float(k), float(k * k));
        depth += tau;
    }
    float2 stats = moment.yz / max(moment.x, 1e-12);
    float spread = sqrt(max(0.0, stats.y - stats.x * stats.x)) / float(taps);
    return float3(depth, lo + dt * (stats.x + jitter), spread);
}

// Index parallel sun lines by where they enter the top of the shell.
// Every texel along z holds a prefix of the same optical-depth integral.
// The last plane also serves receivers below the entire layer.
Texture3D<float> ice_depths;
[format("r16f")]
RWTexture3D<float> ice_depths_target;

static const float ICE_PITCH = 256.0;

float2 ice_tile(float3 sun, float radius)
{
    // Snap in world space so panning cannot slide the sampling grid.
    float2 xz = (floor(frame.camera_position.xz / 10240.0) + 0.5) * 10240.0;
    float3 mid = float3(xz.x, sqrt(max(0.0, radius * radius - dot(xz, xz))), xz.y);
    float t = ray_sphere(mid, sun, radius + 0.5 * ICE_DEPTH_M).y;
    return xz + ICE_PITCH * floor(sun.xz * clamp(t, 0.0, 32000.0) / ICE_PITCH);
}

public void trace_ice_line(uint2 id)
{
    uint3 size;
    ice_depths_target.GetDimensions(size.x, size.y, size.z);
    if (any(id >= size.xy)) return;
    float radius = PLANET_RADIUS + bench.cirrus.w;
    float top = radius + 0.5 * ICE_DEPTH_M;
    float3 sun = frame.sun_direction.xyz;
    float2 xz = ice_tile(sun, radius) + (float2(id) + 0.5 - 0.5 * float2(size.xy)) * ICE_PITCH;
    float3 entry = float3(xz.x, sqrt(max(0.0, top * top - dot(xz, xz))), xz.y);
    float2 bottom = ray_sphere(entry, -sun, radius - 0.5 * ICE_DEPTH_M);
    float dt = max(0.0, bottom.x) / float(size.z - 1);
    // Sun lines which miss the base have no usable prefix. Clear all
    // planes so trilinear interpolation cannot fetch the previous tile.
    if (dt <= 0.0)
    {
        for (uint k = 0; k < size.z; ++k)
            ice_depths_target[uint3(id, k)] = 0.0;
        return;
    }
    float depth = 0.0;
    ice_depths_target[uint3(id, 0)] = 0.0;
    uint samples = dt > 470.0 ? 2u : 1u;
    float step_m = dt / float(samples);
    // Vary the quadrature phase in world space. A shared phase puts
    // the same thin strand between taps on an entire row of lines.
    float phase = float(pcg4d(uint4(asuint(xz), 23, 0)).x >> 8) / 16777216.0;
    for (uint k = 1; k < size.z; ++k)
    {
        float offset = 0.15 + 0.70 * frac(phase + float(k) * 0.618034);
        for (uint j = 0; j < samples; ++j)
        {
            float t = float(k - 1) * dt + (float(j) + offset) * step_m;
            depth += ice_at(entry - sun * t) * (step_m * bench.cirrus.z / ICE_DEPTH_M);
        }
        ice_depths_target[uint3(id, k)] = depth;
    }
}

// At grazing incidence neighbouring lines can miss the inner sphere.
// Fade into the procedural ray there and beyond the cached footprint.
float cached_ice(float3 entry, float3 sun, float radius, float fraction, out float weight, float2 filter_step = 0.0)
{
    uint3 size;
    ice_depths.GetDimensions(size.x, size.y, size.z);
    float2 delta = (entry.xz - ice_tile(sun, radius)) / ICE_PITCH;
    float2 margin = 0.5 * float2(size.xy) - abs(delta);
    weight = smoothstep(1.0, 13.0, min(margin.x, margin.y)) *
             smoothstep(0.024, 0.032, dot(entry, sun) / radius);
    // The bench uses the positive-y branch of the shell.
    if (entry.y <= 0.0) weight = 0.0;
    float z = (0.5 + saturate(fraction) * float(size.z - 1)) / float(size.z);
    float3 uvw = float3(0.5 + delta / float2(size.xy), z);
    float depth = ice_depths.SampleLevel(linear_clamp, uvw, 0.0);
    // Near the horizon the variation along a line is undersampled.
    // Filter across neighbouring entries, advancing the slice along
    // each line so all three taps stay close to the same receiver.
    if (filter_step.x > 0.0)
    {
        float3 offset = float3(filter_step.x * sun.xz / float2(size.xy), filter_step.y * float(size.z - 1) / float(size.z));
        float prev = ice_depths.SampleLevel(linear_clamp, uvw - offset, 0.0);
        float next = ice_depths.SampleLevel(linear_clamp, uvw + offset, 0.0);
        depth = 0.4 * depth + 0.3 * (prev + next);
    }
    return depth;
}

// The positive (sunward) roots select the same segment of the shell
// regardless of where the cascade's lattice origin lies along the line.
public float ice_transmission(float3 line, float3 sun)
{
    float r = PLANET_RADIUS + bench.cirrus.w;
    float2 bottom = ray_sphere(line, sun, r - 0.5 * ICE_DEPTH_M);
    float2 top = ray_sphere(line, sun, r + 0.5 * ICE_DEPTH_M);
    if (top.x == top.y) return 1.0;
    // A tangent can cross ice without reaching the shell base. Store
    // the sunward half, as for the two disjoint segments below.
    if (bottom.x == bottom.y)
        return exp(-integrate_ice(line, sun, 0.5 * (top.x + top.y), top.y, 0.5, true).x);
    float weight;
    float depth = cached_ice(line + sun * top.y, sun, r, 1.0, weight);
    if (weight < 1.0)
        depth = lerp(integrate_ice(line, sun, bottom.y, top.y, 0.5, true).x, depth, weight);
    return exp(-depth);
}

// All formations use the same sun ray. Resolve the first few hundred
// metres separately so a narrow sunlit head can cast a local shadow
// even when the ray to the top of the shell is kilometres long.
float march_ice_sun(float3 pos, float3 sun, float radius, float opacity, float jitter, bool probe, out float distant)
{
    float top = max(0.0, ray_sphere(pos, sun, radius + 0.5 * ICE_DEPTH_M).y);
    float2 bottom = ray_sphere(pos, sun, radius - 0.5 * ICE_DEPTH_M);
    bool crosses_lower = bottom.x > 0.0 && bottom.x < bottom.y;
    float end = crosses_lower ? bottom.x : top;
    float reach = min(32000.0, end);
    // A grazing ray may stay inside the shell beyond the detailed
    // march or exit through its base and re-enter on the far side.
    // Treat that distant ice as a separate blocker of incident light.
    float tail = end - reach;
    float far_segment = crosses_lower ? max(0.0, top - bottom.y) : 0.0;
    float scale = bench.cirrus.z / ICE_DEPTH_M;
    // Share one instance of the density shader across the first
    // sample, the local march and the distant ice. Keep the two sums
    // separate, with each set of samples in its original order.
    const uint samples = 5;
    uint far_taps = tail + far_segment > 0.0 ? samples : 0u;
    float step_m = (tail + far_segment) / float(samples);
    float first = min(450.0, 0.5 * reach);
    float slant = saturate((reach - 800.0) / 6200.0);
    float warp = 0.45 * slant;
    float lo = first;
    float depth = 0.0;
    distant = 0.0;
    float count = 1.0;
    uint local_taps = 1u;
    [loop]
    for (uint k = 0; k < local_taps + far_taps; ++k)
    {
        float t = 0.44 * first;
        float width = first;
        if (k >= local_taps)
        {
            // Stratify over ice only, skipping the clear gap.
            float offset = (float(k - local_taps) + jitter) * step_m;
            t = offset < tail ? reach + offset : bottom.y + (offset - tail);
            width = step_m;
        }
        else if (k > 0u)
        {
            // Fractional spacing grows the last interval from zero as
            // the number of samples increases. Bias toward nearby ice.
            float u = min(1.0, float(k) / count);
            float hi = lerp(first, reach, lerp(u, u * u, warp));
            t = lerp(lo, hi, 1.0 - jitter);
            width = hi - lo;
            lo = hi;
        }
        float tau = ice_at(pos + sun * t) * (width * scale);
        if (k >= local_taps) distant += tau;
        else depth += tau;
        if (k == 0u)
        {
            // The very first density determines the local sample count.
            count = 0.55 + min(9.5, (reach - first) / 990.0);
            count += 0.85 * slant * opacity + min(1.0, depth * 1.2);
            count = max(1.0, probe ? count * 0.5 : count);
            local_taps = 1u + uint(ceil(count));
        }
    }
    return depth;
}

// Resolve the near part of the ray at pixel resolution. The remaining
// prefix starts at the end of that segment, avoiding double extinction.
// Dither the join to break up slice boundaries on bright, narrow heads.
// Return optical depth and confidence in the cached line.
float2 local_ice_depth(float3 pos, float3 sun, float radius, float jitter)
{
    float t = ray_sphere(pos, sun, radius + 0.5 * ICE_DEPTH_M).y;
    float2 bottom = ray_sphere(pos, sun, radius - 0.5 * ICE_DEPTH_M);
    if (bottom.y >= 0.0 || bottom.x == bottom.y) return 0.0;
    float weight;
    float slant = 1.0 - smoothstep(0.04, 0.20, dot(pos, sun) / radius);
    float first = min(max(0.0, t), lerp(180.0, 1450.0, slant) * (0.55 + jitter * 0.90));
    float line = max(1.0, t - bottom.y);
    float depth = cached_ice(pos + t * sun, sun, radius, (t - first) / line, weight,
                             slant * float2(1.0, ICE_PITCH / line));
    if (weight <= 0.0) return 0.0;
    float local = ice_at(pos + sun * (first * (1.0 - jitter)));
    depth += local * (first * bench.cirrus.z / ICE_DEPTH_M);
    return float2(depth, weight);
}

// Higher orders of sunlight scattered by ice. Octave zero uses ice_phase
// and a forward-scattering correction in cirrus_layer. As in the cumulus Octaves,
// successive orders see less extinction and a broader HG lobe.
float ice_multiple_scattering(float mu, float sun_depth, float vertical, float opacity, float through, float elevation)
{
    // Fit to the spectral reference. Thin strands scatter little light
    // again. At grazing angles the vertical projection can underestimate
    // the ice around a sunlit point, so also use the observed opacity.
    float grazing = saturate(1.0 - 2.0 * through) * smoothstep(0.1, 0.5, elevation);
    float column = vertical + 1.35 * opacity * grazing;
    float illumination = sqrt(saturate(5.4 * elevation + 0.21 + 0.35 * max(0.0, mu)));
    float retention = 0.85 + 0.04 * smoothstep(0.25, 0.50, elevation) * smoothstep(0.55, 0.95, opacity);
    float contribution = retention * (1.0 - exp(-0.45 * (column + 0.58))) * illumination;

    float g = 0.55 * 0.75 + 0.45 * 0.08; // First moment of ice_phase.
    float share = 1.0;
    float scale = 1.0;
    float light = 0.0;
    [ForceUnroll]
    for (uint order = 1; order < 4; ++order)
    {
        scale *= 0.33;
        share *= contribution;
        g *= 0.41;
        light += share * hg_phase(mu, g) * exp(-scale * sun_depth);
    }
    return light;
}

// At twilight less illuminated air remains above a higher deck.
// Approximate the overlying molecular column by the Rayleigh density
// relative to the 10.5 km reference deck. Daylight keeps the old fit.
public float twilight_air_column(float sun_cos)
{
    float column = rayleigh_density(bench.cirrus.w, 1.0) / rayleigh_density(10500.0, 1.0);
    return lerp(1.0, column, smoothstep(0.01, 0.055, -sun_cos));
}

// The isotropic air table includes warm light from the bright horizon
// even when the ice is in Earth's shadow. Fit the transition to cooler
// light scattered from higher air. The angular and colour weights are
// empirical. At one horizon dip the centre of the sun is on the limb.
float3 ice_skylight_gain(Air air, float radius, float sun_cos, float mu, float vertical, float opacity)
{
    float low_sun = 1.0 - smoothstep(0.06, 0.24, sun_cos);
    float twilight = 1.0 - smoothstep(0.030, 0.054, sun_cos);
    float exposed = exp(-0.68 * vertical * low_sun - 0.90 * twilight * opacity);

    float depression = -sun_cos / max(horizon_dip(radius), 1e-5);
    float shade = smoothstep(0.42, 1.21, depression);
    float sunward = smoothstep(0.0, 0.95, mu);
    float3 fill = smoothstep(0.0, 0.70, air.rayleigh_tint());
    // In diffuse light use vertical optical thickness. A long slant
    // view through a thin sheet says little about its sky visibility.
    float gain = (0.46 + 0.95 * (1.0 - shade) + 0.64 * sunward) / (1.0 + 0.30 * vertical);
    // Dense sheets retain more diffuse light near the transition.
    // The blend below fades this correction out on the sunlit side.
    gain *= 1.0 + 0.65 * (1.0 - shade) * saturate(vertical);
    // The extra half power compensates for the clear sky table
    // growing brighter with altitude near the limb.
    float column = twilight_air_column(sun_cos);
    return lerp(exposed, gain * fill, shade) * (column * sqrt(column));
}

// A sunward ray can enter the lower cascades at twilight. Read just the
// liquid beam, never the ice projection that already contributed above.
// Only the camera path has the current frame's liquid shadows available.
float liquid_beam_at_ice(float3 world)
{
    if (pool.counts.x == 0) return 1.0;
    float3 pos = to_bench(world);
    float3 sun = frame.sun_direction.xyz;
    float2 band = float2(sun_shadow_band[0], sun_shadow_band[1]);
    if (sun.y >= 0.0 && pos.y >= band.y) return 1.0;
    uint last = bricks.size.y - 1;
    float2 box, stretch;
    shadow_line(last, pos, band, box, stretch);
    float along = dot(pos - bricks.corners[last].xyz, sun);
    if (max(along, stretch.x) >= stretch.y) return 1.0;
    return cascade_shadow(last, pos, band);
}

// Premultiplied source radiance per unit solar irradiance and coverage.
// Treat the optically thin volume as one event in the surrounding air march.
public float4 cirrus_layer(Air air, float3 origin, float3 dir, float2 span, float jitter,
                           out float distance_m, bool probe = false, float sun_jitter = 0.5, bool liquid = false)
{
    distance_m = -1.0;
    if (any(bench.cirrus.xyz <= 0.0)) return 0.0;
    float radius = PLANET_RADIUS + bench.cirrus.w;
    float2 outer = ray_sphere(origin, dir, radius + 0.5 * ICE_DEPTH_M);
    float lo = max(span.x, outer.x);
    float hi = min(span.y, outer.y);
    if (hi <= lo) return 0.0;
    float2 inner = ray_sphere(origin, dir, radius - 0.5 * ICE_DEPTH_M);
    float3 near_ice = 0.0;
    float3 far_ice = 0.0;
    [loop]
    for (uint side = 0; side < 2; ++side)
    {
        float a0 = side == 0 ? lo : max(inner.y, lo);
        float a1 = side == 0 ? min(inner.x, hi) : hi;
        float3 segment = integrate_ice(origin, dir, a0, a1, jitter, probe);
        if (side == 0) near_ice = segment;
        else far_ice = segment;
    }
    float depth_view = near_ice.x + far_ice.x;
    if (depth_view < 0.0001) return 0.0;
    float a = 1.0 - exp(-depth_view);
    // At a grazing angle the two sides can be hundreds of km apart.
    // Weight their distances by visible opacity so the nearer bank wins
    // as it becomes opaque. From the ground only far_ice contributes.
    float near_weight = (1.0 - exp(-near_ice.x)) / a;
    distance_m = lerp(far_ice.y, near_ice.y, near_weight);
    float3 pos = origin + distance_m * dir;
    float3 sun = frame.sun_direction.xyz;
    float mu = dot(dir, sun);
    float phase = ice_phase(mu);
    float3 direct = air.sun_irradiance(pos, sun) / max(air.sun, 1e-8);
    if (liquid) direct *= liquid_beam_at_ice(pos);
    float3 up = normalize(pos);
    float through = abs(dot(up, dir));
    float vertical = depth_view * through;
    float sun_cos = dot(up, sun);
    float elevation = saturate(sun_cos);
    float2 centre = local_ice_depth(pos, sun, radius, sun_jitter);
    float depth = centre.x;
    if (centre.y < 1.0 && any(direct > 0.0))
    {
        float distant;
        float3 light = sun;
        if (!probe && sun_cos < -0.017)
        {
            // At the far ice crossing the solar disk spans kilometres.
            // Mix both march phases to sample the disk over accumulation
            // without locking its axes to the view and shadow strata.
            float2 uv = frac(float2(jitter * 3.0 + sun_jitter * 5.0, jitter * 2.0 + sun_jitter));
            float3 disk_ray = sample_cone(uv, cos(SUN_ANGULAR_RADIUS), sun);
            light = normalize(lerp(sun, disk_ray, smoothstep(0.017, 0.031, -sun_cos)));
        }
        depth = lerp(march_ice_sun(pos, light, radius, a, sun_jitter, probe, distant), depth, centre.y);
        direct *= lerp(exp(-distant), 1.0, centre.y);
    }
    // The centroid can fall in clear air between separated sheets. In
    // that case the view column is more representative than one sun ray.
    float spread = lerp(far_ice.z, near_ice.z, near_weight);
    float sheets = smoothstep(0.15, 0.26, spread);
    float aligned = smoothstep(0.70, 0.98, mu);
    float column = 0.5 * vertical / max(lerp(0.085, 0.21, aligned), elevation);
    float high_sun = smoothstep(0.12, 0.42, elevation);
    depth = lerp(depth, column, 0.04 + 0.14 * high_sun + 0.70 * sheets);
    // A filtered depth over-attenuates isolated sunlit tips. Keep the
    // correction small in deep shadows and for separated sheets.
    float shallow = 1.0 - smoothstep(0.15, 0.38, elevation);
    float exposed = 1.0 - smoothstep(1.0, 5.0, depth);
    depth *= 1.0 - 0.22 * shallow * exposed * smoothstep(0.05, 0.7, vertical) * (1.0 - sheets);
    float shadow = exp(-depth * (1.0 - 0.15 * smoothstep(0.80, 1.0, mu)));
    float3 diffuse = air.multiple_scattering(pos, sun) * ice_skylight_gain(air, radius, sun_cos, mu, vertical, a);
    float multiple = ice_multiple_scattering(mu, depth, vertical, a, through, elevation);
    return float4(a * (direct * (phase * shadow + multiple) + diffuse), a);
}
