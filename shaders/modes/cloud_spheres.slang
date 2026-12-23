// Makes the clouds' spheres (src/render/clouds/Spheres.zig, clouds/sphere_pool.slang):
// `place_clouds` writes the records of a sky of clouds, where the host has not placed
// them, and marks those that grow anew this frame, and `grow` grows the marked clouds'
// spheres and finds how far each one's billows move its surface.
//
// `grow` runs one wave of 32 threads to a cloud, from its seed alone, with no
// rejection loops and no surface-probe overlap checks:
// - Base spheres lie on a jittered staggered lattice inside the lower trajectories
//   of the cloud's 3D buoyant thermal pulses, then undulate smoothly in parallel.
// - Macro body structure is built by a wave-cooperative 3D buoyant thermal pulse
//   simulation (Scorer entrainment expansion, inversion braking & lateral spreading,
//   momentum-coupled wind shear with saturation, vortex-ring crown budding, and
//   living convective lifecycle animation driven by `pool.drift.z`).
// - A true 3D outward-exposure pass tags exposed crests & overhanging side faces
//   (burying interior stem spheres) with zero 2.5D heightfield clamping.
// - Hierarchical cauliflower lobes are packed analytically onto exposed summit caps,
//   outward flank arcs, and outer child caps using bounded-jitter ring packing,
//   provably clearing siblings, column neighbours, and grandparents with zero sphere
//   scans.
// - Fractus shreds are emitted in parallel (one shred per lane) using the exact
//   analytical support function of the thermal ellipses.
// - All 32 lanes emit spheres in parallel via `WavePrefixSum` / `WavePrefixCountBits`
//   and transform them into bench space with `WaveActiveMin` / `WaveActiveMax`.

import clouds.bench_frame;
import clouds.cloud_record;
import clouds.sphere_billows;
import clouds.sphere_pool;
import common.constants;
import common.rng;
import shared.bindings;
import shared.uniforms;
import spectral.cie;

RWStructuredBuffer<CloudRecord> cloud_records_target;
RWStructuredBuffer<float4> distant_mounds_target;
RWStructuredBuffer<float4> sphere_bands_target;
RWStructuredBuffer<float4> cloud_spheres_target;
RWStructuredBuffer<uint> cloud_parents_target;
RWStructuredBuffer<uint> cloud_sizes_target;
RWStructuredBuffer<float4> cloud_boxes_target;
RWStructuredBuffer<float4> sphere_parts_target;
// As `sphere_towers` holds them, but the foot's and the top's heights in x and y, in
// recipe units, until the cloud is placed.
RWStructuredBuffer<float4> sphere_towers_target;
RWStructuredBuffer<float4> cloud_profiles_target;
// Not zero for a cloud that grows its spheres this frame.
RWStructuredBuffer<uint> cloud_grows_target;

// How far out of its parent a new sphere's centre lies, in the parent's radii.
static const float ATTACHMENT = 0.95;
// One wave of 32 lanes grows a cloud cooperatively using stateless per-item hashes
// and wave prefix scans.
static const uint GROW_THREADS = 32;
// The cloud so far, in recipe units.
static groupshared float4 grown[CLOUD_SPHERES_MAX];
// Per sphere, its analytical outward cap axis (xyz, unit length) and cap mode in w:
//   w > 0: summit/lobe spherical cap around xyz with max polar angle w (radians)
//   w < 0: horizontal outward flank arc around xyz with azimuth half-spread -w (radians)
//   w == 0: interior / base / fractus (grows no lobes)
// Also reused as two 256-uint scratch arrays by lane-0 `part()` after growth ends,
// and for per-sphere band/wisp staging during `grow`, keeping thread-local memory at zero.
static groupshared float4 cap_axis[CLOUD_SPHERES_MAX];
// Scratch LDS for single-pass shoulder hex cell compaction and 64-bucket coarse proxy sorting.
static groupshared uint scratch_counts[COARSE_SPHERES_MAX];
static groupshared uint scratch_starts[COARSE_SPHERES_MAX];
static groupshared uint scratch_buckets[COARSE_SPHERE_BASE];
// Compact groupshared 3D buoyant thermal pulse state (shared across the 32-lane wave):
// `pulse_roots[i]`: xy = root centre in recipe XZ, z = root disc radius, w = cycle age tau in [0, 1].
// `pulse_heads[i]`: xyz = head sphere centre in recipe space, w = head radius.
// `base_discs[i]`: xy = lower trajectory anchor disc centre, z = disc radius, w = pulse age.
static const uint THERMAL_PULSES_MAX = 32;
static groupshared float4 pulse_roots[THERMAL_PULSES_MAX];
static groupshared float4 pulse_heads[THERMAL_PULSES_MAX];
static groupshared float4 base_discs[THERMAL_PULSES_MAX];
static groupshared float pulse_ages[THERMAL_PULSES_MAX];
static groupshared uint pulse_count;
static groupshared uint base_root_count;
// Fast frontier-based BFS state for Step 4d connectivity flood-fill (O(E) instead of O(diam * N^2)).
static const uint BFS_FRONT_MAX = 512;
static groupshared uint bfs_front[BFS_FRONT_MAX];
static groupshared uint bfs_next_n;

bool cumulus_canopy_mode()
{
    return (bench.options.z & CLOUD_BENCH_CUMULUS_CANOPY) != 0;
}

// Explicit multi-tier terraced convective bubbles shaping a cumulus cloud's body columns.
// `canopy_bubbles[i]`: xy = centre in recipe XZ, z = radius, w = peak height (share of span).
// `canopy_lobes[i]`: xy = (cos, sin) of 2nd harmonic phase, zw = (cos, sin) of 3rd harmonic phase.
// `canopy_steep[i]`: profile exponent (higher = less bulbous, crisper terraced profile).
static const uint CANOPY_BUBBLES_MAX = 32;
static groupshared float4 canopy_bubbles[CANOPY_BUBBLES_MAX];
static groupshared float4 canopy_lobes[CANOPY_BUBBLES_MAX];
static groupshared float canopy_steep[CANOPY_BUBBLES_MAX];
static groupshared uint canopy_bubble_count;

static const uint NO_GROUP = 0xffffffff;
// 3 less the root of 5: the golden angle over pi.
static const float GOLDEN_TURN = 0.7639320225002103;
// Max radial jitter of a hex-lattice pulse centre, as a share of lattice spacing S.
// Provable pairwise separation between any two pulse axes: >= (1 - 2 * HEX_JITTER) * S = 0.64 * S,
// and worst-case neighbour distance <= (1 + 2 * HEX_JITTER) * S = 1.36 * S.
static const float HEX_JITTER = 0.18;
// The spheres a cumulus grows at sphere size 1, its coarse stand-ins apart.
static const uint CUMULUS_SPHERES = 448;

// How many times the spheres a cumulus takes built of spheres `bench.cumulus_columns.x`
// the size: as many more as fill the same volume, as far as its block holds them.
float cumulus_fineness()
{
    return min(pow(bench.cumulus_columns.x, -3.0), float(COARSE_SPHERE_BASE) / float(CUMULUS_SPHERES));
}

// The share of the depth a cumulus's class draws for its width that its spheres are
// sized and spaced for: a deeper one piles more of the same spheres.
static const float SIZED_DEPTH = 0.6;
// The least a base sphere stands over y = 0, in its lattice's spacings: substantial
// enough that cloud bases stay grounded and never collapse into paper-thin sheets.
static const float BASE_STANDS_LEAST = 0.50;
// The share of a cumulus's depth its base stands under its thermals' apexes.
static const float BASE_STANDS = 0.33;
static const float SQRT3_HALF = 0.8660254037844386;

// Direction `index` of `count` spread evenly over the sphere by a Fibonacci spiral
// (used by `measure_bands`).
float3 fibonacci_direction(uint index, uint count)
{
    float i = float(index) + 0.5;
    float y = 1.0 - 2.0 * i / float(count);
    float azimuth = i * PI * GOLDEN_TURN;
    float s = sqrt(1.0 - y * y);
    return float3(s * cos(azimuth), y, s * sin(azimuth));
}

// Orthonormal tangent basis (t1, t2) perpendicular to unit axis `u`.
void make_basis(float3 u, out float3 t1, out float3 t2)
{
    float3 ref = abs(u.y) < 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    t1 = normalize(cross(ref, u));
    t2 = cross(u, t1);
}

// Deterministic uniform float in [low, high) from a hash word.
// The bench frame's `way` along x and z, in the recipe of a cloud turned `turn`
// (`CloudRecord.turn`).
float2 recipe_way(float4 turn, float2 way)
{
    return float2(turn.x * way.x - turn.y * way.y, turn.y * way.x + turn.x * way.y);
}

// How fast a thermal `radius` bench units in radius rises, metres per second.
float updraft_speed(float radius)
{
    return bench.shear.z * sqrt(radius);
}

float hash_range(uint word, float low, float high)
{
    return low + (high - low) * hash_unit(word);
}

// The spheres of a cloud's rows, in recipe units: their radii, how high their centres
// lie in their radii, and how far that height varies either way.
static const float2 ROW_RADII = float2(0.9, 1.25);
static const float ROW_HEIGHT = 0.55;
static const float ROW_DIP = 0.1;
// How far along its row the next sphere lies, in the radii of the one before.
static const float2 ROW_STEPS = float2(1.05, 1.35);
// A varied cloud's towers' radii at their foot, and the middle of them.
static const float2 VARIED_TOWER_RADII = float2(0.75, 1.0);
static const float VARIED_TOWER_RADIUS = 0.5 * (VARIED_TOWER_RADII.x + VARIED_TOWER_RADII.y);
// How far below a recipe's origin its rows may reach, and above it.
static const float ROW_DEPTH = (1.0 - ROW_HEIGHT) * ROW_RADII.y + ROW_DIP;
static const float ROW_TOP = (1.0 + ROW_HEIGHT) * ROW_RADII.y + ROW_DIP;

// Smooth 2D value noise on a unit lattice, channel `ch`.
float value_noise_2d(float2 at, uint ch, uint seed)
{
    float2 cell = floor(at);
    float2 within = at - cell;
    within = within * within * (3.0 - 2.0 * within);
    float corners[4];
    for (uint k = 0; k < 4; k++)
        corners[k] = hash_unit(pcg4d(uint4(uint2(int2(cell) + int2(k & 1, k >> 1)), ch, seed)).x);
    return lerp(lerp(corners[0], corners[1], within.x), lerp(corners[2], corners[3], within.x), within.y);
}

// The cover's patches at `tile` of the sky's grid, from 0 in a gap to 1 in a patch's
// middle: values drawn at the points of a lattice `width` tiles apart, blended
// smoothly between them.
float cover_patch(float2 tile, float width, uint seed)
{
    return value_noise_2d(tile / width, 2, seed);
}

// Unit-length 2D pseudo-random gradient at integer lattice corner `cell`.
float2 hash_grad2(int2 cell, uint ch, uint seed)
{
    float ang = hash_unit(pcg4d(uint4(uint2(cell), ch, seed)).x) * 2.0 * PI;
    return float2(cos(ang), sin(ang));
}

// Smooth quintic 2D gradient noise, approximately zero-mean and unit-variance.
float grad_noise_2d(float2 p, uint ch, uint seed)
{
    int2 i = int2(floor(p));
    float2 f = p - float2(i);
    float2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float n00 = dot(hash_grad2(i + int2(0, 0), ch, seed), f - float2(0.0, 0.0));
    float n10 = dot(hash_grad2(i + int2(1, 0), ch, seed), f - float2(1.0, 0.0));
    float n01 = dot(hash_grad2(i + int2(0, 1), ch, seed), f - float2(0.0, 1.0));
    float n11 = dot(hash_grad2(i + int2(1, 1), ch, seed), f - float2(1.0, 1.0));
    return lerp(lerp(n00, n10, u.x), lerp(n01, n11, u.x), u.y) * 3.0;
}

struct MesoField
{
    float fill;       // [0, 1] Organized cloud occurrence share before coverage blending
    float size_drive; // Signed drive [-0.45, 1.52] tilting the broken power-law width
    float guide;      // Smooth scalar field for uphill pull
    float bank;       // [0, 1] Broad regional high-density deck strength
    float age_bias;   // Signed lifecycle bias [-0.30, +0.34]: negative = fresher/growing, positive = older/decaying
};

// Occasional sparse regional high-density cumulus decks (domain-warped Poisson hubs
// spaced ~81 km apart on average, covering ~8.5-9.5% of the sky) so dense banks appear
// as distinct localized weather regions with a genuinely packed core.
void macro_density_regime(float2 tile_pos, float w, uint seed, out float bank, out float lull)
{
    float bank_cell = w * 6.0;
    float wind_ang = hash_unit(pcg4d(uint4(0, 0, 99, seed)).x) * PI;
    float2 warp = float2(
        grad_noise_2d(tile_pos / (w * 3.0), 70, seed),
        grad_noise_2d(tile_pos / (w * 3.0), 71, seed)
    ) * (w * 1.15);
    float2 wp = (tile_pos + warp) / bank_cell;

    int2 base_c = int2(floor(wp));
    bank = 0.0;
    for (int dy = -1; dy <= 1; dy++)
    {
        for (int dx = -1; dx <= 1; dx++)
        {
            int2 c = base_c + int2(dx, dy);
            float u_cnt = hash_unit(pcg4d(uint4(uint2(c), 72, seed)).x);
            if (u_cnt >= 0.35)
                continue;
            uint4 h0 = pcg4d(uint4(uint2(c), 73, seed));
            uint4 h1 = pcg4d(uint4(uint2(c), 74, seed));
            float2 center = float2(c) + float2(h0.xy) / 4294967296.0;
            float rad = lerp(0.24, 0.42, hash_unit(h0.z));
            float strength = lerp(0.90, 1.00, hash_unit(h0.w));
            float theta = wind_ang + (hash_unit(h1.x) - 0.5) * 1.2;
            float aspect = lerp(1.0, 1.75, hash_unit(h1.y));
            float ct = cos(theta);
            float st = sin(theta);
            float2 d = wp - center;
            float2 dr = float2((ct * d.x - st * d.y) / aspect, st * d.x + ct * d.y);
            float u = length(dr) / rad;
            if (u < 1.0)
            {
                float b = (1.0 - smoothstep(0.45, 1.0, u)) * strength;
                bank = max(bank, b);
            }
        }
    }
    lull = 0.0;
}

// Neyman-Scott convective parent cluster intensity at `tile_pos` (true Poisson 0..3
// parent hubs per coarse cell with skewed cluster spreads and mild wind-aligned stretch).
float neyman_scott_intensity(float2 tile_pos, float w, uint seed)
{
    float cell = w * 1.15;
    float wind_ang = hash_unit(pcg4d(uint4(0, 0, 99, seed)).x) * PI;
    float2 p_cell = tile_pos / cell;
    int2 base_c = int2(floor(p_cell));
    float intensity = 0.0;

    for (int dy = -1; dy <= 1; dy++)
    {
        for (int dx = -1; dx <= 1; dx++)
        {
            int2 c = base_c + int2(dx, dy);
            float u_cnt = hash_unit(pcg4d(uint4(uint2(c), 30, seed)).x);
            uint n_parents = u_cnt < 0.35 ? 0u : (u_cnt < 0.72 ? 1u : (u_cnt < 0.91 ? 2u : 3u));
            for (uint k = 0; k < n_parents; k++)
            {
                uint4 h0 = pcg4d(uint4(uint2(c), 40 + 2 * k, seed));
                uint4 h1 = pcg4d(uint4(uint2(c), 41 + 2 * k, seed));
                float2 center = float2(c) + float2(h0.xy) / 4294967296.0;
                float u_sig = hash_unit(h0.z);
                float sigma = lerp(0.18, 0.56, u_sig * u_sig);
                float amp = lerp(0.60, 1.35, hash_unit(h0.w));
                float theta = wind_ang + (hash_unit(h1.x) - 0.5) * 1.4;
                float aspect = lerp(1.0, 2.0, hash_unit(h1.y));
                float ct = cos(theta);
                float st = sin(theta);
                float2 d = p_cell - center;
                float2 dr = float2((ct * d.x - st * d.y) / aspect, st * d.x + ct * d.y);
                float r2 = dot(dr, dr) / max(sigma * sigma, 1e-4);
                intensity += amp * exp(-0.5 * r2);
            }
        }
    }
    return intensity;
}

// Sparse random-radius cold pools (Haerter et al. 2019, Nissen & Haerter 2021):
// true-Poisson cold-pool events with 3.5x radius spread whose interiors suppress clouds
// while expanding gust-front rims and two-pool collisions lift new cumulus arcs.
void sparse_cold_pools(float2 tile_pos, float w, uint seed, out float interior_survive, out float rim_sum, out float collision)
{
    float cp_cell = w * 1.9;
    float2 warp = float2(
        grad_noise_2d(tile_pos / (w * 1.6), 10, seed),
        grad_noise_2d(tile_pos / (w * 1.6), 11, seed)
    ) * (w * 0.22);
    float2 wp = (tile_pos + warp) / cp_cell;

    int2 base_c = int2(floor(wp));
    interior_survive = 1.0;
    rim_sum = 0.0;
    float rim_sq = 0.0;

    for (int dy = -1; dy <= 1; dy++)
    {
        for (int dx = -1; dx <= 1; dx++)
        {
            int2 c = base_c + int2(dx, dy);
            float u_cnt = hash_unit(pcg4d(uint4(uint2(c), 50, seed)).x);
            uint n_pools = u_cnt < 0.48 ? 0u : (u_cnt < 0.86 ? 1u : 2u);
            for (uint k = 0; k < n_pools; k++)
            {
                uint4 h = pcg4d(uint4(uint2(c), 60 + k, seed));
                float2 center = float2(c) + float2(h.xy) / 4294967296.0;
                float rad = lerp(0.22, 0.78, hash_unit(h.z));
                float str = lerp(0.58, 1.00, hash_unit(h.w));

                float u = length(wp - center) / rad;
                if (u < 1.75)
                {
                    float clear_k = (1.0 - smoothstep(0.52, 0.92, u)) * str;
                    interior_survive *= (1.0 - 0.88 * clear_k);

                    float rim_k = exp(-pow((u - 1.0) / 0.24, 2.0)) * str;
                    rim_sum += rim_k;
                    rim_sq += rim_k * rim_k;
                }
            }
        }
    }
    collision = sqrt(max(0.0, rim_sum * rim_sum - rim_sq));
}

// 5-octave Kolmogorov (k^-5/3, H = 1/3) mildly sheared turbulent moisture field.
float kolmogorov_moisture(float2 tile_pos, float w, uint seed)
{
    float l0 = w * 3.6;
    float ang = hash_unit(pcg4d(uint4(0, 0, 99, seed)).x) * PI;
    float ca = cos(ang);
    float sa = sin(ang);
    float2 rot = float2(ca * tile_pos.x - sa * tile_pos.y, sa * tile_pos.x + ca * tile_pos.y);
    float2 aniso = float2(rot.x / 1.35, rot.y);
    float2 warp = float2(
        grad_noise_2d(aniso / (l0 * 0.75), 10, seed),
        grad_noise_2d(aniso / (l0 * 0.75), 11, seed)
    ) * (l0 * 0.14);
    float2 q = (aniso + warp) / l0;

    static const float amps[5] = { 1.0, 0.7937, 0.6300, 0.5000, 0.3400 };
    float sum = 0.0;
    float var_sum = 0.0;
    float freq = 1.0;
    for (uint o = 0; o < 5; o++)
    {
        float a = amps[o];
        sum += a * grad_noise_2d(q * freq, 20 + o, seed);
        var_sum += a * a;
        freq *= 2.0;
    }
    return sum / sqrt(var_sum);
}

// Cumulus mesoscale spatial organization controlled by the viewer checkboxes:
// - sky_clusters: Neyman-Scott convective parent clusters
// - sky_cold_pools: sparse random-radius cold pools & colliding gust-front arcs
// - both: Neyman-Scott clusters modulated by sparse cold pools
// - neither: thresholded Kolmogorov (k^-5/3) turbulent moisture field
MesoField mesoscale_field(float2 tile_pos, float width, float base_cover, uint seed)
{
    float w = max(width, 1.0);
    bool use_clusters = (bench.options.z & CLOUD_BENCH_SKY_CLUSTERS) != 0;
    bool use_cold_pools = (bench.options.z & CLOUD_BENCH_SKY_COLD_POOLS) != 0;

    float bank, lull;
    macro_density_regime(tile_pos, w, seed, bank, lull);
    float lull_atten = lerp(1.0, 0.58, lull);
    float sat_gain = lerp(1.0, 3.20, bank);

    MesoField m;
    m.bank = bank;
    if (use_clusters && !use_cold_pools)
    {
        float intensity = neyman_scott_intensity(tile_pos, w, seed) * lull_atten + 1.35 * bank;
        m.fill = saturate(base_cover * 0.05 + (1.0 - exp(-intensity * (1.20 * base_cover + 0.30) * sat_gain)));
        m.size_drive = clamp(0.62 * (intensity - 0.50) + 0.58 * bank - 0.18 * lull, -0.45, 1.52);
        m.guide = log(1.0 + intensity);
        m.age_bias = clamp(0.14 * saturate(1.0 - intensity) - 0.14 * saturate(intensity - 0.8) - 0.08 * bank, -0.26, 0.24);
        return m;
    }

    if (use_cold_pools)
    {
        float interior_survive, rim_sum, collision;
        sparse_cold_pools(tile_pos, w, seed, interior_survive, rim_sum, collision);
        // Inside dense banks, cold pools still punch localized dark-ground pockets without
        // wiping out the entire coalesced deck.
        float bank_survive = lerp(interior_survive, 1.0, 0.55 * bank);
        // Gust-front rims & collisions lift fresh young cumulus; cold-pool interiors bias
        // surviving clouds toward older, detached passive remnants.
        float cp_age = 0.34 * (1.0 - interior_survive) - 0.20 * saturate(rim_sum) - 0.14 * saturate(collision);
        if (use_clusters)
        {
            float ns = neyman_scott_intensity(tile_pos, w, seed);
            float activity = (ns * lull_atten + 1.45 * bank) * bank_survive
                + (0.68 * rim_sum + 0.62 * collision) * lerp(lull_atten, 1.20, bank);
            m.fill = saturate(base_cover * 0.05 + (1.0 - exp(-max(activity - 0.08, 0.0) * (1.15 * base_cover + 0.30) * sat_gain)));
            m.size_drive = clamp(0.58 * (activity - 0.52) + 0.22 * collision + 0.56 * bank - 0.18 * lull, -0.45, 1.52);
            m.guide = log(1.0 + activity);
            m.age_bias = clamp(cp_age + 0.10 * saturate(0.8 - activity) - 0.08 * bank, -0.30, 0.34);
            return m;
        }
        float bg_n = 0.65 * grad_noise_2d(tile_pos / (w * 2.8), 20, seed)
                   + 0.35 * grad_noise_2d(tile_pos / (w * 1.2), 21, seed);
        float base_bg = clamp(0.45 + 0.28 * bg_n, 0.08, 0.95);
        float activity = (base_bg * lull_atten + 1.25 * bank) * bank_survive
            + (0.82 * rim_sum + 0.72 * collision) * lerp(lull_atten, 1.20, bank);
        m.fill = saturate(base_cover * 0.06 + (1.0 - exp(-max(activity - 0.14, 0.0) * (1.25 * base_cover + 0.35) * sat_gain)));
        m.size_drive = clamp(0.58 * (activity - 0.52) + 0.25 * collision + 0.56 * bank - 0.18 * lull, -0.45, 1.52);
        m.guide = log(1.0 + activity);
        m.age_bias = clamp(cp_age + 0.10 * saturate(0.8 - activity) - 0.08 * bank, -0.30, 0.34);
        return m;
    }

    float g = kolmogorov_moisture(tile_pos, w, seed) + 0.85 * bank - 0.35 * lull;
    float s0 = lerp(0.95, -0.58, saturate(base_cover));
    float excess = g - s0;
    float active = smoothstep(-0.45, 0.55, excess);
    float deep = smoothstep(0.20, 1.35, excess);
    m.fill = lerp(base_cover * 0.06, saturate(base_cover * lerp(1.55, 2.20, bank)), active);
    m.size_drive = clamp(0.48 * excess + 0.14 * deep - 0.05 + 0.50 * bank - 0.16 * lull, -0.45, 1.48);
    m.guide = g;
    m.age_bias = clamp(-0.14 * deep + 0.14 * (1.0 - active) - 0.08 * bank, -0.24, 0.24);
    return m;
}

// A size between `sizes.x` and `sizes.y` for `unit` of [0, 1), so that the sizes of
// many fall as the size to the power -`sizes.z`.
float drawn_size(float3 sizes, float unit)
{
    float power = 1.0 - sizes.z;
    // To the power -1 the sizes' logarithms are even.
    if (abs(power) < 1e-3)
        return sizes.x * pow(sizes.y / sizes.x, unit);
    return pow(lerp(pow(sizes.x, power), pow(sizes.y, power), unit), 1.0 / power);
}

// Continuous broken (double) power law on [w_min, w_max] with a scale break at w_break
// (Neggers et al. 2003, Benner & Curry 1998, Mieslinger et al. 2019): shallow slope
// -beta1 below the break, steepening to -beta2 above it so giant clouds stay rare.
float broken_power_law(float w_min, float w_break, float w_max, float beta1, float beta2, float unit)
{
    if (w_break <= w_min || w_break >= w_max)
        return drawn_size(float3(w_min, w_max, beta1), unit);
    float a0 = w_min / w_break;
    float a1 = w_max / w_break;
    float p1 = 1.0 - beta1;
    float p2 = 1.0 - beta2;
    float i1 = abs(p1) < 1e-3 ? log(1.0 / a0) : (1.0 - pow(a0, p1)) / p1;
    float i2 = abs(p2) < 1e-3 ? log(a1) : (pow(a1, p2) - 1.0) / p2;
    float split = i1 / max(i1 + i2, 1e-6);
    if (unit < split)
        return drawn_size(float3(w_min, w_break, beta1), unit / max(split, 1e-6));
    return drawn_size(float3(w_break, w_max, beta2), (unit - split) / max(1.0 - split, 1e-6));
}

// Scale break of continental fair-weather cumulus in bench units (1600 m; lets 1.2-2.8 km
// mediocris populate the sky alongside smaller humilis before the steep tail).
static const float CUMULUS_SCALE_BREAK = 160.0;
// Steepening of the power-law exponent above the scale break (1.7 -> 3.05; Benner & Curry 1998: ~3.1).
static const float CUMULUS_POST_BREAK_STEEPEN = 1.35;

struct CumulusProposal
{
    bool holds;
    float2 pos_tiles;
    float width;
    float meso;
    float bank;
    float age_bias;
    uint priority;
    float fractus_draw;
    uint4 hash;
    uint4 drawn_class;
};

// A street wanders a quarter of its spacing either way, over this many spacings.
static const float STREET_WANDER_SPACINGS = 8.0;

// Base per-tile cumulus proposal (1x `mesoscale_field`, before uphill pull):
// multi-scale mesoscale density and patch-correlated broken power-law width.
CumulusProposal propose_cumulus_base(int2 tile, float2 widths)
{
    CumulusProposal p;
    uint seed = pool.counts.y;
    p.hash = pcg4d(uint4(uint2(tile), 0, seed));
    uint4 drawn = pcg4d(uint4(uint2(tile), 1, seed));
    p.drawn_class = pcg4d(uint4(uint2(tile), 4, seed));
    p.priority = drawn.z;
    p.fractus_draw = hash_unit(drawn.w);

    float2 p0 = float2(tile) + float2(p.hash.xy) / 4294967296.0;
    float base_cover = saturate(pool.cover.x);
    MesoField mf = mesoscale_field(p0, pool.cover.z, base_cover, seed);
    p.meso = mf.guide;
    p.bank = mf.bank;
    p.age_bias = mf.age_bias;
    float contrast = saturate(pool.cover.y / 1.5);

    float share = lerp(base_cover, mf.fill, contrast);
    if (bench.wind.z > 0.0)
    {
        float2 rolls = float2(dot(p0, bench.wind.xy), dot(p0, float2(-bench.wind.y, bench.wind.x))) / bench.wind.w;
        float wander = 0.5 * value_noise_2d(rolls / STREET_WANDER_SPACINGS, 28, seed) - 0.25;
        share *= 1.0 + bench.wind.z * cos(2.0 * PI * (rolls.y + wander));
    }
    p.holds = hash_unit(drawn.x) < share;

    float u_size = pow(max(hash_unit(p.drawn_class.x), 1e-6), exp(-2.05 * mf.size_drive * contrast));
    float beta1 = pool.sizes.z;
    float beta2 = beta1 + CUMULUS_POST_BREAK_STEEPEN;
    float scale_break = cumulus_canopy_mode() ? 120.0 : CUMULUS_SCALE_BREAK;
    p.width = broken_power_law(widths.x, scale_break, widths.y, beta1, beta2, u_size);
    p.pos_tiles = p0;
    return p;
}

// Applies gentle uphill pull along the spatial guide field so active bands pack into
// cohesive banks and chains. Deferred for neighbours until after priority & distance filters.
void apply_cumulus_pull(inout CumulusProposal p)
{
    float contrast = saturate(pool.cover.y / 1.5);
    if (!p.holds || contrast <= 1e-3)
        return;
    uint seed = pool.counts.y;
    float base_cover = saturate(pool.cover.x);
    float eps = 0.35;
    float mx = mesoscale_field(p.pos_tiles + float2(eps, 0.0), pool.cover.z, base_cover, seed).guide;
    float my = mesoscale_field(p.pos_tiles + float2(0.0, eps), pool.cover.z, base_cover, seed).guide;
    float2 grad = float2(mx - p.meso, my - p.meso) / eps;
    float glen = length(grad);
    if (glen > 1e-4)
    {
        float size_t = saturate((p.width - 90.0) / 130.0);
        float pull_max = lerp(0.65, 0.28, size_t);
        float pull = min(pull_max, glen * 1.55) * contrast;
        p.pos_tiles += (grad / glen) * pull;
    }
}

// Mound mediocris lose more water than volume. Apply only this fraction
// of the geometric retreat while keeping the full age for wisps and density.
static const float MEDIOCRIS_SHRINK = 0.35;

// A thread to a tile of the sky's square about the camera: the tiles lie on a grid
// the wind carries, so that a tile keeps its cloud, and with it the cloud's seed, size
// and place there, while the camera and the wind move. The clouds' lowest spheres lie
// level, whatever their sizes, and follow the planet's curve away from the bench
// frame's origin. A tile keeps its block of the pool, and its spheres there between
// the frames that grow them: those of its round and those whose record changed.
[shader("compute")]
[numthreads(64, 1, 1)]
void place_clouds(uint3 thread: SV_DispatchThreadID)
{
    // The second grid shares the exact weather, competition, size and
    // lifecycle draws below, but never enters the full sphere grow queue.
    // Padding at the end of a near-only dispatch must never touch the
    // cached distant grid when the near side is not a multiple of eight.
    uint far_first = (pool.counts.x + 63u) & ~63u;
    bool distant = thread.x >= far_first;
    uint side = distant ? uint(pool.drift.w) : pool.counts.z;
    uint id = distant ? thread.x - far_first : thread.x;
    if (id >= side * side)
        return;
    float edge = pool.sky.x;
    float2 camera = camera_bench().xz;
    int2 tile = sky_tile(camera) - int(side / 2) + int2(id % side, id / side);
    if (distant)
    {
        distant_mounds_target[distant_start(tile)] = 0.0;
        float r = length((float2(tile) + 0.5) * edge + pool.drift.xy - camera);
        if (r < 0.76 * near_radius() - 4.0 * edge || r > (0.5 * float(side) + 1.0) * edge)
            return;
    }
    uint block = sky_block(tile);
    float planet = PLANET_RADIUS / bench.origin.w;
    bool cumulus = sky_cumulus();
    uint4 hash;
    float2 at;
    float size;
    bool holds;
    float scale;
    float4 shape = float4(pool.cover.w, 0.0, 0.0, 0.0);
    bool fractus_patch = false;
    float lifecycle_stage = 0.5;
    float body_stage = 0.5;
    float base_lift = 0.0;
    uint4 water = uint4(0);
    float2 drawn_out = 0.0;

    if (cumulus)
    {
        uint classes_drawn = uint(pool.footprint.z);
        float2 widths = pool.classes[0].xy;
        for (uint k = 1; k < classes_drawn; k++)
            widths = float2(min(widths.x, pool.classes[3 * k].x), max(widths.y, pool.classes[3 * k].y));
        CumulusProposal self = propose_cumulus_base(tile, widths);
        apply_cumulus_pull(self);
        hash = self.hash;
        holds = self.holds;
        at = self.pos_tiles * edge + pool.drift.xy;

        // Minimal dead-center anti-stacking over the 5x5 tile neighbourhood: prevents two
        // updraft cores from coinciding while allowing neighbours along convergence ridges
        // to overlap their flanks, chain, and merge (short-range pair correlation g(r) > 1).
        if (holds)
        {
            for (int dy = -2; dy <= 2 && holds; dy++)
            {
                for (int dx = -2; dx <= 2; dx++)
                {
                    if (dx == 0 && dy == 0)
                        continue;
                    CumulusProposal other = propose_cumulus_base(tile + int2(dx, dy), widths);
                    if (!other.holds)
                        continue;
                    if (!(other.width > self.width || (other.width == self.width && other.priority > self.priority)))
                        continue;
                    float bank_pair = max(self.bank, other.bank);
                    float keep_out = (self.width > 80.0 && other.width > 80.0)
                        ? lerp(0.28, 0.17, bank_pair) * (self.width + other.width)
                        : lerp(0.20, 0.14, bank_pair) * (self.width + other.width);
                    // Uphill pull moves `other` by at most 0.65 tiles; skip gradient if already out of range.
                    if (length(self.pos_tiles - other.pos_tiles) * edge >= keep_out + 0.66 * edge)
                        continue;
                    apply_cumulus_pull(other);
                    float dist = length(self.pos_tiles - other.pos_tiles) * edge;
                    if (dist < keep_out)
                    {
                        holds = false;
                        break;
                    }
                }
            }
        }

        // Distant fractus patches are below a voxel at this scale.
        if (distant && !holds)
            return;
        float width = self.width;
        // Stage runs from growing (0) through mature (0.5) to passive (1).
        // Large multi-pulse clouds resist horizontal shrinkage, while small
        // single-pulse clouds can lose much of their footprint.
        water = pcg4d(uint4(uint2(tile), 3, pool.counts.y));
        float contrast = saturate(pool.cover.y / 1.5);
        float size_t = saturate((width - 80.0) / 180.0);
        float raw_stage = saturate(hash_unit(water.w) + self.age_bias * contrast);
        lifecycle_stage = raw_stage * lerp(1.0, 0.60, size_t);
        float decay_shrink = smoothstep(0.55, 1.0, lifecycle_stage);
        width = max(width * lerp(1.0, 0.58, decay_shrink), widths.x);

        uint holding[CUMULUS_CLASSES];
        uint held = 0;
        for (uint k = 0; k < classes_drawn; k++)
        {
            if (width >= pool.classes[3 * k].x && width <= pool.classes[3 * k].y)
                holding[held++] = k;
        }
        bool canopy = cumulus_canopy_mode();
        uint kind = holding[min(uint(hash_unit(self.drawn_class.y) * float(held)), held - 1)];
        if (!canopy && held == 2u && holding[0] == 0u && holding[1] == 1u)
        {
            // Smooth transition across [550, 1400 m] overlap biased by mesoscale regime & age
            // so smaller/older clouds favor plump humilis pads while larger active ones grow into mediocris.
            float p_med = saturate(smoothstep(55.0, 140.0, width) + 0.12 * self.bank - 0.14 * lifecycle_stage);
            kind = hash_unit(self.drawn_class.y) < p_med ? 1u : 0u;
        }
        // Restore width after the draw so the humilis/mediocris mix stays
        // fixed. Only occupied tiles keep this class through patch placement.
        bool mound_mediocris = holds && !canopy && kind == 1u;
        if (mound_mediocris)
            width = lerp(self.width, width, MEDIOCRIS_SHRINK);
        float4 turrets = pool.classes[3 * kind + 2];
        float turret_width = min(lerp(turrets.x, turrets.y, hash_unit(self.drawn_class.z)), width);
        scale = 0.5 * width / RECIPE_HALF_WIDTH;
        size = scale / pool.sky.z;
        float2 depths = pool.classes[3 * kind].zw;
        float2 per_width = pool.classes[3 * kind + 1].xy;
        float shallowest = 1.0 - bench.cumulus_domes.z;
        float depth_u = hash_unit(self.drawn_class.w);
        if (mound_mediocris)
        {
            // Balanced right-skewed depth distribution (NaN-free): ~65% rolling banks &
            // stepped fortresses, ~35% bolder heroic mediocris towers with zero flat ceiling.
            depth_u = lerp(depth_u, depth_u * sqrt(depth_u), 0.28);
        }
        float class_depth = clamp(width * lerp(shallowest * per_width.x, per_width.y, depth_u), shallowest * depths.x, depths.y);
        // Entrainment-aware depth modulation on narrow mediocris (600-1450 m) so small
        // mediocris don't grow into skinny vertical chimneys.
        float size_entrain = mound_mediocris ? lerp(0.68, 1.0, smoothstep(60.0, 145.0, width)) : 1.0;
        class_depth *= size_entrain;
        // A cloud grows as deep as its width lets it, or to the inversion and as far
        // past it as its updraft's speed carries it against the inversion's stability.
        float depth = min(bench.cumulus_girths.w * class_depth, bench.cumulus_sides.w + bench.cumulus_pulses.w * updraft_speed(0.5 * width));
        // Sample after competition so scraps never displace a growing mound.
        // Neighbouring clear tiles share a patch field in the drifting sky grid.
        float patch_chance = saturate(bench.advection_shape.y);
        if (!canopy && !holds && patch_chance > 0.0 && bench.cumulus_fractus.x > 0.0)
        {
            float moisture = value_noise_2d(self.pos_tiles / max(pool.cover.z, 1.0), 108, pool.counts.y);
            // Keep the gaps between moist pockets clear while allowing a
            // cluster of adjacent tiles to carry full patches in a wet pocket.
            float patch = lerp(0.20, smoothstep(0.52, 0.80, moisture), contrast);
            // Thin out the fragments as the sky clears. Below one strand,
            // fade their occurrence continuously to zero.
            float chance = patch_chance * patch * saturate(2.5 * pool.cover.x) * saturate(bench.cumulus_fractus.x);
            fractus_patch = self.fractus_draw < chance;
            if (fractus_patch)
            {
                holds = true;
                lifecycle_stage = hash_range(water.w, 0.46, 0.85);
                width = edge;
                scale = 0.5 * width / RECIPE_HALF_WIDTH;
                size = scale / pool.sky.z;
                // Give shreds a common shallow layer for the lift and wisp
                // falloff, independent of the rejected mound's dimensions.
                depth = 4.5 * bench.cumulus_fractus.z;
                kind = 0u;
                turret_width = 0.0;
            }
        }
        // Large banks shed ribbons before their cores disperse. Restore the
        // oldest ages after classification, keeping the surviving updrafts
        // halfway between the size-limited age and the age of the flanks.
        body_stage = lifecycle_stage;
        if (mound_mediocris)
        {
            lifecycle_stage = lerp(lifecycle_stage, raw_stage, smoothstep(0.64, 0.84, raw_stage));
            body_stage = lerp(body_stage, lifecycle_stage, 0.5);
        }
        float sized = fractus_patch ? 1.0 : min(SIZED_DEPTH * class_depth / depth, 1.0);
        float depth_loss = 0.28 * (mound_mediocris ? MEDIOCRIS_SHRINK : 1.0);
        float life_depth = lerp(0.88, 1.08, smoothstep(0.0, 0.38, body_stage))
            * lerp(1.0, 1.0 - depth_loss, smoothstep(0.55, 1.0, body_stage));
        depth *= life_depth;
        // Passive/decaying clouds detach from the LCL and evaporate from the bottom up.
        base_lift = smoothstep(0.58, 1.0, body_stage) * min(0.26 * depth, 14.0);
        shape = float4(sized, float(kind), depth, turret_width);
        // How far the shear carries its top per length it rises.
        drawn_out = bench.shear.xy * depth / updraft_speed(0.5 * width);
    }
    else
    {
        hash = pcg4d(uint4(uint2(tile), 0, pool.counts.y));
        uint4 drawn = pcg4d(uint4(uint2(tile), 1, pool.counts.y));
        at = (float2(tile) + float2(hash.xy) / 4294967296.0) * edge + pool.drift.xy;
        size = drawn_size(pool.sizes.xyz, hash_unit(drawn.y));
        float share = saturate(pool.cover.x + pool.cover.y * (2.0 * cover_patch(float2(tile) + 0.5, pool.cover.z, pool.counts.y) - 1.0));
        holds = hash_unit(drawn.x) < share;
        scale = pool.sky.z * size;
    }

    // A cloud's length lies any way in still air and along the shear the more it
    // draws the cloud out.
    float drawn_turn = float(hash.z) / 4294967296.0 * 2.0 * PI;
    float2 length_way = float2(cos(drawn_turn), -sin(drawn_turn)) + (cumulus && !cumulus_canopy_mode() ? 0.35 : 1.0) * drawn_out;
    float turn = -atan2(length_way.y, length_way.x);
    float curve = dot(at, at) / (2.0 * planet);
    CloudRecord record;
    record.place = float4(at.x, pool.sky.y + ROW_DEPTH * ((cumulus ? 0.0 : scale) - pool.sky.z) - curve + base_lift, at.y, scale);
    float4 profile = float4(0.0);
    if (cumulus)
    {
        // Cloud-core adiabatic liquid-water fraction: fresh updrafts (~0.65-0.95),
        // mature mixed cores (~0.35-0.55), decaying surviving knots (~0.18-0.28);
        // local intra-cloud decay further thins flanks and older pulses down to ~0.05-0.08.
        float f0_base = 0.85 * exp(-1.35 * body_stage);
        float f0 = clamp(f0_base * lerp(0.78, 1.22, hash_unit(water.x)), 0.08, pool.water.y);
        // Airmass-coherent droplet number with modest cloud-to-cloud spread and dilution in decay.
        float sky_n = exp(lerp(log(1.2e8), log(4.2e8), hash_unit(pcg4d(uint4(0, 0, 97, pool.counts.y)).x)));
        float droplets = clamp(sky_n * exp(lerp(-0.55, 0.55, hash_unit(water.z))) * lerp(1.0, 0.55, body_stage), pool.droplets.x, pool.droplets.y);
        profile = float4(record.place.y, f0, droplets, lerp(pool.water.z, pool.water.w, hash_unit(water.y)));
    }
    if (distant)
    {
        make_distant_mound(tile, record.place, float2(cos(turn), sin(turn)), hash.w, shape, profile, camera);
        return;
    }
    if (pool.drift.w > 0.0 && distance(at, camera) > near_radius() + 2.0 * edge)
        holds = false;

    // Quantize distance-based sphere LOD to 32-sphere steps with hysteresis against the
    // held cloud record so smooth camera translation does not invalidate hundreds of
    // clouds every frame.
    float away = distance(at, camera) / size;
    float thinned = away <= pool.far.x ? 0.0 : away >= pool.far.y ? 1.0 : (away - pool.far.x) / (pool.far.y - pool.far.x);
    // A cumulus of finer spheres or deeper than `SIZED_DEPTH` scales its sphere budget up
    // to `CLOUD_SPHERES_MAX` so taller clouds stack more spheres without truncating columns.
    float depth_fineness = cumulus ? min(cumulus_fineness() / max(shape.x, 0.35), float(COARSE_SPHERE_BASE) / float(CUMULUS_SPHERES)) : 1.0;
    float2 kept_spheres = cumulus
        ? min(float2(float(COARSE_SPHERE_BASE), depth_fineness * pool.far.z), float(COARSE_SPHERE_BASE))
        : min(depth_fineness * float2(CUMULUS_SPHERES + COARSE_SPHERES_MAX, pool.far.z), float(CLOUD_SPHERES_MAX));
    // A ribbon patch uses at most 64 segments across all cascades.
    if (fractus_patch)
        kept_spheres = min(kept_spheres, float(COARSE_SPHERES_MAX));
    float raw_spheres = lerp(kept_spheres.x, kept_spheres.y, thinned);
    float step_sz = 32.0;
    float q_spheres = clamp(round(raw_spheres / step_sz) * step_sz, kept_spheres.y, kept_spheres.x);
    float span = log(pool.sizes.y / pool.sizes.x);
    record.shape = cumulus ? shape : float4(pool.cover.w, span > 0.0 ? log(size / pool.sizes.x) / span : 0.0, 0.0, 0.0);
    uint lifecycle_code = cumulus ? encode_lifecycle(lifecycle_stage) : 0u;
    if (fractus_patch)
        lifecycle_code |= FRACTUS_PATCH;
    CloudRecord held = cloud_records_target[block];
    bool same_cloud = all(held.place == record.place) && held.seed.x == hash.w && held.seed.z == pool.counts.w
        && held.seed.w == lifecycle_code && all(held.shape == record.shape);
    uint target_whole = holds ? uint(q_spheres) : 0u;
    if (holds && same_cloud && held.seed.y > 0u && abs(raw_spheres - float(held.seed.y)) < 0.75 * step_sz)
        target_whole = held.seed.y;
    record.turn = float4(cos(turn), sin(turn), 0.0, 1.0);
    record.seed = uint4(hash.w, target_whole, pool.counts.w, lifecycle_code);
    bool same = all(held.place == record.place) && all(held.turn == record.turn) && all(held.seed == record.seed) && all(held.shape == record.shape);
    bool round_grow = pool.grow.y > 0 && (block % pool.grow.y == pool.grow.x);
    bool want_grow = !same || round_grow;
    uint budget = pool.grow.z;
    bool allowed = want_grow;
    if (!same && budget > 0)
    {
        uint taken;
        InterlockedAdd(cloud_grows_target[pool.grow.w], 1, taken);
        if (taken >= budget)
            allowed = false;
    }
    cloud_grows_target[block] = allowed ? 1 : 0;
    if (allowed || same)
    {
        cloud_records_target[block] = record;
        if (cumulus)
            cloud_profiles_target[block] = profile;
    }
}

// A step of non-cumulus growth.
struct GrowStep
{
    uint wanted;
    float2 radii;
    float cos_min;
    float exposed_min;
};

static const uint GROW_STEPS = 4;
static const GrowStep grow_steps[GROW_STEPS] = {
    { 10, float2(0.65, 0.95), 0.35, 0.35 },
    { 6, float2(0.3, 0.5), 0.0, 0.4 },
    { 34, float2(0.3, 0.5), -0.25, 0.4 },
    { 60, float2(0.13, 0.24), -0.3, 0.45 },
};

// The rows of the recipe's own cloud.
static const uint ROWS = 2;
static const float ROW_APART = 1.8;
static const float ROW_HALF_LENGTH = 3.2;
static const float ROW_STAGGER = 0.5;
static const uint TOWER_SPHERES = 3;
static const float4 tower[TOWER_SPHERES] = { float4(0.8, 2.6, 0.2, 0.85), float4(1.0, 3.5, 0.1, 0.7), float4(1.15, 4.25, 0.25, 0.55) };
static const float TOWER_REST = tower[0].y - tower[0].w;
static const float TOWER_RISE = (tower[1].y - tower[0].y) / tower[0].w;
static const uint VARIED_ROWS_MAX = 3;
static const uint VARIED_TOWERS_MAX = 3;
static const uint VARIED_TOWER_SPHERES_MAX = 6;
static const uint BASE_FITS = 3;
static const uint COLUMN_SPHERES_MAX = 24;
static const uint VARIED_TOWERS_SPHERES_MAX = 12;

static const float VARIED_ROW_RADIUS = 0.5 * (ROW_RADII.x + ROW_RADII.y);
static const float RECIPE_HALF_WIDTH = 0.5 * ROW_APART * float(ROWS - 1) + VARIED_ROW_RADIUS;

// A cumulus's footprint: the thermals that merged into its base, each an ellipse,
// its middle in xy and its half extents in zw, the largest first.
static const uint THERMALS_MAX = 10;
static const uint BITES_MAX = 2;
static const uint FRACTUS_SPHERES = 5;
static const float FRACTUS_SHRINK = 0.5;
static const float FRACTUS_WANDER = 0.6;

// How high a thermal's dome stands over `across`, in the thermal's half extents
// from its middle, of its height over `apex`.
float thermal_dome(float2 across, float2 apex)
{
    float2 from = across - apex;
    float along = dot(apex, from);
    float span = dot(from, from);
    float out_r = span > 0.0 ? span / (sqrt(along * along + span * (1.0 - dot(apex, apex))) - along) : 0.0;
    // Shift exponent past 1.0 so the analytical dome slope stays finite at the rim
    // instead of forming vertical-walled ellipsoids on compact mediocris.
    return pow(saturate(1.0 - out_r * out_r), bench.cumulus_domes.y + 0.38);
}

struct Footprint
{
    float4 thermals[THERMALS_MAX];
    float rises[THERMALS_MAX];
    float2 apexes[THERMALS_MAX];
    // Concave entrainment bay cutouts on the outer flank: xy = centre, z = radius, w = active.
    float4 bites[BITES_MAX];
    float tallest;
    // How far the shear carries the cloud's top per length it rises, 1 at most.
    float2 lee;
    uint count;
    uint bite_count;
    // Three bits per thermal, with at most eight roots in the mound layout.
    uint parent_bits;

    // Smooth bite factor in [0, 1]: 0 inside a carved concave bay, ramping smoothly to 1
    // over a transition rim so bays taper organically instead of cutting vertical cliffs.
    float bite_mask(float2 p)
    {
        float mask = 1.0;
        for (uint b = 0; b < bite_count; b++)
        {
            float4 bite = bites[b];
            float d = distance(p, bite.xy);
            float t = saturate((d - bite.z) / max(0.38 * bite.z, 1e-4));
            mask = min(mask, t * t * (3.0 - 2.0 * t));
        }
        return mask;
    }

    // Whether 2D point `p` lies inside any thermal ellipse shrunk by `shrink` and outside bays.
    bool inside_shrunk(float2 p, float shrink)
    {
        for (uint b = 0; b < bite_count; b++)
        {
            if (distance(p, bites[b].xy) < bites[b].z)
                return false;
        }
        for (uint k = 0; k < count; k++)
        {
            float4 thermal = thermals[k];
            float2 half_ext = max(thermal.zw - shrink, 0.22 * thermal.zw);
            float2 rel = (p - thermal.xy) / half_ext;
            if (dot(rel, rel) <= 1.0)
                return true;
        }
        return false;
    }

    // Analytical merged dome height in [0, 1] at 2D point `p` (0 outside all thermals or
    // inside a carved bay), plus the owning thermal index `owner` and normalized `dome_val`.
    float envelope(float2 p, float margin, out uint owner, out float dome_val)
    {
        float bmask = bite_mask(p);
        if (bmask <= 0.0)
        {
            owner = 0;
            dome_val = 0.0;
            return 0.0;
        }
        float best = 0.0;
        owner = 0;
        dome_val = 0.0;
        for (uint k = 0; k < count; k++)
        {
            float4 thermal = thermals[k];
            float2 shrunk = max(thermal.zw - margin, 1e-4);
            float2 rel_m = (p - thermal.xy) / shrunk;
            if (dot(rel_m, rel_m) > 1.0)
                continue;
            float2 across = (p - thermal.xy) / thermal.zw;
            float d = thermal_dome(across, apexes[k]);
            float h = d * (rises[k] / max(tallest, 1e-5));
            if (h > best)
            {
                best = h;
                owner = k;
                dome_val = d;
            }
        }
        dome_val *= bmask;
        return best * bmask;
    }

    // Normalized inward shelter from the clear-air outline in [0, 1]: 1 deep inside any
    // thermal ellipse, 0 at the cloud's outer rim or inside a carved entrainment bay.
    // Unlike `envelope`, this does not penalize secondary thermals for having lower `rises`.
    float rim_shelter(float2 p)
    {
        float bmask = bite_mask(p);
        if (bmask <= 0.0)
            return 0.0;
        float best = 0.0;
        for (uint k = 0; k < count; k++)
        {
            float4 th = thermals[k];
            float rho = length((p - th.xy) / max(th.zw, 1e-4));
            best = max(best, saturate(1.0 - rho));
        }
        return best * bmask;
    }

    // Populates groupshared `canopy_bubbles[0..canopy_bubble_count)`, `canopy_lobes[]`, and
    // `canopy_steep[]` with a cohesive, irregular, multi-headed convective canopy anchored
    // to the cloud's merged thermal ellipses (called by thread/lane 0 before sync):
    //   Tier 0: Broad merged body mounds spanning every thermal so adjacent thermals fuse
    //           into one solid, chunky convective mass (NEVER isolated standing fingers).
    //   Tier 1: An asymmetric, competing 4-head active summit cluster on thermal 0 plus
    //           off-axis stepped buttresses — producing jagged, broad-crested, uneven
    //           cauliflower peaks instead of symmetric ballpoint pyramids.
    //   Tier 2: Optional broad 2-head secondary turret cluster on at most one vigorous
    //           secondary thermal (large clouds only), never a row of isolated fingers.
    //   Tier 3: Tightly overlapping asymmetric side-ledge & upper-flank cauliflower turrets
    //           sculpting deep crevices, stepped overhangs, and irregular crown profiles.
    void build_shared_bubbles(uint seed, float min_r, float span)
    {
        uint n = 0;
        float4 th0 = thermals[0];
        float core_r = min(th0.z, th0.w);
        float2 core_xy = th0.xy;
        float2 apex0 = core_xy + apexes[0] * th0.zw;
        // Shift active primary convection gently upshear (opposite `lee`) while keeping the
        // primary crown well inside the base footprint so tallest towers sit over the interior
        // rather than flush against the outer base edge.
        float2 upshear_bias = -0.12 * lee * core_r;
        float2 crown_center = apex0 + upshear_bias;
        float2 rel_crown = (crown_center - core_xy) / max(th0.zw, 1e-4);
        if (length(rel_crown) > 0.28)
            crown_center = core_xy + 0.28 * normalize(rel_crown) * th0.zw;
        float sh_crown = rim_shelter(crown_center);
        if (sh_crown < 0.50)
            crown_center = lerp(core_xy, crown_center, saturate(sh_crown / 0.50));

        uint4 h_cloud = pcg4d(uint4(0, seed, 40, 0));
        float main_max_h = lerp(0.84, 1.00, hash_unit(h_cloud.y));
        float crest_ang = hash_range(h_cloud.w, 0.0, 2.0 * PI);
        float2 crest_dir = float2(cos(crest_ang), sin(crest_ang));
        float2 crest_perp = float2(-crest_dir.y, crest_dir.x);

        // Enforce a generous physical minimum radius on crown turrets so every peak spans
        // multiple columns and forms a broad, irregular, multi-headed cauliflower mass.
        float r_crown_lo = max(max(min_r, 0.36 * core_r), min(0.32 * span, 0.44 * core_r));
        float r_crown_hi = max(0.54 * core_r, r_crown_lo);

        // --- Tier 1: Competing asymmetric multi-head crown cluster (4 heads, NO pyramid & NO flat loaf!) ---
        // Arrange 4 overlapping convective heads with genuine asymmetric height stagger & clefts
        // along an irregular bent crest, pulled inward from the base perimeter so the tallest
        // mediocris peaks rise from the interior rather than right on the outer edge.
        float r_base_head = clamp(lerp(0.38, 0.49, hash_unit(h_cloud.z)) * core_r, r_crown_lo, r_crown_hi);
        float2 primary_pos = crown_center;
        for (uint c = 0; c < 4 && n < CANOPY_BUBBLES_MAX; c++)
        {
            uint4 hc = pcg4d(uint4(c, seed, 41, 0));
            float rc = clamp(r_base_head * lerp(0.72, 1.04, hash_unit(hc.y)), r_crown_lo, r_crown_hi);
            float2 pc;
            float h_lo, h_hi;
            if (c == 0)
            {
                pc = crown_center + lerp(0.05, 0.16, hash_unit(hc.x)) * r_base_head * crest_dir;
                h_lo = 0.86;
                h_hi = 1.00;
            }
            else if (c == 1)
            {
                // Competing second crest head: sometimes nearly equal (creating a ragged twin peak
                // with a central notch), sometimes a bold 70-88% stepped shoulder.
                float along = -lerp(0.46, 0.76, hash_unit(hc.x)) * 0.5 * (r_base_head + rc);
                float side = hash_range(hc.z, -0.34, 0.34) * rc;
                pc = crown_center + along * crest_dir + side * crest_perp;
                h_lo = 0.70;
                h_hi = 0.96;
            }
            else if (c == 2)
            {
                // Off-axis third irregular sub-peak carving an asymmetric L / Y silhouette.
                float side_sign = (hash_unit(h_cloud.x) < 0.5) ? 1.0 : -1.0;
                float along = hash_range(hc.x, -0.40, 0.40) * rc;
                float side = side_sign * lerp(0.44, 0.76, hash_unit(hc.z)) * 0.5 * (r_base_head + rc);
                pc = crown_center + along * crest_dir + side * crest_perp;
                h_lo = 0.52;
                h_hi = 0.86;
            }
            else
            {
                // Bold asymmetric upper flank prong / stepped shoulder jutting off one side.
                float ang = crest_ang + hash_range(hc.x, 1.1, 5.2);
                float dist_c = lerp(0.54, 0.88, hash_unit(hc.z)) * r_base_head;
                pc = crown_center + dist_c * float2(cos(ang), sin(ang));
                h_lo = 0.40;
                h_hi = 0.72;
            }
            // Pull exposed crown heads partway inward toward the sheltered core instead of
            // dropping them, preserving 4-head peak irregularity while keeping tall towers off the rim.
            float min_sh = (c == 0) ? 0.50 : ((c <= 2) ? 0.40 : 0.30);
            float sh = rim_shelter(pc);
            if (sh < min_sh)
            {
                float pull = saturate((min_sh - sh) / max(1.0 - sh, 0.20));
                pc = lerp(pc, core_xy, min(pull * 0.72, 0.64));
                sh = rim_shelter(pc);
            }
            if (c > 0 && sh <= 0.22)
                continue;
            float2 rel_c = pc - core_xy;
            float shear_mod = clamp(1.0 - 0.24 * dot(lee, rel_c / max(length(rel_c), 1e-4)), 0.66, 1.14);
            // Full unpenalized height once inside `sh >= 0.46` so all 4 competing crown heads
            // stay multi-headed and irregular instead of collapsing to a lone center knob.
            float sh_mod = lerp(0.46, 1.0, smoothstep(0.18, 0.46, sh));
            float h_val = clamp(lerp(h_lo, h_hi, hash_unit(hc.w)) * main_max_h * sh_mod * shear_mod, 0.24, 1.00);
            // Strict aspect-ratio cap prevents skinny fingers on tall depths.
            h_val = min(h_val, (2.25 * rc) / max(span, 1e-4));
            if (c == 0)
                primary_pos = pc;
            uint4 hp = pcg4d(uint4(c, seed, 42, 0));
            float p2 = hash_range(hp.x, 0.0, 2.0 * PI);
            float p3 = hash_range(hp.y, 0.0, 2.0 * PI);
            canopy_bubbles[n] = float4(pc, rc, h_val);
            canopy_lobes[n] = float4(cos(p2), sin(p2), cos(p3), sin(p3));
            // Natural convective super-paraboloid `(1 - u^2.3)^p`: neither conical pyramids
            // nor flat rectangular loaves.
            canopy_steep[n] = lerp(0.50, 0.70, hash_unit(hp.z));
            n++;
        }

        // 3 asymmetric stepped mid-flank buttress bulges wrapping thermal 0 unevenly
        // (biased toward one side so the opposite flank forms a dramatic steep notch).
        float bias_ang = crest_ang + hash_range(pcg4d(uint4(2, seed, 40, 0)).x, -1.6, 1.6);
        for (uint c = 0; c < 3 && n < CANOPY_BUBBLES_MAX; c++)
        {
            uint4 hc = pcg4d(uint4(c + 8, seed, 41, 0));
            float ang = bias_ang + hash_range(hc.x, -1.45, 1.45) + float(c) * 1.15;
            float rc = clamp(lerp(0.40, 0.56, hash_unit(hc.y)) * core_r, min_r, max(0.58 * core_r, min_r));
            float dist_c = lerp(0.50, 0.86, hash_unit(hc.z)) * core_r;
            float2 pc = primary_pos + dist_c * float2(cos(ang), sin(ang));
            float sh = rim_shelter(pc);
            if (sh <= 0.18)
                continue;
            float2 rel_c = pc - core_xy;
            float shear_mod = clamp(1.0 - 0.24 * dot(lee, rel_c / max(length(rel_c), 1e-4)), 0.62, 1.12);
            float hc_val = clamp(lerp(0.38, 0.66, hash_unit(hc.w)) * lerp(0.40, 1.0, smoothstep(0.14, 0.54, sh)) * shear_mod, 0.20, 0.70);
            hc_val = min(hc_val, (2.00 * rc) / max(span, 1e-4));
            uint4 hp = pcg4d(uint4(c + 8, seed, 42, 0));
            float p2 = hash_range(hp.x, 0.0, 2.0 * PI);
            float p3 = hash_range(hp.y, 0.0, 2.0 * PI);
            canopy_bubbles[n] = float4(pc, rc, hc_val);
            canopy_lobes[n] = float4(cos(p2), sin(p2), cos(p3), sin(p3));
            canopy_steep[n] = lerp(0.56, 0.76, hash_unit(hp.z));
            n++;
        }

        // --- Tier 0 / Tier 2: Broad, deeply overlapping body mounds across ALL thermals ---
        // Every thermal gets a WIDE body mound (0.64..0.86 * th_r) that bridges seamlessly
        // across thermal junctions so isolated standing fingers CANNOT form. On larger clouds,
        // at most ONE vigorous secondary thermal grows a broad 2-head secondary turret cluster;
        // remaining thermals form low ragged aprons and terraced skirts around the tall core.
        uint sec_turret_k = (count >= 4 && hash_unit(pcg4d(uint4(3, seed, 40, 0)).x) < 0.48)
            ? (1u + (pcg4d(uint4(3, seed, 40, 0)).y % min(count - 1u, 2u)))
            : 99u;
        for (uint k = 0; k < count && n < 22; k++)
        {
            float4 th = thermals[k];
            float th_r = min(th.z, th.w);
            float th_strength = rises[k] / max(tallest, 1e-5);
            uint4 hk = pcg4d(uint4(k, seed, 43, 0));
            float2 p_body = th.xy + 0.14 * apexes[k] * th.zw - 0.08 * lee * th_r;
            float sh = rim_shelter(p_body);
            if (sh <= 0.12)
                continue;
            // Broad body mound fusing adjacent thermals cleanly together.
            float r_body = clamp(lerp(0.68, 0.90, hash_unit(hk.x)) * th_r, max(min_r, 0.48 * th_r), max(0.92 * th_r, min_r));
            float2 rel = p_body - core_xy;
            float shear_mod = clamp(1.0 - 0.22 * dot(lee, rel / max(length(rel), 1e-4)), 0.62, 1.12);
            float rim_mod = lerp(0.40, 1.0, smoothstep(0.10, 0.52, sh));
            float h_body;
            if (k == 0)
                h_body = lerp(0.40, 0.58, hash_unit(hk.y));
            else if (k == sec_turret_k)
                h_body = lerp(0.46, 0.68, hash_unit(hk.y)) * lerp(th_strength, 1.0, 0.36);
            else
                h_body = lerp(0.12, 0.34, hash_unit(hk.y)) * lerp(th_strength, 1.0, 0.24);
            h_body = clamp(h_body * rim_mod * shear_mod, 0.10, 0.72);
            h_body = min(h_body, (1.80 * r_body) / max(span, 1e-4));

            uint4 hp = pcg4d(uint4(k, seed, 44, 0));
            float p2 = hash_range(hp.x, 0.0, 2.0 * PI);
            float p3 = hash_range(hp.y, 0.0, 2.0 * PI);
            canopy_bubbles[n] = float4(p_body, r_body, h_body);
            canopy_lobes[n] = float4(cos(p2), sin(p2), cos(p3), sin(p3));
            canopy_steep[n] = lerp(0.58, 0.78, hash_unit(hp.z));
            n++;

            // Only the selected vigorous secondary thermal spawns 2 competing broad upper heads
            // (so secondary peaks also read as irregular multi-headed crests, never a lone finger).
            if (k == sec_turret_k && n + 1 < 22)
            {
                float sang0 = hash_range(hk.z, 0.0, 2.0 * PI);
                for (uint m = 0; m < 2 && n < 22; m++)
                {
                    uint4 hs = pcg4d(uint4(k * 2u + m, seed, 45, 0));
                    float sang = sang0 + float(m) * hash_range(hs.x, 2.2, 3.6);
                    float r_sub = clamp(r_body * lerp(0.54, 0.72, hash_unit(hs.y)), max(min_r, 0.38 * th_r), r_body);
                    float2 p_sub = p_body + lerp(0.20, 0.42, hash_unit(hs.z)) * r_body * float2(cos(sang), sin(sang));
                    float sh_s = rim_shelter(p_sub);
                    if (sh_s < 0.32)
                    {
                        p_sub = lerp(p_sub, p_body, 0.55);
                        sh_s = rim_shelter(p_sub);
                    }
                    if (sh_s <= 0.18)
                        continue;
                    float h_sub = clamp(h_body * lerp(1.02, 1.22, hash_unit(hs.w)) * lerp(0.46, 1.0, smoothstep(0.16, 0.52, sh_s)), 0.30, 0.84);
                    h_sub = min(h_sub, (2.05 * r_sub) / max(span, 1e-4));
                    uint4 hps = pcg4d(uint4(k * 2u + m, seed, 48, 0));
                    float sp2 = hash_range(hps.x, 0.0, 2.0 * PI);
                    float sp3 = hash_range(hps.y, 0.0, 2.0 * PI);
                    canopy_bubbles[n] = float4(p_sub, r_sub, h_sub);
                    canopy_lobes[n] = float4(cos(sp2), sin(sp2), cos(sp3), sin(sp3));
                    canopy_steep[n] = lerp(0.46, 0.62, hash_unit(hps.z));
                    n++;
                }
            }
        }

        // --- Tier 3: Tightly overlapping asymmetric side-ledge & upper-crest cauliflower turrets ---
        // Attached tightly (`off = 0.44..0.78 * par.z`) to tall bubbles so they carve deep
        // crevices, stepped ledges, and ragged peak silhouettes without ever standing alone
        // or pushing tall cliffs onto the outer base rim.
        uint parent_end = n;
        for (uint s = 0; s < 10 && n < CANOPY_BUBBLES_MAX && parent_end > 0; s++)
        {
            uint4 hs = pcg4d(uint4(s, seed, 46, 0));
            uint p_idx = (s < 6) ? (s % min(parent_end, 4u)) : (hs.x % parent_end);
            float4 par = canopy_bubbles[p_idx];
            if (par.w < 0.36)
                continue;
            float ang = float(s) * (PI * GOLDEN_TURN) + hash_range(hs.y, -0.45, 0.45);
            bool is_crown = (s < 4) && (par.w > 0.66);
            float r_sub = clamp(par.z * (is_crown ? lerp(0.46, 0.66, hash_unit(hs.z)) : lerp(0.42, 0.64, hash_unit(hs.z))), min_r, max(0.44 * core_r, min_r));
            float off = (is_crown ? lerp(0.36, 0.58, hash_unit(hs.w)) : lerp(0.46, 0.74, hash_unit(hs.w))) * par.z;
            float2 ps = par.xy + off * float2(cos(ang), sin(ang));
            float sh = rim_shelter(ps);
            if (sh <= (is_crown ? 0.24 : 0.16))
                continue;
            uint4 hp = pcg4d(uint4(s, seed, 47, 0));
            float rim_mod = lerp(0.40, 1.0, smoothstep(0.14, 0.54, sh));
            float h_sub = is_crown
                ? clamp(par.w * lerp(0.74, 0.96, hash_unit(hp.x)) * lerp(0.60, 1.0, rim_mod), 0.34, 0.94)
                : clamp(par.w * lerp(0.42, 0.76, hash_unit(hp.x)) * rim_mod, 0.18, 0.74);
            h_sub = min(h_sub, (1.95 * r_sub) / max(span, 1e-4));
            float p2 = hash_range(hp.y, 0.0, 2.0 * PI);
            float p3 = hash_range(hp.z, 0.0, 2.0 * PI);
            canopy_bubbles[n] = float4(ps, r_sub, h_sub);
            canopy_lobes[n] = float4(cos(p2), sin(p2), cos(p3), sin(p3));
            canopy_steep[n] = lerp(0.48, 0.68, hash_unit(hp.w));
            n++;
        }
        canopy_bubble_count = n;
    }

    // Evaluates the normalized canopy height at `p` from groupshared `canopy_bubbles[]`,
    // with coherent 2D domain warping (breaking circular CG bubble symmetry), a grounded
    // bumpy lower convective deck, broad-crested `(1 - u^3)^p` convective heads (NEVER conical
    // pyramids), ridged multi-scale convective breakup, and smooth outer-rim roll-off.
    // `outline`: x = distance to nearest bubble contour, y = 1 if primary crown head else 0.
    float eval_shared_canopy(float2 p, float env_h, uint seed, out float2 outline)
    {
        outline = float2(FLOAT_MAX, 0.0);
        float core_r = min(thermals[0].z, thermals[0].w);
        float w_scale = max(0.70 * core_r, 0.45);
        // Stronger coherent domain warp turns circular bubble contours into craggy turbulent shapes.
        float2 pw = p + float2(
            grad_noise_2d(p / w_scale, 36, seed),
            grad_noise_2d(p / w_scale, 37, seed)
        ) * (0.14 * w_scale);
        // Patchy, choppy lower convective deck across all thermals so outer aprons vary
        // organically between low slim edges and bumpy lower ledges instead of a uniform cushion.
        float deck_n = 0.5 + 0.5 * clamp(grad_noise_2d(p / max(0.52 * w_scale, 0.30), 38, seed), -1.0, 1.0);
        float shelf = lerp(0.06, 0.26, deck_n * deck_n) * pow(saturate(env_h), 0.85);
        float best = shelf;
        uint b_count = canopy_bubble_count;
        for (uint i = 0; i < b_count; i++)
        {
            float4 b = canopy_bubbles[i];
            float R = b.z;
            float2 d = pw - b.xy;
            float r2 = dot(d, d);
            // Quick reject outside max angular modulation (1.35 * R) plus outline margin.
            float bound = 1.38 * R;
            if (r2 >= bound * bound)
                continue;
            float dist = sqrt(r2);
            float2 dir = dist > 1e-5 ? d / dist : float2(1.0, 0.0);
            float4 lb = canopy_lobes[i];
            // Fast 2nd & 3rd angular harmonics from unit vector `dir` (zero trig):
            // fluted ribs & concave notches break circular cross-sections organically.
            float c2 = dir.x * dir.x - dir.y * dir.y;
            float s2 = 2.0 * dir.x * dir.y;
            float c3 = dir.x * (4.0 * dir.x * dir.x - 3.0);
            float s3 = dir.y * (3.0 - 4.0 * dir.y * dir.y);
            float lobe = 1.0 + 0.22 * (c2 * lb.x + s2 * lb.y) + 0.16 * (c3 * lb.z + s3 * lb.w);
            float r_eff = R * lobe;
            float edge_d = abs(dist - r_eff);
            if (edge_d < outline.x)
                outline = float2(edge_d, i < 3u ? 1.0 : 0.0);
            if (dist < r_eff)
            {
                float u = dist / r_eff;
                // Balanced convective super-paraboloid `(1 - u^2.3)^p`: natural rounded-irregular
                // cauliflower domes (neither pointed ballpoint cones nor flat rectangular loaves).
                float profile = pow(saturate(1.0 - pow(u, 2.3)), canopy_steep[i]);
                best = max(best, b.w * profile + 0.06 * shelf * profile);
            }
        }
        // Asymmetric ridged + multi-scale convective breakup carves irregular gullies,
        // skewed crests, and stepped cauliflower relief across peaks and shoulders.
        float top_n = clamp(grad_noise_2d(p / max(0.36 * w_scale, 0.24), 39, seed), -1.0, 1.0);
        float fine_n = clamp(grad_noise_2d(p / max(0.19 * w_scale, 0.14), 59, seed), -1.0, 1.0);
        float crease_n = abs(clamp(grad_noise_2d(p / max(0.44 * w_scale, 0.26), 60, seed), -1.0, 1.0));
        best *= (1.0 + 0.15 * top_n + 0.08 * fine_n - 0.11 * (1.0 - crease_n));
        // Broad, uneven outer-perimeter entrainment roll-off: keeps the outer ~35% of the
        // footprint low and ragged (`pow(sh_t, 1.55)`) while unlocking a full 1.0 plateau
        // inside `sh >= taper_band` (~0.45) so competing interior crown heads stay broad and
        // multi-peaked without pinching into a lone central knob.
        float sh = rim_shelter(p);
        float2 rel_p = p - thermals[0].xy;
        float upshear = saturate(-dot(lee, rel_p / max(length(rel_p), 1e-4)));
        float rim_n = 0.5 + 0.5 * clamp(grad_noise_2d(p / max(0.32 * w_scale, 0.20), 61, seed), -1.0, 1.0);
        float taper_band = lerp(0.50, 0.34, upshear) * lerp(0.84, 1.18, rim_n);
        float sh_t = smoothstep(0.0, taper_band, sh);
        float outer_taper = lerp(lerp(0.05, 0.16, rim_n), 1.0, pow(sh_t, 1.55));
        return min(best * outer_taper, 1.06);
    }

    float shared_canopy(float2 p, uint seed)
    {
        uint owner;
        float dome_val;
        float env_h = envelope(p, 0.0, owner, dome_val);
        if (env_h <= 0.0)
            return 0.0;
        float2 outline;
        return eval_shared_canopy(p, env_h, seed, outline);
    }


    // Exact analytical bounding intervals along `(axis_u, axis_v)` about `anchor`
    // from the merged thermal ellipses (cuts empty hex corners by ~40-50%).
    void uv_bounds(float2 anchor, float2 axis_u, float2 axis_v, out float2 u_range, out float2 v_range)
    {
        u_range = float2(FLOAT_MAX, -FLOAT_MAX);
        v_range = float2(FLOAT_MAX, -FLOAT_MAX);
        for (uint k = 0; k < count; k++)
        {
            float4 th = thermals[k];
            float2 d = th.xy - anchor;
            float cu = dot(d, axis_u);
            float cv = dot(d, axis_v);
            float ru = length(th.zw * axis_u);
            float rv = length(th.zw * axis_v);
            u_range = float2(min(u_range.x, cu - ru), max(u_range.y, cu + ru));
            v_range = float2(min(v_range.x, cv - rv), max(v_range.y, cv + rv));
        }
    }

    // Exact analytical support function along unit `bearing`: maximum projection
    // of the merged thermal ellipses along `bearing` (O(count), zero sphere scans).
    float rim_along(float2 bearing)
    {
        float rim = 0.0;
        for (uint k = 0; k < count; k++)
        {
            float4 th = thermals[k];
            float2 eb = th.zw * bearing;
            rim = max(rim, dot(th.xy, bearing) + length(eb));
        }
        return rim;
    }

    // Exact local boundary distance from `origin` (inside thermal 0) along unit `bearing`
    // to the actual outer perimeter of the merged thermal ellipses and carved concave bays.
    float edge_along(float2 origin, float2 bearing)
    {
        float best_t = 0.0;
        for (uint k = 0; k < count; k++)
        {
            float4 th = thermals[k];
            float2 inv_e = 1.0 / max(th.zw, 1e-4);
            float2 o = (origin - th.xy) * inv_e;
            float2 d = bearing * inv_e;
            float a = dot(d, d);
            float b = dot(o, d);
            float c = dot(o, o) - 1.0;
            float disc = b * b - a * c;
            if (disc >= 0.0 && a > 1e-6)
            {
                float t_exit = (-b + sqrt(disc)) / a;
                if (t_exit > best_t)
                    best_t = t_exit;
            }
        }
        float2 hit = origin + best_t * bearing;
        for (uint b = 0; b < bite_count; b++)
        {
            float4 bite = bites[b];
            if (distance(hit, bite.xy) < bite.z)
            {
                float2 ob = origin - bite.xy;
                float bb = dot(ob, bearing);
                float cb = dot(ob, ob) - bite.z * bite.z;
                float disc = bb * bb - cb;
                if (disc >= 0.0)
                {
                    float t_enter = -bb - sqrt(disc);
                    if (t_enter > 0.0)
                        best_t = min(best_t, t_enter);
                }
            }
        }
        return best_t;
    }
};

// Build an irregular, branching 2D cumulus footprint using stateless hashes.
// Avoids global X-stretching into smooth ovals or ruler-straight bars by mixing natural
// 2D branching archetypes (irregular island clusters, L/Y/crescent forks, ragged multi-lobe
// patches, and occasional wind-sheared streaks) plus concave flank entrainment bays.
Footprint build_footprint(uint seed, inout float2 extent, bool humilis)
{
    Footprint fp;
    fp.parent_bits = 0u;
    fp.bite_count = 0;
    for (uint b = 0; b < BITES_MAX; b++)
        fp.bites[b] = float4(0.0);

    uint most_cfg = clamp(uint(round(bench.cumulus_updrafts.x)), 1, THERMALS_MAX);
    uint most = clamp(max(most_cfg + 2, 6), 1, 8u);
    uint least = min(4u, most);
    uint4 h0 = pcg4d(uint4(0, seed, 1, 0));
    fp.count = least + (h0.x % (most - least + 1));

    // Archetype (5 genuinely non-convex planforms):
    //   0 (18%): Meandering S/J-chain ridge (long sinuous bank)
    //   1 (24%): Deeply forked Y / L / T arbor (wide open sky coves between arms)
    //   2 (20%): Crescent / C-bay amphitheater (curved arc wrapping an offset cove)
    //   3 (20%): Eccentric core + narrow trailing peninsulas (strong size contrast)
    //   4 (18%): Irregular multi-lobe stepped cluster (non-concentric offset branching)
    float arch_u = hash_unit(h0.z);
    uint archetype = arch_u < 0.18 ? 0u : (arch_u < 0.42 ? 1u : (arch_u < 0.62 ? 2u : (arch_u < 0.82 ? 3u : 4u)));

    float base_spacing = hash_range(h0.y, bench.cumulus_footprints.w, bench.cumulus_updrafts.y);
    // Cohesive non-convex spacing with smaller sculptural spheres (r <= 0.194):
    // preserves Y/L/crescent/S-ridge planforms while eliminating thin gaps between arms.
    float spacing = (archetype == 0u) ? lerp(base_spacing, 0.35, 0.62)
                  : (archetype == 1u) ? lerp(base_spacing, 0.32, 0.60)
                  : (archetype == 2u) ? lerp(base_spacing, 0.32, 0.58)
                  : (archetype == 3u) ? lerp(base_spacing, 0.32, 0.60)
                  : lerp(base_spacing, 0.29, 0.56);

    // Shallow clouds get most of their silhouette from the roots. Spread
    // them by a different amount per cloud and keep some size contrast
    // even when the preset gives every thermal an equal share.
    float reach = humilis ? hash_range(pcg4d(uint4(0, seed, 34, 0)).x, 1.45, 1.86) : 1.0;

    // Mix dominant cores with narrower peninsulas and aprons.
    float evenness = (archetype == 3u) ? max(bench.cumulus_footprints.z, 0.16)
                   : (archetype == 4u) ? max(bench.cumulus_footprints.z, 0.22)
                   : max(bench.cumulus_footprints.z, 0.26);
    if (humilis)
        evenness *= 0.50;
    float shares[THERMALS_MAX];
    float total = 0.0;
    for (uint k = 0; k < fp.count; k++)
    {
        uint4 hk = pcg4d(uint4(k, seed, 2, 0));
        shares[k] = lerp(-log(max(1.0 - hash_unit(hk.x), 1e-6)), 1.0, evenness);
        total += shares[k];
    }
    for (uint k = 1; k < fp.count; k++)
    {
        if (shares[k] > shares[0])
        {
            float first = shares[0];
            shares[0] = shares[k];
            shares[k] = first;
        }
    }

    float2 centroid = 0.0;
    float3 moments = 0.0;
    float main_dir = hash_range(h0.w, 0.0, 2.0 * PI);
    uint4 h_br = pcg4d(uint4(1, seed, 1, 0));
    float arm_sign = hash_unit(h_br.x) < 0.5 ? 1.0 : -1.0;
    float branch_dir = main_dir + arm_sign * hash_range(h_br.y, 1.35, 2.50);
    float branch_dir2 = main_dir - arm_sign * hash_range(h_br.z, 1.55, 2.65);
    float bend_phase = hash_range(h_br.w, 0.0, 2.0 * PI);
    float crescent_sign = arm_sign;

    for (uint k = 0; k < fp.count; k++)
    {
        float radius = sqrt(shares[k] / total);
        // Independent per-thermal eccentricity (never globally aligned cigars).
        uint4 he = pcg4d(uint4(k, seed, 6, 0));
        float ecc = lerp(0.72, 1.34, hash_unit(he.x));
        float2 rad = float2(radius * ecc, radius / ecc);
        float2 middle = 0.0;
        if (k > 0)
        {
            uint4 hk = pcg4d(uint4(k, seed, 3, 0));
            uint parent_idx = 0;
            if (archetype == 0u)
                parent_idx = (hash_unit(hk.x) < 0.80) ? (k - 1) : (hk.y % k);
            else if (archetype == 1u)
                parent_idx = (k <= 2 || (k == 3 && fp.count >= 6)) ? 0u : (hash_unit(hk.x) < 0.65 ? (k - 1) : (hk.y % k));
            else if (archetype == 2u)
                parent_idx = k - 1;
            else if (archetype == 3u)
                parent_idx = (k <= 2) ? 0u : (hash_unit(hk.x) < 0.72 ? (k - 1) : (hk.y % k));
            else
                parent_idx = (hash_unit(hk.x) < 0.50) ? (k - 1) : (hk.y % k);

            fp.parent_bits |= parent_idx << (3u * k);
            float4 on = fp.thermals[parent_idx];
            float on_r = 0.5 * (on.z + on.w);

            // Evaluate 4 candidate attachment angles and pick the one that branches out
            // cleanly without collapsing back onto existing thermals.
            float best_score = -1e9;
            float2 best_mid = on.xy;
            for (uint c = 0; c < 4; c++)
            {
                uint4 hc = pcg4d(uint4(k * 4 + c, seed, 31, 0));
                float turn;
                if (archetype == 0u)
                {
                    // Meandering S/J-chain ridge with pronounced sinusoidal bend.
                    float bend = sin(float(k) * 1.15 + bend_phase) * 0.68;
                    turn = main_dir + bend + hash_range(hc.x, -0.42, 0.42);
                }
                else if (archetype == 1u)
                {
                    // Deeply forked Y / L / T arbor with wide open sky coves between arms.
                    float arm = (k % 3u == 0u) ? branch_dir2 : ((k & 1u) == 0u ? branch_dir : main_dir);
                    turn = arm + hash_range(hc.x, -0.48, 0.48);
                }
                else if (archetype == 2u)
                {
                    // Crescent / C-bay amphitheater curving smoothly around an open cove.
                    turn = main_dir + crescent_sign * float(k) * 0.72 + hash_range(hc.x, -0.30, 0.30);
                }
                else if (archetype == 3u)
                {
                    // Eccentric core with narrow trailing peninsulas biased off-center.
                    float base_a = (k == 1) ? main_dir : ((k == 2) ? (main_dir + arm_sign * hash_range(hc.w, 0.65, 1.45)) : (main_dir + hash_range(hc.w, -0.95, 0.95)));
                    turn = base_a + hash_range(hc.x, -0.55, 0.55);
                }
                else
                {
                    turn = hash_range(hc.x, 0.0, 2.0 * PI);
                }
                if (humilis)
                    turn += hash_range(hk.z, -0.65, 0.65);
                float local_sp = spacing * lerp(0.84, 1.18, hash_unit(hc.y));
                float step_len = on_r * 0.68 + local_sp * 0.90 * radius;
                // Base the separation on both lobes so a small offshoot
                // still overlaps its parent when the main lobe is large.
                if (humilis)
                    step_len = (on_r + radius) * clamp((0.34 + 0.45 * local_sp) * reach, 0.58, 0.90);
                float2 cand = on.xy + step_len * float2(cos(turn), sin(turn));
                float min_clear = 1e9;
                for (uint j = 0; j < k; j++)
                {
                    if (j == parent_idx)
                        continue;
                    float jr = 0.5 * (fp.thermals[j].z + fp.thermals[j].w);
                    min_clear = min(min_clear, distance(cand, fp.thermals[j].xy) - (jr + radius));
                }
                // Once the branch clears its neighbours, don't reward
                // continuing in a straight line over taking a bend.
                if (humilis)
                    min_clear = min(min_clear, 0.0);
                float score = (k == 1) ? hash_unit(hc.z) : min_clear + 0.15 * hash_unit(hc.z);
                if (score > best_score)
                {
                    best_score = score;
                    best_mid = cand;
                }
            }
            middle = best_mid;
        }
        fp.thermals[k] = float4(middle, rad.x, rad.y);
        // Area-weighted moments of the feeder ellipses, including each
        // ellipse's own variance. A diagonal chain can have square bounds.
        float weight = shares[k] / total;
        centroid += weight * middle;
        moments.xy += weight * (middle * middle + 0.25 * rad * rad);
        moments.z += weight * middle.x * middle.y;
    }

    // The covariance eigenvalues are (trace +/- gap) / 2. Use their
    // ratio to detect thin clouds regardless of the direction of growth.
    moments.xy -= centroid * centroid;
    moments.z -= centroid.x * centroid.y;
    float2 delta = float2(moments.x - moments.y, 2.0 * moments.z);
    float gap = length(delta);
    float trace = moments.x + moments.y;
    float minor_over_major = sqrt(max(trace - gap, 0.0) / max(trace + gap, 1e-6));
    // A soft limit per cloud keeps occasional long banks. Leave
    // footprints already below their limit alone.
    float bank = hash_unit(pcg4d(uint4(0, seed, 35, 0)).x);
    float limit = min(bench.cumulus_updrafts.w, 1.08 + 1.20 * bank * bank);
    float pull = clamp(1.12 * (1.0 - limit * minor_over_major), 0.0, 0.41);

    // Project each centre onto the major axis using the double-angle
    // identity. Adjust spacing only, leaving each lobe's own shape intact.
    float2 double_angle = delta / max(gap, 1e-6);
    float2 low = FLOAT_MAX;
    float2 high = -FLOAT_MAX;
    for (uint k = 0; k < fp.count; k++)
    {
        float4 th = fp.thermals[k];
        float2 p = th.xy;
        float2 along = 0.5 * (p + double_angle.x * float2(p.x, -p.y) + double_angle.y * p.yx);
        th.xy += pull * (0.58 * (p - along) - along);
        fp.thermals[k] = th;
        low = min(low, th.xy - th.zw);
        high = max(high, th.xy + th.zw);
    }

    // Normalize the area using the adjusted bounds.
    bool across = high.y - low.y > high.x - low.x;
    float2 middle = across ? 0.5 * (low + high).yx : 0.5 * (low + high);
    float2 spread = across ? 0.5 * (high - low).yx : 0.5 * (high - low);
    float aspect_cap = (archetype == 0u) ? 3.2 : ((archetype == 1u || archetype == 3u) ? 2.9 : 2.6);
    float aspect = clamp(spread.x / max(spread.y, 1e-4), 1.0, min(max(bench.cumulus_updrafts.w, pool.footprint.x), aspect_cap));
    // Preserve natural area: scale uniformly so geometric mean radius matches extent.y.
    float inv_sqrt_a = rsqrt(max(aspect, 1.0));
    float target_y = extent.y * inv_sqrt_a;
    float target_x = extent.y / inv_sqrt_a;
    extent = float2(target_x, target_y);
    float uniform_s = target_y / max(spread.y, 1e-4);
    float2 stretch = float2(min(uniform_s, target_x / max(spread.x, 1e-4)), uniform_s);

    fp.tallest = 0.0;
    for (uint k = 0; k < fp.count; k++)
    {
        float4 th = fp.thermals[k];
        float2 pos = ((across ? th.yx : th.xy) - middle) * stretch;
        float2 r = (across ? th.wz : th.zw) * stretch;
        fp.thermals[k] = float4(pos, r.x, r.y);
    }
    // Assign dramatic, realistic convective height hierarchy across the cloud's thermals:
    // 1-2 dominant towering peaks (0.70..1.0), medium secondary shoulders (0.38..0.68),
    // and wide low bumpy aprons/shelves (0.16..0.40) so mediocris have true multi-level
    // relief instead of a uniform dome.
    for (uint k = 0; k < fp.count; k++)
    {
        float4 th = fp.thermals[k];
        uint4 drawn = pcg4d(uint4(k, seed, 4, 0));
        float area_ratio = sqrt(th.z * th.w / max(fp.thermals[0].z * fp.thermals[0].w, 1e-6));
        float base_rise = area_ratio * (1.0 - bench.cumulus_updrafts.z * hash_unit(drawn.x));
        // Keep thermal 0 as the dominant peak, let thermal 1 optionally form a secondary peak,
        // and step outer lobes down more steeply into lower shoulders and ragged aprons.
        float tier = (k == 0) ? 1.0 : (k == 1 ? lerp(0.50, 0.96, hash_unit(drawn.w)) : lerp(0.18, 0.68, pow(hash_unit(drawn.w), 1.45)));
        fp.rises[k] = (k == 0) ? max(base_rise, 0.85) : min(base_rise, tier);
        fp.tallest = max(fp.tallest, fp.rises[k]);
        float turn = 2.0 * PI * hash_unit(drawn.z);
        // Keep thermal 0's apex slightly more centered so primary towers don't hug the base rim.
        float skew_k = (k == 0) ? 0.55 * bench.cumulus_domes.x : bench.cumulus_domes.x;
        fp.apexes[k] = skew_k * sqrt(hash_unit(drawn.y)) * float2(cos(turn), sin(turn));
    }

    fp.lee = 0.0;

    // Carve 1-2 deep smooth concave entrainment bays along the outer flank of footprints
    // so perimeters read as jagged C/Y/kidney/island shapes rather than ovals.
    if (fp.count >= 3)
    {
        uint4 hb = pcg4d(uint4(0, seed, 32, 0));
        uint want_bites = (archetype == 1u || archetype == 2u) ? 2u : ((hash_unit(hb.x) < 0.85) ? ((hash_unit(hb.y) < 0.52) ? 2u : 1u) : 0u);
        float4 core = fp.thermals[0];
        float core_r = 0.5 * (core.z + core.w);
        for (uint b = 0; b < want_bites && fp.bite_count < BITES_MAX; b++)
        {
            uint4 hbi = pcg4d(uint4(b, seed, 33, 0));
            float ang = hash_range(hbi.x, 0.0, 2.0 * PI);
            float2 dir = float2(cos(ang), sin(ang));
            float rim = fp.rim_along(dir);
            float br = lerp(0.18, 0.30, hash_unit(hbi.y)) * extent.y;
            float2 bpos = dir * (rim + lerp(0.08, 0.24, hash_unit(hbi.z)) * br);
            if (distance(bpos, core.xy) > 0.92 * core_r + br)
            {
                fp.bites[fp.bite_count++] = float4(bpos, br, 1.0);
            }
        }
    }
    return fp;
}

// Collapse each feeder to one flattened lobe. The footprint and rotation
// match grow_cumulus, without running pulses, packing, exposure or billows.
void make_distant_mound(int2 tile, float4 place, float2 turn, uint seed, float4 shape, float4 profile, float2 camera)
{
    float radius = min(pool.far.w, 0.5 * pool.drift.w * pool.sky.x);
    float range = distance(place.xz, camera);
    float fade = 1.0 - smoothstep(0.82 * radius, radius, range);
    if (fade <= 0.0 || range < 0.76 * near_radius() - 3.0 * pool.sky.x)
        return;
    bool humilis = shape.y == 0.0;
    float2 extent = RECIPE_HALF_WIDTH * (humilis ? 1.20 : 1.14);
    Footprint fp = build_footprint(seed, extent, humilis);
    uint start = distant_start(tile);
    float dz = shape.z * bench.origin.w;
    float peak = cumulus_extinction(0.48 * dz, max(0.7 * dz, 1.0), profile, bench.bases.w * bench.origin.w);
    float density = saturate(peak / bench.medium.x) * 0.58 * fade * fade;
    distant_mounds_target[start] = float4(place.y, density, float(fp.count), 0.0);
    for (uint k = 0; k < fp.count; ++k)
    {
        float4 th = fp.thermals[k] * place.w;
        float2 centre = place.xz + float2(dot(turn, th.xy), dot(turn, float2(th.y, -th.x)));
        float r = sqrt(th.z * th.w) * 1.06;
        float h = shape.z * lerp(0.32, 0.86, saturate(fp.rises[k] / fp.tallest));
        distant_mounds_target[start + 1 + k] = float4(centre, r, h);
    }
}

// Build an irregular, branching 2D cumulus footprint using stateless hashes.
// Avoids global X-stretching into smooth ovals or ruler-straight bars by mixing natural
// 2D branching archetypes (irregular island clusters, L/Y/crescent forks, ragged multi-lobe
// patches, and occasional wind-sheared streaks) plus concave flank entrainment bays.
Footprint build_footprint_canopy(uint seed, inout float2 extent)
{
    Footprint fp;
    fp.parent_bits = 0u;
    fp.bite_count = 0;
    for (uint b = 0; b < BITES_MAX; b++)
        fp.bites[b] = float4(0.0);

    uint most_cfg = clamp(uint(round(bench.cumulus_updrafts.x)), 1, THERMALS_MAX);
    uint most = clamp(max(most_cfg + 2, 6), 1, 8u);
    uint least = min(max(3u, (most + 1) / 2), most);
    uint4 h0 = pcg4d(uint4(0, seed, 1, 0));
    fp.count = least + (h0.x % (most - least + 1));

    // Archetype: 0 = irregular island cluster (35%), 1 = bent L/Y/crescent fork (35%),
    // 2 = loose multi-lobe patch (20%), 3 = elongated wind-sheared streak (10%).
    float arch_u = hash_unit(h0.z);
    uint archetype = arch_u < 0.35 ? 0u : (arch_u < 0.70 ? 1u : (arch_u < 0.90 ? 2u : 3u));

    float base_spacing = hash_range(h0.y, bench.cumulus_footprints.w, bench.cumulus_updrafts.y);
    // Keep thermals overlapping solidly while allowing organic irregular wings & ragged aprons
    // (standing fingers are prevented by the broad-body canopy architecture).
    float spacing = archetype == 2u ? lerp(base_spacing, 0.54, 0.48) : lerp(base_spacing, 0.35, 0.40);

    // Balanced-yet-varied thermal shares so 4-8 lobes actively shape the silhouette.
    float evenness = max(bench.cumulus_footprints.z, 0.38);
    float shares[THERMALS_MAX];
    float total = 0.0;
    for (uint k = 0; k < fp.count; k++)
    {
        uint4 hk = pcg4d(uint4(k, seed, 2, 0));
        shares[k] = lerp(-log(max(1.0 - hash_unit(hk.x), 1e-6)), 1.0, evenness);
        total += shares[k];
    }
    for (uint k = 1; k < fp.count; k++)
    {
        if (shares[k] > shares[0])
        {
            float first = shares[0];
            shares[0] = shares[k];
            shares[k] = first;
        }
    }

    float2 low = FLOAT_MAX;
    float2 high = -FLOAT_MAX;
    float main_dir = hash_range(h0.w, 0.0, 2.0 * PI);
    float branch_dir = main_dir + (hash_unit(pcg4d(uint4(1, seed, 1, 0)).x) < 0.5 ? 1.0 : -1.0) * hash_range(pcg4d(uint4(1, seed, 1, 0)).y, 1.05, 2.05);

    for (uint k = 0; k < fp.count; k++)
    {
        float radius = sqrt(shares[k] / total);
        // Mild independent per-thermal eccentricity (never globally aligned cigars).
        uint4 he = pcg4d(uint4(k, seed, 6, 0));
        float ecc = lerp(0.84, 1.18, hash_unit(he.x));
        float2 rad = float2(radius * ecc, radius / ecc);
        float2 middle = 0.0;
        if (k > 0)
        {
            uint4 hk = pcg4d(uint4(k, seed, 3, 0));
            // Pick parent thermal according to archetype; cradle thermal 0 with lower apron
            // lobes on 2-3 wide-angle flanks (`k == 1, 2`, plus `k == 3` on larger footprints)
            // so the tallest interior tower is buffered by low skirts while outer lobes still
            // branch into irregular L/Y/island wings.
            uint parent_idx = 0;
            if ((k <= 2 && fp.count >= 4) || (k == 3 && fp.count >= 6))
                parent_idx = 0u;
            else if (archetype == 0u)
                parent_idx = (hash_unit(hk.x) < 0.30) ? (k - 1) : (hk.y % k);
            else if (archetype == 1u)
                parent_idx = (k == 1 || k == 3) ? 0u : (hash_unit(hk.x) < 0.55 ? (k - 1) : (hk.y % k));
            else if (archetype == 2u)
                parent_idx = (hash_unit(hk.x) < 0.45) ? (k - 1) : (hk.y % k);
            else
                parent_idx = (hash_unit(hk.x) < 0.72) ? (k - 1) : (hk.y % k);

            float4 on = fp.thermals[parent_idx];
            float on_r = 0.5 * (on.z + on.w);

            // Evaluate 4 candidate attachment angles and pick the one that branches out
            // cleanly without collapsing back onto existing thermals.
            float best_score = -1e9;
            float2 best_mid = on.xy;
            for (uint c = 0; c < 4; c++)
            {
                uint4 hc = pcg4d(uint4(k * 4 + c, seed, 31, 0));
                float turn;
                if (k == 2 && fp.count >= 4 && parent_idx == 0u)
                {
                    // Place second apron lobe across thermal 0's opposing/flanking side so
                    // the tallest interior core is buffered on multiple sides by lower skirts.
                    float base_ang = atan2(fp.thermals[1].y - on.y, fp.thermals[1].x - on.x);
                    turn = base_ang + hash_range(hc.x, 1.85, 4.45);
                }
                else if (k == 3 && fp.count >= 6 && parent_idx == 0u)
                {
                    // Third apron lobe fills an open sector around thermal 0 unevenly.
                    float a1 = atan2(fp.thermals[1].y - on.y, fp.thermals[1].x - on.x);
                    float a2 = atan2(fp.thermals[2].y - on.y, fp.thermals[2].x - on.x);
                    float mid_a = atan2(sin(a1) + sin(a2), cos(a1) + cos(a2)) + PI;
                    turn = mid_a + hash_range(hc.x, -0.85, 0.85);
                }
                else if (archetype == 1u)
                {
                    // Fork into two main arms (L / Y / crescent) with natural bend.
                    float arm = ((k & 1u) == 0u) ? branch_dir : main_dir;
                    turn = arm + hash_range(hc.x, -0.85, 0.85);
                }
                else if (archetype == 3u)
                {
                    // Gentle meandering streak (only 10% of clouds).
                    turn = main_dir + hash_range(hc.x, -0.55, 0.55);
                }
                else
                {
                    turn = hash_range(hc.x, 0.0, 2.0 * PI);
                }
                float local_sp = spacing * lerp(0.85, 1.15, hash_unit(hc.y));
                float2 cand = on.xy + (on_r * 0.64 + local_sp * 0.80 * radius) * float2(cos(turn), sin(turn));
                float min_clear = 1e9;
                for (uint j = 0; j < k; j++)
                {
                    if (j == parent_idx)
                        continue;
                    float jr = 0.5 * (fp.thermals[j].z + fp.thermals[j].w);
                    min_clear = min(min_clear, distance(cand, fp.thermals[j].xy) - (jr + radius));
                }
                float score = (k == 1) ? hash_unit(hc.z) : min_clear + 0.15 * hash_unit(hc.z);
                if (score > best_score)
                {
                    best_score = score;
                    best_mid = cand;
                }
            }
            middle = best_mid;
        }
        fp.thermals[k] = float4(middle, rad.x, rad.y);
        low = min(low, middle - rad);
        high = max(high, middle + rad);
    }

    // Rotate longest bounding axis to X, then scale UNIFORMLY so thermals never stretch into
    // smooth aligned ellipses or artificial straight sausages.
    bool across = high.y - low.y > high.x - low.x;
    float2 middle = across ? 0.5 * (low + high).yx : 0.5 * (low + high);
    float2 spread = across ? 0.5 * (high - low).yx : 0.5 * (high - low);
    float aspect = clamp(spread.x / max(spread.y, 1e-4), 1.0, max(bench.cumulus_updrafts.w, pool.footprint.x));
    // Preserve natural area: scale uniformly so geometric mean radius matches extent.y.
    float target_y = extent.y;
    float target_x = target_y * aspect;
    extent = float2(target_x, target_y);
    float uniform_s = target_y / max(spread.y, 1e-4);
    float2 stretch = float2(min(uniform_s, target_x / max(spread.x, 1e-4)), uniform_s);

    fp.tallest = 0.0;
    for (uint k = 0; k < fp.count; k++)
    {
        float4 th = fp.thermals[k];
        float2 pos = ((across ? th.yx : th.xy) - middle) * stretch;
        float2 r = (across ? th.wz : th.zw) * stretch;
        fp.thermals[k] = float4(pos, r.x, r.y);
    }
    // Assign dramatic, realistic convective height hierarchy across the cloud's thermals:
    // 1-2 dominant towering peaks (0.70..1.0), medium secondary shoulders (0.38..0.68),
    // and wide low bumpy aprons/shelves (0.16..0.40) so mediocris have true multi-level
    // relief instead of a uniform dome.
    for (uint k = 0; k < fp.count; k++)
    {
        float4 th = fp.thermals[k];
        uint4 drawn = pcg4d(uint4(k, seed, 4, 0));
        float area_ratio = sqrt(th.z * th.w / max(fp.thermals[0].z * fp.thermals[0].w, 1e-6));
        float base_rise = area_ratio * (1.0 - bench.cumulus_updrafts.z * hash_unit(drawn.x));
        // Keep thermal 0 as the dominant peak, let thermal 1 optionally form a secondary peak,
        // and step outer lobes down more steeply into lower shoulders and ragged aprons.
        float tier = (k == 0) ? 1.0 : (k == 1 ? lerp(0.50, 0.96, hash_unit(drawn.w)) : lerp(0.18, 0.68, pow(hash_unit(drawn.w), 1.45)));
        fp.rises[k] = (k == 0) ? max(base_rise, 0.85) : min(base_rise, tier);
        fp.tallest = max(fp.tallest, fp.rises[k]);
        float turn = 2.0 * PI * hash_unit(drawn.z);
        // Keep thermal 0's apex slightly more centered so primary towers don't hug the base rim.
        float skew_k = (k == 0) ? 0.55 * bench.cumulus_domes.x : bench.cumulus_domes.x;
        fp.apexes[k] = skew_k * sqrt(hash_unit(drawn.y)) * float2(cos(turn), sin(turn));
    }

    fp.lee = 0.0;

    // Carve 1-2 smooth concave entrainment bays along the outer flank of larger footprints
    // (never touching thermal 0's core) so perimeters read as jagged C/kidney/island shapes.
    if (fp.count >= 4)
    {
        uint4 hb = pcg4d(uint4(0, seed, 32, 0));
        uint want_bites = (hash_unit(hb.x) < 0.72) ? ((hash_unit(hb.y) < 0.40) ? 2u : 1u) : 0u;
        float4 core = fp.thermals[0];
        float core_r = 0.5 * (core.z + core.w);
        for (uint b = 0; b < want_bites && fp.bite_count < BITES_MAX; b++)
        {
            uint4 hbi = pcg4d(uint4(b, seed, 33, 0));
            float ang = hash_range(hbi.x, 0.0, 2.0 * PI);
            float2 dir = float2(cos(ang), sin(ang));
            float rim = fp.rim_along(dir);
            float br = lerp(0.28, 0.52, hash_unit(hbi.y)) * extent.y;
            float2 bpos = dir * (rim + 0.15 * br);
            if (distance(bpos, core.xy) > 0.75 * core_r + br)
            {
                fp.bites[fp.bite_count++] = float4(bpos, br, 1.0);
            }
        }
    }
    return fp;
}


// Thermal radius at normalized height `way` in [0, 1] using two clean physical factors:
// (1) characteristic parcel radius `r0` (similarly scaled across the cloud, no giant beachballs),
// (2) gentle entrainment/erosion `swell` in [-0.18, +0.10] (no bulbous mushroom heads or
//     skinny pyramids), plus mild +/-8% turbulent puff variation.
float column_radius_at(float r0, float swell, float way, float turb)
{
    return r0 * (1.0 + swell * (swell < 0.0 ? way * way : way)) * turb;
}

// Compute how many spheres a meandering thermal plume will emit (exact, register-only).
uint count_column_spheres(uint seed, uint col_id, float bottom, float width, float top, float swell, float4 sway)
{
    float r0 = width / (1.0 + sway.z);
    float radius = column_radius_at(r0, swell, 0.0, 1.0);
    float first_y = bottom + radius;
    float y = first_y;
    uint added = 0;
    for (uint k = 0; k < COLUMN_SPHERES_MAX; k++)
    {
        float cur_way = saturate((y - first_y) / max(top - first_y, 1e-5));
        float rise = max(radius * sway.w * lerp(1.0, 0.78, cur_way * cur_way), 0.04);
        float way = saturate((y + rise - first_y) / max(top - first_y, 1e-5));
        float turb = lerp(0.86, 1.12, hash_unit(pcg4d(uint4(col_id * 16u + k + 1, seed, 74, 0)).x));
        float next_r = column_radius_at(r0, swell, way, turb);
        bool last = y + rise + next_r >= top || k + 1 == COLUMN_SPHERES_MAX;
        added++;
        if (last)
            break;
        y += rise;
        radius = next_r;
    }
    return added;
}

// Emit a single meandering thermal plume directly into slots [start .. start + limit_n - 1]:
// traces a curving 3D random-walk spine with clean entrainment/erosion radius scaling
// (finer, more tightly stacked spheres near the top), tagging summit and genuinely exposed
// flank spheres with prominence-weighted outward caps for packed cauliflower clusters.
void emit_column(
    uint first,
    uint start,
    uint limit_n,
    uint seed,
    uint col_id,
    float3 foot,
    float tower_bottom,
    float width,
    float top,
    float swell,
    float4 sway,
    float4 part,
    float kind,
    float age,
    float3 summit_normal,
    float summit_prio,
    float2 flank_out_dir,
    float flank_exposed_from_y)
{
    float bottom = foot.y - width;
    float4 tower_data = float4(tower_bottom, top, age, kind);
    float r0 = width / (1.0 + sway.z);
    uint4 hs = pcg4d(uint4(col_id, seed, 73, 0));
    float radius = column_radius_at(r0, swell, 0.0, 1.0);
    float first_y = bottom + radius;
    float3 at = float3(foot.x, first_y, foot.z);
    bool has_flank = dot(flank_out_dir, flank_out_dir) > 0.25;

    // Initial curving plume tilt: combines gentle outward lean and random azimuth.
    float init_ang = hash_range(hs.z, 0.0, 2.0 * PI);
    float init_mag = lerp(0.12, 0.42, hash_unit(hs.w)) * max(sway.z, 0.25);
    float2 bend = (has_flank ? 0.16 * flank_out_dir : float2(0.0)) + init_mag * float2(cos(init_ang), sin(init_ang));

    float turn = 2.0 * PI * hash_unit(pcg4d(uint4(col_id, seed, 7, 0)).x);

    for (uint k = 0; k < limit_n && k < COLUMN_SPHERES_MAX; k++)
    {
        float cur_way = saturate((at.y - first_y) / max(top - first_y, 1e-5));
        float rise = max(radius * sway.w * lerp(1.0, 0.78, cur_way * cur_way), 0.04);
        float way = saturate((at.y + rise - first_y) / max(top - first_y, 1e-5));
        uint4 hk = pcg4d(uint4(col_id * 16u + k + 1, seed, 74, 0));
        float turb = lerp(0.86, 1.12, hash_unit(hk.x));
        float next_r = column_radius_at(r0, swell, way, turb);
        bool last = (at.y + rise + next_r >= top) || (k + 1 == COLUMN_SPHERES_MAX) || (k + 1 == limit_n);
        if (last)
            at.y = max(top - radius, first_y);

        // Local puff jitter around the curving spine (anchored near foot, freer higher up).
        float jitter_amp = sway.z * lerp(0.25, 0.72, cur_way) * radius;
        float4 sphere = float4(at + jitter_amp * float3(cos(turn), 0.0, sin(turn)), radius);
        uint slot = start + k;
        grown[slot] = sphere;
        cloud_parents_target[first + slot] = NO_PARENT;
        sphere_parts_target[first + slot] = part;
        sphere_towers_target[first + slot] = tower_data;

        // Analytical cap tagging (vector length encodes lobe-budget priority):
        // - Summit sphere: high priority on tall/exposed summits so tops pack densely with
        //   smaller multi-sphere cauliflower clusters instead of bare domes or single knobs.
        // - Genuinely exposed flank spheres ONLY (never buried interior column spheres that
        //   would steal lobe budget from visible cloud tops!).
        float2 bend_dir = length(bend) > 0.05 ? normalize(bend) : (has_flank ? flank_out_dir : float2(cos(turn), sin(turn)));
        if (last)
        {
            float3 tip_axis = normalize(summit_normal + 0.55 * float3(bend.x, 0.0, bend.y));
            cap_axis[slot] = float4(tip_axis * summit_prio, 1.05);
        }
        else if (has_flank && sphere.y + 0.35 * radius > flank_exposed_from_y)
        {
            float2 out_dir = normalize(lerp(flank_out_dir, bend_dir, 0.38));
            float flank_prio = lerp(0.65, 1.10, saturate((sphere.y - flank_exposed_from_y) / max(radius * 2.0, 1e-4)));
            cap_axis[slot] = float4(out_dir.x * flank_prio, 0.0, out_dir.y * flank_prio, -0.88);
        }
        else
            cap_axis[slot] = float4(0.0);

        if (last)
            break;
        // Correlated 3D meander: smoothly curves the rising thermal plume instead of a straight pole.
        float step_ang = hash_range(hk.y, 0.0, 2.0 * PI);
        float step_kick = lerp(0.18, 0.52, hash_unit(hk.z)) * max(sway.z, 0.25);
        bend = bend * 0.72 + step_kick * float2(cos(step_ang), sin(step_ang));
        float bend_len = length(bend);
        if (bend_len > 0.76)
            bend *= 0.76 / bend_len;
        float bend_ramp = lerp(0.30, 1.0, way);
        at += rise * float3(bend.x * bend_ramp, 1.0, bend.y * bend_ramp);
        radius = next_r;
        turn += PI * GOLDEN_TURN + hash_range(hk.w, -0.45, 0.45);
    }
}

// Compute a single constructively packed child lobe direction on parent `cap` (where
// `length(cap.xyz)` encodes priority and `normalize(cap.xyz)` is the outward cap axis):
// - Summit/lobe cap (cap.w > 0): tightly packed cauliflower bouquet across the upper cap
//   with NO isolated pole spike and NO 45-degree collar gap (eliminating pawn / clown-nose tops).
// - Flank arc (cap.w < 0): evenly spaced horizontal outward arc curling gently upward.
float3 place_cap_direction(float4 cap, uint child_idx, uint child_count, uint4 h_parent, uint4 h_child)
{
    float3 u = normalize(cap.xyz);
    float3 t1, t2;
    make_basis(u, t1, t2);
    if (cap.w > 0.0)
    {
        float max_alpha = cap.w;
        float phi0 = hash_range(h_parent.z, 0.0, 2.0 * PI);
        if (child_count == 1)
        {
            // Place off-pole so a lone lobe asymmetrically sculpts the shoulder instead
            // of perching dead-center on top of the dome like a clown nose.
            float alpha = max_alpha * lerp(0.36, 0.72, hash_unit(h_child.x));
            float phi = hash_range(h_child.y, 0.0, 2.0 * PI);
            return cos(alpha) * u + sin(alpha) * (cos(phi) * t1 + sin(phi) * t2);
        }
        if (child_count <= 3)
        {
            // Tightly packed doublet or trefoil cluster nestled across the upper dome.
            float step = (2.0 * PI) / float(child_count);
            float jitter = (hash_unit(h_child.y) - 0.5) * 0.34 * step;
            float phi = phi0 + float(child_idx) * step + jitter;
            float alpha = max_alpha * lerp(0.34, 0.64, hash_unit(h_child.x));
            return cos(alpha) * u + sin(alpha) * (cos(phi) * t1 + sin(phi) * t2);
        }
        if (child_idx == 0)
        {
            // Asymmetric off-center crown tuft (strictly off-pole: >= 0.34 * max_alpha) so NO
            // single sphere perches on the apex like a ballpoint tip.
            float alpha = max_alpha * lerp(0.34, 0.56, hash_unit(h_child.x));
            float phi = phi0 + hash_range(h_child.y, -0.8, 0.8);
            return cos(alpha) * u + sin(alpha) * (cos(phi) * t1 + sin(phi) * t2);
        }
        // Asymmetric surrounding ring of (child_count - 1) lobes at [0.46, 0.86] * max_alpha
        // with varied polar tilt so every summit breaks into uneven multi-directional florets.
        uint ring_n = child_count - 1;
        float step = (2.0 * PI) / float(ring_n);
        float jitter = (hash_unit(h_child.y) - 0.5) * 0.42 * step;
        float phi = phi0 + float(child_idx - 1) * step + jitter;
        float alpha = max_alpha * lerp(0.46, 0.86, hash_unit(h_child.x));
        return cos(alpha) * u + sin(alpha) * (cos(phi) * t1 + sin(phi) * t2);
    }
    else
    {
        // Sculpted 3D outward flank cluster: u is horizontal (u.y == 0).
        // Stratifies children across BOTH azimuth and alternating upper/lower elevation tiers
        // so steep tower sides get rich billowing shelves, side extrusions, and shadowed crevices
        // instead of a single flat belt.
        float spread = -cap.w;
        float3 right = float3(-u.z, 0.0, u.x);
        float frac_pos = child_count == 1 ? 0.5 : (float(child_idx) + 0.5) / float(child_count);
        float az_jitter = (hash_unit(h_child.x) - 0.5) * (0.45 / float(child_count));
        float az = lerp(-spread, spread, saturate(frac_pos + az_jitter));
        float elev;
        if (child_count == 1)
        {
            elev = hash_range(h_child.y, -0.22, 0.44);
        }
        else
        {
            // Alternate upper-curling convective shelves and lower-flank buttress puffs
            // to sculpt genuine 3D vertical relief and recessed crevices along tall walls.
            bool upper = ((child_idx + (h_parent.z & 1u)) & 1u) == 0u;
            elev = upper ? hash_range(h_child.y, 0.08, 0.56) : hash_range(h_child.y, -0.44, 0.06);
        }
        float ce = cos(elev);
        return normalize(ce * (cos(az) * u + sin(az) * right) + float3(0.0, sin(elev), 0.0));
    }
}

// Parallel constructive lobe generation pass over `parents = [first_p, count_p)`.
// Zero overlap scans, zero surface probes, zero rejection loops: all 32 lanes compute
// prominence-weighted child counts, normalize to `budget`, allocate slots via `WavePrefixSum`,
// and emit tightly nestled, neck-free cauliflower lobes in parallel.
uint grow_lobe_generation(
    uint lane,
    uint first,
    uint seed,
    uint gen,
    uint2 parents,
    uint count,
    uint gen_limit,
    uint canon_budget,
    float scale,
    float2 radius_range,
    bool is_cumulus,
    float lobes_per_summit)
{
    if (parents.y == 0 || count >= gen_limit)
        return count;

    uint budget = max(canon_budget, 1u);

    // Pass 1: total desired lobes across all parents in this generation (32 lanes parallel).
    float total_wanted = 0.0;
    for (uint off = 0; off < parents.y; off += GROW_THREADS)
    {
        uint local_i = off + lane;
        float w = 0.0;
        if (local_i < parents.y)
        {
            float4 cap = cap_axis[parents.x + local_i];
            float prio = length(cap.xyz);
            if (cap.w > 0.0)
                w = clamp(lobes_per_summit * prio, 0.5, 7.0);
            else if (cap.w < 0.0)
                w = clamp(1.12 * lobes_per_summit * prio, 0.85, 7.0);
        }
        total_wanted += WaveActiveSum(w);
    }
    if (total_wanted <= 1e-4)
        return count;

    float fit = min(float(budget) / total_wanted, 1.0);
    float share = bench.cumulus_columns.y;

    // Pass 2: emit tightly packed child lobes in parallel via WavePrefixSum.
    for (uint off = 0; off < parents.y && count < gen_limit; off += GROW_THREADS)
    {
        uint local_i = off + lane;
        uint p_idx = parents.x + local_i;
        uint n_children = 0;
        float4 cap = 0.0;
        float prio = 1.0;
        uint4 h_parent = 0;
        if (local_i < parents.y)
        {
            cap = cap_axis[p_idx];
            prio = length(cap.xyz);
            float w = 0.0;
            if (cap.w > 0.0)
                w = clamp(lobes_per_summit * prio, 0.5, 7.0);
            else if (cap.w < 0.0)
                w = clamp(1.12 * lobes_per_summit * prio, 0.85, 7.0);
            if (w > 0.0)
            {
                h_parent = pcg4d(uint4(p_idx, seed, 40 + gen, 0));
                // Stochastic rounding preserves exact overall budget while prioritizing exposed tops;
                // guarantee prominent crests & steep walls never roll 0 lobes by unlucky RNG.
                float expected = w * fit;
                n_children = min(uint(floor(expected + hash_unit(h_parent.x))), 7u);
                if (is_cumulus && gen == 0 && prio >= 1.05 && expected >= 0.65)
                {
                    uint min_c = (prio >= 1.65 && expected >= 1.55) ? 3u : ((prio >= 1.25 && expected >= 0.90) ? 2u : 1u);
                    n_children = max(n_children, min_c);
                }
            }
        }

        uint slot_base = count + WavePrefixSum(n_children);
        uint added = WaveActiveSum(n_children);

        if (n_children > 0 && slot_base < gen_limit)
        {
            float4 parent_s = grown[p_idx];
            float4 parent_part = is_cumulus ? sphere_parts_target[first + p_idx] : float4(0.0);
            float4 parent_tower = is_cumulus ? sphere_towers_target[first + p_idx] : float4(0.0);
            uint emit_n = min(n_children, gen_limit - slot_base);
            for (uint j = 0; j < emit_n; j++)
            {
                uint4 h_child = pcg4d(uint4(p_idx * 8u + j, seed, 50 + gen, 0));
                float3 dir = place_cap_direction(cap, j, n_children, h_parent, h_child);
                bool is_flank_parent = is_cumulus && (cap.w < 0.0);
                // Side/flank lobes mix bold billowing side extrusions with crisp fine florets
                // so steep vertical tower walls break into stepped shelves & deep shadow crevices
                // instead of smooth vertical column stripes.
                float2 r_span = is_flank_parent ? (radius_range + float2(-0.08, 0.18)) : radius_range;
                float r_child = is_cumulus
                    ? parent_s.w * pow(share, hash_range(h_child.z, r_span.x, r_span.y))
                    : hash_range(h_child.z, radius_range.x, radius_range.y);
                if (is_cumulus && cumulus_canopy_mode())
                    r_child = min(r_child, 0.17);
                // Radius-coupled embedding: every lobe center stays strictly INSIDE its parent
                // sphere (zero necks, zero floaters), while flank extrusions step boldly outward
                // to sculpt genuine 3D ledges and crevices across vertical walls.
                float embed = cumulus_canopy_mode()
                    ? (is_flank_parent ? lerp(0.24, 0.46, hash_unit(h_child.w)) : lerp(0.38, 0.60, hash_unit(h_child.w)))
                    : ((gen == 0u)
                        ? (is_flank_parent ? lerp(0.24, 0.46, hash_unit(h_child.w)) : lerp(0.32, 0.52, hash_unit(h_child.w)))
                        : (is_flank_parent ? lerp(0.24, 0.44, hash_unit(h_child.w)) : lerp(0.32, 0.52, hash_unit(h_child.w))));
                float d_attach = is_cumulus
                    ? max(parent_s.w - embed * r_child, 0.35 * parent_s.w)
                    : ATTACHMENT * parent_s.w;
                float4 lobe_s = float4(parent_s.xyz + d_attach * dir, r_child);
                uint slot = slot_base + j;
                grown[slot] = lobe_s;
                cloud_parents_target[first + slot] = p_idx;
                // Keep BOTH sunlit crests AND outward flank extrusions high priority in Gen 1 so
                // fine micro-spheres densely coat vertical tower sides as well as tops.
                float child_prio = is_cumulus
                    ? clamp(
                        prio * (is_flank_parent
                            ? lerp(0.96, 1.26, saturate(dir.y * 0.5 + 0.5))
                            : lerp(0.78, 1.14, saturate(dir.y * 0.5 + 0.5))),
                        0.40,
                        1.55)
                    : 1.0;
                cap_axis[slot] = float4(dir * child_prio, is_flank_parent ? 1.06 : 0.94);
                if (is_cumulus)
                {
                    float unit_scale = cumulus_canopy_mode() ? 1.0 : 0.72;
                    float child_unit = (parent_part.w == SPHERE_BASE)
                        ? (max(bench.cumulus_shreds.w, 1.35) * scale * r_child / VARIED_ROW_RADIUS)
                        : (unit_scale * bench.sky_shape.z * scale * r_child / VARIED_TOWER_RADIUS);
                    sphere_parts_target[first + slot] = float4(parent_part.xy, child_unit, parent_part.w);
                    sphere_towers_target[first + slot] = parent_tower;
                }
            }
        }
        count = min(count + added, gen_limit);
    }

    GroupMemoryBarrierWithWaveSync();
    return count;
}

// Parts the cluster in two with `gap` of air between the parts (lane 0 only,
// operating directly on `groupshared grown[]` and reusing `cap_axis` for scratch).
void part_cluster(uint first, inout uint count, float gap)
{
    float low = FLOAT_MAX;
    float high = -FLOAT_MAX;
    for (uint i = 0; i < count; i++)
    {
        float4 sphere = grown[i];
        low = min(low, sphere.x - sphere.w);
        high = max(high, sphere.x + sphere.w);
    }
    float middle = 0.5 * (low + high);
    // group[i] stored in asuint(cap_axis[i].x), kept_as[i] in asuint(cap_axis[i].y).
    for (uint i = 0; i < count; i++)
    {
        float4 sphere = grown[i];
        uint g = abs(sphere.x - middle) < sphere.w ? NO_GROUP : i;
        cap_axis[i].x = asfloat(g);
    }
    bool merged = true;
    while (merged)
    {
        merged = false;
        for (uint i = 0; i < count; i++)
        {
            uint gi = asuint(cap_axis[i].x);
            if (gi == NO_GROUP)
                continue;
            float4 a = grown[i];
            for (uint j = 0; j < i; j++)
            {
                uint gj = asuint(cap_axis[j].x);
                if (gj == NO_GROUP || gi == gj)
                    continue;
                float4 b = grown[j];
                if (distance(a.xyz, b.xyz) >= a.w + b.w)
                    continue;
                uint joined = min(gi, gj);
                gi = joined;
                cap_axis[i].x = asfloat(joined);
                cap_axis[j].x = asfloat(joined);
                merged = true;
            }
        }
    }
    uint largest[2] = { NO_GROUP, NO_GROUP };
    float most[2] = { 0.0, 0.0 };
    for (uint i = 0; i < count; i++)
    {
        uint gi = asuint(cap_axis[i].x);
        if (gi == NO_GROUP)
            continue;
        float volume = 0.0;
        for (uint j = 0; j < count; j++)
        {
            if (asuint(cap_axis[j].x) == gi)
            {
                float radius = grown[j].w;
                volume += radius * radius * radius;
            }
        }
        uint side = grown[i].x > middle ? 1 : 0;
        if (volume > most[side])
        {
            most[side] = volume;
            largest[side] = gi;
        }
    }
    uint kept = 0;
    for (uint i = 0; i < count; i++)
    {
        uint gi = asuint(cap_axis[i].x);
        bool stays = gi != NO_GROUP && (gi == largest[0] || gi == largest[1]);
        cap_axis[i].y = asfloat(stays ? kept : NO_PARENT);
        if (!stays)
            continue;
        uint parent = cloud_parents_target[first + i];
        while (parent != NO_PARENT && asuint(cap_axis[parent].y) == NO_PARENT)
            parent = cloud_parents_target[first + parent];
        grown[kept] = grown[i];
        cloud_parents_target[first + kept] = parent == NO_PARENT ? NO_PARENT : asuint(cap_axis[parent].y);
        kept++;
    }
    count = kept;
    float air = FLOAT_MAX;
    float3 towards = 0.0;
    for (uint i = 0; i < count; i++)
    {
        float4 a = grown[i];
        if (a.x > middle)
            continue;
        for (uint j = 0; j < count; j++)
        {
            float4 b = grown[j];
            float apart = distance(a.xyz, b.xyz);
            if (b.x < middle || apart - a.w - b.w >= air)
                continue;
            air = apart - a.w - b.w;
            towards = (a.xyz - b.xyz) / apart;
        }
    }
    for (uint i = 0; i < count && air != FLOAT_MAX; i++)
    {
        float4 sphere = grown[i];
        sphere.xyz += (sphere.x > middle ? 0.5 : -0.5) * (air - gap) * towards;
        grown[i] = sphere;
    }
}

// Spatially non-uniform local decay age in [0, 1] inside a cloud's recipe frame:
// combines an asymmetric downwind/thermal gradient, coherent 2D patchiness (so dying
// remnants keep denser surviving knots), and outside-in shell aging (Heus & Jonker 2008).
float local_cloud_age(float2 xz, float dom, float stage, float2 primary_center, float2 extent, float w_ref, float2 decay_dir, uint seed)
{
    float2 rel = xz - primary_center;
    float proj = clamp(dot(rel, decay_dir) / max(extent.x, 0.25), -1.0, 1.0);
    float patch = value_noise_2d(xz / max(0.85 * w_ref, 0.35), 27, seed) * 2.0 - 1.0;
    float shell = 0.5 - saturate(dom);
    float spread = lerp(0.28, 1.0, smoothstep(0.0, 0.50, stage));
    return saturate(stage + spread * (0.34 * proj + 0.24 * patch + 0.22 * shell));
}

// Select a convective morphological regime for a cumulus cloud from its seed & WMO kind.
//   Humilis (kind == 0):
//     0 (40%): Broad Flat-Topped Undulating Biscuit/Pad
//     1 (35%): Asymmetric Lopsided Rolling Puff-Cluster
//     2 (25%): Low Irregular Ragged Pad
//   Mediocris (kind >= 1):
// Select a macro morphology regime for a mounds cumulus cloud:
//   Humilis (`kind == 0`):
//     0 (30%): Sprawling flat broken pancake/fingers
//     1 (28%): Eccentric tilted wedge
//     2 (24%): Twin-bumped irregular crescent
//     3 (18%): Ragged carved low bank
//   Mediocris (`kind == 1`):
//     0 (18%): Meandering multi-turret chain/ridge
//     1 (20%): Broad thin shelf with eccentric leaning tower
//     2 (18%): Competing twin/triple pinnacles with central gorge
//     3 (16%): Swept cantilevered wedge/wave
//     4 (15%): Craggy stepped fortress/amphitheater
//     5 (13%): Heavily carved aging tattered remnant
uint choose_cumulus_regime(uint seed, uint kind)
{
    float u = hash_unit(pcg4d(uint4(0, seed, 90, 0)).x);
    if (kind == 0u)
    {
        if (u < 0.30) return 0u;
        if (u < 0.58) return 1u;
        if (u < 0.82) return 2u;
        return 3u;
    }
    if (u < 0.18) return 0u;
    if (u < 0.38) return 1u;
    if (u < 0.56) return 2u;
    if (u < 0.72) return 3u;
    if (u < 0.87) return 4u;
    return 5u;
}

// Select a basal/lower-mid silhouette style for a mounds cumulus cloud:
//   0 (30%): Wide Thin Flat-Bottomed Spreading Skirt
//   1 (25%): Asymmetric Tapered Wedge / Ragged Tail
//   2 (25%): Stepped Terraced Ledges & Concave Undercuts
//   3 (20%): Lean High-Relief / Compact Craggy Base
uint choose_base_style(uint seed, uint kind)
{
    float u = hash_unit(pcg4d(uint4(4, seed, 90, 0)).x);
    if (u < 0.30) return 0u;
    if (u < 0.55) return 1u;
    if (u < 0.80) return 2u;
    return 3u;
}

uint choose_pulse_count(uint seed, uint kind, uint regime)
{
    uint h = pcg4d(uint4(1, seed, 90, 0)).x;
    uint lo = 12u;
    uint hi = 16u;
    if (kind == 0u)
    {
        lo = 10u;
        hi = 14u;
    }
    else if (regime == 5u)
    {
        lo = 10u;
        hi = 14u;
    }
    else
    {
        lo = 12u;
        hi = 16u;
    }
    return min(lo + (h % (hi - lo + 1u)), THERMAL_PULSES_MAX);
}

// Smooth 3D value noise local to cloud_spheres.slang for turbulent entrainment carving.
float carve_noise_3d(float3 p, uint seed)
{
    float3 cell = floor(p);
    float3 f = p - cell;
    f = f * f * (3.0 - 2.0 * f);
    float c[8];
    for (uint k = 0u; k < 8u; k++)
    {
        int3 corner = int3(cell) + int3(int(k & 1u), int((k >> 1u) & 1u), int((k >> 2u) & 1u));
        uint h = pcg4d(uint4(uint(corner.x), uint(corner.y), uint(corner.z), seed ^ 0x9e3779b9u)).x;
        c[k] = hash_unit(h);
    }
    float x00 = lerp(c[0], c[1], f.x);
    float x10 = lerp(c[2], c[3], f.x);
    float x01 = lerp(c[4], c[5], f.x);
    float x11 = lerp(c[6], c[7], f.x);
    return lerp(lerp(x00, x10, f.y), lerp(x01, x11, f.y), f.z);
}

static const uint CARVE_CAVITIES_MAX = 4u;

// Register-only 3D entrainment cavity field: angled flank canyons, upper saddle notches,
// lower-mid undercuts, and outer rim coves that sculpt deep shadowed relief by removing
// spheres cleanly (followed by a connectivity flood-fill in Step 4d).
struct CarveField
{
    float4 pos_r[CARVE_CAVITIES_MAX];
    float4 axis_ext[CARVE_CAVITIES_MAX];
    uint count;

    // Normalized capsule distance: < 1.0 is inside a carved entrainment cavity.
    float eval(float3 p)
    {
        float best = 10.0;
        for (uint c = 0u; c < count; c++)
        {
            float3 d = p - pos_r[c].xyz;
            float3 ax = axis_ext[c].xyz;
            float proj = clamp(dot(d, ax), -axis_ext[c].w, axis_ext[c].w);
            float dist_n = length(d - ax * proj) / max(pos_r[c].w, 1e-4);
            best = min(best, dist_n);
        }
        return best;
    }
};

CarveField build_carve_field(
    uint seed,
    uint kind,
    uint regime,
    Footprint fp,
    float2 extent,
    float depth,
    float2 front_dir,
    float2 slope_dir,
    float4 primary_head)
{
    CarveField cf = {};
    uint4 hc = pcg4d(uint4(0, seed, 97, 0));
    float scale_ref = min(extent.y, max(depth, 0.45));
    uint n_cav;
    if (kind == 0u)
        n_cav = (hash_unit(hc.x) < 0.45) ? 2u : 1u;
    else if (regime == 2u || regime == 4u || regime == 5u)
        n_cav = (hash_unit(hc.x) < 0.55) ? 4u : 3u;
    else
        n_cav = (hash_unit(hc.x) < 0.50) ? 3u : 2u;
    cf.count = min(n_cav, CARVE_CAVITIES_MAX);

    float cav_scale = (kind == 0u) ? 0.72 : 1.0;
    float cav0_ang = hash_range(hc.y, 0.0, 2.0 * PI);
    // Cavity 0: Angled flank canyon / downdraft gorge (surface notch, not a through-hole).
    {
        uint4 h0 = pcg4d(uint4(1, seed, 97, 0));
        float2 dir = float2(cos(cav0_ang), sin(cav0_ang));
        float rim = fp.rim_along(dir);
        float2 xz = dir * (rim * lerp(0.82, 1.12, hash_unit(h0.x)));
        float r = lerp(0.16, 0.26, hash_unit(h0.y)) * scale_ref * cav_scale * (regime == 5u ? 1.12 : 1.0);
        float y = lerp(0.22, 0.58, hash_unit(h0.z)) * depth;
        float pitch = hash_range(h0.w, 0.44, 1.13); // 25..65 deg
        float ax_ang = cav0_ang + PI + hash_range(hc.z, -0.55, 0.55);
        float3 ax = normalize(float3(cos(ax_ang) * cos(pitch), -sin(pitch), sin(ax_ang) * cos(pitch)));
        cf.pos_r[0] = float4(xz.x, y, xz.y, max(r, 0.11));
        cf.axis_ext[0] = float4(ax, lerp(0.45, 0.90, hash_unit(hc.w)) * max(r, 0.11));
    }
    // Cavity 1: Upper saddle / crown notch (never decapitates primary_head).
    if (cf.count >= 2u)
    {
        uint4 h1 = pcg4d(uint4(2, seed, 97, 0));
        float ang = cav0_ang + hash_range(h1.x, 1.2, 4.8);
        float2 dir = float2(cos(ang), sin(ang));
        float rim = fp.rim_along(dir);
        float r = lerp(0.15, 0.24, hash_unit(h1.y)) * scale_ref * cav_scale * (regime == 2u ? 1.12 : 1.0);
        float2 xz = (regime == 2u && fp.count >= 2u)
            ? lerp(fp.thermals[0].xy, fp.thermals[1].xy, 0.52) + dir * lerp(0.08, 0.28, hash_unit(h1.z)) * extent.y
            : dir * (rim * lerp(0.58, 0.94, hash_unit(h1.z)));
        float y = lerp(0.48, 0.92, hash_unit(h1.w)) * depth;
        float3 pos = float3(xz.x, y, xz.y);
        float min_clear = primary_head.w + r + 0.28;
        float3 d_ph = pos - primary_head.xyz;
        float d_len = length(d_ph);
        if (d_len < min_clear)
        {
            float3 push = d_len > 1e-4 ? (d_ph / d_len) : float3(dir.x, 0.15, dir.y);
            pos = primary_head.xyz + normalize(push) * min_clear;
        }
        float ax_ang = ang + 0.5 * PI + hash_range(h1.x, -0.45, 0.45);
        float pitch = hash_range(h1.z, -0.35, 0.35);
        float3 ax = normalize(float3(cos(ax_ang) * cos(pitch), sin(pitch), sin(ax_ang) * cos(pitch)));
        cf.pos_r[1] = float4(pos, max(r, 0.10));
        cf.axis_ext[1] = float4(ax, lerp(0.35, 0.78, hash_unit(h1.y)) * max(r, 0.10));
    }
    // Cavity 2: Lower-mid undercut / shelf hollow.
    if (cf.count >= 3u)
    {
        uint4 h2 = pcg4d(uint4(3, seed, 97, 0));
        float ang = cav0_ang + hash_range(h2.x, 1.8, 4.4);
        float2 dir = float2(cos(ang), sin(ang));
        float rim = fp.rim_along(dir);
        float r = lerp(0.13, 0.22, hash_unit(h2.y)) * scale_ref * cav_scale;
        float2 xz = dir * (rim * lerp(0.84, 1.14, hash_unit(h2.z)));
        float y = lerp(0.02, 0.30, hash_unit(h2.w)) * depth;
        float ax_ang = ang + 0.5 * PI;
        float3 ax = normalize(float3(cos(ax_ang), hash_range(h2.y, 0.10, 0.30), sin(ax_ang)));
        cf.pos_r[2] = float4(xz.x, y, xz.y, max(r, 0.10));
        cf.axis_ext[2] = float4(ax, lerp(0.45, 0.88, hash_unit(h2.z)) * max(r, 0.10));
    }
    // Cavity 3: Secondary rim cove / erosion pocket on trailing/decaying side.
    if (cf.count >= 4u)
    {
        uint4 h3 = pcg4d(uint4(4, seed, 97, 0));
        float2 trail = normalize(-front_dir + 0.55 * slope_dir + float2(1e-4, 0.0));
        float base_a = atan2(trail.y, trail.x) + hash_range(h3.x, -1.15, 1.15);
        float2 dir = float2(cos(base_a), sin(base_a));
        float rim = fp.rim_along(dir);
        float r = lerp(0.14, 0.24, hash_unit(h3.y)) * scale_ref * cav_scale;
        float2 xz = dir * (rim * lerp(0.80, 1.12, hash_unit(h3.z)));
        float y = lerp(0.14, 0.65, hash_unit(h3.w)) * depth;
        float3 ax = normalize(float3(cos(base_a + 1.2), hash_range(h3.x, -0.45, 0.45), sin(base_a + 1.2)));
        cf.pos_r[3] = float4(xz.x, y, xz.y, max(r, 0.10));
        cf.axis_ext[3] = float4(ax, lerp(0.40, 0.82, hash_unit(h3.w)) * max(r, 0.10));
    }
    return cf;
}

// Identify 2 or 3 well-separated thermal indices as competing tower clusters for regime 1.
void find_multicell_clusters(Footprint fp, uint seed, out uint c0, out uint c1, out uint c2, out uint n_clusters)
{
    c0 = 0u;
    c1 = 0u;
    c2 = 0u;
    n_clusters = 1u;
    if (fp.count < 2u)
        return;
    float best_d1 = -1.0;
    for (uint i = 1u; i < fp.count; i++)
    {
        float d = distance(fp.thermals[i].xy, fp.thermals[c0].xy);
        if (d > best_d1)
        {
            best_d1 = d;
            c1 = i;
        }
    }
    n_clusters = 2u;
    if (fp.count >= 4u && hash_unit(pcg4d(uint4(2, seed, 90, 0)).x) < 0.55)
    {
        float best_d2 = -1.0;
        for (uint i = 1u; i < fp.count; i++)
        {
            if (i == c1)
                continue;
            float d = min(distance(fp.thermals[i].xy, fp.thermals[c0].xy), distance(fp.thermals[i].xy, fp.thermals[c1].xy));
            if (d > best_d2)
            {
                best_d2 = d;
                c2 = i;
            }
        }
        if (best_d2 > 0.0)
            n_clusters = 3u;
    }
}

// Register-only parameters describing a single meandering, forked convective plume cell.
struct ThermalPulseMeta
{
    uint root_idx;
    float2 root_xz;
    float2 lean_bias;
    float r0;
    float r_max;
    float top_taper;
    float z_head_target;
    float tau_p;
    float rise_frac;
    float stall_time;
    float pulse_age;
    float collapse;
    float vigor;
    float alpha_expand;
    float spread_bonus;
    float2 slope_dir;
    float lambda;
    float lambda_eff;
    float shear_asym;
    float heading;
    float curve_rate;
    float wander_h;
    float y_curve;
    uint n_spine;
    uint n_fork;
    uint n_crest;
    uint n_steps;
    uint n_buds;
    uint base_style;
    float front_proj;
    bool is_primary;
    bool is_turret;
    bool is_erupting;
};

// Plan one meandering, forked 3D convective plume cell deterministically from the cloud's
// footprint, regime, base_style, shear, and living convective clock `evolve_s`.
ThermalPulseMeta plan_thermal_pulse(
    uint p,
    uint n_pulses,
    uint seed,
    uint kind,
    uint regime,
    uint base_style,
    Footprint fp,
    float w_ref,
    float2 extent,
    float depth,
    float stage,
    float evolve_s,
    float width_norm,
    float2 sheared,
    float scale)
{
    ThermalPulseMeta m = {};
    uint4 hp = pcg4d(uint4(p, seed, 91, 0));
    uint4 hp2 = pcg4d(uint4(p, seed, 92, 0));

    // True cloud-depth meteorological shear number Lambda.
    float w_rise = max(0.42 * updraft_speed(w_ref * scale), 0.15);
    float2 raw_shear_vec = (sheared * depth) / w_rise;
    m.lambda = length(raw_shear_vec);
    m.lambda_eff = m.lambda / (1.0 + m.lambda / 1.75);
    m.slope_dir = m.lambda > 1e-5 ? (raw_shear_vec / m.lambda) : float2(1.0, 0.0);
    m.shear_asym = smoothstep(0.18, 1.05, m.lambda);

    uint4 h_front = pcg4d(uint4(3, seed, 90, 0));
    float f_ang = hash_range(h_front.x, 0.0, 2.0 * PI);
    float2 front_dir = m.lambda > 0.12 ? (-m.slope_dir) : float2(cos(f_ang), sin(f_ang));

    // After one pulse per root, spend up to one per parent link.
    // Remaining humilis pulses grow locally around their chosen root.
    bool junction = kind == 0u && p >= fp.count && p < 2u * fp.count - 1u;

    // Cluster extra tall pulses on active tower thermals for the
    // eccentric-tower and twin-pinnacle regimes.
    uint cluster_id = 0u;
    if (kind >= 1u && regime == 2u)
    {
        uint c0, c1, c2, n_cl;
        find_multicell_clusters(fp, seed, c0, c1, c2, n_cl);
        if (p == 0u || p == 3u) { cluster_id = 0u; m.root_idx = c0; }
        else if (p == 1u || p == 4u) { cluster_id = 1u; m.root_idx = c1; }
        else if (p == 2u && n_cl >= 3u) { cluster_id = 2u; m.root_idx = c2; }
        else { cluster_id = 3u; m.root_idx = hp.x % fp.count; }
    }
    else if (kind >= 1u && regime == 1u)
    {
        // Broad thin shelf with eccentric leaning tower + graduated mid-shoulders (no 90° boot).
        m.root_idx = (p <= 1u) ? 0u : (1u + ((p - 2u) % max(fp.count - 1u, 1u)));
    }
    else if (p < fp.count)
    {
        m.root_idx = p;
    }
    else if (junction)
    {
        m.root_idx = 1u + p - fp.count;
    }
    else
    {
        m.root_idx = (hash_unit(hp.x) < 0.35) ? 0u : (hp.x % fp.count);
    }

    float4 th = fp.thermals[m.root_idx];
    float root_r = 0.5 * (th.z + th.w);
    float j_ang = hash_range(hp.y, 0.0, 2.0 * PI);
    float j_rad = (p < fp.count ? 0.22 : 0.44) * sqrt(hash_unit(hp.z));
    if (kind >= 1u && regime == 2u)
    {
        uint c0, c1, c2, n_cl;
        find_multicell_clusters(fp, seed, c0, c1, c2, n_cl);
        if (p == 0u || p == 3u) { cluster_id = 0u; m.root_idx = c0; }
        else if (p == 1u || p == 4u) { cluster_id = 1u; m.root_idx = c1; }
        else if (p == 2u && n_cl >= 3u) { cluster_id = 2u; m.root_idx = c2; }
        else { cluster_id = 3u; m.root_idx = (p >= 5u && p <= 9u) ? c0 : (hp.x % fp.count); }
        if (p >= 5u && p <= 9u)
        {
            // Fill saddle between competing peaks with graduated mid-body mass (no rabbit ears).
            float t_sad = lerp(0.24, 0.76, hash_unit(hp.z));
            m.root_xz = lerp(fp.thermals[c0].xy, fp.thermals[c1].xy, t_sad) + j_rad * 0.25 * th.zw * float2(cos(j_ang), sin(j_ang));
        }
        else if (p >= fp.count && fp.count >= 2u && (hp.z & 3u) != 0u)
        {
            uint mate = (m.root_idx + 1u + (hp.y % (fp.count - 1u))) % fp.count;
            m.root_xz = lerp(th.xy, fp.thermals[mate].xy, lerp(0.22, 0.78, hash_unit(hp.z)));
        }
        else
        {
            m.root_xz = th.xy + j_rad * th.zw * float2(cos(j_ang), sin(j_ang));
        }
    }
    else if (kind >= 1u && regime == 1u && (p == 2u || p == 3u))
    {
        // Pull graduated mid-shoulders partway toward thermal 0 to kill sharp 90° L-corners.
        m.root_xz = lerp(fp.thermals[0].xy, th.xy, 0.42);
    }
    else if (junction)
    {
        // Keep shallow growth on the branch. Bridging arbitrary pairs fills
        // the gaps between the arms of crescents and forks.
        uint parent = (fp.parent_bits >> (3u * m.root_idx)) & 7u;
        float2 link = fp.thermals[parent].xy - th.xy;
        m.root_xz = th.xy + link * hash_range(hp.z, 0.32, 0.68)
                  + float2(-link.y, link.x) * hash_range(hp.y, -0.24, 0.24);
    }
    else if (kind >= 1u && p >= fp.count && fp.count >= 2u && (hp.z % 5u) != 0u)
    {
        // Bias 80% of extra pulses into the saddles between adjacent thermals so tall clouds
        // build thick, cohesive, terraced convective masses instead of separated stalks.
        uint mate = (m.root_idx + 1u + (hp.y % (fp.count - 1u))) % fp.count;
        m.root_xz = lerp(th.xy, fp.thermals[mate].xy, lerp(0.20, 0.80, hash_unit(hp.z)));
    }
    else
    {
        m.root_xz = th.xy + j_rad * th.zw * float2(cos(j_ang), sin(j_ang));
    }

    // Footprint centroid for consistent front/shear projections.
    float2 fp_cent_sum = float2(0.0);
    float fp_area_sum = 0.0;
    for (uint ci = 0u; ci < fp.count; ci++)
    {
        float4 cth = fp.thermals[ci];
        float cw = cth.z * cth.w;
        fp_cent_sum += cth.xy * cw;
        fp_area_sum += cw;
    }
    float2 fp_centroid = fp_area_sum > 1e-5 ? (fp_cent_sum / fp_area_sum) : fp.thermals[0].xy;
    float2 rel_cent = m.root_xz - fp_centroid;
    float front_proj = clamp(dot(rel_cent, front_dir) / max(extent.x, 0.4), -1.0, 1.0);
    float shear_proj = m.lambda > 1e-5 ? clamp(dot(rel_cent, m.slope_dir) / max(extent.x, 0.4), -1.0, 1.0) : 0.0;
    float ds_t = smoothstep(-0.6, 0.6, shear_proj);

    float2 rel_core = m.root_xz - fp.thermals[0].xy;
    float rel_len = length(rel_core);
    float2 out_dir = rel_len > 1e-4 ? (rel_core / rel_len) : float2(cos(j_ang), sin(j_ang));
    m.lean_bias = rel_len > 1e-4 ? out_dir * 0.14 : float2(0.0);

    // Living convective lifecycle phase tau_p in [0, 1).
    float cycle_s = lerp(420.0, 720.0, width_norm);
    float base_slot = (float(p) + lerp(0.15, 0.85, hash_unit(hp2.x))) / float(max(n_pulses, 1u));
    float phi0 = frac(base_slot + 0.61803399 * float(p) + (stage - 0.5) * 0.22);
    if (kind >= 1u && regime == 3u)
        phi0 = frac(phi0 + lerp(0.22, -0.20, smoothstep(-0.6, 0.6, front_proj)) + 1.0);
    if (m.lambda > 0.12)
        phi0 = frac(phi0 + lerp(-0.14, 0.22, ds_t) * m.shear_asym + 1.0);
    m.tau_p = evolve_s > 0.0 ? frac(phi0 + evolve_s / max(cycle_s, 1.0)) : phi0;
    m.rise_frac = smoothstep(0.0, 0.45, m.tau_p);
    m.stall_time = max(m.tau_p - 0.42, 0.0);

    float downshear_bias = clamp(shear_proj * 0.18 * m.shear_asym, -0.14, 0.20);
    m.pulse_age = 0.0;
    m.base_style = base_style;
    m.front_proj = front_proj;

    // Half-size max sphere cap (<= 0.194 recipe units vs old 0.400/0.476):
    // build full cohesive cloud volume from many plump medium-small sculptural spheres.
    float r_cell_base = lerp(0.34, 0.48, hash_unit(hp2.z)) * root_r;
    m.top_taper = hash_range(hp2.w, 0.72, 0.92);

    float h_frac = 0.60;
    m.is_primary = (p == 0u);
    m.is_erupting = false;
    m.is_turret = false;

    if (kind == 0u)
    {
        if (regime == 0u)
        {
            // Sprawling flat broken pancake/fingers
            h_frac = (p < 2u) ? lerp(0.45, 0.72, hash_unit(hp.w)) : lerp(0.14, 0.40, hash_unit(hp.w));
        }
        else if (regime == 1u)
        {
            // Eccentric tilted wedge
            h_frac = lerp(0.14, 0.94, saturate(0.66 * (front_proj * 0.5 + 0.5) + 0.34 * hash_unit(hp.w)));
        }
        else if (regime == 2u)
        {
            // Twin-bumped irregular crescent
            h_frac = (p <= 1u) ? lerp(0.62, 0.88, hash_unit(hp.w)) : lerp(0.16, 0.46, hash_unit(hp.w));
        }
        else
        {
            // Ragged carved low bank
            h_frac = (p == 0u) ? lerp(0.52, 0.78, hash_unit(hp.w)) : lerp(0.12, 0.42, hash_unit(hp.w));
        }
    }
    else if (regime == 0u)
    {
        // M0 (18%): Meandering multi-turret chain/ridge
        h_frac = (p < 3u) ? lerp(0.62, 0.92, hash_unit(hp.w)) : ((p < 7u) ? lerp(0.38, 0.66, hash_unit(hp.w)) : lerp(0.18, 0.46, hash_unit(hp.w)));
        m.is_turret = (h_frac > 0.56);
    }
    else if (regime == 1u)
    {
        // M1 (20%): Broad shelf with eccentric broad peak + stepped mid-shoulders (no skinny thumb)
        if (p <= 1u)
        {
            h_frac = lerp(0.76, 0.96, hash_unit(hp.w));
            m.is_turret = true;
        }
        else if (p <= 5u)
        {
            h_frac = lerp(0.46, 0.74, hash_unit(hp.w));
            m.is_turret = false;
        }
        else
        {
            h_frac = lerp(0.18, 0.44, hash_unit(hp.w));
            m.is_turret = false;
        }
    }
    else if (regime == 2u)
    {
        // M2 (18%): Competing twin/triple broad domes with graduated mid-shoulders
        if (cluster_id == 0u) { h_frac = lerp(0.78, 0.98, hash_unit(hp.w)); m.is_turret = true; }
        else if (cluster_id == 1u) { h_frac = lerp(0.60, 0.86, hash_unit(hp.w)); m.is_turret = true; }
        else if (cluster_id == 2u) { h_frac = lerp(0.46, 0.72, hash_unit(hp.w)); m.is_turret = true; }
        else if (p <= 7u) { h_frac = lerp(0.46, 0.74, hash_unit(hp.w)); }
        else { h_frac = lerp(0.20, 0.44, hash_unit(hp.w)); }
    }
    else if (regime == 3u)
    {
        // M3 (16%): Swept cantilevered wedge/wave
        float f_t = smoothstep(-0.62, 0.58, front_proj);
        h_frac = lerp(lerp(0.16, 0.34, hash_unit(hp.w)), lerp(0.76, 0.96, hash_unit(hp.w)), f_t);
        m.is_turret = (h_frac > 0.54);
        m.is_primary = (f_t > 0.65 || p == 0u);
    }
    else if (regime == 4u)
    {
        // M4 (15%): Craggy stepped fortress/amphitheater with continuous mid-shoulders
        if (p <= 1u) { h_frac = lerp(0.78, 0.98, hash_unit(hp.w)); m.is_turret = true; m.is_erupting = true; }
        else if (p <= 6u) { h_frac = lerp(0.46, 0.74, hash_unit(hp.w)); m.is_turret = (h_frac > 0.58); }
        else { h_frac = lerp(0.20, 0.46, hash_unit(hp.w)); }
    }
    else
    {
        // M5 (13%): Heavily carved aging tattered remnant (broad low shoulders, no lone spike)
        h_frac = (p < 2u) ? lerp(0.48, 0.76, hash_unit(hp.w)) : ((p < 5u) ? lerp(0.32, 0.56, hash_unit(hp.w)) : lerp(0.14, 0.38, hash_unit(hp.w)));
        m.is_turret = (h_frac > 0.60);
    }

    if (kind >= 1u)
    {
        float fp_h = fp.rises[m.root_idx] / max(fp.tallest, 1e-4);
        h_frac *= lerp(0.82, 1.08, saturate(fp_h));
    }
    if (m.lambda > 0.12)
        h_frac *= lerp(lerp(1.0, 1.12, m.shear_asym), lerp(1.0, 0.56, m.shear_asym), ds_t);
    // Modulate basal/lower-mid silhouette style before breath & clamping.
    if (base_style == 0u)
    {
        if (p >= 3u)
            h_frac *= lerp(0.55, 0.82, hash_unit(hp2.w));
    }
    else if (base_style == 1u)
    {
        float wedge_t = smoothstep(-0.65, 0.65, front_proj);
        h_frac *= lerp(0.40, 1.10, wedge_t);
    }
    else if (base_style == 2u)
    {
        h_frac *= (p == 1u || p == 2u) ? 1.06 : ((p >= 4u) ? 0.70 : 1.0);
    }
    else
    {
        r_cell_base *= 0.88;
        h_frac *= lerp(0.85, 1.06, hash_unit(hp2.w));
    }
    float breath_lo = (kind >= 1u && regime != 0u && regime != 5u) ? 0.78 : 0.70;
    float breath = lerp(breath_lo, 1.06, smoothstep(0.0, 0.45, m.tau_p)) * lerp(1.0, 0.88, smoothstep(0.75, 1.0, m.tau_p));
    h_frac = clamp(h_frac * breath, 0.10, 1.08);

    // Tight crisp age coupling (preserving Iter 16 crispness without excess wispiness).
    float tau_age = lerp(0.04, 0.56, smoothstep(0.18, 0.95, m.tau_p));
    if (kind >= 1u && regime == 3u)
        tau_age = lerp(0.50, 0.08, smoothstep(-0.5, 0.5, front_proj)) + lerp(-0.08, 0.10, m.tau_p);
    float vigor_pull = -0.18 * smoothstep(0.45, 0.92, h_frac) + 0.10 * smoothstep(0.32, 0.10, h_frac);
    float stage_anchor = lerp(0.38 * stage, (kind == 1u ? 0.58 : 0.78) * stage, smoothstep(0.55, 1.0, stage));
    float base_age = lerp(tau_age, stage_anchor + 0.24 * (tau_age - 0.30), 0.68);
    m.pulse_age = clamp(base_age + vigor_pull + downshear_bias + hash_range(hp2.y, -0.04, 0.04), 0.04, 0.88);

    // In an old bank the trailing pulses collapse first. Bias the retreat
    // by local age so a vigorous updraft can outlive its neighbours.
    float decay = kind == 1u ? smoothstep(0.67, 0.96, stage) : 0.0;
    float trailing = smoothstep(-0.24, 0.38, 0.42 * (m.pulse_age - 0.50) - front_proj);
    // Small clouds already lose width during placement.
    float spent = 0.78 * decay * trailing * smoothstep(0.28, 0.75, width_norm);
    m.pulse_age = lerp(m.pulse_age, 0.92, spent);
    m.collapse = MEDIOCRIS_SHRINK * spent;

    // Strict <= 0.194 recipe-unit macro cell radius (at most half of prior 0.400 max).
    // Floor at 0.148 keeps convective mass plump and full-bodied rather than skinny columns.
    float r_cell = clamp(r_cell_base * lerp(0.88, 1.15, smoothstep(0.10, 0.65, h_frac)), 0.148, min(0.194, 0.36 * depth + 0.09));
    m.r0 = r_cell;
    m.r_max = r_cell;

    m.z_head_target = h_frac * depth * 0.80;

    // Full 3D volumetric convective mound packing sized for r <= 0.194 spheres:
    // wide lower belly, thick multi-azimuth body ring, neck collar, and shoulder wings.
    uint4 hm = pcg4d(uint4(p, seed, 98, 0));
    bool tall_cell = (h_frac > 0.46) || m.is_turret;
    uint dyn_spine = uint(clamp(round(m.z_head_target / max(r_cell * 0.88, 0.11)) + 1.0, 3.0, 6.0));
    m.n_spine = tall_cell ? max(dyn_spine, 4u + (hm.x & 1u)) : clamp(dyn_spine, 3u, 4u);
    m.n_fork = tall_cell ? (9u + (hm.y % 4u)) : (5u + (hm.y % 4u)); // tall: 9..12, low: 5..8
    m.n_crest = (h_frac > 0.28) ? (3u + (hm.z & 1u)) : (2u + (hm.z & 1u)); // active: 3..4, low: 2..3
    m.n_steps = m.n_spine + m.n_fork;
    m.n_buds = m.n_crest;

    float2 bias_vec;
    if (regime == 3u)
        bias_vec = lerp(out_dir, front_dir, 0.55) + 0.45 * m.slope_dir;
    else if (m.lambda > 0.18)
        bias_vec = lerp(out_dir, m.slope_dir, 0.50);
    else
        bias_vec = out_dir;
    float base_head = atan2(bias_vec.y, bias_vec.x);
    m.heading = base_head + hash_range(hm.w, -1.65, 1.65);
    m.curve_rate = hash_range(hp.x ^ hm.w, -0.95, 0.95);
    m.wander_h = tall_cell ? lerp(0.22, 0.38, hash_unit(hm.x ^ hp.z)) : lerp(0.24, 0.38, hash_unit(hm.x ^ hp.z));
    if (regime == 1u && p <= 1u)
        m.wander_h = max(m.wander_h, 0.28);
    m.y_curve = (h_frac < 0.35) ? lerp(0.75, 1.08, hash_unit(hm.y ^ hp.w)) : lerp(0.78, 1.24, hash_unit(hm.y ^ hp.w));

    m.vigor = saturate(h_frac);
    m.alpha_expand = 0.0;
    m.spread_bonus = 0.0;
    return m;
}

// Emit one meandering 3D convective plume with a mid-air forked side branch and offset crown sub-heads.
void run_thermal_pulse(
    bool emit,
    uint first,
    uint slot_base,
    uint seed,
    uint kind,
    uint regime,
    uint p,
    ThermalPulseMeta m,
    Footprint fp,
    float depth,
    float4 body_part,
    float scale,
    float2 cloud_center,
    out float4 head_out,
    out float4 base_disc_out)
{
    float H_c = m.z_head_target * (1.0 - 0.66 * m.collapse);
    float grow_s = lerp(0.84, 1.0, smoothstep(0.0, 0.35, m.tau_p)) * lerp(1.0, 0.86, smoothstep(0.80, 1.0, m.tau_p));
    float r_unit_mul = 0.72 * bench.sky_shape.z * scale / VARIED_TOWER_RADIUS;
    float max_top = 0.25 * H_c;
    uint out_i = 0u;

    uint4 h_cell = pcg4d(uint4(p, seed, 93, 0));
    bool low_flat_cell = (H_c < 0.34 * depth) || (m.base_style == 0u && p >= 3u) || (m.base_style == 1u && m.front_proj < -0.15);
    float r_cap = min(0.194, 0.38 * H_c + 0.10);
    float r_start = clamp(m.r0 * lerp(0.95, 1.16, hash_unit(h_cell.x)), min(0.145, r_cap), r_cap);
    float y_start = low_flat_cell ? lerp(-0.34, 0.02, hash_unit(h_cell.z)) * r_start : lerp(-0.22, 0.08, hash_unit(h_cell.z)) * r_start;

    float3 cur_pos = float3(m.root_xz.x, y_start, m.root_xz.y);
    float cur_r = r_start;
    float heading = m.heading;
    float4 highest_head = float4(cur_pos, cur_r);
    float4 fork_anchor = float4(cur_pos, cur_r);
    float heading_at_fork = heading;
    uint fork_step = min(1u + (h_cell.y & 1u), max(m.n_spine, 1u) - 1u);

    // 1. Meandering 3D spine walk (chunky cohesive overlap, capped cleanly at H_c).
    for (uint s = 0u; s < m.n_spine; s++)
    {
        uint4 hs = pcg4d(uint4(p * 16u + s, seed, 94, 0));
        if (s > 0u)
        {
            float t = float(s) / float(max(m.n_spine - 1u, 1u));
            heading += m.curve_rate * (s == 2u ? -0.60 : 1.0) + hash_range(hs.x, -0.52, 0.52);
            float r_next = clamp(m.r0 * lerp(0.88, 1.16, hash_unit(hs.y)) * lerp(1.0, max(m.top_taper, 0.80), t) * grow_s, min(0.135, r_cap), r_cap);
            float y_target = lerp(y_start, max(H_c - r_next, 0.04 * r_next), pow(t, m.y_curve));
            float2 raw_h = float2(cos(heading), sin(heading)) + (0.35 + 0.55 * t) * m.lambda_eff * m.slope_dir + m.lean_bias;
            float rh_len = length(raw_h);
            float2 h_dir = rh_len > 1e-4 ? (raw_h / rh_len) : float2(cos(heading), sin(heading));
            float h_step = m.wander_h * (cur_r + r_next);
            float3 delta = float3(h_dir.x * h_step, y_target - cur_pos.y, h_dir.y * h_step);
            float d_len = length(delta);
            float min_step = 0.36 * (cur_r + r_next);
            float max_step = 0.58 * (cur_r + r_next);
            if (d_len < 1e-5)
                delta = float3(h_dir.x * min_step, 0.0, h_dir.y * min_step);
            else if (d_len < min_step)
                delta *= (min_step / d_len);
            else if (d_len > max_step)
                delta *= (max_step / d_len);

            float3 next_pos = cur_pos + delta;
            next_pos.y = clamp(next_pos.y, -0.36 * r_next, max(min(H_c, 0.96 * depth) - r_next, 0.06 * r_next));
            // Re-clamp 3D step after Y clamp so consecutive spheres stay strictly overlapping.
            float3 d_post = next_pos - cur_pos;
            float post_len = length(d_post);
            float max_post = 0.62 * (cur_r + r_next);
            if (post_len > max_post && post_len > 1e-5)
                next_pos = cur_pos + d_post * (max_post / post_len);

            cur_pos = next_pos;
            cur_r = r_next;
        }
        if (s == fork_step)
        {
            fork_anchor = float4(cur_pos, cur_r);
            heading_at_fork = heading;
        }
        if (cur_pos.y + cur_r > highest_head.y + highest_head.w)
            highest_head = float4(cur_pos, cur_r);
        max_top = max(max_top, cur_pos.y + cur_r);
        if (emit)
        {
            float t_age = float(s) / float(max(m.n_spine, 1u));
            float s_age = clamp(m.pulse_age + lerp(0.05, -0.05, t_age), 0.04, 0.88);
            float s_mix = body_part.x * lerp(1.32, 0.25, s_age * s_age);
            uint slot = slot_base + out_i++;
            grown[slot] = float4(cur_pos, cur_r);
            cloud_parents_target[first + slot] = NO_PARENT;
            sphere_parts_target[first + slot] = float4(s_mix, 0.0, r_unit_mul * cur_r, SPHERE_TOWER);
            sphere_towers_target[first + slot] = float4(0.0, 0.0, s_age, TOWER_BODY);
            cap_axis[slot] = float4(0.0);
        }
    }

    // 2. Broad stepped flanking shoulder buttresses & overhanging lobe (no 90° chimneys or antler rays).
    float4 fork_tip = fork_anchor;
    if (m.n_fork > 0u)
    {
        uint4 hf0 = pcg4d(uint4(p * 16u + 1u, seed, 95, 0));
        float fork_sign = hash_unit(hf0.x) < 0.5 ? 1.0 : -1.0;
        float base_fork_h = heading_at_fork + fork_sign * hash_range(hf0.y, 0.85, 2.05);
        float max_fork_top = min(H_c * 0.92, 0.92 * depth);
        float3 f_pos = fork_anchor.xyz;
        float f_r = fork_anchor.w;
        float3 root_anchor = float3(m.root_xz.x, max(y_start + 0.35 * r_start, 0.02), m.root_xz.y);
        for (uint f = 0u; f < m.n_fork; f++)
        {
            uint4 hf = pcg4d(uint4(p * 16u + 8u + f, seed, 95, 0));
            float3 src_pos;
            float src_r;
            float f_head;
            float f_pitch;
            float next_r;
            float step_l;
            if (f <= 2u)
            {
                // Broad lower-body belly lobes flaring widely from the lower spine (kills skinny stalks).
                src_pos = lerp(root_anchor, fork_anchor.xyz, 0.28);
                src_r = lerp(r_start, fork_anchor.w, 0.28);
                f_head = base_fork_h + float(f) * 2.094 + hash_range(hf.y, -0.45, 0.45);
                f_pitch = hash_range(hf.x, -0.24, 0.26);
                next_r = clamp(src_r * lerp(0.96, 1.14, hash_unit(hf.x)), 0.15, 0.194);
                step_l = lerp(0.52, 0.70, hash_unit(hf.z)) * (src_r + next_r);
            }
            else if (f <= 6u)
            {
                // Thick multi-azimuth mid-body ring wrapping the core spine horizontally.
                src_pos = fork_anchor.xyz;
                src_r = fork_anchor.w;
                f_head = base_fork_h + float(f - 3u) * 1.571 + hash_range(hf.y, -0.42, 0.42);
                f_pitch = hash_range(hf.x, -0.26, 0.30);
                next_r = clamp(src_r * lerp(0.92, 1.12, hash_unit(hf.x)), 0.145, 0.194);
                step_l = lerp(0.50, 0.68, hash_unit(hf.z)) * (src_r + next_r);
            }
            else if (f <= 9u)
            {
                // Upper-mid buttresses padding the neck beneath the crown head (no lollipop stalks).
                src_pos = lerp(fork_anchor.xyz, highest_head.xyz, 0.62);
                src_r = lerp(fork_anchor.w, highest_head.w, 0.62);
                f_head = base_fork_h + float(f - 7u) * 2.094 + hash_range(hf.y, -0.50, 0.50);
                f_pitch = hash_range(hf.x, -0.22, 0.32);
                next_r = clamp(src_r * lerp(0.88, 1.08, hash_unit(hf.x)), 0.135, 0.194);
                step_l = lerp(0.46, 0.64, hash_unit(hf.z)) * (src_r + next_r);
            }
            else
            {
                // Continuing chunky lateral shoulder wings off the previous buttress (fused mass, wide volume).
                src_pos = f_pos;
                src_r = f_r;
                f_head = base_fork_h + float(f) * 1.25 + hash_range(hf.y, -0.65, 0.65);
                f_pitch = hash_range(hf.x, -0.20, 0.28);
                float f_cap = min(0.194, max(1.02 * f_r, 0.16));
                next_r = clamp(f_r * lerp(0.88, 1.08, hash_unit(hf.x)), min(0.13, f_cap), max(f_cap, 0.13));
                step_l = lerp(0.48, 0.66, hash_unit(hf.z)) * (src_r + next_r);
            }
            float3 f_dir = float3(cos(f_head) * cos(f_pitch), sin(f_pitch), sin(f_head) * cos(f_pitch));
            float3 next_pos = src_pos + f_dir * step_l;
            next_pos.y = clamp(next_pos.y, -0.34 * next_r, max(max_fork_top - next_r, -0.12 * next_r));
            float3 dp = next_pos - src_pos;
            float dp_len = length(dp);
            float max_dp = 0.72 * (src_r + next_r);
            if (dp_len > max_dp && dp_len > 1e-5)
                next_pos = src_pos + dp * (max_dp / dp_len);
            f_pos = next_pos;
            f_r = next_r;
            fork_tip = float4(f_pos, f_r);
            if (f_pos.y + f_r > highest_head.y + highest_head.w)
                highest_head = fork_tip;
            max_top = max(max_top, f_pos.y + f_r);
            if (emit)
            {
                float f_age = clamp(m.pulse_age + 0.03, 0.04, 0.86);
                float f_mix = body_part.x * lerp(1.32, 0.25, f_age * f_age);
                uint slot = slot_base + out_i++;
                grown[slot] = fork_tip;
                cloud_parents_target[first + slot] = NO_PARENT;
                sphere_parts_target[first + slot] = float4(f_mix, 0.0, r_unit_mul * f_r, SPHERE_TOWER);
                sphere_towers_target[first + slot] = float4(0.0, 0.0, f_age, TOWER_BODY);
                cap_axis[slot] = float4(0.0);
            }
        }
    }

    // 3. Asymmetric offset crown sub-heads (broad ragged cauliflower crests, zero floaters).
    for (uint b = 0u; b < m.n_crest; b++)
    {
        uint4 hb = pcg4d(uint4(p * 8u + b, seed, 96, 0));
        float4 par = (b == 1u && m.n_fork > 0u) ? fork_tip : highest_head;
        float r_b = clamp(par.w * lerp(0.82, 1.06, hash_unit(hb.x)), 0.12, 0.188);
        float alpha = lerp(0.35, 1.12, hash_unit(hb.y));
        float phi = heading + float(b) * 2.4 + hash_range(hb.z, -0.75, 0.75);
        float2 rh = float2(cos(phi), sin(phi)) + 0.42 * m.lambda_eff * m.slope_dir;
        float rh_len = length(rh);
        rh = rh_len > 1e-4 ? (rh / rh_len) : float2(cos(phi), sin(phi));
        float3 bud_dir = float3(sin(alpha) * rh.x, cos(alpha), sin(alpha) * rh.y);
        float d_b = lerp(0.50, 0.66, hash_unit(hb.w)) * (par.w + r_b);
        float3 p3 = par.xyz + bud_dir * d_b;
        p3.y = clamp(p3.y, 0.08 * r_b, max(min(H_c * 1.04, 0.98 * depth) - r_b, 0.08 * r_b));
        float3 dp = p3 - par.xyz;
        float dp_len = length(dp);
        float max_dp = 0.70 * (par.w + r_b);
        if (dp_len > max_dp && dp_len > 1e-5)
            p3 = par.xyz + dp * (max_dp / dp_len);
        max_top = max(max_top, p3.y + r_b);
        if (emit)
        {
            float bud_age = clamp(m.pulse_age - 0.07 + hash_range(hb.w, -0.03, 0.03), 0.04, 0.82);
            float bud_mix = body_part.x * lerp(1.32, 0.25, bud_age * bud_age);
            uint slot = slot_base + out_i++;
            grown[slot] = float4(p3, r_b);
            cloud_parents_target[first + slot] = NO_PARENT;
            sphere_parts_target[first + slot] = float4(bud_mix, 0.0, r_unit_mul * r_b, SPHERE_TOWER);
            sphere_towers_target[first + slot] = float4(0.0, 0.0, bud_age, TOWER_BODY);
            cap_axis[slot] = float4(0.0);
        }
    }

    // Build curved 2-segment volumetric plume capsule params into groupshared via outputs:
    // `pulse_roots[p]` = (root_x, root_y, root_z, r_plume_base)
    // `base_disc_out`  = (mid_x, mid_y, mid_z, r_plume_mid)
    // `head_out`       = (head_x, head_y, head_z, r_plume_top)
    float r_vol_scale = (kind == 0u) ? 1.08 : 1.05;
    float r_env_base = clamp(max(m.r0 * lerp(2.25, 3.25, hash_unit(h_cell.x)) * r_vol_scale, 0.54 * H_c), 0.36, 0.90);
    float r_env_mid = clamp(max(r_env_base * lerp(0.86, 1.06, hash_unit(h_cell.y)), 0.44 * H_c), 0.34, 0.84);
    float r_env_top = clamp(r_env_mid * lerp(0.62, 0.84, hash_unit(h_cell.w)), 0.24, 0.62);
    float3 env_root = float3(m.root_xz.x, max(y_start, -0.02), m.root_xz.y);
    // Strict height-to-width aspect ratio cap so skinny tall towers/thumbs can NEVER form.
    float max_head_y = min(min(H_c, 0.82 * depth) - 0.55 * r_env_top, max(1.12 * r_env_mid, 0.14));
    float head_y_cap = max(max_head_y, 0.08);
    // Keep tall towers broad-shouldered & anchored gently (no leaning smokestacks).
    float3 env_mid = lerp(env_root, float3(highest_head.x, head_y_cap, highest_head.z), 0.42) + float3(cos(heading) * r_env_mid * 0.26, 0.02 * H_c, sin(heading) * r_env_mid * 0.26);
    float3 env_head = float3(highest_head.x, clamp(head_y_cap, 0.08, max(depth * 0.82 - 0.55 * r_env_top, 0.10)), highest_head.z);
    if (!emit)
    {
        // Lose the crown faster than the broad, low remnants at the root.
        head_out = float4(env_head, r_env_top * (1.0 - 0.62 * m.collapse));
        base_disc_out = float4(env_mid, r_env_mid * (1.0 - 0.52 * m.collapse));
        pulse_roots[p] = float4(env_root, r_env_base * (1.0 - 0.35 * m.collapse));
        pulse_ages[p] = m.pulse_age;
    }
    else
    {
        head_out = highest_head;
        base_disc_out = float4(m.root_xz, max(m.r0 * 2.55, 0.44), m.pulse_age);
    }

    if (emit)
    {
        float tower_top = max(max_top, highest_head.y + highest_head.w);
        for (uint k = 0u; k < out_i; k++)
            sphere_towers_target[first + slot_base + k].y = tower_top;
    }
}

float mounds_sd_cone_seg(float3 p, float3 a, float ra, float3 b, float rb)
{
    float3 ba = b - a;
    float l2 = dot(ba, ba);
    float t = l2 > 1e-6 ? clamp(dot(p - a, ba) / l2, 0.0, 1.0) : 0.0;
    return length(p - (a + ba * t)) - lerp(ra, rb, t);
}

float mounds_smin(float a, float b, float k)
{
    float h = max(k - abs(a - b), 0.0) / max(k, 1e-5);
    return min(a, b) - h * h * k * 0.25;
}

float mounds_smax(float a, float b, float k)
{
    return -mounds_smin(-a, -b, k);
}

// Smooth 3D convective cloud SDF for mounds: union of curved 2-segment thermal plumes,
// broad branching lower convective deck, coherent 3D turbulent warp, and CarveField canyons.
float eval_mounds_sdf(
    float3 p,
    uint n_pulses,
    uint seed,
    uint kind,
    uint base_style,
    Footprint fp,
    CarveField carve,
    float depth,
    float2 front_dir,
    bool use_noise,
    out float age_out)
{
    float d = 1e6;
    float best_age = 0.35;
    float best_d_p = 1e6;
    const float k_seg = 0.11;
    const float k_uni = 0.13;
    for (uint i = 0u; i < n_pulses; i++)
    {
        float4 pa = pulse_roots[i];
        float4 pm = base_discs[i];
        float4 pb = pulse_heads[i];
        float d1 = mounds_sd_cone_seg(p, pa.xyz, pa.w, pm.xyz, pm.w);
        float d2 = mounds_sd_cone_seg(p, pm.xyz, pm.w, pb.xyz, pb.w);
        float dp = (abs(d1 - d2) < k_seg) ? mounds_smin(d1, d2, k_seg) : min(d1, d2);
        if (dp < best_d_p)
        {
            best_d_p = dp;
            best_age = pulse_ages[i];
        }
        d = (abs(d - dp) < k_uni) ? mounds_smin(d, dp, k_uni) : min(d, dp);
    }

    // Lower convective shelf following exact non-convex footprint (crisper, flatter bases).
    uint owner = 0u;
    float dome_val = 0.0;
    float env_h = fp.envelope(p.xz, 0.0, owner, dome_val);
    if (env_h > 0.03)
    {
        float fp_frac = saturate(fp.rises[owner] / max(fp.tallest, 1e-4));
        float deck_mod = (base_style == 0u) ? 0.80 : ((base_style == 3u) ? 1.12 : 1.0);
        if (base_style == 1u)
        {
            float wp = clamp(dot(p.xz - fp.thermals[0].xy, front_dir) / 2.2, -1.0, 1.0);
            deck_mod *= lerp(0.50, 1.12, wp * 0.5 + 0.5);
        }
        float deck_h = lerp(0.18, 0.36, fp_frac) * depth * deck_mod;
        float r_shelf = clamp(smoothstep(0.02, 0.36, env_h) * 0.34, 0.0, 0.34);
        float d_slab = max(p.y - deck_h, -0.07 - p.y);
        float d_deck = max(d_slab, 0.14 - r_shelf);
        d = (abs(d - d_deck) < 0.18) ? mounds_smin(d, d_deck, 0.18) : min(d, d_deck);
    }

    // Evaluate 3D ridged convective turbulence ONLY near the surface band (4x fewer noise calls!).
    float n1 = 0.0;
    if (use_noise && d > -0.26 && d < 0.28)
    {
        n1 = carve_noise_3d(p * 1.25, seed ^ 0x31a9u) - 0.5;
        float n2 = carve_noise_3d(p * 2.35 + float3(3.7, 1.9, 5.3), seed ^ 0x77b1u) - 0.5;
        float ridge = 1.0 - abs(2.0 * n2);
        d += n1 * (kind == 0u ? 0.13 : 0.19) + (ridge - 0.5) * 0.16;
    }

    // Stronger CarveField entrainment canyons & upper saddle notches for dramatic stepped relief.
    if (d < 0.26)
    {
        float c_val = carve.eval(p);
        if (c_val < 1.15)
        {
            float d_carve = (0.80 - c_val) * 0.36;
            d = mounds_smax(d, d_carve, 0.10);
        }
    }

    // Grounded flat-ish LCL base (slightly ragged via n1).
    float lcl_y = -0.04 + 0.05 * n1;
    d = max(d, lcl_y - p.y);
    age_out = best_age;
    return d;
}

static const float FRACTUS_EDDY_M = 1450.0;
static const float FRACTUS_YAW = 2.1; // radians either side of the wind

// A shared field in the drifting sky, independent of the tile and the
// individual shred. The four channels steer heading, bend, arch and slope.
// Differentiate the same interpolation for heading change per bench unit.
float4 fractus_eddy(float2 position, out float2 heading_gradient)
{
    float cells_per_unit = bench.origin.w / FRACTUS_EDDY_M;
    float2 at = position * cells_per_unit;
    int2 cell = int2(floor(at));
    float2 f = at - float2(cell);
    float2 u = f * f * (3.0 - 2.0 * f);
    float4 corners[4];
    for (uint k = 0; k < 4; k++)
    {
        uint2 corner = uint2(cell + int2(k & 1, k >> 1));
        uint4 bits = pcg4d(uint4(corner, 140, pool.counts.y));
        corners[k] = float4(bits >> 8u) / 8388608.0 - 1.0;
    }
    float4 low = lerp(corners[0], corners[1], u.x);
    float4 high = lerp(corners[2], corners[3], u.x);
    float dx = lerp(corners[1].x - corners[0].x, corners[3].x - corners[2].x, u.y);
    heading_gradient = FRACTUS_YAW * cells_per_unit * 6.0 * f * (1.0 - f) * float2(dx, high.x - low.x);
    return lerp(low, high, u.y);
}

// Both loose fractus and attached wisps use the same tapered segment and
// conservative bounds. The brick kernel filters their profiles by voxel size.
void store_ribbon(uint slot, float3 prev, float3 p, float2 prev_r, float2 r, float3 lateral,
    float angle, float packed_profile, inout float3 low, inout float3 high)
{
    float3 axis = 0.5 * (p - prev);
    float3 mid = prev + axis;
    float3 dir = axis * rsqrt(max(dot(axis, axis), 1e-9));
    // Reference the horizon, even on a tight turn. Projecting a
    // fixed lateral vector onto the bend can roll it upright.
    float3 flat = cross(dir, float3(0.0, 1.0, 0.0));
    flat = dot(flat, flat) > 1e-8 ? normalize(flat) : lateral;
    float3 side = flat * cos(angle) + cross(flat, dir) * sin(angle);
    float2 radii = max(prev_r, r);
    float bound = length(axis) + RIBBON_SKIRT * max(radii.x, radii.y) + ribbon_warp();
    float proxy = sqrt(radii.x * radii.y);
    cloud_spheres_target[slot] = float4(mid, proxy);
    sphere_parts_target[slot] = float4(axis, -packed_profile);
    sphere_towers_target[slot] = float4(side, pack_ribbon_pair(float2(prev_r.y, r.y)));
    sphere_bands_target[slot] = float4(-proxy, bound - proxy, WISP_SCORE_RIBBON, pack_ribbon_pair(float2(prev_r.x, r.x)));
    cloud_parents_target[slot] = NO_PARENT;
    low = min(low, mid - bound);
    high = max(high, mid + bound);
}

uint fractus_source(uint seed, uint family, uint roots, uint strands, out uint4 a)
{
    // Retain a few larger updrafts from the scattered candidates. Their
    // smaller neighbours now grow from them instead of floating separately.
    uint source = family;
    a = pcg4d(uint4(source, seed, 110, 0));
    for (uint i = family + roots; i < strands; i += roots)
    {
        uint4 candidate = pcg4d(uint4(i, seed, 110, 0));
        if (candidate.z > a.z)
        {
            source = i;
            a = candidate;
        }
    }
    return source;
}

// One lane per ribbon, ordered by generation so a smaller LOD budget
// always keeps the parents. A secondary can itself carry a torn-off tip.
void grow_fractus_patch(uint lane, uint cloud, CloudRecord record, uint limit)
{
    uint seed = record.seed.x;
    uint4 draw = pcg4d(uint4(0, seed, 109, 0));
    uint strands = uint(bench.cumulus_fractus.x * hash_range(draw.x, 0.48, 1.0) + hash_unit(draw.y));
    strands = clamp(strands, 1u, 16u);
    uint roots = clamp((strands + (draw.w & 3u)) / 4, 1u, 3u);
    // Distribute branches round-robin, then give each at most one tip.
    // Worst case at 16 strands is 3 * 8 + 7 * 4 + 6 * 2 = 64 segments.
    uint first_tip = roots + (strands - roots + 1) / 2;
    uint generation = lane < roots ? 0 : lane < first_tip ? 1 : 2;
    uint parent = lane < first_tip ? lane % roots : roots + lane - first_tip;
    uint family = parent % roots;
    uint4 shape = pcg4d(uint4(lane, seed, 112, 0));
    uint steps = generation == 0 ? 5 + (shape.x & 3u) : generation == 1 ? 3 + (shape.x & 1u) : 2;
    uint slots = lane < strands ? steps : 0;
    uint start = WavePrefixSum(slots);
    uint count = min(limit, WaveActiveSum(slots));

    uint4 a;
    uint source = fractus_source(seed, family, roots, strands, a);
    uint4 b = pcg4d(uint4(source, seed, 111, 0));

    // Use the same drifting patch positions as the mound placement pass.
    float azimuth = hash_range(a.x, 0.0, 2.0 * PI);
    float reach = bench.cumulus_fractus.y * sqrt(hash_unit(a.y));
    float2 offset = float2(cos(azimuth), sin(azimuth) * hash_range(draw.z, 0.42, 0.95)) * reach;
    float2 turn = record.turn.xy;
    float2 centre = float2(dot(turn, offset), dot(float2(-turn.y, turn.x), offset));
    float growth = hash_unit(a.z);
    float scale = lerp(0.34, 1.45, growth * growth);
    float core = smoothstep(0.56, 0.92, 0.53 * growth + 0.47 * hash_unit(b.y));
    core *= saturate(log2(max(bench.cumulus_shreds.y, 1.0)) / 3.0);
    // Only one spine can sustain a dense core. Rank the full patch so
    // dropping branches at lower LOD cannot move it to another spine.
    float score = lane < roots ? growth * (0.5 + core) : -1.0;
    float best = WaveActiveMax(score);
    uint primary = WaveActiveMin(score == best ? lane : GROW_THREADS);
    core = lane == primary ? core : 0.0;
    float size = bench.cumulus_fractus.z * scale;
    float lift = bench.cumulus_shreds.x * record.shape.z * hash_unit(a.w) + 0.42 * size;
    float3 origin = record.place.xyz + float3(centre.x, lift, centre.y);
    // Keep even the most scattered families within reach of a short
    // connecting branch. All members of a family share the same origin.
    float3 main_origin = WaveReadLaneAt(origin, primary);
    float3 scatter = origin - main_origin;
    float reach_limit = 3.9 * (size + WaveReadLaneAt(size, primary));
    origin = main_origin + scatter * min(1.0, reach_limit * rsqrt(max(dot(scatter, scatter), 1e-9)));
    float2 heading_gradient;
    float4 eddy = fractus_eddy(origin.xz - pool.drift.xy, heading_gradient);
    float heading = FRACTUS_YAW * eddy.x + hash_range(b.x, -0.27, 0.27);
    float2 wind = bench.wind.xy;
    float2 direction = cos(heading) * wind + sin(heading) * float2(-wind.y, wind.x);
    float3 up = float3(0.0, 1.0, 0.0);
    float span = size * bench.cumulus_shreds.z * hash_range(b.w, 2.90, 4.68);
    float width = size * hash_range(b.z, 0.86, 1.32);
    float mixing = bench.cumulus_fractus.w * pow(bench.cumulus_shreds.y, hash_unit(b.y));
    float metres = bench.origin.w;
    float extinction = cumulus_extinction(lift * metres, mixing * metres, cloud_profiles[cloud], bench.bases.w * metres);
    float3 low = FLOAT_MAX;
    float3 high = -FLOAT_MAX;

    // Pass actual knots (position and half-width) and their local headings
    // to the next generation in registers. All lanes participate in shuffles.
    float4 root = float4(origin, width);
    float4 destination = 0.0;
    float inherited_weight = 0.0;
    float2 way = direction;
    for (uint level = 0; level < 3; ++level)
    {
        float first_weight = 0.0, last_weight = 0.0;
        float4 first = root;
        float4 last = root;
        float2 first_dir = way;
        float2 last_dir = way;
        if (level == generation && start < count)
        {
            bool spine = level == 0;
            bool bridge = level == 1 && destination.w > 0.0;
            uint4 c = pcg4d(uint4(lane, seed, 113, 0));
            uint4 d = pcg4d(uint4(lane, seed, 117, 0));
            float yaw = spine ? 0.0 : ((d.x & 1u) != 0 ? 1.0 : -1.0) * hash_range(d.x, 0.68, 1.97);
            float2 bearing = way * cos(yaw) + float2(-way.y, way.x) * sin(yaw);
            float length_scale = spine ? 1.0 : level == 1 ? hash_range(d.z, 0.36, 0.67) : hash_range(d.z, 0.22, 0.40);
            float ribbon_length = span * length_scale;
            float radius = spine ? width : root.w * hash_range(d.w, 0.73, 0.98);
            float3 tangent = float3(bearing.x, 0.0, bearing.y);
            if (bridge)
            {
                float3 delta = destination.xyz - root.xyz;
                ribbon_length = length(delta);
                if (dot(delta.xz, delta.xz) > 1e-9)
                    bearing = normalize(delta.xz);
                tangent = delta / max(ribbon_length, 1e-5);
                radius = max(0.5 * (root.w + destination.w), 0.72 * bench.cumulus_fractus.z);
            }
            float3 lateral = float3(-bearing.y, 0.0, bearing.x);
            float heading_change = dot(heading_gradient, bearing) * ribbon_length;
            float bend_side = clamp(0.25 * eddy.y - heading_change / 8.0 + hash_range(c.x, -0.16, 0.16), -0.31, 0.31);
            float arch = clamp(0.125 * eddy.z + hash_range(c.y, -0.11, 0.11), -0.17, 0.17);
            float3 bend = bend_side * lateral + arch * up;
            float slope = 0.09 * eddy.w + (spine ? hash_range(d.y, -0.12, 0.12)
                : ((d.y & 1u) == 0 ? -1.0 : 1.0) * hash_range(d.y, 0.13, 0.34));
            if (bridge)
            {
                bend *= 0.54;
                slope = 0.0;
            }
            float roll = 0.18 * eddy.y + hash_range(c.z, -0.14, 0.14);
            float twist = 0.52 * eddy.z + hash_range(c.w, -0.34, 0.34);
            float thickness = hash_range(shape.z, 0.41, 0.61) + 0.06 * core;
            bool hook = spine && hash_unit(shape.w) < 0.37 + 0.25 * eddy.w;
            // Most tips continue their parent. Even torn tips drift only
            // a fraction of their length from the junction.
            bool loose = level == 2 && hash_unit(shape.w) < 0.04;
            uint near_peak = spine ? 1 + (shape.y & 1u) : 1;
            uint far_peak = spine ? max(near_peak + 2, steps - 1 - ((shape.y >> 1) & 1u)) : steps - 1;
            // Let one end trail away into a thinner, more dilute remnant.
            float taper = hash_range(shape.y, 0.10, 0.52);
            float opacity = extinction * (spine ? 1.24 : level == 1 ? 1.08 : 0.81);
            // Anchor at the less tapered knot. Branches continue the fade
            // from their junction instead of growing another bright centre.
            bool reverse_trail = spine && (shape.y & 4u) != 0;
            uint anchor = reverse_trail ? far_peak : near_peak;
            float prev_weight = 0.0;
            float3 prev = 0.0;
            float2 prev_r = 0.0;
            for (uint j = 0; j <= steps && start + j <= count; ++j)
            {
                uint4 knot = pcg4d(uint4(lane, seed, 121 + j, 0));
                bool end = j == 0 || j == steps;
                float t = (float(j) + (end ? 0.0 : hash_range(knot.z, -0.24, 0.24))) / float(steps);
                float s = t - (spine ? 0.5 : 0.0);
                float3 p = root.xyz + ribbon_length * (s * (tangent + up * slope)
                    + (4.0 * t * (1.0 - t) - (spine ? 1.0 : 0.0)) * bend);
                // A crosswind meander offsets the two knots in opposite
                // directions, leaving a bite out of the side of the sheet.
                if (spine)
                {
                    float weave = sin(2.0 * PI * t) * (hook ? 0.48 : 0.92);
                    p += width * weave * (hash_range(c.z, -0.82, 0.82) * lateral
                        + hash_range(d.w, -0.36, 0.36) * up);
                }
                if (hook)
                {
                    float phase = max(t - 0.40, 0.0) * 6.2;
                    p += ribbon_length * ((0.16 * sin(phase) - phase / 6.2) * tangent
                        + (1.0 - cos(phase)) * (-0.42 * bend_side * lateral + 0.165 * up));
                }
                p += radius * (hash_range(knot.x, -0.26, 0.26) * up + hash_range(knot.y, -0.42, 0.42) * lateral);
                // Keep the whole family in a shallow layer, even on a curl.
                float rise = p.y - origin.y;
                if (!bridge)
                    p.y = origin.y + rise * rsqrt(1.0 + 0.86 * rise * rise / max(width * width, 1e-6));
                // Span the actual height difference and pin the two ends
                // after applying the jitter, even on sloping connections.
                if (bridge && end)
                    p = j == 0 ? root.xyz : destination.xyz;
                else if (loose)
                    p += tangent * (hash_range(shape.y, 0.35, 0.76) * ribbon_length);
                else if (!spine && j == 0)
                    p = root.xyz;

                bool peak = j == near_peak || j == far_peak;
                float w = end ? hash_range(knot.w, 0.24, 0.51) : peak ? hash_range(knot.w, 0.79, 1.15)
                    : hash_range(knot.w, 0.22, 0.78);
                float trail = reverse_trail ? 1.0 - t : t;
                w *= 1.12 - taper * smoothstep(0.12, 0.88, trail);
                if (bridge && end)
                    w = 0.74;
                else if (!spine && !loose && j == 0)
                    w = 0.64;
                float weight = spine ? core * (1.0 - smoothstep(0.0, 3.3, abs(float(j) - float(anchor))))
                    : (loose ? 0.0 : inherited_weight * 0.82 * (1.0 - smoothstep(0.0, 0.94, t)));
                // Ease narrow necks and secondary bulges toward a common
                // width, retaining the original taper at the ends.
                if (!end)
                    w = lerp(w, lerp(0.72, 0.92, weight), 0.58);
                float2 r = radius * w * float2(1.0, thickness * hash_range(knot.z, 0.77, 1.22));
                if (peak && level < 2)
                {
                    float2 local_dir = normalize((p - prev).xz + 0.55 * ribbon_length / steps * bearing);
                    if (j == near_peak)
                    {
                        first_weight = weight;
                        first = float4(p, r.x);
                        first_dir = local_dir;
                    }
                    else
                    {
                        last_weight = weight;
                        last = float4(p, r.x);
                        last_dir = local_dir;
                    }
                }
                if (j > 0)
                {
                    uint slot = cloud * CLOUD_SPHERES_MAX + start + j - 1;
                    float angle = clamp(roll + twist * (t - 0.5), -0.44, 0.44);
                    float profile = pack_fractus_profile(opacity, float2(prev_weight, weight));
                    store_ribbon(slot, prev, p, prev_r, r, lateral, angle, profile, low, high);
                }
                prev = p;
                prev_r = r;
                prev_weight = weight;
            }
        }
        if (level < 2)
        {
            bool early = level == 0 ? ((lane / roots + source) & 1u) != 0 : (shape.y & 1u) != 0;
            // Shuffle both knots before selecting one. Branching on the
            // child's choice would exclude some parent lanes from the read.
            float4 near_root = WaveReadLaneAt(first, parent);
            float4 far_root = WaveReadLaneAt(last, parent);
            float2 near_dir = WaveReadLaneAt(first_dir, parent);
            float2 far_dir = WaveReadLaneAt(last_dir, parent);
            float near_weight = WaveReadLaneAt(first_weight, parent);
            float far_weight = WaveReadLaneAt(last_weight, parent);
            inherited_weight = early ? near_weight : far_weight;
            root = early ? near_root : far_root;
            way = early ? -near_dir : far_dir;

            // Reuse the first branch of each secondary spine to join its
            // closest thick knot to the primary spine. No extra slots. If
            // the two already overlap, keep the free branch instead.
            if (level == 0 && roots > 1)
            {
                float4 main_near = WaveReadLaneAt(first, primary);
                float4 main_far = WaveReadLaneAt(last, primary);
                if (generation == 1 && lane < 2 * roots && family != primary)
                {
                    float2 near_dist = float2(distance(near_root.xyz, main_near.xyz), distance(near_root.xyz, main_far.xyz));
                    float2 far_dist = float2(distance(far_root.xyz, main_near.xyz), distance(far_root.xyz, main_far.xyz));
                    bool use_near = min(near_dist.x, near_dist.y) < min(far_dist.x, far_dist.y);
                    float4 start_knot = use_near ? near_root : far_root;
                    float2 distances = use_near ? near_dist : far_dist;
                    float4 end_knot = distances.x < distances.y ? main_near : main_far;
                    if (min(distances.x, distances.y) > 0.72 * (start_knot.w + end_knot.w))
                    {
                        root = start_knot;
                        destination = end_knot;
                    }
                }
            }
        }
    }
    low = WaveActiveMin(low);
    high = WaveActiveMax(high);
    if (lane == 0)
    {
        // No duplicate coarse block. The brick kernel filters the same spines
        // by voxel size, including across the fine/coarse cascade boundary.
        cloud_sizes_target[cloud] = count;
        cloud_boxes_target[cloud] = float4(0.5 * (low + high), 0.5 * distance(low, high));
    }
}

// Keep ordinary wisped billows compact. Only ageing banks shed broad sheets.
float ribbon_shedding(float stage)
{
    return smoothstep(0.62, 0.90, stage);
}

// Find exposed roots on two flanks of the same drifting eddy. Support in
// the horizontal plane selects the rim, never the flat interior underside.
// The wave visits base and tower ranges separately. cap_axis.xy still holds
// the same clustered wisp attributes used for displacement in cloud_bricks.
uint decay_anchor(uint lane, CloudRecord record, bool tower, float2 normal,
    uint base_end, uint cloud_end, float threshold, float height_bias, float shed)
{
    float depth = record.shape.z;
    float share = bench.cumulus_density.z;
    float best = -FLOAT_MAX;
    uint pick = cloud_end;
    uint end = tower ? cloud_end : base_end;
    for (uint k = lane + (tower ? base_end : 0); k < end; k += GROW_THREADS)
    {
        float4 s = grown[k];
        float support = dot(s.xz - record.place.xz, normal) + s.w;
        if (tower)
        {
            float own = sphere_wisp_from_band(float4(0.0, 0.0, cap_axis[k].xy), share, threshold);
            if (own < 0.24 || s.y + s.w < record.place.y + 0.28 * depth)
                continue;
            // Prefer exposed billows that can carry a visible patch.
            support += (0.45 + 1.85 * shed) * s.w + 0.20 * depth * own + height_bias * (s.y - record.place.y);
        }
        if (support > best)
        {
            best = support;
            pick = k;
        }
    }
    float top = WaveActiveMax(best);
    return WaveActiveMin(best == top ? pick : cloud_end);
}

// The first four sites alternate base and tower so small budgets get
// both. Subsequent groups of four sample each in opposite-side pairs.
bool tower_site(uint i)
{
    return (i & (i < 4 ? 1u : 2u)) != 0;
}

// Absolute angles to the wind for each pair, in radians. Spread the
// first roots around the cloud before filling gaps along its rim.
static const float2 DECAY_ANGLES[] = {
    float2(0.18, 1.30), float2(0.78, 2.04),
    float2(1.52, 2.65), float2(0.08, 0.75),
    float2(1.10, 1.60), float2(2.10, 3.08),
    float2(2.60, 3.12), float2(1.30, 2.04),
};

// One wave selects the sites, then one lane per site emits the geometry.
uint grow_decay(uint lane, uint cloud, CloudRecord record, uint base_end, uint cloud_end,
    uint first_slot, uint budget, out float3 low, out float3 high)
{
    uint first = cloud * CLOUD_SPHERES_MAX;
    uint seed = record.seed.x;
    float stage = record.lifecycle();
    bool humilis = record.shape.y == 0.0;
    float shed = ribbon_shedding(stage) * (humilis ? 0.30 : 1.0);
    float metres = bench.origin.w;
    float depth = record.shape.z;
    float share = bench.cumulus_density.z;
    // Include the shoulders of wispy patches when choosing tower roots.
    // The noise on the billows themselves keeps its original threshold.
    float threshold = share > 0.0 && share < 1.0 ? sphere_wisp_threshold(share) - 0.09 : 0.0;
    float2 gradient;
    float4 eddy = fractus_eddy(record.place.xz - pool.drift.xy, gradient);
    float heading = FRACTUS_YAW * eddy.x;
    float2 wind = bench.wind.xy;
    float2 way = wind * cos(heading) + float2(-wind.y, wind.x) * sin(heading);
    float2 crosswind = float2(-way.y, way.x);
    uint anchor = 0;
    float4 root = 0.0;
    float2 outward = 0.0;
    float decay = 0.0;
    float span = 0.0;
    float width = 0.0;
    uint4 h = pcg4d(uint4(lane, seed, 153, 0));
    bool upper = !humilis && tower_site(lane);
    uint sites = humilis ? 8u : 2u * DECAY_ANGLES.getCount();
    for (uint i = 0; i < sites; ++i)
    {
        bool tower = !humilis && tower_site(i);
        uint4 draw = pcg4d(uint4(i, seed, 152, 0));
        float turn;
        if (humilis)
        {
            // Visit the rim in golden-angle order so even a two-ribbon
            // budget samples separate sides of the shallow cloud.
            turn = float(i) * 2.4 + hash_range(draw.y, -0.30, 0.30);
        }
        else
        {
            float2 angles = DECAY_ANGLES[i < 4 ? i % 2 : i / 2];
            bool positive = i < 4 ? i < 2 : (i & 1u) == 0;
            turn = (positive ? 1.0 : -1.0) * hash_range(draw.y, angles.x, angles.y);
        }
        float2 normal = cos(turn) * way + sin(turn) * crosswind;
        // Vary the elevation of the supporting plane. Grazing views pick
        // out lower shoulders that would otherwise lose to the same peak.
        float height_bias = i < 4 ? 0.65 : hash_range(draw.z, -0.14, 1.1);
        uint winner = decay_anchor(lane, record, tower, normal, base_end, cloud_end, threshold, height_bias, shed);
        if (winner < cloud_end && lane == i)
        {
            float4 s = grown[winner];
            // Evaluate the base falloff where the ribbon will emerge,
            // above the flat condensation floor.
            span = (tower ? hash_range(h.x, 205.0, 395.0) : hash_range(h.x, 280.0, 565.0)) / metres;
            span = min(span, 2.6 * bench.cumulus_shreds.z * bench.cumulus_fractus.z);
            span = min(span, 0.62 * depth + s.w);
            width = min(0.72 * span, hash_range(h.y, 1.02, 1.65) * bench.cumulus_fractus.z);
            if (humilis)
            {
                float diameter = 2.0 * RECIPE_HALF_WIDTH * record.place.w;
                span = min(span, min(350.0 / metres, 0.42 * diameter));
                width = min(width, min(0.51 * depth, 0.56 * span));
            }
            float age = asfloat(scratch_buckets[winner]);
            float amount = tower ? sphere_wisp_from_band(float4(0.0, 0.0, cap_axis[winner].xy), share, threshold)
                : wisp_share(max(0.48 * width, s.y - record.place.y), depth);
            float chance = saturate(amount * ((tower ? 1.75 : 1.35) + 1.85 * age + 1.18 * stage));
            if (i >= 4)
                chance *= lerp(0.75, 1.0, smoothstep(0.12, 0.68, max(stage, age)));
            if (width > 0.0 && hash_unit(draw.x) < chance)
            {
                anchor = winner;
                root = s;
                outward = normal;
                decay = saturate(0.70 * amount + 0.60 * age + 0.34 * stage);
            }
        }
    }
    uint4 b = pcg4d(uint4(lane, seed, 154, 0));
    // Allocate complete three-segment spines first. Only emit a fork
    // if its two slots also fit inside the per-cloud LOD budget.
    uint start = 3u * WavePrefixCountBits(root.w > 0.0);
    bool active = root.w > 0.0 && start + 3 <= budget;
    uint main_count = 3u * WaveActiveCountBits(active);
    bool forked = active && hash_unit(h.w) < (upper ? 0.62 : 0.84);
    uint branch = main_count + 2u * WavePrefixCountBits(forked);
    forked = forked && branch + 2 <= budget;
    uint used = main_count + 2u * WaveActiveCountBits(forked);

    uint roots = WaveActiveBallot(active).x;
    // Humilis keep the flat pad and its billows intact. Only mediocris
    // weather the source patch as well as the strand. Increase its local
    // age for extinction and thinning, and pull the outer lobes back.
    // Keep source lanes active through the last partial batch of spheres.
    for (uint batch = 0; !humilis && batch < cloud_end && used > 0; batch += GROW_THREADS)
    {
        uint k = batch + lane;
        float4 s = k < cloud_end ? grown[k] : float4(0.0);
        float wear = 0.0;
        for (uint bits = roots; bits != 0; bits &= bits - 1)
        {
            uint i = firstbitlow(bits);
            float4 from = WaveReadLaneAt(root, i);
            float strength = WaveReadLaneAt(decay, i);
            float reach = max(4.1 * from.w, (tower_site(i) ? 675.0 : 440.0) / metres);
            wear = max(wear, strength * (1.0 - smoothstep(0.37 * reach, reach, distance(s.xyz, from.xyz))));
        }
        if (k < cloud_end && wear > 0.0)
        {
            // Keep the flat condensation layer continuous under the
            // weathered shoulders. The exposed rim still sheds ribbons.
            if (k < base_end)
                wear *= 0.18;
            // Pulse collapse already removes part of an old shoulder.
            wear *= 1.0 - 0.23 * shed;
            float age = asfloat(scratch_buckets[k]);
            sphere_towers_target[first + k].z = lerp(age, 1.0, wear);
            float retreat = wear * lerp(1.0, MEDIOCRIS_SHRINK, shed);
            s.w *= 1.0 - (k < base_end ? 0.68 : 0.52) * retreat;
            grown[k] = s;
            cloud_spheres_target[first + k] = s;
        }
    }

    GroupMemoryBarrierWithWaveSync();
    low = FLOAT_MAX;
    high = -FLOAT_MAX;
    if (active)
    {
        // Sweep along the rim. Neighbouring roots may also have worn
        // this billow down, so fit the strand to its final radius.
        float radius = grown[anchor].w;
        float2 tangent = float2(-outward.y, outward.x);
        if (dot(tangent, way) < 0.0)
            tangent = -tangent;
        float3 along = float3(tangent.x, 0.0, tangent.y);
        float3 side = float3(outward.x, 0.0, outward.y);
        float3 up = float3(0.0, 1.0, 0.0);
        float3 origin = root.xyz;
        float shell = radius;
        float inset = 0.0;
        float floor_y = record.place.y;
        if (humilis)
        {
            // Leave room for the vertical component of the curl, but
            // keep narrow strands within reach of the supporting pad.
            floor_y += 0.70 * width + min(0.35 * width, 0.62 * ribbon_warp());
            origin += (radius + 0.20 * width) * side;
            origin.y = floor_y + 0.07 * width;
        }
        else if (upper)
        {
            // Sweep across the shoulder, with width and length bounded by
            // the supporting billow even when the cloud is fully spent.
            width = min(width, lerp(0.82, 2.1, shed) * root.w);
            shell += min(0.28 * radius, 0.35 * width);
            span = min(span * (1.0 + 1.4 * shed), lerp(1.8, 5.8, shed) * shell);
            origin += shell * (0.74 * side + 0.62 * up);
        }
        else
        {
            // Start the longer sheets inside the bank and let them emerge
            // through the rim, above the flat condensation floor.
            span *= 1.0 + 0.70 * shed;
            inset = shed * (width + 0.30 * span);
            origin += (lerp(radius, root.w, 0.62) + 0.35 * width - inset) * side;
            origin.y = max(origin.y, record.place.y + (0.60 + hash_unit(h.z) * 0.33 * shed) * width);
        }
        origin -= (0.38 - 0.10 * shed) * span * along;
        float lift = (origin.y - record.place.y) * metres;
        float dilution = bench.cumulus_fractus.w * lerp(1.0, 2.0 + 6.0 * shed, decay);
        float extinction = cumulus_extinction(lift, dilution * metres, cloud_profiles[cloud], bench.bases.w * metres);
        float bend = clamp(0.12 * eddy.y - dot(gradient, tangent) * span / 8.0 + hash_range(b.x, 0.08, 0.21), 0.04, 0.28);
        float arch = upper ? 0.06 * eddy.z + hash_range(b.y, -0.06, 0.09)
            : 0.065 * (eddy.z + hash_range(b.y, -0.5, 0.5));
        float slope = upper ? hash_range(b.z, -0.15, 0.16) : hash_range(b.z, -0.035, 0.09);
        // Dense root, torn neck, then a thinner remnant. An uneven section
        // profile keeps the far end from reading as a single pointed tail.
        float sheet = hash_range(b.y ^ h.x, 0.27, 0.43);
        float thickness = lerp(upper ? 0.80 : sheet, sheet - 0.05, shed);
        if (humilis)
        {
            bend *= 0.72;
            arch *= 0.43;
            slope *= 0.45;
            thickness *= 0.78;
            // Compensate for the shorter path through the thin sheet.
            extinction *= 1.37;
        }
        else
            floor_y += width * (upper ? 0.18 : 0.50);
        float fork_lift = humilis ? 0.035 : 0.09;
        float pinch = hash_range(h.z, 0.23 + 0.16 * shed, 0.75 + 0.28 * shed);
        float tip = hash_range(h.z ^ b.y, 0.28, 0.53);
        float spread = hash_range(b.w, 0.15, 0.34) * ((b.w & 1u) != 0 ? 1.0 : -1.0);
        float3 p = upper ? root.xyz + shell * normalize(origin - root.xyz) : origin;
        if (humilis)
        {
            // Bury the start near its supporting base sphere. Only the
            // exposed part needs full clearance for the curl.
            p = root.xyz + (radius - 0.15 * width) * side - 0.24 * span * along;
            p.y = floor_y - 0.08 * width;
        }
        float2 r = width * (1.0 - 0.42 * shed) * float2(1.0, thickness);
        float3 joint = origin;
        for (uint j = 0; j < (forked ? 5u : 3u); ++j)
        {
            bool fork = j >= 3;
            if (j == 3)
            {
                p = joint;
                r = width * float2(0.62, 0.55 * thickness);
            }
            float t = fork ? float(j - 2) * 0.5 : float(j + 1) / 3.0;
            float arc = 4.0 * t * (1.0 - t);
            float3 pos = fork ? joint + span * (0.51 * t * along + spread * t * side + (0.7 * arch * arc + fork_lift * t) * up)
                : origin + span * (t * along + arc * bend * side + (slope * t + arch * arc) * up);
            if (!upper)
            {
                float peel = fork ? 0.28 * t : t * (2.0 - t);
                pos += peel * (0.85 * inset * side + 0.36 * shed * width * up);
            }
            pos.y = max(pos.y, floor_y);
            if (humilis && j == 0)
                pos -= 0.15 * width * side;
            if (upper)
            {
                // Free the tangential sweep first. Keep vertical and
                // outward excursions close to the surface.
                float3 delta = pos - root.xyz;
                float3 radial = delta - shed * dot(delta, along) * along;
                float reach = shell + 0.68 * shed * width;
                pos -= radial * (1.0 - min(1.0, reach * rsqrt(max(dot(radial, radial), 1e-10))));
            }
            if (j == 0)
                joint = pos;
            float taper = fork ? (j == 3 ? 0.65 : 0.23) : (j == 0 ? 0.92 : j == 1 ? pinch : tip);
            float2 next = width * taper * float2(1.0, thickness);
            float opacity = extinction * (fork ? 0.70 : 1.0) * (upper ? 2.08 - 1.50 * t : 1.25 - 0.92 * t);
            // The thinnest parts need the most contrast against the sky.
            // Keep the cubic fade so the tapered tip still dissolves.
            opacity *= 1.0 + (1.0 + 3.0 * t) * shed;
            opacity *= 1.0 - 0.42 * t * t * t;
            uint slot = first_slot + (fork ? branch + j - 3 : start + j);
            // Bias the upper half so zero interior still packs to a normal float.
            float interior = (upper ? 0.54 : 0.27) * (1.0 - t);
            float profile = pack_ribbon_pair(float2(opacity, 1.0 + interior));
            store_ribbon(slot, p, pos, r, next, side, arch * 1.3, profile, low, high);
            p = pos;
            r = next;
        }
    }
    low = WaveActiveMin(low);
    high = WaveActiveMax(high);
    return used;
}

// Constructive parallel growth of a cumulus cloud (humilis, mediocris, or congestus).
// Returns total sphere count (including base wisps & fractus); `cloud_end` receives the
// end of the core cloud before Layer 7 wisps/fractus, and `base_end` receives the end of
// the flat interior base floor (`SPHERE_BASE` spheres after `base_end` are wispy apron patches).
uint grow_cumulus(uint lane, uint first, CloudRecord record, uint full_limit, out uint cloud_end, out uint base_end, out uint ribbon_budget)
{
    uint seed = record.seed.x;
    float scale = record.place.w;
    uint kind = uint(record.shape.y);
    float depth = record.shape.z / scale;
    float turret_width = record.shape.w;
    float2 downwind = recipe_way(record.turn, bench.wind.xy);
    // The wind's change per recipe unit of rise, metres per second, in the recipe.
    float2 sheared = scale * recipe_way(record.turn, bench.shear.xy);
    float stage = record.lifecycle();
    float evolve_s = pool.drift.z;

    // Reserve slots at the end for sphere-level large-scale base wisps (sweeping rooted
    // apron plumes + front-rim scud fringes + detached outer fractus streaks) using a FIXED
    // canonical count independent of camera-distance LOD `full_limit`.
    float widest_class = 0.0;
    for (uint k = 0; k < uint(pool.footprint.z); k++)
        widest_class = max(widest_class, pool.classes[3 * k].y);
    float width_norm = saturate(2.0 * RECIPE_HALF_WIDTH * scale / max(widest_class, 1e-4));
    float drawn_shreds = lerp(0.65, 1.35, hash_unit(pcg4d(uint4(0, seed, 5, 0)).x)) * lerp(0.82, 1.38, stage);
    uint total_wisp_items = bench.cumulus_fractus.x > 0.0
        ? min(uint(0.55 * bench.cumulus_fractus.x * pow(max(width_norm, 0.05), 0.45) * drawn_shreds + hash_unit(pcg4d(uint4(1, seed, 5, 0)).x)), 6u)
        : 0u;
    uint plume_count = (total_wisp_items + 1u) / 2u; // ~50% -> 1..3 compact sweeping plumes
    uint outer_count = (total_wisp_items - plume_count) / 2u; // ~25% -> 0..2 outer streaks
    uint scud_count = total_wisp_items - plume_count - outer_count; // ~25% -> 0..2 rim scud
    uint shreds = total_wisp_items;
    uint kept_canon = min(plume_count * 6u + scud_count * 3u + outer_count * 4u, 26u);
    ribbon_budget = 0;
    if (kind == 1u)
    {
        // Trade body slots for up to four additional two-segment forks
        // per plume. Leave the smallest LOD budgets unchanged.
        uint forks = uint(round(4.0 * ribbon_shedding(stage))) * plume_count;
        ribbon_budget = 15u * plume_count + min(2u * forks, full_limit > 64u ? full_limit - 64u : 0u);
        kept_canon += ribbon_budget - 6u * plume_count;
    }
    float fineness = cumulus_fineness();
    float depth_fineness = min(fineness / max(record.shape.x, 0.35), float(COARSE_SPHERE_BASE) / float(CUMULUS_SPHERES));
    // Give mounds the full 960 body+floret+shred slot budget (zero extra VRAM) so r <= 0.194
    // spheres can preserve full 3D cloud volume instead of thinning into narrow stalks.
    uint canon_limit = uint(COARSE_SPHERE_BASE) - kept_canon;
    uint limit = full_limit - min(kept_canon, full_limit);

    // 1. Build organic branching feeder-root ensemble (4..8 ellipses, preserving D_eq / nom_w ~= 1.0).
    float4 counts = pool.classes[3 * kind + 1];
    float4 turrets = pool.classes[3 * kind + 2];
    float2 extent = RECIPE_HALF_WIDTH * ((kind == 0u) ? 1.20 : 1.14);
    Footprint fp = build_footprint(seed, extent, kind == 0u);

    float area_est = 0.0;
    float w_sum = 0.0;
    for (uint k = 0; k < fp.count; k++)
    {
        float a = PI * fp.thermals[k].z * fp.thermals[k].w;
        area_est += a;
        w_sum += a * min(fp.thermals[k].z, fp.thermals[k].w);
    }
    float w_ref = w_sum / max(area_est, 1e-4);
    float foot_area = min(area_est * 0.72, 3.2 * extent.x * extent.y);

    // True cloud-depth shear number Lambda shared across thermal simulation and Layer 7 wisps.
    float w_rise = max(0.42 * updraft_speed(w_ref * scale), 0.15);
    float2 raw_shear_vec = (sheared * depth) / w_rise;
    float lambda = length(raw_shear_vec);
    float lambda_eff = lambda / (1.0 + lambda / 1.75);
    float2 slope_dir = lambda > 1e-5 ? (raw_shear_vec / lambda) : float2(1.0, 0.0);
    float2 wisp_shear = slope_dir * lambda_eff * 0.50 * depth;
    fp.lee = slope_dir * (0.50 * lambda_eff);

    // 2. Cooperative 3D buoyant thermal pulse simulation into groupshared (lanes 0..n_pulses-1).
    uint regime = choose_cumulus_regime(seed, kind);
    uint base_style = choose_base_style(seed, kind);
    uint n_pulses = choose_pulse_count(seed, kind, regime);
    uint4 h_front_g = pcg4d(uint4(3, seed, 90, 0));
    float f_ang_g = hash_range(h_front_g.x, 0.0, 2.0 * PI);
    float2 front_dir = lambda > 0.12 ? (-slope_dir) : float2(cos(f_ang_g), sin(f_ang_g));
    float dilution = pool.droplets.w * scale / bench.shear.w;
    float4 body_part = float4(dilution * extent.y, 0.0, scale, SPHERE_TOWER);

    if (lane == 0)
    {
        pulse_count = n_pulses;
        base_root_count = fp.count;
    }
    if (lane < n_pulses)
    {
        ThermalPulseMeta m = plan_thermal_pulse(lane, n_pulses, seed, kind, regime, base_style, fp, w_ref, extent, depth, stage, evolve_s, width_norm, sheared, scale);
        // Keep realistic mediocris height (prevents oversized skinny spires on tall depths).
        m.z_head_target = clamp(m.z_head_target / 0.80, 0.12, 0.88 * depth);
        float4 head_out, base_disc_out;
        run_thermal_pulse(false, first, 0u, seed, kind, regime, lane, m, fp, depth, body_part, scale, fp.thermals[0].xy, head_out, base_disc_out);
        pulse_heads[lane] = head_out;
        base_discs[lane] = base_disc_out;
    }
    GroupMemoryBarrierWithWaveSync();

    // Build 3D entrainment carving field (angled flank canyons, saddle notches, undercuts).
    CarveField carve = build_carve_field(seed, kind, regime, fp, extent, depth, front_dir, slope_dir, pulse_heads[0]);

    // 3. Adaptive 3D HCP/FCC solid volumetric packing (strictly r <= 0.194 recipe units, zero interior holes!).
    float3 env_lo = float3(FLOAT_MAX, -0.08, FLOAT_MAX);
    float3 env_hi = float3(-FLOAT_MAX, 0.35 * depth, -FLOAT_MAX);
    for (uint k = 0u; k < fp.count; k++)
    {
        float4 th = fp.thermals[k];
        env_lo.xz = min(env_lo.xz, th.xy - th.zw * 1.15);
        env_hi.xz = max(env_hi.xz, th.xy + th.zw * 1.15);
    }
    for (uint p = 0u; p < n_pulses; p++)
    {
        float4 pa = pulse_roots[p];
        float4 pm = base_discs[p];
        float4 pb = pulse_heads[p];
        env_lo = min(env_lo, min(pa.xyz - pa.w, min(pm.xyz - pm.w, pb.xyz - pb.w)));
        env_hi = max(env_hi, max(pa.xyz + pa.w, max(pm.xyz + pm.w, pb.xyz + pb.w)));
    }
    env_lo.y = max(env_lo.y, -0.06);
    env_hi.y = min(env_hi.y + 0.12, depth * 1.12);
    env_lo.xz -= 0.16;
    env_hi.xz += 0.16;

    float lat_rot = hash_range(pcg4d(uint4(3, seed, 8, 0)).x, 0.0, PI / 3.0);
    float lcr = cos(lat_rot);
    float lsr = sin(lat_rot);
    float2 lu = float2(lcr, lsr);
    float2 lv = float2(-lsr, lcr);
    float2 l_anchor = 0.5 * (env_lo.xz + env_hi.xz);
    float2 hu_range = float2(FLOAT_MAX, -FLOAT_MAX);
    float2 hv_range = float2(FLOAT_MAX, -FLOAT_MAX);
    float2 corners[4] = { env_lo.xz, float2(env_hi.x, env_lo.z), float2(env_lo.x, env_hi.z), env_hi.xz };
    for (uint c = 0u; c < 4u; c++)
    {
        float2 dc = corners[c] - l_anchor;
        float cu = dot(dc, lu);
        float cv = dot(dc, lv);
        hu_range = float2(min(hu_range.x, cu), max(hu_range.y, cu));
        hv_range = float2(min(hv_range.x, cv), max(hv_range.y, cv));
    }

    // Reserve ~140 slots for crisp exposed cauliflower florets on full-LOD clouds,
    // scaling down proportionally on far-LOD clouds so the body never starves.
    uint floret_res = min(140u, limit / 5u);
    uint body_cap = min(limit - floret_res, 794u);
    uint base_cap = max((body_cap * 32u) / 100u, 8u);
    uint min_target = (body_cap * 58u) / 100u;
    float a_nn = (kind == 0u) ? 0.256 : 0.268;
    const float iso = 0.025;
    float max_a_nn = (body_cap >= 600u) ? 0.34 : 0.56;

    // Ultra-fast 2x-strided noise-free Pass 1 (16x faster than full multi-pass).
    // Never erode `iso` negative (which wipes out iy==0 bases and melts shallow clouds
    // down to a 1-sphere fallback); scale lattice spacing `a_nn` instead so the full 3D
    // silhouette from base to peak always fits inside `body_cap`.
    for (uint attempt = 0u; attempt < 2u; attempt++)
    {
        float dy_t = a_nn * 0.81649658;
        float dz_t = a_nn * SQRT3_HALF * 2.0;
        float dx_t = a_nn * 2.0;
        int max_iy_t = clamp(int(ceil((env_hi.y - env_lo.y) / dy_t)), 1, 14);
        int min_iz_t = int(floor(hv_range.x / dz_t));
        int max_iz_t = int(ceil(hv_range.y / dz_t));
        int min_ix_t = int(floor(hu_range.x / dx_t));
        int max_ix_t = int(ceil(hu_range.y / dx_t));
        uint ny_t = uint(max(max_iy_t + 1, 1));
        uint nz_t = uint(max(max_iz_t - min_iz_t + 1, 1));
        uint nx_t = uint(max(max_ix_t - min_ix_t + 1, 1));
        uint total_cells = ny_t * nz_t * nx_t;
        uint occ = 0u;
        for (uint start = 0u; start < total_cells; start += GROW_THREADS)
        {
            uint idx = start + lane;
            bool inside = false;
            if (idx < total_cells)
            {
                uint iy_u = idx / (nz_t * nx_t);
                uint rem = idx - iy_u * (nz_t * nx_t);
                uint iz_u = rem / nx_t;
                uint ix_u = rem - iz_u * nx_t;
                float2 pxz = l_anchor + (float(int(ix_u) + min_ix_t) * dx_t) * lu + (float(int(iz_u) + min_iz_t) * dz_t) * lv;
                float py = (iy_u == 0u) ? max(env_lo.y, 0.01) : (env_lo.y + float(iy_u) * dy_t);
                float dummy_age;
                inside = eval_mounds_sdf(float3(pxz.x, py, pxz.y), n_pulses, seed, kind, base_style, fp, carve, depth, front_dir, false, dummy_age) <= iso;
            }
            occ += WaveActiveCountBits(inside);
        }
        uint est_occ = occ * 4u;
        if (est_occ > body_cap && attempt == 0u)
        {
            float ratio = float(est_occ) / float(max(body_cap, 1u));
            a_nn = clamp(a_nn * pow(ratio, 0.34), 0.252, max_a_nn);
        }
        else if (est_occ < min_target && est_occ > 0u && a_nn > 0.254 && attempt == 0u)
        {
            float ratio = float(est_occ) / float(max((body_cap * 82u) / 100u, 1u));
            a_nn = clamp(a_nn * pow(ratio, 0.33), 0.252, max_a_nn);
        }
        else
        {
            break;
        }
    }

    // Pass 2: emit HCP/FCC lattice spheres layer-by-layer (`iy == 0` -> contiguous SPHERE_BASE in [0..base)).
    float dy = a_nn * 0.81649658;
    float dz = a_nn * SQRT3_HALF;
    int max_iy = clamp(int(ceil((env_hi.y - env_lo.y) / dy)), 1, 14);
    int min_iz = int(floor(hv_range.x / dz));
    int max_iz = int(ceil(hv_range.y / dz));
    int min_ix = int(floor(hu_range.x / a_nn)) - 1;
    int max_ix = int(ceil(hu_range.y / a_nn)) + 1;
    uint ny = uint(max(max_iy + 1, 1));
    uint nz = uint(max(max_iz - min_iz + 1, 1));
    uint nx = uint(max(max_ix - min_ix + 1, 1));
    uint slice_cells = nz * nx;

    float r_unit_t = 0.72 * bench.sky_shape.z * scale / VARIED_TOWER_RADIUS;
    uint count = 0u;
    uint base = 0u;
    float radius_sum_lane = 0.0;
    float base_top_lane = 0.0;
    float base_smooth_unit = pool.droplets.z * scale;

    for (uint iy_u = 0u; iy_u < ny && count < body_cap; iy_u++)
    {
        int iy = int(iy_u);
        bool is_base_layer = (iy == 0);
        uint layer_cap = is_base_layer ? base_cap : body_cap;
        for (uint start = 0u; start < slice_cells && count < layer_cap; start += GROW_THREADS)
        {
            uint sidx = start + lane;
            bool valid = false;
            float4 sph = 0.0;
            float s_age = stage;
            if (sidx < slice_cells)
            {
                uint iz_u = sidx / nx;
                uint ix_u = sidx - iz_u * nx;
                int iz = int(iz_u) + min_iz;
                int ix = int(ix_u) + min_ix;
                float u_off = (((iz & 1) != 0) ? 0.5 : 0.0) + (((iy & 1) != 0) ? 0.5 : 0.0);
                float v_off = ((iy & 1) != 0) ? 0.28867513 : 0.0;
                float2 base_xz = l_anchor + ((float(ix) + u_off) * a_nn) * lu + ((float(iz) + v_off) * dz) * lv;
                float base_y = env_lo.y + float(iy) * dy;
                uint4 h = pcg4d(uint4(uint(ix + 128) + 256u * uint(iz + 128), uint(iy + 32), seed, 111));
                float3 jraw = float3(hash_unit(h.x), hash_unit(h.y), hash_unit(h.z)) - 0.5;
                float3 p0 = float3(base_xz.x, base_y, base_xz.y) + jraw * (0.22 * a_nn);
                // Sample base layer strictly above the LCL floor clamp so noise never deletes bases.
                if (is_base_layer)
                    p0.y = max(p0.y, 0.01);
                float d_sdf = eval_mounds_sdf(p0, n_pulses, seed, kind, base_style, fp, carve, depth, front_dir, true, s_age);
                if (d_sdf <= iso)
                {
                    // Interior sites stay tight & plump (0.182..0.194) for hole-free solid fill;
                    // surface sites jitter wider (+/-0.30 * a_nn) with varied radii (0.105..0.194)
                    // to completely break HCP bubble-wrap symmetry even with noise off.
                    float shell_t = smoothstep(-0.15, iso, d_sdf);
                    float3 p = p0 + jraw * (0.36 * a_nn * shell_t);
                    float r_int = clamp(a_nn * 0.735 * lerp(0.97, 1.03, hash_unit(h.w)), 0.184, 0.194);
                    float r_var = hash_unit(h.w ^ h.x);
                    float r_shl = clamp(a_nn * lerp(0.50, 0.74, 0.35 * r_var + 0.65 * hash_unit(h.w)), 0.125, 0.194);
                    float r = is_base_layer ? clamp(a_nn * lerp(0.68, 0.76, hash_unit(h.w)), 0.172, 0.194) : lerp(r_int, r_shl, shell_t);
                    if (is_base_layer)
                    {
                        float by = lerp(-0.16, 0.04, hash_unit(h.y)) * r;
                        sph = float4(p.x, by, p.z, r);
                    }
                    else
                    {
                        sph = float4(p.x, max(p.y, -0.10 * r), p.z, r);
                    }
                    valid = true;
                }
            }
            uint slot = count + WavePrefixCountBits(valid);
            if (valid && slot < layer_cap)
            {
                grown[slot] = sph;
                cloud_parents_target[first + slot] = NO_PARENT;
                if (is_base_layer)
                {
                    float b_mix = body_part.x * lerp(1.30, 0.25, s_age * s_age);
                    sphere_parts_target[first + slot] = float4(b_mix, 0.0, a_nn * 0.55 * scale, SPHERE_BASE);
                    sphere_towers_target[first + slot] = float4(0.0, 0.0, s_age, 0.0);
                    radius_sum_lane += sph.w;
                    base_top_lane = max(base_top_lane, sph.y + sph.w);
                }
                else
                {
                    float s_mix = body_part.x * lerp(1.32, 0.25, s_age * s_age);
                    sphere_parts_target[first + slot] = float4(s_mix, 0.0, r_unit_t * sph.w, SPHERE_TOWER);
                    sphere_towers_target[first + slot] = float4(0.0, max(sph.y + sph.w, 0.25 * depth), s_age, TOWER_BODY);
                }
                cap_axis[slot] = float4(0.0);
            }
            count = min(count + WaveActiveCountBits(valid), layer_cap);
        }
        if (is_base_layer)
            base = count;
    }

    if (count == 0u && limit > 0u)
    {
        if (lane == 0u)
        {
            float r = 0.175;
            grown[0] = float4(fp.thermals[0].x, 0.0, fp.thermals[0].y, r);
            cloud_parents_target[first] = NO_PARENT;
            sphere_parts_target[first] = float4(body_part.x, base_smooth_unit * r, a_nn * 0.55 * scale, SPHERE_BASE);
            sphere_towers_target[first] = float4(0.0, 0.0, stage, 0.0);
            cap_axis[0] = float4(0.0);
        }
        count = 1u;
        base = 1u;
    }
    GroupMemoryBarrierWithWaveSync();

    // Update SPHERE_BASE smoothing & base_top.
    float radius_sum = WaveActiveSum(radius_sum_lane);
    float base_top = min(WaveActiveMax(base_top_lane), 0.22 * depth);
    float smoothing = base_smooth_unit * radius_sum / float(max(base, 1u));
    for (uint k = lane; k < base; k += GROW_THREADS)
        sphere_parts_target[first + k].y = smoothing;
    GroupMemoryBarrierWithWaveSync();

    // Fast parallel BFS connectivity flood-fill over all [0..count) so ZERO floating bits survive.
    if (count > 8u)
    {
        if (lane == 0u)
        {
            uint anchor = 0u;
            float best_da = FLOAT_MAX;
            for (uint i = 0u; i < count; i++)
            {
                float da = distance(grown[i].xz, fp.thermals[0].xy);
                if (da < best_da)
                {
                    best_da = da;
                    anchor = i;
                }
            }
            scratch_counts[1] = anchor;
        }
        GroupMemoryBarrierWithWaveSync();
        uint anchor_i = scratch_counts[1];

        for (uint i = lane; i < count; i += GROW_THREADS)
        {
            cap_axis[i].x = (i == anchor_i) ? 1.0 : 0.0;
            cap_axis[i].y = 0.0;
        }
        if (lane == 0u)
        {
            bfs_front[0] = anchor_i;
            bfs_next_n = 1u;
        }
        GroupMemoryBarrierWithWaveSync();

        uint front_n = min(bfs_next_n, BFS_FRONT_MAX);
        for (uint it = 0u; it < 64u && front_n > 0u; it++)
        {
            for (uint i = lane; i < count; i += GROW_THREADS)
            {
                if (cap_axis[i].x == 0.0)
                {
                    float4 si = grown[i];
                    for (uint fi = 0u; fi < front_n; fi++)
                    {
                        float4 gj = grown[bfs_front[fi]];
                        float3 d = si.xyz - gj.xyz;
                        float r_lim = max(0.96 * (si.w + gj.w), a_nn * 1.12);
                        if (dot(d, d) < r_lim * r_lim)
                        {
                            cap_axis[i].y = 1.0;
                            break;
                        }
                    }
                }
            }
            if (lane == 0u)
                bfs_next_n = 0u;
            GroupMemoryBarrierWithWaveSync();
            for (uint i = lane; i < count; i += GROW_THREADS)
            {
                if (cap_axis[i].y > 0.5)
                {
                    cap_axis[i].x = 1.0;
                    cap_axis[i].y = 0.0;
                    uint fslot;
                    InterlockedAdd(bfs_next_n, 1u, fslot);
                    if (fslot < BFS_FRONT_MAX)
                        bfs_front[fslot] = i;
                }
            }
            GroupMemoryBarrierWithWaveSync();
            front_n = min(bfs_next_n, BFS_FRONT_MAX);
        }

        if (lane == 0u)
        {
            uint dst = 0u;
            uint new_base = 0u;
            for (uint i = 0u; i < count; i++)
            {
                if (cap_axis[i].x > 0.5)
                {
                    if (dst != i)
                    {
                        grown[dst] = grown[i];
                        cloud_parents_target[first + dst] = cloud_parents_target[first + i];
                        sphere_parts_target[first + dst] = sphere_parts_target[first + i];
                        sphere_towers_target[first + dst] = sphere_towers_target[first + i];
                    }
                    if (i < base)
                        new_base++;
                    dst++;
                }
            }
            scratch_counts[0] = dst;
            scratch_counts[1] = new_base;
        }
        GroupMemoryBarrierWithWaveSync();
        count = scratch_counts[0];
        base = scratch_counts[1];
        for (uint i = lane; i < count; i += GROW_THREADS)
            cap_axis[i] = float4(0.0);
        GroupMemoryBarrierWithWaveSync();
    }

    base_end = base;
    uint surface_first = base;
    float height_span = max(depth - base_top, 0.0);
    uint effective_limit = limit;
    if (kind == 0u)
    {
        // Keep the base, billow layout and sphere plumes. Reserve space
        // for up to two rim ribbons per plume from the last lobe slots.
        ribbon_budget = min(6u * plume_count, limit - min(count, limit));
        effective_limit -= ribbon_budget;
    }
    uint canon_effective_limit = canon_limit;

    // 5b. True 3D outward exposure pass over all macro thermal spine & crown spheres
    //     [surface_first .. count): buried interior stem spheres get cap_axis = 0, exposed
    //     upper crests & overhanging crown domes get summit caps, and exposed steep /
    //     overhanging side faces get horizontal flank arcs.
    for (uint i = surface_first + lane; i < count; i += GROW_THREADS)
    {
        float4 s = grown[i];
        if (s.w >= 0.186 && s.y > 0.18 && s.y < depth * 0.60)
        {
            // Fast early-out for dense interior HCP spheres so exposure scan focuses on outer shell.
            uint close_n = 0u;
            for (uint j = surface_first; j < count && close_n < 9u; j += 2u)
            {
                if (j == i) continue;
                float4 o = grown[j];
                float3 diff = s.xyz - o.xyz;
                float reach = (s.w + o.w) * 0.85;
                if (dot(diff, diff) < reach * reach) close_n++;
            }
            if (close_n >= 6u) { cap_axis[i] = float4(0.0); continue; }
        }
        float up_bias = lerp(0.06, 0.22, saturate(s.y / max(0.35 * depth, 0.20)));
        float3 away = float3(0.0, up_bias, 0.0);
        float burial = 0.0;
        for (uint j = surface_first; j < count; j++)
        {
            if (j == i)
                continue;
            float4 o = grown[j];
            float3 diff = s.xyz - o.xyz;
            float d2 = dot(diff, diff);
            float reach = (s.w + o.w) * 1.15;
            if (d2 >= reach * reach)
                continue;
            float d = sqrt(max(d2, 1e-8));
            float overlap = saturate(1.0 - d / reach);
            float w_rep = overlap * (o.w / max(s.w, 0.05));
            away += (diff / d) * w_rep;
            float deep_ov = saturate((o.w - d + 0.35 * s.w) / max(s.w, 0.05));
            burial += deep_ov * deep_ov;
        }
        // Light repulsion against the flat LCL base below so underside-adjacent spheres aim outward/up.
        float base_burial = 0.0;
        for (uint b = 0u; b < base; b++)
        {
            float4 o = grown[b];
            float3 diff = s.xyz - o.xyz;
            float d2 = dot(diff, diff);
            float sum_r = s.w + o.w;
            if (d2 >= sum_r * sum_r)
                continue;
            float d = sqrt(max(d2, 1e-8));
            float ov = saturate(1.0 - d / sum_r);
            away += (diff / d) * (0.45 * ov);
            base_burial += ov * 0.12;
        }
        float exposure = saturate(1.0 - (burial + base_burial) / 3.1);
        if (exposure < 0.16 || s.y < -0.55 * s.w)
        {
            cap_axis[i] = float4(0.0);
            continue;
        }
        float pulse_age = sphere_towers_target[first + i].z;
        float prominence = saturate((s.y + s.w) / max(depth, 0.25));
        float youth = 1.0 - 0.55 * pulse_age;
        float size_boost = lerp(0.85, 1.38, saturate(s.w / 0.195));
        float prio = clamp(exposure * youth * lerp(1.06, 1.24, prominence) * size_boost, 0.38, 1.90);
        float away_len = length(away);
        float3 out_dir = away_len > 1e-4 ? (away / away_len) : float3(0.0, 1.0, 0.0);
        if (out_dir.y >= 0.22)
        {
            float cap_angle = lerp(1.00, 1.35, saturate(1.0 - out_dir.y));
            cap_axis[i] = float4(out_dir * prio, cap_angle);
        }
        else
        {
            float2 h_vec = out_dir.xz;
            float h_len = length(h_vec);
            float2 h_dir = h_len > 1e-4 ? (h_vec / h_len) : float2(1.0, 0.0);
            cap_axis[i] = float4(h_dir.x * (prio * 1.28), 0.0, h_dir.y * (prio * 1.28), -1.35);
        }
    }
    GroupMemoryBarrierWithWaveSync();

    // 6. Multi-scale cauliflower florets (2 generations, NO 2.5D heightfield clamping!).
    //    Only 3 clean 3D physical guards apply: parent embedding, flat LCL floor, and soft ceiling.
    uint2 parents = uint2(surface_first, count - surface_first);
    if (parents.y > 0u && count < effective_limit && height_span > 0.0)
    {
        uint canon_lobe_budget = canon_effective_limit > count ? (canon_effective_limit - count) : 0u;
        uint gen0_canon = max(uint(round(0.56 * float(canon_lobe_budget))), min(canon_lobe_budget, 1u));
        uint gen0_limit = min(count + gen0_canon, effective_limit);
        uint gen0_first = count;
        count = grow_lobe_generation(lane, first, seed, 0u, parents, count, gen0_limit, gen0_canon, scale, float2(0.18, 0.86), true, 6.5);

        for (uint k = gen0_first + lane; k < count; k += GROW_THREADS)
        {
            float4 s = grown[k];
            s.w = min(s.w, 0.185);
            uint p_idx = cloud_parents_target[first + k];
            float4 ps = grown[p_idx];
            if (carve.eval(s.xyz) < 0.85)
            {
                s.xyz = lerp(ps.xyz, s.xyz, 0.52);
                s.w *= 0.76;
            }
            if (s.y + s.w > depth * 1.10)
                s.y = max(depth * 1.10 - s.w, ps.y - 0.40 * ps.w);
            float floor_y = (ps.y < base_top + 0.5 * ps.w)
                ? max(-0.28 * s.w, ps.y - ps.w + 0.04 * s.w)
                : (-0.12 * s.w);
            s.y = max(s.y, floor_y);
            float3 d_par = s.xyz - ps.xyz;
            float max_d = max(ps.w - 0.30 * s.w, 0.30 * ps.w);
            float len_d = length(d_par);
            if (len_d > max_d)
                s.xyz = ps.xyz + d_par * (max_d / len_d);
            s.y = max(s.y, -0.28 * s.w);
            grown[k] = s;
        }
        GroupMemoryBarrierWithWaveSync();

        uint2 gen0_range = uint2(gen0_first, count - gen0_first);
        if (gen0_range.y > 0u && count < effective_limit)
        {
            uint gen1_canon = canon_effective_limit > count ? (canon_effective_limit - count) : 0u;
            uint gen1_first = count;
            count = grow_lobe_generation(lane, first, seed, 1u, gen0_range, count, effective_limit, gen1_canon, scale, float2(0.36, 1.12), true, 4.6);

            for (uint k = gen1_first + lane; k < count; k += GROW_THREADS)
            {
                float4 s = grown[k];
                s.w = min(s.w, 0.165);
                uint p_idx = cloud_parents_target[first + k];
                float4 ps = grown[p_idx];
                if (carve.eval(s.xyz) < 0.85)
                {
                    s.xyz = lerp(ps.xyz, s.xyz, 0.52);
                    s.w *= 0.76;
                }
                if (s.y + s.w > depth * 1.10)
                    s.y = max(depth * 1.10 - s.w, ps.y - 0.40 * ps.w);
                float floor_y = (ps.y < base_top + 0.5 * ps.w)
                    ? max(-0.28 * s.w, ps.y - ps.w + 0.04 * s.w)
                    : (-0.12 * s.w);
                s.y = max(s.y, floor_y);
                float3 d_par = s.xyz - ps.xyz;
                float max_d = max(ps.w - 0.30 * s.w, 0.30 * ps.w);
                float len_d = length(d_par);
                if (len_d > max_d)
                    s.xyz = ps.xyz + d_par * (max_d / len_d);
                s.y = max(s.y, -0.28 * s.w);
                grown[k] = s;
            }
            GroupMemoryBarrierWithWaveSync();
        }
    }

    cloud_end = count;

    // 7. Sphere-level large-scale base wisping & fractus (1 item per lane, exact local perimeter):
    //    - Tier A (`s < plume_count`, 6 spheres): sweeping rooted apron plumes + tattered fork.
    //    - Tier B (`scud`, 3 spheres): fine rim-hugging scud fringes.
    //    - Tier C (`outer`, 4 spheres): detached wind-swept ambient fractus streaks.
    if (shreds > 0u && count < full_limit)
    {
        float smoothing_f = pool.droplets.z * scale;
        float unit_f = bench.cumulus_shreds.w * scale / VARIED_ROW_RADIUS;
        float2 edge_origin = fp.thermals[0].xy;
        float torn = length(wisp_shear);
        float2 raw_flow = downwind + 1.5 * wisp_shear;
        float base_flow_ang = atan2(raw_flow.y, raw_flow.x) + hash_range(pcg4d(uint4(5, seed, 8, 0)).x, -0.45, 0.45);
        float2 wisp_flow = float2(cos(base_flow_ang), sin(base_flow_ang));
        float frac_r = bench.cumulus_fractus.z / scale;

        for (uint s_base = 0u; s_base < shreds && count < full_limit; s_base += GROW_THREADS)
        {
            uint s = s_base + lane;
            // Only mediocris trade their sphere plumes for ribbons.
            bool active_s = s < shreds && (kind != 1u || s >= plume_count);
            bool is_plume = active_s && (s < plume_count);
            bool is_scud = active_s && !is_plume && (s < plume_count + scud_count);
            bool is_outer = active_s && !is_plume && !is_scud;
            uint want_n = is_plume ? 6u : (is_scud ? 3u : (is_outer ? 4u : 0u));
            uint slot_base = count + WavePrefixSum(want_n);
            bool fits = active_s && (slot_base + want_n <= full_limit);
            uint added = WaveActiveSum(fits ? want_n : 0u);

            if (fits)
            {
                uint4 hs = pcg4d(uint4(s, seed, 70, 0));
                uint4 hs2 = pcg4d(uint4(s, seed, 71, 0));

                if (is_plume)
                {
                    float frac_i = (float(s) + 0.12 + 0.76 * hash_unit(hs.x)) / float(max(plume_count, 1u));
                    float turn = base_flow_ang + lerp(-0.92 * PI, 0.92 * PI, frac_i);
                    float2 bearing = float2(cos(turn), sin(turn));
                    float local_edge = fp.edge_along(edge_origin, bearing);
                    float r0 = clamp(0.20 * w_ref, 0.42 * frac_r, 0.82 * frac_r) * hash_range(hs.y, 0.80, 1.20);
                    float2 cur_pos = edge_origin + bearing * max(local_edge + hash_range(hs.z, -0.55, -0.10) * r0, 0.1 * r0);
                    float cur_lift = hash_range(hs.w, 0.0, 0.08) * depth;

                    float2 perp = float2(-bearing.y, bearing.x);
                    float2 tan_dir = (dot(perp, wisp_flow) >= 0.0) ? perp : -perp;
                    float2 raw_sw = 0.75 * bearing + 0.35 * tan_dir + 0.55 * wisp_flow;
                    float sw_len = length(raw_sw);
                    float2 sweep_dir = sw_len > 1e-4 ? (raw_sw / sw_len) : bearing;
                    float heading = atan2(sweep_dir.y, sweep_dir.x) + hash_range(hs2.x, -0.32, 0.32);
                    float curve = hash_range(hs2.w, -0.26, 0.26);
                    float y_curl = hash_range(hs2.y, -0.06, 0.08);
                    float branch_sign = (hash_unit(hs2.z) < 0.5) ? 1.0 : -1.0;

                    float cur_r = r0;
                    float2 branch_pos = cur_pos;
                    float branch_r = r0;
                    float branch_head = heading;
                    float branch_lift = cur_lift;

                    for (uint k = 0u; k < 6u; k++)
                    {
                        uint4 ht = pcg4d(uint4(s * 8u + k, seed, 72, 0));
                        if (k == 4u)
                        {
                            cur_pos = branch_pos;
                            cur_r = branch_r;
                            heading = branch_head + branch_sign * hash_range(ht.x, 0.48, 0.92);
                            cur_lift = branch_lift + hash_range(ht.w, -0.22, 0.26) * branch_r;
                        }
                        if (k > 0u)
                        {
                            float next_r = cur_r * (k >= 4u ? hash_range(ht.x, 0.72, 0.90) : hash_range(ht.x, 0.80, 0.94));
                            float step_d = (k >= 4u ? hash_range(ht.y, 0.62, 0.76) : hash_range(ht.y, 0.66, 0.80)) * (cur_r + next_r);
                            heading += (k >= 4u ? 0.5 * curve : curve) + hash_range(ht.z, -0.20, 0.20);
                            cur_pos += step_d * float2(cos(heading), sin(heading));
                            cur_lift += y_curl * next_r;
                            cur_r = next_r;
                            if (k == 1u)
                            {
                                branch_pos = cur_pos;
                                branch_r = cur_r;
                                branch_head = heading;
                                branch_lift = cur_lift;
                            }
                        }
                        float t_along = (k <= 3u) ? float(k) / 3.0 : float(k - 2u) / 3.0;
                        float cy = max(cur_lift + lerp(0.55, 0.68, t_along) * cur_r, 0.35 * cur_r);
                        float age_k = clamp(lerp(0.32, 0.84, pow(max(t_along, 1e-4), 0.95)) + hash_range(ht.w, -0.04, 0.04), 0.28, 0.92);
                        float mix_k = bench.cumulus_fractus.w * lerp(1.65, 0.70, t_along);
                        float unit_k = unit_f * lerp(1.00, 1.25, t_along) * cur_r;
                        uint slot = slot_base + k;
                        grown[slot] = float4(cur_pos.x, cy, cur_pos.y, cur_r);
                        cloud_parents_target[first + slot] = NO_PARENT;
                        sphere_parts_target[first + slot] = float4(mix_k, smoothing_f * cur_r, unit_k, SPHERE_BASE);
                        sphere_towers_target[first + slot] = float4(0.0, 0.0, age_k, 0.0);
                    }
                }
                else
                {
                    uint sub_i = is_scud ? (s - plume_count) : (s - plume_count - scud_count);
                    uint sub_n = is_scud ? max(scud_count, 1u) : max(outer_count, 1u);
                    float turn = (float(sub_i) + 0.15 + 0.70 * hash_unit(hs.x)) * (2.0 * PI / float(sub_n)) + (is_scud ? base_flow_ang + PI : 0.0);
                    float2 raw_br = float2(cos(turn), sin(turn)) + (is_outer ? wisp_shear : 0.20 * wisp_shear);
                    float br_len = length(raw_br);
                    float2 bearing = br_len > 1e-4 ? (raw_br / br_len) : float2(cos(turn), sin(turn));
                    float local_edge = fp.edge_along(edge_origin, bearing);
                    float radius = frac_r * (is_outer ? hash_range(hs.y, 0.26, 0.54) : hash_range(hs.y, 0.22, 0.44));
                    float lift;
                    float2 middle;
                    float heading;
                    if (is_scud)
                    {
                        float rim_off = hash_range(hs.z, 0.05, 0.80) * radius;
                        middle = edge_origin + bearing * max(local_edge + rim_off, 0.1 * radius);
                        lift = hash_range(hs.w, -0.04, 0.06) * depth;
                        float tan_ang = atan2(bearing.y, bearing.x) + 0.5 * PI;
                        heading = tan_ang + hash_range(hs2.x, -0.55, 0.55);
                    }
                    else
                    {
                        float gap_raw = hash_unit(hs.z);
                        float gap_u = gap_raw * sqrt(max(gap_raw, 0.0));
                        middle = edge_origin + bearing * (local_edge + radius * 1.15 + (bench.cumulus_fractus.y / scale) * gap_u);
                        lift = lerp(bench.cumulus_shreds.x * 0.45, 0.50, torn / (1.0 + torn)) * depth * hash_unit(hs.w);
                        heading = base_flow_ang + hash_range(hs2.x, -0.85, 0.85);
                    }

                    float mid_y = max(lift + ROW_HEIGHT * radius, 0.22 * radius);
                    float mid_age = is_outer ? hash_range(hs2.z, 0.44, 0.78) : hash_range(hs2.z, 0.56, 0.86);
                    float mid_mix = bench.cumulus_fractus.w * (is_outer ? pow(bench.cumulus_shreds.y, hash_unit(hs2.y)) : lerp(0.45, 1.05, hash_unit(hs2.y)));
                    grown[slot_base] = float4(middle.x, mid_y, middle.y, radius);
                    cloud_parents_target[first + slot_base] = NO_PARENT;
                    sphere_parts_target[first + slot_base] = float4(mid_mix, smoothing_f * radius, unit_f * radius, SPHERE_BASE);
                    sphere_towers_target[first + slot_base] = float4(0.0, 0.0, mid_age, 0.0);

                    float2 tail_at[2] = { middle, middle };
                    float tail_r[2] = { radius, radius };
                    for (uint k = 1u; k < want_n; k++)
                    {
                        uint side = (k - 1u) & 1u;
                        uint4 ht = pcg4d(uint4(s * 8u + k, seed, 72, 0));
                        float tr = tail_r[side] * hash_range(ht.x, 0.56, 0.90);
                        float way = heading + (side == 1u ? PI : 0.0) + hash_range(ht.y, -0.45, 0.45);
                        tail_at[side] += min(bench.cumulus_shreds.z, 0.72) * (tail_r[side] + tr) * float2(cos(way), sin(way));
                        tail_r[side] = tr;
                        uint slot = slot_base + k;
                        float ty = max(lift + ROW_HEIGHT * tr + hash_range(ht.w, -0.15, 0.18) * tr, 0.20 * tr);
                        float tail_age = is_outer ? hash_range(ht.z, 0.70, 0.96) : hash_range(ht.z, 0.76, 0.97);
                        grown[slot] = float4(tail_at[side].x, ty, tail_at[side].y, tr);
                        cloud_parents_target[first + slot] = NO_PARENT;
                        sphere_parts_target[first + slot] = float4(bench.cumulus_fractus.w * 0.70, smoothing_f * tr, unit_f * 1.15 * tr, SPHERE_BASE);
                        sphere_towers_target[first + slot] = float4(0.0, 0.0, tail_age, 0.0);
                    }
                }
            }
            count = min(count + added, full_limit);
        }
    }

    return count;
}

// Constructive parallel growth of a cumulus cloud (humilis, mediocris, or congestus).
// Returns total sphere count (including base wisps & fractus); `cloud_end` receives the
// end of the core cloud before Layer 7 wisps/fractus, and `base_end` receives the end of
// the flat interior base floor (`SPHERE_BASE` spheres after `base_end` are wispy apron patches).
uint grow_cumulus_canopy(uint lane, uint first, CloudRecord record, uint full_limit, out uint cloud_end, out uint base_end)
{
    uint seed = record.seed.x;
    float scale = record.place.w;
    uint kind = uint(record.shape.y);
    float depth = record.shape.z / scale;
    float turret_width = record.shape.w;
    float2 downwind = recipe_way(record.turn, bench.wind.xy);
    // The wind's change per recipe unit of rise, metres per second, in the recipe.
    float2 sheared = scale * recipe_way(record.turn, bench.shear.xy);
    float stage = record.lifecycle();

    // Reserve slots at the end for sphere-level large-scale base wisps (sweeping rooted
    // apron plumes + front-rim scud fringes + detached outer fractus streaks) using a FIXED
    // canonical count independent of camera-distance LOD `full_limit`.
    float widest_class = 0.0;
    for (uint k = 0; k < uint(pool.footprint.z); k++)
        widest_class = max(widest_class, pool.classes[3 * k].y);
    float width_norm = saturate(2.0 * RECIPE_HALF_WIDTH * scale / max(widest_class, 1e-4));
    float drawn_shreds = lerp(0.65, 1.35, hash_unit(pcg4d(uint4(0, seed, 5, 0)).x)) * lerp(0.82, 1.38, stage);
    uint total_wisp_items = bench.cumulus_fractus.x > 0.0
        ? min(uint(bench.cumulus_fractus.x * pow(max(width_norm, 0.05), 0.45) * drawn_shreds + hash_unit(pcg4d(uint4(1, seed, 5, 0)).x)), 10u)
        : 0u;
    // Split into 3 complementary tiers:
    //   - Large-scale sweeping base-wisp plumes (6 spheres each: curved tapered ribbon + side fork)
    //   - Rim-hugging base scud fringes (3 spheres each)
    //   - Detached outer ambient fractus streaks (4 spheres each)
    uint plume_count = (total_wisp_items + 1u) / 2u; // ~50% -> 3..5 large sweeping plumes
    uint outer_count = (total_wisp_items - plume_count) / 2u; // ~25% -> 1..3 outer streaks
    uint scud_count = total_wisp_items - plume_count - outer_count; // ~25% -> 1..3 rim scud
    uint shreds = total_wisp_items;
    uint kept_canon = min(plume_count * 6u + scud_count * 3u + outer_count * 4u, 48u);
    float finer = bench.cumulus_columns.x;
    uint canon_limit = uint(COARSE_SPHERE_BASE) - kept_canon;
    uint limit = full_limit - min(kept_canon, full_limit);
    // Hard radius ceilings for canopy mode (<= half prior max 0.41-0.55 tower / 0.58-0.76 base)
    // at near/mid detail; relax gently only at very far LOD (`limit < 450`) so distant clouds
    // keep full coverage without holes or missing rims.
    float far_relax = smoothstep(640.0, 260.0, float(limit));
    float canopy_max_r = lerp(0.22, 0.30, far_relax);
    float canopy_base_max_r = lerp(0.26, 0.35, far_relax);

    // 1. Build merged thermal footprint (<= 8 ellipses, register-only).
    float4 counts = pool.classes[3 * kind + 1];
    float4 turrets = pool.classes[3 * kind + 2];
    float length_ratio = hash_range(pcg4d(uint4(0, seed, 8, 0)).x, pool.footprint.x, max(bench.cumulus_updrafts.w, pool.footprint.x));
    float2 extent = RECIPE_HALF_WIDTH * float2(length_ratio, 1.0);
    Footprint fp = build_footprint_canopy(seed, extent);

    // Estimate merged footprint area and characteristic thermal half-width once for base & body.
    float area_est = 0.0;
    float w_sum = 0.0;
    for (uint k = 0; k < fp.count; k++)
    {
        float a = PI * fp.thermals[k].z * fp.thermals[k].w;
        area_est += a;
        w_sum += a * min(fp.thermals[k].z, fp.thermals[k].w);
    }
    float w_ref = w_sum / max(area_est, 1e-4);
    // Measure exact merged thermal footprint area in parallel (8x8 grid, 2 samples/lane)
    // because summing ellipse areas greatly overestimates overlapping thermals and makes
    // smaller-sphere hex lattices too sparse.
    float2 fp_lo = fp.thermals[0].xy - fp.thermals[0].zw;
    float2 fp_hi = fp.thermals[0].xy + fp.thermals[0].zw;
    for (uint k = 1; k < fp.count; k++)
    {
        float2 c = fp.thermals[k].xy;
        float2 r = fp.thermals[k].zw;
        fp_lo = min(fp_lo, c - r);
        fp_hi = max(fp_hi, c + r);
    }
    float2 fp_span = max(fp_hi - fp_lo, 1e-4);
    uint area_hits = 0u;
    for (uint s_i = lane; s_i < 64u; s_i += GROW_THREADS)
    {
        float gx = (float(s_i & 7u) + 0.5) / 8.0;
        float gy = (float(s_i >> 3u) + 0.5) / 8.0;
        uint o_tmp;
        float d_tmp;
        if (fp.envelope(fp_lo + float2(gx, gy) * fp_span, 0.0, o_tmp, d_tmp) > 0.0)
            area_hits++;
    }
    float sampled_area = (fp_span.x * fp_span.y) * (float(WaveActiveSum(area_hits)) / 64.0);
    float foot_area = clamp(sampled_area, 0.35, min(area_est * 0.90, 3.2 * extent.x * extent.y));
    // How far the shear carries the cloud's top per length it rises: what it has
    // carried longest is oldest, so the cloud ages down it the more the farther.
    float2 drawn_out = sheared * depth / updraft_speed(w_ref * scale);
    float d_ang = hash_range(pcg4d(uint4(4, seed, 8, 0)).x, -1.1, 1.1);
    float cd = cos(d_ang);
    float sd = sin(d_ang);
    fp.lee = drawn_out / max(length(drawn_out), 1.0);
    float2 decay_dir = normalize(float2(cd * downwind.x - sd * downwind.y, sd * downwind.x + cd * downwind.y) + drawn_out);

    // 2. Emit gap-free, row-free base spheres on a randomly rotated hexagonal lattice.
    //    Radii overlap solidly across the interior while tapering smoothly toward the rim
    //    and sitting low near y = 0 so bases stay slim and feathered (no burger patty)
    //    without bloating underground brick lists.
    // Smaller gap-free underside floor spheres (`r <= canopy_base_max_r`) using a proportional
    // share of `limit` so bases stay flat, grounded, and fully covered at both near and far LOD
    // without protruding giant smooth hemispheres through the lower front flanks.
    uint base_cap = min(max((limit * 20u) / 100u, 8u), min(160u, limit));
    float base_room = float(base_cap);
    // Size spacing from exact merged `foot_area` so the entire base covers 100% of the
    // footprint cleanly with zero mid-grid clipping and solid overlap (`2 * r_base > spacing`).
    float base_spacing = max(sqrt(foot_area / max(SQRT3_HALF * base_room * 0.86, 1.0)), 0.14);
    float flat = min(base_spacing * 0.48, max(depth / (1.8 * ROW_TOP), 0.10));

    float base_rot = hash_range(pcg4d(uint4(3, seed, 8, 0)).x, 0.0, PI / 3.0);
    float bcr = cos(base_rot);
    float bsr = sin(base_rot);
    float2 b_u = float2(bcr, bsr);
    float2 b_v = float2(-bsr, bcr);
    float2 b_anchor = fp.thermals[0].xy;
    float2 b_u_range, b_v_range;
    fp.uv_bounds(b_anchor, b_u, b_v, b_u_range, b_v_range);
    int b_min_iv = max(int(floor((b_v_range.x - 0.5 * base_spacing) / (SQRT3_HALF * base_spacing))), -18);
    int b_max_iv = min(int(ceil((b_v_range.y + 0.5 * base_spacing) / (SQRT3_HALF * base_spacing))), 18);
    int b_min_iu = max(int(floor((b_u_range.x - base_spacing) / base_spacing)) - 1, -22);
    int b_max_iu = min(int(ceil((b_u_range.y + base_spacing) / base_spacing)) + 1, 22);
    uint b_niv = uint(max(b_max_iv - b_min_iv + 1, 1));
    uint b_niu = uint(max(b_max_iu - b_min_iu + 1, 1));
    uint grid_cells = b_niv * b_niu;
    uint base = 0;

    for (uint start = 0; start < grid_cells && base < base_cap; start += GROW_THREADS)
    {
        uint idx = start + lane;
        bool valid = false;
        float4 sphere = 0.0;
        float b_dom_out = 1.0;
        if (idx < grid_cells)
        {
            int iv = int(idx / b_niu) + b_min_iv;
            int iu = int(idx % b_niu) + b_min_iu;
            float u_pos = (float(iu) + ((iv & 1) != 0 ? 0.5 : 0.0)) * base_spacing;
            float v_pos = float(iv) * SQRT3_HALF * base_spacing;
            float2 cpos = b_anchor + u_pos * b_u + v_pos * b_v;
            uint4 h = pcg4d(uint4(uint(iu + 64) + 256u * uint(iv + 64), seed, 10, 0));
            float j_ang = hash_range(h.x, 0.0, 2.0 * PI);
            float j_rad = 0.16 * base_spacing * sqrt(hash_unit(h.y));
            float2 p = cpos + j_rad * float2(cos(j_ang), sin(j_ang));
            // Coherent perimeter warp breaks smooth circular thermal arcs into ragged base edges.
            float2 b_warp = float2(
                grad_noise_2d(p / max(0.70 * w_ref, 0.36), 56, seed),
                grad_noise_2d(p / max(0.70 * w_ref, 0.36), 57, seed)
            ) * (0.22 * base_spacing);
            uint b_own = 0;
            float b_dom = 0.0;
            // Inset SPHERE_BASE by 0.34 * base_spacing from the outer thermal rim so its smooth
            // non-billowed spheres form the flat underside floor without bulging outside Layer 4b.
            float b_env = fp.envelope(p + b_warp, 0.26 * base_spacing, b_own, b_dom);
            if (b_env > 0.0)
            {
                float b_scale_n = 0.5 + 0.5 * clamp(grad_noise_2d(p / max(0.62 * w_ref, 0.32), 55, seed), -1.0, 1.0);
                float rim_t = saturate(sqrt(max(b_dom, 0.06)));
                float r_taper = lerp(lerp(0.55, 0.72, b_scale_n), 1.0, rim_t);
                float radius = min(base_spacing * lerp(0.70, 0.86, hash_unit(h.z)) * r_taper, canopy_base_max_r);
                // Keep SPHERE_BASE tops strictly low (<= 0.14 * depth) while keeping a wide
                // solid cross-section (>= 77% radius) at the flat LCL plane y = 0.
                float max_top = max(0.14 * depth * lerp(0.45, 1.0, rim_t), 0.34 * radius);
                float y_target = clamp(min(lerp(-0.28, -0.04, rim_t) * radius, max_top - radius), -0.64 * radius, -0.02 * radius);
                float y = y_target + flat * lerp(-ROW_DIP, ROW_DIP, hash_unit(h.w));
                sphere = float4(p.x, y, p.y, radius);
                b_dom_out = b_dom;
                valid = true;
            }
        }
        uint slot = base + WavePrefixCountBits(valid);
        if (valid && slot < base_cap)
        {
            grown[slot] = sphere;
            // Cache base undulation hash in cap_axis[slot].x and footprint core dom in .y.
            cap_axis[slot] = float4(hash_unit(pcg4d(uint4(slot, seed, 0, 0)).z), b_dom_out, 0.0, 0.0);
        }
        base = min(base + WaveActiveCountBits(valid), base_cap);
    }

    // Guarantee at least 1 base sphere if a tiny cloud fell between lattice points.
    if (base == 0 && limit > 0)
    {
        if (lane == 0)
        {
            float r = flat * VARIED_ROW_RADIUS;
            grown[0] = float4(fp.thermals[0].x, ROW_HEIGHT * r, fp.thermals[0].y, r);
            cap_axis[0] = float4(hash_unit(pcg4d(uint4(0, seed, 0, 0)).z), 1.0, 0.0, 0.0);
        }
        base = 1;
    }

    // 3. Parallel Gaussian base undulation + parallel radius_sum & base_top reduction.
    GroupMemoryBarrierWithWaveSync();
    float radius_sum_lane = 0.0;
    float base_top_lane = 0.0;
    float inv_blend = 1.0 / max(bench.bases.z, 1e-4);
    for (uint k = lane; k < base; k += GROW_THREADS)
    {
        float4 sphere = grown[k];
        float least = FLOAT_MAX;
        float4 weighed = 0.0;
        for (uint j = 0; j < base; j++)
        {
            float4 other = grown[j];
            float2 across = (sphere.xz - other.xz) * (inv_blend / other.w);
            float d2 = dot(across, across);
            if (d2 - least > 12.0)
                continue;
            weigh_gaussian(least, weighed, d2, float4(cap_axis[j].x, 0.0, 0.0, 1.0));
        }
        sphere.y += (weighed.x / max(weighed.w, FLOAT_MIN) - 0.5) * 0.22 * sphere.w;
        grown[k] = sphere;
        cloud_parents_target[first + k] = NO_PARENT;
        radius_sum_lane += sphere.w;
        base_top_lane = max(base_top_lane, sphere.y + sphere.w);
    }
    float radius_sum = WaveActiveSum(radius_sum_lane);
    float base_top = min(WaveActiveMax(base_top_lane), 0.18 * depth);
    float dilution = pool.droplets.w * scale / bench.shear.w;
    float smoothing = pool.droplets.z * scale * radius_sum / float(max(base, 1u));
    float4 body_part = float4(dilution * extent.y, 0.0, scale, SPHERE_TOWER);
    for (uint k = lane; k < base; k += GROW_THREADS)
    {
        float4 s = grown[k];
        float b_age = local_cloud_age(s.xz, cap_axis[k].y, stage, fp.thermals[0].xy, extent, w_ref, decay_dir, seed);
        float b_mix = body_part.x * lerp(1.30, 0.25, b_age * b_age);
        sphere_parts_target[first + k] = float4(b_mix, smoothing, flat * scale, SPHERE_BASE);
        sphere_towers_target[first + k] = float4(0.0, 0.0, b_age, 0.0);
        // Base spheres stay strictly as the flat LCL underside floor; ALL visible lower-flank
        // detail is sculpted by SPHERE_TOWER columns & lobes (full billows, zero smooth blobs).
        cap_axis[k] = float4(0.0);
    }
    GroupMemoryBarrierWithWaveSync();

    uint count = base;
    base_end = base;

    // 4. Constructive parallel body updraft columns on a rotated, bounded-jitter
    //    hexagonal lattice (ZERO rejection loops, ZERO sphere-sphere clearance scans!).
    uint turret_range = uint(counts.w - counts.z) + 1;
    uint turret_count = uint(counts.z) + (pcg4d(uint4(1, seed, 8, 0)).x % turret_range);
    float widest = turret_width / scale;
    float middle_out = turret_count > 0 ? widest * hash_range(pcg4d(uint4(1, seed, 8, 0)).y, turrets.z, turrets.w) : 0.0;
    float body_share = turret_count > 0 ? bench.cumulus_shape.y : 1.0;
    float body_top = base_top + body_share * (max(depth - middle_out, base_top) - base_top);
    uint body_first = count;
    // Scale budgets from `effective_limit` so BOTH near (`~960`) and far (`~256`) clouds
    // finish interior core, surface columns, outer rim, AND cauliflower florets without clipping,
    // while devoting ~56% of non-base spheres to smaller (`r <= canopy_max_r`) volume-filling columns.
    float spare = float(canon_limit - count);
    float depth_share = saturate((depth * record.shape.x - 0.20) / 0.85);
    uint canon_effective_limit = count + uint(round(spare * lerp(0.78, 1.0, depth_share)));
    uint effective_limit = min(canon_effective_limit, limit);
    uint non_base_eff = effective_limit > count ? effective_limit - count : 0u;
    uint core_budget = min(uint(round(0.06 * float(non_base_eff))), 40u);
    uint surface_budget = min(uint(round(0.64 * float(non_base_eff))), 600u);
    uint columns_end = min(count + core_budget + surface_budget, effective_limit);
    uint surface_first = count;
    float height_span = max(body_top - base_top, 0.0);

    if (non_base_eff > 0 && columns_end > count && body_top > base_top)
    {
        // Build explicit terraced multi-tier convective canopy once in lane 0 into groupshared.
        // Anchor minimum bubble radius to physical thermal width (NOT `finer` sphere size) so
        // lowering `cumulus_sphere_size` refines the same physical turrets instead of shrinking
        // them into narrow nipple spikes.
        float core_r0 = min(fp.thermals[0].z, fp.thermals[0].w);
        float min_bubble_r = max(0.28 * core_r0, 0.34);
        if (lane == 0)
            fp.build_shared_bubbles(seed, min_bubble_r, height_span);
        GroupMemoryBarrierWithWaveSync();

        // 4a. Solid base-anchored interior core fill (broad primary/body bubbles ONLY):
        //     Every core column is strictly verified to overlap a base sphere in `grown[0..base)`,
        //     capped so consecutive vertical spheres ALWAYS overlap >= 35%, and emitted ATOMICALLY
        //     (never truncated to a lone top sphere) — mathematically eliminating floating cores.
        uint core_end = min(count + core_budget, columns_end);
        {
            uint b_count = canopy_bubble_count;
            uint n_core = 0;
            float2 b_xy = 0.0;
            float b_top = 0.0;
            float r_core = 0.0;
            float core_bot_y = 0.0;
            float core_top_y = 0.0;
            float core_spent = 0.0;
            float4 core_part = 0.0;
            if (lane < b_count)
            {
                float4 b = canopy_bubbles[lane];
                b_xy = b.xy;
                if (b.z >= 0.36 * core_r0 && b.w >= 0.34)
                {
                    uint b_own = 0;
                    float b_dom = 0.0;
                    float b_env = fp.envelope(b_xy, 0.0, b_own, b_dom);
                    if (b_env > 0.0)
                    {
                        float top_base_b = base_top * lerp(0.38, 0.90, saturate(b_dom * 1.35));
                        float b_stood = max(b.w, fp.shared_canopy(b_xy, seed));
                        b_top = top_base_b + (body_top - top_base_b) * b_stood;
                        float b_bot = min(max(0.0, top_base_b - 0.50 * base_top), 0.45 * base_top);
                        uint4 hb = pcg4d(uint4(lane, seed, 61, 0));
                        r_core = clamp(b.z * lerp(0.45, 0.60, hash_unit(hb.x)), 0.14, min(canopy_max_r, min(0.62 * b.z, 0.62 * max(b_top - b_bot, 0.24))));
                        // Verify direct 3D overlap with an anchored base sphere before emitting.
                        float base_sup_y = -FLOAT_MAX;
                        bool found_base_sup = false;
                        for (uint bi = 0; bi < base; bi++)
                        {
                            float4 bs = grown[bi];
                            float2 d_bs = b_xy - bs.xz;
                            float d2_bs = dot(d_bs, d_bs);
                            float r_eff = (bs.w + r_core) - 0.45 * min(bs.w, r_core);
                            if (r_eff > 0.0 && d2_bs < r_eff * r_eff)
                            {
                                base_sup_y = max(base_sup_y, bs.y + sqrt(r_eff * r_eff - d2_bs));
                                found_base_sup = true;
                            }
                        }
                        if (found_base_sup && b_top > top_base_b + 0.24 * r_core)
                        {
                            core_bot_y = min(max(b_bot + 0.35 * r_core, 0.15 * base_top), base_sup_y);
                            core_top_y = max(b_top - 0.85 * r_core, core_bot_y);
                            float span_c = max(core_top_y - core_bot_y, 0.0);
                            uint max_c = 10u;
                            n_core = clamp(uint(ceil(span_c / max(0.95 * r_core, 0.08))) + 1u, 1u, max_c);
                            // Never stretch core spheres apart: guarantee consecutive vertical overlap >= 35%.
                            float max_reach = float(n_core - 1) * 1.25 * r_core;
                            if (span_c > max_reach)
                                core_top_y = core_bot_y + max_reach;
                            float elev_b = saturate((b_top - base_top) / max(height_span, 1e-4));
                            float col_age = local_cloud_age(b_xy, b_dom, stage, fp.thermals[0].xy, extent, w_ref, decay_dir, seed);
                            core_spent = saturate(0.75 * col_age + 0.25 * saturate(1.0 - elev_b));
                            float col_mix = body_part.x * lerp(1.35, 0.22, core_spent * core_spent);
                            core_part = float4(col_mix, 0.0, bench.sky_shape.z * scale * r_core / VARIED_TOWER_RADIUS, SPHERE_TOWER);
                        }
                    }
                }
            }
            uint slot_base = count + WavePrefixSum(n_core);
            // Atomic whole-column emission: NEVER chop a core column to a floating top sphere!
            bool fits = (n_core > 0) && (slot_base + n_core <= core_end);
            uint added = WaveActiveSum(fits ? n_core : 0u);
            if (fits)
            {
                float4 tower_data = float4(0.0, b_top, core_spent, TOWER_BODY);
                for (uint k = 0; k < n_core; k++)
                {
                    float frac = (n_core > 1) ? float(k) / float(n_core - 1) : 0.0;
                    float cy = lerp(core_bot_y, core_top_y, frac);
                    float rk = min(r_core * lerp(1.04, 0.92, frac), canopy_max_r);
                    uint slot = slot_base + k;
                    grown[slot] = float4(b_xy.x, cy, b_xy.y, rk);
                    cloud_parents_target[first + slot] = NO_PARENT;
                    sphere_parts_target[first + slot] = core_part;
                    sphere_towers_target[first + slot] = tower_data;
                    // Interior core mass: never steals surface lobe budget.
                    cap_axis[slot] = float4(0.0);
                }
            }
            count = min(count + added, core_end);
            GroupMemoryBarrierWithWaveSync();
        }
        surface_first = count;

        // 4b. Multi-scale domain-warped canopy surface shell:
        //     Finer structural columns (`r_ratio = 0.72`, floor `0.66 * s`, jitter <= `0.14 * s`)
        //     guarantee 100% horizontal overlap (`rA + rB >= 1.32 * s > 1.28 * s`) AND 100%
        //     base/core vertical connectivity, while tucking cleanly inside tall crests so
        //     ~52% of the cloud's spheres (Layer 6 Gen-0 + Gen-1) sculpt irregular cauliflower peaks.
        uint surf_budget = columns_end > count ? columns_end - count : 0u;
        // Pack densely (`r_ratio = 0.88`, capped at `canopy_max_r`) using the exact measured
        // `foot_area` and accurate vertical step count so columns touch airtight horizontally
        // and spend ~90% of `surf_budget` to preserve full canopy volume.
        float r_ratio = 0.88;
        float s_lo = 0.13;
        float s_hi = 0.80;
        if (s_lo < s_hi && surf_budget > 0)
        {
            for (uint it = 0; it < 12; it++)
            {
                float s_mid = 0.5 * (s_lo + s_hi);
                float r_try = min(r_ratio * s_mid, canopy_max_r);
                float sites_try = 0.94 * foot_area / (SQRT3_HALF * s_mid * s_mid);
                float avg_wall = 0.22 * height_span;
                float per_site = clamp(1.0 + max(avg_wall - 0.50 * r_try, 0.0) / max(1.10 * r_try, 0.05), 1.25, 6.00);
                if (sites_try * per_site > 0.94 * float(surf_budget))
                    s_lo = s_mid;
                else
                    s_hi = s_mid;
            }
        }
        float surf_spacing = max(s_lo, s_hi);
        float r_surf_base = min(r_ratio * surf_spacing, canopy_max_r);

        // Anchor rotated lattice at thermal 0's apex, then domain-warp + jitter every site
        // so zero regular grid periodicity survives from above.
        float2 anchor = fp.thermals[0].xy + fp.apexes[0] * fp.thermals[0].zw;
        float rot = hash_range(pcg4d(uint4(2, seed, 8, 0)).x, 0.0, PI / 3.0);
        float cr = cos(rot);
        float sr = sin(rot);
        float2 axis_u = float2(cr, sr);
        float2 axis_v = float2(-sr, cr);

        float2 u_range, v_range;
        fp.uv_bounds(anchor, axis_u, axis_v, u_range, v_range);
        int min_iv = max(int(floor((v_range.x - 0.5 * surf_spacing) / (SQRT3_HALF * surf_spacing))), -22);
        int max_iv = min(int(ceil((v_range.y + 0.5 * surf_spacing) / (SQRT3_HALF * surf_spacing))), 22);
        int min_iu = max(int(floor((u_range.x - surf_spacing) / surf_spacing)) - 1, -26);
        int max_iu = min(int(ceil((u_range.y + surf_spacing) / surf_spacing)) + 1, 26);
        uint n_iv = uint(max(max_iv - min_iv + 1, 1));
        uint n_iu = uint(max(max_iu - min_iu + 1, 1));
        uint total_hex = n_iv * n_iu;

        // Balanced split: both interior (pass 0) and full outer lower rim (pass 1) complete 100%.
        uint pass0_limit = min(surface_first + max(uint(round(0.66 * float(surf_budget))), 1u), columns_end);
        uint shoulder_count = 0;
        for (uint pass = 0; pass < 2 && count < columns_end; pass++)
        {
            uint pass_limit = (pass == 0) ? pass0_limit : columns_end;
            uint pass_items = (pass == 0) ? total_hex : shoulder_count;
            for (uint start = 0; start < pass_items; start += GROW_THREADS)
            {
                if (pass == 1 && count >= pass_limit)
                    break;
                uint item = start + lane;
                bool active_item = item < pass_items;
                uint idx = (pass == 0) ? item : (active_item ? scratch_buckets[item] : total_hex);
                uint site_spheres = 0;
                float2 at = 0.0;
                float top = 0.0;
                float top_cy = 0.0;
                float wall_bot = 0.0;
                float neigh_bot_y = 0.0;
                float r_surf = 0.0;
                float spent = 0.0;
                float col_mix = 0.0;
                float3 summit_normal = float3(0.0, 1.0, 0.0);
                float summit_prio = 1.0;
                float2 flank_out = 0.0;
                float wall_drop_strength = 0.0;
                uint site_col_id = 0;
                bool is_shoulder = false;
                bool is_wispy_apron = false;

                if (idx < total_hex)
                {
                    int iv = int(idx / n_iu) + min_iv;
                    int iu = int(idx % n_iu) + min_iu;
                    uint col_id = uint(iu + 64) + 256u * uint(iv + 64);
                    site_col_id = col_id;
                    float u_pos = (float(iu) + ((iv & 1) != 0 ? 0.5 : 0.0)) * surf_spacing;
                    float v_pos = float(iv) * SQRT3_HALF * surf_spacing;
                    float2 center = anchor + u_pos * axis_u + v_pos * axis_v;

                    // Bounded coherent warp + jitter breaks hex periodicity WITHOUT tearing
                    // adjacent small-sphere columns apart into skinny vertical fence posts.
                    float warp_period = max(2.2 * surf_spacing, 0.48);
                    float2 warp_p = float2(
                        grad_noise_2d(center / warp_period, 51, seed),
                        grad_noise_2d(center / warp_period, 52, seed)
                    ) * (0.18 * surf_spacing);
                    uint4 hj = pcg4d(uint4(col_id, seed, 20, 0));
                    float j_ang = hash_range(hj.x, 0.0, 2.0 * PI);
                    float j_rad = 0.09 * surf_spacing * sqrt(hash_unit(hj.y));
                    at = center + warp_p + j_rad * float2(cos(j_ang), sin(j_ang));

                    uint owner = 0;
                    float dom = 0.0;
                    float margin = 0.06 * surf_spacing;
                    float env_h = fp.envelope(at, margin, owner, dom);
                    if (pass == 0 && env_h > 0.0 && dom < 0.36)
                        is_shoulder = true;
                    bool emit_now = env_h > 0.0 && ((pass == 0) ? (dom >= 0.36 && count < pass0_limit) : (dom < 0.36));

                    if (emit_now)
                    {
                        float4 th = fp.thermals[owner];
                        float half_width = min(th.z, th.w);
                        float top_base = base_top * lerp(0.25, 0.85, saturate(dom * 1.40));
                        float span = body_top - top_base;
                        float2 dummy_outline;
                        float stood = fp.eval_shared_canopy(at, env_h, seed, dummy_outline);
                        top = top_base + span * stood;

                        if (stood > 0.02 && top > max(top_base + 0.04 * r_surf_base, 0.06 * depth))
                        {
                            uint4 shaped = pcg4d(uint4(col_id, seed, 21, 0));
                            uint4 shaped2 = pcg4d(uint4(col_id, seed, 22, 0));
                            float elev_t = saturate((top - base_top) / max(height_span, 1e-4));

                            // Multi-scale structural column radius with strict overlap floor
                            // (>= 0.62 * surf_spacing) so neighboring columns ALWAYS merge solidly
                            // while outer rim & lower shoulders break into finer varied puffs.
                            float scale_n = 0.65 * grad_noise_2d(at / max(0.80 * w_ref, 0.45), 53, seed)
                                          + 0.35 * grad_noise_2d(at / max(0.36 * w_ref, 0.24), 54, seed);
                            float scale_macro = lerp(0.74, 1.30, saturate(0.5 + 0.42 * scale_n));
                            float scale_local = lerp(0.84, 1.16, hash_unit(shaped2.x));
                            float crest_fine = lerp(0.92, 0.80, smoothstep(0.28, 0.90, elev_t));
                            float rim_fine = lerp(0.76, 1.02, smoothstep(0.05, 0.45, dom));
                            float r_floor = min(0.76 * surf_spacing, canopy_max_r * 0.90);
                            float r_ceil = min(min(lerp(1.12, 0.96, smoothstep(0.40, 0.90, elev_t)) * r_surf_base, 0.46 * half_width), canopy_max_r);
                            r_surf = clamp(
                                r_surf_base * scale_macro * scale_local * crest_fine * rim_fine,
                                min(r_floor, r_ceil),
                                max(r_ceil, r_floor)
                            );

                            float raw_spent = saturate(1.0 - elev_t);
                            float col_age = local_cloud_age(at, dom, stage, fp.thermals[0].xy, extent, w_ref, decay_dir, seed);
                            // Patchy entrainment aging on outer lower-apron columns pushed well past
                            // `cumulus_tower_growing_share` (0.5) so `edge_thinning` and `eroded()`
                            // genuinely fray and dissolve the outer bottom rim while keeping tall
                            // sunlit interior turrets crisp and dense.
                            float fray_n = 0.5 + 0.5 * clamp(grad_noise_2d(at / max(0.55 * w_ref, 0.30), 62, seed), -1.0, 1.0);
                            // Coherent macro-scale (~250-400 m) wispy base zones: convert patchy
                            // outer-lowest apron regions to sphere-level wispy `SPHERE_BASE` +
                            // `WISP_SCORE_SHRED` so the base rim breaks into large sweeping wispy
                            // veils while upper/interior towers remain crisp billowed cauliflower.
                            float wisp_zone_n = 0.5 + 0.5 * clamp(grad_noise_2d(at / max(0.72 * w_ref, 0.36), 63, seed), -1.0, 1.0);
                            is_wispy_apron = (dom < 0.28) && (elev_t < 0.28) && (wisp_zone_n > 0.48);
                            float rim_mask = smoothstep(0.38, 0.03, dom) * lerp(1.0, 0.15, smoothstep(0.18, 0.55, elev_t));
                            float rim_target = is_wispy_apron ? lerp(0.42, 0.78, fray_n) : lerp(0.76, 0.99, fray_n);
                            float base_spent = saturate(0.75 * col_age + 0.25 * raw_spent);
                            spent = is_wispy_apron ? max(base_spent, rim_target) : max(base_spent, lerp(base_spent, rim_target, rim_mask));
                            col_mix = body_part.x * lerp(1.35, 0.22, spent * spent);

                            // 3-sample equilateral triangle probe: computes exact 2D canopy slope
                            // and minimum neighbour height with 25% fewer canopy evaluations.
                            float step_d = 1.15 * surf_spacing;
                            float h0 = fp.shared_canopy(at + float2(step_d, 0.0), seed);
                            float h1 = fp.shared_canopy(at + float2(-0.5 * step_d, SQRT3_HALF * step_d), seed);
                            float h2 = fp.shared_canopy(at + float2(-0.5 * step_d, -SQRT3_HALF * step_d), seed);
                            float2 g_out = -float2((2.0 * h0 - h1 - h2) / 3.0, (h1 - h2) / (2.0 * SQRT3_HALF)) / max(step_d, 1e-4);
                            float g_len = length(g_out);
                            // Tilt summit normal more horizontally on outer shoulders (`dom < 0.38`)
                            // so lower-flank lobes wrap outward around the cloud perimeter too.
                            float slope_tilt = lerp(1.15, 0.74, smoothstep(0.08, 0.42, dom));
                            summit_normal = normalize(float3(g_out.x * height_span * slope_tilt, 1.0, g_out.y * height_span * slope_tilt));
                            if (g_len > 0.05)
                                flank_out = g_out / g_len;

                            // Tuck structural column heads deeper inside tall crests so packed
                            // Gen-0/Gen-1 cauliflower florets form the actual irregular peak silhouette
                            // instead of a single large ballpoint sphere at the summit.
                            float size_rel = r_surf / max(r_surf_base, 1e-4);
                            float tuck = lerp(0.62, 0.90, smoothstep(0.35, 0.90, elev_t)) * lerp(0.95, 1.06, smoothstep(0.75, 1.25, size_rel)) + hash_range(shaped.x, -0.05, 0.05);
                            top_cy = max(top - tuck * r_surf, 0.16 * base_top);

                            // Support check against base & core; fallback anchor on LCL when inside
                            // the thermal footprint so smaller base spheres never drop valid columns.
                            float support_y = -FLOAT_MAX;
                            bool found_support = false;
                            for (uint si = 0; si < surface_first; si++)
                            {
                                float4 sup = grown[si];
                                float2 d_sup = at - sup.xz;
                                float d2_sup = dot(d_sup, d_sup);
                                float r_eff = (sup.w + r_surf) - 0.10 * min(sup.w, r_surf);
                                if (r_eff > 0.0 && d2_sup < r_eff * r_eff)
                                {
                                    float dy_sup = sqrt(r_eff * r_eff - d2_sup);
                                    if (sup.y - dy_sup <= top_cy)
                                    {
                                        support_y = max(support_y, sup.y + dy_sup);
                                        found_support = true;
                                    }
                                }
                            }
                            if (!found_support && env_h > 0.0)
                            {
                                support_y = 0.15 * r_surf;
                                found_support = true;
                            }
                            if (found_support)
                            {
                                float min_neigh = min(h0, min(h1, h2));
                                float neigh_bot = max(base_top + height_span * min_neigh - 0.40 * r_surf, 0.15 * r_surf);
                                neigh_bot_y = neigh_bot;
                                // Extend outer-rim SPHERE_TOWER columns all the way down to the
                                // flat LCL base (`0.15 * r_surf`) so crisp billowy tower spheres
                                // wrap the entire lower perimeter in front of SPHERE_BASE.
                                wall_bot = min(min(support_y, neigh_bot), top_cy);
                                if (dom < 0.44)
                                    wall_bot = min(wall_bot, 0.15 * r_surf);
                                float cliff_drop = max(top_cy - neigh_bot, 0.0);
                                float buried_drop = max(min(top_cy, neigh_bot) - wall_bot, 0.0);
                                float full_drop = max(top_cy - wall_bot, 0.0);
                                wall_drop_strength = saturate(cliff_drop / max(1.4 * r_surf, 0.14));
                                uint wall_n = 0u;
                                if (full_drop > 0.30 * r_surf)
                                {
                                    uint exposed_n = cliff_drop > 0.25 * r_surf ? uint(ceil(cliff_drop / max(0.95 * r_surf, 0.06))) : 0u;
                                    uint buried_n = buried_drop > 0.25 * r_surf ? uint(ceil(buried_drop / max(1.28 * r_surf, 0.08))) : 0u;
                                    wall_n = clamp(max(exposed_n + buried_n, 1u), 1u, 14u);
                                }
                                // Never stretch vertical column spacing past solid overlap bound.
                                if (wall_n > 0u && full_drop > float(wall_n) * 1.32 * r_surf)
                                    top_cy = wall_bot + float(wall_n) * 1.32 * r_surf;
                                site_spheres = 1u + wall_n;

                                // Balance exposed upper crests, steep cliff rims, AND lower shoulders
                                // so neither peaks nor base-adjacent regions sit bare and rounded.
                                float elev_prio = lerp(0.84, 1.50, smoothstep(0.12, 0.85, elev_t));
                                float size_prio = clamp(size_rel, 0.80, 1.65);
                                summit_prio = elev_prio * size_prio * lerp(1.0, 1.22, wall_drop_strength);
                            }
                        }
                    }
                }

                if (pass == 0)
                {
                    uint s_off = shoulder_count + WavePrefixCountBits(is_shoulder);
                    uint s_add = WaveActiveCountBits(is_shoulder);
                    if (is_shoulder && s_off < COARSE_SPHERE_BASE)
                        scratch_buckets[s_off] = idx;
                    shoulder_count = min(shoulder_count + s_add, COARSE_SPHERE_BASE);
                }

                uint slot_base = count + WavePrefixSum(site_spheres);
                // NEVER truncate a column mid-air: only emit complete connected columns that
                // fit entirely inside `pass_limit` (eliminates floating chopped top spheres!).
                bool fits = (site_spheres > 0) && (slot_base + site_spheres <= pass_limit);
                uint emitted_lane = fits ? site_spheres : 0u;
                uint added = WaveActiveSum(emitted_lane);
                if (fits)
                {
                    uint emit_n = site_spheres;
                    float4 tower_data = float4(0.0, top, spent, TOWER_BODY);
                    bool has_flank = dot(flank_out, flank_out) > 0.25;
                    float2 flank_tan = float2(-flank_out.y, flank_out.x);
                    for (uint k = 0; k < emit_n; k++)
                    {
                        float frac = (k == 0 || emit_n == 1) ? 0.0 : float(k) / float(emit_n - 1);
                        float cy = top_cy;
                        float rk = r_surf;
                        float2 xz = at;
                        if (k > 0)
                        {
                            // Continuous, solidly overlapping column spine down to `wall_bot`:
                            // radii stay >= 0.92*r_surf and lateral stagger stays <= 0.12*r_surf
                            // so consecutive spheres overlap > 60% (zero detached beads), while
                            // fine Gen-0/Gen-1 flank lobes sculpt the stepped crevices & extrusions.
                            uint4 hw = pcg4d(uint4(site_col_id * 8u + k, seed, 24, 0));
                            cy = lerp(top_cy, wall_bot, frac) + hash_range(hw.w, -0.05, 0.05) * r_surf;
                            bool is_buried_stem = (cy + 0.35 * r_surf < neigh_bot_y);
                            rk = min(r_surf * (is_buried_stem ? lerp(1.00, 1.08, hash_unit(hw.x)) : lerp(0.90, 1.08, hash_unit(hw.x))), canopy_max_r);
                            if (has_flank)
                            {
                                // Zero lateral offset at both top (frac=0) and anchored bottom plug (frac=1)
                                // so the bottom sphere plugs squarely into its verified `support_y`, while
                                // mid-wall spheres gently step out/in (<= 0.24*r_surf) to break pipe stripes.
                                float mid_env = sin(frac * PI);
                                float out_step = mid_env * hash_range(hw.y, -0.16, 0.26) * r_surf;
                                float tan_step = mid_env * hash_range(hw.z, -0.22, 0.22) * r_surf;
                                float2 cand_xz = at + flank_out * out_step + flank_tan * tan_step;
                                if (fp.rim_shelter(cand_xz) < 0.0)
                                    cand_xz = at + flank_out * min(out_step, 0.04 * r_surf);
                                xz = cand_xz;
                            }
                        }
                        uint slot = slot_base + k;
                        grown[slot] = float4(xz.x, cy, xz.y, rk);
                        cloud_parents_target[first + slot] = NO_PARENT;
                        if (is_wispy_apron)
                            sphere_parts_target[first + slot] = float4(col_mix, pool.droplets.z * scale * rk, max(bench.cumulus_shreds.w, 1.35) * scale * rk / VARIED_ROW_RADIUS, SPHERE_BASE);
                        else
                            sphere_parts_target[first + slot] = float4(col_mix, 0.0, bench.sky_shape.z * scale * rk / VARIED_TOWER_RADIUS, SPHERE_TOWER);
                        sphere_towers_target[first + slot] = tower_data;
                        if (k == 0)
                        {
                            // Widen cap angle up to 1.40 rad on tilted outer-rim shoulders so
                            // lobes sculpt the outer lower perimeter as well as upper crests.
                            float cap_w = lerp(1.08, 1.40, saturate(1.0 - summit_normal.y));
                            cap_axis[slot] = float4(summit_normal * summit_prio, cap_w);
                        }
                        else if (has_flank && cy + 0.35 * rk >= neigh_bot_y && wall_drop_strength > 0.12)
                        {
                            // Concentrate dense fine side lobes ONLY on genuinely exposed vertical
                            // cliff faces (never buried interior support stems below `neigh_bot_y`).
                            float cliff_frac = saturate((top_cy - cy) / max(top_cy - neigh_bot_y, 1e-4));
                            float flank_prio = lerp(1.70, 1.15, cliff_frac) * lerp(0.95, 1.45, wall_drop_strength);
                            cap_axis[slot] = float4(flank_out.x * flank_prio, 0.0, flank_out.y * flank_prio, -1.18);
                        }
                        else
                        {
                            // Buried interior support stem: keeps column 100% solid without stealing lobes.
                            cap_axis[slot] = float4(0.0);
                        }
                    }
                }
                count = min(count + added, pass_limit);
            }
            if (pass == 0)
                GroupMemoryBarrierWithWaveSync();
        }
    }

    // 5. Optional turrets (only active if congestus is enabled; skipped when turret_count == 0).
    if (turret_count > 0 && count < columns_end)
    {
        uint t_idx = lane;
        uint col_spheres = 0;
        float3 foot = 0.0;
        float t_rad = 0.0;
        float t_top = 0.0;
        float widening = 0.0;
        float4 t_part = 0.0;
        float t_age = 0.0;
        float t_kind = TOWER_TURRET;
        float3 t_norm = float3(0.0, 1.0, 0.0);

        if (t_idx < turret_count)
        {
            uint4 ht = pcg4d(uint4(t_idx, seed, 30, 0));
            float turn = float(t_idx) * PI * GOLDEN_TURN + hash_range(ht.x, 0.0, 0.5);
            float out_r = t_idx == 0 ? 0.15 * hash_unit(ht.y) : lerp(0.30, 0.72, sqrt(hash_unit(ht.y)));
            float4 th = fp.thermals[t_idx % fp.count];
            float2 foot_xz = th.xy + out_r * th.zw * float2(cos(turn), sin(turn));
            float upright = sqrt(saturate(1.0 - out_r * out_r));
            t_rad = 0.5 * lerp(turrets.x / scale, t_idx == 0 ? widest : hash_range(ht.z, turrets.x / scale, widest), upright) * (t_idx == 0 ? 1.0 : bench.cumulus_shape.w);
            uint o;
            float d;
            float env_h = fp.envelope(foot_xz, 0.0, o, d);
            float foot_y = base_top + (body_top - base_top) * env_h;
            float billows = foot_y > 0.0 ? billow_reach(0, pool.counts.w, billow_scales.stretch.w, billow_deepening(scale)).y : 0.0;
            float surface = foot_y + billows;
            float reach = pow(hash_unit(ht.w), bench.cumulus_turrets.x);
            float out_by = t_idx == 0
                ? min(middle_out + reach * max(depth - surface - middle_out, 0.0), 2.0 * t_rad * bench.cumulus_turrets.z)
                : 2.0 * t_rad * hash_range(pcg4d(uint4(t_idx, seed, 31, 0)).x, turrets.z, turrets.w);
            t_top = surface + out_by;
            widening = bench.cumulus_turrets.y * hash_range(pcg4d(uint4(t_idx, seed, 31, 0)).y, 0.0, 2.0) * (t_top - foot_y) / max(t_rad, 1e-4);
            float t_local = local_cloud_age(foot_xz, d, stage, fp.thermals[0].xy, extent, w_ref, decay_dir, seed);
            t_age = saturate(0.75 * t_local + 0.25 * hash_unit(pcg4d(uint4(t_idx, seed, 31, 0)).z));
            t_part = float4(dilution * t_rad * lerp(1.35, 0.22, t_age * t_age), 0.0, scale * t_rad / VARIED_TOWER_RADIUS, SPHERE_TOWER);
            t_kind = t_idx == 0 ? TOWER_FIRST_TURRET : TOWER_TURRET;
            foot = float3(foot_xz.x, foot_y, foot_xz.y);
            col_spheres = count_column_spheres(seed, 60000u + t_idx, foot_y - t_rad, t_rad, t_top, widening, float4(0.0, 0.0, 0.0, TOWER_RISE));
        }
        uint slot_base = count + WavePrefixSum(col_spheres);
        uint added = WaveActiveSum(col_spheres);
        if (col_spheres > 0 && slot_base < columns_end)
        {
            uint emit_n = min(col_spheres, columns_end - slot_base);
            emit_column(first, slot_base, emit_n, seed, 60000u + t_idx, foot, foot.y - t_rad, t_rad, t_top, widening, float4(0.0, 0.0, 0.0, TOWER_RISE), t_part, t_kind, t_age, t_norm, 1.25, float2(0.0), FLOAT_MAX);
        }
        count = min(count + added, columns_end);
    }

    GroupMemoryBarrierWithWaveSync();

    // 6. Parallel constructive hierarchical cauliflower lobes (ZERO 96-probe loops,
    //    ZERO overlap scans, ZERO rejection loops!): 2 densely packed generations
    //    operating ONLY on exposed SPHERE_TOWER surface & lower-flank spheres.
    uint2 parents = uint2(surface_first, count - surface_first);
    if (parents.y > 0 && count < effective_limit && height_span > 0.0)
    {
        uint lobe_budget = effective_limit > count ? effective_limit - count : 0u;
        uint gen0_budget = max(uint(round(0.58 * float(lobe_budget))), min(lobe_budget, 1u));
        uint gen0_limit = min(count + gen0_budget, effective_limit);
        uint gen0_first = count;
        count = grow_lobe_generation(lane, first, seed, 0, parents, count, gen0_limit, gen0_budget, scale, float2(0.24, 0.96), true, 5.4);

        // Direction-aware canopy tether + flat-bottom LCL guard for gen 0: strictly caps
        // upward summit climbs (zero nipples at low sphere_size), lets flank & lower-shoulder
        // lobes break up lower edges irregularly, and prevents sagging below the flat LCL base.
        for (uint k = gen0_first + lane; k < count; k += GROW_THREADS)
        {
            float4 s = grown[k];
            uint p_idx = cloud_parents_target[first + k];
            float4 ps = grown[p_idx];
            float h_here = fp.shared_canopy(s.xz, seed);
            float top_here = base_top + height_span * h_here;
            float top_par = sphere_towers_target[first + p_idx].y;
            float up_climb = smoothstep(-0.04 * ps.w, 0.24 * ps.w, s.y - ps.y);
            float ref_top = (up_climb < 0.99 && top_par > 0.0)
                ? max(top_here, lerp(top_par - 0.05 * height_span, top_here, up_climb))
                : top_here;
            float max_top_y = ref_top + 0.32 * s.w;
            if (h_here > 0.01 && s.y + s.w > max_top_y)
                s.y = max(max_top_y - s.w, ps.y - 0.45 * ps.w);
            // Keep lower-shoulder lobes flat-bottomed at the LCL condensation level.
            if (ps.y < base_top + 0.5 * ps.w)
                s.y = max(s.y, max(ps.y - ps.w, 0.0) + s.w);
            // Guarantee strict geometric embedding inside parent sphere after tethering.
            float3 d_par = s.xyz - ps.xyz;
            float max_d = max(ps.w - 0.24 * s.w, 0.32 * ps.w);
            float len_d = length(d_par);
            if (len_d > max_d)
                s.xyz = ps.xyz + d_par * (max_d / len_d);
            grown[k] = s;
        }
        GroupMemoryBarrierWithWaveSync();

        uint2 gen0_range = uint2(gen0_first, count - gen0_first);
        if (gen0_range.y > 0 && count < effective_limit)
        {
            uint gen1_budget = effective_limit > count ? effective_limit - count : 0u;
            uint gen1_first = count;
            count = grow_lobe_generation(lane, first, seed, 1, gen0_range, count, effective_limit, gen1_budget, scale, float2(0.32, 0.96), true, 4.0);

            // Direction-aware canopy tether + flat-bottom LCL guard for gen 1.
            for (uint k = gen1_first + lane; k < count; k += GROW_THREADS)
            {
                float4 s = grown[k];
                uint p_idx = cloud_parents_target[first + k];
                float4 ps = grown[p_idx];
                float h_here = fp.shared_canopy(s.xz, seed);
                float top_here = base_top + height_span * h_here;
                float top_par = sphere_towers_target[first + p_idx].y;
                float up_climb = smoothstep(-0.04 * ps.w, 0.24 * ps.w, s.y - ps.y);
                float ref_top = (up_climb < 0.99 && top_par > 0.0)
                    ? max(top_here, lerp(top_par - 0.05 * height_span, top_here, up_climb))
                    : top_here;
                float max_top_y = ref_top + 0.26 * s.w;
                if (h_here > 0.01 && s.y + s.w > max_top_y)
                    s.y = max(max_top_y - s.w, ps.y - 0.45 * ps.w);
                if (ps.y < base_top + 0.5 * ps.w)
                    s.y = max(s.y, max(ps.y - ps.w, 0.0) + s.w);
                // Guarantee strict geometric embedding inside parent sphere after tethering.
                float3 d_par = s.xyz - ps.xyz;
                float max_d = max(ps.w - 0.24 * s.w, 0.32 * ps.w);
                float len_d = length(d_par);
                if (len_d > max_d)
                    s.xyz = ps.xyz + d_par * (max_d / len_d);
                grown[k] = s;
            }
            GroupMemoryBarrierWithWaveSync();
        }
    }

    cloud_end = count;

    // 7. Sphere-level large-scale base wisping & fractus (1 item per lane, exact local perimeter):
    //    - Tier A (`s < plume_count`, 6 spheres): large-scale sweeping base-wisp plumes rooted
    //      into the lower perimeter (4-sphere curving tapered ribbon + 2-sphere tattered side fork),
    //      streaming coherently with wind/shear to create 300-600 m macro-scale wispy skirts & wings.
    //    - Tier B (`scud`, 3 spheres): fine rim-hugging scud fringes breaking up remaining base edges.
    //    - Tier C (`outer`, 4 spheres): detached wind-swept ambient fractus streaks drifting off flanks.
    if (shreds > 0 && count < full_limit)
    {
        float smoothing_f = pool.droplets.z * scale;
        float unit_f = bench.cumulus_shreds.w * scale / VARIED_ROW_RADIUS;
        float2 edge_origin = fp.thermals[0].xy;
        float torn = length(drawn_out);
        float2 raw_flow = downwind + 1.5 * drawn_out;
        float base_flow_ang = atan2(raw_flow.y, raw_flow.x) + hash_range(pcg4d(uint4(5, seed, 8, 0)).x, -0.45, 0.45);
        float2 wisp_flow = float2(cos(base_flow_ang), sin(base_flow_ang));
        float frac_r = bench.cumulus_fractus.z / scale;

        for (uint s_base = 0; s_base < shreds && count < full_limit; s_base += GROW_THREADS)
        {
            uint s = s_base + lane;
            bool active_s = s < shreds;
            bool is_plume = active_s && (s < plume_count);
            bool is_scud = active_s && !is_plume && (s < plume_count + scud_count);
            bool is_outer = active_s && !is_plume && !is_scud;
            uint want_n = is_plume ? 6u : (is_scud ? 3u : (is_outer ? 4u : 0u));
            uint slot_base = count + WavePrefixSum(want_n);
            bool fits = active_s && (slot_base + want_n <= full_limit);
            uint added = WaveActiveSum(fits ? want_n : 0u);

            if (fits)
            {
                uint4 hs = pcg4d(uint4(s, seed, 70, 0));
                uint4 hs2 = pcg4d(uint4(s, seed, 71, 0));

                if (is_plume)
                {
                    // Distribute large sweeping base-wisp plumes around the flanks & downwind edge.
                    float frac_i = (float(s) + 0.12 + 0.76 * hash_unit(hs.x)) / float(max(plume_count, 1u));
                    float turn = base_flow_ang + lerp(-0.92 * PI, 0.92 * PI, frac_i);
                    float2 bearing = float2(cos(turn), sin(turn));
                    float local_edge = fp.edge_along(edge_origin, bearing);
                    // Substantial macro-scale wispy root spheres (65-135 m on mediocris) tapering
                    // smoothly outward into 350-650 m sweeping wispy wings & tattered skirts.
                    float r0 = clamp(0.28 * w_ref, 0.55 * frac_r, 1.15 * frac_r) * hash_range(hs.y, 0.80, 1.25);
                    // Root solidly into the outer perimeter so plumes connect cleanly even at zero noise,
                    // while `k = 1..5` sweep boldly outward into open sky.
                    float2 cur_pos = edge_origin + bearing * max(local_edge + hash_range(hs.z, -0.35, 0.05) * r0, 0.1 * r0);
                    // Sit cleanly in the lower fifth above the LCL so `base_spread` doesn't erase them.
                    float cur_lift = hash_range(hs.w, 0.04, 0.20) * depth;

                    // Sweep genuinely OUTWARD + gently along coherent mesoscale flow into open sky.
                    float2 perp = float2(-bearing.y, bearing.x);
                    float2 tan_dir = (dot(perp, wisp_flow) >= 0.0) ? perp : -perp;
                    float2 sweep_dir = normalize(0.75 * bearing + 0.35 * tan_dir + 0.55 * wisp_flow);
                    float heading = atan2(sweep_dir.y, sweep_dir.x) + hash_range(hs2.x, -0.32, 0.32);
                    float curve = hash_range(hs2.w, -0.26, 0.26);
                    float y_curl = hash_range(hs2.y, -0.08, 0.22);
                    float branch_sign = (hash_unit(hs2.z) < 0.5) ? 1.0 : -1.0;

                    float cur_r = r0;
                    float2 branch_pos = cur_pos;
                    float branch_r = r0;
                    float branch_head = heading;
                    float branch_lift = cur_lift;

                    for (uint k = 0; k < 6u; k++)
                    {
                        uint4 ht = pcg4d(uint4(s * 8u + k, seed, 72, 0));
                        if (k == 4u)
                        {
                            // Fork a 2-sphere tattered secondary strand off mid-plume for 2D wispy width.
                            cur_pos = branch_pos;
                            cur_r = branch_r;
                            heading = branch_head + branch_sign * hash_range(ht.x, 0.48, 0.92);
                            cur_lift = branch_lift + hash_range(ht.w, -0.22, 0.26) * branch_r;
                        }
                        if (k > 0u)
                        {
                            float next_r = cur_r * (k >= 4u ? hash_range(ht.x, 0.72, 0.90) : hash_range(ht.x, 0.80, 0.94));
                            float step_d = (k >= 4u ? hash_range(ht.y, 0.62, 0.76) : hash_range(ht.y, 0.66, 0.80)) * (cur_r + next_r);
                            heading += (k >= 4u ? 0.5 * curve : curve) + hash_range(ht.z, -0.20, 0.20);
                            cur_pos += step_d * float2(cos(heading), sin(heading));
                            cur_lift += y_curl * next_r;
                            cur_r = next_r;
                            if (k == 1u)
                            {
                                branch_pos = cur_pos;
                                branch_r = cur_r;
                                branch_head = heading;
                                branch_lift = cur_lift;
                            }
                        }
                        float t_along = (k <= 3u) ? float(k) / 3.0 : float(k - 2u) / 3.0;
                        float cy = max(cur_lift + lerp(0.55, 0.68, t_along) * cur_r, 0.35 * cur_r);
                        float age_k = clamp(lerp(0.32, 0.84, pow(t_along, 0.95)) + hash_range(ht.w, -0.04, 0.04), 0.28, 0.92);
                        float mix_k = bench.cumulus_fractus.w * lerp(1.65, 0.70, t_along);
                        float unit_k = unit_f * lerp(1.00, 1.25, t_along) * cur_r;
                        uint slot = slot_base + k;
                        grown[slot] = float4(cur_pos.x, cy, cur_pos.y, cur_r);
                        cloud_parents_target[first + slot] = NO_PARENT;
                        sphere_parts_target[first + slot] = float4(mix_k, smoothing_f * cur_r, unit_k, SPHERE_BASE);
                        sphere_towers_target[first + slot] = float4(0.0, 0.0, age_k, 0.0);
                    }
                }
                else
                {
                    // Tier B (rim scud, 3 spheres) or Tier C (detached outer fractus streak, 4 spheres).
                    uint sub_i = is_scud ? (s - plume_count) : (s - plume_count - scud_count);
                    uint sub_n = is_scud ? max(scud_count, 1u) : max(outer_count, 1u);
                    float turn = (float(sub_i) + 0.15 + 0.70 * hash_unit(hs.x)) * (2.0 * PI / float(sub_n)) + (is_scud ? base_flow_ang + PI : 0.0);
                    float2 bearing = normalize(float2(cos(turn), sin(turn)) + (is_outer ? drawn_out : 0.20 * drawn_out));
                    float local_edge = fp.edge_along(edge_origin, bearing);
                    float radius = frac_r * (is_outer ? hash_range(hs.y, 0.34, 0.72) : hash_range(hs.y, 0.26, 0.52));
                    float lift;
                    float2 middle;
                    float heading;
                    if (is_scud)
                    {
                        float rim_off = hash_range(hs.z, 0.05, 0.80) * radius;
                        middle = edge_origin + bearing * max(local_edge + rim_off, 0.1 * radius);
                        lift = hash_range(hs.w, -0.04, 0.06) * depth;
                        float tan_ang = atan2(bearing.y, bearing.x) + 0.5 * PI;
                        heading = tan_ang + hash_range(hs2.x, -0.55, 0.55);
                    }
                    else
                    {
                        float gap_u = pow(hash_unit(hs.z), 1.35);
                        middle = edge_origin + bearing * (local_edge + radius * 1.15 + (bench.cumulus_fractus.y / scale) * gap_u);
                        lift = lerp(bench.cumulus_shreds.x * 0.75, 0.85, torn / (1.0 + torn)) * depth * hash_unit(hs.w);
                        heading = base_flow_ang + hash_range(hs2.x, -0.85, 0.85);
                    }

                    float mid_y = max(lift + ROW_HEIGHT * radius, 0.22 * radius);
                    float mid_age = is_outer ? hash_range(hs2.z, 0.44, 0.78) : hash_range(hs2.z, 0.56, 0.86);
                    float mid_mix = bench.cumulus_fractus.w * (is_outer ? pow(bench.cumulus_shreds.y, hash_unit(hs2.y)) : lerp(0.45, 1.05, hash_unit(hs2.y)));
                    grown[slot_base] = float4(middle.x, mid_y, middle.y, radius);
                    cloud_parents_target[first + slot_base] = NO_PARENT;
                    sphere_parts_target[first + slot_base] = float4(mid_mix, smoothing_f * radius, unit_f * radius, SPHERE_BASE);
                    sphere_towers_target[first + slot_base] = float4(0.0, 0.0, mid_age, 0.0);

                    float2 tail_at[2] = { middle, middle };
                    float tail_r[2] = { radius, radius };
                    for (uint k = 1; k < want_n; k++)
                    {
                        uint side = (k - 1) & 1u;
                        uint4 ht = pcg4d(uint4(s * 8u + k, seed, 72, 0));
                        float tr = tail_r[side] * hash_range(ht.x, 0.56, 0.90);
                        float way = heading + (side == 1 ? PI : 0.0) + hash_range(ht.y, -0.45, 0.45);
                        tail_at[side] += min(bench.cumulus_shreds.z, 0.72) * (tail_r[side] + tr) * float2(cos(way), sin(way));
                        tail_r[side] = tr;
                        uint slot = slot_base + k;
                        float ty = max(lift + ROW_HEIGHT * tr + hash_range(ht.w, -0.15, 0.18) * tr, 0.20 * tr);
                        float tail_age = is_outer ? hash_range(ht.z, 0.70, 0.96) : hash_range(ht.z, 0.76, 0.97);
                        grown[slot] = float4(tail_at[side].x, ty, tail_at[side].y, tr);
                        cloud_parents_target[first + slot] = NO_PARENT;
                        sphere_parts_target[first + slot] = float4(bench.cumulus_fractus.w * 0.70, smoothing_f * tr, unit_f * 1.15 * tr, SPHERE_BASE);
                        sphere_towers_target[first + slot] = float4(0.0, 0.0, tail_age, 0.0);
                    }
                }
            }
            count = min(count + added, full_limit);
        }
    }

    // The shear carries all that stands over the base down it, as it carried the air
    // that rose there: across by half its slope per rise for each length risen, and by
    // all of it for each length a spent part's age has let it lie, no farther than up.
    float2 per_rise = sheared / updraft_speed(w_ref * scale);
    float steepening = length(per_rise);
    if (steepening > 0.0)
    {
        GroupMemoryBarrierWithWaveSync();
        for (uint k = lane; k < count; k += GROW_THREADS)
        {
            float4 sphere = grown[k];
            float rise = max(sphere.y, 0.0);
            float4 tower_data = sphere_towers_target[first + k];
            float lain = steepening * tower_data.z * depth;
            sphere.xz += rise * min(0.5 * steepening * rise + lain, 1.0) * per_rise / steepening;
            grown[k] = sphere;
            // What has lain in the shear past its own radius has left the updraft, and
            // is as old as any.
            if (sphere_parts_target[first + k].w == SPHERE_TOWER)
                sphere_towers_target[first + k].z = lerp(tower_data.z, 1.0, saturate(rise * lain / sphere.w - 1.0));
        }
        GroupMemoryBarrierWithWaveSync();
    }
    return count;
}


// Constructive parallel growth for non-cumulus skies (`recipe` and `varied`),
// also eliminating all 96-probe loops and rejection sampling.
uint grow_recipe_or_varied(uint lane, uint first, CloudRecord record, uint limit, bool varied)
{
    uint seed = record.seed.x;
    uint count = 0;

    // 1. Place base rows (staggered lattice along each row, parallel across lanes).
    uint rows = varied ? (1u + (pcg4d(uint4(0, seed, 80, 0)).x % VARIED_ROWS_MAX)) : ROWS;
    float half_length = varied ? ROW_HALF_LENGTH * hash_range(pcg4d(uint4(0, seed, 80, 0)).y, 0.45, 1.15) : ROW_HALF_LENGTH;
    float dx = 0.5 * (ROW_STEPS.x + ROW_STEPS.y) * VARIED_ROW_RADIUS;
    uint cols = max(1u, uint(ceil(2.0 * half_length / dx)));
    uint total_row_cells = rows * cols;

    for (uint start = 0; start < total_row_cells && count < limit; start += GROW_THREADS)
    {
        uint idx = start + lane;
        bool valid = false;
        float4 sphere = 0.0;
        if (idx < total_row_cells)
        {
            uint r = idx / cols;
            uint c = idx % cols;
            float x = -half_length + ROW_STAGGER * float(r) + (float(c) + 0.5) * dx;
            if (x < half_length)
            {
                uint4 h = pcg4d(uint4(idx, seed, 81, 0));
                float radius = hash_range(h.x, ROW_RADII.x, ROW_RADII.y);
                float y = ROW_HEIGHT * radius + hash_range(h.y, -ROW_DIP, ROW_DIP);
                float z = ROW_APART * (float(r) - 0.5 * float(rows - 1)) + hash_range(h.z, -0.3, 0.3);
                sphere = float4(x + (hash_unit(h.w) - 0.5) * 0.25 * dx, y, z, radius);
                valid = true;
            }
        }
        uint slot = count + WavePrefixCountBits(valid);
        if (valid && slot < limit)
        {
            grown[slot] = sphere;
            cloud_parents_target[first + slot] = NO_PARENT;
            cap_axis[slot] = float4(0.0, 1.0, 0.0, 1.05);
        }
        count = min(count + WaveActiveCountBits(valid), limit);
    }
    uint row_count = count;

    // 2. Place towers.
    uint towers_first = count;
    if (varied)
    {
        float vigour = record.shape.y;
        uint4 hv = pcg4d(uint4(0, seed, 82, 0));
        uint wanted_t = min(uint((float(VARIED_TOWERS_MAX) * vigour + 0.5) * hash_range(hv.x, 0.0, 2.0)), VARIED_TOWERS_MAX);
        float lean_turn = hash_range(hv.y, 0.0, 2.0 * PI);
        float2 lean = float2(cos(lean_turn), sin(lean_turn));
        uint towers_cap = min(towers_first + VARIED_TOWERS_SPHERES_MAX, limit);
        if (lane == 0)
        {
            for (uint t = 0; t < wanted_t && count < towers_cap; t++)
            {
                uint4 ht = pcg4d(uint4(t, seed, 83, 0));
                float radius = hash_range(ht.x, VARIED_TOWER_RADII.x, VARIED_TOWER_RADII.y);
                float taper = hash_range(ht.y, 0.78, 0.92);
                float leaning = hash_range(ht.z, 0.0, 0.5);
                uint4 ht2 = pcg4d(uint4(t, seed, 84, 0));
                float3 at = float3(half_length * hash_range(ht2.x, -0.6, 0.6), TOWER_REST + radius, 0.5 * ROW_APART * float(rows - 1) * hash_range(ht2.y, -0.6, 0.6));
                uint spheres = 2u + (ht2.z % (2u + uint(float(VARIED_TOWER_SPHERES_MAX - 3) * vigour)));
                for (uint k = 0; k < spheres && count < towers_cap; k++)
                {
                    grown[count] = float4(at, radius);
                    cloud_parents_target[first + count] = NO_PARENT;
                    cap_axis[count] = (k + 1 == spheres || count + 1 == towers_cap) ? float4(0.0, 1.0, 0.0, 1.05) : float4(lean.x, 0.0, lean.y, -0.65);
                    count++;
                    at += radius * float3(leaning * lean.x, TOWER_RISE, leaning * lean.y);
                    radius *= taper;
                }
            }
        }
        count = WaveReadLaneFirst(count);
    }
    else
    {
        if (lane < TOWER_SPHERES && count + lane < limit)
        {
            uint slot = count + lane;
            grown[slot] = tower[lane];
            cloud_parents_target[first + slot] = NO_PARENT;
            cap_axis[slot] = (lane + 1 == TOWER_SPHERES) ? float4(0.0, 1.0, 0.0, 1.05) : float4(1.0, 0.0, 0.0, -0.65);
        }
        count = min(count + TOWER_SPHERES, limit);
    }
    uint2 towers = uint2(towers_first, count - towers_first);
    GroupMemoryBarrierWithWaveSync();

    // 3. Constructive 4-step lobes (rows lobes, tower lobes, small, tiny) in parallel.
    float wanted[GROW_STEPS];
    if (varied)
    {
        wanted[0] = float(row_count);
        wanted[1] = float(grow_steps[1].wanted / TOWER_SPHERES * towers.y);
        wanted[2] = (wanted[0] + wanted[1]) * float(grow_steps[2].wanted) / float(grow_steps[0].wanted + grow_steps[1].wanted);
        wanted[3] = wanted[2] * float(grow_steps[3].wanted) / float(grow_steps[2].wanted);
        float free_slots = float(limit - min(count, limit));
        float fit = min(free_slots / max(wanted[0] + wanted[1] + wanted[2] + wanted[3], 1.0), 1.0);
        for (uint k = 0; k < GROW_STEPS; k++)
            wanted[k] *= fit;
    }
    else
    {
        for (uint k = 0; k < GROW_STEPS; k++)
            wanted[k] = float(grow_steps[k].wanted);
    }

    uint step0_first = count;
    count = grow_lobe_generation(lane, first, seed, 0, uint2(0, row_count), count, min(count + uint(wanted[0]), limit), uint(wanted[0]), 1.0, grow_steps[0].radii, false, 2.0);
    count = grow_lobe_generation(lane, first, seed, 1, towers, count, min(count + uint(wanted[1]), limit), uint(wanted[1]), 1.0, grow_steps[1].radii, false, 2.5);
    uint step2_first = count;
    count = grow_lobe_generation(lane, first, seed, 2, uint2(step0_first, count - step0_first), count, min(count + uint(wanted[2]), limit), uint(wanted[2]), 1.0, grow_steps[2].radii, false, 3.0);
    count = grow_lobe_generation(lane, first, seed, 3, uint2(step2_first, count - step2_first), count, min(count + uint(wanted[3]), limit), uint(wanted[3]), 1.0, grow_steps[3].radii, false, 2.5);

    return count;
}

// 16-lane sub-warp min/max butterfly reduction (lanes 0..15 and 16..31 reduce independently).
float2 subwave16_minmax(float val, uint lane)
{
    float lo = val;
    float hi = val;
    [unroll]
    for (uint delta = 1; delta < 16; delta <<= 1)
    {
        lo = min(lo, WaveReadLaneAt(lo, lane ^ delta));
        hi = max(hi, WaveReadLaneAt(hi, lane ^ delta));
    }
    return float2(lo, hi);
}

// Measures two spheres per 32-lane warp simultaneously (16 Fibonacci probes each) using
// hoisted cloud-constant `rest_unit` / `wisp_unit` and LDS-staged part metadata.
float2 sphere_band_16(CloudRecord cloud, float4 sphere, float part_unit, float reach, bool is_base, bool is_tower, float2 rest_unit, float wisp_unit, uint lane)
{
    if (cloud.seed.z == 0)
        return float2(0.0, reach);
    float deep = billow_deepening(part_unit);
    float shift = billow_shift(0, cloud.seed.x, (cloud.to_recipe(sphere.xyz) * cloud.place.w + sphere.w * fibonacci_direction(lane & 15u, 16u)) / part_unit, UNHELD, billow_scales.stretch.w, 0.0, deep).w;
    float2 shifted = subwave16_minmax(shift, lane);
    float2 rest = deep * rest_unit;
    float2 band = part_unit * float2(shifted.x - rest.x, shifted.y + rest.y);
    float wisp = is_base ? part_unit * deep * wisp_unit : 0.0;
    float unleaned = is_tower ? billow_scales.stretch.w * part_unit * deep * wisp_unit : 0.0;
    return float2(min(band.x - unleaned, -wisp), max(band.y, wisp) + reach);
}

[shader("compute")]
[numthreads(GROW_THREADS, 1, 1)]
[require(spvGroupNonUniform, spvGroupNonUniformVote, spvGroupNonUniformArithmetic, spvGroupNonUniformBallot, spvGroupNonUniformShuffle)]
void grow(uint3 group: SV_GroupID, uint lane: SV_GroupIndex)
{
    if (group.x == 0 && lane == 0 && pool.grow.w > 0)
        cloud_grows_target[pool.grow.w] = 0;
    if (group.x >= pool.counts.x || cloud_grows_target[group.x] == 0)
        return;
    CloudRecord record = cloud_records[group.x];
    uint first = CLOUD_SPHERES_MAX * group.x;
    bool cumulus = sky_cumulus();
    float depth_fineness = cumulus ? min(cumulus_fineness() / max(record.shape.x, 0.35), float(COARSE_SPHERE_BASE) / float(CUMULUS_SPHERES)) : 1.0;
    uint full_limit = min(record.seed.y, cumulus ? uint(COARSE_SPHERE_BASE) : RECIPE_SPHERES_MAX);

    // Fast path for empty sky tiles: downstream readers guard on `cloud_sizes[cloud]`,
    // so zeroing 10 KB of unused sphere/parent slots is unnecessary.
    if (full_limit == 0)
    {
        if (lane == 0)
        {
            cloud_sizes_target[group.x] = 0;
            cloud_boxes_target[group.x] = float4(record.place.xyz, 0.0);
        }
        return;
    }

    uint cloud_end = 0;
    uint base_end = 0;
    uint ribbon_budget = 0;
    uint count = 0;
    if (cumulus && (record.seed.w & FRACTUS_PATCH) != 0)
    {
        grow_fractus_patch(lane, group.x, record, full_limit);
        return;
    }
    if (cumulus)
        count = cumulus_canopy_mode()
            ? grow_cumulus_canopy(lane, first, record, full_limit, cloud_end, base_end)
            : grow_cumulus(lane, first, record, full_limit, cloud_end, base_end, ribbon_budget);
    else
    {
        count = grow_recipe_or_varied(lane, first, record, full_limit, record.shape.x != 0.0);
        cloud_end = count;
        base_end = count;
    }

    // Lane-0 in-place fixups on groupshared `grown[]` (LOD fade, optional cloud parting).
    GroupMemoryBarrierWithWaveSync();
    if (lane == 0)
    {
        if (count == full_limit && count > 0)
            grown[count - 1].w *= record.turn.w;
        if (record.turn.z > 0.0)
            part_cluster(first, count, record.turn.z);
    }
    GroupMemoryBarrierWithWaveSync();
    count = WaveReadLaneFirst(count);

    // Parallel transform from recipe frame (`groupshared grown[]`) to bench frame
    // + AABB reduction + LDS staging of `(wisp_attrs, part_unit, encoded_reach)` for `sphere_band_16`.
    float3 low = FLOAT_MAX;
    float3 high = -FLOAT_MAX;
    float cloud_stage = cumulus ? record.lifecycle() : 0.5;
    for (uint k = lane; k < count; k += GROW_THREADS)
    {
        float4 sphere = grown[k];
        float3 turned = float3(record.turn.x * sphere.x + record.turn.y * sphere.z, sphere.y, record.turn.x * sphere.z - record.turn.y * sphere.x);
        float4 placed = float4(record.place.xyz + record.place.w * turned, record.place.w * sphere.w);
        cloud_spheres_target[first + k] = placed;
        grown[k] = placed;
        if (k < cloud_end)
        {
            low = min(low, placed.xyz - placed.w);
            high = max(high, placed.xyz + placed.w);
        }
        float4 part = cumulus ? sphere_parts_target[first + k] : float4(0.0, 0.0, record.place.w, 0.0);
        bool is_base = cumulus && part.w == SPHERE_BASE;
        bool is_tower = cumulus && part.w == SPHERE_TOWER;
        float reach = cumulus ? part_reach(part) : 0.0;
        float encoded_reach = is_base ? (-1.0 - reach) : reach;
        float4 tower_data = cumulus ? sphere_towers_target[first + k] : float4(0.0);
        // Reuse the coarse-sort scratch until decay has selected its roots.
        if (ribbon_budget > 0)
            scratch_buckets[k] = asuint(tower_data.z);
        float wisp_stage = is_tower ? (cumulus_canopy_mode() ? tower_data.z : saturate(tower_data.z * 0.72 - 0.08)) : cloud_stage;
        // Tag Layer 7 base-wisp plumes/fractus AND macro wispy lower-apron patches (`k >= base_end && is_base`)
        // as `WISP_SCORE_SHRED` so they receive pure fluid wispy displacement and curl-warped strands.
        bool is_wisp_sphere = cumulus && ((k >= cloud_end) || (k >= base_end && is_base));
        float2 wisp_attrs = is_wisp_sphere ? float2(WISP_SCORE_SHRED, 0.0) : sphere_wisp_attrs(sphere.xyz, k, record.seed.x, is_tower, wisp_stage);
        cap_axis[k] = float4(wisp_attrs, part.z, encoded_reach);
        if (is_tower)
        {
            sphere_towers_target[first + k] = float4(record.place.y + record.place.w * tower_data.x, 1.0 / max(record.place.w * (tower_data.y - tower_data.x), 1e-5), tower_data.zw);
        }
    }
    low = WaveActiveMin(low);
    high = WaveActiveMax(high);
    GroupMemoryBarrierWithWaveSync();

    // Keep ribbons out of the sphere band measurements and coarse proxy grid.
    uint attached = 0;
    float3 ribbon_low = FLOAT_MAX;
    float3 ribbon_high = -FLOAT_MAX;
    if (ribbon_budget > 0 && count < full_limit && cloud_end > 0)
    {
        attached = grow_decay(lane, group.x, record, base_end, cloud_end, first + count,
            min(ribbon_budget, full_limit - count), ribbon_low, ribbon_high);
        GroupMemoryBarrierWithWaveSync();
    }

    // Measure 2 spheres per warp simultaneously (16 Fibonacci probes each), staging bands
    // in `cap_axis[k].zw` and flushing all `count` bands in coalesced 32-lane stores.
    float2 rest_unit = billow_reach(1, record.seed.z, billow_scales.stretch.w, 1.0);
    float wisp_unit = wisp_reach(0, record.seed.z, 1.0);
    uint half_id = lane >> 4;
    bool half_leader = (lane & 15u) == 0;
    for (uint base = 0; base < count; base += 2)
    {
        uint k = min(base + half_id, count - 1);
        float4 meta = cap_axis[k];
        bool is_base = meta.w < 0.0;
        float reach = is_base ? (-meta.w - 1.0) : meta.w;
        float2 band = sphere_band_16(record, grown[k], meta.z, reach, is_base, cumulus && !is_base, rest_unit, wisp_unit, lane);
        if (half_leader && base + half_id < count)
            cap_axis[base + half_id].zw = band;
    }
    GroupMemoryBarrierWithWaveSync();
    for (uint k = lane; k < count; k += GROW_THREADS)
        sphere_bands_target[first + k] = float4(cap_axis[k].zw, cap_axis[k].xy);

    // Build up to 64 tight coarse proxy spheres in slots [COARSE_SPHERE_BASE..CLOUD_SPHERES_MAX)
    // for far coarse brick cascades (cascades >= 4, voxel >= 128 m, 32+ km away) using a
    // 64-bucket LDS counting sort (~40 iterations/lane instead of 1,792).
    uint coarse_count = 0;
    if (cumulus && cloud_end > 0)
    {
        if (cloud_end <= COARSE_SPHERES_MAX)
        {
            // Small cloud: copy fine spheres 1:1 into the coarse proxy range.
            coarse_count = cloud_end;
            for (uint k = lane; k < coarse_count; k += GROW_THREADS)
            {
                uint src = first + k;
                uint dst = first + COARSE_SPHERE_BASE + k;
                cloud_spheres_target[dst] = grown[k];
                cloud_parents_target[dst] = NO_PARENT;
                sphere_parts_target[dst] = sphere_parts_target[src];
                sphere_towers_target[dst] = sphere_towers_target[src];
                sphere_bands_target[dst] = float4(cap_axis[k].zw, cap_axis[k].xy);
            }
        }
        else
        {
            // Aspect-adaptive 64-cell grid over the cloud's bench AABB so cells stay roughly
            // cubic and preserve irregular footprints & turret relief.
            float3 ext = max(high - low, float3(1e-4));
            uint3 grid = (ext.y > 0.65 * max(ext.x, ext.z)) ? uint3(4, 4, 4)
                       : (ext.x >= ext.z) ? uint3(8, 2, 4) : uint3(4, 2, 8);
            float3 inv_ext = float3(grid) / ext;

            scratch_counts[lane] = 0;
            scratch_counts[lane + 32] = 0;
            GroupMemoryBarrierWithWaveSync();

            // Bucket Pass 1: classify each fine sphere into 0..63 and count per cell.
            for (uint k = lane; k < cloud_end; k += GROW_THREADS)
            {
                float4 s = grown[k];
                uint3 cc = min(uint3(max(floor((s.xyz - low) * inv_ext), 0.0)), grid - 1);
                uint cid = (cc.y * grid.z + cc.z) * grid.x + cc.x;
                cap_axis[k].z = asfloat(cid);
                InterlockedAdd(scratch_counts[cid], 1);
            }
            GroupMemoryBarrierWithWaveSync();

            // Prefix sum over the 64 cell counts.
            uint c0 = scratch_counts[lane];
            uint p0 = WavePrefixSum(c0);
            uint total0 = WaveActiveSum(c0);
            scratch_starts[lane] = p0;
            scratch_counts[lane] = p0;

            uint c1 = scratch_counts[lane + 32];
            uint p1 = total0 + WavePrefixSum(c1);
            scratch_starts[lane + 32] = p1;
            scratch_counts[lane + 32] = p1;
            GroupMemoryBarrierWithWaveSync();

            // Bucket Pass 2: scatter fine sphere indices into contiguous per-cell ranges.
            for (uint k = lane; k < cloud_end; k += GROW_THREADS)
            {
                uint cid = asuint(cap_axis[k].z);
                uint pos;
                InterlockedAdd(scratch_counts[cid], 1, pos);
                scratch_buckets[pos] = k;
            }
            GroupMemoryBarrierWithWaveSync();

            // Bucket Pass 3: each cell loops ONLY over its own ~7 spheres.
            for (uint pass = 0; pass < 2; pass++)
            {
                uint cell_id = pass * GROW_THREADS + lane;
                uint b_start = scratch_starts[cell_id];
                uint b_end = scratch_counts[cell_id];
                uint member_count = b_end - b_start;

                float3 sum_p = 0.0;
                float sum_w = 0.0;
                float sum_r = 0.0;
                float3 min_b = FLOAT_MAX;
                float3 max_b = -FLOAT_MAX;
                float max_r = 0.0;
                float sum_mix = 0.0;
                float sum_unit = 0.0;
                float sum_age = 0.0;
                float base_w = 0.0;
                float sum_wisp = 0.0;
                float wisp_w = 0.0;
                float best_tower_top = -FLOAT_MAX;
                uint best_tower_idx = ~0u;

                for (uint bi = b_start; bi < b_end; bi++)
                {
                    uint k = scratch_buckets[bi];
                    float4 s = grown[k];
                    float w = s.w * s.w * s.w;
                    sum_p += w * s.xyz;
                    sum_w += w;
                    sum_r += w * s.w;
                    min_b = min(min_b, s.xyz - s.w);
                    max_b = max(max_b, s.xyz + s.w);
                    max_r = max(max_r, s.w);
                    float4 pt = sphere_parts_target[first + k];
                    sum_mix += w * pt.x;
                    sum_unit += w * pt.z;
                    sum_age += w * sphere_towers_target[first + k].z;
                    if (pt.w == SPHERE_BASE)
                        base_w += w;
                    else
                    {
                        float ws = cap_axis[k].x;
                        if (ws >= 0.0)
                        {
                            sum_wisp += w * ws;
                            wisp_w += w;
                        }
                        if (s.y + s.w > best_tower_top)
                        {
                            best_tower_top = s.y + s.w;
                            best_tower_idx = k;
                        }
                    }
                }

                bool occupied = member_count > 0 && sum_w > 0.0;
                float3 c = occupied ? (sum_p / sum_w) : float3(0.0);
                float sum_d2 = 0.0;
                float r_cover = max_r;
                if (member_count > 1)
                {
                    for (uint bi = b_start; bi < b_end; bi++)
                    {
                        uint k = scratch_buckets[bi];
                        float4 s = grown[k];
                        float w = s.w * s.w * s.w;
                        float3 d = s.xyz - c;
                        sum_d2 += w * dot(d, d);
                        r_cover = max(r_cover, length(d) + s.w);
                    }
                }

                float r = max_r;
                float4 c_part = float4(0.0);
                float2 c_wisp = float2(-1.0, 0.0);
                float4 c_tower = float4(0.0);
                float c_enc_reach = 0.0;
                if (occupied)
                {
                    float mean_r = sum_r / sum_w;
                    float rms_d = sqrt(sum_d2 / sum_w);
                    float3 half_ext = 0.5 * (max_b - min_b);
                    // Tight volume-faithful radius from RMS spread + mean radius (never fills
                    // the whole bounding-box diagonal), clamped by cell thickness so thin
                    // shelves and multi-turret tops don't puff into meatballs.
                    float r_spread = rms_d + 0.78 * mean_r;
                    float r_thick = max(max(half_ext.y, min(half_ext.x, half_ext.z)) * 1.15, max_r);
                    r = (member_count == 1) ? max_r : clamp(r_spread, max_r, min(r_cover, r_thick));
                    // Keep proxy sphere inside the cell's vertical envelope [min_b.y, max_b.y].
                    if (c.y + r > max_b.y)
                        c.y = max_b.y - r;
                    if (c.y - r < min_b.y)
                        c.y = 0.5 * (min_b.y + max_b.y);
                    bool is_base = base_w > 0.5 * sum_w;
                    float mixing = sum_mix / sum_w;
                    float unit = sum_unit / sum_w;
                    float blend = is_base ? pool.droplets.z * r : 0.0;
                    c_part = float4(mixing, blend, unit, is_base ? SPHERE_BASE : SPHERE_TOWER);
                    float c_reach = part_reach(c_part);
                    c_enc_reach = is_base ? (-1.0 - c_reach) : c_reach;
                    c_wisp = is_base ? float2(-1.0, 0.0) : float2(wisp_w > 0.0 ? sum_wisp / wisp_w : -1.0, 0.5);
                    if (!is_base && best_tower_idx != ~0u)
                        c_tower = sphere_towers_target[first + best_tower_idx];
                    c_tower.z = sum_age / sum_w;
                }

                uint pass_count = WaveActiveCountBits(occupied);
                uint pass_prefix = WavePrefixCountBits(occupied);
                if (occupied)
                {
                    uint c_slot = COARSE_SPHERE_BASE + coarse_count + pass_prefix;
                    uint dst = first + c_slot;
                    grown[c_slot] = float4(c, r);
                    cap_axis[c_slot] = float4(c_wisp, c_part.z, c_enc_reach);
                    cloud_spheres_target[dst] = float4(c, r);
                    cloud_parents_target[dst] = NO_PARENT;
                    sphere_parts_target[dst] = c_part;
                    sphere_towers_target[dst] = c_tower;
                }
                coarse_count += pass_count;
            }
            GroupMemoryBarrierWithWaveSync();
            for (uint base = 0; base < coarse_count; base += 2)
            {
                uint c_slot = COARSE_SPHERE_BASE + min(base + half_id, coarse_count - 1);
                float4 meta = cap_axis[c_slot];
                bool is_base = meta.w < 0.0;
                float reach = is_base ? (-meta.w - 1.0) : meta.w;
                float2 band = sphere_band_16(record, grown[c_slot], meta.z, reach, is_base, !is_base, rest_unit, wisp_unit, lane);
                if (half_leader && base + half_id < coarse_count)
                    cap_axis[COARSE_SPHERE_BASE + base + half_id].zw = band;
            }
            GroupMemoryBarrierWithWaveSync();
            for (uint k = lane; k < coarse_count; k += GROW_THREADS)
            {
                uint c_slot = COARSE_SPHERE_BASE + k;
                sphere_bands_target[first + c_slot] = float4(cap_axis[c_slot].zw, cap_axis[c_slot].xy);
            }
        }
    }

    if (lane != 0)
        return;
    low = min(low, ribbon_low);
    high = max(high, ribbon_high);
    cloud_sizes_target[group.x] = (count + attached) | (coarse_count << 16);
    cloud_boxes_target[group.x] = count > 0 ? float4(0.5 * (low + high), 0.5 * distance(low, high)) : float4(record.place.xyz, 0.0);
}

// The bubbles view's colours: the sky, a footprint with no column over its base, the
// lowest and the tallest columns, a thermal's edge, a bubble's and the tallest bubble's.
static const float3 BUBBLE_MAP_COLOURS[7] = {
    float3(0.02, 0.03, 0.05), float3(0.1, 0.14, 0.22), float3(0.12, 0.3, 0.55), float3(1.0, 1.0, 1.0),
    float3(1.0, 0.45, 0.05), float3(0.0, 0.0, 0.0), float3(0.9, 0.05, 0.05),
};
// How far over the cloud's half extents the bubbles view reaches, and its lines' half
// width in pixels.
static const float BUBBLE_MAP_MARGIN = 1.25;
static const float BUBBLE_MAP_LINE = 1.0;

// The top of a cumulus of seed `bench.samples.z` from above, the recipe's x to the
// right: how tall its columns stand, darker to lighter, over the footprint that has
// none; its thermals' edges and its bubbles'. It is a mediocris of the middle depth
// its class draws for its width, unsheared, its columns spaced as its budget of
// spheres spaces them.
[shader("compute")]
[numthreads(MODE_GROUP_SIZE, MODE_GROUP_SIZE, 1)]
void bubbles_main(uint3 thread: SV_DispatchThreadID, uint local_idx: SV_GroupIndex)
{
    if (cumulus_canopy_mode())
    {
        uint2 size = frame.frame.yz;
        uint seed = bench.samples.z;
        float length_ratio = hash_range(pcg4d(uint4(0, seed, 8, 0)).x, pool.footprint.x, max(bench.cumulus_updrafts.w, pool.footprint.x));
        float2 extent = RECIPE_HALF_WIDTH * float2(length_ratio, 1.0);
        Footprint fp = build_footprint_canopy(seed, extent);

        float area = 0.0;
        float w_sum = 0.0;
        for (uint k = 0; k < fp.count; k++)
        {
            float a = PI * fp.thermals[k].z * fp.thermals[k].w;
            area += a;
            w_sum += a * min(fp.thermals[k].z, fp.thermals[k].w);
        }
        float w_ref = w_sum / max(area, 1e-4);
        float foot_area = min(area * 0.72, 3.2 * extent.x * extent.y);
        float2 per_width = pool.classes[3 + 1].xy;
        float depth = 2.0 * RECIPE_HALF_WIDTH * bench.cumulus_girths.w * 0.5 * ((1.0 - bench.cumulus_domes.z) * per_width.x + per_width.y);
        float base_top = BASE_STANDS * depth;
        float span = depth - base_top;
        float core_r0 = min(fp.thermals[0].z, fp.thermals[0].w);
        float min_bubble_r = max(0.28 * core_r0, 0.34);
        float spacing = min_bubble_r;
        if (local_idx == 0)
            fp.build_shared_bubbles(seed, min_bubble_r, span);
        GroupMemoryBarrierWithGroupSync();
        if (any(thread.xy >= size))
            return;

        float aspect = float(size.x) / float(size.y);
        float half_height = BUBBLE_MAP_MARGIN * max(extent.x / aspect, extent.y);
        float pixel = 2.0 * half_height / float(size.y);
        float2 p = (float2(thread.xy) + 0.5 - 0.5 * float2(size)) * float2(pixel, -pixel);

        uint owner;
        float dome_val;
        float env_h = fp.envelope(p, 0.0, owner, dome_val);
        float3 colour = BUBBLE_MAP_COLOURS[0];
        float2 outline = float2(FLOAT_MAX, 0.0);
        if (env_h > 0.0)
        {
            float stood = fp.eval_shared_canopy(p, env_h, seed, outline);
            colour = (stood > 0.05 && span * stood > 0.18 * spacing) ? lerp(BUBBLE_MAP_COLOURS[2], BUBBLE_MAP_COLOURS[3], saturate(stood)) : BUBBLE_MAP_COLOURS[1];
        }
        float line = BUBBLE_MAP_LINE * pixel;
        for (uint k = 0; k < fp.count; k++)
        {
            float4 thermal = fp.thermals[k];
            if (abs(length((p - thermal.xy) / thermal.zw) - 1.0) * min(thermal.z, thermal.w) < line)
                colour = BUBBLE_MAP_COLOURS[4];
        }
        if (env_h > 0.0 && outline.x < line)
            colour = BUBBLE_MAP_COLOURS[outline.y != 0.0 ? 6 : 5];
        accum[thread.xy] = float4(colour * exp2(-(bench.exposure.x + ORIGINAL_ESTIMATOR_STOPS)) * float(frame.frame.x + 1), 1.0);
        return;
    }
    uint2 size = frame.frame.yz;
    uint seed = bench.samples.z;
    float2 extent = RECIPE_HALF_WIDTH * 1.12;
    Footprint fp = build_footprint(seed, extent, false);

    float area = 0.0;
    float w_sum = 0.0;
    for (uint k = 0; k < fp.count; k++)
    {
        float a = PI * fp.thermals[k].z * fp.thermals[k].w;
        area += a;
        w_sum += a * min(fp.thermals[k].z, fp.thermals[k].w);
    }
    float w_ref = w_sum / max(area, 1e-4);
    float2 per_width = pool.classes[3 + 1].xy;
    float depth = 2.0 * RECIPE_HALF_WIDTH * bench.cumulus_girths.w * 0.5 * ((1.0 - bench.cumulus_domes.z) * per_width.x + per_width.y);
    uint kind = 1u;
    uint regime = choose_cumulus_regime(seed, kind);
    uint base_style = choose_base_style(seed, kind);
    uint n_pulses = choose_pulse_count(seed, kind, regime);
    float evolve_s = pool.drift.z;
    if (local_idx == 0u)
    {
        pulse_count = n_pulses;
        base_root_count = fp.count;
    }
    if (local_idx < n_pulses)
    {
        ThermalPulseMeta m = plan_thermal_pulse(local_idx, n_pulses, seed, kind, regime, base_style, fp, w_ref, extent, depth, 0.45, evolve_s, 0.5, float2(0.0), 1.0);
        float4 head_out, base_disc_out;
        run_thermal_pulse(false, 0u, 0u, seed, kind, regime, local_idx, m, fp, depth, float4(0.0), 1.0, fp.thermals[0].xy, head_out, base_disc_out);
        pulse_roots[local_idx] = float4(m.root_xz, m.r0, m.tau_p);
        pulse_heads[local_idx] = head_out;
        base_discs[local_idx] = base_disc_out;
    }
    GroupMemoryBarrierWithGroupSync();
    if (any(thread.xy >= size))
        return;

    float aspect = float(size.x) / float(size.y);
    float half_height = BUBBLE_MAP_MARGIN * max(extent.x / aspect, extent.y);
    float pixel = 2.0 * half_height / float(size.y);
    float2 p = (float2(thread.xy) + 0.5 - 0.5 * float2(size)) * float2(pixel, -pixel);

    uint owner;
    float dome_val;
    float env_h = fp.envelope(p, 0.0, owner, dome_val);
    float top_h = 0.0;
    float outline_d = FLOAT_MAX;
    bool outline_primary = false;
    uint p_cnt = pulse_count;
    for (uint i = 0u; i < p_cnt; i++)
    {
        float4 bd = base_discs[i];
        float db = distance(p, bd.xy);
        if (db < bd.z)
            top_h = max(top_h, 0.14 * depth * sqrt(saturate(1.0 - (db * db) / max(bd.z * bd.z, 1e-4))));
        float4 hd = pulse_heads[i];
        float dh = distance(p, hd.xz);
        if (dh < hd.w)
            top_h = max(top_h, hd.y + sqrt(max(hd.w * hd.w - dh * dh, 0.0)));
        float edge_d = abs(dh - hd.w);
        if (edge_d < outline_d)
        {
            outline_d = edge_d;
            outline_primary = (i < fp.count);
        }
    }
    float3 colour = top_h > 0.0
        ? lerp(BUBBLE_MAP_COLOURS[2], BUBBLE_MAP_COLOURS[3], saturate(top_h / max(depth, 1e-4)))
        : (env_h > 0.0 ? BUBBLE_MAP_COLOURS[1] : BUBBLE_MAP_COLOURS[0]);
    float line = BUBBLE_MAP_LINE * pixel;
    for (uint k = 0; k < fp.count; k++)
    {
        float4 thermal = fp.thermals[k];
        if (abs(length((p - thermal.xy) / thermal.zw) - 1.0) * min(thermal.z, thermal.w) < line)
            colour = BUBBLE_MAP_COLOURS[4];
    }
    if (outline_d < line)
        colour = BUBBLE_MAP_COLOURS[outline_primary ? 6 : 5];
    accum[thread.xy] = float4(colour * exp2(-(bench.exposure.x + ORIGINAL_ESTIMATOR_STOPS)) * float(frame.frame.x + 1), 1.0);
}
