// Makes the clouds' spheres (src/render/clouds/Spheres.zig, clouds/sphere_pool.slang):
// `place_clouds` writes the records of a sky of clouds, where the host has not placed
// them, and marks those that grow anew this frame, and `grow` grows the marked clouds'
// spheres and finds how far each one's billows move its surface.
//
// `grow` runs one wave of 32 threads to a cloud, from its seed alone, with no
// rejection loops and no surface-probe overlap checks:
// - Base spheres lie on a jittered staggered lattice inside the merged thermal
//   footprint (provably separated per lattice cell), then undulate in parallel.
// - Body updraft columns lie on a randomly rotated, bounded-jitter hexagonal lattice
//   over the merged thermals, so every pair of column axes is provably separated by
//   at least (1 - 2 * HEX_JITTER) * spacing without scanning existing spheres. Each
//   column sphere is analytically tagged with its outward dome cap axis (or buried).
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

RWStructuredBuffer<CloudRecord> cloud_records_target;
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

static const uint NO_GROUP = 0xffffffff;
// 3 less the root of 5: the golden angle over pi.
static const float GOLDEN_TURN = 0.7639320225002103;
// Max radial jitter of a hex-lattice pulse centre, as a share of lattice spacing S.
// Provable pairwise separation between any two pulse axes: >= (1 - 2 * HEX_JITTER) * S = 0.64 * S,
// and worst-case neighbour distance <= (1 + 2 * HEX_JITTER) * S = 1.36 * S.
static const float HEX_JITTER = 0.18;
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

// Scale break of fair-weather cumulus in bench units (1200 m; Neggers et al. 2003: 700-1250 m).
static const float CUMULUS_SCALE_BREAK = 120.0;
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
    float moat_draw;
    uint4 hash;
    uint4 drawn_class;
};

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
    p.moat_draw = hash_unit(drawn.w);

    float2 p0 = float2(tile) + float2(p.hash.xy) / 4294967296.0;
    float base_cover = saturate(pool.cover.x);
    MesoField mf = mesoscale_field(p0, pool.cover.z, base_cover, seed);
    p.meso = mf.guide;
    p.bank = mf.bank;
    p.age_bias = mf.age_bias;
    float contrast = saturate(pool.cover.y / 1.5);

    float share = lerp(base_cover, mf.fill, contrast);
    p.holds = hash_unit(drawn.x) < share;

    float u_size = pow(max(hash_unit(p.drawn_class.x), 1e-6), exp(-2.05 * mf.size_drive * contrast));
    float beta1 = pool.sizes.z;
    float beta2 = beta1 + CUMULUS_POST_BREAK_STEEPEN;
    p.width = broken_power_law(widths.x, CUMULUS_SCALE_BREAK, widths.y, beta1, beta2, u_size);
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
    uint side = pool.counts.z;
    if (thread.x >= side * side)
        return;
    float edge = pool.sky.x;
    float2 camera = camera_bench().xz;
    int2 tile = sky_tile(camera) - int(side / 2) + int2(thread.x % side, thread.x / side);
    uint block = sky_block(tile);
    float planet = PLANET_RADIUS / bench.origin.w;
    bool cumulus = sky_cumulus();
    uint4 hash;
    float2 at;
    float size;
    bool holds;
    float scale;
    float4 shape = float4(pool.cover.w, 0.0, 0.0, 0.0);
    float lifecycle_stage = 0.5;
    float base_lift = 0.0;
    uint4 water = uint4(0);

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

        float width = self.width;
        // Lifecycle stage in [0, 1] (0 = growing, 0.5 = mature, 1 = decaying/passive):
        // ~75% independent uniform draw (~30% decaying on small/medium clouds) + ~25%
        // mesoscale bias. Large multi-pulse mediocris (1.5-4 km) resist uniform whole-cloud
        // dissipation (their flanks decay locally while cores stay active), while smaller
        // single-pulse clouds can turn fully passive and shrink in footprint (Dawe & Austin 2012).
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
        uint kind = holding[min(uint(hash_unit(self.drawn_class.y) * float(held)), held - 1)];
        float4 turrets = pool.classes[3 * kind + 2];
        float turret_width = min(lerp(turrets.x, turrets.y, hash_unit(self.drawn_class.z)), width);
        scale = 0.5 * width / RECIPE_HALF_WIDTH;
        size = scale / pool.sky.z;
        float2 depths = pool.classes[3 * kind].zw;
        float2 per_width = pool.classes[3 * kind + 1].xy;
        float shallowest = 1.0 - bench.cumulus_domes.z;
        float depth = bench.cumulus_sides.w * clamp(width * lerp(shallowest * per_width.x, per_width.y, hash_unit(self.drawn_class.w)), shallowest * depths.x, depths.y);
        float life_depth = lerp(0.88, 1.08, smoothstep(0.0, 0.38, lifecycle_stage))
            * lerp(1.0, 0.72, smoothstep(0.55, 1.0, lifecycle_stage));
        depth *= life_depth;
        // Passive/decaying clouds detach from the LCL and evaporate from the bottom up.
        base_lift = smoothstep(0.58, 1.0, lifecycle_stage) * min(0.26 * depth, 14.0);
        shape = float4(pool.cover.w, float(kind), depth, turret_width);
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

    float turn = float(hash.z) / 4294967296.0 * 2.0 * PI;
    float curve = dot(at, at) / (2.0 * planet);
    CloudRecord record;
    record.place = float4(at.x, pool.sky.y + ROW_DEPTH * ((cumulus ? 0.0 : scale) - pool.sky.z) - curve + base_lift, at.y, scale);
    float4 profile = float4(0.0);
    if (cumulus)
    {
        // Cloud-core adiabatic liquid-water fraction: fresh updrafts (~0.65-0.95),
        // mature mixed cores (~0.35-0.55), decaying surviving knots (~0.18-0.28);
        // local intra-cloud decay further thins flanks and older pulses down to ~0.05-0.08.
        float f0_base = 0.85 * exp(-1.35 * lifecycle_stage);
        float f0 = clamp(f0_base * lerp(0.78, 1.22, hash_unit(water.x)), 0.08, pool.water.y);
        // Airmass-coherent droplet number with modest cloud-to-cloud spread and dilution in decay.
        float sky_n = exp(lerp(log(1.2e8), log(4.2e8), hash_unit(pcg4d(uint4(0, 0, 97, pool.counts.y)).x)));
        float droplets = clamp(sky_n * exp(lerp(-0.55, 0.55, hash_unit(water.z))) * lerp(1.0, 0.55, lifecycle_stage), pool.droplets.x, pool.droplets.y);
        profile = float4(record.place.y, f0, droplets, lerp(pool.water.z, pool.water.w, hash_unit(water.y)));
    }
    // Quantize distance-based sphere LOD to 32-sphere steps with hysteresis against the
    // held cloud record so smooth camera translation does not invalidate hundreds of
    // clouds every frame.
    float away = distance(at, camera) / size;
    float thinned = away <= pool.far.x ? 0.0 : away >= pool.far.y ? 1.0 : (away - pool.far.x) / (pool.far.y - pool.far.x);
    float raw_spheres = lerp(float(CLOUD_SPHERES_MAX), pool.far.z, thinned);
    float step_sz = 32.0;
    float q_spheres = clamp(round(raw_spheres / step_sz) * step_sz, pool.far.z, float(CLOUD_SPHERES_MAX));
    float span = log(pool.sizes.y / pool.sizes.x);
    record.shape = cumulus ? shape : float4(pool.cover.w, span > 0.0 ? log(size / pool.sizes.x) / span : 0.0, 0.0, 0.0);
    uint lifecycle_code = cumulus ? encode_lifecycle(lifecycle_stage) : 0u;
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
static const uint COLUMN_SPHERES_MAX = 15;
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
    uint count;
    uint bite_count;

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

    // Analytical downhill direction (-grad envelope) at `p`, reusing already-computed `h0`.
    float2 outward_gradient(float2 p, float h0, float eps)
    {
        uint o;
        float d;
        float hx = envelope(p + float2(eps, 0.0), 0.0, o, d);
        float hz = envelope(p + float2(0.0, eps), 0.0, o, d);
        return float2((h0 - hx) / eps, (h0 - hz) / eps);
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
};

// Build an irregular, branching 2D cumulus footprint using stateless hashes.
// Avoids global X-stretching into smooth ovals or ruler-straight bars by mixing natural
// 2D branching archetypes (irregular island clusters, L/Y/crescent forks, ragged multi-lobe
// patches, and occasional wind-sheared streaks) plus concave flank entrainment bays.
Footprint build_footprint(uint seed, inout float2 extent)
{
    Footprint fp;
    fp.bite_count = 0;
    for (uint b = 0; b < BITES_MAX; b++)
        fp.bites[b] = float4(0.0);

    uint most_cfg = clamp(uint(round(bench.cumulus_updrafts.x)), 1, THERMALS_MAX);
    uint most = clamp(max(most_cfg + 3, 6), 1, THERMALS_MAX);
    uint least = min(max(4u, (most + 1) / 2), most);
    uint4 h0 = pcg4d(uint4(0, seed, 1, 0));
    fp.count = least + (h0.x % (most - least + 1));

    // Archetype: 0 = irregular island cluster (35%), 1 = bent L/Y/crescent fork (35%),
    // 2 = loose multi-lobe archipelago (20%), 3 = elongated wind-sheared streak (10%).
    float arch_u = hash_unit(h0.z);
    uint archetype = arch_u < 0.35 ? 0u : (arch_u < 0.70 ? 1u : (arch_u < 0.90 ? 2u : 3u));

    float base_spacing = hash_range(h0.y, bench.cumulus_footprints.w, bench.cumulus_updrafts.y);
    float spacing = archetype == 2u ? lerp(base_spacing, 0.72, 0.55) : lerp(base_spacing, 0.42, 0.35);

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
            // Pick parent thermal according to archetype.
            uint parent_idx = 0;
            if (archetype == 0u)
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
                if (archetype == 1u)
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
                float2 cand = on.xy + (on_r * 0.78 + local_sp * radius) * float2(cos(turn), sin(turn));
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
        fp.apexes[k] = bench.cumulus_domes.x * sqrt(hash_unit(drawn.y)) * float2(cos(turn), sin(turn));
    }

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
        float rise = max(radius * sway.w, 0.04);
        float way = saturate((y + rise - first_y) / max(top - first_y, 1e-5));
        float turb = lerp(0.92, 1.08, hash_unit(pcg4d(uint4(col_id * 16u + k + 1, seed, 74, 0)).x));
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
// traces a curving 3D random-walk spine with clean entrainment/erosion radius scaling,
// tagging summit and exposed flank/elbow spheres for asymmetric cauliflower lobes.
void emit_column(
    uint first,
    uint start,
    uint limit_n,
    uint seed,
    uint col_id,
    float3 foot,
    float width,
    float top,
    float swell,
    float4 sway,
    float4 part,
    float kind,
    float age,
    float3 summit_normal,
    float2 flank_out_dir,
    float flank_exposed_from_y)
{
    float bottom = foot.y - width;
    float4 tower_data = float4(bottom, top, age, kind);
    float r0 = width / (1.0 + sway.z);
    uint4 hs = pcg4d(uint4(col_id, seed, 73, 0));
    float radius = column_radius_at(r0, swell, 0.0, 1.0);
    float first_y = bottom + radius;
    float3 at = float3(foot.x, first_y, foot.z);
    bool has_flank = dot(flank_out_dir, flank_out_dir) > 0.25;

    // Initial curving plume tilt: combines downwind shear, gentle outward lean, and random azimuth.
    float init_ang = hash_range(hs.z, 0.0, 2.0 * PI);
    float init_mag = lerp(0.12, 0.42, hash_unit(hs.w)) * max(sway.z, 0.25);
    float2 bend = sway.xy + (has_flank ? 0.16 * flank_out_dir : float2(0.0)) + init_mag * float2(cos(init_ang), sin(init_ang));
    float turn = 2.0 * PI * hash_unit(pcg4d(uint4(col_id, seed, 7, 0)).x);

    for (uint k = 0; k < limit_n && k < COLUMN_SPHERES_MAX; k++)
    {
        float rise = max(radius * sway.w, 0.04);
        float cur_way = saturate((at.y - first_y) / max(top - first_y, 1e-5));
        float way = saturate((at.y + rise - first_y) / max(top - first_y, 1e-5));
        uint4 hk = pcg4d(uint4(col_id * 16u + k + 1, seed, 74, 0));
        float turb = lerp(0.92, 1.08, hash_unit(hk.x));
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

        // Analytical cap tagging:
        // - Summit sphere: tilted along the plume's meandering tip so crown lobes break up any dome cap
        // - Upper/mid flank or protruding meander elbow: horizontal outward arc for side cauliflower puffs
        float2 bend_dir = length(bend) > 0.05 ? normalize(bend) : (has_flank ? flank_out_dir : float2(cos(turn), sin(turn)));
        if (last)
        {
            float3 tip_axis = normalize(summit_normal + 0.50 * float3(bend.x, 0.0, bend.y));
            cap_axis[slot] = float4(tip_axis, 1.15);
        }
        else if ((has_flank && sphere.y + 0.35 * radius > flank_exposed_from_y) || (k >= 1 && cur_way > 0.42))
        {
            float2 out_dir = has_flank ? normalize(lerp(flank_out_dir, bend_dir, 0.45)) : bend_dir;
            cap_axis[slot] = float4(out_dir.x, 0.0, out_dir.y, -0.80);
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

// Compute a single constructively packed child lobe direction on parent `cap`:
// - Summit/lobe cap (cap.w > 0): crown lobe (j == 0) + bounded-jitter ring (j >= 1),
//   provably maintaining center separation >= 0.65 * R > 0.50 * R = r_max between siblings
//   and strictly clearing the parent's own parent (grandparent) by >= 1.10 * R.
// - Flank arc (cap.w < 0): evenly spaced horizontal outward arc with elevation in
//   [-0.16, +0.20] rad ([-9.2 deg, +11.5 deg]), provably clearing column spheres k-1 and k+1.
float3 place_cap_direction(float4 cap, uint child_idx, uint child_count, uint4 h_parent, uint4 h_child)
{
    float3 u = cap.xyz;
    float3 t1, t2;
    make_basis(u, t1, t2);
    if (cap.w > 0.0)
    {
        float max_alpha = cap.w;
        if (child_count == 1)
        {
            float alpha = max_alpha * 0.42 * sqrt(hash_unit(h_child.x));
            float phi = hash_range(h_child.y, 0.0, 2.0 * PI);
            return cos(alpha) * u + sin(alpha) * (cos(phi) * t1 + sin(phi) * t2);
        }
        if (child_idx == 0)
        {
            // Crown lobe near the cap pole (alpha <= 0.22 rad ~ 12.6 deg).
            float alpha = 0.22 * sqrt(hash_unit(h_child.x));
            float phi = hash_range(h_child.y, 0.0, 2.0 * PI);
            return cos(alpha) * u + sin(alpha) * (cos(phi) * t1 + sin(phi) * t2);
        }
        // Ring of (child_count - 1) lobes at polar angle in [0.80, 1.00] * max_alpha.
        uint ring_n = child_count - 1;
        float step = (2.0 * PI) / float(ring_n);
        float phi0 = hash_range(h_parent.z, 0.0, 2.0 * PI);
        float jitter = (hash_unit(h_child.y) - 0.5) * 0.30 * step;
        float phi = phi0 + float(child_idx - 1) * step + jitter;
        float alpha = lerp(0.80 * max_alpha, max_alpha, hash_unit(h_child.x));
        return cos(alpha) * u + sin(alpha) * (cos(phi) * t1 + sin(phi) * t2);
    }
    else
    {
        // Horizontal outward flank arc: u is horizontal (u.y == 0).
        float spread = -cap.w;
        float3 right = float3(-u.z, 0.0, u.x);
        float frac_pos = child_count == 1 ? 0.5 : (float(child_idx) + 0.5) / float(child_count);
        float az_jitter = (hash_unit(h_child.x) - 0.5) * (0.35 / float(child_count));
        float az = lerp(-spread, spread, saturate(frac_pos + az_jitter));
        // Elevation strictly within [-0.16, +0.20] rad -> provably outside k-1 and k+1.
        float elev = hash_range(h_child.y, -0.16, 0.20);
        float ce = cos(elev);
        return normalize(ce * (cos(az) * u + sin(az) * right) + float3(0.0, sin(elev), 0.0));
    }
}

// Parallel constructive lobe generation pass over `parents = [first_p, count_p)`.
// Zero overlap scans, zero surface probes, zero rejection loops: all 32 lanes compute
// analytical child counts, normalize to `budget`, allocate slots via `WavePrefixSum`,
// and emit provably separated lobes in parallel.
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
    uint total_wanted = 0;
    for (uint off = 0; off < parents.y; off += GROW_THREADS)
    {
        uint local_i = off + lane;
        uint w = 0;
        if (local_i < parents.y)
        {
            float4 cap = cap_axis[parents.x + local_i];
            if (cap.w > 0.0)
                w = clamp(uint(round(lobes_per_summit)), 1u, 5u);
            else if (cap.w < 0.0)
                w = clamp(uint(round(0.45 * lobes_per_summit)), 1u, 2u);
        }
        total_wanted += WaveActiveSum(w);
    }
    if (total_wanted == 0)
        return count;

    float fit = min(float(budget) / float(total_wanted), 1.0);
    float share = bench.cumulus_columns.y;

    // Pass 2: emit provably non-overlapping child lobes in parallel via WavePrefixSum.
    for (uint off = 0; off < parents.y && count < gen_limit; off += GROW_THREADS)
    {
        uint local_i = off + lane;
        uint p_idx = parents.x + local_i;
        uint n_children = 0;
        float4 cap = 0.0;
        uint4 h_parent = 0;
        if (local_i < parents.y)
        {
            cap = cap_axis[p_idx];
            uint w = 0;
            if (cap.w > 0.0)
                w = clamp(uint(round(lobes_per_summit)), 1u, 5u);
            else if (cap.w < 0.0)
                w = clamp(uint(round(0.45 * lobes_per_summit)), 1u, 2u);
            if (w > 0)
            {
                h_parent = pcg4d(uint4(p_idx, seed, 40 + gen, 0));
                // Stochastic rounding preserves exact overall budget evenly across the cloud.
                n_children = min(uint(floor(float(w) * fit + hash_unit(h_parent.x))), 5u);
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
                float r_child = is_cumulus
                    ? parent_s.w * pow(share, hash_range(h_child.z, radius_range.x, radius_range.y))
                    : hash_range(h_child.z, radius_range.x, radius_range.y);
                // Embed cumulus lobes deeper into their parent (0.64..0.88) so they reshape
                // spherical caps into organic irregular cauliflower crowns instead of floating marbles.
                float attach = is_cumulus ? lerp(0.64, 0.88, hash_unit(h_child.w)) : ATTACHMENT;
                float4 lobe_s = float4(parent_s.xyz + attach * parent_s.w * dir, r_child);
                uint slot = slot_base + j;
                grown[slot] = lobe_s;
                cloud_parents_target[first + slot] = p_idx;
                // Child lobe's outward cap is centered along `dir` (half-angle 0.90 rad ~ 51.5 deg),
                // provably keeping grandchildren strictly outside this lobe's parent!
                cap_axis[slot] = float4(dir, 0.90);
                if (is_cumulus)
                {
                    sphere_parts_target[first + slot] = float4(parent_part.xy, bench.sky_shape.z * scale * r_child / VARIED_TOWER_RADIUS, parent_part.w);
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

// Constructive parallel growth of a cumulus cloud (humilis, mediocris, or congestus).
// Returns total sphere count (including fractus); `cloud_end` receives the end of the
// core cloud before fractus (for bounding-box computation).
uint grow_cumulus(uint lane, uint first, CloudRecord record, uint full_limit, out uint cloud_end)
{
    uint seed = record.seed.x;
    float scale = record.place.w;
    uint kind = uint(record.shape.y);
    float depth = record.shape.z / scale;
    float turret_width = record.shape.w;
    float2 downwind = record.turn.xy;
    float stage = record.lifecycle();
    float d_ang = hash_range(pcg4d(uint4(4, seed, 8, 0)).x, -1.1, 1.1);
    float cd = cos(d_ang);
    float sd = sin(d_ang);
    float2 decay_dir = normalize(float2(cd * downwind.x - sd * downwind.y, sd * downwind.x + cd * downwind.y));

    // Reserve slots at the end for detached fractus shreds using a FIXED canonical count
    // (independent of camera-distance LOD `full_limit`), so base spheres, body columns,
    // and primary lobes NEVER shift position as the camera moves between cascades!
    float widest_class = 0.0;
    for (uint k = 0; k < uint(pool.footprint.z); k++)
        widest_class = max(widest_class, pool.classes[3 * k].y);
    float drawn_shreds = hash_unit(pcg4d(uint4(0, seed, 5, 0)).x) * lerp(0.45, 1.65, stage);
    uint shreds = uint(bench.cumulus_fractus.x * 2.0 * RECIPE_HALF_WIDTH * scale / max(widest_class, 1e-4) * drawn_shreds + hash_unit(pcg4d(uint4(1, seed, 5, 0)).x));
    uint kept_canon = min(shreds * FRACTUS_SPHERES, 32u);
    uint canon_limit = COARSE_SPHERE_BASE - min(kept_canon, COARSE_SPHERE_BASE);
    uint limit = full_limit - min(kept_canon, full_limit);

    // 1. Build merged thermal footprint (<= 8 ellipses, register-only).
    float4 counts = pool.classes[3 * kind + 1];
    float4 turrets = pool.classes[3 * kind + 2];
    float length_ratio = hash_range(pcg4d(uint4(0, seed, 8, 0)).x, pool.footprint.x, max(bench.cumulus_updrafts.w, pool.footprint.x));
    float2 extent = RECIPE_HALF_WIDTH * float2(length_ratio, 1.0);
    Footprint fp = build_footprint(seed, extent);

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
    float foot_area = min(area_est * 0.72, 3.2 * extent.x * extent.y);

    // 2. Emit gap-free, row-free base spheres on a randomly rotated hexagonal lattice.
    //    Radii overlap solidly across the interior while tapering smoothly toward the rim
    //    and sitting low near y = 0 so bases stay slim and feathered (no burger patty)
    //    without bloating underground brick lists.
    // Compute base layout purely from `canon_limit` (camera-independent!) and cap to <= 80
    // spheres so ~280 slots remain for densely packed, smaller meandering body pulses.
    float base_room = min(max(bench.cumulus_columns.z * float(canon_limit) * 0.65, 1.0), 80.0);
    float base_spacing = max(sqrt(foot_area / max(SQRT3_HALF * base_room * 0.80, 1.0)), 0.16);
    float flat = min(base_spacing * 0.48, max(depth / (1.8 * ROW_TOP), 0.10));

    float base_rot = hash_range(pcg4d(uint4(3, seed, 8, 0)).x, 0.0, PI / 3.0);
    float bcr = cos(base_rot);
    float bsr = sin(base_rot);
    float2 b_u = float2(bcr, bsr);
    float2 b_v = float2(-bsr, bcr);
    float2 b_anchor = fp.thermals[0].xy;
    float2 b_u_range, b_v_range;
    fp.uv_bounds(b_anchor, b_u, b_v, b_u_range, b_v_range);
    int b_min_iv = max(int(floor((b_v_range.x - 0.5 * base_spacing) / (SQRT3_HALF * base_spacing))), -9);
    int b_max_iv = min(int(ceil((b_v_range.y + 0.5 * base_spacing) / (SQRT3_HALF * base_spacing))), 9);
    int b_min_iu = max(int(floor((b_u_range.x - base_spacing) / base_spacing)) - 1, -11);
    int b_max_iu = min(int(ceil((b_u_range.y + base_spacing) / base_spacing)) + 1, 11);
    uint b_niv = uint(max(b_max_iv - b_min_iv + 1, 1));
    uint b_niu = uint(max(b_max_iu - b_min_iu + 1, 1));
    uint grid_cells = b_niv * b_niu;
    uint base_cap = min(max(uint(round(base_room)), 1u), limit);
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
            float j_rad = 0.20 * base_spacing * sqrt(hash_unit(h.y));
            float2 p = cpos + j_rad * float2(cos(j_ang), sin(j_ang));
            uint b_own = 0;
            float b_dom = 0.0;
            float b_env = fp.envelope(p, 0.15 * base_spacing, b_own, b_dom);
            if (b_env > 0.0 || fp.inside_shrunk(p, 0.30 * base_spacing))
            {
                float rim_t = saturate(sqrt(max(b_dom, 0.06)));
                float radius = base_spacing * lerp(0.72, 0.90, hash_unit(h.z)) * lerp(0.62, 1.0, rim_t);
                // Keep base sphere centres right near y = 0 (never deep underground, which would
                // shrink the cross-section at y = 0 and bloat underground brick lists), while
                // keeping tops slim and feathered around the rim.
                float max_top = max(0.36 * depth * lerp(0.55, 1.0, rim_t), 0.72 * radius);
                float y_target = max(min(lerp(-0.08, 0.16, rim_t) * radius, max_top - radius), -0.18 * radius);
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
    float base_top = min(WaveActiveMax(base_top_lane), 0.32 * depth);
    float dilution = pool.droplets.w * scale;
    float smoothing = pool.droplets.z * scale * radius_sum / float(max(base, 1u));
    float4 body_part = float4(dilution * extent.y, 0.0, scale, SPHERE_TOWER);
    for (uint k = lane; k < base; k += GROW_THREADS)
    {
        float4 s = grown[k];
        float b_age = local_cloud_age(s.xz, cap_axis[k].y, stage, fp.thermals[0].xy, extent, w_ref, decay_dir, seed);
        float b_mix = body_part.x * lerp(1.30, 0.25, b_age * b_age);
        sphere_parts_target[first + k] = float4(b_mix, smoothing, flat * scale, SPHERE_BASE);
        sphere_towers_target[first + k] = float4(0.0, 0.0, b_age, 0.0);
    }
    GroupMemoryBarrierWithWaveSync();

    uint count = base;

    // 4. Constructive parallel body updraft columns on a rotated, bounded-jitter
    //    hexagonal lattice (ZERO rejection loops, ZERO sphere-sphere clearance scans!).
    uint turret_range = uint(counts.w - counts.z) + 1;
    uint turret_count = uint(counts.z) + (pcg4d(uint4(1, seed, 8, 0)).x % turret_range);
    float widest = turret_width / scale;
    float middle_out = turret_count > 0 ? widest * hash_range(pcg4d(uint4(1, seed, 8, 0)).y, turrets.z, turrets.w) : 0.0;
    float body_share = turret_count > 0 ? bench.cumulus_shape.y : 1.0;
    float body_top = base_top + body_share * (max(depth - middle_out, base_top) - base_top);
    uint body_first = count;
    // Compute ALL body & lobe budgets from `canon_limit` (100% camera-independent!), allocating
    // ~70% of non-base slots (up to ~280 spheres) to densely packed, smaller meandering pulses
    // so clouds read as cohesive multi-sphere cumulus masses rather than spaced-out sprouts.
    float depth_share = saturate((depth - 0.35) / 1.15);
    uint canon_effective_limit = max(count + uint(round(float(canon_limit - count) * lerp(0.24, 1.0, depth_share))), count);
    uint effective_limit = min(canon_effective_limit, limit);
    uint canon_body_budget = min(uint(round(0.70 * float(canon_effective_limit - count))), 280u);
    uint canon_columns_end = min(count + canon_body_budget, canon_effective_limit);
    uint columns_end = min(canon_columns_end, effective_limit);
    uint body_budget = canon_columns_end - count;

    if (body_budget > 0 && columns_end > count && body_top > base_top)
    {
        // Cloud-wide characteristic pulse sphere radius `r_char`: decouples sphere size from
        // individual column height `top` so tall peaks are built from MORE smaller, similar-sized
        // meandering spheres instead of giant beachballs.
        float height_span = body_top - base_top;
        float mean_col_h = base_top + 0.55 * height_span;
        float r_char = clamp(
            min(0.62 * bench.cumulus_girths.x * mean_col_h, 0.34 * w_ref) / (1.0 + 0.35 * bench.cumulus_pulses.z),
            0.09,
            0.42 * w_ref
        );
        // Estimate spheres per column at `r_char` and pack hex lattice tightly (~1.15 * r_char)
        // so neighbouring plumes overlap shoulder-to-shoulder with zero spaced-out sprout gaps.
        float est_spheres_per_col = clamp(mean_col_h / max(r_char * bench.cumulus_girths.z, 0.10), 3.0, 8.0);
        float target_cols = max(float(body_budget) / est_spheres_per_col, 8.0);
        float s_budget = sqrt(foot_area / (SQRT3_HALF * target_cols));
        float spacing = max(1.15 * r_char, 0.85 * s_budget);
        // Keep r_char proportional to actual spacing so columns always stay cohesive even on
        // very wide footprints where s_budget governs.
        r_char = max(r_char, 0.62 * spacing);

        // Anchor rotated hex lattice at thermal 0's apex so site (0, 0) always lands at the
        // primary peak, with random per-cloud orientation in [0, pi/3) to prevent any grid feel.
        float2 anchor = fp.thermals[0].xy + fp.apexes[0] * fp.thermals[0].zw;
        float rot = hash_range(pcg4d(uint4(2, seed, 8, 0)).x, 0.0, PI / 3.0);
        float cr = cos(rot);
        float sr = sin(rot);
        float2 axis_u = float2(cr, sr);
        float2 axis_v = float2(-sr, cr);

        // Tight asymmetric bounding box of the thermal ellipses in rotated frame around `anchor`.
        float2 u_range, v_range;
        fp.uv_bounds(anchor, axis_u, axis_v, u_range, v_range);
        int min_iv = max(int(floor((v_range.x - 0.5 * spacing) / (SQRT3_HALF * spacing))), -12);
        int max_iv = min(int(ceil((v_range.y + 0.5 * spacing) / (SQRT3_HALF * spacing))), 12);
        int min_iu = max(int(floor((u_range.x - spacing) / spacing)) - 1, -14);
        int max_iu = min(int(ceil((u_range.y + spacing) / spacing)) + 1, 14);
        uint n_iv = uint(max(max_iv - min_iv + 1, 1));
        uint n_iu = uint(max(max_iu - min_iu + 1, 1));
        uint total_hex = n_iv * n_iu;

        // Single-pass hex scan: emits core columns (`dom >= 0.38`) up to 74% of `body_budget`
        // immediately while compacting shoulder cells (`0 < env_h` && `dom < 0.38`) into
        // `scratch_buckets[]`, so Pass 1 only processes actual shoulder cells instead of
        // re-evaluating the entire hex grid a second time.
        uint pass0_limit = min(body_first + max(uint(round(0.74 * float(body_budget))), 1u), columns_end);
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
                uint col_spheres = 0;
                uint col_id = 0;
                float2 at = 0.0;
                float width = 0.0;
                float top = 0.0;
                float swell = 0.0;
                float4 sway = 0.0;
                float4 part = 0.0;
                float spent = 0.0;
                float3 summit_normal = float3(0.0, 1.0, 0.0);
                float2 flank_out = 0.0;
                float flank_from_y = FLOAT_MAX;
                bool is_shoulder = false;

                if (idx < total_hex)
                {
                    int iv = int(idx / n_iu) + min_iv;
                    int iu = int(idx % n_iu) + min_iu;
                    col_id = uint(iu + 64) + 256u * uint(iv + 64);
                    // Hex lattice center in rotated basis.
                    float u_pos = (float(iu) + ((iv & 1) != 0 ? 0.5 : 0.0)) * spacing;
                    float v_pos = float(iv) * SQRT3_HALF * spacing;
                    float2 center = anchor + u_pos * axis_u + v_pos * axis_v;

                    // Bounded disc jitter ||delta|| <= HEX_JITTER * spacing:
                    // guarantees ||p_i - p_j|| in [0.64, 1.36] * spacing for all hex neighbours.
                    uint4 hj = pcg4d(uint4(col_id, seed, 20, 0));
                    float j_ang = hash_range(hj.x, 0.0, 2.0 * PI);
                    float j_rad = HEX_JITTER * spacing * sqrt(hash_unit(hj.y));
                    at = center + j_rad * float2(cos(j_ang), sin(j_ang));

                    uint owner = 0;
                    float dom = 0.0;
                    float margin = 0.06 * spacing;
                    float env_h = fp.envelope(at, margin, owner, dom);
                    if (pass == 0 && env_h > 0.0 && dom < 0.38)
                        is_shoulder = true;
                    bool emit_now = env_h > 0.0 && ((pass == 0) ? (dom >= 0.38 && count < pass0_limit) : (dom < 0.38));

                    if (emit_now)
                    {
                        float4 th = fp.thermals[owner];
                        float half_width = min(th.z, th.w);
                        // Multi-scale coherent convective relief: groups of tightly-packed plumes
                        // rise together into bold billowing turrets separated by deep saddles and
                        // low bumpy shelves (matching real mediocris mountain-range relief without
                        // isolated single-column sprouts or flat pillow domes).
                        float coh_turret = value_noise_2d(at / max(2.1 * spacing, 0.30), 17, seed);
                        float coh_detail = value_noise_2d(at / max(0.95 * spacing, 0.16), 18, seed);
                        float turret_ridge = pow(saturate(coh_turret), 1.45);
                        float relief = lerp(0.34, 1.14, 0.72 * turret_ridge + 0.28 * (0.65 * coh_detail + 0.35 * hash_unit(hj.z)));
                        float size = relief * lerp(0.58, 1.0, dom);

                        float top_base = base_top * lerp(0.30, 0.90, saturate(dom * 1.4));
                        top = min(top_base + (body_top - top_base) * env_h * size, body_top * 1.15);
                        uint4 shaped = pcg4d(uint4(col_id, seed, 21, 0));
                        uint4 shaped2 = pcg4d(uint4(col_id, seed, 22, 0));

                        // Factor 1 (similar-sized smaller spheres): based on cloud-wide `r_char`
                        // with mild +/-22% natural variation (never giant 4x beachballs on tall peaks).
                        sway = float4(bench.cumulus_pulses.w * hash_unit(shaped.z) * downwind, bench.cumulus_pulses.z, bench.cumulus_girths.z);
                        float r0 = min(r_char * lerp(0.78, 1.22, hash_unit(shaped2.x)), min(0.55 * half_width, 0.42 * top));
                        width = r0 * (1.0 + sway.z);

                        if (top > top_base + r0 * 0.40)
                        {
                            float raw_spent = saturate(1.0 - (top - base_top) / max(height_span, 1e-4));
                            float col_age = local_cloud_age(at, dom, stage, fp.thermals[0].xy, extent, w_ref, decay_dir, seed);
                            spent = saturate(0.75 * col_age + 0.25 * raw_spent);
                            float col_mix = body_part.x * lerp(1.35, 0.22, spent * spent);
                            part = float4(col_mix, 0.0, bench.sky_shape.z * scale * r0 / VARIED_TOWER_RADIUS, SPHERE_TOWER);
                            // Factor 2 (gentle entrainment / erosion): subtle [-0.18, +0.10] range
                            // so plumes stay naturally proportioned without bulbous mushroom heads or
                            // skinny pyramids.
                            float active_chance = lerp(0.65, 0.25, spent);
                            swell = hash_unit(shaped.x) < active_chance
                                ? lerp(0.0, min(bench.cumulus_domes.w * 0.28, 0.12), hash_unit(shaped.y))
                                : -lerp(0.0, min(bench.cumulus_pulses.y * 0.36, 0.18), hash_unit(shaped.y));
                            col_spheres = min(count_column_spheres(seed, col_id, 0.0, width, top, swell, sway), 10u);

                            // Fast 2-sample analytical dome normal & flank exposure (register-only).
                            float2 g_out = fp.outward_gradient(at, env_h, 0.25 * spacing);
                            float g_len = length(g_out);
                            summit_normal = normalize(float3(g_out.x * height_span * 0.45, 1.0, g_out.y * height_span * 0.45));
                            if (g_len > 0.08)
                            {
                                flank_out = g_out / g_len;
                                uint nb_o;
                                float nb_d;
                                float nb_env = fp.envelope(at + 0.85 * spacing * flank_out, 0.0, nb_o, nb_d);
                                flank_from_y = base_top + height_span * nb_env * 0.72;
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

                uint slot_base = count + WavePrefixSum(col_spheres);
                uint added = WaveActiveSum(col_spheres);
                if (col_spheres > 0 && slot_base < pass_limit)
                {
                    uint emit_n = min(col_spheres, pass_limit - slot_base);
                    emit_column(first, slot_base, emit_n, seed, col_id, float3(at.x, width, at.y), width, top, swell, sway, part, TOWER_BODY, spent, summit_normal, flank_out, flank_from_y);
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
            emit_column(first, slot_base, emit_n, seed, 60000u + t_idx, foot, t_rad, t_top, widening, float4(0.0, 0.0, 0.0, TOWER_RISE), t_part, t_kind, t_age, t_norm, float2(0.0), FLOAT_MAX);
        }
        count = min(count + added, columns_end);
    }

    GroupMemoryBarrierWithWaveSync();

    // 6. Parallel constructive hierarchical cauliflower lobes (ZERO 96-probe loops,
    //    ZERO overlap scans, ZERO rejection loops!): canonical lobe budgets keep every lobe's
    //    slot and position fixed regardless of camera distance LOD (`effective_limit`).
    uint2 parents = uint2(body_first, count - body_first);
    if (parents.y > 0 && count < effective_limit)
    {
        uint canon_lobe_budget = canon_effective_limit > count ? canon_effective_limit - count : 0u;
        uint gen0_canon = max(uint(round(0.54 * float(canon_lobe_budget))), min(canon_lobe_budget, 1u));
        uint gen0_limit = min(count + gen0_canon, effective_limit);
        uint gen0_first = count;
        count = grow_lobe_generation(lane, first, seed, 0, parents, count, gen0_limit, gen0_canon, scale, float2(0.65, 1.75), true, 4.5);

        uint2 gen0_range = uint2(gen0_first, count - gen0_first);
        if (gen0_range.y > 0 && count < effective_limit)
        {
            uint rem_canon = canon_effective_limit > count ? canon_effective_limit - count : 0u;
            uint gen1_canon = max(uint(round(0.65 * float(rem_canon))), min(rem_canon, 1u));
            uint gen1_limit = min(count + gen1_canon, effective_limit);
            uint gen1_first = count;
            count = grow_lobe_generation(lane, first, seed, 1, gen0_range, count, gen1_limit, gen1_canon, scale, float2(0.85, 1.75), true, 2.6);

            uint2 gen1_range = uint2(gen1_first, count - gen1_first);
            if (gen1_range.y > 0 && count < effective_limit)
            {
                uint gen2_canon = canon_effective_limit > count ? canon_effective_limit - count : 0u;
                count = grow_lobe_generation(lane, first, seed, 2, gen1_range, count, effective_limit, gen2_canon, scale, float2(1.0, 1.70), true, 1.8);
            }
        }
    }

    cloud_end = count;

    // 7. Parallel fractus shreds (1 shred per lane, analytical ellipse support rim — ZERO sphere scans!).
    if (shreds > 0 && count < full_limit)
    {
        float smoothing_f = pool.droplets.z * scale;
        float unit_f = bench.cumulus_shreds.w * scale / VARIED_ROW_RADIUS;
        uint max_shreds = min(shreds, (full_limit - count + FRACTUS_SPHERES - 1) / FRACTUS_SPHERES);

        for (uint s_base = 0; s_base < max_shreds && count < full_limit; s_base += GROW_THREADS)
        {
            uint s = s_base + lane;
            uint s_count = (s < max_shreds) ? min(FRACTUS_SPHERES, full_limit - min(count + (s - s_base) * FRACTUS_SPHERES, full_limit)) : 0;
            uint slot_base = count + WavePrefixSum(s_count);
            uint added = WaveActiveSum(s_count);

            if (s_count > 0 && slot_base < full_limit)
            {
                uint4 hs = pcg4d(uint4(s, seed, 70, 0));
                // Stratified bearings around [0, 2pi) keyed to canonical `shreds` so shreds
                // never rotate when distance LOD changes `full_limit`.
                float turn = (float(s) + 0.15 + 0.70 * hash_unit(hs.x)) * (2.0 * PI / float(max(shreds, 1u)));
                float2 bearing = float2(cos(turn), sin(turn));
                float rim = fp.rim_along(bearing);
                float radius = bench.cumulus_fractus.z / scale * hash_range(hs.y, FRACTUS_SHRINK, 1.0);
                float2 middle = bearing * (rim + radius + bench.cumulus_fractus.y / scale * hash_unit(hs.z));
                float lift = bench.cumulus_shreds.x * depth * hash_unit(hs.w);
                uint4 hs2 = pcg4d(uint4(s, seed, 71, 0));
                float heading = hash_range(hs2.x, 0.0, 2.0 * PI);

                // Middle sphere of the shred (written to groupshared grown[], transformed once at end).
                float4 mid_s = float4(middle.x, lift + ROW_HEIGHT * radius, middle.y, radius);
                grown[slot_base] = mid_s;
                cloud_parents_target[first + slot_base] = NO_PARENT;
                sphere_parts_target[first + slot_base] = float4(bench.cumulus_fractus.w * pow(bench.cumulus_shreds.y, hash_unit(hs2.y)), smoothing_f * radius, unit_f * radius, SPHERE_BASE);
                sphere_towers_target[first + slot_base] = float4(0.0);

                // Two tails stepping outward from middle (in registers, zero shared mem reads).
                float2 tail_at[2] = { middle, middle };
                float tail_r[2] = { radius, radius };
                uint emit_n = min(s_count, full_limit - slot_base);
                for (uint k = 1; k < emit_n; k++)
                {
                    uint side = (k - 1) & 1u;
                    uint4 ht = pcg4d(uint4(s * 8u + k, seed, 72, 0));
                    float tr = tail_r[side] * hash_range(ht.x, FRACTUS_SHRINK, 1.0);
                    float way = heading + (side == 1 ? PI : 0.0) + hash_range(ht.y, -FRACTUS_WANDER, FRACTUS_WANDER);
                    tail_at[side] += bench.cumulus_shreds.z * (tail_r[side] + tr) * float2(cos(way), sin(way));
                    tail_r[side] = tr;
                    uint slot = slot_base + k;
                    grown[slot] = float4(tail_at[side].x, lift + ROW_HEIGHT * tr, tail_at[side].y, tr);
                    cloud_parents_target[first + slot] = NO_PARENT;
                    sphere_parts_target[first + slot] = float4(bench.cumulus_fractus.w, smoothing_f * tr, unit_f * tr, SPHERE_BASE);
                    sphere_towers_target[first + slot] = float4(0.0);
                }
            }
            count = min(count + added, full_limit);
        }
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
    uint full_limit = min(record.seed.y, cumulus ? COARSE_SPHERE_BASE : RECIPE_SPHERES_MAX);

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
    uint count = 0;
    if (cumulus)
        count = grow_cumulus(lane, first, record, full_limit, cloud_end);
    else
    {
        count = grow_recipe_or_varied(lane, first, record, full_limit, record.shape.x != 0.0);
        cloud_end = count;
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
        float wisp_stage = is_tower ? tower_data.z : cloud_stage;
        // A cumulus's shreds are grown after its own spheres.
        float2 wisp_attrs = cumulus && k >= cloud_end ? float2(WISP_SCORE_SHRED, 0.0) : sphere_wisp_attrs(sphere.xyz, k, record.seed.x, is_tower, wisp_stage);
        cap_axis[k] = float4(wisp_attrs, part.z, encoded_reach);
        if (is_tower)
        {
            sphere_towers_target[first + k] = float4(record.place.y + record.place.w * tower_data.x, 1.0 / max(record.place.w * (tower_data.y - tower_data.x), 1e-5), tower_data.zw);
        }
    }
    low = WaveActiveMin(low);
    high = WaveActiveMax(high);
    GroupMemoryBarrierWithWaveSync();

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
    cloud_sizes_target[group.x] = count | (coarse_count << 16);
    cloud_boxes_target[group.x] = count > 0 ? float4(0.5 * (low + high), 0.5 * distance(low, high)) : float4(record.place.xyz, 0.0);
}
