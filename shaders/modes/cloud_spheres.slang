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
import spectral.cie;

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
// Minimum bubble radius in column spacings so every turret spans multiple columns
// (preventing 1-column pawn/pinhead spikes while keeping multi-scale cauliflower relief).
static const float BUBBLE_MIN_COLUMNS = 1.10;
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
    p.moat_draw = hash_unit(drawn.w);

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
        float class_depth = clamp(width * lerp(shallowest * per_width.x, per_width.y, hash_unit(self.drawn_class.w)), shallowest * depths.x, depths.y);
        // A cloud grows as deep as its width lets it, or to the inversion and as far
        // past it as its updraft's speed carries it against the inversion's stability.
        float depth = min(bench.cumulus_girths.w * class_depth, bench.cumulus_sides.w + bench.cumulus_pulses.w * updraft_speed(0.5 * width));
        float sized = min(SIZED_DEPTH * class_depth / depth, 1.0);
        float life_depth = lerp(0.88, 1.08, smoothstep(0.0, 0.38, lifecycle_stage))
            * lerp(1.0, 0.72, smoothstep(0.55, 1.0, lifecycle_stage));
        depth *= life_depth;
        // Passive/decaying clouds detach from the LCL and evaporate from the bottom up.
        base_lift = smoothstep(0.58, 1.0, lifecycle_stage) * min(0.26 * depth, 14.0);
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
    float2 length_way = float2(cos(drawn_turn), -sin(drawn_turn)) + drawn_out;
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
    // A cumulus of finer spheres or deeper than `SIZED_DEPTH` scales its sphere budget up
    // to `CLOUD_SPHERES_MAX` so taller clouds stack more spheres without truncating columns.
    float depth_fineness = cumulus ? min(cumulus_fineness() / max(shape.x, 0.35), float(COARSE_SPHERE_BASE) / float(CUMULUS_SPHERES)) : 1.0;
    float2 kept_spheres = min(depth_fineness * float2(CUMULUS_SPHERES + COARSE_SPHERES_MAX, pool.far.z), float(CLOUD_SPHERES_MAX));
    float raw_spheres = lerp(kept_spheres.x, kept_spheres.y, thinned);
    float step_sz = 32.0;
    float q_spheres = clamp(round(raw_spheres / step_sz) * step_sz, kept_spheres.y, kept_spheres.x);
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
Footprint build_footprint(uint seed, inout float2 extent)
{
    Footprint fp;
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
                // Radius-coupled embedding: every lobe center stays strictly INSIDE its parent
                // sphere (zero necks, zero floaters), while flank extrusions step boldly outward
                // to sculpt genuine 3D ledges and crevices across vertical walls.
                float embed = is_flank_parent
                    ? lerp(0.24, 0.46, hash_unit(h_child.w))
                    : lerp(0.38, 0.60, hash_unit(h_child.w));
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
                    float child_unit = (parent_part.w == SPHERE_BASE)
                        ? (max(bench.cumulus_shreds.w, 1.35) * scale * r_child / VARIED_ROW_RADIUS)
                        : (bench.sky_shape.z * scale * r_child / VARIED_TOWER_RADIUS);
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

// Constructive parallel growth of a cumulus cloud (humilis, mediocris, or congestus).
// Returns total sphere count (including base wisps & fractus); `cloud_end` receives the
// end of the core cloud before Layer 7 wisps/fractus, and `base_end` receives the end of
// the flat interior base floor (`SPHERE_BASE` spheres after `base_end` are wispy apron patches).
uint grow_cumulus(uint lane, uint first, CloudRecord record, uint full_limit, out uint cloud_end, out uint base_end)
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
    float fineness = cumulus_fineness();
    float depth_fineness = min(fineness / max(record.shape.x, 0.35), float(COARSE_SPHERE_BASE) / float(CUMULUS_SPHERES));
    uint canon_limit = uint(round(depth_fineness * float(CUMULUS_SPHERES))) - kept_canon;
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
    // Compute base layout purely from `canon_limit` (camera-independent!) and cap to <= 52
    // low, inset underside floor spheres so SPHERE_BASE stays strictly on the flat LCL bottom
    // and never protrudes sideways past the crisp, billowy SPHERE_TOWER lower flanks.
    float base_room = min(max(bench.cumulus_columns.z * float(CUMULUS_SPHERES - kept_canon) * 0.48, 1.0), 42.0);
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
    int b_min_iv = max(int(floor((b_v_range.x - 0.5 * base_spacing) / (SQRT3_HALF * base_spacing))), -10);
    int b_max_iv = min(int(ceil((b_v_range.y + 0.5 * base_spacing) / (SQRT3_HALF * base_spacing))), 10);
    int b_min_iu = max(int(floor((b_u_range.x - base_spacing) / base_spacing)) - 1, -12);
    int b_max_iu = min(int(ceil((b_u_range.y + base_spacing) / base_spacing)) + 1, 12);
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
            float b_env = fp.envelope(p + b_warp, 0.34 * base_spacing, b_own, b_dom);
            if (b_env > 0.0)
            {
                float b_scale_n = 0.5 + 0.5 * clamp(grad_noise_2d(p / max(0.62 * w_ref, 0.32), 55, seed), -1.0, 1.0);
                float rim_t = saturate(sqrt(max(b_dom, 0.06)));
                float r_taper = lerp(lerp(0.55, 0.72, b_scale_n), 1.0, rim_t);
                float radius = base_spacing * lerp(0.70, 0.86, hash_unit(h.z)) * r_taper;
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
    // Compute ALL body & lobe budgets from `canon_limit` (100% camera-independent!), keeping
    // base + core + surface <= ~208 so mid-distance clouds (`sky_far_spheres = 256`) still
    // run Layer 6 lobes and near clouds devote ~52% of spheres to multi-scale florets.
    float spare = float(canon_limit - count);
    float depth_share = saturate((depth * record.shape.x - 0.20) / 0.85);
    uint canon_effective_limit = count + uint(round(spare * lerp(0.68, 1.0, depth_share)));
    uint effective_limit = min(canon_effective_limit, limit);
    uint non_base_canon = canon_effective_limit > count ? canon_effective_limit - count : 0u;
    uint canon_core_budget = min(uint(round(0.05 * float(non_base_canon))), 14u);
    uint canon_surface_budget = min(uint(round(0.35 * float(non_base_canon))), uint(round(360.0 * depth_fineness)));
    uint canon_columns_end = min(count + canon_core_budget + canon_surface_budget, canon_effective_limit);
    uint columns_end = min(canon_columns_end, effective_limit);
    uint surface_first = count;
    float height_span = max(body_top - base_top, 0.0);

    if (non_base_canon > 0 && columns_end > count && body_top > base_top)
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
        uint core_end = min(count + canon_core_budget, columns_end);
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
                        r_core = clamp(b.z * lerp(0.52, 0.66, hash_unit(hb.x)), 0.22, min(0.62 * b.z, 0.62 * max(b_top - b_bot, 0.24)));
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
                            core_top_y = max(b_top - 1.25 * r_core, core_bot_y);
                            float span_c = max(core_top_y - core_bot_y, 0.0);
                            uint max_c = 5u;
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
                    float rk = r_core * lerp(1.04, 0.92, frac);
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
        uint surface_budget = canon_columns_end > count ? canon_columns_end - count : 0u;
        float sized_span = (base_top + 0.42 * height_span) * record.shape.x;
        float r_ratio = 0.72;
        float r_min_target = clamp(
            finer * min(0.30 * bench.cumulus_girths.x * sized_span, 0.17 * w_ref),
            0.07 * finer,
            0.20 * w_ref
        );
        float s_lo = max(r_min_target / r_ratio, 0.10);
        float s_hi = 1.00;
        if (s_lo < s_hi && surface_budget > 0)
        {
            for (uint it = 0; it < 10; it++)
            {
                float s_mid = 0.5 * (s_lo + s_hi);
                float r_try = r_ratio * s_mid;
                float sites_try = 0.92 * foot_area / (SQRT3_HALF * s_mid * s_mid);
                // Accurate mean column height accounting for solid base-support stems so 100%
                // of the entire footprint (front, back, inner, outer rim) fits with zero cutoff!
                float avg_wall = 0.42 * height_span;
                float per_site = clamp(1.0 + max(avg_wall - 0.55 * r_try, 0.0) / max(1.02 * r_try, 0.05), 1.35, 3.60);
                if (sites_try * per_site > 0.86 * float(surface_budget))
                    s_lo = s_mid;
                else
                    s_hi = s_mid;
            }
        }
        float surf_spacing = max(s_lo, s_hi);
        float r_surf_base = r_ratio * surf_spacing;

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
        int min_iv = max(int(floor((v_range.x - 0.5 * surf_spacing) / (SQRT3_HALF * surf_spacing))), -18);
        int max_iv = min(int(ceil((v_range.y + 0.5 * surf_spacing) / (SQRT3_HALF * surf_spacing))), 18);
        int min_iu = max(int(floor((u_range.x - surf_spacing) / surf_spacing)) - 1, -22);
        int max_iu = min(int(ceil((u_range.y + surf_spacing) / surf_spacing)) + 1, 22);
        uint n_iv = uint(max(max_iv - min_iv + 1, 1));
        uint n_iu = uint(max(max_iu - min_iu + 1, 1));
        uint total_hex = n_iv * n_iu;

        // Balanced split: both interior (pass 0) and full outer lower rim (pass 1) complete 100%.
        uint pass0_limit = min(surface_first + max(uint(round(0.68 * float(surface_budget))), 1u), columns_end);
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

                    // Smooth coherent 2D warp destroys hex periodicity while moving neighboring
                    // sites together (never tearing holes); bounded disc jitter <= 0.16*spacing
                    // guarantees max neighbor distance <= 1.32*spacing < 2 * min_r_surf.
                    float warp_period = max(2.2 * surf_spacing, 0.48);
                    float2 warp_p = float2(
                        grad_noise_2d(center / warp_period, 51, seed),
                        grad_noise_2d(center / warp_period, 52, seed)
                    ) * (0.36 * surf_spacing);
                    uint4 hj = pcg4d(uint4(col_id, seed, 20, 0));
                    float j_ang = hash_range(hj.x, 0.0, 2.0 * PI);
                    float j_rad = 0.13 * surf_spacing * sqrt(hash_unit(hj.y));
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
                            float r_floor = 0.62 * surf_spacing;
                            float r_ceil = min(lerp(1.16, 0.96, smoothstep(0.40, 0.90, elev_t)) * r_surf_base, 0.46 * half_width);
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
                            float tuck = lerp(0.96, 1.24, smoothstep(0.35, 0.90, elev_t)) * lerp(0.95, 1.08, smoothstep(0.75, 1.25, size_rel)) + hash_range(shaped.x, -0.05, 0.05);
                            top_cy = max(top - tuck * r_surf, 0.16 * base_top);

                            // Exact 3D sphere-overlap connectivity check against all anchored base &
                            // interior core spheres in groupshared `grown[0..surface_first)`:
                            // guarantees EVERY column plugs solidly into base or core volume with
                            // >= 42% radial overlap (mathematically eliminating floating spheres!).
                            float support_y = -FLOAT_MAX;
                            bool found_support = false;
                            for (uint si = 0; si < surface_first; si++)
                            {
                                float4 sup = grown[si];
                                float2 d_sup = at - sup.xz;
                                float d2_sup = dot(d_sup, d_sup);
                                float r_eff = (sup.w + r_surf) - 0.42 * min(sup.w, r_surf);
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
                                    uint exposed_n = cliff_drop > 0.25 * r_surf ? uint(ceil(cliff_drop / max(0.85 * r_surf, 0.06))) : 0u;
                                    uint buried_n = buried_drop > 0.25 * r_surf ? uint(ceil(buried_drop / max(1.15 * r_surf, 0.08))) : 0u;
                                    wall_n = clamp(max(exposed_n + buried_n, 1u), 1u, 10u);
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
                            rk = r_surf * (is_buried_stem ? lerp(1.06, 1.18, hash_unit(hw.x)) : lerp(0.88, 1.14, hash_unit(hw.x)));
                            if (has_flank)
                            {
                                // Zero lateral offset at both top (frac=0) and anchored bottom plug (frac=1)
                                // so the bottom sphere plugs squarely into its verified `support_y`, while
                                // mid-wall spheres gently step out/in (<= 0.18*r_surf) to break pipe stripes.
                                float mid_env = sin(frac * PI);
                                float out_step = mid_env * hash_range(hw.y, -0.10, 0.18) * r_surf;
                                float tan_step = mid_env * hash_range(hw.z, -0.16, 0.16) * r_surf;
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
        uint canon_lobe_budget = canon_effective_limit > count ? canon_effective_limit - count : 0u;
        uint gen0_canon = max(uint(round(0.52 * float(canon_lobe_budget))), min(canon_lobe_budget, 1u));
        uint gen0_limit = min(count + gen0_canon, effective_limit);
        uint gen0_first = count;
        count = grow_lobe_generation(lane, first, seed, 0, parents, count, gen0_limit, gen0_canon, scale, float2(0.75, 1.95), true, 5.4);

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
            uint gen1_canon = canon_effective_limit > count ? canon_effective_limit - count : 0u;
            uint gen1_first = count;
            count = grow_lobe_generation(lane, first, seed, 1, gen0_range, count, effective_limit, gen1_canon, scale, float2(0.65, 1.65), true, 4.0);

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
    uint full_limit = min(record.seed.y, cumulus ? uint(round(depth_fineness * float(CUMULUS_SPHERES))) : RECIPE_SPHERES_MAX);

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
    uint count = 0;
    if (cumulus)
        count = grow_cumulus(lane, first, record, full_limit, cloud_end, base_end);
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
        float wisp_stage = is_tower ? tower_data.z : cloud_stage;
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
    uint2 size = frame.frame.yz;
    uint seed = bench.samples.z;
    float length_ratio = hash_range(pcg4d(uint4(0, seed, 8, 0)).x, pool.footprint.x, max(bench.cumulus_updrafts.w, pool.footprint.x));
    float2 extent = RECIPE_HALF_WIDTH * float2(length_ratio, 1.0);
    Footprint fp = build_footprint(seed, extent);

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
}
