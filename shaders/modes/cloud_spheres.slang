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
RWStructuredBuffer<float2> sphere_bands_target;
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
// keeping thread-local memory at zero.
static groupshared float4 cap_axis[CLOUD_SPHERES_MAX];

static const uint NO_GROUP = 0xffffffff;
// 3 less the root of 5: the golden angle over pi.
static const float GOLDEN_TURN = 0.7639320225002103;
// Max radial jitter of a hex-lattice pulse centre, as a share of lattice spacing S.
// Provable pairwise separation between any two pulse axes: >= (1 - 2 * HEX_JITTER) * S = 0.52 * S.
static const float HEX_JITTER = 0.24;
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

// The cover's patches at `tile` of the sky's grid, from 0 in a gap to 1 in a patch's
// middle: values drawn at the points of a lattice `width` tiles apart, blended
// smoothly between them.
float cover_patch(float2 tile, float width, uint seed)
{
    float2 at = tile / width;
    float2 cell = floor(at);
    float2 within = at - cell;
    within = within * within * (3.0 - 2.0 * within);
    float corners[4];
    for (uint k = 0; k < 4; k++)
        corners[k] = hash_unit(pcg4d(uint4(uint2(int2(cell) + int2(k & 1, k >> 1)), 2, seed)).x);
    return lerp(lerp(corners[0], corners[1], within.x), lerp(corners[2], corners[3], within.x), within.y);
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
    float2 camera = to_bench(frame.camera_position.xyz).xz;
    int2 tile = sky_tile(camera) - int(side / 2) + int2(thread.x % side, thread.x / side);
    uint block = sky_block(tile);
    uint4 hash = pcg4d(uint4(uint2(tile), 0, pool.counts.y));
    uint4 drawn = pcg4d(uint4(uint2(tile), 1, pool.counts.y));
    float2 at = (float2(tile) + float2(hash.xy) / 4294967296.0) * edge + pool.drift.xy;
    float turn = float(hash.z) / 4294967296.0 * 2.0 * PI;
    float planet = PLANET_RADIUS / bench.origin.w;
    float size = drawn_size(pool.sizes.xyz, hash_unit(drawn.y));
    float share = saturate(pool.cover.x + pool.cover.y * (2.0 * cover_patch(float2(tile) + 0.5, pool.cover.z, pool.counts.y) - 1.0));
    bool holds = hash_unit(drawn.x) < share;
    CloudRecord record;
    float scale = pool.sky.z * size;
    float curve = dot(at, at) / (2.0 * planet);
    // A cumulus's recipe origin is its base, where the rows of the recipe's own lie
    // lowest; the planet's curve over a cloud is a few metres.
    bool cumulus = sky_cumulus();
    float4 shape = float4(pool.cover.w, 0.0, 0.0, 0.0);
    if (cumulus)
    {
        uint4 drawn_class = pcg4d(uint4(uint2(tile), 4, pool.counts.y));
        uint classes_drawn = uint(pool.footprint.z);
        float2 widths = pool.classes[0].xy;
        for (uint k = 1; k < classes_drawn; k++)
            widths = float2(min(widths.x, pool.classes[3 * k].x), max(widths.y, pool.classes[3 * k].y));
        float width = drawn_size(float3(widths, pool.sizes.z), hash_unit(drawn_class.x));
        uint holding[CUMULUS_CLASSES];
        uint held = 0;
        for (uint k = 0; k < classes_drawn; k++)
        {
            if (width >= pool.classes[3 * k].x && width <= pool.classes[3 * k].y)
                holding[held++] = k;
        }
        uint kind = holding[min(uint(hash_unit(drawn_class.y) * float(held)), held - 1)];
        float4 turrets = pool.classes[3 * kind + 2];
        float turret_width = min(lerp(turrets.x, turrets.y, hash_unit(drawn_class.z)), width);
        scale = 0.5 * width / RECIPE_HALF_WIDTH;
        size = scale / pool.sky.z;
        float2 depths = pool.classes[3 * kind].zw;
        float2 per_width = pool.classes[3 * kind + 1].xy;
        float shallowest = 1.0 - bench.cumulus_domes.z;
        float depth = bench.cumulus_sides.w * clamp(width * lerp(shallowest * per_width.x, per_width.y, hash_unit(drawn_class.w)), shallowest * depths.x, depths.y);
        shape = float4(pool.cover.w, float(kind), depth, turret_width);
    }
    record.place = float4(at.x, pool.sky.y + ROW_DEPTH * ((cumulus ? 0.0 : scale) - pool.sky.z) - curve, at.y, scale);
    if (cumulus)
    {
        uint4 water = pcg4d(uint4(uint2(tile), 3, pool.counts.y));
        float droplets = exp(lerp(log(pool.droplets.x), log(pool.droplets.y), hash_unit(water.z)));
        cloud_profiles_target[block] = float4(record.place.y, lerp(pool.water.x, pool.water.y, hash_unit(water.x)), droplets, lerp(pool.water.z, pool.water.w, hash_unit(water.y)));
    }
    // A cloud as many times larger looks as large from as many times farther.
    float away = distance(at, camera) / size;
    float thinned = away <= pool.far.x ? 0.0 : away >= pool.far.y ? 1.0 : (away - pool.far.x) / (pool.far.y - pool.far.x);
    float spheres = lerp(float(CLOUD_SPHERES_MAX), pool.far.z, thinned);
    float whole = ceil(spheres);
    record.turn = float4(cos(turn), sin(turn), 0.0, spheres - (whole - 1.0));
    record.seed = uint4(hash.w, holds ? uint(whole) : 0, pool.counts.w, 0);
    float span = log(pool.sizes.y / pool.sizes.x);
    record.shape = cumulus ? shape : float4(pool.cover.w, span > 0.0 ? log(size / pool.sizes.x) / span : 0.0, 0.0, 0.0);
    CloudRecord held = cloud_records_target[block];
    bool same = all(held.place == record.place) && all(held.turn == record.turn) && all(held.seed == record.seed) && all(held.shape == record.shape);
    cloud_grows_target[block] = !same || block % pool.grow.y == pool.grow.x ? 1 : 0;
    cloud_records_target[block] = record;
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
static const uint THERMALS_MAX = 8;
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
    return pow(saturate(1.0 - out_r * out_r), bench.cumulus_domes.y);
}

struct Footprint
{
    float4 thermals[THERMALS_MAX];
    float rises[THERMALS_MAX];
    float2 apexes[THERMALS_MAX];
    float tallest;
    uint count;

    // The runs along x the thermals cover at `z`, each `shrink` short of its
    // thermal's rim, merged where they overlap, in order; how many.
    uint runs(float z, float shrink, out float2 merged[THERMALS_MAX])
    {
        uint found = 0;
        for (uint k = 0; k < count; k++)
        {
            float4 thermal = thermals[k];
            float across = (z - thermal.y) / thermal.w;
            float half_run = (thermal.z - shrink) * sqrt(saturate(1.0 - across * across));
            if (half_run <= 0.0)
                continue;
            uint at = found++;
            for (; at > 0 && merged[at - 1].x > thermal.x - half_run; at--)
                merged[at] = merged[at - 1];
            merged[at] = float2(thermal.x - half_run, thermal.x + half_run);
        }
        uint kept = 0;
        for (uint k = 0; k < found; k++)
        {
            if (kept > 0 && merged[k].x <= merged[kept - 1].y)
                merged[kept - 1].y = max(merged[kept - 1].y, merged[k].y);
            else
                merged[kept++] = merged[k];
        }
        return kept;
    }

    // Whether 2D point `p` lies inside any thermal ellipse shrunk by `shrink`.
    bool inside_shrunk(float2 p, float shrink)
    {
        for (uint k = 0; k < count; k++)
        {
            float4 thermal = thermals[k];
            float2 half_ext = thermal.zw - shrink;
            if (half_ext.x <= 0.0 || half_ext.y <= 0.0)
                continue;
            float2 rel = (p - thermal.xy) / half_ext;
            if (dot(rel, rel) <= 1.0)
                return true;
        }
        return false;
    }

    // Analytical merged dome height in [0, 1] at 2D point `p` (0 outside all thermals),
    // plus the owning thermal index `owner` and its normalized `dome_val`.
    float envelope(float2 p, float margin, out uint owner, out float dome_val)
    {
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
        return best;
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

// Build a cumulus's merged thermal footprint using stateless hashes.
Footprint build_footprint(uint seed, inout float2 extent)
{
    Footprint fp;
    uint most = clamp(uint(round(bench.cumulus_updrafts.x)), 1, THERMALS_MAX);
    uint least = (most + 1) / 2;
    uint4 h0 = pcg4d(uint4(0, seed, 1, 0));
    fp.count = least + (h0.x % (most - least + 1));
    float spacing = hash_range(h0.y, bench.cumulus_footprints.w, bench.cumulus_updrafts.y);
    float shares[THERMALS_MAX];
    float total = 0.0;
    for (uint k = 0; k < fp.count; k++)
    {
        uint4 hk = pcg4d(uint4(k, seed, 2, 0));
        shares[k] = lerp(-log(max(1.0 - hash_unit(hk.x), 1e-6)), 1.0, bench.cumulus_footprints.z);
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
    for (uint k = 0; k < fp.count; k++)
    {
        float radius = sqrt(shares[k] / total);
        float2 middle = 0.0;
        if (k > 0)
        {
            uint4 hk = pcg4d(uint4(k, seed, 3, 0));
            bool chained = hash_unit(hk.x) < bench.cumulus_footprints.x;
            uint earlier = hk.y % k;
            float4 on = fp.thermals[chained ? k - 1 : earlier];
            float turn = hash_range(hk.z, 0.0, 2.0 * PI);
            middle = on.xy + (on.z + spacing * radius) * float2(cos(turn), sin(turn));
        }
        fp.thermals[k] = float4(middle, radius, radius);
        low = min(low, middle - radius);
        high = max(high, middle + radius);
    }
    bool across = high.y - low.y > high.x - low.x;
    float2 middle = across ? 0.5 * (low + high).yx : 0.5 * (low + high);
    float2 spread = across ? 0.5 * (high - low).yx : 0.5 * (high - low);
    float lying = extent.y * spread.x / max(spread.y, 1e-4);
    extent.x = min(max(lerp(lying, extent.x, bench.cumulus_footprints.y), lying), extent.y * max(bench.cumulus_updrafts.w, pool.footprint.x));
    float2 stretch = extent / max(spread, 1e-4);
    fp.tallest = 0.0;
    for (uint k = 0; k < fp.count; k++)
    {
        float4 th = fp.thermals[k];
        fp.thermals[k] = float4(((across ? th.yx : th.xy) - middle) * stretch, th.zw * stretch);
    }
    for (uint k = 0; k < fp.count; k++)
    {
        float4 th = fp.thermals[k];
        uint4 drawn = pcg4d(uint4(k, seed, 4, 0));
        fp.rises[k] = sqrt(th.z * th.w / max(fp.thermals[0].z * fp.thermals[0].w, 1e-6)) * (1.0 - bench.cumulus_updrafts.z * hash_unit(drawn.x));
        fp.tallest = max(fp.tallest, fp.rises[k]);
        float turn = 2.0 * PI * hash_unit(drawn.z);
        fp.apexes[k] = bench.cumulus_domes.x * sqrt(hash_unit(drawn.y)) * float2(cos(turn), sin(turn));
    }
    return fp;
}

// Compute how many spheres a column will emit (exact, register-only, no memory writes).
uint count_column_spheres(float bottom, float width, float top, float swell, float4 sway)
{
    float of_width = 1.0 / (1.0 + sway.z);
    float radius = of_width * width;
    float first_y = bottom + radius;
    float y = first_y;
    uint added = 0;
    for (uint k = 0; k < COLUMN_SPHERES_MAX; k++)
    {
        float rise = radius * sway.w;
        float way = saturate((y + rise - first_y) / max(top - first_y, 1e-5));
        float next = of_width * width * (1.0 + swell * (swell < 0.0 ? way * way : way));
        bool last = y + rise + next >= top || k + 1 == COLUMN_SPHERES_MAX;
        added++;
        if (last)
            break;
        y += rise;
        radius = next;
    }
    return added;
}

// Emit a single column's spheres directly into slots [start .. start + limit_n - 1],
// tagging summit and exposed outer-flank spheres with analytical cap axes so later
// lobe passes need zero overlap checks.
void emit_column(
    uint first,
    uint start,
    uint limit_n,
    uint seed,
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
    float of_width = 1.0 / (1.0 + sway.z);
    float radius = of_width * width;
    float first_y = bottom + radius;
    float3 at = float3(foot.x, first_y, foot.z);
    float turn = 2.0 * PI * hash_unit(pcg4d(uint4(start, seed, 7, 0)).x);
    bool has_flank = dot(flank_out_dir, flank_out_dir) > 0.25;

    for (uint k = 0; k < limit_n && k < COLUMN_SPHERES_MAX; k++)
    {
        float rise = radius * sway.w;
        float way = saturate((at.y + rise - first_y) / max(top - first_y, 1e-5));
        float next = of_width * width * (1.0 + swell * (swell < 0.0 ? way * way : way));
        bool last = (at.y + rise + next >= top) || (k + 1 == COLUMN_SPHERES_MAX) || (k + 1 == limit_n);
        if (last)
            at.y = max(top - radius, first_y);
        float4 sphere = float4(at + sway.z * radius * float3(cos(turn), 0.0, sin(turn)), radius);
        uint slot = start + k;
        grown[slot] = sphere;
        cloud_parents_target[first + slot] = NO_PARENT;
        sphere_parts_target[first + slot] = part;
        sphere_towers_target[first + slot] = tower_data;

        // Analytical cap tagging (zero overlap checks!):
        // - Summit sphere: upper dome cap aligned with analytical cloud surface normal
        // - Exposed outer flank sphere: horizontal outward arc (provably clears k-1 and k+1)
        // - Interior column sphere: buried, grows 0 lobes
        if (last)
            cap_axis[slot] = float4(summit_normal, 1.05);
        else if (has_flank && sphere.y + 0.30 * radius > flank_exposed_from_y)
            cap_axis[slot] = float4(flank_out_dir.x, 0.0, flank_out_dir.y, -0.62);
        else
            cap_axis[slot] = float4(0.0);

        if (last)
            break;
        at += rise * float3(sway.x, 1.0, sway.y);
        radius = next;
        turn += PI * GOLDEN_TURN;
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
    float scale,
    float2 radius_range,
    bool is_cumulus,
    float lobes_per_summit)
{
    if (parents.y == 0 || count >= gen_limit)
        return count;

    uint budget = gen_limit - count;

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
                float4 lobe_s = float4(parent_s.xyz + ATTACHMENT * parent_s.w * dir, r_child);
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

    // Reserve slots at the end for detached fractus shreds.
    float widest_class = 0.0;
    for (uint k = 0; k < uint(pool.footprint.z); k++)
        widest_class = max(widest_class, pool.classes[3 * k].y);
    float drawn_shreds = hash_unit(pcg4d(uint4(0, seed, 5, 0)).x);
    uint shreds = uint(bench.cumulus_fractus.x * 2.0 * RECIPE_HALF_WIDTH * scale / max(widest_class, 1e-4) * drawn_shreds + hash_unit(pcg4d(uint4(1, seed, 5, 0)).x));
    uint kept = shreds * FRACTUS_SPHERES * full_limit / CLOUD_SPHERES_MAX;
    uint limit = full_limit - min(kept, full_limit);

    // 1. Build merged thermal footprint (<= 8 ellipses, register-only).
    float4 counts = pool.classes[3 * kind + 1];
    float4 turrets = pool.classes[3 * kind + 2];
    float length_ratio = hash_range(pcg4d(uint4(0, seed, 8, 0)).x, pool.footprint.x, max(bench.cumulus_updrafts.w, pool.footprint.x));
    float2 extent = RECIPE_HALF_WIDTH * float2(length_ratio, 1.0);
    Footprint fp = build_footprint(seed, extent);

    // 2. Solve base sphere size `flat` and emit base spheres in parallel on a bounded-jitter
    //    staggered lattice (provably non-overlapping, zero serial row stepping).
    float flat_wanted = min(depth / ROW_TOP, bench.cumulus_shape.x * hash_unit(pcg4d(uint4(0, seed, 3, 0)).x));
    float base_room = max(bench.cumulus_columns.z * float(limit), 1.0);
    float flat_most = min(0.5 * min(fp.thermals[0].z, fp.thermals[0].w) / VARIED_ROW_RADIUS, 1.0);
    float flat = max(flat_most, 0.15);
    float2 runs[THERMALS_MAX];
    uint rows = ROWS;
    for (uint fits = 0; fits <= BASE_FITS; fits++)
    {
        rows = max(1u, 1u + uint(round(2.0 * max(extent.y - flat * VARIED_ROW_RADIUS, 0.0) / max(ROW_APART * flat, 1e-4))));
        if (fits == BASE_FITS)
            break;
        float row_spheres_lane = 0.0;
        for (uint r = lane; r < rows; r += GROW_THREADS)
        {
            uint run_count = fp.runs(ROW_APART * flat * (float(r) - 0.5 * float(rows - 1)), flat * VARIED_ROW_RADIUS, runs);
            for (uint k = 0; k < run_count; k++)
                row_spheres_lane += (runs[k].y - runs[k].x) / (0.5 * (ROW_STEPS.x + ROW_STEPS.y) * VARIED_ROW_RADIUS * flat) + 0.5;
        }
        float row_spheres = WaveActiveSum(row_spheres_lane);
        flat = min(max(flat_wanted, flat * sqrt(max(row_spheres, 1.0) / base_room)), flat_most);
    }

    float dx = 0.5 * (ROW_STEPS.x + ROW_STEPS.y) * VARIED_ROW_RADIUS * flat;
    float dz = ROW_APART * flat;
    uint cols = max(1u, 1u + uint(ceil(2.0 * extent.x / max(dx, 1e-4))));
    uint grid_cells = rows * cols;
    uint base_cap = min(max(uint(round(base_room)), 1u), limit);
    uint base = 0;

    for (uint start = 0; start < grid_cells && base < base_cap; start += GROW_THREADS)
    {
        uint idx = start + lane;
        bool valid = false;
        float4 sphere = 0.0;
        if (idx < grid_cells)
        {
            uint r = idx / cols;
            uint c = idx % cols;
            uint4 h = pcg4d(uint4(idx, seed, 10, 0));
            float z0 = dz * (float(r) - 0.5 * float(rows - 1));
            float stagger = ((r & 1u) != 0) ? 0.5 * dx : 0.0;
            float x0 = -extent.x + stagger + (float(c) + 0.5) * dx;
            float x = x0 + (hash_unit(h.x) - 0.5) * 0.36 * dx;
            float z = z0 + (hash_unit(h.y) - 0.5) * 0.30 * dz;
            if (fp.inside_shrunk(float2(x, z), flat * VARIED_ROW_RADIUS))
            {
                float radius = flat * lerp(ROW_RADII.x, ROW_RADII.y, hash_unit(h.z));
                float y = ROW_HEIGHT * radius + flat * lerp(-ROW_DIP, ROW_DIP, hash_unit(h.w));
                sphere = float4(x, y, z, radius);
                valid = true;
            }
        }
        uint slot = base + WavePrefixCountBits(valid);
        if (valid && slot < base_cap)
        {
            grown[slot] = sphere;
            // Cache base undulation hash in cap_axis[slot].x (base spheres have cap_axis.w == 0).
            cap_axis[slot] = float4(hash_unit(pcg4d(uint4(slot, seed, 0, 0)).z), 0.0, 0.0, 0.0);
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
            cap_axis[0] = float4(hash_unit(pcg4d(uint4(0, seed, 0, 0)).z), 0.0, 0.0, 0.0);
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
        sphere.y += weighed.x / max(weighed.w, FLOAT_MIN) * (1.0 - ROW_HEIGHT) * sphere.w;
        grown[k] = sphere;
        cloud_parents_target[first + k] = NO_PARENT;
        radius_sum_lane += sphere.w;
        base_top_lane = max(base_top_lane, sphere.y + sphere.w);
    }
    float radius_sum = WaveActiveSum(radius_sum_lane);
    float base_top = WaveActiveMax(base_top_lane);
    float dilution = pool.droplets.w * scale;
    float smoothing = pool.droplets.z * scale * radius_sum / float(max(base, 1u));
    float4 body_part = float4(dilution * extent.y, 0.0, scale, SPHERE_TOWER);
    float4 base_part = float4(body_part.x, smoothing, flat * scale, SPHERE_BASE);
    for (uint k = lane; k < base; k += GROW_THREADS)
        sphere_parts_target[first + k] = base_part;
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
    uint columns_end = max(uint((1.0 - bench.cumulus_columns.w) * float(limit)), count);
    uint body_budget = columns_end - count;

    if (body_budget > 0 && body_top > base_top)
    {
        // Choose unified hex spacing S so that:
        // (a) Provable clearance (1 - 2 * HEX_JITTER) * S >= pulse clearance scale
        // (b) Total columns cover the whole footprint cleanly within `body_budget`
        float area_est = 0.0;
        float w_sum = 0.0;
        for (uint k = 0; k < fp.count; k++)
        {
            float a = PI * fp.thermals[k].z * fp.thermals[k].w;
            area_est += a;
            w_sum += a * min(fp.thermals[k].z, fp.thermals[k].w);
        }
        float w_ref = w_sum / max(area_est, 1e-4);
        // Merged ellipses overlap roughly ~22%.
        float foot_area = min(area_est * 0.78, 3.2 * extent.x * extent.y);
        float s_phys = 0.85 * bench.cumulus_columns.x * w_ref / (1.0 - 2.0 * HEX_JITTER);
        float mean_col_h = base_top + 0.55 * (body_top - base_top);
        float mean_r = max(min(bench.cumulus_girths.x * mean_col_h, w_ref) / (1.0 + bench.cumulus_pulses.z), 0.12);
        float est_spheres_per_col = clamp(mean_col_h / max(mean_r * bench.cumulus_girths.z, 0.15), 2.5, 7.0);
        float target_cols = max(float(body_budget) / est_spheres_per_col, 3.0);
        float s_budget = sqrt(foot_area / (SQRT3_HALF * target_cols));
        float spacing = max(s_phys, 0.82 * s_budget);

        // Anchor rotated hex lattice at thermal 0's apex so site (0, 0) always lands at the
        // primary peak, with random per-cloud orientation in [0, pi/3) to prevent any grid feel.
        float2 anchor = fp.thermals[0].xy + fp.apexes[0] * fp.thermals[0].zw;
        float rot = hash_range(pcg4d(uint4(2, seed, 8, 0)).x, 0.0, PI / 3.0);
        float cr = cos(rot);
        float sr = sin(rot);
        float2 axis_u = float2(cr, sr);
        float2 axis_v = float2(-sr, cr);

        // Bounding extent of [-extent, +extent] in rotated frame around `anchor`.
        float2 corner_span = abs(anchor) + extent;
        float half_u = abs(cr) * corner_span.x + abs(sr) * corner_span.y + spacing;
        float half_v = abs(sr) * corner_span.x + abs(cr) * corner_span.y + spacing;
        int max_iv = min(int(ceil(half_v / (SQRT3_HALF * spacing))), 6);
        int max_iu = min(int(ceil(half_u / spacing)) + 1, 8);
        uint n_iv = uint(2 * max_iv + 1);
        uint n_iu = uint(2 * max_iu + 1);
        uint total_hex = n_iv * n_iu;
        float height_span = body_top - base_top;

        // Two-pass priority: Pass 0 emits core columns (dom >= 0.55) across ALL thermals
        // first so no thermal peak is ever clipped; Pass 1 emits lower flank columns.
        for (uint pass = 0; pass < 2 && count < columns_end; pass++)
        {
            for (uint start = 0; start < total_hex && count < columns_end; start += GROW_THREADS)
            {
                uint idx = start + lane;
                uint col_spheres = 0;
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

                if (idx < total_hex)
                {
                    int iv = int(idx / n_iu) - max_iv;
                    int iu = int(idx % n_iu) - max_iu;
                    // Hex lattice center in rotated basis.
                    float u_pos = (float(iu) + ((iv & 1) != 0 ? 0.5 : 0.0)) * spacing;
                    float v_pos = float(iv) * SQRT3_HALF * spacing;
                    float2 center = anchor + u_pos * axis_u + v_pos * axis_v;

                    // Bounded disc jitter ||delta|| <= HEX_JITTER * spacing:
                    // guarantees ||p_i - p_j|| >= (1 - 2 * HEX_JITTER) * spacing for ALL pairs!
                    uint4 hj = pcg4d(uint4(uint(iu + 64) + 256u * uint(iv + 64), seed, 20, 0));
                    float j_ang = hash_range(hj.x, 0.0, 2.0 * PI);
                    float j_rad = HEX_JITTER * spacing * sqrt(hash_unit(hj.y));
                    at = center + j_rad * float2(cos(j_ang), sin(j_ang));

                    uint owner;
                    float dom;
                    float margin = 0.18 * spacing;
                    float env_h = fp.envelope(at, margin, owner, dom);
                    bool in_pass = (pass == 0) ? (dom >= 0.55) : (dom < 0.55);

                    if (env_h > 0.0 && in_pass)
                    {
                        float4 th = fp.thermals[owner];
                        float half_width = min(th.z, th.w);
                        // Only the single hex cell right over a thermal's apex gets full core
                        // size = 1.0; surrounding cells draw freely across [cumulus_shape.z, 1.0]
                        // for crisp, stepped, turbulent cumulus silhouettes instead of uniform domes.
                        float2 apex_world = th.xy + fp.apexes[owner] * th.zw;
                        bool is_apex_core = distance(center, apex_world) < 0.58 * spacing;
                        float size = is_apex_core ? 1.0 : lerp(bench.cumulus_shape.z, 1.0, hash_unit(hj.z));

                        top = base_top + height_span * env_h * size;
                        uint4 shaped = pcg4d(uint4(uint(iu + 64) + 256u * uint(iv + 64), seed, 21, 0));
                        float girth = hash_unit(shaped.w) < bench.cumulus_girths.y
                            ? lerp(bench.cumulus_girths.x, 0.5, hash_unit(shaped.w) / max(bench.cumulus_girths.y, 1e-5))
                            : bench.cumulus_girths.x;
                        width = min(girth * top, half_width);

                        if (top > base_top + width * (1.0 - ROW_HEIGHT))
                        {
                            sway = float4(bench.cumulus_pulses.w * hash_unit(shaped.z) * downwind, bench.cumulus_pulses.z, bench.cumulus_girths.z);
                            part = float4(body_part.x, 0.0, bench.sky_shape.z * scale * width / ((1.0 + sway.z) * VARIED_TOWER_RADIUS), SPHERE_TOWER);
                            spent = 1.0 - (top - base_top) / max(height_span, 1e-4);
                            swell = hash_unit(shaped.x) < bench.cumulus_pulses.x
                                ? bench.cumulus_domes.w * hash_unit(shaped.y)
                                : -bench.cumulus_pulses.y * hash_unit(shaped.y);
                            col_spheres = count_column_spheres(0.0, width, top, swell, sway);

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
                                // Neighbouring pulses average ~0.70 of the full dome envelope, so taller
                                // core columns expose their upper flanks into open sky too.
                                flank_from_y = base_top + height_span * nb_env * 0.72;
                            }
                        }
                    }
                }

                uint slot_base = count + WavePrefixSum(col_spheres);
                uint added = WaveActiveSum(col_spheres);
                if (col_spheres > 0 && slot_base < columns_end)
                {
                    uint emit_n = min(col_spheres, columns_end - slot_base);
                    emit_column(first, slot_base, emit_n, seed, float3(at.x, width, at.y), width, top, swell, sway, part, TOWER_BODY, spent, summit_normal, flank_out, flank_from_y);
                }
                count = min(count + added, columns_end);
            }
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
            t_part = float4(dilution * t_rad, 0.0, scale * t_rad / VARIED_TOWER_RADIUS, SPHERE_TOWER);
            t_age = hash_unit(pcg4d(uint4(t_idx, seed, 31, 0)).z);
            t_kind = t_idx == 0 ? TOWER_FIRST_TURRET : TOWER_TURRET;
            foot = float3(foot_xz.x, foot_y, foot_xz.y);
            col_spheres = count_column_spheres(foot_y - t_rad, t_rad, t_top, widening, float4(0.0, 0.0, 0.0, TOWER_RISE));
        }
        uint slot_base = count + WavePrefixSum(col_spheres);
        uint added = WaveActiveSum(col_spheres);
        if (col_spheres > 0 && slot_base < columns_end)
        {
            uint emit_n = min(col_spheres, columns_end - slot_base);
            emit_column(first, slot_base, emit_n, seed, foot, t_rad, t_top, widening, float4(0.0, 0.0, 0.0, TOWER_RISE), t_part, t_kind, t_age, t_norm, float2(0.0), FLOAT_MAX);
        }
        count = min(count + added, columns_end);
    }

    GroupMemoryBarrierWithWaveSync();

    // 6. Parallel constructive hierarchical cauliflower lobes (ZERO 96-probe loops,
    //    ZERO overlap scans, ZERO rejection loops!).
    uint2 parents = uint2(body_first, count - body_first);
    if (parents.y > 0 && count < limit)
    {
        uint lobe_budget = limit - count;
        // Generation 0: primary lobes on exposed column summits & outer flanks (~65% of lobe budget).
        uint gen0_limit = count + max(uint(round(0.65 * float(lobe_budget))), min(lobe_budget, 1u));
        uint gen0_first = count;
        count = grow_lobe_generation(lane, first, seed, 0, parents, count, gen0_limit, scale, float2(1.0, 2.0), true, 3.8);

        // Generation 1: secondary cauliflower puffs on Generation 0's outer caps (~remaining budget).
        uint2 gen0_range = uint2(gen0_first, count - gen0_first);
        if (gen0_range.y > 0 && count < limit)
        {
            uint gen1_first = count;
            count = grow_lobe_generation(lane, first, seed, 1, gen0_range, count, limit, scale, float2(1.0, 1.75), true, 2.4);

            // Generation 2: fine cauliflower detail if slots still remain.
            uint2 gen1_range = uint2(gen1_first, count - gen1_first);
            if (gen1_range.y > 0 && count < limit)
                count = grow_lobe_generation(lane, first, seed, 2, gen1_range, count, limit, scale, float2(1.0, 1.5), true, 1.5);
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
                // Stratified bearings around [0, 2pi) keep shreds naturally spaced around the cloud.
                float turn = (float(s) + 0.15 + 0.70 * hash_unit(hs.x)) * (2.0 * PI / float(max_shreds));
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
    count = grow_lobe_generation(lane, first, seed, 0, uint2(0, row_count), count, min(count + uint(wanted[0]), limit), 1.0, grow_steps[0].radii, false, 2.0);
    count = grow_lobe_generation(lane, first, seed, 1, towers, count, min(count + uint(wanted[1]), limit), 1.0, grow_steps[1].radii, false, 2.5);
    uint step2_first = count;
    count = grow_lobe_generation(lane, first, seed, 2, uint2(step0_first, count - step0_first), count, min(count + uint(wanted[2]), limit), 1.0, grow_steps[2].radii, false, 3.0);
    count = grow_lobe_generation(lane, first, seed, 3, uint2(step2_first, count - step2_first), count, min(count + uint(wanted[3]), limit), 1.0, grow_steps[3].radii, false, 2.5);

    return count;
}

// Where `sphere`'s surface may lie, of the part `part`, a wave's lanes each probing a
// point of it: the least and the most the coarsest scale of its cloud's billows moves
// its surface, over points spread evenly on it, which every reading of that scale on
// the sphere is then held to; and with what the finer scales may add either way. A
// sphere small beside the scale's billows sees little of them, and so its band is
// narrow.
float2 sphere_band(CloudRecord cloud, float4 sphere, float4 part, uint probe)
{
    // A cumulus's spheres blend with their neighbours, which reaches out by the most
    // of the blend, and its base's edge fades over its fringe: `part_reach`.
    float reach = part_reach(part);
    if (cloud.seed.z == 0)
        return float2(0.0, reach);
    // In the sphere's billows' own units.
    float deep = billow_deepening(part.z);
    float shift = billow_shift(0, cloud.seed.x, (cloud.to_recipe(sphere.xyz) * cloud.place.w + sphere.w * fibonacci_direction(probe, GROW_THREADS)) / part.z, UNHELD, billow_scales.stretch.w, 0.0, deep).w;
    float2 shifted = float2(WaveActiveMin(shift), WaveActiveMax(shift));
    float2 rest = billow_reach(1, cloud.seed.z, billow_scales.stretch.w, deep);
    float2 band = part.z * float2(shifted.x - rest.x, shifted.y + rest.y);
    // A base's bottom moves by its wisps either way, and its upper flanks billow. A
    // cumulus's tower's billows lean out less where it is aged, down to not at all,
    // which moves its surface in by as much as the lean moved it out.
    float wisp = part.w == SPHERE_BASE ? part.z * wisp_reach(0, cloud.seed.z, deep) : 0.0;
    float unleaned = sky_cumulus() && part.w == SPHERE_TOWER ? billow_scales.stretch.w * part.z * wisp_reach(0, cloud.seed.z, deep) : 0.0;
    return float2(min(band.x - unleaned, -wisp), max(band.y, wisp) + reach);
}

[shader("compute")]
[numthreads(GROW_THREADS, 1, 1)]
[require(spvGroupNonUniform, spvGroupNonUniformVote, spvGroupNonUniformArithmetic, spvGroupNonUniformBallot)]
void grow(uint3 group: SV_GroupID, uint lane: SV_GroupIndex)
{
    if (group.x >= pool.counts.x || cloud_grows_target[group.x] == 0)
        return;
    CloudRecord record = cloud_records[group.x];
    uint first = CLOUD_SPHERES_MAX * group.x;
    bool cumulus = sky_cumulus();
    uint full_limit = min(record.seed.y, cumulus ? CLOUD_SPHERES_MAX : RECIPE_SPHERES_MAX);

    // Fast path for empty sky tiles: zero slots in 8 vectorized writes per lane and exit.
    if (full_limit == 0)
    {
        for (uint k = lane; k < CLOUD_SPHERES_MAX; k += GROW_THREADS)
        {
            cloud_spheres_target[first + k] = float4(0.0);
            cloud_parents_target[first + k] = NO_PARENT;
        }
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
    // (8 spheres per lane, single coalesced VRAM write!) + AABB reduction.
    float3 low = FLOAT_MAX;
    float3 high = -FLOAT_MAX;
    for (uint k = lane; k < CLOUD_SPHERES_MAX; k += GROW_THREADS)
    {
        float4 sphere = k < count ? grown[k] : float4(0.0);
        float3 turned = float3(record.turn.x * sphere.x + record.turn.y * sphere.z, sphere.y, record.turn.x * sphere.z - record.turn.y * sphere.x);
        float4 placed = float4(record.place.xyz + record.place.w * turned, record.place.w * sphere.w);
        cloud_spheres_target[first + k] = placed;
        grown[k] = placed;
        if (k >= count)
        {
            cloud_parents_target[first + k] = NO_PARENT;
            continue;
        }
        if (k < cloud_end)
        {
            low = min(low, placed.xyz - placed.w);
            high = max(high, placed.xyz + placed.w);
        }
        if (cumulus && sphere_parts_target[first + k].w == SPHERE_TOWER)
        {
            float4 tower_data = sphere_towers_target[first + k];
            sphere_towers_target[first + k] = float4(record.place.y + record.place.w * tower_data.x, 1.0 / max(record.place.w * (tower_data.y - tower_data.x), 1e-5), tower_data.zw);
        }
    }
    low = WaveActiveMin(low);
    high = WaveActiveMax(high);
    GroupMemoryBarrierWithWaveSync();
    for (uint k = 0; k < count; k++)
    {
        uint index = first + k;
        float2 band = sphere_band(record, grown[k], cumulus ? sphere_parts_target[index] : float4(0.0, 0.0, record.place.w, 0.0), lane);
        if (lane == 0)
            sphere_bands_target[index] = band;
    }
    if (lane != 0)
        return;
    cloud_sizes_target[group.x] = count;
    cloud_boxes_target[group.x] = count > 0 ? float4(0.5 * (low + high), 0.5 * distance(low, high)) : float4(record.place.xyz, 0.0);
}
