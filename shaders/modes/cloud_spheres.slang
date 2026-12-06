// Makes the clouds' spheres each frame (src/render/clouds/Spheres.zig,
// clouds/sphere_pool.slang): `place_clouds` writes the records of a sky of clouds,
// where the host has not placed them, `grow` grows every cloud's spheres, and
// `measure_bands` finds how far each sphere's billows move its surface.
//
// `grow` runs a group of threads to a cloud, from its seed alone: rows of large
// spheres, lobes on them, towers with their own lobes, then small and tiny spheres over
// the surface, each attached to the surface of one grown before it, its parent, and
// kept where enough of it sticks out of the cluster. The recipe's own cloud has two
// rows and one tower; a cloud whose shape varies draws how many of each and how they
// lie; a cumulus has a base, the pulses of the updrafts that made it, and lobes on
// those, lobes on the lobes, as many to a sphere as its cap shows room for. The
// group's first thread draws and decides; all of them probe a drawn sphere's surface
// at once, a probe each, as one thread alone runs long however idle the GPU is. A
// seed's cloud is the same on every device up to the last bits of its sines: the
// generator is xoshiro256++ seeded by splitmix64, read as Zig's std.Random reads it.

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

// How far out of its parent a new sphere's centre lies, in the parent's radii.
static const float ATTACHMENT = 0.95;
// A cloud grows in one wave of this many threads: every lane draws alike and keeps
// alike what the cloud is so far, and the loops over its spheres or a tried sphere's
// probes are shared out among the lanes, which join their answers by the wave's own
// operations, with no barrier between the wave's draws.
static const uint GROW_THREADS = 32;
// The points of a tried sphere's surface whose share outside every other sphere is
// how much of it shows.
static const uint PROBE_COUNT = 96;
// The cloud so far, in recipe units.
static groupshared float4 grown[CLOUD_SPHERES_MAX];
// Per sphere of a cumulus, the lobes it has yet to grow: a lobe grown takes one from
// it, and a draw that found no room its share of one, so that a crowded sphere is not
// drawn for long.
static groupshared float quota[CLOUD_SPHERES_MAX];
// The spheres so far that overlap the one being tried, by their places in `grown`:
// only they can hold a point of its surface.
static groupshared uint near[CLOUD_SPHERES_MAX];
// How much farther apart than their radii's sum two spheres are still listed as
// overlapping: far more than the few units in the last place by which a probe misses
// the tried sphere's surface, so that no sphere that holds one is left out.
static const float NEAR_SLACK = 1e-4;
static const uint TRIES_MAX = 20000;
// With CLOUD_BENCH_GROWTH_CAP a step stops once this many of its draws in a row fail:
// nearly every sphere that grows at all grows within it
// (docs/research/20261127-light-network.md), and a step with no room left would draw
// until TRIES_MAX, the whole frame waiting on its one group.
static const uint FAILED_IN_A_ROW_MAX = 500;
static const uint NO_GROUP = 0xffffffff;
// 3 less the root of 5: the golden angle over pi.
static const float GOLDEN_TURN = 0.7639320225002103;

struct Random
{
    uint64_t s[4];

    __init(uint64_t seed)
    {
        for (uint i = 0; i < 4; i++)
        {
            seed += 0x9e3779b97f4a7c15ULL;
            uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            s[i] = z ^ (z >> 31);
        }
    }

    [mutating]
    uint64_t next()
    {
        uint64_t sum = s[0] + s[3];
        uint64_t result = ((sum << 23) | (sum >> 41)) + s[0];
        uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = (s[3] << 45) | (s[3] >> 19);
        return result;
    }

    // In [0, 1): 23 bits the mantissa, the zeros before the first set bit the exponent.
    [mutating]
    float unit()
    {
        uint64_t bits = next();
        uint zeros = leading_zeros(bits);
        if (zeros >= 41)
            zeros = 41 + leading_zeros(next());
        return asfloat(((126 - zeros) << 23) | (uint(bits) & 0x7fffff));
    }

    [mutating]
    float uniform(float low, float high)
    {
        return low + (high - low) * unit();
    }

    // Below `bound`, unbiased (Lemire's method): the high word of a 64-bit draw times
    // `bound`, redrawn while the low word falls in the range's uneven remainder.
    [mutating]
    uint below(uint bound)
    {
        uint64_t wide = uint64_t(bound);
        uint64_t draw = next();
        uint64_t low = draw * wide;
        if (low < wide)
        {
            uint64_t least = (0ULL - wide) % wide;
            while (low < least)
            {
                draw = next();
                low = draw * wide;
            }
        }
        // The product's high word, from the draw's halves: neither part overflows.
        return uint(((draw >> 32) * wide + (((draw & 0xffffffffULL) * wide) >> 32)) >> 32);
    }
};

uint leading_zeros(uint64_t bits)
{
    uint high = uint(bits >> 32);
    uint low = uint(bits);
    if (high != 0)
        return 31 - firstbithigh(high);
    return low != 0 ? 63 - firstbithigh(low) : 64;
}

// Direction `index` of `count` spread evenly over the sphere by a Fibonacci spiral.
float3 fibonacci_direction(uint index, uint count)
{
    float i = float(index) + 0.5;
    float y = 1.0 - 2.0 * i / float(count);
    float azimuth = i * PI * GOLDEN_TURN;
    float s = sqrt(1.0 - y * y);
    return float3(s * cos(azimuth), y, s * sin(azimuth));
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
// frame's origin.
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
        // Its width as the sky's sizes fall, over its drawn classes' widths, then a class
        // whose widths hold it, each as likely. Its recipe unit makes it as wide as the
        // recipe's rows, so that its base, its body's columns, their billows and lobes
        // are as large beside it as a varied cloud's.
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
        cloud_profiles_target[thread.x] = float4(record.place.y, lerp(pool.water.x, pool.water.y, hash_unit(water.x)), droplets, lerp(pool.water.z, pool.water.w, hash_unit(water.y)));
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
    cloud_records_target[thread.x] = record;
}

// A step of the growth: `wanted` spheres attached, each kept where more than
// `exposed_min` of its surface sticks out of the cluster.
struct GrowStep
{
    uint wanted;
    float2 radii;
    float cos_min;
    float exposed_min;
};

static const uint GROW_STEPS = 4;
// Lobes on the rows, lobes on the towers, then small and tiny spheres over all: as
// many as the recipe's own cloud grows.
static const GrowStep grow_steps[GROW_STEPS] = {
    { 10, float2(0.65, 0.95), 0.35, 0.35 },
    { 6, float2(0.3, 0.5), 0.0, 0.4 },
    { 34, float2(0.3, 0.5), -0.25, 0.4 },
    { 60, float2(0.13, 0.24), -0.3, 0.45 },
};
// How low on a sphere a cumulus's lobes grow, as its normal's cosine with the
// vertical: as the recipe's small spheres.
static const float LOBE_COS_MIN = grow_steps[2].cos_min;

// The rows of the recipe's own cloud: how many, how far apart, how far along x they
// run either way, and how much farther along each starts than the one before.
static const uint ROWS = 2;
static const float ROW_APART = 1.8;
static const float ROW_HALF_LENGTH = 3.2;
static const float ROW_STAGGER = 0.5;
// Its tower: three spheres, each on the one below.
static const uint TOWER_SPHERES = 3;
static const float4 tower[TOWER_SPHERES] = { float4(0.8, 2.6, 0.2, 0.85), float4(1.0, 3.5, 0.1, 0.7), float4(1.15, 4.25, 0.25, 0.55) };
// What a varied cloud's towers keep of the recipe's: how high above the origin a
// tower's lowest sphere rests, and how far above a sphere the next one's centre lies,
// in the lower one's radii.
static const float TOWER_REST = tower[0].y - tower[0].w;
static const float TOWER_RISE = (tower[1].y - tower[0].y) / tower[0].w;
// A varied cloud's rows, towers and the spheres of one at the most, and all its
// towers' spheres together.
static const uint VARIED_ROWS_MAX = 3;
static const uint VARIED_TOWERS_MAX = 3;
static const uint VARIED_TOWER_SPHERES_MAX = 6;
// How many draws a cumulus makes at most, for each of its pulses or turrets, to
// find it room.
static const uint COLUMN_TRIES = 4;
// How many times a cumulus's base's spheres are counted and enlarged to fit its
// share: each brings the count within a row's rounding of it.
static const uint BASE_FITS = 3;
// A cumulus's columns' spheres at most: a congestus three times as deep as wide is
// about fourteen of its narrowest columns' spheres high.
static const uint COLUMN_SPHERES_MAX = 15;
static const uint VARIED_TOWERS_SPHERES_MAX = 12;

// The recipe's rows' half width: half the rows' spread and a row sphere's mean radius.
static const float VARIED_ROW_RADIUS = 0.5 * (ROW_RADII.x + ROW_RADII.y);
static const float RECIPE_HALF_WIDTH = 0.5 * ROW_APART * float(ROWS - 1) + VARIED_ROW_RADIUS;

// A cumulus's footprint: the thermals that merged into its base, each an ellipse,
// its middle in xy and its half extents in zw, the largest first.
static const uint THERMALS_MAX = 8;
// A shred of a cumulus's fractus: its spheres, the least each is of the one before,
// and how far a tail's sphere may turn off the shred's line, radians.
static const uint FRACTUS_SPHERES = 5;
static const float FRACTUS_SHRINK = 0.5;
static const float FRACTUS_WANDER = 0.6;
struct Footprint
{
    float4 thermals[THERMALS_MAX];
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

    // The thermal a share `drawn` of the footprint's thermals' areas falls in.
    uint drawn(float drawn)
    {
        float area = 0.0;
        for (uint k = 0; k < count; k++)
            area += thermals[k].z * thermals[k].w;
        float left = drawn * area;
        uint k = 0;
        for (; k + 1 < count && left >= thermals[k].z * thermals[k].w; k++)
            left -= thermals[k].z * thermals[k].w;
        return k;
    }
};

struct Cluster
{
    uint first;
    uint count;
    // The spheres it grows at most.
    uint limit;
    Random random;
    // The cloud's seed, which its towers' ages hash, so that they leave `random`'s
    // draws, and the cloud's shape, alone.
    uint seed;

    [mutating]
    void add(float4 sphere, uint parent)
    {
        if (count == limit)
            return;
        cloud_spheres_target[first + count] = sphere;
        cloud_parents_target[first + count] = parent;
        grown[count] = sphere;
        count++;
    }

    // A row of spheres along x from `start` to `stop`, about `z`.
    [mutating]
    void row(float start, float stop, float z)
    {
        stretched_row(start, stop, z, 1.0, ROW_HEIGHT);
    }

    // A row of the recipe's spheres `stretch` times as large, from `start` to `stop`
    // along x, about `z`, their centres `lift` of their radii above the origin's plane.
    [mutating]
    void stretched_row(float start, float stop, float z, float stretch, float lift)
    {
        // A cloud out of places adds nothing more, however long the row.
        for (float x = start; x < stop && count < limit;)
        {
            float radius = stretch * random.uniform(ROW_RADII.x, ROW_RADII.y);
            float y = lift * radius + stretch * random.uniform(-ROW_DIP, ROW_DIP);
            add(float4(x, y, z + stretch * random.uniform(-0.3, 0.3), radius), NO_PARENT);
            x += radius * random.uniform(ROW_STEPS.x, ROW_STEPS.y);
        }
    }

    // A column of part `part`, `width` to either side of its axis at its foot, from
    // `width` below `at` up to `top`, a tower of kind `kind` (TOWER_*) whose age is
    // read from `age`; how many spheres it added. Its width changes with the way up
    // from its first sphere's middle to `top`: by `swell` of its foot's evenly, where
    // that is positive, as a thermal spreads while it rises, and by its square where
    // negative, which rounds the column into a dome. Its axis moves `sway.xy` across
    // per length it rises. A sphere's middle lies `sway.z` of its radius off the axis,
    // a golden turn about it from the one below's, from a turn hashed apart from
    // `random`, and the spheres are as much smaller as keeps the column's width: a
    // pile of them about the axis, which each still holds, and not a stack. A
    // sphere's middle lies `sway.w` of its radius above the one below's.
    [mutating]
    uint column(float3 at, float width, float top, float swell, float4 sway, float4 part, float kind, float age)
    {
        float bottom = at.y - width;
        float4 tower = float4(bottom, top, age, kind);
        float of_width = 1.0 / (1.0 + sway.z);
        float radius = of_width * width;
        float first_y = bottom + radius;
        at.y = first_y;
        float turn = 2.0 * PI * hash_unit(pcg4d(uint4(count, seed, 7, 0)).x);
        uint added = 0;
        for (uint k = 0; k < COLUMN_SPHERES_MAX && count < limit; k++)
        {
            float rise = radius * sway.w;
            float way = saturate((at.y + rise - first_y) / (top - first_y));
            float next = of_width * width * (1.0 + swell * (swell < 0.0 ? way * way : way));
            // The last sphere's top is the column's: the next one's would pass it.
            bool last = at.y + rise + next >= top || k + 1 == COLUMN_SPHERES_MAX;
            if (last)
                at.y = top - radius;
            sphere_parts_target[first + count] = part;
            sphere_towers_target[first + count] = tower;
            add(float4(at + sway.z * radius * float3(cos(turn), 0.0, sin(turn)), radius), NO_PARENT);
            added++;
            if (last)
                break;
            at += rise * float3(sway.x, 1.0, sway.y);
            radius = next;
            turn += PI * GOLDEN_TURN;
        }
        return added;
    }

    // The rows and towers of a cloud whose shape varies, the towers more and taller the
    // nearer `vigour` is to 1; in x of what is returned its towers' first sphere, and
    // in y how many spheres they have.
    [mutating]
    uint2 vary(float vigour)
    {
        uint rows = 1 + random.below(VARIED_ROWS_MAX);
        float half_length = ROW_HALF_LENGTH * random.uniform(0.45, 1.15);
        for (uint r = 0; r < rows; r++)
            row(-half_length + ROW_STAGGER * float(r), half_length, ROW_APART * (float(r) - 0.5 * float(rows - 1)));
        uint2 towers = uint2(count, 0);
        uint wanted = min(uint((float(VARIED_TOWERS_MAX) * vigour + 0.5) * random.uniform(0.0, 2.0)), VARIED_TOWERS_MAX);
        // The towers of a cloud lean one way, as the wind above it shears them.
        float lean_turn = random.uniform(0.0, 2.0 * PI);
        float2 lean = float2(cos(lean_turn), sin(lean_turn));
        for (uint t = 0; t < wanted; t++)
        {
            float radius = random.uniform(VARIED_TOWER_RADII.x, VARIED_TOWER_RADII.y);
            float taper = random.uniform(0.78, 0.92);
            float leaning = random.uniform(0.0, 0.5);
            float3 at = float3(half_length * random.uniform(-0.6, 0.6), TOWER_REST + radius, 0.5 * ROW_APART * float(rows - 1) * random.uniform(-0.6, 0.6));
            uint spheres = 2 + random.below(2 + uint(float(VARIED_TOWER_SPHERES_MAX - 3) * vigour));
            // A tower's spheres are those the cloud had room for.
            for (uint k = 0; k < spheres && towers.y < VARIED_TOWERS_SPHERES_MAX && count < limit; k++)
            {
                add(float4(at, radius), NO_PARENT);
                towers.y++;
                at += radius * float3(leaning * lean.x, TOWER_RISE, leaning * lean.y);
                radius *= taper;
            }
        }
        return towers;
    }

    // A sphere of a radius within `step.radii` on the surface of one of the `parents.y`
    // spheres from `parents.x`, or with none of any so far, no lower on it than where
    // its normal's cosine with the vertical is `step.cos_min`; `parent` receives which.
    [mutating]
    float4 draw(GrowStep step, uint2 parents, out uint parent)
    {
        parent = parents.y > 0 ? parents.x + random.below(parents.y) : random.below(count);
        float4 on = grown[parent];
        float cos_polar = random.uniform(step.cos_min, 1.0);
        float sin_polar = sqrt(1.0 - cos_polar * cos_polar);
        float azimuth = random.uniform(0.0, 2.0 * PI);
        float radius = random.uniform(step.radii.x, step.radii.y);
        float reach = ATTACHMENT * on.w;
        return float4(on.x + reach * sin_polar * cos(azimuth), on.y + reach * cos_polar, on.z + reach * sin_polar * sin(azimuth), radius);
    }

    // A cumulus's lobe on the surface of one of the `parents.y` spheres from
    // `parents.x`, drawn by how many each has yet to grow, `left` in all; `parent`
    // receives which. Its radius is the lobe's share of its parent's at most, drawn
    // evenly in its logarithm down to that share's square, where the lobes of lobes
    // begin, so that they leave no size out.
    [mutating]
    float4 lobe(uint2 parents, float left, out uint parent)
    {
        float drawn = random.unit() * left;
        parent = parents.x;
        for (uint k = 0; k < parents.y && drawn >= 0.0; k++)
        {
            if (quota[parents.x + k] > 0.0)
                parent = parents.x + k;
            drawn -= quota[parents.x + k];
        }
        float4 on = grown[parent];
        float cos_polar = random.uniform(LOBE_COS_MIN, 1.0);
        float sin_polar = sqrt(1.0 - cos_polar * cos_polar);
        float azimuth = random.uniform(0.0, 2.0 * PI);
        float share = bench.cumulus_columns.y;
        float radius = on.w * pow(share, random.uniform(1.0, 2.0));
        float reach = ATTACHMENT * on.w;
        return float4(on.x + reach * sin_polar * cos(azimuth), on.y + reach * cos_polar, on.z + reach * sin_polar * sin(azimuth), radius);
    }

    // A cumulus's footprint `extent.y` in half width. Its thermals are as many at most
    // as `bench.cumulus_updrafts` allows and half of that at least, whatever its size,
    // as a cloud's outline is as irregular at every size. Their areas are every split
    // as likely, or more even as `bench.cumulus_footprints` has them, the first in the
    // middle and each other centred on the rim of one before it, or past it by the
    // spacing the cloud draws from the bench's, so that the two merge, the one before it by the chance
    // `bench.cumulus_footprints` gives; their longer spread laid along x. It is as
    // long as the thermals lie, or as far toward `extent.x` as the bench draws them
    // out where that is longer, and no longer than the bench's most: thermals are
    // drawn out along the cloud, and pressed together along it only past that most.
    [mutating]
    Footprint merged_thermals(float2 extent)
    {
        Footprint footprint;
        uint most = clamp(uint(round(bench.cumulus_updrafts.x)), 1, THERMALS_MAX);
        uint least = (most + 1) / 2;
        footprint.count = least + random.below(most - least + 1);
        float spacing = random.uniform(bench.cumulus_footprints.w, bench.cumulus_updrafts.y);
        float shares[THERMALS_MAX];
        float total = 0.0;
        for (uint k = 0; k < footprint.count; k++)
        {
            shares[k] = lerp(-log(1.0 - random.unit()), 1.0, bench.cumulus_footprints.z);
            total += shares[k];
        }
        for (uint k = 1; k < footprint.count; k++)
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
        for (uint k = 0; k < footprint.count; k++)
        {
            float radius = sqrt(shares[k] / total);
            float2 middle = 0.0;
            if (k > 0)
            {
                // Both drawn, so that a chain leaves the draws after it alone.
                bool chained = random.unit() < bench.cumulus_footprints.x;
                uint earlier = random.below(k);
                float4 on = footprint.thermals[chained ? k - 1 : earlier];
                float turn = random.uniform(0.0, 2.0 * PI);
                middle = on.xy + (on.z + spacing * radius) * float2(cos(turn), sin(turn));
            }
            footprint.thermals[k] = float4(middle, radius, radius);
            low = min(low, middle - radius);
            high = max(high, middle + radius);
        }
        bool across = high.y - low.y > high.x - low.x;
        float2 middle = across ? 0.5 * (low + high).yx : 0.5 * (low + high);
        float2 spread = across ? 0.5 * (high - low).yx : 0.5 * (high - low);
        float lying = extent.y * spread.x / spread.y;
        extent.x = min(max(lerp(lying, extent.x, bench.cumulus_footprints.y), lying), extent.y * max(bench.cumulus_updrafts.w, pool.footprint.x));
        float2 stretch = extent / spread;
        for (uint k = 0; k < footprint.count; k++)
        {
            float4 thermal = footprint.thermals[k];
            footprint.thermals[k] = float4(((across ? thermal.yx : thermal.xy) - middle) * stretch, thermal.zw * stretch);
        }
        return footprint;
    }

    // How high a thermal's dome stands over `across`, in the thermal's half extents
    // from its middle, of its height over `apex`: a half ellipsoid's at the bench's
    // power of a half, drawn out along each line from `apex` to the rim so that its
    // top lies there.
    static float dome(float2 across, float2 apex)
    {
        float2 from = across - apex;
        float along = dot(apex, from);
        float span = dot(from, from);
        float out = span > 0.0 ? span / (sqrt(along * along + span * (1.0 - dot(apex, apex))) - along) : 0.0;
        return pow(saturate(1.0 - out * out), bench.cumulus_domes.y);
    }

    // A cumulus of class `kind`, `depth` deep, its widest turret `turret_width` bench units wide, in
    // recipe units of `scale` bench units that make it as wide as the recipe's rows,
    // its base on the origin's plane. A base of rows over the merged thermals of a
    // footprint whose length per width the sky draws, as high as `bench.cumulus_shape`
    // has it. Its body is the updrafts that made the base, one over each thermal: a
    // succession of pulses, bubbles that rose from the base and left a column under
    // them, as many as a surface of the footprint's dimension has parts of their size,
    // spread over the thermal with neither's middle inside another. The first is the
    // widest, at the core, and has risen to the updraft's top; each other has risen as
    // far as it is wide of the way to a dome over the thermal, and is the more spent
    // the lower it stalled. An updraft rises as its thermal is wide, as it mixes over a
    // length that is its radius's, less what it draws of `bench.cumulus_updrafts`'
    // stalling; the tallest reaches the cloud's depth with no turrets, and with them
    // its share of that depth less its middle turret's protrusion. A dome's top lies
    // where its thermal draws it, as far from the middle as `bench.cumulus_domes` allows. A pulse's billows are as large beside it as
    // a varied tower's, and its column leans along `downwind`, the wind's way in the
    // recipe's frame.
    // Then the turrets, columns on the body's dome as wide and as far out as its
    // class draws: the first about the largest thermal's middle, rising on toward the
    // cloud's depth as far as it draws, the rest over thermals drawn by their areas,
    // narrower the farther down the dome they stand, each clear of
    // the earlier turrets, on the highest of the body's spheres under its foot. A
    // turret's billows and lobes are as large beside it as a varied tower's. Each
    // sphere's part is in `sphere_parts_target`, the body's and base's mixing radius
    // the body's half width; in x of what is returned the body's first sphere, and in
    // y how many the body and turrets have.
    [mutating]
    uint2 cumulus(float scale, uint kind, float turret_width, float depth, float2 downwind)
    {
        float4 counts = pool.classes[3 * kind + 1];
        float4 turrets = pool.classes[3 * kind + 2];
        float2 extent = RECIPE_HALF_WIDTH * float2(random.uniform(pool.footprint.x, max(bench.cumulus_updrafts.w, pool.footprint.x)), 1.0);
        Footprint footprint = merged_thermals(extent);
        float2 runs[THERMALS_MAX];
        // A base as high as a share up to `cumulus_shape.x` of what the recipe's rows
        // reach, drawn hashed apart from `random`, and no deeper than the cloud, has rows
        // of spheres `flat` as large, as many more of them: no smaller than the base's
        // share of the cloud's spheres can fill, found from the recipe's size down by
        // the count's falling as one over `flat` squared.
        float flat_wanted = min(depth / ROW_TOP, bench.cumulus_shape.x * hash_unit(pcg4d(uint4(count, seed, 3, 0)).x));
        float base_room = bench.cumulus_columns.z * float(limit);
        // A base's sphere is no wider than half the largest thermal's lesser half
        // extent, so that a row always crosses that thermal and the fit has spheres
        // to count.
        float flat_most = min(0.5 * min(footprint.thermals[0].z, footprint.thermals[0].w) / VARIED_ROW_RADIUS, 1.0);
        float flat = flat_most;
        uint rows = ROWS;
        for (uint fits = 0; fits <= BASE_FITS; fits++)
        {
            rows = 1 + uint(round(2.0 * (extent.y - flat * VARIED_ROW_RADIUS) / (ROW_APART * flat)));
            if (fits == BASE_FITS)
                break;
            // A run's spheres: its length in their mean step, and half of one more as
            // its last passes the end.
            float row_spheres = 0.0;
            for (uint r = 0; r < rows; r++)
            {
                uint run_count = footprint.runs(ROW_APART * flat * (float(r) - 0.5 * float(rows - 1)), flat * VARIED_ROW_RADIUS, runs);
                for (uint k = 0; k < run_count; k++)
                    row_spheres += (runs[k].y - runs[k].x) / (0.5 * (ROW_STEPS.x + ROW_STEPS.y) * VARIED_ROW_RADIUS * flat) + 0.5;
            }
            flat = min(max(flat_wanted, flat * sqrt(row_spheres / base_room)), flat_most);
        }
        for (uint r = 0; r < rows; r++)
        {
            float z = ROW_APART * flat * (float(r) - 0.5 * float(rows - 1));
            uint run_count = footprint.runs(z, flat * VARIED_ROW_RADIUS, runs);
            for (uint k = 0; k < run_count; k++)
                stretched_row(runs[k].x + ROW_STAGGER * flat * random.unit(), runs[k].y, z, flat, ROW_HEIGHT);
        }
        uint base = count;
        // Each base sphere rises by a share of what keeps its bottom under the base's
        // plane, where the air condenses, drawn and blended with its neighbours' as the
        // density's base draws are, so that the base's top undulates. A sphere a lane:
        // the rise leaves every sphere's place across, which the others read, as it was.
        GroupMemoryBarrierWithWaveSync();
        for (uint k = WaveGetLaneIndex(); k < base; k += GROW_THREADS)
        {
            float least = FLOAT_MAX;
            float4 weighed = 0.0;
            for (uint j = 0; j < base; j++)
            {
                float2 across = (grown[k].xz - grown[j].xz) / (bench.bases.z * grown[j].w);
                weigh_gaussian(least, weighed, dot(across, across), float4(hash_unit(pcg4d(uint4(j, seed, 0, 0)).z), 0.0, 0.0, 1.0));
            }
            float4 sphere = grown[k];
            sphere.y += weighed.x / weighed.w * (1.0 - ROW_HEIGHT) * sphere.w;
            grown[k] = sphere;
            cloud_spheres_target[first + k] = sphere;
        }
        GroupMemoryBarrierWithWaveSync();
        float radius_sum = 0.0;
        float base_top = 0.0;
        for (uint k = 0; k < base; k++)
        {
            radius_sum += grown[k].w;
            base_top = max(base_top, grown[k].y + grown[k].w);
        }
        float dilution = pool.droplets.w * scale;
        float smoothing = pool.droplets.z * scale * radius_sum / float(max(base, 1));
        float4 body_part = float4(dilution * extent.y, 0.0, scale, SPHERE_TOWER);
        // A base's billows and wisps are as large beside its spheres as the recipe's
        // beside its rows: a base of smaller spheres has smaller billows, which would
        // otherwise stand as tall as the spheres themselves.
        float4 base_part = float4(body_part.x, smoothing, flat * scale, SPHERE_BASE);
        for (uint k = 0; k < base; k++)
            sphere_parts_target[first + k] = base_part;

        uint turret_count = uint(counts.z) + random.below(uint(counts.w - counts.z) + 1);
        float widest = turret_width / scale;
        float middle_out = turret_count > 0 ? widest * random.uniform(turrets.z, turrets.w) : 0.0;
        float body_share = turret_count > 0 ? bench.cumulus_shape.y : 1.0;
        float body_top = base_top + body_share * (max(depth - middle_out, base_top) - base_top);
        uint2 grown_body = uint2(count, 0);
        // No pulse starts a column in the lobes' share of the spheres. The thermals
        // take turns, so that each has its first pulses before the spheres run out.
        uint columns_end = max(uint((1.0 - bench.cumulus_columns.w) * float(limit)), count);
        float pulse_mean = bench.cumulus_columns.x * 0.5 * (bench.cumulus_shape.z + 1.0);
        float pulses_whole = pow(pulse_mean, -pool.footprint.w);
        float longest = 1.0;
        float rises[THERMALS_MAX];
        float2 apexes[THERMALS_MAX];
        float tallest = 0.0;
        for (uint k = 0; k < footprint.count; k++)
        {
            float4 thermal = footprint.thermals[k];
            longest = max(longest, max(thermal.z / thermal.w, thermal.w / thermal.z));
            // Hashed apart from `random`, whose draws place the pulses.
            uint4 drawn = pcg4d(uint4(k, seed, 4, 0));
            rises[k] = sqrt(thermal.z * thermal.w / (footprint.thermals[0].z * footprint.thermals[0].w)) * (1.0 - bench.cumulus_updrafts.z * hash_unit(drawn.x));
            tallest = max(tallest, rises[k]);
            float turn = 2.0 * PI * hash_unit(drawn.z);
            apexes[k] = bench.cumulus_domes.x * sqrt(hash_unit(drawn.y)) * float2(cos(turn), sin(turn));
        }
        for (uint pulse = 0; float(pulse) < pulses_whole * longest + 0.5 && base > 0; pulse++)
        {
            for (uint k = 0; k < footprint.count; k++)
            {
                float4 thermal = footprint.thermals[k];
                float half_width = min(thermal.z, thermal.w);
                if (float(pulse) >= pulses_whole * max(thermal.z, thermal.w) / half_width + 0.5)
                    continue;
                float rise = (body_top - base_top) * rises[k] / tallest;
                bool clear = false;
                float2 at;
                float size;
                for (uint tries = 0; tries < COLUMN_TRIES && !clear && count < columns_end; tries++)
                {
                    // The first is the widest, at the core by the first turret's
                    // Gaussian about the dome's top; the rest lie evenly across what
                    // keeps them within the thermal's rim.
                    size = pulse == 0 ? 1.0 : random.uniform(bench.cumulus_shape.z, 1.0);
                    float turn = random.uniform(0.0, 2.0 * PI);
                    float drawn = random.unit();
                    float out = pulse == 0 ? min(bench.cumulus_turrets.w * sqrt(-2.0 * log(1.0 - drawn)), 2.0 * bench.cumulus_turrets.w) : sqrt(drawn);
                    float radius = size * bench.cumulus_columns.x * half_width;
                    float2 from_middle = (pulse == 0 ? apexes[k] : float2(0.0)) + out * float2(cos(turn), sin(turn));
                    at = thermal.xy + from_middle / max(length(from_middle), 1.0) * max(thermal.zw - radius, 0.0);
                    // A wave's run of the body's spheres at a time, to the first that one
                    // of them stands too near.
                    clear = true;
                    for (uint from = grown_body.x; from < count && clear; from += GROW_THREADS)
                    {
                        uint c = from + WaveGetLaneIndex();
                        clear = WaveActiveAllTrue(c >= count || distance(at, grown[c].xz) >= max(radius, grown[c].w));
                    }
                }
                if (!clear)
                    continue;
                // A pulse rises as far as it is wide, of the way to the updraft's dome
                // over it: a bubble mixes over a length that is its radius's.
                float2 across = (at - thermal.xy) / thermal.zw;
                float top = base_top + rise * size * dome(across, apexes[k]);
                // A thermal's radius is a share of how far it has risen, so a pulse's
                // column is `cumulus_girths.x` of its height wide to either side at
                // its foot, and no wider than its thermal; one in `cumulus_girths.y`
                // is a draw on toward a half, where a ball fills it whole.
                uint4 shaped = pcg4d(uint4(count, seed, 6, 0));
                float girth = hash_unit(shaped.w) < bench.cumulus_girths.y ? lerp(bench.cumulus_girths.x, 0.5, hash_unit(shaped.w) / bench.cumulus_girths.y) : bench.cumulus_girths.x;
                float width = min(girth * top, half_width);
                // One no higher than the base's top would hide in it.
                if (top <= base_top + width * (1.0 - ROW_HEIGHT))
                    continue;
                float4 sway = float4(bench.cumulus_pulses.w * hash_unit(shaped.z) * downwind, bench.cumulus_pulses.z, bench.cumulus_girths.z);
                float4 part = float4(body_part.x, 0.0, bench.sky_shape.z * scale * width / ((1.0 + sway.z) * VARIED_TOWER_RADIUS), SPHERE_TOWER);
                float spent = 1.0 - (top - base_top) / (body_top - base_top);
                // A pulse still rising is a thermal, whose head is a draw of
                // `cumulus_domes.w` wider than its foot; a spent one has settled into
                // a dome, whose top is a draw of `cumulus_pulses.y` narrower than its
                // foot. It rests on the base's plane, where the air condenses.
                float swell = hash_unit(shaped.x) < bench.cumulus_pulses.x ? bench.cumulus_domes.w * hash_unit(shaped.y) : -bench.cumulus_pulses.y * hash_unit(shaped.y);
                grown_body.y += column(float3(at.x, width, at.y), width, top, swell, sway, part, TOWER_BODY, spent);
            }
        }

        uint turrets_from = count;
        for (uint t = 0; t < turret_count; t++)
        {
            // A turret stands beside the earlier ones, clear of all their spheres, as a
            // tower's summit sprouts no narrower spike; drawn again a few times at
            // most, and left out where none is clear.
            float2 foot;
            float turret_radius;
            bool clear = false;
            for (uint tries = 0; tries < COLUMN_TRIES && !clear; tries++)
            {
                float turn = random.uniform(0.0, 2.0 * PI);
                // Out across a thermal, as a share of its half extents: the first across
                // the largest, where the core is strongest, by a Gaussian about its
                // middle, cut at twice its spread so that it is never near the rim; the
                // rest evenly across a thermal drawn by their areas.
                float drawn = random.unit();
                float out = t == 0 ? min(bench.cumulus_turrets.w * sqrt(-2.0 * log(1.0 - drawn)), 2.0 * bench.cumulus_turrets.w) : sqrt(drawn);
                float4 thermal = footprint.thermals[t == 0 ? 0 : footprint.drawn(random.unit())];
                foot = thermal.xy + out * thermal.zw * float2(cos(turn), sin(turn));
                // How upright the body's dome is under it.
                float upright = sqrt(saturate(1.0 - out * out));
                turret_radius = 0.5 * lerp(turrets.x / scale, t == 0 ? widest : random.uniform(turrets.x / scale, widest), upright) * (t == 0 ? 1.0 : bench.cumulus_shape.w);
                clear = true;
                for (uint k = turrets_from; k < count && clear; k++)
                    clear = distance(foot, grown[k].xz) >= grown[k].w + turret_radius;
            }
            if (!clear)
                continue;
            // On the highest of the body's spheres over its foot.
            float foot_y = 0.0;
            for (uint k = 0; k < count; k++)
            {
                float apart = distance(foot, grown[k].xz);
                if (apart < grown[k].w)
                    foot_y = max(foot_y, grown[k].y + sqrt(grown[k].w * grown[k].w - apart * apart));
            }
            // Its protrusion counts from the highest the billows of the base or body under
            // it reach, which are as large as the cloud's and would hide it.
            float billows = foot_y > 0.0 ? billow_reach(0, pool.counts.w, billow_scales.stretch.w, billow_deepening(scale)).y : 0.0;
            float surface = foot_y + billows;
            // The first rises by its protrusion and on toward the cloud's depth by a draw
            // hashed apart from `random`, raised to a power so that few reach near it.
            // It rises no more than its most widths, so that only a short one is narrow.
            float reach = pow(hash_unit(pcg4d(uint4(count, seed, 2, 0)).x), bench.cumulus_turrets.x);
            float out_by = t == 0 ? min(middle_out + reach * max(depth - surface - middle_out, 0.0), 2.0 * turret_radius * bench.cumulus_turrets.z) : 2.0 * turret_radius * random.uniform(turrets.z, turrets.w);
            float4 part = float4(dilution * turret_radius, 0.0, scale * turret_radius / VARIED_TOWER_RADIUS, SPHERE_TOWER);
            // A turret widens as it rises, each sphere by its widening over the rise
            // to the next.
            float widening = bench.cumulus_turrets.y * random.uniform(0.0, 2.0) * (surface + out_by - foot_y) / turret_radius;
            uint from = count;
            grown_body.y += column(float3(foot.x, foot_y, foot.y), turret_radius, surface + out_by, widening, float4(0.0, 0.0, 0.0, TOWER_RISE), part, t == 0 ? TOWER_FIRST_TURRET : TOWER_TURRET, hash_unit(pcg4d(uint4(count, seed, 1, 0)).x));
            grown_body.y += side_turrets(from, surface, out_by, 2.0 * turret_radius, dilution, scale);
        }
        return grown_body;
    }

    // The side turrets of a turret whose spheres are from `from` on, rising `height`
    // from `foot` and `width` wide at its foot, of a cloud whose recipe unit is
    // `scale` and whose updrafts mix over `dilution` of their radii: one per width of
    // its height past its first, by the sides' share, as the bubbles rising through a
    // tall turret break out of its flanks. Each is a nub, not a turret of its own: one
    // sphere a share of the radius of the turret's sphere nearest a height drawn in
    // its top half, standing out past that sphere's flank by the sides' reach of its
    // own radius; how many spheres they added.
    [mutating]
    uint side_turrets(uint from, float foot, float height, float width, float dilution, float scale)
    {
        uint added = 0;
        uint turret_end = count;
        uint sides = height > width ? uint(round(bench.cumulus_sides.x * (height - width) / width)) : 0;
        for (uint s = 0; s < sides && count < limit; s++)
        {
            float y = foot + height * random.uniform(0.5, 1.0);
            uint nearest = from;
            for (uint k = from; k < turret_end; k++)
            {
                if (abs(grown[k].y - y) < abs(grown[nearest].y - y))
                    nearest = k;
            }
            float4 on = grown[nearest];
            float turn = random.uniform(0.0, 2.0 * PI);
            float radius = on.w * bench.cumulus_sides.y * random.uniform(2.0 / 3.0, 4.0 / 3.0);
            float3 at = on.xyz + (on.w + bench.cumulus_sides.z * radius) * float3(cos(turn), 0.0, sin(turn));
            float4 part = float4(dilution * radius, 0.0, scale * radius / VARIED_TOWER_RADIUS, SPHERE_TOWER);
            added += column(at, radius, at.y + radius, 0.0, float4(0.0, 0.0, 0.0, TOWER_RISE), part, TOWER_SIDE_TURRET, hash_unit(pcg4d(uint4(count, seed, 1, 0)).x));
        }
        return added;
    }

    // A cumulus's fractus: `shreds` scraps of cloud about it, each FRACTUS_SPHERES
    // spheres of a shred's part: a middle and a tail to either side of it, whose spheres shrink and
    // wander off its line. A shred lies out along a drawn bearing, past all the cloud
    // reaches along it by a draw of `cumulus_fractus.y`, and as high over the base's
    // plane, where the air condenses, as a draw of `cumulus_shreds.x` of the cloud's
    // `depth`. Its tails mix over `cumulus_fractus.w`, which leaves them thin, and its
    // middle over as many times that as a draw up to `cumulus_shreds.y`, even in its
    // logarithm, so that some have a dense middle and some none. Each sphere reads
    // its wisps `cumulus_shreds.w` times as large beside it as a row's sphere of the
    // recipe does.
    [mutating]
    void fractus(float scale, uint shreds, float depth)
    {
        uint cloud_end = count;
        for (uint s = 0; s < shreds && count < limit; s++)
        {
            float turn = random.uniform(0.0, 2.0 * PI);
            float2 bearing = float2(cos(turn), sin(turn));
            float rim = 0.0;
            for (uint k = 0; k < cloud_end; k++)
                rim = max(rim, dot(grown[k].xz, bearing) + grown[k].w);
            float radius = bench.cumulus_fractus.z / scale * random.uniform(FRACTUS_SHRINK, 1.0);
            float2 middle = bearing * (rim + radius + bench.cumulus_fractus.y / scale * random.unit());
            float lift = bench.cumulus_shreds.x * depth * random.unit();
            float smoothing = pool.droplets.z * scale;
            float unit = bench.cumulus_shreds.w * scale / VARIED_ROW_RADIUS;
            sphere_parts_target[first + count] = float4(bench.cumulus_fractus.w * pow(bench.cumulus_shreds.y, random.unit()), smoothing * radius, unit * radius, SPHERE_BASE);
            add(float4(middle.x, lift + ROW_HEIGHT * radius, middle.y, radius), NO_PARENT);
            float heading = random.uniform(0.0, 2.0 * PI);
            for (uint k = 1; k < FRACTUS_SPHERES && count < limit; k++)
            {
                // The tails take turns, each from the middle out.
                bool starts = k <= 2;
                float2 at = starts ? middle : grown[count - 2].xz;
                float before = starts ? radius : grown[count - 2].w;
                float tail = before * random.uniform(FRACTUS_SHRINK, 1.0);
                float way = heading + (k % 2 == 0 ? PI : 0.0) + random.uniform(-FRACTUS_WANDER, FRACTUS_WANDER);
                at += bench.cumulus_shreds.z * (before + tail) * float2(cos(way), sin(way));
                sphere_parts_target[first + count] = float4(bench.cumulus_fractus.w, smoothing * tail, unit * tail, SPHERE_BASE);
                add(float4(at.x, lift + ROW_HEIGHT * tail, at.y, tail), NO_PARENT);
            }
        }
    }

    // Parts the cluster in two with `gap` of air between the parts where they come
    // nearest: the spheres across the middle of its extent along x go, either side
    // keeps the group of spheres hanging together that has the most volume, and the two
    // slide towards each other along the line between their nearest spheres' centres.
    [mutating]
    void part(float gap)
    {
        float low = FLOAT_MAX;
        float high = -FLOAT_MAX;
        for (uint i = 0; i < count; i++)
        {
            float4 sphere = cloud_spheres_target[first + i];
            low = min(low, sphere.x - sphere.w);
            high = max(high, sphere.x + sphere.w);
        }
        float middle = 0.5 * (low + high);
        // Per sphere the group it hangs together with, by the least index in it.
        uint group[CLOUD_SPHERES_MAX];
        for (uint i = 0; i < count; i++)
        {
            float4 sphere = cloud_spheres_target[first + i];
            group[i] = abs(sphere.x - middle) < sphere.w ? NO_GROUP : i;
        }
        bool merged = true;
        while (merged)
        {
            merged = false;
            for (uint i = 0; i < count; i++)
            {
                float4 a = cloud_spheres_target[first + i];
                for (uint j = 0; j < i; j++)
                {
                    if (group[i] == NO_GROUP || group[j] == NO_GROUP || group[i] == group[j])
                        continue;
                    float4 b = cloud_spheres_target[first + j];
                    if (distance(a.xyz, b.xyz) >= a.w + b.w)
                        continue;
                    uint joined = min(group[i], group[j]);
                    group[i] = joined;
                    group[j] = joined;
                    merged = true;
                }
            }
        }
        // Either side's group of the most volume, by its spheres' own.
        uint largest[2] = { NO_GROUP, NO_GROUP };
        float most[2] = { 0.0, 0.0 };
        for (uint i = 0; i < count; i++)
        {
            if (group[i] == NO_GROUP)
                continue;
            float volume = 0.0;
            for (uint j = 0; j < count; j++)
            {
                float radius = cloud_spheres_target[first + j].w;
                if (group[j] == group[i])
                    volume += radius * radius * radius;
            }
            uint side = cloud_spheres_target[first + i].x > middle ? 1 : 0;
            if (volume > most[side])
            {
                most[side] = volume;
                largest[side] = group[i];
            }
        }
        // A kept sphere whose parent went hangs on the nearest of its parent's line that
        // stayed, or on none.
        uint kept_as[CLOUD_SPHERES_MAX];
        uint kept = 0;
        for (uint i = 0; i < count; i++)
        {
            bool stays = group[i] != NO_GROUP && (group[i] == largest[0] || group[i] == largest[1]);
            kept_as[i] = stays ? kept : NO_PARENT;
            if (!stays)
                continue;
            uint parent = cloud_parents_target[first + i];
            while (parent != NO_PARENT && kept_as[parent] == NO_PARENT)
                parent = cloud_parents_target[first + parent];
            cloud_spheres_target[first + kept] = cloud_spheres_target[first + i];
            cloud_parents_target[first + kept] = parent == NO_PARENT ? NO_PARENT : kept_as[parent];
            kept++;
        }
        count = kept;
        // A slide along the line between the two spheres nearest across the parting
        // shortens their air by its length and no other pair's by more.
        float air = FLOAT_MAX;
        float3 towards = 0.0;
        for (uint i = 0; i < count; i++)
        {
            float4 a = cloud_spheres_target[first + i];
            if (a.x > middle)
                continue;
            for (uint j = 0; j < count; j++)
            {
                float4 b = cloud_spheres_target[first + j];
                float apart = distance(a.xyz, b.xyz);
                if (b.x < middle || apart - a.w - b.w >= air)
                    continue;
                air = apart - a.w - b.w;
                towards = (a.xyz - b.xyz) / apart;
            }
        }
        for (uint i = 0; i < count && air != FLOAT_MAX; i++)
        {
            float4 sphere = cloud_spheres_target[first + i];
            sphere.xyz += (sphere.x > middle ? 0.5 : -0.5) * (air - gap) * towards;
            cloud_spheres_target[first + i] = sphere;
        }
    }
};

[shader("compute")]
[numthreads(GROW_THREADS, 1, 1)]
[require(spvGroupNonUniform, spvGroupNonUniformVote, spvGroupNonUniformArithmetic, spvGroupNonUniformBallot)]
void grow(uint3 group: SV_GroupID, uint lane: SV_GroupIndex)
{
    if (group.x >= pool.counts.x)
        return;
    CloudRecord record = cloud_records[group.x];
    Cluster cluster = { CLOUD_SPHERES_MAX * group.x, 0, min(record.seed.y, sky_cumulus() ? CLOUD_SPHERES_MAX : RECIPE_SPHERES_MAX), Random(uint64_t(record.seed.x)), record.seed.x };
    bool varied = record.shape.x != 0.0;
    bool cumulus = sky_cumulus();
    // The towers' first sphere and how many they have.
    uint2 towers = 0;
    // How many spheres each step of a varied cloud grows.
    float wanted[GROW_STEPS] = {};
    // A cumulus's fractus: shreds as many as its width is of the widest drawn, of
    // `cumulus_fractus.x`, by a draw hashed apart from `random`; their spheres' places
    // are kept from the cloud's own growth, fewer alike where it grows fewer.
    uint shreds = 0;
    uint kept = 0;
    if (cumulus)
    {
        float widest = 0.0;
        for (uint k = 0; k < uint(pool.footprint.z); k++)
            widest = max(widest, pool.classes[3 * k].y);
        float drawn = hash_unit(pcg4d(uint4(0, record.seed.x, 5, 0)).x);
        shreds = uint(bench.cumulus_fractus.x * 2.0 * RECIPE_HALF_WIDTH * record.place.w / widest * drawn + hash_unit(pcg4d(uint4(1, record.seed.x, 5, 0)).x));
        kept = shreds * FRACTUS_SPHERES * cluster.limit / CLOUD_SPHERES_MAX;
        cluster.limit -= kept;
        towers = cluster.cumulus(record.place.w, uint(record.shape.y), record.shape.w, record.shape.z / record.place.w, record.turn.xy);
    }
    else if (varied)
    {
        towers = cluster.vary(record.shape.y);
        // A row's sphere a lobe and a tower's two, as the recipe's own has them, and
        // small and tiny spheres to the lobes as that has; fewer of each alike where
        // the cloud's places run out.
        wanted[0] = float(towers.x);
        wanted[1] = float(grow_steps[1].wanted / TOWER_SPHERES * towers.y);
        wanted[2] = (wanted[0] + wanted[1]) * float(grow_steps[2].wanted) / float(grow_steps[0].wanted + grow_steps[1].wanted);
        wanted[3] = wanted[2] * float(grow_steps[3].wanted) / float(grow_steps[2].wanted);
        float free = float(cluster.limit - min(cluster.count, cluster.limit));
        float fit = min(free / (wanted[0] + wanted[1] + wanted[2] + wanted[3]), 1.0);
        for (uint k = 0; k < GROW_STEPS; k++)
            wanted[k] *= fit;
    }
    else
    {
        for (uint r = 0; r < ROWS; r++)
            cluster.row(-ROW_HALF_LENGTH + ROW_STAGGER * float(r), ROW_HALF_LENGTH, ROW_APART * (float(r) - 0.5 * float(ROWS - 1)));
    }
    // A cumulus's lobes grow in steps of their own, each on the spheres the step
    // before grew, the first on its body and turrets: its base grows none, its edge
    // is wisps. A sphere all of whose cap sticks out of the others grows the lobes
    // that cover the cap, each by the disc it cuts from the sphere's surface, as many
    // more as a surface of the footprint's dimension has parts of a lobe's middle size
    // than a smooth one, and a sphere that shows less as many fewer; fewer of a step's
    // alike where the cloud's places run out, so that the larger lobes come first.
    uint2 lobed = towers;
    // A cumulus's step's quotas together.
    float asked = 0.0;
    float lobes_whole = 2.0 * (1.0 - LOBE_COS_MIN) * ATTACHMENT * ATTACHMENT * pow(bench.cumulus_columns.y, -1.5 * pool.footprint.w);
    // The probes of a sphere's cap, where its lobes may grow.
    float cap_probes = 0.5 * (1.0 - LOBE_COS_MIN) * float(PROBE_COUNT);
    for (uint index = 0; index < GROW_STEPS; index++)
    {
        GrowStep step = grow_steps[index];
        uint2 parents = 0;
        if (index == 1 && !varied && !cumulus)
        {
            towers.x = cluster.count;
            for (uint k = 0; k < TOWER_SPHERES; k++)
                cluster.add(tower[k], NO_PARENT);
            towers.y = cluster.count - towers.x;
        }
        if (index == 1)
            parents = towers;
        if (varied && !cumulus)
            step.wanted = uint(wanted[index]);
        uint left = cumulus ? 0 : step.wanted;
        // How many of a cumulus's step's parents have had their caps measured, one
        // more once their quotas are settled.
        uint measured = 0;
        uint step_first = cluster.count;
        uint tries = 0;
        uint failed = 0;
        uint failed_max = (bench.options.z & CLOUD_BENCH_GROWTH_CAP) != 0 ? FAILED_IN_A_ROW_MAX : TRIES_MAX;
        while (true)
        {
            uint parent = NO_PARENT;
            // The sphere tried, and the one left out of what it is held against: itself,
            // where a sphere of the cloud is tried for how much of it sticks out of the
            // others, a cumulus's lobe's parent, or NO_PARENT. A cumulus's lobe is kept
            // where its middle lies in no sphere but its parent, as its pulses stand.
            float4 tried = 0.0;
            uint tried_apart = NO_PARENT;
            bool lobing = false;
            bool measuring = cumulus && measured < lobed.y && cluster.count < cluster.limit;
            if (measuring)
            {
                tried = grown[lobed.x + measured];
                tried_apart = lobed.x + measured;
            }
            else
            {
                if (cumulus && measured == lobed.y)
                {
                    asked = 0.0;
                    for (uint k = 0; k < lobed.y; k++)
                        asked += quota[lobed.x + k];
                    float fit = min(float(cluster.limit - min(cluster.count, cluster.limit)) / max(asked, FLOAT_MIN), 1.0);
                    // Every lane has summed the quotas before any is changed, and each
                    // lane changes its own.
                    GroupMemoryBarrierWithWaveSync();
                    for (uint k = lane; k < lobed.y; k += GROW_THREADS)
                        quota[lobed.x + k] *= fit;
                    GroupMemoryBarrierWithWaveSync();
                    asked *= fit;
                    measured++;
                }
                // Less than a draw's share left is the sums' rounding.
                if (cumulus)
                    left = asked * float(COLUMN_TRIES) > 1.0 ? 1 : 0;
                if (!(left > 0 && tries < TRIES_MAX && failed < failed_max && cluster.count < cluster.limit))
                    break;
                if (cumulus)
                {
                    tried = cluster.lobe(lobed, asked, parent);
                    tried_apart = parent;
                    lobing = true;
                }
                else
                    tried = cluster.draw(step, parents, parent);
            }
            // The spheres that hold the lobe's middle, to the first run that has one,
            // or that overlap the tried one, listed in `near` by each lane's place
            // among those its spheres found.
            bool held = false;
            uint near_count = 0;
            for (uint from = 0; from < cluster.count && !held; from += GROW_THREADS)
            {
                uint other = from + lane;
                bool overlaps = false;
                if (other < cluster.count && other != tried_apart)
                {
                    float3 apart = tried.xyz - grown[other].xyz;
                    float reach = lobing ? grown[other].w : (1.0 + NEAR_SLACK) * (tried.w + grown[other].w);
                    overlaps = dot(apart, apart) < reach * reach;
                }
                if (lobing)
                    held = WaveActiveAnyTrue(overlaps);
                else
                {
                    if (overlaps)
                        near[near_count + WavePrefixCountBits(overlaps)] = other;
                    near_count += WaveActiveCountBits(overlaps);
                }
            }
            uint outside = 0;
            if (!lobing)
            {
                GroupMemoryBarrierWithWaveSync();
                for (uint probe = lane; probe < PROBE_COUNT; probe += GROW_THREADS)
                {
                    float3 out_dir = fibonacci_direction(probe, PROBE_COUNT);
                    float3 pos = tried.xyz + tried.w * out_dir;
                    // Of a sphere of the cloud's, the probes of its cap alone count.
                    bool inside = tried_apart != NO_PARENT && out_dir.y < LOBE_COS_MIN;
                    for (uint k = 0; k < near_count && !inside; k++)
                    {
                        float4 other = grown[near[k]];
                        float3 d = pos - other.xyz;
                        inside = dot(d, d) < other.w * other.w;
                    }
                    outside += inside ? 0 : 1;
                }
                outside = WaveActiveSum(outside);
                // The next draw lists its own spheres in `near`.
                GroupMemoryBarrierWithWaveSync();
            }
            if (measuring)
            {
                quota[lobed.x + measured] = lobes_whole * float(outside) / cap_probes;
                measured++;
                continue;
            }
            if (cumulus ? !held : float(outside) / float(PROBE_COUNT) > step.exposed_min)
            {
                // A cumulus's sphere is of its parent's part and tower, its billows as
                // large beside it as a varied tower's.
                if (cumulus)
                {
                    float4 part = sphere_parts_target[cluster.first + parent];
                    sphere_parts_target[cluster.first + cluster.count] = float4(part.xy, bench.sky_shape.z * record.place.w * tried.w / VARIED_TOWER_RADIUS, part.w);
                    sphere_towers_target[cluster.first + cluster.count] = sphere_towers_target[cluster.first + parent];
                }
                cluster.add(tried, parent);
                left--;
                failed = 0;
            }
            else
                failed++;
            if (cumulus)
            {
                float had = quota[parent];
                float taken = min(had, failed == 0 ? 1.0 : 1.0 / float(COLUMN_TRIES));
                // Every lane has read the quota before any writes it.
                GroupMemoryBarrierWithWaveSync();
                quota[parent] = had - taken;
                asked -= taken;
            }
            tries++;
        }
        if (cumulus)
            lobed = uint2(step_first, cluster.count - step_first);
    }
    // The cloud's own spheres, which its box holds: its fractus lie apart from it.
    uint cloud_end = cluster.count;
    cluster.limit += kept;
    cluster.fractus(record.place.w, shreds, record.shape.z / record.place.w);
    // What changes the spheres in place is the first lane's alone, then a sphere a lane.
    if (lane == 0)
    {
        // No sphere grew on the last one, so the others are as they would be without it.
        if (cluster.count == cluster.limit && cluster.count > 0)
        {
            float4 last = cloud_spheres_target[cluster.first + cluster.count - 1];
            cloud_spheres_target[cluster.first + cluster.count - 1] = float4(last.xyz, record.turn.w * last.w);
        }
        if (record.turn.z > 0.0)
            cluster.part(record.turn.z);
    }
    AllMemoryBarrierWithWaveSync();
    cluster.count = WaveReadLaneFirst(cluster.count);
    // From the recipe's frame to where the cloud lies.
    float3 low = FLOAT_MAX;
    float3 high = -FLOAT_MAX;
    for (uint k = lane; k < CLOUD_SPHERES_MAX; k += GROW_THREADS)
    {
        float4 sphere = k < cluster.count ? cloud_spheres_target[cluster.first + k] : float4(0.0);
        float3 turned = float3(record.turn.x * sphere.x + record.turn.y * sphere.z, sphere.y, record.turn.x * sphere.z - record.turn.y * sphere.x);
        float4 placed = float4(record.place.xyz + record.place.w * turned, record.place.w * sphere.w);
        cloud_spheres_target[cluster.first + k] = placed;
        if (k >= cluster.count)
        {
            cloud_parents_target[cluster.first + k] = NO_PARENT;
            continue;
        }
        if (k < cloud_end)
        {
            low = min(low, placed.xyz - placed.w);
            high = max(high, placed.xyz + placed.w);
        }
        if (cumulus && sphere_parts_target[cluster.first + k].w == SPHERE_TOWER)
        {
            float4 tower = sphere_towers_target[cluster.first + k];
            sphere_towers_target[cluster.first + k] = float4(record.place.y + record.place.w * tower.x, 1.0 / (record.place.w * (tower.y - tower.x)), tower.zw);
        }
    }
    low = WaveActiveMin(low);
    high = WaveActiveMax(high);
    if (lane != 0)
        return;
    cloud_sizes_target[group.x] = cluster.count;
    // A tile with no cloud has a box of no size where its cloud would lie.
    cloud_boxes_target[group.x] = cluster.count > 0 ? float4(0.5 * (low + high), 0.5 * distance(low, high)) : float4(record.place.xyz, 0.0);
}

// The points of a sphere's surface that its band is measured over: Spheres.zig's
// `band_probes`.
static const uint BAND_PROBES = 32;
// A group's probes' least and most shift, halved in count each step.
static groupshared float2 band_parts[BAND_PROBES];

// A group to a sphere, a thread to a probe of it, so that neighbouring threads read
// the billows' tables at neighbouring points: the least and the most the coarsest scale of its cloud's
// billows moves its surface, over points spread evenly on it, which every reading of
// that scale on the sphere is then held to; and with what the finer scales may add
// either way, where the sphere's surface may lie. A sphere small beside the scale's
// billows sees little of them, and so its band is narrow.
[shader("compute")]
[numthreads(BAND_PROBES, 1, 1)]
void measure_bands(uint3 thread: SV_DispatchThreadID, uint probe: SV_GroupIndex)
{
    // THREAD_ROW is a whole number of groups, so a group's threads share their sphere.
    uint index = thread_index(thread) / BAND_PROBES;
    if (!sphere_grown(index))
        return;
    CloudRecord cloud = cloud_records[index / CLOUD_SPHERES_MAX];
    // A cumulus's spheres blend with their neighbours, which reaches out by the most
    // of the blend, and its base's edge fades over its fringe: `part_reach`.
    float4 part = sky_cumulus() ? sphere_parts[index] : float4(0.0, 0.0, cloud.place.w, 0.0);
    float reach = part_reach(part);
    if (cloud.seed.z == 0)
    {
        if (probe == 0)
            sphere_bands_target[index] = float2(0.0, reach);
        return;
    }
    float4 sphere = cloud_spheres[index];
    // In the sphere's billows' own units.
    float deep = billow_deepening(part.z);
    float shift = billow_shift(0, cloud.seed.x, (cloud.to_recipe(sphere.xyz) * cloud.place.w + sphere.w * fibonacci_direction(probe, BAND_PROBES)) / part.z, UNHELD, billow_scales.stretch.w, 0.0, deep).w;
    band_parts[probe] = float2(shift);
    GroupMemoryBarrierWithGroupSync();
    for (uint half = BAND_PROBES / 2; half > 0; half /= 2)
    {
        if (probe < half)
            band_parts[probe] = float2(min(band_parts[probe].x, band_parts[probe + half].x), max(band_parts[probe].y, band_parts[probe + half].y));
        GroupMemoryBarrierWithGroupSync();
    }
    if (probe > 0)
        return;
    float2 rest = billow_reach(1, cloud.seed.z, billow_scales.stretch.w, deep);
    float2 band = part.z * float2(band_parts[0].x - rest.x, band_parts[0].y + rest.y);
    // A base's bottom moves by its wisps either way, and its upper flanks billow. A
    // cumulus's tower's billows lean out less where it is aged, down to not at all,
    // which moves its surface in by as much as the lean moved it out.
    float wisp = part.w == SPHERE_BASE ? part.z * wisp_reach(0, cloud.seed.z, deep) : 0.0;
    float unleaned = sky_cumulus() && part.w == SPHERE_TOWER ? billow_scales.stretch.w * part.z * wisp_reach(0, cloud.seed.z, deep) : 0.0;
    sphere_bands_target[index] = float2(min(band.x - unleaned, -wisp), max(band.y, wisp) + reach);
}
