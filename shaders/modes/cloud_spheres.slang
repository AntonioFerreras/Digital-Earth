// Makes the clouds' spheres each frame (src/render/clouds/Spheres.zig,
// clouds/sphere_pool.slang): `place_clouds` writes the records of a sky of clouds,
// where the host has not placed them, `grow` grows every cloud's spheres,
// `measure_bands` finds how far each sphere's billows move its surface, and
// `measure_sun` fills each sphere's table of the cloud between it and the sun.
//
// `grow` runs a group of threads to a cloud, from its seed alone: two rows of large
// spheres, lobes on them, a tower with its own lobes, then small and tiny spheres over
// the surface, each attached to the surface of one grown before it, its parent, and
// kept where enough of it sticks out of the cluster. The group's first thread draws
// and decides; all of them probe a drawn sphere's surface at once, a probe each, as
// one thread alone runs long however idle the GPU is. A seed's cloud is the same on every device up to the last bits of its
// sines: the generator is xoshiro256++ seeded by splitmix64, read as Zig's
// std.Random reads it.

import clouds.bench_volume;
import clouds.cloud_record;
import clouds.sphere_billows;
import clouds.sphere_pool;
import common.constants;
import common.geometry;
import common.rng;
import shared.bindings;

RWStructuredBuffer<CloudRecord> cloud_records_target;
RWStructuredBuffer<float2> sphere_bands_target;
RWStructuredBuffer<float4> cloud_spheres_target;
RWStructuredBuffer<uint> cloud_parents_target;
RWStructuredBuffer<uint> cloud_sizes_target;
RWStructuredBuffer<float> sun_tables_target;

// How far out of its parent a new sphere's centre lies, in the parent's radii.
static const float ATTACHMENT = 0.95;
static const uint PROBE_COUNT = 96;
// The cloud so far, in recipe units, and the sphere being tried, for the group's
// probes: how many of them lie outside every sphere so far.
static groupshared float4 grown[CLOUD_SPHERES_MAX];
static groupshared uint grown_count;
static groupshared float4 tried;
static groupshared uint tried_outside;
static groupshared bool trying;
static const uint TRIES_MAX = 20000;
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

// A cloud's spheres as they grow, in recipe units, in its block of the buffers.
// A thread to a tile of the sky's square about the camera: the tiles lie on a grid
// the wind carries, so that a cloud keeps its tile, and with it its seed and its
// place there, while the camera and the wind move. The clouds' heights follow the
// planet's curve away from the bench frame's origin.
[shader("compute")]
[numthreads(64, 1, 1)]
void place_clouds(uint3 thread: SV_DispatchThreadID)
{
    uint side = pool.counts.z;
    if (thread.x >= side * side)
        return;
    float edge = pool.sky.x;
    float2 camera = to_bench(frame.camera_position.xyz).xz;
    int2 tile = int2(floor((camera - pool.drift.xy) / edge)) - int(side / 2) + int2(thread.x % side, thread.x / side);
    uint4 hash = pcg4d(uint4(uint2(tile), 0, 0));
    float2 at = (float2(tile) + float2(hash.xy) / 4294967296.0) * edge + pool.drift.xy;
    float turn = float(hash.z) / 4294967296.0 * 2.0 * PI;
    float planet = PLANET_RADIUS / bench.origin.w;
    CloudRecord record;
    record.place = float4(at.x, pool.sky.y - dot(at, at) / (2.0 * planet), at.y, pool.sky.z);
    record.turn = float4(cos(turn), sin(turn), 0.0, 0.0);
    record.seed = uint4(hash.w, CLOUD_SPHERES_MAX, pool.counts.w, 0);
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
// Lobes on the rows, lobes on the tower, then small and tiny spheres over all.
static const GrowStep grow_steps[GROW_STEPS] = {
    { 10, float2(0.65, 0.95), 0.35, 0.35 },
    { 6, float2(0.3, 0.5), 0.0, 0.4 },
    { 34, float2(0.3, 0.5), -0.25, 0.4 },
    { 60, float2(0.13, 0.24), -0.3, 0.45 },
};

struct Cluster
{
    uint first;
    uint count;
    // The spheres it grows at most.
    uint limit;
    Random random;

    [mutating]
    void add(float4 sphere, uint parent)
    {
        if (count == limit)
            return;
        cloud_spheres_target[first + count] = sphere;
        cloud_parents_target[first + count] = parent;
        grown[count] = sphere;
        count++;
        grown_count = count;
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
[numthreads(PROBE_COUNT, 1, 1)]
void grow(uint3 group: SV_GroupID, uint probe: SV_GroupIndex)
{
    if (group.x >= pool.counts.x)
        return;
    bool leads = probe == 0;
    CloudRecord record = cloud_records[group.x];
    Cluster cluster = { CLOUD_SPHERES_MAX * group.x, 0, min(record.seed.y, CLOUD_SPHERES_MAX), Random(uint64_t(record.seed.x)) };
    if (leads)
    {
        for (uint row = 0; row < 2; row++)
        {
            float z = row == 0 ? -0.9 : 0.9;
            float x = -3.2 + 0.5 * float(row);
            while (x < 3.2)
            {
                float radius = cluster.random.uniform(0.9, 1.25);
                float y = 0.55 * radius + cluster.random.uniform(-0.1, 0.1);
                cluster.add(float4(x, y, z + cluster.random.uniform(-0.3, 0.3), radius), NO_PARENT);
                x += radius * cluster.random.uniform(1.05, 1.35);
            }
        }
    }
    for (uint index = 0; index < GROW_STEPS; index++)
    {
        GrowStep step = grow_steps[index];
        uint2 parents = 0;
        if (leads && index == 1)
        {
            parents.x = cluster.count;
            cluster.add(float4(0.8, 2.6, 0.2, 0.85), NO_PARENT);
            cluster.add(float4(1.0, 3.5, 0.1, 0.7), NO_PARENT);
            cluster.add(float4(1.15, 4.25, 0.25, 0.55), NO_PARENT);
            parents.y = cluster.count - parents.x;
        }
        uint left = step.wanted;
        uint tries = 0;
        while (true)
        {
            uint parent = NO_PARENT;
            if (leads)
            {
                trying = left > 0 && tries < TRIES_MAX && cluster.count < cluster.limit;
                if (trying)
                {
                    tried = cluster.draw(step, parents, parent);
                    tried_outside = 0;
                }
            }
            GroupMemoryBarrierWithGroupSync();
            if (!trying)
                break;
            float3 pos = tried.xyz + tried.w * fibonacci_direction(probe, PROBE_COUNT);
            bool held = false;
            for (uint other = 0; other < grown_count && !held; other++)
            {
                float3 d = pos - grown[other].xyz;
                held = dot(d, d) < grown[other].w * grown[other].w;
            }
            if (!held)
                InterlockedAdd(tried_outside, 1);
            GroupMemoryBarrierWithGroupSync();
            if (leads)
            {
                if (float(tried_outside) / float(PROBE_COUNT) > step.exposed_min)
                {
                    cluster.add(tried, parent);
                    left--;
                }
                tries++;
            }
        }
    }
    if (!leads)
        return;
    if (record.turn.z > 0.0)
        cluster.part(record.turn.z);
    // From the recipe's frame to where the cloud lies.
    for (uint k = 0; k < CLOUD_SPHERES_MAX; k++)
    {
        float4 sphere = k < cluster.count ? cloud_spheres_target[cluster.first + k] : float4(0.0);
        float3 turned = float3(record.turn.x * sphere.x + record.turn.y * sphere.z, sphere.y, record.turn.x * sphere.z - record.turn.y * sphere.x);
        cloud_spheres_target[cluster.first + k] = float4(record.place.xyz + record.place.w * turned, record.place.w * sphere.w);
        if (k >= cluster.count)
            cloud_parents_target[cluster.first + k] = NO_PARENT;
    }
    cloud_sizes_target[group.x] = cluster.count;
}

// The points of a sphere's surface that its band is measured over.
static const uint BAND_PROBES = 32;

// A thread to a sphere: the least and the most the coarsest scale of its cloud's
// billows moves its surface, over points spread evenly on it, which every reading of
// that scale on the sphere is then held to; and with what the finer scales may add
// either way, where the sphere's surface may lie. A sphere small beside the scale's
// billows sees little of them, and so its band is narrow.
[shader("compute")]
[numthreads(64, 1, 1)]
void measure_bands(uint3 thread: SV_DispatchThreadID)
{
    uint index = thread_index(thread);
    if (!sphere_grown(index))
        return;
    CloudRecord cloud = cloud_records[index / CLOUD_SPHERES_MAX];
    float2 band = 0.0;
    if (cloud.seed.z > 0)
    {
        float4 sphere = cloud_spheres[index];
        float3 centre = cloud.to_recipe(sphere.xyz);
        float radius = sphere.w / cloud.place.w;
        band = float2(FLOAT_MAX, -FLOAT_MAX);
        for (uint probe = 0; probe < BAND_PROBES; probe++)
        {
            float shift = billow_shift(0, cloud.seed.x, centre + radius * fibonacci_direction(probe, BAND_PROBES), UNHELD).w;
            band = float2(min(band.x, shift), max(band.y, shift));
        }
        float rest = billow_reach(1, cloud.seed.z);
        band = cloud.place.w * float2(band.x - rest, band.y + rest);
    }
    sphere_bands_target[index] = band;
}

// A thread to a line of a sphere's table: the length of the cloud's spheres' union
// along the line from where it leaves the sphere, the stretches it spends in each
// merged from the nearest on. Other clouds do not shade it yet.
[shader("compute")]
[numthreads(64, 1, 1)]
void measure_sun(uint3 thread: SV_DispatchThreadID)
{
    uint side = pool.counts.y;
    uint lines = side * side;
    uint entry = thread_index(thread);
    uint index = entry / lines;
    if (!sphere_grown(index))
        return;
    uint line = entry % lines;
    float4 sphere = cloud_spheres[index];
    SunFrame frame = SunFrame(bench_sun_direction());
    float2 across = ((float2(line % side, line / side) + 0.5) / float(side) * 2.0 - 1.0) * sphere.w;
    float half = sqrt(max(sphere.w * sphere.w - dot(across, across), 0.0));
    float3 from = sphere.xyz + across.x * frame.right + across.y * frame.up + half * frame.sun;
    uint cloud = index / CLOUD_SPHERES_MAX;
    uint first = cloud * CLOUD_SPHERES_MAX;
    uint size = cloud_sizes[cloud];
    float reach = 0.0;
    float chord = 0.0;
    for (uint merged = 0; merged < size; merged++)
    {
        float start = FLOAT_MAX;
        float stop = 0.0;
        for (uint k = 0; k < size; k++)
        {
            float4 other = cloud_spheres[first + k];
            float2 hit = ray_sphere(from - other.xyz, frame.sun, other.w);
            // A miss lies behind as well.
            if (hit.y <= reach)
                continue;
            float begin = max(hit.x, reach);
            if (begin < start || (begin == start && hit.y > stop))
            {
                start = begin;
                stop = hit.y;
            }
        }
        if (start == FLOAT_MAX)
            break;
        chord += stop - start;
        reach = stop;
    }
    sun_tables_target[entry] = chord;
}
