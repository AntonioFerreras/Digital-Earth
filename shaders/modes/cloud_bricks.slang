// Makes the clouds' bricks each frame (src/render/clouds/BrickMap.zig,
// clouds/brick_map.slang) from the frame's spheres (clouds/sphere_pool.slang).
// `clear_bricks` empties the cascades. A group of threads to a sphere then visits the
// bricks its surface may cross once its cloud's billows displace it, and those it
// holds whole, three times over: `mark_bricks` flags them, `claim_bricks` gives each brick a cloud's
// surface may cross a slot of the pool, and `attach_clouds` notes on each slot the
// clouds that reach it. `count_bricks` turns the slots' count into `fill_bricks`'
// groups, one to a slot, a thread to each of its samples, which reads the density
// there off the spheres of the slot's clouds (clouds/sphere_billows.slang).

import clouds.bench_volume;
import clouds.brick_map;
import clouds.cloud_record;
import clouds.sphere_billows;
import clouds.sphere_pool;
import common.constants;
import shared.bindings;
import shared.uniforms;

RWStructuredBuffer<uint> brick_table_target;
RWStructuredBuffer<uint> brick_groups_target;
RWStructuredBuffer<uint> brick_rows_target;
// The slots claimed so far.
RWStructuredBuffer<uint> brick_cursor;
// Per slot, its brick's place in the table.
RWStructuredBuffer<uint> brick_slots;
// Per slot, SLOT_CLOUDS clouds that reach its brick, NO_CLOUD past the last.
RWStructuredBuffer<uint> brick_clouds;
// `fill_bricks`' group counts.
RWStructuredBuffer<uint> brick_arguments;
[format("r8")]
RWTexture3D<float> brick_voxels_target;

// The clouds a brick's voxels are read from at most: more that reach one brick go
// unseen there.
static const uint SLOT_CLOUDS = 4;
static const uint NO_CLOUD = 0xffffffff;
// The groups of a kernel a group to a sphere or to a slot lie in rows of this many, as
// a dispatch holds 65,535 along an axis at most.
static const uint GROUP_ROW = 1u << 10;
// A sphere's bricks are shared out among this many threads: one alone runs long over
// the thousands a sphere near the camera reaches.
static const uint SPHERE_THREADS = 64;

[shader("compute")]
[numthreads(64, 1, 1)]
void clear_bricks(uint3 thread: SV_DispatchThreadID)
{
    uint index = thread_index(thread);
    uint side = bricks.size.x;
    uint groups = side / GROUP_BRICKS;
    if (index == 0)
        brick_cursor[0] = 0;
    if (index < bricks.size.y)
    {
        brick_rows_target[2 * index] = side;
        brick_rows_target[2 * index + 1] = 0;
    }
    if (index < bricks.size.y * groups * groups * groups)
        brick_groups_target[index] = 0;
    if (index < bricks.size.y * side * side * side)
        brick_table_target[index] = 0;
}

// What a pass does with one of a sphere's bricks.
interface IBrickPass
{
    // The brick at `index` of the table, in the group at `group` of the groups: the
    // sphere, of cloud `cloud`, holds it whole where `solid`, and may cross it
    // otherwise.
    static void brick(uint index, uint group, bool solid, uint cloud);
    // The sphere's bricks in `cascade` lie in the rows from `low` up to `high`.
    static void rows(uint cascade, uint low, uint high);
};

// Half the length the surface's density fades over, a voxel's edge, in bricks' edges.
static const float FADE_HALF = 0.5 / float(BRICK_VOXELS);

// Hands `P` the bricks that the sphere of group `group` reaches, in each cascade those
// the cascade before does not cover: every SPHERE_THREADS-th of them, from the
// `thread`-th.
void sphere_bricks<P : IBrickPass>(uint3 group, uint thread)
{
    uint index = group.y * GROUP_ROW + group.x;
    if (!sphere_grown(index))
        return;
    float4 sphere = cloud_spheres[index];
    float2 band = sphere_bands[index];
    int side = int(bricks.size.x);
    for (uint cascade = 0; cascade < bricks.size.y; cascade++)
    {
        float edge = brick_edge(cascade);
        // No cloud of the sphere's lies past `outer` of its centre, and none but cloud
        // within `inner`.
        float outer = sphere.w + band.y + FADE_HALF * edge;
        float inner = sphere.w + band.x - FADE_HALF * edge;
        float3 corner = bricks.corners[cascade].xyz;
        float3 centre = sphere.xyz - corner;
        int3 low = max(int3(floor((centre - outer) / edge)), 0);
        int3 high = min(int3(floor((centre + outer) / edge)) + 1, side);
        if (any(high <= low))
            continue;
        // The bricks the cascade before covers, none for the first.
        int3 covered_low = side;
        int3 covered_high = side;
        if (cascade > 0)
        {
            covered_low = int3(round((bricks.corners[cascade - 1].xyz - corner) / edge));
            covered_high = covered_low + side / 2;
        }
        if (all(low >= covered_low && high <= covered_high))
            continue;
        int2 rows = int2(side, 0);
        uint3 span = uint3(high - low);
        for (uint k = thread; k < span.x * span.y * span.z; k += SPHERE_THREADS)
        {
            int3 brick = low + int3(uint3(k % span.x, k / span.x % span.y, k / (span.x * span.y)));
            if (all(brick >= covered_low && brick < covered_high))
                continue;
            // The brick's corners from the sphere's centre.
            float3 from = float3(brick) * edge - centre;
            float3 to = from + edge;
            if (length(clamp(float3(0.0), from, to)) > outer)
                continue;
            bool solid = length(max(abs(from), abs(to))) < inner;
            P.brick(brick_index(cascade, uint3(brick)), group_index(cascade, uint3(brick) / GROUP_BRICKS), solid, index / CLOUD_SPHERES_MAX);
            rows = int2(min(rows.x, brick.y), max(rows.y, brick.y + 1));
        }
        if (rows.x < rows.y)
            P.rows(cascade, uint(rows.x), uint(rows.y));
    }
}

struct Mark : IBrickPass
{
    static void brick(uint index, uint group, bool solid, uint cloud)
    {
        InterlockedOr(brick_table_target[index], solid ? BRICK_SOLID : BRICK_SURFACE);
        brick_groups_target[group] = 1;
    }

    static void rows(uint cascade, uint low, uint high)
    {
        InterlockedMin(brick_rows_target[2 * cascade], low);
        InterlockedMax(brick_rows_target[2 * cascade + 1], high);
    }
};

// The first sphere to claim a brick takes its slot.
struct Claim : IBrickPass
{
    static void brick(uint index, uint group, bool solid, uint cloud)
    {
        // Most bricks are claimed by the time a sphere comes to them.
        if ((brick_table_target[index] & (BRICK_SOLID | BRICK_CLAIMED)) != 0)
            return;
        uint before;
        InterlockedOr(brick_table_target[index], BRICK_CLAIMED, before);
        if ((before & BRICK_CLAIMED) != 0)
            return;
        uint slot;
        InterlockedAdd(brick_cursor[0], 1, slot);
        // With the pool full the brick shows as air.
        if (slot >= bricks.size.z)
            return;
        brick_slots[slot] = index;
        for (uint k = 0; k < SLOT_CLOUDS; k++)
            brick_clouds[SLOT_CLOUDS * slot + k] = NO_CLOUD;
        InterlockedOr(brick_table_target[index], (slot + 1) << BRICK_SLOT_SHIFT);
    }

    static void rows(uint cascade, uint low, uint high) {}
};

// A cloud takes the slot's first free place, unless it finds itself on the way.
struct Attach : IBrickPass
{
    static void brick(uint index, uint group, bool solid, uint cloud)
    {
        uint word = brick_table_target[index];
        if ((word & BRICK_SOLID) != 0 || (word >> BRICK_SLOT_SHIFT) == 0)
            return;
        uint first = SLOT_CLOUDS * ((word >> BRICK_SLOT_SHIFT) - 1);
        for (uint k = 0; k < SLOT_CLOUDS; k++)
        {
            // Another of the cloud's spheres has most often been here before.
            uint held = brick_clouds[first + k];
            if (held == NO_CLOUD)
                InterlockedCompareExchange(brick_clouds[first + k], NO_CLOUD, cloud, held);
            if (held == NO_CLOUD || held == cloud)
                return;
        }
    }

    static void rows(uint cascade, uint low, uint high) {}
};

[shader("compute")]
[numthreads(SPHERE_THREADS, 1, 1)]
void mark_bricks(uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    sphere_bricks<Mark>(group, thread);
}

[shader("compute")]
[numthreads(SPHERE_THREADS, 1, 1)]
void claim_bricks(uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    sphere_bricks<Claim>(group, thread);
}

[shader("compute")]
[numthreads(SPHERE_THREADS, 1, 1)]
void attach_clouds(uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    sphere_bricks<Attach>(group, thread);
}

// The slots that hold a brick.
uint slots_filled()
{
    return min(brick_cursor[0], bricks.size.z);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void count_bricks()
{
    uint slots = slots_filled();
    brick_arguments[0] = min(slots, GROUP_ROW);
    brick_arguments[1] = (slots + GROUP_ROW - 1) / GROUP_ROW;
    brick_arguments[2] = 1;
}

// The spheres of a slot's clouds at most, and those of them that reach its brick, in
// whatever order the threads found them.
static const uint CANDIDATES = SLOT_CLOUDS * CLOUD_SPHERES_MAX;
static groupshared uint reaching[CANDIDATES];
static groupshared uint reaching_count;
// The brick's samples' densities summed for its mean, in DENSITY_STEPS steps, each
// weighted as the trapezoid rule over the brick's voxels weights it: by half along
// each axis it lies at an end of.
static groupshared uint density_sum;
static const uint DENSITY_STEPS = 255;

// From `point` to the surface of the pool's sphere `index` as its cloud's billows
// displace it, where the density fades over `fade`.
float displaced(uint index, float3 point, float fade)
{
    float4 sphere = cloud_spheres[index];
    float2 band = sphere_bands[index];
    if (!(band.y > band.x))
        return distance(point, sphere.xyz) - sphere.w;
    CloudRecord cloud = cloud_records[index / CLOUD_SPHERES_MAX];
    float recipe_fade = fade / cloud.place.w;
    // The coarsest scale is held to what the band was measured from.
    float rest = billow_reach(1, cloud.seed.z);
    float2 held = band / cloud.place.w + float2(rest, -rest);
    float4 recipe_sphere = float4(cloud.to_recipe(sphere.xyz), sphere.w / cloud.place.w);
    return cloud.place.w * displaced_distance(cloud.to_recipe(point), recipe_sphere, cloud.seed.x, billows_shown(cloud.seed.z, recipe_fade), recipe_fade, held).x;
}

// A group to a slot, a thread to a sample. The threads first list, a sphere each, the
// spheres of the slot's clouds that reach the brick; each then reads its sample's
// density off those alone, and adds it to the brick's mean, by which a brick whose
// samples all came out cloud, or all air, is marked as such and read no more: the union's of the spheres as
// displaced, fading over a voxel across the surface, and no billow read where a
// sphere's band settles the sample.
[shader("compute")]
[numthreads(BRICK_SAMPLES, BRICK_SAMPLES, BRICK_SAMPLES)]
void fill_bricks(uint3 group: SV_GroupID, uint3 sample: SV_GroupThreadID, uint thread: SV_GroupIndex)
{
    uint slot = group.y * GROUP_ROW + group.x;
    if (slot >= slots_filled())
        return;
    uint index = brick_slots[slot];
    uint side = bricks.size.x;
    uint cascade = index / (side * side * side);
    uint3 brick = uint3(index % side, index / side % side, index / (side * side) % side);
    float edge = brick_edge(cascade);
    float voxel = edge / float(BRICK_VOXELS);
    float3 low = bricks.corners[cascade].xyz + float3(brick) * edge;
    if (thread == 0)
    {
        reaching_count = 0;
        density_sum = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    uint cloud = thread < CANDIDATES ? brick_clouds[SLOT_CLOUDS * slot + thread / CLOUD_SPHERES_MAX] : NO_CLOUD;
    if (cloud != NO_CLOUD)
    {
        uint of_pool = CLOUD_SPHERES_MAX * cloud + thread % CLOUD_SPHERES_MAX;
        float4 sphere = cloud_spheres[of_pool];
        float3 from = low - sphere.xyz;
        if (sphere_grown(of_pool) && length(clamp(float3(0.0), from, from + edge)) <= sphere.w + sphere_bands[of_pool].y + 0.5 * voxel)
        {
            uint place;
            InterlockedAdd(reaching_count, 1, place);
            reaching[place] = of_pool;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    float3 point = low + float3(sample) * voxel;
    // How near the union's surface is, negative inside, as far as the spheres settle it
    // with no billow read, and the sphere that holds the sample deepest.
    float nearest = FLOAT_MAX;
    float deepest = FLOAT_MAX;
    uint holder = 0;
    bool settled = false;
    for (uint k = 0; k < reaching_count && !settled; k++)
    {
        uint of_pool = reaching[k];
        float4 sphere = cloud_spheres[of_pool];
        float gap = distance(point, sphere.xyz) - sphere.w;
        if (gap < deepest)
        {
            deepest = gap;
            holder = k;
        }
        settled = gap < sphere_bands[of_pool].x - 0.5 * voxel;
    }
    // The deepest holder is read first: where its displaced surface holds the sample,
    // no other is read.
    for (uint n = 0; n < reaching_count && !settled; n++)
    {
        uint of_pool = reaching[n == 0 ? holder : n <= holder ? n - 1 : n];
        float4 sphere = cloud_spheres[of_pool];
        // Farther than a surface already read, even were it displaced the most.
        if (distance(point, sphere.xyz) - sphere.w - sphere_bands[of_pool].y > min(nearest, 0.5 * voxel))
            continue;
        nearest = min(nearest, displaced(of_pool, point, voxel));
        settled = nearest < -0.5 * voxel;
    }
    float density = settled ? 1.0 : saturate(0.5 - nearest / voxel);
    brick_voxels_target[slot_texel(slot) + sample] = sqrt(density);
    uint3 weights = select(sample == 0 || sample == BRICK_VOXELS, uint3(1), uint3(2));
    InterlockedAdd(density_sum, weights.x * weights.y * weights.z * uint(density * float(DENSITY_STEPS) + 0.5));
    GroupMemoryBarrierWithGroupSync();
    if (thread == 0)
    {
        uint whole = 8 * BRICK_VOXELS * BRICK_VOXELS * BRICK_VOXELS * DENSITY_STEPS;
        if (density_sum == whole)
            InterlockedOr(brick_table_target[index], BRICK_SOLID);
        else if (density_sum == 0)
            InterlockedAnd(brick_table_target[index], (1u << BRICK_SLOT_SHIFT) - 1);
        else
            InterlockedOr(brick_table_target[index], ((density_sum * BRICK_MEAN_STEPS + whole / 2) / whole) << BRICK_MEAN_SHIFT);
    }
}
