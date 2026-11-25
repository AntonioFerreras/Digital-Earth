// Makes the clouds' bricks each frame (src/render/clouds/BrickMap.zig,
// clouds/brick_map.slang) from the frame's spheres (clouds/sphere_pool.slang).
// `clear_bricks` empties the cascades. The spheres are then listed by where they lie
// (clouds/sphere_lists.slang): `count_lists` counts each cell's and notes the cells
// that have any, `place_lists` gives each of those its place in the lists' pool, and
// `fill_lists` writes the spheres there. A group of threads to a sphere visits the
// bricks its surface may cross once its billows displace it, and those it holds
// whole, twice over: `mark_bricks` flags them and `claim_bricks` gives each brick a
// surface may cross a slot of the voxels' pool. `count_bricks` turns the slots' count
// into `fill_bricks`' groups, one to a slot, a thread to each of its samples, which
// reads the density there off the spheres its brick's cells list
// (clouds/sphere_billows.slang).

import clouds.bench_frame;
import clouds.brick_map;
import clouds.cloud_record;
import clouds.sphere_billows;
import clouds.sphere_lists;
import clouds.sphere_pool;
import common.constants;
import shared.bindings;
import shared.uniforms;

RWStructuredBuffer<uint> brick_table_target;
RWStructuredBuffer<uint> brick_groups_target;
RWStructuredBuffer<uint> brick_rows_target;
// The slots claimed so far, the words of the lists' pool taken so far, the most
// spheres that reached one brick where they were more than its voxels are read from,
// and the cells that list any sphere.
RWStructuredBuffer<uint> brick_cursor;
// Per slot, its brick's place in the table.
RWStructuredBuffer<uint> brick_slots;
// Per cell of the lists, where its list starts in `list_spheres_target`, as
// `list_start` reads it; before `place_lists`, how many spheres it lists.
RWStructuredBuffer<uint> list_heads_target;
// The cells that list any sphere, in whatever order `count_lists` came to them.
RWStructuredBuffer<uint> list_cells_target;
// The lists' pool: a list is its spheres' count, then their places in the sphere
// pool. The first word is the list of the cells that list nothing.
RWStructuredBuffer<uint> list_spheres_target;
// `fill_bricks`' group counts.
RWStructuredBuffer<uint> brick_arguments;
[format("r8")]
RWTexture3D<float> brick_voxels_target;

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
    {
        brick_cursor[0] = 0;
        brick_cursor[1] = 1;
        brick_cursor[2] = 0;
        brick_cursor[3] = 0;
        list_spheres_target[0] = 0;
    }
    if (index < list_cells())
        list_heads_target[index] = 0;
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
    // sphere holds it whole where `solid`, and may cross it otherwise.
    static void brick(uint index, uint group, bool solid);
    // The sphere's bricks in `cascade` lie in the rows from `low` up to `high`.
    static void rows(uint cascade, uint low, uint high);
};

// Half the length the surface's density fades over, a voxel's edge, in bricks' edges.
static const float FADE_HALF = 0.5 / float(BRICK_VOXELS);

// None of a sphere's cloud lies past this of its centre in a cascade of bricks `edge`
// wide, the sphere's billows displacing its surface within `band`.
float sphere_reach(float4 sphere, float2 band, float edge)
{
    return sphere.w + band.y + FADE_HALF * edge;
}

// The bricks of `cascade` that the cascade before covers, from `low` up to `high`:
// none for the first.
void covered_bricks(uint cascade, out int3 low, out int3 high)
{
    int side = int(bricks.size.x);
    low = side;
    high = side;
    if (cascade > 0)
    {
        low = int3(round((bricks.corners[cascade - 1].xyz - bricks.corners[cascade].xyz) / brick_edge(cascade)));
        high = low + side / 2;
    }
}

// What a pass does with one of the cells that list a sphere.
interface ICellPass
{
    // The cell at `head` of the lists' heads lists the pool's sphere `sphere`.
    static void cell(uint head, uint sphere);
};

// Hands `P` the cells that list the pool's sphere `index`: in each cascade those of
// its level there that it reaches and the cascade before does not cover.
void sphere_cells<P : ICellPass>(uint index)
{
    if (!sphere_grown(index))
        return;
    float4 sphere = cloud_spheres[index];
    float2 band = sphere_bands[index];
    for (uint cascade = 0; cascade < bricks.size.y; cascade++)
    {
        float reach = sphere_reach(sphere, band, brick_edge(cascade));
        uint level = list_level(cascade, reach);
        float edge = brick_edge(cascade) * float(1u << level);
        float3 centre = sphere.xyz - bricks.corners[cascade].xyz;
        int3 low = max(int3(floor((centre - reach) / edge)), 0);
        int3 high = min(int3(floor((centre + reach) / edge)) + 1, int(bricks.size.x >> level));
        if (any(high <= low))
            continue;
        int3 covered_low;
        int3 covered_high;
        covered_bricks(cascade, covered_low, covered_high);
        for (int z = low.z; z < high.z; z++)
            for (int y = low.y; y < high.y; y++)
                for (int x = low.x; x < high.x; x++)
                {
                    int3 cell = int3(x, y, z);
                    int3 first = cell << level;
                    if (all(first >= covered_low && first + (1 << level) <= covered_high))
                        continue;
                    float3 from = float3(cell) * edge - centre;
                    if (length(clamp(float3(0.0), from, from + edge)) <= reach)
                        P.cell(list_cell(cascade, level, uint3(cell)), index);
                }
    }
}

struct CountCell : ICellPass
{
    static void cell(uint head, uint sphere)
    {
        uint before;
        InterlockedAdd(list_heads_target[head], 1, before);
        if (before != 0)
            return;
        uint place;
        InterlockedAdd(brick_cursor[3], 1, place);
        // A cell past the room for them is never placed, and lists nothing.
        if (place < bricks.lists.y)
            list_cells_target[place] = head;
    }
};

struct ListCell : ICellPass
{
    static void cell(uint head, uint sphere)
    {
        uint list = list_start(list_heads_target[head]);
        // A cell the pool had no room for lists nothing.
        if (list == 0)
            return;
        uint place;
        InterlockedAdd(list_spheres_target[list], 1, place);
        list_spheres_target[list + 1 + place] = sphere;
    }
};

[shader("compute")]
[numthreads(64, 1, 1)]
void count_lists(uint3 thread: SV_DispatchThreadID)
{
    sphere_cells<CountCell>(thread_index(thread));
}

// A thread to a cell that lists any sphere.
[shader("compute")]
[numthreads(64, 1, 1)]
void place_lists(uint3 thread: SV_DispatchThreadID)
{
    uint listed = thread_index(thread);
    if (listed >= min(brick_cursor[3], bricks.lists.y))
        return;
    uint head = list_cells_target[listed];
    uint count = list_heads_target[head];
    uint list;
    InterlockedAdd(brick_cursor[1], count + 1, list);
    if (list + count + 1 > bricks.lists.x)
    {
        list_heads_target[head] = 0;
        return;
    }
    // `fill_lists` counts the list's spheres again as it writes them.
    list_spheres_target[list] = 0;
    list_heads_target[head] = list | LIST_PLACED;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void fill_lists(uint3 thread: SV_DispatchThreadID)
{
    sphere_cells<ListCell>(thread_index(thread));
}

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
        float outer = sphere_reach(sphere, band, edge);
        // None but cloud lies within `inner` of the sphere's centre.
        float inner = sphere.w + band.x - FADE_HALF * edge;
        float3 corner = bricks.corners[cascade].xyz;
        float3 centre = sphere.xyz - corner;
        int3 low = max(int3(floor((centre - outer) / edge)), 0);
        int3 high = min(int3(floor((centre + outer) / edge)) + 1, side);
        if (any(high <= low))
            continue;
        int3 covered_low;
        int3 covered_high;
        covered_bricks(cascade, covered_low, covered_high);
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
            P.brick(brick_index(cascade, uint3(brick)), group_index(cascade, uint3(brick) / GROUP_BRICKS), solid);
            rows = int2(min(rows.x, brick.y), max(rows.y, brick.y + 1));
        }
        if (rows.x < rows.y)
            P.rows(cascade, uint(rows.x), uint(rows.y));
    }
}

struct Mark : IBrickPass
{
    static void brick(uint index, uint group, bool solid)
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
    static void brick(uint index, uint group, bool solid)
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
        InterlockedOr(brick_table_target[index], (slot + 1) << BRICK_SLOT_SHIFT);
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

// Where the lists of the brick's cells start past their counts, a level each, and how
// many spheres each lists.
static groupshared uint listed_first[LIST_LEVELS];
static groupshared uint listed_count[LIST_LEVELS];
// The spheres a brick's voxels are read from at most: more that reach it go unseen.
static const uint REACHING_MAX = 512;
// Those of the listed that reach the brick, in whatever order the threads found them,
// and how many do, though they be more than are kept.
static groupshared uint reaching[REACHING_MAX];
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

// A group to a slot, a thread to a sample. The threads first keep, of the spheres the
// brick's cells list, those that reach the brick; each then reads its sample's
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
    if (thread < LIST_LEVELS)
    {
        uint list = list_start(list_heads_target[list_cell(cascade, thread, brick >> thread)]);
        listed_first[thread] = list + 1;
        listed_count[thread] = list_spheres_target[list];
    }
    GroupMemoryBarrierWithGroupSync();
    // The listed spheres are shared out among the threads, level after level.
    uint level = 0;
    uint before = 0;
    for (uint listed = thread;; listed += BRICK_SAMPLES * BRICK_SAMPLES * BRICK_SAMPLES)
    {
        while (level < LIST_LEVELS && listed - before >= listed_count[level])
            before += listed_count[level++];
        if (level == LIST_LEVELS)
            break;
        uint of_pool = list_spheres_target[listed_first[level] + listed - before];
        float4 sphere = cloud_spheres[of_pool];
        float3 from = low - sphere.xyz;
        if (length(clamp(float3(0.0), from, from + edge)) <= sphere_reach(sphere, sphere_bands[of_pool], edge))
        {
            uint place;
            InterlockedAdd(reaching_count, 1, place);
            if (place < REACHING_MAX)
                reaching[place] = of_pool;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint reached = min(reaching_count, REACHING_MAX);
    float3 point = low + float3(sample) * voxel;
    // How near the union's surface is, negative inside, as far as the spheres settle it
    // with no billow read, and the sphere that holds the sample deepest.
    float nearest = FLOAT_MAX;
    float deepest = FLOAT_MAX;
    uint holder = 0;
    bool settled = false;
    for (uint k = 0; k < reached && !settled; k++)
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
    for (uint n = 0; n < reached && !settled; n++)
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
        if (reaching_count > REACHING_MAX)
            InterlockedMax(brick_cursor[2], reaching_count);
        uint whole = 8 * BRICK_VOXELS * BRICK_VOXELS * BRICK_VOXELS * DENSITY_STEPS;
        if (density_sum == whole)
            InterlockedOr(brick_table_target[index], BRICK_SOLID);
        else if (density_sum == 0)
            InterlockedAnd(brick_table_target[index], (1u << BRICK_SLOT_SHIFT) - 1);
        else
            InterlockedOr(brick_table_target[index], ((density_sum * BRICK_MEAN_STEPS + whole / 2) / whole) << BRICK_MEAN_SHIFT);
    }
}
