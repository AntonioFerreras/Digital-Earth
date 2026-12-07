// Makes the clouds' bricks each frame (src/render/clouds/BrickMap.zig,
// clouds/brick_map.slang) from the frame's spheres (clouds/sphere_pool.slang): every
// brick, or those the frame makes anew (`brick_made`), the others keeping theirs and
// their slots from earlier frames. Where it keeps some, `release_bricks` first gives
// up the slots of the bricks it makes anew and of those a cascade's box moved off,
// and moves the others' places with their boxes; `keep_bricks` and `shift_bricks`
// move the table of a cascade whose box moved, a cascade at a time. `clear_bricks`
// empties what the frame makes of the other cascades, and every cell of the lists.
// The spheres are then listed by where they lie
// (clouds/sphere_lists.slang): `count_lists` counts each cell's and notes the cells
// that have any, `place_lists` gives each of those its place in the lists' pool, and
// `fill_lists` writes the spheres there. A group of threads to a sphere visits the
// bricks its surface may cross once its billows displace it, and those it holds
// whole, twice over: `mark_bricks` flags them and `claim_bricks` gives each brick a
// surface may cross a slot of the voxels' pool, one given up first. Where the frame
// keeps some cascades, `review_bricks` has their bricks that came into view filled
// again with the billows a view shows, ahead of their turn. `count_bricks`
// turns the claims' count into `fill_bricks`' groups, one to a slot claimed, a thread
// to each of its samples, which
// reads the density there off the spheres its brick's cells list
// (clouds/sphere_billows.slang). `bound_bricks`, run only for the kernels that track
// collisions, finds the most each slot's density reads.

import clouds.bench_frame;
import clouds.brick_map;
import clouds.cloud_record;
import clouds.sphere_billows;
import clouds.sphere_lists;
import clouds.sphere_pool;
import common.constants;
import common.rng;
import shared.bindings;
import shared.uniforms;

RWStructuredBuffer<uint> brick_table_target;
RWStructuredBuffer<uint> brick_groups_target;
RWStructuredBuffer<uint> brick_rows_target;
// The slots handed out so far, held or given up since; the words of the lists' pool
// taken so far; the most spheres that reached one brick where they were more than
// its voxels are read from; the cells that list any sphere; the slots given up; how
// many of those the frame's claims took, the count past them too; and the slots the
// claims gave.
RWStructuredBuffer<uint> brick_cursor;
// Per slot, its brick's place in the table, or the last brick's that held it: a slot
// is its brick's while the brick's table word names it.
RWStructuredBuffer<uint> brick_slots;
// The slots given up, the last given up last.
RWStructuredBuffer<uint> brick_free;
// The table and groups of the cascade a dispatch moves, as they were.
RWStructuredBuffer<uint> brick_kept;
RWStructuredBuffer<uint> brick_kept_groups;
// The slots the frame fills: those its claims gave, and those `review_bricks` gives
// back to be filled again.
RWStructuredBuffer<uint> brick_fresh;
// Per slot, how many scales of billows its brick was filled with.
RWStructuredBuffer<uint> brick_detail;
// Per cell of the lists, where its list starts in `list_spheres_target`, as
// `list_start` reads it; before `place_lists`, how many spheres it lists.
RWStructuredBuffer<uint> list_heads_target;
// The cells that list any sphere, in whatever order `count_lists` came to them.
RWStructuredBuffer<uint> list_cells_target;
// The lists' pool: a list is its spheres' count, then their places in the sphere
// pool. The first word is the list of the cells that list nothing.
RWStructuredBuffer<uint> list_spheres_target;
// The group counts of the kernels a group to a slot handed out, and of `fill_bricks`.
RWStructuredBuffer<uint> brick_arguments;
RWStructuredBuffer<uint> brick_fill_arguments;
// The groups the frame's spheres mark, which `claim_bricks` claims the marked bricks
// of, `brick_cursor[7]` of them, and its groups.
RWStructuredBuffer<uint> brick_marked_groups;
RWStructuredBuffer<uint> brick_claim_arguments;
[format("r8")]
RWTexture3D<float> brick_voxels_target;
// clouds/brick_map.slang's `brick_means` and `brick_pyramid`.
RWStructuredBuffer<float> brick_means_target;
[format("rg16f")]
RWTexture3D<float2> brick_pyramid_target;
RWStructuredBuffer<float> brick_bounds_target;

// The groups of a kernel a group to a sphere or to a slot lie in rows of this many, as
// a dispatch holds 65,535 along an axis at most.
static const uint GROUP_ROW = 1u << 10;
// A sphere's bricks are shared out among this many threads: one alone runs long over
// the thousands a sphere near the camera reaches.

uint3 brick_place(uint index)
{
    uint side = bricks.size.x;
    return uint3(index % side, index / side % side, index / (side * side) % side);
}

// Whether the frame makes the brick at `brick` of `cascade` anew: every brick of a
// cascade it makes whole, those its box moved onto, and those of the frame's slab
// (`bricks.refresh`).
bool brick_made(uint cascade, int3 brick)
{
    int4 shift = bricks.shifts[cascade];
    int3 before = brick + shift.xyz;
    if (shift.w != 0 || any(before < 0 || before >= int(bricks.size.x)))
        return true;
    // Corners lie on whole bricks of their cascade.
    uint along = uint(int(round(bricks.corners[cascade].z / brick_edge(cascade))) + brick.z) & (bricks.size.x - 1);
    return along >= bricks.refresh.z && along < bricks.refresh.w;
}

void give_up(uint slot)
{
    uint place;
    InterlockedAdd(brick_cursor[4], 1, place);
    brick_free[place] = slot;
}

// A thread to a slot of the pool.
[shader("compute")]
[numthreads(64, 1, 1)]
void release_bricks(uint3 thread: SV_DispatchThreadID)
{
    uint slot = thread_index(thread);
    if (slot >= min(brick_cursor[0], bricks.size.z))
        return;
    uint index = brick_slots[slot];
    if ((brick_table_target[index] >> BRICK_SLOT_SHIFT) != slot + 1)
        return;
    uint side = bricks.size.x;
    uint cascade = index / (side * side * side);
    int3 brick = int3(brick_place(index)) - bricks.shifts[cascade].xyz;
    if (any(brick < 0 || brick >= int(side)) || brick_made(cascade, brick))
        give_up(slot);
    else
        brick_slots[slot] = brick_index(cascade, uint3(brick));
}

// A thread to a brick of the cascade the dispatch moves.
[shader("compute")]
[numthreads(64, 1, 1)]
void keep_bricks(uint3 thread: SV_DispatchThreadID)
{
    uint at = thread_index(thread);
    uint cascade = bricks.lists.w;
    uint side = bricks.size.x;
    uint groups = side / GROUP_BRICKS;
    if (at < side * side * side)
        brick_kept[at] = brick_table_target[cascade * side * side * side + at];
    if (at < groups * groups * groups)
        brick_kept_groups[at] = brick_groups_target[cascade * groups * groups * groups + at];
}

// A thread to a brick of the cascade the dispatch moves: what its box held there
// before, or nothing where the frame makes the brick, with its groups and rows.
[shader("compute")]
[numthreads(64, 1, 1)]
void shift_bricks(uint3 thread: SV_DispatchThreadID)
{
    uint at = thread_index(thread);
    uint cascade = bricks.lists.w;
    int side = int(bricks.size.x);
    int3 shift = bricks.shifts[cascade].xyz;
    if (at == 0)
    {
        int2 rows = clamp(int2(brick_rows_target[2 * cascade], brick_rows_target[2 * cascade + 1]) - shift.y, 0, side);
        brick_rows_target[2 * cascade] = rows.x < rows.y ? uint(rows.x) : uint(side);
        brick_rows_target[2 * cascade + 1] = rows.x < rows.y ? uint(rows.y) : 0;
    }
    if (at < uint(side * side * side))
    {
        int3 brick = int3(brick_place(at));
        brick_table_target[brick_index(cascade, uint3(brick))] = brick_made(cascade, brick) ? 0 : brick_kept[brick_index(0, uint3(brick + shift))];
    }
    // The boxes move by whole groups, and a group's bricks are all made or none.
    uint groups = uint(side) / GROUP_BRICKS;
    if (at < groups * groups * groups)
    {
        int3 group = int3(at % groups, at / groups % groups, at / (groups * groups));
        brick_groups_target[group_index(cascade, uint3(group))] = brick_made(cascade, group * int(GROUP_BRICKS)) ? 0 : brick_kept_groups[group_index(0, uint3(group + shift / int(GROUP_BRICKS)))];
    }
}

// Whether `clear_bricks` empties the brick at `brick` of `cascade`: one the frame makes
// of a cascade whose box stayed, or of one it makes whole.
bool cleared(uint cascade, int3 brick)
{
    int4 shift = bricks.shifts[cascade];
    return (shift.w != 0 || all(shift.xyz == 0)) && brick_made(cascade, brick);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void clear_bricks(uint3 thread: SV_DispatchThreadID)
{
    uint index = thread_index(thread);
    uint side = bricks.size.x;
    uint groups = side / GROUP_BRICKS;
    if (index == 0)
    {
        if (bricks.refresh.x == 0)
        {
            brick_cursor[0] = 0;
            brick_cursor[4] = 0;
        }
        brick_cursor[1] = 1;
        brick_cursor[2] = 0;
        brick_cursor[3] = 0;
        brick_cursor[5] = 0;
        brick_cursor[6] = 0;
        brick_cursor[7] = 0;
        list_spheres_target[0] = 0;
    }
    if (index < list_cells())
        list_heads_target[index] = 0;
    if (index < bricks.size.y && bricks.shifts[index].w != 0)
    {
        brick_rows_target[2 * index] = side;
        brick_rows_target[2 * index + 1] = 0;
    }
    uint cascade_groups = groups * groups * groups;
    if (index < bricks.size.y * cascade_groups)
    {
        uint at = index % cascade_groups;
        int3 group = int3(at % groups, at / groups % groups, at / (groups * groups));
        if (cleared(index / cascade_groups, group * int(GROUP_BRICKS)))
            brick_groups_target[index] = 0;
    }
    uint cascade_bricks = side * side * side;
    if (index < bricks.size.y * cascade_bricks && cleared(index / cascade_bricks, int3(brick_place(index))))
        brick_table_target[index] = 0;
}

// The bricks of `cascade` that its lists and bricks leave out, from `low` up to
// `high`: those the cascade before covers where the frame leaves them out, else none.
void left_out(uint cascade, out int3 low, out int3 high)
{
    covered_bricks(cascade, low, high);
    if (bricks.refresh.y == 0)
    {
        low = int(bricks.size.x);
        high = low;
    }
}

// What a pass does with one of the cells that list a sphere.
interface ICellPass
{
    // The cell at `head` of the lists' heads lists the pool's sphere `sphere`.
    static void cell(uint head, uint sphere);
};

// Hands `P` the cells that list the pool's sphere `index`: in each cascade those of
// its level there that it reaches and that are not `left_out`.
void sphere_cells<P : ICellPass>(uint index)
{
    if (!sphere_grown(index))
        return;
    float4 sphere = cloud_spheres[index];
    float2 band = wisped_band(index);
    for (uint cascade = 0; cascade < bricks.size.y; cascade++)
    {
        float reach = list_reach(sphere, band, brick_edge(cascade));
        uint level = list_level(cascade, reach);
        float edge = brick_edge(cascade) * float(1u << level);
        float3 centre = sphere.xyz - bricks.corners[cascade].xyz;
        int3 low = max(int3(floor((centre - reach) / edge)), 0);
        int3 high = min(int3(floor((centre + reach) / edge)) + 1, int(bricks.size.x >> level));
        if (any(high <= low))
            continue;
        int3 covered_low;
        int3 covered_high;
        left_out(cascade, covered_low, covered_high);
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

// A sphere's bricks in a cascade that the frame makes: a box from `low`, `extent`
// across in x and y, along z the runs of it the frame makes, which the sphere reaches
// where a brick lies within `outer` of `centre`, from the cascade's corner, and holds
// whole within `inner`.
struct SphereBox
{
    int3 low;
    int2 extent;
    int2 runs[2];
    float3 centre;
    float outer;
    float inner;

    __init(float4 sphere, float2 band, uint cascade, int3 covered_low, int3 covered_high)
    {
        int side = int(bricks.size.x);
        float edge = brick_edge(cascade);
        outer = sphere_reach(sphere, band, edge);
        // None but cloud lies within `inner` of the sphere's centre.
        inner = sphere.w + band.x - FADE_HALF * edge;
        float3 corner = bricks.corners[cascade].xyz;
        centre = sphere.xyz - corner;
        low = max(int3(floor((centre - outer) / edge)), 0);
        int3 high = min(int3(floor((centre + outer) / edge)) + 1, side);
        extent = high.xy - low.xy;
        runs = { int2(low.z, high.z), int2(0, 0) };
        if (any(high <= low) || all(low >= covered_low && high <= covered_high))
        {
            runs[0] = 0;
            return;
        }
        // Of a cascade whose box stayed, only its slab is made: the bricks along z
        // from where its place in the bench frame starts the slab, wrapping past the
        // box's side to its start.
        int4 shift = bricks.shifts[cascade];
        if (shift.w == 0 && all(shift.xyz == 0))
        {
            int along = int(round(corner.z / edge));
            int first = (int(bricks.refresh.z) - along) & (side - 1);
            int last = first + int(bricks.refresh.w - bricks.refresh.z);
            runs[0] = int2(max(low.z, first), min(high.z, last));
            runs[1] = int2(max(low.z, first - side), min(high.z, last - side));
        }
    }

    uint run_bricks(uint run)
    {
        return uint(extent.x * extent.y * max(runs[run].y - runs[run].x, 0));
    }

    // The box as lane `lane` of the wave holds it.
    SphereBox of_lane(uint lane)
    {
        SphereBox box = this;
        box.low = WaveReadLaneAt(low, lane);
        box.extent = WaveReadLaneAt(extent, lane);
        box.runs[0] = WaveReadLaneAt(runs[0], lane);
        box.runs[1] = WaveReadLaneAt(runs[1], lane);
        box.centre = WaveReadLaneAt(centre, lane);
        box.outer = WaveReadLaneAt(outer, lane);
        box.inner = WaveReadLaneAt(inner, lane);
        return box;
    }

    // Marks every `stride`-th of the bricks of `cascade` the sphere reaches from the
    // `first`-th, but those `covered`, and widens `rows` to theirs.
    void mark(uint cascade, uint first, uint stride, int3 covered_low, int3 covered_high, inout int2 rows)
    {
        float edge = brick_edge(cascade);
        uint before = run_bricks(0);
        for (uint k = first; k < before + run_bricks(1); k += stride)
        {
            uint run = k < before ? 0 : 1;
            uint at = k - (k < before ? 0 : before);
            int3 brick = int3(low.xy, runs[run].x) + int3(at % uint(extent.x), at / uint(extent.x) % uint(extent.y), at / uint(extent.x * extent.y));
            if (all(brick >= covered_low && brick < covered_high) || !brick_made(cascade, brick))
                continue;
            // The brick's corners from the sphere's centre.
            float3 from = float3(brick) * edge - centre;
            float3 to = from + edge;
            if (length(clamp(float3(0.0), from, to)) > outer)
                continue;
            // A cumulus's density varies within its spheres, so its bricks all have voxels.
            bool solid = !sky_cumulus() && length(max(abs(from), abs(to))) < inner;
            mark_brick(brick_index(cascade, uint3(brick)), group_index(cascade, uint3(brick) / GROUP_BRICKS), solid);
            rows = int2(min(rows.x, brick.y), max(rows.y, brick.y + 1));
        }
    }
};
// A box of more bricks than this is marked by the whole wave, so that the wave does
// not wait on one lane's large sphere.
static const uint BOX_SHARED = 32;

// Marks the bricks of the sphere at `index` of the pool in every cascade that it
// reaches, that the frame makes and that are not `left_out`, a thread to a sphere:
// most reach none, and few reach many, whose boxes the wave shares out. Each cascade's
// rows are the wave's together, which one lane widens the cascade's by.
void sphere_bricks(uint index)
{
    bool grown = sphere_grown(index);
    float4 sphere = grown ? cloud_spheres[index] : float4(0.0);
    float2 band = grown ? wisped_band(index) : float2(0.0);
    for (uint cascade = 0; cascade < bricks.size.y; cascade++)
    {
        int3 covered_low;
        int3 covered_high;
        left_out(cascade, covered_low, covered_high);
        SphereBox box = SphereBox(sphere, band, cascade, covered_low, covered_high);
        if (!grown)
            box.runs = { int2(0, 0), int2(0, 0) };
        int2 rows = int2(int(bricks.size.x), 0);
        bool shared = box.run_bricks(0) + box.run_bricks(1) > BOX_SHARED;
        if (!shared)
            box.mark(cascade, 0, 1, covered_low, covered_high, rows);
        uint4 sharing = WaveActiveBallot(shared);
        for (uint word = 0; word < 4; word++)
        {
            for (uint bits = sharing[word]; bits != 0; bits &= bits - 1)
                box.of_lane(32 * word + firstbitlow(bits)).mark(cascade, WaveGetLaneIndex(), WaveGetLaneCount(), covered_low, covered_high, rows);
        }
        rows = int2(WaveActiveMin(rows.x), WaveActiveMax(rows.y));
        if (WaveIsFirstLane() && rows.x < rows.y)
        {
            InterlockedMin(brick_rows_target[2 * cascade], uint(rows.x));
            InterlockedMax(brick_rows_target[2 * cascade + 1], uint(rows.y));
        }
    }
}

// Marks the brick at `index` of the table, in the group at `group` of the groups, as
// a sphere holds it whole where `solid` and may cross it otherwise. The frame clears
// the groups it makes, so the first sphere to mark one lists it.
void mark_brick(uint index, uint group, bool solid)
{
    InterlockedOr(brick_table_target[index], solid ? BRICK_SOLID : BRICK_SURFACE);
    if (brick_groups_target[group] != 0)
        return;
    uint was;
    InterlockedExchange(brick_groups_target[group], 1, was);
    if (was != 0)
        return;
    uint listed;
    InterlockedAdd(brick_cursor[7], 1, listed);
    brick_marked_groups[listed] = group;
}

// Takes a slot for each lane that `wants` one, the wave's in a run so that bricks
// near each other fill near each other: the last given up of those the frame's claims
// have not taken, else one no brick has held; false where the pool is full.
bool take_slots(bool wants, out uint slot)
{
    uint wanted = WaveActiveCountBits(wants);
    uint popped = 0;
    if (WaveIsFirstLane() && wanted > 0)
        InterlockedAdd(brick_cursor[5], wanted, popped);
    popped = WaveReadLaneFirst(popped) + WavePrefixCountBits(wants);
    uint free = brick_cursor[4];
    bool unheld = wants && popped >= free;
    uint unheld_count = WaveActiveCountBits(unheld);
    uint handed = 0;
    if (WaveIsFirstLane() && unheld_count > 0)
        InterlockedAdd(brick_cursor[0], unheld_count, handed);
    handed = WaveReadLaneFirst(handed) + WavePrefixCountBits(unheld);
    slot = unheld ? handed : wants ? brick_free[free - 1 - popped] : 0;
    return wants && (!unheld || handed < bricks.size.z);
}

[shader("compute")]
[numthreads(64, 1, 1)]
[require(spvGroupNonUniform, spvGroupNonUniformArithmetic, spvGroupNonUniformBallot, spvGroupNonUniformShuffle)]
void mark_bricks(uint3 thread: SV_DispatchThreadID)
{
    sphere_bricks(thread_index(thread));
}

// `claim_bricks`' groups: one to each group the frame's spheres marked.
[shader("compute")]
[numthreads(1, 1, 1)]
void count_claims()
{
    write_groups(brick_claim_arguments, brick_cursor[7]);
}

// A group to a group of bricks the frame's spheres marked, a thread to every
// CLAIM_THREADS-th of its bricks: each brick a sphere marked takes a slot, but one all
// cloud, which needs one only for the sphere light.
[shader("compute")]
[numthreads(CLAIM_THREADS, 1, 1)]
[require(spvGroupNonUniform, spvGroupNonUniformBallot)]
void claim_bricks(uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    uint listed = group.y * GROUP_ROW + group.x;
    if (listed >= brick_cursor[7])
        return;
    uint at = brick_marked_groups[listed];
    uint groups = bricks.size.x / GROUP_BRICKS;
    uint cascade = at / (groups * groups * groups);
    uint3 first = GROUP_BRICKS * uint3(at % groups, at / groups % groups, at / (groups * groups) % groups);
    for (uint k = thread; k < GROUP_BRICKS * GROUP_BRICKS * GROUP_BRICKS; k += CLAIM_THREADS)
    {
        uint index = brick_index(cascade, first + uint3(k % GROUP_BRICKS, k / GROUP_BRICKS % GROUP_BRICKS, k / (GROUP_BRICKS * GROUP_BRICKS)));
        uint word = brick_table_target[index];
        bool marked = (word & (BRICK_SURFACE | BRICK_SOLID)) != 0;
        bool solid = (word & BRICK_SOLID) != 0 && (bench.options.z & CLOUD_BENCH_SPHERE_LIGHT) == 0;
        bool wants = marked && !solid && (word & BRICK_CLAIMED) == 0;
        // With the pool full the brick shows as air.
        uint slot;
        bool taken = take_slots(wants, slot);
        if (wants)
            brick_table_target[index] = word | BRICK_CLAIMED | (taken ? (slot + 1) << BRICK_SLOT_SHIFT : 0);
        uint filled = WaveActiveCountBits(taken);
        uint fresh = 0;
        if (WaveIsFirstLane() && filled > 0)
            InterlockedAdd(brick_cursor[6], filled, fresh);
        fresh = WaveReadLaneFirst(fresh) + WavePrefixCountBits(taken);
        if (!taken)
            continue;
        brick_slots[slot] = index;
        brick_fresh[fresh] = slot;
    }
}
static const uint CLAIM_THREADS = 64;

// How many scales of billows the fill reads at the brick of `cascade` at `low`, of
// edge `edge`: all where a ray from the camera may read the brick, which it may only
// in view and outside the cascade before, which holds what is there. What else reads a
// brick, the light, the finer scales barely change.
uint brick_scales(uint cascade, float3 low, float edge)
{
    float3 inner = cascade > 0 ? bricks.corners[cascade - 1].xyz : 0.0;
    bool covered = cascade > 0 && all(low >= inner && low + edge <= inner + 0.5 * edge * float(bricks.size.x));
    return !covered && brick_seen(low, edge) ? BILLOWS_MAX : bench.detail.x;
}

// A thread to a slot of the pool: a brick the frame keeps that was filled with fewer
// scales of billows than it is now to be read with is filled again in its slot.
// Bricks that came out all cloud stay so.
[shader("compute")]
[numthreads(64, 1, 1)]
void review_bricks(uint3 thread: SV_DispatchThreadID)
{
    uint slot = thread_index(thread);
    if (slot >= min(brick_cursor[0], bricks.size.z))
        return;
    uint index = brick_slots[slot];
    uint side = bricks.size.x;
    uint cascade = index / (side * side * side);
    uint3 brick = brick_place(index);
    uint word = brick_table_target[index];
    if (brick_made(cascade, int3(brick)) || (word >> BRICK_SLOT_SHIFT) != slot + 1 || (word & BRICK_SOLID) != 0)
        return;
    float edge = brick_edge(cascade);
    float3 low = bricks.corners[cascade].xyz + float3(brick) * edge;
    if (brick_scales(cascade, low, edge) <= brick_detail[slot])
        return;
    uint fresh;
    InterlockedAdd(brick_cursor[6], 1, fresh);
    brick_fresh[fresh] = slot;
}

// The slots handed out, held or given up since.
uint slots_handed_out()
{
    return min(brick_cursor[0], bricks.size.z);
}

// The group counts of a group to each of `count` slots.
void write_groups(RWStructuredBuffer<uint> arguments, uint count)
{
    arguments[0] = min(count, GROUP_ROW);
    arguments[1] = (count + GROUP_ROW - 1) / GROUP_ROW;
    arguments[2] = 1;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void count_bricks()
{
    uint free = brick_cursor[4];
    brick_cursor[4] = free - min(brick_cursor[5], free);
    write_groups(brick_arguments, slots_handed_out());
    write_groups(brick_fill_arguments, brick_cursor[6]);
}

// Where the lists of the brick's cells start past their counts, a level each, and how
// many spheres each lists.
static groupshared uint listed_first[LIST_LEVELS];
static groupshared uint listed_count[LIST_LEVELS];
// The spheres a brick's voxels are read from at most: more that reach it go unseen.
static const uint REACHING_MAX = 1024;
// Those of the listed that reach the brick, in whatever order the threads found them,
// and how many do, though they be more than are kept.
static groupshared uint reaching[REACHING_MAX];
static groupshared uint reaching_count;
// The brick's samples' densities summed for its mean, in DENSITY_STEPS steps, each
// weighted as the trapezoid rule over the brick's voxels weights it: by half along
// each axis it lies at an end of.
static groupshared uint density_sum;
// A cumulus brick's columns' base draws, for the cloud of the first of the spheres that
// reach it, which most of its samples read: each column's threads' share of its Gaussian
// sum.
static groupshared float column_least[BRICK_SAMPLES * BRICK_SAMPLES * (BRICK_SAMPLES / CUMULUS_RUN)];
static groupshared float4 column_weighed[BRICK_SAMPLES * BRICK_SAMPLES * (BRICK_SAMPLES / CUMULUS_RUN)];
static const uint DENSITY_STEPS = 255;

// From `point` to the surface of the pool's sphere `index` as its cloud's first
// `scales_max` scales of billows displace it, leaning out by `lean`, read in units of
// `unit` bench units, where the density fades over `fade`; `blend` of its band
// reaches past them.
float displaced(uint index, float3 point, float fade, uint scales_max, float unit, float blend, float lean)
{
    float4 sphere = cloud_spheres[index];
    float2 band = sphere_bands[index] - float2(0.0, blend);
    if (!(band.y > band.x))
        return distance(point, sphere.xyz) - sphere.w;
    CloudRecord cloud = cloud_records[index / CLOUD_SPHERES_MAX];
    float to_unit = cloud.place.w / unit;
    float unit_fade = fade / unit;
    float deep = billow_deepening(unit);
    // The coarsest scale is held to what the band was measured from.
    float2 rest = billow_reach(1, cloud.seed.z, lean, deep);
    float2 held = band / unit + float2(rest.x, -rest.y);
    float4 unit_sphere = float4(cloud.to_recipe(sphere.xyz) * to_unit, sphere.w / unit);
    return unit * displaced_distance(cloud.to_recipe(point) * to_unit, unit_sphere, cloud.seed.x, min(billows_shown(cloud.seed.z, unit_fade, deep), scales_max), unit_fade, held, lean, deep).x;
}

// The density at `point` of the union of the `reached` spheres in `reaching`, as
// displaced, fading over a voxel of `voxel` across the surface, and no billow read
// where a sphere's band settles the point.
float union_density(float3 point, uint reached, float voxel, uint scales_max)
{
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
        nearest = min(nearest, displaced(of_pool, point, voxel, scales_max, cloud_records[of_pool / CLOUD_SPHERES_MAX].place.w, 0.0, billow_scales.stretch.w));
        settled = nearest < -0.5 * voxel;
    }
    return settled ? 1.0 : saturate(0.5 - nearest / voxel);
}

// The quadratic smooth minimum of `a` and `b` over `width`, and in y the weight of
// `a` in it: the lesser, and less by a quarter of the width where the two are equal.
float2 smooth_min(float a, float b, float width)
{
    float weight = width > 0.0 ? saturate(0.5 + 0.5 * (b - a) / width) : (a < b ? 1.0 : 0.0);
    // Weighed, not lerped: `b` may be FLOAT_MAX where `a` alone is near.
    return float2(weight * a + (1.0 - weight) * b - width * weight * (1.0 - weight), weight);
}

// How much of the edge's thinning the pool's sphere `index`, of part `part`, gives at
// height `y`: a base's all of it; a tower's its age at its foot, falling smoothly up
// it through shares of the age at its middle and top that the look asks for: three
// quarters and a quarter at age one, a half and none at age a half, as straight lines
// in the age, so that an old tower's top keeps some fade and a young one's none. The
// towers whose draws fall in the growing share have no age; the rest's draws spread
// over the ages up to the oldest.
float edge_thinning(uint index, float4 part, float y)
{
    if (part.w == SPHERE_BASE)
        return 1.0;
    float4 tower = sphere_towers[index];
    float growing = bench.edges.z;
    float age = growing < 1.0 ? saturate((tower.z - growing) / (1.0 - growing)) * bench.edges.y : 0.0;
    float up = saturate((y - tower.x) * tower.y);
    float middle = 0.25 + 0.5 * age;
    float top = max(0.5 * age - 0.25, 0.0);
    // The quadratic through one at the foot, `middle` halfway and `top` at the top.
    float slope = 4.0 * middle - top - 3.0;
    float bend = 2.0 * top - 4.0 * middle + 2.0;
    return age * (1.0 + up * (slope + up * bend));
}

// From `point` to the surface of the pool's sphere `index` of a cumulus, of part
// `part`, as its billows displace it: a tower's whole; a base's from its wisps' at its
// bottom, smooth as where the air condenses, toward its billows' at its top by height
// across it, as far as the base's `billowy` share there, so that a base is billowed
// in places and wispy in others. A tower's billows lean out less where its age thins
// it, as a spent turret loses its cauliflower.
float part_displaced(uint index, float4 part, float3 point, float fade, uint scales_max, float billowy)
{
    float4 sphere = cloud_spheres[index];
    float billowed = part.w == SPHERE_BASE ? billowy * saturate(0.5 + 0.5 * (point.y - sphere.y) / sphere.w) : 1.0;
    float lean = billow_scales.stretch.w * (part.w == SPHERE_BASE ? 1.0 : 1.0 - edge_thinning(index, part, point.y));
    float shifted = billowed > 0.0 ? displaced(index, point, fade, scales_max, part.z, part_reach(part), lean) : 0.0;
    if (billowed >= 1.0)
        return shifted;
    CloudRecord cloud = cloud_records[index / CLOUD_SPHERES_MAX];
    float wisped = distance(point, sphere.xyz) - sphere.w - part.z * wisp_shift(cloud.seed.x, cloud.to_recipe(point) * (cloud.place.w / part.z), min(cloud.seed.z, scales_max), billow_deepening(part.z));
    return lerp(wisped, shifted, billowed);
}

// The wisps (assets/WispTable.zig): Curly-Alligator noise of a low frequency in x and
// a high one in y, each about its mean, a period and the first texel again an axis.
Texture3D<float2> wisp_noise;
static const float WISP_TEXELS = 129.0;
// The alligator cells a period of the wisps' high frequency holds at its coarsest.
static const float WISP_HIGH_CELLS = 8.0;

// How much of the wisps' noise of period `period` voxels of `voxel` hold: a high
// cell's from half its size, none from the whole.
float wisps_resolved(float voxel, float period)
{
    return saturate(2.0 - 2.0 * voxel * WISP_HIGH_CELLS / period);
}

// The wisps' noise at `point`, repeating every `period`: it drifts with the clouds.
float2 wisps_read(float3 point, float period)
{
    float3 place = (point - float3(bench.sky.z, 0.0, bench.sky.w)) / period;
    return wisp_noise.SampleLevel(linear_clamp, (frac(place) * (WISP_TEXELS - 1.0) + 0.5) / WISP_TEXELS, 0.0);
}

// How far a cumulus's wisps push its edge out at `point`, `beyond` bench units past
// the edge, filled into voxels of `voxel`: the noise about its mean, which spans one,
// by `pushed`, so that the edge moves out on the whole as much as in and the cloud
// keeps its size.
// As Nubis³ mixes its noise by its dimensional profile, the low frequency lies
// outside the edge, the high within. A voxel holds a high cell's noise from half its
// size, and the wisps fade out as it grows to the whole. The noise drifts with the
// clouds.
float wisp_push(float3 point, float beyond, float pushed, float voxel)
{
    float period = bench.wisps.y;
    float resolved = wisps_resolved(voxel, period);
    if (pushed <= 0.0 || resolved <= 0.0)
        return 0.0;
    float2 noise = wisps_read(point, period);
    return pushed * resolved * lerp(noise.x, noise.y, saturate(0.5 - 0.5 * beyond / wisps_move()));
}

// What the wisps' noise leaves of `kept`, the share of a cumulus's density that the
// thinning toward its edge leaves at `point`, filled into voxels of `voxel`: the share
// taken from the noise's high frequency, read at two periods of its own, `erosion.w`
// of it at the finer, up to `erosion.x` of it, and what is left stretched back to the
// whole, so that the thin of a cloud has holes and strands where it was an even veil
// and the whole of it stays whole. A voxel too large for a period's noise takes its
// mean.
float eroded(float3 point, float kept, float voxel)
{
    if (bench.erosion.x <= 0.0 || kept <= 0.0 || kept >= 1.0)
        return kept;
    float2 shares = float2(1.0 - bench.erosion.w, bench.erosion.w);
    float noise = 0.0;
    for (uint k = 0; k < 2; k++)
    {
        float period = bench.erosion[1 + k];
        float held = shares[k] * wisps_resolved(voxel, period);
        if (held > 0.0)
            noise += held * wisps_read(point, period).y;
    }
    float2 range = billow_scales.wisps.xy;
    float gone = bench.erosion.x * (noise - range.x) / (range.y - range.x);
    return saturate((kept - gone) / max(1.0 - gone, FLOAT_MIN));
}

// Under `point`, blended from what each of cloud `cloud`'s base spheres draws by how
// far across the point lies from each, as a Gaussian of `bases.z` of its radius: in x
// how far above where the cloud's density starts on the whole it starts, and in y
// what share of the way to billows its base's top is.
float2 base_draws(float3 point, uint cloud)
{
    float least = FLOAT_MAX;
    float4 weighed = 0.0;
    weigh_base_draws(point.xz, cloud, 0, 1, least, weighed);
    return drawn_share(weighed);
}

// `base_draws`' Gaussian sum, as `weigh_gaussian` keeps it, over every `stride`-th of
// the cloud's base spheres from `first`.
void weigh_base_draws(float2 across_at, uint cloud, uint first, uint stride, inout float least, inout float4 weighed)
{
    uint seed = cloud_records[cloud].seed.x;
    for (uint k = first; k < cloud_sizes[cloud]; k += stride)
    {
        uint index = cloud * CLOUD_SPHERES_MAX + k;
        // A cumulus grows its base's spheres first.
        if (sphere_parts[index].w != SPHERE_BASE)
            break;
        float4 sphere = cloud_spheres[index];
        float2 across = (across_at - sphere.xz) / (bench.bases.z * sphere.w);
        uint4 drawn = pcg4d(uint4(k, seed, 0, 0));
        weigh_gaussian(least, weighed, dot(across, across), float4(bench.bases.y * (2.0 * hash_unit(drawn.x) - 1.0), hash_unit(drawn.y), 0.0, 1.0));
    }
}

float2 drawn_share(float4 weighed)
{
    return weighed.w > 0.0 ? weighed.xy / weighed.w : float2(0.0, 1.0);
}

// The `base_draws` read last, which a point straight above or below it of the same
// cloud reads again.
struct BaseDraws
{
    uint cloud;
    float2 across;
    float2 drawn;

    [mutating]
    float2 at(float3 point, uint of)
    {
        if (of != cloud || any(point.xz != across))
        {
            cloud = of;
            across = point.xz;
            drawn = base_draws(point, of);
        }
        return drawn;
    }
};

// The two of the `reached` spheres in `reaching` whose surfaces lie nearest `point`:
// how far from each, and which of `reaching` each is. With one sphere both are it.
struct NearestTwo
{
    float2 gaps;
    uint2 slots;
};

NearestTwo nearest_two(float3 point, uint reached)
{
    NearestTwo two = { float2(FLOAT_MAX), uint2(0) };
    for (uint k = 0; k < reached; k++)
    {
        float4 sphere = cloud_spheres[reaching[k]];
        float gap = distance(point, sphere.xyz) - sphere.w;
        if (gap < two.gaps.x)
        {
            two.gaps = float2(gap, two.gaps.x);
            two.slots = uint2(k, two.slots.x);
        }
        else if (gap < two.gaps.y)
        {
            two.gaps.y = gap;
            two.slots.y = k;
        }
    }
    return two;
}

// The nearer's weight where what the two nearest spheres' parts give blends: over the
// narrower sphere's radius, wherever two parts meet, a plain union's too, so that it
// steps nowhere.
float parts_mixed(NearestTwo two, uint reached)
{
    float narrower = min(cloud_spheres[reaching[two.slots.x]].w, reached > 1 ? cloud_spheres[reaching[two.slots.y]].w : FLOAT_MAX);
    return smooth_min(two.gaps.x, two.gaps.y, narrower).y;
}

// How much of the edge's thinning the two nearest spheres give at height `y`, blended.
float parts_thinning(NearestTwo two, float mixed, float y)
{
    uint2 of_pool = uint2(reaching[two.slots.x], reaching[two.slots.y]);
    return lerp(edge_thinning(of_pool.y, sphere_parts[of_pool.y], y), edge_thinning(of_pool.x, sphere_parts[of_pool.x], y), mixed);
}

static const uint FLOW_OCTAVES_MAX = 3;

// Where the cloud at `point` came from along the flow that carries a cumulus sky's
// clouds' margins, of the `reached` spheres in `reaching`, filled into voxels of
// `voxel`: followed back in `advection.w` steps through curl noise of
// `advection_edges.w` octaves, the coarsest's cells `advection.y` and each's strength
// `advection.z` of the one before's, for as far as a flow of unit strength carries
// `advection.x`; and back along x by the wind's `advection_edges.y`, by how far past
// the nearest surface the point lies, whole from `advection_edges.z`. The flow
// reaches `advection_edges.x` under the nearest sphere's surface, less the deeper,
// and as far as the nearest spheres' parts thin the edge, so what a sphere holds
// deep and a young tower's top stay as they are. An eddy and its return are a period
// of two cells, which a grid holds from two voxels to it and whole from four, and an
// octave it does not hold carries nothing. The eddies are `advection_shape.x` times
// as long along x as across it: the curl of noise read so stretched flows as fast
// along x and as much slower across, and still neither gathers nor spreads. The
// whole way is held to the flow's share
// of `advection_reach`, which the bricks and lists allow for; in w none where every
// sphere's cloud lies farther from the point than that, so that no cloud can have
// come to it, and the flow is not followed. The flow drifts with the clouds.
float4 advected(float3 point, uint reached, float voxel)
{
    if (reached == 0)
        return float4(point, 0.0);
    NearestTwo two = nearest_two(point, reached);
    float share = saturate(1.0 + two.gaps.x / bench.advection_edges.x);
    if (share <= 0.0)
        return float4(point, 1.0);
    share *= parts_thinning(two, parts_mixed(two, reached), point.y);
    if (share <= 0.0)
        return float4(point, 1.0);
    float reach = share * advection_reach();
    float beyond = FLOAT_MAX;
    for (uint k = 0; k < reached; k++)
    {
        float4 sphere = cloud_spheres[reaching[k]];
        beyond = min(beyond, distance(point, sphere.xyz) - sphere.w - sphere_bands[reaching[k]].y);
    }
    // A sphere's cloud lies within its band, its wisps' push and half a voxel.
    if (beyond > reach + wisps_move() * billow_scales.wisps.y + 0.5 * voxel)
        return float4(point, 0.0);
    uint steps = uint(bench.advection.w);
    float carry = share * bench.advection.x / float(steps);
    float3 wind = float3(share * bench.advection_edges.y * saturate(two.gaps.x / bench.advection_edges.z) / float(steps), 0.0, 0.0);
    float3 across = float3(1.0, float2(1.0 / bench.advection_shape.x));
    float3 at = point;
    for (uint step = 0; step < steps; step++)
    {
        float3 drifted = (at - float3(bench.sky.z, 0.0, bench.sky.w)) * across.yxx;
        float3 flow = 0.0;
        float total = 0.0;
        float gain = 1.0;
        float cell = bench.advection.y;
        for (uint octave = 0; octave < min(uint(bench.advection_edges.w), FLOW_OCTAVES_MAX); octave++)
        {
            float held = gain * saturate(cell / voxel - 1.0);
            if (held > 0.0)
                flow += held * curl_flow(drifted / cell, octave);
            total += gain;
            gain *= bench.advection.z;
            cell *= 0.5;
        }
        at -= carry * across * flow / total + wind;
    }
    float3 carried = at - point;
    return float4(point + carried * min(1.0, reach / max(length(carried), FLOAT_MIN)), 1.0);
}

// How much of the wisps' push the `reached` spheres in `reaching` take on their own
// at `point` (`sphere_wisp`): the most any does, each whole within its billows' band
// and falling to none as far out as its own push reaches, where its wisped band ends,
// so that no edge is pushed out of the bricks.
float spheres_wisp(float3 point, uint reached)
{
    float reach = wisps_move() * billow_scales.wisps.y;
    float most = 0.0;
    if (reach <= 0.0 || bench.cumulus_density.z <= 0.0)
        return most;
    for (uint k = 0; k < reached; k++)
    {
        uint of_pool = reaching[k];
        float own = sphere_wisp(of_pool);
        if (own <= most)
            continue;
        float4 sphere = cloud_spheres[of_pool];
        float beyond = distance(point, sphere.xyz) - sphere.w - sphere_bands[of_pool].y;
        most = max(most, own * saturate(1.0 - beyond / (own * reach)));
    }
    return most;
}

// The density at `point` of a cumulus sky's clouds, of the `reached` spheres in
// `reaching`, as a share of the most extinction a cumulus has: the clouds' shape,
// the two nearest of its spheres' displaced surfaces blended by the smooth minimum
// and fading over their fringes or a voxel of `voxel`, times the extinction at the
// point's height over where the nearest's cloud's density starts under it, its
// updrafts' mixing lengths blended as the spheres are; the edge pushed in and out by
// the cloud's wisps near its base and past the billows of the spheres that take
// them, and thinned toward it as the two nearest spheres' parts and towers' ages
// have it. A sphere whose band holds the point deeper than any of that reaches
// settles it as cloud, and one whose band lies past the two nearest so far is not
// read. The extinction is that of `height`, the height the
// cloud is seen at where a flow carried it to there from `point`, so that a base
// stays level. `bases` keeps the base's draws the last point read.
float cumulus_density(float3 point, float height, uint reached, float voxel, uint scales_max, inout BaseDraws bases)
{
    if (reached == 0)
        return 0.0;
    NearestTwo two = nearest_two(point, reached);
    float4 first = sphere_parts[reaching[two.slots.x]];
    float4 second = reached > 1 ? sphere_parts[reaching[two.slots.y]] : first;
    // A base's spheres blend with each other and with a tower's, and a tower's alone
    // not at all.
    float width = max(first.y, second.y);
    float weight = smooth_min(two.gaps.x, two.gaps.y, width).y;
    uint cloud = reaching[two.slots.x] / CLOUD_SPHERES_MAX;
    float4 profile = cloud_profiles[cloud];
    // A cloud's underside is smooth, flat where the air condenses, and its wisps fray
    // its flanks: they fade as far as its edge faces down, the nearest two spheres'
    // facings blended, to `edges.w`'s power.
    float4 nearer = cloud_spheres[reaching[two.slots.x]];
    float4 farther = cloud_spheres[reaching[two.slots.y]];
    float down = lerp(saturate((farther.y - point.y) / max(distance(point, farther.xyz), FLOAT_MIN)), saturate((nearer.y - point.y) / max(distance(point, nearer.xyz), FLOAT_MIN)), weight);
    float wisped = max(wisp_share(point.y - profile.x, cloud_records[cloud].shape.z), spheres_wisp(point, reached));
    float pushed = wisps_move() * wisped * (1.0 - pow(down, bench.edges.w));
    // How far the wisps push the edge here at most: in x in, as a negative shift, in y
    // out.
    float2 swing = pushed * billow_scales.wisps.xy;
    float fade = lerp(second.w == SPHERE_BASE ? max(sphere_fringe(second), voxel) : voxel, first.w == SPHERE_BASE ? max(sphere_fringe(first), voxel) : voxel, weight);
    float thinning = bench.edges.x;
    // How far past its surface a sphere's or the blend's distance settles the point:
    // whole past the fade, unthinned, and in past the wisps.
    float settle = min(-0.5 * fade, 0.5 * fade - thinning) + swing.x;
    float mixed = parts_mixed(two, reached);
    float mixing = 1.0 / lerp(1.0 / second.x, 1.0 / first.x, mixed);
    float metres = bench.origin.w;
    float2 drawn = bases.at(point, cloud);
    float start = profile.x - bench.bases.x + drawn.x;
    float extinction = min(cumulus_extinction((height - start) * metres, mixing * metres, profile, bench.bases.w * metres) / bench.medium.x, 1.0);
    float2 distances = FLOAT_MAX;
    bool settled = false;
    for (uint n = 0; n < reached && !settled; n++)
    {
        uint of_pool = reaching[n == 0 ? two.slots.x : n <= two.slots.x ? n - 1 : n];
        float4 sphere = cloud_spheres[of_pool];
        float2 band = sphere_bands[of_pool];
        float4 part = sphere_parts[of_pool];
        float gap = distance(point, sphere.xyz) - sphere.w;
        settled = gap < band.x + settle;
        if (settled || gap - (band.y - part_reach(part)) > min(min(distances.y, distances.x + width), 0.5 * fade + MIX_REACH * width + swing.y))
            continue;
        float shifted = part_displaced(of_pool, part, point, fade, scales_max, drawn.y);
        distances = shifted < distances.x ? float2(shifted, distances.x) : float2(distances.x, min(distances.y, shifted));
        settled = distances.x < settle;
    }
    if (settled)
        return extinction;
    float edge = smooth_min(distances.x, distances.y, width).x;
    edge -= wisp_push(point, edge, pushed, voxel);
    // scene.zig's `CumulusDensityFade`: each ends half a fade out.
    uint shaped = uint(bench.cumulus_density.x);
    float density = extinction * saturate(shaped == DENSITY_FADE_OUTSIDE ? 1.0 - 2.0 * edge / fade : 0.5 - edge / (edge > 0.0 || shaped == DENSITY_FADE_CENTRED ? fade : voxel));
    if (thinning <= 0.0)
        return density;
    // In from where the fade ends, the measured thinning: little deep in, fast near
    // the edge.
    float strength = parts_thinning(two, mixed, point.y);
    float outside = 1.0 - saturate((0.5 * fade - edge) / thinning);
    return density * eroded(point, 1.0 - strength * outside * outside, voxel);
}

// scene.zig's `CumulusDensityFade`.
static const uint DENSITY_FADE_CENTRED = 0;
static const uint DENSITY_FADE_OUTSIDE = 2;

// A cumulus's density takes more registers than a thread to each of a brick's samples
// leaves a thread; past them it spills, which slows the fill and loses the device a
// few seconds into the viewer. A thread to a run of this many samples along y has room,
// and its samples share the base's draws under them.
static const uint CUMULUS_RUN = 3;

// A group to a slot the frame fills, a thread to a run of `RUN` samples along y, read
// as a cumulus sky's where `CUMULUS` and as the union of the spheres' displaced
// surfaces otherwise.
// The threads first keep, of the spheres the brick's cells list, those that reach the
// brick; each then reads its samples' densities off those alone and adds them to the
// brick's mean, by which a brick whose samples all came out cloud, or all air, is
// marked as such and read no more.
void fill<let RUN : uint, let CUMULUS : bool>(uint3 group, uint3 run_start, uint thread)
{
    static_assert(BRICK_SAMPLES % RUN == 0, "runs split a brick's samples along y evenly");
    uint fresh = group.y * GROUP_ROW + group.x;
    if (fresh >= brick_cursor[6])
        return;
    uint slot = brick_fresh[fresh];
    uint index = brick_slots[slot];
    // A brick a sphere holds whole has its slot for the light alone.
    if ((brick_table_target[index] & BRICK_SOLID) != 0)
        return;
    uint side = bricks.size.x;
    uint cascade = index / (side * side * side);
    uint3 brick = brick_place(index);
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
    for (uint listed = thread;; listed += BRICK_SAMPLES * BRICK_SAMPLES * (BRICK_SAMPLES / RUN))
    {
        while (level < LIST_LEVELS && listed - before >= listed_count[level])
            before += listed_count[level++];
        if (level == LIST_LEVELS)
            break;
        uint of_pool = list_spheres_target[listed_first[level] + listed - before];
        float4 sphere = cloud_spheres[of_pool];
        float3 from = low - sphere.xyz;
        if (length(clamp(float3(0.0), from, from + edge)) <= sphere_reach(sphere, wisped_band(of_pool), edge))
        {
            uint place;
            InterlockedAdd(reaching_count, 1, place);
            if (place < REACHING_MAX)
                reaching[place] = of_pool;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint reached = min(reaching_count, REACHING_MAX);
    uint scales_max = brick_scales(cascade, low, edge);
    uint weighed = 0;
    BaseDraws bases = { ~0u, 0.0, 0.0 };
    // A column's threads share its draws, each weighing a third of the base's spheres.
    if (CUMULUS && reached > 0)
    {
        uint runs = BRICK_SAMPLES / RUN;
        uint column = runs * (run_start.x + BRICK_SAMPLES * run_start.y);
        bases.cloud = reaching[0] / CLOUD_SPHERES_MAX;
        bases.across = (low + float3(run_start.x, 0.0, run_start.y) * voxel).xz;
        float least = FLOAT_MAX;
        float4 weighed = 0.0;
        weigh_base_draws(bases.across, bases.cloud, run_start.z, runs, least, weighed);
        column_least[column + run_start.z] = least;
        column_weighed[column + run_start.z] = weighed;
        GroupMemoryBarrierWithGroupSync();
        float lowest = FLOAT_MAX;
        for (uint part = 0; part < runs; part++)
            lowest = min(lowest, column_least[column + part]);
        float4 whole = 0.0;
        for (uint part = 0; part < runs; part++)
            if (column_least[column + part] < FLOAT_MAX)
                whole += column_weighed[column + part] * exp(lowest - column_least[column + part]);
        bases.drawn = drawn_share(whole);
    }
    for (uint run = 0; run < RUN; run++)
    {
        uint3 sample = uint3(run_start.x, run_start.z * RUN + run, run_start.y);
        float3 point = low + float3(sample) * voxel;
        float density = 0.0;
        if (CUMULUS)
        {
            float4 from = bench.advection.x > 0.0 ? advected(point, reached, voxel) : float4(point, 1.0);
            density = from.w > 0.0 ? cumulus_density(from.xyz, point.y, reached, voxel, scales_max, bases) : 0.0;
        }
        else
            density = union_density(point, reached, voxel, scales_max);
        brick_voxels_target[slot_texel(slot) + sample] = sqrt(density);
        uint3 weights = select(sample == 0 || sample == BRICK_VOXELS, uint3(1), uint3(2));
        weighed += weights.x * weights.y * weights.z * uint(density * float(DENSITY_STEPS) + 0.5);
    }
    InterlockedAdd(density_sum, weighed);
    GroupMemoryBarrierWithGroupSync();
    if (thread == 0)
    {
        if (reaching_count > REACHING_MAX)
            InterlockedMax(brick_cursor[2], reaching_count);
        brick_detail[slot] = scales_max;
        // A brick filled again had a mean of its own before.
        uint word = brick_table_target[index] & ~(BRICK_MEAN_STEPS << BRICK_MEAN_SHIFT);
        uint whole = 8 * BRICK_VOXELS * BRICK_VOXELS * BRICK_VOXELS * DENSITY_STEPS;
        if (density_sum == whole)
            word |= BRICK_SOLID;
        else if (density_sum == 0)
        {
            word &= (1u << BRICK_SLOT_SHIFT) - 1;
            give_up(slot);
        }
        else
            word |= ((density_sum * BRICK_MEAN_STEPS + whole / 2) / whole) << BRICK_MEAN_SHIFT;
        brick_means_target[slot] = float(density_sum) / float(whole);
        brick_table_target[index] = word;
    }
}

[shader("compute")]
[numthreads(BRICK_SAMPLES, BRICK_SAMPLES, BRICK_SAMPLES)]
void fill_bricks(uint3 group: SV_GroupID, uint3 sample: SV_GroupThreadID, uint thread: SV_GroupIndex)
{
    fill<1, false>(group, sample, thread);
}

[shader("compute")]
[numthreads(BRICK_SAMPLES, BRICK_SAMPLES, BRICK_SAMPLES / CUMULUS_RUN)]
void fill_cumulus_bricks(uint3 group: SV_GroupID, uint3 run_start: SV_GroupThreadID, uint thread: SV_GroupIndex)
{
    fill<CUMULUS_RUN, true>(group, run_start, thread);
}

// Each column's largest root of the density.
groupshared float column_roots[BRICK_SAMPLES * BRICK_SAMPLES];

// A group to a slot, a thread to a column of its samples along z. A read between
// samples is a mean of their roots, squared, so none exceeds the largest sample.
[shader("compute")]
[numthreads(BRICK_SAMPLES, BRICK_SAMPLES, 1)]
void bound_bricks(uint3 group: SV_GroupID, uint3 column: SV_GroupThreadID, uint thread: SV_GroupIndex)
{
    uint slot = group.y * GROUP_ROW + group.x;
    if (slot >= slots_handed_out())
        return;
    float root = 0.0;
    for (uint z = 0; z < BRICK_SAMPLES; z++)
        root = max(root, brick_voxels_target[slot_texel(slot) + uint3(column.xy, z)]);
    column_roots[thread] = root;
    GroupMemoryBarrierWithGroupSync();
    if (thread != 0)
        return;
    for (uint other = 1; other < BRICK_SAMPLES * BRICK_SAMPLES; other++)
        root = max(root, column_roots[other]);
    brick_bounds_target[slot] = root * root;
}

// A thread to a cell of the pyramid's first level, the cascades along z: its brick's
// mean density, as its table word has it, and that times its mean beam, the shadows on
// the air's at its middle where it is solid.
[shader("compute")]
[numthreads(4, 4, 4)]
void base_pyramid(uint3 cell: SV_DispatchThreadID)
{
    uint side = bricks.size.x;
    if (any(cell >= uint3(side, side, side * bricks.size.y)))
        return;
    uint cascade = cell.z / side;
    uint3 brick = uint3(cell.xy, cell.z % side);
    uint word = brick_table_target[brick_index(cascade, brick)];
    uint slot = word >> BRICK_SLOT_SHIFT;
    float density = (word & BRICK_SOLID) != 0 ? 1.0 : slot != 0 ? brick_means_target[slot - 1] : 0.0;
    float edge = brick_edge(cascade);
    float3 middle = bricks.corners[cascade].xyz + (float3(brick) + 0.5) * edge;
    float sunlit = slot != 0 ? brick_sunlit[slot - 1] : density == 0.0 ? 0.0 : cascade_shadow(cascade, middle, float2(sun_shadow_band[0], sun_shadow_band[1]));
    brick_pyramid_target[cell] = float2(density, density * sunlit);
}

// A thread to a cell of the first level of cascade `bricks.lists.w`, which is not the
// first: where the cascade before covers the cell's middle, the mean of that one's
// first level over the cell's eight halves, any half it does not cover the cell's own.
[shader("compute")]
[numthreads(4, 4, 4)]
void cover_pyramid(uint3 cell: SV_DispatchThreadID)
{
    uint side = bricks.size.x;
    uint cascade = bricks.lists.w;
    if (any(cell >= side))
        return;
    float edge = brick_edge(cascade);
    float3 low = bricks.corners[cascade].xyz + float3(cell) * edge;
    if (!cascade_holds(cascade - 1, low + 0.5 * edge))
        return;
    uint3 texel = uint3(cell.xy, cascade * side + cell.z);
    float2 own = brick_pyramid_target[texel];
    float2 sum = 0.0;
    for (uint part = 0; part < 8; part++)
    {
        float3 at = low + (float3(part & 1, (part >> 1) & 1, part >> 2) + 0.5) * 0.5 * edge;
        int3 finer = int3(floor((at - bricks.corners[cascade - 1].xyz) / brick_edge(cascade - 1)));
        bool held = all(finer >= 0 && finer < int(side));
        sum += held ? brick_pyramid_target[uint3(finer.xy, (cascade - 1) * side + finer.z)] : own;
    }
    brick_pyramid_target[texel] = sum / 8.0;
}

// A thread to a cell of level `bricks.lists.w` of the pyramid, the cascades along z:
// the mean of the eight cells of the level before that it halves.
[shader("compute")]
[numthreads(4, 4, 4)]
void halve_pyramid(uint3 cell: SV_DispatchThreadID)
{
    uint side = bricks.size.x;
    uint level = bricks.lists.w;
    uint cells = side >> level;
    if (any(cell >= uint3(cells, cells, cells * bricks.size.y)))
        return;
    uint cascade = cell.z / cells;
    uint3 local = uint3(cell.xy, cell.z % cells);
    uint from = 2 * side - (2 * side >> (level - 1));
    uint to = 2 * side - (2 * side >> level);
    float2 sum = 0.0;
    for (uint child = 0; child < 8; child++)
    {
        uint3 at = 2 * local + uint3(child & 1, (child >> 1) & 1, child >> 2);
        sum += brick_pyramid_target[uint3(from + at.x, at.y, cascade * side + at.z)];
    }
    brick_pyramid_target[uint3(to + local.x, local.y, cascade * side + local.z)] = sum / 8.0;
}
