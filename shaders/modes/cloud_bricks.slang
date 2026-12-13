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
// The alligator cells a period of the wisps' high frequency holds at its coarsest.
static const float WISP_HIGH_CELLS = 8.0;

// How much of the wisps' noise of period `period` voxels of `voxel` hold: a high
// cell's from half its size, none from the whole.
float wisps_resolved(float voxel, float period)
{
    return saturate(2.0 - 2.0 * voxel * WISP_HIGH_CELLS / period);
}
// A sphere's bricks are shared out among this many threads: one alone runs long over
// the thousands a sphere near the camera reaches.

// The frame's slab of `cascade` in x, of the y it has: a cascade past the first, kept,
// twice as many as the first, as many as its rows of groups at most.
uint2 cascade_slab(uint cascade)
{
    uint count = min(bricks.refresh.w << (bricks.refresh.x != 0 ? min(cascade, 1u) : 0u), bricks.extent.z / GROUP_BRICKS);
    return uint2(bricks.refresh.z & (count - 1), count);
}

// Sentinel in `bricks.refresh.z` meaning periodic slab refresh is deferred this frame
// (only bricks exposed by a cascade shift are rebuilt).
static const uint SLAB_DEFERRED = 0xffffffffu;

// Whether the frame makes the brick at `brick` of `cascade` anew: every brick of a
// cascade it makes whole, those its box moved onto, and those of the frame's slab
// (`bricks.refresh`).
bool brick_made(uint cascade, int3 brick)
{
    int4 shift = bricks.shifts[cascade];
    int3 before = brick + shift.xyz;
    if (shift.w != 0 || any(before < 0 || before >= int3(bricks.extent.xyz)))
        return true;
    if (bricks.refresh.z == SLAB_DEFERRED)
        return false;
    // Corners lie on whole bricks of their cascade.
    uint along = uint(int(round(bricks.corners[cascade].z / brick_edge(cascade))) + brick.z) & (bricks.extent.z - 1);
    uint2 slab = cascade_slab(cascade);
    return ((along / GROUP_BRICKS) & (slab.y - 1)) == slab.x;
}

// The rows along z of `cascade`'s box that the frame may make: a group's rows from row
// `x` on, again every `y` rows; of a cascade whose box stayed, its slab's, else all.
int2 made_rows(uint cascade)
{
    int4 shift = bricks.shifts[cascade];
    if (shift.w != 0 || any(shift.xyz != 0))
        return int2(0, GROUP_BRICKS);
    if (bricks.refresh.z == SLAB_DEFERRED)
        return int2(0, int(bricks.extent.z) + int(GROUP_BRICKS));
    int along = int(round(bricks.corners[cascade].z / brick_edge(cascade)));
    int2 slab = int2(cascade_slab(cascade));
    int group = (slab.x - along / int(GROUP_BRICKS)) & (slab.y - 1);
    return int2(group, slab.y) * int(GROUP_BRICKS);
}

// How many of the rows `made` gives lie below row `z`, from 0 on.
int made_below(int2 made, int z)
{
    return z / made.y * int(GROUP_BRICKS) + clamp(z % made.y - made.x, 0, int(GROUP_BRICKS));
}

// The `index`-th of the rows `made` gives.
int made_row(int2 made, int index)
{
    return index / int(GROUP_BRICKS) * made.y + made.x + index % int(GROUP_BRICKS);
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
    uint cascade = brick_cascade(index);
    int3 brick = int3(brick_place(index)) - bricks.shifts[cascade].xyz;
    if (any(brick < 0 || brick >= int3(bricks.extent.xyz)) || brick_made(cascade, brick))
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
    uint cascade_bricks = cascade_bricks_count();
    uint3 g = bricks.extent.xyz / GROUP_BRICKS;
    uint cascade_groups = g.x * g.y * g.z;
    if (at < cascade_bricks)
        brick_kept[at] = brick_table_target[cascade * cascade_bricks + at];
    if (at < cascade_groups)
        brick_kept_groups[at] = brick_groups_target[cascade * cascade_groups + at];
}

// A thread to a brick of the cascade the dispatch moves: what its box held there
// before, or nothing where the frame makes the brick, with its groups and rows.
[shader("compute")]
[numthreads(64, 1, 1)]
void shift_bricks(uint3 thread: SV_DispatchThreadID)
{
    uint at = thread_index(thread);
    uint cascade = bricks.lists.w;
    int3 ext = int3(bricks.extent.xyz);
    int3 shift = bricks.shifts[cascade].xyz;
    if (at == 0)
    {
        int2 rows = clamp(int2(brick_rows_target[2 * cascade], brick_rows_target[2 * cascade + 1]) - shift.y, 0, ext.y);
        brick_rows_target[2 * cascade] = rows.x < rows.y ? uint(rows.x) : uint(ext.y);
        brick_rows_target[2 * cascade + 1] = rows.x < rows.y ? uint(rows.y) : 0;
    }
    uint cascade_bricks = cascade_bricks_count();
    if (at < cascade_bricks)
    {
        int3 brick = int3(brick_place(at));
        brick_table_target[brick_index(cascade, uint3(brick))] = brick_made(cascade, brick) ? 0 : brick_kept[brick_index(0, uint3(brick + shift))];
    }
    // The boxes move by whole groups, and a group's bricks are all made or none.
    uint3 g = bricks.extent.xyz / GROUP_BRICKS;
    uint cascade_groups = g.x * g.y * g.z;
    if (at < cascade_groups)
    {
        int3 group = int3(at % g.x, (at / g.x) % g.y, at / (g.x * g.y));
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
    uint3 g = bricks.extent.xyz / GROUP_BRICKS;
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
        brick_rows_target[2 * index] = bricks.extent.y;
        brick_rows_target[2 * index + 1] = 0;
    }
    uint cascade_groups = g.x * g.y * g.z;
    if (index < bricks.size.y * cascade_groups)
    {
        uint at = index % cascade_groups;
        int3 group = int3(at % g.x, (at / g.x) % g.y, at / (g.x * g.y));
        if (cleared(index / cascade_groups, group * int(GROUP_BRICKS)))
            brick_groups_target[index] = 0;
    }
    uint cascade_bricks = cascade_bricks_count();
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
        low = int3(bricks.extent.xyz);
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
    uint c_first, c_end;
    if (!sphere_brick_cascades(index, bricks.size.y, c_first, c_end))
        return;
    float4 sphere = cloud_spheres[index];
    float4 band_data = sphere_bands[index];
    float pushed = sphere_wisps_move(index, sphere_parts[index]);
    float wisp_share_val = bench.cumulus_density.z;
    float wisp_thresh = (wisp_share_val > 0.0 && wisp_share_val < 1.0) ? sphere_wisp_threshold(wisp_share_val) : 0.0;
    bool keep_full_wisps = (bench.options.z & CLOUD_BENCH_SPHERE_LIGHT) != 0;
    for (uint cascade = c_first; cascade < c_end; cascade++)
    {
        float edge_c = brick_edge(cascade);
        float resolved = keep_full_wisps ? 1.0 : wisps_resolved(edge_c / float(BRICK_VOXELS), bench.wisps.y);
        float2 band = wisped_band_of(band_data, pushed, billow_scales.wisps.xy, wisp_share_val, wisp_thresh, resolved);
        float reach = list_reach(sphere, band, edge_c);
        uint level = list_level(cascade, reach);
        float edge = edge_c * float(1u << level);
        float3 centre = sphere.xyz - bricks.corners[cascade].xyz;
        int3 low = max(int3(floor((centre - reach) / edge)), 0);
        int3 high = min(int3(floor((centre + reach) / edge)) + 1, int3(bricks.extent.xyz >> level));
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
// across in x and y, along z the rows of it the frame makes, from `rows.x` up to
// `rows.y` of those `made_rows` gives, which the sphere reaches where a brick lies
// within `outer` of `centre`, from the cascade's corner, and holds whole within `inner`.
struct SphereBox
{
    int3 low;
    int2 extent;
    int2 rows;
    float3 centre;
    float outer;
    float inner;

    __init(float4 sphere, float2 band, uint cascade, int3 covered_low, int3 covered_high)
    {
        int3 ext = int3(bricks.extent.xyz);
        float edge = brick_edge(cascade);
        outer = sphere_reach(sphere, band, edge);
        // None but cloud lies within `inner` of the sphere's centre.
        inner = sphere.w + band.x - FADE_HALF * edge;
        float3 corner = bricks.corners[cascade].xyz;
        centre = sphere.xyz - corner;
        low = max(int3(floor((centre - outer) / edge)), 0);
        int3 high = min(int3(floor((centre + outer) / edge)) + 1, ext);
        extent = high.xy - low.xy;
        int4 shift = bricks.shifts[cascade];
        bool idle = bricks.refresh.z == SLAB_DEFERRED && shift.w == 0 && all(shift.xyz == 0);
        int2 made = made_rows(cascade);
        rows = idle ? int2(0, 0) : int2(made_below(made, low.z), made_below(made, high.z));
        if (idle || any(high <= low) || all(low >= covered_low && high <= covered_high))
            rows = 0;
    }

    uint bricks_made()
    {
        return uint(extent.x * extent.y * max(rows.y - rows.x, 0));
    }

    // The box as lane `lane` of the wave holds it.
    SphereBox of_lane(uint lane)
    {
        SphereBox box = this;
        box.low = WaveReadLaneAt(low, lane);
        box.extent = WaveReadLaneAt(extent, lane);
        box.rows = WaveReadLaneAt(rows, lane);
        box.centre = WaveReadLaneAt(centre, lane);
        box.outer = WaveReadLaneAt(outer, lane);
        box.inner = WaveReadLaneAt(inner, lane);
        return box;
    }

    // Marks every `stride`-th of the bricks of `cascade` the sphere reaches from the
    // `first`-th, but those `covered`, and widens `rows` to theirs.
    void mark(uint cascade, uint first, uint stride, int3 covered_low, int3 covered_high, inout int2 rows_marked)
    {
        float edge = brick_edge(cascade);
        int2 made = made_rows(cascade);
        for (uint at = first; at < bricks_made(); at += stride)
        {
            int3 brick = int3(low.xy + int2(at % uint(extent.x), at / uint(extent.x) % uint(extent.y)), made_row(made, rows.x + int(at / uint(extent.x * extent.y))));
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
            rows_marked = int2(min(rows_marked.x, brick.y), max(rows_marked.y, brick.y + 1));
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
    uint c_first, c_end;
    bool grown = sphere_brick_cascades(index, bricks.size.y, c_first, c_end);
    float4 sphere = grown ? cloud_spheres[index] : float4(0.0);
    float4 band_data = grown ? sphere_bands[index] : float4(0.0);
    float pushed = grown ? sphere_wisps_move(index, sphere_parts[index]) : 0.0;
    float wisp_share_val = bench.cumulus_density.z;
    float wisp_thresh = (wisp_share_val > 0.0 && wisp_share_val < 1.0) ? sphere_wisp_threshold(wisp_share_val) : 0.0;
    for (uint cascade = 0; cascade < bricks.size.y; cascade++)
    {
        bool active = grown && cascade >= c_first && cascade < c_end;
        float resolved = wisps_resolved(brick_edge(cascade) / float(BRICK_VOXELS), bench.wisps.y);
        float2 band = active ? wisped_band_of(band_data, pushed, billow_scales.wisps.xy, wisp_share_val, wisp_thresh, resolved) : float2(0.0);
        int3 covered_low;
        int3 covered_high;
        left_out(cascade, covered_low, covered_high);
        SphereBox box = SphereBox(sphere, band, cascade, covered_low, covered_high);
        if (!active)
            box.rows = 0;
        int2 rows = int2(int(bricks.extent.y), 0);
        bool shared = box.bricks_made() > BOX_SHARED;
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
    uint3 g = bricks.extent.xyz / GROUP_BRICKS;
    uint cascade_groups = g.x * g.y * g.z;
    uint cascade = at / cascade_groups;
    uint local_g = at % cascade_groups;
    uint3 first = GROUP_BRICKS * uint3(local_g % g.x, (local_g / g.x) % g.y, local_g / (g.x * g.y));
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
    bool covered = cascade > 0 && all(low >= inner && low + edge <= inner + 0.5 * edge * float3(bricks.extent.xyz));
    return !covered && brick_seen(low, edge) ? BILLOWS_MAX : bench.detail.x;
}

// Soft per-frame `brick_fresh` caps for `review_bricks`: keeps newly-visible detail
// upgrades smooth across a few frames on fast camera pans instead of bursting 20k+
// bricks in a single frame. Skipped bricks already hold valid coarsest-billow voxels
// and are picked up automatically on subsequent frames. Fine cascades get priority.
static const uint REVIEW_FINE_CAP = 3072;
static const uint REVIEW_COARSE_CAP = 1536;

// A thread to a slot of the pool: a brick the frame keeps that was filled with fewer
// scales of billows than it is now to be read with is filled again in its slot.
// Bricks that came out all cloud stay so.
[shader("compute")]
[numthreads(64, 1, 1)]
[require(spvGroupNonUniform, spvGroupNonUniformBallot)]
void review_bricks(uint3 thread: SV_DispatchThreadID)
{
    uint slot = thread_index(thread);
    bool wants = false;
    if (slot < min(brick_cursor[0], bricks.size.z))
    {
        uint index = brick_slots[slot];
        uint cascade = brick_cascade(index);
        uint3 brick = brick_place(index);
        uint word = brick_table_target[index];
        if (!brick_made(cascade, int3(brick)) && (word >> BRICK_SLOT_SHIFT) == slot + 1 && (word & BRICK_SOLID) == 0)
        {
            float edge = brick_edge(cascade);
            float3 low = bricks.corners[cascade].xyz + float3(brick) * edge;
            uint cap = cascade <= 2 ? REVIEW_FINE_CAP : REVIEW_COARSE_CAP;
            if (brick_scales(cascade, low, edge) > brick_detail[slot] && brick_cursor[6] < cap)
                wants = true;
        }
    }
    uint count = WaveActiveCountBits(wants);
    uint prefix = WavePrefixCountBits(wants);
    uint base = 0;
    if (WaveIsFirstLane() && count > 0)
        InterlockedAdd(brick_cursor[6], count, base);
    base = WaveReadLaneFirst(base);
    if (wants)
        brick_fresh[base + prefix] = slot;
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
// What every sample reads of the first of those, kept by the group so that a sample's
// passes over them read no pool: each one's sphere, and its `Reached::reach`.
static const uint REACHED_KEPT = 256;
static groupshared float4 reached_spheres[REACHED_KEPT];
static groupshared float4 reached_reaches[REACHED_KEPT];
// How many spheres in `reaching` take a share of the wisps' push of their own.
static groupshared uint wisping_count;
// The most of the wisps' share at a cumulus brick's bottom of the listed spheres' clouds.
static groupshared uint wisps_share_most;
// The widest base-sphere fringe among the spheres reaching a cumulus brick.
static groupshared uint brick_max_fade;
// Per-wave (octant [4*ox..4*ox+4]^3 covering both interior and far-face samples)
// shortlist of indices into `reaching[]` for `fill_cumulus_bricks`.
// 8 waves x 128 uints = 4 KB (plus 64 B for counts & flags).
static const uint WAVE_LIST_MAX = 128;
static groupshared uint wave_list[8][WAVE_LIST_MAX];
static groupshared uint wave_counts[8];
static groupshared uint wave_flags[8]; // bit 0: use_wave, bit 1: settled, bit 2: has_wisp

// What a brick's samples read of a sphere that reaches it.
struct Reached
{
    float4 sphere;
    // x, y: its band; z: its band's outer end less the part's reach past it, the least
    // a cumulus sample's surface can lie from it; w: its own share of the wisps'
    // push (`sphere_wisp`).
    float4 reach;
};

Reached reached_of_pool(uint index, float wisp_share_val, float wisp_thresh)
{
    float4 band_data = sphere_bands[index];
    float2 band = band_data.xy;
    float own = sphere_wisp_from_band(band_data, wisp_share_val, wisp_thresh);
    Reached reached = { cloud_spheres[index], float4(band, band.y - part_reach(sphere_parts[index]), own) };
    return reached;
}

// The `k`-th sphere's position and radius without loading bands, parts, or wisps.
float4 reached_sphere(uint k)
{
    return k < REACHED_KEPT ? reached_spheres[k] : cloud_spheres[reaching[k]];
}

// The `k`-th sphere's inner and outer displacement band without loading parts or wisps.
float2 reached_band(uint k)
{
    return k < REACHED_KEPT ? reached_reaches[k].xy : sphere_bands[reaching[k]].xy;
}

// The `k`-th of the spheres in `reaching`.
Reached reached_at(uint k, float wisp_share_val, float wisp_thresh)
{
    if (k >= REACHED_KEPT)
        return reached_of_pool(reaching[k], wisp_share_val, wisp_thresh);
    Reached reached = { reached_spheres[k], reached_reaches[k] };
    return reached;
}
// The brick's samples' densities summed for its mean, in DENSITY_STEPS steps, each
// weighted as the trapezoid rule over the brick's voxels weights it: by half along
// each axis it lies at an end of.
static groupshared uint density_sum;
// Which of a cumulus brick's far faces, edges and corner (`face_sample`) the next
// brick along them gives (`fill_faces`), a bit to each offset to it.
static groupshared uint faces_given;
static const uint DENSITY_STEPS = 255;

// What `displaced` reads of a sphere whose billows are read in units of `unit` bench
// units: the same for every sample, so a brick's cumulus samples read it kept.
struct Billowed
{
    // The sphere in its cloud's recipe, in units of its billows.
    float4 sphere;
    // xyz: where its cloud's recipe origin lies; w: units of its billows per bench unit.
    float4 frame;
    // xy: its cloud's turn; z: how much deeper its billows are; w: its cloud's seed.
    float4 turn;
    // xy: its band less the blend, in units of its billows; z: its cloud's scales; w:
    // the unit.
    float4 band;

    // `CloudRecord.to_recipe` in units of the billows.
    float3 to_unit(float3 pos)
    {
        float3 d = (pos - frame.xyz) * frame.w;
        return float3(turn.x * d.x - turn.y * d.z, d.y, turn.y * d.x + turn.x * d.z);
    }
};

// The pool's sphere `index` read in units of `unit` bench units, `blend` of its band
// reaching past its billows.
Billowed billowed_of_pool(uint index, float unit, float blend)
{
    float4 sphere = cloud_spheres[index];
    CloudRecord cloud = cloud_records[index / CLOUD_SPHERES_MAX];
    float to_unit = cloud.place.w / unit;
    Billowed billowed = {
        float4(cloud.to_recipe(sphere.xyz) * to_unit, sphere.w / unit),
        float4(cloud.place.xyz, 1.0 / unit),
        float4(cloud.turn.xy, billow_deepening(unit), asfloat(cloud.seed.x)),
        float4((sphere_bands[index].xy - float2(0.0, blend)) / unit, asfloat(cloud.seed.z), unit),
    };
    return billowed;
}

// Builds `Billowed` reusing already-loaded sphere, band, and a per-voxel cached
// `CloudRecord` + `billow_deepening` to avoid redundant VRAM reads and `pow()` calls.
Billowed billowed_cached(uint of_pool, float4 sphere, float2 band, float unit, float blend, inout uint cached_cloud, inout CloudRecord cached_rec, inout float cached_unit, inout float cached_deep)
{
    uint cloud = of_pool / CLOUD_SPHERES_MAX;
    if (cloud != cached_cloud)
    {
        cached_cloud = cloud;
        cached_rec = cloud_records[cloud];
    }
    if (unit != cached_unit)
    {
        cached_unit = unit;
        cached_deep = billow_deepening(unit);
    }
    float to_unit = cached_rec.place.w / unit;
    Billowed billowed = {
        float4(cached_rec.to_recipe(sphere.xyz) * to_unit, sphere.w / unit),
        float4(cached_rec.place.xyz, 1.0 / unit),
        float4(cached_rec.turn.xy, cached_deep, asfloat(cached_rec.seed.x)),
        float4((band - float2(0.0, blend)) / unit, asfloat(cached_rec.seed.z), unit),
    };
    return billowed;
}

// From `point` to the surface of `billowed` as its cloud's first `scales_max` scales
// of billows displace it, leaning out by `lean`, where the density fades over `fade`.
float displaced(Billowed billowed, float3 point, float fade, uint scales_max, float lean)
{
    float3 at = billowed.to_unit(point);
    float unit = billowed.band.w;
    if (!(billowed.band.y > billowed.band.x))
        return unit * (distance(at, billowed.sphere.xyz) - billowed.sphere.w);
    uint scales = asuint(billowed.band.z);
    float unit_fade = fade * billowed.frame.w;
    float deep = billowed.turn.z;
    // The coarsest scale is held to what the band was measured from.
    float2 rest = billow_reach(1, scales, lean, deep);
    float2 held = billowed.band.xy + float2(rest.x, -rest.y);
    return unit * displaced_distance(at, billowed.sphere, asuint(billowed.turn.w), min(billows_shown(scales, unit_fade, deep), scales_max), unit_fade, held, lean, deep).x;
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
        float4 sp = reached_sphere(k);
        float band_in = reached_band(k).x;
        float gap = distance(point, sp.xyz) - sp.w;
        if (gap < deepest)
        {
            deepest = gap;
            holder = k;
        }
        settled = gap < band_in - 0.5 * voxel;
    }
    // The deepest holder is read first: where its displaced surface holds the sample,
    // no other is read.
    for (uint n = 0; n < reached && !settled; n++)
    {
        uint k = n == 0 ? holder : n <= holder ? n - 1 : n;
        float4 sp = reached_sphere(k);
        float band_out = reached_band(k).y;
        // Farther than a surface already read, even were it displaced the most.
        if (distance(point, sp.xyz) - sp.w - band_out > min(nearest, 0.5 * voxel))
            continue;
        uint of_pool = reaching[k];
        nearest = min(nearest, displaced(billowed_of_pool(of_pool, cloud_records[of_pool / CLOUD_SPHERES_MAX].place.w, 0.0), point, voxel, scales_max, billow_scales.stretch.w));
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
// The wisps' shift a sample read last, which every base sphere of the same cloud in the
// same units reads again.
struct WispShift
{
    uint seed;
    float unit;
    float shift;
};

float part_displaced(uint index, float4 sphere, Billowed billows, float4 part, float3 point, float fade, uint scales_max, float billowy, inout WispShift wisps)
{
    float billowed = part.w == SPHERE_BASE ? billowy * saturate(0.5 + 0.5 * (point.y - sphere.y) / sphere.w) : 1.0;
    float lean = billow_scales.stretch.w * (part.w == SPHERE_BASE ? 1.0 : 1.0 - edge_thinning(index, part, point.y));
    float shifted = billowed > 0.0 ? displaced(billows, point, fade, scales_max, lean) : 0.0;
    if (billowed >= 1.0)
        return shifted;
    uint seed = asuint(billows.turn.w);
    if (wisps.seed != seed || wisps.unit != part.z)
    {
        WispShift read = { seed, part.z, wisp_shift(seed, billows.to_unit(point), min(asuint(billows.band.z), scales_max), billows.turn.z) };
        wisps = read;
    }
    float wisped = distance(point, sphere.xyz) - sphere.w - part.z * wisps.shift;
    return lerp(wisped, shifted, billowed);
}

// The wisps (assets/WispTable.zig): Curly-Alligator noise of a low frequency in x and
// a high one in y, each about its mean, a period and the first texel again an axis.
Texture3D<float2> wisp_noise;
static const float WISP_TEXELS = 129.0;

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

// Smooth O(1) 2D value noise in cloud-recipe XZ space at the base-sphere blend scale:
// in x how far above where the cloud's density starts on the whole it starts, and in y
// what share of the way to billows its base's top is. Avoids the O(N_base) per-column
// Gaussian loop and multi-cloud fallback thrashing when chained clouds share a brick.
float2 base_draws(float3 point, uint cloud)
{
    CloudRecord rec = cloud_records[cloud];
    float scale = max(bench.bases.z * 0.7, 0.1);
    float2 p = rec.to_recipe(point).xz / scale;
    float2 cell = floor(p);
    float2 f = p - cell;
    f = f * f * (3.0 - 2.0 * f);
    uint seed = rec.seed.x;
    float2 c[4];
    for (uint k = 0; k < 4; k++)
    {
        int2 corner = int2(cell) + int2(int(k & 1u), int(k >> 1u));
        uint4 h = pcg4d(uint4(uint(corner.x), uint(corner.y), seed, 0x517cc1b7u));
        c[k] = float2(hash_unit(h.x), hash_unit(h.y));
    }
    float2 val = lerp(lerp(c[0], c[1], f.x), lerp(c[2], c[3], f.x), f.y);
    float decay = smoothstep(0.55, 1.0, rec.lifecycle());
    return float2(bench.bases.y * lerp(0.75, 1.65, decay) * (2.0 * val.x - 1.0), val.y);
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

// The two of the spheres in `reaching` (or a wave's shortlist) whose surfaces lie nearest
// `point`: how far from each, which entry in `reaching` each is, plus the deepest inner
// core margin (`gap - band.x`), nearest outer surface margin (`gap - band.y`), and the
// fused per-sphere wisp contribution (`own_wisp`) computed in the same single pass.
struct NearestTwo
{
    float2 gaps;
    uint2 slots;
    float deepest_core;
    float nearest_outer;
    float own_wisp;
};

// Looks up the `i`-th candidate sphere's index into `reaching[]`: from `wave_list[wave]`
// when `use_wave` is true, or `i` directly otherwise.
uint candidate_slot(uint i, uint wave, bool use_wave)
{
    return use_wave ? wave_list[wave][i] : i;
}

NearestTwo nearest_two(float3 point, uint count, uint wave, bool use_wave, bool track_wisp, float wisp_reach, float wisp_share_val, float wisp_thresh)
{
    NearestTwo two = { float2(FLOAT_MAX), uint2(0), FLOAT_MAX, FLOAT_MAX, 0.0 };
    for (uint i = 0; i < count; i++)
    {
        uint k = candidate_slot(i, wave, use_wave);
        float4 sphere = reached_sphere(k);
        float2 band = reached_band(k);
        float gap = distance(point, sphere.xyz) - sphere.w;
        two.deepest_core = min(two.deepest_core, gap - band.x);
        float outer_gap = gap - band.y;
        two.nearest_outer = min(two.nearest_outer, outer_gap);
        if (track_wisp)
        {
            float own = k < REACHED_KEPT ? reached_reaches[k].w : sphere_wisp_from_band(sphere_bands[reaching[k]], wisp_share_val, wisp_thresh);
            if (own > two.own_wisp)
                two.own_wisp = max(two.own_wisp, own * saturate(1.0 - outer_gap / (own * wisp_reach)));
        }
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
float parts_mixed(NearestTwo two, uint count)
{
    float narrower = min(reached_sphere(two.slots.x).w, count > 1 ? reached_sphere(two.slots.y).w : FLOAT_MAX);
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
// clouds' margins, of the `count` candidate spheres, filled into voxels of `voxel`.
float4 advected(float3 point, uint count, uint wave, bool use_wave, float voxel, float wisp_resolved)
{
    if (count == 0)
        return float4(point, 0.0);
    NearestTwo two = nearest_two(point, count, wave, use_wave, false, 0.0, 0.0, 0.0);
    float share = saturate(1.0 + two.gaps.x / bench.advection_edges.x);
    if (share <= 0.0)
        return float4(point, 1.0);
    share *= parts_thinning(two, parts_mixed(two, count), point.y);
    if (share <= 0.0)
        return float4(point, 1.0);
    float reach = share * advection_reach();
    // A sphere's cloud lies within its band, its wisps' push and half a voxel.
    if (two.nearest_outer > reach + wisps_move() * wisp_resolved * billow_scales.wisps.y + 0.5 * voxel)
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

// Analytic interior cumulus extinction when a point is already guaranteed `settled`.
float cumulus_settled_density(float3 point, float height, NearestTwo two, uint count, inout BaseDraws bases)
{
    uint2 nearest = uint2(reaching[two.slots.x], reaching[two.slots.y]);
    float4 first = sphere_parts[nearest.x];
    float4 second = count > 1 ? sphere_parts[nearest.y] : first;
    uint cloud = nearest.x / CLOUD_SPHERES_MAX;
    float4 profile = cloud_profiles[cloud];
    float mixed = parts_mixed(two, count);
    float mixing = 1.0 / lerp(1.0 / second.x, 1.0 / first.x, mixed);
    float spread = bench.bases.y != 0.0 ? bases.at(point, cloud).x : 0.0;
    float start = profile.x - bench.bases.x + spread;
    float metres = bench.origin.w;
    float decay = smoothstep(0.55, 1.0, cloud_records[cloud].lifecycle());
    float softness = bench.bases.w * lerp(0.85, 2.8, decay) * metres;
    float age_first = sphere_towers[nearest.x].z;
    float age_second = count > 1 ? sphere_towers[nearest.y].z : age_first;
    float local_age = lerp(age_second, age_first, mixed);
    float local_keep = lerp(1.0, 0.24, smoothstep(0.28, 1.0, local_age));
    return min(cumulus_extinction((height - start) * metres, mixing * metres, profile, softness) * local_keep / bench.medium.x, 1.0);
}

// The density at `point` of a cumulus sky's clouds, of the `count` candidate spheres
// (either `wave_list[wave]` when `use_wave`, or `reaching[0..count)` otherwise).
float cumulus_density(float3 point, float height, uint count, uint wave, bool use_wave, bool known_settled, bool has_wisp, float voxel, uint scales_max, float wisp_resolved, float wisp_share_val, float wisp_thresh, inout BaseDraws bases)
{
    if (count == 0)
        return 0.0;
    float wisp_reach = wisps_move() * wisp_resolved * billow_scales.wisps.y;
    bool track_wisp = !known_settled && has_wisp && wisp_reach > 0.0 && wisp_share_val > 0.0;
    NearestTwo two = nearest_two(point, count, wave, use_wave, track_wisp, wisp_reach, wisp_share_val, wisp_thresh);
    if (known_settled)
        return cumulus_settled_density(point, height, two, count, bases);
    uint2 nearest = uint2(reaching[two.slots.x], reaching[two.slots.y]);
    float4 first = sphere_parts[nearest.x];
    float4 second = count > 1 ? sphere_parts[nearest.y] : first;
    // A base's spheres blend with each other and with a tower's, and a tower's alone
    // not at all.
    float width = max(first.y, second.y);
    float weight = smooth_min(two.gaps.x, two.gaps.y, width).y;
    float fade = lerp(second.w == SPHERE_BASE ? max(sphere_fringe(second), voxel) : voxel, first.w == SPHERE_BASE ? max(sphere_fringe(first), voxel) : voxel, weight);
    float thinning = bench.edges.x;
    float wisp_max_scale = max(asfloat(wisps_share_most), two.own_wisp);
    float2 worst_swing = wisps_move() * wisp_resolved * wisp_max_scale * billow_scales.wisps.xy;
    // Fast empty-air early-out before reading cloud profile/record or wisp_noise.
    if (two.nearest_outer > 0.5 * fade + MIX_REACH * width + worst_swing.y)
        return 0.0;
    // Fast interior sample early-out before reading cloud profile/record or wisp_noise.
    float worst_settle = min(-0.5 * fade, 0.5 * fade - thinning) + worst_swing.x;
    if (two.deepest_core < worst_settle)
        return cumulus_settled_density(point, height, two, count, bases);
    uint cloud = nearest.x / CLOUD_SPHERES_MAX;
    float4 profile = cloud_profiles[cloud];
    CloudRecord cached_rec = cloud_records[cloud];
    uint cached_cloud = cloud;
    // A cloud's underside is smooth, flat where the air condenses, and its wisps fray
    // its flanks: they fade as far as its edge faces down, the nearest two spheres'
    // facings blended, to `edges.w`'s power.
    float4 nearer = reached_sphere(two.slots.x);
    float4 farther = reached_sphere(two.slots.y);
    float down = lerp(saturate((farther.y - point.y) / max(distance(point, farther.xyz), FLOAT_MIN)), saturate((nearer.y - point.y) / max(distance(point, nearer.xyz), FLOAT_MIN)), weight);
    float wisped = max(wisp_share(point.y - profile.x, cached_rec.shape.z), two.own_wisp);
    float pushed = wisps_move() * wisped * (1.0 - pow(down, bench.edges.w));
    // Exact local wisp_noise bounds BEFORE the displaced-surface loop:
    // `wisp_push` interpolates between `wnoise.x` and `wnoise.y`, so its exact value
    // lies strictly in `[min(wnoise.x, wnoise.y), max(wnoise.x, wnoise.y)] * wisp_amp`.
    float wisp_amp = pushed * wisp_resolved;
    float2 wnoise = float2(0.0);
    float2 swing = float2(0.0);
    if (wisp_amp > 0.0)
    {
        wnoise = wisps_read(point, bench.wisps.y);
        swing = wisp_amp * float2(min(wnoise.x, wnoise.y), max(wnoise.x, wnoise.y));
    }
    // Exact local empty-air early-out: rejects ~85% of wisp-halo air voxels with 0 billow reads.
    if (two.nearest_outer > 0.5 * fade + MIX_REACH * width + swing.y)
        return 0.0;
    // Exact local interior early-out.
    float settle = min(-0.5 * fade, 0.5 * fade - thinning) + swing.x;
    if (two.deepest_core < settle)
        return cumulus_settled_density(point, height, two, count, bases);
    // What the loop below leaves to the end is worked out first, so that as little as
    // may stays held through it.
    float mixed = parts_mixed(two, count);
    float mixing = 1.0 / lerp(1.0 / second.x, 1.0 / first.x, mixed);
    float2 drawn = float2(0.0, 0.0);
    bool have_drawn = false;
    if (bench.bases.y != 0.0)
    {
        drawn = bases.at(point, cloud);
        have_drawn = true;
    }
    float start = profile.x - bench.bases.x + drawn.x;
    float2 distances = FLOAT_MAX;
    bool settled = false;
    WispShift wisps = { ~0u, 0.0, 0.0 };
    float cached_unit = -1.0;
    float cached_deep = 1.0;
    float outer_cap = 0.5 * fade + MIX_REACH * width + swing.y;
    // Evaluate the nearest two spheres first so `distances` and `limit` tighten immediately.
    float2 nearest_band = reached_band(two.slots.x);
    float nearest_reach_z = two.slots.x < REACHED_KEPT ? reached_reaches[two.slots.x].z : nearest_band.y - part_reach(first);
    if (two.gaps.x - nearest_reach_z <= outer_cap)
    {
        if (first.w == SPHERE_BASE && !have_drawn)
        {
            drawn = bases.at(point, cloud);
            have_drawn = true;
        }
        float shifted = part_displaced(nearest.x, nearer, billowed_cached(nearest.x, nearer, nearest_band, first.z, part_reach(first), cached_cloud, cached_rec, cached_unit, cached_deep), first, point, fade, scales_max, drawn.y, wisps);
        distances.x = shifted;
        settled = distances.x < settle;
    }
    if (count > 1 && !settled)
    {
        float2 second_band = reached_band(two.slots.y);
        float second_reach_z = two.slots.y < REACHED_KEPT ? reached_reaches[two.slots.y].z : second_band.y - part_reach(second);
        float limit2 = min(distances.x + width, outer_cap);
        if (two.gaps.y - second_reach_z <= limit2)
        {
            if (second.w == SPHERE_BASE && !have_drawn)
            {
                drawn = bases.at(point, cloud);
                have_drawn = true;
            }
            float shifted = part_displaced(nearest.y, farther, billowed_cached(nearest.y, farther, second_band, second.z, part_reach(second), cached_cloud, cached_rec, cached_unit, cached_deep), second, point, fade, scales_max, drawn.y, wisps);
            distances = shifted < distances.x ? float2(shifted, distances.x) : float2(distances.x, shifted);
            settled = distances.x < settle;
        }
    }
    for (uint i = 0; i < count && !settled; i++)
    {
        uint k = candidate_slot(i, wave, use_wave);
        if (k == two.slots.x || (count > 1 && k == two.slots.y))
            continue;
        float4 sp = reached_sphere(k);
        float2 band = reached_band(k);
        float gap = distance(point, sp.xyz) - sp.w;
        settled = gap < band.x + settle;
        float limit = min(min(distances.y, distances.x + width), outer_cap);
        // Fast reject using band.y (<= reach.z + part_reach; band.y >= reach.z) before
        // touching `sphere_parts` on spilled spheres.
        if (settled || gap - band.y > limit)
            continue;
        uint of_pool = reaching[k];
        float4 part = sphere_parts[of_pool];
        float reach_z = k < REACHED_KEPT ? reached_reaches[k].z : band.y - part_reach(part);
        if (gap - reach_z > limit)
            continue;
        if (part.w == SPHERE_BASE && !have_drawn)
        {
            drawn = bases.at(point, cloud);
            have_drawn = true;
        }
        float shifted = part_displaced(of_pool, sp, billowed_cached(of_pool, sp, band, part.z, part_reach(part), cached_cloud, cached_rec, cached_unit, cached_deep), part, point, fade, scales_max, drawn.y, wisps);
        distances = shifted < distances.x ? float2(shifted, distances.x) : float2(distances.x, min(distances.y, shifted));
        settled = distances.x < settle;
    }
    // No surface read near enough to give any density.
    if (!settled && distances.x == FLOAT_MAX)
        return 0.0;
    float metres = bench.origin.w;
    float decay = smoothstep(0.55, 1.0, cached_rec.lifecycle());
    float softness = bench.bases.w * lerp(0.85, 2.8, decay) * metres;
    float age_first = sphere_towers[nearest.x].z;
    float age_second = count > 1 ? sphere_towers[nearest.y].z : age_first;
    float local_age = lerp(age_second, age_first, mixed);
    float local_keep = lerp(1.0, 0.24, smoothstep(0.28, 1.0, local_age));
    float extinction = min(cumulus_extinction((height - start) * metres, mixing * metres, profile, softness) * local_keep / bench.medium.x, 1.0);
    if (settled)
        return extinction;
    float edge = smooth_min(distances.x, distances.y, width).x;
    if (wisp_amp > 0.0)
        edge -= wisp_amp * lerp(wnoise.x, wnoise.y, saturate(0.5 - 0.5 * edge / wisps_move()));
    // scene.zig's `CumulusDensityFade`: each ends half a fade out.
    uint shaped = uint(bench.cumulus_density.x);
    float density = extinction * saturate(shaped == DENSITY_FADE_OUTSIDE ? 1.0 - 2.0 * edge / fade : 0.5 - edge / (edge > 0.0 || shaped == DENSITY_FADE_CENTRED ? fade : voxel));
    if (thinning <= 0.0)
        return density;
    // In from where the fade ends, the measured thinning: little deep in, fast near
    // the edge.
    float strength = lerp(edge_thinning(nearest.y, second, point.y), edge_thinning(nearest.x, first, point.y), mixed);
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
static const uint CUMULUS_RUN = 2;

// A group to a slot the frame fills, a thread to a run of `RUN` samples along y, read
// as a cumulus sky's where `CUMULUS` and as the union of the spheres' displaced
// surfaces otherwise.
// The threads first keep, of the spheres the brick's cells list, those that reach the
// brick; each then reads its samples' densities off those alone and adds them to the
// brick's mean, by which a brick whose samples all came out cloud, or all air, is
// marked as such and read no more.
void fill<let SIDE : uint, let RUN : uint, let CUMULUS : bool>(uint3 group, uint3 run_start, uint thread)
{
    static_assert(SIDE % RUN == 0, "runs split a brick's samples along y evenly");
    const uint threads = SIDE * SIDE * (SIDE / RUN);
    uint fresh = group.y * GROUP_ROW + group.x;
    if (fresh >= brick_cursor[6])
        return;
    uint slot = brick_fresh[fresh];
    uint index = brick_slots[slot];
    // A brick a sphere holds whole has its slot for the light alone.
    if ((brick_table_target[index] & BRICK_SOLID) != 0)
        return;
    uint cascade = brick_cascade(index);
    uint3 brick = brick_place(index);
    float edge = brick_edge(cascade);
    float voxel = edge / float(BRICK_VOXELS);
    float3 low = bricks.corners[cascade].xyz + float3(brick) * edge;
    if (thread == 0)
    {
        reaching_count = 0;
        wisping_count = 0;
        wisps_share_most = 0;
        brick_max_fade = asuint(voxel);
        density_sum = 0;
        faces_given = 0;
    }
    if (thread < LIST_LEVELS)
    {
        uint list = list_start(list_heads_target[list_cell(cascade, thread, brick >> thread)]);
        listed_first[thread] = list + 1;
        listed_count[thread] = list_spheres_target[list];
    }
    GroupMemoryBarrierWithGroupSync();
    float wisp_share_val = bench.cumulus_density.z;
    float wisp_thresh = (wisp_share_val > 0.0 && wisp_share_val < 1.0) ? sphere_wisp_threshold(wisp_share_val) : 0.0;
    float wisp_resolved = wisps_resolved(voxel, bench.wisps.y);
    // A point's wisps push as its nearest sphere's cloud's share at its height has them,
    // so in a cumulus brick no further than the most of the listed spheres' clouds' at
    // its bottom. Skipped completely in cascades where wisps do not resolve.
    if (CUMULUS && wisps_move() > 0.0 && wisp_resolved > 0.0)
    {
        float most = 0.0;
        uint level = 0;
        uint before = 0;
        uint prev_cloud = ~0u;
        for (uint listed = thread;; listed += threads)
        {
            while (level < LIST_LEVELS && listed - before >= listed_count[level])
                before += listed_count[level++];
            if (level == LIST_LEVELS)
                break;
            uint cloud = list_spheres_target[listed_first[level] + listed - before] / CLOUD_SPHERES_MAX;
            if (cloud != prev_cloud)
            {
                prev_cloud = cloud;
                most = max(most, wisp_share(low.y - cloud_profiles[cloud].x, cloud_records[cloud].shape.z));
            }
        }
        most = WaveActiveMax(most);
        if (WaveIsFirstLane())
            InterlockedMax(wisps_share_most, asuint(most));
        GroupMemoryBarrierWithGroupSync();
    }
    // The listed spheres are shared out among the threads, level after level.
    uint total_listed = listed_count[0] + listed_count[1] + listed_count[2] + listed_count[3];
    uint level = 0;
    uint before = 0;
    for (uint base = 0; base < total_listed; base += threads)
    {
        uint listed = base + thread;
        while (level < LIST_LEVELS && listed - before >= listed_count[level])
            before += listed_count[level++];
        bool hit = false;
        uint of_pool = 0;
        if (level < LIST_LEVELS)
        {
            of_pool = list_spheres_target[listed_first[level] + listed - before];
            float4 sphere = cloud_spheres[of_pool];
            float3 from = low - sphere.xyz;
            float pushed = CUMULUS ? wisps_move() * asfloat(wisps_share_most) : sphere_wisps_move(of_pool, sphere_parts[of_pool]);
            float2 band = wisped_band_of(sphere_bands[of_pool], pushed, billow_scales.wisps.xy, wisp_share_val, wisp_thresh, wisp_resolved);
            hit = length(clamp(float3(0.0), from, from + edge)) <= sphere_reach(sphere, band, edge);
        }
        uint hit_count = WaveActiveCountBits(hit);
        uint hit_prefix = WavePrefixCountBits(hit);
        uint wave_place = 0;
        if (WaveIsFirstLane() && hit_count > 0)
            InterlockedAdd(reaching_count, hit_count, wave_place);
        wave_place = WaveReadLaneFirst(wave_place);
        if (hit)
        {
            uint place = wave_place + hit_prefix;
            if (place < REACHING_MAX)
                reaching[place] = of_pool;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint reached = min(reaching_count, REACHING_MAX);
    float local_max_fade = voxel;
    bool any_own_wisp = false;
    for (uint base = 0; base < reached; base += threads)
    {
        uint k = base + thread;
        if (k < reached)
        {
            uint of_pool = reaching[k];
            float4 band_data = sphere_bands[of_pool];
            float own = (CUMULUS && wisp_resolved > 0.0) ? sphere_wisp_from_band(band_data, wisp_share_val, wisp_thresh) : 0.0;
            if (own > 0.0)
                any_own_wisp = true;
            float4 part = CUMULUS ? sphere_parts[of_pool] : float4(0.0);
            if (CUMULUS && part.w == SPHERE_BASE)
                local_max_fade = max(local_max_fade, sphere_fringe(part));
            if (k < REACHED_KEPT)
            {
                reached_spheres[k] = cloud_spheres[of_pool];
                reached_reaches[k] = float4(band_data.xy, band_data.y - part_reach(part), own);
            }
        }
    }
    if (CUMULUS)
    {
        if (WaveActiveAnyTrue(any_own_wisp) && WaveIsFirstLane())
            InterlockedOr(wisping_count, 1u);
        local_max_fade = WaveActiveMax(local_max_fade);
        if (WaveIsFirstLane() && local_max_fade > voxel)
            InterlockedMax(brick_max_fade, asuint(local_max_fade));
    }
    uint scales_max = brick_scales(cascade, low, edge);
    // A cumulus brick reads its far faces off the next bricks along them that the frame
    // fills with as many scales of billows: the same samples, worked out once.
    if (CUMULUS && thread > 0 && thread < 8)
    {
        uint3 offset = uint3(thread, thread >> 1, thread >> 2) & 1;
        if (face_given(cascade, brick + offset, scales_max))
            InterlockedOr(faces_given, 1u << thread);
    }
    GroupMemoryBarrierWithGroupSync();
    // Wave-level octant culling covering [4*ox..4*ox+4]^3 (both interior AND far-face
    // samples) + interior/empty classification for cumulus bricks.
    uint wave = thread / 32;
    uint lane = thread % 32;
    uint wave_count = reached;
    bool use_wave = false;
    bool wave_settled = false;
    bool wave_has_wisp = wisping_count != 0;
    if (CUMULUS && WaveGetLaneCount() == 32)
    {
        if (reached > 0)
        {
            uint3 sub_origin = 4 * uint3(wave & 1, wave >> 1 & 1, wave >> 2 & 1);
            float3 sub_low = low + float3(sub_origin) * voxel;
            // Extent = 4 * voxel so octant [4*ox .. 4*ox+4]^3 includes all far-face samples (coord == 8).
            float3 sub_extent = float3(4.0 * voxel);
            float brick_wisps_out = wisps_move() * wisp_resolved * asfloat(wisps_share_most) * billow_scales.wisps.y;
            float brick_wisps_in = wisps_move() * wisp_resolved * max(asfloat(wisps_share_most), wisping_count != 0 ? bench.cumulus_density.w : 0.0) * billow_scales.wisps.x;
            float max_fade = asfloat(brick_max_fade);
            float brick_worst_settle = min(-0.5 * max_fade, 0.5 * max_fade - bench.edges.x) + brick_wisps_in;
            float adv_reach = advection_reach();
            uint kept = 0;
            bool overflow = false;
            bool any_wisp = false;
            for (uint base = 0; base < reached; base += 32)
            {
                uint k = base + lane;
                bool active = k < reached;
                bool keep = false;
                bool settles = false;
                bool wisps_here = false;
                if (active)
                {
                    float4 sp = reached_sphere(k);
                    float2 band = reached_band(k);
                    float own = (wisp_resolved > 0.0) ? (k < REACHED_KEPT ? reached_reaches[k].w : sphere_wisp_from_band(sphere_bands[reaching[k]], wisp_share_val, wisp_thresh)) : 0.0;
                    float3 from = sub_low - sp.xyz;
                    float3 to = from + sub_extent;
                    float near_gap = length(clamp(float3(0.0), from, to)) - sp.w;
                    float own_out = wisps_move() * wisp_resolved * own * billow_scales.wisps.y;
                    float outer = band.y + max(brick_wisps_out, own_out) + adv_reach + voxel;
                    if (near_gap <= outer)
                    {
                        keep = true;
                        wisps_here = own > 0.0;
                        float far_gap = length(max(abs(from), abs(to))) - sp.w;
                        if (far_gap < band.x + brick_worst_settle && (bench.advection.x <= 0.0 || far_gap <= -bench.advection_edges.x))
                            settles = true;
                    }
                }
                if (WaveActiveAnyTrue(settles))
                    wave_settled = true;
                if (WaveActiveAnyTrue(wisps_here))
                    any_wisp = true;
                if (!overflow)
                {
                    uint mask = WaveActiveBallot(keep).x;
                    uint n_here = countbits(mask);
                    if (kept + n_here <= WAVE_LIST_MAX)
                    {
                        if (keep)
                        {
                            uint pos = kept + countbits(mask & ((1u << lane) - 1u));
                            wave_list[wave][pos] = k;
                        }
                        kept += n_here;
                    }
                    else
                        overflow = true;
                }
            }
            if (!overflow)
            {
                use_wave = true;
                wave_count = kept;
                wave_has_wisp = any_wisp;
            }
        }
        else
        {
            use_wave = true;
            wave_count = 0;
            wave_has_wisp = false;
        }
        if (lane == 0)
        {
            wave_counts[wave] = wave_count;
            wave_flags[wave] = (use_wave ? 1u : 0u) | (wave_settled ? 2u : 0u) | (wave_has_wisp ? 4u : 0u);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    uint weighed = 0;
    BaseDraws bases = { ~0u, 0.0, 0.0 };
    // The thread's run, then, in a cumulus brick, a sample of its far faces that the
    // next bricks do not give.
    for (uint run = 0; run <= RUN; run++)
    {
        uint3 sample = uint3(run_start.x, run_start.z * RUN + run, run_start.y);
        bool is_face = run == RUN;
        if (is_face)
        {
            if (!CUMULUS || thread >= FACE_SAMPLES)
                break;
            sample = face_sample(thread);
            if (((faces_given >> face_offset(sample)) & 1) != 0)
                break;
        }
        float3 point = low + float3(sample) * voxel;
        float density = 0.0;
        if (CUMULUS)
        {
            uint c_wave_idx = wave;
            uint c_count = wave_count;
            bool c_wave = use_wave;
            bool c_settled = wave_settled;
            bool c_wisp = wave_has_wisp;
            if (is_face)
            {
                if (WaveGetLaneCount() == 32)
                {
                    c_wave_idx = (sample.x >= 4 ? 1u : 0u) | (sample.y >= 4 ? 2u : 0u) | (sample.z >= 4 ? 4u : 0u);
                    uint wf = wave_flags[c_wave_idx];
                    c_wave = (wf & 1u) != 0;
                    c_count = c_wave ? wave_counts[c_wave_idx] : reached;
                    c_settled = (wf & 2u) != 0;
                    c_wisp = (wf & 4u) != 0;
                }
                else
                {
                    c_count = reached;
                    c_wave = false;
                    c_settled = false;
                    c_wisp = wisping_count != 0;
                }
            }
            if (c_count > 0)
            {
                float4 from = (!c_settled && bench.advection.x > 0.0) ? advected(point, c_count, c_wave_idx, c_wave, voxel, wisp_resolved) : float4(point, 1.0);
                density = from.w > 0.0 ? cumulus_density(from.xyz, point.y, c_count, c_wave_idx, c_wave, c_settled, c_wisp, voxel, scales_max, wisp_resolved, wisp_share_val, wisp_thresh, bases) : 0.0;
            }
        }
        else
            density = union_density(point, reached, voxel, scales_max);
        brick_voxels_target[slot_texel(slot) + sample] = sqrt(density);
        weighed += sample_weight(sample) * uint(density * float(DENSITY_STEPS) + 0.5);
    }
    InterlockedAdd(density_sum, weighed);
    GroupMemoryBarrierWithGroupSync();
    if (thread == 0)
    {
        if (reaching_count > REACHING_MAX)
            InterlockedMax(brick_cursor[2], reaching_count);
        brick_detail[slot] = scales_max | faces_given << DETAIL_FACES_SHIFT;
        // `fill_faces` adds the far faces the next bricks give.
        brick_means_target[slot] = asfloat(density_sum);
    }
}

// Where `brick_detail` keeps, from `fill` to `fill_faces`, the faces the next bricks give.
static const uint DETAIL_FACES_SHIFT = 8;
// A brick's samples on its far faces, edges and corner: those past its voxels.
static const uint FACE_SAMPLES = BRICK_SAMPLES * BRICK_SAMPLES * BRICK_SAMPLES - BRICK_VOXELS * BRICK_VOXELS * BRICK_VOXELS;

// The `n`-th of a brick's FACE_SAMPLES: the faces past x, y and z, then the edges past
// x and y, x and z, y and z, then the corner.
uint3 face_sample(uint n)
{
    const uint face = BRICK_VOXELS * BRICK_VOXELS;
    const uint far = BRICK_VOXELS;
    if (n < 3 * face)
    {
        uint2 across = uint2(n % BRICK_VOXELS, n / BRICK_VOXELS % BRICK_VOXELS);
        uint axis = n / face;
        return axis == 0 ? uint3(far, across) : axis == 1 ? uint3(across.x, far, across.y) : uint3(across, far);
    }
    uint along = (n - 3 * face) % BRICK_VOXELS;
    uint axis = (n - 3 * face) / BRICK_VOXELS;
    return axis == 0 ? uint3(far, far, along) : axis == 1 ? uint3(far, along, far) : axis == 2 ? uint3(along, far, far) : uint3(far);
}

// The bit of the offset to the brick whose near samples are the far sample `sample`.
uint face_offset(uint3 sample)
{
    uint3 past = uint3(sample == BRICK_VOXELS);
    return past.x | past.y << 1 | past.z << 2;
}

// The trapezoid rule's weight of a brick's sample: half along each axis it lies at an
// end of.
uint sample_weight(uint3 sample)
{
    uint3 weights = select(sample == 0 || sample == BRICK_VOXELS, uint3(1), uint3(2));
    return weights.x * weights.y * weights.z;
}

// Whether the brick at `brick` of `cascade` gives the samples it shares with the
// brick before it: the frame fills it, from the same spheres with the same
// `scales_max` scales of billows, so that its samples are those the brick before would
// read. A brick held whole has no samples; one that came into view is filled again
// though the frame does not make it, and is read as not given.
bool face_given(uint cascade, uint3 brick, uint scales_max)
{
    if (any(brick >= bricks.extent.xyz))
        return false;
    uint word = brick_table_target[brick_index(cascade, brick)];
    float edge = brick_edge(cascade);
    return (word >> BRICK_SLOT_SHIFT) != 0 && (word & BRICK_SOLID) == 0 && brick_made(cascade, int3(brick)) && brick_scales(cascade, bricks.corners[cascade].xyz + float3(brick) * edge, edge) == scales_max;
}

// A group to a slot the frame filled: its far samples the next bricks give, read off
// them now that they are filled, and with them its mean, by which a brick whose samples
// all came out cloud, or all air, is marked as such and read no more. A next brick
// that has given its slot up came out all air.
[shader("compute")]
[numthreads(BRICK_VOXELS * BRICK_VOXELS * BRICK_VOXELS / 2, 1, 1)]
void fill_faces(uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    uint fresh = group.y * GROUP_ROW + group.x;
    if (fresh >= brick_cursor[6])
        return;
    uint slot = brick_fresh[fresh];
    uint index = brick_slots[slot];
    if ((brick_table_target[index] & BRICK_SOLID) != 0)
        return;
    if (thread == 0)
        density_sum = asuint(brick_means_target[slot]);
    GroupMemoryBarrierWithGroupSync();
    uint detail = brick_detail[slot];
    if (thread < FACE_SAMPLES)
    {
        uint3 sample = face_sample(thread);
        uint bit = face_offset(sample);
        if (((detail >> (DETAIL_FACES_SHIFT + bit)) & 1) != 0)
        {
            uint3 offset = uint3(bit, bit >> 1, bit >> 2) & 1;
            uint word = brick_table_target[brick_index(brick_cascade(index), brick_place(index) + offset)];
            float root = (word >> BRICK_SLOT_SHIFT) != 0 ? brick_voxels_target[slot_texel((word >> BRICK_SLOT_SHIFT) - 1) + sample - BRICK_VOXELS * offset] : 0.0;
            brick_voxels_target[slot_texel(slot) + sample] = root;
            InterlockedAdd(density_sum, sample_weight(sample) * uint(root * root * float(DENSITY_STEPS) + 0.5));
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (thread == 0)
    {
        brick_detail[slot] = detail & ((1u << DETAIL_FACES_SHIFT) - 1);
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
[require(spvGroupNonUniform, spvGroupNonUniformBallot, spvGroupNonUniformArithmetic, spvGroupNonUniformVote)]
void fill_bricks(uint3 group: SV_GroupID, uint3 sample: SV_GroupThreadID, uint thread: SV_GroupIndex)
{
    fill<BRICK_SAMPLES, 1, false>(group, sample, thread);
}

[shader("compute")]
[numthreads(BRICK_VOXELS, BRICK_VOXELS, BRICK_VOXELS / CUMULUS_RUN)]
[require(spvGroupNonUniform, spvGroupNonUniformBallot, spvGroupNonUniformArithmetic, spvGroupNonUniformVote)]
void fill_cumulus_bricks(uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    // A wave to a block of the brick's samples as near a cube as it holds, so that its
    // threads read the same surfaces: 4 across, 4 deep and two runs of 2 up.
    uint wave = thread / 32;
    uint lane = thread % 32;
    uint3 block = 4 * uint3(wave & 1, wave >> 2 & 1, wave >> 1 & 1);
    uint3 run_start = uint3(block.x + (lane & 3), block.y + (lane >> 2 & 3), block.z / CUMULUS_RUN + (lane >> 4 & 1));
    fill<BRICK_VOXELS, CUMULUS_RUN, true>(group, run_start, thread);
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
    uint3 ext = bricks.extent.xyz;
    if (any(cell >= uint3(ext.x, ext.y, ext.z * bricks.size.y)))
        return;
    uint cascade = cell.z / ext.z;
    uint3 brick = uint3(cell.xy, cell.z % ext.z);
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
    uint3 ext = bricks.extent.xyz;
    uint cascade = bricks.lists.w;
    if (any(cell >= ext))
        return;
    float edge = brick_edge(cascade);
    float3 low = bricks.corners[cascade].xyz + float3(cell) * edge;
    if (!cascade_holds(cascade - 1, low + 0.5 * edge))
        return;
    uint3 texel = uint3(cell.xy, cascade * ext.z + cell.z);
    float2 own = brick_pyramid_target[texel];
    float2 sum = 0.0;
    for (uint part = 0; part < 8; part++)
    {
        float3 at = low + (float3(part & 1, (part >> 1) & 1, part >> 2) + 0.5) * 0.5 * edge;
        int3 finer = int3(floor((at - bricks.corners[cascade - 1].xyz) / brick_edge(cascade - 1)));
        bool held = all(finer >= 0 && finer < int3(ext));
        sum += held ? brick_pyramid_target[uint3(finer.xy, (cascade - 1) * ext.z + finer.z)] : own;
    }
    brick_pyramid_target[texel] = sum / 8.0;
}

// A thread to a cell of level `bricks.lists.w` of the pyramid, the cascades along z:
// the mean of the cells of the level before that it halves (8 while y halves, 4 once y is 1).
[shader("compute")]
[numthreads(4, 4, 4)]
void halve_pyramid(uint3 cell: SV_DispatchThreadID)
{
    uint3 ext = bricks.extent.xyz;
    uint level = bricks.lists.w;
    uint3 curr = max(ext >> level, 1u);
    uint3 prev = max(ext >> (level - 1), 1u);
    uint3 step = prev / curr;
    if (any(cell >= uint3(curr.x, curr.y, curr.z * bricks.size.y)))
        return;
    uint cascade = cell.z / curr.z;
    uint3 local = uint3(cell.xy, cell.z % curr.z);
    uint from = 2 * ext.x - (2 * ext.x >> (level - 1));
    uint to = 2 * ext.x - (2 * ext.x >> level);
    float2 sum = 0.0;
    for (uint dz = 0; dz < step.z; dz++)
        for (uint dy = 0; dy < step.y; dy++)
            for (uint dx = 0; dx < step.x; dx++)
            {
                uint3 at = local * step + uint3(dx, dy, dz);
                sum += brick_pyramid_target[uint3(from + at.x, at.y, cascade * ext.z + at.z)];
            }
    brick_pyramid_target[uint3(to + local.x, local.y, cascade * ext.z + local.z)] = sum / float(step.x * step.y * step.z);
}
