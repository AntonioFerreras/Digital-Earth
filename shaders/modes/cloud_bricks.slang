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
import clouds.sky_probes;
import clouds.sphere_billows;
import clouds.sphere_lists;
import clouds.sphere_pool;
import common.constants;
import common.rng;
import shared.bindings;
import shared.uniforms;

RWStructuredBuffer<uint> brick_table_target;
RWStructuredBuffer<uint> brick_groups_target;
RWStructuredBuffer<uint> brick_occ_target;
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
// The groups the frame's spheres mark (or carried over as GROUP_PENDING), in priority
// order, and their per-group unclaimed brick counts.
RWStructuredBuffer<uint> brick_marked_groups;
RWStructuredBuffer<uint> brick_pending_counts;
RWStructuredBuffer<uint> brick_claim_arguments;
// Compact list of live slots belonging to dirty cascades (for sun trace & sunlit_bricks).
RWStructuredBuffer<uint> brick_sun_slots;
// Multi-entry indirect dispatch arguments buffer (see IND_* offsets below).
RWStructuredBuffer<uint> brick_indirect;
[format("r8")]
RWTexture3D<float> brick_voxels_target;
// clouds/brick_map.slang's `brick_means` and `brick_pyramid`.
RWStructuredBuffer<float> brick_means_target;
[format("rg16f")]
RWTexture3D<float2> brick_pyramid_target;
RWStructuredBuffer<float> brick_bounds_target;

// Extended `brick_cursor` indices past the first 8 host-read Usage fields.
static const uint CURSOR_DIRTY_CASCADES = 8;
static const uint CURSOR_SUN_SLOTS = 9;
static const uint CURSOR_PENDING_TOTAL = 10;
static const uint CURSOR_CLAIMED_BRICKS = 11;
static const uint CURSOR_BUCKET_BASE = 12; // 16 buckets [12..27]
static const uint CURSOR_LAST_CASCADE_COUNT = 28;
static const uint CURSOR_PENDING_REMAINING = 29;
static const uint CURSOR_FRAME_SEQ = 30;
static const uint CURSOR_REVIEW_CASCADES = 31;
static const uint CURSOR_SHIFT_CASCADES = 32;
static const uint CURSOR_FILL_COST = 33;
static const uint CURSOR_PYRAMID_COVER_MASK = 34;
static const uint PENDING_BUCKETS_MAX = 16;

// Word offsets (each 3 uints = 12 bytes) inside `brick_indirect`.
static const uint IND_SCATTER_PENDING = 0;
static const uint IND_COUNT_PENDING = 3;
static const uint IND_CLEAR_LISTS = 6;
static const uint IND_SPHERE_LISTS = 9;
static const uint IND_PLACE_LISTS = 12;
static const uint IND_COLLECT_SUN_SLOTS = 15;
static const uint IND_SUN_SLOTS = 18;
static const uint IND_SUN_TRACE = 21;
static const uint IND_PYRAMID_BASE = 24; // up to BRICK_CASCADES_MAX (8) cascades (24..47)
static const uint IND_PYRAMID_COVER = 48; // up to BRICK_CASCADES_MAX (8) cascades (48..71)
static const uint IND_PYRAMID_HALVE_BASE = 72; // up to 8 levels (72..95)
static const uint IND_COLLECT_PENDING = 96;
static const uint IND_DRAIN_FILL = 99;
static const uint IND_SUN_TRACE_FAR = 102;
static const uint IND_SKY_PROBES = 105;

// Build flags packed into `asuint(bricks.edge.w)`.
static const uint BUILD_FLAG_FORCE_LISTS = 1u << 0;
static const uint BUILD_FLAG_ANY_MADE = 1u << 1;

// The groups of a kernel a group to a sphere or to a slot lie in rows of this many, as
// a dispatch holds 65,535 along an axis at most.
static const uint GROUP_ROW = 1u << 10;
// The alligator cells a period of the wisps' high frequency holds at its coarsest.
static const float WISP_HIGH_CELLS = 8.0;

void write_item_groups(RWStructuredBuffer<uint> buf, uint offset, uint count)
{
    buf[offset + 0] = min(count, GROUP_ROW);
    buf[offset + 1] = (count + GROUP_ROW - 1) / GROUP_ROW;
    buf[offset + 2] = 1;
}

void write_thread_groups(RWStructuredBuffer<uint> buf, uint offset, uint count)
{
    if (count == 0)
    {
        buf[offset + 0] = 0;
        buf[offset + 1] = 0;
        buf[offset + 2] = 1;
        return;
    }
    uint row = min(count, THREAD_ROW);
    buf[offset + 0] = (row + 63u) / 64u;
    buf[offset + 1] = (count + THREAD_ROW - 1u) / THREAD_ROW;
    buf[offset + 2] = 1;
}

void write_grid_groups(RWStructuredBuffer<uint> buf, uint offset, uint3 groups)
{
    buf[offset + 0] = groups.x;
    buf[offset + 1] = groups.y;
    buf[offset + 2] = groups.z;
}

uint pending_bucket(uint cascade, uint3 group)
{
    uint last = bricks.size.y - 1;
    if (cascade == last)
        return 0;
    // Coarse-first ordering (c5 -> c4 -> ... -> c0), in-frustum before off-screen within
    // each cascade, so coarser fallback cascades always finish before finer ones.
    float group_edge = brick_edge(cascade) * float(GROUP_BRICKS);
    float3 low = bricks.corners[cascade].xyz + float3(group) * group_edge;
    bool seen = brick_seen(low, group_edge);
    uint rev = (last - 1u) - cascade;
    return 1u + 2u * rev + (seen ? 0u : 1u);
}

// How much of the wisps' noise of period `period` voxels of `voxel` hold: a high
// cell's from half its size, none from the whole.
float wisps_resolved(float voxel, float period)
{
    return saturate(2.0 - 2.0 * voxel * WISP_HIGH_CELLS / period);
}
// A sphere's bricks are shared out among this many threads: one alone runs long over
// the thousands a sphere near the camera reaches.

// Sentinel in `bricks.refresh.z` meaning periodic slab refresh is deferred this frame
// (only bricks exposed by a cascade shift are rebuilt). Otherwise `refresh.z` packs
// `(target_cascade << 16) | (x_tile << 8) | target_slab` and `refresh.w` packs
// `(x_tiles << 8) | z_slabs`, so a periodic sweep touches one budget-sized tile at a time.
static const uint SLAB_DEFERRED = 0xffffffffu;

bool slab_active(uint cascade)
{
    return bricks.refresh.z != SLAB_DEFERRED && (bricks.refresh.z >> 16) == cascade;
}

uint2 cascade_slab(uint cascade)
{
    uint count = min(max(bricks.refresh.w & 0xffu, 1u), bricks.extent.z / GROUP_BRICKS);
    return uint2((bricks.refresh.z & 0xffu) & (count - 1), count);
}

uint2 slab_x_bounds()
{
    uint x_tiles = max(bricks.refresh.w >> 8, 1u);
    uint x_tile = (bricks.refresh.z >> 8) & 0xffu;
    uint tile_w = bricks.extent.x / x_tiles;
    return uint2(x_tile * tile_w, (x_tile + 1u) * tile_w);
}

// Whether the frame makes the brick at `brick` of `cascade` anew: every brick of a
// cascade it makes whole, those its box moved onto, and those of the frame's slab
// (`bricks.refresh`).
bool brick_made(uint cascade, int3 brick)
{
    int4 shift = bricks.shifts[cascade];
    int3 before = brick + shift.xyz;
    if (shift.w != 0 || any(before < 0 || before >= int3(bricks.extent.xyz)))
        return true;
    if (!slab_active(cascade))
        return false;
    uint2 xb = slab_x_bounds();
    if (uint(brick.x) < xb.x || uint(brick.x) >= xb.y)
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
    if (!slab_active(cascade))
        return int2(0, int(bricks.extent.z) + int(GROUP_BRICKS));
    int along = int(round(bricks.corners[cascade].z / brick_edge(cascade)));
    int2 slab = int2(cascade_slab(cascade));
    int along_g = (along & int(bricks.extent.z - 1)) / int(GROUP_BRICKS);
    int group = (slab.x - along_g) & (slab.y - 1);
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

// Resets per-frame cursors and updates per-cascade occupied row bounds & dirty/shift
// masks before `release_bricks` / `clear_*` run.
[shader("compute")]
[numthreads(1, 1, 1)]
void begin_bricks()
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
    uint dirty = asuint(bricks.edge.y);
    uint shifted = 0;
    int3 ext = int3(bricks.extent.xyz);
    for (uint c = 0; c < bricks.size.y; c++)
    {
        int4 sh = bricks.shifts[c];
        if (sh.w != 0)
        {
            brick_rows_target[2 * c] = bricks.extent.y;
            brick_rows_target[2 * c + 1] = 0;
            dirty |= 1u << c;
        }
        else if (any(sh.xyz != 0))
        {
            int2 rows = clamp(int2(brick_rows_target[2 * c], brick_rows_target[2 * c + 1]) - sh.y, 0, ext.y);
            brick_rows_target[2 * c] = rows.x < rows.y ? uint(rows.x) : bricks.extent.y;
            brick_rows_target[2 * c + 1] = rows.x < rows.y ? uint(rows.y) : 0;
            shifted |= 1u << c;
        }
    }
    brick_cursor[CURSOR_DIRTY_CASCADES] = dirty;
    brick_cursor[CURSOR_REVIEW_CASCADES] = 0;
    brick_cursor[CURSOR_SHIFT_CASCADES] = shifted;
    brick_cursor[CURSOR_FILL_COST] = 0;
    brick_cursor[CURSOR_PYRAMID_COVER_MASK] = 0;
    brick_cursor[CURSOR_SUN_SLOTS] = 0;
    brick_cursor[CURSOR_PENDING_TOTAL] = 0;
    brick_cursor[CURSOR_CLAIMED_BRICKS] = 0;
    for (uint b = 0; b < PENDING_BUCKETS_MAX; b++)
        brick_cursor[CURSOR_BUCKET_BASE + b] = 0;
    brick_cursor[CURSOR_LAST_CASCADE_COUNT] = 0;
    list_spheres_target[0] = 0;
}

// A thread to a slot of the pool. With toroidal addressing, `bricks.origins` has already
// advanced to the new frame's origin so `brick_place(index)` returns the brick's new
// box-local coordinate: evicted bricks wrap directly onto the newly exposed strip where
// `brick_made` is true, and surviving bricks keep their exact toroidal `brick_slots[slot]`.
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
    int3 brick = int3(brick_place(index));
    if (brick_made(cascade, brick))
    {
        give_up(slot);
        int4 sh = bricks.shifts[cascade];
        if (sh.w != 0 || all(sh.xyz == 0))
            InterlockedOr(brick_cursor[CURSOR_DIRTY_CASCADES], 1u << cascade);
    }
}

// Clears all bricks and groups of a single whole-rebuilt cascade (`bricks.lists.w`).
[shader("compute")]
[numthreads(64, 1, 1)]
void clear_cascade(uint3 thread: SV_DispatchThreadID)
{
    uint at = thread_index(thread);
    uint cascade = bricks.lists.w;
    uint cascade_bricks = cascade_bricks_count();
    if (at < cascade_bricks)
        brick_table_target[cascade * cascade_bricks + at] = 0;
    uint3 g = bricks.extent.xyz / GROUP_BRICKS;
    uint cascade_groups = g.x * g.y * g.z;
    if (at < cascade_groups)
        brick_groups_target[cascade * cascade_groups + at] = 0;
    if (at < cascade_groups * 16u)
        brick_occ_target[cascade * cascade_groups * 16u + at] = 0;
}

// Clears only the newly exposed toroidal strip of a shifted cascade (`bricks.lists.w`),
// avoiding a full-cascade copy or scan.
[shader("compute")]
[numthreads(64, 1, 1)]
void clear_strip(uint3 thread: SV_DispatchThreadID)
{
    uint at = thread_index(thread);
    uint cascade = bricks.lists.w;
    int3 ext = int3(bricks.extent.xyz);
    int3 sh = bricks.shifts[cascade].xyz;
    int3 lo = int3(0);
    int3 hi = ext;
    if (sh.x > 0)
        lo.x = max(ext.x - sh.x, 0);
    else if (sh.x < 0)
        hi.x = min(-sh.x, ext.x);
    else if (sh.y > 0)
        lo.y = max(ext.y - sh.y, 0);
    else if (sh.y < 0)
        hi.y = min(-sh.y, ext.y);
    else if (sh.z > 0)
        lo.z = max(ext.z - sh.z, 0);
    else if (sh.z < 0)
        hi.z = min(-sh.z, ext.z);
    uint3 span = uint3(max(hi - lo, 0));
    uint total = span.x * span.y * span.z;
    if (at >= total)
        return;
    uint3 local = uint3(lo) + uint3(at % span.x, (at / span.x) % span.y, at / (span.x * span.y));
    brick_table_target[brick_index(cascade, local)] = 0;
    if (all((local % GROUP_BRICKS) == 0))
    {
        uint gi = group_index(cascade, local / GROUP_BRICKS);
        brick_groups_target[gi] = 0;
        for (uint w = 0; w < 16u; w++)
            brick_occ_target[(gi << 4) + w] = 0;
    }
}

// Clears only the active periodic slab tile of `cascade = bricks.lists.w`.
[shader("compute")]
[numthreads(64, 1, 1)]
void clear_slab(uint3 thread: SV_DispatchThreadID)
{
    uint at = thread_index(thread);
    uint cascade = bricks.lists.w;
    uint2 xb = slab_x_bounds();
    uint2 slab = cascade_slab(cascade);
    uint nx = xb.y - xb.x;
    uint ny = bricks.extent.y;
    uint nz = bricks.extent.z / slab.y;
    uint total = nx * ny * nz;
    if (at >= total)
        return;
    uint ix = at % nx;
    uint iy = (at / nx) % ny;
    uint iz = at / (nx * ny);
    uint z = uint(made_row(made_rows(cascade), int(iz)));
    uint3 local = uint3(xb.x + ix, iy, z);
    brick_table_target[brick_index(cascade, local)] = 0;
    if (all((local % GROUP_BRICKS) == 0))
    {
        uint gi = group_index(cascade, local / GROUP_BRICKS);
        brick_groups_target[gi] = 0;
        for (uint w = 0; w < 16u; w++)
            brick_occ_target[(gi << 4) + w] = 0;
    }
}

// Clears `list_heads_target` only on frames that actually fill bricks or require sphere lists.
[shader("compute")]
[numthreads(64, 1, 1)]
void clear_lists(uint3 thread: SV_DispatchThreadID)
{
    uint index = thread_index(thread);
    if (index < list_cells())
        list_heads_target[index] = 0;
}

// Prepares indirect dispatch args for `place_lists` from the exact listed cell count.
[shader("compute")]
[numthreads(1, 1, 1)]
void prepare_place_lists()
{
    write_thread_groups(brick_indirect, IND_PLACE_LISTS, min(brick_cursor[3], bricks.lists.y));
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

float ribbon_carry(float voxel)
{
    return ribbon_warp() * saturate(bench.wisps_fine.w / voxel - 1.0);
}

// Project both elliptical end caps onto the grid axes. Their convex hull
// bounds every interpolated cross-section, including the rounded joins.
float4 ribbon_bounds(uint index, float4 band, float filter, out float3 lo, out float3 hi)
{
    float3 axis = sphere_parts[index].xyz;
    float4 side = sphere_towers[index];
    float2 w = unpack_ribbon_pair(band.w);
    float2 h = unpack_ribbon_pair(side.w);
    float3 s = side.xyz * side.xyz;
    float3 a = RIBBON_SKIRT * sqrt(max(0.0, lerp(h.x * h.x, w.x * w.x, s)));
    float3 b = RIBBON_SKIRT * sqrt(max(0.0, lerp(h.y * h.y, w.y * w.y, s)));
    float voxel = 2.0 * filter;
    float pad = filter + ribbon_carry(voxel);
    lo = min(-axis - a, axis - b) - pad;
    hi = max(-axis + a, axis + b) + pad;
    // Also reject corners of the AABB outside the thin, tilted slab.
    float3 n = cross(axis, side.xyz);
    n *= rsqrt(max(dot(n, n), 1e-9));
    float half_brick = filter * float(BRICK_VOXELS);
    return float4(n, RIBBON_SKIRT * max(h.x, h.y) + pad + half_brick * dot(abs(n), float3(1.0)));
}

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
        float3 box_lo = -reach, box_hi = reach;
        if (band_data.z == WISP_SCORE_RIBBON && !keep_full_wisps)
            ribbon_bounds(index, band_data, FADE_HALF * edge_c, box_lo, box_hi);
        int3 low = max(int3(floor((centre + box_lo) / edge)), 0);
        int3 high = min(int3(floor((centre + box_hi) / edge)) + 1, int3(bricks.extent.xyz >> level));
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
    float4 slab;

    __init(float4 sphere, float2 band, float3 box_lo, float3 box_hi, float4 plane, uint cascade, int3 covered_low, int3 covered_high)
    {
        int3 ext = int3(bricks.extent.xyz);
        float edge = brick_edge(cascade);
        slab = plane;
        outer = sphere_reach(sphere, band, edge);
        // None but cloud lies within `inner` of the sphere's centre.
        inner = sphere.w + band.x - FADE_HALF * edge;
        float3 corner = bricks.corners[cascade].xyz;
        centre = sphere.xyz - corner;
        low = max(int3(floor((centre + box_lo) / edge)), 0);
        int3 high = min(int3(floor((centre + box_hi) / edge)) + 1, ext);
        int4 shift = bricks.shifts[cascade];
        bool idle = !slab_active(cascade) && shift.w == 0 && all(shift.xyz == 0);
        if (slab_active(cascade) && shift.w == 0 && all(shift.xyz == 0))
        {
            uint2 xb = slab_x_bounds();
            low.x = max(low.x, int(xb.x));
            high.x = min(high.x, int(xb.y));
        }
        extent = high.xy - low.xy;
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
        box.slab = WaveReadLaneAt(slab, lane);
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
            if (abs(dot(slab.xyz, from + 0.5 * edge)) > slab.w || length(clamp(float3(0.0), from, to)) > outer)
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

// Tight world-space AABB covering all bricks made this frame in `cascade`.
void made_strip_bounds(uint cascade, out float3 strip_lo, out float3 strip_hi)
{
    float edge = brick_edge(cascade);
    float3 corner = bricks.corners[cascade].xyz;
    int3 ext = int3(bricks.extent.xyz);
    strip_lo = corner;
    strip_hi = corner + edge * float3(ext);
    int4 sh = bricks.shifts[cascade];
    if (sh.w != 0)
        return;
    if (sh.x != 0 && sh.y == 0 && sh.z == 0)
    {
        if (sh.x > 0)
            strip_lo.x = corner.x + float(max(ext.x - sh.x, 0)) * edge;
        else
            strip_hi.x = corner.x + float(min(-sh.x, ext.x)) * edge;
    }
    else if (sh.y != 0 && sh.x == 0 && sh.z == 0)
    {
        if (sh.y > 0)
            strip_lo.y = corner.y + float(max(ext.y - sh.y, 0)) * edge;
        else
            strip_hi.y = corner.y + float(min(-sh.y, ext.y)) * edge;
    }
    else if (sh.z != 0 && sh.x == 0 && sh.y == 0)
    {
        if (sh.z > 0)
            strip_lo.z = corner.z + float(max(ext.z - sh.z, 0)) * edge;
        else
            strip_hi.z = corner.z + float(min(-sh.z, ext.z)) * edge;
    }
    else if (all(sh.xyz == 0) && slab_active(cascade))
    {
        uint2 xb = slab_x_bounds();
        strip_lo.x = corner.x + float(xb.x) * edge;
        strip_hi.x = corner.x + float(xb.y) * edge;
    }
}

// The distant grid is its own spatial index. Mark the lobes directly so
// they never allocate sphere lists or consume the ribbon index bits.
float3 distant_extent(float4 lobe, float voxel)
{
    return float3(lobe.z, 0.56 * lobe.w, lobe.z) * 1.18 + voxel;
}

float3 distant_centre(float4 lobe, float base)
{
    return float3(lobe.x, base + 0.44 * lobe.w, lobe.y);
}

void mark_distant(uint tile)
{
    uint start = tile * DISTANT_STRIDE;
    float4 header = distant_mounds[start];
    if (header.z == 0.0)
        return;
    for (uint c = 0; c < bricks.size.y; c++)
    {
        int4 sh = bricks.shifts[c];
        if (all(sh == 0) && !slab_active(c))
            continue;
        float edge = brick_edge(c);
        int3 low, high;
        left_out(c, low, high);
        int2 rows = int2(int(bricks.extent.y), 0);
        for (uint k = 0; k < uint(header.z); k++)
        {
            float4 lobe = distant_mounds[start + 1 + k];
            float3 half_box = distant_extent(lobe, edge / float(BRICK_VOXELS));
            float4 sphere = float4(distant_centre(lobe, header.x), length(half_box));
            SphereBox box = SphereBox(sphere, 0.0, -half_box, half_box, 0.0, c, low, high);
            box.mark(c, 0, 1, low, high, rows);
        }
        if (rows.x < rows.y)
        {
            InterlockedMin(brick_rows_target[2 * c], uint(rows.x));
            InterlockedMax(brick_rows_target[2 * c + 1], uint(rows.y));
        }
    }
}

// Marks the bricks of the sphere at `index` of the pool in every cascade that it
// reaches, that the frame makes and that are not `left_out`, a thread to a sphere:
// most reach none, and few reach many, whose boxes the wave shares out. Each cascade's
// rows are the wave's together, which one lane widens the cascade's by.
void sphere_bricks(uint index)
{
    uint made_mask = 0;
    for (uint c = 0; c < bricks.size.y; c++)
    {
        int4 sh = bricks.shifts[c];
        if (sh.w != 0 || any(sh.xyz != 0) || slab_active(c))
            made_mask |= (1u << c);
    }
    if (made_mask == 0)
        return;

    uint c_first, c_end;
    bool grown = sphere_brick_cascades(index, bricks.size.y, c_first, c_end);
    uint range_mask = grown ? (((1u << c_end) - 1u) & ~((1u << c_first) - 1u)) : 0u;
    uint active_mask = made_mask & range_mask;

    // Cull the cloud's bounding sphere against each active cascade's newly-exposed strip
    // before touching per-sphere bands, parts, or wisp displacement.
    if (active_mask != 0)
    {
        float4 cbox = cloud_boxes[index / CLOUD_SPHERES_MAX];
        float extra_reach = max(cbox.w, 20.0) + bench.wisps.x + bench.advection.x + bench.advection_edges.y;
        uint hit_mask = 0;
        for (uint m = active_mask; m != 0; m &= m - 1)
        {
            uint c = firstbitlow(m);
            float3 strip_lo, strip_hi;
            made_strip_bounds(c, strip_lo, strip_hi);
            float pad = cbox.w + extra_reach + 4.0 * brick_edge(c);
            float3 closest = clamp(cbox.xyz, strip_lo, strip_hi);
            float3 d = cbox.xyz - closest;
            if (dot(d, d) <= pad * pad)
                hit_mask |= (1u << c);
        }
        active_mask = hit_mask;
    }
    if (WaveActiveAllTrue(active_mask == 0))
        return;

    bool any_active = active_mask != 0;
    float4 sphere = any_active ? cloud_spheres[index] : float4(0.0);
    float4 band_data = any_active ? sphere_bands[index] : float4(0.0);
    float pushed = any_active ? sphere_wisps_move(index, sphere_parts[index]) : 0.0;
    float wisp_share_val = bench.cumulus_density.z;
    float wisp_thresh = (wisp_share_val > 0.0 && wisp_share_val < 1.0) ? sphere_wisp_threshold(wisp_share_val) : 0.0;
    for (uint m = made_mask; m != 0; m &= m - 1)
    {
        uint cascade = firstbitlow(m);
        bool active = ((active_mask >> cascade) & 1u) != 0;
        if (WaveActiveAllTrue(!active))
            continue;
        float resolved = wisps_resolved(brick_edge(cascade) / float(BRICK_VOXELS), bench.wisps.y);
        float2 band = active ? wisped_band_of(band_data, pushed, billow_scales.wisps.xy, wisp_share_val, wisp_thresh, resolved) : float2(0.0);
        int3 covered_low;
        int3 covered_high;
        left_out(cascade, covered_low, covered_high);
        float3 box_hi = sphere_reach(sphere, band, brick_edge(cascade));
        float3 box_lo = -box_hi;
        float4 plane = 0.0;
        if (band_data.z == WISP_SCORE_RIBBON)
            plane = ribbon_bounds(index, band_data, FADE_HALF * brick_edge(cascade), box_lo, box_hi);
        SphereBox box = SphereBox(sphere, band, box_lo, box_hi, plane, cascade, covered_low, covered_high);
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
// a sphere holds it whole where `solid` and may cross it otherwise. Marks the group as
// GROUP_PENDING so `collect_pending_groups` schedules it under the per-frame budget.
void mark_brick(uint index, uint group, bool solid)
{
    InterlockedOr(brick_table_target[index], solid ? BRICK_SOLID : BRICK_SURFACE);
    if ((brick_groups_target[group] & GROUP_PENDING) != 0)
        return;
    InterlockedOr(brick_groups_target[group], GROUP_PENDING);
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
[require(spvGroupNonUniform, spvGroupNonUniformVote, spvGroupNonUniformArithmetic, spvGroupNonUniformBallot, spvGroupNonUniformShuffle)]
void mark_bricks(uint3 thread: SV_DispatchThreadID)
{
    uint index = thread_index(thread);
    uint first = asuint(bricks.edge.z);
    if (index < first)
        sphere_bricks(index);
    else if (index - first < uint(pool.drift.w * pool.drift.w))
        mark_distant(index - first);
}

// Scans all 8x8x8 brick groups (14,336 total across 7 cascades): clears GROUP_THIS_FRAME
// from the prior frame and counts GROUP_PENDING groups into priority buckets.
[shader("compute")]
[numthreads(64, 1, 1)]
void collect_pending_groups(uint3 thread: SV_DispatchThreadID)
{
    uint at = thread_index(thread);
    uint3 g = bricks.extent.xyz / GROUP_BRICKS;
    uint cascade_groups = g.x * g.y * g.z;
    if (at >= bricks.size.y * cascade_groups)
        return;
    uint word = brick_groups_target[at];
    if ((word & GROUP_THIS_FRAME) != 0)
    {
        word &= ~GROUP_THIS_FRAME;
        brick_groups_target[at] = word;
    }
    if ((word & GROUP_PENDING) == 0)
        return;
    uint cascade = at / cascade_groups;
    uint3 group = group_place(at);
    uint bucket = pending_bucket(cascade, group);
    InterlockedAdd(brick_cursor[CURSOR_BUCKET_BASE + bucket], 1);
    InterlockedAdd(brick_cursor[CURSOR_PENDING_TOTAL], 1);
}

// Prefix sums priority buckets and sets indirect args for `scatter_pending_groups` and
// `count_pending_bricks`.
[shader("compute")]
[numthreads(1, 1, 1)]
void prefix_pending_groups()
{
    uint total = brick_cursor[CURSOR_PENDING_TOTAL];
    uint3 g = bricks.extent.xyz / GROUP_BRICKS;
    uint total_groups = bricks.size.y * g.x * g.y * g.z;
    brick_cursor[CURSOR_LAST_CASCADE_COUNT] = brick_cursor[CURSOR_BUCKET_BASE];
    uint sum = 0;
    for (uint b = 0; b < PENDING_BUCKETS_MAX; b++)
    {
        uint c = brick_cursor[CURSOR_BUCKET_BASE + b];
        brick_cursor[CURSOR_BUCKET_BASE + b] = sum;
        sum += c;
    }
    write_thread_groups(brick_indirect, IND_SCATTER_PENDING, total > 0 ? total_groups : 0);
    write_item_groups(brick_indirect, IND_COUNT_PENDING, total);
}

// Scatters all GROUP_PENDING group indices into `brick_marked_groups` in strict priority order.
[shader("compute")]
[numthreads(64, 1, 1)]
void scatter_pending_groups(uint3 thread: SV_DispatchThreadID)
{
    uint at = thread_index(thread);
    uint3 g = bricks.extent.xyz / GROUP_BRICKS;
    uint cascade_groups = g.x * g.y * g.z;
    if (at >= bricks.size.y * cascade_groups)
        return;
    if ((brick_groups_target[at] & GROUP_PENDING) == 0)
        return;
    uint cascade = at / cascade_groups;
    uint3 group = group_place(at);
    uint bucket = pending_bucket(cascade, group);
    uint pos;
    InterlockedAdd(brick_cursor[CURSOR_BUCKET_BASE + bucket], 1, pos);
    brick_marked_groups[pos] = at;
}

// Relative fill-time weight of a brick (1 = cheap off-screen/far brick, 3 = full-detail
// in-frustum close brick) so per-frame fill time stays flat across near and far cascades.
uint brick_fill_weight(uint cascade, bool seen)
{
    if (!seen || cascade >= 5)
        return 1u;
    return cascade <= 2 ? 3u : 2u;
}

static groupshared uint pending_group_bricks;

// One workgroup per pending group: counts cost-weighted bricks inside it that will claim voxel slots.
[shader("compute")]
[numthreads(CLAIM_THREADS, 1, 1)]
[require(spvGroupNonUniform, spvGroupNonUniformArithmetic, spvGroupNonUniformBallot)]
void count_pending_bricks(uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    uint listed = group.y * GROUP_ROW + group.x;
    if (listed >= brick_cursor[CURSOR_PENDING_TOTAL])
        return;
    if (thread == 0)
        pending_group_bricks = 0;
    GroupMemoryBarrierWithGroupSync();
    uint at = brick_marked_groups[listed];
    uint3 g = bricks.extent.xyz / GROUP_BRICKS;
    uint cascade_groups = g.x * g.y * g.z;
    uint cascade = at / cascade_groups;
    uint3 gcoord = group_place(at);
    uint3 first = GROUP_BRICKS * gcoord;
    uint local_count = 0;
    for (uint k = thread; k < GROUP_BRICKS * GROUP_BRICKS * GROUP_BRICKS; k += CLAIM_THREADS)
    {
        uint index = brick_index(cascade, first + uint3(k % GROUP_BRICKS, k / GROUP_BRICKS % GROUP_BRICKS, k / (GROUP_BRICKS * GROUP_BRICKS)));
        uint word = brick_table_target[index];
        bool marked = (word & (BRICK_SURFACE | BRICK_SOLID)) != 0;
        bool solid = (word & BRICK_SOLID) != 0 && (bench.options.z & (CLOUD_BENCH_SPHERE_LIGHT | CLOUD_BENCH_VIEW_NETWORK)) == 0;
        if (marked && !solid && (word & BRICK_CLAIMED) == 0)
            local_count++;
    }
    uint wave_sum = WaveActiveSum(local_count);
    if (WaveIsFirstLane() && wave_sum > 0)
        InterlockedAdd(pending_group_bricks, wave_sum);
    GroupMemoryBarrierWithGroupSync();
    if (thread == 0)
    {
        float g_edge = brick_edge(cascade) * float(GROUP_BRICKS);
        bool seen = brick_seen(bricks.corners[cascade].xyz + float3(gcoord) * g_edge, g_edge);
        // Pack exact raw brick count in upper 16 bits (<= 512) and cost weight in lower 16 bits.
        brick_pending_counts[listed] = (pending_group_bricks << 16) | (pending_group_bricks * brick_fill_weight(cascade, seen));
    }
}

// Accepts priority-ordered pending groups up to both the remaining voxel pool capacity
// and the cost-weighted per-frame brick budget (always accepting outermost cascade groups
// while pool slots allow, and at least one group when any fit).
[shader("compute")]
[numthreads(1, 1, 1)]
void count_claims()
{
    uint total = brick_cursor[CURSOR_PENDING_TOTAL];
    uint budget = bricks.extent.w;
    uint cost_budget = (budget * 3u) / 2u;
    uint handed = min(brick_cursor[0], bricks.size.z);
    uint avail_slots = (bricks.size.z - handed) + brick_cursor[4];
    uint accepted = 0;
    uint cost_sum = 0;
    uint raw_sum = 0;
    if (total > 0)
    {
        uint last_count = brick_cursor[CURSOR_LAST_CASCADE_COUNT];
        for (uint i = 0; i < total; i++)
        {
            uint packed = brick_pending_counts[i];
            uint raw = packed >> 16;
            uint cost = packed & 0xffffu;
            if (raw_sum + raw > avail_slots)
                break;
            if (budget > 0 && i >= last_count && accepted > 0 && cost_sum + cost > cost_budget)
                break;
            raw_sum += raw;
            cost_sum += cost;
            accepted = i + 1;
        }
    }
    brick_cursor[7] = accepted;
    brick_cursor[CURSOR_FILL_COST] = cost_sum;
    brick_cursor[CURSOR_PENDING_REMAINING] = total - accepted;
    brick_cursor[CURSOR_FRAME_SEQ] = asuint(bricks.edge.w) >> 4;
    write_groups(brick_claim_arguments, accepted);
}

// A group to each accepted pending group, a thread to every CLAIM_THREADS-th of its
// bricks: claims voxel slots and transitions the group from GROUP_PENDING to
// GROUP_OCCUPIED | GROUP_THIS_FRAME.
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
    uint3 first = GROUP_BRICKS * group_place(at);
    if (thread == 0)
    {
        brick_groups_target[at] = GROUP_OCCUPIED | GROUP_THIS_FRAME;
        InterlockedOr(brick_cursor[CURSOR_REVIEW_CASCADES], 1u << cascade);
    }
    for (uint k = thread; k < GROUP_BRICKS * GROUP_BRICKS * GROUP_BRICKS; k += CLAIM_THREADS)
    {
        uint3 b_local = first + uint3(k % GROUP_BRICKS, k / GROUP_BRICKS % GROUP_BRICKS, k / (GROUP_BRICKS * GROUP_BRICKS));
        uint index = brick_index(cascade, b_local);
        uint word = brick_table_target[index];
        bool marked = (word & (BRICK_SURFACE | BRICK_SOLID)) != 0;
        bool solid = (word & BRICK_SOLID) != 0 && (bench.options.z & (CLOUD_BENCH_SPHERE_LIGHT | CLOUD_BENCH_VIEW_NETWORK)) == 0;
        bool wants = marked && !solid && (word & BRICK_CLAIMED) == 0;
        // With the pool full the brick shows as air.
        uint slot;
        bool taken = take_slots(wants, slot);
        if (wants && taken)
            brick_table_target[index] = word | BRICK_CLAIMED | ((slot + 1) << BRICK_SLOT_SHIFT);
        if (WaveGetLaneCount() == 32)
        {
            uint occ_mask = WaveActiveBallot((wants && taken) || solid).x;
            if (WaveIsFirstLane() && occ_mask != 0)
                InterlockedOr(brick_occ_target[(at << 4) + ((k >> 5) & 15u)], occ_mask);
        }
        else if ((wants && taken) || solid)
            InterlockedOr(brick_occ_target[brick_occ_word(cascade, b_local)], 1u << brick_occ_bit(b_local));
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

// Records the claimed brick count before `review_bricks` appends detail upgrades.
[shader("compute")]
[numthreads(1, 1, 1)]
void prepare_review()
{
    brick_cursor[CURSOR_CLAIMED_BRICKS] = brick_cursor[6];
}

// How many scales of billows the fill reads at the brick of `cascade` at `low`, of
// edge `edge`: all where a ray from the camera may read the brick, which it may only
// in view and outside the cascade before, which holds what is there. What else reads a
// brick, the light, the finer scales barely change.
uint brick_scales(uint cascade, float3 low, float edge)
{
    if (!brick_seen(low, edge))
        return bench.detail.x;
    float3 inner = cascade > 0 ? bricks.corners[cascade - 1].xyz : 0.0;
    bool covered = cascade > 0 && all(low >= inner && low + edge <= inner + brick_edge(cascade - 1) * float3(bricks.extent.xyz));
    return covered ? min(BILLOWS_MAX, max(bench.detail.x, 3u)) : BILLOWS_MAX;
}

// A thread to a slot of the pool: a brick the frame keeps that was filled with fewer
// scales of billows than it is now to be read with is filled again in its slot,
// atomically bounded to the remaining cost-weighted per-frame brick budget.
[shader("compute")]
[numthreads(64, 1, 1)]
[require(spvGroupNonUniform, spvGroupNonUniformArithmetic, spvGroupNonUniformBallot)]
void review_bricks(uint3 thread: SV_DispatchThreadID)
{
    uint budget = bricks.extent.w;
    uint cost_budget = budget > 0 ? (budget * 3u) / 2u : ~0u;
    if (budget > 0 && brick_cursor[CURSOR_FILL_COST] >= cost_budget)
        return;
    uint slot = thread_index(thread);
    bool wants = false;
    uint cascade = 0;
    uint weight = 0;
    if (slot < min(brick_cursor[0], bricks.size.z))
    {
        uint index = brick_slots[slot];
        cascade = brick_cascade(index);
        uint3 brick = brick_place(index);
        uint word = brick_table_target[index];
        uint gword = brick_groups_target[group_index(cascade, brick / GROUP_BRICKS)];
        if ((gword & GROUP_THIS_FRAME) == 0 && (word >> BRICK_SLOT_SHIFT) == slot + 1 && (word & BRICK_SOLID) == 0)
        {
            float edge = brick_edge(cascade);
            float3 low = bricks.corners[cascade].xyz + float3(brick) * edge;
            uint cap = (budget == 0) ? ~0u : (cascade <= 2 ? cost_budget : max((cost_budget * 2u) / 3u, 1536u));
            if (brick_scales(cascade, low, edge) > brick_detail[slot] && brick_cursor[CURSOR_FILL_COST] < cap)
            {
                wants = true;
                weight = brick_fill_weight(cascade, true);
            }
        }
    }
    uint wave_cost = WaveActiveSum(weight);
    uint cost_prefix = WavePrefixSum(weight);
    uint cost_base = 0;
    if (WaveIsFirstLane() && wave_cost > 0)
        InterlockedAdd(brick_cursor[CURSOR_FILL_COST], wave_cost, cost_base);
    cost_base = WaveReadLaneFirst(cost_base);
    bool accept = wants && (budget == 0 || cost_base + cost_prefix < cost_budget);
    uint count = WaveActiveCountBits(accept);
    uint prefix = WavePrefixCountBits(accept);
    uint base = 0;
    if (WaveIsFirstLane() && count > 0)
        InterlockedAdd(brick_cursor[6], count, base);
    base = WaveReadLaneFirst(base);
    if (accept && base + prefix < bricks.size.z)
    {
        brick_fresh[base + prefix] = slot;
        InterlockedOr(brick_cursor[CURSOR_REVIEW_CASCADES], 1u << cascade);
    }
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
    brick_cursor[6] = min(brick_cursor[6], bricks.size.z);
    uint free = brick_cursor[4];
    brick_cursor[4] = free - min(brick_cursor[5], free);
    uint handed = slots_handed_out();
    uint fresh = brick_cursor[6];
    write_groups(brick_arguments, handed);
    write_groups(brick_fill_arguments, fresh);

    bool need_lists = fresh > 0 || (asuint(bricks.edge.w) & BUILD_FLAG_FORCE_LISTS) != 0;
    write_thread_groups(brick_indirect, IND_CLEAR_LISTS, need_lists ? list_cells() : 0);
    write_thread_groups(brick_indirect, IND_SPHERE_LISTS, need_lists ? asuint(bricks.edge.z) : 0);
    // Reset `IND_PLACE_LISTS` in case `count_lists` is skipped.
    write_thread_groups(brick_indirect, IND_PLACE_LISTS, 0);

    uint dirty = brick_cursor[CURSOR_DIRTY_CASCADES];
    uint collect_count = dirty != 0 ? (handed + fresh) : fresh;
    write_thread_groups(brick_indirect, IND_COLLECT_SUN_SLOTS, collect_count);
}

// Prepares an overflow-drain claim+fill pass on cold builds after `fill_faces` frees
// empty-air slots back to `brick_free`. Writes zero groups to all drain indirect slots
// when no pending groups remain.
[shader("compute")]
[numthreads(1, 1, 1)]
void begin_drain_pass()
{
    uint remaining = brick_cursor[CURSOR_PENDING_REMAINING];
    brick_cursor[CURSOR_PENDING_TOTAL] = 0;
    if (remaining == 0)
    {
        write_thread_groups(brick_indirect, IND_COLLECT_PENDING, 0);
        write_thread_groups(brick_indirect, IND_SCATTER_PENDING, 0);
        write_item_groups(brick_indirect, IND_COUNT_PENDING, 0);
        write_groups(brick_claim_arguments, 0);
        write_item_groups(brick_indirect, IND_DRAIN_FILL, 0);
        return;
    }
    brick_cursor[5] = 0;
    brick_cursor[6] = 0;
    brick_cursor[7] = 0;
    brick_cursor[CURSOR_FILL_COST] = 0;
    brick_cursor[CURSOR_LAST_CASCADE_COUNT] = 0;
    for (uint b = 0; b < PENDING_BUCKETS_MAX; b++)
        brick_cursor[CURSOR_BUCKET_BASE + b] = 0;
    uint3 g = bricks.extent.xyz / GROUP_BRICKS;
    uint total_groups = bricks.size.y * g.x * g.y * g.z;
    write_thread_groups(brick_indirect, IND_COLLECT_PENDING, total_groups);
}

// Finalizes slot counts and fill/sun indirect args for an overflow-drain pass without
// rebuilding sphere lists.
[shader("compute")]
[numthreads(1, 1, 1)]
void count_bricks_drain()
{
    if (brick_cursor[CURSOR_PENDING_TOTAL] == 0)
    {
        write_item_groups(brick_indirect, IND_DRAIN_FILL, 0);
        return;
    }
    brick_cursor[6] = min(brick_cursor[6], bricks.size.z);
    uint free = brick_cursor[4];
    brick_cursor[4] = free - min(brick_cursor[5], free);
    uint handed = slots_handed_out();
    uint fresh = brick_cursor[6];
    write_groups(brick_arguments, handed);
    write_item_groups(brick_indirect, IND_DRAIN_FILL, fresh);
    uint dirty = brick_cursor[CURSOR_DIRTY_CASCADES];
    uint collect_count = dirty != 0 ? (handed + fresh) : fresh;
    write_thread_groups(brick_indirect, IND_COLLECT_SUN_SLOTS, collect_count);
}

// Compacts live slots needing sun updates into `brick_sun_slots`: all live slots for
// full-dirty cascades, plus only the newly claimed / reviewed `brick_fresh` slots for
// shift-only and review-only cascades so camera motion never forces full cascade traces.
[shader("compute")]
[numthreads(64, 1, 1)]
[require(spvGroupNonUniform, spvGroupNonUniformBallot)]
void collect_sun_slots(uint3 thread: SV_DispatchThreadID)
{
    uint id = thread_index(thread);
    uint dirty = brick_cursor[CURSOR_DIRTY_CASCADES];
    uint handed = slots_handed_out();
    uint fresh = brick_cursor[6];
    bool live = false;
    uint slot = 0;
    if (dirty != 0 && id < handed)
    {
        slot = id;
        uint index = brick_slots[slot];
        if ((brick_table_target[index] >> BRICK_SLOT_SHIFT) == slot + 1)
        {
            uint cascade = brick_cascade(index);
            live = ((dirty >> cascade) & 1u) != 0;
        }
    }
    else
    {
        uint fresh_idx = dirty != 0 ? (id - handed) : id;
        if (fresh_idx < fresh)
        {
            slot = brick_fresh[fresh_idx];
            uint index = brick_slots[slot];
            if ((brick_table_target[index] >> BRICK_SLOT_SHIFT) == slot + 1)
            {
                uint cascade = brick_cascade(index);
                live = ((dirty >> cascade) & 1u) == 0;
            }
        }
    }
    uint count = WaveActiveCountBits(live);
    uint prefix = WavePrefixCountBits(live);
    uint base = 0;
    if (WaveIsFirstLane() && count > 0)
        InterlockedAdd(brick_cursor[CURSOR_SUN_SLOTS], count, base);
    base = WaveReadLaneFirst(base);
    if (live)
        brick_sun_slots[base + prefix] = slot;
}

// Writes indirect dispatch arguments for dirty-cascade sun trace and per-cascade pyramid passes.
[shader("compute")]
[numthreads(1, 1, 1)]
void prepare_sun_args()
{
    uint full_dirty = brick_cursor[CURSOR_DIRTY_CASCADES];
    uint shift_dirty = brick_cursor[CURSOR_SHIFT_CASCADES];
    uint review_dirty = brick_cursor[CURSOR_REVIEW_CASCADES];
    uint any_dirty = full_dirty | shift_dirty | review_dirty;
    // Even a stationary view can finish pending claims or upgrade detail.
    // The host requests a full bake directly when the view or lighting changes.
    uint3 probe_groups = uint3(SKY_PROBE_XZ, SKY_PROBE_Y * bricks.size.y, SKY_PROBE_XZ);
    write_grid_groups(brick_indirect, IND_SKY_PROBES, any_dirty != 0 ? probe_groups : uint3(0, 0, 1));
    uint sun_slots = brick_cursor[CURSOR_SUN_SLOTS];
    write_item_groups(brick_indirect, IND_SUN_SLOTS, any_dirty != 0 ? sun_slots : 0);

    uint2 lines0 = bricks.lists.z / trace_spacing2(0);
    uint2 groups0 = (lines0 + 7u) / 8u;
    write_grid_groups(brick_indirect, IND_SUN_TRACE, any_dirty != 0 ? uint3(groups0.x, groups0.y, 1) : uint3(0, 0, 1));
    uint2 lines_far = bricks.lists.z / trace_spacing2(1);
    uint2 groups_far = (lines_far + 7u) / 8u;
    write_grid_groups(brick_indirect, IND_SUN_TRACE_FAR, any_dirty != 0 ? uint3(groups_far.x, groups_far.y, 1) : uint3(0, 0, 1));

    uint3 ext = bricks.extent.xyz;
    uint cascades = bricks.size.y;
    uint all_mask = (1u << cascades) - 1u;
    uint cover_mask = any_dirty != 0 ? ((~((1u << firstbitlow(any_dirty)) - 1u)) & all_mask) : 0u;
    brick_cursor[CURSOR_PYRAMID_COVER_MASK] = cover_mask;

    uint3 base_groups = uint3((ext.x + 3u) / 4u, (ext.y + 3u) / 4u, (ext.z + 3u) / 4u);
    for (uint c = 0; c < BRICK_CASCADES_MAX; c++)
    {
        bool base_dirty = c < cascades && ((any_dirty >> c) & 1u) != 0;
        write_grid_groups(brick_indirect, IND_PYRAMID_BASE + 3u * c, base_dirty ? base_groups : uint3(0, 0, 1));

        uint3 cov_groups = uint3(0, 0, 1);
        if (c > 0 && c < cascades && ((cover_mask >> c) & 1u) != 0)
        {
            float edge = brick_edge(c);
            float3 inner_lo = bricks.corners[c - 1].xyz;
            float3 inner_hi = inner_lo + brick_edge(c - 1) * float3(ext);
            int3 lo_c = max(int3(floor((inner_lo - bricks.corners[c].xyz) / edge)), 0);
            int3 hi_c = min(int3(ceil((inner_hi - bricks.corners[c].xyz) / edge)), int3(ext));
            uint3 span = uint3(max(hi_c - lo_c, 0));
            if (all(span > 0))
                cov_groups = uint3((span.x + 3u) / 4u, (span.y + 3u) / 4u, (span.z + 3u) / 4u);
        }
        write_grid_groups(brick_indirect, IND_PYRAMID_COVER + 3u * c, cov_groups);
    }
    for (uint level = 1; level <= 8; level++)
    {
        uint3 c = max(ext >> level, 1u);
        uint3 groups = cover_mask != 0 ? uint3((c.x + 3u) / 4u, (c.y + 3u) / 4u, (c.z * cascades + 3u) / 4u) : uint3(0, 0, 1);
        write_grid_groups(brick_indirect, IND_PYRAMID_HALVE_BASE + 3u * (level - 1u), groups);
    }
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
// Separate short list so ribbons cannot change a neighbouring mound's
// density, nearest pair, wisp classification or interior rejection.
// The largest sky has 96 * 96 * 1024 slots, leaving the high byte
// for a mask of the 8 brick octants touched (including their far faces).
static const uint RIBBON_SLOT_MASK = 0x00ffffffu;
static groupshared uint ribbon_slots[REACHING_MAX];
static groupshared uint ribbon_count;
// The low bits distinguish mixed bricks, which need the owning cloud
// per segment. The high byte is the union of the retained octant masks.
static const uint RIBBON_ATTACHED = 1u;
static const uint RIBBON_LOOSE = 2u;
static groupshared uint ribbon_info;

bool loose_ribbon(uint index)
{
    return (cloud_records[index / CLOUD_SPHERES_MAX].seed.w & FRACTUS_PATCH) != 0;
}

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
    bool is_base = part.w == SPHERE_BASE;
    // Sphere-level base wisps & fractus shreds stay purely wispy (`wisp_shift`) instead of
    // cauliflower Worley billows, creating fluid sweeping strands and skipping `displaced()`.
    bool is_shred = is_base && (sphere_bands[index].z == WISP_SCORE_SHRED);
    float billowed = is_shred ? 0.0 : (is_base ? billowy * saturate(0.5 + 0.5 * (point.y - sphere.y) / sphere.w) : 1.0);
    float lean = billow_scales.stretch.w * (is_base ? 1.0 : 1.0 - edge_thinning(index, part, point.y));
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

float2 wisps_sample(float3 place)
{
    return wisp_noise.SampleLevel(linear_clamp, (frac(place) * (WISP_TEXELS - 1.0) + 0.5) / WISP_TEXELS, 0.0);
}

// Gather the few lobes that can touch this brick once for all its samples.
static const uint DISTANT_KEPT = 96;
static groupshared uint distant_count;
static groupshared float4 distant_centres[DISTANT_KEPT];
static groupshared float4 distant_weights[DISTANT_KEPT];

void gather_distant(uint thread, uint threads, float3 low, float edge, float voxel)
{
    // Include the maximum horizontal reach of a tilted 3.2 km mound,
    // plus a tile for the placement pull across the tile boundary.
    float reach = 500.0 + voxel;
    int2 first = sky_tile(low.xz - reach) - 1;
    int2 span = sky_tile(low.xz + edge + reach) + 2 - first;
    for (uint j = thread; j < uint(span.x * span.y); j += threads)
    {
        int2 tile = first + int2(j % uint(span.x), j / uint(span.x));
        uint start = distant_start(tile);
        float4 header = distant_mounds[start];
        for (uint k = 0; k < uint(header.z); k++)
        {
            float4 lobe = distant_mounds[start + 1 + k];
            float3 centre = distant_centre(lobe, header.x);
            if (any(abs(centre - (low + 0.5 * edge)) > 0.5 * edge + distant_extent(lobe, voxel)))
                continue;
            uint at;
            InterlockedAdd(distant_count, 1, at);
            if (at < DISTANT_KEPT)
            {
                float2 r = float2(lobe.z, 0.56 * lobe.w);
                float2 filtered = max(r, 0.66 * voxel);
                float2 ratio = r / filtered;
                distant_centres[at] = float4(centre, header.y * ratio.x * ratio.x * ratio.y);
                distant_weights[at] = float4(1.0 / filtered, min(2.0, min(r.x, r.y) / voxel), 0.0);
            }
        }
    }
}

// One trilinear lookup shared by every lobe at the sample. Drop the
// perturbation altogether as its wavelength falls below the voxel size.
float distant_density(float3 point, float voxel)
{
    float rough = 1.0 - smoothstep(25.6, 51.2, voxel);
    float n = 0.0;
    if (rough > 0.0 && bench.wisps.x > 0.0)
    {
        float2 noise = wisps_read(point, 275.0);
        n = clamp(dot(noise, float2(2.3, 1.35)), -0.82, 0.38) * rough;
    }
    float density = 0.0;
    for (uint i = 0; i < min(distant_count, DISTANT_KEPT); i++)
    {
        float4 c = distant_centres[i];
        float4 w = distant_weights[i];
        float3 d = (point - c.xyz) * w.xyx;
        float inside = 0.86 + n - dot(d, d);
        density = max(density, c.w * saturate(0.22 + inside * w.z));
    }
    return density;
}

// The wisps' noise at `point`, repeating every `period`: it drifts with the clouds.
float2 wisps_read(float3 point, float period)
{
    return wisps_sample((point - float3(bench.sky.z, 0.0, bench.sky.w)) / period);
}

// The wisps' noise at `point`, filled into voxels of `voxel`: the period's, and
// `wisps_fine.y` of it the high frequency read again at the finer period, as far as
// the voxels hold that, so that an edge frays finer and keeps its large shapes. A
// share of the one noise for the other keeps it within `billow_scales.wisps`' span.
float2 wisps_noise(float3 point, float voxel)
{
    float2 noise = wisps_read(point, bench.wisps.y);
    float fine = bench.wisps_fine.y * wisps_resolved(voxel, bench.wisps_fine.x);
    if (fine > 0.0)
        noise = lerp(noise, wisps_read(point, bench.wisps_fine.x).y, fine);
    return noise;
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
    float2 noise = wisps_noise(point, voxel);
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

// Humilis and mediocris shed broader folds than loose fractus. Filter
// them at the same physical scale used to sample the wind field.
float mound_wisp_period()
{
    return 2.25 * bench.wisps_fine.x;
}

// In drifting cloud space the curl stretches downwind into long, thin
// strands. A shorter, less stretched pattern breaks them into uneven lengths.
// Sample once per voxel so adjoining segments share the same strands.
float wind_filaments(float3 at, float gain, bool attached)
{
    if (gain <= 0.0)
        return 0.0;
    float2 wind = bench.wind.xy;
    float along = dot(wind, at.xz);
    float across = dot(float2(-wind.y, wind.x), at.xz);
    float period = attached ? mound_wisp_period() : bench.wisps_fine.x;
    float3 uv = float3(0.085 * along, at.y, 0.26 * across) / period;
    // Keep a shorter aspect ratio on folds still attached to a cloud.
    if (attached)
        uv.x *= 1.75;
    float3 threads = curl_flow(uv * WISP_HIGH_CELLS, 2);
    float2 detail = wisps_sample(uv * float3(2.4, 0.85, 1.8));
    float field = threads.z + 0.34 * threads.x + (attached ? 0.35 : 0.82) * detail.y + 1.67 * detail.x;
    float streak = attached ? smoothstep(-0.16, 0.9, field) : smoothstep(0.07, 0.64, field);
    return gain * (streak - 0.39);
}

// Fray protruding folds of a mound in patches. The lower flanks of humilis
// shed more strands than growing mediocris towers. Attached shreds already
// mark torn air, so they need no patch mask.
float2 mound_wisps(float3 point, float3 strands_at, float fine, float base, float shred, bool humilis)
{
    float2 broad = wisps_read(point, bench.wisps.y);
    float patch = smoothstep(humilis ? -0.08 : -0.015, 0.17, broad.x + 0.32 * broad.y);
    float amount = lerp(humilis ? 1.2 : 0.68, humilis ? 1.8 : 1.5, base);
    float strands = wind_filaments(strands_at, fine * lerp(amount * patch, 1.9, shred), true);
    // Bias strands toward the outer channel and keep the displacement inside
    // the same conservative bounds used to select bricks and skip interiors.
    return clamp(broad + float2(1.45, 0.55) * strands, billow_scales.wisps.x, billow_scales.wisps.y);
}

// Roll the broad wisps in the wind/height plane. Fine strands share
// the eddy centres but turn less, so they can fray across a curled rim.
static const float FRACTUS_FINE_TURN = 0.22;

float2 roll_offset(float2 arm, float angle)
{
    return (cos(angle) - 1.0) * arm + sin(angle) * float2(-arm.y, arm.x);
}

float3 fractus_flow(float3 p, out float footprint, out float3 fine_air)
{
    float2 wind = bench.wind.xy;
    float3 air = float3(dot(p.xz, wind), p.y, dot(p.xz, float2(-wind.y, wind.x)));
    float span = max(3.72 * bench.wisps_fine.w, 1e-5);
    float amount = saturate(22.0 * bench.wisps_fine.z / span);
    float3 gust = curl_flow(air * float3(0.53, 0.45, 0.38) / span, 6);
    float3 offset = amount * span * float3(0.28, 0.28, 0.10) * gust;
    fine_air = air + 0.51 * offset;
    air += offset;

    // Stagger the rows and bend them across the wind.
    float2 uv = air.xy / span + float2(0.17, 0.29);
    uv.x += 0.618 * floor(uv.y);
    float2 arm = frac(uv) - 0.5;
    // Both angle and slope vanish at the rim of each roll.
    float reach = saturate(1.0 - 4.0 * dot(arm, arm));
    float spin = amount * clamp(3.98 * (0.84 + 0.80 * gust.z), 0.0, 5.2);
    float turn = spin * reach * reach;
    fine_air.xy += span * roll_offset(arm, FRACTUS_FINE_TURN * turn);
    air.xy += span * roll_offset(arm, turn);

    // The radial shear r * abs(d turn / dr) peaks halfway up the falloff.
    float shear = 4.0 * spin * reach * (1.0 - reach);
    footprint = 1.0 + 0.43 * shear;
    return air;
}

// Ribbons never enter the mound nearest-two or solid-interior tests. Evaluate
// the projected ellipse with short rounded ends, fading sub-voxel sections
// by their projected area. A shared displacement keeps forks joined.
float ribbon_density(float3 point, uint count, float voxel, uint octant)
{
    // The segment loop would skip every entry. Reject the octant before
    // computing the shared flow and breakup fields for its samples.
    uint octant_bit = 1u << (24u + octant);
    if ((ribbon_info & octant_bit) == 0)
        return 0.0;
    uint ribbon_kinds = ribbon_info & (RIBBON_LOOSE | RIBBON_ATTACHED);
    float strength = bench.cumulus_shreds.w * saturate(wisps_move() / max(bench.cumulus_fractus.z, 1e-5));
    float3 flow = 0.0;
    float noise = 0.0;
    float fringe = 0.0;
    float body = 1.0;
    float moisture = 0.0;
    float veil = 0.0;
    float dry = 0.0;
    float tear = 0.0;
    float breakup = 0.0;
    float filaments = 0.0;
    float edge_detail = 0.0;
    if (strength > 0.0)
    {
        float3 drift = float3(bench.sky.z, 0.0, bench.sky.w);
        float carry = ribbon_carry(voxel);
        float3 sweep = 0.0;
        if (carry > 0.0)
        {
            float3 q = (point - drift) / bench.wisps_fine.w;
            flow = curl_flow(q, 0);
            sweep = flow * carry;
            float fine = saturate(bench.wisps_fine.w / (2.65 * voxel) - 1.0);
            if (fine > 0.0)
                flow += 0.44 * fine * curl_flow(q * 2.65, 1);
            flow.y *= 0.79;
            flow *= carry * rsqrt(max(dot(flow, flow), 1.0));
        }
        float resolved = wisps_resolved(voxel, bench.wisps.y);
        if (resolved > 0.0)
        {
            float2 n = wisps_read(point + flow, bench.wisps.y);
            float gain = min(strength * (0.44 + bench.wisps_fine.y), 1.2);
            // One continuous field across all loose branches. Broad patches
            // control both water content and how strongly the wind tears
            // the cloud into thinner streaks. Filter at each field's scale.
            if ((ribbon_kinds & RIBBON_LOOSE) != 0)
            {
                float3 at = point - drift + 0.68 * flow;
                float cell = 1.74 * bench.cumulus_fractus.z;
                float patch_weight = saturate(cell / voxel - 1.0);
                float3 patch = curl_flow(at / max(cell, 1e-5), 4) * patch_weight;

                float footprint;
                float3 fine_air;
                float3 air = fractus_flow(point - drift + 0.41 * flow, footprint, fine_air);
                fine_air += 0.051 * cell * patch;
                air += 0.033 * cell * patch;
                float filtered_voxel = voxel * footprint;

                // Short tufts carry the body. Keep the strongest wind stretch
                // for filaments in the torn patches.
                float layer_period = 0.74 * bench.wisps.y;
                float2 layer = wisps_sample(air * float3(0.43, 0.89, 0.58) / layer_period);
                layer = lerp(n, layer, wisps_resolved(filtered_voxel, layer_period));
                moisture = 0.62 * patch.x + 1.94 * lerp(n.x, layer.x, 0.55) + 0.24 * layer.y + 0.14 * n.y;
                breakup = smoothstep(0.0, 2.0, strength) * resolved;
                tear = smoothstep(-0.08, 0.23, patch.z + 0.36 * n.y);

                // Blend the two paths for intermediate scales. Filter by the
                // corresponding shear so sharp turns retain small tufts.
                float fine_voxel = lerp(voxel, filtered_voxel, FRACTUS_FINE_TURN);
                const float fine_share = 0.29;
                float period = 0.29 * bench.wisps.y;
                float3 uv = lerp(air, fine_air, fine_share) * float3(0.46, 0.94, 0.74);
                float detail_voxel = lerp(filtered_voxel, fine_voxel, fine_share);
                float2 detail = wisps_sample(uv / period) * wisps_resolved(detail_voxel, period);

                float3 folds = curl_flow(fine_air * float3(0.31, 1.0, 0.69) * (WISP_HIGH_CELLS / bench.wisps_fine.x), 2);
                filaments = smoothstep(0.025, 0.47, patch.y + 0.45 * patch.z + 0.42 * detail.x)
                    * (smoothstep(0.13, 0.56, folds.z + 0.35 * folds.x + 0.42 * detail.y) - 0.48)
                    * 1.03 * gain * wisps_resolved(fine_voxel, bench.wisps_fine.x);
                edge_detail = lerp(0.10, 1.36, tear) * (0.82 * n.y + 1.61 * detail.x + 1.02 * detail.y)
                    + 1.56 * filaments;

                // A dry pocket crosses overlapping ribbons, even at their axes.
                // Stretch across the wind so gaps reach through a tuft. Leave
                // a little extra moisture between gaps to keep its outline.
                float3 gap_at = lerp(fine_air, air, 0.18);
                float3 eddy = curl_flow(gap_at * float3(1.0, 0.72, 0.44) / max(cell, 1e-5), 7);
                float drying = eddy.x + 0.40 * eddy.z + 0.19 * patch.z - 0.28 * detail.x;
                dry = patch_weight * smoothstep(-0.07, 0.23, drying);
                moisture += 0.042 * patch_weight;
                edge_detail *= 1.0 - 0.44 * dry;

                // Leave a thin, uneven connection through dry pockets.
                // Share the same variation across intersecting segments.
                float variation = smoothstep(-0.26, 0.22, moisture + 1.14 * edge_detail);
                veil = 0.51 * breakup * lerp(0.32, 1.0, variation);
            }
            body = 1.0 + clamp(2.8 * n.x + 0.8 * n.y, -0.90, 0.55) * resolved;
            noise = clamp(strength * (0.79 * n.x + 1.22 * n.y), -0.84, RIBBON_SKIRT - 1.0) * resolved;

            // Bend the strands mostly with the broad curl to keep them continuous.
            if ((ribbon_kinds & RIBBON_ATTACHED) != 0)
                fringe = resolved * wind_filaments(point - drift + 0.53 * sweep + 0.13 * flow,
                    gain * wisps_resolved(voxel, bench.wisps_fine.x), false);
        }
    }
    float density = 0.0;
    for (uint k = 0; k < count; k++)
    {
        uint entry = ribbon_slots[k];
        if ((entry & octant_bit) == 0)
            continue;
        uint index = entry & RIBBON_SLOT_MASK;
        float4 axis = sphere_parts[index];
        float4 side = sphere_towers[index];
        float3 delta = point + flow - cloud_spheres[index].xyz;
        float inv_len = rsqrt(max(dot(axis.xyz, axis.xyz), 1e-9));
        float3 dir = axis.xyz * inv_len;
        float t = clamp(dot(delta, dir) * inv_len, -1.0, 1.0);
        float2 w = unpack_ribbon_pair(sphere_bands[index].w);
        float2 h = unpack_ribbon_pair(side.w);
        float2 r = lerp(float2(w.x, h.x), float2(w.y, h.y), 0.5 * t + 0.5);
        // Radius broadening is at most sqrt(0.13) * RIBBON_SKIRT
        // voxels, within the half-voxel margin used for brick selection.
        float2 filtered2 = r * r + 0.13 * voxel * voxel;
        float3 p = delta - t * axis.xyz;
        float x = dot(p, side.xyz);
        float y = dot(p, cross(dir, side.xyz));
        float z = dot(p, dir);
        float d2 = x * x / filtered2.x + (y * y + z * z) / filtered2.y;
        float radius = sqrt(d2);
        bool loose = ribbon_kinds == RIBBON_LOOSE;
        if (ribbon_kinds == (RIBBON_ATTACHED | RIBBON_LOOSE))
            loose = loose_ribbon(index);
        float extinction = f16tof32(asuint(-axis.w) & 65535u);
        float width = r.x / max(bench.cumulus_fractus.z, 1e-5);
        float core;
        if (loose)
        {
            // Broad knots away from the anchor should stay translucent.
            // Keep the narrow connections visible as the core fades.
            float weight = fractus_core_weight(-axis.w, 0.5 * t + 0.5);
            core = weight * (1.0 - smoothstep(0.0, 0.94, d2));
            extinction *= lerp(1.20, lerp(0.36, 0.79, weight), smoothstep(0.24, 1.0, width));
        }
        else
        {
            float interior = f16tof32(asuint(-axis.w) >> 16) - 1.0;
            core = interior * smoothstep(0.26, 0.92, width) * (1.0 - smoothstep(0.0, 0.53, d2));
        }
        float depth = 1.0 + noise * (1.0 - 0.45 * core) - radius;
        float fill = 1.0;
        float threads = fringe;
        float inner_density = body;
        if (loose)
        {
            // Dry the core before finding the rim so the new inner edges
            // fray too. The driest pockets can still hold a few strands.
            float water = moisture + 0.69 * (0.44 - radius) + 0.07 * core;
            water -= max(0.0, water + 0.48) * dry;
            float rim = 1.0 - smoothstep(-0.01, 0.30, water);
            float torn = water + rim * edge_detail;
            float condensed = smoothstep(-0.042, lerp(0.58, 0.19, tear), torn);

            // Let the underlying moisture support wisps across small gaps.
            // An isolated peak of edge noise in dry air should stay faint.
            float sheet = smoothstep(-0.61, 0.06, water);
            condensed = lerp(condensed, sheet, 0.08) * lerp(0.19, 1.0, sheet);
            fill = lerp(1.0, condensed * lerp(1.45, 0.8, tear), breakup);
            float surface = 0.24 + lerp(water, torn, 0.79) + 0.18 * radius;
            depth = lerp(depth, min(RIBBON_SKIRT - radius, surface), breakup);
            threads = filaments * (2.0 * breakup);
            inner_density = lerp(body, 1.0, 0.85 * breakup * (1.0 - rim));
        }
        float cover = smoothstep(0.0, loose ? lerp(0.81, 0.31, breakup) : 0.81, depth);
        // Follow the deformed surface. Fade inward before the dense body
        // and taper stray filaments to zero inside the brick bounds.
        float edge = smoothstep(-0.56, 0.02, depth) * (1.0 - smoothstep(0.06, 0.45, depth));
        edge *= smoothstep(0.0, 0.18, RIBBON_SKIRT - radius);
        cover = saturate(cover + 0.84 * edge * threads);
        float opacity = r.x * r.y * rsqrt(filtered2.x * filtered2.y);
        opacity *= smoothstep(0.05, 0.65, min(r.x, r.y) / voxel);
        float boost = (loose ? 1.65 : 2.4) * inner_density * core;
        // Confine the veil to the ribbon interior. Edges still tear away
        // completely, and the surviving cloud receives no extra density.
        float coverage = cover * fill;
        if (loose)
            coverage = max(coverage, veil * (1.0 - smoothstep(0.0, 1.04, d2)));
        density = max(density, extinction * (1.0 + boost) * opacity * coverage);
    }
    return density;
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
    float spread = bench.bases.y * lerp(0.75, 1.65, decay);
    // Keep gentle, broad undulations in the condensation level of
    // mound mediocris. Leave the finer breakup to the exposed sides.
    if ((bench.options.z & CLOUD_BENCH_CUMULUS_CANOPY) == 0 && rec.shape.y == 1.0)
        return float2(0.56 * spread * (2.0 * val.x - 1.0), val.y);
    // Second finer octave breaks the LCL condensation plane into ragged multi-scale patches.
    float2 p2 = p * 2.4;
    float2 cell2 = floor(p2);
    float2 f2 = p2 - cell2;
    f2 = f2 * f2 * (3.0 - 2.0 * f2);
    float c2[4];
    for (uint k = 0; k < 4; k++)
    {
        int2 corner = int2(cell2) + int2(int(k & 1u), int(k >> 1u));
        uint h = pcg4d(uint4(uint(corner.x), uint(corner.y), seed, 0x9e3779b9u)).x;
        c2[k] = hash_unit(h);
    }
    float fine = lerp(lerp(c2[0], c2[1], f2.x), lerp(c2[2], c2[3], f2.x), f2.y);
    float spread_n = lerp(val.x, fine, 0.30);
    return float2(spread * (2.0 * spread_n - 1.0), val.y);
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
    float2 along = bench.wind.xy;
    float3 wind = share * bench.advection_edges.y * saturate(two.gaps.x / bench.advection_edges.z) / float(steps) * float3(along.x, 0.0, along.y);
    float3 across = float3(1.0, float2(1.0 / bench.advection_shape.x));
    float3 at = point;
    for (uint step = 0; step < steps; step++)
    {
        // The eddies are read and their flow taken with x along the wind.
        float3 from = at - float3(bench.sky.z, 0.0, bench.sky.w);
        float3 drifted = float3(along.x * from.x + along.y * from.z, from.y, along.x * from.z - along.y * from.x) * across.yxx;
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
        float3 flowed = across * flow / total;
        at -= carry * float3(along.x * flowed.x - along.y * flowed.z, flowed.y, along.y * flowed.x + along.x * flowed.z) + wind;
    }
    float3 carried = at - point;
    return float4(point + carried * min(1.0, reach / max(length(carried), FLOAT_MIN)), 1.0);
}

// The extinction per metre at `height` of the cloud `cloud`, whose base starts `spread`
// above its profile's and whose updraft mixes over `mixing`. Aged / outer-rim parcels
// lift slightly and soften vertically so the entrained bottom perimeter dissolves softly
// while the moist central updraft keeps a crisp flat condensation base.
float cloud_extinction(uint cloud, float height, float spread, float mixing, float local_age, float shred)
{
    float4 profile = cloud_profiles[cloud];
    float metres = bench.origin.w;
    float decay = smoothstep(0.55, 1.0, cloud_records[cloud].lifecycle());
    float aged_rim = smoothstep(0.45, 0.96, local_age);
    float softness = bench.bases.w * lerp(0.85, 2.8, decay) * lerp(1.0, 2.0, aged_rim) * metres;
    // Gently lift aged main-body rim bases without erasing low-lying sphere-level base wisps/shreds.
    float rim_lift = 1.2 * bench.bases.w * aged_rim * (1.0 - shred);
    return cumulus_extinction((height - (profile.x - bench.bases.x + spread + rim_lift)) * metres, mixing * metres, profile, softness);
}

// The density inside the cloud at `point`, which the pool's spheres `nearest` lie
// nearest, the nearer `mixed` of the way: its base starts `spread` above its profile's.
// Where the two are of different clouds their profiles blend as the spheres' parts do,
// so that clouds that overlap meet without a step where the nearer changes.
float interior_density(float3 point, float height, uint2 nearest, uint count, float mixed, float mixing, float spread)
{
    float age_first = sphere_towers[nearest.x].z;
    float age_second = count > 1 ? sphere_towers[nearest.y].z : age_first;
    float local_age = lerp(age_second, age_first, mixed);
    float shred = lerp(float(sphere_bands[count > 1 ? nearest.y : nearest.x].z == WISP_SCORE_SHRED), float(sphere_bands[nearest.x].z == WISP_SCORE_SHRED), mixed);
    uint2 clouds = nearest / CLOUD_SPHERES_MAX;
    float extinction = cloud_extinction(clouds.x, height, spread, mixing, local_age, shred);
    if (count > 1 && clouds.y != clouds.x && mixed < 1.0)
    {
        float other = bench.bases.y != 0.0 ? base_draws(point, clouds.y).x : 0.0;
        extinction = lerp(cloud_extinction(clouds.y, height, other, mixing, local_age, shred), extinction, mixed);
    }
    float local_keep = lerp(1.0, 0.24, smoothstep(0.28, 1.0, local_age));
    return min(extinction * local_keep / bench.medium.x, 1.0);
}

// Analytic interior cumulus extinction when a point is already guaranteed `settled`.
float cumulus_settled_density(float3 point, float height, NearestTwo two, uint count, inout BaseDraws bases)
{
    uint2 nearest = uint2(reaching[two.slots.x], reaching[two.slots.y]);
    float4 first = sphere_parts[nearest.x];
    float4 second = count > 1 ? sphere_parts[nearest.y] : first;
    float mixed = parts_mixed(two, count);
    float mixing = 1.0 / lerp(1.0 / second.x, 1.0 / first.x, mixed);
    float spread = bench.bases.y != 0.0 ? bases.at(point, nearest.x / CLOUD_SPHERES_MAX).x : 0.0;
    return interior_density(point, height, nearest, count, mixed, mixing, spread);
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
    float shred = lerp(float(sphere_bands[count > 1 ? nearest.y : nearest.x].z == WISP_SCORE_SHRED), float(sphere_bands[nearest.x].z == WISP_SCORE_SHRED), weight);
    float wisped = max(wisp_share(point.y - profile.x, cached_rec.shape.z), two.own_wisp);
    // Keep wisps active around oblique lower-rim flanks and full-strength on base-wisp
    // plumes/shreds, while smoothing the flat interior underside.
    float flat_under = smoothstep(0.32, 0.98, down);
    float under_keep = lerp(1.0 - pow(flat_under, bench.edges.w), 1.0, shred);
    // Halve the combined base and tower displacement for mound humilis and
    // mediocris without changing the wisp masks or the noise frequencies.
    bool mound = (bench.options.z & CLOUD_BENCH_CUMULUS_CANOPY) == 0 && cached_rec.shape.y < 2.0;
    float above_floor = 1.0;
    if (mound && cached_rec.shape.y == 1.0)
    {
        // Base sphere centres sit on the condensation plane. Even a
        // horizontal sphere normal can belong to the flat underside.
        float above = point.y - (profile.x - bench.bases.x);
        float transition = min(0.20 * cached_rec.shape.z, 160.0 / bench.origin.w);
        above_floor = smoothstep(0.0, transition, above);
        under_keep *= lerp(0.18, 1.0, above_floor);
    }
    float pushed = wisps_move() * wisped * under_keep * (mound ? 0.5 : 1.0);
    // Exact local wisp_noise bounds BEFORE the displaced-surface loop:
    // `wisp_push` interpolates between `wnoise.x` and `wnoise.y`, so its exact value
    // lies strictly in `[min(wnoise.x, wnoise.y), max(wnoise.x, wnoise.y)] * wisp_amp`.
    float wisp_amp = pushed * wisp_resolved;
    float2 wnoise = float2(0.0);
    float2 swing = float2(0.0);
    if (wisp_amp > 0.0)
    {
        float3 at = point - float3(bench.sky.z, 0.0, bench.sky.w);
        float carry = bench.wisps_fine.z * saturate(bench.wisps_fine.w / voxel - 1.0);
        float fine = mound ? sqrt(saturate(bench.wisps_fine.y)) * wisps_resolved(voxel, mound_wisp_period()) : 0.0;
        float3 flow = 0.0;
        if (carry > 0.0 && (shred > 0.0 || fine > 0.0))
            flow = carry * curl_flow(at / bench.wisps_fine.w, 0);
        float3 read_at = point + (2.2 * shred + fine) * flow;
        if (fine > 0.0)
        {
            float base = lerp(float(second.w == SPHERE_BASE), float(first.w == SPHERE_BASE), weight);
            wnoise = mound_wisps(read_at, at + 0.83 * flow, fine, base, shred, cached_rec.shape.y == 0.0);
        }
        else
            wnoise = wisps_noise(read_at, voxel);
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
    float extinction = interior_density(point, height, nearest, count, mixed, mixing, drawn.x);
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
    // Preserve a soft, continuous floor where edge erosion would
    // otherwise cut holes through the thin condensation layer.
    strength *= lerp(0.61, 1.0, above_floor);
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
        distant_count = 0;
        reaching_count = 0;
        ribbon_count = 0;
        ribbon_info = 0;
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
    bool horizon = CUMULUS && pool.drift.w > 0.0 &&
        length(low.xz + 0.5 * edge - camera_bench().xz) + edge >= 0.76 * near_radius();
    if (horizon)
        gather_distant(thread, threads, low, edge, voxel);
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
            float4 data = sphere_bands[of_pool];
            if (CUMULUS && data.z == WISP_SCORE_RIBBON)
            {
                float3 box_lo, box_hi;
                float4 plane = ribbon_bounds(of_pool, data, 0.5 * voxel, box_lo, box_hi);
                if (all(from <= box_hi) && all(from + edge >= box_lo) && abs(dot(plane.xyz, from + 0.5 * edge)) <= plane.w)
                {
                    uint slot;
                    InterlockedAdd(ribbon_count, 1u, slot);
                    if (slot < REACHING_MAX)
                    {
                        float3 mid = from + 0.5 * edge;
                        uint mask = mid.x < box_lo.x ? 0xaa : mid.x > box_hi.x ? 0x55 : 0xff;
                        mask &= mid.y < box_lo.y ? 0xcc : mid.y > box_hi.y ? 0x33 : 0xff;
                        mask &= mid.z < box_lo.z ? 0xf0 : mid.z > box_hi.z ? 0x0f : 0xff;
                        ribbon_slots[slot] = of_pool | (mask << 24);
                        uint kind = loose_ribbon(of_pool) ? RIBBON_LOOSE : RIBBON_ATTACHED;
                        InterlockedOr(ribbon_info, kind | (mask << 24));
                    }
                }
            }
            else
            {
                float pushed = CUMULUS ? wisps_move() * asfloat(wisps_share_most) : sphere_wisps_move(of_pool, sphere_parts[of_pool]);
                float2 band = wisped_band_of(data, pushed, billow_scales.wisps.xy, wisp_share_val, wisp_thresh, wisp_resolved);
                hit = length(clamp(float3(0.0), from, from + edge)) <= sphere_reach(sphere, band, edge);
            }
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
            float brick_worst_settle = min(-0.5 * max_fade, 0.5 * voxel - bench.edges.x) + brick_wisps_in;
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
            if (ribbon_count > 0)
            {
                uint octant = WaveGetLaneCount() == 32 ? c_wave_idx :
                    (sample.x >= 4 ? 1u : 0u) | (sample.y >= 4 ? 2u : 0u) | (sample.z >= 4 ? 4u : 0u);
                density = max(density, ribbon_density(point, min(ribbon_count, REACHING_MAX), voxel, octant));
            }
            if (horizon)
            {
                float range = distance(point.xz, camera_bench().xz);
                float blend = smoothstep(0.76, 0.94, range / near_radius());
                float far_density = distant_count > 0 ? distant_density(point, voxel) : 0.0;
                density = lerp(density, far_density, blend);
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
        if (max(reaching_count, ribbon_count) > REACHING_MAX)
            InterlockedMax(brick_cursor[2], max(reaching_count, ribbon_count));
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
    uint gword = brick_groups_target[group_index(cascade, brick / GROUP_BRICKS)];
    if ((gword & GROUP_THIS_FRAME) == 0)
        return false;
    uint word = brick_table_target[brick_index(cascade, brick)];
    float edge = brick_edge(cascade);
    return (word >> BRICK_SLOT_SHIFT) != 0 && (word & BRICK_SOLID) == 0 && brick_scales(cascade, bricks.corners[cascade].xyz + float3(brick) * edge, edge) == scales_max;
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
            uint3 b_place = brick_place(index);
            InterlockedAnd(brick_occ_target[brick_occ_word(brick_cascade(index), b_place)], ~(1u << brick_occ_bit(b_place)));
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
    // The host selects either the full pool or the same slot list the
    // fill and face passes just wrote. Guard padding in the last row.
    bool fresh_only = bricks.lists.w != 0;
    uint listed = group.y * GROUP_ROW + group.x;
    if (listed >= (fresh_only ? brick_cursor[6] : slots_handed_out()))
        return;
    uint slot = fresh_only ? brick_fresh[listed] : listed;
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

// A thread to a cell of the pyramid's first level of cascade `bricks.lists.w`: its
// brick's mean density, as its table word has it, and that times its mean beam, the
// shadows on the air's at its middle where it is solid.
[shader("compute")]
[numthreads(4, 4, 4)]
void base_pyramid(uint3 brick: SV_DispatchThreadID)
{
    uint3 ext = bricks.extent.xyz;
    if (any(brick >= ext))
        return;
    uint cascade = bricks.lists.w;
    uint3 cell = uint3(brick.xy, cascade * ext.z + brick.z);
    uint src_c = cascade;
    uint3 src_b = brick;
    while (src_c + 1 < bricks.size.y && (brick_groups_target[group_index(src_c, src_b / GROUP_BRICKS)] & GROUP_PENDING) != 0)
    {
        float3 mid = bricks.corners[src_c].xyz + (float3(src_b) + 0.5) * brick_edge(src_c);
        src_c++;
        src_b = min(uint3(max((mid - bricks.corners[src_c].xyz) / brick_edge(src_c), 0.0)), ext - 1);
    }
    uint word = (brick_groups_target[group_index(src_c, src_b / GROUP_BRICKS)] & GROUP_OCCUPIED) != 0 ? brick_table_target[brick_index(src_c, src_b)] : 0;
    uint slot = word >> BRICK_SLOT_SHIFT;
    float density = (word & BRICK_SOLID) != 0 ? 1.0 : slot != 0 ? brick_means_target[slot - 1] : 0.0;
    float edge = brick_edge(src_c);
    float3 middle = bricks.corners[src_c].xyz + (float3(src_b) + 0.5) * edge;
    float sunlit = slot != 0 ? brick_sunlit[slot - 1] : density == 0.0 ? 0.0 : cascade_shadow(src_c, middle, float2(sun_shadow_band[0], sun_shadow_band[1]));
    brick_pyramid_target[cell] = float2(density, density * sunlit);
}

// A thread to a covered cell of the first level of cascade `bricks.lists.w`, which is not
// the first: where the cascade before covers the cell's middle, the mean of that one's
// first level over the cell's eight halves, any half it does not cover the cell's own.
[shader("compute")]
[numthreads(4, 4, 4)]
void cover_pyramid(uint3 tid: SV_DispatchThreadID)
{
    uint3 ext = bricks.extent.xyz;
    uint cascade = bricks.lists.w;
    float edge = brick_edge(cascade);
    float3 inner_lo = bricks.corners[cascade - 1].xyz;
    float3 inner_hi = inner_lo + brick_edge(cascade - 1) * float3(ext);
    int3 lo_c = max(int3(floor((inner_lo - bricks.corners[cascade].xyz) / edge)), 0);
    int3 hi_c = min(int3(ceil((inner_hi - bricks.corners[cascade].xyz) / edge)), int3(ext));
    uint3 cell = uint3(lo_c) + tid;
    if (any(int3(cell) >= hi_c))
        return;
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
        bool held = all(finer >= 0 && finer < int3(ext))
            && (brick_groups_target[group_index(cascade - 1, uint3(finer) / GROUP_BRICKS)] & GROUP_PENDING) == 0;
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
    if (((brick_cursor[CURSOR_PYRAMID_COVER_MASK] >> cascade) & 1u) == 0)
        return;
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
