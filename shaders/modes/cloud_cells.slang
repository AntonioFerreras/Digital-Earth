// The cells the sphere light solves over (clouds/sphere_graph.slang), measured each
// frame from the frame's spheres alone, a thread to a sphere's place in the pool, in
// this order:
//
//     clear_cells       no sphere has neighbours yet
//     count_neighbours  per sphere, how many spheres' balls overlap its own
//     place_neighbours  each sphere's range of the neighbours' pool
//     fill_neighbours   the neighbours themselves
//     place_cuts        the cells of each sphere thick enough to be cut
//     measure_volumes   each cell's volume, and its field's diffusion through it
//     measure_faces     the faces a cell shares with its neighbours' cells
//     measure_fans      a cell's exposed points and what their rays end on, a group of
//                       threads to a cell, a thread to a ray
//     solve_cells       each cell's own equations, solved
//     gather_deposits   what the frame's sun and sky give each cell's equations, a
//                       group of threads to a cell, a thread to a line towards the sun
//
// Every sphere has a whole cell, measured by those; where spheres are cut,
// `measure_cut_volumes`, `measure_cut_faces`, `measure_cut_fans`, `solve_cut_cells`
// and `gather_cut_deposits` each follow the kernel they are named after and measure
// the cut spheres' cells the same way, a group of threads to a cut sphere or to a cut
// cell. Threads that share out a group's work take it in step, each its own at the
// same turn of the loop, as a thread waits out the turns in which the others of its
// group work.
//
// A sphere finds the others by the lists (clouds/sphere_lists.slang). Everything of a
// cell's equations that the cells alone decide is summed and solved for the cell's
// own unknowns here, so that a sweep only adds up what the frame and the other cells
// give them.

import atmosphere.phase;
import clouds.bench_frame;
import clouds.brick_map;
import clouds.cloud_record;
import clouds.sphere_billows;
import clouds.sphere_graph;
import clouds.sphere_lists;
import clouds.sphere_pool;
import common.constants;
import common.geometry;
import common.spherical_harmonics;
import shared.bindings;
import shared.uniforms;

// modes/cloud_bench_sky.slang's: from x 1 on the harmonics of the sky's radiance.
Texture2D<float4> bench_sun;
RWStructuredBuffer<uint> graph_counters_target;
// Per sphere, RANGE_VALUES.
RWStructuredBuffer<uint> graph_ranges_target;
// Per neighbour, NEIGHBOUR_VALUES.
RWStructuredBuffer<uint> graph_neighbours_target;
// Per cell, GRAPH_CELL_VALUES.
RWStructuredBuffer<float4> graph_cells_target;
// Per cut cell, its word.
RWStructuredBuffer<uint> graph_cut_owners_target;
// Per cut cell, CUT_FACES_MAX faces of CUT_FACE_VALUES.
RWStructuredBuffer<uint> graph_cut_faces_target;
// Per cell, BASIS rows of BASIS: its own equations as they depend on its own unknowns.
RWStructuredBuffer<float> graph_blocks;
// Per cell, SUM_VALUES: the monomials summed over its exposed points and their count;
// then per monomial and harmonic what light of that harmonic arriving along the rays
// that pass every cell gives its equations, and per harmonic the light of it arriving
// at its exposed points. The sky takes the first-order monomials', the light of the
// clouds past the rays' reach all of them (modes/cloud_far.slang).
RWStructuredBuffer<float> graph_sums;
// Per cell, EXCHANGES_MAX slots of EXCHANGE_VALUES.
RWStructuredBuffer<float> graph_exchanges_target;
// Per cell, GRAPH_UNKNOWNS: what the frame gives its equations. Up to UNKNOWN_LEAVING
// x the sun's deposit times each first-order monomial, and yzw the sky's light on its
// exposed points times it; at UNKNOWN_LEAVING in yzw the sky's light arriving at
// those points, summed; past it in xyz the sun's deposit times the second-order
// monomials.
RWStructuredBuffer<float4> graph_given_target;

static const uint BASIS = GRAPH_BASIS;
static const uint HARMONICS = SH2_COUNT;
static const uint SUM_VALUES = BASIS + 1 + BASIS * HARMONICS + HARMONICS;
static const uint SUM_EXPOSED = BASIS;
static const uint SUM_SKY = BASIS + 1;
static const uint SUM_ARRIVING = SUM_SKY + BASIS * HARMONICS;
static const uint NO_SPHERE = 0xffffffff;
// The groups of the kernel a group to a cell lie in rows of this many, as a dispatch
// holds 65,535 along an axis at most.
static const uint GROUP_ROW = 1u << 10;

// Points of a sphere's ball that measure its cell, and of its surface that may be
// exposed; and the rays of each exposed point, taken in turn from a set that spreads
// over the half of directions out of the surface.
static const uint MEASURE_POINTS = 128;
static const uint SURFACE_POINTS = 48;
static const uint FAN_RAYS = 4;
static const uint FAN_SET = 16;
// The points that measure a cut sphere, a cell of it: fewer leave its cells too few
// to solve (docs/outlines/20261126-sphere-light-cut-cells.md).
static const uint CUT_MEASURE_POINTS = 64;
// The weight of the fluence's jump across a face next to its mean slope there.
static const float JUMP_WEIGHT = 2.0;
static const float FAN_OFFSET = 1e-4;
// A cell with fewer points than it has equations is left out.
static const uint CELL_POINTS_MIN = BASIS;
// The step of Roberts' sequence, the plastic number's inverse, as a share of 2^32.
static const uint R1_STEP = 3242174889;
// Fibonacci hashing, the golden ratio's share of 2^32.
static const uint HASH_STEP = 2654435769;

// Point `k` of `count` spread evenly through the unit ball: the spiral's directions
// with radii by Roberts' sequence.
float3 ball_point(uint k, uint count)
{
    float share = float(0x80000000u + k * R1_STEP) / 4294967296.0;
    return pow(share, 1.0 / 3.0) * fibonacci(k, count);
}

// A cell's volume, zero where it has none to solve.
float volume_of(uint cell)
{
    return graph_cells_target[GRAPH_CELL_VALUES * cell + CELL_SITE].w;
}

// A sphere among the others, as its cell is measured.
struct Sphere
{
    uint index;
    float4 placed;
    // Its neighbours' first in their pool, and their count.
    uint first;
    uint count;

    __init(uint sphere)
    {
        index = sphere;
        placed = cloud_spheres[sphere];
        first = graph_ranges_target[RANGE_VALUES * sphere];
        count = graph_ranges_target[RANGE_VALUES * sphere + 1];
    }

    uint neighbour(uint n)
    {
        return graph_neighbours_target[NEIGHBOUR_VALUES * (first + n)];
    }

    float power(float3 pos)
    {
        float3 d = pos - placed.xyz;
        return dot(d, d) - placed.w * placed.w;
    }

    // Whether no sphere but this one and `other` is nearer to `pos` than `nearest`: only
    // one whose ball overlaps this one's can be, at a point this one holds.
    bool none_nearer(uint other, float3 pos, float nearest, bool strictly)
    {
        for (uint n = 0; n < count; n++)
        {
            uint beside = neighbour(n);
            if (beside == other)
                continue;
            float4 sphere = cloud_spheres[beside];
            float3 d = pos - sphere.xyz;
            float distance = dot(d, d) - sphere.w * sphere.w;
            if (distance < nearest || (strictly && distance == nearest))
                return false;
        }
        return true;
    }
};

[shader("compute")]
[numthreads(64, 1, 1)]
void clear_cells(uint3 thread: SV_DispatchThreadID)
{
    uint sphere = thread_index(thread);
    for (uint value = 0; value < RANGE_VALUES; value++)
        graph_ranges_target[RANGE_VALUES * sphere + value] = 0;
    for (uint counter = 0; counter < COUNTERS && sphere == 0; counter++)
        graph_counters_target[counter] = 0;
}

// What a pass does with a pair of spheres whose balls overlap.
interface IPairPass
{
    // `other` is a neighbour of `sphere`; and `sphere` of `other` too where `both`, as
    // `other`'s own search does not come to it.
    static void pair(uint sphere, uint other, bool both);
};

// A point both balls hold: midway through what they share of the line between their
// centres, the same from either.
float3 shared_point(float4 own, float4 other)
{
    float3 between = other.xyz - own.xyz;
    float apart = length(between);
    if (!(apart > 0.0))
        return own.xyz;
    float along = 0.5 * (max(-own.w, apart - other.w) + min(own.w, apart + other.w));
    return own.xyz + along / apart * between;
}

// Hands `P` the spheres whose balls overlap that of the pool's sphere `index`, as far
// as they are listed at its own level of cells or a coarser one: a sphere of a finer
// level finds this one. A pair listed together in several cells counts in the one
// that holds the two's `shared_point`.
void sphere_pairs<P : IPairPass>(uint index)
{
    if (!sphere_grown(index))
        return;
    float4 sphere = cloud_spheres[index];
    float2 band = wisped_band(index, sphere_wisps_move(index, sphere_parts[index]), billow_scales.wisps.xy);
    for (uint cascade = 0; cascade < bricks.size.y; cascade++)
    {
        float3 corner = bricks.corners[cascade].xyz;
        float3 centre = sphere.xyz - corner;
        uint own = list_level(cascade, list_reach(sphere, band, brick_edge(cascade)));
        int3 covered_low;
        int3 covered_high;
        covered_bricks(cascade, covered_low, covered_high);
        for (uint level = own; level < LIST_LEVELS; level++)
        {
            float edge = brick_edge(cascade) * float(1u << level);
            int3 low = max(int3(floor((centre - sphere.w) / edge)), 0);
            int3 high = min(int3(floor((centre + sphere.w) / edge)) + 1, int(bricks.size.x >> level));
            if (any(high <= low))
                continue;
            for (int z = low.z; z < high.z; z++)
                for (int y = low.y; y < high.y; y++)
                    for (int x = low.x; x < high.x; x++)
                    {
                        int3 cell = int3(x, y, z);
                        int3 first = cell << level;
                        if (all(first >= covered_low && first + (1 << level) <= covered_high))
                            continue;
                        uint list = list_start(list_heads[list_cell(cascade, level, uint3(cell))]);
                        uint listed = list_spheres[list];
                        for (uint k = 0; k < listed; k++)
                        {
                            uint other = list_spheres[list + 1 + k];
                            float4 beside = cloud_spheres[other];
                            float3 between = beside.xyz - sphere.xyz;
                            float reach = sphere.w + beside.w;
                            if (other == index || !(dot(between, between) < reach * reach))
                                continue;
                            float3 both = shared_point(sphere, beside);
                            if (cascade_of(both, cascade) != cascade || any(int3(floor((both - corner) / edge)) != cell))
                                continue;
                            P.pair(index, other, level > own);
                        }
                    }
        }
    }
}

struct CountPair : IPairPass
{
    static void pair(uint sphere, uint other, bool both)
    {
        InterlockedAdd(graph_ranges_target[RANGE_VALUES * sphere + 1], 1);
        if (both)
            InterlockedAdd(graph_ranges_target[RANGE_VALUES * other + 1], 1);
    }
};

// Writes `other` among `sphere`'s neighbours, with no face yet.
void add_neighbour(uint sphere, uint other)
{
    uint written;
    InterlockedAdd(graph_ranges_target[RANGE_VALUES * sphere + 2], 1, written);
    // A sphere the pool had no room for has no neighbours.
    if (written >= graph_ranges_target[RANGE_VALUES * sphere + 1])
        return;
    uint at = NEIGHBOUR_VALUES * (graph_ranges_target[RANGE_VALUES * sphere] + written);
    graph_neighbours_target[at] = other;
    graph_neighbours_target[at + NEIGHBOUR_SAMPLES] = 0;
    graph_neighbours_target[at + NEIGHBOUR_JUMP] = 0;
}

struct ListPair : IPairPass
{
    static void pair(uint sphere, uint other, bool both)
    {
        add_neighbour(sphere, other);
        if (both)
            add_neighbour(other, sphere);
    }
};

[shader("compute")]
[numthreads(64, 1, 1)]
void count_neighbours(uint3 thread: SV_DispatchThreadID)
{
    sphere_pairs<CountPair>(thread_index(thread));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void place_neighbours(uint3 thread: SV_DispatchThreadID)
{
    uint sphere = thread_index(thread);
    uint count = graph_ranges_target[RANGE_VALUES * sphere + 1];
    if (count == 0)
        return;
    uint first;
    InterlockedAdd(graph_counters_target[COUNTER_NEIGHBOURS], count, first);
    if (first + count > graph.capacities.x)
    {
        InterlockedAdd(graph_counters_target[COUNTER_NEIGHBOUR_SPILLS], 1);
        graph_ranges_target[RANGE_VALUES * sphere + 1] = 0;
        return;
    }
    graph_ranges_target[RANGE_VALUES * sphere] = first;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void fill_neighbours(uint3 thread: SV_DispatchThreadID)
{
    sphere_pairs<ListPair>(thread_index(thread));
}

// A sphere thick enough to be cut takes cells for the sites of its pattern that its
// own part of the cloud holds, where they are two or more and the cut cells' pool has
// room: a cell's site, and its word.
[shader("compute")]
[numthreads(64, 1, 1)]
void place_cuts(uint3 thread: SV_DispatchThreadID)
{
    uint index = thread_index(thread);
    if (!sphere_grown(index))
        return;
    Sphere sphere = Sphere(index);
    uint sites = cut_sites(sphere.placed.w, graph_transport(), graph.reach.z);
    uint held = 0;
    for (uint site = 0; site < sites && sites > 1; site++)
    {
        float3 pos = sphere.placed.xyz + sphere.placed.w * cut_site(sites, site);
        held |= sphere.none_nearer(sphere.index, pos, sphere.power(pos), false) ? 1u << site : 0;
    }
    uint count = countbits(held);
    if (count < 2)
        return;
    uint first;
    InterlockedAdd(graph_counters_target[COUNTER_CUT_CELLS], count, first);
    if (first + count > graph.capacities.y)
    {
        InterlockedAdd(graph_counters_target[COUNTER_CUT_SPILLS], 1);
        return;
    }
    graph_ranges_target[RANGE_VALUES * index + RANGE_CUT_FIRST] = first;
    graph_ranges_target[RANGE_VALUES * index + RANGE_CUT_COUNT] = count;
    uint written = first;
    for (uint site = 0; site < sites; site++)
    {
        if ((held >> site & 1) == 0)
            continue;
        graph_cells_target[GRAPH_CELL_VALUES * (graph.capacities.z + written) + CELL_SITE] = float4(sphere.placed.xyz + sphere.placed.w * cut_site(sites, site), 0.0);
        graph_cut_owners_target[written] = index | site << CUT_OWNER_SITE_SHIFT | sites << CUT_OWNER_COUNT_SHIFT;
        written++;
    }
}

// The cell: its sphere's ball where the sphere is the nearest; and the diffusion of
// its field through its volume.
[shader("compute")]
[numthreads(64, 1, 1)]
void measure_volumes(uint3 thread: SV_DispatchThreadID)
{
    uint cell = thread_index(thread);
    uint statics = GRAPH_CELL_VALUES * cell;
    if (!sphere_grown(cell))
    {
        graph_cells_target[statics + CELL_SITE] = 0.0;
        return;
    }
    Sphere sphere = Sphere(cell);
    uint tally = 0;
    float block[BASIS * BASIS] = {};
    for (uint k = 0; k < MEASURE_POINTS; k++)
    {
        float3 offset = sphere.placed.w * ball_point(k, MEASURE_POINTS);
        float3 pos = sphere.placed.xyz + offset;
        if (!sphere.none_nearer(sphere.index, pos, sphere.power(pos), false))
            continue;
        tally++;
        Monomials at = Monomials(offset);
        for (uint row = 0; row < BASIS; row++)
            for (uint column = 0; column < BASIS; column++)
                block[BASIS * row + column] += dot(at.slope[row], at.slope[column]);
    }
    float weight = 4.0 / 3.0 * PI * sphere.placed.w * sphere.placed.w * sphere.placed.w / float(MEASURE_POINTS);
    bool kept = tally >= CELL_POINTS_MIN;
    graph_cells_target[statics + CELL_SITE] = float4(sphere.placed.xyz, kept ? weight * float(tally) : 0.0);
    float diffusion = 1.0 / (3.0 * graph_transport());
    for (uint entry = 0; entry < BASIS * BASIS; entry++)
        graph_blocks[BASIS * BASIS * cell + entry] = kept ? diffusion * weight * block[entry] : 0.0;
    for (uint value = 0; value < SUM_VALUES; value++)
        graph_sums[SUM_VALUES * cell + value] = 0.0;
}

// The diffusion of a field through a cell, per unit of volume a point and of the
// diffusion constant: the monomials' gradients' products summed over the cell's points,
// from the monomials summed over them, as each product is a sum of monomials.
void diffusion_block(float moments[BASIS], out float block[BASIS * BASIS])
{
    for (uint entry = 0; entry < BASIS * BASIS; entry++)
        block[entry] = 0.0;
    // The first of a pair, the second, the monomial their product is of and how many
    // times; a second monomial where the product is of two.
    static const uint PRODUCTS = 25;
    static const uint4 products[PRODUCTS] = {
        uint4(1, 1, 0, 1), uint4(2, 2, 0, 1), uint4(3, 3, 0, 1), uint4(1, 4, 1, 2), uint4(1, 7, 2, 1), uint4(1, 9, 3, 1), uint4(2, 5, 2, 2),
        uint4(2, 7, 1, 1), uint4(2, 8, 3, 1), uint4(3, 6, 3, 2), uint4(3, 8, 2, 1), uint4(3, 9, 1, 1), uint4(4, 4, 4, 4), uint4(4, 7, 7, 2),
        uint4(4, 9, 9, 2), uint4(5, 5, 5, 4), uint4(5, 7, 7, 2), uint4(5, 8, 8, 2), uint4(6, 6, 6, 4), uint4(6, 8, 8, 2), uint4(6, 9, 9, 2),
        uint4(7, 8, 9, 1), uint4(7, 9, 8, 1), uint4(8, 9, 7, 1), uint4(7, 7, 4, 1),
    };
    for (uint k = 0; k < PRODUCTS; k++)
    {
        float value = float(products[k].w) * moments[products[k].z];
        block[BASIS * products[k].x + products[k].y] = value;
        block[BASIS * products[k].y + products[k].x] = value;
    }
    // The products of two monomials: xy with itself, yz and zx.
    block[BASIS * 7 + 7] += moments[5];
    block[BASIS * 8 + 8] = moments[6] + moments[5];
    block[BASIS * 9 + 9] = moments[6] + moments[4];
}

// A monomial of a point of the sphere of radius `radius` over that of the unit vector
// to it.
float monomial_scale(uint monomial, float radius)
{
    return monomial == 0 ? 1.0 : monomial < GRAPH_LINEAR ? radius : radius * radius;
}

// What a cut sphere's group holds while it measures the sphere's cells: their sites, in
// the sphere's radii from its centre; how many of the sphere's samples each got; and
// per monomial about its site, in radii, what those samples add up to, in steps.
static groupshared float3 cut_sites_held[CUT_SITES_MAX];
static groupshared uint cut_tally[CUT_SITES_MAX];
static groupshared uint cut_sums[CUT_SITES_MAX * BASIS];
// The threads of a cut sphere's group.
static const uint CUT_THREADS = 64;

// A cut sphere's range of the cut cells: x the first, y how many.
uint2 cut_cells_of(uint sphere)
{
    return uint2(graph_ranges_target[RANGE_VALUES * sphere + RANGE_CUT_FIRST], graph_ranges_target[RANGE_VALUES * sphere + RANGE_CUT_COUNT]);
}

// Thread `thread` of a cut sphere's group takes up a site of the sphere's cells,
// `cells` as `cut_cells_of` gives them, with nothing summed.
void hold_cut_site(uint2 cells, uint thread)
{
    if (thread >= CUT_SITES_MAX)
        return;
    uint word = graph_cut_owners_target[cells.x + min(thread, cells.y - 1)];
    cut_sites_held[thread] = cut_site(word >> CUT_OWNER_COUNT_SHIFT, (word >> CUT_OWNER_SITE_SHIFT) & ((1u << (CUT_OWNER_COUNT_SHIFT - CUT_OWNER_SITE_SHIFT)) - 1));
    cut_tally[thread] = 0;
    for (uint row = 0; row < BASIS; row++)
        cut_sums[BASIS * thread + row] = 0;
}
// A point lies within two radii of a site, so its monomials are 4 at most: steps that
// let the sum over every point of a sphere fit a word.
static const float MOMENT_STEPS = float(1u << 31) / (4.0 * float(CUT_MEASURE_POINTS * CUT_SITES_MAX));

// A cut sphere's cells' volumes, and the diffusion of each's field through it: the
// points that measure the sphere, each given to the cell whose site is nearest, the
// first of two as near. A thread takes every CUT_MEASURE_POINTS-th point, then a cell.
[shader("compute")]
[numthreads(CUT_MEASURE_POINTS, 1, 1)]
void measure_cut_volumes(uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    uint index = group.y * GROUP_ROW + group.x;
    if (!sphere_grown(index))
        return;
    uint2 cells = cut_cells_of(index);
    uint first = cells.x;
    uint count = cells.y;
    if (count == 0)
        return;
    Sphere sphere = Sphere(index);
    hold_cut_site(cells, thread);
    GroupMemoryBarrierWithGroupSync();
    uint points = CUT_MEASURE_POINTS * count;
    for (uint k = thread; k < points; k += CUT_MEASURE_POINTS)
    {
        float3 unit = ball_point(k, points);
        float3 pos = sphere.placed.xyz + sphere.placed.w * unit;
        if (!sphere.none_nearer(index, pos, sphere.power(pos), false))
            continue;
        uint site = 0;
        float least = FLOAT_MAX;
        for (uint other = 0; other < count; other++)
        {
            float3 from = unit - cut_sites_held[other];
            float distance = dot(from, from);
            if (distance < least)
            {
                least = distance;
                site = other;
            }
        }
        InterlockedAdd(cut_tally[site], 1);
        Monomials at = Monomials(unit - cut_sites_held[site]);
        for (uint row = 0; row < BASIS; row++)
            InterlockedAdd(cut_sums[BASIS * site + row], uint(int(round(at.value[row] * MOMENT_STEPS))));
    }
    GroupMemoryBarrierWithGroupSync();
    if (thread >= count)
        return;
    uint cell = graph.capacities.z + first + thread;
    float radius = sphere.placed.w;
    float weight = 4.0 / 3.0 * PI * radius * radius * radius / float(points);
    bool kept = cut_tally[thread] >= CELL_POINTS_MIN;
    graph_cells_target[GRAPH_CELL_VALUES * cell + CELL_SITE] = float4(sphere.placed.xyz + radius * cut_sites_held[thread], kept ? weight * float(cut_tally[thread]) : 0.0);
    float moments[BASIS];
    for (uint row = 0; row < BASIS; row++)
        moments[row] = float(int(cut_sums[BASIS * thread + row])) / MOMENT_STEPS * monomial_scale(row, radius);
    float block[BASIS * BASIS];
    diffusion_block(moments, block);
    float diffusion = 1.0 / (3.0 * graph_transport());
    for (uint entry = 0; entry < BASIS * BASIS; entry++)
        graph_blocks[BASIS * BASIS * cell + entry] = kept ? diffusion * weight * block[entry] : 0.0;
    for (uint value = 0; value < SUM_VALUES; value++)
        graph_sums[SUM_VALUES * cell + value] = 0.0;
}

// The disc a sphere shares with one of its neighbours, as its cell's face is measured.
struct Disc
{
    Sphere other;
    FaceDisc face;
    bool found;

    __init(Sphere own, uint neighbour)
    {
        other = Sphere(own.neighbour(neighbour));
        face = FaceDisc(own.placed, own.index, other.placed, other.index, FACE_SAMPLES);
        // A sphere wholly inside the other shares no disc with it.
        found = distance(own.placed.xyz, other.placed.xyz) > abs(own.placed.w - other.placed.w) && volume_of(other.index) > 0.0;
    }

    // Whether the two cells share a face at the disc's sample `pos`: no third sphere is
    // as near. Either side measures the others' distances against the first of the two's.
    bool shared(Sphere own, float3 pos)
    {
        return own.none_nearer(other.index, pos, own.index < other.index ? own.power(pos) : other.power(pos), true);
    }
};

// The flux through a face out of the cell: the fluence's jump times its weight less the
// two fields' mean slope, tested by the cell's monomials. The cell's own part goes to
// its block; the other's a sweep sums again from the face's samples.
[shader("compute")]
[numthreads(64, 1, 1)]
void measure_faces(uint3 thread: SV_DispatchThreadID)
{
    uint cell = thread_index(thread);
    if (!sphere_grown(cell) || !(volume_of(cell) > 0.0))
        return;
    Sphere own = Sphere(cell);
    float diffusion = 1.0 / (3.0 * graph_transport());
    float volume = volume_of(cell);
    float block[BASIS * BASIS] = {};
    for (uint n = 0; n < own.count; n++)
    {
        Disc disc = Disc(own, n);
        uint samples = 0;
        for (uint k = 0; k < FACE_SAMPLES && disc.found; k++)
            samples |= disc.shared(own, disc.face.sample(k)) ? 1u << k : 0;
        // A face needs two samples.
        if (countbits(samples) < 2)
            continue;
        float weight = disc.face.weight();
        float jump = JUMP_WEIGHT * weight * float(countbits(samples)) / min(volume, volume_of(disc.other.index));
        for (uint k = 0; k < FACE_SAMPLES; k++)
        {
            if ((samples >> k & 1) == 0)
                continue;
            Monomials tested = Monomials(disc.face.sample(k) - own.placed.xyz);
            for (uint column = 0; column < BASIS; column++)
            {
                float kept = diffusion * weight * (jump * tested.value[column] - 0.5 * dot(tested.slope[column], disc.face.normal));
                for (uint row = 0; row < BASIS; row++)
                    block[BASIS * row + column] += tested.value[row] * kept;
            }
        }
        uint at = NEIGHBOUR_VALUES * (own.first + n);
        graph_neighbours_target[at + NEIGHBOUR_SAMPLES] = samples;
        graph_neighbours_target[at + NEIGHBOUR_JUMP] = asuint(jump);
    }
    for (uint entry = 0; entry < BASIS * BASIS; entry++)
        graph_blocks[BASIS * BASIS * cell + entry] += block[entry];
}

// The faces a cut sphere's group has found, a cell of the sphere CUT_FACES_MAX slots:
// per slot one more than the cell past the face, zero for an empty slot, its samples'
// bits, and its jump's weight, zero for a face the cell does not keep. A bit a cell,
// set where a face of the cell found no slot.
static groupshared uint face_other[CUT_SITES_MAX * CUT_FACES_MAX];
static groupshared uint face_bits[2 * CUT_SITES_MAX * CUT_FACES_MAX];
static groupshared float face_jump[CUT_SITES_MAX * CUT_FACES_MAX];
static groupshared uint face_spills;
// Two cells of a sphere share no face where their sites lie farther apart than this
// many times the distance of the sphere's two nearest sites.
static const float CUT_PAIR_REACH = 2.1;
// A sample of the disc between two sites is on their face where every other site is
// farther than the first of the two by more than this share of the squared distance:
// sites of a pattern lie evenly, and a sample as far from three of them to rounding
// would be on the face or off it by the rounding.
static const float SPLIT_TIE = 1e-5;

// Sample `k` of the face that cell `own` of the group's sphere shares with the cell
// `other` is on the face: the face takes a slot of the cell's, the first from its
// hash's that is free or already its own.
void mark_face(uint own, uint other, uint k)
{
    uint slot = (other * HASH_STEP >> 16) % CUT_FACES_MAX;
    uint tried = 0;
    for (; tried < CUT_FACES_MAX; tried++)
    {
        uint held_before;
        InterlockedCompareExchange(face_other[CUT_FACES_MAX * own + slot], 0, other + 1, held_before);
        if (held_before == 0 || held_before == other + 1)
            break;
        slot = (slot + 1) % CUT_FACES_MAX;
    }
    if (tried == CUT_FACES_MAX)
        InterlockedOr(face_spills, 1u << own);
    else
        InterlockedOr(face_bits[2 * (CUT_FACES_MAX * own + slot) + k / 32], 1u << k % 32);
}

// The disc of the face that cell `own` of `sphere`'s `cells`, which its group holds,
// shares with the cell `other`: between the two sites where that is the sphere's own
// too, or else where the sphere's surface meets that of the other's sphere.
FaceDisc cut_face_disc(Sphere sphere, uint2 cells, uint own, uint other)
{
    uint sibling = other - graph.capacities.z - cells.x;
    if (sibling < cells.y)
        return FaceDisc(sphere.placed.xyz + sphere.placed.w * cut_sites_held[own], sphere.placed.xyz + sphere.placed.w * cut_sites_held[sibling], own < sibling);
    uint beside = other < graph.capacities.z ? other : graph_cut_owners_target[other - graph.capacities.z] & ((1u << CUT_OWNER_SITE_SHIFT) - 1);
    return FaceDisc(sphere.placed, sphere.index, cloud_spheres[beside], beside, face_samples(cells.y, cut_cells_of(beside).y));
}

// The cell of the group's sphere, of `count`, whose site is nearest `unit`, a point
// in the sphere's radii from its centre: the first of two as near.
uint cut_cell_at(float3 unit, uint count)
{
    uint site = 0;
    float least = FLOAT_MAX;
    for (uint other = 0; other < count; other++)
    {
        float3 from = unit - cut_sites_held[other];
        if (dot(from, from) < least)
        {
            least = dot(from, from);
            site = other;
        }
    }
    return site;
}

// Sample `k` of the disc where the surface of the group's `sphere`, of the cut cells
// `cells`, meets that of its neighbour `n`: where no third sphere is as near, it is
// on the face of the cells nearest it on either side.
void outer_sample(Sphere sphere, uint2 cells, uint n, uint k)
{
    Sphere other = Sphere(sphere.neighbour(n));
    // A sphere wholly inside the other shares no disc with it.
    if (!(distance(sphere.placed.xyz, other.placed.xyz) > abs(sphere.placed.w - other.placed.w)))
        return;
    uint2 other_cells = cut_cells_of(other.index);
    float3 pos = FaceDisc(sphere.placed, sphere.index, other.placed, other.index, face_samples(cells.y, other_cells.y)).sample(k);
    if (!sphere.none_nearer(other.index, pos, sphere.index < other.index ? sphere.power(pos) : other.power(pos), true))
        return;
    uint past = other.index;
    float least = FLOAT_MAX;
    for (uint site = 0; site < other_cells.y; site++)
    {
        float3 to = pos - graph_cells_target[GRAPH_CELL_VALUES * (graph.capacities.z + other_cells.x + site) + CELL_SITE].xyz;
        if (dot(to, to) < least)
        {
            least = dot(to, to);
            past = graph.capacities.z + other_cells.x + site;
        }
    }
    mark_face(cut_cell_at((pos - sphere.placed.xyz) / sphere.placed.w, cells.y), past, k);
}

// The faces of a cut sphere's cells, a group to the sphere. With the cells of the
// spheres that overlap it: the samples of the disc where the two surfaces meet that
// no third sphere is as near to, each given to the cell nearest it on either side.
// Between its own cells: the samples of the disc between two sites that lie in the
// sphere's ball, nearer those two sites than any other, where the sphere is the
// nearest; the other sites' distances are measured against the first of the two's. A
// thread takes every CUT_THREADS-th sample of the discs; a slot of the faces found,
// and a row of what a cell's faces give its block, is then a thread's.
[shader("compute")]
[numthreads(CUT_THREADS, 1, 1)]
void measure_cut_faces(uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    uint index = group.y * GROUP_ROW + group.x;
    if (!sphere_grown(index))
        return;
    uint2 cells = cut_cells_of(index);
    if (cells.y == 0)
        return;
    Sphere sphere = Sphere(index);
    hold_cut_site(cells, thread);
    for (uint slot = thread; slot < CUT_SITES_MAX * CUT_FACES_MAX; slot += CUT_THREADS)
    {
        face_other[slot] = 0;
        face_bits[2 * slot] = 0;
        face_bits[2 * slot + 1] = 0;
    }
    if (thread == 0)
        face_spills = 0;
    GroupMemoryBarrierWithGroupSync();
    float radius = sphere.placed.w;
    uint first_cell = graph.capacities.z + cells.x;
    // A disc's samples that every neighbour's has: those of a whole neighbour's.
    uint common = face_samples(cells.y, 0);
    for (uint item = thread; item < common * sphere.count; item += CUT_THREADS)
        outer_sample(sphere, cells, item / common, item % common);
    // A neighbour cut in more cells has more.
    for (uint n = thread; n < sphere.count; n += CUT_THREADS)
    {
        uint samples = face_samples(cells.y, cut_cells_of(sphere.neighbour(n)).y);
        for (uint k = common; k < samples; k++)
            outer_sample(sphere, cells, n, k);
    }
    float nearest = FLOAT_MAX;
    for (uint b = 1; b < cells.y; b++)
        for (uint a = 0; a < b; a++)
            nearest = min(nearest, distance(cut_sites_held[a], cut_sites_held[b]));
    for (uint item = thread; item < SPLIT_SAMPLES * cells.y * (cells.y - 1) / 2; item += CUT_THREADS)
    {
        // Pair `pair` of the sites, a before b: those of b come after all of the b before.
        uint pair = item / SPLIT_SAMPLES;
        uint k = item % SPLIT_SAMPLES;
        uint b = uint(0.5 + sqrt(0.25 + 2.0 * float(pair)));
        b += (b + 1) * b / 2 <= pair ? 1 : 0;
        b -= b * (b - 1) / 2 > pair ? 1 : 0;
        uint a = pair - b * (b - 1) / 2;
        float3 site = cut_sites_held[a];
        float3 other_site = cut_sites_held[b];
        // Too far apart, or the plane midway misses the ball.
        if (!(distance(site, other_site) <= CUT_PAIR_REACH * nearest) || !(abs(dot(0.5 * (site + other_site), normalize(other_site - site))) < 1.0))
            continue;
        float3 pos = FaceDisc(sphere.placed.xyz + radius * site, sphere.placed.xyz + radius * other_site, true).sample(k);
        float3 unit = (pos - sphere.placed.xyz) / radius;
        bool shared = dot(unit, unit) < 1.0;
        for (uint other = 0; other < cells.y && shared; other++)
        {
            float3 to = unit - cut_sites_held[other];
            shared = other == a || other == b || dot(to, to) > (1.0 + SPLIT_TIE) * dot(unit - site, unit - site);
        }
        if (!shared || !sphere.none_nearer(index, pos, sphere.power(pos), false))
            continue;
        mark_face(a, first_cell + b, k);
        mark_face(b, first_cell + a, k);
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint slot = thread; slot < CUT_FACES_MAX * cells.y; slot += CUT_THREADS)
    {
        uint own = slot / CUT_FACES_MAX;
        uint key = face_other[slot];
        uint count = countbits(face_bits[2 * slot]) + countbits(face_bits[2 * slot + 1]);
        float volume = volume_of(first_cell + own);
        float jump = 0.0;
        // A face needs two samples, and a cell either side.
        if (count >= 2 && volume > 0.0 && volume_of(key - 1) > 0.0)
            jump = JUMP_WEIGHT * cut_face_disc(sphere, cells, own, key - 1).weight() * float(count) / min(volume, volume_of(key - 1));
        face_jump[slot] = jump;
        uint at = CUT_FACE_VALUES * (CUT_FACES_MAX * cells.x + slot);
        graph_cut_faces_target[at] = jump > 0.0 ? key : 0;
        graph_cut_faces_target[at + CUT_FACE_SAMPLES] = face_bits[2 * slot];
        graph_cut_faces_target[at + CUT_FACE_SAMPLES + 1] = face_bits[2 * slot + 1];
        graph_cut_faces_target[at + CUT_FACE_JUMP] = asuint(jump);
    }
    GroupMemoryBarrierWithGroupSync();
    float diffusion = 1.0 / (3.0 * graph_transport());
    for (uint job = thread; job < BASIS * cells.y; job += CUT_THREADS)
    {
        uint own = job / BASIS;
        uint row = job % BASIS;
        float3 site = sphere.placed.xyz + radius * cut_sites_held[own];
        float added[BASIS] = {};
        for (uint slot = CUT_FACES_MAX * own; slot < CUT_FACES_MAX * (own + 1); slot++)
        {
            if (!(face_jump[slot] > 0.0))
                continue;
            FaceDisc disc = cut_face_disc(sphere, cells, own, face_other[slot] - 1);
            float weight = diffusion * disc.weight();
            for (uint word = 0; word < 2; word++)
            {
                for (uint bits = face_bits[2 * slot + word]; bits != 0; bits &= bits - 1)
                {
                    Monomials tested = Monomials(disc.sample(32 * word + firstbitlow(bits)) - site);
                    for (uint column = 0; column < BASIS; column++)
                        added[column] += tested.value[row] * weight * (face_jump[slot] * tested.value[column] - 0.5 * dot(tested.slope[column], disc.normal));
                }
            }
        }
        for (uint column = 0; column < BASIS; column++)
            graph_blocks[BASIS * (BASIS * (first_cell + own) + row) + column] += added[column];
    }
    if (thread == 0 && face_spills != 0)
        InterlockedAdd(graph_counters_target[COUNTER_CUT_FACE_SPILLS], countbits(face_spills));
}

// A sphere a ray crosses: where it enters and leaves it along the ray, and the sphere's
// power distance at t along the ray, t * t + slope * t + offset. A ray that starts
// inside a sphere does not cross it.
struct Crossed
{
    bool hit;
    float entry;
    float exit;
    float slope;
    float offset;

    __init(float4 sphere, float3 origin, float3 dir)
    {
        float3 from = origin - sphere.xyz;
        float b = dot(from, dir);
        offset = dot(from, from) - sphere.w * sphere.w;
        slope = 2.0 * b;
        float discriminant = b * b - offset;
        float root = sqrt(max(discriminant, 0.0));
        entry = -b - root;
        exit = -b + root;
        hit = discriminant >= 0.0 && entry > 0.0;
    }
};

// The spheres a cell's rays are likeliest to meet, held by its group so that a ray
// tests them without reading the lists: each sphere within the rays' reach that the
// lists of the HELD_CELLS cells nearest the cell's site name, at every level, once,
// at a place found by its hash. HELD_MAX is a whole number of the bins' words, and
// HELD_LISTS no more than a word's bits.
static const uint HELD_MAX = 256;
static const uint HELD_SIDE = 2;
static const uint HELD_CELLS = HELD_SIDE * HELD_SIDE * HELD_SIDE;
static const uint HELD_LISTS = LIST_LEVELS * HELD_CELLS;
static groupshared uint held_index[HELD_MAX];
static groupshared float4 held_sphere[HELD_MAX];
// Where each of those lists starts past its count, and the count.
static groupshared uint held_first[HELD_LISTS];
static groupshared uint held_count[HELD_LISTS];
// A bit a list, set where a sphere of it found no place: that list is read as ever.
static groupshared uint held_short;
// A ray tests only the held spheres that may lie its way: the directions out of the
// site fall in bins, squares of the octahedral map, and per bin a bit a held sphere
// tells whether a ray of the cell with a direction of the bin can meet it.
static const uint BIN_SIDE = 8;
static const uint BINS = BIN_SIDE * BIN_SIDE;
static const uint BIN_WORDS = HELD_MAX / 32;
static groupshared uint held_towards[BINS * BIN_WORDS];
// What a bin's cone is widened by, as a cosine: a direction is put in its bin and the
// bin's corners in the cone by different arithmetic.
static const float BIN_SLACK = 1e-4;

// A direction's place on the octahedral map's square, -1 to 1 an axis.
float2 octahedral(float3 dir)
{
    float3 p = dir / (abs(dir.x) + abs(dir.y) + abs(dir.z));
    return p.z >= 0.0 ? p.xy : (1.0 - abs(p.yx)) * select(p.xy >= 0.0, float2(1.0), float2(-1.0));
}

float3 octahedral_direction(float2 at)
{
    float3 p = float3(at, 1.0 - abs(at.x) - abs(at.y));
    float fold = max(-p.z, 0.0);
    p.xy -= select(p.xy >= 0.0, float2(fold), float2(-fold));
    return normalize(p);
}

uint direction_bin(float3 dir)
{
    uint2 square = min(uint2((0.5 * octahedral(dir) + 0.5) * float(BIN_SIDE)), BIN_SIDE - 1);
    return BIN_SIDE * square.y + square.x;
}

// A cone that holds a bin's directions: its axis, and in w its half angle's cosine. A
// bin is one or two flat pieces of the octahedron whose corners are its square's, so
// the direction of it farthest from an axis among them is a corner's.
float4 bin_cone(uint bin)
{
    float2 low = float2(bin % BIN_SIDE, bin / BIN_SIDE) * (2.0 / float(BIN_SIDE)) - 1.0;
    float3 corners[4];
    float3 axis = 0.0;
    for (uint corner = 0; corner < 4; corner++)
    {
        corners[corner] = octahedral_direction(low + float2(corner & 1, corner >> 1) * (2.0 / float(BIN_SIDE)));
        axis += corners[corner];
    }
    axis = normalize(axis);
    float cosine = 1.0;
    for (uint corner = 0; corner < 4; corner++)
        cosine = min(cosine, dot(axis, corners[corner]));
    return float4(axis, cosine);
}

// The lists a cell's group holds: at each level those of the HELD_SIDE cells an axis
// nearest the cell's site, in its cascade.
struct HeldLists
{
    bool found;
    uint cascade;
    // The site, in the cascade's bricks.
    float3 site;
    uint short;

    __init(float3 pos)
    {
        cascade = cascade_of(pos, 0);
        found = cascade < bricks.size.y;
        site = (pos - bricks.corners[min(cascade, bricks.size.y - 1)].xyz) / brick_edge(cascade);
        short = 0;
    }

    // The first of the held cells of `level`.
    uint3 low(uint level)
    {
        return uint3(clamp(int3(round(site / float(1u << level))) - int(HELD_SIDE / 2), 0, int((bricks.size.x >> level) - HELD_SIDE)));
    }

    // Which of the lists is that of `cell` at `level` of `of_cascade`, HELD_LISTS
    // where it is not held.
    uint list(uint of_cascade, uint level, uint3 cell)
    {
        uint3 from = cell - low(level);
        if (!found || of_cascade != cascade || any(from >= HELD_SIDE))
            return HELD_LISTS;
        uint held = HELD_CELLS * level + from.x + HELD_SIDE * (from.y + HELD_SIDE * from.z);
        return (short >> held & 1) == 0 ? held : HELD_LISTS;
    }
};

// Makes `other`, placed at `placed`, the sphere the ray enters first at or past `t`
// where it is entered sooner than `nearest`.
void ask(uint other, float4 placed, float3 origin, float3 dir, float t, inout float nearest, inout uint entered)
{
    Crossed crossed = Crossed(placed, origin, dir);
    if (crossed.hit && crossed.entry >= t && crossed.entry < nearest)
    {
        nearest = crossed.entry;
        entered = other;
    }
}

// The sphere other than `self` that the ray enters first at or past `t` while outside
// every sphere, and where, in `t`; NO_SPHERE where it meets none within the rays'
// reach. The spheres the group holds are asked first, or else the neighbours of
// `near`, the sphere the ray has just left: the ray is then followed only as far as
// the nearest of them. A sphere is among those of the cells that hold the brick the
// ray enters it in, and a cell's list is read once, for all of the ray that lies in
// the cell, where the group does not hold it.
uint next_entered(float3 origin, float3 dir, uint self, Sphere near, HeldLists lists, inout float t)
{
    uint entered = NO_SPHERE;
    float nearest = graph.reach.x;
    uint bin = direction_bin(dir);
    for (uint word = 0; word < (lists.found ? BIN_WORDS : 0); word++)
    {
        for (uint bits = held_towards[BIN_WORDS * bin + word]; bits != 0; bits &= bits - 1)
        {
            uint place = 32 * word + firstbitlow(bits);
            ask(held_index[place], held_sphere[place], origin, dir, t, nearest, entered);
        }
    }
    for (uint n = 0; n < (lists.found ? 0 : near.count); n++)
    {
        uint other = near.neighbour(n);
        if (other != self)
            ask(other, cloud_spheres[other], origin, dir, t, nearest, entered);
    }
    // Where the ray leaves the cell of each level whose list it has read.
    float read_until[LIST_LEVELS];
    for (uint level = 0; level < LIST_LEVELS; level++)
        read_until[level] = t;
    for (BrickWalk walk = BrickWalk(origin, dir, t, 0); walk.active() && walk.start < nearest; walk.advance())
    {
        if (walk.word == 0)
            continue;
        for (uint level = 0; level < LIST_LEVELS; level++)
        {
            if (walk.start < read_until[level])
                continue;
            uint3 cell = walk.place() >> level;
            float edge = brick_edge(walk.cascade) * float(1u << level);
            float3 low = bricks.corners[walk.cascade].xyz + float3(cell) * edge;
            float3 leaves = select(crosses(dir), (select(dir > 0.0, low + edge, low) - origin) / dir, float3(FLOAT_MAX));
            read_until[level] = max(min(min(leaves.x, leaves.y), leaves.z), walk.stop);
            if (lists.list(walk.cascade, level, cell) < HELD_LISTS)
                continue;
            uint list = list_start(list_heads[list_cell(walk.cascade, level, cell)]);
            uint listed = list_spheres[list];
            for (uint k = 0; k < listed; k++)
            {
                uint other = list_spheres[list + 1 + k];
                if (other != self)
                    ask(other, cloud_spheres[other], origin, dir, t, nearest, entered);
            }
        }
    }
    if (entered != NO_SPHERE)
        t = nearest;
    return entered;
}

// A cell's rays, a thread each: FAN_RAYS to each of its sphere's SURFACE_POINTS.
static const uint FAN_THREADS = SURFACE_POINTS * FAN_RAYS;
// The points of a cut sphere's surface, to `cut_spread` of its cells, and the most a
// sphere has: CUT_SITES_MAX to the two thirds of them.
static const uint CUT_SURFACE_POINTS = 48;
static const uint SURFACE_POINTS_MAX = 9 * CUT_SURFACE_POINTS;
// The stretches a ray is followed through: the last takes all the light left, as a
// wall.
static const uint RAY_STRETCHES = 4;
// No ray's weight in its fan reaches this.
static const float FAN_WEIGHT_MAX = 2.0 / float(FAN_RAYS);
// A cell's rays add to its sums as they go, many at once, so a sum is a whole number
// of steps: as many to the unit as keep the sum of all its rays' weights in 31 bits.
static const float SHARE_STEPS = float(1u << 31) / (float(FAN_THREADS) * FAN_WEIGHT_MAX);
// Per slot of the cell's exchanges, one more than the cell the light leaves, zero for
// none.
static groupshared uint slot_source[EXCHANGES_MAX];
// Per slot, and then for the light whose source found no slot: its share of the light
// arriving at the points it reaches, times each monomial of the vector to the point
// from the cell's site, in radii, the first being one.
static const uint SLOT_SPILLED = EXCHANGES_MAX;
static groupshared uint slot_sums[(EXCHANGES_MAX + 1) * BASIS];
// Per monomial of that vector, and harmonic: the rays' shares of a sky of that
// harmonic there, short of pi.
static groupshared uint sky_sums[BASIS * HARMONICS];
// A bit a point of the sphere's surface, set where it is exposed and the cell's.
static const uint POINT_WORDS = (SURFACE_POINTS_MAX + 31) / 32;
static groupshared uint exposed_points[POINT_WORDS];

bool exposed(uint point)
{
    return (exposed_points[point / 32] >> point % 32 & 1) != 0;
}

uint exposed_count()
{
    uint count = 0;
    for (uint word = 0; word < POINT_WORDS; word++)
        count += countbits(exposed_points[word]);
    return count;
}

// The `n`-th of the exposed points, in their order.
uint nth_exposed(uint n)
{
    for (uint word = 0; word < POINT_WORDS; word++)
    {
        uint bits = exposed_points[word];
        if (n >= countbits(bits))
        {
            n -= countbits(bits);
            continue;
        }
        for (; n > 0; n--)
            bits &= bits - 1;
        return 32 * word + firstbitlow(bits);
    }
    return 0;
}

// The threads that each write one thing of a cell once its rays are walked: a slot
// of its exchanges; a harmonic of the sky on its exposed points; a row of what those
// points' leak adds to its block; and the points' count.
static const uint JOB_SKY = EXCHANGES_MAX;
static const uint JOB_LEAK = JOB_SKY + HARMONICS;
static const uint JOB_EXPOSED = JOB_LEAK + BASIS;

// Ray `ray`'s direction out of the surface whose normal is `normal`, and in w its
// weight in its point's fan: the rays of a point are taken in turn from the upper half
// of a spiral over the sphere, about the normal, each weighed by its cosine with it
// over the fan's sum.
float4 fan_ray(uint ray, float3 normal)
{
    uint of_set = (ray / FAN_RAYS + ray % FAN_RAYS * (FAN_SET / FAN_RAYS)) % FAN_SET;
    return float4(local_to_world(fibonacci(of_set, 2 * FAN_SET), normal), (1.0 - (2.0 * float(of_set) + 1.0) / float(2 * FAN_SET)) * FAN_WEIGHT_MAX);
}

// `value` in a sum's steps, `per_unit` to the unit: one below zero wraps, as a sum of
// them wraps back.
uint steps(float value, float per_unit)
{
    return uint(int(round(value * per_unit)));
}

float summed(uint sum, float per_unit)
{
    return float(int(sum)) / per_unit;
}

// A thread's share of emptying a cell's group before its rays: the sums, the points
// and the held spheres; and the lists the group holds for the cell's `sphere`.
HeldLists fans_begin(Sphere sphere, uint thread)
{
    if (thread < EXCHANGES_MAX)
        slot_source[thread] = 0;
    for (uint sum = thread; sum < (EXCHANGES_MAX + 1) * BASIS; sum += FAN_THREADS)
        slot_sums[sum] = 0;
    if (thread < BASIS * HARMONICS)
        sky_sums[thread] = 0;
    if (thread < POINT_WORDS)
        exposed_points[thread] = 0;
    if (thread == 0)
        held_short = 0;
    for (uint place = thread; place < HELD_MAX; place += FAN_THREADS)
        held_index[place] = NO_SPHERE;
    HeldLists lists = HeldLists(sphere.placed.xyz);
    if (thread < HELD_LISTS)
    {
        uint level = thread / HELD_CELLS;
        uint3 held_cell = lists.low(level) + uint3(thread, thread / HELD_SIDE, thread / (HELD_SIDE * HELD_SIDE)) % HELD_SIDE;
        uint head = lists.found ? list_start(list_heads[list_cell(lists.cascade, level, held_cell)]) : 0;
        held_first[thread] = head + 1;
        held_count[thread] = list_spheres[head];
    }
    return lists;
}

// A thread's share of holding the spheres `sphere`'s rays may meet: the listed spheres
// are shared out among the threads, list after list.
void fans_hold(Sphere sphere, uint thread)
{
    float start = (1.0 + FAN_OFFSET) * sphere.placed.w;
    uint list = 0;
    uint before = 0;
    for (uint listed = thread;; listed += FAN_THREADS)
    {
        while (list < HELD_LISTS && listed - before >= held_count[list])
            before += held_count[list++];
        if (list == HELD_LISTS)
            break;
        uint other = list_spheres[held_first[list] + listed - before];
        float4 placed = cloud_spheres[other];
        // No ray from `start` off the site meets it within the rays' reach.
        if (other == sphere.index || !(distance(placed.xyz, sphere.placed.xyz) - placed.w - start < graph.reach.x))
            continue;
        uint place = (other * HASH_STEP >> 16) % HELD_MAX;
        uint tried = 0;
        for (; tried < HELD_MAX; tried++)
        {
            uint held_before;
            InterlockedCompareExchange(held_index[place], NO_SPHERE, other, held_before);
            if (held_before == NO_SPHERE)
                held_sphere[place] = placed;
            if (held_before == NO_SPHERE || held_before == other)
                break;
            place = (place + 1) % HELD_MAX;
        }
        if (tried == HELD_MAX)
            InterlockedOr(held_short, 1u << list);
    }
}

// A thread's share of sorting the held spheres into the bins of directions out of
// `sphere` that may meet them.
void fans_bin(Sphere sphere, uint thread)
{
    if (thread >= BINS)
        return;
    float start = (1.0 + FAN_OFFSET) * sphere.placed.w;
    float4 cone = bin_cone(thread);
    float cone_sine = sqrt(1.0 - cone.w * cone.w);
    for (uint word = 0; word < BIN_WORDS; word++)
    {
        uint bits = 0;
        for (uint bit = 0; bit < 32; bit++)
        {
            if (held_index[32 * word + bit] == NO_SPHERE)
                continue;
            // A ray from `start` off the site that meets the sphere runs within
            // `start` of the ray from the site alongside it, which then meets the
            // sphere widened by as much.
            float4 placed = held_sphere[32 * word + bit];
            float3 towards = placed.xyz - sphere.placed.xyz;
            float apart = length(towards);
            float sine = (placed.w + start) / apart;
            bool met = !(sine < 1.0) || dot(cone.xyz, towards) >= apart * (sqrt(1.0 - sine * sine) * cone.w - sine * cone_sine - BIN_SLACK);
            bits |= met ? 1u << bit : 0;
        }
        held_towards[BIN_WORDS * thread + word] = bits;
    }
}

// The cell that the light a ray's stretch through the sphere `owner` gives comes
// from: the sphere's whole one, or of a cut sphere's that with a volume whose site is
// nearest `pos`, where the stretch's light comes from at the mean; the whole one where
// none has a volume, as a cut cell without one has no numbers of the frame's.
uint stretch_source(uint owner, float3 pos)
{
    uint2 cells = graph.reach.z > 0.0 ? cut_cells_of(owner) : 0;
    uint source = owner;
    float least = FLOAT_MAX;
    for (uint site = 0; site < cells.y; site++)
    {
        float4 placed = graph_cells_target[GRAPH_CELL_VALUES * (graph.capacities.z + cells.x + site) + CELL_SITE];
        float3 to = pos - placed.xyz;
        if (placed.w > 0.0 && dot(to, to) < least)
        {
            least = dot(to, to);
            source = graph.capacities.z + cells.x + site;
        }
    }
    return source;
}

// Walks ray `ray` of the fan of the point of `sphere`'s surface along `normal`, for
// the cell whose field's monomials at the point, the vector from its site in radii,
// are `unit`: the ray goes on through the spheres it meets, each stretch of it in the
// part of the sphere nearest by the power distance. A stretch gives what a medium of
// the transport extinction emits along it and passes what lies before it, and the sky
// what is left; all of it is added to the group's sums, `per_unit` steps to the unit.
void walk_fan_ray(Sphere sphere, HeldLists lists, float3 normal, uint ray_index, Monomials unit, float per_unit)
{
    float transport = graph_transport();
    float3 origin = sphere.placed.xyz + (1.0 + FAN_OFFSET) * sphere.placed.w * normal;
    float4 ray = fan_ray(ray_index, normal);
    float3 dir = ray.xyz;
    float t = 0.0;
    float passed = 1.0;
    uint owner = NO_SPHERE;
    Sphere held = sphere;
    for (uint stretch = 0; stretch < RAY_STRETCHES; stretch++)
    {
        if (owner == NO_SPHERE)
        {
            owner = next_entered(origin, dir, sphere.index, held, lists, t);
            if (owner == NO_SPHERE)
                break;
        }
        held = Sphere(owner);
        Crossed own_crossing = Crossed(held.placed, origin, dir);
        // The stretch ends where the ray leaves the sphere, or sooner where
        // another's power distance falls below its own: the two differ by a line
        // in t, and only a sphere that overlaps this one can cross it inside.
        float end = own_crossing.exit;
        uint taker = NO_SPHERE;
        for (uint n = 0; n < held.count; n++)
        {
            uint other = held.neighbour(n);
            Crossed crossed = Crossed(cloud_spheres[other], origin, dir);
            if (other == sphere.index || !crossed.hit || !(crossed.slope < own_crossing.slope))
                continue;
            float crossing = (crossed.offset - own_crossing.offset) / (own_crossing.slope - crossed.slope);
            if (crossing > t && crossing < end)
            {
                end = crossing;
                taker = other;
            }
        }
        float depth = transport * (end - t);
        float kept = stretch + 1 < RAY_STRETCHES ? exp(-depth) : 0.0;
        // Where the stretch's light comes from at the mean, as a share of its length:
        // 1 / depth - 1 / (exp(depth) - 1), by its series where that cancels.
        float mean = depth < 0.1 ? 0.5 - depth / 12.0 : 1.0 / depth - 1.0 / (exp(depth) - 1.0);
        uint source = stretch_source(owner, origin + (t + mean * (end - t)) * dir);
        // The stretch's cell takes a slot: the first from its hash's that is free or
        // already its own.
        uint slot = (source * HASH_STEP >> 16) % EXCHANGES_MAX;
        uint tried = 0;
        for (; tried < EXCHANGES_MAX; tried++)
        {
            uint held_before;
            InterlockedCompareExchange(slot_source[slot], 0, source + 1, held_before);
            if (held_before == 0 || held_before == source + 1)
                break;
            slot = (slot + 1) % EXCHANGES_MAX;
        }
        slot = tried < EXCHANGES_MAX ? slot : SLOT_SPILLED;
        float share = ray.w * passed * (1.0 - kept);
        for (uint row = 0; row < BASIS; row++)
            InterlockedAdd(slot_sums[BASIS * slot + row], steps(share * unit.value[row], per_unit));
        passed *= kept;
        t = end;
        owner = taker;
        if (taker == NO_SPHERE)
        {
            // Left through its surface, where its power distance is zero: into
            // the sphere nearest there, if any holds the point.
            float least = own_crossing.slope * t + own_crossing.offset;
            for (uint n = 0; n < held.count; n++)
            {
                uint other = held.neighbour(n);
                Crossed crossed = Crossed(cloud_spheres[other], origin, dir);
                float distance = crossed.slope * t + crossed.offset;
                if (other != sphere.index && crossed.hit && crossed.entry < t && t < crossed.exit && distance < least)
                {
                    least = distance;
                    owner = other;
                }
            }
        }
    }
    // What is left of the ray sees the sky.
    float harmonics[HARMONICS] = sh_basis<2>(dir);
    for (uint row = 0; row < BASIS; row++)
        for (uint harmonic = 0; harmonic < HARMONICS; harmonic++)
            InterlockedAdd(sky_sums[HARMONICS * row + harmonic], steps(ray.w * passed * unit.value[row] * harmonics[harmonic], per_unit));
}

// A thread's share of writing what the group's sums hold for `cell`, of `sphere`,
// whose site lies `site` radii from the sphere's centre, the sphere's surface having
// `points` points: a thread a job.
void write_fans(uint cell, Sphere sphere, float3 site, uint points, uint thread, float per_unit)
{
    uint slots = EXCHANGE_VALUES * EXCHANGES_MAX * cell;
    float area = 4.0 * PI * sphere.placed.w * sphere.placed.w / float(points);
    if (thread < EXCHANGES_MAX)
    {
        // Past the most a cell keeps, the light counts as leaving the cell it sees
        // most.
        uint most = 0;
        // The slots taken are written first, in their order: those before this one,
        // and all of them.
        uint2 taken = 0;
        for (uint slot = 0; slot < EXCHANGES_MAX; slot++)
        {
            most = slot_sums[BASIS * slot] > slot_sums[BASIS * most] ? slot : most;
            taken += slot_source[slot] != 0 ? uint2(slot < thread ? 1 : 0, 1) : 0;
        }
        if (thread >= taken.y)
            graph_exchanges_target[slots + EXCHANGE_VALUES * thread] = 0.0;
        uint at = slots + EXCHANGE_VALUES * taken.x;
        for (uint row = 0; row < (slot_source[thread] != 0 ? BASIS : 0); row++)
        {
            float sum = summed(slot_sums[BASIS * thread + row] + (thread == most ? slot_sums[BASIS * SLOT_SPILLED + row] : 0), per_unit);
            graph_exchanges_target[at + 1 + row] = 2.0 * area * monomial_scale(row, sphere.placed.w) * sum;
            if (row == 0)
            {
                graph_exchanges_target[at] = asfloat(slot_source[thread]);
                graph_exchanges_target[at + EXCHANGE_SHARE] = sum;
            }
        }
        if (thread == 0 && slot_sums[BASIS * SLOT_SPILLED] != 0)
            InterlockedAdd(graph_counters_target[COUNTER_EXCHANGE_SPILLS], 1);
    }
    else if (thread < JOB_LEAK)
    {
        // Pi times the cosine-weighted mean radiance is the light arriving.
        uint harmonic = thread - JOB_SKY;
        for (uint row = 0; row < BASIS; row++)
            graph_sums[SUM_VALUES * cell + SUM_SKY + HARMONICS * row + harmonic] = 2.0 * area * monomial_scale(row, sphere.placed.w) * PI * summed(sky_sums[HARMONICS * row + harmonic], per_unit);
        graph_sums[SUM_VALUES * cell + SUM_ARRIVING + harmonic] = PI * summed(sky_sums[harmonic], per_unit);
    }
    else if (thread < JOB_EXPOSED)
    {
        // The points leak half the fluence there.
        uint row = thread - JOB_LEAK;
        float leak[BASIS] = {};
        float sum = 0.0;
        for (uint word = 0; word < POINT_WORDS; word++)
        {
            for (uint bits = exposed_points[word]; bits != 0; bits &= bits - 1)
            {
                Monomials at = Monomials(sphere.placed.w * (fibonacci(32 * word + firstbitlow(bits), points) - site));
                for (uint column = 0; column < BASIS; column++)
                    leak[column] += at.value[row] * 0.5 * area * at.value[column];
                sum += at.value[row];
            }
        }
        for (uint column = 0; column < BASIS; column++)
            graph_blocks[BASIS * (BASIS * cell + row) + column] += leak[column];
        graph_sums[SUM_VALUES * cell + row] = sum;
    }
    else if (thread == JOB_EXPOSED)
    {
        graph_sums[SUM_VALUES * cell + SUM_EXPOSED] = float(exposed_count());
    }
}

// The exposed points of a cell and their fans, a thread to a ray, which adds what it
// finds to the cell's sums, so that it keeps little and many are in flight.
[shader("compute")]
[numthreads(FAN_THREADS, 1, 1)]
void measure_fans(uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    uint cell = group.y * GROUP_ROW + group.x;
    if (!sphere_grown(cell) || !(volume_of(cell) > 0.0))
    {
        if (thread < EXCHANGES_MAX && cell < pool.counts.x * CLOUD_SPHERES_MAX)
            graph_exchanges_target[EXCHANGE_VALUES * (EXCHANGES_MAX * cell + thread)] = 0.0;
        return;
    }
    Sphere sphere = Sphere(cell);
    HeldLists lists = fans_begin(sphere, thread);
    GroupMemoryBarrierWithGroupSync();
    if (thread < SURFACE_POINTS && sphere.none_nearer(sphere.index, sphere.placed.xyz + sphere.placed.w * fibonacci(thread, SURFACE_POINTS), 0.0, false))
        InterlockedOr(exposed_points[thread / 32], 1u << thread % 32);
    fans_hold(sphere, thread);
    GroupMemoryBarrierWithGroupSync();
    lists.short = held_short;
    fans_bin(sphere, thread);
    GroupMemoryBarrierWithGroupSync();
    // A cut sphere's whole cell serves the first stage of the solve alone: it takes
    // one ray of each point's fan, a different one from point to point.
    bool cut = cut_cells_of(cell).y > 0;
    if (exposed(thread / FAN_RAYS) && (!cut || thread % FAN_RAYS == (thread / FAN_RAYS) % FAN_RAYS))
    {
        float3 normal = fibonacci(thread / FAN_RAYS, SURFACE_POINTS);
        walk_fan_ray(sphere, lists, normal, thread, Monomials(normal), cut ? float(FAN_RAYS) * SHARE_STEPS : SHARE_STEPS);
    }
    GroupMemoryBarrierWithGroupSync();
    write_fans(cell, sphere, 0.0, SURFACE_POINTS, thread, SHARE_STEPS);
}

// A cut cell among its sphere's.
struct CutCell
{
    // Its sphere's place, that sphere's cut cells as `cut_cells_of` gives them, and
    // which of them it is.
    uint sphere;
    uint2 cells;
    uint own;
    // Whether the frame made it.
    bool found;

    // The cut cells' `cut`-th.
    __init(uint cut)
    {
        uint word = graph_cut_owners_target[min(cut, graph.capacities.y - 1)];
        sphere = min(word & ((1u << CUT_OWNER_SITE_SHIFT) - 1), graph.capacities.z - 1);
        cells = cut_cells_of(sphere);
        own = cut - cells.x;
        // A word a frame before this one left names a sphere whose cells are others now.
        found = cut < min(graph_counters_target[COUNTER_CUT_CELLS], graph.capacities.y) && sphere_grown(sphere) && own < cells.y;
    }
};

// The exposed points of a cut cell and their fans, a group to the cell: of the points
// of its sphere's surface, those nearest its site among the sphere's that no other
// sphere holds. Its rays are its points' in their order, a thread taking every
// FAN_THREADS-th, so that the threads walk theirs together.
[shader("compute")]
[numthreads(FAN_THREADS, 1, 1)]
void measure_cut_fans(uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    uint cut = group.y * GROUP_ROW + group.x;
    CutCell placed = CutCell(cut);
    uint cell = graph.capacities.z + cut;
    if (!placed.found || !(volume_of(cell) > 0.0))
        return;
    Sphere sphere = Sphere(placed.sphere);
    hold_cut_site(placed.cells, thread);
    HeldLists lists = fans_begin(sphere, thread);
    GroupMemoryBarrierWithGroupSync();
    uint points = CUT_SURFACE_POINTS * cut_spread(placed.cells.y);
    float3 site = cut_sites_held[placed.own];
    for (uint point = thread; point < points; point += FAN_THREADS)
    {
        float3 normal = fibonacci(point, points);
        if (cut_cell_at(normal, placed.cells.y) == placed.own && sphere.none_nearer(sphere.index, sphere.placed.xyz + sphere.placed.w * normal, 0.0, false))
            InterlockedOr(exposed_points[point / 32], 1u << point % 32);
    }
    fans_hold(sphere, thread);
    GroupMemoryBarrierWithGroupSync();
    lists.short = held_short;
    fans_bin(sphere, thread);
    GroupMemoryBarrierWithGroupSync();
    // Every point of the sphere may be the cell's, and a monomial is 4 at most, a
    // point lying within two radii of a site.
    float per_unit = float(1u << 31) / (4.0 * float(FAN_RAYS * points) * FAN_WEIGHT_MAX);
    for (uint ray = thread; ray < FAN_RAYS * exposed_count(); ray += FAN_THREADS)
    {
        uint point = nth_exposed(ray / FAN_RAYS);
        float3 normal = fibonacci(point, points);
        walk_fan_ray(sphere, lists, normal, FAN_RAYS * point + ray % FAN_RAYS, Monomials(normal - site), per_unit);
    }
    GroupMemoryBarrierWithGroupSync();
    write_fans(cell, sphere, site, points, thread, per_unit);
}

// The inverse of the first `size` rows and columns of `block`, in place, by
// Gauss-Jordan elimination with partial pivoting; all zero where it has none, so that
// a cell without it stays unlit. `scale` holds what each monomial is divided by for
// the elimination, so that its pivots are of one size.
void invert(inout float block[BASIS * BASIS], uint size, float scale[BASIS])
{
    for (uint row = 0; row < size; row++)
        for (uint column = 0; column < size; column++)
            block[BASIS * row + column] /= scale[row] * scale[column];
    // The row each column's pivot was swapped in from.
    uint swapped[BASIS];
    bool singular = false;
    for (uint column = 0; column < size && !singular; column++)
    {
        uint pivot = column;
        for (uint row = column + 1; row < size; row++)
        {
            if (abs(block[BASIS * row + column]) > abs(block[BASIS * pivot + column]))
                pivot = row;
        }
        swapped[column] = pivot;
        singular = !(abs(block[BASIS * pivot + column]) > 0.0);
        if (singular)
            break;
        for (uint k = 0; k < size; k++)
        {
            float held = block[BASIS * pivot + k];
            block[BASIS * pivot + k] = block[BASIS * column + k];
            block[BASIS * column + k] = held;
        }
        float scaled = 1.0 / block[BASIS * column + column];
        block[BASIS * column + column] = 1.0;
        for (uint k = 0; k < size; k++)
            block[BASIS * column + k] *= scaled;
        for (uint row = 0; row < size; row++)
        {
            if (row == column)
                continue;
            float factor = block[BASIS * row + column];
            block[BASIS * row + column] = 0.0;
            for (uint k = 0; k < size; k++)
                block[BASIS * row + k] -= factor * block[BASIS * column + k];
        }
    }
    // The rows' swaps, undone on the inverse's columns, last first.
    for (uint back = 0; back < size && !singular; back++)
    {
        uint column = size - 1 - back;
        for (uint row = 0; row < size; row++)
        {
            float held = block[BASIS * row + swapped[column]];
            block[BASIS * row + swapped[column]] = block[BASIS * row + column];
            block[BASIS * row + column] = held;
        }
    }
    for (uint row = 0; row < size; row++)
        for (uint column = 0; column < size; column++)
            block[BASIS * row + column] = singular ? 0.0 : block[BASIS * row + column] / (scale[row] * scale[column]);
}

// Where the sun's equation `column` lies in a row of GRAPH_ROW_VALUES.
uint row_place(uint column)
{
    return column < GRAPH_LINEAR + 3 ? column : column + 1;
}

// `cell`'s equations solved, its sphere of `radius` and of `points` points over its
// surface: what a unit given to each gives each of the cell's numbers. The light
// leaving is half the fluence's mean over the exposed points, less the mean light
// arriving there, which a sweep takes off.
void solve_cell(uint cell, float radius, uint points)
{
    uint statics = GRAPH_CELL_VALUES * cell;
    float scale[BASIS] = { 1.0, radius, radius, radius, radius * radius, radius * radius, radius * radius, radius * radius, radius * radius, radius * radius };
    float exposed = graph_sums[SUM_VALUES * cell + SUM_EXPOSED];
    // The sky's equations first, then the sun's, each in the one copy of the block.
    float inverse[BASIS * BASIS];
    for (uint entry = 0; entry < BASIS * BASIS; entry++)
        inverse[entry] = graph_blocks[BASIS * BASIS * cell + entry];
    invert(inverse, GRAPH_LINEAR, scale);
    for (uint k = 0; k < GRAPH_LINEAR; k++)
    {
        float leaving = 0.0;
        for (uint row = 0; row < GRAPH_LINEAR; row++)
        {
            graph_cells_target[statics + CELL_SKY + row][k] = inverse[BASIS * row + k];
            leaving += exposed > 0.0 ? 0.5 * graph_sums[SUM_VALUES * cell + row] / exposed * inverse[BASIS * row + k] : 0.0;
        }
        graph_cells_target[statics + CELL_SKY + UNKNOWN_LEAVING][k] = leaving;
    }
    for (uint entry = 0; entry < BASIS * BASIS; entry++)
        inverse[entry] = graph_blocks[BASIS * BASIS * cell + entry];
    invert(inverse, BASIS, scale);
    for (uint k = 0; k < BASIS; k++)
    {
        uint at = row_place(k);
        float leaving = 0.0;
        for (uint row = 0; row < BASIS; row++)
        {
            uint number = row < UNKNOWN_LEAVING ? row : row + 1;
            graph_cells_target[statics + CELL_SOLVE + GRAPH_ROW_VALUES * number + at / 4][at % 4] = inverse[BASIS * row + k];
            leaving += exposed > 0.0 ? 0.5 * graph_sums[SUM_VALUES * cell + row] / exposed * inverse[BASIS * row + k] : 0.0;
        }
        graph_cells_target[statics + CELL_SOLVE + GRAPH_ROW_VALUES * UNKNOWN_LEAVING + at / 4][at % 4] = leaving;
    }
    float radius_squared = radius * radius;
    graph_cells_target[statics + CELL_EXPOSED] = float4(exposed > 0.0 ? 1.0 / exposed : 0.0, 4.0 * PI * radius_squared / float(points), 0.0, 0.0);
}

// A thread to a place of the pool.
[shader("compute")]
[numthreads(64, 1, 1)]
void solve_cells(uint3 thread: SV_DispatchThreadID)
{
    uint cell = thread_index(thread);
    for (uint value = CELL_SOLVE; value < GRAPH_CELL_VALUES; value++)
        graph_cells_target[GRAPH_CELL_VALUES * cell + value] = 0.0;
    if (sphere_grown(cell) && volume_of(cell) > 0.0)
        solve_cell(cell, cloud_spheres[cell].w, SURFACE_POINTS);
}

// A thread to a cut cell.
[shader("compute")]
[numthreads(64, 1, 1)]
void solve_cut_cells(uint3 thread: SV_DispatchThreadID)
{
    uint cut = thread_index(thread);
    CutCell placed = CutCell(cut);
    if (cut < graph.capacities.y && placed.found && volume_of(graph.capacities.z + cut) > 0.0)
        solve_cell(graph.capacities.z + cut, cloud_spheres[placed.sphere].w, CUT_SURFACE_POINTS * cut_spread(placed.cells.y));
}

// The lines towards the sun through a sphere that its cell's deposit is summed along,
// a thread each.
static const uint SUN_LINES = 64;
// The stretches a line's part in a cell is taken in, each the same share of the light
// a cell all of cloud would take.
static const uint DEPOSIT_STRETCHES = 4;
// Per line, the sun's deposit times each monomial, summed over the line's parts.
static groupshared float line_deposit[SUN_LINES * BASIS];

// The part of [low, high] where at_zero + slope t is not below zero.
void clip(inout float low, inout float high, float at_zero, float slope)
{
    if (slope > 0.0)
        low = max(low, -at_zero / slope);
    else if (slope < 0.0)
        high = min(high, -at_zero / slope);
    else if (at_zero < 0.0)
        high = low;
}

// Where the light a stretch of even cloud takes of a beam lies, from its lit end: x
// the mean and y the variance, in the stretch's length and its square, for a stretch
// of optical depth `depth`.
float2 taken_place(float depth)
{
    // Each is a difference of two terms near 1 / depth or its square: below this the
    // series' next terms, depth cubed over 720 and its fourth power over 6048, are
    // less than a float's rounding of them.
    if (depth < 0.1)
        return float2(0.5 - depth / 12.0, 1.0 / 12.0 - depth * depth / 240.0);
    float kept = exp(-depth);
    return float2(1.0 / depth - kept / (1.0 - kept), 1.0 / (depth * depth) - kept / ((1.0 - kept) * (1.0 - kept)));
}

// The cloud ahead of `end` along the line through `through` towards the sun, into
// `walked`: in x the cloud ahead of the line's last end, and in y where that end
// lies, FLOAT_MAX before the line's first.
void walk_ahead(float3 through, float end, float transport, inout float2 walked)
{
    if (!(walked.y > end))
        return;
    float3 sun = frame.sun_direction.xyz;
    walked.x += brick_optical_depth(through + end * sun, sun, 0, transport, walked.y - end, bench.medium.w - walked.x, 0.5);
    walked.y = end;
}

// What the cloud along the line between `walked`'s end and `end`, farther from the
// sun, takes of the beam: x where along the line that light lies in the mean, y the
// light per unit of the line's share of the sun's disc, and z its variance along the
// line. It is what the beam loses there, by the cloud the bricks hold, so that a line
// gives the light it loses whatever the billows put along it, and it lies as in cloud
// of the stretch's mean density, which a cell all of cloud has.
float3 deposit_stretch(float3 through, float end, float transport, inout float2 walked)
{
    float length = walked.y - end;
    if (!(walked.x <= bench.medium.w) || !(length > 0.0))
        return 0.0;
    float before = walked.x;
    float lit = walked.y;
    walk_ahead(through, end, transport, walked);
    float depth = walked.x - before;
    float2 place = taken_place(depth);
    return float3(lit - place.x * length, exp(-before) * (1.0 - exp(-depth)), place.y * length * length);
}

// A deposit's light times each monomial about the cell's site: the monomials at `at`,
// the light's mean place from the site, and for those of the second order half their
// second derivative along the sun's line times `spread`, the light's variance there.
void add_deposit(inout float deposit[BASIS], float3 at, float light, float spread)
{
    float3 sun = frame.sun_direction.xyz;
    Monomials here = Monomials(at);
    float curve[BASIS] = { 0.0, 0.0, 0.0, 0.0, sun.x * sun.x, sun.y * sun.y, sun.z * sun.z, sun.x * sun.y, sun.y * sun.z, sun.z * sun.x };
    for (uint row = 0; row < BASIS; row++)
        deposit[row] += light * (here.value[row] + spread * curve[row]);
}

// How far past its surface the bricks may hold a sphere's cloud: as far as its billows
// rise, and a voxel more, over which the voxels' filter spreads the cloud's edge.
float cloud_rise(uint index)
{
    uint cascade = min(cascade_of(cloud_spheres[index].xyz, 0), bricks.size.y - 1);
    return sphere_bands[index].y + brick_edge(cascade) / float(BRICK_VOXELS);
}

// A sphere's line towards the sun: one of `lines` that share evenly the disc the sun
// sees of the sphere with its billows, which reach `rise` past its surface. The part
// the sphere holds of it is that nearer the sphere than any other by the power
// distance, each bound a plane, and within it the part inside the sphere's own
// surface, which may be none.
struct SunLine
{
    // From the sphere's centre to the line, across the sun.
    float3 across;
    float low;
    float high;
    float inner_low;
    float inner_high;
    // The line's share of the disc.
    float share;

    __init(Sphere sphere, float rise, uint line, uint lines)
    {
        float3 sun = frame.sun_direction.xyz;
        float radius = sphere.placed.w;
        float reach = radius + rise;
        across = reach * local_to_world(disc_point(line, lines), sun);
        float out = sqrt(max(reach * reach - dot(across, across), 0.0));
        low = -out;
        high = out;
        float power = dot(across, across) - radius * radius;
        for (uint n = 0; n < sphere.count; n++)
        {
            float4 other = cloud_spheres[sphere.neighbour(n)];
            float3 to = sphere.placed.xyz + across - other.xyz;
            clip(low, high, dot(to, to) - other.w * other.w - power, 2.0 * dot(sun, sphere.placed.xyz - other.xyz));
        }
        float half = sqrt(max(-power, 0.0));
        inner_high = clamp(half, low, max(low, high));
        inner_low = clamp(-half, low, inner_high);
        share = PI * reach * reach / float(lines);
    }

    // The point `t` along the line from the sphere's centre, no farther out than
    // `radius`: the light the billows take outside the sphere is its surface's.
    float3 at(float t, float radius)
    {
        float3 point = across + t * frame.sun_direction.xyz;
        float away = length(point);
        return away > radius ? point * (radius / away) : point;
    }
};

// The sky's part of row `row` of what the frame gives `cell`'s equations, in yzw: its
// radiance to order 2 on the cell's exposed points, zero where it is off.
float4 sky_given(uint cell, uint row)
{
    float4 given = 0.0;
    for (uint h = 0; h < HARMONICS && row <= UNKNOWN_LEAVING && (bench.options.z & CLOUD_BENCH_SKY) != 0; h++)
        given.yzw += graph_sums[SUM_VALUES * cell + (row < UNKNOWN_LEAVING ? SUM_SKY + HARMONICS * row : SUM_ARRIVING) + h] * bench_sun.Load(int3(1 + h, 0, 0)).rgb;
    return given;
}

// What the frame gives a cell's equations. The sun's deposit times each monomial, over
// the cell: along `SunLine`s spread by a Fibonacci spiral, each giving what the beam
// loses to the bricks' cloud along its part, so that a line's light passes the billows
// and every sphere's cloud as they are and none of it is lost or made. The part inside
// the sphere is taken in stretches, the billows past either end each as one, their
// light the surface's. A thread walks one line from the sun's end back; a row of the
// cell's is then a thread's.
[shader("compute")]
[numthreads(SUN_LINES, 1, 1)]
void gather_deposits(uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    uint cell = group.y * GROUP_ROW + group.x;
    if (!sphere_grown(cell) || !(volume_of(cell) > 0.0))
    {
        if (thread < GRAPH_UNKNOWNS && cell < pool.counts.x * CLOUD_SPHERES_MAX)
            graph_given_target[GRAPH_UNKNOWNS * cell + thread] = 0.0;
        return;
    }
    Sphere sphere = Sphere(cell);
    float3 sun = frame.sun_direction.xyz;
    float transport = graph_transport();
    float radius = sphere.placed.w;
    SunLine line = SunLine(sphere, cloud_rise(cell), thread, SUN_LINES);
    float deposit[BASIS] = {};
    if (line.high > line.low && (bench.options.z & CLOUD_BENCH_SUN) != 0)
    {
        float3 through = sphere.placed.xyz + line.across;
        float2 walked = float2(0.0, FLOAT_MAX);
        walk_ahead(through, line.high, transport, walked);
        float3 billows = deposit_stretch(through, line.inner_high, transport, walked);
        add_deposit(deposit, line.at(billows.x, radius), line.share * billows.y, 0.0);
        float taken = 1.0 - exp(-transport * (line.inner_high - line.inner_low));
        for (uint part = 1; part <= DEPOSIT_STRETCHES; part++)
        {
            float end = part < DEPOSIT_STRETCHES ? line.inner_high + log(1.0 - taken * float(part) / float(DEPOSIT_STRETCHES)) / transport : line.inner_low;
            float3 stretch = deposit_stretch(through, end, transport, walked);
            add_deposit(deposit, line.across + stretch.x * sun, line.share * stretch.y, stretch.z);
        }
        billows = deposit_stretch(through, line.low, transport, walked);
        add_deposit(deposit, line.at(billows.x, radius), line.share * billows.y, 0.0);
    }
    for (uint row = 0; row < BASIS; row++)
        line_deposit[BASIS * thread + row] = deposit[row];
    GroupMemoryBarrierWithGroupSync();
    if (thread >= GRAPH_UNKNOWNS)
        return;
    float4 given = 0.0;
    // The sun's numbers of the row: one up to UNKNOWN_LEAVING, three past it.
    uint first = thread < UNKNOWN_LEAVING ? thread : 3 * thread - 11;
    for (uint part = 0; part < (thread < UNKNOWN_LEAVING ? 1 : 3) && thread != UNKNOWN_LEAVING; part++)
        for (uint line = 0; line < SUN_LINES; line++)
            given[part] += line_deposit[BASIS * line + first + part];
    graph_given_target[GRAPH_UNKNOWNS * cell + thread] = given + sky_given(cell, thread);
}

// Of the `count` sites the group holds, the one nearest `at`, in radii from the
// sphere's centre.
uint cut_site_nearest(float3 at, uint count)
{
    uint site = 0;
    float least = FLOAT_MAX;
    for (uint other = 0; other < count; other++)
    {
        float3 to = at - cut_sites_held[other];
        if (dot(to, to) < least)
        {
            least = dot(to, to);
            site = other;
        }
    }
    return site;
}

// `light`, in steps, at the point `at` of the sphere's surface, in radii from its
// centre, to the sums of the cell that holds it.
void add_cut_deposit(float3 at, uint count, float light)
{
    if (!(light > 0.0))
        return;
    uint site = cut_site_nearest(at, count);
    float deposit[BASIS] = {};
    add_deposit(deposit, at - cut_sites_held[site], light, 0.0);
    for (uint row = 0; row < BASIS; row++)
        InterlockedAdd(cut_sums[BASIS * site + row], uint(int(round(deposit[row]))));
}

// The lines towards the sun through a cut sphere, to `cut_spread` of its cells.
static const uint CUT_SUN_LINES = 16;
// The least of a line a cell is given, in the sphere's radii: a cell is found by a
// point this far into it.
static const float CUT_PART_MIN = 1e-4;

// What the frame gives the equations of a cut sphere's cells: the sun's deposit along
// lines through the sphere as through a whole one, the part of each in the sphere's
// own cloud shared out among the cells, a cell's the part nearest its site, which the
// planes midway to the other sites bound. A line's parts are taken from the sun's end
// back, so that the cloud ahead is walked once for them all and no farther than light
// goes; the billows past a line's ends give the cell that holds the surface there. A
// thread takes every CUT_THREADS-th line and adds what its stretches give each cell to
// the group's sums, the monomials in radii; a row of a cell's is then a thread's.
[shader("compute")]
[numthreads(CUT_THREADS, 1, 1)]
void gather_cut_deposits(uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    uint index = group.y * GROUP_ROW + group.x;
    if (!sphere_grown(index))
        return;
    uint2 cells = cut_cells_of(index);
    if (cells.y == 0)
        return;
    Sphere sphere = Sphere(index);
    hold_cut_site(cells, thread);
    GroupMemoryBarrierWithGroupSync();
    float3 sun = frame.sun_direction.xyz;
    float transport = graph_transport();
    float radius = sphere.placed.w;
    uint lines = CUT_SUN_LINES * cut_spread(cells.y);
    // A line gives its cells no more light than the beam holds, and a monomial with its
    // variance's part is under 5, a point lying within two radii of a site and a
    // stretch being no longer: steps that let the sum over every line fit a word.
    float steps = float(1u << 31) / (5.0 * float(lines));
    float rise = cloud_rise(index);
    for (uint number = thread; number < lines && (bench.options.z & CLOUD_BENCH_SUN) != 0; number += CUT_THREADS)
    {
        SunLine line = SunLine(sphere, rise, number, lines);
        if (!(line.high > line.low))
            continue;
        float3 through = sphere.placed.xyz + line.across;
        float3 unit = line.across / radius;
        float2 walked = float2(0.0, FLOAT_MAX);
        walk_ahead(through, line.high, transport, walked);
        float3 billows = deposit_stretch(through, line.inner_high, transport, walked);
        add_cut_deposit(line.at(billows.x, radius) / radius, cells.y, billows.y * steps);
        // In radii along the line: what is left of its part inside the sphere, from its
        // end away from the sun.
        float2 left = float2(line.inner_low, line.inner_high) / radius;
        while (left.y - left.x > CUT_PART_MIN && walked.x <= bench.medium.w)
        {
            // The cell the line is in just short of what is left of it.
            uint site = cut_site_nearest(unit + (left.y - CUT_PART_MIN) * sun, cells.y);
            // The squared distance to a site along the line is the line's own square
            // and a line in t, so one site is the nearer of two on one side of a t.
            float3 from = unit - cut_sites_held[site];
            float2 part = left;
            for (uint other = 0; other < cells.y; other++)
            {
                float3 from_other = unit - cut_sites_held[other];
                if (other != site)
                    clip(part.x, part.y, dot(from_other, from_other) - dot(from, from), 2.0 * dot(cut_sites_held[site] - cut_sites_held[other], sun));
            }
            part.x = min(part.x, left.y - CUT_PART_MIN);
            float taken = 1.0 - exp(-transport * radius * (left.y - part.x));
            float deposit[BASIS] = {};
            for (uint k = 1; k <= DEPOSIT_STRETCHES; k++)
            {
                float end = k < DEPOSIT_STRETCHES ? radius * left.y + log(1.0 - taken * float(k) / float(DEPOSIT_STRETCHES)) / transport : radius * part.x;
                float3 stretch = deposit_stretch(through, end, transport, walked);
                add_deposit(deposit, from + stretch.x / radius * sun, stretch.y * steps, stretch.z / (radius * radius));
            }
            for (uint row = 0; row < BASIS; row++)
                InterlockedAdd(cut_sums[BASIS * site + row], uint(int(round(deposit[row]))));
            left.y = part.x;
        }
        billows = deposit_stretch(through, line.low, transport, walked);
        add_cut_deposit(line.at(billows.x, radius) / radius, cells.y, billows.y * steps);
    }
    GroupMemoryBarrierWithGroupSync();
    float share = PI * (radius + rise) * (radius + rise) / float(lines);
    for (uint job = thread; job < GRAPH_UNKNOWNS * cells.y; job += CUT_THREADS)
    {
        uint site = job / GRAPH_UNKNOWNS;
        uint row = job % GRAPH_UNKNOWNS;
        uint cell = graph.capacities.z + cells.x + site;
        float4 given = 0.0;
        // The sun's numbers of the row: one up to UNKNOWN_LEAVING, three past it.
        uint first = row < UNKNOWN_LEAVING ? row : 3 * row - 11;
        for (uint part = 0; part < (row < UNKNOWN_LEAVING ? 1 : 3) && row != UNKNOWN_LEAVING; part++)
            given[part] = share * monomial_scale(first + part, radius) * float(int(cut_sums[BASIS * site + first + part])) / steps;
        graph_given_target[GRAPH_UNKNOWNS * cell + row] = volume_of(cell) > 0.0 ? given + sky_given(cell, row) : 0.0;
    }
}
