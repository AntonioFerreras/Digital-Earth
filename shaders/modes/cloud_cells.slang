// The cells the sphere light solves over (clouds/sphere_graph.slang), measured each
// frame from the frame's spheres alone, a thread to a sphere's place in the pool, in
// this order:
//
//     clear_cells       no sphere has neighbours yet
//     count_neighbours  per sphere, how many spheres' balls overlap its own
//     place_neighbours  each sphere's range of the neighbours' pool
//     fill_neighbours   the neighbours themselves
//     measure_volumes   each cell's volume, and its field's diffusion through it
//     measure_faces     the faces a cell shares with its neighbours' cells
//     measure_fans      a cell's exposed points and what their rays end on, a group of
//                       threads to a cell, a thread to a ray
//     solve_cells       each cell's own equations, solved
//     gather_deposits   what the frame's sun and sky give each cell's equations, a
//                       group of threads to a cell, a thread to a line towards the sun
//
// A sphere finds the others by the lists (clouds/sphere_lists.slang). Everything of a
// cell's equations that the cells alone decide is summed and solved for the cell's
// own unknowns here, so that a sweep only adds up what the frame and the other cells
// give them.

import atmosphere.phase;
import clouds.bench_frame;
import clouds.brick_map;
import clouds.cloud_record;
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
// Per cell, BASIS rows of BASIS: its own equations as they depend on its own unknowns.
RWStructuredBuffer<float> graph_blocks;
// Per cell, SUM_VALUES: the monomials summed over its exposed points and their count;
// then per first-order monomial and harmonic what a sky of that harmonic gives its
// equations, and per harmonic the light of it arriving at its exposed points.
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
static const uint SUM_VALUES = BASIS + 1 + GRAPH_LINEAR * HARMONICS + HARMONICS;
static const uint SUM_EXPOSED = BASIS;
static const uint SUM_SKY = BASIS + 1;
static const uint SUM_ARRIVING = SUM_SKY + GRAPH_LINEAR * HARMONICS;
static const uint NO_SPHERE = 0xffffffff;
// The groups of the kernel a group to a cell lie in rows of this many, as a dispatch
// holds 65,535 along an axis at most.
static const uint GROUP_ROW = 1u << 10;

// Points of a sphere's ball that measure its cell, and of its surface that may be
// exposed; the rays of each exposed point, taken in turn from a set that spreads over
// the half of directions out of the surface; and the samples of the disc where two
// spheres' surfaces meet.
static const uint MEASURE_POINTS = 128;
static const uint SURFACE_POINTS = 48;
static const uint FAN_RAYS = 4;
static const uint FAN_SET = 16;
static const uint CUT_SAMPLES = 7;
// The weight of the fluence's jump across a face next to its mean slope there.
static const float JUMP_WEIGHT = 2.0;
static const float FAN_OFFSET = 1e-4;
// A cell with fewer points than it has equations is left out.
static const uint CELL_POINTS_MIN = BASIS;
// The golden angle, and the step of Roberts' sequence, the plastic number's inverse,
// as a share of 2^32.
static const float GOLDEN_ANGLE = PI * (3.0 - sqrt(5.0));
static const uint R1_STEP = 3242174889;

// Direction `index` of `count` spread evenly over the sphere by a Fibonacci spiral,
// from +z to -z.
float3 fibonacci(uint index, uint count)
{
    float i = float(index) + 0.5;
    float z = 1.0 - 2.0 * i / float(count);
    float ring = sqrt(1.0 - z * z);
    return float3(ring * cos(i * GOLDEN_ANGLE), ring * sin(i * GOLDEN_ANGLE), z);
}

// Point `k` of `count` spread evenly through the unit ball: the spiral's directions
// with radii by Roberts' sequence.
float3 ball_point(uint k, uint count)
{
    float share = float(0x80000000u + k * R1_STEP) / 4294967296.0;
    return pow(share, 1.0 / 3.0) * fibonacci(k, count);
}

// Point `k` of `count` spread evenly over the unit disc, in the plane square to z.
float3 disc_point(uint k, uint count)
{
    float radius = sqrt((float(k) + 0.5) / float(count));
    return float3(radius * cos(float(k) * GOLDEN_ANGLE), radius * sin(float(k) * GOLDEN_ANGLE), 0.0);
}

// The monomials at the offset `d` from a cell's site, and their gradients there.
struct Monomials
{
    float value[BASIS];
    float3 slope[BASIS];

    __init(float3 d)
    {
        value = { 1.0, d.x, d.y, d.z, d.x * d.x, d.y * d.y, d.z * d.z, d.x * d.y, d.y * d.z, d.z * d.x };
        slope = { float3(0.0), float3(1.0, 0.0, 0.0), float3(0.0, 1.0, 0.0), float3(0.0, 0.0, 1.0), float3(2.0 * d.x, 0.0, 0.0),
                  float3(0.0, 2.0 * d.y, 0.0), float3(0.0, 0.0, 2.0 * d.z), float3(d.y, d.x, 0.0), float3(0.0, d.z, d.y), float3(d.z, 0.0, d.x) };
    }
};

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
    float2 band = sphere_bands[index];
    for (uint cascade = 0; cascade < bricks.size.y; cascade++)
    {
        float3 corner = bricks.corners[cascade].xyz;
        float3 centre = sphere.xyz - corner;
        uint own = list_level(cascade, sphere_reach(sphere, band, brick_edge(cascade)));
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

// The disc where the surface of a sphere's neighbour meets its own, on the plane of
// equal power distance, which holds the face the two cells share.
struct Disc
{
    Sphere other;
    float3 centre;
    // Out of the cell.
    float3 normal;
    // The samples are laid out about the normal out of the first of the two spheres, so
    // that both sides find the same ones.
    float3 axis;
    float radius;
    bool found;

    __init(Sphere own, uint neighbour)
    {
        other = Sphere(own.neighbour(neighbour));
        float3 between = other.placed.xyz - own.placed.xyz;
        float apart = length(between);
        normal = between / apart;
        axis = own.index < other.index ? normal : -normal;
        float plane = (apart * apart + own.placed.w * own.placed.w - other.placed.w * other.placed.w) / (2.0 * apart);
        centre = own.placed.xyz + plane * normal;
        radius = sqrt(max(own.placed.w * own.placed.w - plane * plane, 0.0));
        // A sphere wholly inside the other shares no disc with it.
        found = apart > abs(own.placed.w - other.placed.w) && volume_of(other.index) > 0.0;
    }

    float3 sample(uint k)
    {
        return centre + local_to_world(radius * disc_point(k, CUT_SAMPLES), axis);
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
        for (uint k = 0; k < CUT_SAMPLES && disc.found; k++)
            samples |= disc.shared(own, disc.sample(k)) ? 1u << k : 0;
        // A face needs two samples.
        if (countbits(samples) < 2)
            continue;
        float weight = PI * disc.radius * disc.radius / float(CUT_SAMPLES);
        float jump = JUMP_WEIGHT * weight * float(countbits(samples)) / min(volume, volume_of(disc.other.index));
        for (uint k = 0; k < CUT_SAMPLES; k++)
        {
            if ((samples >> k & 1) == 0)
                continue;
            Monomials tested = Monomials(disc.sample(k) - own.placed.xyz);
            for (uint column = 0; column < BASIS; column++)
            {
                float kept = diffusion * weight * (jump * tested.value[column] - 0.5 * dot(tested.slope[column], disc.normal));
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

// The sphere other than `self` that the ray enters first at or past `t` while outside
// every sphere, and where, in `t`; NO_SPHERE where it meets none within the rays'
// reach. The neighbours of `near`, the sphere the ray has just left, are asked first:
// the ray is then followed only as far as the nearest of them. A sphere is among those
// of the cells that hold the brick the ray enters it in, and a cell's list is read
// once, for all of the ray that lies in the cell.
uint next_entered(float3 origin, float3 dir, uint self, Sphere near, inout float t)
{
    uint entered = NO_SPHERE;
    float nearest = graph.reach.x;
    for (uint n = 0; n < near.count; n++)
    {
        uint other = near.neighbour(n);
        Crossed crossed = Crossed(cloud_spheres[other], origin, dir);
        if (other != self && crossed.hit && crossed.entry >= t && crossed.entry < nearest)
        {
            nearest = crossed.entry;
            entered = other;
        }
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
            uint list = list_start(list_heads[list_cell(walk.cascade, level, cell)]);
            uint listed = list_spheres[list];
            for (uint k = 0; k < listed; k++)
            {
                uint other = list_spheres[list + 1 + k];
                Crossed crossed = Crossed(cloud_spheres[other], origin, dir);
                if (other != self && crossed.hit && crossed.entry >= t && crossed.entry < nearest)
                {
                    nearest = crossed.entry;
                    entered = other;
                }
            }
        }
    }
    if (entered != NO_SPHERE)
        t = nearest;
    return entered;
}

// A cell's rays, a thread each: FAN_RAYS to each of its sphere's SURFACE_POINTS.
static const uint FAN_THREADS = SURFACE_POINTS * FAN_RAYS;
// The stretches a ray is followed through: the last takes all the light left, as a
// wall.
static const uint RAY_STRETCHES = 4;
// In place of a slot, for a stretch whose cell found none free.
static const uint SPILLED = 0xfffffffe;
// Per stretch of each ray, the sphere it lies in, NO_SPHERE past the ray's last, then
// that sphere's slot among the cell's exchanges; and its share of the light arriving
// at the ray's point, the ray's weight in its fan counted in.
static groupshared uint ray_source[FAN_THREADS * RAY_STRETCHES];
static groupshared float ray_share[FAN_THREADS * RAY_STRETCHES];
// Per ray, the share of it that sees the sky; below zero where its point is not
// exposed.
static groupshared float ray_sky[FAN_THREADS];
// Per slot of the cell's exchanges, one more than the cell the light leaves, zero for
// none, and the light's share.
static groupshared uint slot_source[EXCHANGES_MAX];
static groupshared float slot_share[EXCHANGES_MAX];
static groupshared uint spilled;

// The threads that each sum one thing over a cell's rays, once they are walked: a
// slot of its exchanges; a harmonic of the sky on its exposed points; a row of what
// those points' leak adds to its block; and the points' count.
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
    return float4(local_to_world(fibonacci(of_set, 2 * FAN_SET), normal), (1.0 - (2.0 * float(of_set) + 1.0) / float(2 * FAN_SET)) * 2.0 / float(FAN_RAYS));
}

// What the light of share `share` arriving at the surface point at `offset` from a
// cell's site adds to the cell's equations, of area `area` a point, into `given`.
void give(inout float given[BASIS], float3 offset, float area, float share)
{
    Monomials at = Monomials(offset);
    for (uint row = 0; row < BASIS; row++)
        given[row] += 2.0 * area * at.value[row] * share;
}

// The exposed points of a cell and their fans. A ray goes on through the spheres it
// meets, each stretch of it in the part of the sphere nearest by the power distance: a
// stretch gives what a medium of the transport extinction emits along it and passes
// what lies before it, and the sky what is left. A thread walks one ray and keeps
// little by it, so that many are in flight; the cell's sums over its rays are then
// each a thread's.
[shader("compute")]
[numthreads(FAN_THREADS, 1, 1)]
void measure_fans(uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    uint cell = group.y * GROUP_ROW + group.x;
    uint slots = EXCHANGE_VALUES * EXCHANGES_MAX * cell;
    if (!sphere_grown(cell) || !(volume_of(cell) > 0.0))
    {
        if (thread < EXCHANGES_MAX && cell < pool.counts.x * CLOUD_SPHERES_MAX)
            graph_exchanges_target[slots + EXCHANGE_VALUES * thread] = 0.0;
        return;
    }
    Sphere sphere = Sphere(cell);
    float transport = graph_transport();
    float area = 4.0 * PI * sphere.placed.w * sphere.placed.w / float(SURFACE_POINTS);
    if (thread < EXCHANGES_MAX)
        slot_source[thread] = 0;
    if (thread == 0)
        spilled = 0;
    for (uint stretch = 0; stretch < RAY_STRETCHES; stretch++)
        ray_source[RAY_STRETCHES * thread + stretch] = NO_SPHERE;
    float3 normal = fibonacci(thread / FAN_RAYS, SURFACE_POINTS);
    bool exposed = sphere.none_nearer(sphere.index, sphere.placed.xyz + sphere.placed.w * normal, 0.0, false);
    float sky_share = exposed ? 1.0 : -1.0;
    if (exposed)
    {
        float3 origin = sphere.placed.xyz + (1.0 + FAN_OFFSET) * sphere.placed.w * normal;
        float4 ray = fan_ray(thread, normal);
        float3 dir = ray.xyz;
        float t = 0.0;
        float passed = 1.0;
        uint owner = NO_SPHERE;
        Sphere held = sphere;
        for (uint stretch = 0; stretch < RAY_STRETCHES; stretch++)
        {
            if (owner == NO_SPHERE)
            {
                owner = next_entered(origin, dir, sphere.index, held, t);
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
            float kept = stretch + 1 < RAY_STRETCHES ? exp(-transport * (end - t)) : 0.0;
            ray_source[RAY_STRETCHES * thread + stretch] = owner;
            ray_share[RAY_STRETCHES * thread + stretch] = ray.w * passed * (1.0 - kept);
            sky_share -= passed * (1.0 - kept);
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
    }
    ray_sky[thread] = exposed ? max(sky_share, 0.0) : -1.0;
    GroupMemoryBarrierWithGroupSync();
    // Each stretch's sphere takes a slot: the first that is free or already its own.
    for (uint stretch = 0; stretch < RAY_STRETCHES; stretch++)
    {
        uint source = ray_source[RAY_STRETCHES * thread + stretch];
        if (source == NO_SPHERE)
            continue;
        uint slot = 0;
        for (; slot < EXCHANGES_MAX; slot++)
        {
            uint held_before;
            InterlockedCompareExchange(slot_source[slot], 0, source + 1, held_before);
            if (held_before == 0 || held_before == source + 1)
                break;
        }
        ray_source[RAY_STRETCHES * thread + stretch] = slot < EXCHANGES_MAX ? slot : SPILLED;
        if (slot == EXCHANGES_MAX)
            spilled = 1;
    }
    GroupMemoryBarrierWithGroupSync();
    if (thread < EXCHANGES_MAX)
    {
        float given[BASIS] = {};
        float share = 0.0;
        for (uint entry = 0; entry < FAN_THREADS * RAY_STRETCHES; entry++)
        {
            if (ray_source[entry] != thread)
                continue;
            give(given, sphere.placed.w * fibonacci(entry / (RAY_STRETCHES * FAN_RAYS), SURFACE_POINTS), area, ray_share[entry]);
            share += ray_share[entry];
        }
        slot_share[thread] = share;
        uint at = slots + EXCHANGE_VALUES * thread;
        graph_exchanges_target[at] = asfloat(slot_source[thread]);
        for (uint row = 0; row < BASIS; row++)
            graph_exchanges_target[at + 1 + row] = given[row];
        graph_exchanges_target[at + EXCHANGE_SHARE] = share;
    }
    else if (thread < JOB_LEAK)
    {
        // Pi times the cosine-weighted mean radiance is the light arriving.
        uint harmonic = thread - JOB_SKY;
        float sky[GRAPH_LINEAR] = {};
        float arriving = 0.0;
        for (uint walked = 0; walked < FAN_THREADS; walked++)
        {
            if (!(ray_sky[walked] > 0.0))
                continue;
            float3 out_of = fibonacci(walked / FAN_RAYS, SURFACE_POINTS);
            float4 ray = fan_ray(walked, out_of);
            float light = PI * ray.w * ray_sky[walked] * sh_basis<2>(ray.xyz)[harmonic];
            float4 tested = float4(1.0, sphere.placed.w * out_of);
            for (uint row = 0; row < GRAPH_LINEAR; row++)
                sky[row] += 2.0 * area * tested[row] * light;
            arriving += light;
        }
        for (uint row = 0; row < GRAPH_LINEAR; row++)
            graph_sums[SUM_VALUES * cell + SUM_SKY + HARMONICS * row + harmonic] = sky[row];
        graph_sums[SUM_VALUES * cell + SUM_ARRIVING + harmonic] = arriving;
    }
    else if (thread < JOB_EXPOSED)
    {
        // The points leak half the fluence there.
        uint row = thread - JOB_LEAK;
        float leak[BASIS] = {};
        float summed = 0.0;
        for (uint point = 0; point < SURFACE_POINTS; point++)
        {
            if (ray_sky[FAN_RAYS * point] < 0.0)
                continue;
            Monomials at = Monomials(sphere.placed.w * fibonacci(point, SURFACE_POINTS));
            for (uint column = 0; column < BASIS; column++)
                leak[column] += at.value[row] * 0.5 * area * at.value[column];
            summed += at.value[row];
        }
        for (uint column = 0; column < BASIS; column++)
            graph_blocks[BASIS * (BASIS * cell + row) + column] += leak[column];
        graph_sums[SUM_VALUES * cell + row] = summed;
    }
    else if (thread == JOB_EXPOSED)
    {
        uint count = 0;
        for (uint point = 0; point < SURFACE_POINTS; point++)
            count += ray_sky[FAN_RAYS * point] < 0.0 ? 0 : 1;
        graph_sums[SUM_VALUES * cell + SUM_EXPOSED] = float(count);
    }
    GroupMemoryBarrierWithGroupSync();
    // Past the most a cell keeps, the light counts as leaving the cell it sees most.
    if (thread == 0 && spilled != 0)
    {
        uint most = 0;
        for (uint slot = 1; slot < EXCHANGES_MAX; slot++)
            most = slot_share[slot] > slot_share[most] ? slot : most;
        float given[BASIS] = {};
        float share = 0.0;
        for (uint entry = 0; entry < FAN_THREADS * RAY_STRETCHES; entry++)
        {
            if (ray_source[entry] != SPILLED)
                continue;
            give(given, sphere.placed.w * fibonacci(entry / (RAY_STRETCHES * FAN_RAYS), SURFACE_POINTS), area, ray_share[entry]);
            share += ray_share[entry];
        }
        uint at = slots + EXCHANGE_VALUES * most;
        for (uint row = 0; row < BASIS; row++)
            graph_exchanges_target[at + 1 + row] += given[row];
        graph_exchanges_target[at + EXCHANGE_SHARE] += share;
        InterlockedAdd(graph_counters_target[COUNTER_EXCHANGE_SPILLS], 1);
    }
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

// A cell's equations solved: what a unit given to each gives each of the cell's
// numbers. The light leaving is half the fluence's mean over the exposed points, less
// the mean light arriving there, which a sweep takes off.
[shader("compute")]
[numthreads(64, 1, 1)]
void solve_cells(uint3 thread: SV_DispatchThreadID)
{
    uint cell = thread_index(thread);
    uint statics = GRAPH_CELL_VALUES * cell;
    for (uint value = CELL_SOLVE; value < GRAPH_CELL_VALUES; value++)
        graph_cells_target[statics + value] = 0.0;
    if (!sphere_grown(cell) || !(volume_of(cell) > 0.0))
        return;
    float radius = cloud_spheres[cell].w;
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
    graph_cells_target[statics + CELL_EXPOSED] = float4(exposed > 0.0 ? 1.0 / exposed : 0.0, 4.0 * PI * radius_squared / float(SURFACE_POINTS), 0.0, 0.0);
}

// The lines towards the sun through a sphere that its cell's deposit is summed along,
// a thread each.
static const uint SUN_LINES = 64;
// The Gauss-Legendre rule of 4 nodes over [-1, 1]: x a node, y its weight.
static const uint GAUSS_NODES = 4;
static const float2 GAUSS[GAUSS_NODES] = {
    float2(-0.8611363115940526, 0.3478548451374538), float2(-0.3399810435848563, 0.6521451548625461),
    float2(0.3399810435848563, 0.6521451548625461),  float2(0.8611363115940526, 0.3478548451374538),
};
// Per line, the sun's deposit times each monomial, summed over the line's nodes.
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

// What the frame gives a cell's equations. The sun's deposit times each monomial, over
// the cell: along lines towards the sun that share the sphere's disc as the sun sees
// it evenly, spread over it by a Fibonacci spiral. The cell is the part of the
// sphere's ball nearer the sphere than any other by the power distance, each bound a
// plane, which cut an interval of a line; the deposit at a node of it falls off with
// the cloud ahead, which is the bricks' voxels, so that a line's light passes the
// billows and every sphere's cloud as they are. A thread walks one line, from node to
// node and on from the last; a row of the cell's is then a thread's.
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
    float3 across = sphere.placed.w * local_to_world(disc_point(thread, SUN_LINES), sun);
    float half = sqrt(max(sphere.placed.w * sphere.placed.w - dot(across, across), 0.0));
    float low = -half;
    float high = half;
    float power = dot(across, across) - sphere.placed.w * sphere.placed.w;
    for (uint n = 0; n < sphere.count; n++)
    {
        float4 other = cloud_spheres[sphere.neighbour(n)];
        float3 to = sphere.placed.xyz + across - other.xyz;
        clip(low, high, dot(to, to) - other.w * other.w - power, 2.0 * dot(sun, sphere.placed.xyz - other.xyz));
    }
    float deposit[BASIS] = {};
    if (high > low && (bench.options.z & CLOUD_BENCH_SUN) != 0)
    {
        float middle = 0.5 * (low + high);
        float reach = 0.5 * (high - low);
        // The line's share of the disc.
        float share = PI * sphere.placed.w * sphere.placed.w / float(SUN_LINES);
        // From the node nearest the sun back: the cloud ahead of each is that ahead of
        // the one before and what lies between the two.
        float ahead = 0.0;
        float before = FLOAT_MAX;
        for (uint back = 0; back < GAUSS_NODES && ahead <= bench.medium.w; back++)
        {
            float2 node = GAUSS[GAUSS_NODES - 1 - back];
            float t = middle + reach * node.x;
            float3 offset = across + t * sun;
            ahead += brick_optical_depth(sphere.placed.xyz + offset, sun, 0, transport, before - t, bench.medium.w - ahead, 0.5);
            before = t;
            float rate = share * reach * node.y * transport * exp(-ahead);
            Monomials at = Monomials(offset);
            for (uint row = 0; row < BASIS; row++)
                deposit[row] += rate * at.value[row];
        }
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
    // The sky's radiance to order 2, zero where it is off.
    for (uint h = 0; h < HARMONICS && thread <= UNKNOWN_LEAVING && (bench.options.z & CLOUD_BENCH_SKY) != 0; h++)
        given.yzw += graph_sums[SUM_VALUES * cell + (thread < UNKNOWN_LEAVING ? SUM_SKY + HARMONICS * thread : SUM_ARRIVING) + h] * bench_sun.Load(int3(1 + h, 0, 0)).rgb;
    graph_given_target[GRAPH_UNKNOWNS * cell + thread] = given;
}
