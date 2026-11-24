// The cells the sphere-graph light solves over (clouds/sphere_graph.slang), measured
// from the spheres alone, in this order:
//
//     place_cells      each sphere's cells and their sites
//     list_neighbours  per sphere, the spheres whose balls overlap its own
//     measure_volumes  each cell's volume, and its field's diffusion through it
//     measure_faces    the faces a cell shares with the cells next to it
//     measure_fans     a cell's exposed points and what their rays end on
//     solve_cells      each cell's own equations, solved
//     fold_faces       what the unknowns past each face give the cell's own
//     fold_exchanges   what the light leaving each cell a cell sees gives them
//
// A sphere owns the part of the cloud nearer to it than to any other by the power
// distance. Where it is more than the cap's transport mean free paths across, that
// part is cut again, by the planes halfway between sites set inside the sphere. A cell
// has faces, shared with the cells next to it in its own sphere and across the cuts
// with overlapping spheres, and exposed points on its sphere's surface, each with a
// fan of rays that end on another sphere's cell or on the sky.
//
// A cell's equations are the diffusion's weak form tested by each of its field's
// monomials about its site: the sun's field has all BASIS of them, the sky's the first
// GRAPH_LINEAR. Everything of those equations that the cells alone decide is summed
// here and solved for the cell's own unknowns, so that a sweep only adds up what the
// frame and the other cells give them. Every kernel but the first runs a thread to a
// sphere or to a cell, which alone writes what is its own; a list of any length is
// counted by its thread, which then claims its range of the list's buffer. A sphere
// finds the others by the cascades' bricks (clouds/sphere_lists.slang), which list
// every sphere that reaches them before the cells are measured.

import clouds.bench_volume;
import clouds.cascade_grid;
import clouds.sphere_graph;
import clouds.sphere_lists;
import common.constants;
import common.geometry;
import common.spherical_harmonics;
import shared.bindings;
import shared.uniforms;

RWStructuredBuffer<uint4> graph_sphere_cells_target;
RWStructuredBuffer<uint> graph_neighbours_target;
RWStructuredBuffer<float4> graph_cells_target;
RWStructuredBuffer<uint> graph_ranges_target;
RWStructuredBuffer<float4> graph_faces_target;
RWStructuredBuffer<float4> graph_exchange_target;
RWStructuredBuffer<float4> graph_solution_target;
RWStructuredBuffer<uint> graph_counters_target;
// The group counts of a dispatch a thread to a cell, then of one a thread to a row of
// a cell's unknowns, both in groups of ARGUMENT_THREADS.
RWStructuredBuffer<uint> graph_arguments;
// Per cell, BASIS rows of BASIS: its own equations as they depend on its own unknowns.
RWStructuredBuffer<float> graph_blocks;
// Per cell, SUM_VALUES: the monomials summed over its exposed points and their count;
// then per first-order monomial and harmonic what the sky's light on those points
// gives its equations, and per harmonic the light arriving at them.
RWStructuredBuffer<float> graph_sums;
// Per cell, SOLVE_VALUES: what a unit given to each equation gives each of the sun's
// numbers, then each of the sky's, then what a unit of light arriving at the exposed
// points takes from the mean light leaving them.
RWStructuredBuffer<float> graph_solves;
// Per face, BASIS rows of BASIS: what the unknowns past it give the cell's equations.
RWStructuredBuffer<float> graph_couplings;
// Per cell, EXCHANGES_MAX of EXCHANGE_VALUES: as bits one more than the cell the light
// leaves, what it gives each equation, and its share of the light arriving; zero bits
// past the last.
RWStructuredBuffer<float> graph_exchanged;

static const uint BASIS = 10;
static const uint HARMONICS = SH2_COUNT;
static const uint SUN_ROWS = GRAPH_SUN_NUMBERS;
static const uint SKY_ROWS = GRAPH_LINEAR + 1;
static const uint SUM_VALUES = BASIS + 1 + GRAPH_LINEAR * HARMONICS + HARMONICS;
static const uint SUM_EXPOSED = BASIS;
static const uint SUM_SKY = BASIS + 1;
static const uint SUM_ARRIVING = SUM_SKY + GRAPH_LINEAR * HARMONICS;
static const uint SOLVE_SKY = SUN_ROWS * BASIS;
static const uint SOLVE_ARRIVING = SOLVE_SKY + SKY_ROWS * GRAPH_LINEAR;
static const uint SOLVE_VALUES = SOLVE_ARRIVING + 1;
static const uint EXCHANGES_MAX = 128;
static const uint EXCHANGE_VALUES = BASIS + 2;
static const uint EXCHANGE_RAW = BASIS + 1;
static const uint NO_SPHERE = 0xffffffff;
static const uint NO_CELL = 0xffffffff;
// The stretches a fan's ray is followed through at most.
static const uint STRETCHES_MAX = 64;
static const uint ARGUMENT_THREADS = 64;

// The cells a sphere may have: one, or a centre's with 6, 14 or 26 about it.
static const uint SPLITS = 4;
static const uint CELL_COUNTS[SPLITS] = { 1, 7, 15, 27 };
// Points per cell of a sphere's ball that measure its cells, and per sphere, by its
// cells' count, those of its surface. One cell a sphere takes the counts the method was
// measured at; more take more, so that an outer cell keeps a dozen or more.
static const uint MEASURE_POINTS = 512;
static const uint SURFACE_POINTS[SPLITS] = { 48, 192, 384, 576 };
static const uint FAN_RAYS = 16;
// Samples per face: of the disc where two spheres' surfaces meet, and, where either has
// several cells, of that or of the plane between two sites.
static const uint CUT_SAMPLES = 61;
static const uint SPLIT_SAMPLES = 4 * CUT_SAMPLES;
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

// Site `k` of a sphere of `count` cells, in its radii from its centre: the centre, and
// the others far enough out that the cells' volumes are about equal.
float3 site_of(uint count, uint k)
{
    if (k == 0)
        return 0.0;
    k -= 1;
    float inner = count == 7 ? 0.84 : (count == 15 ? 0.8 : 0.45);
    if (k < 6)
    {
        float3 axis = 0.0;
        axis[k / 2] = k % 2 == 0 ? 1.0 : -1.0;
        return inner * axis;
    }
    k -= 6;
    if (k < 8)
        return inner / sqrt(3.0) * float3((k & 1) != 0 ? 1.0 : -1.0, (k & 2) != 0 ? 1.0 : -1.0, (k & 4) != 0 ? 1.0 : -1.0);
    return 0.85 * fibonacci(k - 8, 12);
}

// The index into CELL_COUNTS of the fewest cells that are at most `cap` transport mean
// free paths across, a cell taken as its sphere's radius over the cube root of their
// count.
uint split_of(float depth, float cap)
{
    for (uint index = 0; index < SPLITS; index++)
    {
        if (depth / pow(float(CELL_COUNTS[index]), 1.0 / 3.0) <= cap)
            return index;
    }
    return SPLITS - 1;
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

uint cell_count()
{
    return graph_counters_target[COUNTER_CELLS];
}

float4 site(uint cell)
{
    return graph_cells_target[GRAPH_CELL_STATICS * cell + CELL_SITE];
}

// A sphere among the others, as its cells are measured.
struct Sphere
{
    uint index;
    float4 placed;
    // x: its first cell; y: how many it has; z: its first neighbour; w: how many.
    uint4 lists;

    __init(uint sphere)
    {
        index = sphere;
        placed = graph_spheres[sphere];
        lists = graph_sphere_cells_target[sphere];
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
        for (uint n = lists.z; n < lists.z + lists.w; n++)
        {
            uint neighbour = graph_neighbours_target[n];
            if (neighbour == other)
                continue;
            float4 sphere = graph_spheres[neighbour];
            float3 d = pos - sphere.xyz;
            float distance = dot(d, d) - sphere.w * sphere.w;
            if (distance < nearest || (strictly && distance == nearest))
                return false;
        }
        return true;
    }

    // Its cell whose site is nearest `pos`.
    uint cell_at(float3 pos)
    {
        uint best = lists.x;
        float least = FLOAT_MAX;
        for (uint cell = lists.x; cell < lists.x + lists.y; cell++)
        {
            float3 d = pos - site(cell).xyz;
            if (dot(d, d) < least)
            {
                least = dot(d, d);
                best = cell;
            }
        }
        return best;
    }

    bool holds_cell()
    {
        for (uint cell = lists.x; cell < lists.x + lists.y; cell++)
        {
            if (site(cell).w > 0.0)
                return true;
        }
        return false;
    }

    uint split()
    {
        for (uint index = 0; index < SPLITS; index++)
        {
            if (CELL_COUNTS[index] == lists.y)
                return index;
        }
        return 0;
    }
};

// One thread: a sphere's cells follow those of the sphere before it.
[shader("compute")]
[numthreads(1, 1, 1)]
void place_cells(uint3 thread: SV_DispatchThreadID)
{
    float transport = graph_transport();
    float cap = asfloat(bench.graph.z);
    uint total = 0;
    for (uint sphere = 0; sphere < graph.counts.x; sphere++)
    {
        float4 placed = graph_spheres[sphere];
        uint count = CELL_COUNTS[split_of(transport * placed.w, cap)];
        // A sphere the cells' buffers have no room for has none, and is left unlit.
        if (total + count > graph.counts.y)
            count = 0;
        graph_sphere_cells_target[sphere] = uint4(total, count, 0, 0);
        for (uint k = 0; k < count; k++)
        {
            uint cell = total + k;
            graph_cells_target[GRAPH_CELL_STATICS * cell + CELL_SITE] = float4(placed.xyz + placed.w * site_of(count, k), 0.0);
            for (uint value = 0; value < RANGE_VALUES; value++)
                graph_ranges_target[RANGE_VALUES * cell + value] = value == RANGE_SPHERE ? sphere : 0;
        }
        total += count;
    }
    for (uint counter = 0; counter < COUNTERS; counter++)
        graph_counters_target[counter] = counter == COUNTER_CELLS ? total : 0;
    uint3 per_cell = uint3((total + ARGUMENT_THREADS - 1) / ARGUMENT_THREADS, 1, 1);
    uint3 per_row = uint3((GRAPH_UNKNOWNS * total + ARGUMENT_THREADS - 1) / ARGUMENT_THREADS, 1, 1);
    for (uint axis = 0; axis < 3; axis++)
    {
        graph_arguments[axis] = per_cell[axis];
        graph_arguments[3 + axis] = per_row[axis];
    }
}

// Claims `count` elements of a list from the counter `counter`, or none where the
// list's buffer, of `capacity`, has no room for them.
uint claim(uint counter, inout uint count, uint capacity)
{
    uint first;
    InterlockedAdd(graph_counters_target[counter], count, first);
    if (first + count > capacity)
    {
        InterlockedAdd(graph_counters_target[COUNTER_SPILLS], 1);
        count = 0;
    }
    return first;
}

bool overlaps(float4 a, float4 b)
{
    float3 between = b.xyz - a.xyz;
    float reach = a.w + b.w;
    return dot(between, between) < reach * reach;
}

// A point both `own` and `other` hold: midway through their overlap along the line
// between their centres, the same from either.
float3 shared_point(float4 own, float4 other)
{
    float3 between = other.xyz - own.xyz;
    float apart = length(between);
    if (!(apart > 0.0))
        return own.xyz;
    float along = 0.5 * (max(-own.w, apart - other.w) + min(own.w, apart + other.w));
    return own.xyz + along / apart * between;
}

// The spheres whose balls overlap `sphere`'s, each found once, in the list of the brick
// that holds the two's `shared_point`: counted, and with `fill` written from `first`
// on, `count` of them at most.
uint neighbours(uint sphere, bool fill, uint first, uint count)
{
    float4 placed = graph_spheres[sphere];
    uint found = 0;
    for (uint cascade = 0; cascade < cascades.size.y; cascade++)
    {
        BrickSpan span = BrickSpan(placed.xyz - placed.w, placed.xyz + placed.w, cascade);
        for (int z = span.low.z; z < span.high.z; z++)
            for (int y = span.low.y; y < span.high.y; y++)
                for (int x = span.low.x; x < span.high.x; x++)
                {
                    int3 brick = int3(x, y, z);
                    uint slot = BRICK_VALUES * brick_slot(cascade, brick);
                    uint listed = cascade_bricks[slot + BRICK_COUNT];
                    for (uint k = 0; k < listed; k++)
                    {
                        uint other = cascade_lists[cascade_bricks[slot + BRICK_FIRST] + k] & LIST_SPHERE;
                        float4 beside = graph_spheres[other];
                        if (other == sphere || !overlaps(placed, beside))
                            continue;
                        float3 both = shared_point(placed, beside);
                        if (cascade_at(both) != cascade || any(brick_at(both, cascade) != brick))
                            continue;
                        if (fill && found < count)
                            graph_neighbours_target[first + found] = other;
                        found++;
                    }
                }
    }
    return found;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void list_neighbours(uint3 thread: SV_DispatchThreadID)
{
    uint sphere = thread.x;
    if (sphere >= graph.counts.x)
        return;
    uint count = neighbours(sphere, false, 0, 0);
    uint first = claim(COUNTER_NEIGHBOURS, count, graph.capacities.x);
    neighbours(sphere, true, first, count);
    uint4 lists = graph_sphere_cells_target[sphere];
    graph_sphere_cells_target[sphere] = uint4(lists.xy, first, count);
}

// The cell: its sphere's ball, where the sphere is the nearest, by the nearest site;
// and the diffusion of its field through its volume.
[shader("compute")]
[numthreads(64, 1, 1)]
void measure_volumes(uint3 thread: SV_DispatchThreadID)
{
    uint cell = thread.x;
    if (cell >= cell_count())
        return;
    Sphere sphere = Sphere(graph_ranges_target[RANGE_VALUES * cell + RANGE_SPHERE]);
    float3 own = site(cell).xyz;
    uint points = MEASURE_POINTS * sphere.lists.y;
    uint tally = 0;
    float block[BASIS * BASIS] = {};
    for (uint k = 0; k < points; k++)
    {
        float3 pos = sphere.placed.xyz + sphere.placed.w * ball_point(k, points);
        if (!sphere.none_nearer(sphere.index, pos, sphere.power(pos), false) || sphere.cell_at(pos) != cell)
            continue;
        tally++;
        Monomials at = Monomials(pos - own);
        for (uint row = 0; row < BASIS; row++)
            for (uint column = 0; column < BASIS; column++)
                block[BASIS * row + column] += dot(at.slope[row], at.slope[column]);
    }
    float weight = 4.0 / 3.0 * PI * sphere.placed.w * sphere.placed.w * sphere.placed.w / float(points);
    bool kept = tally >= CELL_POINTS_MIN;
    graph_cells_target[GRAPH_CELL_STATICS * cell + CELL_SITE] = float4(own, kept ? weight * float(tally) : 0.0);
    float diffusion = 1.0 / (3.0 * graph_transport());
    for (uint entry = 0; entry < BASIS * BASIS; entry++)
        graph_blocks[BASIS * BASIS * cell + entry] = kept ? diffusion * weight * block[entry] : 0.0;
    for (uint value = 0; value < SUM_VALUES; value++)
        graph_sums[SUM_VALUES * cell + value] = 0.0;
}

// A disc that holds faces of a cell: where the surface of the sphere `across` meets the
// cell's own sphere's, on the plane of equal power distance, whose parts the cell shares
// with that sphere's cells; or, with `across` the cell's own sphere, the plane halfway
// between its site and that of the sphere's cell `sibling`, which it shares with that
// one alone.
struct Disc
{
    Sphere other;
    uint sibling;
    float3 centre;
    // Out of the cell.
    float3 normal;
    // The samples are laid out about the normal out of the first of the two spheres, or
    // of the two cells of one sphere, so that both sides find the same ones.
    float3 axis;
    float radius;
    uint samples;
    bool found;

    // The disc `own` shares with its neighbour `neighbour`, if it has one.
    __init(Sphere own, uint neighbour)
    {
        other = Sphere(graph_neighbours_target[own.lists.z + neighbour]);
        sibling = NO_CELL;
        float3 between = other.placed.xyz - own.placed.xyz;
        float apart = length(between);
        normal = between / apart;
        axis = own.index < other.index ? normal : -normal;
        float plane = (apart * apart + own.placed.w * own.placed.w - other.placed.w * other.placed.w) / (2.0 * apart);
        centre = own.placed.xyz + plane * normal;
        radius = sqrt(max(own.placed.w * own.placed.w - plane * plane, 0.0));
        samples = own.lists.y == 1 && other.lists.y == 1 ? CUT_SAMPLES : SPLIT_SAMPLES;
        // A sphere wholly inside the other shares no disc with it.
        found = apart > abs(own.placed.w - other.placed.w) && other.holds_cell();
    }

    // The disc between `cell` and `with`, both of `own`.
    __init(Sphere own, uint cell, uint with)
    {
        other = own;
        sibling = with;
        normal = normalize(site(with).xyz - site(cell).xyz);
        axis = cell < with ? normal : -normal;
        float offset = dot(0.5 * (site(cell).xyz + site(with).xyz) - own.placed.xyz, normal);
        centre = own.placed.xyz + offset * normal;
        radius = sqrt(max(own.placed.w * own.placed.w - offset * offset, 0.0));
        samples = SPLIT_SAMPLES;
        found = with != cell && site(with).w > 0.0 && abs(offset) < own.placed.w;
    }

    float3 sample(uint k)
    {
        return centre + local_to_world(radius * disc_point(k, samples), axis);
    }

    // The cell past the disc at its sample `pos`, where `cell` of `own` lies before it
    // there, or NO_CELL. Either side measures the others' distances against those of the
    // first of the two.
    uint beyond(Sphere own, uint cell, float3 pos)
    {
        if (sibling != NO_CELL)
        {
            if (!own.none_nearer(own.index, pos, own.power(pos), false))
                return NO_CELL;
            float3 to_first = pos - site(min(cell, sibling)).xyz;
            for (uint third = own.lists.x; third < own.lists.x + own.lists.y; third++)
            {
                float3 to_third = pos - site(third).xyz;
                if (third != cell && third != sibling && dot(to_third, to_third) <= dot(to_first, to_first))
                    return NO_CELL;
            }
            return sibling;
        }
        float nearest = own.index < other.index ? own.power(pos) : other.power(pos);
        if (!own.none_nearer(other.index, pos, nearest, true) || own.cell_at(pos) != cell)
            return NO_CELL;
        uint past = other.cell_at(pos);
        return site(past).w > 0.0 ? past : NO_CELL;
    }
};

// The discs of a cell, one after another: those its sphere shares with its neighbours,
// then those between the cell and the sphere's others.
struct Discs
{
    Sphere own;
    uint cell;
    uint at;

    __init(uint of)
    {
        cell = of;
        own = Sphere(graph_ranges_target[RANGE_VALUES * of + RANGE_SPHERE]);
        at = 0;
    }

    bool more()
    {
        return site(cell).w > 0.0 && at < own.lists.w + own.lists.y;
    }

    [mutating]
    Disc next()
    {
        uint index = at++;
        if (index < own.lists.w)
            return Disc(own, index);
        return Disc(own, cell, own.lists.x + index - own.lists.w);
    }
};

// The faces of a cell on a disc: per sample the cell past it, and the cells that at
// least two samples lie before, one after another.
struct DiscFaces
{
    uint past[SPLIT_SAMPLES];
    uint first;
    uint end;

    __init(Sphere own, uint cell, Disc disc)
    {
        for (uint k = 0; k < disc.samples; k++)
            past[k] = disc.found ? disc.beyond(own, cell, disc.sample(k)) : NO_CELL;
        first = disc.sibling != NO_CELL ? disc.sibling : disc.other.lists.x;
        end = disc.sibling != NO_CELL ? disc.sibling + 1 : disc.other.lists.x + disc.other.lists.y;
    }

    // How many of the disc's first `samples` samples lie before `beyond`.
    uint tally(uint beyond, uint samples)
    {
        uint count = 0;
        for (uint k = 0; k < samples; k++)
            count += past[k] == beyond ? 1 : 0;
        return count;
    }
};

// The flux through a face out of the cell: the fluence's jump times its weight less the
// two fields' mean slope, tested by the cell's monomials. The cell's own part goes to
// its block, the other's to the face.
[shader("compute")]
[numthreads(64, 1, 1)]
void measure_faces(uint3 thread: SV_DispatchThreadID)
{
    uint cell = thread.x;
    if (cell >= cell_count())
        return;
    uint count = 0;
    Discs counted = Discs(cell);
    while (counted.more())
    {
        Disc disc = counted.next();
        DiscFaces found = DiscFaces(counted.own, cell, disc);
        for (uint beyond = found.first; beyond < found.end; beyond++)
            count += found.tally(beyond, disc.samples) >= 2 ? 1 : 0;
    }
    uint first = claim(COUNTER_FACES, count, graph.capacities.y);
    graph_ranges_target[RANGE_VALUES * cell + RANGE_FACES] = first;
    graph_ranges_target[RANGE_VALUES * cell + RANGE_FACES + 1] = count;
    float diffusion = 1.0 / (3.0 * graph_transport());
    float3 own = site(cell).xyz;
    float volume = site(cell).w;
    float block[BASIS * BASIS] = {};
    uint index = first;
    Discs discs = Discs(cell);
    while (discs.more() && index < first + count)
    {
        Disc disc = discs.next();
        DiscFaces found = DiscFaces(discs.own, cell, disc);
        float weight = PI * disc.radius * disc.radius / float(disc.samples);
        for (uint beyond = found.first; beyond < found.end && index < first + count; beyond++)
        {
            uint tally = found.tally(beyond, disc.samples);
            if (tally < 2)
                continue;
            float jump = JUMP_WEIGHT * weight * float(tally) / min(volume, site(beyond).w);
            float3 other = site(beyond).xyz;
            float coupling[BASIS * BASIS] = {};
            for (uint k = 0; k < disc.samples; k++)
            {
                if (found.past[k] != beyond)
                    continue;
                float3 pos = disc.sample(k);
                Monomials tested = Monomials(pos - own);
                Monomials past = Monomials(pos - other);
                for (uint column = 0; column < BASIS; column++)
                {
                    float kept = diffusion * weight * (jump * tested.value[column] - 0.5 * dot(tested.slope[column], disc.normal));
                    float passed = diffusion * weight * (jump * past.value[column] + 0.5 * dot(past.slope[column], disc.normal));
                    for (uint row = 0; row < BASIS; row++)
                    {
                        block[BASIS * row + column] += tested.value[row] * kept;
                        coupling[BASIS * row + column] += tested.value[row] * passed;
                    }
                }
            }
            graph_faces_target[GRAPH_FACE_VALUES * index] = float4(asfloat(beyond), 0.0, 0.0, 0.0);
            for (uint entry = 0; entry < BASIS * BASIS; entry++)
                graph_couplings[BASIS * BASIS * index + entry] = coupling[entry];
            index++;
        }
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

// Adds what the light leaving `source` gives a cell's equations, `given`, and its share
// of the light arriving, to the cell's exchange with it.
void exchange(uint cell, uint source, float given[BASIS], float share)
{
    uint first = EXCHANGE_VALUES * EXCHANGES_MAX * cell;
    uint slot = 0;
    uint most = 0;
    for (; slot < EXCHANGES_MAX; slot++)
    {
        uint held = asuint(graph_exchanged[first + EXCHANGE_VALUES * slot]);
        if (held == source + 1 || held == 0)
            break;
        if (graph_exchanged[first + EXCHANGE_VALUES * slot + EXCHANGE_RAW] > graph_exchanged[first + EXCHANGE_VALUES * most + EXCHANGE_RAW])
            most = slot;
    }
    // Past the most a cell keeps, the light counts as leaving the cell it sees most.
    if (slot == EXCHANGES_MAX)
        slot = most;
    uint at = first + EXCHANGE_VALUES * slot;
    if (asuint(graph_exchanged[at]) == 0)
        graph_exchanged[at] = asfloat(source + 1);
    for (uint row = 0; row < BASIS; row++)
        graph_exchanged[at + 1 + row] += given[row];
    graph_exchanged[at + EXCHANGE_RAW] += share;
}

// The exposed points of a cell and their fans. A ray goes on through the spheres it
// meets, each stretch of it in the part of the sphere nearest by the power distance:
// with CLOUD_BENCH_GRAPH_EXCHANGE_THROUGH a stretch gives what a medium of the
// transport extinction emits along it and passes what lies before it, and the sky what
// is left; without, the first stretch has it all, as a wall.
[shader("compute")]
[numthreads(64, 1, 1)]
void measure_fans(uint3 thread: SV_DispatchThreadID)
{
    uint cell = thread.x;
    if (cell >= cell_count())
        return;
    for (uint value = 0; value < EXCHANGE_VALUES * EXCHANGES_MAX; value++)
        graph_exchanged[EXCHANGE_VALUES * EXCHANGES_MAX * cell + value] = 0.0;
    float3 own = site(cell).xyz;
    if (!(site(cell).w > 0.0))
        return;
    Sphere sphere = Sphere(graph_ranges_target[RANGE_VALUES * cell + RANGE_SPHERE]);
    float transport = graph_transport();
    bool through = (bench.options.z & CLOUD_BENCH_GRAPH_EXCHANGE_THROUGH) != 0;
    uint points = SURFACE_POINTS[sphere.split()];
    float area = 4.0 * PI * sphere.placed.w * sphere.placed.w / float(points);
    float block[BASIS * BASIS] = {};
    float values[BASIS] = {};
    float sky[GRAPH_LINEAR * HARMONICS] = {};
    float arriving[HARMONICS] = {};
    uint exposed = 0;
    for (uint k = 0; k < points; k++)
    {
        float3 normal = fibonacci(k, points);
        float3 pos = sphere.placed.xyz + sphere.placed.w * normal;
        if (!sphere.none_nearer(sphere.index, pos, 0.0, false) || sphere.cell_at(pos) != cell)
            continue;
        // The point leaks half the fluence there.
        Monomials share = Monomials(pos - own);
        for (uint row = 0; row < BASIS; row++)
        {
            for (uint column = 0; column < BASIS; column++)
                block[BASIS * row + column] += share.value[row] * 0.5 * area * share.value[column];
            values[row] += share.value[row];
        }
        exposed++;
        float3 origin = sphere.placed.xyz + (1.0 + FAN_OFFSET) * sphere.placed.w * normal;
        for (uint ray = 0; ray < FAN_RAYS; ray++)
        {
            // The upper half of a spiral over the sphere, about the normal, each ray
            // weighed by its cosine with it over the fan's sum.
            float3 dir = local_to_world(fibonacci(ray, 2 * FAN_RAYS), normal);
            float weight = (1.0 - (2.0 * float(ray) + 1.0) / float(2 * FAN_RAYS)) * 2.0 / float(FAN_RAYS);
            float t = 0.0;
            float passed = 1.0;
            float sky_share = 1.0;
            uint owner = NO_SPHERE;
            for (uint stretches = 0; stretches < STRETCHES_MAX && passed > 0.0; stretches++)
            {
                if (owner == NO_SPHERE)
                {
                    // Out of every sphere: on to the next one entered, which no other
                    // holds at its surface.
                    // It is among the spheres of the first brick whose stretch of the ray
                    // it is entered in.
                    float nearest = FLOAT_MAX;
                    BrickWalk walk = BrickWalk(origin, dir, t);
                    while (owner == NO_SPHERE && walk.next())
                    {
                        for (uint k = 0; k < walk.count; k++)
                        {
                            uint other = cascade_lists[walk.first + k] & LIST_SPHERE;
                            Crossed crossed = Crossed(graph_spheres[other], origin, dir);
                            if (other != sphere.index && crossed.hit && crossed.entry >= t && crossed.entry <= walk.exit && crossed.entry < nearest)
                            {
                                nearest = crossed.entry;
                                owner = other;
                            }
                        }
                    }
                    if (owner == NO_SPHERE)
                        break;
                    t = nearest;
                }
                Sphere held = Sphere(owner);
                Crossed own_crossing = Crossed(held.placed, origin, dir);
                // The stretch ends where the ray leaves the sphere, or sooner where
                // another's power distance falls below its own: the two differ by a line
                // in t, and only a sphere that overlaps this one can cross it inside.
                float end = own_crossing.exit;
                uint taker = NO_SPHERE;
                for (uint n = held.lists.z; n < held.lists.z + held.lists.w; n++)
                {
                    uint other = graph_neighbours_target[n];
                    Crossed crossed = Crossed(graph_spheres[other], origin, dir);
                    if (other == sphere.index || !crossed.hit || !(crossed.slope < own_crossing.slope))
                        continue;
                    float crossing = (crossed.offset - own_crossing.offset) / (own_crossing.slope - crossed.slope);
                    if (crossing > t && crossing < end)
                    {
                        end = crossing;
                        taker = other;
                    }
                }
                float kept = through ? exp(-transport * (end - t)) : 0.0;
                // A wall is met where the ray enters it.
                float stretch = passed * (1.0 - kept);
                uint source = held.cell_at(origin + (through ? 0.5 * (t + end) : t) * dir);
                float given[BASIS];
                for (uint row = 0; row < BASIS; row++)
                    given[row] = 2.0 * area * share.value[row] * weight * stretch;
                exchange(cell, source, given, weight * stretch);
                sky_share -= stretch;
                passed *= kept;
                t = end;
                owner = taker;
                if (taker == NO_SPHERE)
                {
                    // Left through its surface, where its power distance is zero: into
                    // the sphere nearest there, if any holds the point.
                    float least = own_crossing.slope * t + own_crossing.offset;
                    for (uint n = held.lists.z; n < held.lists.z + held.lists.w; n++)
                    {
                        uint other = graph_neighbours_target[n];
                        Crossed crossed = Crossed(graph_spheres[other], origin, dir);
                        float distance = crossed.slope * t + crossed.offset;
                        if (other != sphere.index && crossed.hit && crossed.entry < t && t < crossed.exit && distance < least)
                        {
                            least = distance;
                            owner = other;
                        }
                    }
                }
            }
            if (sky_share > 0.0)
            {
                // Pi times the cosine-weighted mean radiance is the light arriving.
                float harmonics[HARMONICS] = sh_basis<2>(dir);
                for (uint h = 0; h < HARMONICS; h++)
                {
                    for (uint row = 0; row < GRAPH_LINEAR; row++)
                        sky[HARMONICS * row + h] += 2.0 * area * share.value[row] * PI * weight * sky_share * harmonics[h];
                    arriving[h] += PI * weight * sky_share * harmonics[h];
                }
            }
        }
    }
    for (uint entry = 0; entry < BASIS * BASIS; entry++)
        graph_blocks[BASIS * BASIS * cell + entry] += block[entry];
    for (uint row = 0; row < BASIS; row++)
        graph_sums[SUM_VALUES * cell + row] = values[row];
    graph_sums[SUM_VALUES * cell + SUM_EXPOSED] = float(exposed);
    for (uint entry = 0; entry < GRAPH_LINEAR * HARMONICS; entry++)
        graph_sums[SUM_VALUES * cell + SUM_SKY + entry] = sky[entry];
    for (uint h = 0; h < HARMONICS; h++)
        graph_sums[SUM_VALUES * cell + SUM_ARRIVING + h] = arriving[h];
}

// The inverse of the first `size` rows and columns of `block`, in place, by
// Gauss-Jordan elimination with partial pivoting; all zero where it has none, so that
// a cell without it stays unlit. `scale` holds what each monomial is divided by for
// the elimination, so that its pivots are of one size.
void invert(inout float block[BASIS * BASIS], uint size, float scale[BASIS])
{
    float inverse[BASIS * BASIS] = {};
    for (uint row = 0; row < size; row++)
    {
        for (uint column = 0; column < size; column++)
            block[BASIS * row + column] /= scale[row] * scale[column];
        inverse[BASIS * row + row] = 1.0;
    }
    bool singular = false;
    for (uint column = 0; column < size && !singular; column++)
    {
        uint pivot = column;
        for (uint row = column + 1; row < size; row++)
        {
            if (abs(block[BASIS * row + column]) > abs(block[BASIS * pivot + column]))
                pivot = row;
        }
        singular = !(abs(block[BASIS * pivot + column]) > 0.0);
        if (singular)
            break;
        for (uint k = 0; k < size; k++)
        {
            float swapped = block[BASIS * pivot + k];
            block[BASIS * pivot + k] = block[BASIS * column + k];
            block[BASIS * column + k] = swapped;
            swapped = inverse[BASIS * pivot + k];
            inverse[BASIS * pivot + k] = inverse[BASIS * column + k];
            inverse[BASIS * column + k] = swapped;
        }
        float scaled = 1.0 / block[BASIS * column + column];
        for (uint k = 0; k < size; k++)
        {
            block[BASIS * column + k] *= scaled;
            inverse[BASIS * column + k] *= scaled;
        }
        for (uint row = 0; row < size; row++)
        {
            float factor = block[BASIS * row + column];
            for (uint k = 0; k < size && row != column; k++)
            {
                block[BASIS * row + k] -= factor * block[BASIS * column + k];
                inverse[BASIS * row + k] -= factor * inverse[BASIS * column + k];
            }
        }
    }
    for (uint row = 0; row < size; row++)
        for (uint column = 0; column < size; column++)
            block[BASIS * row + column] = singular ? 0.0 : inverse[BASIS * row + column] / (scale[row] * scale[column]);
}

// A cell's equations solved: what a unit given to each gives each of the cell's
// numbers, in the order of the buffers' rows.
struct Solve
{
    uint first;

    __init(uint cell)
    {
        first = SOLVE_VALUES * cell;
    }

    // What `given`, a number per equation, gives the sun's numbers.
    float[SUN_ROWS] sun_of(float given[BASIS])
    {
        float result[SUN_ROWS];
        for (uint row = 0; row < SUN_ROWS; row++)
        {
            result[row] = 0.0;
            for (uint k = 0; k < BASIS; k++)
                result[row] += graph_solves[first + BASIS * row + k] * given[k];
        }
        return result;
    }

    // And the sky's, of its equations' `given`.
    float[SKY_ROWS] sky_of(float given[GRAPH_LINEAR])
    {
        float result[SKY_ROWS];
        for (uint row = 0; row < SKY_ROWS; row++)
        {
            result[row] = 0.0;
            for (uint k = 0; k < GRAPH_LINEAR; k++)
                result[row] += graph_solves[first + SOLVE_SKY + GRAPH_LINEAR * row + k] * given[k];
        }
        return result;
    }

    float arriving()
    {
        return graph_solves[first + SOLVE_ARRIVING];
    }
};

// Where the sun's unknown `column` lies in a row of GRAPH_ROW_VALUES: the first
// GRAPH_LINEAR, then the second order's three and three, an element each.
uint row_place(uint column)
{
    return column < GRAPH_LINEAR + 3 ? column : column + 1;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void solve_cells(uint3 thread: SV_DispatchThreadID)
{
    uint cell = thread.x;
    if (cell >= cell_count())
        return;
    float4 placed = site(cell);
    bool kept = placed.w > 0.0;
    // A cell is about its sphere's radius over the cube root of the sphere's cells
    // across.
    Sphere sphere = Sphere(graph_ranges_target[RANGE_VALUES * cell + RANGE_SPHERE]);
    float radius = sphere.placed.w / pow(float(sphere.lists.y), 1.0 / 3.0);
    float scale[BASIS] = { 1.0, radius, radius, radius, radius * radius, radius * radius, radius * radius, radius * radius, radius * radius, radius * radius };
    float inverse[BASIS * BASIS];
    float inverse_linear[BASIS * BASIS];
    for (uint entry = 0; entry < BASIS * BASIS; entry++)
    {
        inverse[entry] = graph_blocks[BASIS * BASIS * cell + entry];
        inverse_linear[entry] = inverse[entry];
    }
    invert(inverse, BASIS, scale);
    invert(inverse_linear, GRAPH_LINEAR, scale);
    float exposed = graph_sums[SUM_VALUES * cell + SUM_EXPOSED];
    Solve solve = Solve(cell);
    // The light leaving is half the fluence's mean over the exposed points, less the
    // mean light arriving.
    for (uint k = 0; k < BASIS; k++)
    {
        float leaving = 0.0;
        for (uint row = 0; row < BASIS; row++)
        {
            graph_solves[solve.first + BASIS * (row < UNKNOWN_LEAVING ? row : row + 1) + k] = kept ? inverse[BASIS * row + k] : 0.0;
            leaving += exposed > 0.0 ? 0.5 * graph_sums[SUM_VALUES * cell + row] / exposed * inverse[BASIS * row + k] : 0.0;
        }
        graph_solves[solve.first + BASIS * UNKNOWN_LEAVING + k] = kept ? leaving : 0.0;
    }
    for (uint k = 0; k < GRAPH_LINEAR; k++)
    {
        float leaving = 0.0;
        for (uint row = 0; row < GRAPH_LINEAR; row++)
        {
            graph_solves[solve.first + SOLVE_SKY + GRAPH_LINEAR * row + k] = kept ? inverse_linear[BASIS * row + k] : 0.0;
            leaving += exposed > 0.0 ? 0.5 * graph_sums[SUM_VALUES * cell + row] / exposed * inverse_linear[BASIS * row + k] : 0.0;
        }
        graph_solves[solve.first + SOLVE_SKY + GRAPH_LINEAR * UNKNOWN_LEAVING + k] = kept ? leaving : 0.0;
    }
    graph_solves[solve.first + SOLVE_ARRIVING] = kept && exposed > 0.0 ? 1.0 / exposed : 0.0;

    uint statics = GRAPH_CELL_STATICS * cell;
    for (uint value = CELL_SOLVE; value < GRAPH_CELL_STATICS; value++)
        graph_cells_target[statics + value] = 0.0;
    for (uint row = 0; row < SUN_ROWS && kept; row++)
    {
        for (uint column = 0; column < BASIS; column++)
        {
            uint at = row_place(column);
            graph_cells_target[statics + CELL_SOLVE + GRAPH_ROW_VALUES * row + at / 4][at % 4] = graph_solves[solve.first + BASIS * row + column];
        }
    }
    for (uint h = 0; h < HARMONICS && kept; h++)
    {
        float given[GRAPH_LINEAR];
        for (uint row = 0; row < GRAPH_LINEAR; row++)
            given[row] = graph_sums[SUM_VALUES * cell + SUM_SKY + HARMONICS * row + h];
        float of_sky[SKY_ROWS] = solve.sky_of(given);
        of_sky[UNKNOWN_LEAVING] -= solve.arriving() * graph_sums[SUM_VALUES * cell + SUM_ARRIVING + h];
        for (uint row = 0; row < SKY_ROWS; row++)
        {
            uint at = row * HARMONICS + h;
            graph_cells_target[statics + CELL_SKY + at / 4][at % 4] = of_sky[row];
        }
    }
    // The unknowns start from nothing.
    for (uint row = 0; row < GRAPH_UNKNOWNS; row++)
        graph_solution_target[GRAPH_UNKNOWNS * cell + row] = 0.0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void fold_faces(uint3 thread: SV_DispatchThreadID)
{
    uint cell = thread.x;
    if (cell >= cell_count())
        return;
    Solve solve = Solve(cell);
    uint first = graph_ranges_target[RANGE_VALUES * cell + RANGE_FACES];
    uint count = graph_ranges_target[RANGE_VALUES * cell + RANGE_FACES + 1];
    for (uint index = first; index < first + count; index++)
    {
        uint face = GRAPH_FACE_VALUES * index;
        for (uint value = 1; value < GRAPH_FACE_VALUES; value++)
            graph_faces_target[face + value] = 0.0;
        for (uint column = 0; column < BASIS; column++)
        {
            float given[BASIS];
            for (uint row = 0; row < BASIS; row++)
                given[row] = graph_couplings[BASIS * BASIS * index + BASIS * row + column];
            float of_sun[SUN_ROWS] = solve.sun_of(given);
            uint at = row_place(column);
            for (uint row = 0; row < SUN_ROWS; row++)
                graph_faces_target[face + 1 + GRAPH_ROW_VALUES * row + at / 4][at % 4] = of_sun[row];
            if (column >= GRAPH_LINEAR)
                continue;
            float linear[GRAPH_LINEAR] = { given[0], given[1], given[2], given[3] };
            float of_sky[SKY_ROWS] = solve.sky_of(linear);
            for (uint row = 0; row < SKY_ROWS; row++)
                graph_faces_target[face + FACE_SKY + row][column] = of_sky[row];
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void fold_exchanges(uint3 thread: SV_DispatchThreadID)
{
    uint cell = thread.x;
    if (cell >= cell_count())
        return;
    Solve solve = Solve(cell);
    uint held = EXCHANGE_VALUES * EXCHANGES_MAX * cell;
    uint count = 0;
    while (count < EXCHANGES_MAX && asuint(graph_exchanged[held + EXCHANGE_VALUES * count]) != 0)
        count++;
    uint first = claim(COUNTER_EXCHANGES, count, graph.capacities.z);
    graph_ranges_target[RANGE_VALUES * cell + RANGE_EXCHANGES] = first;
    graph_ranges_target[RANGE_VALUES * cell + RANGE_EXCHANGES + 1] = count;
    for (uint index = 0; index < count; index++)
    {
        uint at = held + EXCHANGE_VALUES * index;
        float source = asfloat(asuint(graph_exchanged[at]) - 1);
        float raw = graph_exchanged[at + EXCHANGE_RAW];
        float given[BASIS];
        for (uint row = 0; row < BASIS; row++)
            given[row] = graph_exchanged[at + 1 + row];
        float linear[GRAPH_LINEAR] = { given[0], given[1], given[2], given[3] };
        float of_sun[SUN_ROWS] = solve.sun_of(given);
        float of_sky[SKY_ROWS] = solve.sky_of(linear);
        of_sun[UNKNOWN_LEAVING] -= solve.arriving() * raw;
        of_sky[UNKNOWN_LEAVING] -= solve.arriving() * raw;
        uint out = GRAPH_UNKNOWNS * (first + index);
        for (uint row = 0; row < SKY_ROWS; row++)
            graph_exchange_target[out + row] = float4(of_sun[row], of_sky[row], 0.0, source);
        for (uint row = SKY_ROWS; row < GRAPH_UNKNOWNS; row++)
        {
            uint second = SKY_ROWS + 3 * (row - SKY_ROWS);
            graph_exchange_target[out + row] = float4(of_sun[second], of_sun[second + 1], of_sun[second + 2], source);
        }
    }
}
