// The sphere-graph light's solve (clouds/sphere_graph.slang), the part of it that runs
// each frame over the cells (modes/cloud_cells.slang), in this order:
//
//     measure_chords  per line towards the sun through a sphere, the clouds' chord past it
//     gather_deposits each cell's deposit, summed along its sphere's lines, and the sky's light on it
//     sweep           one block-Jacobi sweep over the cells, as many times as the frame sweeps
//
// A cell's equations, one per monomial of its field, balance the light deposited in it
// against what diffuses through its volume, what passes the faces it shares with the
// cells next to it, and what its exposed surface points leak, half the fluence there,
// less twice the light arriving at them from the sky and from the cells they see. The
// cells' kernels have solved them for the cell's own unknowns, so a sweep adds up what the frame
// and the other cells' unknowns give each of them, a thread a row: its time is the
// longest thread's, which reads buffers one after another. The unknowns stay from
// frame to frame, so that a frame's sweeps start where the last frame's ended.
// `bake_series` fills the forward series' table once, as it depends on the phase alone.

import atmosphere.phase;
import clouds.bench_volume;
import clouds.cascade_grid;
import clouds.sphere_graph;
import clouds.sphere_lists;
import common.constants;
import common.geometry;
import common.spherical_harmonics;
import shared.bindings;
import shared.uniforms;

// modes/cloud_bench_sky.slang's: from x 1 on the harmonics of the sky's radiance.
Texture2D<float4> bench_sun;
// The spheres whose balls overlap a sphere's own, each sphere's together from its
// `graph_sphere_cells`' z, w of them.
StructuredBuffer<uint> graph_neighbours;
// Per sphere, a float per line of `bench.graph.y`: the length of the spheres' union
// along the line past the sphere, towards the sun.
RWStructuredBuffer<float> graph_chords_target;
StructuredBuffer<float> graph_chords;
// Per cell, RANGE_VALUES: its first face and their count, its first exchange and their
// count, and its sphere.
StructuredBuffer<uint> graph_ranges;
// Per face of a cell, GRAPH_FACE_VALUES: in the first's x's bits the cell beyond; then
// a row per number of the sun's in this cell's rows, what the sun's unknowns there
// give it; then from FACE_SKY, per row up to UNKNOWN_LEAVING, what the sky's give the
// sky's number.
StructuredBuffer<float4> graph_faces;
// Per cell another's light reaches, GRAPH_UNKNOWNS: what the light leaving that cell
// gives each row of this one, up to UNKNOWN_LEAVING x the sun's number and y the
// sky's, past it xyz the sun's. In w's bits the cell the light leaves.
StructuredBuffer<float4> graph_exchange;
RWStructuredBuffer<float4> graph_deposits_target;
RWStructuredBuffer<float4> graph_solution_target;
[format("r32f")]
RWTexture2D<float> graph_series_target;

static const uint SERIES_MOMENTS = 256;
static const uint SERIES_TERMS = 80;

// The length of the spheres' union along the ray from `pos`: the stretches the ray
// spends in each, merged from the nearest on, a brick of the cascades at a time. A
// sphere is among those of the brick the ray enters it in.
float union_chord(float3 pos, float3 dir)
{
    float reach = 0.0;
    float chord = 0.0;
    BrickWalk walk = BrickWalk(pos, dir, 0.0);
    while (walk.next())
    {
        for (uint merged = 0; merged < walk.count; merged++)
        {
            float start = FLOAT_MAX;
            float stop = 0.0;
            for (uint k = 0; k < walk.count; k++)
            {
                float4 sphere = graph_spheres[cascade_lists[walk.first + k] & LIST_SPHERE];
                float2 hit = ray_sphere(pos - sphere.xyz, dir, sphere.w);
                // A miss lies behind as well.
                if (hit.y <= reach)
                    continue;
                float entry = max(hit.x, reach);
                if (entry <= walk.exit && (entry < start || (entry == start && hit.y > stop)))
                {
                    start = entry;
                    stop = hit.y;
                }
            }
            if (start == FLOAT_MAX)
                break;
            chord += stop - start;
            reach = stop;
        }
    }
    return chord;
}

// A line towards the sun through a sphere: one of the lines that share the sphere's disc
// as the sun sees it evenly, spread over it by a Fibonacci spiral.
struct SunLine
{
    // Where the line crosses the plane through the sphere's centre square to the sun.
    float3 foot;
    // Half its length inside the sphere, which it enters that far before the foot.
    float half;

    __init(float4 sphere, float3 sun, uint line, uint lines)
    {
        float radius = sqrt((float(line) + 0.5) / float(lines));
        float angle = float(line) * PI * (3.0 - sqrt(5.0));
        foot = sphere.xyz + sphere.w * local_to_world(float3(radius * cos(angle), radius * sin(angle), 0.0), sun);
        half = sphere.w * sqrt(max(1.0 - radius * radius, 0.0));
    }
};

[shader("compute")]
[numthreads(64, 1, 1)]
void measure_chords(uint3 thread: SV_DispatchThreadID)
{
    uint lines = bench.graph.y;
    uint sphere = thread.x / lines;
    if (sphere >= graph.counts.x)
        return;
    float3 sun = bench_sun_direction();
    SunLine line = SunLine(graph_spheres[sphere], sun, thread.x % lines, lines);
    graph_chords_target[thread.x] = union_chord(line.foot + line.half * sun, sun);
}

// The Gauss-Legendre rule of 8 nodes over [-1, 1]: x a node, y its weight.
static const uint GAUSS_NODES = 8;
static const float2 GAUSS[GAUSS_NODES] = {
    float2(-0.9602898564975363, 0.1012285362903763), float2(-0.7966664774136267, 0.2223810344533745),
    float2(-0.5255324099163290, 0.3137066458778873), float2(-0.1834346424956498, 0.3626837833783620),
    float2(0.1834346424956498, 0.3626837833783620),  float2(0.5255324099163290, 0.3137066458778873),
    float2(0.7966664774136267, 0.2223810344533745),  float2(0.9602898564975363, 0.1012285362903763),
};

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

// What the matrix whose rows start at `matrix`'s element `first`, one per number of the
// sun's, gives row `row` of a cell from the sun's `numbers`: x up to UNKNOWN_LEAVING,
// where yzw are the sky's, and xyz past it.
float4 sun_part(StructuredBuffer<float4> matrix, uint first, uint row, SunNumbers numbers)
{
    bool shared = row <= UNKNOWN_LEAVING;
    uint from = shared ? row : UNKNOWN_SQUARE + 3 * (row - UNKNOWN_SQUARE);
    float4 part = 0.0;
    for (uint k = 0; k < (shared ? 1 : 3); k++)
    {
        uint at = first + GRAPH_ROW_VALUES * (from + k);
        part[k] = dot(matrix[at], numbers.linear) + dot(matrix[at + 1].xyz, numbers.square) + dot(matrix[at + 2].xyz, numbers.mixed);
    }
    return part;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gather_deposits(uint3 thread: SV_DispatchThreadID)
{
    uint cell = thread.x;
    if (cell >= graph_counters[COUNTER_CELLS])
        return;
    uint statics = GRAPH_CELL_STATICS * cell;
    float4 placed = graph_cells[statics + CELL_SITE];
    uint index = graph_ranges[RANGE_VALUES * cell + RANGE_SPHERE];
    float4 sphere = graph_spheres[index];
    uint4 owned = graph_sphere_cells[index];
    uint lines = bench.graph.y;
    float3 sun = bench_sun_direction();
    float transport = graph_transport();
    bool lit = (bench.options.z & CLOUD_BENCH_SUN) != 0 && placed.w > 0.0;
    // The sun's deposit times each monomial, over the cell. Along a line towards the sun
    // the union's chord is the way to the sphere's far side and the chord past it, so
    // the deposit is an exponential along the line; and the cell is the part of the
    // sphere's ball nearer the sphere than any other by the power distance, and nearer
    // its site than the sphere's others, each bound a plane, which cut an interval of
    // the line.
    SunNumbers deposit = { float4(0.0), float3(0.0), float3(0.0) };
    for (uint k = 0; k < lines && lit; k++)
    {
        SunLine line = SunLine(sphere, sun, k, lines);
        float low = -line.half;
        float high = line.half;
        float3 from = line.foot - sphere.xyz;
        float power = dot(from, from) - sphere.w * sphere.w;
        for (uint n = owned.z; n < owned.z + owned.w; n++)
        {
            float4 other = graph_spheres[graph_neighbours[n]];
            float3 to = line.foot - other.xyz;
            clip(low, high, dot(to, to) - other.w * other.w - power, 2.0 * dot(sun, sphere.xyz - other.xyz));
        }
        float3 own = line.foot - placed.xyz;
        for (uint other = owned.x; other < owned.x + owned.y; other++)
        {
            float3 site = graph_cells[GRAPH_CELL_STATICS * other + CELL_SITE].xyz;
            float3 to = line.foot - site;
            if (other != cell)
                clip(low, high, dot(to, to) - dot(own, own), 2.0 * dot(sun, placed.xyz - site));
        }
        if (!(high > low))
            continue;
        float middle = 0.5 * (low + high);
        float reach = 0.5 * (high - low);
        // The line's share of the disc, times the deposit where the line leaves the
        // sphere.
        float leaving = PI * sphere.w * sphere.w / float(lines) * transport * exp(-transport * graph_chords[lines * index + k]);
        for (uint node = 0; node < GAUSS_NODES; node++)
        {
            float t = middle + reach * GAUSS[node].x;
            float rate = leaving * reach * GAUSS[node].y * exp(-transport * (line.half - t));
            float3 d = own + t * sun;
            deposit.linear += rate * float4(1.0, d);
            deposit.square += rate * d * d;
            deposit.mixed += rate * d * d.yzx;
        }
    }
    // The sky's radiance to order 2, zero where it is off.
    float3 sky[SH2_COUNT];
    for (uint h = 0; h < SH2_COUNT; h++)
        sky[h] = (bench.options.z & CLOUD_BENCH_SKY) != 0 ? bench_sun.Load(int3(1 + h, 0, 0)).rgb : float3(0.0);
    for (uint row = 0; row < GRAPH_UNKNOWNS; row++)
    {
        float4 given = sun_part(graph_cells, statics + CELL_SOLVE, row, deposit);
        for (uint h = 0; h < SH2_COUNT && row <= UNKNOWN_LEAVING; h++)
        {
            uint at = row * SH2_COUNT + h;
            given.yzw += graph_cells[statics + CELL_SKY + at / 4][at % 4] * sky[h];
        }
        graph_deposits_target[GRAPH_UNKNOWNS * cell + row] = given;
    }
}

// One sweep, a thread a row of a cell's unknowns: what the frame gives it, and what
// the light leaving the cells its points see and the unknowns `graph_solution` holds
// of the cells past its faces do.
[shader("compute")]
[numthreads(64, 1, 1)]
void sweep(uint3 thread: SV_DispatchThreadID)
{
    uint cell = thread.x / GRAPH_UNKNOWNS;
    uint row = thread.x % GRAPH_UNKNOWNS;
    if (cell >= graph_counters[COUNTER_CELLS])
        return;
    bool shared = row <= UNKNOWN_LEAVING;
    float4 solved = graph_deposits[GRAPH_UNKNOWNS * cell + row];
    uint first = graph_ranges[RANGE_VALUES * cell + RANGE_EXCHANGES];
    uint count = graph_ranges[RANGE_VALUES * cell + RANGE_EXCHANGES + 1];
    for (uint k = 0; k < count; k++)
    {
        float4 share = graph_exchange[GRAPH_UNKNOWNS * (first + k) + row];
        float4 light = graph_solution[GRAPH_UNKNOWNS * asuint(share.w) + UNKNOWN_LEAVING];
        solved += shared ? float4(share.x * light.x, share.y * light.yzw) : float4(share.xyz * light.x, 0.0);
    }
    first = graph_ranges[RANGE_VALUES * cell + RANGE_FACES];
    count = graph_ranges[RANGE_VALUES * cell + RANGE_FACES + 1];
    for (uint k = 0; k < count; k++)
    {
        uint face = GRAPH_FACE_VALUES * (first + k);
        uint beyond = GRAPH_UNKNOWNS * asuint(graph_faces[face].x);
        float4 linear[GRAPH_LINEAR];
        for (uint column = 0; column < GRAPH_LINEAR; column++)
            linear[column] = graph_solution[beyond + column];
        SunNumbers sun = { float4(linear[0].x, linear[1].x, linear[2].x, linear[3].x), graph_solution[beyond + UNKNOWN_SQUARE].xyz,
                           graph_solution[beyond + UNKNOWN_MIXED].xyz };
        solved += sun_part(graph_faces, face + 1, row, sun);
        if (shared)
        {
            float4 sky = graph_faces[face + FACE_SKY + row];
            for (uint column = 0; column < GRAPH_LINEAR; column++)
                solved.yzw += sky[column] * linear[column].yzw;
        }
    }
    graph_solution_target[GRAPH_UNKNOWNS * cell + row] = solved;
}

// Texel `thread` of `graph_series`: the forward series from its second term on, the
// phases' convolutions summed over their Legendre moments. The scatter nearest the view
// has the phase's whole peak, the others its reduced one, as the reference traces them.
[shader("compute")]
[numthreads(8, 8, 1)]
void bake_series(uint3 thread: SV_DispatchThreadID)
{
    uint2 texels;
    graph_series_target.GetDimensions(texels.x, texels.y);
    if (any(thread.xy >= texels))
        return;
    float2 node = float2(thread.xy) / float2(texels - 1);
    float depth = SERIES_DEPTH_MAX * node.x * node.x;
    float cos_theta = cos(PI * node.y);
    // Per moment, the chain's term of its phase so far, and what one more scatter
    // multiplies it by.
    float chain[SERIES_MOMENTS];
    float scatter[SERIES_MOMENTS];
    float below = 0.0;
    float legendre = 1.0;
    for (uint l = 0; l < SERIES_MOMENTS; l++)
    {
        chain[l] = float(2 * l + 1) / (4.0 * PI) * cloud_phase_moment(l, false) * legendre;
        scatter[l] = cloud_phase_moment(l, true);
        float above = (float(2 * l + 1) * cos_theta * legendre - float(l) * below) / float(l + 1);
        below = legendre;
        legendre = above;
    }
    float mean_cosine = cloud_phase_mean_cosine(false);
    float log_factorial = 0.0;
    float series = 0.0;
    for (uint k = 1; k <= SERIES_TERMS; k++)
    {
        float phase = 0.0;
        for (uint l = 0; l < SERIES_MOMENTS; l++)
        {
            chain[l] *= scatter[l];
            phase += chain[l];
        }
        mean_cosine *= cloud_phase_mean_cosine(true);
        log_factorial += log(float(k));
        // Zero at no depth, where the logarithm's minus infinity leaves it.
        float poisson = exp(float(k) * log(depth) - depth - log_factorial);
        series += poisson / float(k + 1) * (phase - isotropic_share(mean_cosine));
    }
    graph_series_target[thread.xy] = series;
}
