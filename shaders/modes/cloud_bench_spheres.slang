// The sphere-graph light's solve (clouds/sphere_graph.slang), the part of it that runs
// each frame over the cells the host has measured (src/render/SphereCells.zig), in
// this order:
//
//     measure_rates   the sun's deposit at each of the cells' deposit points
//     gather_deposits each cell's deposit, summed over its points, and the sky's light on it
//     sweep           one block-Jacobi sweep over the cells, as many times as the frame sweeps
//     list_spheres    the grid of sphere lists the view's march reads the solve by
//     bake_sun_depths the sun's optical depth through the density
//
// A cell's equations, one per monomial of its field, balance the light deposited in it
// against what diffuses through its volume, what passes the faces it shares with the
// cells next to it, and what its exposed surface points leak, half the fluence there,
// less twice the light arriving at them from the sky and from the cells they see. The
// host has solved them for the cell's own unknowns, so a sweep adds up what the frame
// and the other cells' unknowns give each of them, a thread a row: its time is the
// longest thread's, which reads buffers one after another. The unknowns stay from
// frame to frame, so that a frame's sweeps start where the last frame's ended.
// `bake_series` fills the forward series' table once, as it depends on the phase alone.

import atmosphere.phase;
import clouds.bench_volume;
import clouds.sphere_density;
import clouds.sphere_graph;
import common.constants;
import common.geometry;
import common.spherical_harmonics;
import shared.bindings;
import shared.uniforms;

// modes/cloud_bench_sky.slang's: from x 1 on the harmonics of the sky's radiance.
Texture2D<float4> bench_sun;
// The points the sun's deposit is measured at, each cell's together: xyz, bench frame.
StructuredBuffer<float4> graph_points;
// Per point, the reduced beam's scattering rate there.
RWStructuredBuffer<float> graph_rates_target;
StructuredBuffer<float> graph_rates;
// Per cell, RANGE_VALUES: its first face and their count, its first exchange and their
// count, its first deposit point and their count.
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
RWStructuredBuffer<uint> graph_lists_target;
[format("r16f")]
RWTexture3D<float> graph_sun_depths_target;
[format("r32f")]
RWTexture2D<float> graph_series_target;

static const uint RANGE_VALUES = 8;
static const uint RANGE_FACES = 0;
static const uint RANGE_EXCHANGES = 2;
static const uint RANGE_POINTS = 4;
static const uint FACE_SKY = 1 + GRAPH_SUN_NUMBERS * GRAPH_ROW_VALUES;
static const uint GRAPH_FACE_VALUES = FACE_SKY + UNKNOWN_LEAVING + 1;
static const uint SERIES_MOMENTS = 256;
static const uint SERIES_TERMS = 80;

// The length of the spheres' union along the ray from `pos`: the intervals the ray
// spends in each, merged from the nearest on.
float union_chord(float3 pos, float3 dir, uint count)
{
    float reach = 0.0;
    float chord = 0.0;
    for (uint merged = 0; merged < count; merged++)
    {
        float start = FLOAT_MAX;
        float stop = 0.0;
        for (uint j = 0; j < count; j++)
        {
            float4 sphere = graph_spheres[j];
            float2 hit = ray_sphere(pos - sphere.xyz, dir, sphere.w);
            // A miss lies behind as well.
            if (hit.y <= reach)
                continue;
            float entry = max(hit.x, reach);
            if (entry < start || (entry == start && hit.y > stop))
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
    return chord;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void measure_rates(uint3 thread: SV_DispatchThreadID)
{
    if (thread.x >= graph.counts.w)
        return;
    float transport = graph_transport();
    graph_rates_target[thread.x] = (bench.options.z & CLOUD_BENCH_SUN) != 0
        ? transport * exp(-transport * union_chord(graph_points[thread.x].xyz, bench_sun_direction(), graph.counts.x))
        : 0.0;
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
    if (cell >= graph.counts.y)
        return;
    uint statics = GRAPH_CELL_STATICS * cell;
    float4 placed = graph_cells[statics + CELL_SITE];
    uint first = graph_ranges[RANGE_VALUES * cell + RANGE_POINTS];
    uint count = graph_ranges[RANGE_VALUES * cell + RANGE_POINTS + 1];
    // The sun's deposit times each monomial, over the cell.
    SunNumbers deposit = { float4(0.0), float3(0.0), float3(0.0) };
    float point_volume = count > 0 ? placed.w / float(count) : 0.0;
    for (uint k = 0; k < count; k++)
    {
        float rate = point_volume * graph_rates[first + k];
        float3 d = graph_points[first + k].xyz - placed.xyz;
        deposit.linear += rate * float4(1.0, d);
        deposit.square += rate * d * d;
        deposit.mixed += rate * d * d.yzx;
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
    if (cell >= graph.counts.y)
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

// A cell's list: every sphere that holds a point of the cell lies within half its
// diagonal of its centre, and the sphere nearest any of its points within a whole
// diagonal of the one nearest its centre, as a sphere's distance changes no faster
// than the point moves. With CLOUD_BENCH_GRAPH_BLEND_ACROSS the spheres a transport
// mean free path farther than the nearest count too.
[shader("compute")]
[numthreads(4, 4, 4)]
void list_spheres(uint3 thread: SV_DispatchThreadID)
{
    uint3 cells = graph.grid_cells.xyz;
    if (any(thread >= cells))
        return;
    uint count = graph.counts.x;
    float edge = graph.grid_origin.w;
    float3 centre = graph.grid_origin.xyz + (float3(thread) + 0.5) * edge;
    float half_diagonal = 0.5 * sqrt(3.0) * edge;
    float least = FLOAT_MAX;
    for (uint i = 0; i < count; i++)
    {
        float4 sphere = graph_spheres[i];
        if (sphere_solved(i))
            least = min(least, distance(centre, sphere.xyz) - sphere.w);
    }
    float reach = max(least + 2.0 * half_diagonal, half_diagonal);
    if ((bench.options.z & CLOUD_BENCH_GRAPH_BLEND_ACROSS) != 0)
        reach = least + 2.0 * half_diagonal + 1.0 / graph_transport();
    // By rising distance, so that a list too short for a crowded cell drops its
    // farthest.
    float gaps[GRAPH_LIST_LENGTH] = {};
    uint members[GRAPH_LIST_LENGTH] = {};
    uint length = 0;
    for (uint i = 0; i < count; i++)
    {
        float4 sphere = graph_spheres[i];
        float gap = distance(centre, sphere.xyz) - sphere.w;
        if (!sphere_solved(i) || gap > reach)
            continue;
        uint slot = min(length, GRAPH_LIST_LENGTH - 1);
        if (length == GRAPH_LIST_LENGTH && gap >= gaps[slot])
            continue;
        for (; slot > 0 && gaps[slot - 1] > gap; slot--)
        {
            gaps[slot] = gaps[slot - 1];
            members[slot] = members[slot - 1];
        }
        gaps[slot] = gap;
        members[slot] = i;
        length = min(length + 1, GRAPH_LIST_LENGTH);
    }
    uint first = GRAPH_LIST_LENGTH * (thread.x + cells.x * (thread.y + cells.y * thread.z));
    for (uint slot = 0; slot < GRAPH_LIST_LENGTH; slot++)
        graph_lists_target[first + slot] = slot < length ? members[slot] : NO_SPHERE;
}

// A column of the map, from the sun's side on: each texel's depth is the one before's
// plus the density between their centres, in steps of a finest voxel at most. The
// density is the volumes', or the clouds' from their spheres where the view's march
// reads them so.
[shader("compute")]
[numthreads(8, 8, 1)]
void bake_sun_depths(uint3 thread: SV_DispatchThreadID)
{
    uint texels = graph.counts.z;
    if (any(thread.xy >= texels))
        return;
    uint count = bench.volume_count.x;
    float3 sun = bench_sun_direction();
    float3 across;
    float3 across2;
    sun_frame(sun, across, across2);
    float side = 2.0 * graph.bounds.w;
    float2 offset = (float2(thread.xy) + 0.5) / float(texels) - 0.5;
    float3 start = graph.bounds.xyz + side * (offset.x * across + offset.y * across2 + 0.5 * sun);
    float slice = side / float(texels);
    uint steps = uint(ceil(slice / finest_voxel(count)));
    float dt = slice / float(steps);
    // Where the column crosses each volume's box.
    float2 spans[CLOUD_BENCH_VOLUMES];
    for (uint index = 0; index < count; index++)
    {
        BenchVolume volume = BenchVolume(index);
        spans[index] = volume.box_range(volume.local(start), volume.local_direction(-sun));
    }
    float depth = 0.0;
    graph_sun_depths_target[uint3(thread.xy, 0)] = 0.0;
    if (graph.grid_cells.w != 0)
    {
        // Where the density is the same for a way, that way at once, and every texel
        // it passes takes its depth from along it.
        float extinction = BenchVolume(0).extinction;
        float t = 0.5 * slice;
        uint z = 1;
        while (z < texels)
        {
            float2 read = clouds_reading(start - (t + 0.5 * dt) * sun, count);
            float covered = max(dt, 0.5 * dt + read.y);
            for (float taken = (float(z) + 0.5) * slice; z < texels && taken <= t + covered; taken += slice)
            {
                graph_sun_depths_target[uint3(thread.xy, z)] = depth + extinction * read.x * (taken - t);
                z++;
            }
            depth += extinction * read.x * covered;
            t += covered;
        }
        return;
    }
    for (uint z = 1; z < texels; z++)
    {
        for (uint step = 0; step < steps; step++)
        {
            float t = (float(z) - 0.5) * slice + (float(step) + 0.5) * dt;
            for (uint index = 0; index < count; index++)
            {
                if (t < spans[index].x || t >= spans[index].y)
                    continue;
                BenchVolume volume = BenchVolume(index);
                float3 q = volume.local(start - t * sun);
                // As the view's march skips cells that hold none.
                if (volume.contains(q) && volume.majorant(uint3((q - volume.grid_min) / volume.cell_length), 0) > 0.0)
                    depth += volume.extinction_at(q) * dt;
            }
        }
        graph_sun_depths_target[uint3(thread.xy, z)] = depth;
    }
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
