// The sphere light's solve over the frame's cells (clouds/sphere_graph.slang,
// modes/cloud_cells.slang), from nothing each frame:
//
//     clear_solution  every cell's numbers are zero
//     sweep           one sweep over the cells, as many times as the frame sweeps
//     light_bricks    the light at the nodes of every brick that holds cloud
//
// A sweep gives every cell what the frame, the unknowns of the cells past its faces
// and the light leaving the cells its exposed points see give its equations, which the
// cells' kernels have solved for its own numbers: block-Jacobi. Each sweep is weighted
// with the one before it (Chebyshev's semi-iteration), new = w (swept - before) +
// before, which takes a second copy of the numbers and no sum over them; the host
// hands each sweep its w. `bake_series` fills the forward series' table once, as it
// depends on the phase alone.

import atmosphere.phase;
import clouds.bench_frame;
import clouds.brick_map;
import clouds.cloud_record;
import clouds.sphere_graph;
import clouds.sphere_light;
import clouds.sphere_pool;
import common.constants;
import shared.bindings;
import shared.uniforms;

// Per sphere, RANGE_VALUES.
StructuredBuffer<uint> graph_ranges;
// Per neighbour, NEIGHBOUR_VALUES.
StructuredBuffer<uint> graph_neighbours;
// Per cell, EXCHANGES_MAX slots of EXCHANGE_VALUES.
StructuredBuffer<float> graph_exchanges;
// Per cell, GRAPH_UNKNOWNS: what the frame gives its equations.
StructuredBuffer<float4> graph_given;
// The numbers before the sweep's, which it replaces with its own.
RWStructuredBuffer<float4> graph_solution_target;
[format("r32f")]
RWTexture2D<float> graph_series_target;
// modes/cloud_bricks.slang's: the slots claimed, and per slot its brick's place in the
// table.
StructuredBuffer<uint> brick_cursor;
StructuredBuffer<uint> brick_slots;
[format("rgba16f")]
RWTexture3D<float4> brick_light_target;

static const uint BASIS = GRAPH_BASIS;
static const uint SERIES_MOMENTS = 256;
static const uint SERIES_TERMS = 80;

// A thread to a row of a cell: both copies of the numbers.
[shader("compute")]
[numthreads(64, 1, 1)]
void clear_solution(uint3 thread: SV_DispatchThreadID)
{
    graph_solution_target[thread_index(thread)] = 0.0;
}

// A cell's numbers of the sun's as `graph_solution` holds them, one per monomial.
float[BASIS] sun_numbers(uint cell)
{
    uint first = GRAPH_UNKNOWNS * cell;
    float3 square = graph_solution[first + UNKNOWN_SQUARE].xyz;
    float3 mixed = graph_solution[first + UNKNOWN_MIXED].xyz;
    float numbers[BASIS] = { graph_solution[first].x, graph_solution[first + 1].x, graph_solution[first + 2].x, graph_solution[first + 3].x,
                             square.x, square.y, square.z, mixed.x, mixed.y, mixed.z };
    return numbers;
}

// A thread to a cell.
[shader("compute")]
[numthreads(64, 1, 1)]
void sweep(uint3 thread: SV_DispatchThreadID)
{
    uint cell = thread_index(thread);
    uint statics = GRAPH_CELL_VALUES * cell;
    float4 placed = graph_cells[statics + CELL_SITE];
    if (!sphere_grown(cell) || !(placed.w > 0.0))
        return;
    float radius = cloud_spheres[cell].w;
    float diffusion = 1.0 / (3.0 * graph_transport());
    // What the frame and the other cells give each equation: the sun's, and the sky's
    // in each colour.
    float sun[BASIS];
    float3 sky[GRAPH_LINEAR];
    for (uint row = 0; row < GRAPH_UNKNOWNS; row++)
    {
        float4 given = graph_given[GRAPH_UNKNOWNS * cell + row];
        if (row < UNKNOWN_LEAVING)
        {
            sun[row] = given.x;
            sky[row] = given.yzw;
        }
        else if (row > UNKNOWN_LEAVING)
        {
            for (uint part = 0; part < 3; part++)
                sun[3 * row - 11 + part] = given[part];
        }
    }
    // The light arriving at the exposed points, summed: x the sun's, yzw the sky's.
    float4 arriving = float4(0.0, graph_given[GRAPH_UNKNOWNS * cell + UNKNOWN_LEAVING].yzw);

    uint first = graph_ranges[RANGE_VALUES * cell];
    uint count = graph_ranges[RANGE_VALUES * cell + 1];
    for (uint n = 0; n < count; n++)
    {
        uint at = NEIGHBOUR_VALUES * (first + n);
        uint samples = graph_neighbours[at + NEIGHBOUR_SAMPLES];
        if (samples == 0)
            continue;
        uint other = graph_neighbours[at];
        float jump = asfloat(graph_neighbours[at + NEIGHBOUR_JUMP]);
        float4 beyond = cloud_spheres[other];
        FaceDisc face = FaceDisc(float4(placed.xyz, radius), cell, beyond, other, FACE_SAMPLES);
        float weight = diffusion * face.weight();
        float past_sun[BASIS] = sun_numbers(other);
        float3 past_sky[GRAPH_LINEAR];
        for (uint column = 0; column < GRAPH_LINEAR; column++)
            past_sky[column] = graph_solution[GRAPH_UNKNOWNS * other + column].yzw;
        // The flux through the face that the cell past it gives: its fluence times the
        // jump's weight and half its slope, at each sample the two cells share.
        for (uint k = 0; k < FACE_SAMPLES; k++)
        {
            if ((samples >> k & 1) == 0)
                continue;
            float3 pos = face.sample(k);
            Monomials past = Monomials(pos - beyond.xyz);
            float of_sun = 0.0;
            float3 of_sky = 0.0;
            for (uint column = 0; column < BASIS; column++)
            {
                float passed = jump * past.value[column] + 0.5 * dot(past.slope[column], face.normal);
                of_sun += passed * past_sun[column];
                if (column < GRAPH_LINEAR)
                    of_sky += passed * past_sky[column];
            }
            Monomials tested = Monomials(pos - placed.xyz);
            for (uint row = 0; row < BASIS; row++)
            {
                sun[row] += weight * tested.value[row] * of_sun;
                if (row < GRAPH_LINEAR)
                    sky[row] += weight * tested.value[row] * of_sky;
            }
        }
    }

    uint slots = EXCHANGE_VALUES * EXCHANGES_MAX * cell;
    for (uint slot = 0; slot < EXCHANGES_MAX; slot++)
    {
        uint at = slots + EXCHANGE_VALUES * slot;
        uint source = asuint(graph_exchanges[at]);
        if (source == 0)
            break;
        float4 leaving = graph_solution[GRAPH_UNKNOWNS * (source - 1) + UNKNOWN_LEAVING];
        for (uint row = 0; row < BASIS; row++)
        {
            float given = graph_exchanges[at + 1 + row];
            sun[row] += given * leaving.x;
            if (row < GRAPH_LINEAR)
                sky[row] += given * leaving.yzw;
        }
        arriving += graph_exchanges[at + EXCHANGE_SHARE] * leaving;
    }

    // The cell's own equations, solved: its numbers of what they were given. The light
    // leaving is half the fluence's mean over the exposed points, which its row holds,
    // less the mean light arriving there.
    float per_point = graph_cells[statics + CELL_EXPOSED].x;
    float weight = graph.reach.y;
    for (uint row = 0; row < GRAPH_UNKNOWNS; row++)
    {
        float4 swept = 0.0;
        for (uint part = 0; part < (row <= UNKNOWN_LEAVING ? 1 : 3); part++)
        {
            uint number = row <= UNKNOWN_LEAVING ? row : 3 * row - 10 + part;
            uint solve = statics + CELL_SOLVE + GRAPH_ROW_VALUES * number;
            float4 linear = graph_cells[solve];
            float3 square = graph_cells[solve + 1].xyz;
            float3 mixed = graph_cells[solve + 2].xyz;
            swept[part] = dot(linear, float4(sun[0], sun[1], sun[2], sun[3])) + dot(square, float3(sun[4], sun[5], sun[6])) + dot(mixed, float3(sun[7], sun[8], sun[9]));
        }
        if (row <= UNKNOWN_LEAVING)
        {
            float4 solve = graph_cells[statics + CELL_SKY + row];
            swept.yzw = solve.x * sky[0] + solve.y * sky[1] + solve.z * sky[2] + solve.w * sky[3];
        }
        if (row == UNKNOWN_LEAVING)
            swept -= per_point * arriving;
        float4 before = graph_solution_target[GRAPH_UNKNOWNS * cell + row];
        graph_solution_target[GRAPH_UNKNOWNS * cell + row] = weight * (swept - before) + before;
    }
}

// The groups of `light_bricks` lie in rows of this many, as modes/cloud_bricks.slang's
// `count_bricks` counts them.
static const uint GROUP_ROW = 1u << 10;

// A group to a slot, a thread to a node of its brick: the solve's fluence there, the
// sun's corrected by the cloud towards the sun and past the node, which is walked
// through the voxels. The view's march then reads the light with one fetch.
[shader("compute")]
[numthreads(LIGHT_SAMPLES, LIGHT_SAMPLES, LIGHT_SAMPLES)]
void light_bricks(uint3 group: SV_GroupID, uint3 node: SV_GroupThreadID)
{
    uint slot = group.y * GROUP_ROW + group.x;
    if (slot >= min(brick_cursor[0], bricks.size.z))
        return;
    uint index = brick_slots[slot];
    // A brick whose voxels came out all air has given its slot up.
    if ((brick_table[index] >> BRICK_SLOT_SHIFT) != slot + 1)
        return;
    uint side = bricks.size.x;
    uint cascade = index / (side * side * side);
    uint3 brick = uint3(index % side, index / side % side, index / (side * side) % side);
    float3 pos = bricks.corners[cascade].xyz + (float3(brick) + float3(node) / float(LIGHT_SAMPLES - 1)) * brick_edge(cascade);
    float transport = graph_transport();
    float4 gradient[3];
    float4 fluence = graph_fluence(pos, cascade, brick, transport, gradient);
    float3 sun = frame.sun_direction.xyz;
    float2 depths = 0.0;
    if ((bench.options.z & CLOUD_BENCH_SUN) != 0)
    {
        float full = bench.medium.x * bench.origin.w;
        depths = float2(brick_optical_depth(pos, sun, cascade, full, FLOAT_MAX, SERIES_DEPTH_MAX, 0.5), brick_optical_depth(pos, -sun, cascade, full, FLOAT_MAX, SERIES_DEPTH_MAX, 0.5));
    }
    brick_light_target[light_texel(slot) + node] = corrected_fluence(fluence, gradient, sun, depths, transport);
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
