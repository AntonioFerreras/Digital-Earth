// The light of the clouds past the reach of the sphere light's rays
// (modes/cloud_cells.slang's `walk_fan_ray`), which would otherwise see the clear sky
// there, made each frame from the cells' own light once their sweeps have run:
//
//     far_bounds   the box about every sphere, and the far field's voxels over it
//     far_clear    no voxel holds cloud yet
//     far_splat    what each whole cell blocks of a voxel's face and the light
//                  leaving it, in the voxel that holds its site
//     far_resolve  per voxel, the optical depth across it and the light its cloud
//                  leaves
//     far_given    per cell, what its rays see past the reach, the far clouds' light
//                  and the sky they hide, to order 2 in spherical harmonics, and what
//                  that gives its equations, added to the frame's
//
// A cell blocks light as a ball of its volume does, by its cross-section and what a
// mean chord of it takes: cloud spread evenly through a voxel would block far more
// than the same cloud in lumps with air between them. A voxel gives off the mean light
// its cells leave, weighted by what each blocks. The voxels are half the reach wide,
// so that the field's blur brings back little of the clouds the rays saw within it.
//
// A cell's rays that pass every cell are held to order 2 in harmonics, which spreads
// a narrow opening over directions the near cloud closes: the far light along a
// direction is therefore faded by the bricks' cloud within the reach along it.

import atmosphere.phase;
import clouds.bench_frame;
import clouds.brick_map;
import clouds.cloud_record;
import clouds.sphere_graph;
import clouds.sphere_light;
import clouds.sphere_pool;
import common.constants;
import common.spherical_harmonics;
import shared.bindings;
import shared.uniforms;

// modes/cloud_bench_sky.slang's: from x 1 on the harmonics of the sky's radiance.
Texture2D<float4> bench_sun;
// Per cut cell, its word.
StructuredBuffer<uint> graph_cut_owners;
// Per cell, as modes/cloud_cells.slang's `graph_sums` lays them out.
StructuredBuffer<float> graph_sums;
RWStructuredBuffer<float4> graph_given_target;
// At 0 xyz the corner of the far field's box and w a voxel's edge, bench units; at 1
// as bits the voxels along x, y and z.
RWStructuredBuffer<float4> graph_far_bounds;
// Per voxel FAR_SUMS sums, in steps: what its cells block of its face, then that
// times the light leaving each in each right-hand side over `far_light_scale`'s.
RWStructuredBuffer<uint> graph_far_sums;
// Per voxel: the light its cloud leaves, as the cells' leaving light, and the optical
// depth across it.
[format("rgba16f")]
RWTexture3D<float4> graph_far_light_target;
[format("r16f")]
RWTexture3D<float> graph_far_depth_target;
Texture3D<float4> graph_far_light;
Texture3D<float> graph_far_depth;

static const uint BASIS = GRAPH_BASIS;
static const uint HARMONICS = SH2_COUNT;
// modes/cloud_cells.slang's layout of `graph_sums`.
static const uint SUM_SKY = BASIS + 1;
static const uint SUM_ARRIVING = SUM_SKY + BASIS * HARMONICS;
static const uint SUM_VALUES = SUM_ARRIVING + HARMONICS;
// The voxels along each axis at most, flat as the cloud layer is.
static const uint FAR_SIDE = 256;
static const uint FAR_LAYERS = 64;
static const uint FAR_VOXELS = FAR_SIDE * FAR_SIDE * FAR_LAYERS;
static const uint FAR_SUMS = 5;
// Steps to the unit of a voxel's sums: its cells block no more than the transport
// depth across a voxel all of cloud, and their light, as a share of
// `far_light_scale`'s, is about one.
static const float FAR_STEPS = float(1u << 22);
// The directions a cell's far rays take, a thread each.
static const uint FAR_DIRECTIONS = 128;
static const uint BOUNDS_THREADS = 1024;
// The groups of `far_given` lie in rows of this many.
static const uint GROUP_ROW = 1u << 10;

// Per right-hand side, a unit of the light leaving a cell about as large as the light
// arriving: the sun's per unit of its irradiance, the sky's its mean radiance times pi.
float4 far_light_scale()
{
    // The constant harmonic is 1 / (2 sqrt(pi)).
    float3 sky = 0.5 * sqrt(PI) * bench_sun.Load(int3(1, 0, 0)).rgb;
    return float4(1.0, select(sky > 0.0, sky, float3(1.0)));
}

struct FarBounds
{
    float3 low;
    float edge;
    uint3 voxels;

    __init()
    {
        float4 corner = graph_far_bounds[0];
        low = corner.xyz;
        edge = corner.w;
        voxels = asuint(graph_far_bounds[1].xyz);
    }

    uint index(uint3 voxel)
    {
        return voxel.x + FAR_SIDE * (voxel.z + FAR_SIDE * voxel.y);
    }

    // `pos` in the textures' coordinates, 0 to 1 over all the voxels they hold.
    float3 texel(float3 pos)
    {
        return (pos - low) / (edge * float3(FAR_SIDE, FAR_LAYERS, FAR_SIDE));
    }
};

static groupshared float3 bounds_low[BOUNDS_THREADS];
static groupshared float3 bounds_high[BOUNDS_THREADS];

[shader("compute")]
[numthreads(BOUNDS_THREADS, 1, 1)]
void far_bounds(uint thread: SV_GroupIndex)
{
    float3 low = FLOAT_MAX;
    float3 high = -FLOAT_MAX;
    for (uint place = thread; place < pool.counts.x * CLOUD_SPHERES_MAX; place += BOUNDS_THREADS)
    {
        if (!sphere_grown(place))
            continue;
        float4 sphere = cloud_spheres[place];
        low = min(low, sphere.xyz - sphere.w);
        high = max(high, sphere.xyz + sphere.w);
    }
    bounds_low[thread] = low;
    bounds_high[thread] = high;
    GroupMemoryBarrierWithGroupSync();
    for (uint half = BOUNDS_THREADS / 2; half > 0; half /= 2)
    {
        if (thread < half)
        {
            bounds_low[thread] = min(bounds_low[thread], bounds_low[thread + half]);
            bounds_high[thread] = max(bounds_high[thread], bounds_high[thread + half]);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (thread != 0)
        return;
    float3 extent = max(bounds_high[0] - bounds_low[0], 0.0);
    float edge = max(0.5 * graph.reach.x, max(max(extent.x, extent.z) / float(FAR_SIDE - 1), extent.y / float(FAR_LAYERS - 1)));
    uint3 voxels = min(uint3(ceil(extent / edge)) + 1, uint3(FAR_SIDE, FAR_LAYERS, FAR_SIDE));
    graph_far_bounds[0] = float4(bounds_low[0], edge);
    graph_far_bounds[1] = float4(asfloat(voxels), 0.0);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void far_clear(uint3 thread: SV_DispatchThreadID)
{
    uint at = thread_index(thread);
    if (at < FAR_SUMS * FAR_VOXELS)
        graph_far_sums[at] = 0;
}

// A thread to a place of the pool: what its whole cell blocks and its light, in the
// voxel that holds its site.
[shader("compute")]
[numthreads(64, 1, 1)]
void far_splat(uint3 thread: SV_DispatchThreadID)
{
    uint cell = thread_index(thread);
    if (!sphere_grown(cell))
        return;
    float4 site = graph_cells[GRAPH_CELL_VALUES * cell + CELL_SITE];
    if (!(site.w > 0.0))
        return;
    FarBounds bounds = FarBounds();
    uint3 voxel = min(uint3(max((site.xyz - bounds.low) / bounds.edge, 0.0)), bounds.voxels - 1);
    float4 light = graph_solution[GRAPH_UNKNOWNS * cell + UNKNOWN_LEAVING] / far_light_scale();
    // A ball's mean chord is four thirds of its radius.
    float radius = pow(0.75 / PI * site.w, 1.0 / 3.0);
    float blocked = PI * radius * radius * (1.0 - exp(-graph_transport() * 4.0 / 3.0 * radius)) / (bounds.edge * bounds.edge);
    uint first = FAR_SUMS * bounds.index(voxel);
    InterlockedAdd(graph_far_sums[first], uint(int(round(blocked * FAR_STEPS))));
    for (uint side = 0; side < 4; side++)
        InterlockedAdd(graph_far_sums[first + 1 + side], uint(int(round(blocked * light[side] * FAR_STEPS))));
}

// A thread to a voxel the textures hold.
[shader("compute")]
[numthreads(4, 4, 4)]
void far_resolve(uint3 voxel: SV_DispatchThreadID)
{
    if (any(voxel >= uint3(FAR_SIDE, FAR_LAYERS, FAR_SIDE)))
        return;
    FarBounds bounds = FarBounds();
    float depth = 0.0;
    float4 light = 0.0;
    if (all(voxel < bounds.voxels))
    {
        uint first = FAR_SUMS * bounds.index(voxel);
        depth = max(float(int(graph_far_sums[first])) / FAR_STEPS, 0.0);
        for (uint side = 0; side < 4; side++)
            light[side] = float(int(graph_far_sums[first + 1 + side])) / FAR_STEPS;
    }
    graph_far_depth_target[voxel] = depth;
    graph_far_light_target[voxel] = depth > 0.0 ? light / depth * far_light_scale() : 0.0;
}

// Per direction of a cell's far rays, its share of each harmonic of what they see.
static groupshared float4 far_parts[FAR_DIRECTIONS * HARMONICS];

// A group to a cell, a whole one per place of the pool and then the cut ones, a
// thread to a direction out of its site: from a voxel past the reach beyond its
// sphere's surface, the light the far voxels' cloud gives off towards it and lets
// through, and the sky's less what that cloud hides of it; and then what its rays
// that pass every cell take of each harmonic of that gives its equations.
[shader("compute")]
[numthreads(FAR_DIRECTIONS, 1, 1)]
void far_given(uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    uint at = group.y * GROUP_ROW + group.x;
    uint places = pool.counts.x * CLOUD_SPHERES_MAX;
    uint cell = at;
    uint sphere = at;
    if (at >= places)
    {
        uint cut = at - places;
        if (!(graph.reach.z > 0.0) || cut >= graph.capacities.y)
            return;
        sphere = min(graph_cut_owners[cut] & ((1u << CUT_OWNER_SITE_SHIFT) - 1), graph.capacities.z - 1);
        uint2 cells = uint2(graph_ranges[RANGE_VALUES * sphere + RANGE_CUT_FIRST], graph_ranges[RANGE_VALUES * sphere + RANGE_CUT_COUNT]);
        if (!(cut - cells.x < cells.y))
            return;
        cell = graph.capacities.z + cut;
    }
    if (!sphere_grown(sphere))
        return;
    float4 site = graph_cells[GRAPH_CELL_VALUES * cell + CELL_SITE];
    if (!(site.w > 0.0))
        return;
    FarBounds bounds = FarBounds();
    float3 dir = fibonacci(thread, FAR_DIRECTIONS);
    float3 high = bounds.low + float3(bounds.voxels) * bounds.edge;
    float3 leaves = select(abs(dir) > 0.0, (select(dir > 0.0, high, bounds.low) - site.xyz) / dir, float3(FLOAT_MAX));
    float end = min(min(leaves.x, leaves.y), leaves.z);
    // Where the direction leaves the sphere, from the site.
    float3 from = site.xyz - cloud_spheres[sphere].xyz;
    float along = dot(from, dir);
    float out = sqrt(max(along * along - dot(from, from) + cloud_spheres[sphere].w * cloud_spheres[sphere].w, 0.0)) - along;
    float4 seen = 0.0;
    float passed = 1.0;
    // Each step stands for a voxel's length of the ray about it, the first from the
    // reach beyond the sphere's surface.
    for (float t = out + graph.reach.x + 0.5 * bounds.edge; t < end && passed > bench.medium.z; t += bounds.edge)
    {
        float3 at = bounds.texel(site.xyz + t * dir);
        float depth = graph_far_depth.SampleLevel(linear_clamp, at, 0.0);
        if (!(depth > 0.0))
            continue;
        float kept = exp(-depth);
        seen += passed * (1.0 - kept) / PI * graph_far_light.SampleLevel(linear_clamp, at, 0.0);
        passed *= kept;
    }
    float basis[HARMONICS] = sh_basis<2>(dir);
    if ((bench.options.z & CLOUD_BENCH_SKY) != 0)
    {
        float3 sky = 0.0;
        for (uint h = 0; h < HARMONICS; h++)
            sky += basis[h] * bench_sun.Load(int3(1 + h, 0, 0)).rgb;
        seen.yzw -= (1.0 - passed) * sky;
    }
    seen *= exp(-brick_optical_depth(site.xyz + out * dir, dir, 0, graph_transport(), graph.reach.x, bench.medium.w, 0.5));
    for (uint h = 0; h < HARMONICS; h++)
        far_parts[HARMONICS * thread + h] = 4.0 * PI / float(FAR_DIRECTIONS) * basis[h] * seen;
    GroupMemoryBarrierWithGroupSync();
    if (thread >= GRAPH_UNKNOWNS)
        return;
    float4 harmonics[HARMONICS];
    for (uint h = 0; h < HARMONICS; h++)
    {
        harmonics[h] = 0.0;
        for (uint k = 0; k < FAR_DIRECTIONS; k++)
            harmonics[h] += far_parts[HARMONICS * k + h];
    }
    uint row = thread;
    uint sums = SUM_VALUES * cell;
    float4 given = 0.0;
    for (uint h = 0; h < HARMONICS; h++)
    {
        if (row < UNKNOWN_LEAVING)
            given += graph_sums[sums + SUM_SKY + HARMONICS * row + h] * harmonics[h];
        else if (row == UNKNOWN_LEAVING)
            given += graph_sums[sums + SUM_ARRIVING + h] * harmonics[h];
        else
        {
            // The sun's second-order monomials, three to a row.
            for (uint k = 0; k < 3; k++)
                given[k] += graph_sums[sums + SUM_SKY + HARMONICS * (3 * row - 11 + k) + h] * harmonics[h].x;
        }
    }
    graph_given_target[GRAPH_UNKNOWNS * cell + row] += given;
}
