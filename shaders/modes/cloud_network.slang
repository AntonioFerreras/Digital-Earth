// Samples for fitting a network to the clouds' light (src/render/clouds/LightNetwork.zig,
// python/clouds/light_network): points drawn as the sphere light's march weighs its
// light along the view, each with what a network might read of the cloud about it and
// with the light there as paths traced back from it find it.
//
//     network_points  per sample, its point and everything read about it
//     network_paths   per sample, paths from its point: the sun's light past its first
//                     scatter and the sky's, and the same as the view would see them,
//                     summed over the dispatches
//
// A sample's light is the fluence there: what arrives from every direction, which a
// path from the point along a direction drawn evenly finds as the reference's paths
// find a pixel's, every scatter with the phase's reduced peak. Its view's light is what
// the point scatters towards the camera past the sun's single scatter there: a path on
// from the point as the reference's from the camera goes on from its first collision.

import atmosphere.phase;
import clouds.bench_frame;
import clouds.brick_map;
import clouds.cloud_record;
import clouds.light_network;
import clouds.mrpnn;
import clouds.view_network;
import clouds.sphere_lists;
import clouds.sphere_pool;
import common.constants;
import common.rng;
import common.sampling;
import common.spherical_harmonics;
import shared.bindings;
import shared.uniforms;

ConstantBuffer<LightNetworkUniforms> network;
// modes/cloud_bench_sky.slang's.
Texture2D<float4> bench_sun;
Texture2D<float4> bench_sky;
// Per sample, SAMPLE_VALUES.
RWStructuredBuffer<float> network_samples;
// Per sample, TALLY_VALUES, summed over its paths.
RWStructuredBuffer<float> network_tally;
// modes/cloud_bricks.slang's: the slots claimed, and per slot its brick's place in the
// table.
StructuredBuffer<uint> brick_cursor;
StructuredBuffer<uint> brick_slots;
[format("rgba16f")]
RWTexture3D<float4> brick_light_target;

static const uint DIRECTIONS = NETWORK_DIRECTIONS;
// Those of them along the axes and the cube's diagonals.
static const uint SUN_DIRECTIONS = 14;
// How far along each the cloud is read, in transport mean free paths.
static const uint RADII = 6;
static const float RADIUS[RADII] = { 0.5, 1.0, 2.0, 4.0, 8.0, 16.0 };
// A sample's values: SAMPLE_HEAD of its own, per direction the transport optical depth
// as far as each radius and then on to the cascades' end, per direction and radius the
// density there, per sun direction and radius the optical depth from there to the sun,
// and what the spheres tell of the point.
static const uint SAMPLE_HEAD = 16;
static const uint SAMPLE_DEPTHS = SAMPLE_HEAD;
static const uint SAMPLE_TAPS = SAMPLE_DEPTHS + DIRECTIONS * (RADII + 1);
static const uint SAMPLE_SUN_TAPS = SAMPLE_TAPS + DIRECTIONS * RADII;
static const uint SAMPLE_SPHERES = SAMPLE_SUN_TAPS + SUN_DIRECTIONS * RADII;
static const uint SPHERE_VALUES = 18;
// Then the network's inputs there, as the bricks' nodes take theirs from the ways, and
// as walks from the point give them; the view the point was drawn along; per level and
// direction of the view network's stencil, the density and the density times the sun's
// transmittance through the rescaled medium, each a mean over a box about its tap; and
// the same as the view network reads them; MRPNN's stencil (clouds/mrpnn.slang): the
// second axis of its frame, drawn about the view, its voxel, and its taps' reads; and the
// optical depth on along the view past the point.
static const uint SAMPLE_INPUTS = SAMPLE_SPHERES + SPHERE_VALUES;
static const uint SAMPLE_VIEW = SAMPLE_INPUTS + 2 * NETWORK_INPUTS;
static const uint SAMPLE_STENCIL = SAMPLE_VIEW + 3;
static const uint SAMPLE_PYRAMID = SAMPLE_STENCIL + STENCIL_VALUES;
static const uint SAMPLE_MRPNN = SAMPLE_PYRAMID + STENCIL_VALUES;
static const uint SAMPLE_ONWARD = SAMPLE_MRPNN + 4 + MRPNN_VALUES;
static const uint SAMPLE_VALUES = SAMPLE_ONWARD + 1;
// A box's mean is over a jittered point in each of this many cells along each of its
// axes: of the density, and of the density times the sun's transmittance, each point of
// which is a walk.
static const uint BOX_DENSITY_CELLS = 3;
static const uint BOX_SUN_CELLS = 2;
// The sun's light past its first scatter and its square, the sky's radiance, its
// luminance's square, the paths that met no cloud, the sky's harmonics, how many paths
// left towards each part of the sky; then the view's sun past the point's single
// scatter, its square, the view's sky, and per node of the sky (clouds/bench_frame.slang's
// `sky_node_weights`) the view's paths that left the clouds weighed by the node's
// share of where each left: what a unit radiance at the node gives.
static const uint TALLY_SKY = 2;
static const uint TALLY_UNSCATTERED = 6;
static const uint TALLY_HARMONICS = 7;
static const uint TALLY_PARTS = TALLY_HARMONICS + SH3_COUNT;
// The sky's parts: bands of the direction's height, finest about the horizon where the
// sky varies fastest, each in quarters about the vertical, the first under the sun.
static const uint SKY_BANDS = 6;
static const float SKY_BAND_TOP[SKY_BANDS] = { -0.25, 0.0, 0.1, 0.3, 0.6, 1.0 };
static const uint SKY_QUARTERS = 4;
static const uint TALLY_VIEW = TALLY_PARTS + SKY_BANDS * SKY_QUARTERS;
static const uint TALLY_VIEW_NODES = TALLY_VIEW + 5;
static const uint TALLY_VALUES = TALLY_VIEW_NODES + SKY_NODES;
// Views drawn for a sample before it is given up: most of a frame's see no cloud.
static const uint ATTEMPTS = 64;
// Optical depths past which a walk stops: towards the sun from the point, and from a
// tap.
static const float POINT_DEPTH_MAX = 128.0;
static const float TAP_DEPTH_MAX = 64.0;
static const float3 REC709_LUMINANCE = float3(0.2126, 0.7152, 0.0722);

// The part of the sky `dir` points at, in `read`.
uint sky_part(ReadFrame read, float3 dir)
{
    uint band = 0;
    while (band + 1 < SKY_BANDS && dir.y >= SKY_BAND_TOP[band])
        band++;
    float turn = atan2(dot(dir, read.z), dot(dir, read.x)) / (2.0 * PI);
    return band * SKY_QUARTERS + uint(floor((turn + 1.125) * float(SKY_QUARTERS))) % SKY_QUARTERS;
}

// What the spheres listed about `pos`, a point of `cascade`, tell of it, into
// `network_samples` from `at`: how far outside the nearest sphere's surface it lies,
// that sphere's radius, the direction out of it, its billows' band, how far outside the
// next nearest, how many spheres hold it and the largest's radius; then its cloud's
// size, the point in its cloud's recipe, and in its cloud's box.
void write_spheres(uint at, float3 pos, uint cascade)
{
    float nearest = 1e4;
    float second = 1e4;
    uint holder = 0;
    bool any_listed = false;
    float holding = 0.0;
    float largest = 0.0;
    if (cascade < bricks.size.y)
    {
        uint3 brick = min(uint3((pos - bricks.corners[cascade].xyz) / brick_edge(cascade)), bricks.size.x - 1);
        for (uint level = 0; level < LIST_LEVELS; level++)
        {
            uint list = list_start(list_heads[list_cell(cascade, level, brick >> level)]);
            uint count = list_spheres[list];
            for (uint k = 0; k < count; k++)
            {
                uint index = list_spheres[list + 1 + k];
                float4 sphere = cloud_spheres[index];
                float gap = distance(pos, sphere.xyz) - sphere.w;
                if (gap < nearest)
                {
                    second = nearest;
                    nearest = gap;
                    holder = index;
                    any_listed = true;
                }
                else
                    second = min(second, gap);
                if (gap < 0.0)
                {
                    holding += 1.0;
                    largest = max(largest, sphere.w);
                }
            }
        }
    }
    float4 sphere = any_listed ? cloud_spheres[holder] : float4(pos, 0.0);
    float2 band = any_listed ? sphere_bands[holder] : float2(0.0);
    float3 out_of = any_listed ? normalize(pos - sphere.xyz + float3(0.0, 1e-6, 0.0)) : float3(0.0, 1.0, 0.0);
    network_samples[at] = nearest;
    network_samples[at + 1] = sphere.w;
    network_samples[at + 2] = out_of.x;
    network_samples[at + 3] = out_of.y;
    network_samples[at + 4] = out_of.z;
    network_samples[at + 5] = band.x;
    network_samples[at + 6] = band.y;
    network_samples[at + 7] = second;
    network_samples[at + 8] = holding;
    network_samples[at + 9] = largest;
    uint cloud = holder / CLOUD_SPHERES_MAX;
    CloudRecord record = cloud_records[any_listed ? cloud : 0];
    float3 recipe = record.to_recipe(pos);
    float4 box = cloud_boxes[any_listed ? cloud : 0];
    network_samples[at + 10] = any_listed ? record.place.w : 0.0;
    network_samples[at + 11] = recipe.x;
    network_samples[at + 12] = recipe.y;
    network_samples[at + 13] = recipe.z;
    network_samples[at + 14] = pos.x - box.x;
    network_samples[at + 15] = pos.y - box.y;
    network_samples[at + 16] = pos.z - box.z;
    network_samples[at + 17] = box.w;
}

// A thread to a sample.
[shader("compute")]
[numthreads(64, 1, 1)]
void network_points(uint3 thread: SV_DispatchThreadID)
{
    uint index = thread_index(thread);
    if (index >= network.counts.x)
        return;
    uint base = SAMPLE_VALUES * index;
    for (uint value = 0; value < TALLY_VALUES; value++)
        network_tally[TALLY_VALUES * index + value] = 0.0;
    Rng rng = Rng(uint2(index & 0xffff, index >> 16), network.counts.w);
    float extinction = bench.medium.x * bench.origin.w;
    float transport = graph_transport();
    float3 sun = frame.sun_direction.xyz;
    float3 camera = to_bench(frame.camera_position.xyz);
    // Where a view from the camera first scatters in the rescaled medium, which is how
    // the sphere light's march weighs its light; on a grid or with `network.grid.z` on,
    // where the view first collides, as the reference's does, on a grid the view
    // through the sample's pixel.
    bool grid = network.grid.x != 0;
    bool collide = grid || network.grid.z != 0;
    float3 pos = 0.0;
    float3 view = 0.0;
    float travelled = -1.0;
    for (uint attempt = 0; attempt < (grid ? 1 : ATTEMPTS) && travelled < 0.0; attempt++)
    {
        float2 pixel = grid ? (float2(index % network.grid.x, index / network.grid.x) + rng.next4().xy) / float2(network.grid.xy) : rng.next4().xy;
        view = camera_direction(pixel * float2(frame.frame.yz), float2(frame.frame.yz));
        travelled = brick_collision(camera, view, 0, collide ? extinction : transport, rng);
        pos = camera + travelled * view;
    }
    network_samples[base + 15] = travelled < 0.0 ? 0.0 : 1.0;
    if (travelled < 0.0)
        return;
    BrickWalk walk = BrickWalk(pos, float3(0.0, 1.0, 0.0), 0.0, 0);
    uint cascade = walk.cascade;
    float edge = brick_edge(cascade);
    // Every other sample is moved to one of the nodes the bricks hold their light at,
    // the eight about it each as likely as the point's light takes of it.
    float4 pick = rng.next4();
    bool node = !collide && (index & 1) != 0 && !walk.air();
    if (node)
    {
        float3 low = bricks.corners[cascade].xyz + float3(walk.place()) * edge;
        float3 within = saturate((pos - low) / edge) * float(LIGHT_SAMPLES - 1);
        float3 below = min(floor(within), float(LIGHT_SAMPLES - 2));
        pos = low + (below + select(pick.xyz < within - below, float3(1.0), float3(0.0))) * edge / float(LIGHT_SAMPLES - 1);
    }
    float4 lit = walk.air() ? float4(0.0) : walk.light(pos);
    network_samples[base] = pos.x;
    network_samples[base + 1] = pos.y;
    network_samples[base + 2] = pos.z;
    network_samples[base + 3] = float(cascade);
    network_samples[base + 4] = density_at(pos, cascade);
    network_samples[base + 5] = node ? 1.0 : 0.0;
    network_samples[base + 6] = brick_optical_depth(pos, sun, cascade, extinction, FLOAT_MAX, POINT_DEPTH_MAX, 0.5);
    network_samples[base + 7] = brick_optical_depth(pos, -sun, cascade, extinction, FLOAT_MAX, POINT_DEPTH_MAX, 0.5);
    network_samples[base + 8] = lit.x;
    network_samples[base + 9] = lit.y;
    network_samples[base + 10] = lit.z;
    network_samples[base + 11] = lit.w;
    network_samples[base + 12] = travelled;
    network_samples[base + 13] = edge / float(BRICK_VOXELS);
    network_samples[base + 14] = transport;

    ReadFrame read = ReadFrame();
    uint sun_direction = 0;
    for (uint d = 0; d < DIRECTIONS; d++)
    {
        float4 direction = read.direction(d);
        for (uint r = 0; r <= RADII; r++)
        {
            float reach = r < RADII ? RADIUS[r] / transport : FLOAT_MAX;
            network_samples[base + SAMPLE_DEPTHS + d * (RADII + 1) + r] = brick_optical_depth(pos, direction.xyz, cascade, transport, reach, DIRECTION_DEPTH_MAX, 0.5);
        }
        bool towards_sun = direction.w != 2.0;
        for (uint r = 0; r < RADII; r++)
        {
            float3 tap = pos + RADIUS[r] / transport * direction.xyz;
            network_samples[base + SAMPLE_TAPS + d * RADII + r] = density_at(tap, cascade);
            if (towards_sun)
                network_samples[base + SAMPLE_SUN_TAPS + sun_direction * RADII + r] = brick_optical_depth(tap, sun, cascade, extinction, FLOAT_MAX, TAP_DEPTH_MAX, 0.5);
        }
        if (towards_sun)
            sun_direction++;
    }
    write_spheres(base + SAMPLE_SPHERES, pos, cascade);
    uint slot = walk.air() ? 0 : walk.word >> BRICK_SLOT_SHIFT;
    float inputs[NETWORK_INPUTS];
    for (uint i = 0; i < NETWORK_INPUTS; i++)
        inputs[i] = 0.0;
    if (slot != 0)
        inputs = network_reads(slot - 1, cascade, walk.place(), pos, false, 0);
    for (uint i = 0; i < NETWORK_INPUTS; i++)
        network_samples[base + SAMPLE_INPUTS + i] = inputs[i];
    if (slot != 0)
        inputs = network_reads(slot - 1, cascade, walk.place(), pos, true, 0);
    for (uint i = 0; i < NETWORK_INPUTS; i++)
        network_samples[base + SAMPLE_INPUTS + NETWORK_INPUTS + i] = inputs[i];
    for (uint axis = 0; axis < 3; axis++)
        network_samples[base + SAMPLE_VIEW + axis] = view[axis];
    write_stencil(base + SAMPLE_STENCIL, pos, view, cascade, rng);
    float reads[STENCIL_VALUES];
    if ((bench.options.z & CLOUD_BENCH_NARROW_MIPS) != 0)
        stencil_reads<true>(pos, view, 0, reads);
    else
        stencil_reads<false>(pos, view, 0, reads);
    for (uint i = 0; i < STENCIL_VALUES; i++)
        network_samples[base + SAMPLE_PYRAMID + i] = reads[i];
    // The kernel's frame: its second axis the view crossed with a direction drawn evenly.
    float3 across = 0.0;
    while (dot(across, across) < 1e-4)
        across = cross(view, sample_sphere_uniform(rng.next4().xy));
    across = normalize(across);
    for (uint axis = 0; axis < 3; axis++)
        network_samples[base + SAMPLE_MRPNN + axis] = across[axis];
    network_samples[base + SAMPLE_MRPNN + 3] = mrpnn_voxel();
    float taps[MRPNN_VALUES];
    mrpnn_reads(pos, view, across, cascade, taps);
    for (uint i = 0; i < MRPNN_VALUES; i++)
        network_samples[base + SAMPLE_MRPNN + 4 + i] = taps[i];
    // Walked as deep as the view's march follows the cloud behind a point.
    network_samples[base + SAMPLE_ONWARD] = brick_optical_depth(pos, view, cascade, extinction, FLOAT_MAX, -log(bench.medium.z), 0.5);
}

// The stencil about `pos`, a point of `cascade`, for a view along `view`, into
// `network_samples` from `at`.
void write_stencil(uint at, float3 pos, float3 view, uint cascade, inout Rng rng)
{
    float extinction = bench.medium.x * bench.origin.w;
    float share = 1.0 - cloud_phase_mean_cosine(true);
    float3 sun = frame.sun_direction.xyz;
    float3x3 axes = stencil_frame(sun, view);
    for (uint level = 0; level < STENCIL_LEVELS; level++)
    {
        float far = stencil_reach(level);
        for (uint d = 0; d < STENCIL_DIRECTIONS; d++)
        {
            float3 tap = pos + far * mul(stencil_direction(d), axes);
            uint value = at + 2 * (level * STENCIL_DIRECTIONS + d);
            float density = 0.0;
            for (uint cell = 0; cell < BOX_DENSITY_CELLS * BOX_DENSITY_CELLS * BOX_DENSITY_CELLS; cell++)
                density += density_at(box_point(tap, far, cell, BOX_DENSITY_CELLS, rng), cascade);
            float sunlit = 0.0;
            for (uint cell = 0; cell < BOX_SUN_CELLS * BOX_SUN_CELLS * BOX_SUN_CELLS; cell++)
            {
                float3 at = box_point(tap, far, cell, BOX_SUN_CELLS, rng);
                sunlit += density_at(at, cascade) * exp(-share * brick_optical_depth(at, sun, cascade, extinction, FLOAT_MAX, TAP_DEPTH_MAX, 0.5));
            }
            network_samples[value] = density / float(BOX_DENSITY_CELLS * BOX_DENSITY_CELLS * BOX_DENSITY_CELLS);
            network_samples[value + 1] = sunlit / float(BOX_SUN_CELLS * BOX_SUN_CELLS * BOX_SUN_CELLS);
        }
    }
}

// A jittered point in cell `cell` of the `cells` along each axis of the box `side` wide
// about `centre`.
float3 box_point(float3 centre, float side, uint cell, uint cells, inout Rng rng)
{
    float3 place = float3(cell % cells, cell / cells % cells, cell / (cells * cells));
    return centre + ((place + rng.next4().xyz) / float(cells) - 0.5) * side;
}

// Where a path from `pos` along `dir`, near `cascade`, ends after at most `collisions`
// collisions, every scatter with the phase's reduced peak: the sun's light it scattered
// on the way per unit irradiance, and whether it left the clouds, along which direction
// and after how many collisions.
struct PathEnd
{
    float scattered;
    bool left;
    float3 dir;
    uint met;

    __init(float3 pos, float3 dir, uint cascade, uint collisions, inout Rng rng)
    {
        float extinction = bench.medium.x * bench.origin.w;
        float3 sun = frame.sun_direction.xyz;
        bool sun_shines = (bench.options.z & CLOUD_BENCH_SUN) != 0;
        scattered = 0.0;
        left = false;
        for (met = 0; met < collisions; met++)
        {
            float t = brick_collision(pos, dir, cascade, extinction, rng);
            if (t < 0.0)
            {
                left = true;
                break;
            }
            pos += t * dir;
            cascade = cascade_of(pos, cascade);
            if (sun_shines)
                scattered += cloud_phase(dot(dir, sun), true) * brick_transmittance(pos, sun, cascade, extinction, rng);
            dir = sample_cloud_phase(rng.next4().xyz, dir, true);
        }
        this.dir = dir;
    }
};

// A thread to a sample: `network.counts.z` paths from its point, and as many on from it
// as its view's.
[shader("compute")]
[numthreads(64, 1, 1)]
void network_paths(uint3 thread: SV_DispatchThreadID)
{
    uint index = thread_index(thread);
    if (index >= network.counts.x)
        return;
    uint base = SAMPLE_VALUES * index;
    if (network_samples[base + 15] == 0.0)
        return;
    float3 origin = float3(network_samples[base], network_samples[base + 1], network_samples[base + 2]);
    uint first = uint(network_samples[base + 3]);
    float3 view = float3(network_samples[base + SAMPLE_VIEW], network_samples[base + SAMPLE_VIEW + 1], network_samples[base + SAMPLE_VIEW + 2]);
    // Keyed apart from the points' draws and from every other dispatch's.
    Rng rng = Rng(uint2(index & 0xffff, index >> 16), 0x9e3779b9u * (network.counts.y + 1) + network.counts.w);
    ReadFrame read = ReadFrame();
    float tally[TALLY_VALUES];
    for (uint value = 0; value < TALLY_VALUES; value++)
        tally[value] = 0.0;
    for (uint path = 0; path < network.counts.z; path++)
    {
        PathEnd end = PathEnd(origin, sample_sphere_uniform(rng.next4().xy), first, bench.options.y, rng);
        tally[0] += end.scattered;
        tally[1] += end.scattered * end.scattered;
        if (end.left)
        {
            float3 radiance = bench_sky.SampleLevel(linear_repeat_u, sky_uv(end.dir), 0.0).rgb;
            float luminance = dot(radiance, REC709_LUMINANCE);
            tally[TALLY_SKY] += radiance.r;
            tally[TALLY_SKY + 1] += radiance.g;
            tally[TALLY_SKY + 2] += radiance.b;
            tally[TALLY_SKY + 3] += luminance * luminance;
            tally[TALLY_UNSCATTERED] += end.met == 0 ? 1.0 : 0.0;
            float basis[SH3_COUNT] = sh_basis<3>(end.dir);
            for (uint j = 0; j < SH3_COUNT; j++)
                tally[TALLY_HARMONICS + j] += basis[j];
            tally[TALLY_PARTS + sky_part(read, end.dir)] += 1.0;
        }
        // The point is the view's first collision, whose scatter keeps the phase's peak
        // as the reference's first does.
        PathEnd seen = PathEnd(origin, sample_cloud_phase(rng.next4().xyz, view, false), first, bench.options.y - 1, rng);
        tally[TALLY_VIEW] += seen.scattered;
        tally[TALLY_VIEW + 1] += seen.scattered * seen.scattered;
        if (seen.left)
        {
            float3 radiance = bench_sky.SampleLevel(linear_repeat_u, sky_uv(seen.dir), 0.0).rgb;
            tally[TALLY_VIEW + 2] += radiance.r;
            tally[TALLY_VIEW + 3] += radiance.g;
            tally[TALLY_VIEW + 4] += radiance.b;
            SkyNodeWeights nodes = sky_node_weights(seen.dir, frame.sun_direction.xyz);
            for (uint entry = 0; entry < SKY_NODE_REACH; entry++)
                tally[TALLY_VIEW_NODES + nodes.nodes[entry]] += nodes.weights[entry];
        }
    }
    for (uint value = 0; value < TALLY_VALUES; value++)
        network_tally[TALLY_VALUES * index + value] += tally[value];
}

// python/clouds/light_network/train.py's clamp of the outputs.
static const float OUTPUT_MIN = -12.0;
static const float OUTPUT_MAX = 6.0;

// The groups of a kernel a group to a slot, and of `network_light_nodes`, lie in rows of
// this many, as modes/cloud_bricks.slang's `count_bricks` counts the first.
static const uint GROUP_ROW = 1u << 10;

// The corners the network lights, each once though as many as eight bricks share it:
// per corner, BRICK_CORNERS times its slot and which of its brick's it is. From
// BRICK_CORNERS times the pool's slots on, the nodes it lights that are not corners, in
// a cascade lit at every node: per node, BRICK_NODES times its slot and its index.
RWStructuredBuffer<uint> network_nodes;
// The corners listed so far and those of the list `count_nodes` closed, then the same
// of the other nodes.
RWStructuredBuffer<uint> network_cursor;
RWStructuredBuffer<uint> network_arguments;

// A brick the network lights: one of a slot that the view may read.
struct LitBrick
{
    uint slot;
    uint cascade;
    uint3 place;
    float edge;
    float3 low;

    // False where the group's slot holds no such brick.
    [mutating]
    bool find(uint3 group)
    {
        slot = group.y * GROUP_ROW + group.x;
        if (slot >= min(brick_cursor[0], bricks.size.z))
            return false;
        uint index = brick_slots[slot];
        // A brick whose voxels came out all air has given its slot up.
        if ((brick_table[index] >> BRICK_SLOT_SHIFT) != slot + 1)
            return false;
        uint side = bricks.size.x;
        cascade = index / (side * side * side);
        place = uint3(index % side, index / side % side, index / (side * side) % side);
        edge = brick_edge(cascade);
        low = bricks.corners[cascade].xyz + float3(place) * edge;
        return brick_seen(low, edge);
    }
};

// Per corner of the group's brick, whether the brick lights it; and where its corners
// and its other nodes start in their lists.
static groupshared uint corner_listed[BRICK_CORNERS];
static groupshared uint corners_first;
static groupshared uint between_first;

// The nodes of a brick, and those of them not corners.
static const uint BRICK_NODES = LIGHT_SAMPLES * LIGHT_SAMPLES * LIGHT_SAMPLES;
static const uint NODES_BETWEEN = BRICK_NODES - BRICK_CORNERS;

// The node of a brick at `index`, x fastest.
uint3 brick_node(uint index)
{
    return uint3(index % LIGHT_SAMPLES, index / LIGHT_SAMPLES % LIGHT_SAMPLES, index / (LIGHT_SAMPLES * LIGHT_SAMPLES));
}

// A group to a slot, a thread to a corner of its brick: lists the corners the brick
// lights, and in a cascade lit at every node its other nodes.
[shader("compute")]
[numthreads(2, 2, 2)]
void list_nodes(uint3 group: SV_GroupID, uint3 corner: SV_GroupThreadID, uint thread: SV_GroupIndex)
{
    LitBrick brick;
    bool found = brick.find(group);
    bool own = found && corner_owner(brick.cascade, brick.place + corner).x == brick.slot;
    bool every = found && brick.cascade >= bench.far_light.z;
    corner_listed[thread] = uint(own);
    GroupMemoryBarrierWithGroupSync();
    if (thread == 0)
    {
        uint count = 0;
        for (uint i = 0; i < BRICK_CORNERS; i++)
            count += corner_listed[i];
        InterlockedAdd(network_cursor[0], count, corners_first);
        if (every)
            InterlockedAdd(network_cursor[2], NODES_BETWEEN, between_first);
    }
    GroupMemoryBarrierWithGroupSync();
    if (every)
    {
        // The thread takes every BRICK_CORNERS-th node between corners from its own on.
        uint between = 0;
        for (uint index = 0; index < BRICK_NODES; index++)
        {
            if (all(brick_node(index) % (LIGHT_SAMPLES - 1) == 0))
                continue;
            if (between % BRICK_CORNERS == thread)
                network_nodes[BRICK_CORNERS * bricks.size.z + between_first + between] = BRICK_NODES * brick.slot + index;
            between++;
        }
    }
    if (!own)
        return;
    uint before = 0;
    for (uint i = 0; i < thread; i++)
        before += corner_listed[i];
    network_nodes[corners_first + before] = BRICK_CORNERS * brick.slot + thread;
}

// Closes the lists for the kernels over them, whose groups it counts, over the corners
// and over every listed node, and empties them for the next frame's.
[shader("compute")]
[numthreads(1, 1, 1)]
void count_nodes()
{
    uint corners = network_cursor[0];
    uint between = network_cursor[2];
    network_cursor[0] = 0;
    network_cursor[1] = corners;
    network_cursor[2] = 0;
    network_cursor[3] = between;
    for (uint list = 0; list < 2; list++)
    {
        uint groups = (corners + list * between + NODE_GROUP - 1) / NODE_GROUP;
        network_arguments[3 * list] = min(groups, GROUP_ROW);
        network_arguments[3 * list + 1] = (groups + GROUP_ROW - 1) / GROUP_ROW;
        network_arguments[3 * list + 2] = 1;
    }
}

[format("rg16f")]
RWTexture3D<float2> brick_falloff_target;

// The network's light at node `node` of the lit brick at `brick` of `cascade`, into its
// slot `slot`: the sun's less the beam through the rescaled medium, which the view's
// march adds at each of its steps, and how fast what is left falls with the depth
// towards the sun. With `network.counts.y` not zero each direction is walked from the
// node, which is slow and what the ways stand in for; with `bench.detail.y` on, a node
// not a corner walks out that many bricks and reads the ways from there.
void light_node(uint slot, uint cascade, uint3 brick, uint3 node)
{
    float3 pos = bricks.corners[cascade].xyz + (float3(brick) + float3(node) / float(LIGHT_SAMPLES - 1)) * brick_edge(cascade);
    // A corner's ways are its own; elsewhere they are the corners' unless marched.
    bool corner = all(node != 1);
    float inputs[NETWORK_INPUTS] = network_reads(slot, cascade, brick, pos, network.counts.y != 0, corner ? 0 : bench.detail.y);
    float rate;
    float outputs[NETWORK_OUTPUTS] = network_outputs(inputs, rate);
    // Held to the range the network was fitted within, whatever it reads.
    rate = outputs[0] > OUTPUT_MIN && outputs[0] < OUTPUT_MAX ? rate : 0.0;
    for (uint o = 0; o < NETWORK_OUTPUTS; o++)
        outputs[o] = clamp(outputs[o], OUTPUT_MIN, OUTPUT_MAX);
    // The bare sky's fluence: its radiance over every direction.
    float3 bare = (bench.options.z & CLOUD_BENCH_SKY) != 0 ? sqrt(4.0 * PI) * bench_sun.Load(int3(1, 0, 0)).rgb : float3(0.0);
    // The first input is the log of one more than the transport depth towards the sun.
    float towards = exp(inputs[0]) - 1.0;
    float beam = exp(-towards);
    float sun = exp(outputs[0]);
    // The scattered sun is held no less than none: a node where the network falls short
    // of the beam would otherwise take it from the shadowed points beside it.
    float scattered = max(sun - beam, 0.0);
    // Its fall is the whole sun's less the beam's own, held to the beam's rate at most
    // either way, past which carrying it from the node would outgrow what feeds it.
    float falls = scattered > 0.0 ? clamp(-(sun * rate / (1.0 + towards) + beam) / scattered, -1.0, 1.0) : 0.0;
    uint3 texel = light_texel(slot) + node;
    brick_light_target[texel] = float4(scattered, exp(float3(outputs[1], outputs[2], outputs[3])) * bare);
    brick_falloff_target[texel] = float2(towards, falls);
}

// A thread to a listed node, the corners' and then the others': the network's light
// there.
[shader("compute")]
[numthreads(NODE_GROUP, 1, 1)]
void network_light_nodes(uint3 group: SV_GroupID, uint3 thread: SV_GroupThreadID)
{
    uint listed = (group.y * GROUP_ROW + group.x) * NODE_GROUP + thread.x;
    uint corners = network_cursor[1];
    if (listed >= corners + network_cursor[3])
        return;
    bool corner = listed < corners;
    uint entry = corner ? network_nodes[listed] : network_nodes[BRICK_CORNERS * bricks.size.z + listed - corners];
    uint per_slot = corner ? BRICK_CORNERS : BRICK_NODES;
    uint slot = entry / per_slot;
    uint index = brick_slots[slot];
    uint side = bricks.size.x;
    uint3 node = corner ? (LIGHT_SAMPLES - 1) * brick_corner(entry % per_slot) : brick_node(entry % per_slot);
    light_node(slot, index / (side * side * side), uint3(index % side, index / side % side, index / (side * side) % side), node);
}

// A group to a slot, a thread to a node of its brick: the mean of the light at the
// brick's corners the node lies between, each read where the brick that lit it holds
// it. A corner the brick lit itself is left as it is, as is every node of a cascade
// lit at every node (`bench.far_light.z` on), which `network_light_nodes` lit.
[shader("compute")]
[numthreads(LIGHT_SAMPLES, LIGHT_SAMPLES, LIGHT_SAMPLES)]
void share_nodes(uint3 group: SV_GroupID, uint3 node: SV_GroupThreadID)
{
    LitBrick brick;
    if (!brick.find(group))
        return;
    if (brick.cascade >= bench.far_light.z && any(node == 1))
        return;
    float4 sum = 0.0;
    float2 falloff = 0.0;
    float count = 0.0;
    bool lit_here = false;
    for (uint choice = 0; choice < BRICK_CORNERS; choice++)
    {
        uint3 corner = brick_corner(choice);
        if (any(node != 1 && node != (LIGHT_SAMPLES - 1) * corner))
            continue;
        uint4 owner = corner_owner(brick.cascade, brick.place + corner);
        lit_here = all(node != 1) && owner.x == brick.slot;
        uint3 texel = light_texel(owner.x) + (LIGHT_SAMPLES - 1) * owner.yzw;
        sum += brick_light_target[texel];
        falloff += brick_falloff_target[texel];
        count += 1.0;
    }
    if (lit_here)
        return;
    brick_light_target[light_texel(brick.slot) + node] = sum / count;
    brick_falloff_target[light_texel(brick.slot) + node] = falloff / count;
}

// A group to a slot, a thread to a node of its brick: the light there by
// `network.counts.z` paths from the node, keyed by `network.counts.y`: what the network
// is fitted to, at the nodes themselves, for telling the network's error from that of
// holding light at nodes. A frame's is noisy and the view's march linear in it, so the
// frames' mean converges as their paths together would; no sum is kept, a brick's slot
// being another's the frame after.
[shader("compute")]
[numthreads(LIGHT_SAMPLES, LIGHT_SAMPLES, LIGHT_SAMPLES)]
void network_truth_bricks(uint3 group: SV_GroupID, uint3 node: SV_GroupThreadID)
{
    uint slot = group.y * GROUP_ROW + group.x;
    if (slot >= min(brick_cursor[0], bricks.size.z))
        return;
    uint index = brick_slots[slot];
    if ((brick_table[index] >> BRICK_SLOT_SHIFT) != slot + 1)
        return;
    uint side = bricks.size.x;
    uint first = index / (side * side * side);
    uint3 brick = uint3(index % side, index / side % side, index / (side * side) % side);
    float edge = brick_edge(first);
    float3 low = bricks.corners[first].xyz + float3(brick) * edge;
    float3 origin = low + float3(node) / float(LIGHT_SAMPLES - 1) * edge;
    uint at = LIGHT_SAMPLES * LIGHT_SAMPLES * LIGHT_SAMPLES * slot + (node.z * LIGHT_SAMPLES + node.y) * LIGHT_SAMPLES + node.x;
    float4 sum = 0.0;
    Rng rng = Rng(uint2(at & 0xffff, at >> 16), 0x9e3779b9u * (network.counts.y + 1) + network.counts.w);
    float extinction = bench.medium.x * bench.origin.w;
    float3 sun = frame.sun_direction.xyz;
    bool sun_shines = (bench.options.z & CLOUD_BENCH_SUN) != 0;
    bool sky_shines = (bench.options.z & CLOUD_BENCH_SKY) != 0;
    for (uint path = 0; path < network.counts.z; path++)
    {
        float3 pos = origin;
        float3 dir = sample_sphere_uniform(rng.next4().xy);
        uint cascade = first;
        for (uint bounce = 0; bounce < bench.options.y; bounce++)
        {
            float t = brick_collision(pos, dir, cascade, extinction, rng);
            if (t < 0.0)
            {
                if (sky_shines)
                    sum.yzw += bench_sky.SampleLevel(linear_repeat_u, sky_uv(dir), 0.0).rgb;
                break;
            }
            pos += t * dir;
            cascade = cascade_of(pos, cascade);
            if (sun_shines)
                sum.x += cloud_phase(dot(dir, sun), true) * brick_transmittance(pos, sun, cascade, extinction, rng);
            dir = sample_cloud_phase(rng.next4().xyz, dir, true);
        }
    }
    float towards = brick_optical_depth(origin, sun, first, extinction, sun_plane(origin, sun, low, edge), FLOAT_MAX, 0.5) + sun_plane_depth(slot, first, origin);
    float share = 1.0 - cloud_phase_mean_cosine(true);
    float4 light = 4.0 * PI * sum / float(network.counts.z);
    brick_light_target[light_texel(slot) + node] = float4(light.x + exp(-towards) - exp(-share * towards), light.yzw);
}
