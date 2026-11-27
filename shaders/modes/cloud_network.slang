// Samples for fitting a network to the clouds' light (src/render/clouds/LightNetwork.zig,
// python/clouds/light_network): points drawn as the sphere light's march weighs its
// light along the view, each with what a network might read of the cloud about it and
// with the light there as paths traced back from it find it.
//
//     network_points  per sample, its point and everything read about it
//     network_paths   per sample, paths from its point: the sun's light past its first
//                     scatter and the sky's, summed over the dispatches
//
// A sample's light is the fluence there: what arrives from every direction, which a
// path from the point along a direction drawn evenly finds as the reference's paths
// find a pixel's, every scatter with the phase's reduced peak.

import atmosphere.phase;
import clouds.bench_frame;
import clouds.brick_map;
import clouds.cloud_record;
import clouds.light_network;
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
// as walks from the point give them.
static const uint SAMPLE_INPUTS = SAMPLE_SPHERES + SPHERE_VALUES;
static const uint SAMPLE_VALUES = SAMPLE_INPUTS + 2 * NETWORK_INPUTS;
// The sun's light past its first scatter and its square, the sky's radiance, its
// luminance's square, the paths that met no cloud, the sky's harmonics, and how many
// paths left towards each part of the sky.
static const uint TALLY_SKY = 2;
static const uint TALLY_UNSCATTERED = 6;
static const uint TALLY_HARMONICS = 7;
static const uint TALLY_PARTS = TALLY_HARMONICS + SH3_COUNT;
// The sky's parts: bands of the direction's height, finest about the horizon where the
// sky varies fastest, each in quarters about the vertical, the first under the sun.
static const uint SKY_BANDS = 6;
static const float SKY_BAND_TOP[SKY_BANDS] = { -0.25, 0.0, 0.1, 0.3, 0.6, 1.0 };
static const uint SKY_QUARTERS = 4;
static const uint TALLY_VALUES = TALLY_PARTS + SKY_BANDS * SKY_QUARTERS;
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
    // the sphere light's march weighs its light.
    float3 pos = 0.0;
    float travelled = -1.0;
    for (uint attempt = 0; attempt < ATTEMPTS && travelled < 0.0; attempt++)
    {
        float3 view = camera_direction(rng.next4().xy * float2(frame.frame.yz));
        travelled = brick_collision(camera, view, 0, transport, rng);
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
    bool node = (index & 1) != 0 && !walk.air();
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
        inputs = network_reads(slot - 1, cascade, walk.place(), pos, false);
    for (uint i = 0; i < NETWORK_INPUTS; i++)
        network_samples[base + SAMPLE_INPUTS + i] = inputs[i];
    if (slot != 0)
        inputs = network_reads(slot - 1, cascade, walk.place(), pos, true);
    for (uint i = 0; i < NETWORK_INPUTS; i++)
        network_samples[base + SAMPLE_INPUTS + NETWORK_INPUTS + i] = inputs[i];
}

// A thread to a sample: `network.counts.z` paths from its point.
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
    // Keyed apart from the points' draws and from every other dispatch's.
    Rng rng = Rng(uint2(index & 0xffff, index >> 16), 0x9e3779b9u * (network.counts.y + 1) + network.counts.w);
    float extinction = bench.medium.x * bench.origin.w;
    float3 sun = frame.sun_direction.xyz;
    bool sun_shines = (bench.options.z & CLOUD_BENCH_SUN) != 0;
    ReadFrame read = ReadFrame();
    float tally[TALLY_VALUES];
    for (uint value = 0; value < TALLY_VALUES; value++)
        tally[value] = 0.0;
    for (uint path = 0; path < network.counts.z; path++)
    {
        float3 pos = origin;
        float3 dir = sample_sphere_uniform(rng.next4().xy);
        uint cascade = first;
        float scattered = 0.0;
        for (uint bounce = 0; bounce < bench.options.y; bounce++)
        {
            float t = brick_collision(pos, dir, cascade, extinction, rng);
            if (t < 0.0)
            {
                float3 radiance = bench_sky.SampleLevel(linear_repeat_u, sky_uv(dir), 0.0).rgb;
                float luminance = dot(radiance, REC709_LUMINANCE);
                tally[TALLY_SKY] += radiance.r;
                tally[TALLY_SKY + 1] += radiance.g;
                tally[TALLY_SKY + 2] += radiance.b;
                tally[TALLY_SKY + 3] += luminance * luminance;
                tally[TALLY_UNSCATTERED] += bounce == 0 ? 1.0 : 0.0;
                float basis[SH3_COUNT] = sh_basis<3>(dir);
                for (uint j = 0; j < SH3_COUNT; j++)
                    tally[TALLY_HARMONICS + j] += basis[j];
                tally[TALLY_PARTS + sky_part(read, dir)] += 1.0;
                break;
            }
            pos += t * dir;
            cascade = cascade_of(pos, cascade);
            if (sun_shines)
                scattered += cloud_phase(dot(dir, sun), true) * brick_transmittance(pos, sun, cascade, extinction, rng);
            dir = sample_cloud_phase(rng.next4().xyz, dir, true);
        }
        tally[0] += scattered;
        tally[1] += scattered * scattered;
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
static const uint BRICK_NODES = LIGHT_SAMPLES * LIGHT_SAMPLES * LIGHT_SAMPLES;
// The nodes `network_light_nodes` lights in one group.
static const uint NODE_GROUP = 32;

// The nodes the network lights, each once though as many as eight bricks hold it: per
// node, BRICK_NODES times its slot and its place among its brick's.
RWStructuredBuffer<uint> network_nodes;
// The nodes listed so far, and those of the list `count_nodes` closed.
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

// Which brick's node lights `node` of the lit brick at `place`: a node on a brick's
// face is its neighbour's too, and of the lit bricks that hold it the one highest
// along x, then y, then z lights it for them all. x the slot, yzw the node.
uint4 node_owner(uint cascade, uint3 place, uint3 node)
{
    // In half edges, which the nodes are apart.
    uint3 at = (LIGHT_SAMPLES - 1) * place + node;
    bool3 on_face = at % (LIGHT_SAMPLES - 1) == 0;
    float edge = brick_edge(cascade);
    for (uint choice = 0; choice < 8; choice++)
    {
        bool3 lower = (choice & uint3(1, 2, 4)) != 0;
        if (any(lower && !on_face))
            continue;
        int3 other = int3(at / (LIGHT_SAMPLES - 1)) - int3(lower);
        if (any(other < 0) || any(other >= int(bricks.size.x)))
            continue;
        uint slot = brick_table[brick_index(cascade, uint3(other))] >> BRICK_SLOT_SHIFT;
        if (slot != 0 && brick_seen(bricks.corners[cascade].xyz + float3(other) * edge, edge))
            return uint4(slot - 1, at - (LIGHT_SAMPLES - 1) * uint3(other));
    }
    // The brick itself is among them.
    return 0;
}

// Per node of the group's brick, whether the brick lights it; and where its nodes
// start in the list.
static groupshared uint node_listed[BRICK_NODES];
static groupshared uint nodes_first;

// A group to a slot, a thread to a node of its brick: lists the nodes the brick
// lights.
[shader("compute")]
[numthreads(LIGHT_SAMPLES, LIGHT_SAMPLES, LIGHT_SAMPLES)]
void list_nodes(uint3 group: SV_GroupID, uint3 node: SV_GroupThreadID, uint thread: SV_GroupIndex)
{
    LitBrick brick;
    bool own = brick.find(group) && node_owner(brick.cascade, brick.place, node).x == brick.slot;
    node_listed[thread] = uint(own);
    GroupMemoryBarrierWithGroupSync();
    if (thread == 0)
    {
        uint count = 0;
        for (uint i = 0; i < BRICK_NODES; i++)
            count += node_listed[i];
        InterlockedAdd(network_cursor[0], count, nodes_first);
    }
    GroupMemoryBarrierWithGroupSync();
    if (!own)
        return;
    uint before = 0;
    for (uint i = 0; i < thread; i++)
        before += node_listed[i];
    network_nodes[nodes_first + before] = BRICK_NODES * brick.slot + thread;
}

// Closes the list for `network_light_nodes`, whose groups it counts, and empties it for
// the next frame's.
[shader("compute")]
[numthreads(1, 1, 1)]
void count_nodes()
{
    uint nodes = network_cursor[0];
    network_cursor[0] = 0;
    network_cursor[1] = nodes;
    uint groups = (nodes + NODE_GROUP - 1) / NODE_GROUP;
    network_arguments[0] = min(groups, GROUP_ROW);
    network_arguments[1] = (groups + GROUP_ROW - 1) / GROUP_ROW;
    network_arguments[2] = 1;
}

// A thread to a listed node: the network's light there, the sun's less the beam
// through the rescaled medium, which the view's march adds at each of its steps. With
// `network.counts.y` not zero each direction is walked from the node, which is slow and
// what the ways' depths stand in for.
[shader("compute")]
[numthreads(NODE_GROUP, 1, 1)]
void network_light_nodes(uint3 group: SV_GroupID, uint3 thread: SV_GroupThreadID)
{
    uint at = (group.y * GROUP_ROW + group.x) * NODE_GROUP + thread.x;
    if (at >= network_cursor[1])
        return;
    uint slot = network_nodes[at] / BRICK_NODES;
    uint within = network_nodes[at] % BRICK_NODES;
    uint3 node = uint3(within % LIGHT_SAMPLES, within / LIGHT_SAMPLES % LIGHT_SAMPLES, within / (LIGHT_SAMPLES * LIGHT_SAMPLES));
    uint index = brick_slots[slot];
    uint side = bricks.size.x;
    uint cascade = index / (side * side * side);
    uint3 brick = uint3(index % side, index / side % side, index / (side * side) % side);
    float3 pos = bricks.corners[cascade].xyz + (float3(brick) + float3(node) / float(LIGHT_SAMPLES - 1)) * brick_edge(cascade);
    float inputs[NETWORK_INPUTS] = network_reads(slot, cascade, brick, pos, network.counts.y != 0);
    // Held to the range the network was fitted within, whatever it reads.
    float outputs[NETWORK_OUTPUTS] = network_outputs(inputs);
    for (uint o = 0; o < NETWORK_OUTPUTS; o++)
        outputs[o] = clamp(outputs[o], OUTPUT_MIN, OUTPUT_MAX);
    // The bare sky's fluence: its radiance over every direction.
    float3 bare = (bench.options.z & CLOUD_BENCH_SKY) != 0 ? sqrt(4.0 * PI) * bench_sun.Load(int3(1, 0, 0)).rgb : float3(0.0);
    // The first input is the log of one more than the transport depth towards the sun.
    brick_light_target[light_texel(slot) + node] = float4(exp(outputs[0]) - exp(1.0 - exp(inputs[0])), exp(float3(outputs[1], outputs[2], outputs[3])) * bare);
}

// A group to a slot, a thread to a node of its brick: a node another brick lit takes
// that brick's light.
[shader("compute")]
[numthreads(LIGHT_SAMPLES, LIGHT_SAMPLES, LIGHT_SAMPLES)]
void share_nodes(uint3 group: SV_GroupID, uint3 node: SV_GroupThreadID)
{
    LitBrick brick;
    if (!brick.find(group))
        return;
    uint4 owner = node_owner(brick.cascade, brick.place, node);
    if (owner.x != brick.slot)
        brick_light_target[light_texel(brick.slot) + node] = brick_light_target[light_texel(owner.x) + owner.yzw];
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
