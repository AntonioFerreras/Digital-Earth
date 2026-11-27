// The light network (src/render/clouds/LightNetwork.zig, python/clouds/light_network):
// the sun's fluence and the sky's at a point from what is read of the cloud about it,
// in place of the sphere light's solve. Its reads are dimensionless, lengths in
// transport mean free paths, along the bench frame's own axes and diagonals: the
// bricks' nodes lie on lines along those, so that a line's light serves every node on
// it.

module light_network;

import atmosphere.phase;
import clouds.bench_frame;
import clouds.brick_map;
import common.constants;
import shared.bindings;
import shared.uniforms;

// The network's inputs' means and scales, then its layers, each its weights by rows
// and its biases, as python/clouds/light_network/export.py writes them.
public StructuredBuffer<float> network_weights;

// The directions the cloud is read along: towards the 26 neighbours of a cube's middle
// cell.
public static const uint NETWORK_DIRECTIONS = 26;
// A point's own reads: the transport depths towards the sun and on past the point,
// the density there, the sun's height, its cascade's voxel, and where the sun lies
// about the vertical.
public static const uint NETWORK_OWN = 7;
// Then per direction the transport depth along it, and per direction the sun's light
// that arrives from it after one scatter in the rescaled medium.
public static const uint NETWORK_INPUTS = NETWORK_OWN + 2 * NETWORK_DIRECTIONS;
public static const uint NETWORK_WIDTH = 64;
public static const uint NETWORK_LAYERS = 3;
// The log of the sun's whole fluence per unit irradiance, and of the sky's in each
// colour over the bare sky's.
public static const uint NETWORK_OUTPUTS = 4;
// The transport depth past which a direction's read stops.
public static const float DIRECTION_DEPTH_MAX = 32.0;

// Whether the view's march may read the light of the brick at `low`, of edge `edge`:
// the ball about it reaches into the camera's frustum. A brick it does not is left
// without light.
public bool brick_seen(float3 low, float edge)
{
    float3 from = low + 0.5 * edge - to_bench(frame.camera_position.xyz);
    float radius = 0.5 * sqrt(3.0) * edge;
    float ahead = dot(from, frame.camera_forward.xyz);
    // The tangents of the frustum's half angles across and up.
    float2 half = frame.camera_forward.w * float2(frame.camera_right.w, 1.0);
    float2 aside = abs(float2(dot(from, frame.camera_right.xyz), dot(from, frame.camera_up.xyz)));
    // A side plane's unit normal makes the ball's radius this much more aside.
    return all(aside <= ahead * half + radius * sqrt(1.0 + half * half));
}

// The frame the cloud is read in: the bench's.
public struct ReadFrame
{
    public float3 x;
    public float3 z;

    public __init()
    {
        x = float3(1.0, 0.0, 0.0);
        z = float3(0.0, 0.0, 1.0);
    }

    // The `index`-th of NETWORK_DIRECTIONS, and in w the square of its length before
    // it was made a unit: 1 along an axis, 3 along a diagonal.
    public float4 direction(uint index)
    {
        uint cell = index < 13 ? index : index + 1;
        float3 offset = float3(cell % 3, cell / 3 % 3, cell / 9) - 1.0;
        return float4(normalize(offset.x * x + offset.y * float3(0.0, 1.0, 0.0) + offset.z * z), dot(offset, offset));
    }
};

// The ways (modes/cloud_ways.slang): the sun's rays' lattices (clouds/brick_map.slang)
// along every direction the network reads, their rays a brick's edge apart. A slot
// holds, per way, WAY_SAMPLES rays an axis that cover its brick as the way sees it: per
// ray, at the brick's plane across the way, through its corner farthest along it, in x
// the transport optical depth on to the cascades' end, and in y the sun's light that
// arrives from there after one scatter in the rescaled medium, per unit irradiance and
// steradian times four pi.
public Texture3D<float2> way_depths;
// Per slot and way, the first of its brick's rays along each axis of the lattice, x in
// the low half and y in the high.
public StructuredBuffer<uint> way_first;

public static const uint WAY_COUNT = NETWORK_DIRECTIONS;
// A brick spans the root of three of its edges across a way at most, so its points
// lie between three rays, which are four once the first is rounded down.
public static const uint WAY_SAMPLES = 4;
// The rays past a cascade's box on each side of a lattice: those a brick at the box's
// edge reads beside it, and one for the rounding down of the first.
public static const float WAY_RAY_MARGIN = 3.0;

// The rays along a side of a way's lattice of a cascade: its box's span across any
// direction, and the margins.
public uint way_rays()
{
    return uint(ceil(float(bricks.size.x) * sqrt(3.0) + 2.0 * WAY_RAY_MARGIN));
}

// A slot's first texel of way `way` in the ways' pool.
public uint3 way_texel(uint slot, uint way)
{
    uint side = bricks.size.w;
    uint depth = bricks.size.z / (side * side);
    return uint3(WAY_SAMPLES * uint2(slot % side, slot / side % side), slot / (side * side) + way * depth);
}

// The layer of a cascade's lattice of way `way`.
public uint way_layer(uint cascade, uint way)
{
    return way * bricks.size.y + cascade;
}

// A way: the direction it is read towards, the read frame's of its index, and its
// lattice, whose rays are fixed in the bench frame.
public struct Way
{
    public uint index;
    public float3 towards;
    float3 across[2];

    public __init(ReadFrame read, uint index)
    {
        this.index = index;
        towards = read.direction(index).xyz;
        across[0] = normalize(cross(towards, abs(towards.y) < 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0)));
        across[1] = cross(towards, across[0]);
    }

    // What the lattice's rays of `cascade` are counted from.
    float2 origin(uint cascade)
    {
        float3 corner = bricks.corners[cascade].xyz / brick_edge(cascade);
        float2 lowest = float(bricks.size.x) * float2(dot(min(across[0], 0.0), float3(1.0)), dot(min(across[1], 0.0), float3(1.0)));
        return floor(float2(dot(corner, across[0]), dot(corner, across[1])) + lowest) - WAY_RAY_MARGIN;
    }

    // Where `pos` lies in `cascade`'s lattice, in rays.
    public float2 ray(uint cascade, float3 pos)
    {
        return float2(dot(pos, across[0]), dot(pos, across[1])) / brick_edge(cascade) - origin(cascade);
    }

    // A point of the line that is `ray` of `cascade`'s lattice.
    public float3 ray_point(uint cascade, float2 ray)
    {
        float2 at = (ray + origin(cascade)) * brick_edge(cascade);
        return at.x * across[0] + at.y * across[1];
    }
};

// The mean density of the brick whose table word is `word`.
public float brick_mean(uint word)
{
    return (word & BRICK_SOLID) != 0 ? 1.0 : float((word >> BRICK_MEAN_SHIFT) & BRICK_MEAN_STEPS) / float(BRICK_MEAN_STEPS);
}

// What of the sun's beam reaches `pos` through the rescaled medium, a point of the
// brick at `brick` of `cascade` whose table word is `word`: by the brick's sun depths,
// the way to its sun plane taken at its mean density; none where it has no slot.
public float sunlit(uint word, uint cascade, uint3 brick, float3 pos)
{
    uint slot = word >> BRICK_SLOT_SHIFT;
    if (slot == 0)
        return 0.0;
    float edge = brick_edge(cascade);
    float3 sun = frame.sun_direction.xyz;
    float to_plane = max(sun_plane(pos, sun, bricks.corners[cascade].xyz + float3(brick) * edge, edge), 0.0);
    float depth = bench.medium.x * bench.origin.w * brick_mean(word) * to_plane + sun_plane_depth(slot - 1, cascade, pos);
    return exp(-(1.0 - cloud_phase_mean_cosine(true)) * depth);
}

// What `way` holds at `pos`, a point of the brick of `slot` in `cascade` whose lowest
// corner is `low` and whose mean density `mean`, where `lit` of the sun's beam
// arrives: between the brick's rays about the point, the way to the brick's plane taken
// at the brick's mean.
public float2 way_at(Way way, uint slot, uint cascade, float3 low, float mean, float3 pos, float lit)
{
    uint first = way_first[WAY_COUNT * slot + way.index];
    float2 within = clamp(way.ray(cascade, pos) - float2(first & 0xffff, first >> 16), 0.0, float(WAY_SAMPLES - 1));
    uint3 texels;
    way_depths.GetDimensions(texels.x, texels.y, texels.z);
    float2 plane = way_depths.SampleLevel(linear_clamp, (float3(way_texel(slot, way.index)) + float3(0.5 + within, 0.5)) / float3(texels), 0.0);
    float before = graph_transport() * mean * max(sun_plane(pos, way.towards, low, brick_edge(cascade)), 0.0);
    return float2(before + plane.x, lit * (1.0 - exp(-before)) + exp(-before) * plane.y);
}

// What a way towards `dir` would hold at `pos`, near `cascade`, were its ray through
// the point itself: a walk from there, every quarter of a transport mean free path of
// it lit as the sun's depths at its own middle have it. Slow, and what the ways stand
// in for.
public float2 way_walked(float3 pos, float3 dir, uint cascade)
{
    float transport = graph_transport();
    float full = bench.medium.x * bench.origin.w;
    float share = 1.0 - cloud_phase_mean_cosine(true);
    float3 sun = frame.sun_direction.xyz;
    float2 held = 0.0;
    for (BrickWalk walk = BrickWalk(pos, dir, 0.0, cascade); walk.active() && held.x <= DIRECTION_DEPTH_MAX; walk.advance())
    {
        uint slot = walk.word >> BRICK_SLOT_SHIFT;
        if (walk.air() || slot == 0)
            continue;
        float depth = walk.optical_depth(FLOAT_MAX, transport, held.x, 0.5);
        float edge = brick_edge(walk.cascade);
        float3 low = bricks.corners[walk.cascade].xyz + float3(walk.place()) * edge;
        uint parts = clamp(uint(ceil(depth / WALKED_PART_DEPTH)), 1, WALKED_PARTS_MAX);
        float part = depth / float(parts);
        for (uint k = 0; k < parts; k++)
        {
            float3 at = pos + (walk.start + (float(k) + 0.5) / float(parts) * (walk.stop - walk.start)) * dir;
            float towards = brick_optical_depth(at, sun, walk.cascade, full, max(sun_plane(at, sun, low, edge), 0.0), FLOAT_MAX, 0.5) + sun_plane_depth(slot - 1, walk.cascade, at);
            held.y += exp(-held.x) * (1.0 - exp(-part)) * exp(-share * towards);
            held.x += part;
        }
    }
    return held;
}
static const float WALKED_PART_DEPTH = 0.25;
static const uint WALKED_PARTS_MAX = 16;

// The network's inputs at `pos`, a point of the brick of `slot`, at `brick` of
// `cascade`: its own reads, and what every way holds there, or with `walked` what a
// walk along each finds.
public float[NETWORK_INPUTS] network_reads(uint slot, uint cascade, uint3 brick, float3 pos, bool walked)
{
    float edge = brick_edge(cascade);
    float3 low = bricks.corners[cascade].xyz + float3(brick) * edge;
    float3 sun = frame.sun_direction.xyz;
    float full = bench.medium.x * bench.origin.w;
    float towards = brick_optical_depth(pos, sun, cascade, full, sun_plane(pos, sun, low, edge), FLOAT_MAX, 0.5) + sun_plane_depth(slot, cascade, pos);
    float inputs[NETWORK_INPUTS];
    own_reads(inputs, float2(towards, max(sun_ray_depth(cascade, pos) - towards, 0.0)), density_at(pos, cascade), cascade);
    float mean = brick_mean(brick_table[brick_index(cascade, brick)]);
    float lit = exp(-(1.0 - cloud_phase_mean_cosine(true)) * towards);
    ReadFrame read = ReadFrame();
    for (uint index = 0; index < WAY_COUNT; index++)
    {
        Way way = Way(read, index);
        float2 held = walked ? way_walked(pos, way.towards, cascade) : way_at(way, slot, cascade, low, mean, pos, lit);
        inputs[NETWORK_OWN + index] = log(1.0 + min(held.x, DIRECTION_DEPTH_MAX));
        inputs[NETWORK_OWN + NETWORK_DIRECTIONS + index] = sqrt(max(held.y, 0.0));
    }
    return inputs;
}

// The density at `pos`, near cascade `near`.
public float density_at(float3 pos, uint near)
{
    BrickWalk walk = BrickWalk(pos, float3(0.0, 1.0, 0.0), 0.0, near);
    return walk.active() && !walk.air() ? walk.density(pos) : 0.0;
}

// A point's own reads into `inputs`, where the optical depths towards the sun and on
// past it are `depths` and the density `density`, in `cascade`.
public void own_reads(out float inputs[NETWORK_INPUTS], float2 depths, float density, uint cascade)
{
    float share = 1.0 - cloud_phase_mean_cosine(true);
    for (uint i = NETWORK_OWN; i < NETWORK_INPUTS; i++)
        inputs[i] = 0.0;
    inputs[0] = log(1.0 + share * depths.x);
    inputs[1] = log(1.0 + share * depths.y);
    inputs[2] = density;
    inputs[3] = frame.sun_direction.y;
    inputs[4] = log(1.0 + brick_edge(cascade) / float(BRICK_VOXELS) * graph_transport());
    inputs[5] = frame.sun_direction.x;
    inputs[6] = frame.sun_direction.z;
}

// The network's outputs for `inputs`.
public float[NETWORK_OUTPUTS] network_outputs(float inputs[NETWORK_INPUTS])
{
    float layer[NETWORK_WIDTH];
    float next[NETWORK_WIDTH];
    uint at = 2 * NETWORK_INPUTS;
    for (uint o = 0; o < NETWORK_WIDTH; o++)
    {
        float sum = network_weights[at + NETWORK_INPUTS * NETWORK_WIDTH + o];
        for (uint i = 0; i < NETWORK_INPUTS; i++)
            sum += network_weights[at + o * NETWORK_INPUTS + i] * (inputs[i] - network_weights[i]) * network_weights[NETWORK_INPUTS + i];
        layer[o] = max(sum, 0.0);
    }
    at += NETWORK_INPUTS * NETWORK_WIDTH + NETWORK_WIDTH;
    for (uint hidden = 1; hidden < NETWORK_LAYERS; hidden++)
    {
        for (uint o = 0; o < NETWORK_WIDTH; o++)
        {
            float sum = network_weights[at + NETWORK_WIDTH * NETWORK_WIDTH + o];
            for (uint i = 0; i < NETWORK_WIDTH; i++)
                sum += network_weights[at + o * NETWORK_WIDTH + i] * layer[i];
            next[o] = max(sum, 0.0);
        }
        layer = next;
        at += NETWORK_WIDTH * NETWORK_WIDTH + NETWORK_WIDTH;
    }
    float outputs[NETWORK_OUTPUTS];
    for (uint o = 0; o < NETWORK_OUTPUTS; o++)
    {
        float sum = network_weights[at + NETWORK_WIDTH * NETWORK_OUTPUTS + o];
        for (uint i = 0; i < NETWORK_WIDTH; i++)
            sum += network_weights[at + o * NETWORK_WIDTH + i] * layer[i];
        outputs[o] = sum;
    }
    return outputs;
}
