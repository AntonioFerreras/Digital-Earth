// The light network (src/render/clouds/LightNetwork.zig, python/clouds/light_network):
// the sun's fluence and the sky's at a point from what is read of the cloud about it,
// in place of the sphere light's solve. Its reads are dimensionless, lengths in
// transport mean free paths, along the bench frame's own axes and diagonals: the
// bricks' corners lie on lines along those, so that a line's light serves every corner
// on it.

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

// The ways (modes/cloud_ways.slang): along every direction the network reads, the lines
// through the corners of a cascade's bricks, which a way's offset takes to one another.
// A ray down each line that a lit brick's corner lies on gives every such corner on it
// what the way holds there: x the transport optical depth from the corner on along the
// way to the cascades' end, y the sun's light that arrives from there after one scatter
// in the rescaled medium, per unit irradiance and steradian times four pi. Per slot,
// corner of its brick and way; a corner bricks share is held by its `corner_owner`.
public Texture3D<float2> way_corners;

public static const uint WAY_COUNT = NETWORK_DIRECTIONS;
public static const uint BRICK_CORNERS = 8;
public static const uint NO_SLOT = 0xffffffff;
// The corners one group of a kernel over the listed corners takes.
public static const uint NODE_GROUP = 32;

// The lines along a side of a way's lattice of a cascade.
public uint way_lines()
{
    return 2 * bricks.size.x + 1;
}

// The texel of way `way` at `corner` of a slot's brick in the ways' pool.
public uint3 way_texel(uint slot, uint3 corner, uint way)
{
    uint side = bricks.size.w;
    uint depth = bricks.size.z / (side * side);
    return uint3(2 * uint2(slot % side, slot / side % side) + corner.xy, 2 * (slot / (side * side)) + corner.z + way * 2 * depth);
}

// The layer of a cascade's lattice of way `way`.
public uint way_layer(uint cascade, uint way)
{
    return way * bricks.size.y + cascade;
}

// Which of a brick's corners the `index`-th of BRICK_CORNERS is.
public uint3 brick_corner(uint index)
{
    return uint3(index & 1, index >> 1 & 1, index >> 2 & 1);
}

// Which lit brick holds what is kept at the corner `at` of `cascade`'s bricks' corners:
// of the lit bricks it is a corner of, those of a slot that the view may read, the one
// highest along x, then y, then z. x its slot, or NO_SLOT where none is lit; yzw which
// of its corners.
public uint4 corner_owner(uint cascade, uint3 at)
{
    // Inside a group of bricks that holds no cloud no brick about the corner is lit.
    if (all(at % GROUP_BRICKS != 0) && brick_groups[group_index(cascade, at / GROUP_BRICKS)] == 0)
        return uint4(NO_SLOT, 0, 0, 0);
    float edge = brick_edge(cascade);
    for (uint choice = 0; choice < BRICK_CORNERS; choice++)
    {
        uint3 corner = brick_corner(choice);
        int3 brick = int3(at) - int3(corner);
        if (any(brick < 0) || any(brick >= int3(bricks.extent.xyz)))
            continue;
        uint slot = brick_table[brick_index(cascade, uint3(brick))] >> BRICK_SLOT_SHIFT;
        if (slot != 0 && brick_seen(bricks.corners[cascade].xyz + float3(brick) * edge, edge))
            return uint4(slot - 1, corner);
    }
    return uint4(NO_SLOT, 0, 0, 0);
}

// A way: the direction it is read towards, and the lattice of its lines, each through
// the corners its offset takes to one another. A line is named by where it meets the
// plane of the corners lowest along the way's major axis, the first it moves along.
public struct Way
{
    public uint index;
    // Towards, from a corner to the next on its line.
    public int3 offset;
    public float3 towards;
    bool3 major;
    // What a corner's place gains for each step up the major axis.
    int3 slope;

    public __init(uint index)
    {
        this.index = index;
        uint cell = index < 13 ? index : index + 1;
        offset = int3(cell % 3, cell / 3 % 3, cell / 9) - 1;
        towards = normalize(float3(offset));
        major = offset.x != 0 ? bool3(true, false, false) : (offset.y != 0 ? bool3(false, true, false) : bool3(false, false, true));
        slope = offset * (major.x ? offset.x : (major.y ? offset.y : offset.z));
    }

    // Which way along the major axis the way heads: 1 up, -1 down.
    public int rise()
    {
        return along(offset);
    }

    int along(int3 place)
    {
        return major.x ? place.x : (major.y ? place.y : place.z);
    }

    int2 across(int3 place)
    {
        return major.x ? place.yz : (major.y ? place.xz : place.xy);
    }

    // What keeps a line's name from falling below zero.
    int2 shift()
    {
        return select(across(slope) > 0, int2(bricks.size.x), int2(0));
    }

    // The line through the corner `at`.
    public uint2 line(uint3 at)
    {
        return uint2(across(int3(at)) - across(slope) * along(int3(at)) + shift());
    }

    // The corner of `line` that lies `up` along the major axis, which may be outside
    // the cascade.
    public int3 corner(uint2 line, int up)
    {
        int2 place = int2(line) - shift() + across(slope) * up;
        return major.x ? int3(up, place) : (major.y ? int3(place.x, up, place.y) : int3(place, up));
    }

    // The least and the most a corner of `line` inside the cascade lies up the major
    // axis; none where the least exceeds the most.
    public int2 span(uint2 line)
    {
        int3 ext = int3(bricks.extent.xyz);
        int along_max = along(ext);
        int2 across_max = across(ext);
        int2 low = int2(line) - shift();
        int2 gain = across(slope);
        // Across an axis the line does not move along, the corners all lie where it does.
        int2 least = select(gain > 0, -low, select(gain < 0, low - across_max, select(low >= 0 && low <= across_max, int2(0), int2(along_max + 1))));
        int2 most = select(gain > 0, across_max - low, select(gain < 0, low, int2(along_max)));
        return int2(max(max(least.x, least.y), 0), min(min(most.x, most.y), along_max));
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

// What a way towards `dir` would hold at `pos`, near `cascade`, were its ray through
// the point itself and to end `reach` along: a walk from there, every quarter of a
// transport mean free path of it lit by the sun's depth at its own middle, taken as
// `sun_reads` (scene.zig's `LightNetworkWalkSun`) has it. Slow over a long reach, and
// what the ways stand in for.
public float2 way_walked(float3 pos, float3 dir, uint cascade, float reach, uint sun_reads)
{
    float transport = graph_transport();
    float full = bench.medium.x * bench.origin.w;
    float share = 1.0 - cloud_phase_mean_cosine(true);
    float3 sun = frame.sun_direction.xyz;
    float2 held = 0.0;
    for (BrickWalk walk = BrickWalk(pos, dir, 0.0, cascade); walk.active() && walk.start < reach && held.x <= DIRECTION_DEPTH_MAX; walk.advance())
    {
        uint slot = walk.word >> BRICK_SLOT_SHIFT;
        if (walk.air() || slot == 0)
            continue;
        float depth = walk.optical_depth(reach, transport, held.x, 0.5);
        float edge = brick_edge(walk.cascade);
        float3 low = bricks.corners[walk.cascade].xyz + float3(walk.place()) * edge;
        uint parts = clamp(uint(ceil(depth / WALKED_PART_DEPTH)), 1, WALKED_PARTS_MAX);
        float part = depth / float(parts);
        float stop = min(walk.stop, reach);
        // Walked at the stretch's quarters, and along the line through them elsewhere.
        float2 quarters = 0.0;
        if (sun_reads == WALK_SUN_TWICE_A_BRICK)
            quarters = float2(walked_sun_depth(pos + lerp(walk.start, stop, 0.25) * dir, walk.cascade, slot, low, edge),
                              walked_sun_depth(pos + lerp(walk.start, stop, 0.75) * dir, walk.cascade, slot, low, edge));
        for (uint k = 0; k < parts; k++)
        {
            float along = (float(k) + 0.5) / float(parts);
            float3 at = pos + lerp(walk.start, stop, along) * dir;
            float towards;
            if (sun_reads == WALK_SUN_EACH_PART)
                towards = walked_sun_depth(at, walk.cascade, slot, low, edge);
            else if (sun_reads == WALK_SUN_TWICE_A_BRICK)
                towards = max(lerp(quarters.x, quarters.y, 2.0 * along - 0.5), 0.0);
            else
                towards = full * brick_mean(walk.word) * max(sun_plane(at, sun, low, edge), 0.0) + sun_plane_depth(slot - 1, walk.cascade, at);
            held.y += exp(-held.x) * (1.0 - exp(-part)) * exp(-share * towards);
            held.x += part;
        }
    }
    return held;
}
static const float WALKED_PART_DEPTH = 0.25;
static const uint WALKED_PARTS_MAX = 16;

// scene.zig's `LightNetworkWalkSun`.
static const uint WALK_SUN_EACH_PART = 0;
static const uint WALK_SUN_TWICE_A_BRICK = 1;

// The optical depth from `at`, in the brick of slot `slot` (one more than its index) at
// `low` of `cascade`, to the sun: walked to the brick's sun plane, by its rays past it;
// with CLOUD_BENCH_SUN_TRACE, traced.
float walked_sun_depth(float3 at, uint cascade, uint slot, float3 low, float edge)
{
    if ((bench.options.z & CLOUD_BENCH_SUN_TRACE) != 0)
        return BrickWalk(at, cascade).traced_depth(at);
    float3 sun = frame.sun_direction.xyz;
    return brick_optical_depth(at, sun, cascade, bench.medium.x * bench.origin.w, max(sun_plane(at, sun, low, edge), 0.0), FLOAT_MAX, 0.5) + sun_plane_depth(slot - 1, cascade, at);
}

// The network's inputs at `pos`, a point of the lit brick at `brick` of `cascade`: its
// own reads, and what every way holds there, between the brick's corners; with
// `walked` what a walk along each finds; with `marched` bricks on, what a walk along
// each finds to the far side of the bricks about the point's own that far out, and
// on from there what the ways hold between the corners of the brick it left.
public float[NETWORK_INPUTS] network_reads(uint slot, uint cascade, uint3 brick, float3 pos, bool walked, uint marched)
{
    float edge = brick_edge(cascade);
    float3 low = bricks.corners[cascade].xyz + float3(brick) * edge;
    float towards = walked_sun_depth(pos, cascade, slot + 1, low, edge);
    float inputs[NETWORK_INPUTS];
    own_reads(inputs, float2(towards, max(sun_ray_depth(cascade, pos) - towards, 0.0)), density_at(pos, cascade), cascade);
    uint4 owners[BRICK_CORNERS];
    for (uint choice = 0; choice < BRICK_CORNERS; choice++)
        owners[choice] = walked ? uint4(NO_SLOT, 0, 0, 0) : corner_owner(cascade, brick + brick_corner(choice));
    for (uint index = 0; index < WAY_COUNT; index++)
    {
        float3 dir = Way(index).towards;
        float2 held;
        if (walked)
            held = way_walked(pos, dir, cascade, FLOAT_MAX, WALK_SUN_EACH_PART);
        else if (marched != 0)
        {
            float around = float(marched - 1) * edge;
            float side = box_exit(pos, dir, 1.0 / dir, low - around, low + edge + around);
            float2 near = way_walked(pos, dir, cascade, side, bench.detail.z);
            // The brick the walk leaves, found from a little short of where it does.
            float3 leaving = pos + side * dir;
            int3 left = int3(floor((leaving - 0.5 * edge * dir - bricks.corners[cascade].xyz) / edge));
            float2 far = 0.0;
            if (all(left >= 0) && all(left < int3(bricks.extent.xyz)))
            {
                uint4 left_owners[BRICK_CORNERS];
                for (uint choice = 0; choice < BRICK_CORNERS; choice++)
                    left_owners[choice] = corner_owner(cascade, uint3(left) + brick_corner(choice));
                far = ways_between(left_owners, saturate((leaving - bricks.corners[cascade].xyz - float3(left) * edge) / edge), index);
            }
            held = float2(near.x + far.x, near.y + exp(-near.x) * far.y);
        }
        else
            held = ways_between(owners, saturate((pos - low) / edge), index);
        inputs[NETWORK_OWN + index] = log(1.0 + min(held.x, DIRECTION_DEPTH_MAX));
        inputs[NETWORK_OWN + NETWORK_DIRECTIONS + index] = sqrt(max(held.y, 0.0));
    }
    return inputs;
}

// What way `index` holds `within` a brick whose corners' holders are `owners`, as
// `corner_owner` finds them: the corners' mean, each weighed as near as it lies.
float2 ways_between(uint4 owners[BRICK_CORNERS], float3 within, uint index)
{
    float2 held = 0.0;
    for (uint choice = 0; choice < BRICK_CORNERS; choice++)
    {
        float3 share = select(brick_corner(choice) == 1, within, 1.0 - within);
        float weight = share.x * share.y * share.z;
        if (weight != 0.0 && owners[choice].x != NO_SLOT)
            held += weight * way_corners.Load(int4(way_texel(owners[choice].x, owners[choice].yzw, index), 0));
    }
    return held;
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

// The network's outputs for `inputs`, and in `sun_rate` how the first changes with the
// first input, carried through the layers beside their values.
public float[NETWORK_OUTPUTS] network_outputs(float inputs[NETWORK_INPUTS], out float sun_rate)
{
    float layer[NETWORK_WIDTH];
    float next[NETWORK_WIDTH];
    float rate[NETWORK_WIDTH];
    float next_rate[NETWORK_WIDTH];
    uint at = 2 * NETWORK_INPUTS;
    for (uint o = 0; o < NETWORK_WIDTH; o++)
    {
        float sum = network_weights[at + NETWORK_INPUTS * NETWORK_WIDTH + o];
        for (uint i = 0; i < NETWORK_INPUTS; i++)
            sum += network_weights[at + o * NETWORK_INPUTS + i] * (inputs[i] - network_weights[i]) * network_weights[NETWORK_INPUTS + i];
        layer[o] = max(sum, 0.0);
        rate[o] = sum > 0.0 ? network_weights[at + o * NETWORK_INPUTS] * network_weights[NETWORK_INPUTS] : 0.0;
    }
    at += NETWORK_INPUTS * NETWORK_WIDTH + NETWORK_WIDTH;
    for (uint hidden = 1; hidden < NETWORK_LAYERS; hidden++)
    {
        for (uint o = 0; o < NETWORK_WIDTH; o++)
        {
            float sum = network_weights[at + NETWORK_WIDTH * NETWORK_WIDTH + o];
            float sum_rate = 0.0;
            for (uint i = 0; i < NETWORK_WIDTH; i++)
            {
                sum += network_weights[at + o * NETWORK_WIDTH + i] * layer[i];
                sum_rate += network_weights[at + o * NETWORK_WIDTH + i] * rate[i];
            }
            next[o] = max(sum, 0.0);
            next_rate[o] = sum > 0.0 ? sum_rate : 0.0;
        }
        layer = next;
        rate = next_rate;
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
    sun_rate = 0.0;
    for (uint i = 0; i < NETWORK_WIDTH; i++)
        sun_rate += network_weights[at + i] * rate[i];
    return outputs;
}
