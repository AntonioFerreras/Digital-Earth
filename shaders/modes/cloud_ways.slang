// The ways' reads at the corners of the lit bricks (clouds/light_network.slang), from
// nothing each frame, once modes/cloud_network.slang has listed those corners:
//
//     mark_ways    per listed corner and way, the line of the way's lattice through it
//     trace_ways   a marked line, from the way's end of the cascades to their far end:
//                  at every corner of its cascade on it, the depth so far and the light
//                  arriving, written where a lit brick holds that corner
//
// The light is the sun's that arrives along the ray after one scatter in the rescaled
// medium: every stretch scatters what of the sun's beam reaches it, as the bricks' sun
// depths have it, and fades what comes from behind it.

import clouds.bench_frame;
import clouds.brick_map;
import clouds.light_network;
import common.constants;
import shared.bindings;
import shared.uniforms;

// modes/cloud_bricks.slang's: per slot its brick's place in the table.
StructuredBuffer<uint> brick_slots;
// modes/cloud_network.slang's list of the corners the network lights, and their count.
RWStructuredBuffer<uint> network_nodes;
RWStructuredBuffer<uint> network_cursor;
// Per cascade and way, a texel to a line of its lattice: not zero where a listed corner
// lies on it, until `trace_ways` has traced it.
[format("r8")]
RWTexture2DArray<float> way_marks_target;
[format("rg16f")]
RWTexture3D<float2> way_corners_target;

// The groups of `mark_ways` lie in rows of this many, as modes/cloud_network.slang's
// `count_nodes` counts them.
static const uint GROUP_ROW = 1u << 10;

// A stretch of a walk as the light along a ray meets it: `depth` of transport optical
// depth, lit as its two halves' middles are.
struct Stretch
{
    float half_depth;
    // The sun's beam at the half nearer the walk's start, and at the farther.
    float2 lit;

    __init(BrickWalk walk, float3 pos, float3 dir, float stop, float depth)
    {
        half_depth = 0.5 * depth;
        float span = min(walk.stop, stop) - walk.start;
        lit = float2(sunlit(walk.word, walk.cascade, walk.place(), pos + (walk.start + 0.25 * span) * dir),
                     sunlit(walk.word, walk.cascade, walk.place(), pos + (walk.start + 0.75 * span) * dir));
    }

    // What a half scatters towards whoever looks through it.
    float scattered()
    {
        return 1.0 - exp(-half_depth);
    }
};

// A thread to a listed corner.
[shader("compute")]
[numthreads(NODE_GROUP, 1, 1)]
void mark_ways(uint3 group: SV_GroupID, uint3 thread: SV_GroupThreadID)
{
    uint listed = (group.y * GROUP_ROW + group.x) * NODE_GROUP + thread.x;
    if (listed >= network_cursor[1])
        return;
    uint index = brick_slots[network_nodes[listed] / BRICK_CORNERS];
    uint side = bricks.size.x;
    uint cascade = index / (side * side * side);
    uint3 at = uint3(index % side, index / side % side, index / (side * side) % side) + brick_corner(network_nodes[listed] % BRICK_CORNERS);
    for (uint way = 0; way < WAY_COUNT; way++)
        way_marks_target[uint3(Way(way).line(at), way_layer(cascade, way))] = 1.0;
}

// What a ray holds, x the depth so far and y the light arriving along it, once it has
// crossed `walk`'s stretch from `from` to `to` along it.
float2 crossed(float2 held, BrickWalk walk, float3 start, float3 dir, float from, float to)
{
    if (walk.air() || to <= from)
        return held;
    BrickWalk part = walk;
    part.start = from;
    float depth = part.optical_depth(to, graph_transport(), held.x, 0.5);
    Stretch stretch = Stretch(part, start, dir, to, depth);
    // The light meets the half nearer the walk's start first.
    return float2(held.x + depth, (held.y * exp(-stretch.half_depth) + stretch.lit.x * stretch.scattered()) * exp(-stretch.half_depth) + stretch.lit.y * stretch.scattered());
}

// A thread to a line of a cascade's lattice of a way.
[shader("compute")]
[numthreads(8, 8, 1)]
void trace_ways(uint3 ray: SV_DispatchThreadID)
{
    uint cascade = ray.z % bricks.size.y;
    uint index = ray.z / bricks.size.y;
    if (any(ray.xy >= way_lines()) || index >= WAY_COUNT || way_marks_target[ray] == 0.0)
        return;
    way_marks_target[ray] = 0.0;
    Way way = Way(index);
    int2 span = way.span(ray.xy);
    if (span.x > span.y)
        return;
    float edge = brick_edge(cascade);
    float3 away = -way.towards;
    // The ray meets the line's corners from the one farthest along the way.
    int first = way.rise() > 0 ? span.y : span.x;
    uint corners = uint(span.y - span.x) + 1;
    float apart = edge * length(float3(way.offset));
    uint last = bricks.size.y - 1;
    float3 outer = bricks.corners[last].xyz;
    float extent = brick_edge(last) * float(bricks.size.x);
    // Twice the last cascade's box's edge on along the way from a point inside it is
    // outside it, the box no more than the root of three of its edge across.
    float3 outside = bricks.corners[cascade].xyz + float3(way.corner(ray.xy, first)) * edge + 2.0 * extent * way.towards;
    float entry = box_entry(outside, away, safe_inverse(away), outer, outer + extent);
    float3 start = outside + entry * away;
    float nearest = 2.0 * extent - entry;
    // The rows of the cascade's bricks that hold cloud: a corner of none of them is lit.
    uint2 rows = uint2(brick_rows[2 * cascade], brick_rows[2 * cascade + 1]);
    float2 held = 0.0;
    uint met = 0;
    for (BrickWalk walk = BrickWalk(start, away, 0.0, last); walk.active(); walk.advance())
    {
        float reached = walk.start;
        for (; met < corners && nearest + float(met) * apart < walk.stop; met++)
        {
            float corner = max(nearest + float(met) * apart, reached);
            held = crossed(held, walk, start, away, reached, corner);
            reached = corner;
            uint3 at = uint3(way.corner(ray.xy, first - way.rise() * int(met)));
            if (at.y < rows.x || at.y > rows.y)
                continue;
            uint4 owner = corner_owner(cascade, at);
            if (owner.x != NO_SLOT)
                way_corners_target[way_texel(owner.x, owner.yzw, index)] = held;
        }
        held = crossed(held, walk, start, away, reached, walk.stop);
    }
}
