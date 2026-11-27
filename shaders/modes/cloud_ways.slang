// The ways' depths (clouds/light_network.slang), from nothing each frame, as
// modes/cloud_sun.slang makes the sun's: every way's kernels are the sun's own but for
// their rays, a brick's edge apart, and their depths, which are transport optical
// depths.
//
//     mark_ways    per brick that holds cloud and way, its rays, and of each cascade's
//                  lattice the rays the depths of some brick the view may read are
//                  read from
//     trace_ways   a marked ray from the way's end of the cascades to their far end:
//                  the depth so far, written where it enters its cascade and at every
//                  brick of it that it enters
//     plane_ways   per brick, way and ray, the depth at the brick's plane: walked from
//                  there as far as the next depth the ray has written
//
// With each depth goes the sun's light that arrives along the ray after one scatter in
// the rescaled medium: every stretch scatters what of the sun's beam reaches it, as the
// bricks' sun depths have it, and fades what comes from behind it.

import clouds.bench_frame;
import clouds.brick_map;
import clouds.light_network;
import common.constants;
import shared.bindings;
import shared.uniforms;

// modes/cloud_bricks.slang's: the slots claimed, and per slot its brick's place in the
// table.
StructuredBuffer<uint> brick_cursor;
StructuredBuffer<uint> brick_slots;
RWStructuredBuffer<uint> way_first_target;
// x negative where a ray is read and `plane_ways` has yet to write what it holds.
[format("rg16f")]
RWTexture3D<float2> way_depths_target;
// Laid out as the depths: per ray, what it holds where it leaves the brick on along
// the way, x negative where the ray was not found to cross the brick.
[format("rg16f")]
RWTexture3D<float2> way_leaving_target;
// Per cascade and way, a texel to a ray of its lattice: x -1 where a brick reads the
// ray, until `trace_ways` writes one more than the depth from where the ray leaves the
// cascade on along the way, with the light there in y, and in z how far along the way
// the last cloud it crosses inside its cascade's box lies, in the cascade's bricks'
// edges from the box's middle. What a frame leaves the next reads as no mark.
[format("rgba16f")]
RWTexture2DArray<float4> way_rays_target;

// The groups of a kernel a group to a slot lie in rows of this many, as
// modes/cloud_bricks.slang's `count_bricks` counts them.
static const uint GROUP_ROW = 1u << 10;
// A point of a brick reads rays less than a ray's spacing from it along each axis of
// the lattice, so no farther than this many spacings from the brick.
static const float READ_REACH = sqrt(2.0);

// The brick of the slot a group runs over.
struct SlotBrick
{
    uint slot;
    uint cascade;
    float edge;
    float3 low;

    // False where the group's slot holds no brick.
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
        edge = brick_edge(cascade);
        low = bricks.corners[cascade].xyz + float3(index % side, index / side % side, index / (side * side) % side) * edge;
        return true;
    }
};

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

// How far along `towards` the point `pos` lies, in `cascade`'s bricks' edges from the
// middle of its box.
float along(float3 pos, float3 towards, uint cascade)
{
    float edge = brick_edge(cascade);
    return dot(pos - bricks.corners[cascade].xyz - 0.5 * edge * float(bricks.size.x), towards) / edge;
}
// Half floats hold a place along a way to less than this, in bricks' edges.
static const float ALONG_SLACK = 0.5;

// The first of a slot's rays of a way, of what `way_first_target` holds for it.
uint2 first_ray(uint slot, uint way)
{
    uint packed = way_first_target[WAY_COUNT * slot + way];
    return uint2(packed & 0xffff, packed >> 16);
}

// A group to a slot, a thread to a ray of its brick of a way.
[shader("compute")]
[numthreads(WAY_SAMPLES, WAY_SAMPLES, WAY_COUNT)]
void mark_ways(uint3 group: SV_GroupID, uint3 sample: SV_GroupThreadID)
{
    SlotBrick brick;
    if (!brick.find(group))
        return;
    Way way = Way(ReadFrame(), sample.z);
    // The lowest the brick's corners lie along each axis of the lattice.
    float2 least = min(min(way.ray(brick.cascade, brick.low), way.ray(brick.cascade, brick.low + float3(brick.edge, 0.0, 0.0))),
                       min(way.ray(brick.cascade, brick.low + float3(0.0, brick.edge, 0.0)), way.ray(brick.cascade, brick.low + float3(0.0, 0.0, brick.edge))));
    float2 far = way.ray(brick.cascade, brick.low + brick.edge);
    least = min(least, min(min(far, way.ray(brick.cascade, brick.low + float3(brick.edge, brick.edge, 0.0))),
                           min(way.ray(brick.cascade, brick.low + float3(brick.edge, 0.0, brick.edge)), way.ray(brick.cascade, brick.low + float3(0.0, brick.edge, brick.edge)))));
    uint2 first = uint2(floor(least));
    if (all(sample.xy == 0))
        way_first_target[WAY_COUNT * brick.slot + sample.z] = first.x | first.y << 16;
    uint2 ray = first + sample.xy;
    float reach = READ_REACH * brick.edge;
    bool read = brick_seen(brick.low, brick.edge) && all(ray < way_rays())
        && box_entry(way.ray_point(brick.cascade, float2(ray)), way.towards, safe_inverse(way.towards), brick.low - reach, brick.low + brick.edge + reach) != FLOAT_MAX;
    uint3 texel = way_texel(brick.slot, sample.z) + uint3(sample.xy, 0);
    way_depths_target[texel] = float2(read ? -1.0 : 0.0, 0.0);
    way_leaving_target[texel] = float2(-1.0, 0.0);
    if (read)
        way_rays_target[uint3(ray, way_layer(brick.cascade, sample.z))] = float4(-1.0, 0.0, 0.0, 0.0);
}

// A thread to a ray of a cascade's lattice of a way.
[shader("compute")]
[numthreads(8, 8, 1)]
void trace_ways(uint3 ray: SV_DispatchThreadID)
{
    uint cascade = ray.z % bricks.size.y;
    uint index = ray.z / bricks.size.y;
    if (any(ray.xy >= way_rays()) || index >= WAY_COUNT || way_rays_target[ray].x != -1.0)
        return;
    Way way = Way(ReadFrame(), index);
    float3 away = -way.towards;
    float3 inverse = safe_inverse(away);
    float3 origin = way.ray_point(cascade, float2(ray.xy));
    uint last = bricks.size.y - 1;
    float3 outer = bricks.corners[last].xyz;
    // The line's point may lie far along it from the cascades: the walk starts from
    // where the line is nearest the last cascade's middle.
    origin += dot(outer + 0.5 * brick_edge(last) * float(bricks.size.x) - origin, away) * away - 2.0 * brick_edge(last) * float(bricks.size.x) * away;
    float entry = box_entry(origin, away, inverse, outer, outer + brick_edge(last) * float(bricks.size.x));
    // A ray beside the last cascade's box has no cloud along it.
    // No cloud lies past -FLOAT_MAX along a way.
    if (entry == FLOAT_MAX)
    {
        way_rays_target[ray] = float4(1.0, 0.0, -FLOAT_MAX, 0.0);
        return;
    }
    float transport = graph_transport();
    float3 start = origin + entry * away;
    // x the depth so far, y the light arriving along the ray.
    float2 held = 0.0;
    // What the ray holds where it enters its cascade, x negative before it does.
    float2 entered = float2(-1.0, 0.0);
    // Where the first cloud the walk meets inside its cascade's box starts.
    float last_cloud = -FLOAT_MAX;
    for (BrickWalk walk = BrickWalk(start, away, 0.0, last); walk.active(); walk.advance())
    {
        if (entered.x < 0.0 && walk.cascade <= cascade)
            entered = held;
        if (walk.air())
            continue;
        if (last_cloud == -FLOAT_MAX && walk.cascade <= cascade)
            last_cloud = along(start + walk.start * away, way.towards, cascade);
        uint slot = walk.word >> BRICK_SLOT_SHIFT;
        if (walk.cascade == cascade && slot != 0)
        {
            // A ray before the brick's first wraps past its last.
            uint2 sample = ray.xy - first_ray(slot - 1, index);
            if (all(sample < WAY_SAMPLES))
                way_leaving_target[way_texel(slot - 1, index) + uint3(sample, 0)] = held;
        }
        float depth = walk.optical_depth(FLOAT_MAX, transport, held.x, 0.5);
        Stretch stretch = Stretch(walk, start, away, FLOAT_MAX, depth);
        // The light meets the half nearer the walk's start first.
        held.y = (held.y * exp(-stretch.half_depth) + stretch.lit.x * stretch.scattered()) * exp(-stretch.half_depth) + stretch.lit.y * stretch.scattered();
        held.x += depth;
    }
    // A ray beside the cascade's box never enters it.
    way_rays_target[ray] = float4(float2(1.0, 0.0) + (entered.x < 0.0 ? held : entered), last_cloud, 0.0);
}

// A group to a slot, a thread to a ray of its brick of a way that is read.
[shader("compute")]
[numthreads(WAY_SAMPLES, WAY_SAMPLES, WAY_COUNT)]
void plane_ways(uint3 group: SV_GroupID, uint3 sample: SV_GroupThreadID)
{
    SlotBrick brick;
    if (!brick.find(group))
        return;
    uint3 texel = way_texel(brick.slot, sample.z) + uint3(sample.xy, 0);
    if (way_depths_target[texel].x >= 0.0)
        return;
    Way way = Way(ReadFrame(), sample.z);
    uint2 ray = first_ray(brick.slot, sample.z) + sample.xy;
    float3 inverse = safe_inverse(way.towards);
    float3 origin = way.ray_point(brick.cascade, float2(ray));
    float3 from = origin + sun_plane(origin, way.towards, brick.low, brick.edge) * way.towards;
    float3 own = bricks.corners[brick.cascade].xyz;
    float leave = box_exit(from, way.towards, inverse, own, own + brick.edge * float(bricks.size.x));
    float transport = graph_transport();
    // From where the ray leaves the cascade on.
    float4 marked = way_rays_target[uint3(ray, way_layer(brick.cascade, sample.z))];
    float2 beyond = marked.xy - float2(1.0, 0.0);
    // The plane of a brick at the cascade's edge may lie past where the ray leaves
    // it: the depth there is less by what lies between, whose own light is left in.
    if (leave <= 0.0)
    {
        way_depths_target[texel] = float2(max(beyond.x - brick_optical_depth(from + leave * way.towards, way.towards, brick.cascade, transport, -leave, FLOAT_MAX, 0.5), 0.0), beyond.y);
        return;
    }
    // The ray's last cloud inside the cascade lies behind the plane: only what is
    // past the cascade is ahead, and no walk is needed to find that there is none.
    if (along(from, way.towards, brick.cascade) > marked.z + ALONG_SLACK)
    {
        way_depths_target[texel] = beyond;
        return;
    }
    // x the depth from the plane so far, y the light arriving at the plane from it.
    float2 held = 0.0;
    for (BrickWalk walk = BrickWalk(from, way.towards, 0.0, brick.cascade); walk.active() && walk.start < leave; walk.advance())
    {
        if (walk.air())
            continue;
        float depth = walk.optical_depth(leave, transport, held.x, 0.5);
        Stretch stretch = Stretch(walk, from, way.towards, leave, depth);
        // The plane sees the half nearer the walk's start through none of the other.
        held.y += exp(-held.x) * stretch.scattered() * (stretch.lit.x + exp(-stretch.half_depth) * stretch.lit.y);
        held.x += depth;
        uint slot = walk.word >> BRICK_SLOT_SHIFT;
        if (walk.cascade != brick.cascade || slot == 0)
            continue;
        uint2 other = ray - first_ray(slot - 1, sample.z);
        if (any(other >= WAY_SAMPLES))
            continue;
        float2 leaving = way_leaving_target[way_texel(slot - 1, sample.z) + uint3(other, 0)];
        if (leaving.x >= 0.0)
        {
            beyond = leaving;
            break;
        }
    }
    way_depths_target[texel] = float2(held.x + beyond.x, held.y + exp(-held.x) * beyond.y);
}
