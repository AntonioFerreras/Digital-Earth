// The bricks' sun depths (clouds/brick_map.slang), from nothing each frame, so that a
// march reads the optical depth towards the sun a short walk from each step where it
// walked to the sky's edge:
//
//     mark_sun_rays     per brick that holds cloud, its rays, and of each cascade's
//                       lattice the rays some brick's depths are read from
//     trace_sun_rays    a marked ray from the sun's end of the cascades to where it
//                       leaves its own: the optical depth so far, written where it
//                       enters its cascade and at every brick of it that it enters
//     plane_sun_depths  per brick and ray, the depth at the brick's sun plane: walked
//                       from there as far as the next depth the ray has written
//
// A ray is walked once for every brick along it, its air crossed once.

import clouds.bench_frame;
import clouds.brick_map;
import clouds.sphere_light;
import common.constants;
import shared.bindings;
import shared.uniforms;

// modes/cloud_bricks.slang's: the slots claimed, and per slot its brick's place in the
// table.
StructuredBuffer<uint> brick_cursor;
StructuredBuffer<uint> brick_slots;
RWStructuredBuffer<uint> brick_sun_first_target;
// Negative where a ray is read and `plane_sun_depths` has yet to write its depth.
[format("r16f")]
RWTexture3D<float> brick_sun_target;
// Laid out as the sun depths: per ray, the depth from where it leaves the brick on to
// the sun, negative where the ray was not found to cross the brick.
[format("r16f")]
RWTexture3D<float> brick_sun_leaving_target;
// Per cascade, a texel to a ray of its lattice: -1 where a brick reads the ray, until
// `trace_sun_rays` writes one more than the depth from where the ray leaves the
// cascade on to the sun. What a frame leaves the next reads as no mark.
[format("r16f")]
RWTexture2DArray<float> sun_rays_target;

// The groups of a kernel a group to a slot lie in rows of this many, as
// modes/cloud_bricks.slang's `count_bricks` counts them.
static const uint GROUP_ROW = 1u << 10;
// A point of a brick reads rays less than a ray's spacing from it along each axis of
// the lattice, so no farther than this many voxels from the brick.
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

// A group to a slot, a thread to a ray of its brick.
[shader("compute")]
[numthreads(SUN_SAMPLES, SUN_SAMPLES, 1)]
void mark_sun_rays(uint3 group: SV_GroupID, uint3 sample: SV_GroupThreadID)
{
    SlotBrick brick;
    if (!brick.find(group))
        return;
    // The lowest the brick's corners lie along each axis of the lattice.
    float3 lower[2] = { min(bricks.sun_across[0].xyz, 0.0), min(bricks.sun_across[1].xyz, 0.0) };
    float2 least = sun_ray(brick.cascade, brick.low) + float(BRICK_VOXELS) * float2(lower[0].x + lower[0].y + lower[0].z, lower[1].x + lower[1].y + lower[1].z);
    uint2 first = uint2(floor(least));
    if (all(sample.xy == 0))
        brick_sun_first_target[brick.slot] = first.x | first.y << 16;
    uint2 ray = first + sample.xy;
    float3 sun = frame.sun_direction.xyz;
    float reach = READ_REACH * brick.edge / float(BRICK_VOXELS);
    bool read = all(ray < bricks.lists.z)
        && box_entry(sun_ray_point(brick.cascade, float2(ray)), sun, safe_inverse(sun), brick.low - reach, brick.low + brick.edge + reach) != FLOAT_MAX;
    uint3 texel = sun_texel(brick.slot) + uint3(sample.xy, 0);
    brick_sun_target[texel] = read ? -1.0 : 0.0;
    brick_sun_leaving_target[texel] = -1.0;
    if (read)
        sun_rays_target[uint3(ray, brick.cascade)] = -1.0;
}

// A thread to a ray of a cascade's lattice.
[shader("compute")]
[numthreads(8, 8, 1)]
void trace_sun_rays(uint3 ray: SV_DispatchThreadID)
{
    if (any(ray.xy >= bricks.lists.z) || ray.z >= bricks.size.y || sun_rays_target[ray] != -1.0)
        return;
    float3 away = -frame.sun_direction.xyz;
    float3 inverse = safe_inverse(away);
    float3 origin = sun_ray_point(ray.z, float2(ray.xy));
    uint last = bricks.size.y - 1;
    float3 outer = bricks.corners[last].xyz;
    float entry = box_entry(origin, away, inverse, outer, outer + brick_edge(last) * float(bricks.size.x));
    // A ray beside the last cascade's box has no cloud along it.
    if (entry == FLOAT_MAX)
    {
        sun_rays_target[ray] = 1.0;
        return;
    }
    // Past its own cascade the ray meets no brick it writes at.
    float3 own = bricks.corners[ray.z].xyz;
    float leave = box_exit(origin, away, inverse, own, own + brick_edge(ray.z) * float(bricks.size.x)) - entry;
    float extinction = bench.medium.x * bench.origin.w;
    float depth = 0.0;
    bool within = false;
    for (BrickWalk walk = BrickWalk(origin + entry * away, away, 0.0, last); walk.active() && walk.start < leave; walk.advance())
    {
        if (!within && walk.cascade <= ray.z)
        {
            within = true;
            sun_rays_target[ray] = 1.0 + depth;
        }
        if (walk.air())
            continue;
        uint slot = walk.word >> BRICK_SLOT_SHIFT;
        if (walk.cascade == ray.z && slot != 0)
        {
            // A ray before the brick's first wraps past its last.
            uint2 sample = ray.xy - sun_first(brick_sun_first[slot - 1]);
            if (all(sample < SUN_SAMPLES))
                brick_sun_leaving_target[sun_texel(slot - 1) + uint3(sample, 0)] = depth;
        }
        // Deeper than the series tells depths apart, no brick behind reads more.
        if (depth <= SERIES_DEPTH_MAX)
            depth += walk.optical_depth(FLOAT_MAX, extinction, depth, 0.5);
    }
    // A ray beside the cascade's box never enters it.
    if (!within)
        sun_rays_target[ray] = 1.0 + depth;
}

// A group to a slot, a thread to a ray of its brick that is read.
[shader("compute")]
[numthreads(SUN_SAMPLES, SUN_SAMPLES, 1)]
void plane_sun_depths(uint3 group: SV_GroupID, uint3 sample: SV_GroupThreadID)
{
    SlotBrick brick;
    if (!brick.find(group))
        return;
    uint3 texel = sun_texel(brick.slot) + uint3(sample.xy, 0);
    if (brick_sun_target[texel] >= 0.0)
        return;
    uint2 ray = sun_first(brick_sun_first[brick.slot]) + sample.xy;
    float3 sun = frame.sun_direction.xyz;
    float3 inverse = safe_inverse(sun);
    float3 origin = sun_ray_point(brick.cascade, float2(ray));
    float3 from = origin + sun_plane(origin, sun, brick.low, brick.edge) * sun;
    float3 own = bricks.corners[brick.cascade].xyz;
    float leave = box_exit(from, sun, inverse, own, own + brick.edge * float(bricks.size.x));
    float extinction = bench.medium.x * bench.origin.w;
    // From where the ray leaves the cascade on.
    float beyond = sun_rays_target[uint3(ray, brick.cascade)] - 1.0;
    // The plane of a brick at the cascade's edge may lie past where the ray leaves
    // it: the depth there is less by what lies between.
    if (leave <= 0.0)
    {
        brick_sun_target[texel] = max(beyond - brick_optical_depth(from + leave * sun, sun, brick.cascade, extinction, -leave, SERIES_DEPTH_MAX, 0.5), 0.0);
        return;
    }
    float depth = 0.0;
    for (BrickWalk walk = BrickWalk(from, sun, 0.0, brick.cascade); walk.active() && walk.start < leave && depth <= SERIES_DEPTH_MAX; walk.advance())
    {
        if (walk.air())
            continue;
        depth += walk.optical_depth(leave, extinction, depth, 0.5);
        uint slot = walk.word >> BRICK_SLOT_SHIFT;
        if (walk.cascade != brick.cascade || slot == 0)
            continue;
        uint2 other = ray - sun_first(brick_sun_first[slot - 1]);
        if (any(other >= SUN_SAMPLES))
            continue;
        float leaving = brick_sun_leaving_target[sun_texel(slot - 1) + uint3(other, 0)];
        if (leaving >= 0.0)
        {
            beyond = leaving;
            break;
        }
    }
    brick_sun_target[texel] = depth + beyond;
}
