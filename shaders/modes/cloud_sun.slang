// The bricks' sun depths (clouds/brick_map.slang), from nothing each frame, so that a
// march reads the optical depth towards the sun a short walk from each step where it
// walked to the sky's edge:
//
//     mark_sun_rays     per brick that holds cloud, its rays, and of each cascade's
//                       lattice the rays some brick's depths are read from
//     trace_sun_rays    a marked ray from the sun's end of the cascades to their far
//                       end: the optical depth so far, written where it enters its
//                       cascade and at every brick of it that it enters, and the
//                       whole of it
//     plane_sun_depths  per brick and ray, the depth at the brick's sun plane: walked
//                       from there as far as the next depth the ray has written
//
// and the clouds' shadows on the air, a dispatch to a cascade from the last:
//
//     trace_shadow_lines  per line of the cascade's shadows, its stretch walked from
//                         the sunward end, where the next cascade's shadows give the
//                         beam
//
// A ray is walked once for every brick along it, its air crossed once.

import atmosphere.phase;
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
// clouds/brick_map.slang's `brick_sunlit`.
RWStructuredBuffer<float> brick_sunlit_target;
// clouds/brick_map.slang's `brick_sun_lattice`.
RWStructuredBuffer<uint> brick_sun_lattice_target;
// clouds/brick_map.slang's `brick_mips`.
RWTexture3D<float2> brick_mips_target;
// clouds/brick_map.slang's `brick_traced` and `traced_lines`.
[format("r16f")]
RWTexture3D<float> brick_traced_target;
[format("r16f")]
RWTexture2DArray<float> traced_lines_target;
// Per cascade, a word to a traced line: nonzero where a slot's brick holds it this frame,
// as `mark_traced` sets it and `trace_lines` clears it.
RWStructuredBuffer<uint> traced_marks;
// Per slot, a bit to each of its lines: whether `trace_lines` wrote it this frame.
RWStructuredBuffer<uint> traced_written;
// Laid out as the sun depths: per ray, the depth from where it leaves the brick on to
// the sun, negative where the ray was not found to cross the brick.
[format("r16f")]
RWTexture3D<float> brick_sun_leaving_target;
// Per cascade, a texel to a ray of its lattice: -1 where a brick reads the ray, until
// `trace_sun_rays` writes one more than the depth from where the ray leaves the
// cascade on to the sun. What a frame leaves the next reads as no mark.
[format("r16f")]
RWTexture2DArray<float> sun_rays_target;
// clouds/brick_map.slang's `sun_ray_depths`.
[format("r16f")]
RWTexture2DArray<float> sun_ray_depths_target;
// Laid out as `sun_rays_target`: how far along the ray from the sun, from its point
// `sun_ray_point` gives, it first meets cloud within its cascade's box, or FLOAT_MAX.
[format("r32f")]
RWTexture2DArray<float> sun_ray_clouds_target;
// clouds/brick_map.slang's `sun_shadows` and `sun_shadow_band`.
[format("r16f")]
RWTexture3D<float> sun_shadows_target;
RWStructuredBuffer<float> sun_shadow_band_target;

// The groups of a kernel a group to a slot lie in rows of this many, as
// modes/cloud_bricks.slang's `count_bricks` counts them.
static const uint GROUP_ROW = 1u << 10;
// A point of a brick reads rays less than a ray's spacing from it along each axis of
// the lattice, so no farther than this many voxels from the brick.
static const float READ_REACH = sqrt(2.0);
// Ceiling for optical depths stored in r16f textures / half-float buffers so deep
// grazing rays across coarse cascades never overflow half precision to +Inf.
static const float DEPTH_HALF_MAX = 16384.0;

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
        cascade = brick_cascade(index);
        edge = brick_edge(cascade);
        low = bricks.corners[cascade].xyz + float3(brick_place(index)) * edge;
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
    float entry = box_entry(origin, away, inverse, outer, outer + brick_edge(last) * float3(bricks.extent.xyz));
    // A ray beside the last cascade's box has no cloud along it.
    if (entry == FLOAT_MAX)
    {
        sun_rays_target[ray] = 1.0;
        sun_ray_depths_target[ray] = 0.0;
        sun_ray_clouds_target[ray] = FLOAT_MAX;
        return;
    }
    float extinction = bench.medium.x * bench.origin.w;
    float depth = 0.0;
    // The depth where the ray enters its cascade, negative before it does, and how far
    // along it then first meets cloud.
    float entered = -1.0;
    float clouds = FLOAT_MAX;
    // The ray is walked through every cascade, for its whole depth.
    for (BrickWalk walk = BrickWalk(origin + entry * away, away, 0.0, last); walk.active(); walk.advance())
    {
        if (entered < 0.0 && walk.cascade <= ray.z)
            entered = depth;
        if (walk.air())
            continue;
        if (entered >= 0.0)
            clouds = min(clouds, entry + walk.start);
        uint slot = walk.word >> BRICK_SLOT_SHIFT;
        if (walk.cascade == ray.z && slot != 0)
        {
            // A ray before the brick's first wraps past its last.
            uint2 sample = ray.xy - sun_first(brick_sun_first[slot - 1]);
            if (all(sample < SUN_SAMPLES))
                brick_sun_leaving_target[sun_texel(slot - 1) + uint3(sample, 0)] = min(depth, DEPTH_HALF_MAX);
        }
        depth += walk.optical_depth(FLOAT_MAX, extinction, depth, 0.5);
    }
    // A ray beside the cascade's box never enters it.
    sun_rays_target[ray] = 1.0 + min(entered < 0.0 ? depth : entered, DEPTH_HALF_MAX);
    sun_ray_depths_target[ray] = min(depth, DEPTH_HALF_MAX);
    sun_ray_clouds_target[ray] = clouds;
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
    float leave = box_exit(from, sun, inverse, own, own + brick.edge * float3(bricks.extent.xyz));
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
    // Where the ray meets no cloud from the plane to where it leaves the cascade, the
    // walk would find only air.
    if (dot(from - origin, -sun) <= sun_ray_clouds_target[uint3(ray, brick.cascade)])
    {
        brick_sun_target[texel] = beyond;
        return;
    }
    float depth = 0.0;
    for (BrickWalk walk = BrickWalk(from, sun, 0.0, brick.cascade); walk.active() && walk.start < leave; walk.advance())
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
    brick_sun_target[texel] = min(depth + beyond, DEPTH_HALF_MAX);
}

// The density integrated over [from, to) of the walk's stretch, along `dir` from
// `pos`, by the midpoint rule at half a brick of its cascade.
float stretch_depth(BrickWalk walk, float3 pos, float3 dir, float from, float to)
{
    if (walk.air() || !(to > from))
        return 0.0;
    if (walk.solid())
        return to - from;
    float half_brick = 0.5 * brick_edge(walk.cascade);
    uint samples = uint(ceil((to - from) / half_brick));
    float dt = (to - from) / float(samples);
    float sum = 0.0;
    for (uint k = 0; k < samples; k++)
        sum += walk.density(pos + (from + (float(k) + 0.5) * dt) * dir);
    return sum * dt;
}

// A thread to a line of the shadows of the cascade `bricks.lists.w`, whose next
// cascade's lines a dispatch before traced. No cloud lies between the sunward end of
// a line's stretch and where it leaves the box, nor on a line that crosses no clouds'
// heights within the box, so the next cascade's beam there is the line's own. The
// lines lie a brick apart, so each is sampled half a brick apart, twice as finely, at
// the midpoints: a brick's mean density in their place would darken the shadows, the
// mean of a transmittance being more than that of its mean depth.
[shader("compute")]
[numthreads(8, 8, 1)]
void trace_shadow_lines(uint3 line: SV_DispatchThreadID)
{
    uint side = bricks.lists.z / SHADOW_LINE_RAYS;
    if (any(line.xy >= side))
        return;
    uint cascade = bricks.lists.w;
    uint last = bricks.size.y - 1;
    float2 band = cloud_band();
    if (cascade == last && all(line.xy == 0))
    {
        sun_shadow_band_target[0] = band.x;
        sun_shadow_band_target[1] = band.y;
    }
    float3 sun = frame.sun_direction.xyz;
    float3 origin = sun_ray_point(cascade, float2(line.xy * SHADOW_LINE_RAYS));
    float2 box;
    float2 stretch;
    shadow_line(cascade, origin, band, box, stretch);
    bool crossed = stretch.x < stretch.y;
    float3 end = origin + (crossed ? stretch.y : box.y) * sun;
    float beam = cascade < last && box.x < box.y ? cascade_shadow(cascade + 1, end, band) : 1.0;
    uint3 first = uint3(line.xy, cascade * SHADOW_SLICES);
    float length = crossed ? stretch.y - stretch.x : 0.0;
    float spacing = length / float(SHADOW_SLICES - 1);
    float extinction = (1.0 - cloud_phase_mean_cosine(true)) * bench.medium.x * bench.origin.w;
    float depth = 0.0;
    uint slice = 0;
    // Past the view's own cut-off the beam is gone, and so it stays.
    for (BrickWalk walk = BrickWalk(end, -sun, 0.0, cascade); crossed && walk.active() && slice < SHADOW_SLICES && beam * exp(-depth) > bench.medium.z; walk.advance())
    {
        // The places within the stretch the walk is on, each with the depth up to it.
        float from = walk.start;
        while (slice < SHADOW_SLICES && float(slice) * spacing < walk.stop)
        {
            float at = float(slice) * spacing;
            depth += stretch_depth(walk, end, -sun, from, at) * extinction;
            from = max(at, from);
            sun_shadows_target[first + uint3(0, 0, slice)] = beam * exp(-depth);
            slice++;
        }
        depth += stretch_depth(walk, end, -sun, from, walk.stop) * extinction;
    }
    for (; slice < SHADOW_SLICES; slice++)
        sun_shadows_target[first + uint3(0, 0, slice)] = beam * exp(-depth);
}

// The points a brick's mean beam is taken at: the middles of its eighths.
static const uint SUNLIT_POINTS = 8;
static groupshared float sunlit_points[SUNLIT_POINTS];

// A group to a slot, a thread to an eighth of its brick: the mean over the brick of the
// sun's beam through the rescaled medium, each eighth's middle walked to the brick's
// sun plane and read past it from its sun depths.
[shader("compute")]
[numthreads(SUNLIT_POINTS, 1, 1)]
void sunlit_bricks(uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    SlotBrick brick;
    if (!brick.find(group))
        return;
    float3 sun = frame.sun_direction.xyz;
    float3 at = brick.low + (float3(thread & 1, (thread >> 1) & 1, thread >> 2) + 0.5) * 0.5 * brick.edge;
    BrickWalk walk = BrickWalk(at, sun, 0.0, brick.cascade);
    float share = 1.0 - cloud_phase_mean_cosine(true);
    sunlit_points[thread] = exp(-share * walk.sun_depth(at, bench.medium.x * bench.origin.w, FLOAT_MAX, 0.5));
    GroupMemoryBarrierWithGroupSync();
    if (thread != 0)
        return;
    float sum = 0.0;
    for (uint point = 0; point < SUNLIT_POINTS; point++)
        sum += sunlit_points[point];
    brick_sunlit_target[brick.slot] = sum / float(SUNLIT_POINTS);
}

static groupshared float lattice_depths[2 * SUN_LATTICE_WORDS];
static const uint BRICK_SAMPLE_COUNT = BRICK_SAMPLES * BRICK_SAMPLES * BRICK_SAMPLES;
static groupshared float mip_samples[BRICK_SAMPLE_COUNT];

// A group to a slot, a thread to a point of its brick's lattice: the optical depth from
// the point to the brick's sun plane, walked, into `brick_sun_lattice`; and with
// CLOUD_BENCH_NARROW_MIPS the brick's mips, whose nodes are the lattice's points.
[shader("compute")]
[numthreads(SUN_LATTICE_POINTS, 1, 1)]
void sun_lattice(uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    SlotBrick brick;
    if (!brick.find(group))
        return;
    bool mips = (bench.options.z & CLOUD_BENCH_NARROW_MIPS) != 0;
    if (mips)
    {
        uint3 first = slot_texel(brick.slot);
        for (uint i = thread; i < BRICK_SAMPLE_COUNT; i += SUN_LATTICE_POINTS)
        {
            float root = brick_voxels.Load(int4(first + uint3(i % BRICK_SAMPLES, i / BRICK_SAMPLES % BRICK_SAMPLES, i / (BRICK_SAMPLES * BRICK_SAMPLES)), 0));
            mip_samples[i] = root * root;
        }
    }
    uint3 point = uint3(thread % SUN_LATTICE, thread / SUN_LATTICE % SUN_LATTICE, thread / (SUN_LATTICE * SUN_LATTICE));
    float3 at = brick.low + float3(point) / float(SUN_LATTICE - 1) * brick.edge;
    BrickWalk walk = BrickWalk(at, frame.sun_direction.xyz, 0.0, brick.cascade);
    float depth = walk.plane_depth(at, bench.medium.x * bench.origin.w, FLOAT_MAX, 0.5);
    lattice_depths[thread] = min(depth, DEPTH_HALF_MAX);
    GroupMemoryBarrierWithGroupSync();
    if (thread < SUN_LATTICE_WORDS)
        brick_sun_lattice_target[brick.slot * SUN_LATTICE_WORDS + thread] = f32tof16(lattice_depths[2 * thread]) | (f32tof16(lattice_depths[2 * thread + 1]) << 16);
    if (!mips)
        return;
    // The mean density over the cube of MIP_CUBE voxels about the node, its voxels' middles
    // read between the samples: a tent over the samples about it, cut at the brick's faces,
    // which its neighbours' samples lie past.
    int3 node = int3(MIP_CUBE * point);
    float sum = 0.0;
    float weight = 0.0;
    for (uint i = 0; i < 27; i++)
    {
        int3 offset = int3(i % 3, i / 3 % 3, i / 9) - 1;
        int3 sample = node + offset;
        if (any(sample < 0 || sample >= int(BRICK_SAMPLES)))
            continue;
        float3 tent = 2.0 - float3(abs(offset));
        float part = tent.x * tent.y * tent.z;
        sum += part * mip_samples[sample.x + BRICK_SAMPLES * (sample.y + BRICK_SAMPLES * sample.z)];
        weight += part;
    }
    float density = sum / weight;
    depth += sun_plane_depth(brick.slot, brick.cascade, at);
    brick_mips_target[MIP_NODES * slot_place(brick.slot) + point] = float2(density, density * exp(-(1.0 - cloud_phase_mean_cosine(true)) * depth));
}

static const uint TRACE_WRITTEN_WORDS = (TRACE_LINES * TRACE_LINES + 31) / 32;
// Past this optical depth the sun's beam is gone, and a brick's depths along a line are
// taken from its mean density rather than read between its voxels.
static const float TRACE_DEPTH_MAX = 64.0;
// A depth of a slot's block that no line has written this frame; no optical depth is
// below nothing.
static const float TRACE_UNWRITTEN = -1.0;

// A group to a slot, a thread to a line of its block: the line marked, the slot's lines
// marked unwritten.
[shader("compute")]
[numthreads(TRACE_LINES, TRACE_LINES, 1)]
void mark_traced(uint3 group: SV_GroupID, uint3 line: SV_GroupThreadID)
{
    SlotBrick brick;
    if (!brick.find(group))
        return;
    uint index = line.x + TRACE_LINES * line.y;
    if (index < TRACE_WRITTEN_WORDS)
        traced_written[brick.slot * TRACE_WRITTEN_WORDS + index] = 0;
    uint3 place = slot_place(brick.slot);
    for (uint k = 0; k < TRACE_DEPTHS; k++)
        brick_traced_target[uint3(TRACE_LINES * place.xy + line.xy, TRACE_DEPTHS * place.z + k)] = TRACE_UNWRITTEN;
    int2 at = traced_first(brick.cascade, brick.low) + int2(line.xy);
    uint side = bricks.lists.z / TRACE_SPACING;
    if (all(at >= 0 && at < int(side)))
        traced_marks[(brick.cascade * side + uint(at.y)) * side + uint(at.x)] = 1;
}

// The optical depth across the walk's stretch, a brick of `cascade` with a slot that
// `line` crosses, after `depth`: written at TRACE_DEPTHS even distances along the sun
// from the brick's corner nearest it to its farthest, each the depth to the sun there,
// short of where the line enters the brick its depth there and past where it leaves its
// depth there; read between them at two midpoints each, two voxels apart at most.
float trace_brick(BrickWalk walk, float3 origin, float3 dir, uint2 line, float depth, float extinction)
{
    uint slot = (walk.word >> BRICK_SLOT_SHIFT) - 1;
    int2 local = int2(line) - traced_first(walk.cascade, walk.corner());
    if (any(local < 0 || local >= int(TRACE_LINES)))
        return walk.optical_depth(FLOAT_MAX, extinction, depth, 0.5);
    uint3 place = slot_place(slot);
    uint3 first = uint3(TRACE_LINES * place.xy + uint2(local), TRACE_DEPTHS * place.z);
    float edge = brick_edge(walk.cascade);
    float nearest = -sun_plane(origin, -dir, walk.corner(), edge);
    float spacing = edge * dot(abs(dir), 1.0) / float(TRACE_DEPTHS - 1);
    bool deep = depth > TRACE_DEPTH_MAX || walk.solid();
    // The nearest corner lies short of where any line enters the brick, so the first
    // depth is the line's own there.
    float sum = depth;
    brick_traced_target[first] = min(sum, DEPTH_HALF_MAX);
    float from = walk.start;
    for (uint k = 1; k < TRACE_DEPTHS; k++)
    {
        float to = clamp(nearest + float(k) * spacing, walk.start, walk.stop);
        float gap = to - from;
        sum += deep ? extinction * walk.mean() * gap
            : 0.5 * extinction * gap * (walk.density(origin + (from + 0.25 * gap) * dir) + walk.density(origin + (from + 0.75 * gap) * dir));
        from = to;
        brick_traced_target[first + uint3(0, 0, k)] = min(sum, DEPTH_HALF_MAX);
    }
    uint bit = uint(local.x) + TRACE_LINES * uint(local.y);
    InterlockedOr(traced_written[slot * TRACE_WRITTEN_WORDS + bit / 32], 1u << (bit % 32));
    return sum - depth;
}

// The walk's stretch, of `line`'s own cascade, from `before` to `after` deep: for each
// brick about the stretch's brick that has a slot and holds `line` but which `line`
// misses, the line's depths at that brick's places along the sun within the stretch,
// even across it. Beside a brick a line may run over or under a flat cloud base that a
// line through the brick runs the other side of, most with the sun low, so the brick's
// nearest crossing line cannot stand for it.
void trace_beside(BrickWalk walk, float3 origin, float3 dir, uint2 line, float before, float after)
{
    float edge = brick_edge(walk.cascade);
    float3 inverse = safe_inverse(dir);
    float spacing = edge * dot(abs(dir), 1.0) / float(TRACE_DEPTHS - 1);
    float length = max(walk.stop - walk.start, 1e-6);
    int3 at = int3(walk.place());
    for (uint n = 0; n < 27; n++)
    {
        int3 brick = at + int3(n % 3, n / 3 % 3, n / 9) - 1;
        if (n == 13 || any(brick < 0 || brick >= int3(bricks.extent.xyz)))
            continue;
        // Most bricks about one have no slot, which ends the test soonest.
        uint slot = brick_word(walk.cascade, uint3(brick)) >> BRICK_SLOT_SHIFT;
        if (slot == 0)
            continue;
        float3 low = bricks.corners[walk.cascade].xyz + float3(brick) * edge;
        int2 local = int2(line) - traced_first(walk.cascade, low);
        if (any(local < 0 || local >= int(TRACE_LINES)) || box_entry(origin, dir, inverse, low, low + edge) != FLOAT_MAX)
            continue;
        float nearest = -sun_plane(origin, -dir, low, edge);
        uint3 place = slot_place(slot - 1);
        uint3 first = uint3(TRACE_LINES * place.xy + uint2(local), TRACE_DEPTHS * place.z);
        for (uint k = 0; k < TRACE_DEPTHS; k++)
        {
            float t = nearest + float(k) * spacing;
            if (t >= walk.start && t < walk.stop)
                brick_traced_target[first + uint3(0, 0, k)] = min(lerp(min(before, DEPTH_HALF_MAX), min(after, DEPTH_HALF_MAX), (t - walk.start) / length), DEPTH_HALF_MAX);
        }
    }
}

// A thread to a line of a cascade, TRACE_SPACING rays of its lattice apart, that a slot's
// brick holds or that the air's shadows lie along: walked once from the sun's end of the
// cascades to their far end, its optical depth written where it crosses its cascade's
// bricks with slots (`trace_brick`), as the beam through the rescaled medium at its
// shadows' places (as `trace_shadow_lines` writes them), and whole.
[shader("compute")]
[numthreads(8, 8, 1)]
void trace_lines(uint3 id: SV_DispatchThreadID)
{
    uint side = bricks.lists.z / TRACE_SPACING;
    uint cascade = id.z;
    if (any(id.xy >= side) || cascade >= bricks.size.y)
        return;
    uint mark = (cascade * side + id.y) * side + id.x;
    bool marked = traced_marks[mark] != 0;
    if (marked)
        traced_marks[mark] = 0;
    uint apart = SHADOW_LINE_RAYS / TRACE_SPACING;
    uint2 shadow = id.xy / apart;
    bool shadowed = all(id.xy % apart == 0) && all(shadow < bricks.lists.z / SHADOW_LINE_RAYS);
    if (!marked && !shadowed)
        return;
    uint last = bricks.size.y - 1;
    float2 band = cloud_band();
    if (cascade == last && all(id.xy == 0))
    {
        sun_shadow_band_target[0] = band.x;
        sun_shadow_band_target[1] = band.y;
    }
    float3 sun = frame.sun_direction.xyz;
    float3 away = -sun;
    float3 line = sun_ray_point(cascade, float2(id.xy * TRACE_SPACING));
    float3 outer = bricks.corners[last].xyz;
    float entry = box_entry(line, away, safe_inverse(away), outer, outer + brick_edge(last) * float3(bricks.extent.xyz));
    // A line beside the last cascade's box has no cloud along it.
    float3 origin = entry == FLOAT_MAX ? line : line + entry * away;
    // The shadows' places as distances along the walk: they lie at heights along the sun
    // from the cascade's corner, as `shadow_line` gives them.
    float2 box;
    float2 stretch;
    shadow_line(cascade, line, band, box, stretch);
    bool crossed = stretch.x < stretch.y;
    float along = dot(origin - bricks.corners[cascade].xyz, sun);
    float slice_first = along - (crossed ? stretch.y : box.y);
    float slice_spacing = crossed ? (stretch.y - stretch.x) / float(SHADOW_SLICES - 1) : 0.0;
    uint3 slices = uint3(shadow, cascade * SHADOW_SLICES);
    float share = 1.0 - cloud_phase_mean_cosine(true);
    float extinction = bench.medium.x * bench.origin.w;
    float depth = 0.0;
    uint slice = 0;
    for (BrickWalk walk = BrickWalk(origin, away, 0.0, last); entry != FLOAT_MAX && walk.active(); walk.advance())
    {
        float before = depth;
        if (!walk.air())
        {
            if (marked && walk.cascade == cascade && (walk.word >> BRICK_SLOT_SHIFT) != 0)
                depth += trace_brick(walk, origin, away, id.xy, depth, extinction);
            else
                depth += walk.optical_depth(FLOAT_MAX, extinction, depth, 0.5);
        }
        if (marked && walk.cascade == cascade)
            trace_beside(walk, origin, away, id.xy, before, depth);
        // The shadows' places within the stretch, the depth taken as even across it.
        for (; shadowed && slice < SHADOW_SLICES && slice_first + float(slice) * slice_spacing <= walk.stop; slice++)
        {
            float at = saturate((slice_first + float(slice) * slice_spacing - walk.start) / max(walk.stop - walk.start, 1e-6));
            sun_shadows_target[slices + uint3(0, 0, slice)] = exp(-share * lerp(before, depth, at));
        }
    }
    for (; shadowed && slice < SHADOW_SLICES; slice++)
        sun_shadows_target[slices + uint3(0, 0, slice)] = exp(-share * depth);
    traced_lines_target[id] = min(depth, DEPTH_HALF_MAX);
}

static groupshared uint traced_written_lines[TRACE_WRITTEN_WORDS];

// A group to a slot, a thread to a line of its block: of a line that missed the brick, the
// depths it did not write beside the brick (`trace_beside`) are the nearest crossing
// line's, or nothing where no line crossed the brick.
[shader("compute")]
[numthreads(TRACE_LINES, TRACE_LINES, 1)]
void fill_traced(uint3 group: SV_GroupID, uint3 line: SV_GroupThreadID)
{
    SlotBrick brick;
    if (!brick.find(group))
        return;
    uint index = line.x + TRACE_LINES * line.y;
    if (index < TRACE_WRITTEN_WORDS)
        traced_written_lines[index] = traced_written[brick.slot * TRACE_WRITTEN_WORDS + index];
    GroupMemoryBarrierWithGroupSync();
    if ((traced_written_lines[index / 32] & (1u << (index % 32))) != 0)
        return;
    uint nearest = TRACE_LINES * TRACE_LINES;
    uint closest = ~0u;
    for (uint other = 0; other < TRACE_LINES * TRACE_LINES; other++)
    {
        if ((traced_written_lines[other / 32] & (1u << (other % 32))) == 0)
            continue;
        int2 apart = int2(other % TRACE_LINES, other / TRACE_LINES) - int2(line.xy);
        uint distance = uint(dot(apart, apart));
        if (distance < closest)
        {
            closest = distance;
            nearest = other;
        }
    }
    bool crossed = nearest < TRACE_LINES * TRACE_LINES;
    uint3 place = slot_place(brick.slot);
    uint3 to = uint3(TRACE_LINES * place.xy + line.xy, TRACE_DEPTHS * place.z);
    uint3 from = uint3(TRACE_LINES * place.xy + uint2(nearest % TRACE_LINES, nearest / TRACE_LINES), TRACE_DEPTHS * place.z);
    for (uint k = 0; k < TRACE_DEPTHS; k++)
    {
        if (brick_traced_target[to + uint3(0, 0, k)] == TRACE_UNWRITTEN)
            brick_traced_target[to + uint3(0, 0, k)] = crossed ? brick_traced_target[from + uint3(0, 0, k)] : 0.0;
    }
}
